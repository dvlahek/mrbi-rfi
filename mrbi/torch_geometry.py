"""Batched residual geometry and safeguarded initialization in PyTorch."""

from dataclasses import dataclass
from math import isfinite
from typing import Callable, Sequence

import torch
from torch import Tensor

Residual = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class Geometry:
    mean: Tensor
    diagonal: Tensor
    basis: Tensor
    reduced: Tensor
    evaluations: int

    def dense(self) -> Tensor:
        return self.reduced @ self.basis.mT


def evaluate(residual: Residual, points: Tensor) -> Tensor:
    values = residual(points)
    if values.shape != points.shape or values.dtype != points.dtype or values.device != points.device:
        raise ValueError("Residual must preserve shape, dtype and device")
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite residual")
    return values


@torch.no_grad()
def gaussian_geometry(residual: Residual, z: Tensor, scale: float, probes: Tensor) -> Geometry:
    """States [B,d], directions [B,k,d]; residual accepts independent [B,n,d] states."""
    if z.ndim != 2 or probes.ndim != 3 or probes.shape[0] != z.shape[0] or probes.shape[2] != z.shape[1] or min(probes.shape) == 0:
        raise ValueError("Incompatible state and probe shapes")
    if z.dtype not in (torch.float32, torch.float64) or probes.dtype != z.dtype or probes.device != z.device:
        raise ValueError("Expected matching float32 or float64 tensors")
    if not isfinite(scale) or scale <= 0 or not torch.isfinite(z).all() or not torch.isfinite(probes).all():
        raise ValueError("Expected finite states, probes and positive scale")
    k = probes.shape[1]
    offsets = scale * probes
    values = evaluate(residual, torch.cat((z[:, None] + offsets, z[:, None] - offsets), dim=1))
    plus, minus = values.split(k, dim=1)
    secants = (plus - minus) / (2 * scale)
    q, r = torch.linalg.qr(probes.mT, mode="reduced")
    return Geometry((plus + minus).mean(dim=1) / 2,
                    (secants * probes).mean(dim=1), q, secants.mT @ r.mT / k, 2 * k)


@torch.no_grad()
def ridge_correction(geometry: Geometry, damping: float) -> tuple[Tensor, Tensor]:
    if not isfinite(damping) or damping <= 0:
        raise ValueError("Expected positive finite damping")
    g, p = geometry.reduced, geometry.mean
    left, s, right = torch.linalg.svd(g, full_matrices=False)
    w = -(right.mT @ ((s / (s.square() + damping)) * (left.mT @ p.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1))
    return (geometry.basis @ w).squeeze(-1), p + (g @ w).squeeze(-1)


@dataclass(frozen=True)
class Initialization:
    state: Tensor
    residual_norm: Tensor
    accepted: Tensor
    evaluations: int
    batch_calls: int


@torch.no_grad()
def initialize(residual: Residual, z: Tensor, scales: Sequence[float], probes: Tensor,
               damping: float, max_step: float) -> Initialization:
    """One correction per scale; accept only a strict decrease in true residual norm.

    Directions have shape [L,B,k,d]. Cost counts residual states per sample,
    including the initial residual and every proposed state, accepted or not.
    """
    if not scales or probes.ndim != 4 or probes.shape[0] != len(scales):
        raise ValueError("Expected one probe tensor per scale")
    if not isfinite(max_step) or max_step <= 0:
        raise ValueError("Expected positive finite trust radius")
    state = z.clone()
    norm = torch.linalg.vector_norm(evaluate(residual, state[:, None])[:, 0], dim=-1)
    accepted = []
    evaluations = 1
    for scale, directions in zip(scales, probes):
        geo = gaussian_geometry(residual, state, scale, directions)
        step, _ = ridge_correction(geo, damping)
        length = torch.linalg.vector_norm(step, dim=-1, keepdim=True)
        step = step * (max_step / length.clamp_min(torch.finfo(step.dtype).tiny)).clamp(max=1)
        trial = state + step
        trial_norm = torch.linalg.vector_norm(evaluate(residual, trial[:, None])[:, 0], dim=-1)
        accept = trial_norm < norm * (1 - 8 * torch.finfo(norm.dtype).eps)
        state = torch.where(accept[:, None], trial, state)
        norm = torch.where(accept, trial_norm, norm)
        accepted.append(accept)
        evaluations += geo.evaluations + 1
    return Initialization(state, norm, torch.stack(accepted, dim=1), evaluations, 1 + 2 * len(scales))
