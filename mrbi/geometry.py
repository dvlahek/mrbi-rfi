"""Antithetic Gaussian residual statistics and regularized local corrections."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class LocalGeometry:
    residual: Array
    diagonal: Array
    basis: Array
    reduced_jacobian: Array
    residual_evaluations: int

    def dense_jacobian(self) -> Array:
        return self.reduced_jacobian @ self.basis.T


@dataclass(frozen=True)
class Correction:
    step: Array
    predicted_residual: Array
    regularized_objective: float


def gaussian_geometry(
    residual: Callable[[Array], Array], z: Array, scale: float, probes: Array
) -> LocalGeometry:
    """Estimate the smoothed Jacobian using paired standard Gaussian probes.

    Each row of probes is a direction. The factorization avoids a dense
    d-by-d matrix when the number of directions is smaller than d.
    """
    z = np.asarray(z, dtype=float)
    u = np.asarray(probes, dtype=float)
    if z.ndim != 1 or u.ndim != 2 or u.shape[1] != z.size or not u.shape[0]:
        raise ValueError("Incompatible state and probe shapes")
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(u).all() or not np.isfinite(z).all():
        raise ValueError("Expected finite state, probes and positive scale")
    plus = np.stack([residual(z + scale * v) for v in u])
    minus = np.stack([residual(z - scale * v) for v in u])
    if plus.shape != u.shape or minus.shape != u.shape:
        raise ValueError("Expected a square residual map")
    if not np.isfinite(plus).all() or not np.isfinite(minus).all():
        raise FloatingPointError("Nonfinite residual evaluation")
    mean = np.mean((plus + minus) / 2, axis=0)
    secants = (plus - minus) / (2 * scale)
    diagonal = np.mean(secants * u, axis=0)
    q, r = np.linalg.qr(u.T, mode="reduced")
    reduced = secants.T @ r.T / len(u)
    return LocalGeometry(mean, diagonal, q, reduced, 2 * len(u))


def ridge_correction(geometry: LocalGeometry, damping: float) -> Correction:
    """Solve the regularized linear model without forming normal equations."""
    if not np.isfinite(damping) or damping <= 0:
        raise ValueError("Expected positive finite damping")
    g = geometry.reduced_jacobian
    p = geometry.residual
    left, s, right = np.linalg.svd(g, full_matrices=False)
    w = -right.T @ ((s / (s * s + damping)) * (left.T @ p))
    step = geometry.basis @ w
    defect = p + g @ w
    value = float(defect @ defect + damping * (step @ step))
    return Correction(step, defect, value)
