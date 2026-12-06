import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

from original.code02 import mrbi as original
from mrbi import v1_1
from mrbi.geometry import gaussian_geometry, ridge_correction


def test_original_snapshot():
    path = Path(original.__file__)
    # Git on Windows can convert LF to CRLF during checkout.
    # Normalize only line endings. All other source bytes must match.
    source = path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(source).hexdigest() == (
        "608617aba7d964fe9642d9315930de6d6e48100a61018d5efc8188de5f3ae374"
    )


@pytest.mark.parametrize("module,expected", [
    (original, [(0.05, 4), (0.05, 4), (0.05, 4)]),
    (v1_1, [(0.2, 8), (0.05, 8), (0.05, 4)]),
])
def test_continuation_schedule(module, expected):
    cfg = module.MRBIConfig(sigmas=(0.2, 0.05), maxiter_per_scale=8,
                            refinement_iters=4, n_starts=1)
    opt = module.MRBIOptimizer(lambda z, x: z, lambda z, x: np.eye(2),
                               np.zeros(1), 2, cfg, np.random.default_rng(42))
    calls = []

    def trace(z0, sigma, maxiter, *, detector_override=None):
        calls.append((sigma, maxiter))
        return z0

    with patch.object(opt, "_optimize_single_scale", side_effect=trace):
        opt.optimize()
    assert calls == expected


def test_same_diagonal_different_conditioning():
    probes = np.sqrt(2) * np.eye(2)
    a = np.eye(2)
    b = np.array([[1., 1.], [1., 1.]])
    p = np.array([1., -1.])
    ga = gaussian_geometry(lambda z: a @ z + p, np.zeros(2), 0.1, probes)
    gb = gaussian_geometry(lambda z: b @ z + p, np.zeros(2), 0.1, probes)
    assert_allclose(ga.diagonal, gb.diagonal)
    assert_allclose(ga.residual, gb.residual)
    assert_allclose(ga.dense_jacobian(), a, atol=1e-14)
    assert_allclose(gb.dense_jacobian(), b, atol=1e-14)
    assert np.linalg.svd(a, compute_uv=False)[-1] == 1
    assert np.linalg.svd(b, compute_uv=False)[-1] < 1e-14
    ca, cb = ridge_correction(ga, 1e-4), ridge_correction(gb, 1e-4)
    assert np.linalg.norm(ca.predicted_residual) < 0.001
    assert np.linalg.norm(cb.step) < 1e-10
    assert_allclose(cb.predicted_residual, p, atol=1e-12)


@pytest.mark.parametrize("d,k", [(8, 3), (3, 8), (5, 5)])
def test_factorized_ridge_matches_dense(d, k):
    rng = np.random.default_rng(21)
    a, p, z = rng.normal(size=(d, d)), rng.normal(size=d), rng.normal(size=d)
    u = rng.normal(size=(k, d))
    geo = gaussian_geometry(lambda x: a @ x + p, z, 0.2, u)
    expected = a @ u.T @ u / k
    assert_allclose(geo.dense_jacobian(), expected, atol=1e-12)
    assert_allclose(geo.diagonal, np.diag(expected), atol=1e-12)
    assert geo.residual_evaluations == 2 * k
    mu = 0.03
    result = ridge_correction(geo, mu)
    direct = np.linalg.solve(expected.T @ expected + mu * np.eye(d),
                             -expected.T @ (a @ z + p))
    assert_allclose(result.step, direct, atol=1e-11)
    assert_allclose(result.predicted_residual, a @ z + p + expected @ direct, atol=1e-11)


def test_nonlinear_gaussian_identity():
    # Tensor Gauss-Hermite quadrature is used only as a deterministic reference.
    from numpy.polynomial.hermite import hermgauss
    nodes, weights = hermgauss(24)
    u = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2) * np.sqrt(2)
    w = np.outer(weights, weights).ravel() / np.pi
    a = np.array([[0.7, -0.5], [0.2, 0.9]])
    z, scale = np.array([0.3, -0.4]), 0.2
    points = z + scale * u
    t = np.tanh(points @ a.T)
    f = points - t
    j = np.eye(2) - (1 - t**2)[:, :, None] * a
    expected = np.einsum("k,kij->ij", w, j)
    full = np.einsum("k,ki,kj->ij", w, f, u) / scale
    diagonal = np.einsum("k,ki,ki->i", w, f, u) / scale
    assert_allclose(full, expected, atol=1e-10)
    assert_allclose(diagonal, np.diag(expected), atol=1e-10)
