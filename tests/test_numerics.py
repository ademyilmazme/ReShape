"""NumPy / SciPy smoke tests: core linear algebra and least-squares fitting."""

import numpy as np
import pytest
import scipy
import scipy.linalg
import scipy.optimize


def test_versions():
    assert int(np.__version__.split(".")[0]) >= 2
    assert scipy.__version__


def test_linear_algebra_roundtrip():
    rng = np.random.default_rng(1234)
    a = rng.standard_normal((50, 50)) + 50.0 * np.eye(50)  # well conditioned
    x_true = rng.standard_normal(50)
    b = a @ x_true

    np.testing.assert_allclose(np.linalg.solve(a, b), x_true, rtol=0, atol=1e-12)
    lu, piv = scipy.linalg.lu_factor(a)
    np.testing.assert_allclose(scipy.linalg.lu_solve((lu, piv), b), x_true, rtol=0, atol=1e-12)

    sym = a + a.T
    w, v = np.linalg.eigh(sym)
    np.testing.assert_allclose(v @ np.diag(w) @ v.T, sym, rtol=0, atol=1e-10)
    np.testing.assert_allclose(v.T @ v, np.eye(50), rtol=0, atol=1e-12)


def test_plane_fit_linear_least_squares():
    """Fit z = a*x + b*y + c with NumPy and SciPy; both must recover the plane."""
    rng = np.random.default_rng(7)
    coeffs = np.array([0.3, -1.2, 4.0])
    xy = rng.uniform(-10.0, 10.0, size=(500, 2))
    z = xy @ coeffs[:2] + coeffs[2] + rng.normal(0.0, 1e-4, size=500)
    design = np.column_stack([xy, np.ones(len(xy))])

    sol_np, *_ = np.linalg.lstsq(design, z, rcond=None)
    sol_sp, *_ = scipy.linalg.lstsq(design, z)

    np.testing.assert_allclose(sol_np, coeffs, rtol=0, atol=1e-4)
    np.testing.assert_allclose(sol_sp, sol_np, rtol=0, atol=1e-12)


def test_plane_normal_from_svd():
    """Total least squares: the plane normal is the smallest right singular vector."""
    rng = np.random.default_rng(11)
    normal = np.array([1.0, 2.0, 2.0]) / 3.0
    u = np.cross(normal, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(normal, u)
    st = rng.uniform(-5.0, 5.0, size=(400, 2))
    pts = 2.5 * normal + st[:, :1] * u + st[:, 1:] * w + rng.normal(0, 1e-5, size=(400, 3))

    centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n_fit = vt[-1] * np.sign(vt[-1] @ normal)
    assert np.linalg.norm(n_fit - normal) < 1e-5
    assert pts.mean(axis=0) @ n_fit == pytest.approx(2.5, abs=1e-5)


def test_sphere_fit_nonlinear_least_squares():
    """Geometric sphere fit with scipy.optimize.least_squares and an analytic Jacobian."""
    rng = np.random.default_rng(42)
    center, radius = np.array([1.0, -2.0, 3.0]), 7.5
    d = rng.standard_normal((2000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pts = center + radius * d + rng.normal(0.0, 1e-4, size=(2000, 3))

    def residuals(p):
        return np.linalg.norm(pts - p[:3], axis=1) - p[3]

    def jacobian(p):
        diff = pts - p[:3]
        dist = np.linalg.norm(diff, axis=1, keepdims=True)
        return np.hstack([-diff / dist, -np.ones((len(pts), 1))])

    x0 = np.append(pts.mean(axis=0), 1.0)
    res = scipy.optimize.least_squares(residuals, x0, jac=jacobian, method="lm")

    assert res.success
    np.testing.assert_allclose(res.x[:3], center, rtol=0, atol=1e-4)
    assert res.x[3] == pytest.approx(radius, abs=1e-4)
    assert np.sqrt(np.mean(res.fun**2)) == pytest.approx(1e-4, rel=0.1)
