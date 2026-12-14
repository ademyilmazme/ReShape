"""Numerically verify the fitting formulas documented in the research notes.

Research support script for Phase 1. It is not a fitting implementation. It
checks that the "faithful" distance functions transcribed from Lukacs, Martin
and Marshall (1998) in docs/research/02_mathematical_foundations.md behave as
the paper claims, so that a transcription error cannot propagate silently:

1. The faithful distance is zero on the surface.
2. On the surface, its gradient with respect to the parameters equals the
   gradient of the true Euclidean distance.
3. Off the surface it satisfies  d_faithful = d + d^2 / (2 h)  (paper Eq. 6),
   with h = 1/k for sphere, cylinder and torus.
4. The limits to simpler surfaces hold (sphere -> plane, cone -> cylinder, ...).

Run in the activated environment from the repository root:

    python docs/research/support/check_fitting_formulas.py
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------- helpers ---
def unit_from_angles(azimuth: float, polar: float) -> Array:
    """Paper Eq. 14 / 21: unit vector from azimuth and polar angle."""
    return np.array(
        [np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)]
    )


def cylinder_axis(phi: float, theta: float, alpha: float) -> Array:
    """Paper Eqs. 16, 19, 20: axis direction perpendicular to n."""
    n_theta = np.array([np.cos(phi) * np.cos(theta), np.sin(phi) * np.cos(theta), -np.sin(theta)])
    n_phi_bar = np.array([-np.sin(phi), np.cos(phi), 0.0])
    return n_theta * np.cos(alpha) + n_phi_bar * np.sin(alpha)


def cross_norm(u: Array, a: Array) -> Array:
    return np.linalg.norm(np.cross(u, a), axis=-1)


def numerical_gradient(func: Callable[[Array], Array], s: Array, step: float = 1e-6) -> Array:
    """Central differences of a vector-valued function, one column per parameter."""
    columns = []
    for j in range(len(s)):
        e = np.zeros_like(s)
        e[j] = step
        columns.append((func(s + e) - func(s - e)) / (2.0 * step))
    return np.column_stack(columns)


# ----------------------------------------------------------------- sphere ---
def sphere_faithful(s: Array, p: Array) -> Array:
    rho, phi, theta, k = s
    n = unit_from_angles(phi, theta)
    p_hat = p - rho * n
    return 0.5 * k * np.einsum("ij,ij->i", p_hat, p_hat) - p_hat @ n  # Eq. 13


def sphere_true(s: Array, p: Array) -> Array:
    rho, phi, theta, k = s
    n = unit_from_angles(phi, theta)
    return np.linalg.norm(p - (rho + 1.0 / k) * n, axis=1) - 1.0 / k  # Eq. 10


def sphere_points(s: Array, rng: np.random.Generator, count: int, offset: Array) -> Array:
    rho, phi, theta, k = s
    centre = (rho + 1.0 / k) * unit_from_angles(phi, theta)
    directions = rng.standard_normal((count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return centre + (1.0 / k + offset)[:, None] * directions


# --------------------------------------------------------------- cylinder ---
def cylinder_faithful(s: Array, p: Array) -> Array:
    rho, phi, theta, k, alpha = s
    n = unit_from_angles(phi, theta)
    a = cylinder_axis(phi, theta, alpha)
    p_hat = p - rho * n
    return 0.5 * k * cross_norm(p_hat, a) ** 2 - p_hat @ n  # Eq. 18


def cylinder_true(s: Array, p: Array) -> Array:
    rho, phi, theta, k, alpha = s
    n = unit_from_angles(phi, theta)
    a = cylinder_axis(phi, theta, alpha)
    return cross_norm(p - (rho + 1.0 / k) * n, a) - 1.0 / k  # Eq. 17


def cylinder_points(s: Array, rng: np.random.Generator, count: int, offset: Array) -> Array:
    rho, phi, theta, k, alpha = s
    n = unit_from_angles(phi, theta)
    a = cylinder_axis(phi, theta, alpha)
    b = np.cross(a, n)
    angle = rng.uniform(0.0, 2.0 * np.pi, count)
    height = rng.uniform(-3.0, 3.0, count)
    radial = np.cos(angle)[:, None] * n + np.sin(angle)[:, None] * b
    return (rho + 1.0 / k) * n + height[:, None] * a + (1.0 / k + offset)[:, None] * radial


# ------------------------------------------------------------------- cone ---
def cone_frame(s: Array) -> tuple[Array, Array, Array, float, float]:
    rho, phi, theta, k, sigma, tau = s
    n = unit_from_angles(phi, theta)
    a = unit_from_angles(sigma, tau)
    nu = float(n @ a)
    apex = (rho + 1.0 / k) * n - a / (k * nu)  # Eq. 26
    return n, a, apex, nu, float(np.linalg.norm(np.cross(n, a)))


def cone_faithful(s: Array, p: Array) -> Array:
    rho, _, _, k, _, _ = s
    n, a, _, nu, sin_na = cone_frame(s)
    p_hat = p - rho * n
    pa = p_hat @ a
    numerator = 0.5 * k * (sin_na**2 * np.einsum("ij,ij->i", p_hat, p_hat) - pa**2)
    numerator -= (p_hat @ n) * sin_na**2
    return numerator / (k * pa * nu + sin_na**2)  # Eq. 27


def cone_true(s: Array, p: Array) -> Array:
    _, a, apex, nu, sin_na = cone_frame(s)
    q = p - apex
    return cross_norm(q, a) * sin_na - np.abs((q @ a) * nu)  # Eq. 24


def cone_points(s: Array, rng: np.random.Generator, count: int, offset: Array) -> Array:
    """Points on the nappe that contains rho*n, displaced along the surface normal."""
    rho = s[0]
    n, a, apex, nu, _ = cone_frame(s)
    side = np.sign((rho * n - apex) @ a)  # nappe of the base point
    half_angle = np.arcsin(abs(nu))
    e1 = np.cross(a, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    angle = rng.uniform(0.0, 2.0 * np.pi, count)
    slant = rng.uniform(1.0, 4.0, count)
    radial = np.cos(angle)[:, None] * e1 + np.sin(angle)[:, None] * e2
    on_surface = apex + slant[:, None] * (
        side * np.cos(half_angle) * a + np.sin(half_angle) * radial
    )
    normal = np.cos(half_angle) * radial - side * np.sin(half_angle) * a
    return on_surface + offset[:, None] * normal


# ------------------------------------------------------------------ torus ---
def torus_geometry(s: Array) -> tuple[Array, Array, Array, float, float]:
    """Centre, axis, n, major radius R and minor radius r from the paper's parameters."""
    rho, phi, theta, k, curv_s, sigma, tau = s
    n = unit_from_angles(phi, theta)
    a = unit_from_angles(sigma, tau)
    q = (rho + 1.0 / k) * n  # centre of the minor circle through rho*n
    m = (rho + 1.0 / curv_s) * n  # point of the axis on the normal line
    centre = m + ((q - m) @ a) * a
    major = abs(1.0 / k - 1.0 / curv_s) * float(np.linalg.norm(np.cross(n, a)))
    return centre, a, n, major, 1.0 / k


def torus_faithful(s: Array, p: Array, epsilon: float) -> Array:
    rho, phi, theta, k, curv_s, sigma, tau = s
    n = unit_from_angles(phi, theta)
    a = unit_from_angles(sigma, tau)
    p_hat = p - rho * n
    d0 = 0.5 * k * np.einsum("ij,ij->i", p_hat, p_hat) - p_hat @ n
    u = np.cross(p_hat - n / curv_s, a)
    n_cross_a = np.cross(n, a)
    bracket = epsilon * np.sign(k * k / curv_s - k) * np.linalg.norm(u, axis=1)
    bracket = bracket * np.linalg.norm(n_cross_a) + u @ n_cross_a
    return d0 - (k / curv_s - 1.0) * bracket  # Eqs. 28-29


def torus_true(s: Array, p: Array) -> Array:
    centre, a, _, major, minor = torus_geometry(s)
    q = p - centre
    axial = q @ a
    radial = np.linalg.norm(q - axial[:, None] * a, axis=1)
    return np.hypot(radial - major, axial) - minor


def torus_points(s: Array, rng: np.random.Generator, count: int, offset: Array) -> Array:
    centre, a, _, major, minor = torus_geometry(s)
    e1 = np.cross(a, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    u = rng.uniform(0.0, 2.0 * np.pi, count)
    v = rng.uniform(0.0, 2.0 * np.pi, count)
    radial = np.cos(u)[:, None] * e1 + np.sin(u)[:, None] * e2
    tube = np.cos(v)[:, None] * radial + np.sin(v)[:, None] * a
    return centre + major * radial + (minor + offset)[:, None] * tube


def lemon_true(s: Array, p: Array) -> Array:
    """Signed distance to the lemon (inner) sheet of a self-intersecting torus.

    Measured from the farthest point of the centre circle, which is the
    epsilon = -1 branch of the paper's torus distance (Sec. 5.4).
    """
    centre, a, _, major, minor = torus_geometry(s)
    q = p - centre
    axial = q @ a
    radial = np.linalg.norm(q - axial[:, None] * a, axis=1)
    return np.hypot(radial + major, axial) - minor


def lemon_points(s: Array, rng: np.random.Generator, count: int, offset: Array) -> Array:
    """Points on the lemon sheet: the shorter arcs of meridian circles that cross the axis."""
    centre, a, _, major, minor = torus_geometry(s)
    assert major < minor, "lemon sheet exists only when the major radius is below the minor radius"
    e1 = np.cross(a, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    u = rng.uniform(0.0, 2.0 * np.pi, count)
    v_max = np.arccos(major / minor)  # meridian arc on the far side of the axis
    v = np.pi + rng.uniform(-0.9 * v_max, 0.9 * v_max, count)
    radial = np.cos(u)[:, None] * e1 + np.sin(u)[:, None] * e2
    tube = np.cos(v)[:, None] * radial + np.sin(v)[:, None] * a
    return centre + major * radial + (minor + offset)[:, None] * tube


# ------------------------------------------------------------------ checks ---
def check_surface(
    name: str,
    s: Array,
    faithful: Callable[[Array, Array], Array],
    true: Callable[[Array, Array], Array],
    sampler: Callable[[Array, np.random.Generator, int, Array], Array],
    h_of: Callable[[Array, Array], Array] | None,
    rng: np.random.Generator,
) -> bool:
    count = 400
    on = sampler(s, rng, count, np.zeros(count))
    zero_faithful = float(np.max(np.abs(faithful(s, on))))
    zero_true = float(np.max(np.abs(true(s, on))))

    grad_f = numerical_gradient(lambda x: faithful(x, on), s)
    grad_t = numerical_gradient(lambda x: true(x, on), s)
    grad_gap = float(np.max(np.abs(grad_f - grad_t)))

    offset = rng.uniform(-0.05, 0.05, count)
    off = sampler(s, rng, count, offset)
    d = true(s, off)
    offset_gap = float(np.max(np.abs(d - offset)))
    if h_of is not None:
        identity_gap = float(np.max(np.abs(faithful(s, off) - (d + d * d / (2.0 * h_of(s, off))))))
    else:
        identity_gap = float("nan")

    ok = zero_faithful < 1e-9 and zero_true < 1e-9 and grad_gap < 1e-5 and offset_gap < 1e-9
    if h_of is not None:
        ok = ok and identity_gap < 1e-9
    print(
        f"{name:9s} | zero set: faithful {zero_faithful:.1e}, true {zero_true:.1e} | "
        f"gradient gap on surface {grad_gap:.1e} | sampler offset check {offset_gap:.1e} | "
        f"d~ = d + d^2/(2h) gap {identity_gap:.1e} | {'OK' if ok else 'FAIL'}"
    )
    return ok


def cone_h(s: Array, p: Array) -> Array:
    _, a, apex, nu, _ = cone_frame(s)
    return np.abs(((p - apex) @ a) * nu)


def check_limits(rng: np.random.Generator) -> bool:
    pts = rng.uniform(-2.0, 2.0, size=(300, 3))
    ok = True

    # Sphere and cylinder tend to the plane residual rho - <p, n> as k -> 0.
    rho, phi, theta, alpha = 0.3, 0.7, 1.1, 0.4
    n = unit_from_angles(phi, theta)
    plane = rho - pts @ n
    gap_sphere = float(
        np.max(np.abs(sphere_faithful(np.array([rho, phi, theta, 1e-12]), pts) - plane))
    )
    gap_cyl = float(
        np.max(np.abs(cylinder_faithful(np.array([rho, phi, theta, 1e-12, alpha]), pts) - plane))
    )
    print(
        f"limit k -> 0: sphere -> plane gap {gap_sphere:.1e}; cylinder -> plane gap {gap_cyl:.1e}"
    )
    ok = ok and gap_sphere < 1e-9 and gap_cyl < 1e-9

    # Cone with <n, a> = 0 equals the cylinder function.
    k = 0.25
    a = cylinder_axis(phi, theta, alpha)
    sigma = float(np.arctan2(a[1], a[0]))
    tau = float(np.arccos(np.clip(a[2], -1.0, 1.0)))
    cone_value = cone_faithful(np.array([rho, phi, theta, k, sigma, tau]), pts)
    cyl_value = cylinder_faithful(np.array([rho, phi, theta, k, alpha]), pts)
    gap_cone = float(np.max(np.abs(cone_value - cyl_value)))
    print(f"limit <n,a> = 0: cone -> cylinder gap {gap_cone:.1e}")
    ok = ok and gap_cone < 1e-9

    # Torus with k = s equals the sphere function (delta vanishes).
    s_torus = np.array([rho, phi, theta, k, k, 0.2, 0.9])
    gap_torus = float(
        np.max(np.abs(torus_faithful(s_torus, pts, 1.0) - sphere_faithful(s_torus[:4], pts)))
    )
    print(f"limit k = s: torus -> sphere gap {gap_torus:.1e}")
    ok = ok and gap_torus < 1e-9

    # Torus approaching a cylinder (s -> 0): accuracy degrades in floating point.
    for curv_s in (1e-3, 1e-5, 1e-7, 1e-9):
        s_t = np.array([0.0, 0.3, 1.2, 0.5, curv_s, 1.9, 0.6])
        major = torus_geometry(s_t)[3]
        h = 1.0 / s_t[3]
        near = rng.uniform(-1.0, 1.0, size=(200, 3))
        exact = torus_true(s_t, near)
        expected = exact + exact**2 / (2.0 * h)
        gap = float(np.max(np.abs(torus_faithful(s_t, near, 1.0) - expected)))
        print(
            f"torus near-cylinder s={curv_s:.0e}: major radius {major:.1e}, identity gap {gap:.1e}"
        )
    return ok


def check_torus_to_cone(rng: np.random.Generator) -> bool:
    """Paper Sec. 5.4: as k -> 0 (minor radius to infinity) the torus function
    yields the cone distance of Eq. 24 for one of the two sheets.

    In the cone parametrisation the curvature whose centre lies on the axis is
    called k; in the torus parametrisation that role is played by s.
    """
    s_curv, rho, phi, theta, sigma, tau = 0.25, 0.4, 0.7, 1.1, 2.0, 0.5
    cone = np.array([rho, phi, theta, s_curv, sigma, tau])
    pts = cone_points(cone, rng, 300, rng.uniform(-0.05, 0.05, 300))
    exact = cone_true(cone, pts)
    ok = False
    for k in (1e-3, 1e-5, 1e-7, 1e-9):
        for eps in (1.0, -1.0):
            for side in (1.0, -1.0):
                torus = np.array([rho, phi, theta, side * k, s_curv, sigma, tau])
                gap = float(np.max(np.abs(torus_faithful(torus, pts, eps) - exact)))
                if gap < 1e-6 and k <= 1e-7:
                    ok = True
                if k in (1e-3, 1e-9):
                    print(
                        f"limit k -> {'+' if side > 0 else '-'}0 (k={k:.0e}), epsilon={eps:+.0f}: "
                        f"torus vs exact cone distance gap {gap:.1e}"
                    )
    print(f"torus -> cone limit reproduced for at least one sheet: {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    rng = np.random.default_rng(20261214)
    results = [
        check_surface(
            "sphere",
            np.array([0.4, 0.7, 1.1, 0.25]),
            sphere_faithful,
            sphere_true,
            sphere_points,
            lambda s, p: np.full(len(p), 1.0 / s[3]),
            rng,
        ),
        check_surface(
            "cylinder",
            np.array([0.4, 0.7, 1.1, 0.25, 0.4]),
            cylinder_faithful,
            cylinder_true,
            cylinder_points,
            lambda s, p: np.full(len(p), 1.0 / s[3]),
            rng,
        ),
        check_surface(
            "cone",
            np.array([0.4, 0.7, 1.1, 0.25, 2.0, 0.5]),
            cone_faithful,
            cone_true,
            cone_points,
            cone_h,
            rng,
        ),
        check_surface(
            "torus",
            np.array([0.4, 0.7, 1.1, 0.8, 0.15, 2.0, 0.5]),
            lambda s, p: torus_faithful(s, p, 1.0),
            torus_true,
            torus_points,
            lambda s, p: np.full(len(p), 1.0 / s[3]),
            rng,
        ),
    ]
    # Lemon sheet: k < s puts rho*n beyond the axis, so the torus self-intersects
    # (major radius 0.75*|n x a| < minor radius 2) and the paper's selector
    # epsilon = sign(k (k - s)) = -1 applies (Sec. 6).
    results.append(
        check_surface(
            "lemon",
            np.array([0.4, 0.7, 1.1, 0.5, 0.8, 2.0, 0.5]),
            lambda s, p: torus_faithful(s, p, -1.0),
            lemon_true,
            lemon_points,
            lambda s, p: np.full(len(p), 1.0 / s[3]),
            rng,
        )
    )
    results.append(check_limits(rng))
    results.append(check_torus_to_cone(rng))
    print("ALL CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
