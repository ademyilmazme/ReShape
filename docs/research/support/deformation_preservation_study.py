"""Does an analytic cylinder face preserve a deformation, and how much of it?

Research support script for Phase 1B (it replaces the Phase 1 "absorption"
study, whose interpretation is corrected in
docs/research/17_supplementary_review_and_scientific_audit.md). It is not
production code.

Setting. A nominal cylinder S0 (radius R0 = 10 mm, length L = 60 mm, axis z)
is deformed by a known displacement field u(x0). The deformed surface is
S_def = {x0 + u(x0)}. A cylinder S_rec is then reconstructed from the deformed
vertices with one of three strategies:

  free       radius, axis direction and axis position fitted (orthogonal
             least squares on the deformed vertices);
  nominal-R  radius fixed at R0, axis fitted (what snapping the radius to a
             nominal or standard value does);
  nominal    all parameters fixed at the nominal values (what constraining the
             face to its nominal CAD parameters does).

Five quantities are kept apart, all in mm, maxima over the evaluation points:

  physical deformation  |u| and its normal part u.n0 relative to the NOMINAL
                        surface (what happened to the part);
  tangential part       |u - (u.n0) n0|; it moves material along the surface
                        and does not change the surface itself, so no surface
                        fit can see it (it shows only at face boundaries);
  fit residual          distances from the deformed FITTING vertices to S_rec;
  reconstruction error  distances from DEFORMED evaluation points (denser than
                        the fitting vertices) to S_rec, i.e. relative to the
                        deformed geometry;
  lost deformation      the part of the normal deformation that S_rec does not
                        represent. To first order in u it equals the signed
                        reconstruction error, so the represented part is
                        (u.n0) - (signed reconstruction error).

Preservation P = 1 - max|lost| / max|u.n0| (1: fully preserved, 0: fully
lost). A zero fit residual means P = 1 for the observable (normal) part: the
deformation is carried by the fitted parameters, not erased.

Run in the activated environment from the repository root:

    python docs/research/support/deformation_preservation_study.py
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

R0, LENGTH, NU = 10.0, 60.0, 0.3
AMPLITUDE = 0.1  # mm; the response is linear in A for small A (checked below)


def grid(n_theta: int, n_z: int) -> tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    z = np.linspace(-LENGTH / 2, LENGTH / 2, n_z)
    tt, zz = np.meshgrid(theta, z)
    return tt.ravel(), zz.ravel()


def nominal(theta: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n0 = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    return R0 * n0 + np.column_stack([0 * theta, 0 * theta, z]), n0


def rotation_x(alpha: float) -> np.ndarray:
    c, s = math.cos(alpha), math.sin(alpha)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def displacement(mode: str, theta, z, x0, n0, a: float) -> np.ndarray:
    """Displacement field u(x0) of maximum amplitude about a (mm)."""
    zeros = np.zeros_like(theta)
    radial = lambda ur: ur[:, None] * n0  # noqa: E731
    if mode == "rigid translation (normal to axis)":
        return np.tile([a, 0.5 * a, 0.0], (theta.size, 1))
    if mode == "rigid translation (along axis)":
        return np.tile([0.0, 0.0, a], (theta.size, 1))
    if mode == "rigid rotation (about x)":
        return x0 @ rotation_x(2.0 * a / LENGTH).T - x0
    if mode == "uniform expansion":
        return radial(np.full_like(theta, a))
    if mode == "axial elongation (Poisson 0.3)":
        strain = 2.0 * a / LENGTH  # end faces move by +-a
        return radial(np.full_like(theta, -NU * strain * R0)) + np.column_stack(
            [zeros, zeros, strain * z]
        )
    if mode == "ovalisation":
        return radial(a * np.cos(2.0 * theta))
    if mode == "bending (parabolic)":
        return np.column_stack([a * (2.0 * z / LENGTH) ** 2, zeros, zeros])
    if mode == "local bump (w = 5 mm)":
        s = R0 * np.angle(np.exp(1j * theta))  # arc length from theta = 0
        return radial(a * np.exp(-(s**2 + z**2) / (2.0 * 5.0**2)))
    if mode == "combined":
        return (
            displacement("rigid translation (normal to axis)", theta, z, x0, n0, a)
            + displacement("rigid rotation (about x)", theta, z, x0, n0, a)
            + displacement("uniform expansion", theta, z, x0, n0, a)
            + displacement("ovalisation", theta, z, x0, n0, 0.3 * a)
            + displacement("bending (parabolic)", theta, z, x0, n0, 0.5 * a)
            + displacement("local bump (w = 5 mm)", theta, z, x0, n0, 0.5 * a)
        )
    raise ValueError(mode)


MODES = (
    "rigid translation (normal to axis)",
    "rigid translation (along axis)",
    "rigid rotation (about x)",
    "uniform expansion",
    "axial elongation (Poisson 0.3)",
    "ovalisation",
    "bending (parabolic)",
    "local bump (w = 5 mm)",
    "combined",
)


def axis_from(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Axis point in the plane z = 0 (2 parameters) and direction (2 angles)."""
    direction = np.array(
        [math.sin(v[2]) * math.cos(v[3]), math.sin(v[2]) * math.sin(v[3]), math.cos(v[2])]
    )
    return np.array([v[0], v[1], 0.0]), direction


def signed_distance(points: np.ndarray, point, direction, radius: float) -> np.ndarray:
    return np.linalg.norm(np.cross(points - point, direction), axis=1) - radius


def reconstruct(points: np.ndarray, strategy: str) -> tuple[np.ndarray, np.ndarray, float]:
    if strategy == "nominal":
        return np.zeros(3), np.array([0.0, 0.0, 1.0]), R0
    start = np.array([0.0, 0.0, 1e-3, 0.0])
    if strategy == "free":
        start = np.append(start, R0)

    def residuals(v):
        point, direction = axis_from(v)
        radius = v[4] if strategy == "free" else R0
        return signed_distance(points, point, direction, radius)

    fit = least_squares(residuals, start, method="lm", xtol=1e-15, ftol=1e-15)
    point, direction = axis_from(fit.x)
    return point, direction, float(fit.x[4]) if strategy == "free" else R0


def evaluate(mode: str, strategy: str, a: float) -> dict[str, float]:
    tf, zf = grid(72, 61)  # fitting vertices (exact samples of S_def)
    te, ze = grid(720, 601)  # evaluation points (dense samples of S_def)
    xf0, nf0 = nominal(tf, zf)
    xe0, ne0 = nominal(te, ze)
    fit_pts = xf0 + displacement(mode, tf, zf, xf0, nf0, a)
    u = displacement(mode, te, ze, xe0, ne0, a)
    point, direction, radius = reconstruct(fit_pts, strategy)
    un = np.einsum("ij,ij->i", u, ne0)
    ut = u - un[:, None] * ne0
    lost = signed_distance(xe0 + u, point, direction, radius)
    residual = signed_distance(fit_pts, point, direction, radius)
    max_un = float(np.max(np.abs(un)))
    return {
        "|u|": float(np.max(np.linalg.norm(u, axis=1))),
        "|u.n0|": max_un,
        "|u_t|": float(np.max(np.linalg.norm(ut, axis=1))),
        "R_rec": radius,
        "fit res": float(np.max(np.abs(residual))),
        "rec err": float(np.max(np.abs(lost))),
        "P": 1.0 - float(np.max(np.abs(lost))) / max_un if max_un > 1e-12 else math.nan,
    }


def main() -> int:
    print(f"Nominal cylinder R0 = {R0:g} mm, L = {LENGTH:g} mm; amplitude A = {AMPLITUDE} mm")
    print("fitting vertices 72 x 61 (exact), evaluation points 720 x 601\n")
    head = (
        f"{'mode':36s} {'strategy':9s} {'max|u|':>8s} {'max|u.n0|':>9s} {'max|u_t|':>8s} "
        f"{'R_rec':>9s} {'fit res':>8s} {'rec err':>8s} {'P':>6s}"
    )
    print(head)
    print("-" * len(head))
    for mode in MODES:
        for strategy in ("free", "nominal-R", "nominal"):
            r = evaluate(mode, strategy, AMPLITUDE)
            p = "  n/a" if math.isnan(r["P"]) else f"{round(r['P'], 3) + 0.0:6.3f}"
            print(
                f"{mode:36s} {strategy:9s} {r['|u|']:8.4f} {r['|u.n0|']:9.4f} {r['|u_t|']:8.4f} "
                f"{r['R_rec']:9.5f} {r['fit res']:8.1e} {r['rec err']:8.1e} {p}"
            )
        print()
    print("Linearity check (free fit): rec err / max|u.n0| for three amplitudes")
    for mode in ("ovalisation", "bending (parabolic)", "local bump (w = 5 mm)", "combined"):
        ratios = []
        for a in (0.01, 0.1, 1.0):
            r = evaluate(mode, "free", a)
            ratios.append(f"{r['rec err'] / r['|u.n0|']:.4f}")
        print(f"  {mode:36s} A = 0.01, 0.1, 1.0 mm: {', '.join(ratios)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
