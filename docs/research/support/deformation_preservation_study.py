"""How much of an FEA-type deformation does an analytic fit absorb?

Research support script for Phase 1. It is not production code. It applies
three smooth deformation modes of known amplitude A to the exact vertices of a
cylinder (R = 10, L = 60), refits a cylinder by orthogonal-distance least
squares, and reports how much of the deformation survives as fit residual.

- uniform radial expansion  u_r = A                  (stays a cylinder)
- ovalisation               u_r = A cos(2 theta)     (cross-section mode)
- bending                   u_x = A (2 z / L)^2      (beam bending, parabola)

If the residual left by the best analytic fit is below the reconstruction
tolerance, an analytic face "erases" that deformation. The results show which
modes an analytic face absorbs completely, which it keeps as residual, and
how the residual compares with the amplitude. They support the As-Is versus
Design Intent decision rule in docs/research/09_deformed_geometry_reconstruction.md.

Run in the activated environment from the repository root:

    python docs/research/support/deformation_absorption_study.py
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

RADIUS, LENGTH = 10.0, 60.0


def cylinder_vertices(
    n_theta: int = 72, n_z: int = 61
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    z = np.linspace(-LENGTH / 2, LENGTH / 2, n_z)
    tt, zz = np.meshgrid(theta, z)
    return tt.ravel(), zz.ravel(), np.ones(tt.size)


def deform(theta, z, mode: str, amplitude: float) -> np.ndarray:
    r = RADIUS + (amplitude if mode == "uniform expansion" else 0.0)
    if mode == "ovalisation":
        r = RADIUS + amplitude * np.cos(2.0 * theta)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    if mode == "bending":
        x = x + amplitude * (2.0 * z / LENGTH) ** 2
    return np.column_stack([x, y, z])


def fit_cylinder(points: np.ndarray) -> tuple[float, np.ndarray]:
    def unpack(v):
        axis = np.array(
            [math.sin(v[3]) * math.cos(v[4]), math.sin(v[3]) * math.sin(v[4]), math.cos(v[3])]
        )
        return v[:3], axis, v[5]

    def residuals(v):
        p0, axis, radius = unpack(v)
        return np.linalg.norm(np.cross(points - p0, axis), axis=1) - radius

    start = np.array([0.1, -0.1, 0.0, 0.02, 0.3, RADIUS * 1.05])
    result = least_squares(residuals, start, method="lm", xtol=1e-14, ftol=1e-14)
    return float(result.x[5]), residuals(result.x)


def main() -> int:
    theta, z, _ = cylinder_vertices()
    print(f"Cylinder R={RADIUS:g} mm, L={LENGTH:g} mm, {theta.size} exact vertices\n")
    print(
        f"{'mode':18s} {'A [mm]':>8s} {'fitted R':>10s} {'max |res|':>10s} "
        f"{'rms res':>10s} {'max|res| / A':>13s}"
    )
    for mode in ("uniform expansion", "ovalisation", "bending"):
        for amplitude in (0.001, 0.01, 0.1, 0.5):
            radius, res = fit_cylinder(deform(theta, z, mode, amplitude))
            peak = float(np.max(np.abs(res)))
            rms = float(np.sqrt(np.mean(res**2)))
            print(
                f"{mode:18s} {amplitude:8.3f} {radius:10.5f} {peak:10.2e} {rms:10.2e} "
                f"{peak / amplitude:13.3f}"
            )
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
