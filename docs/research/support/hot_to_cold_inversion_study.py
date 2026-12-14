"""Why reversing displacement vectors does not solve hot-to-cold in general.

Research support script for Phase 1B. It is not production code and not a
finite element analysis: it uses closed-form idealisations whose exact
inverse is known, to show the size of the error made by naive reversal.

Definitions. The analysis of an unloaded body with geometry A gives
displacements u^A, so a point X of A moves to X + u^A(X) under operating
loads (cold-to-hot is this forward map, a purely geometric morph once u^A is
known). Hot-to-cold asks for the cold geometry X* such that

    X* + u^{X*}(X*) = x_hot.

The field depends on the unknown geometry X* (stiffness, centrifugal load,
temperature field, contact). Three ways to answer:

  naive reversal   analyse the HOT shape as if it were unloaded, then
                   X = x_hot - u^{hot}(x_hot)  (one analysis);
  fixed point      X_{k+1} = x_hot - u^{X_k}(X_k), one analysis per
                   iteration (the CAE loop of hot-to-cold tools);
  exact            the closed-form inverse of the idealisation.

Cases (titanium alloy numbers, E = 113.8 GPa, rho = 4430 kg/m^3,
alpha = 9.4e-6 1/K):

  free thermal expansion   u = alpha dT X, dT = 400 K
  rotating thin ring       u_r = rho w^2 R^3 / E (hoop stress rho w^2 R^2),
                           R_hot = 300 mm, w = 1000 rad/s
  ring, thermal + rotation both of the above
  untwist                  rigid rotation by theta about the radial axis, a
                           point at 100 mm from that axis (blade-like)

Run in the activated environment from the repository root:

    python docs/research/support/hot_to_cold_inversion_study.py
"""

from __future__ import annotations

import math

E, RHO, ALPHA = 113.8e3, 4.43e-9, 9.4e-6  # N/mm^2, t/mm^3 (N s^2/mm^4), 1/K
DT, OMEGA = 400.0, 1000.0  # K, rad/s
TOL = 1e-9  # mm, convergence of the fixed point


def radial_ring(r: float, thermal: bool, centrifugal: bool) -> float:
    """Radial displacement of a free thin ring of radius r (mm)."""
    u = 0.0
    if thermal:
        u += ALPHA * DT * r
    if centrifugal:
        u += RHO * OMEGA**2 * r**3 / E
    return u


def solve_ring(r_hot: float, thermal: bool, centrifugal: bool) -> dict[str, float]:
    u_hot = radial_ring(r_hot, thermal, centrifugal)
    naive = r_hot - u_hot
    # exact: r + u(r) = r_hot, monotone in r -> bisection to machine precision
    lo, hi = 0.5 * r_hot, r_hot
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid + radial_ring(mid, thermal, centrifugal) > r_hot:
            hi = mid
        else:
            lo = mid
    exact = 0.5 * (lo + hi)
    x, k = naive, 1  # the naive answer is the first fixed-point iterate
    while abs(x - exact) > TOL and k < 100:
        x = r_hot - radial_ring(x, thermal, centrifugal)
        k += 1
    return {"u": u_hot, "naive_err": naive - exact, "analyses": k, "exact": exact}


def solve_rotation(theta_deg: float, r: float) -> dict[str, float]:
    """Hot point = rotation of the cold point; naive reversal subtracts u."""
    t = math.radians(theta_deg)
    x_hot = (r * math.cos(t), r * math.sin(t))  # cold point at (r, 0) rotated
    # analysing the hot shape gives u^{hot}(x) = (Q - I) x (rigid untwist)
    qx = (
        x_hot[0] * math.cos(t) - x_hot[1] * math.sin(t),
        x_hot[0] * math.sin(t) + x_hot[1] * math.cos(t),
    )
    naive = (2 * x_hot[0] - qx[0], 2 * x_hot[1] - qx[1])
    err = math.hypot(naive[0] - r, naive[1])
    return {"u": 2 * r * math.sin(t / 2), "naive_err": err}


def main() -> int:
    print("Hot-to-cold by naive reversal vs fixed point vs exact (closed-form idealisations)\n")
    head = (
        f"{'case':34s} {'max |u| [mm]':>12s} {'naive error [mm]':>17s} {'analyses to 1e-9 mm':>20s}"
    )
    print(head)
    print("-" * len(head))
    for name, th, ce in (
        ("ring R=300, thermal 400 K", True, False),
        ("ring R=300, rotation 1000 rad/s", False, True),
        ("ring R=300, thermal + rotation", True, True),
    ):
        r = solve_ring(300.0, th, ce)
        print(f"{name:34s} {r['u']:12.4f} {r['naive_err']:17.2e} {r['analyses']:20d}")
    for theta in (1.0, 2.0, 5.0):
        r = solve_rotation(theta, 100.0)
        name = f"untwist {theta:g} deg, r=100"
        print(f"{name:34s} {r['u']:12.4f} {r['naive_err']:17.2e} {'n/a':>20s}")
    print(
        "\nNaive error of free thermal expansion: exact eps^2 R/(1+eps) with eps = alpha dT = "
        f"{ALPHA * DT:.2e}: {(ALPHA * DT) ** 2 * 300 / (1 + ALPHA * DT):.2e} mm"
    )
    print("Naive error of a rigid rotation: 2(1 - cos theta) r (radial), second order in theta.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
