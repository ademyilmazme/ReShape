"""Displacement preservation (02 section 9.5).

Nominal points ``X`` with outward nominal unit normals ``N0`` are moved by a true
displacement ``U`` to ``X + U``. A prediction is either a deformed *surface* (shape or
mesh) or the predicted positions of the same material points.

Quantities (per point, then summarised):

- ``u_n = U . N0`` and ``u_t = U - u_n N0``: physical normal / tangential deformation;
- ``e``: reconstruction error, distance from the true deformed point ``X + U`` to the
  predicted surface;
- ``d``: represented normal deformation, the offset of the predicted surface from the
  nominal surface along ``N0``. First order: ``d = -s(X)`` where ``s`` is the signed
  distance (positive outside) of the nominal point ``X`` to the predicted surface.
  Valid for ``|U|`` small against the radii of curvature (error of second order);
- ``l = u_n - d``: lost normal deformation (equals the signed reconstruction error
  at ``X + U`` to first order);
- preservation ``P = 1 - max|l| / max|u_n|`` (None where ``max|u_n| = 0``); the
  aggregate ratio hides losses, so ``max|l|`` is reported in millimetres too;
- correspondence error ``|x_pred(X) - (X + U)|`` for predicted material-point
  positions, split into normal and tangential parts with respect to ``N0``.

The tangential part ``u_t`` cannot be seen by any surface; it is only checked through
predicted point positions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .distance import distance_to, one_sided_stats


@dataclass
class DisplacementReport:
    n: int
    max_abs_u_n: float
    max_abs_u_t: float
    max_abs_u: float
    # surface prediction (None when only positions were given)
    reconstruction_error: dict | None = None  # DistanceStats of |e|
    represented_normal_deformation_max: float | None = None
    lost_normal_deformation_max: float | None = None
    lost_normal_deformation_rms: float | None = None
    preservation_ratio: float | None = None
    # point-position prediction
    correspondence_error: dict | None = None
    correspondence_normal_max: float | None = None
    correspondence_tangential_max: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decompose(U: np.ndarray, N0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal scalar ``u_n`` and tangential vector ``u_t`` of a displacement."""
    u_n = np.einsum("ij,ij->i", U, N0)
    return u_n, U - u_n[:, None] * N0


def displacement_preservation(
    X: np.ndarray,
    N0: np.ndarray,
    U: np.ndarray,
    *,
    predicted_surface: Any | None = None,
    predicted_positions: np.ndarray | None = None,
) -> DisplacementReport:
    """Compute the quantities listed in the module doc for one prediction."""
    X = np.asarray(X, dtype=np.float64)
    N0 = np.asarray(N0, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    if not (X.shape == N0.shape == U.shape and X.ndim == 2 and X.shape[1] == 3):
        raise ValueError("X, N0 and U must all have shape (n, 3)")
    if predicted_surface is None and predicted_positions is None:
        raise ValueError("give a predicted surface or predicted positions")
    u_n, u_t = decompose(U, N0)
    rep = DisplacementReport(
        n=len(X),
        max_abs_u_n=float(np.abs(u_n).max()),
        max_abs_u_t=float(np.linalg.norm(u_t, axis=1).max()),
        max_abs_u=float(np.linalg.norm(U, axis=1).max()),
    )
    if predicted_surface is not None:
        e_signed, _ = distance_to(X + U, predicted_surface, signed=True)
        s_nominal, _ = distance_to(X, predicted_surface, signed=True)
        d = -s_nominal
        lost = u_n - d
        rep.reconstruction_error = one_sided_stats(e_signed).to_dict()
        rep.represented_normal_deformation_max = float(np.abs(d).max())
        rep.lost_normal_deformation_max = float(np.abs(lost).max())
        rep.lost_normal_deformation_rms = float(np.sqrt(np.mean(lost**2)))
        if rep.max_abs_u_n > 0:
            rep.preservation_ratio = 1.0 - rep.lost_normal_deformation_max / rep.max_abs_u_n
    if predicted_positions is not None:
        P = np.asarray(predicted_positions, dtype=np.float64)
        if P.shape != X.shape:
            raise ValueError("predicted_positions must match X")
        diff = P - (X + U)
        rep.correspondence_error = one_sided_stats(np.linalg.norm(diff, axis=1)).to_dict()
        dn, dt = decompose(diff, N0)
        rep.correspondence_normal_max = float(np.abs(dn).max())
        rep.correspondence_tangential_max = float(np.linalg.norm(dt, axis=1).max())
    return rep
