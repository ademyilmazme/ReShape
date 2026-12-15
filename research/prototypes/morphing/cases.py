"""Synthetic E8 cases: field families scaled to a part, node sets, hold-out split."""

from __future__ import annotations

import numpy as np
from rsbench.deform import (
    AxialElongation,
    BendingArc,
    CompositeField,
    DeformationField,
    LocalBump,
    RadialNonUniform,
    RigidMotion,
    Torsion,
    UniformExpansion,
)
from rsbench.occ_utils import bounding_box

FIELD_NAMES = (
    "rigid",
    "uniform_expansion",
    "axial_elongation",
    "bending",
    "torsion",
    "radial_nonuniform",
    "local_bump",
    "combined",
)


def make_field(name: str, shape, amplitude_mm: float, bump_point: np.ndarray | None = None):
    """Field of the given family with maximum displacement of about ``amplitude_mm``.

    Axis = longest bounding-box direction; reference sizes come from the bounding box.
    """
    lo, hi = bounding_box(shape)
    ext = hi - lo
    c = 0.5 * (lo + hi)
    ax_i = int(np.argmax(ext))
    axis = np.eye(3)[ax_i]
    perp = [i for i in range(3) if i != ax_i]
    bend = np.eye(3)[perp[0]]
    half = 0.5 * float(ext[ax_i])
    rref = 0.5 * float(max(ext[perp]))
    diag = float(np.linalg.norm(ext))
    A = float(amplitude_mm)
    if name == "rigid":
        return RigidMotion(A / (0.5 * diag), (1, 1, 1), c, A * np.array([0.6, 0.3, 0.1]) / 0.69)
    if name == "uniform_expansion":
        return UniformExpansion(A, 0.5 * diag, c)
    if name == "axial_elongation":
        return AxialElongation(A, half, 0.3, axis, c)
    if name == "bending":
        return BendingArc(A, half, axis, bend, c)
    if name == "torsion":
        return Torsion(A, rref, half, axis, c)
    if name == "radial_nonuniform":
        return RadialNonUniform(A, rref, 0.5, half, axis, c)
    if name == "local_bump":
        p = c if bump_point is None else bump_point
        return LocalBump(A, diag / 6.0, p, (0.0, 0.0, 1.0))
    if name == "combined":
        p = c if bump_point is None else bump_point
        return CompositeField(
            [
                UniformExpansion(0.5 * A, 0.5 * diag, c),
                BendingArc(0.5 * A, half, axis, bend, c),
                LocalBump(0.5 * A, diag / 6.0, p, (0.0, 0.0, 1.0)),
            ],
            name="combined",
        )
    raise ValueError(name)


def split_nodes(n: int, holdout: float = 0.2, seed: int = 0):
    """Random 80/20 split of node indices (train, holdout)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    k = int(round(holdout * n))
    return np.sort(perm[k:]), np.sort(perm[:k])


__all__ = ["FIELD_NAMES", "DeformationField", "make_field", "split_nodes"]


def make_nodes(shape, field, n_samples: int, deflection_mm: float, seed: int, tmp_csv):
    """Independent node set: vertices of a nominal tessellation (edges and boundaries) plus
    area-uniform exact surface samples (interiors). Exact displacements, no rounding."""
    from rsbench.deform import make_mode3_input

    a = make_mode3_input(
        shape, field, tmp_csv, source="tessellation", deflection_mm=deflection_mm, seed=seed
    )
    b = make_mode3_input(
        shape,
        field,
        tmp_csv,
        source="surface_sample",
        deflection_mm=max(deflection_mm, 0.5),
        n_samples=n_samples,
        seed=seed,
    )
    X = np.vstack([a.X_exact, b.X_exact])
    U = np.vstack([a.U_exact, b.U_exact])
    return X, U
