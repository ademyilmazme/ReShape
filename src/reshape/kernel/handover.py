"""A solid handed over to another CAD system, and what its body there is measured by (report 40).

A CAD system's own checks do not say whether the body it made of a STEP file is this solid: Siemens
NX called a wing without its wall valid. So beside the STEP files, in the order in which they are to
be tried, the hand-over holds numbers of the solid and points on its faces and edges, all taken
from the solid itself and not from the files; the other system measures its body by them. The way
back is ``HandOver.off``: points the system took from its body, measured against the solid. Nothing
here knows which system it is."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import InputError, KernelError
from .exchange import halved, within_radius
from .facepoints import solid_points
from .io import read_step, write_step
from .queries import (
    BRepDistance,
    area,
    bounding_box,
    edge_length,
    max_entity_tolerance,
    volume,
)
from .shapes import ShapeHandle

ACCURACIES = (1e-9, 1e-6)  # of the integrals: what they differ by is what they leave open


@dataclass(frozen=True, slots=True, eq=False)
class HandOver:
    files: tuple[tuple[str, str], ...]  # (form, file name) in the order to try them
    reference: dict[str, Any]  # numbers of the solid, and the names of the files with its points
    solid: ShapeHandle

    def off(self, points: Sequence[Sequence[float]], limit_mm: float) -> dict[str, Any]:
        """How far ``points`` of the other system's body lie from the faces of this solid."""
        at = np.array(points, float).reshape(-1, 3)
        if not len(at):
            return {"n": 0}
        d = BRepDistance(self.solid).distance(at).distance
        k = int(d.argmax())
        return {"n": len(at), "max_mm": float(d[k]), "mean_mm": float(d.mean()),
                "over_limit": int((d > limit_mm).sum()), "limit_mm": limit_mm,
                "at": [round(float(c), 4) for c in at[k]]}  # fmt: skip


def _write_points(path: Path, points: np.ndarray, rng) -> None:
    """One per line, in random order: whoever has time for some of them only has seen it all."""
    rows = rng.permutation(points).tolist()
    path.write_text("".join(f"{x:.9f} {y:.9f} {z:.9f}\n" for x, y, z in rows), encoding="ascii")


def hand_over(
    step: str | Path, folder: str | Path, *, max_radius_mm: float = math.inf, n_points: int = 2000
) -> HandOver:
    """The solid of ``step`` as files in ``folder``: ``solid.step``, without circles larger than
    ``max_radius_mm``; ``halved.step``, for a system that takes a closed face wrongly;
    ``points.txt`` and ``edge_points.txt``. Raises ``InputError`` if there is no solid."""
    out, solid, rng = Path(folder), read_step(step).handle, np.random.default_rng(0)
    count = solid.index.counts
    if not count["solids"]:
        raise InputError.create("INPUT.NO_SHAPE", f"{Path(step).name} holds no solid")
    drawn, box = solid_points(solid, n_points, least=2), bounding_box(solid)
    reference: dict[str, Any] = {
        "solids": count["solids"], "faces": count["faces"], "edges": count["edges"],
        "low": [float(x) for x in box.lo], "high": [float(x) for x in box.hi],
        "edge_length": edge_length(solid), "tolerance_mm": max_entity_tolerance(solid),
        "faces_without_points": len(drawn.bare),
        "points": "points.txt", "edge_points": "edge_points.txt",
    }  # fmt: skip
    for name, integral in (("volume", volume), ("area", area)):
        fine, coarse = (integral(solid, eps) for eps in ACCURACIES)
        reference |= {name: fine, f"{name}_error": abs(fine - coarse)}
    _write_points(out / "points.txt", drawn.points, rng)
    _write_points(out / "edge_points.txt", drawn.edge_points, rng)
    shape = within_radius(solid.shape, max_radius_mm)
    write_step(shape, out / "solid.step")
    files = [("solid", "solid.step")]
    try:
        write_step(halved(shape), out / "halved.step")
        files.append(("halved", "halved.step"))
    except KernelError:  # only the second choice
        pass
    return HandOver(tuple(files), reference, solid)


__all__ = ["HandOver", "hand_over"]
