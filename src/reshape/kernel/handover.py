"""A solid handed over to another CAD system, and what its body there is measured by (report 40).

A CAD system's own checks do not say whether the body it made of a STEP file is this solid: Siemens
NX called a wing without its wall valid. So beside the STEP files, in the order in which they are to
be tried, the hand-over holds numbers of the solid and points on its faces and edges, all taken
from the solid itself and not from the files; the other system measures its body by them. The way
back is ``HandOver.off``: points the system took from its body, measured against the solid. Nothing
here knows which system it is."""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from OCC.Core.TopoDS import TopoDS_Shape

from ..core.errors import InputError, KernelError
from .exchange import halved, turned, within_radius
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
from .tessellate import tessellate

ACCURACIES = (1e-9, 1e-6)  # of the integrals: what they differ by is what they leave open
FLAT = 5e-3  # of the thickness: how far off the triangles may lie that check the integrals
FLAT_MM, FLAT_RAD = 0.005, 0.35  # no finer than this
FLAT_AREA = 0.01  # of the area: what triangles of ``FLAT_RAD`` may miss of it
CLOSED = 1e-9  # of the area: the sum of the triangles' area vectors, if they close
UNUSABLE = (KernelError, RuntimeError, TypeError, ValueError)  # of one form: the others are left
FILES = ("solid.step", "turned.step", "halved.step", "points.txt", "edge_points.txt")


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


def _numbers(solid: ShapeHandle) -> dict[str, float]:
    """Volume and area, each with what is open about it: what its two accuracies differ by, and what
    a triangulation differs by beyond what triangles can say. Integrals have been wrong by a
    third without a word; then the number must not condemn the other system's body. Triangles that
    do not close say nothing: the kernel's own covered two cones of a bent shaft three times."""
    out = {}
    for name, integral in (("volume", volume), ("area", area)):
        fine, coarse = (integral(solid, eps) for eps in ACCURACIES)
        out |= {name: fine, f"{name}_error": abs(fine - coarse)}
    flat = max(FLAT_MM, FLAT * abs(out["volume"]) / max(out["area"], 1e-300))
    try:
        mesh = tessellate(solid, flat, FLAT_RAD)
    except KernelError:
        return out
    a, b, c = (mesh.vertices[mesh.triangles[:, k]] - mesh.vertices[0] for k in range(3))
    across = np.cross(b - a, c - a)
    size = float(np.linalg.norm(across, axis=1).sum()) / 2.0
    held = float(np.einsum("ij,ij->", a, across)) / 6.0
    if np.linalg.norm(across.sum(axis=0)) > CLOSED * size:
        return out
    for name, by_mesh, open_ in (("volume", held, flat * out["area"]),
                                 ("area", size, FLAT_AREA * out["area"])):  # fmt: skip
        off = abs(by_mesh - out[name])
        if off > open_:
            out[f"{name}_error"] = max(out[f"{name}_error"], off)
    return out


def hand_over(
    step: str | Path, folder: str | Path, *, max_radius_mm: float = math.inf, n_points: int = 2000
) -> HandOver:
    """The solid of ``step`` as files in ``folder``: ``solid.step``, without circles larger than
    ``max_radius_mm``; ``turned.step`` if there are tori, and ``halved.step``, for a system that
    takes those or a closed face wrongly (``exchange``); ``points.txt`` and ``edge_points.txt``.
    The folder is made if it is not there. Raises ``InputError`` if there is no solid, or if
    ``step`` itself is one of these files."""
    out, rng = Path(folder), np.random.default_rng(0)
    here = [out / name for name in FILES if (out / name).is_file()]
    if Path(step).is_file() and any(p.samefile(step) for p in here):
        raise InputError.create("INPUT.WRITE_FAILED", f"{Path(step).name} would be written over: "
                                "another folder is needed")  # fmt: skip
    solid = read_step(step).handle
    count = solid.index.counts
    if not count["solids"]:
        raise InputError.create("INPUT.NO_SHAPE", f"{Path(step).name} holds no solid")
    out.mkdir(parents=True, exist_ok=True)
    drawn, box = solid_points(solid, n_points, least=2), bounding_box(solid)
    reference: dict[str, Any] = {
        "solids": count["solids"], "faces": count["faces"], "edges": count["edges"],
        "low": [float(x) for x in box.lo], "high": [float(x) for x in box.hi],
        "edge_length": edge_length(solid), "tolerance_mm": max_entity_tolerance(solid),
        "faces_without_points": len(drawn.bare),
        "points": "points.txt", "edge_points": "edge_points.txt",
    }  # fmt: skip
    reference |= _numbers(solid)
    _write_points(out / "points.txt", drawn.points, rng)
    _write_points(out / "edge_points.txt", drawn.edge_points, rng)
    shape, files = solid.shape, []

    def form(name: str, make: Callable[[TopoDS_Shape], TopoDS_Shape]) -> None:
        nonlocal shape
        try:
            made = make(shape)
            if files and made is shape:
                return
            write_step(made, out / f"{name}.step")
        except UNUSABLE:
            return
        shape = made
        files.append((name, f"{name}.step"))

    form("solid", lambda s: within_radius(s, max_radius_mm))
    if not files:  # what cannot be put into a better form is handed over as it came
        shutil.copyfile(step, out / "solid.step")
        files.append(("solid", "solid.step"))
    form("turned", turned)
    form("halved", halved)
    return HandOver(tuple(files), reference, solid)


__all__ = ["HandOver", "hand_over"]
