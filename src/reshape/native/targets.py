"""The cold shape that a feature history is edited towards (report 43, sections 5 and 8).

It is a finished Mode 3 result and nothing else: the reference and the nodes are only taken when
their checksums are those of its report, and nothing in its folder is ever written. The faces of
the result are those of the reference, number by number, so that a face of the native part, bound
to the reference, is bound to its place in the cold shape as well."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import InputError
from ..core.files import sha256_file
from ..kernel import BRepDistance, ShapeHandle, bounding_box, read_brep, read_step
from ..kernel.facepoints import solid_points
from ..kernel.preflight import join_open_edges
from ..morph.nodal_io import read_nodal_file

STAGE = "native_target"
USABLE = ("success", "success_with_warnings")
MOST_NODES = 20000  # judged one by one; of a larger set an even choice


@dataclass(frozen=True, slots=True, eq=False)
class Target:
    """``shape``: the cold solid; ``nodes``: where the field puts the feet of its nodes, what Mode 3
    was judged by; ``node_face``: the face each foot lies in, -1 on a boundary; ``node_miss``: how
    far the cold solid is from them. ``size_mm``: the diagonal of the part, ``moved_mm``: the
    largest displacement."""

    folder: Path
    report: Mapping[str, Any]
    reference: ShapeHandle
    shape: ShapeHandle
    nodes: np.ndarray
    node_face: np.ndarray
    node_miss: np.ndarray
    n_nodes: int
    size_mm: float
    moved_mm: float
    checksums: Mapping[str, str] = field(default_factory=dict)

    @property
    def n_faces(self) -> int:
        return len(self.reference.index.faces)

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.report["status"], "checksums": dict(self.checksums),
            "faces": self.n_faces, "nodes": self.n_nodes, "nodes_judged": len(self.nodes),
            "node_error_mm": float(self.node_miss.max(initial=0.0)),
            "size_mm": self.size_mm, "largest_displacement_mm": self.moved_mm,
            "warnings": [i["message"] for i in self.report.get("issues", ())
                         if i.get("severity") in ("warning", "error")],
        }  # fmt: skip


def _refuse(code: str, message: str) -> InputError:
    return InputError.create(code, message, stage=STAGE)


def _file_of(folder: Path, name: str) -> Path | None:
    return next((p for p in (folder / "outputs" / name, folder / name) if p.is_file()), None)


def _same_file(path: Path, inputs: list[Mapping[str, Any]], what: str) -> str:
    if not path.is_file():
        raise _refuse("INPUT.FILE_NOT_FOUND", f"there is no file {path.name}")
    digest = sha256_file(path)
    if digest not in {i.get("sha256") for i in inputs}:
        said = f"{path.name} is not the {what} that the Mode 3 result was made from"
        raise _refuse("INPUT.OTHER_FILE", said)
    return digest


def load_target(folder: str | Path, reference: str | Path, nodes: str | Path) -> Target:
    """Read a finished Mode 3 result with the reference and the nodes that it was made from."""
    folder, reference, nodes = Path(folder), Path(reference), Path(nodes)
    report_file = folder / "report.json"
    if not report_file.is_file():
        raise _refuse("INPUT.NOT_A_MODE3_RESULT", f"there is no report.json in {folder.name}")
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise _refuse("INPUT.NOT_A_MODE3_RESULT", f"report.json cannot be read ({exc})") from exc
    if report.get("mode") != "mode3" or report.get("status") not in USABLE:
        said = f"the run was {report.get('mode')} and ended with {report.get('status')}"
        raise _refuse("INPUT.NOT_A_MODE3_RESULT", said)
    step, brep = _file_of(folder, "result.step"), _file_of(folder, "result.brep")
    if step is None:
        raise _refuse("INPUT.NOT_A_MODE3_RESULT", f"there is no result.step in {folder.name}")
    sums = {"reference": _same_file(reference, report["inputs"], "reference"),
            "nodes": _same_file(nodes, report["inputs"], "node file"),
            "result.step": sha256_file(step)}  # fmt: skip
    stated = (report.get("sections", {}).get("roundtrip") or {}).get("sha256")
    if stated and stated != sums["result.step"]:
        raise _refuse("INPUT.OTHER_FILE", "result.step is not the file that its report describes")
    hot, _ = join_open_edges(read_step(reference).handle,
                             lambda: read_step(reference, repair_solids=False).handle)  # fmt: skip
    cold = read_brep(brep) if brep is not None else read_step(step).handle
    if len(cold.index.faces) != len(hot.index.faces):
        raise _refuse("INPUT.NOT_A_MODE3_RESULT",
                      f"the result has {len(cold.index.faces)} faces, the reference "
                      f"{len(hot.index.faces)}")  # fmt: skip
    chosen = report["configuration"]["values"]
    given = read_nodal_file(nodes, semantics=chosen.get("semantics", "unknown"),
                            direction=chosen.get("direction", "unspecified"),
                            unit_factor=chosen.get("unit_factor"))  # fmt: skip
    use = np.unique(np.linspace(0, given.n - 1, min(given.n, MOST_NODES)).round().astype(int))
    near = BRepDistance(hot).distance(given.X[use])
    aims = near.foot + given.U[use]
    miss = BRepDistance(cold).distance(aims).distance
    return Target(folder, report, hot, cold, aims, near.face, miss, given.n,
                  bounding_box(hot).diagonal,
                  float(np.linalg.norm(given.U, axis=1).max(initial=0.0)), sums)  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class Anchors:
    """Places of the cold shape that the part is held to while it is edited: ``face``: the face of
    the reference each belongs to, ``limit``: how far off it may be, ``node``: whether it is a
    displaced node (else a point of the cold solid; ``normal`` is the solid's there)."""

    point: np.ndarray
    normal: np.ndarray
    face: np.ndarray
    limit: np.ndarray
    node: np.ndarray

    def __len__(self) -> int:
        return len(self.point)

    def with_more(self, point, normal, face, limit, node: bool) -> Anchors:
        n = len(point)
        return Anchors(np.vstack([self.point, point]), np.vstack([self.normal, normal]),
                       np.concatenate([self.face, face]),
                       np.concatenate([self.limit, np.broadcast_to(limit, n)]),
                       np.concatenate([self.node, np.full(n, node)]))  # fmt: skip


def anchors_of(target: Target, limit_mm: float, *, n: int = 1000, nodes: int = 500,
               seed: int = 0) -> Anchors:  # fmt: skip
    """Points on every face of the cold solid, and the displaced nodes inside faces: at most
    ``nodes`` of them, spread evenly, with those that Mode 3 itself met worst."""
    got = solid_points(target.shape, n, least=24, seed=seed)  # a small face counts like a large one
    out = Anchors(got.points, got.normals, got.faces, np.full(len(got.points), limit_mm),
                  np.zeros(len(got.points), bool))  # fmt: skip
    inside = np.flatnonzero((target.node_face >= 0) & (target.node_miss <= limit_mm))
    if len(inside) > nodes:
        worst = inside[np.argsort(-target.node_miss[inside], kind="stable")[: nodes // 4]]
        even = inside[np.linspace(0, len(inside) - 1, nodes - len(worst)).round().astype(int)]
        inside = np.union1d(worst, even)
    if not len(inside):
        return out
    points, faces = target.nodes[inside], target.node_face[inside]
    return out.with_more(points, np.full((len(points), 3), np.nan), faces, limit_mm, True)


__all__ = ["Anchors", "Target", "anchors_of", "load_target"]
