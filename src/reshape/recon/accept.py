"""Is a built solid the meshed part? (report 39, priorities 3 and 5)

``examine`` measures both ways. The solid lies near the mesh and the mesh near the solid: a
face that misses the tip of its region is on the mesh with all it has (an aerofoil that had lost
0.77 mm of its trailing edge passed for complete). The mesh is asked inside its triangles, not only
at its vertices. Both ways start from the solid's triangles; where these are too coarse to tell, its
exact faces decide.

Between its vertices a coarse mesh is not the part: the facets of a fillet cut its arcs off. How far
the solid may be from the mesh is therefore given per triangle (``chord_room``): where the vertices
vouch for a surface (``meshlimit.evident``), the facets' distance from it comes on top. (Such a
torus of ABC 302 is 0.024 mm from the true part, its facets are 0.376 mm.)

An edge is a curve of its two faces. A proven distance from one of them above the limit is a gap in
the part, whatever tolerance the kernel stated for it: the solid is what it is in every other
respect, so that is a finding of its own (``Finding.loose``) and no ``failed``. Only an edge farther
from its face than the solid may be from the mesh anywhere is no edge of this part. Such a solid is
refused before it is triangulated: a hole whose edges lay 0.77 mm off a freeform face, with trimming
curves that jumped by 10 mm, kept the kernel's mesher busy without an end (SimJEB 192)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.errors import ReShapeError
from ..kernel import BRepDistance, ShapeHandle, analyzer_report, solid_report, tessellate
from ..kernel.certify import EdgeUse, boundary_spans
from ..kernel.checks import tolerance_report
from ..kernel.sampling import triangle_points
from ..mesh import TriangleIndex
from .exactsplit import LARGE_MESH
from .meshgraph import members

DEVIATION_SAMPLES = 20_000  # points per side, about
MOST_SAMPLES = 60_000  # and never more of the mesh (a large one: every so many)
DEVIATION_SHARE = 0.1  # the sample tessellation's deflection, share of the bound
ANGULAR_RAD = 0.2
EXACT_SAMPLES = 2_000  # points measured on the solid's own faces
SPAN_PIECES = 60_000  # polynomial pieces of edges examined, per ``LARGE_MESH`` triangles of a
# larger mesh: its solid has more edges and more pieces in each (of a turbine blade's 3400 edges the
# last two thirds had not been looked at, and with them a gap of 0.27 mm)
#: A distance from the facets is their own chord error where it is no larger than that error's
#: estimate, with this much allowed for the points it was sampled at.
EXPLAINED = 1.05


@dataclass(frozen=True, slots=True)
class Finding:
    """What was measured of a solid; ``failed``: the first thing that keeps it from being the
    part; ``missed``: the triangles of the mesh it does not reach; ``loose``: per edge use
    ``(edge, face)`` proven to lie farther apart than the limit, by how much at least; ``at``: per
    triangle of the mesh the largest distance measured there."""

    measured: dict[str, Any]
    failed: str | None = None
    missed: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    loose: dict[tuple[str, str], float] = field(default_factory=dict)
    spans: tuple[list[EdgeUse], int] | None = None
    at: np.ndarray | None = None


def edge_spans(handle: ShapeHandle, T: np.ndarray) -> tuple[list[EdgeUse], int]:
    """How far the edges of a solid of the mesh ``T`` are proven to be from their faces
    (``certify.boundary_spans``), and the number that was left out."""
    most = int(SPAN_PIECES * max(1.0, len(T) / LARGE_MESH))
    return boundary_spans(handle, max_pieces=most)


def off_the_mesh(seen: Finding) -> float:
    """The larger of the two distances between an examined solid and the mesh."""
    return max(seen.measured["mesh_distance_mm"], seen.measured["distance_of_mesh_mm"])


def _areas(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    t = V[T]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def mesh_area(V: np.ndarray, T: np.ndarray) -> float:
    return float(_areas(V, T).sum())


def mesh_volume(V: np.ndarray, T: np.ndarray) -> float:
    """Volume inside a closed mesh (mm^3, not negative)."""
    t = V[T]
    return abs(float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum())) / 6.0


def _spacing(V: np.ndarray, T: np.ndarray) -> float:
    return max(float(np.sqrt(mesh_area(V, T) / DEVIATION_SAMPLES)), 1e-3)


def mesh_distance(handle: ShapeHandle, V: np.ndarray, T: np.ndarray, deflection_mm: float,
                  shape=None) -> float:  # fmt: skip
    """Largest distance from the solid's faces to the mesh, from above: about
    ``DEVIATION_SAMPLES`` points of its faces' tessellation at ``deflection_mm`` (each within
    that of its face; the exact nearest triangle) plus the deflection. Every vertex of a region
    within the tolerance of its surface does not make the face built on it lie on the mesh: a
    B-spline fitted to a region, trimmed by its boundary, can reach where no point held it."""
    m = shape or tessellate(handle, deflection_mm, ANGULAR_RAD)
    P = triangle_points(m.vertices, m.triangles, _spacing(V, T))[0]
    return float(TriangleIndex(V, T).nearest(P).distance.max()) + deflection_mm if len(P) else 0.0


def chord_room(T: np.ndarray, labels: np.ndarray, off: dict[int, float]) -> np.ndarray:
    """Per triangle the largest ``off`` (``{region: mm}``, the distance of its surface from its own
    triangles) of the regions that meet it at a corner: the chords of a hole's rim are edges of
    the plane round it."""
    at, tris_of = np.zeros(int(T.max()) + 1), members(labels)
    for r, mm in off.items():
        v = np.unique(T[tris_of[r]])
        at[v] = np.maximum(at[v], mm)
    return at[T].max(axis=1)


def beyond_chords(V: np.ndarray, T: np.ndarray, seen: Finding, bound: np.ndarray,
                  room: np.ndarray, target_mm: float) -> float:  # fmt: skip
    """Share of the mesh's area at which an examined solid is farther from it than ``target_mm``
    and than the facets cut off there (``room``: ``chord_room``); all of it when not measured."""
    if seen.at is None:
        return 1.0
    a = _areas(V, T)
    allowed = np.maximum(target_mm, EXPLAINED * room + DEVIATION_SHARE * float(bound.min()))
    return float(a[seen.at > allowed].sum() / a.sum())


def _both_ways(
    handle: ShapeHandle, shape, V: np.ndarray, T: np.ndarray, bound: np.ndarray, defl: float
) -> tuple[list[tuple[float, float, float]], tuple[np.ndarray, np.ndarray], np.ndarray]:
    """The solid from the mesh, and the mesh from the solid: the largest distance (mm, from above),
    and the distance and the limit where the limit of ``bound`` (per triangle) is exceeded most;
    the points of the mesh farther than that from the solid with the triangles they are on, and per
    triangle the largest distance measured at it."""
    step, mesh = _spacing(V, T), TriangleIndex(V, T)
    P = triangle_points(shape.vertices, shape.triangles, step)[0]
    X, of = triangle_points(V, T, step)
    X, of = np.concatenate([X, V[T].mean(axis=1)]), np.r_[of, np.arange(len(T))]
    every = max(1, int(np.ceil(len(X) / MOST_SAMPLES)))
    X, of = X[::every], of[::every]
    near = mesh.nearest(P)
    there, at = near.distance, near.triangle
    back = TriangleIndex(shape.vertices, shape.triangles).nearest(X).distance
    exact = None
    for k, (d, tri) in enumerate(((there, at), (back, of))):
        far = d > bound[tri] - defl  # the triangles cannot tell: at the solid's own faces
        d[~far] += defl
        far = np.flatnonzero(far)
        if not len(far):
            continue
        far = far[np.argsort(-d[far], kind="stable")]  # the farthest, and some of all the others
        most = EXACT_SAMPLES // 2
        ask = np.r_[far[:most], far[most :: max(1, len(far[most:]) // most)]]
        exact = exact or BRepDistance(handle)
        if k == 0:
            near = mesh.nearest(exact.distance(P[ask]).foot)
            got, tri[ask] = near.distance, near.triangle
        else:
            got = exact.distance(X[ask]).distance
        more = float((got - d[ask]).max())  # what the triangles were off by, at most
        d[far] += max(more, 0.0)
        d[ask] = got
    most, out = np.zeros(len(T)), []
    for d, tri in ((there, at), (back, of)):
        np.maximum.at(most, tri, d)
        i = int(np.argmax(d - bound[tri])) if len(d) else 0
        out.append((float(d.max()), float(d[i]), float(bound[tri[i]])) if len(d) else (0.0,) * 3)
    far = back > bound[of]
    return out, (X[far], of[far]), most


def _loose(uses: list[EdgeUse], limit: float) -> dict[tuple[str, str], float]:
    """The edge uses proven to lie farther than ``limit`` from their faces (``Finding.loose``)."""
    return {(str(u.edge), str(u.face)): float(u.bound.lower_mm) for u in uses
            if u.bound.lower_mm > limit}  # fmt: skip


def examine(
    handle: ShapeHandle, V: np.ndarray, T: np.ndarray, bound: float | np.ndarray,
    gap_mm: float | None = None,
    skin: Callable[..., tuple[np.ndarray, list[dict[str, Any]]]] | None = None,
) -> Finding:  # fmt: skip
    """Whether a built solid is the meshed part within ``bound`` (mm; one for all or per triangle
    of the mesh), and which of its edges are farther than ``gap_mm`` from their faces. ``skin``:
    which of the points of the mesh that the solid does not reach (and the triangles they are on)
    are on a skin that no face can have, and what the report says of that (``skins``). The solid is
    not refused for them; the distances are what they are."""
    bound = np.broadcast_to(np.asarray(bound, float), len(T))
    if not analyzer_report(handle).valid:
        return Finding({}, "the analytic solid is not valid (BRepCheck)")
    # S3: one closed solid, a far point outside it (not inside out or folded through itself,
    # which BRepCheck does not see)
    so = solid_report(handle)
    if not (so.n_solids == 1 and all(so.shells_closed) and so.far_point_outside) or so.n_loose:
        return Finding({}, "the analytic solid is not one closed solid with its outside out")
    wide, spans = float(bound.max()), None
    if tolerance_report(handle).edge_max > wide:  # as the kernel measured it; is it so?
        spans = edge_spans(handle, T)
        loose = _loose(spans[0], wide)
        if loose:
            gap = max(loose.values())
            return Finding({"edge_gap_mm": gap}, f"an edge lies {gap:.3g} mm from its face (at "
                                                 f"most {wide:.3g} mm)", loose=loose)  # fmt: skip
    defl = DEVIATION_SHARE * float(bound.min())
    try:
        shape = tessellate(handle, defl, ANGULAR_RAD)
    except ReShapeError as exc:  # a face without a tessellation is no usable face
        return Finding({"mesh_distance_mm": float("inf")},
                       f"the solid cannot be tessellated: {exc.issue.message}")  # fmt: skip
    ((dev, d, most), (back, b, least)), (X, of), at = _both_ways(handle, shape, V, T, bound, defl)
    out: dict[str, Any] = {"mesh_distance_mm": dev, "distance_of_mesh_mm": back}
    if d > most:  # a face extends past what its region's points hold
        return Finding(out, f"the analytic solid is {d:.3g} mm from the mesh (at most "
                            f"{most:.3g} mm)", at=at)  # fmt: skip
    if len(of) and skin is not None:
        thin, out["skins"] = skin(X, of)
        of = of[~thin]
    if len(missed := np.unique(of)):
        return Finding(out, f"the mesh is {b:.3g} mm from the analytic solid (at most "
                            f"{least:.3g} mm)", missed, at=at)  # fmt: skip
    # and the two hold the same: the volumes differ by no more than the mesh's area times the
    # bound (of its triangles: the kernel's integrals are not to be relied on, ``facearea``)
    out["volume_gap_mm3"] = dv = abs(mesh_volume(shape.vertices, shape.triangles)
                                     - mesh_volume(V, T))  # fmt: skip
    if dv > (allow := float(_areas(V, T) @ bound)):
        return Finding(out, f"the analytic solid's volume differs from the mesh's by {dv:.4g} mm^3 "
                            f"(at most {allow:.4g})", at=at)  # fmt: skip
    spans = spans or edge_spans(handle, T)
    loose = {} if gap_mm is None else _loose(spans[0], gap_mm)
    out["edge_gap_mm"] = max((float(u.bound.lower_mm) for u in spans[0]
                              if np.isfinite(u.bound.lower_mm)), default=0.0)  # fmt: skip
    return Finding(out, None, missed, loose, spans, at)


__all__ = ["EXPLAINED", "Finding", "beyond_chords", "chord_room", "edge_spans", "examine",
           "mesh_area", "mesh_distance", "mesh_volume", "off_the_mesh"]  # fmt: skip
