"""Which regions a rejected solid has to answer for (report 39, priority 3).

Every face of the solid can be built and the solid can still be refused: invalid, turned inside
out, away from the mesh, of the wrong volume. Giving all of its surfaces up for that throws away
hundreds of good ones for one bad one. ``suspects`` takes the solid apart instead: each of its
faces is matched to the region it was built for, and the faces that carry the defect name theirs.
``reconstruct.checked_solid`` changes only those (dissolve, refit, demote) and tries again."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..kernel import ShapeHandle
from ..kernel.consistency import shape_stage
from ..kernel.sampling import face_measures, sample_faces
from ..mesh import TriangleIndex
from ..surfnet.diagnose import Kind
from .fits import residuals

#: How the reasons of ``suspects`` begin that say where a face lies, and their ``failure_class``:
#: its surface does not fit, however the face was trimmed.
OFF = {"its edge ": "off_edges", "its face lies ": "off_mesh",
       "the solid does not reach ": "off_mesh", "the area of its face ": "off_mesh"}  # fmt: skip
AREA_OFF = 0.02  # a face whose area differs from its region's by more than this share is odd
MAX_SUSPECTS = 6  # changed at a time, the worst first
SAMPLES = 20_000  # points compared with the mesh


def region_measures(
    V: np.ndarray, T: np.ndarray, labels: np.ndarray, regions
) -> tuple[np.ndarray, np.ndarray]:
    """Area and centroid of the triangles of each region."""
    t = V[T]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    mid = t.mean(axis=1)
    A = np.array([area[labels == r].sum() for r in regions])
    C = np.array([(area[labels == r, None] * mid[labels == r]).sum(0) for r in regions])
    return A, C / np.maximum(A, 1e-300)[:, None]


def off_triangles(V: np.ndarray, tris: np.ndarray, fit: tuple[str, dict],
                  accept_mm: float | None = None) -> float:  # fmt: skip
    """How far a region's surface is from the region's own triangles: the largest distance of
    their edge midpoints and centroids from it. The vertices are within the fit tolerance; between
    them a surface can leave long triangles by any amount (0.94 mm over the 52 mm of a strip of
    ABC 302), and no way of trimming it brings its face back onto the mesh. ``accept_mm``: the
    caller only asks whether a freeform surface is farther away than this, so a point within it
    is not searched further (``closest``; half a minute for a wall of 450 000 triangles)."""
    if fit[0] == "plane":
        return 0.0
    t = V[tris]
    P = np.concatenate([0.5 * (t + np.roll(t, -1, axis=1)).reshape(-1, 3), t.mean(axis=1)])
    P = np.unique(P, axis=0)
    if fit[0] == "bspline" and accept_mm is not None:
        return float(np.abs(fit[1]["surface"].distance(P, accept=accept_mm)).max())
    return float(np.abs(residuals(*fit, P)).max())


def faces_of_regions(
    handle: ShapeHandle, V: np.ndarray, T: np.ndarray, labels: np.ndarray, regions: list[int]
) -> dict[int, tuple[int, float]]:
    """Per region of ``regions`` the face of the solid built for it (0-based) and how far their
    areas differ (share). Matched by area and centroid: sewing keeps neither order nor identity.
    The facets of a mixed solid are faces as well and are left out by the match."""
    A, C = region_measures(V, T, labels, regions)
    area, mid = face_measures(handle, A, 0.5 * AREA_OFF)
    size = float(np.linalg.norm(np.ptp(V, axis=0)))
    out: dict[int, tuple[int, float]] = {}
    taken: set[int] = set()
    for i in np.argsort(-A):  # the large regions first: their faces are the distinct ones
        off = np.abs(area - A[i]) / max(A[i], 1e-300)
        cost = np.linalg.norm(mid - C[i], axis=1) / size + off
        cost[list(taken)] = np.inf
        k = int(np.argmin(cost))
        if np.isfinite(cost[k]):
            taken.add(k)
            out[regions[i]] = (k, float(off[k]))
    return out


def suspects(
    handle: ShapeHandle,
    V: np.ndarray,
    T: np.ndarray,
    labels: np.ndarray,
    regions: list[int],
    bound_mm: float | np.ndarray,
    missed: np.ndarray | None = None,
    loose: dict[tuple[str, str], float] | None = None,
) -> dict[int, str]:
    """``{region: reason}`` for the regions whose faces carry the defect of a refused solid,
    worst first. The evidence is taken in the order of its strength, and weaker evidence only
    when there is none of the stronger: the faces the kernel's check names or that cannot be
    tessellated; those with points beyond ``bound_mm`` (``accept.examine``) from the mesh (a facet
    of a mixed solid there has a corner on a fitted region, which answers for it); those whose area
    is not the region's. For a solid that is refused only for the edges ``loose``
    (``accept.Finding``), the faces these leave. ``missed``: the triangles that the solid does not
    reach. It is valid then and nowhere too far from the mesh, which ``accept.examine`` asks first,
    and the regions of these triangles answer for it. (The faces were asked all the same, for two
    minutes, with an allowance added to their distances: a wall of 470 000 triangles was given up
    for being 0.216 mm from the mesh where 0.2 and its chords are allowed.)"""
    if missed is not None and len(missed):
        lost = sorted(((int((labels[missed] == r).sum()), -r) for r in regions), reverse=True)
        found = {-r: f"the solid does not reach {n} of its triangles" for n, r in lost if n}
        if found:
            return dict(list(found.items())[:MAX_SUSPECTS])
    face_of = faces_of_regions(handle, V, T, labels, regions)
    region_of = {k: r for r, (k, _) in face_of.items()}
    found = {}
    if loose:
        for (edge, face), gap in sorted(loose.items(), key=lambda x: -x[1]):
            r = region_of.get(_number(face) - 1)
            if r is not None:
                found.setdefault(r, f"its edge {edge} lies {gap:.3g} mm from its surface")
        return dict(list(found.items())[:MAX_SUSPECTS])
    for f in shape_stage("built", handle).open():
        for name in [f.entity] if f.entity[0] == "F" else f.faces:
            r = region_of.get(_number(name) - 1)
            if r is not None:
                found.setdefault(r, f"{f.kind}: {f.entity}: {f.detail}"[:200])
    spacing = max((float(region_measures(V, T, labels, regions)[0].sum()) / SAMPLES) ** 0.5, 1e-3)
    bound = np.broadcast_to(np.asarray(bound_mm, float), len(T))
    off_mm = 0.1 * float(bound.min())  # of the tessellation, added to its distances
    points, owner, bare = np.zeros((0, 3)), np.zeros(0, np.int64), []
    if not found:  # (a minute and more on a large part)
        points, owner, bare = sample_faces(handle, spacing, off_mm)
    for k in bare:
        if k in region_of:
            found.setdefault(region_of[k], "its face cannot be tessellated")
    if not found and len(points):
        near = TriangleIndex(V, T).nearest(points)
        found = _far(points, owner, region_of, V, T, labels, regions, near.distance + off_mm,
                     bound[near.triangle])  # fmt: skip
    if not found:
        odd = sorted(((off, r) for r, (_, off) in face_of.items() if off > AREA_OFF), reverse=True)
        found = {r: f"the area of its face differs by {100 * off:.3g} %" for off, r in odd}
    return dict(list(found.items())[:MAX_SUSPECTS])


def failure_class(msg: str, proven: bool = False) -> str:
    """``incompatible``: proven, two of the network's surfaces have no common curve where the
    region needs its edge (``boundary.no_common_point``); ``off_edges``, ``off_mesh``: the face was
    built and leaves its edges or the mesh (``suspects``); the kind of a finding of the kernel's
    check, as this one states it; ``numerical``: OpenCascade raised while building, or cannot
    tessellate the face, no evidence about the surfaces; ``unresolved``: what was built is not the
    region (a wire, a face's area), and nothing shows that no such face exists."""
    if proven:
        return "incompatible"
    for start, name in OFF.items():
        if msg.startswith(start):
            return name
    if (kind := msg.partition(":")[0]) in tuple(Kind):
        return kind
    signs = ("Error", "Standard_", "cannot be tessellated")
    numerical = any(s in msg for s in signs) or msg.startswith("edges of")
    return "numerical" if numerical else "unresolved"


def _number(name: str) -> int:
    """The number in the name of an entity (``ref:F12``: 12)."""
    return int(name.rpartition(":")[2][1:])


def _far(points, owner, region_of, V, T, labels, regions, d, bound) -> dict[int, str]:
    """The regions of the points farther (``d``) from the mesh than their ``bound``."""
    worst: dict[int, tuple[float, float]] = {}
    corner: tuple | None = None
    for i in np.flatnonzero(d > bound).tolist():
        r = region_of.get(int(owner[i]))
        if r is None:  # a facet: the fitted region with the nearest vertex moved its corner
            if corner is None:
                on = np.isin(labels, regions)
                corner = (cKDTree(V[T[on].ravel()]), np.repeat(labels[on], 3))
            r = int(corner[1][corner[0].query(points[i])[1]])
        worst[r] = max(worst.get(r, (0.0, 0.0)), (float(d[i]), float(bound[i])))
    return {r: f"its face lies {worst[r][0]:.3g} mm from the mesh (at most {worst[r][1]:.3g} mm)"
            for r in sorted(worst, key=lambda r: -worst[r][0])}  # fmt: skip


__all__ = ["faces_of_regions", "failure_class", "off_triangles", "suspects"]
