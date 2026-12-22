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
from .fits import residuals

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


def off_triangles(V: np.ndarray, tris: np.ndarray, fit: tuple[str, dict]) -> float:
    """How far a region's surface is from the region's own triangles: the largest distance of
    their edge midpoints and centroids from it. The vertices are within the fit tolerance; between
    them a surface can leave long triangles by any amount (0.94 mm over the 52 mm of a strip of
    ABC 302), and no way of trimming it brings its face back onto the mesh."""
    if fit[0] == "plane":
        return 0.0
    t = V[tris]
    P = np.concatenate([0.5 * (t + np.roll(t, -1, axis=1)).reshape(-1, 3), t.mean(axis=1)])
    return float(np.abs(residuals(*fit, np.unique(P, axis=0))).max())


def faces_of_regions(
    handle: ShapeHandle, V: np.ndarray, T: np.ndarray, labels: np.ndarray, regions: list[int]
) -> dict[int, tuple[int, float]]:
    """Per region of ``regions`` the face of the solid built for it (0-based) and how far their
    areas differ (share). Matched by area and centroid: sewing keeps neither order nor identity.
    The facets of a mixed solid are faces as well and are left out by the match."""
    area, mid = face_measures(handle)
    A, C = region_measures(V, T, labels, regions)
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
    bound_mm: float,
) -> dict[int, str]:
    """``{region: reason}`` for the regions whose faces carry the defect of a refused solid,
    worst first. The evidence is taken in the order of its strength, and weaker evidence only
    when there is none of the stronger: the faces the kernel's check names or that cannot be
    tessellated; those with points beyond ``bound_mm`` from the mesh (a facet of a mixed solid
    there has a corner on a fitted region, which answers for it); those whose area is not the
    region's."""
    from ..validation.field import signed_distance_to_mesh

    face_of = faces_of_regions(handle, V, T, labels, regions)
    region_of = {k: r for r, (k, _) in face_of.items()}
    found: dict[int, str] = {}
    for f in shape_stage("built", handle).open():
        for name in [f.entity] if f.entity[0] == "F" else f.faces:
            r = region_of.get(int(name[1:]) - 1)
            if r is not None:
                found.setdefault(r, f"{f.kind}: {f.entity}: {f.detail}"[:200])
    spacing = max((float(region_measures(V, T, labels, regions)[0].sum()) / SAMPLES) ** 0.5, 1e-3)
    off_mm = 0.1 * bound_mm  # of the tessellation, added to its distances
    points, owner, bare = sample_faces(handle, spacing, off_mm)
    for k in bare:
        if k in region_of:
            found.setdefault(region_of[k], "its face cannot be tessellated")
    if not found and len(points):
        found = _far(points, owner, region_of, V, T, labels, regions,
                     np.abs(signed_distance_to_mesh(points, V, T)) + off_mm, bound_mm)  # fmt: skip
    if not found:
        odd = sorted(((off, r) for r, (_, off) in face_of.items() if off > AREA_OFF), reverse=True)
        found = {r: f"the area of its face differs by {100 * off:.3g} %" for off, r in odd}
    return dict(list(found.items())[:MAX_SUSPECTS])


def _far(points, owner, region_of, V, T, labels, regions, d, bound_mm: float) -> dict[int, str]:
    """The regions of the points farther than ``bound_mm`` (``d``) from the mesh."""
    worst: dict[int, float] = {}
    corner: tuple | None = None
    for i in np.flatnonzero(d > bound_mm).tolist():
        r = region_of.get(int(owner[i]))
        if r is None:  # a facet: the fitted region with the nearest vertex moved its corner
            if corner is None:
                on = np.isin(labels, regions)
                corner = (cKDTree(V[T[on].ravel()]), np.repeat(labels[on], 3))
            r = int(corner[1][corner[0].query(points[i])[1]])
        worst[r] = max(worst.get(r, 0.0), float(d[i]))
    return {r: f"its face lies {worst[r]:.3g} mm from the mesh (at most {bound_mm:.3g} mm)"
            for r in sorted(worst, key=lambda r: -worst[r])}  # fmt: skip


__all__ = ["faces_of_regions", "off_triangles", "suspects"]
