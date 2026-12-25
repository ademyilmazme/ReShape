"""Fillets of a described B-Rep: chains of connected faces of one radius, and the sharp edges
they replace.

A fillet face is a cylinder or torus with at least two tangent edges, or a sphere whose edges are
all tangent (the blend of a corner). The chains are independent of each other: one that cannot be
removed costs no other. Only the equal rounded corners of a profile go or stay together: all of
them are fillets, or all are arcs of the sketch. A chain that runs along a smaller fillet waits
until that one is gone: its own rails, the two faces it is tangent to, are complete only then.
``same`` is how far two radii may be apart and still be one (``parametric_sizes``)."""

from __future__ import annotations

import math

import numpy as np

from .parametric_features import PARALLEL, SMOOTH_DEG, Fillet, same_surface
from .parametric_sizes import middle

FULL_ROUND_DEG = 150.0  # a fillet that turns further has its sharp edge far away or nowhere
NO_EDGE_DEG = 10.0  # one that turns less rounds no edge: a strip of a shaft between two facets
WAITS = "a smaller fillet runs along it"


def _tangent(f: int, F, E) -> dict[int, int]:
    """The faces across the tangent edges of face ``f``, each with one such edge."""
    return {g: e for e in F[f].edges if E[e].normal_angle_deg <= SMOOTH_DEG
            for g in E[e].faces if g != f}  # fmt: skip


def _candidates(F, E, skip) -> dict[int, float]:
    """The radius of every face that may be a fillet."""
    out: dict[int, float] = {}
    for f in F:
        if f.index in skip or f.kind not in ("cylinder", "torus", "sphere"):
            continue
        live = [e for e in f.edges if not E[e].degenerate and not E[e].seam]
        smooth = sum(E[e].normal_angle_deg <= SMOOTH_DEG for e in live)
        if f.kind == "sphere":
            if live and smooth == len(live):
                out[f.index] = float(f.frame["R"])
        elif smooth >= 2:
            out[f.index] = float(f.frame["R"] if f.kind == "cylinder" else f.frame["r"])
    return out


def _one_radius(r: float, s: float, same: float) -> bool:
    return abs(r - s) <= min(same, 0.25 * max(r, s))


def _chains(radius: dict[int, float], F, E, same: float) -> list[list[int]]:
    left, out = set(radius), []
    for f in sorted(radius, key=radius.get):
        if f not in left:
            continue
        left.discard(f)
        chain, k = [f], 0
        while k < len(chain):
            for g in sorted(_tangent(chain[k], F, E)):
                if g in left and _one_radius(radius[g], radius[f], same):
                    left.discard(g)
                    chain.append(g)
            k += 1
        out.append(sorted(chain))
    return out


def _rails(chain: list[int], F, E, tol: float) -> list[tuple[int, int, int]] | str:
    """Per cylinder or torus of the chain the two faces it is tangent to, or what is wrong. A
    chain that touches a freeform face is left alone: extending such faces over the gap took
    45 s on a part of 30 faces, and gave nothing on any."""
    if any(F[g].kind == "other" for f in chain for e in F[f].edges for g in E[e].faces):
        return "it touches a freeform face"
    rails = []
    for f in chain:
        if F[f].kind == "sphere":
            continue
        across = {g: e for g, e in _tangent(f, F, E).items() if g not in chain}
        beside: list[int] = []
        for g in sorted(across):
            if not any(same_surface(F[g], F[h], tol) for h in beside):
                beside.append(g)
        if len(beside) != 2:
            return f"fillet face {f} has {len(beside)} tangent neighbours (2 needed)"
        normals = [E[across[g]].normals[E[across[g]].faces.index(g)] for g in beside]
        if any(n is None for n in normals):
            return f"fillet face {f} has no normal at its edges"
        turn = math.degrees(math.acos(float(np.clip(normals[0][1] @ normals[1][1], -1.0, 1.0))))
        if F[f].kind == "cylinder" and turn > FULL_ROUND_DEG:
            return f"fillet face {f} turns by {turn:.0f} degrees: a rounded end, not an edge"
        if F[f].kind == "cylinder" and turn < NO_EDGE_DEG:
            return f"fillet face {f} turns by {turn:.1f} degrees: there is no edge to round"
        rails.append((f, *beside))
    return rails or "only vertex blends"


def _corner_axis(chain: list[int], F, E) -> np.ndarray | None:
    """The axis of a rounded corner of a profile: one cylinder that ends at planes across it."""
    f = F[chain[0]]
    if len(chain) > 1 or f.kind != "cylinder":
        return None
    axis = np.asarray(f.frame["z"], float)
    ends = {g for e in f.edges if not E[e].seam and not E[e].normal_angle_deg <= SMOOTH_DEG
            for g in E[e].faces if g != f.index}  # fmt: skip
    across = all(F[g].kind == "plane" and abs(F[g].normal @ axis) > PARALLEL for g in ends)
    return axis if ends and across else None


def _joined(corners: list[tuple[np.ndarray, Fillet]], same: float) -> list[Fillet]:
    """The rounded corners of one direction and one radius as one fillet each."""
    groups: list[tuple[np.ndarray, list[Fillet]]] = []
    for axis, fl in corners:  # by radius
        for other, group in groups:
            if abs(axis @ other) > PARALLEL and _one_radius(group[0].radius, fl.radius, same):
                group.append(fl)
                break
        else:
            groups.append((axis, [fl]))
    return [
        Fillet(tuple(sorted(f for fl in group for f in fl.faces)),
               middle(fl.radius for fl in group),
               tuple(r for fl in group for r in fl.rails))
        for _, group in groups
    ]  # fmt: skip


def find_fillets(
    F, E, tol: float, same: float, skip=frozenset()
) -> tuple[list[Fillet], list[dict]]:
    """The fillet chains that can go now, the smallest radius first, and the others with the
    reason; faces in ``skip`` belong to other features."""
    radius = _candidates(F, E, skip)
    fillets, corners, others = [], [], []
    to_go: set[int] = set()  # faces of the chains that go now or later
    for chain in _chains(radius, F, E, same):
        r = middle(radius[f] for f in chain)
        if any(g in to_go for f in chain for g in _tangent(f, F, E)):
            rails: list | str = WAITS
        else:
            rails = _rails(chain, F, E, tol)
        if isinstance(rails, str):
            others.append({"kind": "fillet", "faces": chain, "radius": r, "reason": rails})
        else:
            axis = _corner_axis(chain, F, E)
            fillet = Fillet(tuple(chain), r, tuple(rails))
            fillets.append(fillet) if axis is None else corners.append((axis, fillet))
        if rails == WAITS or not isinstance(rails, str):
            to_go.update(chain)
    fillets += _joined(corners, same)
    return sorted(fillets, key=lambda fl: fl.radius), others


def fillet_edges(fl: Fillet, F, E, D_faces, D_edges, tol: float) -> list[dict] | None:
    """The sharp edges of the defeatured solid that ``fl`` rounds (``None`` if one is
    missing)."""
    out, seen = [], set()
    for f, a, b in fl.rails:
        near = np.vstack([E[e].points for e in F[f].edges])
        best = None
        for ed in D_edges:
            if len(ed.faces) != 2 or ed.degenerate:
                continue
            fa, fb = (D_faces[i] for i in ed.faces)
            if not (
                (same_surface(fa, F[a], tol) and same_surface(fb, F[b], tol))
                or (same_surface(fa, F[b], tol) and same_surface(fb, F[a], tol))
            ):
                continue
            d = float(np.min(np.linalg.norm(ed.points[:, None] - near[None], axis=2)))
            if d <= 3.0 * fl.radius + tol and (best is None or d < best[0]):
                best = (d, ed)
        if best is None:
            return None
        ed = best[1]
        if ed.index in seen:  # the fillet of one edge in several faces
            continue
        seen.add(ed.index)
        out.append(
            {
                "mid": ed.points[len(ed.points) // 2].tolist(),
                "start": ed.points[0].tolist(),
                "end": ed.points[-1].tolist(),
                "closed": bool(np.linalg.norm(ed.points[0] - ed.points[-1]) <= 1e-7),
                "points": ed.points[[2, 4, 6]].tolist() if len(ed.points) >= 7 else [],
            }
        )
    return out


__all__ = ["WAITS", "fillet_edges", "find_fillets"]
