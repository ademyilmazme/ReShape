"""Which vertex, edge and face of a shape read from a STEP file is which of the shape that was
written, in whatever order the reader gives them (report 39).

A vertex is the nearest one. Edges are told by the vertices at their ends, faces by their edges.
Where that fits several (both halves of a circle; two caps on one edge) the best assignment
decides: for edges the distance of three points of them, for faces that of their surfaces. What
is left without a partner gets the most alike of what is left there. No distance is asked for, so
an entity that was changed is still compared with the one it was made of, and whoever compares
them judges the pair."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ..kernel import ShapeHandle, bounding_box, topology_signature, vertex_positions
from ..kernel.facegeom import edge_points, face_centre, surface_distance

SAME_MM = 1e-6  # entities this close are at one place
MOST_LEFT = 1000  # entities without a partner of their own that are assigned to each other


@dataclass(frozen=True, slots=True)
class Counterparts:
    """Per vertex, edge and face of the written shape (0-based) the one of the shape that was read;
    -1 where none is left. A degenerate edge, which has no geometry, is that at the same vertex of
    the same face."""

    vertices: tuple[int, ...]
    edges: tuple[int, ...]
    faces: tuple[int, ...]
    alike: tuple[int, ...]  # faces whose partner has other edges: only the most alike


def counterparts(a: ShapeHandle, b: ShapeHandle) -> Counterparts:
    """The partners in ``b`` of the entities of ``a``."""
    here, there = topology_signature(a), topology_signature(b)
    va, vb, vertices = _vertices(vertex_positions(a), vertex_positions(b))
    points: dict[tuple[int, int], np.ndarray] = {}

    def of(side: int, e: int) -> np.ndarray:
        if (side, e) not in points:
            points[side, e] = edge_points((a, b)[side], e, 5)[1][1:4].ravel()
        return points[side, e]

    def apart(xs: list[int], ys: list[int]) -> np.ndarray:
        P, Q = (np.array([of(side, e) for e in es]) for side, es in ((0, xs), (1, ys)))
        return cdist(P, Q) / np.sqrt(3.0)

    ends = [{e: tuple(sorted({int(names[v]) for v in sig.edge_vertices[e]}))
             for e, flags in enumerate(sig.edge_flags) if not (flags and all(f[2] for f in flags))}
            for names, sig in ((va, here), (vb, there))]  # fmt: skip
    edges, _ = _partners(*ends, apart)
    # edges at one place have one name: nothing says which of their faces has which of them
    name = {e: e for e in ends[0]}
    for es in _groups(ends[0]).values():
        for i, e in enumerate(es[1:], 1):
            name[e] = next((name[x] for x in es[:i]
                            if np.abs(of(0, x) - of(0, e)).max() <= SAME_MM), e)  # fmt: skip
    back = {k: name[e] for e, k in edges.items()}
    around = [_around(sig, lambda e, names=names: names.get(e, -1 - e))
              for sig, names in ((here, name), (there, back))]  # fmt: skip
    faces, alike = _partners(*around, lambda xs, ys: _surfaces_apart(a, xs, b, ys),
                             lambda xs, ys: cdist(*(_places(h, sig, fs) for h, sig, fs in
                                                    ((a, here, xs), (b, there, ys)))))  # fmt: skip
    free = _groups(_poles(there, vb))
    for e, (k, v) in _poles(here, va).items():
        if others := free.get((faces.get(k, -1), v)):
            edges[e] = others.pop(0)
    return Counterparts(vertices, tuple(edges.get(e, -1) for e in range(len(here.edges))),
                        tuple(faces.get(k, -1) for k in range(len(here.faces))),
                        tuple(sorted(alike)))  # fmt: skip


def _vertices(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """The names of the vertices of both shapes, one for all at one place, and the partners."""
    if not len(X) or not len(Y):
        return np.arange(len(X)), -1 - np.arange(len(Y)), (-1,) * len(X)
    tree = cKDTree(X)
    near = tree.query_pairs(SAME_MM, output_type="ndarray")
    same = coo_matrix((np.ones(len(near)), (near[:, 0], near[:, 1])), (len(X),) * 2)
    name = connected_components(same, directed=False)[1]
    there = name[tree.query(Y)[1]]
    if len(X) == len(Y) and np.linalg.norm(X - Y, axis=1).max() <= SAME_MM:
        return name, there, tuple(range(len(X)))
    waiting: dict[int, list[int]] = {}
    for k, n in enumerate(there.tolist()):
        waiting.setdefault(n, []).append(k)
    return name, there, tuple(waiting[n].pop(0) if waiting.get(n) else -1 for n in name.tolist())


def _poles(sig, names: np.ndarray) -> dict[int, tuple[int, int]]:
    """Per degenerate edge its face and the name of its vertex."""
    return {e: (flags[0][0], int(names[sig.edge_vertices[e][0]]))
            for e, flags in enumerate(sig.edge_flags)
            if flags and all(f[2] for f in flags)}  # fmt: skip


def _groups(keys: dict[int, tuple]) -> dict[tuple, list[int]]:
    out: dict[tuple, list[int]] = {}
    for x, key in keys.items():
        out.setdefault(key, []).append(x)
    return out


def _partners(here: dict[int, tuple], there: dict[int, tuple], apart: Callable,
              alike: Callable | None = None) -> tuple[dict[int, int], list[int]]:  # fmt: skip
    """The partner of each entity by its key, of several with one key by the least sum of
    ``apart``; those left on both sides by that of ``alike``. And who has one of the latter."""
    out: dict[int, int] = {}
    others = _groups(there)
    for key, xs in _groups(here).items():
        ys = others.get(key, [])
        if len(xs) == len(ys) == 1:
            out[xs[0]] = ys[0]
        elif ys:
            out.update(_assigned(xs, ys, apart))
    taken = set(out.values())
    xs, ys = [x for x in here if x not in out], [y for y in there if y not in taken]
    if not (xs and ys) or max(len(xs), len(ys)) > MOST_LEFT:
        return out, []
    more = _assigned(xs, ys, alike or apart)
    return {**out, **more}, list(more)


def _assigned(xs: list[int], ys: list[int], apart: Callable) -> dict[int, int]:
    """The assignment of the least sum; of equal ones that which keeps the order."""
    cost = apart(xs, ys) + 1e-3 * SAME_MM * (np.array(xs)[:, None] != np.array(ys))
    return {xs[i]: ys[j] for i, j in zip(*linear_sum_assignment(cost), strict=True)}


def _around(sig, name: Callable[[int], int]) -> dict[int, tuple]:
    """Per face the names of its edges that have a geometry."""
    of: dict[int, set[int]] = {k: set() for k in range(len(sig.faces))}
    for e, flags in enumerate(sig.edge_flags):
        for k, _seam, degenerate in flags:
            if not degenerate:
                of[k].add(name(e))
    return {k: tuple(sorted(x)) for k, x in of.items()}


def _surfaces_apart(a: ShapeHandle, xs: list[int], b: ShapeHandle, ys: list[int]) -> np.ndarray:
    """How far the surfaces of faces with the same edges are apart. Two parts of one surface (the
    caps of a sphere that a circle cuts) differ in their middle: that counts only between them."""
    defl = 1e-3 * bounding_box(a).diagonal
    far = np.array([[surface_distance(a, i, b, j, defl)[0] for j in ys] for i in xs])
    mid = cdist([face_centre(a, i) for i in xs], [face_centre(b, j) for j in ys])
    return np.nan_to_num(far, posinf=1e9) + SAME_MM * np.minimum(np.nan_to_num(mid, nan=1.0), 1.0)


def _places(h: ShapeHandle, sig, faces: Iterable[int]) -> np.ndarray:
    """Mean and corners of the box of the points of each face's edges."""
    of = _around(sig, lambda e: e)
    out = []
    for k in faces:
        P = np.concatenate([edge_points(h, e, 5)[1] for e in of[k]] or [np.zeros((1, 3))])
        out.append(np.r_[P.mean(0), P.min(0), P.max(0)])
    return np.array(out)


__all__ = ["Counterparts", "counterparts"]
