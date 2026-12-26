"""The borders of a segmented mesh's regions: loops of half-edges, and segments by neighbour."""

from __future__ import annotations

from collections import Counter

import numpy as np

HalfEdge = tuple[int, int, int]  # vertex, next vertex, neighbour label (-1: no triangle there)

CORNER_DEG = 45.0  # a border that turns by this at a vertex, and by three times what it turns at
CORNER_TURNS = 3.0  # the two beside it, has a corner there,
SQUARE_DEG = 75.0  # ... beside a B-spline any that turns by this: no curve is sampled so coarsely
TORN = 0.6  # of its length: the two ends of a piece of a border move apart by no more
ROOM = 0.05  # of its size: a border of which some points are left out changes by no more


def region_borders(
    T: np.ndarray, labels: np.ndarray
) -> tuple[dict[int, list[list[HalfEdge]]], set[int]]:
    """Per region its border loops in the triangles' orientation (material on the left for an
    outward-oriented mesh), and the vertices that some region passes more than once. One pass
    over the mesh for all regions.

    A pit whose rim touches the rim of the face around it in a point takes the face's border
    through that vertex twice. So a loop follows the region's own triangles round every vertex,
    and is cut where it comes to a vertex again: no loop passes a vertex twice, and no half-edge
    is lost (report 39: with one successor per vertex the second half-edge overwrote the first,
    and the largest face of such a part was given up for its broken wire)."""
    e = np.asarray(T, np.int64)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)  # 3 t + i: of triangle t
    if not len(e):
        return {}, set()
    lab = np.repeat(np.asarray(labels), 3)
    n = int(e.max()) + 1
    key, back = e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0]
    order = np.argsort(key, kind="stable")
    at = np.searchsorted(key[order], back, side="right") - 1
    found = at >= 0
    found[found] = key[order][at[found]] == back[found]
    twin = np.where(found, order[np.maximum(at, 0)], -1)
    other = np.where(found, lab[twin], -1)
    border = other != lab
    after = np.arange(len(e)) + np.tile([1, 1, -2], len(e) // 3)  # in its triangle
    out = np.flatnonzero(border)
    to = after[out]  # the border half-edge that leaves the end vertex, through the region's fan
    turn = np.flatnonzero(~border[to])
    for _ in range(int(np.bincount(e[:, 0]).max())):
        if not len(turn):
            break
        to[turn] = after[twin[to[turn]]]
        turn = turn[~border[to[turn]]]
    follows = dict(zip(out.tolist(), to.tolist(), strict=True))
    for i in out[turn].tolist():  # a fan without an end: no manifold, the loop stays open
        del follows[i]
    loops: dict[int, list[list[HalfEdge]]] = {}
    seen: set[int] = set()
    for start in out[np.lexsort((e[out, 0], lab[out]))].tolist():
        if start in seen:
            continue
        run, h = [], start
        while h is not None and h not in seen:
            seen.add(h)
            run.append((int(e[h, 0]), int(e[h, 1]), int(other[h])))
            h = follows.get(h)
        loops.setdefault(int(lab[start]), []).extend(_simple(run))
    for ls in loops.values():
        ls.sort(key=lambda loop: loop[0][0])
    twice = {v for ls in loops.values()
             for v, k in Counter(h[0] for loop in ls for h in loop).items() if k > 1}  # fmt: skip
    return loops, twice


def held_corners(V: np.ndarray, loops: dict, placed: dict[int, np.ndarray],
                 firm=frozenset()) -> set[int]:  # fmt: skip
    """The corners that stay at their mesh vertices, on a mesh whose vertices are the part's own
    points. ``loops``: per region its borders as ``(chain, neighbour)`` segments; ``placed``: the
    corners on their surfaces; ``firm``: those that are not to be changed.

    Where surfaces that only stand in for a part's faces meet, their common point is some 0.1 mm
    beside the vertex, and a fine mesh has borders of 0.005 mm there: their ends changed places or
    fell on one another, and the face had no outline (a turbine blade: 58 of 145 faces that failed,
    four of its walls among them). The vertex is as near to all the surfaces as the fits are. So no
    move may change such a piece by more than ``TORN`` of its length, or turn it by more than about
    thirty degrees."""
    ends = np.array(sorted({(min(c[0], c[-1]), max(c[0], c[-1])) for ls in loops.values()
                            for loop in ls for c, _nb in loop if c[0] != c[-1]}),
                    dtype=np.int64).reshape(-1, 2)  # fmt: skip
    names = np.array(sorted(placed))
    move = np.array([placed[v] - V[v] for v in names.tolist()]).reshape(-1, 3)
    i, j = np.searchsorted(names, ends).T
    long = np.linalg.norm(V[ends[:, 1]] - V[ends[:, 0]], axis=1)
    still, fixed = np.zeros(len(names), bool), np.isin(names, list(firm))
    while True:  # (a corner that goes back may tear the next piece)
        torn = np.linalg.norm(move[j] - move[i], axis=1) > TORN * long
        torn &= ~(still | fixed)[i] | ~(still | fixed)[j]
        if not torn.any():
            return set(names[still].tolist())
        still[np.r_[i[torn], j[torn]]] = True
        still &= ~fixed
        move[still] = 0.0


def region_triangles(labels: np.ndarray, regions) -> dict[int, np.ndarray]:
    """The triangles of each of ``regions``, ascending (``labels``: per triangle its region)."""
    order = np.argsort(labels, kind="stable")
    at = np.asarray(labels)[order]
    return {r: order[np.searchsorted(at, r) : np.searchsorted(at, r, side="right")]
            for r in regions}  # fmt: skip


def needed(X: np.ndarray, room: float) -> np.ndarray:
    """Which points of the chain ``X`` its shape needs: the ends (of a closed one the point
    farthest from them too) and those without which it would be off by more than ``room``, which
    is no more than ``ROOM`` of its size."""
    last, room = len(X) - 1, min(room, ROOM * float(np.ptp(X, axis=0).max()))
    if room <= 0.0 or last < 2:
        return np.ones(len(X), bool)
    far = int(np.linalg.norm(X - X[0], axis=1).argmax()) if np.array_equal(X[0], X[-1]) else last
    keep, todo = np.zeros(len(X), bool), [(0, far), (far, last)]
    keep[[0, far, last]] = True
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        way, q = X[b] - X[a], X[a + 1 : b] - X[a]
        at = np.clip(q @ way / max(float(way @ way), 1e-300), 0.0, 1.0)
        off = np.linalg.norm(q - at[:, None] * way, axis=1)
        k = a + 1 + int(off.argmax())
        if off[k - a - 1] > room:
            keep[k] = True
            todo += [(a, k), (k, b)]
    return keep


def _simple(run: list[HalfEdge]) -> list[list[HalfEdge]]:
    """A closed run of half-edges cut where it passes a vertex again; every loop from its vertex
    of smallest index."""
    out, left = [], []
    at: dict[int, int] = {}
    for h in run:
        k = at.get(h[0])
        if k is not None:
            out.append(left[k:])
            for q in left[k:]:
                del at[q[0]]
            left = left[:k]
        at[h[0]] = len(left)
        left.append(h)
    out.append(left)
    firsts = [min(range(len(loop)), key=lambda i, loop=loop: loop[i][0]) for loop in out]
    return [loop[i:] + loop[:i] for loop, i in zip(out, firsts, strict=True)]


def sharp_corners(
    V: np.ndarray, borders: dict[int, list[list[HalfEdge]]], free=frozenset(), sides=frozenset()
) -> set[int]:
    """The vertices at which a border turns a corner between the same two regions, on a mesh whose
    vertices are the part's own points. Such a border is several edges, not one: a curve through a
    corner swings out beside it (by 0.014 and 0.067 mm on the ends of fillets of 0.14 mm whose
    neighbour, a B-spline, had taken two faces of the part, or the fillet's last row).

    A coarsely sampled curve turns at every vertex, and the same way. Between analytic surfaces a
    turn there and back is a step of the labels, not of the edge: their intersection has none.
    Beside a B-spline region (``free``) the edge goes where the labels go. ``sides``: closed sides,
    whose closed borders stay whole."""
    out: set[int] = set()
    for r, loops in borders.items():
        for loop in loops:
            nb = np.array([h[2] for h in loop])
            if len(loop) < 3 or (np.all(nb == nb[0]) and sides & {r, int(nb[0])}):
                continue
            step = np.diff(np.asarray(V)[[h[0] for h in [*loop, loop[0]]]], axis=0)
            step /= np.maximum(np.linalg.norm(step, axis=1), 1e-300)[:, None]
            last = np.roll(step, 1, axis=0)
            axis = np.cross(last, step)
            turn = np.degrees(np.arctan2(np.linalg.norm(axis, axis=1), (last * step).sum(1)))
            turn[nb != np.roll(nb, 1)] = 0.0  # (the neighbour changes: cut there as it is)
            loose = np.isin(nb, list(free)) | (r in free)
            beside = np.zeros(len(turn))
            for k in (1, -1):
                same = (axis * np.roll(axis, k, axis=0)).sum(1) > 0.0
                beside = np.maximum(beside, np.where(same | ~loose, np.roll(turn, k), 0.0))
            sharp = (turn >= CORNER_DEG) & (turn >= CORNER_TURNS * beside)
            sharp |= loose & (turn >= SQUARE_DEG)
            out.update(loop[i][0] for i in np.flatnonzero(sharp).tolist())
    return out


def start_key(v: int) -> int:
    """Order of the possible start vertices of a closed boundary edge: a fixed scramble of the
    vertex index. The smallest index itself would put the starts of the two circles of a band
    face (a cylinder between two closed edges) on one line: a tessellation numbers the original
    seam's vertices first. ``ShapeFix_Face`` closes such a face with a seam through one start
    vertex, which then split the other circle a fraction of a micrometre from its start: sewing
    made that piece a degenerated edge, and a STEP file has none (the edge was lost in the
    round trip)."""
    return (int(v) * 2654435761) % 4294967296


def border_segments(loop: list[HalfEdge], corners=frozenset()) -> list[tuple[list[int], int]]:
    """Split a loop where the neighbour changes and at the vertices ``corners`` (those a region
    passes twice, which every edge there has to share, and those where the border turns a corner,
    ``sharp_corners``): (vertex chain, neighbour) segments. A loop
    without such a place is one closed segment starting at the vertex of smallest ``start_key``
    (the same vertex from both faces of the edge)."""
    nbs = [h[2] for h in loop]
    cut = [i for i in range(len(loop)) if nbs[i] != nbs[i - 1] or loop[i][0] in corners]
    if not cut:
        k = int(np.argmin([start_key(h[0]) for h in loop]))
        rot = loop[k:] + loop[:k]
        return [([h[0] for h in rot] + [rot[0][0]], nbs[0])]
    segs = []
    for j, i0 in enumerate(cut):
        i1 = cut[(j + 1) % len(cut)]
        idx = list(range(i0, i1 if i1 > i0 else i1 + len(loop)))
        chain = [loop[i % len(loop)][0] for i in idx] + [loop[i1 % len(loop)][0]]
        segs.append((chain, nbs[i0]))
    return segs


__all__ = ["border_segments", "held_corners", "needed", "region_borders", "region_triangles",
           "sharp_corners", "start_key"]  # fmt: skip
