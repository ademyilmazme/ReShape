"""The borders of a segmented mesh's regions: half-edges, loops, and segments by neighbour."""

from __future__ import annotations

import numpy as np


def region_borders(T: np.ndarray, labels: np.ndarray) -> dict[int, dict[int, tuple[int, int]]]:
    """Per region its border half-edges ``{vertex: (next vertex, neighbour label)}`` (-1: no
    triangle there), in the triangles' orientation. One pass over the mesh for all regions."""
    e = np.asarray(T, np.int64)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    lab = np.repeat(np.asarray(labels), 3)
    n = int(e.max()) + 1 if len(e) else 1
    key = e[:, 0] * n + e[:, 1]
    order = np.argsort(key, kind="stable")
    back = e[:, 1] * n + e[:, 0]
    # the last half-edge of that key, as a dictionary filled in triangle order keeps it
    at = np.searchsorted(key[order], back, side="right") - 1
    found = at >= 0
    found[found] = key[order][at[found]] == back[found]
    other = np.where(found, lab[order][np.maximum(at, 0)], -1)
    border = np.flatnonzero(~found | (other != lab))
    out: dict[int, dict[int, tuple[int, int]]] = {}
    for r, x, y, nb in zip(lab[border].tolist(), e[border, 0].tolist(), e[border, 1].tolist(),
                           other[border].tolist(), strict=True):  # fmt: skip
        out.setdefault(r, {})[x] = (y, nb)
    return out


def border_loops(nxt: dict[int, tuple[int, int]]) -> list[list[tuple[int, int, int]]]:
    """Boundary loops of a region (its ``region_borders``) as (vertex, next vertex, neighbour
    label) half-edges, in the triangles' orientation (material on the left for an
    outward-oriented mesh)."""
    loops, seen = [], set()
    for start in sorted(nxt):
        if start in seen:
            continue
        loop, v = [], start
        while v not in seen and v in nxt:
            seen.add(v)
            w, nb = nxt[v]
            loop.append((v, w, nb))
            v = w
        loops.append(loop)
    return loops


def start_key(v: int) -> int:
    """Order of the possible start vertices of a closed boundary edge: a fixed scramble of the
    vertex index. The smallest index itself would put the starts of the two circles of a band
    face (a cylinder between two closed edges) on one line: a tessellation numbers the original
    seam's vertices first. ``ShapeFix_Face`` closes such a face with a seam through one start
    vertex, which then split the other circle a fraction of a micrometre from its start: sewing
    made that piece a degenerated edge, and a STEP file has none (the edge was lost in the
    round trip)."""
    return (int(v) * 2654435761) % 4294967296


def border_segments(loop: list[tuple[int, int, int]]) -> list[tuple[list[int], int]]:
    """Split a loop where the neighbour changes: (vertex chain, neighbour) segments. A loop with
    one neighbour is one closed segment starting at the vertex of smallest ``start_key`` (the
    same vertex from both faces of the edge)."""
    nbs = [h[2] for h in loop]
    cut = [i for i in range(len(loop)) if nbs[i] != nbs[i - 1]]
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


__all__ = ["border_loops", "border_segments", "region_borders", "start_key"]
