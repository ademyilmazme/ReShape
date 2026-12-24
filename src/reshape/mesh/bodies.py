"""How many bodies a closed mesh holds: Mode 1 and the Retopology workspace build one solid.

The parts of a closed mesh that no edge connects are the outsides of bodies and the walls of
cavities. A wall encloses a negative volume (the material is outside it) and lies in the material
of a body. One that does not is the outside of a body of its own with its triangles turned
inwards: a ball loose in a hollow ball. Built into one solid that is valid for the kernel's own
check (``kernel.shells``)."""

from __future__ import annotations

import numpy as np
import trimesh


def count_bodies(mesh: trimesh.Trimesh) -> int:
    """The number of bodies of a closed, consistently oriented mesh."""
    part = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    n = int(part.max()) + 1
    if n == 1:
        return 1
    X = np.asarray(mesh.triangles, float)
    X = X - X.reshape(-1, 3).mean(axis=0)
    parts = [X[part == i] for i in range(n)]
    boxes = [(Q.min(axis=(0, 1)), Q.max(axis=(0, 1))) for Q in parts]
    bodies = 0
    for i, Q in enumerate(parts):
        across = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
        if np.einsum("ij,ij->", Q[:, 0], across) > 0.0:
            bodies += 1
            continue
        # parts may touch at a vertex, but not in the middle of a triangle
        p = Q[int(np.argmax(np.linalg.norm(across, axis=1)))].mean(axis=0)
        around = [parts[j] for j, (lo, hi) in enumerate(boxes)
                  if j != i and (p >= lo).all() and (p <= hi).all()]  # fmt: skip
        bodies += round(sum(winding(R, p) for R in around)) != 1
    return bodies


def winding(X: np.ndarray, p: np.ndarray) -> float:
    """How many times the triangles ``X`` ``(m, 3, 3)`` go round the point ``p``: 1 inside a closed
    surface, 0 outside it, -1 in a cavity seen from its wall (their solid angles over 4 pi)."""
    a, b, c = np.moveaxis(X - p, 1, 0)
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)  # noqa: E731
    up = dot(a, np.cross(b, c))
    down = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
    return float(np.arctan2(up, down).sum() / (2.0 * np.pi))


__all__ = ["count_bodies", "winding"]
