"""Synthetic meshes of the Retopology tests: a box with a grid of quads per face, a closed
cylinder (side band and two capped ends), and the location of the benchmark meshes (Git-ignored
``data``, from ``RESHAPE_BENCH_DATA`` when set)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from reshape.retopo.network import Network

ROOT = Path(__file__).resolve().parents[3]
MESHES = (
    Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data"))) / "benchmarks/redesign/meshes"
)


def box_mesh(n: int = 8, size=(30.0, 20.0, 10.0)):
    """A box with an n x n grid of quads (two triangles each) on every face, outward wound;
    the face of every triangle."""
    index: dict[tuple, int] = {}
    V: list = []
    T, F = [], []

    def vid(p):
        key = tuple(np.round(p, 9))
        if key not in index:
            index[key] = len(V)
            V.append(p)
        return index[key]

    size = np.asarray(size, float)
    for f, (axis, side) in enumerate((a, s) for a in range(3) for s in (0, 1)):
        u, v = [k for k in range(3) if k != axis]
        for i in range(n):
            for j in range(n):
                q = []
                for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = np.zeros(3)
                    p[axis] = side * size[axis]
                    p[u] = (i + di) / n * size[u]
                    p[v] = (j + dj) / n * size[v]
                    q.append(vid(p))
                T += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                F += [f, f]
    V, T = np.array(V), np.array(T)
    nrm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    flip = (nrm * (V[T].mean(axis=1) - size / 2)).sum(1) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return V, T, np.array(F)


def cylinder_mesh(n_theta: int = 48, n_z: int = 24, r: float = 10.0, h: float = 30.0):
    """A closed cylinder about z: the side band (region 0, an n_theta x n_z grid) and the two
    ends as fans (regions 1 bottom, 2 top), outward wound. Vertex ``k * n_theta + i`` is at
    angle ``2 pi i / n_theta`` and height ``h k / n_z``."""
    V = [[r * np.cos(a), r * np.sin(a), h * k / n_z] for k in range(n_z + 1)
         for a in 2 * np.pi * np.arange(n_theta) / n_theta]  # fmt: skip

    def idx(k, i):
        return k * n_theta + i % n_theta

    T, L = [], []
    for k in range(n_z):
        for i in range(n_theta):
            T += [[idx(k, i), idx(k, i + 1), idx(k + 1, i + 1)],
                  [idx(k, i), idx(k + 1, i + 1), idx(k + 1, i)]]  # fmt: skip
            L += [0, 0]
    bottom, top = len(V), len(V) + 1
    V += [[0.0, 0.0, 0.0], [0.0, 0.0, h]]
    for i in range(n_theta):
        T += [[bottom, idx(0, i + 1), idx(0, i)], [top, idx(n_z, i), idx(n_z, i + 1)]]
        L += [1, 2]
    return np.array(V, float), np.array(T), np.array(L)


def nearest_vertex(net: Network, p) -> int:
    return int(np.argmin(np.linalg.norm(net.vertices - np.asarray(p, float), axis=1)))


@pytest.fixture
def make_box():
    """``make_box(n, size)``: the box mesh ``(V, T, F)``."""
    return box_mesh


@pytest.fixture
def make_cylinder():
    """``cylinder_mesh`` as a fixture (test modules do not import ``conftest``)."""
    return cylinder_mesh


@pytest.fixture
def vertex_at():
    """``vertex_at(net, p)``: the mesh vertex nearest the point ``p``."""
    return nearest_vertex


@pytest.fixture
def box() -> Network:
    V, T, F = box_mesh()
    return Network(V, T, F)


@pytest.fixture
def cylinder() -> Network:
    V, T, L = cylinder_mesh()
    return Network(V, T, L)


@pytest.fixture
def bench_mesh():
    """``bench_mesh(name)``: the path of a benchmark mesh, or the test is skipped."""

    def get(name: str) -> Path:
        p = MESHES / name
        if not p.is_file():
            pytest.skip(f"benchmark mesh {name} not available (set RESHAPE_BENCH_DATA)")
        return p

    return get
