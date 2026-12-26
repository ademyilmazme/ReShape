"""A slanted hole through a plate with two freeform sides: its two rims begin on one line of it,
and where the kernel cuts one, both parts get curves of their own (``kernel.rims``,
``kernel.pieces``)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from scipy.interpolate import make_interp_spline

from reshape.kernel import build, splines
from reshape.kernel.build import analytic_solid
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.facearea import face_area
from reshape.kernel.io import read_step, write_step
from reshape.kernel.queries import volume
from reshape.recon.bsurface import FreeformSurface

R, HALF, N, RINGS = 2.0, 8.0, 48, 6  # of the hole, the plate, points round it, between rim and side
AXIS = np.array([0.35, 0.2, 1.0]) / np.linalg.norm([0.35, 0.2, 1.0])


def _top(x, y):
    return 6.0 + 0.02 * x**2 - 0.015 * x * y + 0.002 * y**3


def _bottom(x, y):
    return -5.0 - 0.018 * y**2 + 0.02 * x * y + 0.001 * x**3


def _patch(f) -> FreeformSurface:
    """``z = f(x, y)`` over the plate and a little more: a cubic, exactly."""
    s = np.linspace(-HALF - 1.0, HALF + 1.0, 4)
    u = np.linspace(0.0, 1.0, 4)
    x, y = np.meshgrid(s, s, indexing="ij")
    su = make_interp_spline(u, np.stack([x, y, f(x, y)], axis=-1), k=3)
    sv = make_interp_spline(u, np.moveaxis(su.c, 1, 0), k=3)
    a = np.linspace(0.05, 0.95, 15)
    uv = np.array([[p, q] for p in a for q in a])
    bare = FreeformSurface(np.moveaxis(sv.c, 1, 0), su.t, sv.t, np.zeros((1, 3)),
                           np.zeros((1, 2)), "pca")  # fmt: skip
    return FreeformSurface(bare.poles, su.t, sv.t, bare.evaluate(*uv.T), uv, "pca")


def _outline() -> np.ndarray:
    """``N`` points round the square plate, its corners among them."""
    side = np.linspace(-HALF, HALF, N // 4 + 1)[:-1]
    full = np.full(N // 4, HALF)
    ring = np.r_[np.c_[full, side], np.c_[-side, full], np.c_[-full, -side], np.c_[side, -full]]
    return np.roll(ring, -N // 8, axis=0)


def _plate() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Its mesh, the face of each triangle and the surfaces: top, bottom, hole, four sides."""
    e1 = np.cross(AXIS, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    t = 2.0 * np.pi * np.arange(N) / N
    foot = R * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * np.cross(AXIS, e1))
    V, rings = [], []
    for f in (_top, _bottom):
        s = np.zeros(N)
        for _ in range(60):  # along the lines of the hole to the surface
            p = foot + s[:, None] * AXIS
            s += (f(p[:, 0], p[:, 1]) - p[:, 2]) / AXIS[2]
        rim = (foot + s[:, None] * AXIS)[:, :2]
        for k in range(RINGS + 1):
            xy = rim + (_outline() - rim) * k / RINGS
            rings.append(len(V) * N + np.arange(N))
            V.append(np.c_[xy, f(xy[:, 0], xy[:, 1])])
    T, labels = [], []

    def band(a, b, label) -> None:
        for i in range(N):
            j = (i + 1) % N
            T.extend([[a[i], a[j], b[j]], [a[i], b[j], b[i]]])
            labels.extend([label if np.isscalar(label) else label[i]] * 2)

    top, bottom = rings[: RINGS + 1], rings[RINGS + 1 :]
    for a, b in zip(top[1:], top[:-1], strict=True):
        band(a, b, 0)
    for a, b in zip(bottom[:-1], bottom[1:], strict=True):
        band(a, b, 1)
    band(top[0], bottom[0], 2)
    V, out = np.concatenate(V), _outline()
    mid = 0.5 * (out + np.roll(out, -1, axis=0))
    normals = np.array([[1.0, 0, 0], [0, 1.0, 0], [-1.0, 0, 0], [0, -1.0, 0]])
    band(bottom[-1], top[-1], 3 + (mid @ normals[:, :2].T).argmax(axis=1))
    fits = {0: ("bspline", {"surface": _patch(_top)}), 1: ("bspline", {"surface": _patch(_bottom)}),
            2: ("cylinder", {"p0": np.zeros(3), "a": AXIS, "R": R})}  # fmt: skip
    fits |= {3 + i: ("plane", {"n": n, "d": HALF}) for i, n in enumerate(normals)}
    return V, np.array(T), np.array(labels), fits


def _mesh_volume(V, T) -> float:
    a, b, c = V[T].transpose(1, 0, 2)
    return abs(float((a * np.cross(b, c)).sum())) / 6.0


def _edges_of(face) -> list:
    out, ex = [], TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        out.append(topods.Edge(ex.Current()))
        ex.Next()
    return out


def _on_parts(handle) -> list:
    """The edges on a part of their spline."""
    out = []
    for name in handle.index.edges:
        curve, a, b = BRep_Tool.Curve(handle.index.edge(name))
        whole = splines.untrimmed(curve)
        if whole.DynamicType().Name() == "Geom_BSplineCurve" and (
                b - a < whole.LastParameter() - whole.FirstParameter() - 1e-9):  # fmt: skip
            out.append(name)
    return out


def _hole(handle):
    return handle.index.face(next(f for f in handle.index.faces
                                  if handle.index.surface_type(f) == "cylinder"))  # fmt: skip


def test_the_two_rims_of_a_hole_begin_on_one_line_of_it():
    V, T, labels, fits = _plate()
    handle, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01)
    assert handle is not None, info
    assert analyzer_report(handle).valid
    assert not closure_report(handle).free_edges
    assert len(handle.index.faces) == 7
    assert len(handle.index.edges) == 12 + 2 + 1  # of the plate, the rims, and one seam
    assert len(_edges_of(_hole(handle))) == 2 + 2  # (the seam from both sides)
    assert volume(handle) == pytest.approx(_mesh_volume(V, T), rel=5e-3)


def test_the_parts_of_a_cut_rim_have_curves_of_their_own(monkeypatch, tmp_path):
    """The rims begin where they turn sharpest, as those of a wall with corners at an end do."""
    monkeypatch.setattr(build, "tube_lines", lambda *_: {})
    V, T, labels, fits = _plate()
    handle, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01)
    assert handle is not None, info
    assert analyzer_report(handle).valid
    assert len(handle.index.edges) == 12 + 3 + 1
    assert not _on_parts(handle)
    write_step(handle, tmp_path / "plate.step")
    back = read_step(tmp_path / "plate.step", stage="test").handle
    assert len(back.index.edges) == 16
    assert face_area(_hole(back)) == pytest.approx(face_area(_hole(handle)), rel=1e-5)
