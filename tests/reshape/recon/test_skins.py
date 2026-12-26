"""A skin of next to no thickness that a cut left over: of a large mesh the solid is taken without
it, and the report says so (report 42)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Pnt, gp_Vec

from reshape.api import Status, reconstruct_mesh
from reshape.kernel import ShapeHandle, facets, tessellate
from reshape.pipeline import mode1
from reshape.recon import accept, blame
from reshape.recon import reconstruct as R
from reshape.recon.skins import skins

TAU = 0.05


def _slotted(*heights: float):
    """A block of 60 x 30 x 10 mm with a slot of 10 x 10 mm from below. Its floor is at the first of
    the two ``heights`` at x = 10 and at the second at x = 20: it leaves through the top halfway and
    ends 0.014 mm below it, a skin over the other half."""
    a, b = heights or (10.014, 9.986)
    w = BRepBuilderAPI_MakePolygon()
    for x, z in ((10, -1), (20, -1), (20, b), (10, a)):
        w.Add(gp_Pnt(float(x), 5.0, float(z)))
    w.Close()
    slot = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w.Wire()).Face(), gp_Vec(0, 10, 0))
    block = BRepPrimAPI_MakeBox(60.0, 30.0, 10.0).Shape()
    return ShapeHandle.from_shape(BRepAlgoAPI_Cut(block, slot.Shape()).Shape(), "test")


def _network(handle):
    """Its mesh, and its planes with the floor of the slot in the region of the top."""
    m = tessellate(handle, 0.01)
    V, T, labels = m.vertices, m.triangles, m.face_index.copy()
    fits = {}
    for r in np.unique(labels).tolist():
        a, b, c = V[T[labels == r][0]]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        fits[r] = ("plane", {"n": n, "d": float(n @ a)})
    up = {r: f[1]["n"][2] for r, f in fits.items()}
    height = {r: V[T[labels == r]][:, :, 2].mean() for r in fits}
    top = max(up, key=lambda r: up[r])
    (floor,) = [r for r in fits if up[r] < -0.99 and height[r] > 9.0]
    labels[labels == floor] = top
    del fits[floor]
    return V, T, labels, fits, top


def test_a_point_is_on_a_skin_where_the_other_side_is_near():
    V, T, labels, fits, top = _network(_slotted())
    X = np.array([[17.0, 10.0, 10.0], [17.0, 10.0, 9.9944], [30.0, 10.0, 10.0], [5.0, 3.0, 0.0]])
    of = np.array([_under(V, T, labels == top, x) for x in X[:3]] + [int(np.argmin(
        np.abs(V[T][:, :, 2]).max(axis=1)))])  # fmt: skip
    on, (told,) = skins(V, T, labels, fits, TAU, X, of)
    assert on.tolist() == [True, True, False, False]
    assert told["region"] == top
    assert told["area_mm2"] == pytest.approx(50.0, rel=1e-3)
    assert told["thickest_mm"] == pytest.approx(0.014, rel=1e-3)
    assert 15.0 < told["at"][0] < 20.0
    on, told = skins(V, T, labels, fits, 0.001, X, of)  # thicker than that
    assert not on.any()
    assert told == []


def _under(V, T, some, x):
    """The triangle of ``some`` that ``x`` is on."""
    t = V[T]
    a, b, c = (t[:, k, :2] for k in range(3))

    def side(p, q):
        return (q[:, 0] - p[:, 0]) * (x[1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (x[0] - p[:, 0])

    s = np.stack([side(a, b), side(b, c), side(c, a)])
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    off = np.abs(np.einsum("ij,ij->i", x - t[:, 0], n))
    hit = some & ((s >= -1e-9).all(axis=0) | (s <= 1e-9).all(axis=0)) & (off < 1e-3)
    return int(np.flatnonzero(hit)[0])


def _checked(V, T, labels, fits):
    return R.checked_solid(V, T, labels, fits, [], fit_tol_mm=TAU, sew_tol_mm=0.01)


def test_a_large_mesh_gets_its_solid_without_the_skin_and_a_small_one_a_faceted_top(monkeypatch):
    V, T, labels, fits, top = _network(_slotted())
    handle, info, kept, free = _checked(V, T, labels, fits)
    assert handle is not None
    assert free == [top]  # as before: the solid with all faces does not reach the skin
    assert "the mesh is" in info["assembly_feedback"][0]["solid"]
    assert "skins" not in info
    monkeypatch.setattr(R, "MOST_FACETS", 10)
    handle, info, kept, free = _checked(V, T, labels, fits)
    assert handle is not None
    assert free == []
    assert set(kept) == set(fits)
    (told,) = info["skins"]
    assert told["region"] == top
    assert told["area_mm2"] == pytest.approx(50.0, rel=1e-3)
    assert info["distance_of_mesh_mm"] > 2.0  # what was measured stays as it is
    json.dumps(info["skins"])


def test_a_solid_that_misses_more_than_a_skin_is_refused():
    """The floor of the slot ends 0.12 mm under the top: that is a wall."""
    V, T, labels, fits, _ = _network(_slotted(10.12, 9.88))
    asked = []

    def skin(X, of):
        on, told = skins(V, T, labels, fits, TAU, X, of)
        asked.append((X, on))
        return on, told

    seen = accept.examine(_slotted(11.0, 11.0), V, T, 0.2, 0.1, skin)  # cut through
    assert "the mesh is" in seen.failed
    assert len(seen.missed)
    ((X, on),) = asked
    thick = 0.024 * (X[:, 0] - 15.0)  # it is missed where it is thicker than the tolerance
    assert on[thick < TAU - 1e-3].all()
    assert not on[thick > TAU + 1e-3].any()
    assert 0 < on.sum() < len(on)


def test_the_region_of_a_missed_triangle_is_named_without_a_look_at_the_faces(monkeypatch):
    """The solid is nowhere too far from the mesh then, whatever its samples say."""

    def never(*_a, **_k):
        raise AssertionError("the faces were sampled")

    monkeypatch.setattr(blame, "sample_faces", never)
    monkeypatch.setattr(blame, "faces_of_regions", never)
    V, T, labels, fits, top = _network(_slotted())
    missed = np.flatnonzero(labels == top)[:3]
    found = blame.suspects(_slotted(), V, T, labels, sorted(fits), 0.2, missed)
    assert found == {top: "the solid does not reach 3 of its triangles"}


def _stl(path, V, T):
    t = V[T]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    row = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("x", "<u2")])
    row["n"], row["v"] = normal, t
    path.write_bytes(b"\0" * 80 + np.uint32(len(T)).tobytes() + row.tobytes())
    return path


def test_the_run_warns_of_the_skin_it_left_out(tmp_path, monkeypatch):
    V, T, *_ = _network(_slotted())
    real = R.sort_out

    def joined(V, T, table, sharp, labels, fits, **k):
        """The two sides of the skin are one region, as those of the turbine blade were."""
        labels, fits, info = real(V, T, table, sharp, labels, fits, **k)
        z = {r: V[T[labels == r]][:, :, 2] for r in fits}
        high = [r for r in fits if z[r].min() > 9.9]
        top = max(high, key=lambda r: np.count_nonzero(labels == r))
        gone = [r for r in high if r != top]
        labels = np.where(np.isin(labels, gone), top, labels)
        return labels, {r: f for r, f in fits.items() if r not in gone}, info

    monkeypatch.setattr(R, "sort_out", joined)
    for module in (facets, mode1, R):
        monkeypatch.setattr(module, "MOST_FACETS", 10)
    r = reconstruct_mesh(_stl(tmp_path / "slot.stl", V, T), tolerance="coarse",
                         output_dir=tmp_path / "job", design_intent=False)  # fmt: skip
    (issue,) = r.issues_with("BREP.SKIN_LEFT_OUT")
    assert "a skin of 50 mm^2" in issue.message
    assert issue.measured == pytest.approx(0.014, rel=1e-2)
    assert issue.limit == pytest.approx(TAU)
    assert r.status is not Status.SUCCESS
