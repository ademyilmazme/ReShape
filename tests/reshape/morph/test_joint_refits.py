"""Refits of analytic faces that touch: smooth where the part is, with the sizes it had (report
39)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from scipy.spatial import cKDTree

from reshape.core.config import Mode3Options
from reshape.geometry.bcurve import Curve
from reshape.geometry.bspline import Patch
from reshape.geometry.primitives import AnalyticFace, primitive_distance, primitive_normal
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import edge_curves, nurbs_convert
from reshape.kernel.sampling import area_samples
from reshape.morph.associate import associate
from reshape.morph.edges import EdgeMorph
from reshape.morph.faces import Boundary, g1_correct, solve_face
from reshape.morph.network import MorphNetwork
from reshape.morph.plan import KEEP, MORPH, FacePlan, kept, plan_faces, revert
from reshape.morph.transfer import run_transfer
from reshape.surfnet import Contact, EdgeInput

TARGET, R = 0.1, 3.0


def _part(edges=None):
    """A box of 24 x 16 x 10 mm with these edges rounded at 3 mm (all without a list)."""
    box = BRepPrimAPI_MakeBox(24.0, 16.0, 10.0).Shape()
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(box, TopAbs_EDGE, m)
    mk = BRepFilletAPI_MakeFillet(box)
    for i in edges or range(1, m.Size() + 1):
        mk.Add(R, topods.Edge(m.FindKey(i)))
    ref = ShapeHandle.from_shape(mk.Shape(), "rounded", prefix="ref")
    return ref, nurbs_convert(ref)


def _nodes(ref, model, step: float = 1.0) -> np.ndarray:
    """Points ``step`` mm apart on the faces and the edges."""
    P = [area_samples(ref, step)[0]]
    P += [c.curve.evaluate(np.linspace(c.a, c.b, 15)) for c in edge_curves(model).values()
          if c.curve is not None]  # fmt: skip
    return np.unique(np.round(np.vstack(P), 9), axis=0)


def _transfer(ref, model, X, U):
    assoc = associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    opts = Mode3Options()
    plans = plan_faces(model, ref, assoc, X, U, opts, TARGET)
    return plans, run_transfer(model, assoc, U, opts, target_mm=TARGET, plans=plans)


def _kinks(model, tr) -> dict[tuple[int, int], float]:
    """Per pair of kept faces beside a smooth edge: the largest angle between them along it, at
    the points of the solved edge (degrees)."""
    keep, out = kept(tr.plans), {}
    for e in model.g1_edges:
        a, b = sorted(set(model.handle.index.edge_faces[e]))
        if a in keep and b in keep:
            s = tr.skeleton.edges[e]
            P = s.curve.evaluate(np.linspace(s.a, s.b, 25))
            n = [primitive_normal(keep[k].kind, keep[k].kernel_frame(), P) for k in (a, b)]
            c = np.abs(np.einsum("ij,ij->i", *n))
            out[a, b] = math.degrees(math.acos(min(1.0, float(c.min()))))
    return out


@pytest.mark.parametrize("way", [1.0, -1.0])
def test_a_fillet_that_moves_sideways_stays_tangent_to_its_walls(way):
    """The nodes of a fillet move by 0.03 mm along its middle normal, those of the walls stay.
    Its own refit cuts into a wall at more than 5 degrees, or does not reach it at all."""
    ref, model = _part([1])
    X = _nodes(ref, model)
    cyl = next(k for k, s in enumerate(ref.index.surface_types) if s == "cylinder")
    assoc = associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    on = np.unique(assoc.node[assoc.rows_of(cyl)])
    centre = X[on].mean(axis=0)
    out = centre - X.mean(axis=0)
    out[np.argmax(np.ptp(X[on], axis=0))] = 0.0  # across the fillet
    U = np.zeros_like(X)
    U[on] = way * 0.03 * np.sign(out) / math.sqrt(2.0)
    plans, tr = _transfer(ref, model, X, U)
    assert set(kept(tr.plans)) == set(kept(plans)) == set(range(7))
    kinks = _kinks(model, tr)
    assert len(kinks) == 2
    assert max(kinks.values()) < 0.15
    f = kept(tr.plans)[cyl]
    miss = primitive_distance("cylinder", f.kernel_frame(), (X + U)[on])
    assert np.abs(miss).max() < 0.05
    own = plans[cyl].analytic.kernel_frame()
    for wall in (k for pair in kinks for k in pair if k != cyl):
        w = plans[wall].analytic.kernel_frame()
        c = abs((own["O"] - w["O"]) @ w["z"]) / own["R"]
        assert c > 1.0 if way < 0 else math.degrees(math.acos(c)) > 5.0


def test_all_corners_of_a_rounded_box_stay_smooth_under_noise():
    """Twelve fillets and eight balls, each fitted to noise of 0.004 mm on its own nodes: every
    face keeps its kind, and none of the 48 smooth edges gets a kink."""
    ref, model = _part()
    X = _nodes(ref, model)
    U = np.random.default_rng(12).normal(0.0, 0.004, X.shape)
    _, tr = _transfer(ref, model, X, U)
    assert len(kept(tr.plans)) == 26
    kinks = _kinks(model, tr)
    assert len(kinks) == 48
    assert max(kinks.values()) < 0.25
    assert tr.info["network"]["analytic_reverts"][-1]["joint"]["held"] == []


def test_a_face_whose_neighbours_are_given_up_has_its_own_refit_again():
    """The walls of a rounded edge draw the refit of the fillet towards them. When they become free
    faces nothing asks for that any more: it kept the refit adjusted to them, 0.0115 mm from its
    own one on SimJEB 345."""
    ref, model = _part([1])
    X = _nodes(ref, model)
    U = np.random.default_rng(3).normal(0.0, 0.004, X.shape)
    assoc = associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    plans = plan_faces(model, ref, assoc, X, U, Mode3Options(), TARGET)
    curves = {e: c for e, c in edge_curves(model).items() if c.curve is not None}
    still = {e: EdgeMorph(e, c.curve, 0 * c.curve.poles, c.a, c.b, c.v0, c.v1)
             for e, c in curves.items()}  # fmt: skip
    net = MorphNetwork(model, curves, still, np.zeros((len(ref.index.vertices), 3)), assoc, U,
                       TARGET)  # fmt: skip
    cyl = next(k for k, s in enumerate(ref.index.surface_types) if s == "cylinder")
    together, _ = net.adjust(plans)
    assert together[cyl].evidence["joint_change_mm"] > 1e-4
    alone, _ = net.adjust(revert(together, set(range(7)) - {cyl}, {}))
    assert alone[cyl].analytic.free is None
    for key, value in plans[cyl].analytic.refit.items():
        assert np.array_equal(alone[cyl].analytic.refit[key], value)
    assert "joint_change_mm" not in alone[cyl].evidence
    assert alone[cyl].evidence["fit_max_mm"] == pytest.approx(plans[cyl].evidence["fit_max_mm"])


def test_a_radius_that_the_nodes_do_not_show_is_the_reference_s():
    """Nodes on 2 degrees of a fillet only, with noise: the free fit takes a radius that is wrong
    by any factor. The plan keeps the radius of the part, and says so."""
    ref, model = _part([1])
    cyl = next(k for k, s in enumerate(ref.index.surface_types) if s == "cylinder")
    p = model.patches[cyl]
    s, t = np.meshgrid(np.linspace(0.49, 0.51, 4), np.linspace(0.02, 0.98, 30))
    lo, hi = np.array([p.u_range, p.v_range]).T
    a, b = (s.ravel(), t.ravel()) if p.p == 2 else (t.ravel(), s.ravel())
    strip = p.evaluate(lo[0] + (hi[0] - lo[0]) * a, lo[1] + (hi[1] - lo[1]) * b)
    P, _, face = area_samples(ref, 1.0)
    away = cKDTree(P[face == cyl]).query(P)[0] > 0.8
    X = np.vstack([strip, P[away]])
    U = np.random.default_rng(4).normal(0.0, 0.002, X.shape)
    assoc = associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    plan = plan_faces(model, ref, assoc, X, U, Mode3Options(), TARGET)[cyl]
    assert plan.evidence["sizes_held"]
    assert plan.analytic is not None
    assert plan.analytic.refit["R"] == pytest.approx(R, rel=0.01)
    assert "sizes of the reference" in plan.reason


def _strips(length: float = 20.0):
    """Two flat strips side by side along x, 6 mm and 1 mm wide, that share the edge y = 0."""
    out = []
    k, line = np.r_[[0.0] * 4, 0.25, 0.5, 0.75, [1.0] * 4], np.array([0.0, 0, 1, 1])
    g = np.array([k[i + 1 : i + 4].mean() for i in range(7)])
    for y in (-6.0, 1.0):
        P = np.array([[[length * s, 0.0, 0.0], [length * s, y, 0.0]] for s in g])
        out.append(Patch(P, np.ones((7, 2)), k, line, 3, 1))
    return out


def _solved(patch: Patch, k: int, bend, t: np.ndarray):
    """The strip with its nodes displaced by ``bend(x, y)`` in z, its shared edge held."""
    u, v = (g.ravel() for g in np.meshgrid(np.linspace(0, 1, 30), np.linspace(0.05, 1, 6)))
    X = patch.evaluate(u, v)
    uv = np.c_[t, 0 * t]
    P = patch.evaluate(t, 0 * t)
    b = Boundary(0, t, uv, np.c_[0 * t, 0 * t, bend(P[:, 0], 0 * t)], True, 1 - k)
    return solve_face(k, patch, np.c_[u, v], np.c_[0 * u, 0 * u, bend(X[:, 0], X[:, 1])],
                      lambda _: [b], None, 0.05, 0.0125, 3)  # fmt: skip


@pytest.mark.parametrize("limit", [0.05, np.inf])
def test_a_tangent_correction_goes_as_far_as_its_limit(limit):
    """Two strips bent by 5 degrees against each other at their common edge. Without a limit they
    become smooth; with one of 0.05 mm no pole moves farther, and most of the kink goes where that
    allows it (the narrow strip can turn, the wide one hardly)."""
    a, b = _strips()
    t = np.linspace(0.0, 1.0, 41)
    slope = math.radians(5.0)

    def bend(x, y):
        return np.where(y > 0, slope * y, 0.0) * np.sin(np.pi * x / 20.0)

    faces = {0: _solved(a, 0, bend, t), 1: _solved(b, 1, bend, t)}

    def uv_on(face, edge, s):
        return np.c_[s, 0 * s]

    out, info = g1_correct(faces, SimpleNamespace(), uv_on, limit)
    assert info["normal_jump_before_max_deg"] == pytest.approx(5.0, abs=0.4)
    move = [np.linalg.norm(out[k].morphed.poles - faces[k].morphed.poles, axis=2).max()
            for k in (0, 1)]  # fmt: skip
    if limit == np.inf:
        assert info["normal_jump_after_max_deg"] < 0.3
        assert max(move) > 0.05
        assert info["corrections_limited"] == {}
    else:
        assert info["normal_jump_after_max_deg"] < 0.6 * info["normal_jump_before_max_deg"]
        assert max(move) <= limit * (1 + 1e-9)
        assert info["corrections_limited"]
    for k in (0, 1):  # the edge stays where it is
        P = [f[k].morphed.evaluate(t, 0 * t) for f in (faces, out)]
        assert np.abs(P[1] - P[0]).max() < 1e-9


def _tip(lean: float, back: bool = False):
    """What a network knows of the corner at the origin where the narrow face 0 in z = 0 ends
    between the wall 1, y = 0, and the cylinder 2 that leans by ``lean``: edges 0 and 1 leave it
    along x, edge 2 between the walls the other way. ``back``: edge 1 runs towards the corner."""
    n = np.array([0.0, math.cos(lean), math.sin(lean)])
    x, z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    frames = {0: ("plane", {"O": np.zeros(3), "z": z, "x": x}),
              1: ("plane", {"O": np.zeros(3), "z": np.array([0.0, 1.0, 0.0]), "x": x}),
              2: ("cylinder", {"O": 10.0 * n, "z": np.cross(x, n), "x": x, "R": 10.0})}  # fmt: skip
    ends = {0: (0, 1), 1: (2, 0) if back else (0, 2), 2: (0, 3)}
    poles = {0: [[0, 0, 0], [2, 0, 0], [4, 0, 0]], 1: [[0, 0, 0], [2, 0, 0], [4, 0.8, 0]],
             2: [[0, 0, 0], [-2, 0, 0], [-4, 0, -1.0]]}  # fmt: skip
    inputs, contacts, before = {}, [], []
    for e, faces in {0: (0, 1), 1: (0, 2), 2: (1, 2)}.items():
        P = np.array(poles[e][::-1] if e == 1 and back else poles[e], float)
        curve = Curve(P, np.ones(3), np.array([0.0, 0, 0, 1, 1, 1]), 2)
        inputs[e] = EdgeInput(e, faces, 0.0, 1.0, *ends[e], curve, curve)
        before.append(curve.evaluate(np.linspace(0, 1, 5)))
        contacts.append(Contact(faces, before[-1], np.ones(5)))
    corners = {0: {0, 1, 2}, 1: {0, 1}, 2: {0, 2}, 3: {1, 2}}
    at = {0: np.zeros(3), 1: [4.0, 0, 0], 2: [4.0, 0.8, 0], 3: [-4.0, 0, -1.0]}
    for v, faces in corners.items():
        before.append(np.array(at[v], float)[None])
        contacts.append(Contact(tuple(sorted(faces)), before[-1], np.ones(1)))
    plans = tuple(FacePlan(k, KEEP, analytic=AnalyticFace(*f, f[1], None))
                  for k, f in frames.items())  # fmt: skip
    net = SimpleNamespace(inputs=inputs, contacts=contacts, before=before, vertex_faces=corners)
    net._narrow = lambda: MorphNetwork._narrow(net)
    return net, plans


@pytest.mark.parametrize("back", [False, True])
def test_the_tip_of_a_narrow_face_between_walls_that_cross_asks_for_a_common_line(back):
    net, plans = _tip(0.7, back)
    assert net._narrow() == {0: [(0, 1, 2)]}
    lines = [lines for _, lines in MorphNetwork._touch(net, plans)]
    assert lines[3] == ((0, 1, 2),)  # the contact of the corner, after those of three edges
    assert not any(lines[:3] + lines[4:])


def test_no_common_line_is_asked_for_where_walls_touch_or_one_is_free():
    net, plans = _tip(0.0)
    touching = MorphNetwork._touch(net, plans)
    assert not any(lines for _, lines in touching)
    assert (1, 2) in touching[3][0]  # one tangent plane instead
    net, plans = _tip(0.7)
    free = (*plans[:2], FacePlan(2, MORPH))
    assert not any(lines for _, lines in MorphNetwork._touch(net, free))
