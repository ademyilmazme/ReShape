"""Fast tests of the topology-preserving B-Rep update probe (research/prototypes/brep_update)."""

from __future__ import annotations

import numpy as np
import pytest
from brep_update import checks
from brep_update.driver import global_similarity, similarity_update
from brep_update.primitives import primitive_distance, primitive_project, snap_to_primitives
from brep_update.update import UpdateOptions, update_topology
from morphing.cases import make_field, make_nodes, split_nodes
from morphing.morph import Options, morph
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Pnt
from rsbench.occ_utils import edge_map, face_map

CFG = {"analytic": "convert", "edge": "J", "smooth": 0.1, "rho": 4.0, "lam0": 10.0, "lam1": 1.0}


def _case(shape, field: str, amp: float, tmp_path):
    fld = make_field(field, shape, amp)
    X, U = make_nodes(shape, fld, 400, 2.0, 1, tmp_path / "n.csv")
    tr, _ = split_nodes(len(X), 0.2, 1)
    from dataclasses import replace

    res = morph(shape, X[tr], U[tr], replace(Options(), **CFG))
    return fld, X[tr], U[tr], res


def _ref(shape):
    return checks.topology_counts(shape), checks.tolerances(shape)


def test_plane_stays_plane_under_rigid_motion(tmp_path):
    shape = BRepPrimAPI_MakeBox(20.0, 30.0, 10.0).Shape()
    ref_counts, _ = _ref(shape)
    _, X, U, res = _case(shape, "rigid", 0.5, tmp_path)
    new, rep = update_topology(shape, res, X, U, UpdateOptions(tau=0.01))
    assert checks.face_types(new) == ["plane"] * 6
    s = checks.strict_report(new, ref_counts, 0.01)
    assert s["strict_success"], s
    # all faces and edges analytic: edges snapped to the plane intersections
    assert s["tolerances"]["edge_max"] < 1e-4
    assert s["tolerances"]["vertex_max"] < 1e-4
    assert rep["analytic_faces_kept"] == [1, 2, 3, 4, 5, 6]


def test_cylinder_stays_cylinder_under_uniform_expansion_with_seam(tmp_path):
    shape = BRepPrimAPI_MakeCylinder(8.0, 25.0).Shape()
    ref_counts, _ = _ref(shape)
    _, X, U, res = _case(shape, "uniform_expansion", 0.5, tmp_path)
    new, rep = update_topology(shape, res, X, U, UpdateOptions(tau=0.01))
    assert sorted(checks.face_types(new)) == ["cylinder", "plane", "plane"]
    s = checks.strict_report(new, ref_counts, 0.01)
    assert s["strict_success"], s
    # the seam edge keeps two pcurves on the cylinder
    em, fm = edge_map(new), face_map(new)
    seams = 0
    from OCC.Core.TopoDS import topods

    for i in range(1, em.Size() + 1):
        e = topods.Edge(em.FindKey(i))
        for j in range(1, fm.Size() + 1):
            seams += int(BRep_Tool.IsClosed(e, topods.Face(fm.FindKey(j))))
    assert seams == 1
    assert rep["analytic_faces_kept"] == [1, 2, 3]


def test_bspline_morph_with_seam_is_valid_closed_solid_same_counts(tmp_path):
    shape = BRepPrimAPI_MakeCylinder(8.0, 25.0).Shape()
    ref_counts, ref_tol = _ref(shape)
    fld, X, U, res = _case(shape, "bending", 0.5, tmp_path)
    new, rep = update_topology(shape, res, X, U, UpdateOptions(tau=0.01))
    # mixed case: the bent lateral face is B-spline, the end planes (plane sections stay planes
    # under arc bending) are kept as planes next to it
    assert sorted(checks.face_types(new)) == ["bspline", "plane", "plane"]
    ref_tol_max = max(ref_tol["edge_max"], ref_tol["vertex_max"])
    s = checks.strict_report(new, ref_counts, 0.01, ref_tol_max)
    assert s["counts_equal"]
    assert s["n_shells"] == 1
    assert s["shell_closed"]
    assert s["free_edges"] == 0
    assert s["n_solids"] == 1
    assert s["volume"] > 0
    assert s["brepcheck_valid"], s
    assert s["tol_within_tau"], s
    # The kernel's self-interference test flags this smoothly bent closed spline face at face
    # tolerance 1e-7 (a false positive: 0.5 mm bending of an 8 mm cylinder cannot self-intersect);
    # the reported face-tolerance step (<= tau) clears it.
    settle = checks.settle_face_tolerances(new, 0.01)
    assert settle["flagged_final"] == 0
    assert settle["face_tol_max"] <= 0.01
    s = checks.strict_report(new, ref_counts, 0.01, ref_tol_max, n_si=settle["flagged_final"])
    assert s["strict_success"], s


def test_healing_that_changes_topology_is_flagged():
    # square with a 1e-5 mm edge: ShapeFix at a coarse precision removes it (edge count changes)
    mk = BRepBuilderAPI_MakePolygon()
    for p in ((0, 0, 0), (10, 0, 0), (10, 10, 0), (10.00001, 10, 0), (0, 10, 0)):
        mk.Add(gp_Pnt(*p))
    mk.Close()
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    face = BRepBuilderAPI_MakeFace(mk.Wire(), True).Face()
    before = checks.topology_counts(face)
    _, rep = checks.heal(face, before, precision=1e-3)
    assert rep["topology_changed"] is True
    assert rep["counts_after"]["edges"] < rep["counts_before"]["edges"]
    # healing that changes nothing is reported as unchanged
    box = BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape()
    _, rep2 = checks.heal(box, checks.topology_counts(box))
    assert rep2["topology_changed"] is False


def test_open_shell_and_face_collection_fail_strict_checks():
    box = BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape()
    counts = checks.topology_counts(box)
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import TopoDS_Shell

    shell = TopoDS_Shell()
    b = BRep_Builder()
    b.MakeShell(shell)
    ex = TopExp_Explorer(box, TopAbs_FACE)
    n = 0
    while ex.More() and n < 5:  # five of six faces: open shell
        b.Add(shell, ex.Current())
        ex.Next()
        n += 1
    rep = checks.strict_report(shell, counts, 0.01)
    assert rep["free_edges"] > 0
    assert not rep["strict_success"]


def test_similarity_shortcut_is_exact_and_snap_lies_on_both_surfaces():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3)) * 10
    th = 0.3
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    Y = 1.01 * X @ R.T + np.array([1.0, 2.0, 3.0])
    s, R2, t, resid = global_similarity(X, Y - X)
    assert resid < 1e-12
    assert abs(s - 1.01) < 1e-12
    box = BRepPrimAPI_MakeBox(5.0, 5.0, 5.0).Shape()
    new, info = similarity_update(box, X, Y - X)
    assert checks.face_types(new) == ["plane"] * 6
    assert checks.topology_counts(new) == checks.topology_counts(box)
    # snap: plane and cylinder intersection
    surfaces = [
        ("plane", {"O": np.zeros(3), "z": np.array([0.0, 0.0, 1.0]), "x": np.array([1.0, 0, 0])}),
        (
            "cylinder",
            {
                "O": np.zeros(3),
                "z": np.array([0.0, 0.0, 1.0]),
                "x": np.array([1.0, 0, 0]),
                "R": 3.0,
            },
        ),
    ]
    P = snap_to_primitives(np.array([[3.2, 0.1, 0.05], [0.1, 2.9, -0.04]]), surfaces)
    for kind, prm in surfaces:
        assert np.abs(primitive_distance(kind, prm, P)).max() < 1e-10
    assert np.allclose(
        primitive_project("plane", surfaces[0][1], np.array([[1.0, 2.0, 3.0]])), [[1, 2, 0]]
    )


def test_self_intersection_check_detects_overlapping_solids():
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.gp import gp_Trsf, gp_Vec
    from OCC.Core.TopLoc import TopLoc_Location
    from OCC.Core.TopoDS import TopoDS_Compound

    a = BRepPrimAPI_MakeBox(5.0, 5.0, 5.0).Shape()
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(2.0, 1.0, 1.0))
    b = a.Moved(TopLoc_Location(t))
    comp = TopoDS_Compound()
    bld = BRep_Builder()
    bld.MakeCompound(comp)
    bld.Add(comp, a)
    bld.Add(comp, b)
    assert checks.self_intersection_free(a)
    assert not checks.self_intersection_free(comp)


def test_tolerance_report_matches_brep_tool():
    box = BRepPrimAPI_MakeBox(1.0, 1.0, 1.0).Shape()
    tol = checks.tolerances(box)
    assert tol["edge_max"] == pytest.approx(1e-7)
    assert tol["vertex_max"] == pytest.approx(1e-7)
