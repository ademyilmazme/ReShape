"""Fast tests of the Mode 3 morphing prototype (research/prototypes/morphing)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from morphing.analytic import fit_primitive, read_primitive
from morphing.assoc import FaceMesh, refine_mesh
from morphing.cases import make_field, split_nodes
from morphing.morph import Options, morph
from morphing.nurbs import basis_ders, geom_to_patch, patch_to_geom, refine_geom
from morphing.solve import lstsq_tsvd, pole_ties
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.TopoDS import topods
from rsbench.deform import (
    AxialElongation,
    BendingArc,
    UniformExpansion,
    ground_truth_samples,
)
from rsbench.occ_utils import face_map

PKG = Path(__file__).resolve().parents[2] / "research" / "prototypes" / "morphing"


def test_basis_partition_of_unity_and_derivative():
    knots = np.array([0, 0, 0, 0, 0.3, 0.5, 0.8, 1, 1, 1, 1], float)
    x = np.linspace(0, 1, 37)
    span, d = basis_ders(x, knots, 3, 1)
    assert np.allclose(d[0].sum(axis=0), 1.0)
    assert np.allclose(d[1].sum(axis=0), 0.0, atol=1e-10)
    h = 1e-6
    span2, d2 = basis_ders(np.clip(x + h, 0, 1), knots, 3, 0)
    same = span == span2
    fd = (d2[0] - d[0]) / h
    assert np.allclose(fd[:, same & (x < 0.99)], d[1][:, same & (x < 0.99)], atol=1e-4)


def _conv_face(shape, i):
    conv = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
    return topods.Face(face_map(conv).FindKey(i))


def test_patch_matches_opencascade_on_cylinder_and_refinement_is_exact():
    cyl = BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape()
    rng = np.random.default_rng(0)
    for i in range(1, 4):
        bs = Geom_BSplineSurface.DownCast(BRep_Tool.Surface(_conv_face(cyl, i)).Copy())
        ref = Geom_BSplineSurface.DownCast(bs.Copy())
        refine_geom(bs, 5, 4, 3)
        patch = geom_to_patch(bs)
        p0 = geom_to_patch(Geom_BSplineSurface.DownCast(ref.Copy()))
        u0, u1 = p0.u_range
        v0, v1 = p0.v_range
        u, v = rng.uniform(u0, u1, 20), rng.uniform(v0, v1, 20)
        assert np.allclose(patch.evaluate(u, v), p0.evaluate(u, v), atol=1e-10)
        g = patch_to_geom(patch)
        pt = np.array(g.Value(float(u[0]), float(v[0])).Coord())
        assert np.allclose(pt, patch.evaluate(u[:1], v[:1])[0], atol=1e-10)


def test_seam_poles_are_tied():
    cyl = BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape()
    p = geom_to_patch(Geom_BSplineSurface.DownCast(BRep_Tool.Surface(_conv_face(cyl, 1)).Copy()))
    red = pole_ties(p)
    assert red.max() + 1 < p.n_poles  # lateral face: seam poles are tied


def test_tsvd_truncates_and_matches_lstsq_on_full_rank():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(40, 6))
    B = rng.normal(size=(40, 3))
    x, info = lstsq_tsvd(A, B, 1e-12)
    assert info["rank"] == 6
    assert np.allclose(x, np.linalg.lstsq(A, B, rcond=None)[0])
    A[:, 5] = A[:, 4]  # rank deficient: minimum-norm solution
    x, info = lstsq_tsvd(A, B, 1e-10)
    assert info["rank"] == 5
    assert np.allclose(x[4], x[5])


def test_analytic_refit_cylinder_expansion_is_exact():
    cyl = BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape()
    face = topods.Face(face_map(cyl).FindKey(1))
    kind, prm = read_primitive(face)
    assert kind == "cylinder"
    rng = np.random.default_rng(2)
    th = rng.uniform(0, 2 * np.pi, 200)
    z = rng.uniform(0, 30, 200)
    X = np.c_[10 * np.cos(th), 10 * np.sin(th), z]
    fld = UniformExpansion(0.5, 15.0, (0, 0, 15))
    fit = fit_primitive(kind, prm, X, fld.displacement(X))
    assert fit.max_error < 1e-9
    assert abs(fit.refit["R"] - 10.0 * (1 + 0.5 / 15.0)) < 1e-9
    # material points keep (u, v): predicted positions are the exact deformed ones for a field
    # that moves points only radially/axially along their generators (here: radial + axial)
    pred = fit.map_points(X)
    assert np.allclose(np.hypot(pred[:, 0], pred[:, 1]), 10.0 * (1 + 0.5 / 15.0))


def _box_case(field, deflection=3.0, n=300):
    box = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
    import tempfile

    from morphing.cases import make_nodes

    with tempfile.TemporaryDirectory() as d:
        X, U = make_nodes(box, field, n, deflection, 1, Path(d) / "n.csv")
    return box, X, U


@pytest.mark.parametrize("policy", ["convert", "refit"])
def test_affine_field_is_reproduced_exactly_on_box(policy):
    fld = UniformExpansion(0.3, 20.0, (20, 15, 10))
    box, X, U = _box_case(fld)
    tr, ho = split_nodes(len(X))
    res = morph(box, X[tr], U[tr], Options(analytic=policy, edge="J", refine="none"))
    a = res.associate_nodes(X[ho])
    err = []
    for f in np.unique(a.face):
        s = np.flatnonzero(a.face == f)
        Xf = X[ho][a.node[s]]
        diff = res.predict(int(f), Xf, np.c_[a.u[s], a.v[s]]) - (Xf + fld.displacement(Xf))
        if policy == "refit":
            # an analytic refit sees only the normal part: material points slide in the plane
            n = res.faces[int(f)].patch0.normals(a.u[s], a.v[s])
            diff = np.einsum("ij,ij->i", diff, n)[:, None] * n
        err.append(np.linalg.norm(diff, axis=1))
    assert np.concatenate(err).max() < 1e-6
    if policy == "refit":
        assert res.stats["n_analytic_kept"] == 6


def test_joint_variant_closes_gaps_and_ground_truth_agrees():
    fld = AxialElongation(0.4, 20.0, 0.3, (1, 0, 0), (20, 15, 10))
    box, X, U = _box_case(fld)
    res = morph(box, X, U, Options(analytic="convert", edge="J", smooth=1e-2))
    gaps = []
    for e in res.edges:
        gaps.append(
            np.linalg.norm(
                res.predict(e.f0, e.P, e.uv0) - res.predict(e.f1, e.P, e.uv1), axis=1
            ).max()
        )
    assert max(gaps) < 1e-6
    gt = ground_truth_samples(box, fld, 8.0)
    sel = np.arange(0, len(gt.points_nominal), 7)
    for f in np.unique(gt.face_ids[sel]):
        s = sel[gt.face_ids[sel] == f]
        pred = res.predict(int(f) - 1, gt.points_nominal[s])
        assert np.linalg.norm(pred - gt.points_deformed[s], axis=1).max() < 5e-4


def test_bending_edges_variants_run_and_sequential_matches_free_fit_on_box():
    fld = BendingArc(0.5, 20.0, (1, 0, 0), (0, 0, 1), (20, 15, 10))
    box, X, U = _box_case(fld, deflection=2.0, n=500)
    out = {}
    for edge in ("none", "S", "J"):
        res = morph(box, X, U, Options(analytic="convert", edge=edge, smooth=1e-2))
        out[edge] = max(
            np.linalg.norm(
                res.predict(e.f0, e.P, e.uv0) - res.predict(e.f1, e.P, e.uv1), axis=1
            ).max()
            for e in res.edges
        )
    assert out["J"] <= out["none"] + 1e-9
    assert out["S"] < 0.05


def test_make_field_families_and_split():
    box = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
    from morphing.cases import FIELD_NAMES

    for name in FIELD_NAMES:
        f = make_field(name, box, 0.1)
        u = f.displacement(np.array([[10.0, 5.0, 3.0]]))
        assert np.all(np.isfinite(u))
    tr, ho = split_nodes(100)
    assert len(ho) == 20
    assert not set(tr) & set(ho)


def test_mesh_refinement_adds_interior_vertices():
    cyl = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
    bs = Geom_BSplineSurface.DownCast(BRep_Tool.Surface(_conv_face(cyl, 1)).Copy())
    patch = geom_to_patch(bs)
    u0, u1 = patch.u_range
    v0, v1 = patch.v_range
    UV = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
    V = patch.evaluate(UV[:, 0], UV[:, 1])
    m = refine_mesh(FaceMesh(V, UV, np.array([[0, 1, 2], [0, 2, 3]])), patch, 5.0)
    edges = np.linalg.norm(m.V[m.T[:, [0, 1, 2]]] - m.V[m.T[:, [1, 2, 0]]], axis=2)
    assert len(m.V) > 20
    assert edges.max() <= 5.0 + 1e-9


def test_no_code_path_reverses_displacement_vectors():
    """Displacements are never negated in the prototype; only run_e10 builds the labelled
    naive-reversal test data."""
    pat = re.compile(r"(?:^|[=(,\[]|\breturn)\s*-\s*(U|Ud|U_est|U_true|disp\w*|dP|V)\b")
    for path in PKG.glob("*.py"):
        if path.name == "run_e10.py":
            text = path.read_text()
            assert "naive_reversal_TEST_DATA_ONLY" in text
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#")[0]
            if "np.empty" in code or "lstsq" in code or "gap0" in code:
                continue
            assert not pat.search(code), f"{path.name}:{n}: {line.strip()}"
