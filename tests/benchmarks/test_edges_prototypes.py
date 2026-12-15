"""Fast tests of the E2/E3 prototypes (edge classification and segmentation baseline)."""

from __future__ import annotations

import numpy as np
import pytest
from edges_segmentation import catalogue as cat
from edges_segmentation import classifiers as cl
from edges_segmentation import evaluation as ev
from edges_segmentation import fits as F
from edges_segmentation import gt_edges as ge
from edges_segmentation import meshgraph as mg
from edges_segmentation import segment as sg
from rsbench import occ_utils as ou


def _prepare(part, lin=0.05, ang=0.5):
    mesh = ou.tessellate(part.shape, lin, ang)
    table = mg.build_edge_table(mesh.vertices, mesh.triangles)
    return mesh, table, ge.edge_ground_truth(part, mesh, table)


@pytest.fixture(scope="module")
def fillet_part():
    part = cat.build_part("block_fillets", 0)
    return (part, *_prepare(part, 0.1, 0.5))


def test_box_dihedral_and_ground_truth():
    part = cat.build_part("prim_box", 0)
    _, table, gt = _prepare(part)
    cls = gt["cls"]
    assert set(np.unique(cls)) == {0, 1}
    assert np.allclose(np.degrees(table.alpha[cls == 1]), 90.0, atol=1e-6)
    assert np.all(table.alpha[cls == 0] < 1e-6)
    lab = cl.classify_threshold(table, 10.0)
    assert ev.confusion(cls, lab)[1, 1] == (cls == 1).sum()


def test_fillet_ground_truth_has_tangent_and_ta_recovers_it(fillet_part):
    _, _, table, gt = fillet_part
    cls = gt["cls"]
    assert (cls == 2).sum() > 0
    assert (cls == 1).sum() > 0
    lab = cl.classify_ta(table)
    conf = ev.confusion(cls, lab)
    assert conf[1, 1] == (cls == 1).sum()  # every sharp edge found
    assert conf[0, 1] == 0  # no smooth edge called sharp
    assert ev.binary_sharp(conf)["f1"] == pytest.approx(1.0)


def test_single_threshold_confuses_tangent_with_interior(fillet_part):
    _, _, table, gt = fillet_part
    lab = cl.classify_threshold(table, 30.0)
    assert not np.any(lab == 2)  # no tangent class


def test_shallow_kink_is_exact_and_detected_on_planes():
    rec = {"kind": "plane", "phi": 5.0, "convex": True, "family": "shallow_plane"}
    rec["part_id"] = "t"
    part = cat.build_shallow(rec)
    c0 = [e for e in part.gt.edges if e.continuity == "C0" and abs(e.dihedral_deg - 5.0) < 1e-6]
    assert len(c0) == 1
    _, table, gt = _prepare(part)
    lab = cl.classify_ta(table)
    kink = (gt["cls"] == 1) & (np.abs(gt["dihedral_deg"] - 5.0) < 0.05)
    assert kink.sum() > 0
    assert np.all(lab[kink] == 1)


def test_arc_kink_has_tangent_and_kink_edges():
    rec = {"kind": "arc", "phi": 8.0, "up": True, "same": True, "family": "shallow_arc"}
    rec["part_id"] = "t2"
    part = cat.build_shallow(rec)
    classes = {(e.continuity, round(e.dihedral_deg or 0.0, 3)) for e in part.gt.edges}
    assert ("G1", 0.0) in classes
    assert ("C0", 8.0) in classes


def test_smi_is_small_on_planes_and_large_at_a_ridge():
    part = cat.build_shallow(
        {"kind": "plane", "phi": 45.0, "convex": True, "family": "s", "part_id": "t3"}
    )
    _, table, _ = _prepare(part, 0.5, 0.5)
    smi = cl.smi_vertices(table, 1)
    assert np.isfinite(smi).all()
    assert smi.max() > 0.01
    assert np.median(smi) < smi.max()


def _on(kind, g, n=400, seed=0):
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(0, 2 * np.pi, n), rng.uniform(0.2, 1.2, n)
    if kind == "sphere":
        P = g["c"] + g["R"] * np.c_[np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)]
    elif kind == "cylinder":
        P = np.c_[g["R"] * np.cos(u), g["R"] * np.sin(u), 5 * v]
    elif kind == "cone":
        r = 2.0 + 3 * v
        P = np.c_[r * np.cos(u), r * np.sin(u), r / np.tan(g["beta"])]
    else:
        P = np.c_[
            (g["R"] + g["r"] * np.cos(v)) * np.cos(u),
            (g["R"] + g["r"] * np.cos(v)) * np.sin(u),
            g["r"] * np.sin(v),
        ]
    return P


@pytest.mark.parametrize(
    ("kind", "g"),
    [
        ("sphere", {"c": np.array([1.0, 2.0, 3.0]), "R": 4.0}),
        ("cylinder", {"R": 3.0}),
        ("cone", {"beta": 0.5}),
        ("torus", {"R": 6.0, "r": 1.5}),
    ],
)
def test_primitive_fits_are_exact_on_exact_points(kind, g):
    P = _on(kind, g)
    # facet normals / vertex normals from exact geometry are not needed for these tests: use
    # normals of a Delaunay-free proxy (neighbour triples) via analytic normals
    if kind == "sphere":
        VN = (P - g["c"]) / g["R"]
    elif kind == "cylinder":
        VN = np.c_[P[:, :2], np.zeros(len(P))] / g["R"]
    elif kind == "cone":
        r = np.linalg.norm(P[:, :2], axis=1)
        VN = np.c_[np.cos(g["beta"]) * P[:, :2] / r[:, None], -np.sin(g["beta"]) * np.ones(len(P))]
    else:
        rho = np.linalg.norm(P[:, :2], axis=1)
        e = np.c_[P[:, :2] / rho[:, None] * g["R"], np.zeros(len(P))]
        VN = (P - e) / g["r"]
    FN, TC = VN, P
    f = F.fit_type(kind, P, FN, TC, VN)
    assert f is not None
    assert f.max_resid < 1e-6


def test_oracle_segmentation_recovers_faces_and_types(fillet_part):
    part, mesh, table, gt = fillet_part
    cut = (gt["cls"] == 1) | (gt["cls"] == 2)
    labels, types, info = sg.segment(table, cut, sg.SegParams(tau_mm=0.01))
    assert info["n_regions"] == len(part.gt.faces)
    assert set(types.values()) <= {"plane", "cylinder", "sphere", "freeform"}
    from rsbench.metrics.segmentation import segmentation_metrics

    rep = segmentation_metrics(mesh.face_ids, labels, mesh=(mesh.vertices, mesh.triangles))
    assert rep.accuracy == pytest.approx(1.0)
    assert rep.extra_segments == 0
    assert rep.merged_faces == 0


@pytest.mark.slow
def test_region_growing_splits_a_tangent_merged_group(fillet_part):
    part, mesh, table, gt = fillet_part
    cut = gt["cls"] == 1  # tangent edges not cut: plane + fillet cylinder share a group
    labels, types, info = sg.segment(table, cut, sg.SegParams(tau_mm=0.01))
    assert info["n_groups_split"] >= 1
    from rsbench.metrics.segmentation import segmentation_metrics

    rep = segmentation_metrics(mesh.face_ids, labels, mesh=(mesh.vertices, mesh.triangles))
    assert rep.accuracy > 0.9


def test_settings_and_catalogue_are_consistent():
    cats = cat.catalogue()
    assert len(cats) == 12 * cat.PER_FAMILY
    assert {c["split"] for c in cats} == {"dev", "val", "test"}
    names = [s.name for s in cat.SETTINGS]
    assert len(names) == len(set(names))
    assert all(r["split"] == "analysis" for r in cat.shallow_parts())
