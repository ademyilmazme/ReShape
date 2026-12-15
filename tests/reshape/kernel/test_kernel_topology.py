# ruff: noqa: PT018, PT011
"""TopologyIndex: ids in MapShapes order, adjacency, seam/degenerate flags, IsSame lookups."""

from __future__ import annotations

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.kernel import ShapeHandle, TopologyIndex


@pytest.fixture(scope="module")
def cylinder():
    return ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape(), "t")


@pytest.fixture(scope="module")
def sphere():
    return ShapeHandle.from_shape(BRepPrimAPI_MakeSphere(5.0).Shape(), "t")


def test_cylinder_counts_types_ids(cylinder):
    idx = cylinder.index
    assert idx.counts == {"faces": 3, "edges": 3, "vertices": 2, "shells": 1, "solids": 1}
    assert idx.faces == ("ref:F1", "ref:F2", "ref:F3")
    assert idx.edges[0] == "ref:E1" and idx.vertices == ("ref:V1", "ref:V2")
    assert idx.shells == ("ref:SH1",) and idx.solids == ("ref:SO1",)
    assert sorted(idx.surface_types) == ["cylinder", "plane", "plane"]
    assert idx.surface_type_counts() == {"cylinder": 1, "plane": 2}


def test_cylinder_has_exactly_one_seam_and_no_degenerate_edge(cylinder):
    idx = cylinder.index
    seams = [(e, f) for (e, f), fl in idx.flags.items() if fl.seam]
    assert len(seams) == 1
    seam_edge, seam_face = seams[0]
    assert idx.surface_types[seam_face] == "cylinder"
    assert idx.edge_faces[seam_edge] == (seam_face,)  # seam: one face, listed once
    assert not any(fl.degenerate for fl in idx.flags.values())
    # both circles are shared between the cylindrical face and one cap
    circles = [e for e in range(len(idx.edges)) if e != seam_edge]
    for e in circles:
        kinds = sorted(idx.surface_types[f] for f in idx.edge_faces[e])
        assert kinds == ["cylinder", "plane"]
        assert not idx.flags[(e, idx.edge_faces[e][0])].seam


def test_sphere_has_a_seam_and_two_degenerate_pole_edges(sphere):
    idx = sphere.index
    assert idx.counts["faces"] == 1 and idx.surface_types == ("sphere",)
    seams = [e for (e, _), fl in idx.flags.items() if fl.seam]
    degenerate = [e for (e, _), fl in idx.flags.items() if fl.degenerate]
    assert len(seams) == 1 and len(degenerate) == 2
    assert set(seams).isdisjoint(degenerate)
    assert idx.flags_of(idx.edges[seams[0]], idx.faces[0]).seam


def test_index_is_deterministic_across_builds_and_copies(part_handle):
    a = TopologyIndex.build(part_handle.shape)
    b = TopologyIndex.build(part_handle.shape)
    c = part_handle.copy_for_update().index
    for other in (b, c):
        assert (a.faces, a.edges, a.vertices) == (other.faces, other.edges, other.vertices)
        assert a.surface_types == other.surface_types
        assert a.edge_faces == other.edge_faces
        assert a.flags == other.flags


def test_same_geometry_built_twice_gives_identical_index():
    def make():
        box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40, 30, 20).Shape()
        hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5, 24).Shape()
        return TopologyIndex.build(BRepAlgoAPI_Cut(box, hole).Shape())

    a, b = make(), make()
    assert (a.surface_types, a.edge_faces, a.flags) == (b.surface_types, b.edge_faces, b.flags)


def test_lookup_by_id_and_by_shape_ignores_orientation(cylinder):
    idx = cylinder.index
    for fid in idx.faces:
        face = idx.face(fid)
        assert idx.id_of(face) == fid
        assert idx.id_of(face.Reversed()) == fid  # IsSame: orientation does not matter
        assert idx.face_index(face) == idx.faces.index(fid)
    for eid in idx.edges:
        assert idx.id_of(idx.edge(eid)) == eid
    for vid in idx.vertices:
        assert idx.id_of(idx.vertex(vid)) == vid
    assert idx.id_of(cylinder.shape) in ("ref:SO1",)


def test_lookup_errors(cylinder, sphere):
    idx = cylinder.index
    for bad in ("ref:F0", "ref:F4", "ref:X1", "other:F1", "F1", "ref:F", "ref:E99"):
        with pytest.raises(KeyError):
            idx.shape_of(bad)
    with pytest.raises(KeyError):
        idx.id_of(sphere.index.face("ref:F1"))  # a foreign face
    with pytest.raises(KeyError):
        idx.surface_type("ref:E1")
    with pytest.raises(KeyError):
        idx.adjacent_faces("ref:F1")


def test_adjacency_and_flags_lookup(part_handle):
    idx = part_handle.index
    assert idx.counts["faces"] == 7
    for eid in idx.edges:
        faces = idx.adjacent_faces(eid)
        assert 1 <= len(faces) <= 2
        for fid in faces:
            assert idx.flags_of(eid, fid) is idx.flags[(idx.edges.index(eid), idx.faces.index(fid))]
    with pytest.raises(KeyError):
        idx.flags_of("ref:E1", "ref:F99")


def test_prefix_is_configurable():
    idx = TopologyIndex.build(BRepPrimAPI_MakeBox(1, 1, 1).Shape(), prefix="res")
    assert idx.faces[0] == "res:F1" and idx.counts["faces"] == 6
    assert idx.surface_type_counts() == {"plane": 6}
