"""Sharp edges confirmed by the shape around them (1.3, ``recon.creases``): a crease between two
surfaces stays sharp, a facet angle inside one smooth surface does not."""

from __future__ import annotations

import numpy as np
from rsbench import occ_utils as ou

from reshape.recon.creases import confirm_creases
from reshape.recon.edges import SHARP, classify_ta
from reshape.recon.meshgraph import build_edge_table


def _labels(shape, linear_mm, angular_rad):
    m = ou.tessellate(shape, linear_mm, angular_rad)
    table = build_edge_table(np.asarray(m.vertices, float), np.asarray(m.triangles))
    same = m.face_ids[table.tri[:, 0]] == m.face_ids[table.tri[:, 1]]
    raw = np.asarray(classify_ta(table))
    return table, same, raw, confirm_creases(table, raw, 0.025)


def test_the_creases_of_a_chamfer_stay_sharp():
    # 30 and 60 degree creases between planes: their 2-rings lie on two planes, which is a
    # quadric too (a singular one): not a smooth surface
    from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.TopAbs import TopAbs_EDGE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    box = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
    ch = BRepFilletAPI_MakeChamfer(box)
    ex = TopExp_Explorer(box, TopAbs_EDGE)
    for _ in range(4):
        ch.Add(3.0, topods.Edge(ex.Current()))
        ex.Next()
    ch.Build()
    table, same, raw, lab = _labels(ch.Shape(), 0.05, 0.3)
    boundary_sharp = (raw == SHARP) & ~same
    assert boundary_sharp.sum() > 0
    assert (lab[boundary_sharp] == SHARP).all()


def test_facet_angles_inside_a_coarse_aerofoil_are_not_creases():
    # a coarse tessellation of the benchmark aerofoil (B-spline sides): the classifier takes
    # 98 facet angles inside its faces for creases; the true creases all stay
    from rsbench.synth.generate import generate_part

    table, same, raw, lab = _labels(generate_part("aerofoil", 0).shape, 0.2, 0.6)
    inside = (raw == SHARP) & same
    assert inside.sum() > 50
    assert ((lab == SHARP) & same).sum() < 0.8 * inside.sum()
    true = (raw == SHARP) & ~same
    assert (lab[true] == SHARP).all()
