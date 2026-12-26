"""Which planar facets are planes of the part, and which may lie on a face that is hardly curved
(``MeshCtx.find_flats``; docs/architecture/42_large_exact_meshes.md)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.kernel import tessellate
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.regions import find_regions

CAP = 0.0034  # mm: the chord error of the mesh
BAND = 2.5e-5  # mm: within which a facet is planar on an exact mesh


def _plate(radius: float, holes):
    """The mesh of a plate 20 x 12 mm whose top has the ``radius`` about y, with round ``holes``
    ``(x, y, radius)`` through it, in the numbers an STL file keeps; per triangle: on the top."""
    top = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, -1, 0), gp_Dir(0, 1, 0)), radius, 14.0)
    box = BRepPrimAPI_MakeBox(gp_Pnt(-10, 0, radius - 4), gp_Pnt(10, 12, radius + 5))
    body = BRepAlgoAPI_Common(box.Shape(), top.Shape()).Shape()
    for x, y, r in holes:
        at = gp_Ax2(gp_Pnt(x, y, radius - 5), gp_Dir(0, 0, 1))
        body = BRepAlgoAPI_Cut(body, BRepPrimAPI_MakeCylinder(at, r, 10.0).Shape()).Shape()
    mesh = tessellate(body, 0.01, float(np.radians(5.0)))
    V, T = np.asarray(mesh.vertices, np.float32).astype(float), np.asarray(mesh.triangles)
    off = np.abs(np.hypot(V[:, 0], V[:, 2]) - radius)
    return V, T, (off[T] < 1e-3).all(axis=1)


def _marked(V: np.ndarray, T: np.ndarray) -> MeshCtx:
    ctx = MeshCtx(build_edge_table(V, T), CAP)
    ctx.find_flats(np.arange(len(T)), BAND)
    return ctx


HOLES = {
    "one hole": [(0.0, 6.0, 0.3)],
    "three holes": [(-5.0, 3.0, 0.3), (0.0, 6.0, 0.5), (6.0, 8.0, 0.3)],
}


@pytest.mark.parametrize("holes", HOLES.values(), ids=HOLES)
def test_a_facet_of_a_slightly_round_face_is_no_plane_of_the_part(holes):
    V, T, top = _plate(250.0, holes)
    ctx = _marked(V, T)
    assert ctx.planar[top].sum() > 50  # as flat as a plane, with five corners and more
    assert not ctx.flat[top].any()
    assert np.array_equal(ctx.flat[~top], ctx.planar[~top])  # the plate's flat sides
    assert ctx.flat[~top].sum() > 100


@pytest.mark.parametrize("holes", HOLES.values(), ids=HOLES)
def test_a_slightly_round_face_with_holes_is_one_face(holes):
    V, T, top = _plate(250.0, holes)
    reg = find_regions(V, T, fit_tol_mm=0.05, facet_cap_mm=CAP)
    on = np.unique(reg.labels[top])
    assert len(on) == 1  # six with one hole when its facets were taken for planes
    kind, fit = reg.fits[int(on[0])]
    assert kind == "cylinder"
    assert abs(fit["R"] - 250.0) < 0.1
    assert len(reg.types) == 6 + len(holes)


def test_a_plane_with_roundings_along_it_stays_one_of_the_part():
    """A strip 4 mm wide between roundings of radius 0.5 mm; its corners are on their borders and
    round a hole in it."""
    a = np.radians(np.arange(0.0, 91.0, 5.0))
    x = np.r_[-2.0 - 0.5 * np.sin(a[::-1]), 2.0 + 0.5 * np.sin(a)]
    z = np.r_[0.5 * np.cos(a[::-1]), 0.5 * np.cos(a)] - 0.5
    n, y = len(x), np.linspace(0.0, 6.0, 5)
    V = np.array([[p, q, h] for q in y for p, h in zip(x, z, strict=True)])
    T = [t for j in range(4) for i in range(n - 1)
         for t in ([j * n + i, j * n + i + 1, (j + 1) * n + i],
                   [j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i])]  # fmt: skip
    at = len(a) - 1  # the wide strip, one cell of which has a corner in its middle
    T = [t for t in T if t not in ([n + at, n + at + 1, 2 * n + at],
                                   [n + at + 1, 2 * n + at + 1, 2 * n + at])]  # fmt: skip
    V = np.vstack([V, [0.3, 0.5 * (y[1] + y[2]), 0.0]])
    rim = [n + at, n + at + 1, 2 * n + at + 1, 2 * n + at]
    T += [[rim[k], rim[(k + 1) % 4], len(V) - 1] for k in range(4)]
    V, T = V.astype(np.float32).astype(float), np.array(T)
    wide = (np.abs(V[T][:, :, 2]) < 1e-6).all(axis=1)
    ctx = _marked(V, T)
    assert ctx.flat[wide].all()
    assert not ctx.flat[~wide].any()
