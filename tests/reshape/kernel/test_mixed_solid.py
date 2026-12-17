"""Mixed solids (1.4): regions without a fitted surface stay faceted inside an analytic solid."""

from __future__ import annotations

import numpy as np
from rsbench import occ_utils as ou

from reshape.kernel import analyzer_report, solid_report
from reshape.kernel.build import analytic_solid
from reshape.recon import fits as F


def _box_mesh():
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

    m = ou.tessellate(BRepPrimAPI_MakeBox(30.0, 20.0, 10.0).Shape(), 2.0, 0.5)
    return np.asarray(m.vertices, float), m.triangles, np.asarray(m.face_ids)


def test_a_region_without_a_fit_is_faceted_on_shared_edges():
    V, T, face = _box_mesh()
    fits = {}
    for r in np.unique(face)[:-1]:  # every face but the last has its plane
        f = F.fit_plane(V[np.unique(T[face == r])])
        fits[int(r)] = (f.kind, f.params)
    handle, info = analytic_solid(V, T, face, fits, sew_tolerance_mm=1e-4)
    assert handle is not None, info
    assert analyzer_report(handle).valid
    so = solid_report(handle)
    assert so.n_solids == 1
    assert all(so.shells_closed)
    assert so.far_point_outside
    n_facets = int((face == np.unique(face)[-1]).sum())
    assert info["facet_faces"] == n_facets
    assert len(handle.index.faces) == len(fits) + n_facets


def test_a_fully_fitted_mesh_has_no_facets():
    V, T, face = _box_mesh()
    fits = {}
    for r in np.unique(face):
        f = F.fit_plane(V[np.unique(T[face == r])])
        fits[int(r)] = (f.kind, f.params)
    handle, info = analytic_solid(V, T, face, fits, sew_tolerance_mm=1e-4)
    assert handle is not None
    assert info["facet_faces"] == 0
    assert len(handle.index.faces) == 6
