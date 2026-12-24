"""A part whose side is one closed freeform surface: the workspace builds it with that surface, a
plane at each end and one seam (report 39: 4 of 12 elliptic cylinders and none of 7 aerofoils)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.kernel import BRepDistance, analyzer_report
from reshape.kernel.certify import boundary_spans
from reshape.kernel.rims import rim_starts
from reshape.recon.network import Network
from reshape.retopo.build import build_solid
from reshape.retopo.fit import fit_regions

TOL = 0.10


def _ellipse(a: float, b: float, n: int) -> np.ndarray:
    t = 2.0 * np.pi * np.arange(n) / n
    return np.c_[a * np.cos(t), b * np.sin(t)]


def _aerofoil(chord: float, thick: float, n: int) -> np.ndarray:
    """A symmetric section with a sharp trailing edge, its first point."""
    x = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n // 2 + 1)))
    y = 5.0 * thick * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3
                       - 0.1036 * x**4)  # fmt: skip
    y[0] = 0.0
    return np.r_[np.c_[chord * x, y], np.c_[chord * x, -y][-2:0:-1]]


def _prism(P: np.ndarray, height: float, rows: int):
    """The profile ``P`` (even, symmetric about y = 0 from its first point, counter-clockwise)
    extruded: side (region 0), bottom (1) and top (2)."""
    n = len(P)
    V = np.array([[x, y, z] for z in np.linspace(0.0, height, rows + 1) for x, y in P])
    T, L = [], []
    for k in range(rows):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            T += [[a, b, b + n], [a, b + n, a + n]]
            L += [0, 0]
    top = rows * n
    for i in range(n // 2):  # a strip between the upper and the lower points
        q = [i, i + 1, n - i - 1, (n - i) % n]
        for t in (q[:3], [q[0], q[2], q[3]]):
            if len(set(t)) == 3:
                T += [t[::-1], [top + v for v in t]]
                L += [1, 2]
    return V, np.array(T), np.array(L)


SHAPES = {
    "ellipse": (_ellipse(8.0, 4.0, 48), 12.0, 6),
    "flat ellipse": (_ellipse(10.0, 1.0, 96), 5.0, 3),
    "aerofoil": (_aerofoil(20.0, 8.0, 56), 6.0, 4),
    "thin aerofoil": (_aerofoil(30.0, 3.0, 120), 6.0, 4),
}


@pytest.fixture(scope="module", params=list(SHAPES))
def tube(request):
    V, T, L = _prism(*SHAPES[request.param])
    net = Network(V, T, L, tol_mm=TOL)
    fits = fit_regions(net)
    assert all(f.ok for f in fits.values())
    return net, fits


def test_a_tube_is_three_faces_with_one_seam(tube):
    net, fits = tube
    handle, info = build_solid(net, fits)
    assert handle is not None, info.get("failed")
    assert info["level"] == "complete"
    assert analyzer_report(handle).valid
    assert sorted(handle.index.surface_type_counts()) == ["bspline", "plane"]
    assert len(handle.index.faces) == 3
    assert len(handle.index.edges) == 3  # two rims and the seam between their only vertices
    assert len(handle.index.vertices) == 2
    uses, left = boundary_spans(handle)
    assert left == 0
    assert max(u.bound.upper_mm for u in uses) < 1e-3
    # and the whole of the mesh is on it, the tip of the section too
    mid = net.vertices[net.triangles].mean(axis=1)
    for X in (net.vertices, mid):
        assert BRepDistance(handle).distance(X).distance.max() < TOL
    assert info["edge_gap_mm"] < 1e-3


def test_both_rims_start_on_one_line_of_the_surface(tube):
    net, fits = tube
    fs = fits[0].value[1]["surface"]
    assert fs.closed
    n = len(np.unique(net.triangles[net.labels == 1]))
    rows = len(net.vertices) // n
    loops = {0: [[([*range(n), 0], 1)], [([*range((rows - 1) * n, rows * n), (rows - 1) * n], 2)]],
             1: [[([*range(n - 1, -1, -1), n - 1], 0)]], 2: []}  # fmt: skip
    from reshape.kernel.build import make_surface
    from reshape.kernel.tangency import on_surfaces

    use = {r: f.value for r, f in fits.items()}
    surf = {r: make_surface(k, g, net.vertices[np.unique(net.triangles[net.labels == r])])
            for r, (k, g) in use.items()}  # fmt: skip
    starts = rim_starts(net.vertices, loops, use, surf, {},
                        lambda s, rs, p: on_surfaces([s[r] for r in rs], p))  # fmt: skip
    assert len(starts) == 2
    X = np.array(list(starts.values()))
    u = fs.closest(X)[0][:, 0]
    assert abs((u[0] - u[1] + 0.5) % 1.0 - 0.5) < 1e-6
    assert np.abs(fs.closest(X)[1]).max() < 1e-6
    assert np.ptp(np.sort(X[:, 2]) - np.unique(net.vertices[:, 2])[[0, -1]]) < 1e-4
    if fs.closure == "c0":  # a sharp edge: the crease of the surface, its first point
        assert np.linalg.norm(X[:, :2] - net.vertices[0, :2], axis=1).max() < 0.05


def test_an_edge_that_changes_sides_gets_no_trimming_curve(tube):
    """The nearest points of a line across the part jump from one side to the other: there is no
    curve on the surface that follows it, and none is made up."""
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCC.Core.GC import GC_MakeSegment
    from OCC.Core.gp import gp_Pnt

    from reshape.kernel.build import make_surface
    from reshape.kernel.trims import add_trim, trim_curve

    net, fits = tube
    kind, g = fits[0].value
    surf = make_surface(kind, g, net.vertices[np.unique(net.triangles[net.labels == 0])])
    y = np.abs(net.vertices[:, 1]).max()
    x = float(net.vertices[np.abs(net.vertices[:, 1]).argmax(), 0])
    z = float(net.vertices[:, 2].mean())
    for (a, b), follows in (((-y, y), False), ((0.95 * y, 1.05 * y), True)):
        line = GC_MakeSegment(gp_Pnt(x, float(a), z), gp_Pnt(x, float(b), z)).Value()
        edge = BRepBuilderAPI_MakeEdge(line).Edge()
        trim = trim_curve(g["surface"], line)
        assert (trim is not None) is follows
        add_trim(edge, surf, trim)
        got = BRep_Tool.CurveOnSurface(edge, surf, edge.Location())
        assert (got[0] is not None) is follows
