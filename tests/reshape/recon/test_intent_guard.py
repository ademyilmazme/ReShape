"""Design Intent never costs the As-Is solid (report 39): whatever the kernel says to the
constrained model, the reconstruction stands and the reason is told."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

from reshape.core.errors import Cancelled, KernelError
from reshape.core.issues import Issue, Severity
from reshape.kernel import ShapeHandle, tessellate
from reshape.recon import reconstruct as R


def _model():
    h = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape(), "test")
    m = tessellate(h, 0.01, 0.2)
    V, T, labels = m.vertices, m.triangles, m.face_index
    fits, normals = {}, np.zeros((len(T), 3))
    for r in range(6):
        a, b, c = V[T[labels == r][0]]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        fits[r] = ("plane", {"n": n, "d": float(n @ a)})
        normals[labels == r] = n
    pairs = {(a, b): 1.0 for a, q in R.neighbour_regions(T, labels).items() for b in q if a < b}
    return h, {"V": V, "T": T, "labels": labels, "fits": fits, "tri_normals": normals,
               "sharp_share": pairs}  # fmt: skip


def _intent(h, model):
    return R.design_intent(model, h, fit_tol_mm=0.05, target_mm=0.1, sew_tol_mm=0.01,
                           spacing_mm=1.0)  # fmt: skip


def test_the_box_is_verified():
    h, model = _model()
    solid, _, info = _intent(h, model)
    assert info["relations_accepted"]
    assert solid is not None
    assert info["replay"]["verified"]


def _issue(code: str) -> Issue:
    return Issue(code, Severity.ERROR, "kernel", "it broke")


@pytest.mark.parametrize("error", [ValueError("no"), RuntimeError("no"), IndexError("no"),
                                   KernelError(_issue("KERNEL.OCC_ERROR"))])  # fmt: skip
@pytest.mark.parametrize("where", ["arrangement_solid", "solid_distance", "analyzer_report"])
def test_an_error_on_the_way_is_a_reason_and_no_end(monkeypatch, where, error):
    h, model = _model()

    def fail(*_a, **_k):
        raise error

    monkeypatch.setattr(R, where, fail)
    solid, graph, info = _intent(h, model)
    assert solid is None
    assert graph is not None
    assert not info["replay"]["verified"]
    assert info["replay"]["reason"].startswith(f"rebuild failed: {type(error).__name__}")


def test_a_constrained_solid_with_looser_edges_is_not_delivered(monkeypatch):
    h, model = _model()
    real = R.checked_solid

    def loose(*a, **k):
        solid, build, kept, free = real(*a, **k)
        return solid, {**build, "edge_gap_mm": 0.02}, kept, free

    monkeypatch.setattr(R, "checked_solid", loose)
    solid, _, info = _intent(h, {**model, "edge_gap_mm": 1e-9})
    assert solid is None
    assert "off its faces" in info["replay"]["reason"]
    assert "reconstruction" not in info
    solid, _, info = _intent(h, {**model, "edge_gap_mm": 0.03})  # no worse than the first solid
    assert solid is not None
    assert info["reconstruction"]["analytic_build"]["edge_gap_mm"] == 0.02


def test_a_constrained_solid_that_lacks_a_surface_is_not_delivered(monkeypatch):
    """The first solid has every surface: one with facets in place of a face is no substitute."""
    h, model = _model()
    real = R.arrangement_solid

    def one_fails(V, T, labels, fits, **kw):
        if 0 in fits:
            return None, {"labels": {"failed_regions": {0: "no face"}}}
        return real(V, T, labels, fits, **kw)

    monkeypatch.setattr(R, "arrangement_solid", one_fails)
    solid, _, info = _intent(h, model)
    assert solid is None
    assert info["replay"]["reason"].startswith("rebuild failed")


def test_a_cancelled_job_stays_cancelled(monkeypatch):
    h, model = _model()

    def stop(*_a, **_k):
        raise Cancelled(_issue("CANCELLED.REQUESTED"))

    monkeypatch.setattr(R, "arrangement_solid", stop)
    with pytest.raises(Cancelled):
        _intent(h, model)
