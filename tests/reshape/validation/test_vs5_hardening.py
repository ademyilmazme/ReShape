# ruff: noqa: PT018, PT011
"""VS5 hardening: S6 against the reference, the robustness fallbacks, and issue codes that
had no test (INVALID_SHAPE, accuracy issues, WRITE_FAILED, the two new fallback codes)."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shell, TopoDS_Solid, topods

from reshape.core.context import RunContext
from reshape.core.errors import InputError, KernelError
from reshape.core.issues import Severity
from reshape.core.tolerance import (
    InputCharacteristics,
    ToleranceContext,
    ToleranceSpec,
    Verdict,
    floor,
)
from reshape.kernel import ShapeHandle, entity_tolerances, tessellate, write_brep
from reshape.pipeline.conclude import _accuracy_issue
from reshape.surfnet.skeleton import interpolate
from reshape.validation import evaluate_strict

# the package ``reshape.kernel`` exports a function ``tessellate``: get the module explicitly
tess_mod = importlib.import_module("reshape.kernel.tessellate")
TC = ToleranceContext.from_spec(ToleranceSpec.tier("engineering"), InputCharacteristics(50, 60))


def _box():
    return BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10.0, 20.0, 30.0).Shape()


def _edges(shape):
    ex, out = TopExp_Explorer(shape, TopAbs_EDGE), []
    while ex.More():
        out.append(topods.Edge(ex.Current()))
        ex.Next()
    return out


def _with_edge_tolerance(tol, which=0):
    shape = _box()
    BRep_Builder().UpdateEdge(_edges(shape)[which], tol)
    return ShapeHandle.from_shape(shape, "t")


# -- S6 against the reference (VS5 deviation) -------------------------------------------------


def test_s6_ignores_a_tolerance_the_reference_already_had():
    ref = _with_edge_tolerance(0.15)  # coarse STEP: far above 0.25 tau = 0.0025 mm
    res = _with_edge_tolerance(0.15)
    s6 = evaluate_strict(res, ref, TC, criteria=("S6",)).criterion("S6")
    assert s6.passed and s6.details["excess_max_mm"] == 0.0
    assert s6.details["edge_max_mm"] == pytest.approx(0.15)  # the absolute maximum is reported
    assert s6.details["reference_max_mm"] == pytest.approx(0.15)


def test_s6_fails_on_what_the_morph_adds_to_the_reference_tolerance():
    ref = _with_edge_tolerance(0.15)
    res = _with_edge_tolerance(0.15 + 0.01)  # +0.01 mm on the same entity > 0.0025 mm
    s6 = evaluate_strict(res, ref, TC, criteria=("S6",)).criterion("S6")
    assert not s6.passed and s6.details["excess_max_mm"] == pytest.approx(0.01, abs=1e-9)
    assert s6.issues[0].code == "VALIDATION.ENTITY_TOLERANCE_EXCEEDED"
    assert s6.details["excess_worst_entity"] == s6.details["worst_entities"]["edge"]


def test_s6_increase_is_judged_per_entity_not_against_the_global_maximum():
    ref = _with_edge_tolerance(0.15, which=0)  # coarse entity 0, fine entity 1
    res = _with_edge_tolerance(0.02, which=1)  # grows entity 1 by 0.02 > tau (reference 1e-7)
    s6 = evaluate_strict(res, ref, TC, criteria=("S6",)).criterion("S6")
    assert not s6.passed and s6.details["excess_max_mm"] == pytest.approx(0.02, abs=1e-6)


def test_entity_tolerances_are_keyed_by_entity_id():
    tols = entity_tolerances(_with_edge_tolerance(0.2))
    assert max(tols.values()) == pytest.approx(0.2) and len(tols) == 8 + 12 + 6
    assert {k.split(":")[1][0] for k in tols} == {"V", "E", "F"}


def test_floor_takes_the_reference_shape_tolerance_so_a_finer_target_is_not_resolvable():
    ch = InputCharacteristics(50, 60, shape_tolerance_mm=0.19)
    assert floor(ch).total_mm >= 0.19
    tc = ToleranceContext.from_spec(ToleranceSpec.tier("engineering"), ch)
    assert not tc.resolvable and tc.target_mm < tc.floor_mm


# -- robustness fallbacks -----------------------------------------------------------------------


def test_tessellation_retries_with_a_larger_angle_and_reports_it(monkeypatch, part_handle):
    real = tess_mod._tessellate_once

    def flaky(shape, lin, ang, parallel):
        if ang < 0.3:
            raise KernelError.create("KERNEL.TESSELLATION_FAILED", "face 3 has no triangulation")
        return real(shape, lin, ang, parallel)

    monkeypatch.setattr(tess_mod, "_tessellate_once", flaky)
    mesh = tessellate(part_handle, 0.1, 0.2)
    assert mesh.requested_angular_rad == 0.2 and mesh.angular_deflection_rad == 0.35
    assert mesh.linear_deflection_mm == 0.1  # the linear deflection is never relaxed


def test_tessellation_retries_finer_when_no_angle_helps(monkeypatch, part_handle):
    """A face of SimJEB 205 has a triangulation at 0.05 and at 0.01 mm, and none at 0.02 mm at any
    angle: a valid surface was given up for it (report 39)."""
    real = tess_mod._tessellate_once

    def flaky(shape, lin, ang, parallel):
        if lin > 0.03:
            raise KernelError.create("KERNEL.TESSELLATION_FAILED", "face 3 has no triangulation")
        return real(shape, lin, ang, parallel)

    monkeypatch.setattr(tess_mod, "_tessellate_once", flaky)
    mesh = tessellate(part_handle, 0.1, 0.2)
    assert mesh.linear_deflection_mm == 0.025
    assert mesh.requested_angular_rad == mesh.angular_deflection_rad == 0.2


def test_the_sampled_check_retries_finer_too(monkeypatch, part_handle):
    from reshape.kernel.selfint import SIGeometry

    real, used = SIGeometry._tessellate_once, []

    def flaky(self, lin, ang):
        used.append((lin, ang))
        return None if lin > 0.06 else real(self, lin, ang)

    monkeypatch.setattr(SIGeometry, "_tessellate_once", flaky)
    geo = SIGeometry(part_handle)
    assert len(geo.tessellate(0.1, 0.35)) == geo.n_faces
    assert used == [(0.1, 0.35), (0.1, 0.5), (0.1, 1.0), (0.05, 0.35)]
    assert geo.tessellation_angle_rad == 0.35


def test_tessellation_still_fails_when_no_angle_works(monkeypatch, part_handle):
    def broken(*a, **k):
        raise KernelError.create("KERNEL.TESSELLATION_FAILED", "face 3 has no triangulation")

    monkeypatch.setattr(tess_mod, "_tessellate_once", broken)
    with pytest.raises(KernelError, match="no triangulation"):
        tessellate(part_handle, 0.1, 0.2)


def test_a_face_that_nothing_helps_ends_the_tessellation_at_once(monkeypatch, part_handle):
    """The whole of a turbine blade takes three minutes, each of 15 faces whose outline crosses
    itself nothing: it was triangulated eight times for the same answer."""
    whole, alone, index = [], [], part_handle.index
    lost = [index.face(index.faces[k]) for k in (2, 4)]

    def broken(_shape, lin, ang, _parallel):
        whole.append((lin, ang))
        raise KernelError.create("KERNEL.TESSELLATION_FAILED", "face 3 has no triangulation",
                                 entities=("ref:F3", "ref:F5"))  # fmt: skip

    def missing(shape, lin, ang):
        assert any(shape.IsSame(f) for f in lost)
        alone.append((lin, ang))
        return (0,)

    monkeypatch.setattr(tess_mod, "_tessellate_once", broken)
    monkeypatch.setattr(tess_mod, "_faces_missing", missing)
    with pytest.raises(KernelError, match="face 3 has no triangulation") as failed:
        tessellate(part_handle, 0.1, 0.2)
    assert failed.value.issue.entities == ("ref:F3", "ref:F5")
    assert whole == [(0.1, 0.2)]
    assert alone == [(0.1, 0.35), (0.1, 0.5), (0.1, 1.0), (0.05, 0.2), (0.025, 0.2), (0.0125, 0.2)]


def test_the_nodal_check_reports_the_tessellation_fallback(monkeypatch, part_step, part_nodes):
    from reshape.api import check_nodal_file

    real = tess_mod._tessellate_once

    def flaky(shape, lin, ang, parallel):
        if ang < 0.3:
            raise KernelError.create("KERNEL.TESSELLATION_FAILED", "face 3 has no triangulation")
        return real(shape, lin, ang, parallel)

    monkeypatch.setattr(tess_mod, "_tessellate_once", flaky)
    report = check_nodal_file(part_step, part_nodes.csv_path)
    codes = [i.code for i in report.issues]
    assert "KERNEL.TESSELLATION_FALLBACK" in codes
    assert report.passed  # the checks themselves are unchanged


def test_a_very_short_edge_with_coincident_points_gets_a_curve():
    """SimJEB 183, edge E982 (0.028 mm): consecutive points coincide once the ends are moved onto
    the vertices. ``GeomAPI_Interpolate`` refused them; the skeleton's curve passes through."""

    def points(t):
        x = np.where((t > 0.011) & (t < 0.012), 0.011, t)
        return np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)

    curve, dev = interpolate(points, 0.0, 0.028, 0.028, 1e-5)
    s = np.linspace(0.0, 0.028, 401)
    off = float(np.linalg.norm(curve.evaluate(s) - points(s), axis=1).max())
    assert off < 1e-3 and dev < 1e-3  # measured, never assumed; enters the tolerance


def test_a_regular_edge_is_interpolated_within_the_tolerance():
    curve, dev = interpolate(lambda t: np.stack([t, np.sin(t), np.zeros_like(t)], axis=1),
                             0.0, 10.0, 12.0, 1e-3)  # fmt: skip
    s = np.linspace(0.0, 10.0, 1001)
    assert dev < 1e-3 and np.abs(curve.evaluate(s)[:, 1] - np.sin(s)).max() < 1.5e-3


# -- issue codes that had no test ---------------------------------------------------------------


def _faces(shape):
    ex, out = TopExp_Explorer(shape, TopAbs_FACE), []
    while ex.More():
        out.append(topods.Face(ex.Current()))
        ex.Next()
    return out


def test_s1_names_invalid_shape_for_a_solid_with_a_misoriented_face():
    ref = ShapeHandle.from_shape(_box(), "t")
    faces = _faces(_box())
    shell, solid, b = TopoDS_Shell(), TopoDS_Solid(), BRep_Builder()
    b.MakeShell(shell)
    for k, f in enumerate(faces):
        b.Add(shell, f.Reversed() if k == 0 else f)
    b.MakeSolid(solid)
    b.Add(solid, shell)
    rep = evaluate_strict(ShapeHandle.from_shape(solid, "t"), ref, TC, criteria=("S1",))
    s1 = rep.criterion("S1")
    assert not s1.passed and [i.code for i in s1.issues] == ["VALIDATION.INVALID_SHAPE"]


def _ctx_and_dev(verdict, lower, upper):
    from reshape.core.issues import DiagnosticsSink

    ctx = RunContext(config=None, diagnostics=DiagnosticsSink())  # type: ignore[arg-type]
    dev = SimpleNamespace(verdict=verdict, combined=SimpleNamespace(lower_mm=lower, upper_mm=upper))
    return ctx, dev


@pytest.mark.parametrize(
    ("verdict", "code", "severity"),
    [
        (Verdict.FAIL, "VALIDATION.ACCURACY_ABOVE_TARGET", Severity.ERROR),
        (Verdict.INCONCLUSIVE, "VALIDATION.ACCURACY_INCONCLUSIVE", Severity.WARNING),
        (Verdict.NOT_RESOLVABLE, "VALIDATION.ACCURACY_NOT_RESOLVABLE", Severity.WARNING),
    ],
)
def test_accuracy_verdicts_raise_their_issue(verdict, code, severity):
    ctx, dev = _ctx_and_dev(verdict, 0.02, 0.03)
    _accuracy_issue(ctx, dev, TC)
    (issue,) = ctx.diagnostics.issues
    assert issue.code == code and issue.severity is severity


def test_a_pass_raises_no_accuracy_issue():
    ctx, dev = _ctx_and_dev(Verdict.PASS, 0.001, 0.002)
    _accuracy_issue(ctx, dev, TC)
    assert ctx.diagnostics.issues == ()


def test_writing_a_brep_onto_a_directory_is_input_write_failed(tmp_path):
    h = ShapeHandle.from_shape(_box(), "t")
    target = tmp_path / "result.brep"
    target.mkdir()  # the writer cannot create a file where a directory is
    with pytest.raises(InputError) as exc:
        write_brep(h, target)
    assert exc.value.issue.code == "INPUT.WRITE_FAILED"
