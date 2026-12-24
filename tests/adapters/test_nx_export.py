"""The solid as an NX part against a simulated NX: what is published, what is not, and what the
caller is told (report 40). The simulated session says of its body what the test tells it to, and
"draws its points" on the solid itself, or beside it."""

from __future__ import annotations

import json
import os
import sys

import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

import reshape_adapters.__main__ as cli
from reshape.kernel import write_step
from reshape_adapters import export_to_nx, nx_batch
from reshape_adapters.nx import ACCEPT_MM, LEAST_BACK, forms_of, judge, size_problem

pytestmark = pytest.mark.skipif(os.name != "nt", reason="NX runs on Windows")

OLD = b"AN EARLIER GOOD PART"
FAKE = r"""
import json, os, sys

say = json.load(open(os.environ["FAKE_NX"]))
request = json.load(open(sys.argv[3]))
ref = request["reference"]
measure = dict(verdict="same", reasons=[], undecided=[], near=[], remarks=[], solids=ref["solids"],
               faces=ref["faces"], mass=dict(volume_rel_diff=1e-9, area_rel_diff=1e-9),
               points=dict(n=9, measured=9, max_mm=1e-9))
measure.update(say.get("measure", {}))
result = dict(ok=True, stage="done", form=request["forms"][0]["form"], measure=measure,
              verdict=measure["verdict"], part="form0.prt", nx_points="nx_points.txt")
result.update(say.get("result", {}))
rows = [[float(c) for c in line.split()] for line in open(ref["points"])][:say.get("n", 400)]
dx = say.get("off", 0.0)
open("nx_points.txt", "w").writelines("0 %.9f %.9f %.9f\n" % (x + dx, y, z) for x, y, z in rows)
open("form0.prt", "wb").write(b"NEW PART " + request["attributes"]["RESHAPE_SOURCE"].encode())
json.dump(result, open("result.json", "w"))
"""


@pytest.fixture
def step(tmp_path):
    path = tmp_path / "rod.step"
    write_step(BRepPrimAPI_MakeCylinder(5.0, 40.0).Shape(), path)
    return path


@pytest.fixture
def nx(tmp_path, monkeypatch, step):
    """Export ``step`` with a simulated NX that says ``say``, over an earlier part."""
    script = tmp_path / "fake_nx.py"
    script.write_text(FAKE, encoding="utf-8")
    exe = tmp_path / "run_journal.cmd"
    exe.write_text(f'@"{sys.executable}" -I "{script}" %*\n', encoding="mbcs")
    (tmp_path / "jobs").mkdir()
    monkeypatch.setattr(nx_batch.tempfile, "tempdir", str(tmp_path / "jobs"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("FAKE_NX", str(tmp_path / "say.json"))
    target = tmp_path / "Parça ğş" / "rod.prt"
    target.parent.mkdir()
    target.write_bytes(OLD)

    def run(source=step, **say):
        (tmp_path / "say.json").write_text(json.dumps(say), encoding="utf-8")
        stages: list[str] = []
        out = export_to_nx(source, target, run_journal=exe, on_stage=stages.append,
                           cancelled=lambda: bool(say.get("cancel")))  # fmt: skip
        assert list((tmp_path / "jobs").iterdir()) == []  # nothing is left lying about
        return out, target, stages

    return run


def test_a_part_that_is_the_solid_is_published_and_verified(nx):
    out, target, stages = nx()
    assert out.verified is True
    assert out.prt == target
    assert target.read_bytes() == b"NEW PART rod.step"
    assert out.checks["points_back"] == 400
    assert out.checks["distance_mm"] < 1e-6
    assert "1 solid, 3 faces" in out.message
    assert (out.code, out.hint, out.log_folder) == ("", "", None)
    assert stages[:2] == ["preparing the solid", "starting NX (half a minute to 1.5 minutes)"]


@pytest.mark.parametrize(
    ("say", "code", "told"),
    [
        ({"off": 60.0}, "geometry_differs", "off the solid at"),
        ({"result": {"ok": False, "error": "2 faces without area", "code": "geometry_differs"}},
         "geometry_differs", "2 faces without area"),
        ({"result": {"ok": False, "stage": "save", "error": "No write access",
                     "nx_code": 640010}}, "nx_save_failed", "No write access"),
    ],
)  # fmt: skip
def test_what_is_not_the_solid_never_replaces_an_earlier_part(nx, say, code, told):
    out, target, _ = nx(**say)
    assert (out.verified, out.prt, out.code) == (False, None, code)
    assert told in out.message
    assert target.read_bytes() == OLD
    assert out.earlier_part == target
    kept = {p.name for p in out.log_folder.iterdir()}
    assert {"job.py", "request.json", "result.json", "nx_points.txt"} <= kept


def test_what_could_not_be_decided_is_said_and_not_called_verified(nx):
    out, target, _ = nx(measure={"verdict": "open", "undecided": ["the volume is known to 3 %"]})
    assert out.verified is None
    assert out.prt == target
    assert "the volume is known to 3 %" in out.message


def test_a_cancelled_export_leaves_the_earlier_part(nx):
    out, target, stages = nx(cancel=True)
    assert (out.verified, out.prt, out.code) == (False, None, "cancelled")
    assert target.read_bytes() == OLD
    assert stages == ["preparing the solid"]


def test_a_solid_too_large_for_nx_is_refused_before_nx_starts(nx, tmp_path):
    big = tmp_path / "big.step"
    write_step(BRepPrimAPI_MakeBox(gp_Ax2(gp_Pnt(), gp_Dir(0, 0, 1)), 2.2e6, 5.0, 5.0).Shape(), big)
    out, target, stages = nx(big)
    assert (out.prt, out.code) == (None, "too_large")
    assert "2200 m" in out.message
    assert "unit" in out.hint
    assert out.log_folder is None  # NX never ran
    assert target.read_bytes() == OLD
    assert stages == ["preparing the solid"]


def test_a_very_small_part_is_exported_with_a_word_on_its_unit(nx, tmp_path):
    small = tmp_path / "small.step"
    write_step(BRepPrimAPI_MakeBox(0.3, 0.1, 0.1).Shape(), small)
    out, _, _ = nx(small)
    assert out.verified is True
    assert any("Check the unit" in r for r in out.checks["remarks"])


def test_size_problem_looks_at_where_the_part_lies():
    assert size_problem({"low": [0, 0, 0], "high": [499_000.0, 1, 1]}) == ""
    assert "from the origin" in size_problem({"low": [-501_000.0, 0, 0], "high": [-500_990, 1, 1]})


@pytest.mark.parametrize(
    ("made", "tried"),
    [
        (("solid", "halved"), ("solid", "solid, simplified by NX", "halved")),
        (("solid", "turned", "halved"),
         ("solid", "turned", "turned, simplified by NX", "halved")),
        (("solid",), ("solid", "solid, simplified by NX")),
    ],
)  # fmt: skip
def test_the_forms_nx_tries(made, tried):
    forms = forms_of([(f, f"{f}.step") for f in made])
    assert tuple(f["form"] for f in forms) == tried
    simple = next(f for f in forms if f.get("optimize"))
    assert simple["file"] == f"{simple['form'].split(',')[0]}.step"


def test_faces_without_a_point_are_told():
    checks = judge(MEASURE, {"n": 900, "max_mm": 0.0, "bare": 2}, {"faces": 6})[2]
    assert checks["remarks"] == ["2 of NX's faces are too thin for a point on them: they were "
                                 "checked along their edges"]  # fmt: skip


MEASURE = {"solids": 1, "faces": 6, "points": {"measured": 2000, "max_mm": 1e-7}}


@pytest.mark.parametrize(
    ("measure", "back", "verified"),
    [
        ({}, {"n": 900, "max_mm": 1e-6}, True),
        ({"near": ["2 of 900 edge points"]}, {"n": 900, "max_mm": 0.05}, True),
        ({}, {"n": 900, "max_mm": 2 * ACCEPT_MM, "at": [0, 0, 0]}, False),
        ({}, {"n": LEAST_BACK - 1, "max_mm": 0.0}, None),
        ({}, {"n": 0}, None),
        ({"undecided": ["edge points: RuntimeError"]}, {"n": 900, "max_mm": 0.0}, None),
    ],
)
def test_the_verdict_needs_both_ways(measure, back, verified):
    got, message, checks = judge(MEASURE | measure, back, {"faces": 6})
    assert got is verified
    assert message
    assert checks["points_back"] == back["n"]


@pytest.mark.parametrize(("verified", "code"), [(True, 0), (None, 3)])
def test_the_exit_code_says_what_was_verified(nx, step, monkeypatch, capsys, verified, code):
    out, target, _ = nx(**({} if verified else {"measure": {"undecided": ["the volume"]}}))
    monkeypatch.setattr(cli, "export_to_nx", lambda *a, **k: out)
    assert cli.main(["nx", "--step", str(step), "--out", str(target)]) == code
    assert json.loads(capsys.readouterr().out)["verified"] is verified
