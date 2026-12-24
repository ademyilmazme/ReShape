"""A Siemens NX that is not there, for the adapter outside and for the code that runs inside.

``simulated``: a program that takes the job's request and says of its body what the test tells it
to; it "draws its points" on the solid itself, or beside it. ``journal``: the names of the code for
NX, whose ``NXOpen`` is a stand-in."""

from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock

import pytest

from reshape_adapters import nx_batch
from reshape_adapters.nx_script import script

OLD = b"AN EARLIER GOOD PART"
FAKE = r"""
import json, os, sys

say = json.load(open(os.environ["FAKE_NX"]))
request = json.load(open(sys.argv[3]))
json.dump(request, open(os.environ["FAKE_NX"] + ".request", "w"))
ref = request["reference"]
measure = dict(verdict="same", reasons=[], undecided=[], near=[], remarks=[], solids=ref["solids"],
               faces=ref["faces"], mass=dict(volume_rel_diff=1e-9, area_rel_diff=1e-9),
               points=dict(n=9, measured=9, max_mm=1e-9))
measure.update(say.get("measure", {}))
result = dict(ok=True, stage="done", form=request["forms"][0]["form"], measure=measure,
              verdict=measure["verdict"], part="form0.prt", nx_points="nx_points.txt")
if request["job"] == "features" and "crash" in say:
    json.dump(dict(ok=False, stage="features", detail="2 of 5"), open("result.json", "w"))
    sys.exit(say["crash"])
if request["job"] == "features":
    result.update(native=True, ready=True, features=[
        dict(name=s["name"], kind=s["kind"], ids=s["ids"], built=True, way="Extrude", numbers={})
        for s in request["steps"]])
result.update(say.get("result", {}))
rows = [[float(c) for c in line.split()] for line in open(ref["points"])][:say.get("n", 400)]
dx = say.get("off", 0.0)
open("nx_points.txt", "w").writelines("0 %.9f %.9f %.9f\n" % (x + dx, y, z) for x, y, z in rows)
open("form0.prt", "wb").write(b"NEW PART " + request["attributes"]["RESHAPE_SOURCE"].encode())
json.dump(result, open("result.json", "w"))
"""


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    """``run(export, step, **say)``: an export with the simulated NX over an earlier part; what it
    returned, the target and the stages it told. ``run.request()``: what NX was asked to do."""
    program = tmp_path / "fake_nx.py"
    program.write_text(FAKE, encoding="utf-8")
    exe = tmp_path / "run_journal.cmd"
    exe.write_text(f'@"{sys.executable}" -I "{program}" %*\n', encoding="mbcs")
    (tmp_path / "jobs").mkdir()
    monkeypatch.setattr(nx_batch.tempfile, "tempdir", str(tmp_path / "jobs"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("FAKE_NX", str(tmp_path / "say.json"))
    target = tmp_path / "Parça ğş" / "rod.prt"
    target.parent.mkdir()
    target.write_bytes(OLD)

    def run(export, step, **say):
        (tmp_path / "say.json").write_text(json.dumps(say), encoding="utf-8")
        stages: list[str] = []
        out = export(step, target, run_journal=exe, on_stage=stages.append,
                     cancelled=lambda: bool(say.get("cancel")))  # fmt: skip
        assert list((tmp_path / "jobs").iterdir()) == []  # nothing is left lying about
        return out, target, stages

    run.request = lambda: json.loads((tmp_path / "say.json.request").read_text(encoding="utf-8"))
    return run


@pytest.fixture
def journal(monkeypatch, tmp_path):
    """The names of the journal, to be read and to be replaced."""
    nx = MagicMock()
    nx.NXException = type("NXException", (Exception,), {})
    for name in ("", ".UF", ".GeometricAnalysis", ".Features", ".GeometricUtilities"):
        monkeypatch.setitem(sys.modules, "NXOpen" + name, nx)
    monkeypatch.chdir(tmp_path)
    names = {"__name__": "journal"}
    exec(compile(script(), "job.py", "exec"), names)
    return names
