"""S6 is judged on the solid that was read from the STEP file, in every mode (report 39)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from OCC.Core.BRep import BRep_Builder

import reshape.api as api
from reshape.pipeline import Status
from reshape.validation import roundtrip


def _run(case, out):
    return api.morph_cad(case["step"], case["csv"], tolerance="engineering", semantics="forward",
                         direction="cold_to_hot", output_dir=out)  # fmt: skip


@pytest.mark.parametrize(("states", "status", "code"), [
    (None, Status.SUCCESS, None),
    (0.004, Status.SUCCESS, "VALIDATION.ENTITY_TOLERANCE_ABOVE_SHARE"),
    (0.6, Status.FAILED, "VALIDATION.ENTITY_TOLERANCE_EXCEEDED"),
])  # fmt: skip
def test_what_the_file_states_is_judged(states, status, code, affine_case, tmp_path, monkeypatch):
    """The target is 0.01 mm: what the reader states for one edge is above its share, or 0.6 mm."""
    read = roundtrip.read_step

    def loose(path, **kwargs):
        got = read(path, **kwargs).handle
        if states:
            BRep_Builder().UpdateEdge(got.index.edge(got.index.edges[7]), states)
        return SimpleNamespace(handle=got)

    monkeypatch.setattr(roundtrip, "read_step", loose)
    r = _run(affine_case("box", "expansion"), tmp_path / "job")
    codes = [i.code for i in r.issues if i.code.startswith("VALIDATION.ENTITY")]
    assert r.status is status, codes
    assert codes == ([code] if code else [])
    doc = json.loads((tmp_path / "job" / "report.json").read_text(encoding="utf-8"))
    s6 = doc["sections"]["roundtrip"]["entity_tolerances"]
    assert s6["status"] == doc["verdicts"]["S6"] == ("fail" if status is Status.FAILED else "pass")
    if states:
        assert s6["details"]["entity_in_file"] == "ref:E8"
        assert s6["details"]["excess_max_mm"] == pytest.approx(states, abs=1e-6)
        assert ("partial_step" in r.outputs) is (status is Status.FAILED)
