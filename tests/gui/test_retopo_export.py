"""What the Retopology workspace says of a file it exported."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from reshape_gui.retopo import RetopoSession


@pytest.mark.parametrize("why", [[], ["vertex deviation 0.01 mm > 1e-06 mm"]])
def test_an_export_says_whether_the_file_holds_the_solid(tmp_path, why):
    said = {"roundtrip": {"passed": not why, "reasons": why}}
    (tmp_path / "p.report.json").write_text(json.dumps(said), encoding="utf-8")
    log, shown = [], []
    session = SimpleNamespace(
        w=SimpleNamespace(bottom=SimpleNamespace(append_log=log.append)),
        panel=SimpleNamespace(message=SimpleNamespace(setText=shown.append)),
    )
    RetopoSession._exported(session, str(tmp_path / "p.step"))
    assert "p.step" in log[0]
    assert ("NOT the same solid: vertex deviation 0.01 mm" in log[0]) is bool(why)
    assert len(shown) == len(why)
