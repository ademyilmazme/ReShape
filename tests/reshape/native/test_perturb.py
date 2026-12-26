"""Drivers that still work, and one that a replaced face has cut off (report 43, section 25)."""

from __future__ import annotations

import numpy as np
import pytest
from toycad import Flange, Refused, on_faces, plane

from reshape.native.controls import Policy, free_numbers
from reshape.native.perturb import judge, respond, summary, watch
from reshape.native.records import NativeHistory

COLD = {"Ro": "60.18", "Dh": "9.06"}


def _verdicts(cold, hot=None, over=lambda: False):
    hot = hot or Flange()
    history = NativeHistory.from_dict(hot.history())
    drivers, _ = free_numbers(history, Policy(), 130.0)
    points, _, of = on_faces(Flange())
    groups = [[f["key"]] for f in hot.face_list()]
    step = {c.of: c.step for c in drivers}
    rows = {}
    for name, part in (("hot", hot), ("cold", cold)):
        now = {n["key"]: n["value"] for n in part.history()["expressions"]}
        places = watch(part, points, of, groups, ["Rb"])
        rows[name] = respond(part, places, drivers, now, step, over if name == "cold" else
                             (lambda: False)), places  # fmt: skip
    noise = max(p.noise for _, p in rows.values())
    return {c.label: judge(c, c.step, rows["hot"][0].get(c.of), rows["cold"][0].get(c.of), of,
                           noise) for c in drivers}, len(drivers)  # fmt: skip


def test_an_edited_part_answers_as_the_original_does():
    got, n = _verdicts(Flange(COLD))
    assert {v.result for v in got.values()} == {"kept"}
    assert got["Ro"].cold_mm == pytest.approx(got["Ro"].step, rel=1e-3)
    told = summary(list(got.values()), n)
    assert told["passed"] == told["eligible"] == n


class Capped(Flange):
    """The top of the hub is a fixed plane: its height drives it no more."""

    def faces(self, v):
        out = super().faces(v)
        out["R4"] = ("F1", plane([0, 0, 25.0], [0, 0, 1]))
        return out


def test_a_driver_of_a_fixed_face_is_masked():
    got, _ = _verdicts(Capped(COLD))
    assert got["H"].result == "masked"
    assert got["H"].faces == (4,)
    assert {v.result for k, v in got.items() if k != "H"} == {"kept"}


class Stuck(Flange):
    def faces(self, v):
        if v["Dh"] > 9.06 or not 11.0 < v["T"] < 12.5:
            raise Refused("HOLES can then not be built")
        if v["Dbore"] != 40.0:
            raise Refused("BLANK can then not be built")
        return super().faces(v)


def test_what_the_edited_part_refuses():
    got, n = _verdicts(Stuck(COLD))
    assert got["Dh"].result == "one-sided"
    assert got["Dbore"].result == "refused"
    assert got["Dbore"].note == "BLANK can then not be built"
    assert summary(list(got.values()), n)["passed"] == n - 1


class Doubled(Flange):
    def faces(self, v):
        return super().faces({**v, "Dhub": 60.0 + 1.5 * (v["Dhub"] - 60.0)})


def test_another_response_is_found_although_all_of_it_moves():
    got, _ = _verdicts(Doubled(COLD))
    assert got["Dhub"].result == "changed"
    assert got["Dhub"].off_mm == pytest.approx(0.25 * got["Dhub"].step, rel=1e-2)


def test_what_there_was_no_time_for_is_not_counted_as_tested():
    asked = []
    got, n = _verdicts(Flange(COLD), over=lambda: asked.append(1) or len(asked) > 2)
    told = summary(list(got.values()), n)
    assert told["tested"] == 2
    assert told["classes"]["untested"] == n - 2
    assert np.isclose(told["passed_of_eligible"], 2 / n)
