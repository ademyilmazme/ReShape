"""The feature history in a process of its own: what ends that process costs neither the history
nor its caller, what does not come back is stopped, and a request to stop is heard.

``_work`` of the module is replaced by functions of this file; the spawned process finds them here.
"""

from __future__ import annotations

import os
import time

import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

from reshape.api import parametric_history
from reshape.core.errors import Cancelled, KernelError, ResourceExceeded
from reshape.core.tolerance import ToleranceSpec
from reshape.kernel import ShapeHandle, write_step
from reshape.pipeline import history as H

COARSE = ToleranceSpec.tier("coarse")
A, B = "fillet A", "without [3] of 9 faces"
ACCESS_VIOLATION = 0xC0000005


@pytest.fixture(scope="module")
def block(tmp_path_factory):
    path = tmp_path_factory.mktemp("block") / "block.step"
    box = BRepPrimAPI_MakeBox(30.0, 20.0, 10.0).Shape()
    write_step(ShapeHandle.from_shape(box, "block"), path)
    return path


# -- what the spawned process does instead ----------------------------------------------------
def _calls(pipe, order, names, bad, end=lambda: os._exit(ACCESS_VIOLATION)):
    """The calls that were made, and came back."""
    made = []
    for name in names:
        if name in order.left_out or (order.known is not None and name not in order.known):
            continue
        pipe.send(("at", name))
        if name in bad:
            end()
        pipe.send(("at", ""))
        made.append(name)
    return made


def _ends_on_two(pipe, request, order):
    _calls(pipe, order, (A, B, "fillet C"), (A, B))
    pipe.send(("history", order.left_out))


def _ends_often(pipe, request, order):
    names = [f"{word} {n}" for n in range(9) for word in ("good", "bad")]
    pipe.send(("history", _calls(pipe, order, names, names[1::2])))


def _stays_on_three(pipe, request, order):
    """It writes down when it begins to stay."""

    def stay():
        (request[3] / str(len(order.left_out))).write_text(str(time.monotonic()))
        time.sleep(60.0)

    pipe.send(("history", _calls(pipe, order, "ABCD", "ABC", stay)))


def _stays_at_last(pipe, request, order):
    """Of the calls that have come back one does not when it is made again."""
    stays = "" if order.known is None else "A"
    made = _calls(pipe, order, "AB", stays, lambda: time.sleep(60.0))
    _calls(pipe, order, "C", "C")
    pipe.send(("history", (order.left_out, made)))


def _slow_but_known(pipe, request, order):
    """The first call takes long and comes back; the second does not."""
    pipe.send(("at", A))
    time.sleep(0.7)
    pipe.send(("at", ""))
    _calls(pipe, order, (B,), (B,))
    pipe.send(("history", order.left_out))


def _takes_too_long(pipe, request, order):
    made = _calls(pipe, order, (A, B), ())
    if order.known is None:
        time.sleep(60.0)
    pipe.send(("history", (made, order.budget_s)))


def _ends_elsewhere(pipe, request, order):
    _calls(pipe, order, (A,), ())
    os._exit(ACCESS_VIOLATION)


def _ends_elsewhere_once(pipe, request, order):
    began = request[3] / "began"
    if began.exists():
        pipe.send(("history", _calls(pipe, order, (A, B), ())))
        return
    began.touch()
    os._exit(7)


def _never_answers(pipe, request, order):
    time.sleep(60.0)


class _EndsAsItIsRead:
    """The process ends while it is told what to do, before it has opened its end of the pipe."""

    def __reduce__(self):
        return os._exit, (ACCESS_VIOLATION,)


# ---------------------------------------------------------------------------------------------
def test_the_answer_is_that_of_this_process(block, tmp_path):
    here = parametric_history(block, output_dir=tmp_path / "here")
    apart = parametric_history(block, output_dir=tmp_path / "apart", isolated=True)
    assert apart.verified
    assert apart == here
    files = [sorted(p.name for p in (tmp_path / k).iterdir()) for k in ("here", "apart")]
    assert files[0] == files[1] == ["feature_history.json", "feature_history_solid.step"]


def test_a_file_without_a_single_solid_is_refused_as_in_this_process(tmp_path):
    path = tmp_path / "face.step"
    face = BRepPrimAPI_MakeBox(3.0, 2.0, 1.0).TopFace()
    write_step(ShapeHandle.from_shape(face, "face"), path)
    with pytest.raises(ValueError, match="holds 0 solids"):
        parametric_history(path, isolated=True)


def test_a_call_that_ends_the_process_is_left_out(block, monkeypatch):
    monkeypatch.setattr(H, "_work", _ends_on_two)
    assert H.recognise_apart(block, COARSE, None, None) == (A, B)


def test_after_many_lost_calls_what_was_found_is_kept(block, monkeypatch):
    """Of 9 bad calls the last two are not met: the last process makes only calls that came back."""
    monkeypatch.setattr(H, "_work", _ends_often)
    monkeypatch.setattr(H, "LOST_CALLS", 3)
    assert H.recognise_apart(block, COARSE, None, None) == ["good 0", "good 1", "good 2"]


def test_calls_that_do_not_come_back_are_left_out_with_less_and_less_patience(
    block, monkeypatch, tmp_path
):
    monkeypatch.setattr(H, "_work", _stays_on_three)
    monkeypatch.setattr(H, "CALL_S", 6.0)
    ends, inner = [], H._attempt

    def attempt(*args):
        said = inner(*args)
        ends.append(time.monotonic())  # one clock for all processes
        return said

    monkeypatch.setattr(H, "_attempt", attempt)
    assert H.recognise_apart(block, COARSE, None, tmp_path) == ["D"]
    for n, patience in enumerate((6.0, 3.0, 2.0)):
        waited = ends[n] - float((tmp_path / str(n)).read_text())
        assert patience - 0.1 < waited < patience + 0.9


def test_a_call_that_once_came_back_is_waited_for(block, monkeypatch):
    monkeypatch.setattr(H, "_work", _slow_but_known)
    monkeypatch.setattr(H, "CALL_S", 1.2)
    assert H.recognise_apart(block, COARSE, None, None) == (B,)


def test_when_time_gets_short_what_was_found_is_kept(block, monkeypatch):
    monkeypatch.setattr(H, "_work", _takes_too_long)
    made, budget = H.recognise_apart(block, COARSE, None, None, timeout_s=15.0)
    assert made == [A, B]
    assert 2.0 < budget <= 3.0  # half of the 6 s that were kept for it


def test_a_call_that_came_back_and_then_stays_is_left_out(block, monkeypatch):
    """A larger part lost all its holes so when the machine had much to do."""
    monkeypatch.setattr(H, "_work", _stays_at_last)
    monkeypatch.setattr(H, "LOST_CALLS", 1)
    monkeypatch.setattr(H, "CALL_S", 1.0)
    assert H.recognise_apart(block, COARSE, None, None) == (("C", "A"), ["B"])


def test_an_end_that_no_call_explains_is_an_error(block, monkeypatch):
    monkeypatch.setattr(H, "_work", _ends_elsewhere)
    with pytest.raises(KernelError, match="ended the process.*exit code") as caught:
        H.recognise_apart(block, COARSE, None, None)
    assert caught.value.code == "KERNEL.CRASH"


def test_after_the_first_such_end_it_is_tried_once_more(block, monkeypatch, tmp_path):
    """A yoke ended so once, and not in ten more runs."""
    monkeypatch.setattr(H, "_work", _ends_elsewhere_once)
    assert H.recognise_apart(block, COARSE, None, tmp_path) == [A, B]


def test_an_end_before_the_pipe_is_open_is_noticed(block, monkeypatch):
    """Its end of the pipe then stays open in this process, and says nothing."""
    monkeypatch.setattr(H, "_work", _EndsAsItIsRead())
    began = time.monotonic()
    with pytest.raises(KernelError, match="ended the process"):
        H.recognise_apart(block, COARSE, None, None, timeout_s=60.0)
    assert time.monotonic() - began < 20.0


def test_time_and_the_request_to_stop_are_kept(block, monkeypatch):
    monkeypatch.setattr(H, "_work", _never_answers)
    began = time.monotonic()
    with pytest.raises(ResourceExceeded):
        H.recognise_apart(block, COARSE, None, None, timeout_s=0.5)
    with pytest.raises(Cancelled):
        H.recognise_apart(block, COARSE, None, None, cancelled=lambda: True)
    assert time.monotonic() - began < 10.0  # neither waited for the process to end by itself
