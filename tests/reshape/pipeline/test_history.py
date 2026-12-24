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
def _ends_on_two(pipe, request, left_out):
    for name in (A, B):
        if name not in left_out:
            pipe.send(("at", name))
            os._exit(ACCESS_VIOLATION)
    pipe.send(("at", "fillet C"))
    pipe.send(("at", ""))
    pipe.send(("history", left_out))


def _stays_on_one(pipe, request, left_out):
    if A not in left_out:
        pipe.send(("at", A))
        time.sleep(60.0)
    pipe.send(("history", left_out))


def _ends_elsewhere(pipe, request, left_out):
    pipe.send(("at", A))
    pipe.send(("at", ""))
    os._exit(ACCESS_VIOLATION)


def _never_answers(pipe, request, left_out):
    time.sleep(60.0)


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


def test_there_is_an_end_to_beginning_anew(block, monkeypatch):
    monkeypatch.setattr(H, "_work", _ends_on_two)
    monkeypatch.setattr(H, "ATTEMPTS", 1)
    with pytest.raises(KernelError, match="ended the process"):
        H.recognise_apart(block, COARSE, None, None)


def test_a_call_that_does_not_come_back_is_left_out(block, monkeypatch):
    monkeypatch.setattr(H, "_work", _stays_on_one)
    monkeypatch.setattr(H, "CALL_S", 0.5)
    assert H.recognise_apart(block, COARSE, None, None) == (A,)


def test_an_end_that_no_call_explains_is_an_error(block, monkeypatch):
    monkeypatch.setattr(H, "_work", _ends_elsewhere)
    with pytest.raises(KernelError, match="ended the process") as caught:
        H.recognise_apart(block, COARSE, None, None)
    assert caught.value.code == "KERNEL.CRASH"


def test_time_and_the_request_to_stop_are_kept(block, monkeypatch):
    monkeypatch.setattr(H, "_work", _never_answers)
    began = time.monotonic()
    with pytest.raises(ResourceExceeded):
        H.recognise_apart(block, COARSE, None, None, timeout_s=0.5)
    with pytest.raises(Cancelled):
        H.recognise_apart(block, COARSE, None, None, cancelled=lambda: True)
    assert time.monotonic() - began < 10.0  # neither waited for the process to end by itself
