# ruff: noqa: PT018, PT011
"""Run context, cancellation (also across processes), progress and configuration."""

from __future__ import annotations

import json
import logging
import multiprocessing
import threading

import pytest

import reshape
from reshape.core import (
    Cancelled,
    CancelToken,
    ConfigError,
    FieldSemantics,
    Mode3Options,
    NodalThresholds,
    NullProgress,
    ProgressSink,
    RunContext,
)
from reshape.core.files import file_record


def test_cancel_token_in_thread():
    token = CancelToken()
    token.check("start")  # not set: no raise
    t = threading.Thread(target=token.set)
    t.start()
    t.join()
    assert token.is_set()
    with pytest.raises(Cancelled) as info:
        token.check("loop")
    assert info.value.code == "CANCELLED.REQUESTED" and "loop" in info.value.issue.message


def test_cancel_token_set_from_another_process():
    ctx = multiprocessing.get_context("spawn")
    event = ctx.Event()
    token = CancelToken(event)
    token.check()
    proc = ctx.Process(target=event.set)
    proc.start()
    proc.join(60)
    assert proc.exitcode == 0
    assert token.is_set()
    with pytest.raises(Cancelled):
        token.check("after child")


def test_progress_protocol_and_null_sink():
    sink = NullProgress()
    assert isinstance(sink, ProgressSink)
    assert sink.report("stage", 0.5, "msg") is None


def test_run_context_forwards_and_survives_failing_sink(caplog):
    seen = []

    class Recording:
        def report(self, stage, fraction, message=""):
            seen.append((stage, fraction, message))

    ctx = RunContext(config=Mode3Options(), progress=Recording())
    ctx.report("s", 1.7, "m")
    ctx.report("s", -3, "m")
    assert seen == [("s", 1.0, "m"), ("s", 0.0, "m")]

    class Broken:
        def report(self, *a, **k):
            raise RuntimeError("sink down")

    with caplog.at_level(logging.ERROR):
        RunContext(config=Mode3Options(), progress=Broken()).report("s", 0.1)
    assert "progress sink failed" in caplog.text


def test_run_context_logger_names():
    ctx = RunContext(config=Mode3Options())
    assert ctx.logger("pipeline.import").name == "reshape.pipeline.import"


def test_package_adds_only_a_null_handler():
    handlers = logging.getLogger("reshape").handlers
    assert any(isinstance(h, logging.NullHandler) for h in handlers)
    assert reshape.__version__


def test_options_defaults_and_helper():
    o = Mode3Options()
    assert o.semantics is FieldSemantics.UNKNOWN and o.direction == "unspecified"
    assert o.effective_unit_factor == 1.0
    assert (o.budget.surface_share, o.budget.edge_share) == (0.5, 0.25)
    assert Mode3Options(unit_factor=1000.0).effective_unit_factor == 1000.0


def test_options_roundtrip_through_mapping_and_json():
    o = Mode3Options(
        semantics=FieldSemantics.CONVERGED_INVERSE,
        direction="hot_to_cold",
        holdout_fraction=0.2,
        keep_analytic=False,
        unit_factor=25.4,
        thresholds=NodalThresholds(unit_ratio_pass=(0.9, 1.1), proximity_method="kdtree"),
    )
    d = o.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert Mode3Options.from_mapping(d) == o
    assert Mode3Options.from_mapping({}) == Mode3Options()
    assert o.fingerprint() == Mode3Options.from_mapping(d).fingerprint()
    assert o.fingerprint() != Mode3Options().fingerprint()


def test_options_reject_unknown_keys_at_every_level():
    with pytest.raises(ConfigError, match="unknown Mode3Options key"):
        Mode3Options.from_mapping({"smothing": 1.0})
    with pytest.raises(ConfigError, match="unknown NodalThresholds key"):
        Mode3Options.from_mapping({"thresholds": {"far_fraction": 0.1}})
    with pytest.raises(ConfigError, match="unknown ErrorBudget key"):
        Mode3Options.from_mapping({"budget": {"surface": 0.5}})
    with pytest.raises(ConfigError):
        Mode3Options.from_mapping([("holdout_fraction", 0.1)])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"holdout_fraction": 0.5},
        {"holdout_fraction": -0.1},
        {"input_uncertainty_mm": -1.0},
        {"unit_factor": 0.0},
        {"unit_factor": float("inf")},
        {"direction": "sideways"},
        {"refinement_max_rounds": -1},
        {"keep_analytic": 1},
        {"refinement_max_rounds": 1.5},
    ],
)
def test_options_validation(kwargs):
    with pytest.raises(ConfigError):
        Mode3Options(**kwargs)


def test_thresholds_validation():
    with pytest.raises(ConfigError):
        NodalThresholds(proximity_method="octree")
    with pytest.raises(ConfigError):
        NodalThresholds(unit_ratio_pass=(1.2, 0.8))
    with pytest.raises(ConfigError):
        NodalThresholds(far_fraction_fail=1.5)
    with pytest.raises(ConfigError):
        NodalThresholds(max_check_nodes=0)


def test_options_coerce_semantics_and_direction_strings():
    o = Mode3Options(semantics="Forward", direction="HOT_TO_COLD")
    assert o.semantics is FieldSemantics.FORWARD and o.direction == "hot_to_cold"


def test_semantics_parse():
    assert FieldSemantics.parse("Reversed_Approximation") is FieldSemantics.REVERSED_APPROXIMATION
    assert FieldSemantics.parse(FieldSemantics.FORWARD) is FieldSemantics.FORWARD
    with pytest.raises(ConfigError):
        FieldSemantics.parse("backward")


def test_file_record_errors_and_checksum(tmp_path):
    from reshape.core.errors import InputError

    with pytest.raises(InputError) as missing:
        file_record(tmp_path / "nope.txt")
    assert missing.value.code == "INPUT.FILE_NOT_FOUND"
    empty = tmp_path / "e.txt"
    empty.write_bytes(b"")
    with pytest.raises(InputError) as empty_err:
        file_record(empty)
    assert empty_err.value.code == "INPUT.EMPTY_FILE"
    full = tmp_path / "f.txt"
    full.write_bytes(b"abc")
    rec = file_record(full)
    assert rec.name == "f.txt" and rec.size_bytes == 3
    assert rec.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
