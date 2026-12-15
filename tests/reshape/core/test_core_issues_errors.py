# ruff: noqa: PT018, PT011
"""Issue registry, severities, diagnostics sink and the exception hierarchy (08)."""

from __future__ import annotations

import logging

import pytest

from reshape.core import errors
from reshape.core.issues import CODES, PREFIXES, DiagnosticsSink, Issue, Severity, code_info


def test_registry_is_well_formed():
    assert len(CODES) > 30
    for code, info in CODES.items():
        prefix, _, name = code.partition(".")
        assert prefix in PREFIXES and name == name.upper() and name
        assert info.description and info.hint


def test_registry_has_the_prefixes_of_08_section_1():
    needed = {"INPUT", "UNITS", "NODAL", "TOLERANCE", "KERNEL", "PIPELINE", "CANCELLED", "INTERNAL"}
    assert needed <= {c.partition(".")[0] for c in CODES}


def test_issue_requires_registered_code_and_defaults_hint():
    with pytest.raises(ValueError, match="unregistered"):
        Issue("INPUT.MADE_UP", Severity.ERROR, "s", "m")
    issue = Issue("INPUT.EMPTY_FILE", Severity.FATAL, "import", "empty")
    assert issue.hint == code_info("INPUT.EMPTY_FILE").hint
    assert issue.prefix == "INPUT"
    custom = Issue("INPUT.EMPTY_FILE", Severity.FATAL, "import", "empty", hint="mine")
    assert custom.hint == "mine"


def test_issue_to_dict_is_json_safe():
    issue = Issue(
        "NODAL.FAR_NODES", Severity.FATAL, "validate", "m", measured=float("nan"), limit=0.05,
        unit="fraction", entities=("ref:F1",),
    )  # fmt: skip
    d = issue.to_dict()
    assert d["severity"] == "fatal" and d["measured"] == "nan" and d["entities"] == ["ref:F1"]


def test_severity_ordering():
    ranks = [s.rank for s in (Severity.INFO, Severity.WARNING, Severity.ERROR, Severity.FATAL)]
    assert ranks == sorted(ranks) and len(set(ranks)) == 4


def test_sink_collects_in_order_and_logs_once(caplog):
    sink = DiagnosticsSink()
    with caplog.at_level(logging.INFO, logger="reshape.diagnostics"):
        sink.add(Issue("INPUT.STEP_UNIT_CONVERTED", Severity.INFO, "import", "inch"))
        sink.add(Issue("TOLERANCE.BELOW_FLOOR", Severity.WARNING, "characterise", "low"))
    assert [i.code for i in sink.issues] == ["INPUT.STEP_UNIT_CONVERTED", "TOLERANCE.BELOW_FLOOR"]
    assert len(caplog.records) == 2
    assert caplog.records[1].levelno == logging.WARNING
    assert not sink.has_fatal and sink.has_at_least(Severity.WARNING)
    sink.add(Issue("PIPELINE.STAGE_NOT_AVAILABLE", Severity.FATAL, "morph", "x"))
    assert sink.has_fatal and len(sink.with_code("PIPELINE.STAGE_NOT_AVAILABLE")) == 1
    assert len(sink) == 3


def test_exception_hierarchy_and_prefix_enforcement():
    err = errors.InputError.create("INPUT.EMPTY_FILE", "nothing here", stage="read")
    assert isinstance(err, errors.ReShapeError) and err.code == "INPUT.EMPTY_FILE"
    assert err.issue.severity is Severity.FATAL and "nothing here" in str(err)
    assert errors.InputError.create("UNITS.SCALE_MISMATCH", "x").issue.prefix == "UNITS"
    assert errors.InputError.create("NODAL.DUPLICATE_IDS", "x").issue.prefix == "NODAL"
    with pytest.raises(ValueError, match="cannot carry"):
        errors.KernelError.create("INPUT.EMPTY_FILE", "wrong class")
    kernel = errors.KernelError.create("KERNEL.OCC_ERROR", "boom")
    assert kernel.operation == ""


@pytest.mark.parametrize(
    ("cls", "code"),
    [
        (errors.NotResolvableError, "TOLERANCE.BELOW_FLOOR"),
        (errors.KernelError, "KERNEL.NOT_DONE"),
        (errors.Cancelled, "CANCELLED.REQUESTED"),
        (errors.InternalError, "INTERNAL.UNEXPECTED"),
    ],
)
def test_each_class_carries_its_codes(cls, code):
    assert issubclass(cls, errors.ReShapeError)
    assert cls.create(code, "msg").issue.code == code
