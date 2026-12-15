# ruff: noqa: PT018, PT011
"""Guard: OpenCascade failures become KernelError; silent failures are checked; faults inject."""

from __future__ import annotations

import pytest
from OCC.Core.Exception import ClassNotWrappedError
from OCC.Core.Geom import Geom_Circle
from OCC.Core.gp import gp_Ax2, gp_Dir

from reshape.core.errors import Cancelled, KernelError
from reshape.core.issues import Issue, Severity
from reshape.kernel.guard import (
    check_done,
    check_status,
    inject_fault,
    occ_guard,
    parse_occ_error,
)


def test_parse_occ_error_formats():
    text = "OpenCASCADE Error [Standard_ConstructionError]: gp_Dir() zero norm (in gp_Dir)"
    assert parse_occ_error(text)[0] == "Standard_ConstructionError"
    assert "zero norm" in parse_occ_error(text)[1]
    assert parse_occ_error("OpenCASCADE Error [Name] (in X::Y)\nmore")[0] == "Name"
    assert parse_occ_error("some other RuntimeError") is None


def test_real_occ_exception_is_converted_with_operation_and_entities():
    with pytest.raises(KernelError) as info, occ_guard("make_dir", entities=("ref:F3", "ref:E7")):
        gp_Dir(0, 0, 0)
    err = info.value
    assert err.code == "KERNEL.OCC_ERROR" and err.operation == "make_dir"
    assert err.occ_name == "Standard_ConstructionError"
    assert err.issue.entities == ("ref:F3", "ref:E7") and "ref:F3" in err.issue.message
    assert isinstance(err.__cause__, RuntimeError)


def test_second_real_failure_form_without_message():
    with pytest.raises(KernelError) as info, occ_guard("circle"):
        Geom_Circle(gp_Ax2(), -1.0)
    assert info.value.occ_name == "Standard_ConstructionError"


def test_class_not_wrapped_error_is_caught_although_base_exception():
    assert not issubclass(ClassNotWrappedError, Exception)
    assert issubclass(ClassNotWrappedError, BaseException)
    with pytest.raises(KernelError) as info, occ_guard("unwrapped"):
        raise ClassNotWrappedError("Foo is not wrapped")
    assert info.value.code == "KERNEL.NOT_WRAPPED" and "not wrapped" in info.value.issue.message


def test_foreign_exceptions_pass_through_unchanged():
    with pytest.raises(RuntimeError, match="plain"), occ_guard("op"):
        raise RuntimeError("plain runtime error")
    with pytest.raises(ZeroDivisionError), occ_guard("op"):
        1 / 0  # noqa: B018
    cancelled = Cancelled(Issue("CANCELLED.REQUESTED", Severity.FATAL, "s", "m"))
    with pytest.raises(Cancelled), occ_guard("op"):
        raise cancelled


def test_kernel_error_is_not_double_wrapped():
    inner = KernelError.create("KERNEL.NOT_DONE", "inner")
    with pytest.raises(KernelError) as info, occ_guard("outer"):
        raise inner
    assert info.value is inner


def test_check_done_and_status():
    class Builder:
        def __init__(self, done):
            self._done = done

        def IsDone(self):
            return self._done

    check_done(Builder(True), "build")
    with pytest.raises(KernelError) as info:
        check_done(Builder(False), "build", entities=["ref:F1"])
    assert info.value.code == "KERNEL.NOT_DONE" and info.value.issue.entities == ("ref:F1",)
    assert check_status(1, (1,), "read") == 1
    with pytest.raises(KernelError) as bad:
        check_status(2, (1,), "read", names={2: "RetError"})
    assert bad.value.code == "KERNEL.BAD_STATUS" and "RetError" in bad.value.issue.message


def test_fault_injection_exception_and_not_done_are_scoped():
    boom = RuntimeError("OpenCASCADE Error [Standard_Failure]: injected")
    with inject_fault("op_a", boom):
        with pytest.raises(KernelError) as info, occ_guard("op_a"):
            pass  # the body is never reached
        assert info.value.occ_name == "Standard_Failure"
        with occ_guard("other_op"):  # other operations are unaffected
            pass
    with occ_guard("op_a"):  # removed on exit
        pass

    class Done:
        def IsDone(self):
            return True

    with inject_fault("builder", "not_done"):
        with pytest.raises(KernelError, match="IsDone"):
            check_done(Done(), "builder")
    check_done(Done(), "builder")
    with pytest.raises(ValueError):
        inject_fault("x", "bogus").__enter__()  # type: ignore[arg-type]


def test_fault_injection_class_not_wrapped():
    with inject_fault("op_b", ClassNotWrappedError("nope")):
        with pytest.raises(KernelError) as info, occ_guard("op_b"):
            pass
        assert info.value.code == "KERNEL.NOT_WRAPPED"
