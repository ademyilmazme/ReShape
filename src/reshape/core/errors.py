"""The exception hierarchy of architecture 08 section 2; every exception carries an ``Issue``.

An unrecoverable event raises; the pipeline converts it into the final ``RunResult``. The
public API raises only for misuse (``ValueError``/``TypeError``), never for a failed run.
"""

from __future__ import annotations

from typing import ClassVar, Self

from .issues import Issue, Severity


class ReShapeError(Exception):
    """Base class. ``issue`` describes the failure; ``prefixes`` restricts the codes."""

    prefixes: ClassVar[frozenset[str] | None] = None
    default_severity: ClassVar[Severity] = Severity.FATAL

    def __init__(self, issue: Issue) -> None:
        if self.prefixes is not None and issue.prefix not in self.prefixes:
            raise ValueError(
                f"{type(self).__name__} cannot carry code {issue.code!r} "
                f"(allowed prefixes: {sorted(self.prefixes)})"
            )
        super().__init__(f"{issue.code}: {issue.message}")
        self.issue = issue

    @property
    def code(self) -> str:
        return self.issue.code

    @classmethod
    def create(
        cls,
        code: str,
        message: str,
        *,
        stage: str = "",
        severity: Severity | None = None,
        entities: tuple[str, ...] = (),
        measured: float | None = None,
        limit: float | None = None,
        unit: str | None = None,
    ) -> Self:
        """Build the ``Issue`` and the exception in one step."""
        issue = Issue(
            code=code,
            severity=severity or cls.default_severity,
            stage=stage,
            message=message,
            entities=entities,
            measured=measured,
            limit=limit,
            unit=unit,
        )
        return cls(issue)


class InputError(ReShapeError):
    """Unusable input: ``INPUT``, ``UNITS`` and the fatal ``NODAL`` checks."""

    prefixes = frozenset({"INPUT", "UNITS", "NODAL"})


class NotResolvableError(ReShapeError):
    """A stage cannot proceed because the target is below the floor."""

    prefixes = frozenset({"TOLERANCE"})


class NumericalError(ReShapeError):
    """``FIT``: non-convergence or ill-conditioning that the ladder could not recover."""

    prefixes = frozenset({"FIT"})


class GeometryError(ReShapeError):
    """``RECOGNITION``, ``BREP`` and ``MORPH`` failures."""

    prefixes = frozenset({"RECOGNITION", "BREP", "MORPH"})


class TopologyError(ReShapeError):
    """``TOPOLOGY`` failures: identity violations, open loops."""

    prefixes = frozenset({"TOPOLOGY", "MESH"})


class KernelError(ReShapeError):
    """``KERNEL``: an OpenCascade failure, with the operation and the entity ids."""

    prefixes = frozenset({"KERNEL"})

    def __init__(self, issue: Issue, *, operation: str = "", occ_name: str = "") -> None:
        super().__init__(issue)
        self.operation = operation
        self.occ_name = occ_name


class ValidationError(ReShapeError):
    """``VALIDATION`` and ``HEAL``: the result is not acceptable."""

    prefixes = frozenset({"VALIDATION", "HEAL"})


class ResourceExceeded(ReShapeError):
    """``RESOURCE``: memory or time budget exceeded."""

    prefixes = frozenset({"RESOURCE"})


class Cancelled(ReShapeError):
    """``CANCELLED``: cooperative cancellation was requested."""

    prefixes = frozenset({"CANCELLED"})


class InternalError(ReShapeError):
    """``INTERNAL``: a broken invariant or an unexpected exception."""

    prefixes = frozenset({"INTERNAL"})
