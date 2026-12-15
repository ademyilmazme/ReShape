"""Nodal-file check without morphing: the pipeline behind ``api.check_nodal_file``."""

from __future__ import annotations

from pathlib import Path

from ..core.config import Mode3Options
from ..core.context import CancelToken
from ..core.errors import InputError, KernelError
from ..kernel import read_step
from ..morph import NodalValidationReport, read_nodal_file, validate_nodal
from ..morph.nodal_report import failure_report


def check_nodes(
    reference: Path,
    nodal_file: Path,
    options: Mode3Options,
    cancel: CancelToken | None = None,
) -> NodalValidationReport:
    """Read the reference and the nodal file and validate them.

    Unreadable input does not raise: the report carries one failed check and its fatal issue.
    """
    token = cancel or CancelToken()
    try:
        handle = read_step(reference).handle
        field = read_nodal_file(
            nodal_file,
            semantics=options.semantics,
            direction=options.direction,
            unit_factor=options.unit_factor,
        )
        return validate_nodal(
            field, handle, options.thresholds, cancel_check=lambda: token.check("validate_nodes")
        )
    except (InputError, KernelError) as exc:
        return failure_report(exc.issue)
