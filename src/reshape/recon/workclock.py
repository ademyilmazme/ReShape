"""A deterministic work clock for reconstruction budgets.

Budgets of the segmentation are counted in fitting work, not in seconds: an analytic fit spends
one unit, a freeform (B-spline) or tube fit ``FREEFORM_UNITS``. A result therefore depends on
the mesh only; the machine's load changes how long a run takes, never its geometry (a wall-clock
deadline left regions unfitted under load, report 27).
"""

from __future__ import annotations

FREEFORM_UNITS = 30.0  # a B-spline / tube least-squares fit, in analytic fits (measured)

_spent = 0.0


def spend(units: float = 1.0) -> None:
    global _spent
    _spent += units


def now() -> float:
    """Work spent so far in this process (units); budgets are ``now() + budget``."""
    return _spent
