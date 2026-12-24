"""A deterministic work clock for reconstruction budgets.

Budgets of the segmentation are counted in fitting work, not in seconds: an analytic fit spends
one unit, a freeform (B-spline) or tube fit ``FREEFORM_UNITS``. A result therefore depends on
the mesh only; the machine's load changes how long a run takes, never its geometry (a wall-clock
deadline left regions unfitted under load, report 27).

The feature history of a solid is the exception (``recon.parametric``): it has a result from the
start, the solid itself, and looks for a better one as long as its caller is ready to wait, which
is said in seconds (``Deadline``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

FREEFORM_UNITS = 30.0  # a B-spline / tube least-squares fit, in analytic fits (measured)

_spent = 0.0


def spend(units: float = 1.0) -> None:
    global _spent
    _spent += units


def now() -> float:
    """Work spent so far in this process (units); budgets are ``now() + budget``."""
    return _spent


@dataclass(frozen=True, slots=True)
class Deadline:
    """A moment on the wall clock after which nothing new is begun. What runs is not stopped."""

    end: float  # as of ``time.perf_counter``

    @classmethod
    def after(cls, seconds: float) -> Deadline:
        return cls(time.perf_counter() + float(seconds))

    def left(self) -> float:
        """Seconds until then (negative afterwards)."""
        return self.end - time.perf_counter()

    def over(self) -> bool:
        return self.left() <= 0.0
