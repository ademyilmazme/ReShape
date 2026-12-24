"""Surface network: shared vertices and edges fixed first, faces made to follow them (report 39).

Kernel-neutral (NumPy, SciPy). Three steps are kept apart: a *prediction* (the morph, the fitted
surfaces), the *constrained correction* here, and the *realization* in ``reshape.kernel``, which
builds exactly what was solved and reads it back."""

from .clearance import Clearance, EdgeInput
from .correction import Conformed, Data, Status, Trace, conform
from .joint import Contact, joint_primitives
from .skeleton import Skeleton, SolvedEdge, build_skeleton

__all__ = [
    "Clearance",
    "Conformed",
    "Contact",
    "Data",
    "EdgeInput",
    "Skeleton",
    "SolvedEdge",
    "Status",
    "Trace",
    "build_skeleton",
    "conform",
    "joint_primitives",
]
