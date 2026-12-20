"""The Retopology workspace (report 34): Mode 1's automatic segmentation edited by hand (regions
merged, split along curves drawn on the mesh, triangles reassigned, topology vertices added,
moved or removed), each region's surface chosen and fitted independently, the patches sewn into a
solid by Mode 1's own builder, and its deviation from the mesh measured. Front ends use it
through ``reshape.api``."""

from .network import (
    CONTINUITY,
    DEFAULT_TOL_MM,
    KINDS,
    Curve,
    History,
    Network,
    PatchSpec,
    check,
    curves,
    load,
    save,
)

__all__ = ["CONTINUITY", "DEFAULT_TOL_MM", "KINDS", "Curve", "History", "Network", "PatchSpec",
           "check", "curves", "load", "save"]  # fmt: skip
