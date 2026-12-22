"""The Retopology workspace (report 34): Mode 1's automatic segmentation edited by hand (regions
merged, split along curves drawn on the mesh, triangles reassigned, topology vertices added,
moved or removed), each region's surface chosen and fitted independently, the patches sewn into a
solid by Mode 1's own builder, and its deviation from the mesh measured. Front ends use it
through ``reshape.api``. (The boundary curves of a network: ``network.curves``; the module
``curves`` holds picking and paths on the mesh.)"""

from ..recon.network import (
    CONTINUITY,
    DEFAULT_TOL_MM,
    KINDS,
    Curve,
    History,
    Network,
    PatchSpec,
    check,
    load,
    save,
)

__all__ = ["CONTINUITY", "DEFAULT_TOL_MM", "KINDS", "Curve", "History", "Network", "PatchSpec",
           "check", "load", "save"]  # fmt: skip
