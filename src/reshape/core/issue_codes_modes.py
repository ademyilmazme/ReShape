"""Issue codes of Modes 1 and 2 (registered with ``core.issues``; split off for module size)."""

from __future__ import annotations

from .issues import _register

_register(
    "RECOGNITION.INTENT_NOT_VERIFIED",
    "the design-intent model was not used",
    "No relation was accepted, the constrained solid could not be built, or it deviates from "
    "the As-Is solid by more than the target; the As-Is solid is delivered.",
)

_register(
    "MESH.NOT_CLOSED",
    "the mesh is not a closed, consistently oriented 2-manifold",
    "Mode 1 builds solids only from closed meshes: repair holes, duplicate or flipped triangles "
    "in the mesh first.",
)
_register(
    "BREP.FACETED_FALLBACK",
    "no analytic solid; the result is the faceted solid (coplanar facets merged)",
    "Freeform regions or a failed assembly: the solid is valid and follows the mesh, but its "
    "curved regions stay faceted.",
)
_register(
    "BREP.PARTIAL_RECONSTRUCTION",
    "some regions have no fitted surface and stay faceted: a partial reconstruction",
    "The solid is valid and follows the mesh; the fitted faces are exact surfaces, the faceted "
    "regions are not. It is not a complete CAD model: check the faceted share in the report.",
)
_register(
    "REFERENCE.REGISTRATION_ILL_CONDITIONED",
    "the rigid registration leaves a motion poorly constrained",
    "Typical for turned parts (rotation about the axis). The shape claim is unaffected; any "
    "position along that motion fits the mesh equally well.",
)
_register(
    "REFERENCE.WEAK_SUPPORT",
    "reference faces only partly covered by the mesh",
    "Their morph rests on fewer samples; check the mesh near the listed faces.",
)
_register(
    "REFERENCE.TOPOLOGY_MISMATCH",
    "reference faces without a counterpart in the mesh",
    "Removed material, contact or a different part: Mode 2 keeps the reference topology and "
    "cannot follow a topology change.",
)
