"""Issue codes of Modes 1 and 2 and of the acceptance policy shared by all modes (registered
with ``core.issues``; split off for module size)."""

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

# acceptance policy (pipeline.acceptance): delivered with a warning, never a failure
_register(
    "VALIDATION.LOCAL_DEVIATION",
    "a valid result deviates from its target at a local share of the points",
    "The geometry is delivered; inspect the listed region before use or tighten the input.",
)
_register(
    "VALIDATION.ENTITY_TOLERANCE_ABOVE_SHARE",
    "an edge or vertex needs a tolerance above its share of the target (still within it)",
    "The solid is valid and within the target; the gap is reported.",
)
_register(
    "REFERENCE.EDGES_JOINED",
    "the reference stores a shared edge twice; the two were joined before the run",
    "Both edges are the same curve within their own tolerances; no tolerance was raised. The "
    "result has one edge less than the file.",
)
_register(
    "REFERENCE.OPEN_SHELL",
    "the reference is not closed: some edges bound one face only",
    "A surface model cannot give a solid (S2, S3). Close the listed edges in the CAD system, or "
    "use the Repair workspace.",
)
_register(
    "VALIDATION.SHARED_BOUNDARY_GAP",
    "an edge lies farther from one of its faces than the target",
    "Proven somewhere on the edge named in the report section 'shared_boundary', although the "
    "edge's own tolerance may state less: inspect the edge before use.",
)
_register(
    "MORPH.NETWORK_INCONSISTENT",
    "some faces cannot follow their shared edges and vertices within the network's budgets",
    "The report section 'network_consistency' names the first stage and the faces; the entity "
    "tolerances state what is left (S6 judges them).",
)
