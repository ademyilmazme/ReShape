"""Issue codes of Modes 1 and 2, of the acceptance policy shared by all modes and of the editing of
native feature histories (registered with ``core.issues``; split off for module size)."""

from __future__ import annotations

from .issues import _register

_register(
    "RECOGNITION.INTENT_NOT_VERIFIED",
    "the design-intent model was not used",
    "No relation was accepted, the constrained solid could not be built, or it deviates from "
    "the As-Is solid by more than the target; the As-Is solid is delivered.",
)
_register(
    "RECOGNITION.NO_FEATURE_HISTORY",
    "the features of the solid were not recognised",
    "The geometry kernel ended or did not come back, or the time was up. The solid and its checks "
    "are not affected; there is no feature_history.json.",
)

_register(
    "MESH.NOT_CLOSED",
    "the mesh is not a closed, consistently oriented 2-manifold",
    "Mode 1 builds solids only from closed meshes: repair holes, duplicate or flipped triangles "
    "in the mesh first.",
)
_register(
    "MESH.SEVERAL_BODIES",
    "the mesh holds several separate bodies",
    "Mode 1 builds one solid. Save each body as a file of its own (one may lie loose in a cavity "
    "of another) and run them one by one.",
)
_register(
    "BREP.TOO_MANY_FLAT_FACES",
    "no solid: too much of the mesh would stay flat triangles",
    "The report says which regions have a surface. A looser target, a coarser mesh or a part of "
    "the mesh may get one for the others.",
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
    "BREP.SKIN_LEFT_OUT",
    "a skin of next to no thickness is left out: the solid is open there",
    "It is thinner than the fit tolerance, usually what a cut left over that stops just before the "
    "other side of a wall. Look at the place: an opening is probably what was meant.",
)
_register(
    "VALIDATION.STRIPS_MAY_BE_ROUND",
    "neighbouring flat strips may be the mesh of one round face",
    "Two or more narrow faces beside each other turn the same way. A round face meshed with as "
    "many strips gives the same mesh, so the mesh does not tell which of the two the part has: "
    "they are built as chamfers. Compare them with the part, or use a finer mesh.",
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
    "IO.STEP_ROUNDTRIP_UNPROVEN",
    "some faces of the STEP file are only compared with the solid at points",
    "The points agree, but no exact bound covers the places between them (the report names the "
    "faces in roundtrip.surfaces.unproven). An offset surface is the usual cause: replace it by a "
    "B-spline surface in the CAD system.",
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
    "REFERENCE.NON_MANIFOLD_EDGE",
    "edges of the reference bound more than two faces",
    "The faces do not enclose one body there (S2). Split the listed edges in the CAD system, or "
    "remove the faces inside the part.",
)
_register(
    "REFERENCE.SHEET_BODIES",
    "closed shells of the reference belong to no solid",
    "The file states them as surfaces, and the result keeps them so: they bound no material. If "
    "they are bodies, make them solids in the CAD system.",
)
_register(
    "REFERENCE.LOOSE_EDGES",
    "edges of the reference lie beside the faces they bound; where possible the run starts from a "
    "copy on which they lie where the faces meet",
    "No vertex was moved by more than the tolerance the file states for it, and no edge by more "
    "than twice its own, or 0.002 mm where it states less than 0.001 mm; the ends of an edge go "
    "with its vertices. An edge that is still apart lies between two faces that do not meet "
    "there: that gap is in the CAD file.",
)
_register(
    "REFERENCE.INEXACT_COPY",
    "faces or edges of the reference have no exact B-spline form",
    "The morph starts from a copy that is off by the distance in the message there. An offset "
    "surface that turns sharply is the usual cause: replace it by a B-spline surface in the CAD "
    "system if the distance matters.",
)
_register(
    "REFERENCE.PINCHED_VERTEX",
    "separate corners of the reference touch at a single point",
    "The solid is not a manifold there; many CAD operations (fillets above all) fail at such a "
    "point. Move one of the two features apart if that was not intended.",
)
_register(
    "VALIDATION.SHARED_BOUNDARY_UNPROVEN",
    "it is not proven for every edge that it lies on its faces within the target",
    "The report section 'roundtrip' (shared_boundary) counts the edges that were only sampled, or "
    "bounded above the target. No gap was found; the statement is just weaker than for a proven "
    "result.",
)
_register(
    "VALIDATION.SHARED_BOUNDARY_GAP",
    "an edge lies farther from one of its faces than the target",
    "Proven on the edge named in the report section 'roundtrip' (shared_boundary), although the "
    "edge's own tolerance may state less: inspect the edge before use.",
)
_register(
    "MORPH.SMOOTH_EDGE_KINKED",
    "edges that are smooth in the reference have a visible kink in the result",
    "Both faces are within the target there. Displacements that are noisy, or that bend sharply "
    "within a few nodes, cannot be followed without it; the report section 'deviation' lists the "
    "angle of every smooth edge (consistency, g1_normal_jump).",
)
_register(
    "MORPH.NETWORK_INCONSISTENT",
    "some faces cannot follow their shared edges and vertices within the network's budgets",
    "The report section 'network_consistency' names the first stage and the faces; the entity "
    "tolerances state what is left (S6 judges them).",
)
_register(
    "INPUT.NOT_A_MODE3_RESULT",
    "the folder does not hold a finished Mode 3 result",
    "Give the job folder of a Mode 3 run that ended with success; it holds report.json.",
)
_register(
    "INPUT.OTHER_FILE",
    "a file is not the one that the Mode 3 result was made from",
    "Give the same reference and node files as for the Mode 3 run; their checksums are compared.",
)
_register(
    "INPUT.NATIVE_HISTORY_FORMAT",
    "the record of a feature history has another format or version",
    "The CAD adapter and ReShape have to be of the same version.",
)
