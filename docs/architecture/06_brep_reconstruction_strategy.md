# 06 — Valid B-Rep reconstruction strategy and analytic preservation

Requirements 5.1 (valid B-Rep reconstruction) and 5.2 (preserve analytic geometry). This is
the architecture's answer to the main Phase 2 risk: E8 produced valid solids after morphing in
only 8 of 24 cases. The Phase 3 probe
([brep_update](../../research/prototypes/brep_update/README.md), manifest
`benchmarks/manifests/p3_brep_update_results.json`) tested the strategy of §3 on the same
cases. Its results are in §8.

## 1. What counts as a successful solid

A solid workflow succeeds only if **all** of the following hold. `reshape.validation.strict`
evaluates and reports each item separately.

| # | Criterion | Check (OpenCascade) |
|---|---|---|
| S1 | topologically and geometrically valid | `BRepCheck_Analyzer.IsValid()`; per-entity statuses reported on failure |
| S2 | closed: no free edges, no unexpected non-manifold edges | `ShapeAnalysis_FreeBounds`; edge–face incidence counts from `TopExp.MapShapesAndAncestors` |
| S3 | one solid per input body, its shells closed and correctly oriented | solid/shell counts; volume > 0 (`BRepGProp`); a point far outside classified as outside (`BRepClass3d_SolidClassifier`) |
| S4 | no self-interference | `BOPAlgo_ArgumentAnalyzer` with self-interference mode. `BOPAlgo_CheckerSI.HasErrors()` did not report the cases the analyser found (probe). See §8 for false positives on closed spline faces. **Replaced since 1.1:** Modes 2 and 3 judge S4 relative to the reference on the faces' Bezier cells ([37](37_certified_s4.md)); Mode 1 has an absolute check. |
| S5 | expected topology | Modes 2/3: face/edge/vertex/shell counts and ids equal to the reference. Mode 1: equal to the topology graph that was built. |
| S6 | entity tolerances within budget | max edge/vertex/face tolerance ≤ the shares of [07 §3](07_tolerance_strategy.md) |
| S7 | accurate | deviation against the mode's reference within the target, with a resolvable verdict ([09](09_validation_and_measurement.md)) |

An invalid solid, an open shell, a face collection, a compound of solids where one was expected,
or a triangulated approximation fails, whatever else the run produced. Healing (§6) cannot turn
a failure into a success silently.

## 2. Two construction routes

| Route | Used by | Principle |
|---|---|---|
| **Topology-preserving update** | Modes 2 and 3 | the reference topology is known and kept; only geometry is replaced (§3) |
| **Shared-topology construction** | Mode 1 | topology comes from the region adjacency graph; every edge is built once and shared (§5) |
| fallbacks: sewing, `BOPAlgo_MakerVolume` | Mode 1 only, audited | for shells that do not close; never the normal path ([08 §3](08_errors_and_diagnostics.md)) |

Face rebuild followed by sewing is **not** a route. E8 showed why: each face computed its own
3D edge curves from its own pcurves, so a shared edge had two different curves. Sewing then had
to bridge gaps of several mm on seam faces and could not join analytic faces that no longer met
their neighbours.

## 3. Topology-preserving update (Modes 2 and 3)

Procedure, as validated by the probe:

1. **Copy, never edit the reference.** Work on a copy of the reference:
   - `BRepBuilderAPI_Copy` for affine and analytic paths;
   - the `BRepBuilderAPI_NurbsConvert` result where B-spline morphing is needed.

   Both keep the entity order, so entities map one-to-one by `MapShapes` index; this is verified
   after copying. No `TShape` is created or replaced, so face, edge and vertex identities
   survive ([05 §2](05_geometry_ownership.md)).
2. **Affine fields: exact path.** A global similarity is estimated from the nodes (Umeyama),
   and its residual is checked against the budget. If it passes, the whole shape is
   transformed with `BRepBuilderAPI_Transform`; general affine fields use `GTransform`.
   Analytic types and tolerances are kept exactly (probe: types kept 14/14 per field, tolerances
   1e-7 mm).
3. **Face geometry.**
   - *B-spline-morphed faces* get a new `Geom_BSplineSurface` with the same degrees, knots and
     weights as the converted reference face. Their $(u,v)$ parametrisation is unchanged, so
     their pcurves stay valid as they are.
   - *Kept analytic faces* get the freely refitted analytic surface (§4). Their pcurves are
     re-derived.
   - Both are attached with `BRep_Builder.UpdateFace`.
4. **One 3D curve per edge.** The edge's material points are evaluated on every adjacent new
   surface along that face's fixed pcurve. The edge curve is the mean of these evaluations,
   interpolated as a B-spline over the original parameter range, so the edge stays
   SameParameter with its pcurves. It is attached with `UpdateEdge`; seam edges get their pcurve
   pair. Edges whose adjacent faces are all kept analytic are snapped to the surfaces'
   intersection by a damped Gauss–Newton projection, checked against the budget.
5. **Pcurves on kept analytic faces.** These are re-derived by closed-form inverse evaluation of
   the analytic surface at the edge's points:
   - on periodic surfaces the branch is anchored on the reference pcurve, and the seam partner
     is translated by one period;
   - degenerate edges (sphere poles, cone apices) keep a degenerate pcurve at the pole parameter;
   - the fit is checked and densified where needed (probe: a 65-point pcurve of a full circle
     was off by 1e-2 mm).
6. **Vertices.** The new position is the mean of the adjacent edges' end points (`UpdateVertex`).
7. **Measured tolerances.** Edge tolerances come from `ShapeAnalysis_Edge.CheckSameParameter`
   (maximum deviation between the 3D curve and its pcurves on each face); vertex tolerances from
   distances to the edge ends. Each is multiplied by a 2 % margin, because a 1e-9 margin was too
   tight for BRepCheck's own sampling. Stale pcurves are removed with `RemoveUnusedPCurves`.
8. **Feedback.** If an edge or vertex adjacent to a kept analytic face exceeds its budget share,
   that face reverts to B-spline morphing and the update repeats. This loop always terminates,
   because each pass converts at least one face, and an all-B-spline update has no analytic
   constraint left.
9. **Strict validation** (§1), then the healing audit (§6) only if a check failed.

**pythonocc pitfalls found by the probe** (now rules in `kernel.update`):
- `BRep_Tool.CurveOnSurface(E, F)` returns the pcurve for the edge as oriented in the face.
  For a `REVERSED` face, seam pcurves therefore came out swapped, and wires were `NotClosed`
  until this was compensated.
- Assigning to some analyser mode *properties* silently does nothing; use the setter methods.
- `BRepMesh` on updated spline faces at fine deflection left 0.8 mm gaps in one face. Accuracy
  is therefore never evaluated on a mesh of the result ([09 §3](09_validation_and_measurement.md)).

## 4. Analytic preservation (requirement 5.2)

| Situation | Outcome | Rule |
|---|---|---|
| rigid motion, uniform scaling | every analytic face keeps its type and exact parameters | affine exact path (§3, step 2) |
| non-affine field, face that a free analytic refit reproduces | keeps its type with **free** parameters (As-Is: not constrained to nominal values) | refit error ≤ $0.5\tau$ on dense samples of the transferred field and the nodes; adjacent edges and vertices within their share after the update |
| non-affine field, face the refit cannot reproduce (bending, torsion of a planar or cylindrical face) | B-spline morph | Gaun control-point solve with joint coupling |
| Design Intent idealisation after a morph (optional step) | analytic types may be constrained to nominal relations | separate, reported step; never part of As-Is |

Examples required by the user and their probe outcome:
- **Rigid planes stay planes; uniformly expanded cylinders and spheres keep their type.**
  Exact path, 14/14 per field.
- **Bending and torsion.** End planes stay planes next to bent B-spline faces (bending: 66/137
  faces kept). Surfaces of revolution stay analytic under torsion about their axis (73/137).
- **Mixed configuration on the test cases:** 124/137 analytic faces kept, alongside B-spline
  neighbours, in valid solids.

**Correspondence caveat** (ADR-008). An analytic surface carries its own parametrisation, so
the material correspondence inside a kept analytic face is not represented. Shape accuracy is
always reported. Correspondence is reported for B-spline-morphed faces only. The option
`preserve_parametrisation` forces B-spline morphing where a user needs it.

## 5. Shared-topology construction (Mode 1)

The same invariants as §3, built from the topology graph instead of a reference:

| Element | Rule |
|---|---|
| edges | built once; sharp edges from exact intersection with the branch nearest the boundary chain; tangent edges constructed ([04 §2.2](04_pipelines.md)); used in both faces with opposite orientation |
| pcurves | explicit on every face. Closed forms for lines and circles on planes, cylinders and cones; otherwise projection, then checked and densified. `BRepBuilderAPI_MakeFace` on non-planar surfaces needs them ([07 §3](../research/07_brep_reconstruction.md)). |
| wires and orientation | coedge loops from the topology graph, ordered; outer and inner loops classified in each face's parameter domain; checked closed in 2D and 3D |
| periodic surfaces and seams | seam edges inserted explicitly with two pcurves offset by the period; full spheres and tori from natural bounds |
| degenerate edges | at sphere poles and cone apices, with degenerate pcurves and no 3D curve |
| faces | `BRepBuilderAPI_MakeFace(surface, outer wire)`, then inner wires; each checked |
| shell and solid | `BRep_Builder` shell from the faces, orientation from the topology graph and checked by the volume sign, then `MakeSolid`; inner void shells where the graph has them |
| tolerances | measured as in §3 step 7 |
| fallback | sewing at $\tau_{\text{sew}}$ or `MakerVolume`, audited; a region that cannot be closed becomes a flagged faceted patch sharing its boundary edges, and the run cannot be `SUCCESS` with it ([08 §3](08_errors_and_diagnostics.md)) |

## 6. Healing policy

- `ShapeFix` runs only when a strict check fails. It uses precision $\varepsilon_k$ and limit
  $\tau_{\text{heal}}=0.25\tau$.
- The audit records:
  - topology counts and identities before and after;
  - max entity tolerances before and after;
  - the list of fixes applied.
- A fix that changes topology counts or identities, or raises a tolerance above
  $\tau_{\text{heal}}$, fails the run with `HEAL.*`.
- Allowed by default: SameParameter repair, missing pcurves, wire edge order, small vertex
  tolerance adjustments.
- Not allowed without an explicit job option, and always reported: small-face or small-edge
  removal, `UnifySameDomain`, face splitting.
- Probe: `ShapeFix` ran as a reported step 56 times and never changed a topology count.

## 7. Topology preservation

Modes 2 and 3 assume the deformed part has the reference topology
([11 §9](../research/11_proposed_reconstruction_methodology.md)). The update keeps it by
construction, and S5 verifies it. When a deformation would require a topology change, the run
fails with an explicit issue; the topology is never changed silently. Examples: a face
collapsing, contact closing a gap, an analytic face that the target requires to split.

## 8. Evidence (Phase 3 probe) and remaining risk

Same 24 E8 test cases (method frozen on dev/val first), field "combined" at 0.1 mm, $\tau$ =
0.01 mm:

| Split | Cases | E8 face rebuild + sewing: valid | Update: valid closed solid, topology counts equal (S1–S3, S5) | Strict success (S1–S6; S7 measured separately) | Edge tol. max (median / max, mm) | Hausdorff to exact field (median / max, mm) |
|---|---|---|---|---|---|---|
| test | 24 | 8 (0 by the strict definition: two shells, edge tolerances 31–43 mm) | **24** | 15 | 8.9e-4 / 0.017 | 3.1e-3 / 0.017 |
| val | 21 | 4 | **21** | 11 | 3.1e-3 / 0.014 | 4.6e-3 / 5.5e-3 |
| dev | 42 | 6 | **42** | 25 | 3.1e-3 / 0.037 | 4.5e-3 / 0.091 |

- **What the update removes.** All 16 old failures were removed: free edges on periodic
  surfaces and next to refitted analytic faces, non-solids, and sewn edge tolerances of
  6.9–190 mm. With joint coupling (J), max edge tolerance on test was 4.0e-3 mm and max vertex
  tolerance 3.6e-3 mm. The larger values come from uncoupled faces (`edge='none'`), which the
  architecture does not use.
- **Accuracy and cost.** The update adds no measurable error: Hausdorff stays at the evaluation
  floor of the tessellation-based metric. Update time is 0.26 s median.
- **Independent re-check.** One val case (shaft, J coupling, analytic faces kept) was re-run with
  separately written checks: valid, counts identical, 0 free edges, positive volume, edge and
  vertex tolerance about 1e-3 mm, 18/18 face types kept.
- **Remaining failures: self-interference (S4) on closed spline faces.** 9 of 24 test cases fail
  the strict definition:
  - 8 are flagged by `BOPAlgo_ArgumentAnalyzer` self-interference on closed (revolved) spline
    faces of shafts and disks;
  - 1 has an uncoupled edge tolerance of 0.017 mm, above $\tau$.

  Evidence that the flags may be checker artefacts rather than geometry:
  - a smoothly bent cylinder is flagged at face tolerance 1e-7 and passes at 0.009 mm;
  - flagging grows with amplitude and ignores edge and vertex tolerances;
  - an exactly converted (`NurbsConvert`) sphere is flagged too, by `BRepAlgoAPI_Check`.

  This is **not established**. Some cone and chamfer faces stay flagged even at 0.3 mm. The
  probe's step of raising face tolerances (capped at $\tau$) is a diagnostic, not part of the
  architecture. Raising tolerances to silence a checker is exactly what §6 forbids.

**Consequence (risk R-22, [13](13_risk_register.md)).** S4 stays a strict criterion. The
vertical slice resolves it before VS3 ([15 §4](15_mode3_vertical_slice.md)) with three
candidate remedies, compared on dev/val:
1. keep closed B-spline faces periodic: re-impose periodicity after the morph instead of
   NurbsConvert's clamped closed form;
2. an independent embedding check for flagged faces: the sign of the displacement-gradient
   determinant on the face, plus exact minimum distances between non-adjacent faces. This
   reclassifies a flag only when the independent check proves the face embedded, and the
   report shows both results;
3. an explicit, id-preserving split of closed faces at their seams, as a reported topology
   change with provenance `split of ref:Fn`.

Until one of them is validated, a flagged case is `FAILED`, not `SUCCESS`.

**Provisional:**
- $\tau$ = 0.01 mm and the keep thresholds were chosen in the probe;
- one field family (combined, 0.1 mm amplitude), synthetic parts only;
- not exercised: trimming curves that cross a periodic seam, apex vertices on kept analytic
  cones.
