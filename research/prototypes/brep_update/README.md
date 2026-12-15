# Topology-preserving B-Rep update (Phase 3 feasibility probe)

Isolated research code, not production. It resolves one architectural question with evidence:
can the morphed face geometry of Mode 3 (`research/prototypes/morphing`, E8) be put back into the
reference B-Rep as a **geometry update that keeps the reference topology**, where face rebuild +
sewing gave a valid solid in only 8 of 24 cases?

Aggregates: `benchmarks/manifests/p3_brep_update_results.json`; raw rows (Git-ignored):
`data/benchmarks/experiments/brep_update/results/p3_*.jsonl`. Everything is **provisional** unless
stated (synthetic parts, one field family per stage, one seed, tolerance `tau` = 0.01 mm).

## Method

1. Input: the reference shape, the morph result `res` of `morphing.morph` run with
   `analytic='convert'` (every face a B-spline, `edge='J'` or `'none'`, tuned config of E8), and the
   nodes. `res.conv` (the `BRepBuilderAPI_NurbsConvert` result) already has the reference topology.
2. The working shape is a `BRepBuilderAPI_Copy(conv, copyGeom=True)`. Face, edge and vertex maps are
   matched to the reference by index and verified (counts, face parameter boxes vs. morph patches,
   vertex positions). No entity is created, removed or replaced; only geometry is.
3. Geometry source `G`: the morph faces. **Vertices**: mean over all incident faces of `G` at the
   pcurve end points (material points). **Edges**: one B-spline 3D curve per edge through the mean
   over the adjacent faces (two pcurves for a seam) of `G` along the unchanged nominal pcurves,
   parameter range of the reference edge kept, end points forced to the vertices (smooth taper),
   `GeomAPI_Interpolate` on a subset of 129 samples chosen so that the curve is within
   `1e-3 tau` of all samples.
4. **B-spline faces** keep `(u, v)`, so their pcurves are the nominal ones, re-attached to the new
   surface: `UpdateFace`, `UpdateEdge(E, pc [, pc2], S)`, `Range`, `SameRange`, `SameParameter`.
   `breptools.RemoveUnusedPCurves` drops the pcurves left on the old surfaces.
5. **Analytic preservation.** A face of originally analytic type is replaced by the free primitive
   refit (`morphing.analytic.fit_primitive`) only if the refit is within `tau` of the nodes and of
   the morph mesh, and all incident edge samples and vertices are within `0.5 tau` of the primitive.
   Its pcurves are re-derived by closed-form projection of the final 3D edge curves (branch of the
   periodic coordinates anchored on the reference pcurve, seam partner = translated copy, degenerate
   edges = line between the matching new corner points, pole/apex vertex = exact pole). Edges and
   vertices whose faces are all analytic are snapped to the intersection of the refitted
   surfaces (damped Gauss-Newton on the signed distances; skipped if the move exceeds `0.5 tau`).
   A kept analytic face next to a B-spline face is the mixed case.
6. **Tolerances are measured**: edge = max of `ShapeAnalysis_Edge.CheckSameParameter` over every
   adjacent face at 23/47/101/257 control points (BRepCheck samples 23) times 1.02, vertex = max
   distance to the 3D curve ends and to the surface at the pcurve ends times 1.02. After the update
   the maximum tolerances are read back; any analytic face next to an edge or vertex above `tau` is
   reverted to B-spline and the update repeated (max 8 attempts).
7. **Reported steps, not hidden**: (a) `ShapeFix_Shape` only on failures, with topology counts and
   tolerances before/after (`checks.heal`); it never changed a count in the 56 reports. (b) Face
   tolerance step for the self-interference check, see "Self-interference" below.
8. **Exact path for similarity fields** (rigid, uniform expansion): Umeyama similarity from the
   nodes (residual 1e-13 mm) and `BRepBuilderAPI_Transform` of a copy of the reference
   (`gp_Trsf`). Types, topology and (scaled) tolerances are exact by construction.
9. Strict success (`checks.strict_report`): `BRepCheck_Analyzer` valid; exactly one shell, closed;
   no free edges (`ShapeAnalysis_FreeBounds`); one solid, volume > 0 (`BRepGProp`); topology counts
   (vertices, edges, wires, faces, shells, solids) equal to the reference; no self-interference
   (`BOPAlgo_ArgumentAnalyzer`, self-intersection mode, i.e. the test of `BRepAlgoAPI_Check`);
   max edge, vertex and face tolerance <= `tau`. The row also reports the geometric error against
   the exact field.

## Results

`tau` = 0.01 mm. Cases are the E8 assembly case (combined field, amplitude 0.1 mm, medium nodes)
in three configurations: morph edge coupling `J` or `none`, analytic policy `convert` (all
B-spline) or `refit` (here: keep analytic types by the criteria above). "Valid closed solid" =
BRepCheck valid + one closed shell + no free edge + one solid with positive volume + topology
counts equal to the reference. "Old" = the E8 face rebuild + sewing (status `valid`, re-run and
checked against the stored E8 rows: 24/24 identical statuses). SI = self-interference.

| split | config | cases | old valid | **new valid closed solid** | SI flagged at default face tol -> after face-tol step | strict success | edge tol max: median / max (mm) | vertex tol max (mm) | Hausdorff vs exact: median / max (mm) | analytic types kept |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | J/convert | 14 | 4 | 14 | 7 -> 4 | 10 | 7.6e-4 / 6.5e-3 | 4.9e-3 | 4.2e-3 / 0.091 | 0/234 |
| dev | none/convert | 14 | 2 | 14 | 11 -> 6 | 5 | 5.7e-3 / 0.037 | 0.023 | 4.4e-3 / 0.091 | 0/234 |
| dev | J/refit | 14 | 0 | 14 | 5 -> 4 | 10 | 3.0e-3 / 6.5e-3 | 4.0e-3 | 4.8e-3 / 0.091 | 197/234 |
| val | all (21) | 21 | 4 | 21 | 12 -> 9 | 11 | 3.1e-3 / 0.014 | 8.9e-3 | 4.6e-3 / 5.5e-3 | 94/336 |
| **test** | J/convert | 8 | 4 | 8 | 6 -> 3 | 5 | 7.4e-4 / 4.0e-3 | 5.1e-4 | 2.9e-3 / 4.6e-3 | 0/137 |
| **test** | none/convert | 8 | 4 | 8 | 8 -> 4 | 3 | 1.4e-3 / 0.017 | 0.017 | 3.0e-3 / 0.017 | 0/137 |
| **test** | J/refit | 8 | 0 | 8 | 1 -> 1 | 7 | 1.2e-3 / 4.0e-3 | 3.6e-3 | 4.1e-3 / 5.0e-3 | 124/137 |
| **test** | **all** | **24** | **8** | **24** | 15 -> 8 | **15** | 8.9e-4 / 0.017 | 0.017 | 3.1e-3 / 0.017 | 124/411 |

* Valid closed solid with unchanged topology: **24/24** (old 8/24) on the E8 test cases, 21/21
  (old 4) on val, 42/42 (old 6) on dev; no `ShapeFix` needed, no topology count ever changed.
  The old "valid" shapes are not valid by the strict definition: all 8 have two shells and edge
  tolerances of 31-43 mm; under the strict definition the old method scores 0/24.
* Strict 15/24: the 9 failures are 8 self-interference reports (shaft and disk parts, all with
  closed revolved spline faces) and 1 tolerance (`none` coupling, independent faces, edge tolerance
  0.017 mm > tau). With the J coupling the maximum edge tolerance is 4.0e-3 mm, vertex 3.6e-3 mm.
* Geometric error of the rebuilt B-Rep: Hausdorff to the exact deformed shape 3.1e-3 mm median
  (floor of the metric about 3.5e-3), max 5e-3 mm for J (1.7e-2 for `none`); the update adds
  nothing measurable to the morph error. Mesh-free evaluation, see "Evaluation".
* Dev stress fields (bending, torsion, local bump, 0.5 mm, four parts, J/refit): 12/12 valid
  closed solids, strict 8/12, edge tolerance max 0.017 mm (one case above `tau`), 136/222
  analytic types kept.
* Runtime: the update itself 0.26 s median, 2.1 s max (test); the case wall time (morph +
  checks) is dominated by the kernel self-interference check (median 15 s, max 81 s).

### Analytic preservation (dev parts only: 8 primitives, 2 shafts, 2 flanges, 2 disks; 0.5 mm; J/refit)

| field | cases | valid closed solid | types kept, general path | edge tol max: median / max | strict | exact similarity path: types equal / edge, vertex tol |
|---|---|---|---|---|---|---|
| rigid | 14 | 14 | 122/137 | 6.2e-5 / 5.3e-3 | 12 | 14/14, 1.0e-7, 1.0e-7 |
| uniform expansion | 14 | 14 | 128/137 | 5.8e-5 / 7.2e-3 | 11 | 14/14, 1.0e-7, 1.0e-7 |
| bending | 14 | 14 | 66/137 | 2.5e-3 / 0.017 | 9 | n/a |
| torsion | 14 | 14 | 73/137 | 1.1e-4 / 6.7e-3 | 8 | n/a |

* Exact path: `gp_Trsf` keeps every type and the topology, tolerances stay at 1e-7. This is the
  architecture answer for rigid and size fields: detect a global similarity from the nodes (cheap)
  and transform; do not run the morph.
* General path under rigid/expansion keeps 122-128 of 137 analytic faces; the others are rejected
  by the *edge deviation* criterion although the analytic refit is exact (fit error 1e-14 mm): the
  B-spline morph `G` is itself wrong by 5e-3 to 9e-3 mm on thin or sparsely sampled faces
  (planes, short cones/cylinders), more than `0.5 tau`. A better keep test for edges between two
  analytic faces would use the data fit instead of `G` (not built; changing it after the test run
  would have broken the protocol). Snapped analytic-analytic edges reach 1e-7 to 1e-6 mm.
* Under torsion the surfaces of revolution (cylinder, cone, torus, sphere) keep their type
  (tangential slide handled by the re-derived pcurves); planes containing the axis and bent
  faces become B-spline. Under bending planes perpendicular to the axis stay planes (plane
  sections stay plane) next to B-spline lateral faces: the mixed case, valid.

### Remaining failures

* **Self-interference reports (8/24 test, 14/42 dev, 9/21 val).** `BOPAlgo_ArgumentAnalyzer`
  (and `BRepAlgoAPI_Check`) report a face-with-itself self-interference on closed (revolved)
  B-spline faces: tori, cones, cylinders; never on planes or non-closed spline faces; the exact
  reference passes (the exact `NurbsConvert` of a sphere is the only reference flagged). Evidence
  that it is a kernel check artefact and not geometry: a smoothly bent 8 mm cylinder (bending 0.05
  to 0.5 mm, torsion 0.5 mm) is flagged at face tolerance 1e-7 and passes at 0.009; the number of
  flagged faces grows with the amplitude (0, 0, 0, 1, 6 faces for 0, 1e-3, 1e-2, 0.1, 1 times the
  morph displacement); raising edge or vertex tolerances has no effect, raising the **face**
  tolerance clears each face at its own threshold (3e-3 to 8e-3 mm in the shaft); fuzzy values do
  not matter; seams are exactly closed (gap 0) and kinks at the seam are below 0.07 degrees. The
  reported step `checks.settle_face_tolerances` multiplies the tolerance of flagged faces by 3
  (3e-3, 9e-3, capped at `tau`) and rechecks: 15 -> 8 of 24 test cases remain flagged (cone/chamfer
  faces of disks and shafts stay flagged even at 0.3 mm). The cause is not established. Also: the
  plain `BOPAlgo_CheckerSI.HasErrors()` did **not** report any of these, so the check itself is not
  a reliable acceptance gate for these faces.
* **Tolerance above `tau`**: only with `edge='none'` (independent faces: gap up to 0.017 mm, a
  property of the face geometry, measured and reported, not hidden) and one bending case.
* Not exercised: faces whose trimming crosses the parameter seam of a periodic surface (the morph
  patches are non-periodic; no such face appeared, BRepCheck would flag it), cone apex vertices
  on a kept analytic cone (a kept sphere with poles occurs once, expansion), non-planar faces with
  inner wires of B-spline type; STEP shapes with a location on the shape (rejected explicitly).

### Root causes of the 16 old failures (re-run of the E8 assembly with a classifier,
`diagnose_old.py`; status of all 24 reproduced)

| finding (16 failing: J/convert 4, none/convert 4, J/refit 8) | count |
|---|---|
| free edges after sewing + ShapeFix (degenerate edges excluded) | 14 |
| ... free edges lie on a periodic (closed) surface (seams, ring edges) | 10 |
| ... free edges next to a refitted analytic face | 8 (all `refit`) |
| no solid (shell collection) | 14 |
| shell count != 1 | 11 |
| max edge tolerance after sewing > 1 mm (6.9 to 190 mm) | 16 |
| vertex count differs from the reference | 14 |
| BRepCheck: UnorientableShape 3, wire NotClosed 2, BadOrientationOfSubshape 2, SelfIntersectingWire 2 | |

Mechanism: every face is rebuilt with its own 3D edge curves, so a shared edge has two different
curves (up to mm apart on periodic/seam faces); sewing at 0.01 mm cannot merge them and either
leaves free edges or merges across mm and produces tolerance of tens of mm; degenerate edges are
dropped and regenerated by `ShapeFix_Face`; refitted analytic faces move their boundary
tangentially (E8: gap 0.25 mm median) and no longer meet their neighbours. The topology-preserving
update removes **all** of these (one curve per edge, topology fixed, tolerances measured):
16/16 failing cases are valid closed solids. What remains is the self-interference report above
(not present in the old output because the old output was never a solid) and `none` coupling gaps.

## What is validated, what is provisional

Validated on the synthetic families (dev 42 + val 21 + test 24 cases + 56 analytic cases + unit
tests): the update gives valid closed solids with identical topology counts, no `ShapeFix`, seams
(two pcurves), closed edges, degenerate edges (sphere poles, B-spline), inner wires (cover plates,
brackets, disks), edge orientation and REVERSED faces; the exact similarity path; the closed-form
pcurve re-derivation for plane, cylinder, cone, torus and sphere. Provisional: `tau`, the
keep thresholds, the face-tolerance step, a single field family at 0.1 mm, synthetic geometry only
(no SimJEB or ABC shapes), the self-interference cause, performance of the SI check on large parts.

## pythonocc API notes

Worked: `BRepBuilderAPI_Copy(shape, True, False)` and `NurbsConvert` (identical face/edge order);
`BRep_Builder.UpdateFace/UpdateEdge/UpdateVertex/Range/SameRange/SameParameter` in place (the
TShapes stay); `breptools.RemoveUnusedPCurves`; `ShapeAnalysis_Edge.CheckSameParameter(edge, face,
n)` returns `[ok, maxdev]`; `GeomAPI_Interpolate` and `Geom2dAPI_Interpolate` with parameters;
`BRepCheck_Analyzer` with `Result(sub).Status()` and the context iterator for the statuses;
`ShapeAnalysis_FreeBounds`; `BRepGProp`; `BOPAlgo_ArgumentAnalyzer`.
Pitfalls found: (1) `BRep_Tool.CurveOnSurface(E, F)` flips the edge for a REVERSED face, so a seam
pair read for a reversed face is swapped and written back as `NotClosed` wires; read with the
compensating orientation (`_stored_pcurves`). (2) `BOPAlgo_CheckerSI.HasErrors()` stayed False on
shapes that `BOPAlgo_ArgumentAnalyzer`/`BRepAlgoAPI_Check` flag; assigning to the analyzer mode
properties (`an.SelfInterMode = True`) silently does nothing, use `SetSelfInterMode`. (3) Natural
end conditions make 65-point pcurves of full circles 1e-2 mm off, check the deviation and densify.
(4) BRepCheck samples 23 points; a 1e-9 margin on the measured deviation is not enough, 2 % is.
(5) `BRepMesh_IncrementalMesh` at 0.005 mm deflection left 0.8 mm gaps in one updated spline
face (exact distances were 1e-5), so the geometric error is measured without a mesh of the new
shape. (6) After `refine_geom` the morph patch is non-periodic: pcurves must stay in the box.
Not needed or not evaluated: `GeomProjLib`, `ShapeFix_Edge.FixAddPCurve`,
`BRepLib.BuildPCurveForEdgeOnPlane`, `BRepLib.SameParameter`, `GeomAPI_IntSS` (closed-form
projection and damped Gauss-Newton snapping were enough for the five primitives).

## Evaluation

`evaluate_brep.geometric_error`: dense ground-truth samples of the reference mapped by the exact
field (`rsbench.deform.ground_truth_samples`) are measured with the exact `BRepExtrema` distance
to the new B-Rep; samples of the new B-Rep (trimmed (u, v) grid) are measured against the exact
deformed mesh built as in `morphing.evaluate`. Floor about 3.5e-3 mm.

## Files

`update.py` (the update), `primitives.py` (closed-form distance/projection/(u, v)/snapping),
`checks.py` (strict report, tolerances, counts, healing, self-interference, diagnosis), `driver.py`
(morph -> update -> checks -> error, similarity path, old assembly), `evaluate_brep.py`,
`run_probe.py` (stages `dev`, `val`, `analytic`, `test`), `diagnose_old.py`, `summarize.py`.
Tests: `tests/benchmarks/test_brep_update_probe.py` (8 tests, about 4 s).

    python research/prototypes/brep_update/run_probe.py --stage dev --workers 4
    python research/prototypes/brep_update/diagnose_old.py
    python research/prototypes/brep_update/summarize.py --write-manifest

Protocol: the method was developed and debugged on dev parts, frozen, run on val and the
analytic stage, and then run once on the 24 E8 test cases. The face-tolerance step and the
self-interference definition were fixed on dev before the test run.
