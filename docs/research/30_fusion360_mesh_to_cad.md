# 30. Fusion 360 mesh-to-CAD (face groups, Convert Mesh) and what Mode 1 can take from it

Status: desk research, 2026-12-18. Fusion 360 was not installed or run. This report compares Fusion with
reports 27 and 28, with Mode 1 on Development (`recon/`, `kernel/arrangement*.py`), and with the R3
branch `r3-labelling`. That includes the uncommitted `curvature.py` and `identify.py` in that
worktree: a model-based curvature-continuity cue and a cluster cross-validation identifiability test.

**Labels.** (a) documented by Autodesk: a help page, the API reference, a release note, a staff
statement or an Autodesk patent. "(a, patent)" means that Autodesk documents the *method*. It does
not mean that Fusion ships it. (b) a published algorithm that is not confirmed as Autodesk's.
(c) our inference about the proprietary implementation; never a fact.

**Sources.** The help.autodesk.com pages were read directly. Autodesk's blog and forum pages, and
the Fusion API reference pages, refused automated retrieval. What this report takes from them comes
from search-engine summaries of those pages and is marked "(index)".

## 1. What Fusion 360 does (documented facts only)

### 1.1 Generate Face Groups (Mesh > Prepare)
* Two methods (a, help "Generate Face Groups"):
  * **Fast** puts speed before accuracy. It has an *Angle Threshold* (the normal angle between
    faces, which sets the group boundaries) and a *Minimum Face Group Size* (a percentage of the
    mesh area).
  * **Accurate** puts accuracy before speed. It has a *Boundary Tolerance*: a proportion of the
    largest distance on the mesh body.
* API (a, index; `MeshGenerateFaceGroupsFeatureInput`; a preview API whose `add` appeared in
  January 2025):
  * the method defaults to Fast;
  * `angleThreshold` is 0 to pi/2 (Fast only);
  * `minimumFaceGroupSize` is a fraction of the mesh area, 0 to 1, default 0.02 (Fast only);
  * `boundaryTolerance` is described as a fitting tolerance, 0 to 0.01, default 0.001 (Accurate
    only).
* Recommended workflow (a, help):
  1. Run Fast to get an initial set on a mesh that has no groups.
  2. Run Accurate on selected groups to capture detailed areas.
  3. Make the groups match prismatic features; this gives the best conversion.
* Limitations listed by Autodesk staff (a, index; the Fusion feedback-hub thread on mesh workflows,
  2021):
  * Generate Face Groups is not designed for meshes from scan data;
  * Accurate is not designed to find boundaries between complex curved surfaces.
* Autodesk's blog (a, index; June 2026) describes face groups as triangle sets that Fusion
  associates with features such as planes, cylinders, fillets or radial surfaces.

### 1.2 Combine Face Groups, Create Face Group
* **Combine Face Groups** merges two or more adjacent groups, which must share an edge. It has no
  other settings (a, help "Combine face groups").
* **Create Face Group** makes a group from selected triangles, which need not be connected. It is
  available in Direct Edit only (a, help "Mesh preparation").
* Both tools are manual. A wrong segmentation in Fusion is corrected by the user, not by an
  optimiser.

### 1.3 Convert Mesh (Mesh > Modify)
All from (a, help "Convert Mesh") unless noted otherwise.
* **Faceted** makes one B-Rep face per mesh face.
* **Prismatic** merges the face groups of prismatic features into single faces; the groups are used
  to infer those features. It is meant for meshes that came from solid or surface modelling. It
  refuses to run without face groups (a, index: the error message quoted on the forum).
* **Organic** needs the Design Extension and gives an organically shaped body. It is meant for scan
  data and organic modelling. Its options:
  * *Resolution* either **By Accuracy** (Low, Medium, High, Precise) or **By Face Number**;
  * *Preprocess Holes* smooths the boundaries of open holes so that the conversion is more likely
    to succeed.
* With Operation = **Base Feature**, Organic produces a **T-Spline form** in the timeline. The help
  suggests Base Feature when Parametric fails.
* A watertight mesh gives a solid; any other mesh gives a surface body.
* The Faceted / Prismatic / Organic T-spline options arrived in the July 2021 product update
  (a, index).
* **Not documented:**
  * which surface types Prismatic produces (which analytic types; fillets as fillets or as
    B-splines);
  * how adjacent faces are trimmed or intersected;
  * any size limits.

### 1.4 Mesh Section Sketch and Fit Curves to Mesh Section
* **Create Mesh Section Sketch** cuts the mesh with a plane into a sketch polyline. The help suggests
  a series of sections for complex meshes (a).
* **Fit Curves to Mesh Section** fits sketch curves between a picked start and end point on that
  polyline. One run can place several curves, each with a join condition (a).
* The profiles then feed ordinary sketch-based features. This is a manual reverse-engineering
  route; nothing in it is automatic.

### 1.5 "Fit Primitive"
* The Fusion help has no tool of that name.
* Fit Primitive is a Meshmixer tool (a, Meshmixer help 2019). It makes a *mesh* primitive (a
  best-fit sphere, cylinder or plane-based primitive) from a selection. It does not fit B-Rep
  surfaces.

### 1.6 Autodesk patents and research on mesh to B-Rep (a, patent)

**US 11,016,470 B2 and its continuation US 11,921,491 B2** (Marinov, Amagliani, Charrot; priority
2018-11-09; granted 2021-05-25). The input is a mesh attached to B-Rep solids along smooth
boundary curves. The method:
1. computes a globally continuous quad parametrisation with integer-grid maps (citing Bommes 2013
   and Campen 2015);
2. extracts a quad layout, moving negative-index boundary singularities inwards;
3. builds procedural transfinite patches;
4. fits a T-NURCC by least squares, inserting knots locally where the error is too large. T-splines,
   LR B-splines and hierarchical B-splines are listed as alternatives.

The boundary is fitted first, to a tight tolerance near the kernel resolution (within about 100x
of it), and its control points are then frozen. The interior follows with a looser tolerance, at
least 10x the boundary's (100x and 1000x are also given). Corners are reproduced with G1 breaks.
The result is stitched to the solids; Booleans and cellular modelling are named as alternatives.

**US 11,886,165 B2 and its continuation US 12,353,191 B2** (granted 2025-07-08; 14 inventors,
including Marinov, Charrot, Amagliani and G. T. Finnigan). This is the generative-design variant:
1. The mesh is split into the part incident on known input B-Rep solids and an organic part.
   Incidence comes from the level set or volume mesh, or from distance within the solver accuracy.
2. The seam is made manifold and relaxed.
3. The organic part gets a global parametrisation aligned with and scaled by the principal
   curvature. It is quantised into a quad layout and fitted with a T-spline to a bounded error;
   patches are merged where possible.
4. Organic boundaries are pulled onto the solids by gradient descent on the solids' signed distance,
   within about twice the solver accuracy. The tolerance is adjusted until each contact curve is
   homeomorphic to the original boundary.
5. The pieces are composed by **cellular decomposition** of a void-free universe solid. A cell that
   contains an input solid is inside; the other cells are classified by their faces. Booleans are
   the alternative.

Neither patent describes primitive detection or fillet recognition.

**Other Autodesk work:**
* **US 11,455,435 B2** (Willis, Lambourne, Marinov et al.; granted 2022-09-27) is a 2.5-axis
  conversion. It slices along the milling direction, fits smooth contours limited by the tool
  radius, aligns them across layers and extrudes them into an editable feature history.
* **US 7,274,364 B2** (Sederberg) covers T-spline and T-NURCC local refinement. The original
  assignee is BYU; Google Patents lists Autodesk as the current assignee. It has expired.
* Autodesk Research: Lambourne et al. 2022 rebuild editable, constrained extrude-based CAD from
  voxel models with a network and a sketch database.

(c) Two details suggest that the Organic converter shares technology with the generative-design
converter:
* the same inventors recur across these patents;
* inventor "Gordon Thomas Finnigan" is presumably the G. Thomas Finnigan of the 2004 T-spline
  paper.

Autodesk does not say so.

## 2. Likely underlying algorithms

| Fusion element | candidate technique | label |
|---|---|---|
| Fast face groups | dihedral-angle flood fill, then groups below an area fraction merged into a neighbour | (c): the two documented parameters are exactly that algorithm's |
| Accurate face groups | fit-driven segmentation with a tolerance relative to model size (region growing, VSA-type Lloyd clustering or bottom-up merging, mostly with analytic proxies) | the algorithms (b); the link (c), supported by the "fitting tolerance" wording and the staff note that curved-to-curved boundaries are out of scope |
| Prismatic | one fitted surface per group; neighbours intersected or trimmed into a solid | (c); only "merges groups into single faces" is (a) |
| Organic | quad layout (IGM/QGP or PGP), then a T-spline/T-NURCC fit with local refinement to an error bound; By Face Number fixes the layout density | the pipeline (a, patent) for generative meshes; T-spline output (a); same pipeline in Organic (c) |
| Watertight join of smooth faces with B-Rep | stitching with a tight boundary tolerance and frozen boundary, or cellular decomposition | (a, patent) |

The algorithm families (all (b)):

**Variational shape approximation (VSA).** Cohen-Steiner et al. (2004) cluster triangles into k
planar proxies by Lloyd iterations under an L2 or normal-based L2,1 error, growing regions from a
priority queue. Extensions:
* Wu and Kobbelt (2005) add spheres, cylinders and rolling-ball blends as proxies.
* Yan et al. (2006, 2012) use general quadrics.

Bottom-up merging: Attene et al. (2006) merge the adjacent pair whose union fits a primitive best,
building a binary tree. Garland et al. (2001) do the same with a quadric error in O(n log n).

**RANSAC and relations.** Schnabel et al. (2007) draw minimal sets with normals, sample locally
(octree), score lazily and require connected support; this scales to millions of points.
* GlobFit (Li et al. 2011) finds and enforces relations between the detected primitives (parallel,
  orthogonal, coaxial, equal radius).
* Benkő et al. (2002) fit several surfaces jointly under such constraints, resolving conflicts
  between them.
* Mesh2Brep (Shen et al. 2025) estimates the noise distribution iteratively to drop outliers, and
  adds tangency and collinearity constraints so that neighbouring primitives intersect correctly.

**Energy-based multi-model fitting.** PEARL (Isack and Boykov 2012) and label costs (Delong et al.
2012) are what R3 implements. Alpha-expansion needs metric pairwise terms; a boundary cost that
depends on both surfaces needs fusion moves (Lempitsky et al. 2010). That gap was named in report
27 §4.

**Slippage.** Gelfand and Guibas (2004) eigen-analyse a 6x6 matrix of points and normals. The
analysis gives the rigid motions under which a patch is invariant: plane, sphere, cylinder,
revolution, extrusion, helix. It tests type and identifiability without fitting. Geomagic's US
8,004,517 (Várady, Facello et al.) uses slippability first, to isolate simple regions.

**Blends.**
* Kós, Martin and Várady (2000) recover constant-radius rolling-ball blends with their spine and
  contact curves.
* Várady et al. (2007) and US 8,004,517 thicken a feature skeleton into fillets ("connecting
  features") and setback vertex blends.

**Degeneracy.** Lukács et al. (1998) and Marshall et al. (2001) give faithful fitting of spheres,
cylinders, cones and tori that stays stable where a type degenerates into a simpler one.

**Organic surfaces.**
* Sederberg et al. 2003 (T-splines) and 2004 (simplification and local refinement).
* Li, Ray and Lévy (2006): an anisotropy-guided PGP control mesh, a regularised T-spline fit and
  local refinement until the L-infinity error is below a bound.
* Quad layouts: Bommes et al. (2009, 2013) and Campen et al. (2015).
* Hoppe et al. (1994): subdivision fitting with tagged sharp edges.
* Locally refinable splines: THB-splines (Giannelli et al. 2012) and LR B-splines (Dokken et al.
  2013).

## 3. Our six failures

### F1 Over-segmentation (ABC coarse 41 -> 231)

**What is relevant.**
* (a) Fusion keeps segmentation apart from the choice of surface type: the user picks Prismatic or
  Organic for the whole body. Fast merges groups below 2 % of the area, and all other merges are
  manual (Combine).
* (b) Bottom-up merging by fitting the union (Attene, Garland); fusion moves.
* (c) As documented, Fusion never decides "one B-spline or many tiles" by itself.

**How R3 differs.** R3 decides per triangle with each model's global scale, and in the
approximation regime it rewards a smaller RMS by 2 ln(s_m / sigma_0) per triangle. A local tile
therefore beats a smooth surface even where that surface is already paid for. There is no merge
move.

The new cue compares the shape tensors of the *fitted models*. A tile is an approximation, so its
tensor is not the surface's. For example, two cylinders of different radius tiling a face of varying
curvature show a jump that the surface does not have. At the boundaries that matter, the cue can
then read a tiling seam as a real edge. This is our analysis, not yet measured.

**Recommendations.**
1. **Tolerance floor for approximations.** In `labelling.Problem._costs` and
   `splinemodel.score`, judge any approximation-regime model at
   s_eff = max(s_m, kappa * tau), starting with kappa = 0.25; the exact regime is unchanged. Inside
   the floor, every approximation is equally good (the semantics of error-bounded VSA, and
   presumably of Fusion's Accurate tolerance), so the label cost, the edge prior and the cue decide.
   * Test: an `r3*_seg` run on all groups.
   * Accept if ABC extra segments are at most 41 / 70 (coarse / fine) with merged faces at most
     74 / 118, HPT vane 1 medium stays at 0.999 or above, and SimJEB stays at 0.907 or above.
2. **Merge move: Combine Face Groups, automated.** Add `Partition.merge_pass()` to `labelling.py`
   and call it from `proposals._optimise` after `drop_labels`.
   * Candidates: adjacent label pairs that are both approximation-regime, longest shared boundary
     first.
   * Each candidate is `Problem.fit(None, union)`, then a B-spline of the union warm-started from
     the larger part.
   * Accept when the total energy falls, counting the removed boundary's term, which expansion
     cannot evaluate. Never merge an exact-regime label.
   * Test: the report-27 list (ABC 1913, aerofoil fine, vane medium, bspline_solid) plus the full
     segmentation rows.
3. **Data-side curvature for approximations.** In `curvature.py`, when a side's model is an
   approximation, replace the model's tensor by a one-sided jet or quadric fit over 2 rings of the
   mesh on that side (Cazals and Pouget 2005; Rusinkiewicz 2004). Recalibrate `CUE_LR` with
   `calibrate_edge_prior.py --cue`.
   * Accept if the calibrated LR of the lowest z bins falls (better separation) and the ABC coarse
     extra segments fall.

### F2 Degenerate "exact" fits (3 generator lines or rings)

**What is relevant.**
* (b) Degeneracy-aware fitting (Marshall, Lukács); slippage; constrained fitting (GlobFit, Benkő,
  Mesh2Brep).
* (a) Fusion documents nothing on this. Its Accurate tolerance is relative (default 0.001 of the
  "largest distance", about 0.1 mm on a 100 mm part; how that distance is measured is (c)) and has
  no notion of an exact fit.

**How R3 differs.** Three generator lines of a coarse extrusion cannot tell a cylinder from any
smooth profile through them: the vertices are exact and the centroids lie within the chord
allowance. Only a prior can decide. R3's `identify` correctly demotes such fits, but a genuine
coarse fillet or hole of 3–4 lines is demoted with them.

**Recommendations.**
1. **Constrained identifiability.** In `identify.py` and `labelling.fit_model`: when a cylinder,
   cone or torus fails the cluster test, try the constrained versions implied by its exact
   neighbours:
   * tangent to two exact planes (a rolling ball: radius only, 1 parameter);
   * coaxial with an exact cylinder or cone;
   * radius equal to an exact radius;
   * axis parallel to an exact plane normal or plane-plane line.

   Re-run the cluster PRESS test with the reduced Jacobian. If the constrained fit passes, it
   enters the exact regime with k equal to the constrained parameter count; otherwise it stays an
   approximation.
   * Test on ABC 2562 and the synthetic coarse extrusions: no exact cylinder or torus that the
     ground truth does not have (type precision 1.0), and true coarse fillets and holes kept.
   * Accept if synthetic coarse accuracy is 0.984 or above (1.3 minus 0.005).
2. **Slippage pre-test and the profile route.** Compute the 6x6 slippage matrix of a candidate
   patch from its facet normals. A patch with a single slippable translation (an extrusion) goes to
   the profile route instead of a free cylinder:
   * one section across the slippage direction;
   * a 2D line/arc profile fitted with tangent continuity, which needs fewer free parameters per
     arc.

   This is Fusion's manual section-and-fit-curves route (a), automated (b, c). Reuse
   `parametric_profile.py`'s trace logic and `sections.slice_loop`.

### F3 Freeform blades (loft at 1600–2000 effective DOF loses to tiles)

**What is relevant.**
* (a, patent) Local refinement to an error bound (T-NURCC, T-spline, LR, hierarchical); a tight,
  frozen boundary; a looser interior.
* (a) Organic offers By Accuracy or By Face Number, and Preprocess Holes.
* (b) T-spline simplification (Sederberg 2004) removes superfluous control points after fitting.
  Also Li-Ray-Lévy 2006 and THB-splines.

**How R5 differs.** `sections.loft` already equidistributes curvature in u. In v, however, it puts
**a knot at every station** and adds stations wherever vertices are off the loft. The smoothing
penalty (`SMOOTH = 1e-4`) is too small to lower the effective DOF, so edf is roughly the number of
poles. The labelling then charges 3 * edf * ln m, about 69k q-units for edf = 2000 at
m = 1e5. Jagged ends and holes are fitted as data.

**Recommendations.**
1. **Simplify after fitting: spanwise knot removal.** Blade sections vary smoothly along the span.
   Once the loft is within tau, remove v knots (Lyche-Mørken or Tiller knot removal) while the
   vertices stay within tau. Let the energy pick the smoothing weight, so that edf (the trace of
   the hat matrix) reflects the real freedom.
   * Code: `sections.py` (after `loft` / `_refit`), `bsurface.py`.
   * Test: edf and maximum deviation of the HPT vane 1 and 2 lofts at medium and coarse, 0.10 mm.
   * Hypothesis to measure: edf falls by several times. Accept if R3 labels vane 1 medium as the
     loft plus its end faces, without tiles (accuracy 0.999 or above).
2. **Count the model's freedom, not the export's poles.** If knot removal is not enough, refine
   hierarchically (THB) only where the error exceeds tau. The label cost uses the THB edf; the
   STEP export is the equivalent single NURBS. It carries more poles but no more freedom, which is
   the correct MDL count.
3. **Ends from the end walls, not from the jagged mesh.** Extend the loft past the end stations
   (the margin poles exist already) and let the end-wall planes or cones cut it in the assembly
   (F6, recommendation 1). Coarse hub and tip loops then stop driving stations: the patents' rule
   that the boundary comes from the B-Rep and the interior from the data.
   * Test: NASA coarse vanes complete within 0.1 mm.

### F4 Runtime on 100k-triangle FE meshes (3900 proposals, over 600 s)

**What is relevant.**
* (a) Fusion's documented workflow is coarse-to-fine: Fast over everything, Accurate on selected
  groups. Staff state that face grouping is not designed for scan-like meshes, so Fusion claims
  nothing for this case.
* (b) Hierarchical face clustering (Garland, O(n log n)); efficient RANSAC (Schnabel); local
  expansion moves (Taniai et al. 2018).

**How R3 differs.** It runs up to 400 seeds per region and triangle-level alpha-expansion over
every proposal, from two starts.

**Recommendations.**
1. **Superfacets, then a refinement band.** Cluster triangles bottom-up: Garland's dual-edge
   collapse, with the cost a plane or quadric fit error capped at tau/4, never across blocked
   edges, down to about m/30 superfacets.
   * Propose and expand on the superfacet graph, summing data costs and boundary weights.
   * Then run one triangle-level expansion restricted to a 2-ring band around the label boundaries
     (Fast then Accurate).
   * Code: new `recon/superfacets.py`; index maps in `labelling.Problem`; `proposals`.
   * Accept on the R2 bar: every case within 300 s, FE at 2.5 GB or below, ABC and Fusion accuracy
     within 0.005.
2. **Deduplicate proposals before expansion.** Merge proposals of the same kind whose parameters
   agree within tau on their supports and whose supports overlap (Jaccard 0.5 or more), keeping the
   cheaper. Log the count (3900 -> ?).
3. **RANSAC proposals on FE meshes.** On "settled" (noisy) regions, draw analytic proposals with
   efficient RANSAC (minimal sets with normals, local sampling, connected support) instead of
   400 grown seeds.

### F5 Tangent (G1) boundaries and fillets

**What is relevant.**
* (a) Autodesk's blog names fillets among the face-group features; nothing says how they are found.
  The patents contain no fillet recognition.
* (b) Rolling-ball blend recovery (Kós et al. 2000); the blend proxy of Wu and Kobbelt (2005); the
  feature skeleton (Várady 2007); tangency constraints (Mesh2Brep 2025).

**How we differ.**
* R3 places a G1 boundary by labelling (edge prior plus cue). Report 27 §2 shows that edges carry
  almost no evidence there.
* R4 rebuilds blends only afterwards, and 63 fillet plans found no edge.

**Recommendation: the blend as a constrained model inside the labelling.** Add a kind `blend(a, b,
r)`: the rolling-ball surface tangent to primary labels a and b, with r the only free parameter.
* Its shape depends on the pair: a cylinder about the offset plane-plane line, a torus or cylinder
  in the coaxial plane-cylinder and cylinder-cylinder cases, otherwise a tube around the sampled
  spine.
* Propose it for each adjacent pair of primary labels whose shared boundary is not a confirmed
  crease.
* The contact lines follow analytically from (a, b, r). Assign the triangles near the G1 boundary
  by the contact line, and charge no boundary cost on edges within one facet of it. The boundary
  becomes geometry rather than a labelling decision.
* With k = 1, three generator lines identify the blend, which also fixes F2 for fillets.
* Hand (a, b, r) to `arrangement_blends` so that the fillet is built from known neighbours, with no
  plan search.
* Code: `labelling.py` (`Model`, `K_PARAMS`), `proposals.py` (`propose_blends`), `fits.py`
  (the 1-D radius fit), `kernel/arrangement_blends.py`.
* Accept if G1 recall on ABC fine and Fusion fine rises from 0.820 / 0.889 to 0.95 or above at
  precision 0.99 or above, if no more than 10 fillet plans find no edge (from 63), and if the radius
  error is within tau.

### F6 B-Rep assembly from labelled regions

**What is relevant.**
* (a, patent) Cellular decomposition (preferred in US 12,353,191), or stitching with a
  boundary-first, frozen fit (US 11,016,470). The contact-curve homeomorphism check.
* (b) PolyFit (Nan and Wonka 2017): faces chosen from an arrangement by an integer program with
  data, coverage and complexity terms.

**How we differ.** R4 already *is* the cellular route for analytic clusters (`BOPAlgo_MakerVolume`
plus min-cut cell labels), which confirms the design choice. Freeform and mixed regions, however,
still go through the label assembly.

**Recommendations.**
1. **Freeform surfaces in the arrangement.** Extend each accepted freeform face (an R5 loft or an
   open B-spline) by a margin, as `arrangement_surfaces.bounded_face` does for analytic surfaces,
   and add it to MakerVolume.
   * Accept the solid only if each freeform region's contact curves are homeomorphic to its mesh
     boundary loops: the same number of loops, each within 2 tau (the patent's acceptance test).
     Otherwise fall back to the label assembly.
   * Test: the NASA vanes and the 15 mixed cases of report 27 §7 (complete and within target,
     valid).
2. **Boundary-first fit where a surface cannot be extended.** Compute the boundary curves on the
   analytic neighbours first. Constrain the B-spline's boundary rows to them at 1e-6 mm and freeze
   them; fit the interior to tau; sew at 1e-6 mm.
   * Code: `freeform.py` and `bsurface.py` (constrained least squares), `kernel/arrangement.py`.

## 4. What does not apply to us or is unproven

* **Human in the loop.** Fusion's segmentation quality relies on manual Create and Combine, and the
  user chooses Prismatic or Organic per body. Nothing documented arbitrates between analytic and
  freeform surfaces automatically, so our hardest problem (report 27 §4) has no Autodesk answer to
  copy.
* **Known input solids.** The generative-design patents split the mesh by incidence on input
  solids that are already known. An STL without CAD has none.
* **Output format.** T-splines and T-NURCCs exist neither in OCCT nor as such in STEP; extraordinary
  points need multi-patch approximations. Locally refined splines are useful as an internal model
  only, which is why recommendation 2 of F3 exports NURBS.
* **Quad layouts.** IGM/QGP layouts need mixed-integer solvers, and several reference
  implementations are GPL, which matters given report 27's licence question. They solve arbitrary
  topology; for tubes, our section route already gives a structured parametrisation.
* **Patents.** The IGM-to-T-NURCC-to-stitch pipeline and the incident/organic split are claimed in
  active Autodesk patents (to about 2039). A close reimplementation would need legal review; this
  is not legal advice. Knot removal, THB refinement, section lofts, rolling-ball blend fitting and
  VSA or RANSAC are older published work (b).
* **Learning-based methods.** BRepNet, Point2Cyl and Lambourne 2022 need training data and give no
  tolerance guarantee. They are not suited to Mode 1's verified output.
* **Unproven.** Whether Accurate uses VSA, RANSAC or region growing; whether Prismatic makes exact
  fillets; the internals of Organic; how the "largest distance" is measured. All of this is (c).
  The F1 claim that model-based tensors mislead the cue on tiles is our hypothesis, to be measured
  first.

## 5. References

Autodesk documentation (help.autodesk.com, Fusion help, read 2026-12-18): "Generate Face Groups"
(Fusion-Mesh/MESH-GENERATE-FACE-GROUPS); "Combine face groups" (MESH-COMBINE-FACE-GROUPS); "Mesh
preparation" (MESH-PREPARE-TOOLS); "Convert Mesh" (MESH-CONVERT-TO-SOLID); "Create a mesh section
sketch" (MESH-CREATE-MESH-SECTION-SKETCH); "Fit curves to mesh sections"
(Fusion-Sketch/SKT-SKETCH-CREATE-FIT-CURVE-MESH-SECTION); Fusion API reference
`MeshGenerateFaceGroupsFeatureInput` and its properties (index); Meshmixer help "Edit > Fit
Primitive" (2019). Autodesk Fusion blog: July 2021 product update; "Mastering Mesh Conversion in
Autodesk Fusion: Unlocking the Power of Face Groups" (June 2026) (index). Autodesk Community, Fusion
feedback hub, "[OPEN] Looking for feedback on Mesh based workflows" (2021) (index).

Patents: US 11,016,470 B2 and US 11,921,491 B2, *Conversion of mesh geometry to watertight boundary
representation*, Autodesk (Marinov, Amagliani, Charrot), priority 2018-11-09. US 11,886,165 B2 and
US 12,353,191 B2, *Conversion of (generative design / mesh) geometry to editable and watertight
boundary representation in computer aided design*, Autodesk, priority 2018-11-09. US 11,455,435 B2,
*Conversion of geometry to boundary representation with facilitated editing for computer aided
design and 2.5-axis subtractive manufacturing*, Autodesk. US 7,274,364 B2, *System and method for
defining T-spline and T-NURCC surfaces using local refinements*, Sederberg (BYU; Autodesk per Google
Patents). US 8,004,517 B1, *Methods, apparatus and computer program products that model
three-dimensional surface structures*, Geomagic (Edelsbrunner, Facello, Gloth, Terek, Várady).

Papers:
* Attene M., Falcidieno B., Spagnuolo M. Hierarchical mesh segmentation based on fitting primitives. Visual Computer 22(3):181–193, 2006. doi:10.1007/s00371-006-0375-x
* Benkő P., Kós G., Várady T., Andor L., Martin R. Constrained fitting in reverse engineering. CAGD 19(3):173–205, 2002. doi:10.1016/S0167-8396(01)00085-1
* Bommes D., Zimmer H., Kobbelt L. Mixed-integer quadrangulation. ACM TOG 28(3):77, 2009. doi:10.1145/1531326.1531383
* Bommes D., Campen M., Ebke H.-C., Alliez P., Kobbelt L. Integer-grid maps for reliable quad meshing. ACM TOG 32(4):98, 2013. doi:10.1145/2461912.2462014
* Campen M., Bommes D., Kobbelt L. Quantized global parametrization. ACM TOG 34(6):192, 2015. doi:10.1145/2816795.2818140
* Cazals F., Pouget M. Estimating differential quantities using polynomial fitting of osculating jets. CAGD 22(2):121–146, 2005. doi:10.1016/j.cagd.2004.09.004
* Cohen-Steiner D., Alliez P., Desbrun M. Variational shape approximation. ACM TOG 23(3):905–914, 2004. doi:10.1145/1015706.1015817
* Delong A., Osokin A., Isack H., Boykov Y. Fast approximate energy minimization with label costs. IJCV 96(1):1–27, 2012. doi:10.1007/s11263-011-0437-z
* Dokken T., Lyche T., Pettersen K. F. Polynomial splines over locally refined box-partitions. CAGD 30(3):331–356, 2013. doi:10.1016/j.cagd.2012.12.005
* Garland M., Willmott A., Heckbert P. Hierarchical face clustering on polygonal surfaces. Proc. I3D 2001, 49–58. doi:10.1145/364338.364345
* Gelfand N., Guibas L. Shape segmentation using local slippage analysis. Proc. SGP 2004, 219–228. doi:10.2312/SGP/SGP04/219-228
* Giannelli C., Jüttler B., Speleers H. THB-splines: the truncated basis for hierarchical splines. CAGD 29(7):485–498, 2012. doi:10.1016/j.cagd.2012.03.025
* Hoppe H. et al. Piecewise smooth surface reconstruction. Proc. SIGGRAPH 1994, 295–302. doi:10.1145/192161.192233
* Isack H., Boykov Y. Energy-based geometric multi-model fitting. IJCV 97(2):123–147, 2012. doi:10.1007/s11263-011-0474-7
* Kós G., Martin R., Várady T. Methods to recover constant radius rolling ball blends in reverse engineering. CAGD 17(2):127–160, 2000. doi:10.1016/S0167-8396(99)00043-1
* Lambourne J. G. et al. Reconstructing editable prismatic CAD from rounded voxel models. SIGGRAPH Asia 2022 Technical Communications. doi:10.1145/3550469.3555424
* Lempitsky V., Rother C., Roth S., Blake A. Fusion moves for Markov random field optimization. IEEE TPAMI 32(8):1392–1405, 2010. doi:10.1109/TPAMI.2009.143
* Li W.-C., Ray N., Lévy B. Automatic and interactive mesh to T-spline conversion. Proc. SGP 2006, 191–200. doi:10.2312/SGP/SGP06/191-200
* Li Y., Wu X., Chrysathou Y., Sharf A., Cohen-Or D., Mitra N. GlobFit: consistently fitting primitives by discovering global relations. ACM TOG 30(4):52, 2011. doi:10.1145/2010324.1964947
* Lukács G., Martin R., Marshall D. Faithful least-squares fitting of spheres, cylinders, cones and tori for reliable segmentation. ECCV 1998, LNCS 1406:671–686. doi:10.1007/BFb0055697
* Marshall D., Lukács G., Martin R. Robust segmentation of primitives from range data in the presence of geometric degeneracy. IEEE TPAMI 23(3):304–314, 2001. doi:10.1109/34.910883
* Nan L., Wonka P. PolyFit: polygonal surface reconstruction from point clouds. ICCV 2017, 2353–2361. doi:10.1109/ICCV.2017.258
* Rusinkiewicz S. Estimating curvatures and their derivatives on triangle meshes. 3DPVT 2004, 486–493. doi:10.1109/TDPVT.2004.1335277
* Schnabel R., Wahl R., Klein R. Efficient RANSAC for point-cloud shape detection. CGF 26(2):214–226, 2007. doi:10.1111/j.1467-8659.2007.01016.x
* Sederberg T. W., Zheng J., Bakenov A., Nasri A. T-splines and T-NURCCs. ACM TOG 22(3):477–484, 2003. doi:10.1145/882262.882295
* Sederberg T. W., Cardon D. L., Finnigan G. T., North N. S., Zheng J., Lyche T. T-spline simplification and local refinement. ACM TOG 23(3):276–283, 2004. doi:10.1145/1015706.1015715
* Shen Z., Zhao M., Yan D.-M., Wang W. Mesh2Brep: B-Rep reconstruction via robust primitive fitting and intersection-aware constraints. IEEE TVCG 31(10):6661–6676, 2025. doi:10.1109/TVCG.2025.3525844
* Taniai T., Matsushita Y., Sato Y., Naemura T. Continuous 3D label stereo matching using local expansion moves. IEEE TPAMI 40(11):2725–2739, 2018. doi:10.1109/TPAMI.2017.2766072
* Várady T., Facello M., Terék Z. Automatic extraction of surface structures in digital shape reconstruction. CAD 39(5):379–388, 2007. doi:10.1016/j.cad.2007.02.011
* Wu J., Kobbelt L. Structure recovery via hybrid variational surface approximation. CGF 24(3):277–284, 2005. doi:10.1111/j.1467-8659.2005.00852.x
* Yan D.-M., Liu Y., Wang W. Quadric surface extraction by variational shape approximation. GMP 2006, LNCS 4077:73–86. doi:10.1007/11802914_6
* Yan D.-M., Wang W., Liu Y., Yang Z. Variational mesh segmentation via quadric surface fitting. CAD 44(11):1072–1082, 2012. doi:10.1016/j.cad.2012.04.005
