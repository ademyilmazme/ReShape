# 26 — 1.3: NASA EEE as development targets

Follows [report 25](25_s4_faces_and_gui.md), whose NASA benchmark left every industrial case
faceted. Request of 2026-12-17: closed-tube freeform reconstruction, robust segmentation of
industrial tessellations, performance, industrial validation, the remaining SimJEB failures,
and a release. Wall times were measured with several of our own jobs running at once; they
are indicative.

## 1. Closed tubes: one surface round an airfoil (`recon/tube.py`, `recon/bsurface.py`)

**Problem.** A B-spline patch parametrises a disk. An airfoil between hub and tip is a tube.
1.2 could open a tube only along a crease that runs from end to end (two twin faces). The NASA
trailing edges fade below the facet angles, so the airfoil stayed faceted. The saved prototype
cut the tube along a shortest path. It worked on one vane, but merged the side bands of the
synthetic parts (benchmark accuracy fine 0.972 to 0.945), and was not adopted.

**Method.**
- **Topology.** A region is a tube when it is connected, of genus 0, with two or more boundary
  loops. The two longest loops are its ends. Other loops are holes, filled with fans of virtual
  triangles for the parametrisation only (the islands of false creases on an airfoil). A vertex
  where two loops touch is split per fan first.
- **Cut.** The cut is the shortest edge path between the ends, each edge discounted by its
  curvature (dihedral per facet width, relative to the region's 95th percentile). It follows
  the tightest ridge, the trailing edge. It does not seek the classifier's sharp edges: on a
  tessellated airfoil many are facet angles, and a cut through them zigzags across the
  trailing edge, which then folds in the map.
- **Map.** The cut-open tube is mapped to the unit square: the cut sides to u = 0 and u = 1,
  the ends to v = 0 and v = 1, each by arc length. The inside is a harmonic map with positive
  (floored cotangent) weights. Because the square's sides bulge slightly (a strictly convex
  boundary), the map is one-to-one (Tutte, Floater). Two monotone stretches then bring the
  boundary back to the square.
- **Fit.** The surface is closed in u: periodic (C2 all round), or C0 at the cut. Knots follow
  the curvature: per direction, speed times normal curvature to the power 3/4 (the cubic chord
  error), measured on a regular parameter grid. The span count grows by the fourth root of the
  error excess.
- **Fit safeguards.**
  - Parameter corrections move a point at most 0.005 in u, so points beside a thin trailing
    edge do not jump to its other side.
  - On a C0 seam, each cut vertex counts once, as the copy on the nearer sheet.
- **Acceptance.** As for any fit: the vertices within tau and every facet consistent.
- **Kernel.**
  - A periodic fit becomes an OCC periodic B-spline. The pole order was checked against our
    own evaluation: no shift.
  - The seam that `ShapeFix_Face` adds to a face bounded by two loops round a closed surface
    has unequal ranges (`InvalidSameRangeFlag`); the edges get `SameRange` and
    `SameParameter`.
  - In memory that face sits on a rectangular trim of the periodic surface, and OCC gets it
    wrong: the vane gave 8931 mm^3 (the mesh: 9667) and mesh vertices 10 mm off the face.
    Its STEP file is right (9664 mm^3, 0.013 mm). A solid with such a face is therefore
    written to STEP and read back (`kernel/build._as_step`): in memory it is what the user's
    file holds.
  - New check (`recon/reconstruct`): the analytic solid's volume must match the mesh's to
    within the mesh's area times the deviation bound. A face missing a strip of its region
    still passed the 10 % area check and the face-to-mesh distance. It rejected nothing on
    the Mode 1 benchmark.
- **When.** A tube is decided in three steps, all on the group without an analytic surface:
  1. If its analytic split is all primitives (exact against the closed fit's noise level), the
     split is used.
  2. Else, if the 1.2 split (analytic regions, then one B-spline per leftover, then
     absorption, §3) covers the group, that split is used. The same holds when exact
     primitives cover at least half of its area. Otherwise the closed surface would swallow a
     part's fillets (benchmark block_fillets_2, coarse: 19 faces).
  3. Else the closed surface is used.

  Without these steps the benchmark's noisy and coarse bands lost up to 0.1 accuracy.

**NASA airfoils.**
- **HPT vane 1, medium.** One periodic B-spline face (82 x 29 poles) and the two end
  sections: the original's 3 faces. Mesh distance 0.035–0.039 mm (the guard's bound is
  0.11 mm). In 1.2 this mesh gave 132 regions and a faceted solid. Through the whole of
  Mode 1 the run succeeds: S1–S4 and the STEP round trip pass, and accuracy at the target
  passes. Siemens NX 2506 imports it as one solid with 3 faces, volume 9672 mm^3 (the mesh:
  9667). Our automatic NX check is inconclusive, not failed: OCC's own volume of the STEP
  moves with the integration accuracy (9720, 9664 and 9526 mm^3 at eps 1e-9, 1e-6 and
  1e-4), so it cannot decide the 1e-4 limit (`reshape_adapters/nx.verify` now says so).
![HPT vane 1, medium mesh: the original, 1.2 and 1.3](../images/nasa/hpt_vane1_medium_original_v12_v13.png)

- **HPT vane 2, medium.** Fails. Its trailing-edge seam is a crease of 55 degrees at the hub,
  43 at mid-span and 5 at the tip, measured on the original surface. The mesh shows it as 9
  long edges with dihedrals of 1–16 degrees, so no cut finds it. A smooth surface across it
  misses by 0.08–0.5 mm, more as knots are added. A C0 seam needs the crease line.
- **LPT vane 5, medium, and HPT vane 1, coarse.** Fail along the cut (0.03–0.28 mm), with
  medians of 0.3 µm. The thin trailing edge folds in the map where the cut is not straight.
- **Other routes tried on these cases, all failing.** The prototype's two-twin route along the
  same cut. A cut through the residual ridge of a first fit. Local knot insertion, which was
  unstable.

## 2. Sharp edges confirmed by the shape around them (`recon/creases.py`)

**Problem.** On the combustor's medium mesh (0.35 rad), 7173 edges the classifier calls sharp
lie inside a CAD face: 97 % on B-spline faces, at 20–33 degrees. Smooth facet angles reach 30
degrees at the 99th percentile, while a quarter of the true boundaries are below 24 degrees.
No angle separates them.

**Method.** A sharp edge below 60 degrees becomes interior when two conditions hold:
- **Spread.** The surface turns on both sides as well: on each side, the larger dihedral of
  the triangle's other edges is at least 0.2 of the edge's. A crease concentrates the turn on
  one line; at a chamfer against a flat face, one side does not turn at all.
- **Quadric.** One implicit quadric fits the edge's 2-ring within the fit tolerance (first-
  order distance). The quadric must be unique (second-smallest singular value above 1e-6 of
  the largest) and regular on the edge, since a pair of planes is a quadric with a vanishing
  gradient on its crease.

**Measured against the CAD faces (combustor).**
- Medium: 30 % of the false creases removed, 11 of 940 true boundaries lost (1.2 %).
- Coarse: 10 %. Its 2-rings span too much of a freeform surface for a quadric.
- The spread factor trades the two. At 0.05, 64 % are removed on medium, but noise turns the
  flat side of a chamfer enough that the benchmark shaft's 45-degree chamfers merge on noisy
  meshes (accuracy 0.97 to 0.94).
- Removing creases changed the combustor's groups little (652 to 633 groups). Its
  fragmentation is mostly elsewhere (§3, §5).

**Tests.** A chamfered box keeps its creases. A coarse aerofoil loses more than 20 % of its
false creases and keeps every true one.

## 3. Regions without a fit (`recon/absorb.py`)

**Problem.** On the medium combustor, 52 regions had no surface fit, so the solid was faceted.
50 of them had 2–16 triangles: a narrow strip cut into 2-triangle pieces between 90-degree
creases, or slivers between fillets. Four vertices hold no surface but a plane.

**Method.** Each unfitted region, smallest first, tries two things in turn:
1. **With its unfitted neighbours.** One fit of their union: the simplest analytic type, or
   else a B-spline.
2. **Into a neighbour.** The neighbour sharing the longest boundary first. An analytic
   neighbour is refitted on the union with its own type; a B-spline neighbour is used as it
   is. Either is accepted only by the usual vertex and facet tests.

This runs per group after a split, and once over the whole segmentation.

**Result (combustor, medium).** 52 to 19 unfitted regions. The rest:
- 18 genuine small faces of 2–16 triangles that no surface holds;
- one region of 2008 triangles: a band with a real hole whose two ends are 7 vertices apart.
  No single surface fits it (3 mm); it is most likely several faces joined tangentially and
  would need a recursive split into patches (not done).

**Test.** A cylindrical band cut into 48 two-triangle pieces becomes one cylinder.

## 4. Performance

Profiles of the vane (110 s) and the combustor's segmentation (1448 s under the profiler):

| Where | What | Effect |
|---|---|---|
| analytic fits (`fits.py`) | the axis frame once per fit, not per residual evaluation; 3-vector cross product and norm without NumPy's overhead | 2x on the fits; results bit-identical |
| B-spline closest points (`bsurface.py`) | Newton on the points still moving only; per-direction contraction | 3x |
| facet tests of B-splines (`fits.facet_distance`) | a point already within the test's bound is not searched from other seeds (a retry only brings it closer) | same decisions; 74 % of the work was retries |
| exact nearest triangle (`mesh/spatial.py`) | `rtree.intersection_v` and vectorised distances per batch of 2048 points | 9.4x, identical results (kd-tree method unchanged) |
| mesh-distance guard (`reconstruct.mesh_distance`) | samples of the faces' tessellation instead of one OCC projection per point, plus the tessellation's deflection | 49 s to 3 s on the vane; conservative (only rejects more) |

- HPT vane 1, medium: 110 s to 38 s.
- Combustor medium, segmentation: 1017 s to about 340 s.
- Segmentation benchmark: 1148 s to 557 s in total (fine, coarse and noisy; measured under
  load).

**Tried and reverted.** Analytic Jacobians for the cylinder, cone and torus fits were 5x faster
and correct (relative error 1e-10). But they let Levenberg–Marquardt converge further than the
two-point version, whose difference evaluations count against `max_nfev`. The cylinders of
benchmark cover_plate_000 changed by 1e-10, and the face of a quarter cylinder (90 degrees,
same seam direction to 1e-16) was then built with 70 % of its area: the part became faceted.
That face construction is fragile to rounding; recorded, not fixed.

The combustor's segmentation still exceeds the 120 s deadline. Its remaining cost is the
analytic split of large groups: 80 regions times 4 seeds times up to 5 types.

## 5. Benchmarks

**Segmentation** (48 synthetic parts, 636 faces; `segmentation12_v13c` against 1.2's `v12_c`):

| Mesh | Regions | Extra segments | Merged faces | Accuracy | Type accuracy | Time |
|---|---|---|---|---|---|---|
| fine | 697 → 607 | 99 → 9 | 39 → 38 | 0.972 → 0.987 | 0.930 → 0.935 | 386 → 127 s |
| coarse | 742 → 687 | 147 → 91 | 41 → 40 | 0.966 → 0.976 | 0.856 → 0.858 | 217 → 128 s |
| noisy | 595 → 570 | 41 → 17 | 82 → 83 | 0.960 → 0.960 | 0.887 → 0.884 | 546 → 302 s |

- No family is worse on fine or coarse meshes. On noisy meshes, shaft goes 0.973 → 0.971.
- The aerofoil regression of 1.2 is fixed (aerofoil, fine: 0.814 → 0.995).
- block_fillets, coarse: 0.947 → 0.953.

**Mode 1** (24 parts; `v13c_mode1` against `v12t`):
- The same outcomes: 22 successes (16 analytic, 6 analytic with B-spline faces), 2
  inconclusive (faceted), the same 30 427 faces.
- Median wall time 41 → 25 s, maximum 213 → 146 s.
- B-spline true errors moved within the target: bspline_solid_000 0.006 → 0.008 mm,
  bspline_solid_002 0.009 → 0.008 mm, bracket_000 0.016 → 0.011 mm.

**NASA EEE** (`nasa_eee_v13`: the combustor from run v13, the vanes rerun after the closed-face fix; 30 minutes per case):

The 1.2 column is that run's level and face count. "1.3 status" is the run's verdict:
inconclusive means a valid solid that is faceted. True error is between the result and the
original CAD, sampled both ways. NX: "verified" means NX's import matches the STEP; for vane
1 medium see §5 Release.

| Model | Mesh | Triangles | 1.2 | 1.3 status | 1.3 result | True error max / RMS (mm) | Wall | Peak | NX |
|---|---|---|---|---|---|---|---|---|---|
| combustor | fine |  | timeout | timeout | timeout (1800 s) |  | 1800 s | 0 MB |  |
| combustor | medium | 68590 | faceted 66435 | inconclusive | faceted: 66435 faces (66435 plane) | 0.143 / 0.0248 | 322 s | 1830 MB | not applicable |
| combustor | coarse | 16256 | faceted 14821 | inconclusive | faceted: 14821 faces (14821 plane) | 0.434 / 0.1112 | 160 s | 1240 MB | not applicable |
| hpt_vane1 | fine |  | timeout | timeout | timeout (1800 s) |  | 1800 s | 0 MB |  |
| hpt_vane1 | medium | 25404 | faceted 25053 | success | **analytic_freeform: 3 faces (1 bspline, 2 plane)** | 0.034 / 0.0031 | 357 s | 409 MB | not verified |
| hpt_vane1 | coarse | 4696 | faceted 4579 | inconclusive | faceted: 4579 faces (4579 plane) | 0.098 / 0.0175 | 102 s | 415 MB | verified |
| hpt_vane2 | fine |  | timeout | timeout | timeout (1800 s) |  | 1800 s | 0 MB |  |
| hpt_vane2 | medium | 25576 | faceted 25228 | inconclusive | faceted: 25228 faces (25228 plane) | 0.022 / 0.0045 | 168 s | 736 MB | verified |
| hpt_vane2 | coarse | 5208 | faceted 5087 | inconclusive | faceted: 5087 faces (5087 plane) | 0.104 / 0.0219 | 75 s | 433 MB | verified |
| lpt_vane5 | fine | 77024 | faceted 76915 | inconclusive | faceted: 76915 faces (76915 plane) | 0.053 / 0.0108 | 338 s | 1857 MB | verified |
| lpt_vane5 | medium | 33642 | faceted 33642 | inconclusive | faceted: 33642 faces (33642 plane) | 0.083 / 0.0129 | 172 s | 913 MB | verified |
| lpt_vane5 | coarse | 7862 | faceted 7862 | inconclusive | faceted: 7862 faces (7862 plane) | 0.248 / 0.0612 | 140 s | 378 MB | verified |

- 1 of 12 cases is a genuine B-Rep: HPT vane 1 medium, with the original's 3 faces. In 1.2 it
  was 25 053 planar faces.
- Every other case is a valid faceted solid. NX verifies each of those imports.
- 3 of the 4 fine meshes time out.

**Release.**
- Version 1.3.0.
- `dist/ReShape-1.3.0-win-x64.zip` rebuilt with PyInstaller 6.22.3 (917 MB). Its self-test
  passes imports, Mode 3, Mode 2, Mode 1 and the GUI.
- The frozen CLI reconstructs the HPT vane 1 medium mesh: success, valid, standard tier.
- Tests: 561 core tests (one launcher test passes only from the repository) and 252 GUI,
  end-to-end, adapter and top-level tests pass.
- NX 2506:
  - The split ring is rebuilt as a native sketch and extrude (test passes).
  - The closed freeform vane is imported natively (1 solid, 3 faces); its automatic check is
    inconclusive (§1).
  - In the benchmark the vane's history is one imported body (the result itself), so NX's
    feature path rebuilds it by import. The automatic comparison reports "not verified":
    0.10–0.36 mm and a 0.025 % volume difference. Those figures are OCC's own measurements of
    NX's re-exported closed face, whose integration is unstable (§1). They decide nothing in
    either direction; NX measured the body directly at 9672 mm^3 against the mesh's 9667.
    Open.

## 6. Not done, and why

- **Combustor.** Still faceted at every resolution.
  - Medium: segmentation stops at the 120 s deadline with 637 unfitted regions. Without
    the deadline it reaches 19 in about 340 s (§3).
  - Coarse: 1279 unfitted regions at the deadline; 18 without it (723 s under the
    profiler).
  - Fine: 30-minute timeout.
  - The remaining cost is the analytic fits of the seed search: cone fits with
    two-point-difference Jacobians, mostly on regions that are not cones. Faster
    (analytic) Jacobians wait for the quarter-cylinder face fragility (§4).
  - Even with every region fitted, the 2008-triangle band would need splitting into patches.
- **HPT vane 2 and LPT vane 5.** Not reconstructed as solids (§1). A C0 seam needs the
  crease line, which vane 2's tessellation hides. A cut that keeps the trailing edge
  straight in the map is still open.
- **Fine NASA meshes.** The combustor and both HPT vanes time out at 30 minutes. LPT vane 5
  (77 024 triangles) finishes in 338 s, faceted.
- **SimJEB 515.**
  - S4 passes in memory. The STEP round trip leaves it inconclusive.
  - One hull pair (wedge 179.8 degrees: nearly tangent faces) stopped at the pair cap,
    with open patches 0.044–0.048 mm from the shared edge, just outside the 0.05 mm band,
    and still within the clear margin of each other.
  - Six adjacent pairs have far samples inside the clear margin.
  - The report's face numbers are 1-based; the run's `result.brep` keeps the in-memory face
    order. There, the open box lies on face 16 (report 17), 0.046 mm from the edge it shares
    with face 77 (report 78). Face 77 meets that edge there, and the two normals differ by
    2 degrees.
  - Why patches 0.046 mm apart are not separated by a 0.001 mm margin was not resolved; it
    needs the hull stage instrumented on this pair. The criteria are unchanged.
- **Kernel.** A quarter-cylinder face built with 70 % of its area after a 1e-10 change of its
  cylinder (§4). Not fixed.
