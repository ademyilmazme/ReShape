# 25 — 1.2: exact within-face S4, GUI rework, split ring, segmentation

Follows [report 24](24_v1_1_report.md). Requests of 2026-12-16: decide S4 within one face
exactly; rework the GUI (colour scale, visibility, mode-driven inputs, export); fix the NX
feature tree of a split ring; and stop Mode 1 from fragmenting parts into many small faces,
with a segmentation view in the GUI. Benchmarks ran on a shared machine with several of our
own jobs at once, so wall times are indicative.

## 1. S4 within one face (`validation/facesep.py`)

**Problem.** After 1.1, S4 stayed open on SimJEB 192 and 417 because the fold checks inside one
face are sampled (normals turning between samples, far samples closer than the cover radius).
The exact hull stage was skipped whenever a face stayed open.

**Method** (exact; no samples):
- For a rational Bezier patch `S = X / w`, `S_u = (X_u w - X w_u) / w^2`. The direction of `S_u`
  lies in the cone of the Bernstein coefficients of `A_u = X_u w - X w_u` (a product of
  Bernstein polynomials). The same holds for `S_v`.
- On a parameter rectangle, suppose both cones are pointed and `K_u` meets neither `K_v` nor
  `-K_v`. Then `S` is one-to-one there. Take the path from `p` along `u`, then along `v`: it gives
  `S(q) - S(p) = x + y`, with `x` in `+-K_u` and `y` in `+-K_v`, not both zero. The cones are
  circular, about the mean direction, and below 90 degrees, so they are convex.
- The test runs on a uniform grid of the face's Bezier patches, on every touching pair of cells:
  edge neighbours (their union) and corners (the 2 x 2 block). Closed seams wrap. The grid is
  refined until every test passes, up to 65 536 cells.
- Cells that do not touch must be hull-separated by `clear_margin`, injective as a block, or
  separated by exact Bezier subdivision.
- Poles (degenerate parametrisations) never pass. A face the base has open in the same region
  is a reference contact (D2).

**Tests.** The cone-containment property; trimmed planes and cylinders clear; a full-turn
cylinder clears across its seam; a self-crossing face never clears; a pole never clears; the
fallback integration; a crossing the base has as well is a reference contact.

**SimJEB.**
- Clear: 192 face 66 (0.01 s), 417 faces 34 and 117.
- 417 face 17 stays open. At one corner `S_u` and `S_v` turn nearly anti-parallel (162–172
  degrees), so the normal collapses: the morph fold found on 417 in 1.0.

## 2. Adjacent pairs confirmed exactly (`validation/exact.py`)

**What the exact face test exposed.** The constructed case `top_fold_over_edge` folds a box's
top face over an edge and down through the side face.
- With its top face cleared (the face itself is one-to-one), S4 became `clear`.
- The sampled fallback had cleared the top–side pair: its rule attributes contacts near a shared
  edge to the edge. The crossing lies 5.4 mm from that edge.
- In 1.0 and 1.1 the test passed only because the open top face kept S4 `inconclusive`.

**Change.**
- Every adjacent pair given to the fallback now goes to the exact hull stage, also when the
  fallback cleared it. The constructed case is `inconclusive` again: the hull stage leaves the
  pair open for every band from 0.05 to 3 mm.
- The band test is now exact by the triangle inequality: the closest control point's distance
  plus the box diagonal must be at most `band - sag`. The old test required `diag <= band / 2`,
  which kept refining near nearly tangent edges (SimJEB 166, wedge 177.7 degrees) until the
  time cap.
- Hull-stage budget: 45 s → 60 s.

**SimJEB** (dev + val, 32 runs, tier standard; rows `p5_v12c_*.jsonl`):

| | success | inconclusive | failed | peak working set |
|---|---|---|---|---|
| 1.1 | 7 | 6 | 19 | 3055 MB |
| 1.2, first run | 5 | 8 | 19 | 8051 MB |
| 1.2, after the fixes below | 5 | 7 | 20 | 3056 MB |

- The first 1.2 run found two defects, both fixed (commit `fix(s4)`): a small face of 32 207
  cells all within 0.065 mm of each other gave 1.3e8 candidate cell pairs (SimJEB 9: 8 GB, the
  memory budget), and a within-face reference contact lacked the field the S4 warning reads
  (SimJEB 275: KeyError). Candidate pairs are now counted before they are built, and a face
  above 2e6 stays undecided.
- Two 1.1 successes are now inconclusive, because of the stricter rule above, not a weaker one:
  479 (113 adjacent pairs to confirm, the 60 s hull budget runs out) and 515 (the round-trip
  S4 leaves one pair open: two nearly coplanar faces, wedge 179.8 degrees, 724 207 patch pairs
  of 0.08 µm at 0.044–0.048 mm from the shared edge at the pair cap). 1.1 passed both on the
  sampled rule, which the constructed case shows can miss a fold. The cause of the 515 pair is
  not identified. 192 is still inconclusive for the same reason.
- No run moved from failed or inconclusive to success. 148 timed out at 602 s (594 s in 1.1);
  the machine was loaded.
- The band of an adjacent pair is now at least `(eps + clear_margin) / 0.75`. With a margin
  comparable to the band, patches just beyond `band - sag` could be neither attributed nor
  separated (two fused boxes at a 0.05 mm margin: undecided at the pair cap before, clear in
  under a second after). At the default 1 µm margin this changes nothing on SimJEB.

## 3. GUI

**The colour bar before.**
- `viewer.LegendBar`, a custom `QWidget` painted with `QPainter`, in a fixed 74 px column to the
  right of the 3D view.
- The bar ran the full height of the panel, outside the view.
- 24 bands with 5 ticks rounded to `.3g`; a title clipped to 66 px; the unit at the bottom.
- The range was rounded up to a "nice" number, not the field's own minimum and maximum.
- Each triangle took the colour of its mean value, so coarse tessellations showed star patterns
  and stripes.
- It was visible whenever the contour layer existed, and Mode 1 switched the contour on by
  default.

**Now.**
- OpenCascade's `AIS_ColorScale` (`legend.LegendOverlay`) in the top-left corner of the view:
  2D transform persistence, the top on-screen-display layer, not selectable.
- Ten bands over the field's minimum and maximum, tagged Min and Max; decimals from the band
  width; the title with its unit; Segoe UI text. It is sized to the view height, and labels are
  thinned when the bands get short.
- It appears only in contour mode. TurboDisc's VTK legend was the visual reference: top left,
  title and unit, labels on the band boundaries, Min and Max.
- The contour mesh is cut exactly along the band boundaries (`scene.band_split`, with cut points
  shared between triangles), so the surface and the scale have the same bands and colours. A
  constant field is one colour.
- Shaded geometry is the default.

**Visibility.**
- One `AIS_Shape` per body. Hidden objects are kept by id (`reference`, `result#2`) across result
  and display-mode changes.
- The tree context menu has Hide, Show, Show only, Show all and Hide all, with multi-selection.
  The property panel has a Visible check box. Hidden nodes are in italics with a faded icon.
  Multi-solid CAD gets body nodes.
- Selecting in the tree highlights in the viewer; a picked face selects its body node. Erased
  objects lose their highlight first.

**Inputs.**
- The mode (toolbar selector or Mode node) decides the inputs. Unused inputs are greyed, with
  their controls disabled, and their files kept.
- Run needs every required input to exist and be readable.

**Export.**
- STEP and BREP, of the whole result or the selected bodies (`reshape.api.export_bodies`).
- NX, through the adapter: the imported solid, or the feature tree. It runs in the background
  with a moving bar and the elapsed time; Cancel ends the NX process tree.
- The message says what was built. It names a native, editable feature tree only when the part is
  verified and its base is a sketch feature.
- NX 2506:
  - The feature tree of the Mode 1 sample is a Sketch + Extrude base and a Sketch + Extrude
    hole, within 1.8e-7 mm of the ReShape solid.
  - It is editable in NX: the base Extrude's end expression, changed from 20 to 22 mm, updates
    with 0 errors, and the volume grows by 2360.7 mm³, the profile area times 2 mm.
  - The imported-solid export is verified with 7 faces, volume and area within 4.3e-6.

**Layout.** The diagnostics panel is 140 px by default and collapsible. Tooltips on every action
and tree node. Inputs and results are fitted when they load.

**Validation.**
- 79 GUI and architecture tests, offscreen.
- The real window driven on the desktop: a Mode 3 run with its contour and a resized window, the
  tree context menu, a two-body reference with one body hidden, a Mode 2 signed-distance
  contour, and a Mode 1 run exported to NX (both kinds). Screenshots: `docs/images/gui/`.
- What the screenshots showed was fixed along the way: legend text white on white,
  star-patterned bands, a needle on a constant field, z-fighting of the STL with the result, and
  leftover highlight edges of a hidden body.

## 4. Split ring to an NX feature tree (`tests/geo_test/file.stl`)

**Report.** Mode 1 followed by the NX feature-tree export failed with
`F1 extrude: NXException: Missing section string`.

**Root causes.**
- Units. The STL is an Ansys export in metres (STL has no unit). Read as millimetres, the ring
  is 0.368 mm across, every tolerance is meaningless next to it, the result is a faceted solid,
  and NX cannot build a sketch that small. Units are never guessed, so ReShape now says so:
  `UNITS.MESH_EXTENT_SMALL` warns below 1 mm, the GUI has a "Mesh units" setting (mm, cm, m, in)
  and warns after opening such a mesh, and the NX export refuses parts below 0.01 mm with that
  message instead of an NX exception.
- Fit selection. In metres, the two walls of the ring (cylinders R120 and R130, 300 degrees)
  were taken as spheres: the simplest type within the tolerance won even though the cylinder
  fitted 1000 times closer. `fits.choose`: a richer type wins when it fits at least 10 times
  closer and the simpler one is not within a tenth of the tolerance.
- Face construction. Forced spheres also showed that a sphere band's face could be built as
  its complement (209 012 mm² for a 3394 mm² region): its seam ran through the face, and
  ShapeFix "repaired" the wrongly oriented wire into the complement. Now the seam of a
  periodic face is placed outside a region that does not wrap around its axis (`kernel.seam`),
  each face must have its region's area, the side BRepCheck finds correctly oriented is
  preferred, and the solid's total face area must equal its faces' (no complement can pass).

**Result** (NX 2506, the GUI and the API):
- Mode 1 with units m: one extrude of a C profile (arcs R120 and R130, distance 5 mm).
- NX: DATUM_CSYS, SKETCH (line, arc, line, arc), EXTRUDE; one solid, 6 faces, 32 634.02 mm³.
- Editable: the extrude distance changed from 5 to 7 mm updates with 0 errors to
  45 687.63 mm³ (7/5 of the volume).
- Against the STL: vertices within 1.1e-5 mm, volume within 1.0e-5.
- `tests/reshape/recon/test_split_ring.py` keeps the exact STL (sha256-pinned) as a regression
  case, including the forced-sphere faces and an NX build when NX is installed.

## 5. Segmentation: one face per surface

**Request.** Reconstructed parts were split into many small faces. A continuously varying normal
or curvature must not make a new face, and tolerances are not to be raised to hide it.

**Literature** (the methods used below; standard references, details not re-checked against the
papers). Primitive-driven region growing and the reverse-engineering pipeline: Várady, Martin and
Cox 1997 (CAD 29); classify a whole smooth region before splitting it: Benkő and Várady 2004
(CAD 36); boundary reassignment as in variational shape approximation: Cohen-Steiner, Alliez and
Desbrun 2004, with primitives Wu and Kobbelt 2005; geometric fitting of quadrics and tori:
Lukács, Martin and Marshall 1998; B-spline fitting with fairness and adaptive knots: Weiss,
Andor, Renner and Várady 2002.

**Root causes** (measured on the benchmark parts):
1. *False creases on tightly curved strips.* A coarse tessellation of an aerofoil's leading
   edge has facet angles of 17–40 degrees inside one smooth face. The edge classifier marks
   them sharp (251 edges inside the two B-spline faces of `aerofoil_000`), and their angles
   overlap those of the real edges (from 17 degrees), so no angle threshold separates them.
2. *The B-spline of a smooth group lost to analytic tiling.* Those groups fit one B-spline
   within 0.012 mm (RMS 0.001 mm), but a group was split into analytic regions whenever the split
   had fewer than 8 pieces: 54 and 49 cylinders, planes and tori, each fitting only up to the
   tolerance, plus 120 s of fitting to the deadline.
3. *The facet test could not accept a good spline.* Cut open along the false creases, the
   spline folded (facets 0.29 mm off). Its allowance used the spline's own curvature (where the
   fit is smooth, the allowance shrinks) and a global cap (0.035 mm) below the real chord error
   of those strips (0.048 mm; the estimate leaves out facet angles above 15 degrees).
4. *Fits weighted by vertex count.* A fillet band, finely tessellated, tilts the coarse plane
   it touches (`shaft_001`: fitted at z = 18.971 for a face at 18.984). The plane then fails to
   merge with its other half, and the fillet keeps only part of its surface.
5. *Merging tried only the two regions' own types.* A fillet torus cut at its facets is a row
   of planes and spheres; only a torus fits their union.
6. *Construction at tangent edges.* Gauss–Newton points between a fillet and its plane
   scattered by ±0.012 mm (fitted surfaces cross in two circles 0.1 mm apart, or miss), and
   exact interpolation through a zigzag boundary made loops. ShapeFix built torus bands as their
   complement and kept a hole wire of a B-spline face turning the outer wire's way.

**Changes** (`recon.segment`, `recon.partition`, `recon.regions`, `recon.fits`,
`recon.freeform`, `kernel.tangency`, `kernel.buildface`, `kernel.seam`):
- A group that one B-spline fits is split into analytic regions only if every region fits like
  a primitive of the part: area-weighted median distance within a tenth of the tolerance (an
  exact CAD tessellation) or within 1.5 times the spline's own median (the noise of a scanned
  mesh). A patch grown on a freeform surface has its distances spread up to the tolerance; it
  stops the split, and the group becomes the B-spline. A seed region that fits only up to the
  tolerance first gets its type chosen again on the grown region (a seed on a torus takes the
  cylinder of its tube), and primitive-like seed regions come before larger ones.
- B-splines: fitted without slits first (the creases only when the region needs to be opened),
  with the facets' centroids and edge midpoints as data at weight 0.3 (holding the surface
  where long triangles leave it free), and judged by the facets' own chordal bound.
- Each facet's chordal bound comes from its own adjacencies up to 60 degrees
  (`d_perp * angle / 8`), not only from the global 15-degree estimate.
- Planes are fitted area-weighted (each vertex a third of its triangles' area).
- Merging across groups chooses the union's type among all primitives (not only the two
  regions' own), repeats until nothing merges, and across a crease above 60 degrees takes only
  the larger region's own type. Boundary triangles then move to the neighbouring surface they
  lie on when it is at least twice as close, and the regions are refitted (`recon.partition`).
- Edges between tangent surfaces are the curve where the surfaces are parallel (the extremum of
  their signed distance), started from the mesh vertex; points that step back along an edge are
  dropped before interpolation. A torus band between two iso-v circles is made from its
  parameter range. A face is also tried with its inner wires reversed.
- Rejected on measurement: a facet-normal test for planes (it split noisy planes: 4 extra
  segments and 3 spurious B-splines on a noisy cover plate) and a trimmed least-squares refit
  (trimming by the median fails when the fine band holds most of the vertices).

**Segmentation against ground truth** (`benchmarks/scripts/run_segmentation_bench.py`; 48
synthetic parts, 4 per family, with 636 CAD faces; each tessellated by the kernel with its exact
face labels, at a fine, a coarse and a noisy tessellation (fine plus noise along the normals,
sigma 5 µm); the regions Mode 1 builds faces from at the standard tier; 1.1 vs 1.2; summaries
`benchmarks/manifests/segmentation12_*.json`):

| mesh | regions | extra segments | over-segmented faces | accuracy | IoU | type accuracy | time |
|---|---|---|---|---|---|---|---|
| fine | 1083 → 697 | 484 → 99 | 18 → 11 | 0.936 → 0.972 | 0.915 → 0.935 | 0.896 → 0.930 | 831 → 386 s |
| coarse | 930 → 742 | 334 → 147 | 29 → 26 | 0.920 → 0.966 | 0.903 → 0.927 | 0.851 → 0.856 | 465 → 217 s |
| noisy | 1246 → 595 | 689 → 41 | 30 → 8 | 0.884 → 0.960 | 0.857 → 0.902 | 0.825 → 0.887 | 1102 → 546 s |

- By family: aerofoil 281 → 84 regions for 16 faces (fine), 152 → 25 (coarse), 380 → 27
  (noisy); bracket 207 → 52 for 76 (fine); shaft 95 → 65 for 64; bspline_solid 155 → 54 for 26
  (noisy). Exact face count on 33 meshes of 48 (fine; 1.1: 32). Peak working set 218 → 217 MB.
- Merged faces rose slightly (37 → 39 fine, 79 → 82 noisy). Four meshes are worse by more than
  0.02 in accuracy: the fillet loop of `block_fillets_001` is merged (7 → 6 regions for 10
  faces, all three meshes), and `aerofoil_001` (fine, 75 → 64 regions, accuracy 0.31 → 0.28)
  stays fragmented: its main group is a tube over both blade faces (a leading or trailing edge
  not found), which cannot be parametrised without cuts, and its 146 creases as cuts fold the
  spline.
- Remaining over-segmentation is mostly bracket fillets absorbed into planes (52 regions for 76
  faces: merged, not extra) and B-spline solids split where a freeform face meets a plane at a
  shallow angle.

**Mode 1 CAD reconstruction** (`run_mode1_p7.py`, the 24 dev/val parts at the standard tier,
1.1 vs 1.2, rows `data/benchmarks/experiments/phase7/v11b_*` and `v12t_*`):

| | 1.1 | 1.2 |
|---|---|---|
| success / inconclusive / failed | 21 / 3 / 0 | 22 / 2 / 0 |
| analytic / analytic + B-spline / faceted | 15 / 6 / 3 | 16 / 6 / 2 |
| valid (S1 and S3) | 24 | 24 |
| faces / edges / vertices (original: 301 / 657 / 427) | 56 286 / 87 242 / 31 027 | 30 427 / 47 213 / 16 857 |
| true error to the original, successes: median / worst | 0.0050 / 0.0380 mm | 0.0050 / 0.0380 mm |
| RMS error, median | 0.00019 mm | 0.00022 mm |
| tangent (G1/G2) edges kept, non-faceted parts | 73 of 89 | 86 of 95 |
| largest G0 gap at an edge | 5.0e-3 mm | 5.0e-3 mm |
| wall time: median / total | 22 / 862 s | 41 / 1309 s |
| peak working set | 869 MB | 867 MB |

- `shaft_001`: faceted (25 865 faces) → analytic, its 18 faces with the original types.
  `bspline_solid_002`: 19 → 7 faces (the original count), error 0.024 → 0.009 mm.
- The benchmark found three defects of the new code, fixed before these numbers: cone bands
  taken as spheres (`disk_000`, `disk_002`), a spline smoothed over a real trailing edge
  (`aerofoil_000`, 0.057 mm), and a folded analytic solid (`block_fillets_005`). Two guards came
  out of it: the analytic solid must lie within 4 fit tolerances plus the facet cap of the mesh,
  and must be one solid with its outside out (S3); else the faceted solid, with the reason.
- Time: the tangent-edge corrector, the spline fitted twice (with and without slits) and the
  guards cost time; both runs shared the machine with other benchmarks.

## 6. Segmentation view in the GUI

- Run > Inspect segmentation (F6) computes, in a worker process, the regions Mode 1 builds faces
  from at the project's tier (`api.mesh_segmentation`, the same `recon.regions` as the
  reconstruction), before any CAD is built.
- Each region is one object in its own colour, listed under the mesh in the project tree
  (`R7: Cone`). Hide, Show and Show only work per region; a region picked in the view or the
  tree shows its surface type, triangles, area and fitting error (largest and RMS distance of its
  vertices). The Segmentation node lists every region with the same values.
- View > Segmentation switches the feature edges (sharp edges found by the classifier), the
  region boundaries and the face boundaries of the reconstructed result, drawn over the regions
  for comparison. A segmentation of another mesh, unit or tier is dropped.
- Checked on the real display (shaft_001: its 18 regions; the result's face boundaries lie on
  them): `docs/images/gui/segmentation_regions.png`, `segmentation_vs_cad.png`.

![Segmentation of shaft_001](../images/gui/segmentation_regions.png)

## 7. Industrial cases: NASA Energy Efficient Engine (EEE) geometry

**Sources** (public NASA data; verified 2026-12-16; the files are kept outside the repository in
`data/external/nasa_eee/original`, with SHA-256 checksums in `benchmarks/scripts/run_nasa_eee.py`,
which fetches only the needed members over HTTP range requests):
- NTRS 20150003286, *Geometry and Simulation Results for a Gas Turbine Representative of the
  Energy Efficient Engine (EEE)*: the archive `20150003286_data.zip` (1 963 401 529 bytes, 210
  entries) holds `HPT/hpt_stator1.igs`, `hpt_stator2.igs` and `LPT/lpt_stator1.igs` to
  `lpt_stator5.igs`, with rotors, hub and case curves, compressor and fan, grids and results.
- data.nasa.gov, *Geometry, Grid and Boundary Condition Data for EEE Combustor and Turbine*:
  `EEE_Files.zip` (380 424 020 bytes) holds `CAD_files/` (combustor and HPT), GE reports and
  grids. Its README: the combustor is a 12-degree sector with one pilot and one main cup; the
  HPT grids model no cooling holes.

**What the files contain** (OpenCascade 7.9 reader; renders in
`data/external/nasa_eee/screenshots`):
- Every stator and vane file is the aerodynamic surface of one airfoil only: one B-spline surface
  (plus 5 B-spline curves), open at hub and tip. There is no solid, platform, fillet, cooling hole
  or internal passage. The NTRS files are NASA-IGES-NURBS-only translations (NASA Ames NIGES 3.2,
  1996) of IBM Professional CADAM data in inches; OpenCascade converts them to millimetres (HPT
  stator 1 spans radius 322.9–366.3 mm). `hpt_stage1_vane.igs` of data.nasa.gov is identical to
  `hpt_stator1.igs`; `hpt_stage2_vane.IGS` is two trimmed B-spline faces, open.
- Hub and case files are single meridional curves; `hpt.IGS` is wireframe (116 curves); `hpt.STL`
  is an open mesh of 20 081 triangles.
- `combustor.STEP` is the only complete solid: valid, closed, 441 faces (186 B-spline, 92 cone,
  80 cylinder, 62 plane, 21 torus; 18 tori and 3 surfaces of revolution as read back from the
  reference STEP), 1353 edges, 2.39e6 mm³, with swirler slots, cups and thin channels.
  `combustor.IGS` holds the same 441 faces unsewn.
- The end loops of the HPT airfoils are exactly planar; those of the LPT airfoils lie on the
  curved flowpath, 0.025–0.31 mm out of plane.

**Search for complete NGVs** (with platforms, fillets and cooling): none publicly downloadable
in CAD form was found. NASA C3X and E3 NGV reports and TATEF2 publications give geometry as
coordinates and tables; GrabCAD needs an account; a CGTrader blade with cooling holes is paid; a
MyMiniFactory NGV is STL for printing only.

**Benchmark models** (`run_nasa_eee.py`; originals unchanged):
- `combustor`: the original solid.
- `hpt_vane1`, `hpt_vane2`, `lpt_vane5`: the original airfoil surface closed by its hub and tip
  sections (planes for the HPT vanes, filling surfaces spanning the LPT loops), sewn into a
  solid. Mode 1 needs a closed mesh; the airfoil surface itself is not modified.
- Meshes at three resolutions per model: linear deflection 5e-5, 2e-4 and 1e-3 of the
  bounding-box diagonal, angular 0.2, 0.35 and 0.6 rad (combustor: 264 108 / 68 590 / 16 256
  triangles; HPT vane 1: 152 860 / 25 404 / 4696).

**Results** (Mode 1, standard tier, design intent on; `benchmarks/manifests/nasa_eee_v12.json`;
run while the last 1.2 fixes landed; HPT vane 1 medium and LPT vane 5 coarse rerun on the final
code: the same results, 53 and 799 regions without a surface fit):

| model | mesh | triangles | result | faces (original) | max / RMS error to the original | time | peak |
|---|---|---|---|---|---|---|---|
| combustor | fine | 264 108 | over the 30 min case limit (pipeline 1067 s: reconstruct 376, validate 93, STEP/BREP 598) | – (441) | – | > 1800 s | 5.9 GB |
| combustor | medium | 68 590 | faceted, valid | 66 435 (441) | 0.143 / 0.025 mm | 316 s | 1.8 GB |
| combustor | coarse | 16 256 | faceted, valid | 14 821 (441) | 0.434 / 0.111 mm | 164 s | 1.2 GB |
| HPT vane 1 | fine | 152 860 | over the case limit | – (3) | – | > 1800 s | – |
| HPT vane 1 | medium | 25 404 | faceted, valid | 25 053 (3) | 0.018 / 0.003 mm | 229 s | 0.7 GB |
| HPT vane 1 | coarse | 4 696 | faceted, valid | 4579 (3) | 0.098 / 0.018 mm | 132 s | 0.4 GB |
| HPT vane 2 | fine | 130 952 | over the case limit | – (3) | – | > 1800 s | – |
| HPT vane 2 | medium | 25 576 | faceted, valid | 25 228 (3) | 0.022 / 0.004 mm | 187 s | 0.7 GB |
| HPT vane 2 | coarse | 5 208 | faceted, valid | 5087 (3) | 0.104 / 0.022 mm | 120 s | 0.4 GB |
| LPT vane 5 | fine | 77 024 | faceted, valid | 76 915 (3) | 0.053 / 0.011 mm | 345 s | 1.9 GB |
| LPT vane 5 | medium | 33 642 | faceted, valid | 33 642 (3) | 0.084 / 0.013 mm | 226 s | 0.9 GB |
| LPT vane 5 | coarse | 7 862 | faceted, valid | 7862 (3) | 0.248 / 0.061 mm | 140 s | 0.4 GB |

No industrial case is reconstructed with analytic or B-spline faces: every result is the valid
faceted solid (inconclusive, as designed). No feature graph is inferred from a faceted solid,
so the native NX feature tree is not applicable here. Failures found:
- **Segmentation, edge classification.** On the combustor (medium mesh) the classifier cuts
  7499 mesh edges inside true faces (median dihedral 24 degrees: small fillets and cylinders
  at a coarse angular deflection), splitting 83 of the 441 faces; 652 groups, 268 of them single
  triangles (coarse: 1523 groups).
- **Segmentation, time.** With hundreds of groups the 120 s deadline passes (combustor,
  LPT vane 5), and every group not reached stays without a surface: 664 and 1507 freeform
  regions on the combustor; one such region makes the whole result faceted.
- **Freeform fitting, topology.** Each airfoil is one B-spline face around the blade. Its
  group is a tube (two boundary loops), and false creases on the leading and trailing edges
  (1143 on HPT vane 1, median 19.9 degrees) cut two-triangle islands out of it (Euler
  characteristic -2). The B-spline fit parametrises a disk only, so the airfoil gets no
  surface, and its analytic tiling leaves 45-192 freeform regions.
- **B-Rep assembly.** Not reached: the fallback happens before it.
- **Scale.** The fine meshes exceed the 30-minute case limit; on the 264 108-triangle combustor
  most of the time is the faceted solid's STEP and BREP export (598 s) and the peak is 5.9 GB.

**Prototype, not adopted.** Cutting a tube open along the shortest edge path between its two
loops, and absorbing islands of up to 4 triangles behind creases of at most 35 degrees, makes
HPT vane 1 (medium) an analytic-and-B-spline solid: 2 planes and the airfoil as one wrapped
B-spline split into twin faces (4 faces), 0.021 mm from the mesh, in 199 s. It leaves the Mode 1
benchmark unchanged, but on the segmentation benchmark accuracy falls (fine 0.972 → 0.945,
noisy 0.960 → 0.928) and merged faces rise (noisy 82 → 153): a cylinder band with its fillets is
a tube too, and its spline beats the primitives on noisy meshes. Next step: open a tube only
when no split into primitives exists, and take islands only where the classifier's crease is
false (not merely shallow).

**Regression use.** `python benchmarks/scripts/run_nasa_eee.py --fetch --run --nx --tag <tag>`
rebuilds the models from the verified originals and reruns the 12 cases; the originals are never
modified.
