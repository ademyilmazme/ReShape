# 34. Interactive Retopology workspace: design and roadmap (2026-12-20)

Report 33 audited Analysis Situs (AS) and ranked improvements to ReShape's existing modes and CAD
repair workspace. It did not plan a workspace for the step before CAD: reshaping the mesh's
segmentation into the patches a designer wants, by hand where the automatic segmentation is
wrong or not what is wanted. This report adds that workspace to the roadmap. Nothing of it is
implemented yet.

## 1. Purpose

Mode 1 segments a mesh automatically and reconstructs one B-Rep from it. Where the result is
fragmented, a region is mis-typed, or the designer wants different patch boundaries (a blade split
at its leading edge, a fillet band kept as one patch), the user today can only edit the finished
B-Rep (report 31). The Retopology workspace lets the user work on the mesh and its patch layout
before and between reconstructions:

1. **Edit the automatic segmentation**: start from Mode 1's regions, merge, split, reassign
   triangles, lock what is right.
2. **Draw boundary curves directly on the mesh**: picked points joined by curves that lie on the
   mesh.
3. **Split and merge mesh regions** along drawn curves or existing boundaries.
4. **Define surface patches interactively**: per region the surface kind (automatic, plane,
   cylinder, cone, sphere, torus, B-spline, closed tube) and its parameters.
5. **Maintain shared boundary curves between patches**: one curve per boundary, used by both
   patches.
6. **Reconstruct selected regions independently**: refit only what changed.
7. **Sew the reconstructed surfaces into CAD solids**, validated as every ReShape result is.

General-purpose and standalone: no geometry-specific workarounds, no new runtime dependency
(numpy, scipy, pythonocc, PySide6 as today).

## 2. What Analysis Situs does (technical reference, report 33 sections 5 and 9)

- **Workflow** (`cmdRE`, `asiEngine_RE`): the user draws contours on the mesh
  (`re-define-contour`; points pulled onto the mesh by `asiAlgo_MeshProjectLine`, recursive midpoint
  projection), turns them into a wireframe of vertices, edges and patches with oriented coedges
  (`re-contour-to-wire`; the hierarchical oriented graph of Slyadnev and Turlapov 2019, Fig. 4),
  fits each edge polyline as a curve (`re-build-contour-lines`, `re-fair-contour-lines`), fills each
  4-sided cell with a Coons patch and optionally approximates the mesh nodes inside with the
  boundary poles pinned (`re-build-patches`, `asiEngine_BuildPatchFunc`), aligns poles across joints
  at valence-4 vertices for approximate G1 (`re-smoothen-edges`, `asiEngine_PatchJointAdaptor`), and
  checks deviations (`re-check-deviation`).
- **What to take**: the data model (vertices, edges with one curve each, patches as loops of
  oriented coedges, so a boundary curve is shared by construction); drawing curves on the mesh;
  per-patch reconstruction driven by the shared boundary curves; the deviation check as part of the
  loop.
- **What not to take** (report 33): AS has no automatic segmentation (its only region operator,
  `poly_Mesh::GrowRegion`, floods without a geometric criterion); its patches are 4-sided and
  natural-bounded only; the mesh data between the curves is fitted with soft, overwritten "pinned"
  poles and without tolerance control; G1 across joints is approximate (per-pole ratios);
  `MeshProjectLine` drops to absolute thresholds; Mobius' mesh operators lack fold-over checks and
  reprojection. ReShape keeps its own tolerance-driven fitting and measured acceptance.

## 3. What ReShape already has

| need | existing ReShape part |
|---|---|
| automatic segmentation | Mode 1: `recon/segment.py`, `recon/topology.py`, `recon/regions.py`, `recon/partition.py`, `recon/creases.py` |
| mesh adjacency and queries | `recon/meshgraph.py`, `recon/meshctx.py`, `mesh/spatial.py` |
| region fitting | `recon/fits.py` (analytic), `recon/freeform.py`, `recon/tube.py`, `recon/sections.py`, `recon/groupspline.py` (B-spline, closed tubes) |
| constrained boundaries | `morph/solve.lexlsq` (hard constraints), the edge-first morph (`morph/faces.py`), the shared-seam work for blades (report 33 item 28) |
| B-Rep assembly | `kernel/arrangement*.py` (edges from surface intersections, blends), `kernel/build.py`, sewing and checks (`kernel/edit_ops.finish`, `kernel/checks.py`) |
| interactive 3D workspace | the CAD repair workspace (`reshape_gui/repair.py`, `editview.py`, `viewer.py`): picking with view rays, selection, previews in worker processes, versions with undo/redo |
| validation | Check Geometry (`edit/check.py`): validity, closure, tolerances, self-intersection, deviation from the mesh |

## 4. Design

### 4.1 Data model (`reshape.recon.network`, OCC-free)

- **Mesh**: the input triangles (read-only), with `MeshCtx`.
- **Region**: a set of triangles with an id, a lock flag and a surface specification (kind,
  parameters, tolerance, closure).
- **Vertex**: a point on the mesh (triangle id and barycentric coordinates) where boundaries meet.
- **Curve**: a polyline on the mesh between two vertices (each point a triangle id and barycentric
  coordinates) and its fitted B-spline (or line, circle) with its measured deviation; a curve
  bounds at most two regions.
- **Patch boundary**: per region, loops of oriented curve uses (as AS's coedges); a curve used by
  two regions appears once in each with opposite orientations, so neighbours share it by
  construction.
- **Versions**: the network as JSON plus the reconstructed BREP per version, undo and redo as in
  the repair workspace.

Invariants checked after every operation: every triangle in exactly one region; region boundaries
equal to the curve loops; curve endpoints at vertices; loops closed and consistently oriented.

### 4.2 Operations (`reshape.retopo.edit`)

- **Import** Mode 1's segmentation as the initial network (regions from `segment`, curves from the
  region boundaries, vertices where three regions meet or a boundary turns sharply).
- **Region editing**: merge adjacent regions (their shared curves disappear, end vertices of valence
  two dissolve); split a region along a drawn curve (the triangles cut along the curve, the curve's
  points inserted as mesh vertices of the working mesh, never moving the input's); reassign
  triangles by brush (connected, the boundary curves recomputed); grow or shrink a region by a
  geometric criterion (normal or curvature deviation from the region's fit: the criterion AS lacks).
- **Curves on the mesh**: two picked points (view rays intersected with the mesh) joined by the
  shortest path on the mesh's surface (a geodesic on the edge graph refined across triangles), by a
  plane section (the exact slice as `recon/sections.slice_loop` computes), or snapped to a crease or
  existing boundary; the polyline then fitted as a curve with its ends held exactly (report 33 item
  19, constrained least squares).
- **Patch specification**: the kind per region, or Auto (Mode 1's model selection); tolerance; for
  a B-spline the closure and smoothness.

### 4.3 Reconstruction (`reshape.retopo.fit`)

- Each region is fitted independently (worker process), its boundary curves held: the curve fitted
  once from the polylines of both sides' data, then each neighbouring patch fitted with its boundary
  constrained to the curve (hard constraints, `lexlsq`), so the seam gap is zero by construction (the
  approach of report 33 item 28, generalised from two blade sides to any curve network).
- Analytic patches: the fit of the region's data; the boundary curve then becomes the intersection
  of the two neighbouring surfaces where both are analytic (exact edges, as Mode 1's arrangement
  builds them), else the fitted curve projected on the analytic surface within the tolerance.
- Only regions whose triangles, boundary curves or specification changed since the last version
  are refitted; results are cached per region by a hash of its inputs.
- Every patch is accepted by the same measured tests as Mode 1 (vertex and facet distances,
  boundary distance, fold test); a patch that fails is reported with its region, not hidden.

### 4.4 Solid assembly (`reshape.kernel.retopo_build`, OCC)

- Edges from the shared curves (one edge per curve, its vertices from the network's vertices),
  faces bounded by their loops (parameter curves by projection, measured same-parameter
  tolerances), sewing at the measured gaps (never a wide default), then `finish` and Check Geometry
  (validity, closure, tolerances, self-intersection, deviation from the input mesh).
- A partial result (some regions unfitted) is reported as such; no faceted filler is silently
  mixed into a "complete" solid (the report 27 rule for mixed solids).
- The assembled solid opens in the CAD repair workspace for B-Rep-level edits.

### 4.5 GUI (`reshape_gui/retopo.py`)

A third workspace beside the run view and Repair & Edit: the mesh coloured by region, boundary
curves and vertices drawn over it; tools for merge, split along a curve, brush, draw curve
(click points, live path preview), snap, lock; a patch panel (kind, tolerance, closure); Refit
selected, Refit changed, Assemble; per-region deviation colours after a fit. Picking reuses the
view-ray mechanism of the repair workspace (`V3d_View.ConvertWithProj`, intersections in the
library). All fitting and assembly run in worker processes, cancellable.

## 5. Roadmap

| phase | content | done when | estimate |
|---|---|---|---|
| RT0 | data model, invariants, JSON versions; import of Mode 1's segmentation | a Mode 1 case round-trips network to solid without change | 1-2 days |
| RT1 | region editing (merge, split by existing boundary, brush, grow by criterion), GUI view of regions | merge and split on 3 cases keep the invariants; offscreen GUI test | 2-3 days |
| RT2 | curves on the mesh (two-point geodesic, plane section, snap), constrained curve fit (report 33 item 19) | curves lie on the mesh within the facet sag; ends exact | 2-3 days |
| RT3 | patch specification and independent refit with caching | refitting one region leaves the others' results bit-identical | 2 days |
| RT4 | shared boundary curves held by both neighbours (hard constraints) | seam gap zero by construction on a blade split at its leading edge and on a filleted part | 3-4 days |
| RT5 | assembly, sewing at measured gaps, Check Geometry, hand-over to the repair workspace | valid closed solids on 5 cases incl. a blade and a mechanical part; deviation within 0.10 mm | 3 days |
| RT6 | GUI tools for curves and patches, previews, undo/redo, documentation | user guide section; panel tests | 2-3 days |

Order: after the report 33 items in progress (shared seam fitting, item 28, is RT4's core; the
constrained curve fit, item 19, is RT2's). Validation is targeted per phase (3-5 representative
cases); a full benchmark only at the release that ships the workspace.

## 6. Risks

- Curves drawn on coarse faceted meshes lie on chords: curve fits must count the facet sag as Mode
  1's facet test does, or seams inherit it (the cause found for LPT vane 5's seam, report 33).
- Very large meshes (10^5-10^6 triangles): region editing must stay interactive (vectorised NumPy on
  `MeshCtx`, incremental boundary updates), fitting stays in workers.
- Faulty input meshes: a session starts only from a closed, consistently oriented mesh. One that
  crosses itself, or whose corners touch at a point, is accepted without a word: it is the solid
  built from it that is examined (section 7), and the workspace does not repair meshes.

## 7. Implementation (1.4 development)

The workspace was built on this design with three deliberate simplifications, each keeping one
pipeline rather than two:

- **Curves are derived, not stored.** The state the user edits is the region label of every
  triangle, the extra topology vertices (mesh vertex ids on region boundaries), the surface asked
  for per region and the continuity asked for per neighbouring pair
  (`reshape.recon.network.Network`). Boundary curves are computed from it: the mesh edges between
  two regions, chained and split at junctions (where three or more regions meet) and at the user's
  vertices. Two neighbouring patches therefore share every boundary curve by construction, and no
  edit can leave a curve that bounds nothing or a loop that does not close. `check` lists any
  broken invariant (a region in several pieces, a spec or continuity naming a missing region or
  pair, a vertex off the boundaries); an edit that would break one is refused with the reason.
- **Curves drawn on the mesh are projected exactly, and the mesh is refined along them.** Each
  segment between two clicks is the section of the mesh by the plane through the segment that
  holds the surface's mean normal at its ends (the projection Analysis Situs'
  `asiAlgo_MeshProjectLine` makes; the normal at either end, or the edge path that follows the
  segment, where that plane misses an end), walked through the region's triangles, wrapping round
  an edge when it must. The clicks become mesh vertices, the crossed edges are split at the
  section and the triangles re-made (orientation kept, the mesh closed and conforming), so the
  curve is a chain of mesh edges and the region is split exactly where it was drawn, also on
  coarse CAD tessellations without interior vertices (`reshape/retopo/cut.py`). Points are
  inserted on the input's triangles: the surface does not change. New vertices and triangles are
  appended and untouched triangles keep their indices, so the network stays a labelling of the
  mesh and every untouched region keeps its cached fit (fits are keyed by the region's own
  triangles and coordinates, not by the whole mesh); the two regions at the ends of a splitting
  curve gain a boundary vertex and are refitted. The reconstruction gives each curve its exact
  geometry (an intersection of the two surfaces, or a curve fitted to both sides).
- **The solid is built by Mode 1's own builder.** The patches are fitted by Mode 1's fitters and
  acceptance tests and assembled by `kernel.arrangement.arrangement_solid` with Mode 1's
  tolerances, joint adjustment, repairs, demotion and checks, with the user's labels and surface
  choices in place of the automatic ones. An untouched network therefore reproduces Mode 1's
  result (exceptions: 7.2 and 7.4), and every check Mode 1 makes of its solid (validity, closure,
  one solid, self-intersection, distance to the mesh) applies to a hand-made one. A solid that
  crosses itself is still returned, for the user to see where: `checks.self_intersection` is
  `fail`, the regions of the crossing faces are named, and the report goes with the exported file.
  That file is read back and compared with the solid, as in a Mode 1 run.
- **A repair changes only what the user left to the build.** Where a face cannot be built, Mode 1
  gives its region to the neighbours, refits it, or fits one B-spline to it and a neighbour
  (`recon.repair.Repair`). The workspace uses the same repair for regions whose surface is
  automatic and that are not locked (`retopo.build.Allowed`); any other becomes facets. The network
  stays as the user drew it, and `changed_regions` says which regions became part of others.

Module map:

| module | content |
|---|---|
| `reshape/recon/network.py` | `Network`, `PatchSpec`, derived curves, junctions, `check`, `History` (undo/redo), versions as `.npz` + `.json` |
| `reshape/retopo/edit.py` | import of Mode 1's segmentation; merge, split along a path, brush (assign triangles), add/move/remove vertices, surface and continuity choices |
| `reshape/retopo/curves.py` | picking with a view ray, paths on the mesh's edges, smoothed display curves |
| `reshape/retopo/cut.py` | curves projected exactly: clicks inserted, the mesh cut along plane sections between them |
| `reshape/retopo/fit.py` | per-region fits with Mode 1's fitters, cached by the region's content |
| `reshape/retopo/build.py` | the solid through `recon.reconstruct.checked_solid` with the repairs allowed, G1 along chosen curves, the solid checks, per-curve G0 gap and G1 angle, deviation of every mesh vertex |
| `reshape/retopo/facade.py` | `reshape.api.retopo`: in-memory edits for the GUI, file-based start/fit/build/export for worker processes; the report of a build beside the solid and the exported file |
| `reshape_gui/retopo.py`, `retopoview.py` | the panel and session; the network drawn in the viewport |

Interactivity: edits, picks and paths run in the GUI process (array operations; the edge table is
cached per mesh, junctions and region connectivity are vectorised: the full view of a
70 000-triangle mesh is recomputed in about 0.3 s), and the viewport rebuilds only the regions an
edit changed. Segmentation, fitting, assembly and STEP export run in worker processes, as in the
repair workspace.

### 7.1 Tolerances and the automatic start

A network's `tol_mm` is the target, as a Mode 1 run's (0.10 mm by default); the fit tolerance
(the surface budget, half the target) and the sewing tolerance (a tenth) derive from it as
`pipeline.mode1` derives them. A session starts from `recon.regions.find_regions` at exactly
those tolerances and from `recon.sortout.sort_out`, which takes regions apart that are no faces of
the part, so its regions are those Mode 1 assembles, every region is **Automatic**, and the
session's fit cache is seeded with Mode 1's own fits: an untouched region is not refitted. (A first
version stored Mode 1's kinds as forced kinds; forced-kind
fitting accepts only that kind and is stricter, and refused 4 of the 41 regions Mode 1 had
accepted on an ABC part. Automatic plus seeding reproduces Mode 1's fits: 0 refused.)

### 7.2 Continuity

G0 holds by construction: two patches share the edges of their common curve (Mode 1's
arrangement builds them from the two surfaces). G1 is measured on every curve of the solid (the
largest normal angle across its edges) and enforced where it is asked for (G1) or appropriate
(Automatic over tangent mesh edges) when one side is a B-spline patch: that patch is refitted
with tangency rows to its neighbour's normals along the curve, and the refit is kept only if
Mode 1's acceptance still passes. A fillet forced to a B-spline: 1.72 degrees on the solid before,
0.06 after, gap 0.009 mm. Between two analytic surfaces tangency is Mode 1's (constructed
blends) and only measured; closed tubes and split twins are not refitted (reported per curve).
An untouched network therefore gives Mode 1's faces and surfaces except B-spline patches beside
tangent boundaries, which may be refitted for G1 within the tolerance (and except where Mode 1
takes its second division of the mesh, 7.4).

### 7.3 Results (targeted checks, 0.10 mm)

| mesh | regions | untouched build | after a split |
|---|---|---|---|
| synth block features (coarse) | 9 | complete, valid, closed, 9 faces, max deviation 0.0025 mm | the same |
| ABC 2532 (coarse) | 14 | complete, valid, closed, 14 faces, 0.0024 mm | the same |
| synth block fillets (coarse) | 10 | complete, valid, closed, 10 faces, 0.0023 mm | the same |
| NASA HPT vane 1 (coarse) | 3 | complete, valid, closed, 3 faces (closed tube + caps), 0.026 mm | complete, valid, closed, 5 faces, 0.050 mm |
| ABC 920 (coarse) | 28 | complete, valid, closed, 28 faces, the largest edge gap 0.0001 mm, both as Mode 1 | - |
| ABC 302 (coarse) | 32 | partial: regions 12 and 15 become facets, 158 faces, the largest edge gap 0.023 mm, all as Mode 1 | - |
| block with a rounded edge, noise 0.006 mm | 8 | complete, valid, closed, 7 faces: region 7 becomes part of region 6; edge gap 0.020 mm, both as Mode 1 | - |

The first four rows were measured with the first version, in which ABC 302 and 920 gave no solid; the
last three with the joint adjustment and the repairs of a build.

The GUI's end-to-end test (`tests/gui/test_retopo.py`: open, select by view ray, merge, undo,
redo, draw and split, build, deviation, close) passes; the box is rebuilt within 0.10 mm.
Interactive cost on SimJEB 148 (102 032 triangles, 3 549 regions): an edit 2-130 ms, the full
view 0.18 s, a pick 21 ms, a path inside a region 5 ms; a three-click curve projected across the
25 067-triangle tube of HPT vane 1 medium 0.6 s (282 curve vertices, 392 triangles added);
deviation preview about 2 s per 10^5 vertices (exact distances 5-19 s). A session's start seeds
its fit cache with Mode 1's fits and marks it, so no later fit runs the segmentation again (a
first version re-ran it on the first build after an edit).

### 7.4 Limits

- **A split along one surface stays one face.** When both sides of a split are fitted by the same
  surface (a plane split in two), the arrangement has no edge between coincident surfaces and the
  solid keeps one face (the checks above: the face counts after splitting a plane are unchanged).
  This is the geometrically right CAD; to split a face for other reasons use Split Face in the
  repair workspace on the built solid.
- Where Mode 1's first division of the mesh does not give a complete solid, Mode 1 makes a second
  one from it (`recon.selection`) and keeps the better solid (the coarse synthetic aerofoil: 365
  faces against 371). The workspace does not: a build must not replace the regions the user sees,
  and it would cost a whole Mode 1 run again. It names the regions without a sound face, so that
  they can be merged, split or given another surface.
- The self-intersection check costs about 1 s on a block with a pocket and 107 s on ABC 302 coarse
  (158 faces, 22 of them curved; the assembly takes 22 s), as in a Mode 1 run.
- A drawn curve is a chain of plane sections between the clicks (bends at the clicks); there is
  no smooth spline through them, and closed curves are a library feature (first click repeated),
  not yet a GUI one. The initial network has no corners where a boundary turns sharply
  (junctions only).
- G1 is enforced only on B-spline patches (the smaller of two), not on closed tubes or split
  twins; analytic-analytic tangency is measured only.
- The first build of a session whose regions were edited fits the changed regions; the
  segmentation (and so the start) costs what Mode 1's does (35-90 s on the vanes and ABC 302,
  5.6 min on SimJEB 148).
