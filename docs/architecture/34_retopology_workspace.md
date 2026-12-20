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

### 4.1 Data model (`reshape.retopo.network`, OCC-free)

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
- Non-manifold or self-intersecting input meshes: detected at import (report 33 item 36) and
  reported; the workspace does not repair meshes.
