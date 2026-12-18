# 31. CAD repair and editing workspace

Status: implemented in 1.4.0 (`reshape.edit`, `reshape.kernel.edit_*`, `reshape_gui.repair`,
`reshape_gui.editview`). User guide: [Repair and edit CAD](../user_guide.md#repair-and-edit-cad).

After a run, the user improves the generated CAD by hand before exporting it: merge faces,
remove extra edges and small faces, delete faces, stitch gaps, split faces, check the geometry.
The workspace is part of the production application (the same window, layout, API and worker
processes); there is no second pipeline.

## 1. Where the visible fragmentation comes from

The question was whether the fragmented look of reconstructed turbine airfoils comes from real
B-Rep faces or from the viewer's iso-lines. Measured on the NASA EEE vanes:

| result | faces | of which |
|---|---|---|
| 1.3 (v13v), hpt vane 1 coarse / medium / fine | 4 579 / 3 / 151 872 | planar / 1 closed B-spline + 2 planes / planar |
| 1.3 (v13v), hpt vane 2 coarse / medium / fine | 5 087 / 25 228 / 129 541 | planar |
| 1.3 (v13v), lpt vane 5 coarse / medium / fine | 7 862 / 33 642 / 76 915 | planar |
| 1.4 Mode 1 benchmark (`redesign/mode1`), all six vanes | 4 579 to 33 642 | planar |

A faceted solid (`BREP.FACETED_FALLBACK`) has one planar face per mesh triangle (coplanar ones
merged): the fragmentation is real topology. The viewer drew the face boundaries in *shaded with
edges* and, in *wireframe*, also one U and one V iso-line per curved face (the OpenCascade
default); on a faceted solid there are no iso-lines at all (planes), so what the user saw were
B-Rep edges. Iso-lines are now switched off for every CAD shape: every line drawn is an edge.

## 2. OpenCascade first

Every tool uses OpenCascade's own operator where one exists; ReShape's code only where none does.

| tool | OpenCascade | ReShape |
|---|---|---|
| Merge Faces, exact | `ShapeUpgrade_UnifySameDomain`, restricted to the selection by `KeepShapes` | - |
| Merge Faces, refit | `ShapeFix_Face` (parameter curves, seam of a closed surface) with a shared `ShapeBuild_ReShape` context, `BRepBuilderAPI_Sewing`, `ShapeFix_Shape` | the surface: Mode 1's own fitters (`recon.fits.choose`; `recon.groupspline.tube_fit` / `freeform_fit`) with Mode 1's acceptance tests |
| Remove Extra Edges | `UnifySameDomain` (edges on one curve, faces on one surface); `GeomAPI_PointsToBSpline` for a run of edges, `ShapeFix_Shape` | finding the runs (`edit.select.edge_chains`) |
| Remove Small Faces | `BRepAlgoAPI_Defeaturing` | detection by width `2 area / perimeter`; one-by-one fallback through Merge Faces |
| Delete Face & Heal | `BRepAlgoAPI_Defeaturing` (existing `kernel.defeature`) | - |
| Stitch / Repair Gaps | `BRepBuilderAPI_Sewing`, `ShapeFix_Shape` | - |
| Split Face | `BRepAlgoAPI_Section`, `BRepFeat_SplitShape` | - |
| Check Geometry | `BRepCheck_Analyzer`, `ShapeAnalysis_FreeBounds` | S4 as Mode 1 checks a solid without a reference (`recon.reconstruct.solid_checks`: time-capped, not evaluated above 2 000 faces; the strict S4 took 3 GB in 3 minutes on a 5 087-face faceted vane), the deviation as Mode 1 measures it |

Also surveyed and not used: `ShapeFix_FixSmallFace` / `ShapeAnalysis_CheckSmallFace` (spot and
strip faces; Defeaturing closes the gap better and keeps a valid solid), `BRepOffsetAPI_MakeFilling`
and `GeomPlate` (an N-sided patch; a refit by Mode 1's fitters holds the data within the
tolerance with Mode 1's own tests, and handles a closed tube, which a plate cannot),
`ShapeUpgrade_FaceDivide` (split by parameters; a plane is what the user picks).

## 3. Design

**Layers.** Only `reshape.kernel` imports OpenCascade (`edit_graph`: the face graph;
`edit_ops`: the operators and `finish`; `edit_surface`: surface read-outs and sampling).
`reshape.edit` holds the operations (`operations`), the refits (`refit`), the selection helpers
(`select`), Check Geometry (`check`) and the plain-data facade behind `reshape.api`
(`cad_topology`, `edit_cad`, `check_cad`, `select_tangent_faces`, `select_small_faces`,
`select_extra_edges`). The GUI imports only `reshape.api`; the dependency table gains `edit`
(above `recon` and `reference`, below `api`).

**Versions and numbering.** Every version is a BREP (and a STEP) file in the run's `edits`
folder. Version 0 is written by the worker from the run's result; the viewer shows that same
file, so faces and edges are numbered alike on both sides (`TopExp` map order). An operation
runs in a worker process (`ApiThread`, hard timeout, cancel) on the current version and writes
the next one as a preview; Apply appends it to the history (dropping redo versions), Undo and Redo
move the current position. `RunRecord.step` and `.brep` follow the current version, so display,
export, NX and the deviation contour use the edited geometry with no other change.

**Accepting an edit.** `edit_ops.finish` accepts only one valid closed solid per input body (as it
is, after `ShapeFix_Shape`, or sewn again). A solid with a closed B-spline face is normalised
through STEP as Mode 1 does, because a seam that `ShapeFix_Face` adds round a closed B-spline is
unreliable in memory (the merged HPT vane gave 7 634 mm^3 in memory, 9 666 mm^3 through STEP, 9 640
mm^3 on its tessellation); when the STEP form is not valid, the solid is kept in memory only if its
exact volume agrees with its tessellation's within 0.5 %. Then the **change** is measured both ways
between the edited faces before and after (exact distances to the B-Rep): points of the new faces to
the solid before, points of the old faces to the solid after. As in the acceptance policy of the
runs (report 29), an edit that moves the geometry farther than the tolerance at more than 5 % of the
points is refused; above it at no more than 5 % it is a local deviation, shown in the preview as a
warning with its size and share (the user applies or cancels it). Sampling: tessellation vertices
(they lie on their faces) and up to 3 000 points inside the triangles, placed by area and projected
onto their face; triangle points themselves are never used (a BRepMesh triangle of the closed
B-spline airfoil strayed 0.15 mm from its face at 0.01 mm deflection). A planar face before is
sampled at its vertices only, unless faces are removed: its inside is the chord between its
vertices, and where planar faces are the facets of a mesh, their distance to a smooth refit is the
mesh's own chordal error, which Mode 1's accuracy measure (mesh vertices to the B-Rep) and facet
test do not count either. The deviation from the target mesh is measured in full by Check Geometry
after every applied edit.

**Merge Faces, auto.** In order: the exact merge (`UnifySameDomain` on the selection); the
largest selected face's own surface for all, when the others lie on it within the tolerance
(slivers absorbed, the large face exact); the simplest analytic surface; one B-spline (closed
round a tube, the airfoil case). A refit passes Mode 1's tests on the selection's tessellation
(largest vertex distance within the tolerance, facets consistent) before the face is built; the
face is bounded by the selection's outer edges, which stay shared with the neighbours.

**Sharp edges.** Removing an edge between two faces merges them: never across an edge whose
faces' normals turn by more than the smooth angle (default 30 degrees in the GUI). Joining a run
of edges along one boundary into one curve keeps the boundary (sharp or not) and drops only its
vertices; it requires the run to turn smoothly from edge to edge. Tangent selection stops at
sharp edges and fills the islands it encloses only when they meet it at no more than twice the
angle (a coarse trailing edge's steeper facets, never a boss or hole wall).

**What an edit makes outdated.** The deviation contour is cleared (it belongs to the previous
geometry); the run's feature history describes the original result, so the NX feature-tree
export of an edited version is refused (the imported solid is exported); the run's report keeps
describing its own result, and Check Geometry (run after every Apply, and on version 0 when the
workspace opens) describes the current version.

## 4. NASA NGV results

The six NASA EEE vanes as the 1.4 Mode 1 benchmark left them (all faceted), edited through
`reshape.api` exactly as the GUI does (Merge Faces, Auto, 0.10 mm, on the blade selected by
Tangent at 30 degrees, or all but the end caps where Tangent stops short; then Remove Extra Edges
on everything; then Check Geometry with self-intersection and the deviation from the vane's STL):

| vane | faces | Merge Faces | Remove Extra Edges | deviation from the STL | check |
|---|---|---|---|---|---|
| HPT vane 1 coarse | 4 579 -> 3 | closed B-spline (33 x 14 poles); change 0.105 mm at 0.02 % of the points (local); 20 s | 125 -> 3 edges; 18 s | 0.143 mm at 0.04 % of the points (local) | valid, closed, no self-intersection |
| HPT vane 1 medium | 25 053 -> 3 | closed B-spline (36 x 13); change 0.043 mm; 124 s | 343 -> 177 edges; 47 s | 0.048 mm | valid, closed, no self-intersection |
| HPT vane 2 coarse | refused | the tube face: unorientable (periodic), clamped form not valid through STEP nor consistent in memory | - | - | input unchanged |
| HPT vane 2 medium | refused | the construction moved the geometry by up to 67.9 mm at 99.6 % of the points: caught by the change measure | - | - | input unchanged |
| LPT vane 5 coarse | refused | no single B-spline within 0.1 mm (sharply faceted thin blade, 90th-percentile facet angle 34 degrees) | - | - | input unchanged |
| LPT vane 5 medium | refused | the rebuilt face is not valid | - | - | input unchanged |

Two of six blades become one smooth face within the tolerance (HPT vane 1 in both meshes, the
case 1.3 reconstructed only from the medium mesh); four are refused with their reason, and no
invalid or inconsistent solid was accepted. HPT vane 2 is the vane whose 43-55 degree trailing
edge crease defeated Mode 1 in 1.3 as well (report 26). The open work is the explicit seam of
section 6 and a merge in parts for blades no single surface holds.

## 5. Tests

`tests/reshape/edit/test_edit.py`: exact merge, extra edges and sharp edges on fused boxes; a
64-sided faceted cylinder refitted as a cylinder with its polygons joined into curves (and a
selected sharp boundary run joined, staying sharp); split then sliver removal; Delete Face & Heal
of a hole (refused at 0.1 mm: the change is 3 mm); stitching a 0.02 mm gap; Check Geometry and
the deviation from a mesh; the API (BREP and STEP written, graph returned); edge runs and island
filling. `tests/gui/test_repair.py`: the workspace offscreen through real worker processes (open,
select, preview, apply with the automatic check, undo, redo, cancel, export, refused feature-tree
export, close) and the selection logic without OpenGL.

## 6. Limits

- Split Face cuts by a plane through the face's centre normal to X, Y or Z; no picked point or
  free curve.
- Delete Face & Heal is Defeaturing only: a face whose neighbours cannot be extended to close the
  gap is not deleted (no N-sided patch).
- A refit is one surface for the whole selection: a selection with a sharp edge inside it, or a
  closed region that is not a tube, is refused (select less, or merge in parts).
- A whole airfoil as one closed B-spline face depends on `ShapeFix_Face` closing the two end
  loops with a seam. On the HPT vane 2 (coarse) the periodic form leaves the face unorientable;
  the same geometry in clamped form gives a valid face, but the solid is then invalid through
  STEP and its exact volume disagrees with its tessellation, so the merge is refused (nothing
  inconsistent is accepted). The remedy is an explicit seam (an iso-curve edge between the
  loops, as Mode 1's arrangement builds it) instead of the repair; not done in 1.4.
- A solid with several bodies is edited body-preserving, but the sewing fallback of `finish`
  applies to one body only.
- Operations on very large faceted solids (25 000 to 150 000 faces) take tens of seconds to
  minutes in the worker (face graph, measurement); the GUI stays responsive and can cancel.
