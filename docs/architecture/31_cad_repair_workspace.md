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
geometry). The run's feature history describes the original result, so an NX export with
features recognises them again in the edited version (since report 40; before, it was refused).
The run's report keeps describing its own result, and Check Geometry (run after every Apply, and
on version 0 when the workspace opens) describes the current version.

## 4. NASA NGV results

The six NASA EEE vanes as the 1.4 Mode 1 benchmark left them (all faceted), edited through
`reshape.api` exactly as the GUI does (Merge Faces, Auto, 0.10 mm, on the blade selected by
Tangent at 30 degrees, or all but the end caps where Tangent stops short; then Remove Extra Edges
on everything; then Check Geometry with self-intersection and the deviation from the vane's STL):

| vane | faces | Merge Faces | Remove Extra Edges | deviation from the STL | check |
|---|---|---|---|---|---|
| HPT vane 1 coarse | 4 579 -> 3 | closed B-spline (33 x 14 poles); change 0.105 mm at 0.02 % of the points (local); 20 s | 125 -> 3 edges; 18 s | 0.143 mm at 0.04 % of the points (local) | valid, closed, no self-intersection |
| HPT vane 1 medium | 25 053 -> 3 | closed B-spline (36 x 13); change 0.043 mm; 124 s | 343 -> 177 edges; 47 s | 0.048 mm | valid, closed, no self-intersection |
| HPT vane 2 coarse | 5 087 -> 3 (since section 4c) | closed B-spline (70 x 61 poles) on the subdivided mesh; change 0.068 mm; 77 s | 129 -> 3 edges | 0.077 mm | valid, closed, no self-intersection |
| HPT vane 2 medium | 25 228 -> 29 (blade alone; report 32) | closed B-spline (69 x 29 poles); change 0.061 mm; 170 s. Tangent at 30 degrees reaches 18 faces into the end caps, and one surface over blade and caps is rightly refused (67.9 mm) | 340 -> 71 edges; 86 s (the end caps stay faceted) | 0.061 mm | valid, closed; self-intersection inconclusive (the closed face is too large for the sampled pair test) |
| LPT vane 5 coarse | refused | no single B-spline within 0.1 mm (sharply faceted thin blade, 90th-percentile facet angle 34 degrees) | - | - | input unchanged |
| LPT vane 5 medium | refused | the rebuilt face is not valid | - | - | input unchanged |

Four of six blades become one smooth face within the tolerance:

- HPT vane 1 in both meshes (1.3 reconstructed it only from the medium mesh);
- HPT vane 2 coarse, since section 4c. It is the vane whose 43-55 degree trailing-edge crease
  defeated Mode 1 in 1.3 as well (report 26);
- HPT vane 2 medium with the blade selected without its end caps (report 32): the earlier
  refusal came from a selection that reached into the caps.

LPT vane 5 is refused in both meshes with its reason, and no invalid or inconsistent solid was
accepted. Merge in parts (section 4c) does not hold it either. The rest of section 6 lists what
is open.

## 4a. Healing tools after the SpaceClaim API review (2026-12-20)

The SpaceClaim V251 API documentation (`references/space_claim/`, read only; no dependency) was
used as a checklist of what a direct modeller's repair workspace offers. Its Scripting API
offers these fix commands (find the problem areas, then fix all, one, or a given selection):

- extra, split, short and inexact edges;
- small faces (width and area);
- missing faces and gaps (fill by extending neighbours, or a patch blend, or both);
- duplicate faces, Simplify, and stitching (maximum distance).

It also offers Fill, ReplaceFacesWithFace (Merge Faces), SplitFace (by curves, point, or two
points), and power selection (faces by area, by colour, and so on).

| SpaceClaim | ReShape | OpenCascade / own |
|---|---|---|
| FixExtraEdges, FixSplitEdges | Remove Extra Edges | `ShapeUpgrade_UnifySameDomain`, edge runs as one B-spline |
| FixSmallFaces | Remove Small Faces | `BRepAlgoAPI_Defeaturing`, else merge into the smooth neighbour |
| StitchFaces, FixGaps | Stitch | `BRepBuilderAPI_Sewing` |
| ReplaceFacesWithFace | Merge Faces | exact, largest face's surface, Mode 1 refits |
| FixSimplify | **Simplify** (new) | `GeomConvert_SurfToAnaSurf`, else Mode 1's analytic fit; the face keeps its wires |
| FixInexactEdges | **Fix Inexact Edges** (new) | reset, then `breplib.SameParameter`; kept where it falls; gaps between faces measured |
| FixShortEdges | **Remove Short Edges** (new) | `ShapeFix_Wireframe` (drop small edges) |
| FixMissingFaces, Fill | **Fill** (new); Delete Face & Heal falls back to it | `BRepLib_FindSurface` (plane), else `BRepFill_Filling`, G1 only where the removed face continued its neighbour smoothly |
| ReplaceFacesWithFace (AllowMultiPatch) | **Merge Faces in parts** (section 4c) | own: two sides of a tube-like selection |
| SplitFace by point, parametric, two points | **Split Face** modes (section 4b) | `BRepAlgoAPI_Section` + `BRepFeat_SplitShape`; iso line: `BRepAlgoAPI_Splitter` |
| PowerSelection (by area, length) | **Similar** (section 4b) | own, on the face graph |

Measured on real results through `reshape.api`, as the GUI calls it, at 0.10 mm:

| input | operation | result |
|---|---|---|
| SimJEB 22, Mode 3 result (681 faces, every one a B-spline after the morph) | Simplify | 102 faces back on analytic surfaces (33 planes, 22 cylinders, 6 cones, 18 spheres, 23 tori); 13 faces kept their B-spline because their new surface would leave the tolerance; change 0.085 mm; largest tolerance 0.097 mm; valid; 97 s |
| SimJEB 576, Mode 3 result that failed S6 (edge tolerance 0.128 mm) | Fix Inexact Edges | 21 edge tolerances lowered, the largest 0.128 -> 0.103 mm; edge 153 is named, its faces 0.195 mm apart (a real gap of the morph: no tolerance goes below half of it); 17 s |
| HPT vane 1 coarse after Merge Faces (3 faces, 125 edges) | Remove Short Edges | 11 edges merged (125 -> 114); change 1.5e-10 mm; valid |
| HPT vane 1 coarse (control) | Merge, Remove Extra Edges, Check | unchanged: 4 579 -> 3 faces, 125 -> 3 edges, valid, no self-intersection |

Decisions taken on the way:

- **Delete and Fill: the change is reported, not refused.** Deleting and filling remove geometry
  on purpose. Their change is measured, reported, and shown in the preview; Apply is the user's
  decision. The result must still be one valid closed solid.
- **No edit may raise an entity tolerance above the repair tolerance.** That applies to every
  operation, unless the input already needed more. It is S6's rule.
- **A rebuild works on a copy of the solid.** `ShapeFix_Face` adds parameter curves to the
  boundary edges, which are shared with the input. Fixing them in place raised the input's own
  tolerances (from 0.027 to 0.84 mm in memory), which then spoiled the before/after measures.

Tests: `tests/reshape/edit/test_heal.py`:

- Simplify of a NURBS-converted block with a hole: 6 planes and 1 cylinder, exact volume.
- Fill of a box's missing face: a plane.
- Fill of half a cylinder's side: a patch that is the half cylinder again, to 1 % of the volume,
  change below the tolerance.
- Fix Inexact Edges of an inflated edge tolerance: back to 1e-7 mm, vertices included.
- Remove Short Edges of a 0.028 mm edge.
- The API's operation list.

## 4b. Split Face at a point, along an iso line, through two points; Select Similar

A click in the workspace keeps the view's line through it (`V3d_View.ConvertWithProj`: a point
and the viewing direction; this pythonocc does not wrap the selector's picked point). The library
intersects that line with the face (`IntCurvesFace_ShapeIntersector`) and takes the crossing
nearest the eye, the visible one. Split Face cuts the selected face at that point, or at its
centre if none was picked:

- **plane:** the plane normal to X, Y or Z through the point;
- **two points:** the plane through the last two points clicked on the face that contains the
  face's normal between them;
- **iso u / iso v:** the iso line of the face's surface through the point.

For the iso line, the 2D line is cut where it crosses the parameter curves of the face's
edges. Only the stretches whose midpoints are inside the face become cutting edges on its
surface, imprinted by the general fuse. A trimmed face's parameter box is larger than the face:
the whole line cut through the end caps of a merged airfoil and changed them. A split must
divide the face, and every other face must stay within the tolerance (an edge of a neighbour
split at a new vertex is re-approximated through STEP and moves by far less).

HPT vane 1 after Merge Faces (a closed B-spline blade between two caps):

| split | result |
|---|---|
| v-iso (round the section) | two bands; change 0.018 mm; valid |
| u-iso (along the span) | two halves, bounded by the line and the seam; change 3.6e-10 mm; valid |

Select Similar works on the face graph:

- **faces:** the same surface type, and area and perimeter within 1 % (every hole of one size);
- **edges:** length within 1 %, the same sharpness, the same face types.

On SimJEB 22, simplified, 30 of its 90 cylinders belong to groups of 2, 4 or 6 alike.

Tests: `tests/reshape/edit/test_split_select.py`:

- iso splits of a NURBS block's top at a point (30/70 and 40/60);
- a cylinder split into bands and into halves at its seam;
- a diagonal split through two points, and two equal points refused;
- the visible crossing of a click's line with a cylinder;
- three equal holes of four found by Similar, and the four 20 mm edges of a block.

## 4c. Merge in parts; the rules that came with it

When one surface cannot hold a selection, Merge Faces (Auto, or *In parts*) merges a tube-like
selection as its two sides. The partition works as follows:

- the span axis is the direction the faces' normals avoid: the smallest eigenvector of their
  area-weighted second moment;
- the chord is the longest extent across that axis;
- a face goes to the side its normal points to across the camber plane;
- islands change sides until each side is one piece.

The sides meet at the leading and trailing edges, so a crease there stays an edge. Each side
is merged by the usual refits, and the seam between the patches is joined into one curve per
run. A faceted prism round an ellipse (96 facets) gives two B-spline sides and its caps:
valid, change below 0.1 mm.

Fixes and rules found on the way, each checked on the vanes:

- **No refit across a sharp edge.** The faces are first joined across their smooth edges only
  (Tangent's grouping). If that leaves two or more regions with over 5 % of the area each, one
  surface would round off an intended edge, and the refit is refused. A box's top and side were
  merged into one bent B-spline once the fit had enough data. The scattered steep facets of a
  coarse blade do not part it.
- **Long thin facets are subdivided for the fit (anisotropic meshes only).** A planar facet is
  meshed with its corners only, so the long facets of a CAD-exported mesh left a refit free
  between their ends: 0.02 mm at the corners, 0.18 mm between on the prism. The mesh is split
  at edge midpoints (conforming, at most 4 rounds and 60 000 triangles) when the median
  triangle aspect is 6 or more: a tessellator makes facets long only where the surface is
  straight that way. Compact facets of a curved surface are chords inside: subdividing HPT vane
  1 made its tube miss the tolerance, so it is not done there.
- **Auto then retries one surface on the subdivided mesh.** If one surface fails on the
  vertices alone, it is tried once more on the subdivided mesh, before the parts. That merged
  HPT vane 2 coarse (table above).
- **A rebuilt face is also tried with its loops reversed.** A fitted surface comes with either
  normal (`BadOrientationOfSubshape` on a vane side).
- **The B-spline search budget can grow to 3 x the tolerance.** The measured change then
  decides, as for every edit; it never let a result above the rules through on the vanes.
- **Check Geometry formats S4's reasons given as records.** It had stopped with a type error
  on an undecided self-intersection check.

Tests: `tests/reshape/edit/test_parts.py` covers the two sides of the faceted elliptic tube
(48 + 48 facets, split at the ends of the long axis) and their merge.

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

- Split Face cuts by a plane (normal to X, Y or Z, or through two points), or along an iso line;
  no free curve drawn on the face.
- Delete Face & Heal falls back to Fill (section 7) where the neighbours cannot be extended; a
  patch is one surface per hole (no multi-patch fill of a large or branched hole).
- A refit is one surface for the whole selection: a selection with a sharp edge inside it, or a
  closed region that is not a tube, is refused (select less, or merge in parts).
- A whole airfoil as one closed B-spline face depends on `ShapeFix_Face` closing the two end
  loops with a seam, and so on the fit. On HPT vane 2 coarse, the fit of the mesh's vertices
  gives a face that is not valid through STEP. The fit on the subdivided mesh (section 4c) gives
  a valid one. An explicit seam (an iso-curve edge between the loops, as Mode 1's arrangement
  builds it) would not depend on the fit; not done.
- LPT vane 5 (both meshes) stays refused (on the medium mesh Auto runs past 15 minutes):
  - no B-spline holds a side of vane 5 within 0.3 mm;
  - the patches that fit need edge tolerances of 0.2-0.5 mm at the coarse leading and trailing
    edges.

  The next step is a seam shared by the two sides (both fitted with their boundary poles held
  to one leading- and one trailing-edge curve, report 32); more parts (leading- and
  trailing-edge strips) after that. The subdivided fit is not tried above 15 000 triangles
  (`refit.MAX_SUBDIVIDED`).
- Tangent selection at 30 degrees can reach into a vane's end caps on a fine mesh; select the
  blade without them (or lower the smooth angle) before merging.
- A solid with several bodies is edited body-preserving, but the sewing fallback of `finish`
  applies to one body only.
- Operations on very large faceted solids (25 000 to 150 000 faces) take tens of seconds to
  minutes in the worker (face graph, measurement); the GUI stays responsive and can cancel.
