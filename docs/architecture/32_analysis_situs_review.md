# 32. Analysis Situs review (2026-12-20)

> Superseded in its comparisons by report 33 (a systematic audit of both libraries), whose
> section 14 lists the corrections to this report; the ported changes of section 3 stand.

The C++ of Analysis Situs (gitlab.com/ssv/AnalysisSitus, commit de65ddc) and its NURBS library
Mobius (gitlab.com/ssv/Mobius) were read against ReShape's own implementations, together with
Slyadnev and Turlapov, "To the Development of Open Source Software for the Reconstruction of CAD
Models", Programming and Computer Software 45(4), 2019 (Trudy ISP RAN 31(1), 2019, in Russian).
Both repositories are kept read-only in `references/AnalysisSitus` (git-ignored). Nothing was built
or linked: what helped was reimplemented in Python on pythonocc, with no new dependency.

## 1. Licences

| part | licence | use here |
|---|---|---|
| Analysis Situs core (`asiAlgo`, `asiEngine`, ...) | BSD-3 (S. Slyadnev), except files derived from OpenCascade code (canonical recognition among them: report 33, sections 2 and 14) | ideas reimplemented, credited in the docstrings |
| Mobius (`deps/mobius/src`, except `core/occ`) | BSD-3 in every file header (no LICENSE file) | read only |
| Mobius `core/occ` | LGPL 2.1 (code taken from OpenCascade) | not used |
| `asiAlgo/appsurf/CTigl*` (Gordon surfaces, approximation with interpolation) | Apache-2.0 (DLR TiGL) | not used |
| `hlr/`, `UnifySameDomain`, `AnalyzeWire`, `dict/salome`, `asiUI/salome` | LGPL (OpenCascade and SALOME forks) | not used; pythonocc has the originals |
| `gcs/` (sketch constraint solver) | LGPL (FreeCAD planegcs) | not used |
| `interop/asiAlgo_STEPReduce.cpp` | GPL | not used |
| `mesh/occt62/triangle.c` | Shewchuk's Triangle: no commercial use without permission (build option `USE_TRIANGLE`) | not used |
| `polygon/asiAlgo_PolygonDecompNFP.cpp` | proprietary (Quaoar Studio commercial software) | not read further, not used |
| "Extensions" (`USE_EXTENSIONS`, `ASIEXT_DIR`) | not in the public repository (commercial plug-ins) | - |

## 2. What their code does, against ours

| area | Analysis Situs / Mobius | ReShape | verdict |
|---|---|---|---|
| B-spline surface fitting | `geom_ApproxBSurf`: one solve on parameters projected to an average plane; dense matrix assembled entry by entry (poles^2 x points), QR; exact thin-plate energy integrated per knot span (`geom_FairBSurfAkl`) | `recon.freeform`: sparse least squares, parameter correction, spans grown to the target, facet constraints, closed surfaces; second differences of the poles at the mean spacing | ours is faster and more capable; theirs integrates the energy exactly on uneven knots (ours approximates it). Not ported: an unproven quality gain in the core of all three modes |
| adaptive knot insertion | none in the fits: the caller fixes the knots (`AppSurf2`: 2 x 2 by default); knot insertion only to make curves compatible (TiGL, `UnifyBCurves`) | spans grown until the data are within the target, knots following the data's density (`recon.freeform`, `recon.sections`) | ours |
| fairing, skinning, unified curves (the paper's blade method) | `geom_FairBCurve` (Kallay-type energy plus deviation), `geom_SkinSurface` and `geom_UnifyBCurves` (Piegl-Tiller), sections ordered by a k-NN concave hull | `recon.sections`: exact mesh-plane sections (ordered by connectivity), common u knots, one tensor-product least squares with smoothing, closed or c0 seam, refined on the vertices | the same method; ours least squares instead of interpolation, so facet noise is not copied |
| Gordon and Coons surfaces | `BuildGordonSurf` on TiGL's reparametrisation (curves made compatible at their crossings); Coons as ruled skins minus a bilinear patch | none; holes filled by `BRepFill_Filling` (`edit_heal.fill_loops`) | Gordon cannot be closed and interpolates noise: no help for closed blades; Coons adds nothing to `BRepFill_Filling` |
| patch joints | `PatchJointAdaptor`: G1 across a joint by aligning the second pole rows with the joint poles | the two sides of a blade (`edit.parts`) are fitted separately, then their seam edges joined | the idea worth taking for blades is a *shared* seam: both sides fitted with the boundary pole row held to one curve (constrained least squares, as TiGL's `BSplineApproxInterp::solve`). Not done yet (section 4) |
| surface merging | `JoinSurf`: two B-spline faces resampled into a Gordon network; `RepatchFaces`: a face group replaced by a plate surface, accepted below a 5x area growth | Merge Faces: exact, own surface, analytic, one B-spline (closed round a tube), two sides; every result measured both ways against the faces it replaces | ours |
| edge reconstruction | `RebuildEdge`: the two host surfaces re-intersected, parameter curves projected (`ShapeConstruct_ProjectCurveOnSurface`) | Mode 1 builds edges as surface intersections; Remove Extra Edges joins chains into one curve; Fix Inexact Edges recomputes tolerances | equal; ours joins whole chains, theirs pairs |
| contour approximation | `ReapproxContour`: monotone points along principal directions, `GeomAPI_Interpolate` | edges from surface intersections and chain joins (`select.edge_chains`) | nothing to take |
| canonical recognition | `RecognizeCanonical` and `ConvertCanonical`: `GeomConvert` plus iso-line tests, also **surfaces of linear extrusion** | Simplify: `GeomConvert_SurfToAnaSurf`, else a fit of the tessellation | extrusion recognition is a possible addition to Simplify |
| attributed adjacency graph | per edge convex, concave, smooth (with seam rules) | `kernel.edit_graph`: angle only | **ported**: convex and concave edges |
| blend recognition | `RecognizeBlends`, `FindSpringEdges`: curvature across a tangent edge above the curvature along it and 1.5 times the neighbour's; vertex blends second | none | **ported**: Fillets selection |
| blend suppression | Euler operators and re-intersection of the supports (`SuppressBlendChain`) | `BRepAlgoAPI_Defeaturing`, else Fill | not ported: Defeaturing covers ordinary fillets |
| face suppression | `SuppressHard`: Defeaturing on a copy, warnings are failures, volume change bounded by the removed faces' box | Defeaturing on the input, warnings ignored, change reported but not bounded | **ported** (section 3) |
| drill holes, cavities | rule-based recognisers on the graph | Select Similar (holes of one size) | needs axis and radius per face first; later |
| deviation, validity | BVH point-to-facet projection (TBB), `BRepCheck`, pcurve self-intersection | exact point-to-triangle distance, `BRepCheck_Analyzer`, Mode 1 checks | equal |

Mesh segmentation is interactive in Analysis Situs (the paper's working hypothesis); ReShape's
automatic segmentation has no counterpart there.

## 3. Ported

- **Delete Face guard** (`kernel.feature_geom.defeature`, `confined_change`): Defeaturing runs on
  a copy (the Boolean algorithms may raise the input's tolerances in place); a result built
  with warnings is refused (a face that could not be removed); and a valid solid whose volume
  changes by more than the box of the removed faces (grown by a tenth of its diagonal) can hold
  is refused, as is a Fill result that does. This catches a neighbour extended round its periodic
  surface. Delete Face, Remove Small Faces and Mode 1's feature history all use it.
- **Convex and concave edges** in the face graph (`edge_convex`; `cad_topology` returns it).
- **Fillets** (`kernel.edit_blends`, `api.select_fillets`, the panel's Fillets button and fillet
  radius): edge blends and the corner patches where they meet, with radius and convexity.

## 4. Results

Synthetic (tests): a filleted box gives its 12 rounds and 8 corner patches (radius 2 mm, none
below a 1 mm limit); a filleted L-prism all 30 fillets with the one concave; a filleted box with
a boss its 22 fillets and not the boss wall; Delete Face of the box's 20 fillets gives the box
back (volume exact). A hole removed by Defeaturing passes the confinement test; the same claim for
a solid that also lost a slab far away is refused.

Real parts:

- **SimJEB 22** (original STEP, 681 faces): 111 fillets up to 5 mm in 1.1 s (radii 0.5 and
  2.5-3.5 mm), in 9 tangent chains (seven single faces, 18 and 86 faces). Defeaturing one fillet
  that runs into a corner patch warns (it cannot be removed alone: the guard now refuses what was
  silently accepted before); its whole 18-face chain is removed in 1.3 s. The 86-face chain was
  still running after 7 minutes, and all 111 at once after 11: removing a large chain by
  Defeaturing is too slow to wait for (the panel's worker can be cancelled). Analysis Situs runs
  its Defeaturing with a time budget; ReShape has none yet.
- **HPT vane 2 medium**, refused in report 31, merges with the blade selected without its end
  caps: 25 228 -> 29 faces, one closed B-spline (69 x 29 poles), change 0.061 mm, 170 s; Remove
  Extra Edges 340 -> 71 edges; valid, closed, 0.061 mm from the STL, self-intersection
  inconclusive. Tangent at 30 degrees reaches 18 faces into the caps, and the one surface over
  blade and caps is rightly refused (67.9 mm). The fit and the rebuild were never the problem, so
  Gordon surfaces or new fitting would not have helped.
- **LPT vane 5** stays refused: coarse after 428 s (no B-spline within 0.3 mm; in two parts a
  side needs a 0.283 mm edge tolerance); medium runs past 15 minutes.

## 5. Not done

- The exact thin-plate energy in `recon.freeform` (quality gain unproven; it would touch every
  B-spline fit in all three modes).
- A shared, constrained seam for the two sides of a blade (TiGL's constrained least squares):
  the candidate for LPT vane 5.
- Linear-extrusion recognition in Simplify; drill-hole recognition (needs axis and radius per face).
- A time budget for Defeaturing (Analysis Situs abandons the worker thread after it), so that a
  large fillet chain is refused in seconds instead of minutes.
