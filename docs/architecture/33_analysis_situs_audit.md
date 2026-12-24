# 33. Analysis Situs and Mobius: source-code audit (2026-12-20)

Report 32 compared a selection of Analysis Situs (AS) algorithms with ReShape and ported three
small ideas. Its comparison tables rested on a partial reading, and some of its verdicts ("ours is
faster and more capable") were stated without measured evidence. This report replaces those
verdicts with a systematic audit of both C++ libraries, area by area, read against ReShape's
implementations. No production code was changed and nothing was built, run or benchmarked for it.

## Summary

- **Where AS is stronger, on code evidence.** Edge curves converted to lines and circles with the
  surfaces; linear-extrusion recognition; explicit seam and pcurve fixes after conversion; topological
  removal of features attached through inner wires (no Boolean); guards that refuse a removal whose
  face count does not drop or whose volume changes with the wrong sign; projectors initialised once
  per surface; more complete blend-recognition rules (support faces, cliff blends, chains); hole
  recognition with drill tips, countersinks and entry rounds; an exact join of B-spline faces sharing
  an iso boundary (as an idea; JOINSURF itself is flawed).
- **Where ReShape is stronger, on code evidence.** Sparse least squares with parameter correction,
  tolerance-driven spans and facet constraints (Mobius: dense, one projection, fixed knots); automatic
  segmentation (AS has none: its reverse engineering is driven by contours the user draws); every edit
  measured both ways and validated (AS RepatchFaces checks only an area ratio, APPSURF2's validity
  check tests the wrong face); measured tolerances (AS forces them); a 3D self-interference check (AS
  intersects pcurves within one face only); killable worker processes with memory limits (AS threads
  cannot be stopped).
- **Defects found in ReShape.** The freeform distance used by fit acceptance is the normal component,
  not the distance, at clamped feet; the fillet selection labels curved faces tangent to three fillets
  as corner patches; the smoothing penalty mis-weights uneven knots (span weights differ by up to seven
  orders of magnitude in the tube's knot layouts; it shapes the surface only where no data constrain
  it); tessellation deviation is assumed, never measured; validity is analysed up to three times per
  edit.
- **Defects found in AS and Mobius** are listed per area (APPSURF2's validity check, JOINSURF's
  parameter mix-up, `poly_Mesh` operators without fold-over checks, Mobius' fairing quadrature
  under-integrating bicubics, `Newton2x2` without safeguards, OCC conversion dropping weights).
- **Licences.** Besides the LGPL, GPL, non-commercial and proprietary files in section 2, several
  BSD-labelled files derive from OpenCascade code (canonical recognition among them): nothing of those
  is ported.
- **What to do** is in section 13: 44 candidates in five tiers; the recommended start is tier 1
  (correctness and guards, about 10 h) and the identical-result speed-ups of tier 2 (about 12 h).

## 1. Scope and method

- **Sources.** Analysis Situs commit `de65ddc` (2026-12-16) and Mobius commit `2b8d171`
  (2026-12-18), cloned read-only into the git-ignored `references/AnalysisSitus` (Mobius under
  `deps/mobius`). ReShape at `0f69efc`.
- **Reading.** Eight areas were audited in parallel by Opus agents under one brief: inventory
  every file in scope, read the implementations (not the documentation), cite file, function and
  line on both sides, state the licence from each file's header, and never call one side better
  without technical evidence from the code; where reading cannot decide, the comparison is marked
  **undecided** with the targeted test that would decide it. Each comparison carries an evidence
  level: *read* (both sides read), *partly read* or *inferred*. The coordinator spot-checked the
  claims behind every high-priority candidate against the sources (section 12).
- **Size.** AS `asiAlgo` 262 source files (about 120 000 lines), `asiEngine` 29, command
  packages 35 (about 42 000 lines, used to see how algorithms are chained); Mobius about 230
  source files plus template headers (about 75 000 lines including 22 000 lines of LGPL
  OpenCascade code and 18 000 lines of tests).
- **Constraints for integration** (from ReShape's architecture): Python on pythonocc, only
  `reshape.kernel` imports OpenCascade, no new runtime dependency (no Eigen, TBB or C++ build),
  library modules of at most 600 lines, validity checks never weakened, results judged at 0.10 mm.

## 2. Licences

| part | licence (from the file headers) | may be ported |
|---|---|---|
| AS core (`asiAlgo`, `asiEngine`, `asiData`, `asiVisu`, `asiUI`, `cmd*`) | BSD-3 (S. Slyadnev; about 100 files name Quaoar Studio with the same BSD-3 text) | yes, with attribution |
| Mobius (`bspl`, `core/base`, `core/optim`, `geom`, `poly`, `nest`, ...) | BSD-3 in each file (no LICENSE file); `visuApp` public domain | yes, with attribution |
| Mobius `core/occ` (65 files) | LGPL 2.1 (code taken from OpenCascade) | no (pythonocc has the originals) |
| AS `appsurf/CTigl*`, `tiglcommonfunctions` (14 files) | Apache-2.0 (DLR, TiGL) | yes, with the licence notice |
| AS `hlr/`, `auxiliary/asiAlgo_UnifySameDomain`, `asiAlgo_AnalyzeWire`, `interop/asiAlgo_WriteDXF.h` | LGPL 2.1 (OpenCascade forks) | no |
| AS `dict/salome`, `asiUI/salome` | LGPL (SALOME) | no |
| AS `gcs/` (sketch constraint solver) | LGPL (FreeCAD planegcs) | no |
| AS `interop/asiAlgo_STEPReduce.cpp` | GPL | no |
| AS `mesh/occt62/triangle.c` | J. Shewchuk's Triangle: no commercial use without permission (build option `USE_TRIANGLE`) | no |
| AS `polygon/asiAlgo_PolygonDecompNFP.cpp` | proprietary (Quaoar Studio commercial software) | no |
| AS `auxiliary/asiAlgo_ClassifyPointSolid.h`, `asiAlgo_PluginPath.h` | "Copyright Quaoar Studio, all rights reserved" with no licence text (the repository's LICENSE is BSD-3, the headers do not say so) | not without asking the authors |
| AS `clipper/clipper2` | Boost Software License 1.0 | yes |
| AS `polygon/polypartition` | MIT | yes |
| AS "Extensions" (`USE_EXTENSIONS`, `ASIEXT_DIR`) | not in the public repository (commercial plug-ins) | - |

Porting means reimplementing in Python; attribution goes into the module docstring and, for
Apache-2.0 code, the licence notice into the repository's third-party notices.

## 3. Modules outside the eight areas

| module | what it is | relevance |
|---|---|---|
| `asiAlgo/hlr` (8 files, LGPL) | hidden-line removal and apparent contours (OpenCascade HLR fork) | none: drawing output |
| `asiAlgo/gcs` (6 files, LGPL) | FreeCAD's planar geometric constraint solver for sketches | none now (sketch-based feature history would need one; LGPL) |
| `asiAlgo/polygon` (8 files) | 2D polygon collision, decomposition and no-fit polygons for nesting | none |
| `asiAlgo/clipper` (Boost) | Clipper2 polygon clipping and offsetting | low: 2D only |
| `asiAlgo/dict` (LGPL) | units and dictionary (SALOME) | none |
| `asiAsm` | assemblies: XDE documents, hierarchical assembly graph, FBX export | none (ReShape works on single solids) |
| `asiSmm` | sheet metal: edge flange | none |
| `asiData`, `asiVisu`, `asiUI`, `asiActiveData` | data model (OCAF), VTK visualisation, Qt UI | none: application layer |
| Mobius `nest` | bottom-left-fill nesting on a grid | none |
| Mobius `visu`, `visuApp`, `testEngine` | plotting and the test harness | none |
| Mobius `test` (bspl, core, geom, poly) | unit tests | useful as reference cases for any ported algorithm |

## 4. Area 1: surface approximation and fitting (APPSURF1/2, JOINSURF, UNTRIM, extension, fairing)

Path prefixes used below: `AS:` = `references/AnalysisSitus/src`, `MB:` =
`references/AnalysisSitus/deps/mobius/src`, `RS:` = `src/reshape`.
Citations are `file:line` (line numbers of the files as cloned). Evidence levels: **read** (both
sides read), **partly read**, **inferred**. Nothing was built, run or measured. Where reading cannot
decide a question it is marked **undecided** and the test that would decide it is given.
(The AS tree contains an `AGENTS.md` with build/edit guidance; it was treated as third-party data and
not acted on.)

Headline findings

1. **APPSURF1 is not in the repository.** It is commented out (`AS:asiUI/dialogs/asiUI_DialogAppSurf.cpp:177`,
   `:768-785`); the 2024.1 release notes (docs) say "APPSURF1" was their name for CISIGRAPH's
   commercial PlateFE add-on, used only as a reference. There is no code to audit or port.
2. **APPSURF2 = Mobius `geom_ApproxBSurf`** (Weiss, Andor, Renner, Várady 2002 functional:
   point least squares + lambda * thin-plate energy) on an initial plane, with boundary edges
   turned into ordinary data points. It is single-shot: one parameterisation by projection, no
   parameter correction, fixed uniform knots, no tolerance loop, dense O(n^3) solve.
   ReShape's `recon.freeform` solves the same functional family with a sparse solver, LSCM/PCA
   parameterisation, parameter correction and tolerance-driven knot refinement. Porting APPSURF2
   would be a regression; only its *exact continuous* thin-plate energy is worth taking (as an idea,
   implemented better than Mobius does: see B2).
3. **JOINSURF** rebuilds two natural-bounded B-spline faces as one Gordon surface through a sampled
   isoline network with cubic Bezier "bridges" across a trimmed-away strip at the joint. It has no
   error control (`m_fMaxError` is never computed), mixes parameter and model units, has copy-paste
   bugs, and does not edit topology. ReShape's Merge Faces is more general and measured. JOINSURF
   should not be ported; the comparison exposes one gap in ReShape: no *exact* join of two B-spline
   surfaces that share a full iso boundary (candidate C2).
4. **UNTRIM** (4-edge trimmed face -> Coons -> isolines projected on the original surface -> Gordon) has
   no counterpart in ReShape. Its fixed-count, unmeasured construction should not be ported, but the
   idea (a boundary-conforming, natural-bounded refit of a 4-sided trimmed face) addresses a documented
   weak point of ReShape's Mode 3 edge-first morph on trimmed faces (candidate C4).
5. Several AS/Mobius defects were found by reading (B9); none affect ReShape, but they are reasons not
   to port code verbatim.

---

### A. Inventory

Licence column: "BSD-3" = file header with the 3-clause BSD text (S. Slyadnev, "All rights reserved"
+ redistribution conditions), checked per file. Deps: OCC = OpenCascade, MB = Mobius, Eigen, TiGL.

#### A1. AS `asiAlgo/appsurf` (all files)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo_AppSurf2.h/.cpp (155/188) | `asiAlgo_AppSurf2::Build`, setters (`SetFairingCoeff`, `SetNumU/VKnots`, `SetDegreeU/V`, `SetEdgeDiscrPrec`, `SetExtraPoints`, `SetInitSurf`) | APPSURF2: edges -> point constraints (+ extra points) -> `geom_ApproxBSurf` on an initial plane -> face from the edge wire + ShapeFix | BSD-3 | OCC, MB (Eigen inside MB) | medium: fill/merge analogue (ideas only) |
| asiAlgo_AppSurfUtils.h/.cpp (194/752) | `SampleByArcLength`, `SuggestIsoCount`, `PrepareInitialPlane`, `PrepareConstraints`, `MeasureDeviation` x3, `RelativeFuzz`, `OrderCurveNetwork`; anon `ApproxInspector`, `edgeToBSpline`, `computeOrder` | shared helpers of PLATE/APPSURF2/UNTRIM/Gordon | BSD-3 | OCC, MB | medium (PrepareInitialPlane/Constraints, SampleByArcLength); low (the rest) |
| asiAlgo_JoinSurf.h/.cpp (141/893) | `asiAlgo_JoinSurf::Build`; anon `ImproveCurve`, `SegmentCurve`, `GetReversedParameters`, `GetCurveCopy`, `ConcatCurves`, `JoinCurves`, `SampleParameters` | JOINSURF: two natural-bounded B-spline faces sharing a boundary iso -> isoline/bridge network -> Gordon surface | BSD-3 header; the curve helpers carry OpenCascade developer comments ("gka ...", "bug OCC482") and match OCCT `ShapeFix_Wireframe` helpers: **inferred** LGPL provenance, do not copy | OCC, TiGL (included, unused), MB | medium (comparison with Merge Faces); not portable as is |
| asiAlgo_UntrimSurf.h/.cpp (158/621) | `Build`, `sortEdges`, `reapproxCurves` | UNTRIM: trimmed face + its 4 edges -> Coons -> Coons isolines projected onto the original surface -> Gordon | BSD-3 | OCC, MB | medium (idea for C4) |
| asiAlgo_IntersectCurves.h/.cpp (143/388) | `asiAlgo_IntersectCurves::Perform` (2 overloads), `Reproject`; anon `BooleanGeneralFuse` | profile x guide crossings via `BOPAlgo_PaveFiller` General Fuse with fuzzy value `RelativeFuzz` (1e-4 x bbox diagonal) | BSD-3 | OCC | low here (used by JOINSURF's network ordering; curve-network area) |
| asiAlgo_BuildCoonsSurf.h/.cpp (155/326) | `Perform` | Coons patch from 4 B-spline curves via MB skinning/Boolean sum | BSD-3 | MB, OCC | other area (Coons/Gordon); used by UNTRIM |
| asiAlgo_BuildGordonSurf.h/.cpp (159/1459) | `Build`, `CheckDeviation`, `reapproxCurves`; anon `InterpMultiCurve`, `InterpolateSurf`, `DiscretizeEdges`, `CheckMonotonic` | Gordon surface; every input curve re-interpolated as a cubic through 100 arc-length samples (`:1437`, `:1447`) | BSD-3 | MB, OCC, TiGL | other area; used by JOINSURF and UNTRIM |
| CTiglApproxResult.h, CTiglBSplineAlgorithms.h/.cpp, CTiglBSplineApproxInterp.h/.cpp, CTiglCurvesToSurface.h/.cpp, CTiglIntersectionPoint.h, CTiglPoint.h/.cpp, CTiglPointsToBSplineInterpolation.h/.cpp, tiglcommonfunctions.h/.cpp (14 files, ~5 500 lines) | TiGL (DLR) B-spline toolkit; `CTiglBSplineApproxInterp::FitCurve/FitCurveOptimal/solve` = KKT least-squares curve with interpolation and continuity constraints and parameter optimisation | used by the Gordon builder (`reparametrizeBSplineContinuouslyApprox`, `AS:...BuildGordonSurf.cpp:1005,1044`) | Apache-2.0 | OCC (math_Matrix, math_Gauss) | other area; `CTiglBSplineApproxInterp` low-medium for constrained curve fitting |

#### A2. AS files outside `appsurf` that implement or chain this area

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| AS:asiAlgo/re/asiAlgo_PatchJointAdaptor.h/.cpp (253/536) | `AnalyzeJoint` (static, `:50-131`), `ExtractIsos`, `UnifySurfaces` (`:193`), `IsJointCompatible` (`:216`), `AlignControlPoles` (`:263`), `IsG1` (`:347`), `insertKnotsLeft/Right` (`:452`, `:496`) | which boundary iso of one surface lies on another; knot unification across a shared iso; G1 by making the second pole rows collinear with the boundary row | BSD-3 | OCC, MB | medium (joint analysis for C2; continuity area owns the rest) |
| AS:asiAlgo/re/asiAlgo_PlateOnEdges.h/.cpp (219/369) | `Build`, `BuildFace`, `fillConstraints` | PLATE: `GeomPlate_BuildPlateSurface` through edge points, `GeomPlate_MakeApprox(1e-7, 16, 7)`, then optional `geom_FairBSurf` with the outer pole rows pinned (`:242-281`) | BSD-3 | OCC, MB | low-medium (= ReShape's `BRepFill_Filling`; other area) |
| AS:asiEngine/func/asiEngine_BuildPatchFunc.h/.cpp (154/399) | `Execute`, `extractMeshNodes`, `approxMeshNodes` (`:348-398`) | 2019 RE pipeline patch: Coons from coedges, then `geom_ApproxBSurf` of the mesh nodes inside the contour with all boundary pole rows "pinned" | BSD-3 | OCC, MB | medium (compare with ReShape's constrained solves) |
| AS:asiEngine/asiEngine_RE.h/.cpp (330/1265) | `Create_Topo`, `Create_Patch`, `FillPatchCoons` (`:762`), `CollectBoundaryPoints`, `Reconnect*Func`, `GetValence`, `IsRegular` | RE data model (patches, edges, vertices) glue | BSD-3 | OCC | low (curve-network area) |
| AS:asiEngine/func/asiEngine_BuildEdgeFunc.cpp | `geom_FairBCurve` on RE edge curves (`:60`) | curve fairing of network edges | BSD-3 | MB | low |
| AS:cmdRE/cmdRE_Modeling.cpp (2230) | `RE_ApproxSurf` (`:1552`), `RE_ApproxSurfInc` (`:1689`), `RE_CheckSurfDeviation` (`:1038`), `RE_MakeAveragePlane` (`:1211`), `RE_SamplePart` (`:1313`), `RE_InvertPoints` (`:1398`), `RE_PurifyCloud` (`:1517`), `RE_SkinSurface` (`:672`, fairs skinning iso-U curves with `geom_FairBCurve`, `:786-802`) | Tcl commands `re-approx-surf`, `re-approx-surf-inc`, `re-check-surf-deviation`, `re-make-average-plane`, `re-sample-part`, `re-invert-points`, `re-purify-cloud`, `re-skin-surface` | BSD-3 | OCC, MB | medium (how ApproxBSurf is driven) |
| AS:cmdEngine/cmdEngine_Modeling.cpp (3827) | `ENGINE_MakeSurf` (`:954`), `ENGINE_UntrimSurf` (`:2987`), `ENGINE_JoinSurf` (`:3126`) | `make-surf`, `untrim-surf`, `join-surf` | BSD-3 | OCC | medium (defaults actually used) |
| AS:cmdEngine/cmdEngine_Editing.cpp (5418) | `ENGINE_FairCurve` (`:1781`), `ENGINE_FairSurf` (`:1856`), `ENGINE_ExtendSurf` (`:2068`), `ENGINE_InsertKnotCurve` (`:2598`), `ENGINE_InsertKnotSurfU/V` (`:2661`, `:2790`), `ENGINE_InsertKnotsSurfU/V` (`:2723`, `:2852`), `ENGINE_ConvertToBSurf` (`:3382`) | `fair-curve`, `fair-surf [-relax]`, `extend-surf` (= `GeomLib::ExtendSurfByLength`, C1, `:2109-2115`), knot insertion (uniform), `convert-to-bsurf` (= `GeomConvert` / `ShapeCustom::ConvertToBSpline`) | BSD-3 | OCC, MB | low-medium |
| AS:cmdMisc/cmdMisc.cpp | `test-fair` (`:~1900-2060`) | fairs a trimmed B-spline face with the poles near the trimming pcurves pinned | BSD-3 | OCC, MB | low (test command; idea relevant to C6) |
| AS:asiUI/dialogs/asiUI_DialogAppSurf / JoinSurf / UntrimSurf / BuildGordon / GapFilling .cpp | Qt dialogs; `DialogUntrimSurf.cpp:423-427` calls `SuggestIsoCount` | UI | BSD-3 | Qt | none (UI) |

#### A3. Mobius `geom/approximation` (all files)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| geom_ApproxBSurf.h/.cpp (120/345) | `geom_ApproxBSurf` (2 ctors), `Perform(lambda)` (`:86-317`), `initializeSurf` (`:321-345`) | penalised least-squares B-surface fit to a point cloud (Weiss et al. 2002) with optional pinned poles | BSD-3 | Eigen (Dense) | **high** |
| geom_ApproxBSurfMij.h/.cpp (88/83) | `geom_ApproxBSurfMij::Eval`, `eval_Ni_Nj` | one entry of the data normal matrix, sum over all points of N_i N_j | BSD-3 | - | high (part of the above) |
| geom_ApproxBSurfBi.h/.cpp (80/65) | `geom_ApproxBSurfBi::Eval(coord)` | one right-hand side entry, sum of R_k N_i | BSD-3 | - | high (part of the above) |
| geom_ApproxBSurfCoeff.h (73) | `geom_ApproxBSurfCoeff` | base holding references to UVs and N_k evaluators | BSD-3 | - | high (part of the above) |

#### A4. Mobius `geom/fairing` (all files)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| geom_FairBSurf.h/.cpp (80/212) | `geom_FairBSurf::Perform` (`:72-212`) | surface fairing: pole displacements D minimising the continuous L2 norm of D plus lambda x thin-plate energy of S+D, pinned poles eliminated | BSD-3 | Eigen | medium |
| geom_FairBSurfAkl.h/.cpp (141/82) | `geom_FairBSurfAkl::Eval`, `GetSupportSpans` | integrand lambda (N''_uu N''_uu + 2 N_uv N_uv + N_vv N_vv) [+ N_k N_l] | BSD-3 | - | **high** (the thin-plate matrix) |
| geom_FairBSurfBk.h/.cpp (102/86) | `geom_FairBSurfBk::Eval` | RHS integrand lambda (S_uu N_uu + 2 S_uv N_uv + S_vv N_vv) | BSD-3 | - | medium |
| geom_FairBSurfCoeff.h (131) | `geom_FairBSurfCoeff::Integral` (`:83-122`) | per-knot-span Gauss quadrature with max(p,3) x max(q,3) points over the common support | BSD-3 | - | **high** |
| geom_FairBCurve.h/.cpp (91/227) | `geom_FairBCurve::Perform` (`:75-227`) | curve fairing, end poles fixed, (2p-1)-point Gauss per span, dense QR | BSD-3 | Eigen | medium |
| geom_FairBCurveAij.h/.cpp (89/122) | `Eval` | N_i N_j + lambda N_i'' N_j'' | BSD-3 | - | medium |
| geom_FairBCurveBi.h/.cpp (87/127) | `Eval` | lambda N_i'' C''_coord | BSD-3 | - | medium |
| geom_FairBCurveCoeff.h (79) | base | lambda holder | BSD-3 | - | low |
| geom_FairingMemBlocks.h (59) | enums | memory-arena block ids | BSD-3 | - | none |

#### A5. Mobius `geom/common` (all files)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| geom_BSurfNk.h/.cpp (263/256) | `geom_BSurfNk::Eval` (`:53`), `Eval_D2` (`:155`), `GetSupportSpans`, `t_cell` hash cache | evaluator of one bivariate basis function N_k = N_i(u) N_j(v) with a value cache keyed on 1e-4 parameter cells | BSD-3 | - | high (defect source, B9) |
| geom_OptimizeBSurfBase.h (190) | `SetInitSurface`, `GetK/GetIJ`, `IsPinned`, `AddPinnedPole`, `prepareNk` | base of ApproxBSurf/FairBSurf: pinned set and per-pole N_k evaluators | BSD-3 | - | high (part of B1) |
| geom_MakeBicubicBSurf.h/.cpp (131/465) | `Perform` | bicubic Bezier (Ferguson/Hermite) patch from position, du, dv, twist at 4 corners (16x16 solve) | BSD-3 | Eigen | low |
| geom_UnifyBCurves.h/.cpp (96/154) | `AreCompatible`, `Perform` | reparametrise curves to [0,1] and unify knots (same degree required, no elevation) | BSD-3 | - | low (Coons/Gordon area) |
| geom_IAlgorithm.h/.cpp, geom_OPERATOR.h/.cpp, geom_IPlotter.h | base classes, progress, plotter | infrastructure | BSD-3 | - | none |

#### A6. Mobius `geom/clouds` (all files)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| geom_BuildAveragePlane.h/.cpp (70/67) | `Build` | PCA plane via `core_SolveCovarianceEigens` (3x3 covariance, general `Eigen::EigenSolver`, real parts) | BSD-3 | Eigen | low (ReShape `_pca_uv` uses an SVD) |
| geom_PointCloud.h/.cpp, geom_PositionCloud.h/.cpp (57/39, 172/229) | containers, bounds, load/save | point containers | BSD-3 | - | none |
| geom_SectionCloud.h/.cpp, geom_SectionLine.h/.cpp (107/183, 144/453) | polyline sections: `Split`, `Cut`, `Discrete`, `Interpolate`, `IsChainOf` | section-cloud utilities (no caller in AS `src`) | BSD-3 | - | low (ReShape has `recon/sections.py`) |
| geom_VectorField.h/.cpp (99/103) | `AddVector`, ... | vectors attached to a cloud | BSD-3 | - | none |

#### A7. Mobius code read because the above calls it

| file:function | role | licence | relevance |
|---|---|---|---|
| MB:geom/primitives/geom_BSplineSurface.cpp `InvertPoint` (`:848-937`) | point inversion: seed = midpoint of the support box of the nearest control point, then `Newton2x2` | BSD-3 | medium (parameterisation in B1) |
| ... `ComputeBendingEnergy` (`:1148-1176`) | thin-plate energy with (2p-1) x (2q-1) Gauss points per span | BSD-3 | medium |
| MB:geom/primitives/geom_PlaneSurface.cpp `ToBSurface` (`:172`), `TrimByPoints` (`:251-286`) | plane -> single Bezier span on [0,1]^2 (`bspl_KnotsUniform::Calculate(n=p)` gives no interior knot) | BSD-3 | medium (initial surface of `re-approx-surf`) |
| MB:core/blas/core_SolveCovarianceEigens.cpp | covariance PCA | BSD-3 | low |
| MB:core/base/core_Integral.cpp `gauss::Compute` (`:2051`) | Gauss-Legendre up to 61 points | BSD-3 | low (numpy has `leggauss`) |

#### A8. ReShape counterparts read

`RS:recon/freeform.py` (`_pca_uv` 56, `_lscm_uv` 71, `parametrise` 161, `_normalise` 221, `_knots` 236,
`_design` 262, `_second_differences` 279, `_solve` 320, `_factor` 352, `_edf` 393, `fit_freeform` 420),
`RS:recon/bsurface.py` (`closest` 83, `newton` 122, `_newton` 137), `RS:recon/groupspline.py`
(`freeform_fit` 19, `tube_fit` 51), `RS:recon/absorb.py`, `RS:recon/tube.py` (`density` 314,
`fit_tube` 382), `RS:edit/refit.py` (`refit` 156, `fit_bspline` 133, `region_mesh` 54),
`RS:edit/operations.py` (`merge_faces` 247, `_absorb` 237, `_one_surface` 303, `_outcome` 180,
`change_mm` 104), `RS:edit/parts.py` (`merge_in_parts` 103), `RS:kernel/edit_ops.py`
(`unify_same_domain` 129, `rebuild_faces` 194, `_chain_curve` 257), `RS:kernel/build.py`
(`bspline_surface` 115, `make_surface` 177), `RS:kernel/edit_surface.py`, `RS:kernel/edit_heal.py`
(`canonical_surface` 111, `_loop_face` 329, `fill_loops` 359), `RS:morph/faces.py` (`_refine` 165,
`_solve` 202, `solve_face` 261, `g1_correct` 353), `RS:morph/solve.py` (`lstsq_tsvd` 233, `r_factor`
248, `lexlsq` 332, `lsqi` 386, `second_differences` 457), `RS:geometry/bspline.py` (`project_points`
200, `insert_knots` 252, `refine_to_spans` 263, `clamp_and_elevate` 320, `extend_domain` 354).

---

### B. Deep dives

#### B1. `geom_ApproxBSurf` (Mobius) vs `recon.freeform` (ReShape)  [evidence: read]

**AS / Mobius implementation.** `MB:geom/approximation/geom_ApproxBSurf.cpp:86-317`.

- Functional (header `geom_ApproxBSurf.h:47`):
  `F = sum_k |s(u_k,v_k) - R_k|^2 + lambda * integral( s_uu^2 + 2 s_uv^2 + s_vv^2 ) du dv`.
  Normal equations `(M1 + M2) P = B`, with `M1_ij = sum_k N_i N_j` (`geom_ApproxBSurfMij.cpp:55-64`),
  `M2_ij = Integral(geom_FairBSurfAkl, pureFairing=true)` (`geom_ApproxBSurf.cpp:218-247`),
  `B_i = sum_k R_k N_i` (`geom_ApproxBSurfBi.cpp:51-62`). x, y, z share one matrix (3 RHS columns).
- Initial surface (`:95-104`, `:321-345`): if none is given, PCA plane (`geom_BuildAveragePlane`),
  trimmed to the points' projection +10 % (`TrimByPoints(points, 10)`), converted by
  `ToBSurface(3,3)`, which is a **single bicubic Bezier span on [0,1]^2** (4x4 poles:
  `geom_PlaneSurface.cpp:172-188` with `bspl_KnotsUniform::Calculate(n = p)`). APPSURF2 instead
  passes `PrepareInitialPlane` (B4): OCC plane parameterised in model units with uniform interior knots.
- Parameterisation (`:146-167`): every point inverted once onto the initial surface with
  `geom_BSplineSurface::InvertPoint` (tolerance 1e-6; seed = midpoint of the support box of the
  nearest control point, `geom_BSplineSurface.cpp:868-893`; Newton 2x2). If **any** inversion fails,
  the whole fit fails (`:155-163`). **No parameter correction**: the parameters never change after
  this step; there is no iteration anywhere in `Perform`.
- Knots: those of the initial surface; never refined. `re-approx-surf-inc` (`AS:cmdRE/cmdRE_Modeling.cpp:1689-1804`)
  despite its name performs one `Perform` call (no increments), default lambda 1e-5.
- Assembly: dense `Eigen::MatrixXd(dim, dim)` with `dim = nPoles` (`:183`), upper triangle over all
  pairs `(i, j >= i)`, each `M1_ij` summing over **all** data points (`geom_ApproxBSurfMij.cpp:55`)
  with an early "out of support" exit per point in `geom_BSurfNk::Eval` (`geom_BSurfNk.cpp:65-71`).
  Cost O(n_poles^2 * n_points) support tests plus hash-cache look-ups. The fairing matrix loops over
  all pole pairs too (O(n_poles^2) pairs, quadrature only over overlapping spans).
- Solve: `ColPivHouseholderQR` of the dense normal matrix (`:291-292`), O(n^3). In addition
  `eigen_M_mx.determinant()` (a second O(n^3) factorisation) is computed and printed on every call
  (`:252`), plus `std::cout << "Dimension"` (`:173`).
- Pinned poles (`:303-314`; rationale in `geom_ApproxBSurf.h:53-62`): pinned poles stay unknowns of
  the system; after the solve their computed values are **discarded** and the initial ones kept. The
  free poles are therefore optimal for a boundary different from the one imposed.
- Robustness devices: rank-revealing QR (so an under-determined system with lambda = 0 still returns
  a "basic" solution, i.e. arbitrary values, often 0, for poles without data; `re-approx-surf`
  defaults to lambda = 0, `cmdRE_Modeling.cpp:1568`); nothing else (no regularisation floor, no
  residual check).
- Defects found (see B9): 1e-4 parameter-cell cache in `geom_BSurfNk`; quadrature not exact for
  bicubic (B2); progress-init precedence bug (`:179`).

**ReShape implementation.** `RS:recon/freeform.py`.

- Parameterisation: PCA projection accepted only if one-to-one (no triangle flipped, tilt < 80 deg,
  `_pca_uv` 56-68, SVD of centred points), else LSCM with two pinned vertices (`_lscm_uv` 71-119,
  sparse normal equations, `spsolve`); flipped results rejected (`parametrise` 161-180). Creases can
  be cut open (`cut_open` 122-150); wrapped regions are split (`_wrap_axis` 183-211).
- Domain: principal axes, unit square with a 4 % margin (`_box` 214-218, `_normalise` 221-230).
- Knots: clamped cubic, spans placed at equal shares of a blend 0.4 uniform + 0.6 data ECDF
  (`_knots` 236-248, i.e. denser where the tessellation is denser); tubes use a curvature^(3/4)
  density (`RS:recon/tube.py:314`, `fit_tube` 382-461).
- Penalty: discrete second differences of the pole grid along u, v and mixed, scaled by the **mean**
  spacing `hu = ext_u/(nu-3)` (`_second_differences` 279-305); weight
  `lam = smooth * (hu*hv)^2 * m / n_poles` (`_solve` 333): dimensionless, scale-invariant.
- Solve: sparse design matrix B (16 non-zeros per row, `_design` 262-276), `M = B^T W B + lam D^T D`
  (+ facet rows), sparse LU (`_factor` 352-390; banded natural-order LU for closed surfaces).
- Parameter correction: `corrections = 2` rounds; after each solve every vertex (and facet point) is
  re-projected by Newton (`fit_freeform` 474-486; `bsurface._newton` 137-176 with Gauss-Newton fallback
  where the Hessian is indefinite, trust region option).
- Tolerance control: knot divisions 6..76 tried until the largest orthogonal vertex distance is
  within `target_share * tol` or the pole budget (6000) is spent (466-507); optional MDL selection
  (493-503). The caller accepts only fits within tau that pass the facet test
  (`groupspline.freeform_fit` 40-47).

**Comparison** (dimension by dimension; all "read"):

| aspect | Mobius `geom_ApproxBSurf` | ReShape `fit_freeform` / `_solve` | evidence |
|---|---|---|---|
| functional | points + lambda * continuous thin plate (quadrature, see B2) | points (+ facet points) + lam * discrete second differences (mean spacing) | ApproxBSurf.h:47; freeform 279-305 |
| parameterisation | one projection onto the initial surface; no fold check | PCA if one-to-one else LSCM; fold rejected | ApproxBSurf.cpp:146-167; freeform 161-180 |
| parameter correction | none | 2 Newton re-projection rounds per grid | ApproxBSurf.cpp (no loop); freeform 474-486 |
| knots | fixed (initial surface; uniform or single span) | ECDF-blended, refined 6..76 divisions; tubes curvature density | AppSurfUtils.cpp:262-287; freeform 236-248, 466 |
| tolerance | none measured | max orthogonal distance <= share of tol, facet test | freeform 504-507; groupspline 40-47 |
| solver | dense col-pivot QR of normal matrix + extra determinant, O(n^3) | sparse LU of normal matrix (banded for closures) | ApproxBSurf.cpp:252,291; freeform 352-390 |
| assembly cost | O(n_poles^2 * n_points) | O(n_points * 16^2) sparse products | Mij.cpp:55; freeform 262-276, 335 |
| lambda units | absolute (depends on the parameter scale of the initial surface) | dimensionless (scaled by spacing and counts) | ApproxBSurf.cpp:218-247; freeform 333 |
| constraints | pinned poles overwritten after an unconstrained solve | none in recon (edges come from surface intersection); in the morph: lexicographic exact constraints (`lexlsq`) or LSQI | ApproxBSurf.cpp:303-314; RS:morph/solve.py:332-455 |
| failure handling | any inversion failure aborts | non-finite solution -> None; caller falls back | ApproxBSurf.cpp:161; freeform 341-346 |

Conclusion with evidence: on every algorithmic step listed, ReShape's fitter contains a step that
Mobius lacks (parameter correction, adaptive knots, tolerance loop, fold-safe parameterisation, sparse
solver). Speed and accuracy were **not measured**; the speed statement is by complexity (dense
O(n^3) vs sparse banded). Both solve normal equations (squared condition number); neither is more
stable on that count. ReShape is **not reinventing** something available: pythonocc has no scattered
data penalised least-squares surface fitter (`GeomAPI_PointsToBSplineSurface` needs a grid; GeomPlate
interpolates), and Mobius' version needs Eigen and would be slower.

What Mobius has that ReShape lacks: the **continuous** energy (B2), and the continuous-L2 deviation
form used by the fairing operator (B3).

Licence: BSD-3, portable with attribution. Integration: do not port the fitter; reuse the functional
only (C1).

#### B2. Thin-plate energy: `geom_FairBSurfAkl` / `geom_FairBSurfCoeff::Integral` vs ReShape's second differences  [read]

**Mobius.** `MB:geom/fairing/geom_FairBSurfCoeff.h:83-122` integrates
`lambda * (N_k,uu N_l,uu + 2 N_k,uv N_l,uv + N_k,vv N_l,vv)` (`geom_FairBSurfAkl.cpp:63-81`) span by
span over the common support of N_k and N_l, skipping zero-length spans, with Gauss-Legendre of
`max(p,3)` x `max(q,3)` points. For a bicubic the `uu` term is degree 2 in u but degree 2q = 6 in v
per span; 3-point Gauss is exact only to degree 5, so the `uu` and `vv` blocks (and the `N_k N_l` mass
term of `geom_FairBSurf`) are **slightly under-integrated** (the `uv` block, degree 4 x 4, is exact).
`geom_BSplineSurface::ComputeBendingEnergy` uses 2p-1 = 5 points (`geom_BSplineSurface.cpp:1153`),
so Mobius reports energies with a different rule than it minimises. The matrix is still positive
semi-definite (positive weights). Assembly is pairwise (O(n^2) pair loop) with basis values from
`geom_BSurfNk` (cached, see B9 for the cache defect).

**ReShape.** `RS:recon/freeform.py:279-305`: rows `(+1,-2,+1)/hu^2`, `(+1,-2,+1)/hv^2`, mixed
`sqrt(2)(+1,-1,-1,+1)/(hu hv)` with `hu, hv` the **mean** span lengths. For uniform cubic knots (away
from the clamped ends, where the knot differences shrink) the second-difference/h^2 values are exactly
the control values of S'' (a linear spline), so the discrete
sum equals the thin-plate integral up to replacing the linear-spline mass matrix (1/6, 4/6, 1/6) by a
lumped one: a consistent approximation. With non-uniform knots it is not: the true control values of
S'' scale with the local spans, so the per-span weight of the discrete penalty is off by roughly
(h_local / h_mean)^3. ReShape's knots are non-uniform by design (`_knots` 236-248: the 0.6 ECDF share
gives span ratios of several to one between densely and sparsely tessellated parts; the 4 % margin
has no data and gets the widest spans). `RS:morph/solve.py:457-471` uses **unscaled index** second
differences (no spacing at all) for the morph's smoothness rows (`faces.py:239`), on native CAD knots
and after local midpoint refinement (`faces.py:165-180`), i.e. on knot vectors whose spans differ by
powers of two or more.

**Comparison.** Mobius' functional is (nearly) exact and parameterisation-consistent; ReShape's is a
lumped, mean-spacing approximation in recon and a pure index operator in the morph. Mobius' assembly
is O(n^2) and its quadrature under-integrates; both are avoidable. Whether the inexact operator costs
accuracy or fairness at 0.10 mm in ReShape is **undecided**: in recon the penalty is a small
regulariser (`smooth = 1e-4`, and 1e-7 in MDL mode, freeform 446-447), so the effect may be confined
to data-free poles (margin, holes) and to the morph's sparse-data faces where the S rows matter
(`solve.py:398-403` docstring cites SimJEB 22 face 673).

**Better implementation than either** (proposed for C1): for a tensor-product spline the energy
factorises exactly:
`E = p^T [ (ev/eu^3) G2u (x) G0v + (2/(eu ev)) G1u (x) G1v + (eu/ev^3) G0u (x) G2v ] p`
with 1D Gram matrices `Gd[i,k] = integral N_i^(d) N_k^(d)` (banded, bandwidth p) computed **exactly**
by (p+1)-point Gauss per span with `geometry.bspline.basis_ders`, `(x)` the sparse Kronecker product
(ReShape's pole order `iu*nv + iv` matches `kron(Au, Bv)`), and `eu, ev` the physical extents
(ReShape's `ext`). Assembly is O(n), exact, sparse (49 non-zeros per row for bicubic). Periodic/C0
closures: integrate the unrolled basis over [0,1] and fold with the `umap` matrix (`G_f = F^T G F`).

Licence: the idea and functional are textbook (Weiss et al. 2002); nothing needs to be copied.

#### B3. Fairing operators `geom_FairBSurf`, `geom_FairBCurve` and their uses  [read; ReShape counterpart: none]

**Surface** (`MB:geom/fairing/geom_FairBSurf.cpp:72-212`): unknowns are displacements D of the
**free** poles (pinned poles removed from the system: `:121-146`, `:156-175`, a correct
elimination since D = 0 there). Minimises `integral |D|^2 dudv + lambda * E_tp(S + D)` (continuous
mass term `N_k N_l` when `pureFairing = false`, `geom_FairBSurfAkl.cpp:77-78`; RHS
`-lambda integral S'' . N''`, `geom_FairBSurfBk.cpp:63-81`). Dense QR (`:183-184`). The deviation term
integrates over the whole untrimmed parameter domain, not the trimmed face. `fair-surf`
(`cmdEngine_Editing.cpp:1856-1957`) pins the outermost pole rows unless `-relax` (G0 at natural
boundaries only; a trimmed face's edges are not held). `test-fair` (`cmdMisc.cpp:~1957-2044`) pins the
poles of the knot cells crossed by the trimming pcurves (all p rows backwards), a coarse but
trim-aware variant (for every sample of the trimming pcurves it pins the pole indexed by the
sample's knot spans and the p (q) poles before it along u (v): an L-shaped subset, not all poles of
the cell). `asiAlgo_PlateOnEdges` (`:249-281`) fairs the GeomPlate result with the outer
pole rows pinned: the plate's boundary edges are interior curves of the plate surface's domain, so
this pinning does **not** hold the edges and the faired surface can leave them (inferred from the
GeomPlate construction; not measured).

**Curve** (`geom_FairBCurve.cpp:75-227`): first and last pole fixed (`:58-59`), functional
`integral (D^2 + lambda (C + D)''^2) du`, (2p-1)-point Gauss per span (exact), dense dim x dim matrix
with **all** pairs integrated over **all** spans (`:95-121`, O(n^2 * spans) with no support skipping).
Used for skinning directrices in the 2019 blade pipeline (`RE_SkinSurface`,
`cmdRE_Modeling.cpp:786-802`; paper: "fairing-enhanced skinning", functional (3)), for RE edges
(`asiEngine_BuildEdgeFunc.cpp:60`) and `fair-curve`.

**ReShape counterpart:** none as an operator. The morph's LSQI smooth-correction rows
(`RS:morph/solve.py:420-422`) and recon's penalty are regularisers inside fits, not a fairing step.
Curve fitting of edge runs (`RS:kernel/edit_ops.py:257-277`) uses `GeomAPI_PointsToBSpline` without
fairing.

**Assessment.** The operator is mathematically sound (correct elimination, continuous norms). Its
limitations for ReShape's use: no tolerance control (lambda fixed by the user), boundaries held only at
natural pole rows, dense solve. A ReShape "Fair Face" edit would need trace constraints along trimmed
edges and a lambda chosen against the 0.10 mm budget (C6). Licence BSD-3; reimplement, do not port.

#### B4. APPSURF2 (`asiAlgo_AppSurf2`, `asiAlgo_AppSurfUtils`) vs ReShape's fill and Merge Faces  [read]

**AS pipeline** (`AS:asiAlgo/appsurf/asiAlgo_AppSurf2.cpp:80-188`):

1. `PrepareConstraints` (`AppSurfUtils.cpp:294-362`): each edge sampled with `GCPnts_UniformAbscissa`
   at step `prec` (default `m_fEdgeDiscrPrec = 1.0` model unit, `AppSurf2.cpp:63`), endpoints forced;
   duplicates within `0.5*prec` removed by an `NCollection_CellFilter`; extra (interior) points
   appended unfiltered. Boundary points and interior points get the **same weight**.
2. `PrepareInitialPlane` (`AppSurfUtils.cpp:183-290`): `GeomLib::AxeOfInertia` plane of the constraint
   points (null if singular), bounds of their projections enlarged by 0.1 %, converted to a B-spline,
   degree raised to (degU, degV) (default 3), `numKnots - 2` **uniform** interior knots inserted
   (default 2 knots = a single span). Parameters are in model units.
3. `geom_ApproxBSurf::Perform(lambda)` with lambda = 0.01 default (`AppSurf2.cpp:64`) (B1).
4. Face: edges -> wire (`ConnectEdgesToWires`, 1e-3), `BRepBuilderAPI_MakeFace(support, wire, false)`,
   `ShapeFix_Shape` (no maximum tolerance set). Validity check at `:179-184` uses the **output
   parameter `face` (still null) instead of `newF`**: `HasAllClosedWires` on a null face iterates
   nothing and returns true (`AS:asiAlgo/auxiliary/asiAlgo_CheckValidity.cpp:1021-1039`), so every
   face is accepted unchecked.

Consequences: the surface only approximates the boundary (soft constraints), so the original edges
are not on it; ShapeFix projects pcurves and raises tolerances to the gap, unbounded and unreported.
No tangency to neighbouring faces. The PCA plane parameterisation has no fold check (a loop spanning
more than a hemisphere around the plane normal folds). Uniform knots, no refinement, no deviation
measurement.

**ReShape counterparts.**

- Filling a hole: `RS:kernel/edit_heal.py:_loop_face` 329-356: `BRepLib_FindSurface` plane within tol,
  else `BRepFill_Filling(3, 30, 3, ..., 1e-5, min(1e-4, 0.01 tol))` with **G1** to the neighbour along
  edges that were smooth and C0 elsewhere; `fill_loops` 359-405 sews and checks the solid
  (`edit_ops.finish`). The edges are interpolated by construction (GeomPlate tolerance), tangency is
  enforced, validity is checked. No fallback exists when `BRepFill_Filling` fails (`:350-355`).
- Replacing faces by one surface: `RS:edit/operations.py:_one_surface` 303-316 -> `RS:edit/refit.py:refit`
  156-176 (mesh of the faces, analytic first, then B-spline with search budgets 1, 2, 3 x tol) ->
  `RS:kernel/edit_ops.py:rebuild_faces` 194-240 (original boundary edges kept, `ShapeFix_Face` with
  `SetMaxTolerance(tol)`, `BRepCheck_Analyzer`, both orientations and periodic/clamped forms tried) ->
  `_outcome` 180-226 (two-sided measured change, tolerance and validity gates).

**Comparison.** For gap filling, ReShape's route interpolates the boundary and adds G1 (OCC GeomPlate),
APPSURF2 approximates both and adds nothing at the boundary; ReShape checks validity, APPSURF2's check
is a no-op (code evidence above). APPSURF2's one capability ReShape's fill lacks is **interior data
points** (e.g. points of a removed face, or mesh points), but `BRepFill_Filling` accepts point
constraints too (`Add(gp_Pnt)`), and ReShape's Merge Faces refit already fits the faces' own
tessellation. The idea worth keeping is a **fallback** for loops `BRepFill_Filling` cannot fill, done
with exact boundary constraints instead of soft points (C5). Frequency of such failures: undecided
(test in C5).

#### B5. JOINSURF (`asiAlgo_JoinSurf`) vs Merge Faces  [read]

**What it does** (`AS:asiAlgo/appsurf/asiAlgo_JoinSurf.cpp:415-893`):

1. Exactly 2 faces whose surfaces are `Geom_BSplineSurface` (`:428-454`); the faces' trimming is
   ignored: everything uses the surfaces' natural bounds (`S->Bounds`, `:461`).
2. Joint search (`:481-535`): for each of S1's four boundary isos, `PatchJointAdaptor::AnalyzeJoint`
   (`AS:asiAlgo/re/asiAlgo_PatchJointAdaptor.cpp:50-131`) projects the iso's midpoint on S2, requires
   the 3D gap to be below `tolShift = 10 * 1e-4 * min(param ranges)` (a 3D distance compared with a
   **parameter-range** tolerance, `:74-83`), and decides which S2 iso it is from a small parameter
   shift. The first match wins; a partial overlap is not handled.
3. Guide origins: the joint iso split into `numGuides` points (`GCPnts_QuasiUniformAbscissa`,
   `:545-560`, default 2 in the command, `cmdEngine_Modeling.cpp`), inverted on S1 and S2 to obtain the
   cross-iso parameters (`:567-620`).
4. Both surfaces trimmed back from the joint by `m_fBndOffset` **in parameter units** (default 1.0,
   `:626-737`); on a [0,1]-parameterised surface the default consumes it and the call fails. Copy-paste
   bugs: S2 is segmented with **S1's** `vMin` at `:705` and `:718`; the S1 v-max case lacks the `Prec2d`
   check the others have (`:671`).
5. Profiles: `numProfiles + 2` isolines parallel to the joint on each trimmed surface, uniform in
   parameter (`:746-788`).
6. Guides: the cross isolines on the trimmed S1 and S2 at the inverted parameters, joined across the
   removed strip by a **cubic Bezier bridge** whose end tangents are the isos' unit tangents scaled by
   gap/4 (`JoinCurves`, `:298-312`), concatenated (`ConcatCurves`: end poles snapped to their midpoint,
   `GeomConvert_CompCurveToBSplineCurve`, `:197-205`), then interior knots removed with
   `RemoveKnot(..., tol = ConcatCurvesTol = 1.0)` model unit (`:60`, `:67-84`, `:370`): the guides may
   move by up to 1 mm, ten times ReShape's tolerance.
7. Network ordered by a General Fuse intersection (`OrderCurveNetwork`, `AppSurfUtils.cpp:663-752`) even
   though every crossing parameter is known by construction (profiles and guides are isolines of the
   same surfaces).
8. Gordon surface (`asiAlgo_BuildGordonSurf::Build`): each curve re-interpolated as a cubic through 100
   arc-length samples (`BuildGordonSurf.cpp:1437-1452`), skinning + tensor interpolation.
9. `m_fMaxError` is initialised (`:410`) and never computed; `join-surf` prints 0. The command only
   draws the surface (`ENGINE_JoinSurf`, `cmdEngine_Modeling.cpp:3126-3240`): the part is not edited.

**Continuity guaranteed:** the result is one surface built from C2 cubic curves (Gordon of cubic
re-interpolations), so it is smooth inside; across the old joint the shape is the Bezier bridge
blend, G1 to the trimmed originals at the strip ends only up to the re-interpolation and the 1.0 knot
removal. **No positional guarantee**: the strip of width `m_fBndOffset` around the joint is replaced
by a blend and the deviation from S1/S2 there is neither bounded nor measured; elsewhere the surface
interpolates the sampled isolines only (between them, unmeasured).

**ReShape Merge Faces** (`RS:edit/operations.py:247-300`): any number of faces, trimmed or not, any
surface types: (1) exact `ShapeUpgrade_UnifySameDomain` for faces on one surface; (2) all faces onto
the largest face's surface if within tol; (3) simplest analytic refit; (4) one B-spline (tube or patch)
fitted to the faces' tessellation (`refit.py`), rebuilt on the **original** outer edges
(`rebuild_faces`), refused across sharp edges (`_sharp_sides` 319-342), (5) two-part merge for
blades (`parts.py`). Every result is gated by the measured two-sided change (`change_mm` 104-124,
`_outcome` 201-205), edge tolerance (`:206-211`) and validity (`:222`).

**Comparison:** ReShape covers JOINSURF's use case (two smooth B-spline faces) with error control and a
topological result; JOINSURF has neither (code evidence above). Continuity class: ReShape's refit is a
single C2 bicubic over the union, the same class as JOINSURF's. What neither has: an **exact** join
when two B-spline surfaces share a full iso boundary and are pole-compatible after knot unification
(pole-net concatenation, joint knot multiplicity p, then tolerance-bounded knot removal). ReShape
currently sends such pairs to a refit: UnifySameDomain does not merge faces on two different surface
objects, and `_absorb` fails because the smaller face has no orthogonal foot on the larger face's
untrimmed surface (`edit_surface.surface_distance` returns inf, `:62-72`) (inferred from the code; not
run). The knot-unification step exists in AS (`PatchJointAdaptor::UnifySurfaces`/`insertKnots*`,
`IsJointCompatible` pole check at `:216-261`). Candidate C2. Licence BSD-3 for PatchJointAdaptor; the
`ConcatCurves`/`GetReversedParameters`/`SegmentCurve`/`GetCurveCopy` helpers should be treated as
LGPL-derived (inferred) and not copied; pythonocc offers the OCC originals.

#### B6. UNTRIM (`asiAlgo_UntrimSurf`) vs ReShape  [read; ReShape counterpart: none]

**What it does** (`AS:asiAlgo/appsurf/asiAlgo_UntrimSurf.cpp:81-333`):

1. One face; its surface converted to a B-spline on the face's UV box if analytic (`:103-140`).
2. Exactly 4 user-given edges (`sortEdges` `:337-553`): opposite rails found as the edge with no
   endpoint within `tol3d = 1e-2` (absolute model units, `:349`) of the first; orientation by the sign
   of mid-tangent dot products and four corner-matching cases.
3. Rails degree-raised to max(3, p) (`:160-171`), then **re-interpolated anyway as cubics** through 100
   arc-length points with chord-length parameters and averaged knots (`reapproxCurves` `:557-621`,
   `geom_InterpolateMultiCurve`): the elevation is wasted, and the rails are interpolations of the
   edges, not the edges.
4. Bilinear Coons patch of the four rails (`:182-200`).
5. `numU + 2` and `numV + 2` isolines of the Coons patch (default `numU = numV = 2`; the dialog uses
   `SuggestIsoCount` = poles - 2 capped at 15, `AppSurfUtils.cpp:152-179`) projected onto the original
   surface (`ShapeConstruct_ProjectCurveOnSurface`, precision 1e-3, `:255-304`), 3D curves rebuilt
   (`BRepLib::BuildCurve3d`, C1, degree 3, 300 segments).
6. Gordon surface through the projected network (`:314-320`), again 100-point cubic re-interpolations.
7. Deviation measured **one-sided** (result -> original) on an 11 x 11 parameter grid
   (`MeasureDeviation` `AppSurfUtils.cpp:445-524`) and only reported; no refinement loop; the result
   face is natural-bounded and not sewn back.

**Meaning:** a trimmed face is replaced by a surface whose natural boundary is (approximately) the
face's four edges, so the edges become isos. **ReShape** has no such operation. The relevance is the
Mode 3 morph: on a trimmed face "an edge is a trimming curve, not an isoparametric boundary" so
"the edge control points" are not a subset of the unknowns (`RS:morph/solve.py:4-13`); ReShape solves
this with LSQI (`solve.py:386-455`) and documents residual cases (SimJEB 9 face 215, 148 face 306 at
0.05 mm with a 3x3 net: data misfit 0.77 mm, `solve.py:393-410`). On an untrimmed 4-sided face the
boundary rows are determined by the edges and Gaun's Eq. 38 is exact (`faces.py:13-17`). Whether
untrimming such faces first would reduce the morph's boundary residuals within budget is
**undecided** (C4 gives the test). AS's construction should not be ported (fixed counts, absolute
1e-2, discarded elevation, one-sided 121-point check, no sewing); a ReShape version would be a
constrained least-squares refit with error control (C4). Licence BSD-3.

#### B7. RE glue: `re-approx-surf`, `BuildPatchFunc` (2019 pipeline) vs ReShape's constrained solves  [read]

- `RE_ApproxSurf` (`cmdRE_Modeling.cpp:1552-1686`): degrees or `-init` surface, `-lambda` (default 0),
  `-pinned` pins the four outer pole rows (`:1638-1654`); `-pinned2` is advertised in the help
  (`:2184`) but not implemented.
- `asiEngine_BuildPatchFunc::approxMeshNodes` (`:348-398`): the 2019 RE pipeline (paper 12, Slyadnev
  and Turlapov): Coons patch from the contour curves (`asiEngine_RE::FillPatchCoons`), then the mesh
  nodes inside the contour approximated with the outer pole rows pinned and fairing lambda. Since
  pinning overwrites rather than eliminates (B1), the interior is solved for the unconstrained boundary
  rows and then combined with the Coons rows: near the boundary the fit is not the constrained optimum
  (code evidence `geom_ApproxBSurf.cpp:303-314`; the header justifies it by oscillations observed when
  pinned poles were dropped from the system, `geom_ApproxBSurf.h:53-62`).
- The Coons patch is usually on [0,1]^2 (`geom_UnifyBCurves::Perform` reparameterises to [0,1] when the
  curves are incompatible), which is where the `geom_BSurfNk` 1e-4 cell cache matters (B9).

**ReShape:** `RS:morph/solve.py:lexlsq` 332-383 solves boundary equations first by truncated SVD and
the data in their null space (exact elimination, Gaun Eq. 38 generalised); `lsqi` 386-455 raises a
Lagrange multiplier until every boundary collocation point is within `bnd_disc`, with QR-reduced data
(`r_factor` 248-263) and truncated SVD (`lstsq_tsvd` 233-245, Gaun's rcond). Both are mathematically
the constrained optimum, which AS's pinning is not. ReShape stronger on this point by code evidence;
nothing to port.

#### B8. Utilities  [read unless noted]

| AS / Mobius | ReShape | comparison |
|---|---|---|
| `geom_BuildAveragePlane` / `asiAlgo_PlaneOnPoints` / `GeomLib::AxeOfInertia`: covariance + `Eigen::EigenSolver` (general, real parts) | `freeform._pca_uv` 56-68: SVD of centred points | ReShape avoids forming the covariance (no squaring) and uses an orthogonal decomposition; Mobius' general (non-symmetric) solver may return non-orthogonal vectors for repeated eigenvalues and only rejects nearly parallel ones (cross product below `Resolution3D`, `core_SolveCovarianceEigens.cpp`). Low impact. |
| `geom_BSplineSurface::InvertPoint`: nearest-pole support-box seed + Newton | `bsurface.closest` 83-120: seeds from 6 nearest region vertices, retries beyond 1e-3 mm, last resort a 200x200 grid of surface points; Newton with Gauss-Newton fallback | ReShape's multi-seed search handles multiple sheets and seams; Mobius aborts the fit on a failed inversion. |
| `AppSurfUtils::MeasureDeviation` (cloud: all `Extrema_ExtPS` extrema; surf-surf: 11x11 one-sided) | `operations.change_mm` 104-124: tessellation vertices + up to 3000 area-weighted interior samples projected on the faces, both directions, `BRepDistance` | ReShape's measure is two-sided and denser. |
| `AppSurfUtils::SampleByArcLength` (true arc length via `GCPnts_AbscissaPoint`) | `edit_ops._chain_points` 246-254: parameter-uniform 24 points per edge; deviation checked at the same points (`_chain_curve` 273-276) | AS is more robust on badly parameterised edges; in ReShape a deviation between samples is caught later by the edge-tolerance gate of `_outcome` (`:206-211`). Low; noted for the edge area. |
| `extend-surf` = `GeomLib::ExtendSurfByLength(BS, L, cont=1, ...)` | `geometry.bspline.extend_domain` 354-366: exact polynomial continuation of the end spans (collocation at new Greville points) | ReShape's extension is the same polynomial (C-infinity across the old boundary, exact inside) and suits its use (trim curves slightly outside the box, `morph/transfer.py:154`); GeomLib's controls 3D length and continuity and behaves better for long extensions (cubic extrapolation can curl). Undecided for long extensions; not needed now. |
| `insert-knot(s)-surf-u/v`: OCC/Mobius Boehm, `insert-knots` uniform | `insert_knots` 252-260 (Boehm), `refine_to_spans` 263-279 (midpoints of longest spans), morph `_refine` 165-180 (spans holding measured errors) | equivalent algorithm; ReShape places knots by error, AS uniformly. |
| `convert-to-bsurf`, `make-surf -spl`: `GeomConvert`, `ShapeCustom` | `kernel.convert`, `clamp_and_elevate` 320-333 | equivalent. |
| `re-purify-cloud` (`asiAlgo_PurifyCloud`, cell-filter dedup), `re-sample-part` (`asiAlgo_Cloudify`) | `edit_surface.sample_faces`, scipy `cKDTree` | equivalent; low. |
| `geom_MakeBicubicBSurf` (Hermite corner data) | none | low relevance. |
| `geom_UnifyBCurves` (same degree required) | `clamp_and_elevate`, `insert_knots` | low. |

#### B9. AS / Mobius defects found while reading (reasons not to port verbatim)

1. `MB:geom/common/geom_BSurfNk.cpp:76-150, 164-255`: values cached per **1e-4 parameter cell**.
   (a) Two parameters in one cell share the first one's value: an evaluation error equivalent to a
   parameter shift of up to 1e-4 x the parameter unit (negligible for APPSURF2's mm-parameterised
   plane; about 0.01 mm on a 100 mm patch parameterised on [0,1]^2, e.g. the Coons initial surface of
   B7, which is 10 % of a 0.10 mm budget). (b) `Eval` caches zero derivatives (`:144-149`); a later
   `Eval_D2` in the same cell (the fairing quadrature runs after the data matrix on the **same**
   `m_Nk` objects, `geom_ApproxBSurf.cpp:183-247`) returns zero second derivatives. (c) `long(val)`
   truncates toward zero, so the cell at 0 is twice as wide; the hash `i ^ j` collides for (i,j),(j,i)
   (performance only).
2. `MB:geom/fairing/geom_FairBSurfCoeff.h:88-89`: `max(p,3)` Gauss points under-integrate the bicubic
   `uu`, `vv` and mass blocks (B2).
3. `MB:geom/approximation/geom_ApproxBSurf.cpp:252`: determinant (O(n^3)) printed on every call;
   `:179` `nPoles + (lambda > 0) ? nPoles : 0` parses as `(nPoles + (lambda > 0)) ? nPoles : 0`
   (progress only).
4. `AS:asiAlgo/appsurf/asiAlgo_AppSurf2.cpp:180-184`: validity check on the wrong (null) face; always
   accepts.
5. `AS:asiAlgo/appsurf/asiAlgo_JoinSurf.cpp:705, 718`: S2 segmented with S1's `vMin`; `:671` missing
   `Prec2d` check; `m_fMaxError` never computed; offsets and knot-removal tolerance in fixed units
   (1.0 parameter unit, 1.0 model unit).
6. `AS:asiAlgo/re/asiAlgo_PatchJointAdaptor.cpp:74-83`: 3D gap compared with a parameter-range
   tolerance.
7. `AS:asiAlgo/appsurf/asiAlgo_AppSurfUtils.cpp:419`: min/max reset at `i == 1` instead of
   `i == 0`, so point 0's deviation is discarded for both the minimum and the maximum.
8. `AS:cmdRE/cmdRE_Modeling.cpp:2184`: `-pinned2` documented, not implemented; `re-approx-surf-inc` is
   not incremental.

---

### C. Ranked improvement candidates (from this area)

AS has nothing to offer ReShape in this area on **speed** (its fitter is dense O(n^3) with O(n^2 m)
assembly; ReShape's is sparse) or on **adaptive knot insertion** (AS uses fixed uniform knots;
ReShape refines by tolerance in recon and by measured error in the morph). The candidates below
take AS's *ideas* where ReShape has a gap and reimplement them with ReShape's numerics; none ports
Mobius/AS code verbatim and none adds a dependency.

#### C1. Exact thin-plate energy (Kronecker Gram matrices) for recon and morph smoothing

- **What:** a helper in `RS:geometry/bspline.py` (OCC-free, ~50 lines; module 379 -> ~430 lines):
  `gram_1d(knots, p, d)` (exact, (p+1)-point `numpy.polynomial.legendre.leggauss` per span over
  `basis_ders`) and `thin_plate(uknots, vknots, p, q, eu, ev)` (B2 formula, `scipy.sparse.kron`).
  Use it in `recon/freeform._solve` (`M = B^T W B + lam * F^T TP F`, replacing `_second_differences`;
  freeform.py shrinks by ~25 lines) and as the smoothness rows of `morph/solve.lsqi` (rows from a
  Cholesky factor of the face's Gram, or Gauss-point rows `sqrt(w) N''`), replacing the index
  `second_differences` (`solve.py:457-471`, `faces.py:239`). Calibrate `lam` once so that on uniform
  knots the new penalty equals the old one (keeps `smooth` semantics).
- **Expected benefit:** geometry quality and robustness: smoothing independent of knot spacing and
  correctly weighted between u, v and mixed terms; better-behaved data-free poles (4 % margin, holes,
  trimmed-away cells); in the morph, smoothing that does not change with local refinement or native
  CAD knot spacing. Also the prerequisite for C3, C5, C6. Magnitude **undecided**.
- **Evidence:** B2 (non-uniform knots by design in `_knots` 236-248; mean-spacing scaling 329-333;
  unscaled index differences in the morph; Mobius' continuous functional as reference).
- **Effort:** 6-10 h including unit tests. **Risk:** low-medium: every freeform result changes
  slightly; re-baseline from a clean export on 3-5 cases.
- **Test:** (1) unit: Gram vs 20-point Gauss on random non-uniform knots, relative error < 1e-12;
  periodic fold vs direct periodic evaluation. (2) four cases at 0.10 mm, old vs new: a Mode 1 freeform
  region with strongly non-uniform tessellation density, a region with a hole, a tube (periodic), and
  the morph face SimJEB 22/673 (held-out node error). Compare max/RMS residual, refinement rounds,
  bending energy, largest curvature in the margin, time. Keep only if no case worsens beyond noise.

#### C2. Exact join of B-spline faces whose surfaces share a full iso boundary (Merge Faces route)

- **What:** a new route in `RS:edit/operations.merge_faces` after "exact" (UnifySameDomain) and before
  `_absorb`: for two selected faces on non-rational (or equal-weight) B-spline surfaces, detect a shared
  full boundary iso (3D test in mm on both isos' poles, as `PatchJointAdaptor::IsJointCompatible`
  `:216-261` does, but with the edit tolerance), orient/reverse/transpose, raise to a common degree,
  unify the cross-direction knots (`InsertUKnots`/`InsertVKnots`, as `PatchJointAdaptor::insertKnots*`),
  scale the second surface's parameter range so the cross-boundary derivative magnitudes match
  (maximises later knot removal), concatenate the pole nets with the joint knot at multiplicity p, then
  `Geom_BSplineSurface.RemoveUKnot(index, m, 0.5 * tol)` down as far as it succeeds. Rebuild with the
  existing `rebuild_faces` on the union's outer edges (the faces may stay trimmed: only the two
  surfaces must share the iso). Pairwise for strips of more faces. New OCC module
  `RS:kernel/edit_join.py` (~200 lines).
- **Expected benefit:** geometry quality (zero or sub-micron change instead of a refit within the
  tolerance; poles of the originals instead of a new net), speed (no tessellation and fitting),
  capability for imported multi-patch B-spline models (C0/C1 splits).
- **Evidence:** B5: no exact route for two different surface objects in ReShape today; JOINSURF is
  approximate and unmeasured, so this is not a port of JOINSURF but of its knot-unification step.
- **Effort:** 10-14 h. **Risk:** low: the result passes through the unchanged `_outcome` gates
  (change, tolerance, validity); applicability limited to compatible iso joints.
- **Test:** (1) a solid whose face is replaced by two faces on two `Segment` copies of one B-spline
  split at an interior iso (distinct surface objects): expect one face, change < 1e-6 mm, knot removal
  back to the original knot vector. (2) a model with a C1-split B-spline pair (from the CAD-repair test
  set, if one exists): compare against today's refit route: change_mm, poles, time.

#### C3. Fairness at fixed tolerance: lambda continuation in `fit_freeform` / `fit_tube`

- **What:** after the accepted grid is found, re-solve with `smooth` raised by factors of 10 (with the
  same parameter corrections) and keep the largest value whose max residual is still within
  `target_share * tol` and whose facets pass the caller's test; optional per call (Merge Faces refit,
  Mode 1). Mobius' and the paper's use of lambda as a fairness control (APPSURF2 default 0.01;
  paper 12, Figs. 15-16: deviation grows with lambda, bending energy falls) is the source of the idea.
- **Expected benefit:** geometry quality (lower bending energy, fewer curvature wiggles) at unchanged
  tolerance; today `smooth = 1e-4` only "keeps the system regular" (freeform 446-447).
- **Evidence:** freeform 427, 446-447 (fixed small penalty); no fairness criterion anywhere in recon.
- **Effort:** 4-6 h. **Risk:** low for accuracy (acceptance unchanged); time +2-4 solves per region.
- **Test:** four freeform regions (blade side, SimJEB freeform, a fillet-like strip, a tube): bending
  energy (via the C1 Gram), largest curvature on 10^4 samples, max residual (must stay within target),
  facet test, time.

#### C4. Boundary-conforming refit ("untrim") of 4-sided trimmed faces, for the Mode 3 morph and CAD repair

- **What:** for a face with four boundary edge chains (corners by turning angle), build a
  boundary-conforming map: Coons map of the four edge curves on [0,1]^2 (numpy), grid points projected
  onto the original surface (`edit_surface`/OCC projection; reject if the map folds: Jacobian sign), fit
  a cubic B-spline whose boundary pole rows are the edge curves brought to common knots (exact G0 with
  the neighbours) and whose interior is the least-squares fit of the projected grid with C1
  regularisation (`lexlsq`: boundary first); refine knots until the deviation measured at independent
  dense face samples is within the budget. Use in Mode 3 before `solve_face` when the trimmed face's
  boundary residual exceeds its budget; offer as an "Untrim face" edit (replace surface, keep edges via
  `replace_face_surfaces`, edit_heal 172-195).
- **Expected benefit:** robustness of the edge-first morph (boundary = isos, Gaun Eq. 38 exact);
  capability (natural-bounded replacement of heavily trimmed faces).
- **Evidence:** B6; documented residual cases in `RS:morph/solve.py:393-410` and `faces.py:13-24`.
  AS's UNTRIM shows the construction but without error control.
- **Effort:** 16-24 h. **Risk:** medium (surface replaced, nominal deviation must fit inside the
  budget; only 4-sided faces; projection folds on strongly curved faces).
- **Test:** SimJEB faces named in the morph docstrings (9/215, 148/306, 248/33): boundary residual,
  eq21, poles, nominal deviation of the untrimmed surface, before/after; plus one CAD-repair face with a
  large unused surface area (validity, change_mm <= 0.10 mm).

#### C5. Constrained thin-plate fallback for `fill_loops` when `BRepFill_Filling` fails

- **What:** in `RS:kernel/edit_heal._loop_face` (329-356), when no plane is found and `BRepFill_Filling`
  fails: sample the loop's edges by arc length, parameterise by the PCA plane (reject folds as `_pca_uv`
  does), fit a B-spline with the C1 thin-plate penalty and the boundary samples as **hard** constraints
  (`morph.solve.lexlsq`, boundary first; G1 rows along smooth edges as `faces._solve` builds them),
  check the boundary residual against `tol`, make the face on the loop wire with `ShapeFix_Face` and a
  maximum tolerance. This is APPSURF2's idea with its two weaknesses (soft boundary, unchecked face)
  removed.
- **Expected benefit:** robustness of Delete Face / Fill where GeomPlate fails.
- **Evidence:** B4; no fallback at edit_heal 350-355.
- **Effort:** 10-14 h. **Risk:** medium (new face geometry; guarded by `finish` and `confined_change`).
- **Test:** run `delete_faces` on ~5 cases where Defeaturing fails and count fill failures with and
  without the fallback; validity, edge tolerances, volume change. If `BRepFill_Filling` never fails on
  ReShape's cases, drop the candidate (frequency undecided).

#### C6. "Fair Face" edit (FairBSurf analogue with trace constraints and a tolerance-bounded lambda)

- **What:** minimise `integral |D|^2 + lambda E_tp(S + D)` over pole displacements (continuous mass and
  thin-plate Grams from C1: mass = `kron(G0u, G0v)`), with the face's boundary traces held at zero
  displacement by collocation rows along the pcurves (`lexlsq`, as the morph holds boundaries), lambda
  increased geometrically while the measured change (`change_mm`) stays within the tolerance; face kept
  on its edges (`replace_face_surfaces`).
- **Expected benefit:** capability: smooth bumpy imported or reconstructed B-spline faces within
  0.10 mm, with trimmed edges held exactly (Mobius `fair-surf` holds natural pole rows only; B3).
- **Evidence:** B3; no fairing operator in ReShape.
- **Effort:** 12-16 h (after C1). **Risk:** medium (the edges are held only at collocation points;
  residual between them must be checked like the morph's check points).
- **Test:** three faces (a Mode 1 B-spline output with visible wiggles, an imported wavy face, a
  smooth face as control): bending energy drop, change_mm <= 0.10 mm, edge tolerance, validity.

Not recommended for porting (with the reason): `geom_ApproxBSurf` fitter (B1: dense, single-shot,
pinning by overwrite), APPSURF2 face construction (B4: soft boundary, no-op validity check), JOINSURF
(B5: unmeasured, unit-dependent, bugs, LGPL-derived helpers), UNTRIM as written (B6), `geom_BSurfNk`
caching (B9), `GeomLib::ExtendSurfByLength` in place of `extend_domain` (B8: ReShape's exact
continuation fits its use).

## 5. Area 2: curve networks, Gordon / Coons / skinning, patch joints, contour healing, interactive RE

Trees read: AS `src` (commit de65ddc), Mobius `deps/mobius/src` (2b8d171), ReShape `src/reshape`.
Nothing was built or run. Paper: Slyadnev and Turlapov, *Programming and Computer Software*
45(4), 2019 (`references/Papers2/12.*.pdf`, read in full; the Russian original `13.*.pdf` is the
same article and was not compared line by line). File references are `file:line`; AS paths are
relative to `references/AnalysisSitus/src`, Mobius paths to `deps/mobius/src`, ReShape paths to
`src/reshape`. Evidence levels: *read* (both sides read), *partly read*, *inferred*.

### A. Inventory

Relevance is to ReShape as it is (three modes and the CAD repair workspace), not to a curve-network
modeller ReShape does not have.

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| `asiAlgo/appsurf/asiAlgo_BuildGordonSurf.h/.cpp` | `asiAlgo_BuildGordonSurf::Build`, `CheckDeviation`, `reapproxCurves`; file-local `InterpMultiCurve`, `InterpolateSurf`, `GetPointGrid`, `CheckMonotonic`, `DiscretizeEdges`, `ComputeDefaultPrec` | Gordon surface P1S + P2S - P12S of a profile/guide network after TiGL reparametrisation of every curve to common crossing parameters | BSD-3 (Slyadnev 2023) | OCC, Mobius | medium (evaluated: no route) |
| `asiAlgo/appsurf/asiAlgo_BuildCoonsSurf.h/.cpp` | `asiAlgo_BuildCoonsSurf::Perform`, `performBilinear` | bilinear Coons as two ruled skins minus the bilinear corner patch, all raised to degree 3, knots unified, poles summed | BSD-3 | OCC, Mobius | low (OCC `GeomFill_BSplineCurves` does the same) |
| `asiAlgo/appsurf/CTiglBSplineApproxInterp.h/.cpp` | `tigl::CTiglBSplineApproxInterp`: `InterpolatePoint`, `FitCurve`, `FitCurveOptimal`, `solve`, `getContinuityMatrix`, `optimizeParameters`, `projectOnCurve`, `computeKnots`, `computeParameters`, `isClosed` | least-squares curve with chosen points interpolated exactly (KKT), kinks as knots of multiplicity p, optional C0-C2 closure | Apache-2.0 (DLR TiGL) | OCC | **high** (the constrained curve fit blades and edge chains need) |
| `asiAlgo/appsurf/CTiglBSplineAlgorithms.h/.cpp` | `reparametrizeBSplineContinuouslyApprox`, `knotsFromCurveParameters`, `computeParamsBSplineCurve/Surf`, `createCommonKnotsVectorCurve/Surface` (`makeGeometryCompatibleImpl`), `matchDegree`, `matchParameterRange`, `bsplineBasisMat`, `getKinkParameters`, `concatCurves`, `concatSurfacesUDir`, `trimSurface`, `trimCurve`, `pointsToSurface`, `makeKnotsUniform`, `flipSurface`, `scale`, `isUDirClosed`, `isVDirClosed` | TiGL B-spline toolbox; AS uses only the reparametrisation (Gordon) and `reparametrizeBSpline` (`editing/asiAlgo_ConvertToBezier.cpp:410,444`) | Apache-2.0 | OCC | medium |
| `asiAlgo/appsurf/CTiglCurvesToSurface.h/.cpp` | `CTiglCurvesToSurface::Perform`, `CalculateParameters`, `SetMaxDegree` | skinning: common knots, pole columns interpolated, optional closed v; not called anywhere in AS | Apache-2.0 | OCC | low |
| `asiAlgo/appsurf/CTiglPointsToBSplineInterpolation.h/.cpp` | `Curve`, `isClosed`, `needsShifting`, `Degree`, `maxDistanceOfBoundingBox` | global interpolation, closed by wrapped poles on periodic knots then clamped by trimming | Apache-2.0 | OCC | low |
| `asiAlgo/appsurf/CTiglApproxResult.h` | struct `{curve, error}` | result holder | Apache-2.0 | OCC | none |
| `asiAlgo/appsurf/CTiglIntersectionPoint.h` | struct `IntersectionPoint` | holder for wire-wire intersections | Apache-2.0 | OCC | none |
| `asiAlgo/appsurf/CTiglPoint.h/.cpp` | `CTiglPoint` | 3-vector arithmetic | Apache-2.0 | - | none |
| `asiAlgo/appsurf/tiglcommonfunctions.h/.cpp` | about 70 helpers (`LinspaceWithBreaks` 1712, `getEdgeContinuity` 916, `BuildFace` 1045, wire/edge/face utilities, `IsPointInsideShape`, ...) | TiGL utility library; only `LinspaceWithBreaks`, `IsInsideTolerance`, `OccFArray/OccIArray` are used by the curve code | Apache-2.0 | OCC | low |
| `asiAlgo/appsurf/asiAlgo_IntersectCurves.h/.cpp` | `Perform`, `Reproject` | crossing parameters of a network: General Fuse of all curves, every fused vertex projected on the nearest profile and guide | BSD-3 (2023) | OCC | low |
| `asiAlgo/appsurf/asiAlgo_AppSurfUtils.h/.cpp` (parts used here) | `SampleByArcLength` 110, `OrderCurveNetwork` 663, `RelativeFuzz` 648, `MeasureDeviation` 366/445/528, `PrepareConstraints` 294 | network ordering and sampling for Gordon; deviation of a surface from points | BSD-3 | OCC, Mobius | low (rest belongs to the APPSURF2 area) |
| `asiAlgo/appsurf/asiAlgo_AppSurf2`, `asiAlgo_JoinSurf`, `asiAlgo_UntrimSurf` | - | surface fitting / joining / untrimming | BSD-3 | - | not in area 2 (JOINSURF/UNTRIM/APPSURF2 area) |
| `asiAlgo/re/asiAlgo_CheckContour.h/.cpp` | `IsSingleWire`, `IsConnectedWire` | wire closure by shared vertices or end distance | BSD-3 | OCC | low |
| `asiAlgo/re/asiAlgo_CheckDeviations.h/.cpp` | `Perform` (shape / triangulation), `internalPerform` | signed point-to-mesh distance through a BVH, written into a per-node scalar field | BSD-3 | OCC, Mobius | low |
| `asiAlgo/re/asiAlgo_InterpolateSurfMesh.h/.cpp` | `Perform`, `performInternal`, `collectInteriorNodes`, `CollectInteriorNodes`, `RemoveCoincidentPoints` | height field over the contour's average plane: tensor grid of all node coordinates, ray-cast onto the mesh, exact interpolation | BSD-3 | OCC, Mobius (Eigen) | low |
| `asiAlgo/re/asiAlgo_PatchJointAdaptor.h/.cpp` | `AnalyzeJoint`, `ExtractIsos`, `UnifySurfaces`, `IsJointCompatible`, `AlignControlPoles`, `IsG1`, `getIso`, `insertKnotsLeft/Right` | G1 between two natural-bound B-surfaces sharing a boundary pole row: knots unified, second pole rows made collinear with the joint poles | BSD-3 | OCC, Mobius | medium |
| `asiAlgo/re/asiAlgo_PlateOnEdges.h/.cpp` | `Build`, `BuildSurf`, `BuildFace`, `fillConstraints`, `SetExtraPoints` | `GeomPlate` through point constraints sampled on edges, approximated (`GeomPlate_MakeApprox` 1e-7, 16 segments, degree 7), faired by Mobius with boundary poles pinned | BSD-3 | OCC, Mobius | low |
| `asiAlgo/re/asiAlgo_ReapproxContour.h/.cpp` | `operator()`, `doSegmentation`, `doApprox`, `doWire`, `makeCoarser` | contour healing: turning-angle segmentation, monotone filtering on each segment's chord, exact interpolation per segment, wire assembly | BSD-3 | OCC | low |
| `asiEngine/asiEngine_RE.h/.cpp` | `Create_*`, `Get_*`, `CollectBoundaryPoints`, `CollectContourTriangles`, `ExtractBoundedRegion` 520, `GetPatchesByEdge` 722, `FillPatchCoons` 762, `Reconnect*Func`, `GetNext/GetPrevious`, `GetValence`, `IsRegular` 1248 | data model of the RE wireframe (patch, coedge, edge, vertex) and the 4-sided Coons fill | BSD-3 | OCC, Mobius, Active Data | medium (workflow reference) |
| `asiEngine/asiEngine_PatchJointAdaptor.h/.cpp` | `Init` 58, `AlignEdges` 138, `alignControlPoles` 202, `getCoedgeCurveRepr` 258 | topological wrapper; makes the edge curves G1 through the corners of a joint | BSD-3 | OCC, Mobius | low |
| `asiEngine/asiEngine_Curve.h/.cpp` | `Create`, `CreateCurvatureCombs`, `CreateOrUpdateCurvatureCombs`, `Clean_All` | curve and curvature-comb data nodes | BSD-3 | Active Data | none |
| `asiEngine/asiEngine_Sketch.h/.cpp` | `CreateSketches`, `CreateSketch`, `CreateLine` | sketch data nodes (the solver is the LGPL `gcs`) | BSD-3 | Active Data | none |
| `asiEngine/func/asiEngine_BuildEdgeFunc.h/.cpp` | `FairCurve` 52, `execute` 101 | edge polyline -> `GeomAPI_PointsToBSpline` (degree 3, tolerance) -> optional `geom_FairBCurve` | BSD-3 | OCC, Mobius | low |
| `asiEngine/func/asiEngine_BuildPatchFunc.h/.cpp` | `execute` 81, `extractMeshNodes` 316, `approxMeshNodes` 347 | Coons fill of a 4-sided patch, optionally `geom_ApproxBSurf` of the mesh nodes inside with the boundary poles "pinned" and fairing | BSD-3 | OCC, Mobius (Eigen) | medium |
| `asiEngine/func/asiEngine_SmoothenCornersFunc.h/.cpp` | `MustExecuteIntact` 64, `execute` 112 | runs `AlignEdges` for an edge | BSD-3 | - | low |
| `asiEngine/func/asiEngine_SmoothenPatchesFunc.h/.cpp` | `execute` 64 | `ExtractIsos` -> `UnifySurfaces` -> `ExtractIsos` -> `AlignControlPoles` | BSD-3 | - | medium (with the adaptor) |
| `asiEngine/func/asiEngine_CurvatureCombsFunc.h/.cpp` | `execute` | curvature combs for display | BSD-3 | - | none |
| `cmdRE/cmdRE.h/.cpp`, `cmdRE/CMakeLists.txt` | `cmdRE::Factory`, plugin entry | Tcl plugin glue | BSD-3 | Tcl | none |
| `cmdRE/cmdRE_Data.cpp` | `RE_SetPatchSurf` 50, `RE_SetPatchesAsPart` 93 | patch surfaces -> a shell of independent natural-bound faces (not sewn) | BSD-3 | OCC | low |
| `cmdRE/cmdRE_Interaction.cpp` | `RE_DefineContour` 61, `RE_DefineCurve` 127, `RE_ContourToWire` 202, `RE_InterpMesh` 234, `RE_MakePlane`, `RE_UpdatePlane` | GUI picking of contours and curves on the mesh (VTK callbacks); mesh interpolation | BSD-3 | VTK, Qt | low |
| `cmdRE/cmdRE_Modeling.cpp` | `RE_SmoothenRegularEdges` 136, `RE_BuildPatches` 187, `RE_BuildContourLines` 283, `RE_FairContourLines` 428, `RE_CutWithPlane` 483, `RE_ApproxCurve` 548, `RE_SkinSurface` 672, `RE_InterpMulticurve` 842, `RE_JoinCurves` 971, `RE_Check*Deviation` 1038-1147, `RE_MakeAveragePlane`, `RE_SamplePart`, `RE_InvertPoints`, `RE_PurifyCloud`, `RE_ApproxSurf(Inc)`, `RE_Get*`, `RE_SmoothenEdges` 1890, `RE_ApproxContour` 1969 | the command chain of the interactive workflow and of the paper's blade procedure | BSD-3 | Qt, VTK, Mobius | medium (workflow) |
| `cmdEngine/cmdEngine_Modeling.cpp` | `ENGINE_BuildGordon` 2882 (`build-gordon`), `ENGINE_InterpolateCurve` 1048 (`interpolate-curve`) | wrappers | BSD-3 | - | low |
| `cmdEngine/cmdEngine_Editing.cpp` | `ENGINE_ConcatCurves` 4307, `ENGINE_ConcatAndCheck` 4403 (`concat-curves-and-check`) -> `asiAlgo_Join3dEdges` | exact join of two edges (`GeomConvert_CompCurveToBSplineCurve`) and a deviation check | BSD-3 header; `asiAlgo_Join3dEdges.cpp` contains code that appears taken from OpenCascade (inferred, see B7) | OCC | medium (the exact-first idea) |
| `cmdMisc/cmdMisc_Coons.cpp`, `cmdMisc/cmdMisc.cpp` | `MISC_BuildCoonsLinear` (`build-coons-linear`), `MISC_TestCoons1/2` 2583, `MISC_TestSkinning1` 3147 | demos on hard-coded curves | BSD-3 | Mobius | none |
| `asiAlgo/auxiliary/asiAlgo_Utils.cpp` (used by the chain) | `InterpolatePoints` 3992, `ApproximatePoints` 4212, `Fill4Contour` 4242, `FillCoons` 4262, `FillContourPlate` 4281, `JoinCurves` 5877/5934 | interpolation (A9.1 with Eigen QR), `GeomAPI_PointsToBSpline`, `GeomFill_ConstrainedFilling`, Coons, plate, C0 curve concatenation | BSD-3 | OCC, Eigen, Mobius | low |
| Mobius `geom/interpolation/geom_InterpolateCurve.h/.cpp` | `Perform` 189, `Interp` 309, `dimension` 537 | Piegl-Tiller A9.1 with optional end D1/D2 | BSD-3 | Eigen | low |
| Mobius `geom/interpolation/geom_InterpolateMultiCurve.h/.cpp` | `AddRow`, `Perform` 65 | several sections interpolated on averaged parameters and averaged knots | BSD-3 | Eigen | low |
| Mobius `geom/interpolation/geom_InterpolateSurface.h/.cpp` | `Init`, `Perform` 177 | A9.4 surface interpolation with optional boundary D1/D2 | BSD-3 | Eigen | low |
| Mobius `geom/interpolation/geom_SkinSurface.h/.cpp` | `PrepareSections` 123, `BuildIsosU` 168, `BuildSurface` 308, `AddLeading/TrailingTangencies`, `ForceParameters` | skinning (Piegl-Tiller 10.3): unify knots, centripetal v parameters from the poles, averaged knots, pole columns interpolated | BSD-3 | Eigen | low |
| Mobius `geom/common/geom_UnifyBCurves.h/.cpp` | `AreCompatible` 39, `Perform` 94 | knot-vector union by refinement | BSD-3 | - | low |
| Mobius `geom/primitives/geom_CoonsSurfaceLinear.h/.cpp` | `Eval` 126, `GetBounds` 63 | procedural bilinear Coons | BSD-3 | - | none |
| Mobius `geom/primitives/geom_CoonsSurfaceCubic.h/.cpp` | `Eval` 155, `Eval_D1` 180, `Eval_P1S/P2S/P12S`, `evalS12Row` 380 | procedural bicubically blended Coons (cross-derivative curves, twists) | BSD-3 | - | low |
| Mobius `geom/primitives/geom_BezierOnRailsSurface.h/.cpp` | `Eval`, `eval_S1`, `eval_S2` | rational quadratic sweep between two rails and a weighted middle curve | BSD-3 | - | none |
| Mobius `geom/primitives/geom_SectionPatch.h` | struct | section patch record | BSD-3 | - | none |
| Mobius `geom/clouds/geom_SectionCloud.h/.cpp` | container | sections of a cloud | BSD-3 | - | none |
| Mobius `geom/clouds/geom_SectionLine.h/.cpp` | `Split` (4 forms), `SplitAndDiscrete`, `Cut`, `Interpolate(AndDiscrete)`, `Discrete`, `IsChainOf` | section polyline utilities (degree-1 interpolation) | BSD-3 | - | none |
| Mobius `bspl/basis/bspl_UnifyKnots`, `bspl_KnotMultiset`, `bspl/parameterization/bspl_KnotsAverage`, `core/blas/core_SolveLinearSystem` (dependencies read) | multiset union, knot averaging, dense QR | BSD-3 | Eigen | low |
| `asiAlgo/points/asiAlgo_KHull2d.h/.cpp` | `Perform` 144, `perform` 238, `nearestPoints` 455, `sortByAngle` 641, `checkIntersections` 590, `isPointInPolygon` 534 | Moreira-Santos k-nearest-neighbour concave hull | BSD-3 | OCC | none |
| `asiAlgo/mesh/asiAlgo_MeshInterPlane.h/.cpp` | `Perform` 69 (VTK) / 220 (stub) | mesh-plane section by `vtkCutter`, ordered by the concave hull | BSD-3 | VTK, OCC | none |
| `asiAlgo/mesh/asiAlgo_MeshProjectLine.h/.cpp` | `Perform` 53 | polyline on the mesh between two points by bisection and closest-point projection | BSD-3 | OCC (BVH) | low |

ReShape counterparts read: `recon/sections.py`, `recon/tube.py`, `recon/freeform.py` (`_solve`,
`_factor`, `_knots`, `fit_freeform`), `recon/bsurface.py`, `recon/groupspline.py`,
`recon/edges.py`, `recon/creases.py`, `geometry/bcurve.py`, `geometry/bspline.py`,
`kernel/arrangement*.py` (module docs and entry points), `kernel/build.py` (edge construction
480-560), `kernel/tangency.py`, `kernel/seam.py`, `kernel/bezier.py` (edge normals),
`kernel/pcurves.py`, `kernel/update.py` (`fit_edge_curve`), `kernel/edit_ops.py`
(`rebuild_faces`, `_chain_curve`, `merge_edge_chains`), `kernel/edit_heal.py`, `edit/parts.py`,
`edit/refit.py`, `morph/solve.py` (`lexlsq`, `lsqi`, `boundary_poles`), `mesh/spatial.py`.

### B. Deep dives

#### B1. `CTiglBSplineApproxInterp`: least squares with interpolated points and kinks (high)

**Source.** `asiAlgo/appsurf/CTiglBSplineApproxInterp.cpp` (Apache-2.0, DLR 2018/2019).

**Method.** Points `Q_k`, degree `p` (default 3), `ncp` control points.
1. Parameters: centripetal, `t_k = sum_{j<k} |Q_{j+1}-Q_j|^alpha / total`, alpha = 0.5,
   `computeParameters` 147-173 (last forced to 1).
2. Knots: clamped, `ncp - p - 1` interior knots *uniform* on `[t_min, t_max]`, and at each kink
   point a knot of multiplicity `p` at its parameter (C0 there), `computeKnots` 175-208,
   `insertKnot` 55-75 (tolerance 1e-4, multiplicity capped at p).
3. Solve (`solve` 349-503): minimise `|A x - b|^2` subject to `C x = d`, `A` the basis at the
   approximated parameters, `C` the basis at the interpolated ones, plus for a closed curve the
   rows `N'(t_0)-N'(t_n)`, `N''(t_0)-N''(t_n)` and, unless both ends are interpolated,
   `N(t_0)-N(t_n)` (`getContinuityMatrix` 323-347): C0-C2 closure on a *clamped* knot vector.
   The KKT system `[A^T A, C^T; C, 0] [x; lambda] = [A^T b; d]` is dense,
   `(ncp + m)^2`, factored once by `math_Gauss` (LU with partial pivoting) and solved for x, y, z
   (460-479). Guard: `ncp >= m + continuity rows` and `ncp >= p + 1 + continuity` (375-381).
4. Error: largest `|C(t_k) - Q_k|` at the parameters of the approximated points (490-500), not
   the orthogonal distance.
5. `FitCurveOptimal` 235-276: alternate the solve with parameter correction (Newton on
   `|C(t)-Q|^2`, at most 10 steps, step tolerance 1e-6, a step leaving the domain resets to the
   start value, 278-321) until the relative error gain is below 1e-3 or 10 rounds.

**Limitations (from the code).** No smoothing term: a knot span without approximated points and
without a constraint makes `A^T A` singular and the solve throws `Standard_ProgramError`
(466-478). Uniform knots ignore the parameter distribution (no Schoenberg-Whitney safeguard,
unlike TiGL's own `knotsFromCurveParameters` averaging, `CTiglBSplineAlgorithms.cpp:345-432`).
Normal equations square the condition number. Constraints must be independent (an LU of a
singular KKT throws). The Newton projection has no line search. Complexity O((ncp+m)^3) per
solve, fine for curves (tens to hundreds of poles).

**ReShape counterparts.**
- `kernel/edit_ops.py:257-277` `_chain_curve` (Remove Extra Edges, Merge Faces seams):
  `GeomAPI_PointsToBSpline(arr, 3, 8, C2, 0.5*tol)` (266), then the end poles are *overwritten*
  with the chain's end vertices (`SetPole`, 271-272) and the deviation measured afterwards.
  The interior is optimal for the unconstrained ends, not for the fixed ones; the same class of
  post-hoc override as Mobius' "pinned poles" (B5).
- `kernel/update.py:84-140` `fit_edge_curve` (Mode 2/3 update): `GeomAPI_Interpolate` through
  every 4th, 2nd, then every one of the 257 material samples at their parameters.
- `kernel/build.py:494-530` (Mode 1 edges between fitted surfaces): exact
  `GeomAPI_Interpolate` through the points projected on both surfaces, after
  `tangency.ordered_points` removes back-steps.
- `morph/solve.py:332-383` `lexlsq` and 386 `lsqi`: ReShape already has *equality- and
  inequality-constrained* least squares (TSVD of the constraint block, data in its null space;
  LSQI with tangent rows) in Mode 3. It handles rank-deficient constraints (`rcond_c`,
  `boundary_poles` 146-159) where TiGL's KKT throws.

**Comparison (read).** The mathematics TiGL adds over ReShape's curve fitting is exactly one thing:
some points held exactly while the rest are least-squares data (ends of a chain, crossings,
corner vertices), and C0 kinks at given points. ReShape has better constrained solvers (Mode 3)
but does not use any of them in curve fitting; its curve ends are held by overwriting poles
(`edit_ops.py:271`). For a clamped B-spline, holding the two ends is plain elimination (first
and last pole equal the end points), so even the KKT is unnecessary there; interior held points
(a seam crossing, a corner) need `lexlsq`-style null-space or weighted rows.

**Licence / integration.** Apache-2.0: portable with the notice, but nothing needs copying: the
end elimination is a few lines of NumPy on `geometry/bcurve.Curve.design`, interior constraints
reuse `morph.solve.lexlsq`. Where: a small `geometry/curvefit.py` (NumPy only) used by
`kernel/edit_ops._chain_curve` and by the seam of candidate C2. Effort 4-6 h; risk low (the
existing deviation check stays the acceptance test).

#### B2. `reparametrizeBSplineContinuouslyApprox` and the TiGL toolbox (medium)

**Source.** `CTiglBSplineAlgorithms.cpp:599-708` (Apache-2.0).

**Method.** Make a curve take prescribed parameters `new_k` at the points that had `old_k`:
1. Reparametrisation function: `Geom2dAPI_Interpolate` of the 2D points `(old_k, 0)` at
   parameters `new_k` (615-623): a C2 cubic `old(new)`.
2. Kinks (`getKinkParameters` 846-867: interior knots of multiplicity p where the tangent turns
   more than 6 degrees, probed at +-1e-8) are mapped back by `Geom2dAPI_ProjectPointOnCurve` and
   removed from the breaks (633-651).
3. `max(101, 2 ncp)` equidistant new parameters with the breaks inserted
   (`LinspaceWithBreaks`, `tiglcommonfunctions.cpp:1712-1746`: a sample closer than 0.3 of the
   step to a break is replaced by it), plus the kinks (654-666); points sampled on the old curve
   at `old(new)`.
4. Closed if `IsClosed()` and the end tangents within 6 degrees (676-677).
5. `CTiglBSplineApproxInterp` (B1), degree 3, `ncp` poles, the breaks and both ends interpolated,
   the kinks interpolated as kinks; `FitCurveOptimal` (680-703).

**Limitations.** The interpolating reparametrisation of monotone data is not guaranteed monotone
(a C2 cubic through increasing points can turn back; no check), so a strongly uneven crossing
pattern can fold the curve's parameterisation; AS guards it upstream only by requiring strictly
increasing rows and columns (`asiAlgo_BuildGordonSurf.cpp:146-176, 903-910`). The fit error is
returned but not checked by the caller (`asiAlgo_BuildGordonSurf.cpp:1005, 1044`). Other toolbox
items: `concatCurves` 951-1115 joins C0 with the joint pole moved to the midpoint of the two end
poles and averaged weights (its own comment, 1075-1079: "This is probably wrong"),
`makeGeometryCompatibleImpl` 228-276 unifies knots by insertion with a tolerance below half the
smallest knot gap (241-248) - more careful than Mobius' exact-equality multiset (B3).

**ReShape counterpart.** None needed for Gordon. The related ReShape need is compact edge curves
at *given* parameters: `kernel/update.py:102-140` interpolates up to 257 samples
(`GeomAPI_Interpolate` at the material parameters `T`), so a morphed edge gets 65 to 257 poles.
An approximation at the same parameters with ends held and the pole count grown until within
`tol_fit` (B1's `FitCurve(params)` without parameter optimisation, since Mode 3 must keep the
material parameters) would give the same tolerance contract with fewer poles. Evidence: partly
read (the pole counts follow from `_interp` 84-96; their downstream cost is inferred).
Integration: in `kernel/update.fit_edge_curve`, try the compact fit first, keep interpolation as
the fallback; 6-8 h; risk medium (edge tolerances are measured by `CheckSameParameter`, so a
worse curve is caught, but more edges may end above the reference tolerance).

#### B3. Gordon surfaces and the skinning stack (medium: evaluated, not a route)

**Sources.** `asiAlgo_BuildGordonSurf.cpp` (BSD-3), `asiAlgo_IntersectCurves.cpp`,
`asiAlgo_AppSurfUtils.cpp`, Mobius `geom_InterpolateMultiCurve`, `geom_SkinSurface`,
`geom_InterpolateCurve`, `geom_UnifyBCurves`, `bspl_UnifyKnots`, `bspl_KnotMultiset`.

**Algorithm (`Build` 559-1409).**
1. Edges to B-splines (585-613); degrees raised to max(3, input) (619-638).
2. Orientation: each profile/guide reversed when its mid tangent opposes the previous one's
   (650-703); the four combinations of reversing all profiles/guides tried until the first
   profile and first guide start within `CurveOriginToler = 1e-2` (67, 709-766), an absolute
   length (model-unit dependent).
3. Every curve resampled at 100 arc-length stations (`SampleByArcLength`,
   `asiAlgo_AppSurfUtils.cpp:110-150`) and all profiles (resp. guides) interpolated as one
   cubic multi-curve on averaged chord-length parameters and averaged knots (`reapproxCurves`
   1413-1459, `InterpMultiCurve` 180-271; Mobius `geom_InterpolateMultiCurve.cpp:65-227`, the
   averaging at 178 and 194). The comment at 1439-1446 records that keeping the input degree (8)
   made this ill-conditioned (issue #434).
4. Crossings: General Fuse of all curves with a fuzzy value of a fraction of the box diagonal
   (`asiAlgo_IntersectCurves.cpp:184`, `RelativeFuzz` `asiAlgo_AppSurfUtils.cpp:648-659`),
   every fused vertex projected onto the nearest profile and guide and accepted within
   `max(fuzz, 1e-5 diag)` (241); a pair crossing twice keeps the last crossing (281-282).
5. Contract: rows/columns of the crossing parameters strictly increasing (903-910), first mean
   parameter below 1e-4 (943-947).
6. Compatibility: mean crossing parameter per guide over the profiles (and vice versa)
   (916-941); every curve reparametrised to them by B2 with `ncp` clamped to [10, 80]
   (960-973, 976-1051).
7. P1S = skin of the profiles (degree min(3, n-1)) at forced parameters; P2S = skin of the guides,
   UV exchanged (1128-1197; Mobius `geom_SkinSurface.cpp:168-305`); P12S = tensor interpolation
   of the crossing grid on the skins' parameters and knots (file-local `InterpolateSurf`
   309-461, A9.4).
8. All three raised to (3, 3), knots unified (`bspl_UnifyKnots`: exact multiset union,
   `bspl_KnotMultiset.cpp:63, 239` compare knots with `==`), poles summed P1S + P2S - P12S
   (1233-1378).
9. `CheckDeviation` 493-547: the surface against the *network edges* only, sampled with a step of
   5 % of the box diagonal (`ComputeDefaultPrec` 86-98).

**Robustness and cost.** Good: explicit monotonicity contract, scale-relative fuse tolerance,
reuse of a precomputed crossing grid (`Reproject`). Weak: the origin tolerance is absolute;
closed sections are not handled (a closed profile meets the seam guide twice, 281-282, and the
skinning knots must be clamped, `geom_SkinSurface.cpp:265`); near-equal knots from different
families survive the exact union as tiny spans; the debug `std::cout` dump of all knot vectors
runs on every call (1303-1340); the General Fuse is the expensive step (comment in
`OrderCurveNetwork`, `asiAlgo_AppSurfUtils.cpp:704`).

**ReShape counterpart.** None: ReShape builds freeform surfaces by fitting mesh data
(`recon/freeform.py`, `recon/tube.py`, `recon/sections.py`), not from curve networks.

**Comparison (read).** Gordon interpolates its network curves exactly and has no data between
them; its only deviation measure is to the network (step 9). It therefore cannot give the 0.10 mm
guarantee to a mesh that every ReShape fit is accepted by (vertex and facet tests,
`recon/meshctx.py:48-57`). Report 32's wording "interpolates noise" is imprecise: the network
curves are themselves cubic interpolants of 100 samples of the input curves, so the noise is
whatever the network curves carry; the real limit is the absence of data between them. For a
closed blade, ReShape's `recon/sections.py` is the same construction family done as one
least-squares loft with refinement against the vertices (B6). No port. Licence: BSD-3 / Apache-2.0
(no obstacle; no use).

#### B4. Patch joints: `asiAlgo_PatchJointAdaptor`, `SmoothenPatches`, `SmoothenCorners` (medium)

**Source.** `asiAlgo/re/asiAlgo_PatchJointAdaptor.cpp` (BSD-3), `asiEngine_PatchJointAdaptor.cpp`,
`func/asiEngine_SmoothenPatchesFunc.cpp:64`, `func/asiEngine_SmoothenCornersFunc.cpp:112`.

**Algorithm.**
1. `AnalyzeJoint` 50-131: the joint curve's midpoint and a shifted point are inverted onto the
   surface (`ShapeAnalysis_Surface::ValueOfUV`, 1e-4); the parameter that does not change says
   which iso it is; `isLeftBound` when that parameter is within 1e-4 of the *minimum*, otherwise
   the maximum is assumed without a check (115-126).
2. `ExtractIsos` 165-189: boundary isos of both surfaces; opposite when their origins are farther
   apart than `Precision::Confusion` (183).
3. `UnifySurfaces` 193-212: the knots of the two isos unified (`bspl_UnifyKnots`) and inserted
   across; a reversed iso's knots are mapped by `1 - k` (468-470, 512-514), i.e. knots must lie
   on [0, 1].
4. `IsJointCompatible` 216-259: the boundary poles of both sides coincide within
   `Resolution3D*10` (231), i.e. both patches were built on the *same* boundary curve.
5. `AlignControlPoles` 263-343: with boundary poles `B_k`, second-row poles `L_k` (left) and
   `R_k` (right): `e_k = (R_k - L_k)/|R_k - L_k|`, `L_k' = B_k - |L_k - B_k| e_k`,
   `R_k' = B_k + |R_k - B_k| e_k` (323-336).
6. `IsG1` 347-419: normals compared at `GCPnts_QuasiUniformDeflection(0.1)` points after
   inverting each point onto both surfaces; stops at the first defect.
7. `SmoothenCorners` (`asiEngine_PatchJointAdaptor::alignControlPoles` 202-255): the same
   collinearity for the second poles of the two edge curves meeting at a corner; applied only
   at valence-4 vertices (`asiEngine_RE::IsRegular` 1248-1265, `RE_SmoothenEdges`
   `cmdRE_Modeling.cpp:1890-1965`).

**Mathematics and a defect.** The cross-boundary derivatives are
`S_L,x(t) = c_L sum_k N_k(t)(B_k - L_k)` and `S_R,x(t) = c_R sum_k N_k(t)(R_k - B_k)`. After step 5,
`R_k - B_k = a_k (B_k - L_k)` with `a_k = |R_k-B_k|/|L_k-B_k|`. If all `a_k` are equal, `S_R,x` is a
fixed multiple of `S_L,x` and the joint is G1 everywhere (in fact C1 up to the constant). With
varying `a_k` (the normal case, since the distances are kept per pole) `S_R,x(t)` is not parallel
to `S_L,x(t)` between poles, so the joint is only approximately G1; `IsG1` then judges it with
`Precision::Angular()` by default. A common ratio (for example `sum dr / sum dl`) would make it
exact. Other limits: no deviation check against the mesh after poles move; `IsG1` compares
unoriented normals without a sign rule (404: two patches with opposite parameterisations read as
180 degrees); `e_k` is undefined when `R_k = L_k`.

**ReShape counterpart (read).** None of this structure exists: ReShape faces are *trimmed*
surfaces fitted on a domain with a margin (`recon/freeform.py:38`, `_normalise` 221-230), so a
joint is a trimming curve, not a boundary iso, and steps 1, 3 and 4 do not apply. G1 between
analytic surfaces comes from exact fillets (`kernel/arrangement_blends.py:246-295`,
`BRepFilletAPI_MakeFillet`) and well-conditioned tangent edges (`kernel/tangency.py:33-68`);
Mode 3 keeps tangency through LSQI tangent rows (`morph/solve.py:386`). Measuring G1 along an
edge: `kernel/bezier.py:377-395 edge_wedge_deg` evaluates both faces' normals at the edge's own
pcurves (no point inversion, oriented by the face orientation): more robust than step 6.

**Integration.** Not portable as is. The one reusable idea is the *exact* version of step 5
(common ratio) for natural-bound patches, which ReShape does not build; for blades, G1 across the
leading edge is better obtained by one surface (C1). Licence BSD-3; no effort recommended.

#### B5. Coons patches and "approximate with pinned boundary" (`BuildPatchFunc`) (medium)

**Sources.** `asiEngine_RE::FillPatchCoons` 762-957, `asiAlgo_BuildCoonsSurf::performBilinear`
71-326, `asiEngine_BuildPatchFunc::approxMeshNodes` 347-400, Mobius
`approximation/geom_ApproxBSurf.cpp:86-320` and header 45-62, `fairing/geom_FairBSurf.cpp:70-200`.

**Method.**
1. Coons: exactly four coedges (766); corners matched with `Precision::Confusion` (810-897);
   `c0, c1` and `b0, b1` made compatible pairwise (`geom_UnifyBCurves`, no degree elevation:
   `AreCompatible` compares knot vectors with `!=`, 81, and `Perform` only reparameterises to
   [0, 1] and refines, 94-154); ruled skins P1S (c0-c1) and P2S (b0-b1), bilinear P12S from the
   four corners of `c0, c1` only (122-125: the `b` curves' ends are not checked against them),
   all raised to (3, 3), knots unified, poles `P1S + P2S - P12S` (297-317).
2. Knots added by halving the largest span until `minNumKnots` interior knots
   (`FillPatchCoons` 914-952).
3. `geom_ApproxBSurf(points, initSurf)`: every mesh node inverted onto the Coons surface (1e-6),
   the dense normal matrix assembled entry by entry (`geom_ApproxBSurfMij`, O(poles^2 x points)),
   plus the exact thin-plate energy integrated per span (`geom_FairBSurfAkl`) times lambda,
   solved by `ColPivHouseholderQR` (291-292). **Pinned poles are not constraints**: the full
   system is solved for all poles and the pinned ones are then left at their initial values
   (304-313; stated in the header 54-62). The interior is optimal for a *different* boundary, so
   the second row does not fit the fixed first row. `geom_FairBSurf` by contrast eliminates
   pinned poles from its unknowns (76-78, 123-131): exact.

**ReShape counterpart (read).** `recon/freeform.py:320-349 _solve`: sparse normal equations
`B^T W B + lambda D^T D` (second differences of the poles), sparse LU or banded LU
(`_factor` 352-390), no hard constraints; hard constraints exist in `morph/solve.py:332-383`.
Holes: `kernel/edit_heal.py:329-356 _loop_face`: plane if the loop is planar, else
`BRepFill_Filling` with G1 to the neighbour face along smooth edges and C0 elsewhere.

**Comparison.** The AS pattern "patch through boundary curves, then fitted to the data inside"
is what a blade side needs (B9), but its implementation is heuristic (pinned override) and dense
(O(n^3) QR, O(n^2 m) assembly); ReShape's own solvers are sparse and its Mode 3 solver enforces
constraints exactly. The bilinear Coons B-surface is what OCC's `GeomFill_BSplineCurves` with
`GeomFill_CoonsStyle` builds (pythonocc `OCC.Core.GeomFill`; inferred from the OCC API, not
read in this tree), so AS reimplemented an OCC feature on Mobius. Against `BRepFill_Filling`, a
Coons patch is exact on its four boundary curves (edge tolerance zero when the boundaries are
B-splines) but has no G1 and needs exactly four sides; as a *fallback* for a four-sided C0 loop
where the filling fails it adds robustness. Licence: BSD-3 (no port needed: OCC has it).

#### B6. The interactive RE workflow and the paper's blade procedure (medium; high for blades)

**Code path (read).** Contours and curves are picked on the mesh by VTK callbacks
(`cmdRE_Interaction.cpp:61-200`), edges drawn on the mesh by bisection and projection
(`asiAlgo_MeshProjectLine.cpp:53-140`). `re-build-contour-lines` fits each edge polyline by
`GeomAPI_PointsToBSpline` with an absolute default tolerance of 5.0 (`cmdRE_Modeling.cpp:309,
381`); `re-fair-contour-lines` fairs them (`geom_FairBCurve`, `BuildEdgeFunc` 52-99);
`re-build-patches` fills each 4-sided cell (B5); `re-smoothen-edges` aligns poles at valence-4
vertices only (1945); `re-set-patches-as-part` adds every patch as a natural-bound face to a
shell without sewing (`cmdRE_Data.cpp:93-140`): the output is a set of faces, not a valid solid.

Blade (paper section 5.2 and the commands): plane sections by `vtkCutter`, ordered by the
concave hull (`asiAlgo_MeshInterPlane.cpp:69-205`, `asiAlgo_KHull2d.cpp:238-400`); each section
split by user-chosen break points into the two sides and approximated per side
(`RE_ApproxCurve` 548-668, breakpoints from a point filter); the sides resampled and interpolated
on one knot vector (`RE_InterpMulticurve` 842-967, `GCPnts_QuasiUniformAbscissa` sampling,
centripetal parameters); the two sides joined into a closed curve (`RE_JoinCurves` 971-1034 ->
`asiAlgo_Utils::JoinCurves` 5877-5932: C0 join with a knot of multiplicity p, "TODO: perform knot
removal", and it assumes the second curve's knots start at 0); skinned with the skinning
directrices (pole columns) faired (`RE_SkinSurface` 672-838, `geom_FairBCurve` on
`IsoU_Curves`). The paper (section 5.2) states the reason for splitting the sections: without it
the skin twists ("To eliminate the blade twisting effect, each section is presegmented"), and the
deviation grows with the fairing coefficient with no tolerance control (its Fig. 16).

**ReShape counterpart (read).** `recon/sections.py`: exact mesh-plane sections chained by edge
connectivity in O(edges) (`slice_loop` 100-130; one closed loop or `None`), anchored at the
sharpest end (`candidates` 199-212, `anchor` 215-246), u = arc length from that single anchor
(`cut_sections` 362-364), one tensor-product least squares on common u knots from a curvature
density (`_profile` 371-389, `loft` 406-417), stations added where vertices are off, then a refit
on the vertices (`_refit` 468-526), a fold test (`_regular` 529-543), C0 at the anchor when most
sections have a corner there, else periodic (`fit_sections` 446).

**Comparison (read).** Section ordering: ReShape's chaining is exact and linear; the concave hull
costs O(n log n) per hull step (`nearestPoints` sorts all points, 455-510) plus an inclusion
test of all points per step (292-299), restarts from scratch with a larger k on any
self-intersection or uncovered point (342-347, 387-392), and depends on VTK (the
non-VTK `Perform` 220 is a stub). Fitting: ReShape's loft is least squares with refinement to the
target, the paper's is interpolation plus fairing with a user lambda. **But ReShape does not do
the one step the paper says prevents twist:** its u parameter has a single anchor (the trailing
edge), so the leading edge lands at `u = s_LE / L`, which varies along the span with the ratio of
the two sides' lengths. The leading edge, the sharpest feature after the trailing edge, then runs
diagonally across the u iso-lines; `_profile` takes the 90th percentile of the per-section knot
density (389), so a wandering peak widens into a band of dense u knots, and refinement stops at
the pole budget (`_loft_refined` 562-563, `_refit` 486-487). This is the mechanism by which the
single closed fit can run out of poles on a thin blade (inferred; see test in C1).

**Advantages / limitations.** AS: the user controls topology (any patch layout, a parametric
model with design variables, the paper's goal), but every step needs interaction, tolerances are
absolute (5.0, 50 mm), there is no acceptance test against the mesh and no sewn solid. ReShape:
automatic, tolerance-driven, valid solids; no user-defined curve network and no leading-edge
alignment. **Licence / integration.** BSD-3 throughout (the cutter needs VTK, not usable here);
nothing to port as code. The idea to take is the leading-edge split with a common parameter,
reimplemented inside `recon/sections.py` (C1).

#### B7. Joining curves: `Join3dEdges`, `JoinCurves`, `concatCurves` vs ReShape's chain refit (medium)

**AS (read).** `asiAlgo_Join3dEdges::Perform` joins exactly two edges: both converted to
B-splines (`ShapeConstruct_Curve::ConvertToBSpline`), the shared end poles moved to their midpoint,
`GeomConvert_CompCurveToBSplineCurve::Add` (`asiAlgo_Join3dEdges.cpp:150-191`, the call at 187),
the faces rebuilt with `BRepTools_ReShape` and `ShapeFix` (250-331). `concat-curves-and-check`
(`cmdEngine_Editing.cpp:4403`) reports the deviation. `asiAlgo_Utils::JoinCurves` is a C0
concatenation without knot removal (B6). Licence note: the header is BSD-3 (E. Krylova 2023),
but the body carries OpenCascade's own regression comment ("regression on file
866026_M-f276-f311.brep bug OCC482", 168) and a `GetReversedParameters` helper (73, used at 175)
that match OCCT's `ShapeFix_Wireframe` edge joining (LGPL 2.1) - inferred from memory of OCCT,
not checked against its source here. Do not copy; calling OCCT's classes from pythonocc is
unaffected.

**ReShape (read).** `kernel/edit_ops.py:280-330 merge_edge_chains`: every run of edges replaced
by one curve *refitted* through 24 points per edge (`CHAIN_POINTS` 57) within half the tolerance
(`_chain_curve` 257-277), the faces rebounded by `ShapeFix_Shape`.

**Comparison.** For a chain of exact CAD edges (a split circle, the pieces of a B-spline cut by a
seam), exact concatenation keeps the geometry (deviation 0 up to the joint snap) while ReShape's
refit moves it by up to half the tolerance and changes the curve type to a degree 3-8 B-spline.
For faceted chains (polylines) concatenation keeps every corner and a refit is the right tool.
ReShape refits in both cases. Integration: in `_chain_curve`, when not all edges of a run are
lines, try `GeomConvert_CompCurveToBSplineCurve` (with the parametrisation ratio option) and
`Geom_BSplineCurve.RemoveKnot` at each joint with a small tolerance first; keep the refit as the
fallback. 4-6 h; risk low.

#### B8. Low-relevance items: what was checked

- `asiAlgo_ReapproxContour` (read): turning-angle segmentation with a 5 degree barrier
  (header 47), points enriched every 50 mm (an absolute length, 152 and 182), monotone filter on
  each segment's chord that compares a parameter with *all* previous ones (O(n^2), 420-427),
  exact `GeomAPI_Interpolate` per segment (470), C0 joints, `makeCoarser` with an O(n^2)
  duplicate test (631-638); `ConfusionTol` defined but unused (58). ReShape: `tangency.ordered_points`
  (71-98) removes back-steps locally in O(n); edge curves come from surface intersections or
  chain refits. Nothing to take.
- `asiAlgo_InterpolateSurfMesh` (read): requires a height field over the contour's average
  plane, builds a grid from *all pairs* of node coordinates (O(N^2) nodes, 229-269), exact
  interpolation; `RemoveCoincidentPoints` never updates its "best" point (66-99). ReShape's
  freeform fit (PCA or LSCM, least squares, refinement) covers this.
- `asiAlgo_PlateOnEdges` (read): point constraints from edge samples (346-369), plate
  approximated to degree 7 / 16 segments (`GeomPlate_MakeApprox`), Mobius fairing with the
  boundary poles of the *untrimmed* approximation pinned, so the fairing does not respect the
  trimming curve; continuity is passed to `GeomPlate_PointConstraint(pnt, order)` without
  tangent data (OCC documents only orders -1 and 0 for that constructor: inferred); AS callers
  use C0 (`asiAlgo_RepatchFaces.cpp:460`). ReShape's `BRepFill_Filling` with curve constraints and
  G1 support faces (`edit_heal.py:339-349`) is the more capable call.
- `geom_InterpolateCurve` (read): basis matrix filled entry by entry with recursive `bspl_N`
  (343-382, "TODO: use optimized evaluation"), dense QR re-factored for each coordinate
  (404-450, "TODO: separated solving is a bad idea"), second-derivative end rows written for knots
  on [0, 1] only (353-371). ReShape interpolates with OCC (`GeomAPI_Interpolate`).
- `geom_CoonsSurfaceCubic` (read): procedural evaluator on [0, 1] only (`D0(0.0)`, `D0(1.0)` in
  the constructor 39-85), `dV` of P1S/P2S not implemented (309 and 340, "todo nyi"); `GetBounds`
  of both Coons classes nests `fmin` inside `fmax` for the maxima (a bug: `geom_CoonsSurfaceLinear.cpp:89`,
  `geom_CoonsSurfaceCubic.cpp:118`).
- `asiAlgo_CheckDeviations` (read): BVH projection, signed by the facet normal, one value written
  to the three nodes of the hit facet (last writer wins). ReShape's `mesh/spatial.py` computes
  exact point-triangle distances with an R-tree; equal purpose, exact.
- `asiAlgo_MeshProjectLine` (read): useful only for interactive curve drawing on a mesh, which
  ReShape does not have.

#### B9. LPT vane 5: why the parts merge fails, and what from AS can fix it

**What the code does now (read).**
- `edit/parts.py:103-135 merge_in_parts`: the selection split into two sides by the sign of the
  face normals across the camber plane (`blade_sides` 41-85); side 1 merged by
  `merge_faces(..., in_parts=False)`, then side 2, then the seam edges joined
  (`remove_extra_edges`).
- `edit/refit.py:133-153 fit_bspline` -> `recon/groupspline.freeform_fit` (an open patch on a
  domain with a 4 % margin) -> `kernel/edit_ops.py:194-240 rebuild_faces`: the new face is bounded
  by **the region's outer edges, kept** (200-214) and `ShapeFix_Face` adds pcurves, raising edge
  tolerances up to `max_tol_mm` (227-228).
- While side 1 is merged, side 2 is still faceted, so the seam between them is the original chain
  of mesh edges along the leading and trailing edges; it stays the boundary of both new faces.

**Diagnosis (inferred from the code and the geometry; test below).** On a faceted thin blade the
side split follows triangle edges, so the seam chain contains edges that cut *across* the nose.
Such an edge is a chord of the high-curvature direction; any smooth surface through its end
vertices lies off it by the sagitta `c^2 / (8 r)` (chord `c`, nose radius `r`): 1.5 mm across a
1 mm radius is 0.28 mm, the reported 0.2-0.5 mm. No refit of either side can remove that: the
tolerance belongs to the kept edge, not to the fit.

**AS options, one by one.**
- `CTiglBSplineApproxInterp` (B1): yes, for the new seam curve - least squares through the seam
  vertices with the two corner vertices (on the hub and tip loops) held exactly.
- `PatchJointAdaptor` / `SmoothenPatches` (B4): no. They need natural-bound patches whose joint
  is a boundary iso with identical poles; ReShape's sides are trimmed surfaces with a margin,
  and the hub and tip boundaries are shared with the unselected end caps, so the sides cannot be
  rebuilt as natural-bound four-sided patches without rebuilding the caps.
- Gordon / Coons (B3, B5): no. Gordon has no data between its curves and no closed sections; a
  Coons start surface needs four replaceable boundary curves (the same cap problem).
- `SmoothenCorners`: no; the leading and trailing edges meet the caps at true corners.
- The paper's blade procedure (B6): yes, as an idea for the *whole-blade* route: sides split at
  the leading edge with a common parameter there (candidate C1).

**Concrete route for the parts merge (candidate C2).** Fit both sides first (no rebuild); build
one shared seam curve per run (leading, trailing) from the seam vertices with the corner vertices
held (B1); hold both side fits to it (the seam curve's samples as heavily weighted points in
`recon/freeform._solve`, which already takes per-point `weights`, 320-321; a sparse KKT with
`spla.splu`, or `morph.solve.lexlsq`, only if the weighted gap stays above 5 % of the tolerance -
TiGL's rank condition `ncp >= m` translates to no more seam samples than pole columns the seam
crosses); then rebuild both faces in one `ShapeBuild_ReShape` pass with the new shared edge
replacing the seam chain (hub and tip edges kept). The cheap first measurement (1 h): intersect
the two current side fits near the seam (`kernel/build.on_surfaces`, `kernel/tangency.refine_tangent`
for the nearly tangent nose) and measure their gap; if it is already below the tolerance, the
constraint step can be skipped and only the edge replacement is needed.

### C. Ranked improvement candidates

**C1. Leading edge on a common u in the section loft (`recon/sections.py`).**
- Benefit: capability and pole economy for thin blades (the whole-blade Merge Faces and Mode 1
  tube fits): the leading edge becomes a u iso-line, so its knot band is narrow and the same in
  every section; optionally a triple knot there (C0) when the anchor test finds a corner on most
  sections, as the paper's C0 join does (B6) and TiGL's kinks (B1).
- Evidence: read (sections.py 362-364 single anchor; 389 percentile of densities; 562-563 pole
  budget stop; paper section 5.2 on presegmentation and twist). That this is why vane 5's single
  closed fit fails is inferred.
- How: per section, LE = the point farthest from the anchor (or the second candidate of
  `candidates`), `u_LE` = median of `s_LE/L`, piecewise-linear remap of `u` on [0, s_LE] and
  [s_LE, L]; everything after `cut_sections` unchanged. Keep the current parameterisation as
  the fallback (try both, keep the better accepted fit). `sections.py` is at 599 lines: move the
  loft and refit to a `sections_fit.py` first.
- Effort 6-10 h; risk low-medium (a fold where the remap is steep: `_regular` catches it).
- Test (minutes): `fit_sections` on LPT vane 5 coarse and medium, HPT vane 2 medium, HPT vane 1
  coarse; record per case the spread of `s_LE/L` over the sections, poles, largest vertex
  distance and accepted or not, with and without the remap. Decides whether the remap is worth it
  (it is if vane 5 is accepted or the poles drop on the vanes already accepted).

**C2. Shared seam for the two-sides merge (`edit/parts.py`, `kernel/edit_ops.py`, `recon/freeform.py`).**
- Benefit: robustness / capability: removes the 0.2-0.5 mm edge tolerance of LPT vane 5's parts
  merge at its source (B9).
- Evidence: read for the cause in code (kept seam chain, `edit_ops.py:200-214`; sequential merge,
  `parts.py:116-125`); the sagitta estimate and the vane numbers are inferred.
- How: B9's route; seam curve by C3; edge built in `reshape.kernel` (OCC there only).
- Effort 14-20 h; risk medium (the weighted seam may push a side's vertices near the nose over the
  target; acceptance stays the vertex, facet and measured-change tests).
- Test: LPT vane 5 coarse and medium, HPT vane 2 medium (regression), one synthetic faceted
  NACA-like blade: largest edge tolerance after the rebuild <= 0.10 mm, faces valid, change to the
  STL <= 0.10 mm. Diagnostic before building it: the largest distance of each kept seam edge from
  the accepted side fits (confirms the sagitta), and the gap between the two side fits (decides
  whether the constraint step is needed).

**C3. Constrained least-squares curve fit for edge chains and seams (`geometry/curvefit.py`, used by `kernel/edit_ops._chain_curve`).**
- Benefit: robustness and geometry quality: ends held exactly by elimination instead of
  `SetPole` after an unconstrained fit (edit_ops.py:271-272); interior held points (corners,
  crossings) and C0 kinks as in TiGL (B1); cubic with a small second-difference penalty and
  parameter correction instead of degree up to 8.
- Evidence: read (both sides).
- Effort 4-6 h; risk low (the deviation test of `_chain_curve` stays).
- Test: Remove Extra Edges on the faceted cylinder of `tests/reshape/edit/test_edit.py` (98,
  218, 235), the HPT vane 2 seam runs and SimJEB 22: runs merged vs `not_fitted`, `deviation_mm`,
  poles per curve, before and after.

**C4. Exact-first chain join (`kernel/edit_ops._chain_curve`).**
- Benefit: geometry quality: zero deviation and the original curve family for chains of exact
  edges; refit only for faceted chains (B7).
- Evidence: read (both sides); OCC classes `GeomConvert_CompCurveToBSplineCurve` and
  `Geom_BSplineCurve.RemoveKnot` (no AS code needed, which avoids its uncertain provenance).
- Effort 4-6 h; risk low.
- Test: the edge-run cases of `tests/reshape/edit/test_edit.py` (fused boxes 85, faceted
  cylinder 98 and 235: faceted chains must still be refitted) plus a box with a filleted edge
  split in two and SimJEB 22: `deviation_mm` 0 instead of up to half the tolerance on exact
  chains, curve types kept, validity unchanged.

**C5. Compact edge curves in the topology-preserving update (`kernel/update.fit_edge_curve`).**
- Benefit: speed and model size in Modes 2 and 3: an approximation at the material parameters
  with ends held and the pole count grown until within `tol_fit` (B2's idea without its
  parameter optimisation) instead of interpolation through 65-257 samples.
- Evidence: partly read (pole counts from `update.py:84-140`; the downstream cost is inferred).
- Effort 6-8 h; risk medium (tolerances are measured, but more edges may end near the reference
  tolerance).
- Test: three Mode 3 cases of the release set: poles per edge, largest measured edge tolerance,
  update time; accept only if no tolerance grows past its reference.

**C6. Coons fallback for four-sided C0 loops in Fill (`kernel/edit_heal._loop_face`).**
- Benefit: robustness: when `BRepFill_Filling` fails ("no patch through the loop") on a loop of
  four edges without a G1 requirement, `GeomFill_BSplineCurves(..., GeomFill_CoonsStyle)` gives
  a patch exact on its boundaries (B5).
- Evidence: read for both fill paths; OCC class behaviour inferred from its API.
- Effort 3-4 h; risk low (only reached where the current path fails; the solid is checked by
  `finish` as now).
- Test: Fill of a synthetic four-sided freeform hole and of the Delete Face & Heal test case; the
  fallback must not change any case that succeeds today.

Not recommended (with reason): porting Gordon (no data fit, no closed sections, B3); porting
`PatchJointAdaptor` (natural bounds only, approximate G1, B4); porting Mobius skinning,
multi-curve interpolation or the concave hull (ReShape's section loft and slicer are exact and
least squares, B6); `InterpolateSurfMesh`, `ReapproxContour`, `PlateOnEdges` (B8).

#### Corrections to report 32 (this area)

- "Gordon ... interpolates noise": its network curves are cubic interpolants of 100 samples of the
  input curves; the limit is that nothing between the curves is fitted or measured (B3).
- "Coons adds nothing to `BRepFill_Filling`": as a primary method yes; as a fallback for
  four-sided C0 loops it is exact on the boundaries, and OCC already provides it (B5, C6).
- "`PatchJointAdaptor`: G1 by aligning the second pole rows": correct, but only approximately G1
  (per-pole ratios), only for natural-bound patches built on one boundary curve, knots on [0, 1],
  no data check (B4).
- "the candidate for LPT vane 5 is a shared constrained seam as in TiGL's `solve`": the cause in
  the code is the kept faceted seam chain; the constrained solve is already in ReShape
  (`morph.solve.lexlsq`), so nothing of TiGL needs porting; and the whole-blade route has an
  untried, cheaper candidate in the section parameterisation (C1).
- Mobius "pinned poles" in `geom_ApproxBSurf` are not constraints (solved free, then overwritten);
  in `geom_FairBSurf` they are eliminated exactly (B5).

## 6. Area 3: canonical (analytic) surface and curve recognition and conversion, primitive fitting to points

Trees read: AS `src` (canrec, auxiliary, editing, points, cmdEngine, tests/modeling/canconv), Mobius
`deps/mobius/src` (geom/clouds, geom/primitives, core), ReShape `src/reshape`. ReShape's runtime
(`.venv`) carries **pythonocc 8.0.1 on OpenCascade 8.0.1** (`Library/include/opencascade/Standard_Version.hxx:53`),
whose headers were read for the OCCT classes that matter here (`GeomConvert_SurfToAnaSurf.hxx`,
`GeomConvert_CurveToAnaCurve.hxx`, `GeomConvert_ConvType.hxx`, `ShapeAnalysis_CanonicalRecognition.hxx`,
`ShapeCustom_Surface.hxx`) and the pythonocc stubs (`OCC/Core/GeomConvert.pyi`, `ShapeAnalysis.pyi`).
OCCT `.cxx` sources are not on disk: statements about OCCT internals are marked **(OCCT: header only)**.
Nothing was built, run or modified.

### Key findings (short)

1. **AS's canrec is not original BSD code in substance.** `RecognizeCanonical.cpp:295` says "Based on
   OpenCascade's GeomLib_IsPlanarSurface" (French identifiers `Essai`, `IsPlan`, `Bary` kept);
   `ConvertCanonical.cpp:67` "This is a copy of `ShapeCustom::ApplyModifier`"; `BRepNormalizer.h:52`
   "a slightly reworked version of BRepTools_Modifier"; `CheckIsTorusSphere`'s parameter list
   (`surf, circle, otherCircle, param1, param2, param1ToCrv, param2ToCrv, toler, isTryUMajor`) is the
   one of OCCT's private `GeomConvert_SurfToAnaSurf::TryTorusSphere` (OCCT 8 header), and
   `ConvertCanonicalCurve` mirrors `GeomConvert_CurveToAnaCurve` (`ComputeLine/ComputeCircle/GetLine/
   GetCircle/IsLinear`). The OCCT header itself is dated 1998 (OCC code, now LGPL-2.1 in OCCT).
   Treat canrec as LGPL-provenance: **do not port**. It is also **superseded**: ReShape already calls
   OCCT 8's own, newer `GeomConvert_SurfToAnaSurf` (`kernel/edit_heal.py:45,124-127`).
2. OCCT 8 offers more than AS's copy: `ConvType` Simplest/MinGap/Target, least-squares cylinder
   (`GetCylByLS`), Gauss-field cylinder (`TryCylinderByGaussField`, 20x20), revolution input
   (`CheckVTrimForRevSurf`), ellipse curves (`ComputeEllipse`) and `ShapeAnalysis_CanonicalRecognition`
   for faces, shells, wires, edges (OCCT: header only). All are wrapped in pythonocc 8.0.1.
3. AS-only capabilities: **(a)** converting **edge curves** to lines/circles in the same pass as the
   surfaces (`ConvertCanonicalMod::NewCurve/NewCurve2d/NewParameter`); **(b)** **linear extrusion**
   recognition (`CheckIsLinearExtrusion` -> `Geom_SurfaceOfLinearExtrusion`); **(c)** explicit seam
   and pcurve post-fixes (`fixFaces`: `FixShifted` at 2 tol, sphere seam shift, degenerated-edge
   fixes); **(d)** one canonical surface per shared `Geom_Surface` (cache). ReShape has none of (a)-(d):
   Simplify keeps every edge a B-spline, Mode 1 builds every curved edge as an interpolated B-spline
   (`kernel/build.py:515-526`; only plane/plane edges are segments, `:504-507`).
4. ReShape's guards are **strictly stronger** than AS's (two-sided distance, per-face edge tolerance,
   per-face rollback, solid validity), and its point/mesh fits (LM on orthogonal distance, closed-form
   seeds, torus, identifiability) have **no counterpart** in AS (AS has only a PCA plane on points).
   No AS fitting code is worth porting.
5. AS has a ready regression grid for this area (`tests/modeling/canconv`, 23 cases, public STEP/BREP in
   `data/public/cad/canrec`, `.../situ/cr`, `.../milled`) with expected surface and curve type counts:
   the natural targeted test for the candidates below.

---------------------------------------------------------------------------------------------------

### A. Inventory

Licence column: the file header; "LGPL-prov." = header says BSD-3 but the code is derived from
OpenCascade (evidence in B0). Deps: OCC = OpenCascade, Mob = Mobius, Eig = Eigen.

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| canrec/asiAlgo_ConvertCanonical.cpp/.h | `asiAlgo_ConvertCanonical::Perform, fixFaces, fixEdges, fillHistory, SetPlaneOnly, GetSummary, GetHistory`; anon `ApplyModifier` | whole-shape driver: apply the canonical modification, fix wires/faces/edges, history | BSD-3 hdr, LGPL-prov. (`ApplyModifier` copy, :67) | OCC | high (comparison: edge conversion, seam fixes) |
| canrec/asiAlgo_ConvertCanonicalMod.cpp/.h | `asiAlgo_ConvertCanonicalMod::NewSurface, NewCurve, NewPoint, NewCurve2d, NewParameter, Continuity, GetConverted(x2), SetTolerance, SetSurfaceMode, SetCurveMode, SetPlaneOnlyMode`; `t_curveWithParams` | BRepTools_Modification: new surface/curve/pcurve/vertex parameter per entity, cached | BSD-3 hdr, LGPL-prov. (pattern of OCCT ShapeCustom modifications) | OCC | high (capability gap: curves) |
| canrec/asiAlgo_ConvertCanonicalSurface.cpp/.h | `asiAlgo_ConvertCanonicalSurface::Perform, GetFitError` | B-spline/Bezier surface -> plane/cylinder/cone/sphere/torus/linear extrusion, 21x21 gap check | BSD-3 hdr, LGPL-prov. (= `GeomConvert_SurfToAnaSurf`) | OCC | high (comparison only; ReShape uses OCCT's) |
| canrec/asiAlgo_ConvertCanonicalCurve.cpp/.h | `ConvertCurve, ConvertToCircle, ConvertToLine, ConstructLine, ConstructCircle, Perform` | curve -> line (pole collinearity) / circle (3 points + 21 samples) | BSD-3 hdr, LGPL-prov. (= `GeomConvert_CurveToAnaCurve`) | OCC | high (capability gap) |
| canrec/asiAlgo_RecognizeCanonical.cpp/.h | `CheckIsPlanar, CheckIsCylindrical(x2), CheckIsTorusSphere, CheckIsLinearExtrusion(x2), CheckType(x2), IsLinear(x3), FitCircle(x2)`, templates `getCircle, fitCircle`; anon `CheckSurfacePlanar, CheckPointsOnPlane, CheckCurveOnPlane, EvaluateCurvature, TrimInf` | recognition predicates on B-Rep geometry | BSD-3 hdr; `CheckIsPlanar` & helpers LGPL-prov. (:295), `CheckIsTorusSphere` LGPL-prov.; `CheckIsCylindrical`, `CheckIsLinearExtrusion`, `EvaluateCurvature` appear AS-original | OCC | medium (extrusion idea), low (rest) |
| canrec/asiAlgo_ConvertCanonicalSummary.cpp/.h | `asiAlgo_ConvertCanonicalSummary::IsEqual, FromJSON, ToJSON, Print` | before/after counts of geometry types | BSD-3 | OCC, RapidJSON (opt.) | low (reporting) |
| auxiliary/asiAlgo_ConvertCurve.cpp/.h | `Convert2ArcLines, Convert2Polyline(x3), CheckMaxGap, CheckGaps, FixGaps(x2)`; anon `arcInfo, CheckRes, getNewParameterAndPoint, CalcNewCirc, HandleArc, convert2ArcLines` | piecewise arc/line approximation of wire curves (DXF/CNC), gap fixing, polylines | BSD-3 (Kiselev 2022), original | OCC | low (sketch profiles only) |
| auxiliary/asiAlgo_DivideByContinuity.cpp/.h | `asiAlgo_DivideByContinuity::Perform` | wrapper of `ShapeUpgrade_ShapeDivideContinuity` | BSD-3 | OCC | low (directly callable in pythonocc) |
| auxiliary/asiAlgo_Utils.cpp (canonical helpers) | `IsPlanar(x2), IsCylindrical(x6), IsConical(x3), IsSpherical, IsToroidal(x4), IsCircular(x5), IsStraight(x3), IsStraightPCurve(x2), IsBasisCircular, ConvertCanonical` | type tests with optional canrec fallback; the `ConvertCanonical` wrapper with validity report | BSD-3 | OCC | medium (`ConvertCanonical`: guard evidence), low (type tests) |
| editing/asiAlgo_FindSameHosts.cpp/.h | `operator(), findSame, IsSameSurface`; anon `isSameLine` | group faces on identical planes; geometric "same elementary surface" test | BSD-3, original | OCC | low (ReShape has two equivalents) |
| editing/asiAlgo_BRepNormalizer.cpp/.h, asiAlgo_BRepNormalization.cpp/.h | modifier with RevWires/RevFace, error reporting | engine under canrec (dependency, outside list) | BSD-3 hdr, LGPL-prov. (`BRepNormalizer.h:52`) | OCC | low (pythonocc cannot subclass `BRepTools_Modification`) |
| points/asiAlgo_PlaneOnPoints.cpp/.h | `Build(x2), internalBuild`; free `compare` | PCA plane of a point cloud (covariance + `Eigen::EigenSolver`) | BSD-3, original | Eig | low (ReShape's SVD plane is better) |
| points/asiAlgo_PlateOnPoints.cpp/.h | `Perform` | thin-plate spline through points (`GeomPlate`) over the PCA plane, approximated by a B-surface | BSD-3, original | OCC, Eig | low (freeform, other area) |
| cmdEngine/cmdEngine_Editing.cpp | `ENGINE_ConvertToCanonical` (:3881), `ENGINE_ConvertPlaneToBSurf` (:3454); registration :5242, :5309 | Tcl glue: `convert-to-canonical [-tol] [-planeOnly]`, `convert-plane-to-bsurf <res> <surf> <uDeg> <vDeg>` | BSD-3 | OCC, Mob | low (defaults are evidence) |
| cmdEngine/cmdEngine_Inspection.cpp | `ENGINE_CheckCanonical` (:6141); registration :7382 | `check-canonical [-toler]` on selected faces, prints recognised type | BSD-3 | OCC | low |
| tests/modeling/canconv/{A1..A9,B1..B9,C1..C5,begin} | Tcl `__convert-canonical` | regression grid: expected type counts after conversion, validity, tolerance growth <= 1e-3 | BSD-3 repo | data | **high as test data** |
| mobius geom/clouds/geom_BuildAveragePlane.cpp, core/core_SolveCovarianceEigens.cpp | `geom_BuildAveragePlane::Build`, `core_SolveCovarianceEigens::operator()` | PCA plane, same method as PlaneOnPoints | BSD-3 | Eig | low |
| mobius geom/primitives/geom_PlaneSurface.cpp | `ToBSurface(degU, degV)`, `TrimByPoints, InvertPoint, Eval` | plane -> Bezier-like B-surface with uniform poles | BSD-3 | none | low |
| mobius geom/primitives/geom_{Circle,Line,SphereSurface,SurfaceOfRevolution}.cpp | `Eval, GetBounds, ...` | evaluators only, no recognition | BSD-3 | none | none |
| OCCT 8.0.1 (ReShape env): GeomConvert_SurfToAnaSurf, GeomConvert_CurveToAnaCurve, GeomConvert_Func{Cylinder,Cone,Sphere}LSDist, ShapeAnalysis_CanonicalRecognition, GeomLib_IsPlanarSurface, ShapeCustom_Surface | see B11 | the maintained versions of what canrec copies | LGPL-2.1+exc. (already ReShape's kernel) | OCC | **high** (already linked; partly used) |

ReShape counterparts read: `kernel/edit_heal.py` (`canonical_surface` 111-137, `_on_surface` 140-169,
`replace_face_surfaces` 172-195, `face_departures` 198-226), `edit/heal.py` (`_analytic_surfaces` 37-58,
`simplify` 61-129), `edit/refit.py` (`region_mesh` 54-64, `subdivided` 76-104, `fit_analytic` 116-130),
`recon/fits.py` (whole), `recon/segment.py` (`_Ctx.facet_ok` 98-107, `_simplest` 146-159, `_grow`
162-189, `_split_group` 252-303), `recon/absorb.py`, `recon/intent.py`, `kernel/analytic.py`,
`kernel/convert.py`, `kernel/build.py` (`make_surface` 177-205, `analytic_solid` 431-590),
`kernel/seam.py`, `kernel/edit_surface.py` (`surface_distance` 62-72), `geometry/primitives.py`
(`primitive_distance` 85-98, `fit_primitive` 392-436), `morph/plan.py` (`plan_faces` 149-175,
`_plan_one` 178-232), `recon/parametric_features.same_surface` (38-58),
`kernel/arrangement_surfaces.same_surface` (136-140), `recon/parametric_profile.py` (1-8).

---------------------------------------------------------------------------------------------------

### B. Deep dives

#### B0. Provenance and licence of canrec (decides what may be ported)

Evidence (read):
- `asiAlgo_RecognizeCanonical.cpp:295` `/* Based on OpenCascade's GeomLib_IsPlanarSurface */`; the
  helpers `CheckSurfacePlanar` (:70-130), `CheckPointsOnPlane` (:132-143), `CheckCurveOnPlane`
  (:145-224) keep OCCT's identifiers (`Essai`, `IsPlan`, `Bary`, `TabP`, `AC`).
- `asiAlgo_ConvertCanonical.cpp:67-68` "This is a copy of `ShapeCustom::ApplyModifier`".
- `asiAlgo_BRepNormalizer.h:52-53` "a slightly reworked version of BRepTools_Modifier from OpenCascade".
- `asiAlgo_RecognizeCanonical.h:133-144` `CheckIsTorusSphere(surf, circle, otherCircle, param1,
  param2, param1ToCrv, param2ToCrv, toler, isTryUMajor, resSurf)` vs OCCT 8
  `GeomConvert_SurfToAnaSurf.hxx` private `TryTorusSphere(theSurf, circle, otherCircle, Param1, Param2,
  aParam1ToCrv, aParam2ToCrv, toler, isTryUMajor)`; same `TryCylinerCone`/`VCase` split; same
  `ComputeGap`-style 21-point check; OCCT header "Created: 1998-06-03 ... commercial software by OPEN
  CASCADE SAS" (now shipped in LGPL OCCT).
- `ConvertCanonicalCurve.h` API (`ConvertToLine, ConvertToCircle, ConstructLine, ConstructCircle`,
  `IsLinear(points, tol, dev)`) mirrors `GeomConvert_CurveToAnaCurve` (`ComputeLine, ComputeCircle,
  GetLine, GetCircle, IsLinear(aPoints, tolerance, Deviation)`).

Conclusion: canrec headers say BSD-3 (Slyadnev 2021), but the code is derived from OpenCascade
(LGPL-2.1+exception). For ReShape: **copy nothing** from canrec/BRepNormalizer; call OCCT's
maintained classes (already done for surfaces). The parts that look AS-original
(`CheckIsCylindrical`, `EvaluateCurvature`, `CheckIsLinearExtrusion`, `fixFaces` sequence,
`NewCurve2d` special cases) are BSD-3 and portable with attribution, but B4/B6 show they are better
reimplemented than ported. `ConvertCurve.cpp` (Kiselev 2022), `FindSameHosts`, `PlaneOnPoints`,
`PlateOnPoints`, `DivideByContinuity`, Mobius `geom/*`, `core/*` (not `core/occ`, LGPL) are BSD-3 original.

#### B1. Whole-shape conversion: `asiAlgo_ConvertCanonical` + `asiAlgo_ConvertCanonicalMod` vs ReShape Simplify

**AS algorithm** (read):
1. `ConvertCanonical::Perform` (`ConvertCanonical.cpp:161-242`): build the modification with tol,
   surface mode, curve mode, plane-only (:176-182); `ApplyModifier` (:69-146) runs
   `asiAlgo_BRepNormalizer` (BRepTools_Modifier copy) over the shape (compounds recursively, shared
   sub-shapes via `context`). `try { } catch (...) { return shape; }` (:192-199): **any exception
   returns the unconverted input** (all-or-nothing).
2. Per face, `Mod::NewSurface` (`ConvertCanonicalMod.cpp:201-243`): `GetConverted(S)` (:108-144)
   strips `Geom_RectangularTrimmedSurface` (:126-127), converts with
   `asiAlgo_ConvertCanonicalSurface(S, planeOnly).Perform(tol)` and **caches the result per
   `Geom_Surface` handle** (`m_cache.Add(S, newsurf)`, :135): faces sharing one B-spline surface get
   one canonical surface. Orientation: normal of the old surface at the centre of its *full* bounds
   (:219-225) vs normal of the new one at the projection of that point (`ShapeAnalysis_Surface::
   ValueOfUV`, 1e-5, :228-231); angle >= 90 deg -> `RevWires = RevFace = true` (:234-238): the face
   and its wires are reversed, the new surface is kept as recognised.
3. Per edge, `Mod::NewCurve` (:247-260) -> `GetConverted(E, C, f, l, nf, nl)` (:148-197):
   `asiAlgo_ConvertCanonicalCurve(C).Perform(tol, ...)` (line or circle, B2/B7), cached per edge
   TShape with new range (`t_curveWithParams`).
4. Per (edge, face), `Mod::NewCurve2d` (:274-401): a temporary edge with the new (or old) 3D curve
   and range; if the surface changed: `ShapeFix_Edge::FixAddPCurve(TempE, newSurf, isClosed,
   max(Confusion, 2 tol + Tol))` + `FixSameParameter` (:355-356), seam flag taken from the old face
   (`BRep_Tool::IsClosed(E, F)`, :335); a sphere seam whose two pcurves coincide is shifted by one
   period (:362-377); **guard against an OCCT 7.6 freeze** projecting a C0 periodic B-spline onto a
   surface of linear extrusion (:338-353, AS issue 315: the conversion is refused). If only the curve
   changed: the old pcurve is kept, marked not same-parameter and `FixSameParameter` reparametrises
   it (:387-394); on a plane the pcurve is dropped (OCCT computes planar pcurves on the fly, :381-384).
5. `Mod::NewParameter` (:405-442): vertex parameter = new first/last if it was the old first/last,
   else projection on the new curve (`ShapeAnalysis_Curve::Project`).
6. Post-fixes on every elementary/swept face, `fixFaces` (`ConvertCanonical.cpp:246-346`):
   `ShapeFix_Wire::FixReorder`; **`SetPrecision(2 tol); FixShifted()`** (:288-289); `FixDegenerated`;
   removal of degenerated edges without pcurve (:297-310); `FixLacking`; for several wires
   `ShapeFix_Face::FixOrientation` (:323-330); natural-restriction flag reset for plane/cylinder/cone/
   swept (:334-343). `fixEdges` (:350-362): `ShapeFix_Edge::FixVertexTolerance` on all edges,
   `ShapeFix::SameParameter(result, false, 0.0)`.
7. History by index (:366-409): valid because the modification is a homeomorphism.
8. Wrapper `asiAlgo_Utils::ConvertCanonical` (`Utils.cpp:3947-3990`): runs, prints the summary, runs
   `CheckBasic`; if invalid it only sets `summary.isValid = false` and **still returns true with the
   converted shape**; `ENGINE_ConvertToCanonical` (`cmdEngine_Editing.cpp:3881-3930`) commits it.
   Default tolerance there: `asiAlgo_CheckValidity().MaxTolerance(shape)` (:3897), i.e. a
   lossless-only policy (convert what is already canonical within the model's own tolerance).

**ReShape** (read): `edit/heal.simplify` (`heal.py:61-129`) -> `_analytic_surfaces` (:37-58): per freeform
face (B-spline, Bezier, revolution, extrusion, offset, other: `edit_heal.FREEFORM`, :67-68) first
`canonical_surface` (OCCT 8, B2), else `refit.fit_analytic` on the tessellation (B9); then
`replace_face_surfaces` (`edit_heal.py:172-195`): on a `BRepBuilderAPI_Copy`, per face `_on_surface`
(:140-169): normal of the old surface at the face's UV-box centre vs new surface at the projection
(`GeomAPI_ProjectPointOnSurf`), if opposite **the new surface is reversed** (`UReversed()`, :153-154),
a new face is made on it with the **old wires** (:155-161), `ShapeFix_Face` with
`FixAddNaturalBoundMode = 0`, `FixOrientationMode = 0`, `SetPrecision(1e-6)`,
`SetMaxTolerance(tol)` adds the pcurves by projection (:162-168), the face is kept only if
`BRepCheck_Analyzer` accepts it (:169); `ctx.Apply` and `edit_ops.finish` (solid validity,
`ShapeFix_Shape`, re-sew, STEP round trip for closed B-splines, `edit_ops.py:84-113`). Guard loop
(`heal.py:82-99`, B8), then one face at a time (:102-117).

**Comparison (evidence level: read both sides)**
- Edge curves: AS converts them (steps 3-5); ReShape never does (no `GeomConvert_CurveToAnaCurve`
  or other curve conversion anywhere in `src/reshape`; grep). After Simplify, a NurbsConvert'ed box
  with a hole (`tests/reshape/edit/test_heal.py:52-60`) gets plane/cylinder faces bounded by B-spline
  edges. AS's test grid expects edge types after conversion (e.g. `canconv/A1`: 320 circles, 184 lines,
  0 splines). Capability gap -> candidate C1.
- Seams/pcurves: AS explicitly runs `FixShifted` with a 2 tol precision, fixes degenerated edges and
  shifts a sphere seam; ReShape relies on `ShapeFix_Face`'s default wire modes at precision 1e-6 and
  takes OCCT's arbitrary `XDirection` for the new periodic surface. ReShape's own comment
  (`heal.py:85-86`) documents faces lost to "a parameter curve projected across a periodic surface's
  seam". Robustness gap -> C2.
- Orientation: both decide from a single normal pair (AS at the full-surface centre, ReShape at the
  face's UV-box centre). Both fail silently where the old normal is undefined (ReShape: `n_old is None`
  skips the check, `edit_heal.py:150`; AS: `gp_Vec::Angle` of a null vector). ReShape is protected
  afterwards by `finish` (`ShapeFix_Shape`, validity); AS is not. Reversing the surface (ReShape) vs
  the face and wires (AS) are equivalent.
- Shared surfaces: AS caches per `Geom_Surface` (one canonical surface for all faces on it); ReShape
  converts per face (`heal.py:43-57`), so two faces cut from one B-spline surface get two independent
  fits whose parameters differ, and a later `UnifySameDomain` needs its tolerance to merge them. Minor
  -> part of C2.
- Failure handling: AS is all-or-nothing and can commit an invalid shape; ReShape rolls back per face.
  ReShape is better here (read).
- Cost: AS O(faces + edges) conversions, each constant-size (21x21 grid). ReShape adds a tessellation
  and per-point OCC projections (B2) plus up to `GUARD_ROUNDS = 3` rebuilds (`heal.py:33`) with a
  tessellation and `BRepDistance` each. Speed -> C4.

Licence: AS steps 1-7 LGPL-prov. (B0); ReShape needs no port: the same behaviour is available as OCCT
calls (`ShapeFix_Wire.FixShifted/FixDegenerated/FixLacking`, `ShapeFix_Edge.FixAddPCurve`,
`GeomConvert_CurveToAnaCurve`). pythonocc cannot subclass `BRepTools_Modification`, so the ReShape
route stays "rebuild faces/edges + ShapeBuild_ReShape" (already in place).

#### B2. Surface recognition: `asiAlgo_ConvertCanonicalSurface::Perform` vs ReShape `canonical_surface`

**AS** (`ConvertCanonicalSurface.cpp:64-428`, read):
1. Only `Geom_BSplineSurface`/`Geom_BezierSurface` (:71-75): revolution/extrusion/offset inputs are
   never converted.
2. Plane first: `CheckIsPlanar(m_surf, toler)` (:80, B3), before any tolerance clamp.
3. Infinite bounds -> [-1, 1] (:95-104). Tolerance clamp `toler <= diagonal/1000` (`MagicTwist`,
   :106-109); **bug**: the diagonal is `Value(U1,V1).Distance(Value(U1+U2, (V1+V2)/2))` (:106), U is
   not halved, so for a domain not starting at 0 the point is evaluated outside the domain (B-spline
   extrapolation): the clamp is arbitrary.
4. Middle isolines on a `Geom_RectangularTrimmedSurface` of the **full surface bounds** (:115-135),
   each through `ConvertCanonicalCurve::ConvertCurve` (B7). Dead code: the "verify plane using the
   middle isolines" blocks (:139-173) return `newSurf` only if it is not null, and it is always null
   there.
5. Two circles -> torus/sphere (`CheckIsTorusSphere`, both u/v roles, :198-213, B5). Line + circle ->
   cylinder/cone (:216-309): isolines at both ends of the curved direction converted to circles,
   radii R1, R2 (middle), R3, centres P1, P3. **Cylinder** if all pairwise |Ri-Rj| < toler, axis P1->P3,
   radius **R1** only (:276-281). **Cone** if radii strictly monotonic; semi-angle = angle(straight
   iso direction, P3-P1) folded to < pi/2; placed at the smaller end (:284-306). A missing end circle
   uses R=0 and the iso point at parameter `(Last-First)/2` (:258, :272): **bug**, not the midpoint.
6. Isolines not convertible -> `CheckIsLinearExtrusion` (:311-321, B6).
7. Verification (:330-427): 21 x 21 grid over the full surface bounds; each point projected on the
   new surface in closed form for elementary types (`ElSLib::Parameters`, :360-391) or by
   `ShapeAnalysis_Surface::ValueOfUV/NextValueOfUV` (precision 1e-3) for the extrusion (:392-410);
   any distance > toler rejects; `m_fGap` = max. One-sided (old -> new).
Complexity: constant (about 21 x 25 iso samples + 441 grid points). Magic constants: 1000, 21, 20.

**ReShape** (`kernel/edit_heal.py:111-137`, read): `GeomConvert_SurfToAnaSurf(surf)` of OCCT 8 with
`ConvertToAnalytical(tol, u0, u1, v0, v1)` on the **face's UV box** (OCCT segments the B-spline to it),
else on the whole surface (:123-131); the result is accepted only if `max(conv.Gap(), distance of face
points to the new surface) <= tol` (:134-137); face points = the Simplify region's tessellation
vertices (`heal.py:44-45`, `refit.region_mesh`, deflection 0.1 tol) or 400 seeded points
(`edit_surface.sample_faces`). Distance: `surface_distance`, a Python loop of
`GeomAPI_ProjectPointOnSurf` per point (`edit_surface.py:62-72`). Fallback: `fit_analytic` on the same
mesh (`heal.py:50-57`, B9). The ConvType is not set: OCCT's default (header default argument
`GeomConvert_Simplest`; constructor body not available: inferred).

**OCCT 8** (header only): modes `GeomConvert_Target / Simplest / MinGap`, `SetTarget(GeomAbs_SurfaceType)`,
`GetCylByLS` (least-squares cylinder on points), `TryCylinderByGaussField(..., NbU=20, NbV=20,
LeastSquare)`, `TryCylinerCone`, `TryTorusSphere`, `CheckVTrimForRevSurf` (surfaces of revolution as
input, avoiding two-nappe cones), `ComputeGap`, `IsSame`, `IsCanonical`. No extrusion target.

**Comparison**
- Types: equal for elementary targets; AS adds linear extrusion; OCCT/ReShape accept more inputs
  (revolution; offset and others fall to ReShape's mesh fit). Read (AS), partly read (OCCT).
- Domain: AS verifies the **untrimmed** surface (bounds from `m_surf->Bounds()`, :93, grid :347-348);
  a face trimmed from a larger B-spline whose outside part is not canonical is refused. ReShape works on
  the face's UV box and measures only points of the face. ReShape accepts strictly more valid cases (read).
- Estimation: AS builds every primitive from 3-point circles of 2-4 isolines; a non-exact B-spline
  gives the end circles' errors directly to the axis (P1->P3) and radius (R1). OCCT 8 adds least squares
  and a Gauss-field cylinder (header). ReShape's fallback uses all mesh points with LM. Whether OCCT 8
  recognises more faces than AS's copy is **undecided** from reading (OCCT .cxx not available).
  Test: run ReShape Simplify (all faces, tol = model max tolerance as AS, and 0.10 mm) on the public
  canconv files (`canrec_001..010`, `situ/cr/linear-extrusion_0{1,2,3}`, `milled_00{1..4}`) and compare
  the remaining B-spline face counts with AS's reference numbers (B12); minutes.
- Selection: AS takes the first type that verifies in a fixed order; ReShape takes OCCT's simplest,
  while its own mesh selection (`fits.choose`, `fits.py:310-328`) prefers a richer type that is 10x
  closer when the simple one is not within 0.1 tol. Inconsistent policy -> C3.
- Guard: B8. Performance: AS constant; ReShape's per-point Python projection is the dominant cost of
  the recognition step for large regions (`region_mesh` may hold up to `MAX_SUBDIVIDED = 60000`
  triangles, `refit.py:49`) -> C4 (AS itself uses closed form for elementary results, :360-391).
- Robustness detail: AS untrims `Geom_RectangularTrimmedSurface` before conversion
  (`Mod.cpp:126-127`); ReShape passes `BRep_Tool.Surface(face)` as is. Whether OCCT 8 handles a trimmed
  wrapper is not visible from the header; untrimming is a one-line safety (part of C2).

Integration: none to port; tune the OCCT call (C3), verification (C4), placement (C2).

#### B3. Plane: `CheckIsPlanar` (+ `CheckSurfacePlanar`, `CheckPointsOnPlane`, `CheckCurveOnPlane`)

Algorithm (`RecognizeCanonical.cpp:289-488`, read): by surface type. B-spline/Bezier: all poles
(:328-351) -> `CheckSurfacePlanar` (:70-130): with > 10 poles a quick test on 5 poles; then
`GeomLib::Inertia` (barycentre, principal directions, gaps gx, gy, gz); planar iff `gz < toler`
(spread normal to the plane) and `gy > toler` (not a line). Because a (rational, positive-weight)
B-spline lies in the convex hull of its poles, `gz < toler` is a **sufficient** bound for the whole
surface (rigorous, conservative). The axes are aligned with the surface's DU/DV at the centre (:107-122).
Revolution: plane iff the axis is within 0.1 rad of the normal at the centre and the meridian lies
in the plane (`CheckCurveOnPlane` on poles or 8+3 NbIntervals samples) (:360-410). Extrusion: normal
perpendicular to the direction within `toler/(Vmax-Vmin)` and the mid-iso in the plane (:413-459).
Other: (8+3k) x (8+3k) samples (:462-483).
Limitations: PCA plane, not minimax; a slightly curved surface with spread poles can fail although the
surface is within tol (poles bulge beyond the surface); this errs on the safe side.
ReShape: the same OCCT routine runs inside `GeomConvert_SurfToAnaSurf` (inferred; AS's own comment says
it is OCCT's `GeomLib_IsPlanarSurface`, also wrapped in pythonocc). For points: `fits.fit_plane`
(`fits.py:115-127`), area-weighted SVD of centred points (no normal-equation squaring) with max
residual on all points. Verdict: nothing to port; licence LGPL-prov. Evidence: read (AS, ReShape).

#### B4. Cylinder by curvature: `CheckIsCylindrical` (+ `EvaluateCurvature`, ranges)

Algorithm (`RecognizeCanonical.cpp:492-748`, read): 11 x 11 grid (`stepsNum = 10`) of (u, v);
normal curvatures along the iso directions from the fundamental forms,
k(theta) = (L + 2 M lambda + N lambda^2) / (E + 2 F lambda + G lambda^2), lambda = tan theta (:226-272),
theta = 0 and pi/2. Radii 1/|k| (1e5 for |k| < 1e-6) must all equal the first sample's within
`toler` (:612-633); one family must be flat, the other curved (:642-657). Axis: centre of curvature of
the mid isoline (`GeomLProp_CLProps`) and direction of the derivative along the straight family
(:660-695). Ranges: corner points inverted (`ElSLib`), periodic ambiguity resolved by comparing the
isoline length (Gauss integration) with R x angle (:701-739).
Limitations (from the code): assumes the isolines are the principal directions (a cylinder with a
skewed parametrisation fails); compares radii (a curvature quantity) with a length tolerance; no
distance verification of the result at all; axis from one point; `TrimInf` replaces infinite bounds by
+-100 (:274-284). Used by feature rules (`asiAlgo_RecognizeDrillHolesRule.cpp:554`,
`asiAlgo_RecognitionRuleShaft.cpp:210`) and `check-canonical`.
ReShape: `fits.fit_cylinder` (`fits.py:168-187`): axis = least eigenvector of `FN^T FN` of facet
normals (Gauss map, no parametrisation assumption), Kasa circle in the normal plane, LM on the exact
orthogonal distance (5 parameters), accepted by max distance and facet consistency
(`fits.facet_ok`, :373-399). OCCT 8's `TryCylinderByGaussField` follows the same Gauss-map idea on the
B-spline (header). Verdict: ReShape's method is more general and verified; AS's is not worth porting
(read both). Licence: BSD-3 (appears original).

#### B5. Torus and sphere: `CheckIsTorusSphere`

Algorithm (`RecognizeCanonical.cpp:781-860`, read): given the mid circle of one family, convert the
isolines at 1/3 and 2/3 of the other parameter to circles; all three radii within toler of R; if two
centres coincide (d < toler) a **sphere** of radius R about the first centre with the other circle's
axis; else the **major circle through the three centres** (`ConstructCircle`, 3 points) gives the torus
centre, major radius and axis (cross product). Final acceptance only by the 21 x 21 gap (B2).
Limitations: exact constructions from 3 centres (noise in any centre moves the axis); spindle tori
(R < r) not distinguished; `isTryUMajor` declared `const double` (`.h:141`, a bool in use).
ReShape: `fits.fit_sphere` (`fits.py:130-143`, algebraic least squares, **no geometric refinement**),
`fits.fit_torus` (`:231-269`, axis from the Pluecker normal lines `[q x n, n]` SVD, (rho, z) Kasa circle,
LM on 7 parameters), spindle torus built as a surface of revolution of the outer arc
(`build.py:154-174`). OCCT `ShapeAnalysis_CanonicalRecognition` has no torus (header: `IsPlane,
IsCylinder, IsCone, IsSphere, IsLine, IsCircle, IsEllipse` only). Verdict: ReShape stronger (read).
Minor, not ranked: `fit_sphere` could reuse `_refine` (LM) like the other types; undecided whether it
matters; test: 3 noisy spherical caps (60, 30, 15 degrees, noise 0.02 mm) at 0.10 mm, compare max
residual algebraic vs refined.

#### B6. Linear extrusion: `CheckIsLinearExtrusion`

Algorithm (`RecognizeCanonical.cpp:864-1100`, read): mid isolines converted (B7). If one isoline is
much longer than the other (`MAGIC_RATIO = 15`, :907) an extra "elevation" test: the midpoints of 22
straight isolines (`MAGIC = 21` steps) must project onto the reference ruling within
`ELEVATION_TOL = 0.666` (**absolute model units**, :63, :984). Then 22 isolines of the straight family
(:997-1038 or :1052-1093) must each convert to a line parallel to the reference within **1 degree**
(:1036). Profile = the other mid isoline (not necessarily planar), direction = the ruling
(:1040, :1095); built as `Geom_SurfaceOfLinearExtrusion(profileIso, dir)`
(`ConvertCanonicalSurface.cpp:317-320`) and accepted only by the 21 x 21 gap with
`ShapeAnalysis_Surface` projection (B2 step 7).
Limitations: requires one isoline family to be the rulings (parametrisation-dependent); the 1 degree
window means 1.7 mm over a 100 mm ruling (only the final gap check saves it); the 0.666 mm constant
does not scale with the model or the tolerance; `plotter.DRAW_*` calls inside the loops. AS's own grid
shows the type matters on real parts: `canconv/C2` (milled_003) ends with 142 linear-extrusion faces,
`B5` (Rhino/SolidWorks bend) 19, `B6` (chamfers_21) 20, `C1` (milled_001) 14 (expected counts; the
input counts are not in the test, so how many came from B-splines is unknown).
ReShape: none. OCCT 8 `GeomConvert_SurfToAnaSurf` has no extrusion target (header). Mode 1 builds only
elementary types and B-splines.
Licence: appears AS-original (BSD-3), portable with attribution, but a reimplementation is better
(C6): direction from the Gauss map of sampled normals (normals perpendicular to d, as `fit_cylinder`'s
seed, `fits.py:175`), a planar profile from a section perpendicular to d, verification on face samples.
Evidence: read (AS), read (ReShape absence via grep).

#### B7. Curves: `ConvertCanonicalCurve`, `IsLinear`, `FitCircle`, `Utils::IsCircular/IsStraight`

AS (read):
- `ConvertCurve` (`ConvertCanonicalCurve.cpp:66-119`): a short or closed curve (|P1P2| and |P1P3| <
  2 tol) tries circle and line and keeps the smaller deviation; otherwise line first, then circle.
- `ConvertToLine` (:202-266): B-spline/Bezier poles through `IsLinear` (`RecognizeCanonical.cpp:1271-1334`):
  farthest pole pair (O(n^2)), all poles within tol of that line -> rigorous by the convex hull; the
  returned line passes through the curve's **end points** (`ConstructLine`, :271-286), parameters by
  projection (origin shifted, `cf = -c1`).
- `ConvertToCircle` (:123-198): circle through the points at c1, (2c1+c2)/3, (c1+2c2)/3
  (`gce_MakeCirc`, collinearity guard `|p0p1 x p0p2|^2 >= d0 d1 1e-9`, :290-320), X axis towards the
  first point (so cf = 0), **21 samples** within tol (sampling, not a bound), cf/cm/cl unwrapped
  monotonically so the traversal direction is kept (:184-194). No least squares; no ellipse (the
  `Geom_Ellipse` include is unused).
- `Utils::IsStraight/IsStraightPCurve` use a hard-coded 1e-2 pole tolerance (`Utils.cpp:2549, 2594`);
  `IsCircular` uses `FitCircle` with a caller tolerance (:2401-2455). Used by feature recognition.
OCCT 8 `GeomConvert_CurveToAnaCurve` (header only): line, circle and **ellipse**, `ComputeCurve(curve,
tol, c1, c2, cf, cl, gap, ConvType = MinGap, Target = Line)` static, wrapped in pythonocc as
`ComputeCurve(curve, tol, c1, c2[, type, target]) -> (curve, cf, cl, gap)`.
ReShape (read): no curve recognition. Simplify keeps edge curves; Mode 1 `analytic_solid.edge`
(`build.py:485-530`): plane/plane non-closed edges become `GC_MakeSegment` (:504-507), every other edge
is `GeomAPI_Interpolate` through points projected on both surfaces (:508-526). The parametric module
states it (`parametric_profile.py:3-4`: "the edges of a reconstructed solid are B-spline
approximations") and works around it by tracing profiles from surfaces.
Comparison: AS (and OCCT) give canonical edges; ReShape does not. For Mode 1, a plane/cylinder edge
that should be a circle is an interpolant through projected points: exact only at the samples, more
STEP data, no circular edge for downstream CAD (NX hole/arc recognition, design-intent replay). Read
both sides. -> C1, using OCCT's class (no port; ellipses included, which AS lacks).

#### B8. Guards and tolerances (AS vs ReShape)

| check | AS | ReShape |
|---|---|---|
| default tolerance | model's max tolerance (`cmdEngine_Editing.cpp:3897`), `check-canonical` 1e-3 (`Inspection.cpp:6171`) | user tolerance, 0.10 mm policy |
| internal tolerance | clamped to diag/1000 for non-planes (buggy diagonal, B2) | OCCT's own (same clamp inferred), then ReShape's own checks |
| surface deviation | one-sided, 21 x 21 grid of the untrimmed surface -> new surface (`ConvertCanonicalSurface.cpp:330-427`) | OCCT gap **and** face points -> new surface <= tol (`edit_heal.py:134-137`); after the rebuild new-face tessellation -> old solid <= tol (`face_departures`, :198-226) = two-sided |
| curve deviation | line: pole bound (rigorous); circle: 21 samples | n/a (no conversion) |
| edge/vertex tolerance | grows freely (`FixAddPCurve` at 2 tol + Tol, `FixSameParameter`, `ShapeFix::SameParameter`) | `ShapeFix_Face.SetMaxTolerance(tol)`; face rejected if any edge/vertex tolerance > tol (`heal.py:88-89`) |
| validity | `CheckBasic` reported, result committed anyway (`Utils.cpp:3967-3979`) | face `BRepCheck` (`edit_heal.py:169`), solid validity / STEP round trip / volume consistency (`edit_ops.finish`) |
| failure scope | any exception -> whole conversion dropped (`ConvertCanonical.cpp:192-199`) | per face: dropped faces re-run up to 3 rounds, then one at a time (`heal.py:82-117`) |
| test-level | grid checks type counts, validity, max-tolerance growth <= 1e-3 (`canconv/begin`) | unit tests (`test_heal.py`) |

Verdict (read): ReShape's guard is stronger in every row. One small gap: `face_departures` measures
the new face against the **whole** old solid (`BRepDistance(before)`, `edit_heal.py:212`), not the
same old face; on walls thinner than the tolerance a point could match the opposite face. Not ranked.

#### B9. Primitive fitting to points (mesh / samples)

AS: only `asiAlgo_PlaneOnPoints::internalBuild` (`PlaneOnPoints.cpp:87-200`): mean, covariance by
explicit sums (divided by n), **`Eigen::EigenSolver` (general, non-symmetric) on a symmetric matrix**,
real parts of eigenvectors, sorted, degeneracy check by cross products, prints to `std::cout`; no
weights, no residual. Mobius `geom_BuildAveragePlane` / `core_SolveCovarianceEigens` identical in method.
No sphere/cylinder/cone/torus fitting to points exists in the AS open core (grep of `src` for
point-based fitting finds only PlaneOnPoints users) or in Mobius.
OCCT 8 (header only): `GeomConvert_Func{Cylinder,Sphere}LSDist` (with gradient) and
`GeomConvert_FuncConeLSDist` (without), used by `GetCylByLS` and
`ShapeAnalysis_CanonicalRecognition::GetSurfaceByLS` (wire points); no torus.
ReShape (read): `recon/fits.py` plane (weighted SVD, :115-127), sphere (algebraic, :130-143), cylinder
(Gauss map + Kasa + LM, :168-187), cone (Gauss-map axis, apex from facet planes, two seeds, LM,
:190-228), torus (Pluecker axis + Kasa + LM, :231-269); deterministic 300-point subsample, residual on all
points (`fit_type`, :279-307); acceptance by max residual + facet consistency (sagitta-bounded,
`facet_ok`, :373-399; mesh-cap variant `segment._Ctx.facet_ok`, :98-107); `choose` (:310-328) by parameter
count with the BETTER/EXACT_FRACTION rule; Mode 3 `geometry.primitives.fit_primitive` (:392-436):
centred, scaled TRF solve with an identifiability condition limit `COND_MAX = 1e4` (:35, used
`morph/plan.py:224-226`).
Verdict: ReShape is not reinventing anything AS has; it is ahead on conditioning (SVD vs covariance
eigen-solve), types (torus, spindle torus) and acceptance tests. Nothing to port (read both).
Undecided, not ranked: for Merge Faces on **exact** B-Rep faces, `ShapeAnalysis_CanonicalRecognition`
on a shell (exact surface samples, OCCT LS) vs `refit.fit_analytic` on the tessellation. Test: 5 merges
of NurbsConvert'ed split cylinders/cones/spheres, compare success and max deviation; minutes.

#### B10. `asiAlgo_ConvertCurve::Convert2ArcLines` (medium-low)

Algorithm (`ConvertCurve.cpp:877-1068`, `HandleArc` :276-864, read): curve -> B-spline, split by
`GCPnts_UniformAbscissa(., 3)` (:924); each span: a line if the chord holds the mid point and
`CheckRes` (20 samples + midpoints between knots, :135-210) passes; else a circle through start, middle,
end built in 2D (`GccAna_Circ2d3Tan` with tolerance, after moving the three points to XOY, :347-392) and
checked; on failure the span is halved (bisection, :950-953). Consecutive collinear lines / concentric
arcs are merged; corners between line/arc pairs are rebuilt from `Extrema_ExtElC` intersections with
half-tolerance checks (:495-850); gaps closed by rotating arcs (`CalcNewCirc`, :230-259); wires
re-assembled with `ConnectEdgesToWires` and re-sewn at a hard-coded `sewTol = 0.1` (:74, :1130, :1148).
Planar use (DXF/CNC). ReShape counterpart: `recon/parametric_profile.py` builds sketch profiles from
surface traces (lines/circles only) and refuses others; a freeform profile edge has no arc/line
approximation. Potential: a numpy biarc/arc-line approximation for NX sketches of freeform profiles
(capability for design intent); not ranked (rare; different area). Licence BSD-3 original.

#### B11. OCCT 8 classes available to ReShape now (header + pythonocc stub)

- `GeomConvert_SurfToAnaSurf`: used (`edit_heal.py:124-127`); not used: `SetConvType`, `SetTarget`,
  `IsSame(S1, S2, tol)`.
- `GeomConvert_CurveToAnaCurve`: not used; `ComputeCurve` static with MinGap default, ellipse support.
- `ShapeAnalysis_CanonicalRecognition`: not used; `IsPlane/IsCylinder/IsCone/IsSphere(tol, out)` on a
  face, shell or wire, `IsLine/IsCircle/IsEllipse` on an edge or wire, `GetGap`. Possible uses: Merge
  Faces on exact faces (B9 undecided), Fill (`fill_loops` finds only planes via `BRepLib_FindSurface`,
  `edit_heal.py:334-338`; a loop on a cylinder could close with a cylinder patch, but a planar circle
  loop lies on infinitely many cylinders/cones/spheres: only usable with a neighbour's surface as the
  candidate; not ranked).
- `ShapeCustom_Surface::ConvertToAnalytical(tol, substitute)` (older, isoline-based): superseded.
- `ShapeUpgrade_ShapeDivideContinuity` (what `asiAlgo_DivideByContinuity` wraps): callable directly.
Licence: OCCT LGPL-2.1+exception, ReShape's existing kernel dependency; calling adds no dependency.

#### B12. Commands, defaults and the AS test grid

`convert-to-canonical [-tol <tol>] [-planeOnly]` (`cmdEngine_Editing.cpp:5309-5314`, impl. :3881-3930):
default tol = model max tolerance; on failure message "Face maximization failed" (copy-paste, :3915).
`check-canonical [-toler]` (`cmdEngine_Inspection.cpp:7382`, impl. :6141-6200): selected faces,
default 1e-3, prints `CheckType` (plane, cylinder by curvature, linear extrusion only; no
cone/sphere/torus) without changing the model. `convert-plane-to-bsurf <res> <surf> <uDeg> <vDeg>`
(:5242-5249, impl. :3454-3503): Mobius `geom_PlaneSurface::ToBSurface` (`geom_PlaneSurface.cpp:172-250`):
uniform knots, (deg+1) x (deg+1) poles evenly spaced on the trimmed plane (exact by linear precision);
the pole loop stops when `|next - max| < 1e-4` (:202-216), absolute in parameter units (drift on large
ranges). ReShape counterpart: `convert.bspline_of_face`/`NurbsConvert` (`convert.py:60-66, 254-283`),
degree raising available in OCCT; nothing to take.
Test grid `tests/modeling/canconv` (23 cases; `begin` defines `__convert-canonical`): load, validity,
convert, validity, compare 18 type counts, max-tolerance growth <= 1e-3. Public inputs: `data/public/cad/
canrec/*.stp|brep` (13 files, 5 KB-1.9 MB), `situ/cr/linear-extrusion_0{1,2,3}`, `chamfers/chamfers_21`,
`industrial/78477-...`, `sheet-metal/rear_camera_mount`, `milled/milled_00{1..4}`; `C4` is private.
These files are the cheapest representative inputs for C1-C4 and C6.

#### B13. Dependence on modified OpenCascade

Within scope, no code comment says a fix lives in AS's OCCT fork. The only OCCT-behaviour note is the
workaround for an OCCT 7.6 freeze in pcurve re-projection of a C0 periodic B-spline onto a surface of
linear extrusion (`ConvertCanonicalMod.cpp:338-353`, issue 315): AS refuses that conversion. canrec uses
only standard OCCT API; `BRepNormalizer` is an in-tree copy of `BRepTools_Modifier`. (AS's repository
notes, third-party text, say it builds on an OCCT 7.6 fork; other AS modules cite that fork, e.g.
`asiAlgo_HitFace.h:58`, outside this area.) ReShape runs upstream OCCT 8.0.1: whether the freeze is
fixed there is unknown; it matters only if ReShape adds extrusion targets (C6: refuse C0 periodic
profiles or time-box the projection).

#### B14. Same-surface tests

AS `FindSameHosts::IsSameSurface` (`FindSameHosts.cpp:150-220`): same type and parameters within
linTol/angTol (plane: parallel normal and point distance; cylinder: radius + same axis line; cone:
semi-angle, apex, equal direction; sphere; torus), `findSame` groups only planes with parallel X **and**
Y directions (:80-130), unused elsewhere in the open core. ReShape has a parametric twin
(`recon/parametric_features.same_surface`, :38-58, cones never merged) and a point-based two-sided test
(`kernel/arrangement_surfaces.same_surface`, :136-140). A parameter test with an angular tolerance does
not bound the distance at the far end of a large face; ReShape's point-based variant does. Nothing to
take (read both).

---------------------------------------------------------------------------------------------------

### C. Ranked improvement candidates

#### C1. Canonical edge curves: lines, circles, ellipses after Simplify and in Mode 1 analytic solids
- Benefit: geometry quality and capability (exact conic edges on analytic faces; smaller STEP; circular
  edges that downstream CAD and ReShape's own feature/profile code can read; lower edge tolerances).
- Evidence: AS converts curves with the surfaces (`ConvertCanonicalMod.cpp:148-197, 247-260, 274-401,
  405-442`; grid `canconv/A1` expects 320 circles + 184 lines, 0 spline curves). ReShape: Simplify keeps
  B-spline edges (`edit_heal.py:155-169`); Mode 1 interpolates every non plane/plane edge
  (`build.py:504-526`), acknowledged in `parametric_profile.py:3-4`.
- What/where: `kernel/edit_heal.py` (or a new `kernel/edit_curves.py`, < 150 lines): for each edge whose
  adjacent faces are all elementary after Simplify, `GeomConvert_CurveToAnaCurve.ComputeCurve(c, budget,
  f, l)` (MinGap; line/circle/ellipse); accept if the conic is within `budget` of samples of the old
  curve **and** of both faces' surfaces; rebuild the edge with the same vertices
  (`BRepBuilderAPI_MakeEdge(conic, V1, V2, cf, cl)`), `ShapeBuild_ReShape.Replace`, then pcurves on the
  faces (`ShapeFix_Edge.FixAddPCurve` + `FixSameParameter`, as AS step 4), seam flag from the old face.
  The existing guard loop judges the result. In `kernel/build.py:edge` the same conversion on the
  interpolant (`c`) with `budget` a small share of the sewing tolerance; plane/cylinder and
  plane/cone pairs of a design-intent model are exact circles/ellipses.
- Effort: Simplify 6-8 h, Mode 1 4-6 h (with tests). Risk: medium (closed circles with one vertex,
  seam edges, vertex tolerance growth; contained by `face_departures` edge-tolerance check and
  validity; Mode 1 by its sewing/validity checks).
- Targeted test: `test_heal.py` `_nurbs_block` (box with a through hole, NurbsConvert): after Simplify
  expect 13 lines (12 box edges + the hole's seam) and 2 circles, no B-spline edge, max edge tolerance
  not above today's; canconv `canrec_001.brep`,
  `canrec_006.stp`, `canrec_008.stp` at the model tolerance: compare ReShape's line/circle counts with
  AS's expected numbers; Mode 1 on 3 analytic STL cases at 0.10 mm: count conic edges, max edge
  tolerance, deviation, validity before/after.

#### C2. Placement of the recognised surface: seam, pcurve fixes, shared surfaces (Simplify)
- Benefit: robustness (fewer faces dropped by the guard, lower edge tolerances).
- Evidence: ReShape's own note of faces lost to pcurves projected across a seam (`heal.py:85-86`);
  `_on_surface` keeps OCCT's arbitrary `XDirection` and runs `ShapeFix_Face` at precision 1e-6 with
  default wire modes (`edit_heal.py:155-168`); AS runs `FixShifted` at 2 tol, `FixDegenerated`, removes
  degenerated edges without pcurves, `FixLacking`, shifts sphere seams (`ConvertCanonical.cpp:270-319`,
  `ConvertCanonicalMod.cpp:362-377`) and caches one canonical surface per `Geom_Surface`
  (`ConvertCanonicalMod.cpp:113-138`); AS untrims `Geom_RectangularTrimmedSurface` first (:126-127).
  ReShape already has the seam placement logic for Mode 1 (`kernel/seam.py:47-79`, used in
  `build.py:473-482`).
- What/where: in `_on_surface`: (a) for cylinder/cone/sphere/torus set the surface's position so
  u = 0 runs through the old face's seam edge when the face wraps (`BRep_Tool.IsClosed(e, face)`), else
  through the middle of the largest angular gap of the face samples (`seam.seam_direction/open_seam`);
  (b) after `ShapeFix_Face`, `ShapeFix_Wire` on each wire with `SetPrecision(~tol)`: `FixShifted`,
  `FixDegenerated`, `FixLacking` (AS order); (c) normal orientation by a majority over several face
  sample points instead of one UV-box centre; (d) untrim trimmed-surface wrappers before conversion;
  (e) in `_analytic_surfaces`, reuse one recognised surface for faces on the same underlying surface
  handle. ~60 lines.
- Effort: 3-5 h. Risk: low (all inside the existing guard).
- Targeted test: NurbsConvert'ed full rod (wrapping, seam edge), C-shaped half pipe, hemisphere,
  torus ring, plus `canrec_003.stp`, `canrec_007.stp` (cones), `canrec_010.stp` (AS's freeze case):
  number of faces kept by the guard and max edge tolerance, before/after; validity.

#### C3. Closed-form verification distances in `canonical_surface` (speed)
- Benefit: speed of Simplify's recognition (and of any later verification against elementary surfaces);
  same decisions.
- Evidence: `surface_distance` is one `GeomAPI_ProjectPointOnSurf` Python round trip per point
  (`edit_surface.py:62-72`) over the region's tessellation vertices (`heal.py:44-45`; regions up to
  60 000 triangles, `refit.py:49`); AS verifies elementary results in closed form
  (`ConvertCanonicalSurface.cpp:360-391`); ReShape already has vectorised closed-form distances for
  the same frames (`geometry/primitives.primitive_distance`, `:85-98`, fed by `read_primitive`-style
  frames, as `morph/plan._parametrisation_gap` does, `plan.py:84-95`).
- What/where: `kernel/analytic.py`: a `read_surface_primitive(Geom_Surface)` (the adaptor part of
  `read_primitive`, ~10 lines); `canonical_surface` uses `primitive_distance` for elementary results and
  keeps the OCC projection for other types. 
- Effort: 1-2 h. Risk: low (exact formulas; compare decisions in the test).
- Targeted test: Simplify on a part with ~30 B-spline faces (the `_nurbs_block` pattern applied to a
  canconv part such as `canrec_005.stp`, 37 faces after AS's conversion): wall time of `_analytic_surfaces` before/after; identical recognised/fitted/kept sets and
  gaps equal within 1e-9 mm.

#### C4. One selection policy for OCCT recognition and Mode 1 fits (MinGap when not exact)
- Benefit: geometry quality (keeps the design radius instead of flattening a large-radius band; keeps
  margin of the tolerance for the edges).
- Evidence: `canonical_surface` takes OCCT's default (Simplest: header default argument, inferred for
  the constructor), returning a plane for any band within tol; Mode 1's `fits.choose` takes a richer
  type when it fits 10x closer and the simple one is not within 0.1 tol (`fits.py:23-24, 310-328`);
  OCCT offers `SetConvType(GeomConvert_MinGap)` (header, pythonocc stub).
- What/where: in `canonical_surface`, if the Simplest gap > `EXACT_FRACTION * tol`, convert again with
  MinGap and keep it when its gap x `BETTER` <= the Simplest gap. ~10 lines.
- Effort: 1 h. Risk: low.
- Targeted test: NurbsConvert'ed cylinder band R = 2000 mm, 30 mm wide (sagitta ~0.056 mm) and a cone
  of 1 degree semi-angle that a cylinder holds within 0.10 mm: chosen type and gap before/after; the
  test_heal box still gives planes/cylinder.

#### C5. Strict canonical pre-pass of B-spline reference faces for Mode 2/3
- Benefit: capability and quality in morphing (more faces kept exactly analytic when the reference
  STEP encodes primitives as NURBS, e.g. a model morphed before, or exporters writing B-spline
  cylinders).
- Evidence: `morph/plan.plan_faces` sends every non-analytic reference face to B-spline morphing
  (`plan.py:163-166`); keep-analytic needs `read_primitive` of the reference face (`plan.py:179`) and
  pcurve anchoring on the reference's analytic parameters (`kernel/analytic.derive_pcurves`, :156-190).
  An exact rational B-spline primitive (what `NurbsConvert` writes) has isolines that are exact
  circles/lines, so the isoline-based recognition (B2) reproduces it to rounding size; AS runs its
  conversion at the model's own tolerance (lossless policy, B12) for such inputs. Whether OCCT 8 reaches
  <= 1e-6 mm on them is to be confirmed by the test below.
- What/where: before planning, run `replace_face_surfaces` on a copy of the reference for faces whose
  OCCT gap <= `PARAM_CHECK_TOL_MM` (1e-6 mm, `plan.py:59`) and, after C1, their edges; check that the
  topology index (entity ids) is unchanged; report the promoted faces. In `pipeline/morph_path.py`
  (or the reference loader), opt-in flag first.
- Effort: 4-6 h. Risk: medium (entity-id preservation, report semantics: output face types differ
  from the reference file's).
- Targeted test: 3 reference STEPs converted to all-NURBS by `BRepBuilderAPI_NurbsConvert`, Mode 3 with
  a smooth displacement field at 0.10 mm: number of kept analytic faces and accuracy vs the run on the
  original analytic reference (should match).

#### C6. Linear-extrusion surfaces as a recognised type (Simplify first)
- Benefit: capability (milled walls and sheet-metal flanges with spline profiles become exact ruled
  surfaces with straight rulings; better downstream editing than a B-spline).
- Evidence: AS recognises it (`RecognizeCanonical.cpp:864-1100`, `ConvertCanonicalSurface.cpp:311-321`);
  AS's grid ends with 142/20/19/14 extrusion faces on `milled_003`, `chamfers_21`,
  `rhino_solidworks_..._Bend4`, `milled_001`; OCCT 8 has no such target; ReShape has none.
- What/where: reimplement, do not port (AS's isoline method is parametrisation-bound, uses an absolute
  0.666 mm and a 1 degree window, B6): direction d = least singular vector of sampled unit normals
  (accept if max |n . d| <= tol / extent); profile = section of the face's surface by a plane
  perpendicular to d (`BRepAlgoAPI_Section` exists in `edit_ops.py:357`) or the isoline most
  perpendicular to d projected on that plane, approximated as a planar B-spline curve; surface
  `Geom_SurfaceOfLinearExtrusion(profile, d)`; verification by face samples and the existing guard;
  refuse C0 periodic profiles (AS issue 315). `kernel/edit_heal.py` + ~120 lines in a new module.
- Effort: 8-12 h. Risk: medium (profile quality, pcurve projection on extrusion surfaces, OCCT
  projection time).
- Targeted test: `situ/cr/linear-extrusion_01.brep`, `_02.brep`, `_03.stp`, `milled_004.stp`: number of
  B-spline faces converted to extrusions vs AS's expected counts (1, 6, 3, 5), max deviation <= tol,
  validity, time per face.

Not recommended: porting any canrec/BRepNormalizer code (LGPL provenance, superseded by OCCT 8 calls);
`CheckIsCylindrical` (parametrisation-bound, unverified); `PlaneOnPoints`/Mobius average plane (worse
conditioned than `fits.fit_plane`); `PlateOnPoints` (no deviation control, other area).

## 7. Area 4: topology editing, Euler operators, defeaturing, edge rebuilding, repatching / face maximization, topology repair

Scope as briefed. AS = `references/AnalysisSitus/src`, RS = `src/reshape`.
Paths below are relative to those roots. The source was read only. Nothing was built or run.

Context that matters for every comparison: ReShape runs on pythonocc-core 8.0.1 (`environment.yml:18`,
`.venv/Lib/site-packages/OCC/__init__.py:6-8`), so its OpenCascade is 8.0. Analysis Situs forks
several OCCT 7.x classes, and the comments in its code name OCCT 7.6 as the baseline. When AS
carries a fix for an OCCT defect, that defect may already be fixed in ReShape's kernel. In those
cases the verdict below says so and is marked "undecided".

Evidence levels: **read** (both sides read), **partly read** (one side, or the upstream OCCT source,
which is not available locally, inferred), **inferred**.

---------------------------------------------------------------------------------------------------

### A. Inventory

Licence: "BSD-3" = BSD-3 header (S. Slyadnev unless noted). "LGPL-derived" = BSD header, but the code
is demonstrably taken from LGPL OpenCascade (the evidence is given in the row). Such code must not be
copied.

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo/editing/asiAlgo_BRepNormalization.{h,cpp} | `asiAlgo_BRepNormalization` | `BRepTools_Modification` subclass with an error flag | BSD-3 | OCC | low (plumbing) |
| asiAlgo/editing/asiAlgo_BRepNormalizer.{h,cpp} | `asiAlgo_BRepNormalizer` (Perform, rebuildRecursively, createNewVertices, fillNewCurveInfo, createOtherVertices) | Header says "slightly reworked version of BRepTools_Modifier" (h:52); code keeps OCCT bug tags (`//OCC217` cpp:291, `OCC21772` cpp:400) | **LGPL-derived** | OCC | low (do not copy; pythonocc has `BRepTools_Modifier`) |
| asiAlgo/editing/asiAlgo_ConvertToBezier.{h,cpp} | `asiAlgo_ConvertToBezier`, `asiAlgo_KnotStatus`; ConvertCurve/ConvertSurface/Simplify/knot-removability analysis | Cubic Bezier-form conversion: degree elevation, per-span reapproximation; `Simplify` removes interior knots one by one with `RemoveKnot(i,0,tol)` (cpp:580), then measures the deviation | BSD-3 (E. Krylova) | OCC, Mobius (`geom_BSplineSurface`, cascade bridge) | medium-low (knot removal after an exact concatenation, see B4) |
| asiAlgo/editing/asiAlgo_DeleteEdges.{h,cpp} | `asiAlgo_DeleteEdges::Perform` | `BRepTools_ReShape::Remove` of edges (and optionally their vertices) | BSD-3 | OCC | none (makes invalid topology by design) |
| asiAlgo/editing/asiAlgo_DetachFaces.{h,cpp} | `asiAlgo_DetachFaces::Perform` | Replaces faces by deep copies, which breaks edge sharing | BSD-3 | OCC | none |
| asiAlgo/editing/asiAlgo_Edge2Rebuild.h | `asiAlgo_Edge2Rebuild`, `asiAlgo_Edges2Rebuild` | Edge plus its "frozen" vertices, updated through the history; a repeated edge keeps the intersection of the frozen sets | BSD-3 | OCC | medium (part of blend suppression, B2) |
| asiAlgo/editing/asiAlgo_Euler.{h,cpp} | `asiAlgo_Euler` (Perform timer wrapper) | Base of the Euler operators | BSD-3 | OCC | low |
| asiAlgo/editing/asiAlgo_EulerKEF.{h,cpp} | `asiAlgo_EulerKEF::perform` | Kill edge+face: removes a face and replaces (or removes) an edge through `TopoKill`. Topology only; no geometry update | BSD-3 | OCC | medium (B2) |
| asiAlgo/editing/asiAlgo_EulerKEV.{h,cpp} | `asiAlgo_EulerKEV::perform` | Kill edge+vertex: removes an edge and merges one end vertex into the other. Topology only; curve ends and tolerances not updated | BSD-3 | OCC | medium (B2) |
| asiAlgo/editing/asiAlgo_EulerKFMV.{h,cpp} | `asiAlgo_EulerKFMV::perform` | Kill face+make vertex: KEV on every edge of a face, then removes the face | BSD-3 | OCC | low |
| asiAlgo/editing/asiAlgo_EulerPoincare.{h,cpp} | `asiAlgo_EulerPoincare::Check` (cpp:44) | Checks V − E + F − R − 2(S − H) = 0 (cpp:59). Degenerate edges are excluded; the genus H is given by the user | BSD-3 | OCC | medium (guard, C1) |
| asiAlgo/editing/asiAlgo_FindFree.{h,cpp} | `asiAlgo_FindFree::FindEdges` | Non-degenerate edges with one owning face | BSD-3 | OCC | low (RS `closure_report`) |
| asiAlgo/editing/asiAlgo_FindNonmanifold.{h,cpp} | `asiAlgo_FindNonmanifold::FindEdges` | Edges with more than 2 owning faces | BSD-3 | OCC | low (RS `closure_report`) |
| asiAlgo/editing/asiAlgo_FindSameHosts.{h,cpp} | `asiAlgo_FindSameHosts::operator()`, `findSame`, static `IsSameSurface` | Groups faces on identical planes (x and y axes parallel, plane distance ≤ 1e-7). `IsSameSurface` gives closed-form same-surface tests for plane, cylinder, cone, sphere and torus | BSD-3 | OCC | low-medium |
| asiAlgo/editing/asiAlgo_FrozenVertices.h | `asiAlgo_FrozenVertices` | Set of vertices left untouched by edge rebuilding | BSD-3 | OCC | low |
| asiAlgo/editing/asiAlgo_History.{h,cpp} | `asiAlgo_History` (t_item graph, Modified/Generated/Deleted, iterators, Create from `BRepTools_History`, Concatenate, GetLastModified…) | Topological history graph across operations | BSD-3 | OCC | low-medium (naming, B6) |
| asiAlgo/editing/asiAlgo_InvertFaces.{h,cpp} | `asiAlgo_InvertFaces` | Reverses chosen faces by a recursive rebuild | BSD-3 | OCC | low |
| asiAlgo/editing/asiAlgo_InvertShells.{h,cpp} | `asiAlgo_InvertShells` | Reverses shells | BSD-3 | OCC | low |
| asiAlgo/editing/asiAlgo_Join3dEdges.{h,cpp} | `asiAlgo_Join3dEdges::Perform/joinEdges`, anon `JoinCurves/GetReversedParameters/SegmentCurve/GetCurveCopy` | Exactly concatenates the 3D curves of 2 edges (`GeomConvert_CompCurveToBSplineCurve`); the joint pole is averaged; no p-curves | BSD-3 header, but the helpers carry OCCT developer comments (`//gka protection…` cpp:82, `bug OCC482` cpp:168): **LGPL-derived** (from OCCT ShapeFix; inferred) | OCC | low-medium (idea only, B4) |
| asiAlgo/editing/asiAlgo_JoinEdges.{h,cpp} | `asiAlgo_JoinEdges::Perform/joinEdges/chooseOrder`, anon `JoinCurves` | Concatenates 2 edges in the p-curve space of one face (gap ≤ 1e-4, cpp:68), rebuilds the 3D curve with `FixAddCurve3d` (cpp:507), rebuilds only that face | Same helpers plus `abv 01 Sep 99` comment (cpp:240): **LGPL-derived** (inferred) | OCC | low |
| asiAlgo/editing/asiAlgo_ModBase.{h,cpp} | `asiAlgo_ModBase::intersectCurves`, `correctOriC` (cpp:100) | Base of the edge-rebuild modifications. Orientation of a new curve: the old start point is projected onto it and the tangents compared there | BSD-3 | OCC | medium (B2/B3) |
| asiAlgo/editing/asiAlgo_ModConstructEdge.{h,cpp} | `asiAlgo_ModConstructEdge` (Init/initSituation cpp:422, NewCurve, NewPoint, NewCurve2d, NewParameter, buildPCurve) | Rebuilds one edge: re-intersects its two face surfaces (`GeomAPI_IntSS`), then its vertices by curve/surface intersection with the terminating faces. Frozen vertices are kept; p-curves by `ShapeConstruct_ProjectCurveOnSurface` | BSD-3 (runs inside the LGPL-derived normalizer) | OCC | medium (B2/B3) |
| asiAlgo/editing/asiAlgo_ModConstructEdgeShell.{h,cpp} | `asiAlgo_ModConstructEdgeShell` | Shell variant: vertices projected onto the intersection curve; the adjacent edges are replaced by straight segments (`GC_MakeSegment`, cpp:140) | BSD-3 | OCC | low (sheet-metal only) |
| asiAlgo/editing/asiAlgo_ModEdgeInfo.h | `asiAlgo_ModEdgeInfo` (Situation, Resolution) | Data of the edge neighbourhood (s1, s2, t1, t2, extra fan) | BSD-3 | OCC | low (support) |
| asiAlgo/editing/asiAlgo_Naming.{h,cpp} | `asiAlgo_Naming` (InitNames, GenerateName, SetName, Actualize) | Persistent names on the topology graph, carried by the history | BSD-3 | OCC | low-medium (B6) |
| asiAlgo/editing/asiAlgo_NamingInfo.{h,cpp} | `asiAlgo_NamingInfo` (JSON) | Serialisation of the naming registry | BSD-3 | rapidjson (optional) | none |
| asiAlgo/editing/asiAlgo_RebuildEdge.{h,cpp} | `asiAlgo_RebuildEdge::Perform` | Runs ModConstructEdge in BRepNormalizer and records the history of 11 situation entities plus the extra fan | BSD-3 | OCC | medium (B2/B3) |
| asiAlgo/editing/asiAlgo_RehostFaces.{h,cpp} | `asiAlgo_RehostFaces::Perform/moveWires` | Moves the wires of several faces onto the first face's surface. P-curves are **not** recomputed (the ShapeFix_Wire block is commented out) | BSD-3 | OCC | low (RS `_absorb` does more) |
| asiAlgo/editing/asiAlgo_RepatchFaces.{h,cpp} | `asiAlgo_RepatchFaces::Perform` (cpp:119), `repatchGroup` (cpp:337) | Replaces adjacent faces by one plate surface (`asiAlgo_PlateOnEdges`: GeomPlate + optional Mobius fairing), kills the old faces, sews | BSD-3 | OCC, Mobius (fairing) | high (counterpart of Merge Faces, B5) |
| asiAlgo/editing/asiAlgo_SmallEdges.{h,cpp} | `asiAlgo_SmallEdges::Perform` | `ShapeFix_Wireframe::FixSmallEdges` with precision = len and `SetLimitAngle(ang_deg)` (cpp:61). Degrees passed; OCCT compares in radians (inferred) | BSD-3 | OCC | medium-low (RS `drop_short_edges`) |
| asiAlgo/editing/asiAlgo_SuppressBridged.{h,cpp} + NOTES-bridged.md | `asiAlgo_SuppressBridged` (perform cpp:1179, IsSameDomain :1033, ContinuingDirection :1102, WindsAroundPeriod :939); anon `buildBridge` :344, `retrimBridge` :709, `pullToIntersection` :316, `buildPatch` :819, `mergeSameDomain` :149, `isSameCurveGeometry` :455 | Removes a feature by re-closing the gap on the **original** surfaces of its neighbours: bridges between interrupted edges, one patch per surface and contour, sewing, same-domain merge | BSD-3 (2026). Calls the LGPL `asiAlgo_UnifySameDomain` (only linked) and `asiAlgo_SurfaceMeetingPoint` (BSD-3; Mobius `core_LMSolver`, Eigen) | OCC, Mobius, Eigen | **high** (B1.3) |
| asiAlgo/editing/asiAlgo_SuppressFaces.{h,cpp} | `asiAlgo_SuppressFaces::Perform` | `BRepTools_ReShape` removal of faces with their wires, edges and vertices | BSD-3 | OCC | medium (used by soft suppression) |
| asiAlgo/editing/asiAlgo_SuppressFeatures.{h,cpp} | `asiAlgo_SuppressFeatures::operator()` (cpp:82) | Chain: soft → hard (OCCT defeaturing, 20 s budget) → bridged; the input is returned unchanged on failure | BSD-3 | OCC | high (counterpart of Delete Faces, B1) |
| asiAlgo/editing/asiAlgo_SuppressHard.{h,cpp} | `asiAlgo_SuppressHard::Perform` (cpp:235), `isConfinedChange` (cpp:416), `BudgetIndicator`, `runDefeaturingJob` | `BRepAlgoAPI_Defeaturing`, optionally in a time-budgeted worker thread on a deep copy; rejects warnings and an unconfined volume change | BSD-3 | OCC | high (already partly ported, B1.2) |
| asiAlgo/editing/asiAlgo_SuppressSoft.{h,cpp} | `asiAlgo_SuppressSoft::Perform` (cpp:77), `collectLocalFeature`; uses `features/asiAlgo_CheckInsertion::Check` | Deletes topologically the features that are attached only through inner wires of their neighbours | BSD-3 | OCC | **high** (C2) |
| asiAlgo/editing/asiAlgo_TopoKill.{h,cpp} | `asiAlgo_TopoKill` (AskRemove, AskReplace, Apply, buildTopoGraphLevel, chooseOri cpp:341) | Recursive rebuild of the topology graph with removals and replacements, and history | BSD-3 | OCC | low-medium (RS uses `ShapeBuild_ReShape`) |
| asiAlgo/auxiliary/asiAlgo_UnifySameDomain.{h,cpp} | `asiAlgo_UnifySameDomain` | Fork of OCCT `ShapeUpgrade_UnifySameDomain` (3436 lines) | **LGPL-2.1** (OCCT header) | OCC | medium (diff only, B5.3; never copy) |
| asiAlgo/auxiliary/asiAlgo_ModelRefine.{h,cpp} | `FaceTypedPlane/Cylinder/BSpline`, `FaceUniter`, `BRepBuilderAPI_RefineModel` | FreeCAD's coplanar and cocylindrical face uniter. Not referenced anywhere else in AS (grep) | **LGPL-2+** (FreeCAD, T. Anderson) | OCC | none |
| asiAlgo/auxiliary/asiAlgo_CompleteEdgeLoop.{h,cpp} | `asiAlgo_CompleteEdgeLoop::operator()`, `traverse` (recursive) | Flood fill over free edges from a seed edge (gap-filling dialog) | BSD-3 | OCC | low (RS uses `ShapeAnalysis_FreeBounds`) |
| asiAlgo/blends/asiAlgo_SuppressBlendChain.{h,cpp} | `asiAlgo_SuppressBlendChain::Perform` (cpp:315), `IsValidFace` (cpp:61), `initTopoConditions`, `performTopoOperations` (cpp:579), `performGeomOperations` (cpp:614), `isCollapsed`/`collapseEdge` (cpp:703/719), `checkChainSuppressible` (cpp:762) | Fillet removal by Euler operators (KEV on cross edges, KEF on blend faces), then exact edge re-intersection (RebuildEdge) | BSD-3 | OCC | medium-high (B2, C6) |
| asiAlgo/blends/asiAlgo_SuppressBlendsInc.{h,cpp} | `asiAlgo_SuppressBlendsInc::Perform` | Loop: recognise → suppress one chain → recognise again; failed faces remembered by TShape | BSD-3 | OCC | medium (pattern = RS `remove_small_faces` loop) |
| asiAlgo/blends/asiAlgo_SuppressBlendShell.{h,cpp} | `asiAlgo_SuppressBlendShell::Perform`, `buildExtensionFace` | Sheet-metal bend: kills the bend face, adds 2 ruled extension faces up to the support intersection, `SewMaximize` | BSD-3 | OCC | low |
| asiAlgo/blends/asiAlgo_RebuildIsolatedEdgeShell.{h,cpp} | `asiAlgo_RebuildIsolatedEdgeShell::Perform` | Runs ModConstructEdgeShell in the normalizer | BSD-3 | OCC | low |
| asiEngine/asiEngine_Editing.{h,cpp} | `asiEngine_Editing::CheckEulerPoincare` | Wrapper of the Euler-Poincaré check | BSD-3 | OCC | low |
| cmdEngine/cmdEngine_Editing.cpp: `_KillSubShape`, `ENGINE_KillVertex/Edge/Face(-defeat)/Faces/SubShape`, `ENGINE_KillSolidByFace` (:1234) | TopoKill removal; `-defeat` → `asiAlgo_Utils::BooleanRemoveFaces` (Defeaturing) | Manual kill tools with no geometric repair | BSD-3 | OCC | low |
| cmdEngine_Editing.cpp: `_MergeSubShapes` (:498), `merge-vertices/edges` | TopoKill `AskReplace` with the operand's orientation (no geometric orientation check) | Purely topological merge; tolerances not updated | BSD-3 | OCC | none |
| cmdEngine_Editing.cpp: `ENGINE_Repair` (:1459), `ENGINE_RepairShifted` (:1507) | `ShapeFix_Shape` on the part; `ShapeFix_Face` with FixShiftedMode on selected faces (result only drawn) | Generic healing | BSD-3 | OCC | low (RS `finish` already uses ShapeFix_Shape) |
| cmdEngine_Editing.cpp: `ENGINE_SetFaceTolerance` (:1582), `ENGINE_SetTolerance` (:1624) | `ShapeFix_ShapeTolerance::SetTolerance(shape, toler)` (:1655) | Forces a user tolerance, unmeasured | BSD-3 | OCC | none (RS measures, B3) |
| cmdEngine_Editing.cpp: `ENGINE_RebuildEdge` (:1673), `ENGINE_HealSmallEdges` (:2214), `ENGINE_Repatch` (:2258), `kill-blend`, `kill-blends-inc` | Drivers of RebuildEdge, SmallEdges, RepatchFaces, SuppressBlendChain, SuppressBlendsInc | Command layer | BSD-3 | OCC | see the algorithms |
| cmdEngine_Editing.cpp: `ENGINE_SuppressFeatures(Bridged)` (:1012/:1132) | Drivers with `-budget`, `-increase/-decrease` | Command layer | BSD-3 | OCC | see B1 |
| cmdEngine_Editing.cpp: `ENGINE_Sew` (:3649), `ENGINE_SewMaximize` (:3709), `ENGINE_MaximizeFaces` (:3768); `asiAlgo_Utils::Sew/SewMaximize/MaximizeFaces` (Utils.cpp:3702/3789/3870-3940) | Sewing with history and solid recovery; SewMaximize = sew at ≥ 0.01 (Utils:3797), then USD at 1° (Utils:3925); maximize-faces at angTol 0.1 rad by default (cmd:3789) | Face maximisation | BSD-3 (calls LGPL fork) | OCC | medium (B5) |
| cmdEngine_Editing.cpp: `ENGINE_RebuildBounds` (:3934), `asiAlgo_Utils::RebuildBounds` (Utils:5607) | Removes each 3D curve and rebuilds it from the first p-curve (`FixAddCurve3d`) | Edge 3D-curve recovery | BSD-3 | OCC | low-medium (B3) |
| cmdEngine_Editing.cpp: `ENGINE_ConnectEdgesToWires` (:3977) | `ShapeAnalysis_FreeBounds::ConnectEdgesToWires` | Wire assembly | BSD-3 | OCC | none (RS uses the same OCC call) |
| cmdMisc/cmdMisc.cpp: `MISC_CheckGaps` (:3977), `MISC_RepairGaps` (:4027) → `asiAlgo_ConvertCurve::CheckGaps/FixGaps` | `ShapeFix_Wire::FixGaps3d` with ModifyGeometry | Gaps in drawn wires | BSD-3 (S. Kiselev) | OCC | low |
| cmdEngine/cmdEngine_Inspection.cpp: `check-euler` (:6827) | Dialog → `asiAlgo_EulerPoincare::Check` | Topology check | BSD-3 | OCC | see EulerPoincare |

---------------------------------------------------------------------------------------------------

### B. Deep dives

#### B1. Feature removal: Analysis Situs' chain against ReShape's Delete Faces / Remove Small Faces

**Analysis Situs.** `asiAlgo_SuppressFeatures::operator()` (SuppressFeatures.cpp:82) runs three steps:
1. soft suppression (cpp:107);
2. if no face was suppressed: `asiAlgo_SuppressHard` with a 20 s budget (`DefaultHardBudget`, SuppressFeatures.h:90; cpp:124);
3. if that fails: `asiAlgo_SuppressBridged` (cpp:138).

The result is never an empty shape: on failure the input comes back unchanged and the faces are
reported as unsuppressed.

**ReShape.** `delete_faces` (edit/operations.py:400) runs `defeature` (kernel/feature_geom.py:232).
That is `BRepAlgoAPI_Defeaturing` on a copy. The result is refused on errors, warnings, more than
one solid, an invalid solid, or an unconfined change (`confined_change` :195). If it is refused,
`fill_loops` runs (kernel/edit_heal.py:359): it closes every open loop with a plane
(`BRepLib_FindSurface`) or with a `BRepFill_Filling` patch that is G1 along "smooth" loop edges
(:329-356). `confined_change` is applied again (operations.py:419-421). The outcome is "intended":
the change is reported but not held to the tolerance (`_outcome(..., intended=True)`,
operations.py:424).

`remove_small_faces` (:428) runs Defeaturing on all faces at once. Otherwise it goes one face at a
time: Defeaturing, or Merge Faces with the largest smooth neighbour.

##### B1.1 Soft suppression (asiAlgo_SuppressSoft, asiAlgo_CheckInsertion, asiAlgo_SuppressFaces)

**Algorithm.**
- For every feature face, collect its neighbours outside the feature, the "bridge" pairs (SuppressSoft.cpp:85-114).
- For each pair, `CheckInsertion::Check(feature, master)` (features/asiAlgo_CheckInsertion.cpp:51):
  - it collects the common edges;
  - the insertion is *soft* if every common edge lies in an **inner** wire of the master face, and
    that inner wire shares no vertex with the master's outer wire (cpp:102-124);
  - otherwise it is *hard*.
- A hard face pulls its whole connected part of the feature into "unsuppressed" (`collectLocalFeature`).
- The remaining faces are removed by `asiAlgo_SuppressFaces::Perform(faces, false)`
  (SuppressFaces.cpp; `BRepTools_ReShape::Remove` of the faces and of all their wires, edges and
  vertices). Without the inner wire, the master face simply loses the hole.

No geometry is computed: the result is exact and the cost is O(feature size). The common-edge test
is an O(n·m) double loop over edge maps (CheckInsertion.cpp:61-67). That is irrelevant at feature
sizes.

**Limitations (from the code).**
- Only features whose rim is an inner loop of the neighbouring faces qualify: holes, bosses and
  pockets contained in one face.
- A feature touching the outer boundary of a face is "hard".
- No validity check follows the topological removal. The caller (cmd) takes the result as is.
- `SuppressFaces::Perform` notes that `Apply()` may return a null shape (SuppressFaces.cpp:115-117).

**ReShape counterpart:** none. Every removal goes through `BRepAlgoAPI_Defeaturing`. That is a
Boolean-based algorithm: it builds the extended neighbours, intersects and rebuilds. On a copy it
can raise tolerances (comment at feature_geom.py:242-243).

**Comparison (read).**
- For an isolated hole or boss, both give the same topology.
- AS gets there with no new geometry and no tolerance change, in O(feature).
- ReShape pays a Boolean run (seconds on large parts) and may grow edge tolerances. Defeaturing
  then has to rebuild the neighbour faces.
- Which result is "better" geometrically is decided only where Defeaturing changes tolerances or
  the face's surface. That is undecided without a test (see C2).

**Licence and integration.**
- BSD-3: portable with attribution.
- Where: a `soft_remove(handle, faces)` in `kernel/feature_geom.py` (~60 lines). It checks the
  inner-wire condition with `TopTools_IndexedMapOfShape`, removes via `ShapeBuild_ReShape`, and
  returns through `edit_ops.finish` (validity, closure).
- `delete_faces` and `remove_small_faces` would call it first.
- Effort 3-4 h. Risk low: ReShape's `finish` and `_outcome` still validate and measure the result.

##### B1.2 Hard suppression (asiAlgo_SuppressHard)

**Algorithm.**
- `BRepAlgoAPI_Defeaturing` with history; results with warnings are refused (cpp:286-301).
- With a budget, the run happens in a worker thread on a `BRepBuilderAPI_Copy`:
  - a `Message_ProgressIndicator::UserBreak` stops OCCT at the budget (`BudgetIndicator`, cpp:123);
  - a thread still running after budget + 2 s grace (`BUDGET_GRACE_MS`, cpp:69) is abandoned
    (atomic state, cpp:330-345).
- Afterwards `isConfinedChange` (cpp:416): |V_out − V_in| ≤ volume of the bounding box of the
  removed faces, enlarged by 0.1 × its diagonal per side (`CHANGE_BOX_MARGIN`, cpp:75), and V_out > 0.

**ReShape counterpart.**
- `defeature` (feature_geom.py:232) and `confined_change` (:195) port the same check. The docstring
  cites AS and keeps margin 0.1 (`CHANGE_BOX_MARGIN`, :192).
- ReShape adds a validity check (`analyzer_report`, :271) and a one-solid check (:266). AS's hard
  path does neither: it relies on the caller.

**Comparison (read).**
- The check is identical.
- ReShape validates more after Defeaturing.
- AS has a time budget with a fallback inside one operation. ReShape has no internal budget. Its
  front end runs the whole edit in a worker process (edit/facade.py:2), so a Defeaturing that hangs
  kills the operation, and the `fill_loops` fallback never runs.
- A Python equivalent needs a sub-process per Defeaturing call (BRep string in and out), because a
  C++ call cannot be interrupted in a thread from pythonocc. Benefit low, cost medium: not ranked.

##### B1.3 Bridged suppression (asiAlgo_SuppressBridged + NOTES-bridged.md)

This is the most substantial algorithm in the area. It closes the gap left by a feature **on the
original surfaces of the adjacent faces** instead of extending and intersecting them.

**Steps of `perform` (cpp:1179-1880):**

0. Work on a `BRepBuilderAPI_Copy(input, true, false)`.
1. Rim edges = feature edges shared with non-feature ("master") faces. They are kept in an
   *indexed* map so the result is deterministic. Masters are grouped by `IsSameDomain` (cpp:1033):
   - same handle and location;
   - else two `GeomLib_IsPlanarSurface` planes, parallel within `Precision::Angular()` and closer
     than 1e-7;
   - else two elementary surfaces that `IntPatch_ImpImpIntersection` reports as `TangentFaces`;
   - free-form surfaces by handle only.

   F-4 in the notes: this matches the merge step's criterion, so no stray seams are left.
2. Stubs = non-feature, non-degenerate edges at rim vertices whose two faces are masters of
   **different** groups. Stubs are keyed by the group pair, and every pair must have exactly 2 stubs
   (cpp:1385); anything else is refused.
3. One bridge per stub pair (`buildBridge`, cpp:344):
   - **Re-trim fast path** (`retrimBridge`, cpp:709). If both stub curves have the same geometry
     (`isSameCurveGeometry` cpp:455; B-splines compared pole by pole within 1e-7), project the stub
     ends onto the basis curve (distance ≤ max stub tolerance). On a periodic curve exactly one of
     the two arcs must be free of the stub midpoints. Its end tangents must continue the stubs
     (cos ≥ `RETRIM_MIN_COS` = 0.5, cpp:260). At 101 samples it must lie on both surfaces within
     the stub tolerance. Then the edge is the basis curve trimmed to that arc: **exact**.
   - **Solver path.** Hermite guess
     H(t) = h00 P1 + h10 L d1 + h01 P2 − h11 L d2 (L = |P1P2|, d = `ContinuingDirection`, cpp:1102)
     at `BRIDGE_NB_PTS` = 25 stations. Each station is moved by `asiAlgo_SurfaceMeetingPoint`
     (opt/asiAlgo_SurfaceMeetingPoint.cpp:70-98), a Levenberg-Marquardt solve on x = (u, v, s, t):
     - residual F = [S_A(u,v) − S_B(s,t) (3 rows); N·(S_A − O) (station plane through the guess,
       normal to the guess tangent); μ (S_A − H) (3 rows, μ = `BRIDGE_REGULARIZATION` = 1e-2, cpp:246)];
     - analytic Jacobian;
     - parameters clamped to the surface domains (`Project`);
     - Mobius `core_LMSolver`: λ0 = 1e-6, ×10 / ×0.1, diag(JᵀJ) scaling, LDLᵀ, ≤ 100 iterations.

     NOTES Phase 3: for two surfaces at angle θ with an offset δ, the point error is
     δ·sinθ/(sin²θ + μ²) ≤ δ/(2μ), so it stays bounded as θ → 0. Without μ it is δ/sinθ.

     The stations are then interpolated with `GeomAPI_Interpolate` with end tangents d1 and −d2
     (G1 with the stubs). Deviation = max(station residual, surface gaps at
     `BRIDGE_NB_CHECK_PTS` = 101). Edge tolerance = 1.5 × deviation (cpp:265, 445).
   - A bridge deviating more than `BRIDGE_MAX_DEV_RATIO` = 1e-3 × the feature box diagonal is
     refused (cpp:253, 1432). This is fix F-1: previously the deviation also set the *global*
     sewing tolerance (up to 16.5 mm in the corpus).
4. Patches per surface group (cpp:1461-1597):
   - rim edges + bridges of that group, built on **copies** of the edges (ShapeFix modifies edges
     in place);
   - `ConnectEdgesToWires` at 1e-7; every contour must close;
   - one patch per contour (F-4c), hosted by the master face of that contour's own rim edges;
   - `WindsAroundPeriod` (cpp:939) refuses contours that wind round a periodic direction, e.g. a
     cone tip. Step doubling from 16 up to 1024 steps per edge until every step is ≤ ¼ period and
     two samplings agree; otherwise "undecided" and refused (F-5);
   - `buildPatch` (cpp:819): an elementary surface is **copied** (its own handle), the face is made
     with the contour and with the reversed contour, `ShapeFix_Face` is applied without orientation
     fix, valid faces only, the **smaller** area wins, and the host's orientation is copied.
5. Sewing at `SEW_TOLERANCE` = 1e-6 (cpp:271): it joins copies of identical edges. Free edges after
   sewing mean refusal (cpp:1611). Exactly one shell, `MakeSolid`, `ShapeFix_Solid`.
6. Volume checks (cpp:1648-1706):
   - magnitude: box of feature + patches;
   - **sign**, when the caller gives it: removing a depression must add material; noise
     1e-7 × |V| (F-2).
7. Same-domain merge restricted to "affected" faces (masters and patches), with `KeepShapes` = every
   edge with a non-affected face (cpp:1725-1741). It runs in a budgeted worker (5 s,
   `MERGE_BUDGET_MS` cpp:101). If the merge fails or is invalid, the unmerged sewn solid is used.
8. `BRepCheck_Analyzer` on the result, then **face count must drop** (cpp:1786, F-2), then a full
   input→result history through copy, sewing, ShapeFix and merge (cpp:1800-1890).

**Evidence of value (NOTES, 1104 STEP files, 11819 features).**
- 81 % of stub pairs are re-trims.
- 89 % of successful bridged removals need no solver.
- The re-trim cut the median max deviation from 2.5e-9 to 1.0e-14.
- In 1351 of 1371 disagreements, the solver bridge left the surfaces while the re-trim stayed on
  them.
- F-1 and F-2 turned 100 previously accepted wrong results into refusals. 70 of them were caught
  by the face count, including "the whole bore closed".

**Limitations (code and NOTES open items).**
- One connected feature.
- Exactly 2 stubs per surface-group pair: 14 corpus features fail with 4.
- Free-form masters group only by handle.
- The patch takes the smaller region (F-6: wrong if the feature removes more than half of a
  periodic surface).
- Contours winding round a pole are refused.
- A failed merge plus the face-count rule refuses a geometrically right result.
- Masters must *extend over the gap*: a patch on a bounded B-spline whose domain does not cover the
  hole fails in `buildPatch` (inferred from `ShapeFix_Face` on a wire outside the domain).

**ReShape counterpart.** `fill_loops` + `_loop_face` (edit_heal.py:329-405), reached only after
Defeaturing fails.
- A planar loop becomes a plane via `BRepLib_FindSurface` (exact for a planar gap; it uses the loop's
  own edges).
- Otherwise a `BRepFill_Filling(3, 30, 3, False, 1e-5, min(1e-4, 0.01·tol))` patch: a **new**
  free-form surface, G1 along edges whose midpoint is in `smooth_midpoints` (heal.py:185), C0
  elsewhere.
- Everything is sewn at **tol_mm** (`BRepBuilderAPI_Sewing(float(tol_mm))`, edit_heal.py:393).
- `fill` (heal.py:195) afterwards merges a filled face into a neighbour only if USD finds them on
  one surface. A Filling patch never is.

**Comparison (read).** On a gap whose neighbour surfaces continue across it (a hole crossing a
cylinder/plane tangent band, a pocket crossing a fillet), the two differ:

| | Bridged (AS) | `fill_loops` (RS) |
|---|---|---|
| geometry | the neighbours' own surfaces | a new free-form patch |
| edges | exact (re-trims) or bounded deviation | approximate |
| deviation from the neighbours | 1e-14 (re-trim) to 1e-5 (solver, corpus) | within the Filling tolerance (≤ 1e-4) only at the 30 constraint points per edge; between them the plate's own error |
| faces after | patch merged back: face count drops | an extra face and its seam edges remain |
| sewing | 1e-6 | tol_mm = 0.1 mm |

ReShape's sewing at the user tolerance is exactly the pattern AS removed in F-1. Partly mitigated
in ReShape, since only the free loop edges and patch edges are candidates.

Where the gap is not on continuing surfaces (a planar cap over a pocket opening), ReShape's plane
path is exact too.

**Licence and integration.**
- BSD-3: portable with attribution. Do **not** port `asiAlgo_UnifySameDomain` (LGPL); use
  pythonocc's `ShapeUpgrade_UnifySameDomain` with `KeepShapes`, as `edit_ops.unify_same_domain`
  already does (:148-161).
- The LM meeting point maps onto `scipy.optimize.least_squares(method="trf", bounds=domain,
  x_scale="jac")` with the same residual and Jacobian, so no Eigen is needed.
- `IsSameDomain`: pythonocc wraps `GeomLib_IsPlanarSurface`. For quadrics ReShape's own
  `read_primitive` comparison at 1e-7 / `Precision::Angular()` can replace `IntPatch_ImpImpIntersection`.
- New module `kernel/edit_bridge.py` (~450 lines: stubs, re-trim, LM, patches, winding, sewing,
  merge, guards), called in `delete_faces` between `defeature` and `fill_loops`.
- Effort 20-30 h. Risk medium: periodic surfaces, orientation, the smaller-region rule. The
  existing `finish` / `_outcome` measure the result.

##### B1.4 What ReShape already does better here, and what it lacks (read)

**ReShape is stronger in two ways.**
- Every accepted result is one valid closed solid per body (`finish`, edit_ops.py:84-113) with the
  change measured both ways (operations.py:104-124, 200).
- An operation that is *not* intended (`remove_small_faces`) is held to the tolerance, with a
  local exception for ≤ `LOCAL_FRACTION` of the points.

AS's soft path has no validity check. Its hard path relies on Defeaturing's own validity.

**ReShape lacks four of AS's guards.**
- (a) Face count must drop (F-2, SuppressBridged.cpp:1786). ReShape's `delete_faces` and
  `remove_small_faces` never check it.
- (b) Sign of the volume change. ReShape uses `Abs` only (feature_geom.py:226), the half of B5
  that F-2 calls incomplete.
- (c) Sewing tolerance tied to the actual gap (F-1); ReShape's `fill_loops` sews at tol_mm.
- (d) A deviation cap on new edges relative to the feature size.

(b) can be derived without a feature type: `FaceGraph.edge_convex` (kernel/edit_graph.py:50,
`_vexity` :85) exists. If every boundary edge between the selection and the rest is convex, the
selection is a depression and removal must add material. If every one is concave, it is a
protrusion and removal must remove material. Mixed or tangent boundaries give no expectation.
This adaptation is **inferred**: it is not in AS, which passes the sign from the recognised
feature type.

#### B2. Fillet (blend chain) removal

**Analysis Situs (read).** `asiAlgo_SuppressBlendChain::Perform` (blends/…Chain.cpp:315):

1. `initTopoConditions`: an AAG iteration from the seed face builds one topological condition per
   blend face (ordinary edge blend, vertex blend, isolated, shell…). It needs the recognition
   attributes (spring and cross edges).
2. `checkChainSuppressible` (cpp:762):
   - every cross edge must be shared by exactly two chain faces (cpp:823);
   - a cylindrical blend spanning more than π is refused, "not suppressible by face extension"
     (cpp:797).
3. `performTopoOperations` (cpp:579). For the isolated condition
   (asiAlgo_BlendTopoConditionFFIsolated.h:168-215):
   - KEV on both terminating edges (vertex merges);
   - KEF on the blend face, replacing spring edge e_b_s2 by e_b_s1. Topology only, through
     `TopoKill`.

   The affected edges with their frozen vertices go into `Edges2Rebuild` (h:243-250).
4. `performGeomOperations` (cpp:614). Per edge:
   - if its two vertices coincide (`isCollapsed`, cpp:703), KEV;
   - otherwise `asiAlgo_RebuildEdge`:
     - `ModConstructEdge::initSituation` (cpp:422) finds s1, s2, t1 and t2;
     - the two owner **surfaces** are intersected again: `asiAlgo_Utils::IntersectSurfaces` →
       `GeomAPI_IntSS` at 1e-7 on the untrimmed surfaces, **exactly one branch required**
       (Utils.cpp:7621-7650);
     - the curve is oriented by projecting the old start point onto it (`ModBase::correctOriC`,
       ModBase.cpp:100-138);
     - each non-frozen vertex = `IntCurveSurface_HInter` of the new curve with the terminating
       face's surface. Several points: the one nearest the old vertex; under tangency within 0.05°
       (cpp:202), their average. None: the old point is kept (cpp:220-282);
     - p-curves by `ShapeConstruct_ProjectCurveOnSurface`;
     - everything applied through `BRepNormalizer` (LGPL-derived Modifier).
5. Optional face check `IsValidFace` (cpp:61):
   - wires closed within 5 × max tolerance;
   - no edges without vertices;
   - no 2D self-intersection.

`SuppressBlendsInc` repeats recognise → suppress per chain and remembers failed faces by TShape.

**Defects and limitations visible in the code.**
- **Tolerances are not measured.**
  - `NewCurve` returns tol = max(old tol, `icurve->Uncertainty`) (ModConstructEdge.cpp:127).
    `Uncertainty` is the requested precision 1e-7, not a measured value
    (asiAlgo_IntersectionCurveSS.h:64-76).
  - The normalizer copies the old `SameParameter` flag (BRepNormalizer.cpp:304).
  - `IsValidFace` does not check SameParameter.

  A B-spline intersection approximated by `GeomAPI_IntSS` at more than 1e-7 therefore yields an
  edge whose tolerance is understated.
- Only one intersection branch: a plane parallel to a cylinder's axis gives 2 lines, so the
  rebuild fails.
- `TopoKill::chooseOri` (TopoKill.cpp:341-380) compares tangents at the *two curves' own start
  parameters*. For a reversed arc of ≥ 90° that comparison is wrong or tied. `ModBase::correctOriC`
  does it correctly. Only the replacement path with `TopAbs_EXTERNAL` orientation uses
  `chooseOri`.

**ReShape counterpart.** There is no fillet-specific removal: `select_fillets` (edit/facade.py:163,
`kernel/edit_blends.py`, which ports AS's recognition constants) feeds `delete_faces`:
- Defeaturing extends the supports and intersects them, the same principle as KEF plus
  re-intersection, but general;
- if Defeaturing fails, `fill_loops` runs.

**Comparison (read).**
- Defeaturing on OCCT 8.0 covers the AS conditions generally and validates through the Boolean.
  AS's Euler route is cheaper and local, but limited to recognised conditions, one intersection
  branch and unmeasured tolerances.
- When Defeaturing fails (typical: near-tangent or B-spline supports, as in Mode-1 output; NOTES
  B1.4: "OCCT's defeaturing extends the adjacent faces and intersects them, which fails when they
  are tangent"), ReShape falls back to `fill_loops`:
  - every loop edge between a fillet and its supports is tangent, so it is in `smooth_midpoints`
    (heal.py:189-191);
  - the strip is filled with a **G1 patch**, that is, a new rounded blend;
  - the outcome is "intended", so it is accepted and reported as "filled: … patches"
    (operations.py:422-425).

  The user asked for the fillet to be removed and gets a different fillet. That is a geometry-quality
  defect in ReShape, with concrete evidence. Neither AS path would return it: Euler-plus-rebuild
  restores the sharp edge or fails.

**Integration.**
- (i) Cheap guard: refuse the `fill_loops` fallback when every removed face is a blend
  (`edit_blends.blend_faces`), or when every loop edge is smooth. 1-2 h, no risk.
- (ii) Port the isolated ordinary edge-blend case to Python: KEF/KEV as `ShapeBuild_ReShape`
  replacements; spring curve from `GeomAPI_IntSS` (several branches: the one nearest the old spring
  edges); vertices from `GeomAPI_IntCS`; then ReShape's own measured tolerances (`update._set_tolerances`
  pattern). BSD-3, portable. 30-40 h, medium-high risk (C6).

#### B3. Edge rebuilding and tolerance management

| function | AS | RS |
|---|---|---|
| 3D curve of an edge between changed faces | `ModConstructEdge`: exact re-intersection (one branch, unmeasured tolerance; B2) | `update_geometry` (kernel/update.py:146): mean of the traces of the adjacent faces along their fixed p-curves, Q = mean(G) (:263); ends tapered onto the vertices (:271-274); interpolated (`fit_edge_curve`, :102) |
| 3D curve from p-curves | `RebuildBounds` (Utils.cpp:5607): remove 3D curve, `FixAddCurve3d` from the **first** p-curve | none as a command; `pcurves.repair_pcurves` (:289) repairs the opposite direction (re-projects p-curves, kept only if ≥ 20 % closer, `GAIN`=0.8) |
| intersection of kept analytic faces | `SurfaceMeetingPoint` LM with Tikhonov μ = 1e-2 (bridges only) | `snap_to_primitives` (geometry/primitives.py:167): minimum-norm Gauss–Newton on the implicit distances with 1e-10 damping, alternating projection as fallback; the move is accepted only if ≤ `cap` (update.py:250, 266-267) |
| tolerances | `set-tolerance` / `set-face-tolerance`: `ShapeFix_ShapeTolerance::SetTolerance(shape, toler)` (cmd:1655), forced; bridges: 1.5 × sampled deviation | measured: `CheckSameParameter` at 23/47/101/257 points × 1.02 (update.py:357-395), vertices from all curve and p-curve ends; `recompute_edge_tolerances` (edit_heal.py:249): reset, `SameParameter`, old kept if higher; the gap between faces is reported (`edge_gap`, :232) |

**Comparison (read).**
- For an edge whose two face traces are a distance d apart, `RebuildBounds` puts the curve on one
  face, so the edge needs tolerance ≈ d. ReShape's mean of the two traces needs ≈ d/2 (× 1.02).
- ReShape never forces a tolerance and never copies a SameParameter flag. AS does both
  (cmd:1655; BRepNormalizer.cpp:304).

ReShape's tolerance handling is therefore stricter, with evidence.

The exact re-intersection of AS is geometrically better when both faces are *unchanged analytic
surfaces*. ReShape covers that case by snapping. Bounded versus accept/reject behaviour at shallow
angles: **undecided**. Targeted test: two kept analytic faces meeting at θ = 0.1°, 1° and 10°,
with the material points offset by δ = 1e-4 mm. Compare the snapped point error and how often
`cap` rejects the snap, against a μ = 1e-2 regularised solve (~10 lines with scipy).

#### B4. Joining edges and short edges

**Analysis Situs.**
- `asiAlgo_JoinEdges` (cpp:286):
  - pairs only;
  - concatenates the p-curves on one face exactly (`GeomConvert_CompCurveToBSplineCurve` through
    the XY plane, with the joint pole averaged; gap ≤ 1e-4, cpp:68);
  - rebuilds the 3D curve by approximation (`FixAddCurve3d`, cpp:507);
  - replaces only **that face**. On a solid, the other face still holds the old edges, so the shell
    opens. The result is only usable for free or sheet edges.
- `asiAlgo_Join3dEdges` (cpp:209) concatenates exactly in 3D and replaces E1 and removes E2
  (cpp:251), with no p-curves: for wireframes.
- Both use helper code that carries OCCT developer comments: LGPL-derived, do not copy.
- `asiAlgo_SmallEdges`: `ShapeFix_Wireframe` with a limit angle passed in degrees (cpp:61).
- `ConvertToBezier::Simplify` (cpp:551-620) removes knots one at a time within a per-step `tol`.
  Errors add up across removals, so the total deviation is measured afterwards.

**ReShape.** `remove_extra_edges` (operations.py:360):
1. exact USD restricted to the candidate edges (`unify_same_domain`, edit_ops.py:129-164,
   constructed with `ConcatBSplines=False`, :144);
2. `edge_chains` (select.py:139): runs between the same two faces with turns ≤ 30°;
3. `merge_edge_chains` (edit_ops.py:280):
   - one `GeomAPI_PointsToBSpline(deg 3-8, C2, tol/2)` through 24 samples per edge (:257-277),
     end poles set onto the vertices;
   - deviation measured at the samples;
   - all runs replaced in one `ShapeBuild_ReShape` (the shared edge changes in **both** faces);
   - `ShapeFix_Shape` adds the p-curves;
   - one-by-one fallback with closed runs split into halves (operations.py:131-173).

`drop_short_edges` (edit_heal.py:298) is the same OCC tool as AS's SmallEdges, without a limit angle.

**Comparison (read).**
- ReShape handles whole chains, keeps solids closed and validates.
- AS's joins break solids (JoinEdges) or lack p-curves (Join3dEdges).
- AS's one advantage is the idea: **exact concatenation** leaves the geometry unchanged. ReShape
  always re-approximates, even when the chain is G1 (e.g. one B-spline split at a vertex by
  conversion). Its deviation is up to tol/2 and is checked only at the 24 samples per edge.

OCCT offers the exact route without porting anything:
- USD with `ConcatBSplines=True` (concatenates tangent B-spline edges within its angular
  tolerance); or
- `GeomConvert_CompCurveToBSplineCurve` followed by `Geom_BSplineCurve.RemoveKnot(i, target_mult,
  tol)` at the joints (ConvertToBezier.cpp:580 pattern), deviation measured after.

Integration: in `remove_extra_edges` between steps 1 and 3; faceted polyline loops still go to the
fit. Effort 2-4 h, risk low (C3).

On the limit angle (inferred, OCCT source not available locally): OCCT compares
`gp_Vec::Angle` (radians), so AS's degrees make SmallEdges permissive. ReShape leaves the default,
so short edges merge at any corner angle. That is harmless, since the result is measured, but
setting `SetLimitAngle(radians(SHARP_DEG))` would avoid moving sharp corners at all.

#### B5. Repatching, rehosting and face maximisation

**B5.1 `asiAlgo_RepatchFaces` (read).**
- Rejects faces with inner wires (cpp:136-152).
- Groups the selected faces into adjacency groups.
- For each group (`repatchGroup` cpp:337):
  - interior points from **planar** faces only: 10 × 10 samples, thinned (cpp:360-386);
  - boundary = free edges of the group, `ConnectEdgesToWires` at 1e-3;
  - `asiAlgo_PlateOnEdges::BuildSurf` (re/asiAlgo_PlateOnEdges.cpp:193-280): `GeomPlate` point
    constraints from the discretised edges (**all** edges of the group, including interior ones)
    plus the extra points, G0; `GeomPlate_MakeApprox(1e-7, 16 segments, degree 7)`; optional
    Mobius `geom_FairBSurf` with the boundary poles pinned;
  - face = `MakeFace(surf, wire)`, p-curves by `GeomProjLib::Curve2d` (cpp:495), `ShapeFix_Face`,
    orientation by classifying the infinite point.
- Guard: total area may not grow more than 5× (`invalidityCoeff`, cpp:121/233).
- Old faces killed by `TopoKill`.
- Everything sewn at `MaxTolerance(shape)` (cpp:305).

**ReShape `merge_faces` (operations.py:247).** It tries, in order:
1. exact USD;
2. `_absorb`: every face lies on the largest face's surface within tol at sampling 0.1·tol (:237-244);
3. `refit` (edit/refit.py: Mode-1 analytic or B-spline fit of the **whole** tessellation of the
   selection, with a subdivided "dense" retry);
4. two-sided parts (edit/parts.py).

Selections that sharp edges divide into several regions are refused (`_sharp_sides`, :319).
`rebuild_faces` (edit_ops.py:194) keeps the region's outer edges **shared** with the neighbours:
- it rebuilds on a copy;
- `ShapeFix_Face` adds the p-curves and the seam;
- `ShapeBuild_ReShape` carries split edges to the neighbours;
- it tries both normals and periodic/clamped forms (:216-232).

No sewing is involved. The change is measured both ways, and tolerances are bounded
(`_outcome`, :180-226).

**Comparison (read).**
- (a) Data. AS fits the interior of curved faces from boundary points only, so a curved selection
  is flattened to a plate between its edges. ReShape fits the full tessellation.
- (b) Topology. AS kills the faces and sews at the part's max tolerance. ReShape replaces in place
  with shared edges.
- (c) Acceptance. AS's only test is "area < 5×". ReShape holds the change to 0.10 mm, the
  tolerances to the limit, and validity.
- (d) AS offers optional fairing. ReShape's refit has none in this path (fairing is a different
  area).

On (a)-(c) ReShape is more thorough, with evidence. Nothing to port, except possibly fairing (not
this area).

**B5.2 `RehostFaces`, `FindSameHosts` (read).**
- `RehostFaces` moves wires onto the seed face's surface without recomputing p-curves (moveWires,
  RehostFaces.cpp:95-122, ShapeFix block commented out). It is valid only if the surfaces are
  literally the same handle.
- ReShape's `_absorb` → `rebuild_faces` recomputes p-curves and validates.
- `FindSameHosts::IsSameSurface` (cpp:150-220) gives closed-form same-surface tests for
  quadrics. ReShape samples distances to the surface instead (`_absorb`), which also covers
  B-splines.

Nothing to port.

**B5.3 Face maximisation and the `asiAlgo_UnifySameDomain` fork (partly read).** The file is an
OCCT LGPL copy ("Created by jgv@ROLEX", OCC SAS 2012-2014). The additions that can be identified
in the code:
- `Build()` returns bool and requires `CheckClosedContours`: every wire of every face closed within
  5 × the face tolerance (cpp:1984-2005, 3141).
- **Protection mode** (`SetProtectionMode`, off by default): skips a cylindrical merge whose result
  V span shrinks below 0.9 × the largest input span (`refVspanMagic`, cpp:2880-2960).
- Same-domain test for `Geom_SurfaceOfRevolution` with equal axis and identical B-spline basis
  curves, compared pole, weight, knot and multiplicity within linTol (cpp:1055-1110).
- A null p-curve guard in `RelocatePCurvesToNewUorigin` (cpp:360). The SuppressBridged comment
  says AS's copy "carries fixes missing in OCCT 7.6, e.g. the endless loop in
  RelocatePCurvesToNewUorigin" (SuppressBridged.cpp:103-105).
- ActAPI logging.

Whether OCCT 8.0's own `ShapeUpgrade_UnifySameDomain` (ReShape's) already contains these fixes is
**undecided**: the upstream source is not local. They are LGPL, so they could only be
reimplemented as outside checks:
- ReShape's `finish` (BRepCheck plus closure) covers `CheckClosedContours`;
- `_outcome`'s two-way change measurement would catch a shrunken cylinder merge, because the faces
  move.

The AS drivers use **loose** tolerances: `maximize-faces` uses angTol 0.1 rad (cmd:3789), and
`SewMaximize` sews at ≥ 0.01 and merges at 1° (Utils.cpp:3797, 3925). ReShape's `unify_same_domain`
is exact (1e-6 / 1e-6, edit_ops.py:129-146) and hands everything inexact to the measured refits.
That is the safer split, with evidence.

Residual risk: OCCT 8.0's USD might loop forever on some input, as AS observed on 7.6; ReShape
would then lose the whole edit. Test: run `unify_same_domain` on the AS gate-recess part and on 3
Mode-1 outputs with closed B-spline faces, under a wall-time limit.

`asiAlgo_ModelRefine` is FreeCAD LGPL and unused in AS. Ignore it.

#### B6. Topology checks, history and naming

**Euler-Poincaré** (`asiAlgo_EulerPoincare::Check`, cpp:44-69) evaluates
V − E_nondeg + F − R − 2(S − H) with the genus H given by the user. ReShape computes nothing like
it (grep: no "euler" or "genus" check in kernel/edit).

Rearranged, H = S − (V − E + F − R)/2 can be **computed** before and after an edit:
- R = inner wires, from `TopologySignature.face_wires` (checks.py:189-200, 202);
- V, E, F, S from `TopologyIndex`.

For Merge Faces, Remove Extra Edges, Simplify, Split and Remove Small Faces, the genus of each
solid must not change. A thin ring face whose removal closes a bore (AS's chamfers_19 case, NOTES
F-2) changes it by 1. This is a cheap, exact guard (C1). Its use as a guard is **inferred**: AS
only uses it as a diagnostic.

**Free / non-manifold edges.** `FindFree` and `FindNonmanifold` match ReShape's `closure_report`
(checks.py:131). ReShape counts a seam twice explicitly and also cross-checks with
`ShapeAnalysis_FreeBounds`.

**History and naming.**
- `asiAlgo_History` / `asiAlgo_Naming` follow sub-shapes through `Modified`, `Generated` and
  `Deleted` records across operations.
- `SuppressBridged` builds a complete history through copy, sewing, ShapeFix and merge
  (cpp:1800-1890).
- ReShape matches geometrically: faces by type + area + centre within 1e-6 relative (`same_faces`,
  operations.py:80), edges by midpoint (`carry_edges`, :93), with the version tag in `TopologyIndex`
  ids (topology.py:85).

ReShape's matching is conservative: a slightly modified face is "new" and gets measured. It can
lose a selection whose edge was rebuilt (documented at :94-95). History-based carrying, from the
OCC `History()` of USD, Defeaturing and `ShapeBuild_ReShape`, would be more precise. The benefit is
small for a validated, measured workflow: not ranked.

#### B7. What is validated after each operation, and at what cost

| operation (AS) | checks in AS | ReShape counterpart and checks |
|---|---|---|
| RepatchFaces | area < 5× | merge_faces: BRepCheck, closure, one solid per body, change both ways ≤ tol (local exception), tolerance ≤ tol |
| SuppressSoft | none | (none: candidate C2 would add finish + `_outcome`) |
| SuppressHard | warnings, volume box | defeature: errors, warnings, one solid, BRepCheck, volume box; then `_outcome` |
| SuppressBridged | deviation cap, 2-stub rule, closure after sewing, volume magnitude and sign, BRepCheck, face count | fill_loops: closure via sewing, finish, volume box (operations.py:419-421) |
| SuppressBlendChain | closed wires (5× tol), 2D self-intersection | (Defeaturing path as above) |
| JoinEdges | `CheckBasic` on wire and face | merge_edge_chains: finish + `_outcome` |
| set-tolerance, merge-*, kill-* | none | not offered (every ReShape edit is validated) |

ReShape validates strictly more on every overlapping operation (read). The cost is duplicated
work, with evidence:
- `finish` runs `BRepCheck_Analyzer` in `_sound` (edit_ops.py:79) and again in
  `analyzer_report(handle)` (:111).
- `_outcome` runs it a third time (operations.py:222).
- `closure_report` and a `TopologyIndex` are built twice (`_sound` :81, `finish` :104, `_outcome` :222).
- `tolerance_report(before)` is recomputed for every attempt (:207).
- Merge Faces' cascade (exact → absorb → refit → dense → parts) multiplies this per attempt.

BRepCheck dominates on large solids (O(faces·edges) checks). Caching the verdicts on the immutable
`ShapeHandle` cuts two of three runs without weakening any check (C5).

Also in scope: `pcurves._vertex_need` (pcurves.py:353-377) loops over **all** edges for each touched
vertex, so `repair_pcurves` costs O(V_touched · E) pythonocc calls. AS builds ancestor maps once
(`MapTShapesAndAncestors`, ModConstructEdge.cpp:432-433). A vertex→edge map from
`TopExp.MapShapesAndAncestors` makes it O(V_touched · deg).

---------------------------------------------------------------------------------------------------

### C. Ranked improvement candidates

#### C1. Guard pack for removals and merges (robustness)

**What.** In `edit/operations.py`, `kernel/feature_geom.py` and `kernel/edit_heal.py`:
- (a) Refuse a removal (`delete_faces`, `remove_small_faces`, `fill`) whose result has at least as
  many faces as the input (AS SuppressBridged.cpp:1786).
- (b) Refuse a volume change with the wrong sign. The expected sign comes from `edge_convex` of the
  boundary edges: all convex → depression → ΔV > 0; all concave → protrusion → ΔV < 0. Noise is
  1e-7·|V| (AS F-2; the sign source is ReShape's own, inferred).
- (c) Refuse an unintended genus change, computed from V − E + F − R per solid, for Merge Faces,
  Remove Extra Edges, Remove Small Faces, Simplify and Split (AS `EulerPoincare` formula).
- (d) Refuse the `fill_loops` fallback when every removed face is a blend, or every loop edge is
  smooth, instead of returning a G1 re-blend (B2).
- (e) Sew `fill_loops` at a tolerance derived from the measured patch-boundary gap (≥ 1e-6), not
  `tol_mm` (AS F-1).

**Benefit.** Robustness: wrong but valid results become refusals. AS's corpus: F-1 and F-2 turned
100 accepted wrong results into refusals.

**Evidence.** B1.3, B1.4, B2, B6 (read). The sign derivation and the genus guard are inferred
adaptations.

**Effort and risk.** 4-6 h, risk low. Each item is an extra refusal. (a) might refuse a valid
removal whose neighbours were split, which AS accepts as a trade-off.

**Test (minutes).**
- Remove a thin chamfer ring around a bore: expect a refusal by (a) or (c).
- Delete a pocket and then a boss on a Mode-1 output: expect the sign to pass for both.
- Delete a fillet chain that Defeaturing cannot remove: expect a refusal (d) instead of
  "filled: n patches".
- Run 3 existing `fill` cases: expect the same results under (e).

#### C2. Soft suppression fast path (speed, exactness)

**What.** In `kernel/feature_geom.py` (`soft_remove`), the inner-wire test of `CheckInsertion`
followed by topological deletion with `ShapeBuild_ReShape`, then `finish`. It is tried first in
`delete_faces` and in `remove_small_faces` (for a face inside one neighbour face).

**Benefit.** Speed (no Boolean run). Exactness: no tolerance growth and no rebuilt neighbours.

**Evidence.** B1.1 (read). Defeaturing's cost and tolerance effect on these cases is undecided.

**Effort and risk.** 3-4 h, risk low (validated by `finish` / `_outcome`).

**Test.** On 3 parts with through holes, blind holes and a boss on planar or cylindrical faces,
compare against Defeaturing: wall time, face sets, max edge tolerance and `change_mm`. Expect equal
topology, lower or equal tolerance, and ≥ 10× faster on parts with more than 500 faces.

#### C3. Exact edge-chain concatenation before the least-squares refit (geometry quality)

**What.** In `remove_extra_edges` (operations.py:360) / `merge_edge_chains` (edit_ops.py:280), for
runs whose joints are tangent within a small angle (e.g. ≤ 0.5°), concatenate exactly. Two ways:
- USD edge pass with `ConcatBSplines=True` and that angular tolerance;
- `GeomConvert_CompCurveToBSplineCurve` plus `RemoveKnot` at the joints within 0.1·tol, deviation
  measured over the whole curve (AS ConvertToBezier.cpp:551-620 pattern; BSD idea).

Other runs keep `GeomAPI_PointsToBSpline`.

**Benefit.** Geometry quality: zero change instead of up to tol/2 for G1 chains, and fewer
re-fitted p-curves.

**Evidence.** B4 (read).

**Effort and risk.** 2-4 h, risk low.

**Test.** 3 models:
- a converted solid whose B-spline edges are split at vertices;
- a Mode-1 faceted solid;
- the airfoil seam case of `merge_in_parts`.

Compare `info["deviation_mm"]` and `change_mm`. Expect 0 or ≤ 0.1·tol on G1 chains and unchanged
behaviour on faceted loops.

#### C4. Bridged suppression as the fallback between Defeaturing and `fill_loops` (geometry quality, robustness)

**What.** A Python port of `asiAlgo_SuppressBridged` (BSD-3) into `kernel/edit_bridge.py`:
- stubs;
- re-trim fast path first;
- LM meeting point with μ = 1e-2 via `scipy.optimize.least_squares`;
- patches on copied neighbour surfaces with the winding check;
- sewing at 1e-6;
- USD restricted by `KeepShapes`;
- the F-1 and F-2 guards.

It is called in `delete_faces` after `defeature` fails.

**Benefit.**
- Where Defeaturing fails on tangent or same-surface neighbours, the gap is closed on the original
  surfaces: re-trim error about 1e-14 versus a new Filling surface.
- The patch merges back, so there is no extra face.

**Evidence.** B1.3 (read; AS corpus numbers from NOTES).

**Effort and risk.** 20-30 h, risk medium (periodic surfaces, smaller-region rule, B-spline
neighbours whose domain may not cover the gap).

**Test.** 4-5 features where Defeaturing fails: a hole through a fillet band, a slot across a
cylinder/plane tangent edge, one on a Mode-1 B-spline model. Compare with `fill_loops`: success,
face count, max distance of the new faces to the neighbours' surfaces, `change_mm`.

#### C5. Validation de-duplication and `_vertex_need` map (speed)

**What.**
- Cache `BRepCheck_Analyzer` validity, `closure_report` and `TopologyIndex` per `ShapeHandle`, so
  `finish` → `_outcome` reuse them and `tolerance_report(before)` is computed once per operation.
- Build the vertex→edge ancestor map once in `pcurves.repair_pcurves`.

No check is removed.

**Benefit.** Speed. Analyzer runs per accepted edit go from 3 to 1. `repair_pcurves` goes from
O(V·E) to O(V·deg).

**Evidence.** B7 (read).

**Effort and risk.** 2-3 h, risk low (shapes are immutable once wrapped; the copy semantics in
`rebuild_faces` / `defeature` already create new handles).

**Test.** Time `merge_faces` and `remove_small_faces` on one 2000-face Mode-1 solid and Mode 2's
`repair_pcurves` on SimJEB 9, before and after. Expect identical `EditOutcome` / repair dicts and
lower wall time.

#### C6. Sharp-edge restoration for isolated edge blends (capability, geometry quality)

**What.** When Defeaturing fails on a recognised fillet (`edit_blends`): KEF/KEV as `ShapeBuild_ReShape`
replacements; then spring curve = `GeomAPI_IntSS` of the supports (choosing the branch nearest the
old spring edges, which removes AS's one-branch limit); vertices by `GeomAPI_IntCS` with the
terminating faces; p-curves by ShapeFix; tolerances **measured** as in `update._set_tolerances`
(removing AS's unmeasured-tolerance defect). It follows AS `SuppressBlendChain` / `RebuildEdge`
(BSD-3).

**Benefit.** Capability: fillets removed to a sharp edge where today the result is refused (after
C1d) or re-blended (before).

**Evidence.** B2 (read).

**Effort and risk.** 30-40 h, risk medium-high (vertex blends and chains: start with the isolated
condition only).

**Test.** 3 parts with fillets between a plane and a cylinder, or between two B-spline supports,
where Defeaturing fails. Expect a valid solid, the restored edge within 1e-6 of the exact support
intersection, `change_mm` confined to the fillet region.

**Not ranked:**
- a time budget around Defeaturing and USD (needs a sub-process per call in pythonocc);
- history-based selection carrying (B6);
- porting `RepatchFaces`, `RehostFaces`, `JoinEdges`, `Join3dEdges`, the Euler manual tools, or
  `asiAlgo_UnifySameDomain` / `ModelRefine`. ReShape is equal or stronger on evidence, or the code
  is LGPL.

## 8. Area 5: AAG, feature recognition, blend recognition, isomorphism, design intent

Scope read: `src/asiAlgo/features` (all 48 module stems, 75 files), `src/asiAlgo/blends` (all 24 stems,
recognition side in depth, suppression side only for the recognition prerequisites it imposes),
`src/asiEngine/asiEngine_Features.*`, `asiEngine_Isomorphism.*`, the `cmdEngine_Inspection.cpp`
commands listed in the brief, plus the `asiAlgo_Utils` helpers those algorithms call
(`EvaluateAlongCurvature`, `IsInternal`, `GetVerticalEdges`, `IsPlanar`, `IsolateRealParts`).
ReShape side read in full: `kernel/edit_graph.py`, `kernel/edit_blends.py`, `edit/select.py`,
`recon/parametric.py`, `recon/parametric_features.py`, `recon/parametric_profile.py` (extrusion,
revolution), `kernel/feature_geom.py`, `kernel/history_build.py` (hole, fillet replay),
`ir/history.py` (IR), `recon/intent.py` (`_features`, patterns), `kernel/arrangement_blends.py`
(`find_blends`), `kernel/topology.py` (`TopologyIndex`), `edit/check.py`, consumers in `edit/facade.py`.

Paths below: AS files are relative to `references/AnalysisSitus/src/asiAlgo/` unless prefixed;
ReShape files relative to `src/reshape/`. Nothing was built or executed (read-only audit).

Licence summary for this area: every file in scope carries the BSD-3 text (copyright S. Slyadnev,
J. Slyadneva or Quaoar Studio LLC; the Quaoar files `RecognizeShafts`, `RecognitionRuleShaft`,
`Shaft`, `FeatureAttrArea/OuterWire/UVBounds` are BSD-3 too). No LGPL/GPL or commercial file in
this area. Third-party dependencies: Eigen (MPL-2) only in `AdjacencyMxEigen.h` and `Isomorphism`;
Mobius `poly_Jacobian` (BSD-3 header) in `ConvexHull.h`; `auxiliary/asiAlgo_QuickHull.h` (used by the
hull builder) has **no licence header and no stated origin**, so it must not be copied (not needed:
`scipy.spatial.ConvexHull`). Porting the algorithms in this area as Python reimplementations with
attribution is licence-compatible.

---

### A. Inventory

Deps column: OCC = OpenCascade, ActAPI = AS's own progress/plotter framework (no porting impact).

#### A.1 `asiAlgo/features`

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo_AAG.h/.cpp | `asiAlgo_AAG` (init, addMates, Get/ThruNeighbors, Push/PopSubgraph, Collapse, Remove, GetConnectedComponents, FindConvexOnly/ConcaveOnly/BaseOnly, AddVertexAdjacencyArcs, HasIncidentEdgeOfVexity, Serialize/Deserialize, DumpJSON) | face-adjacency graph; one arc per face pair with dihedral-angle attribute and common-edge set; subgraph stack | BSD-3 | OCC | high (graph) |
| asiAlgo_AAGIterator.h/.cpp | `asiAlgo_AAGIterator`, `AAGRandomIterator`, `AAGSetIterator`, template `AAGNeighborsIterator<rule>`, `AllowAny` | graph traversal; DFS with pluggable blocking rule | BSD-3 | OCC | medium (traversal) |
| asiAlgo_AdjacencyMx.h/.cpp | `asiAlgo_AdjacencyMx` (`mx` map face→neighbour set, `AsStandard`, `Dump`), `asiAlgo_AdjMxToEigen` | adjacency storage, conversion to std / dense Eigen | BSD-3 | OCC, Eigen | low (infrastructure) |
| asiAlgo_AdjacencyMxEigen.h | `asiAlgo_AdjMxToEigen` decl | dense 0/1 Eigen matrix | BSD-3 | Eigen | none (dependency) |
| asiAlgo_BorderTrihedron.h | `asiAlgo_BorderTrihedron` | local frame at a face border | BSD-3 | OCC | low (helper) |
| asiAlgo_CheckDihedralAngle.h/.cpp | `AngleBetweenFaces` (5 overloads), `checkSeamVexity` | signed dihedral angle and vexity class of a face pair; seam self-vexity | BSD-3 | OCC | high (vexity) |
| asiAlgo_CheckInsertion.h/.cpp | `Check(feature, master)` | soft/hard insertion: feature edges only on master's inner wires not touching the outer wire | BSD-3 | OCC | low (classification) |
| asiAlgo_CheckMinWidth.h/.cpp | `operator()(fid)`, `raycast`, `runRaycastingPass`, `isSolutionValid` | neck width of a face by UV ray casting from concave-edge probes | BSD-3 | OCC, AS discr | medium (slivers) |
| asiAlgo_CheckVertexVexity.h/.cpp | `CollectEdges`, `CheckConvexity`, `classifySmooth`, `CheckContours` | convex/concave corners of a planar face (PMC probe) | BSD-3 | OCC | low (planar-only) |
| asiAlgo_ConvexHull.h | `asiAlgo_ConvexHull` (`ComputeHullPlanes`) | hull mesh to half-spaces, skips skewed triangles (Jacobian < 0.1) | BSD-3 | OCC, Mobius | low (scipy) |
| asiAlgo_ExtractFeatures.h/.cpp | `asiAlgo_ExtractFeatures` (`RegisterFeatureType`, `Perform`, `PerformForType`), `ExtractFeaturesFilter` | groups faces by attribute GUID and feature id | BSD-3 | OCC | low (bookkeeping) |
| asiAlgo_ExtractFeaturesResult.h/.cpp | `asiAlgo_ExtractFeaturesResult` | result container by type/feature id | BSD-3 | OCC | none |
| asiAlgo_FeatureAngleType.h | enum `asiAlgo_FeatureAngleType`, `IsConvex/IsConcave/IsSmooth/IsDefinite` | Joshi angle taxonomy + smooth-convex/concave, non-manifold | BSD-3 | - | medium (taxonomy) |
| asiAlgo_FeatureAttr.h | `asiAlgo_FeatureAttr` | attribute base (GUID, JSON dump) | BSD-3 | OCC | none |
| asiAlgo_FeatureAttrAdjacency.h | `asiAlgo_FeatureAttrAdjacency` | common-edge set of an arc | BSD-3 | OCC | low |
| asiAlgo_FeatureAttrAngle.h | `asiAlgo_FeatureAttrAngle` | angle type + radians on an arc | BSD-3 | OCC | medium (part of AAG) |
| asiAlgo_FeatureAttrArea.h | `asiAlgo_FeatureAttrArea` | cached area | BSD-3 (Quaoar) | OCC | low |
| asiAlgo_FeatureAttrAxialRange.h | `asiAlgo_FeatureAttrAxialRange` | cached axial projection range | BSD-3 | OCC | low |
| asiAlgo_FeatureAttrBaseFace.h | `asiAlgo_FeatureAttrBaseFace` | marks base face | BSD-3 | OCC | low |
| asiAlgo_FeatureAttrConvexHull.h | `asiAlgo_FeatureAttrConvexHull` | marks hull face | BSD-3 | OCC | low |
| asiAlgo_FeatureAttrFace.h | `asiAlgo_FeatureAttrFace` | face attribute with feature id | BSD-3 | OCC | none |
| asiAlgo_FeatureAttrOuterWire.h | `asiAlgo_FeatureAttrOuterWire` | cached outer wire | BSD-3 (Quaoar) | OCC | low |
| asiAlgo_FeatureAttrUVBounds.h | `asiAlgo_FeatureAttrUVBounds` | cached UV bounds | BSD-3 (Quaoar) | OCC | low |
| asiAlgo_FeatureFaces.h/.cpp | typedefs `asiAlgo_Feature`, `asiAlgo_Features`, `asiAlgo::Dump` | face-id sets | BSD-3 | OCC | none |
| asiAlgo_FeatureType.h | enum `asiAlgo_FeatureType` | hole / isolated / ordinary blend | BSD-3 | - | none |
| asiAlgo_FindFeatureHints.h/.cpp | `IsPuzzled`, `edgeAsLine` | "imprint" test: single wire, rectangular UV domain | BSD-3 | OCC | low (rect-only) |
| asiAlgo_InsertionType.h | enum soft/hard | - | BSD-3 | - | none |
| asiAlgo_Isomorphism.h/.cpp | `asiAlgo_Isomorphism` (`InitGraph`, `Perform`, `areMatching`, `collectFeatures`), `EigenData` (`init_M0`, `prune`, `recurse`, `isIsomorphism`) | Ullmann subgraph isomorphism of a pattern AAG in the part AAG | BSD-3 | OCC, Eigen | medium (similar features) |
| asiAlgo_PartBodyType.h | enum `asiAlgo_PartBodyType`, `asiAlgo_PartBodyTypeUtils` | body-type labels (sheet metal, tube, CNC); **no classifier in the open tree** | BSD-3 | - | none (enum only) |
| asiAlgo_RecognitionRule.h | `asiAlgo_RecognitionRule` | rule base with traversed set | BSD-3 | OCC | low |
| asiAlgo_RecognitionRuleShaft.h/.cpp | `recognize`, `isCylindrical`, `visitNeighborCylinders` | convex full cylinder rule | BSD-3 (Quaoar) | OCC | low (bosses) |
| asiAlgo_RecognizeCavities.h/.cpp | `Perform`, `findSeeds`, `collectCavities` | depressions entered through convex inner loops | BSD-3 | OCC | medium (defeaturing) |
| asiAlgo_RecognizeCavitiesRule.h/.cpp | `recognize`, `propagate`, `isConvex`, `isNotEntireShape`, `isSizeOk` | propagation rule with outer/inner-wire logic, size/OBB volume limits | BSD-3 | OCC | medium (defeaturing) |
| asiAlgo_RecognizeConvexHull.h/.cpp | `Perform`, `addFeaturePts` | faces lying on the convex hull (stock faces) | BSD-3 | OCC | low (stock) |
| asiAlgo_RecognizeDrillHoles.h/.cpp | `performInternal`, floating-isolation completion | drilled-hole driver | BSD-3 | OCC | high (holes) |
| asiAlgo_RecognizeDrillHolesRule.h/.cpp | `recognize`, `isCylindrical`, `isConical`, `visitNeighborCylinders/Toruses`, `isInternal`, anon `IsConcaveConcentric`, `HasConcaveInnerWire` | hole rule: patches, completeness, endings, bottom validation | BSD-3 | OCC | high (holes) |
| asiAlgo_RecognizeIsolated.h/.cpp | `Perform(seeds)`, `getFaceEdges`, `checkInnerBoundaryInclusion`, `extractContours` | features (pockets or bosses) inside the inner contours of base face(s) | BSD-3 | OCC | high (defeaturing) |
| asiAlgo_RecognizeProbes.h/.cpp | `Perform` | one random sample point per face | BSD-3 | OCC | none (sampling) |
| asiAlgo_RecognizeShafts.h/.cpp | `performInternal`, `populateShaft` | shaft driver + descriptor (axis, diameter, length) | BSD-3 (Quaoar) | OCC | low (bosses) |
| asiAlgo_Recognizer.h/.cpp | `asiAlgo_Recognizer` | recognizer base | BSD-3 | OCC | low |
| asiAlgo_Shaft.h/.cpp | `asiAlgo_Shaft` (`IsEqual`, JSON) | shaft descriptor | BSD-3 (Quaoar) | OCC | low |
| asiAlgo_ShapePartnerHasher.h | `asiAlgo_ShapePartnerHasher` | hash ignoring location/orientation | BSD-3 | OCC | none |
| asiAlgo_TopoAttr.h, TopoAttrLocation.h, TopoAttrName.h, TopoAttrOrientation.h | attribute classes | attributes of the topology graph | BSD-3 | OCC | none |
| asiAlgo_TopoGraph.h/.cpp | `asiAlgo_TopoGraph` | formal graph of all sub-shapes (visualisation, summary) | BSD-3 | OCC | none |

#### A.2 `asiAlgo/blends`

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo_AttrBlendCandidate.h/.cpp | `asiAlgo_AttrBlendCandidate` (Kind, Vexities, Radii, Length, CrossLength, Confirmed, Smooth/Spring/Cross/TerminatingEdgeIndices) | per-face blend record | BSD-3 | OCC | high (blend data) |
| asiAlgo_AttrBlendSupport.h | `asiAlgo_AttrBlendSupport` | marks support faces | BSD-3 | OCC | high (VBF rule) |
| asiAlgo_BlendChain.h, BlendChainProps.h | `asiAlgo_BlendChain` (pair face set + props), `asiAlgo_BlendChainProps` | chain length, radius, cross length | BSD-3 | OCC | medium (chains) |
| asiAlgo_BlendType.h | enum Uncertain/Ordinary/Vertex/Cliff | - | BSD-3 | - | medium (cliff) |
| asiAlgo_BlendVexity.h | enum Uncertain/Concave/Convex | - | BSD-3 | - | low |
| asiAlgo_FindSmoothEdges.h/.cpp | `Perform`, `PerformForFace`, `detect` | smooth edges from AAG arc types | BSD-3 | OCC | medium |
| asiAlgo_FindSpringEdges.h/.cpp | `PerformForFace` | curvature-dominance (spring edge) test | BSD-3 | OCC | high (blend test) |
| asiAlgo_FindCrossEdges.h/.cpp | `PerformForFace` | smooth non-spring edges with along-curvature radius = blend radius | BSD-3 | OCC | medium (chains) |
| asiAlgo_FindTermEdges.h/.cpp | `PerformForFace` | all non-smooth edges of a blend | BSD-3 | OCC | medium (chains) |
| asiAlgo_RecognizeEBF.h/.cpp | `Perform`, `testVexity`, `testLength`, `computeBlendLength(Fallback)`, `computeCrossLength` | edge-blend-face recognition | BSD-3 | OCC | high |
| asiAlgo_RecognizeVBF.h/.cpp | `Perform`, `treatSpecialCases`, `treatToroidalCase` | vertex-blend-face recognition | BSD-3 | OCC | high |
| asiAlgo_RecognizeBlends.h/.cpp | rules `RecognizeEdgeBlends`, `RecognizeVertexBlends`, `TerminatingEdges2CrossEdges`; `Perform`, `PerformSingleFace`, `GetChains`; filter `asiAlgo_ExtractBlendsFilter` | driver: EBF pass, VBF pass, term→cross pass, extraction, chains | BSD-3 | OCC | high |
| asiAlgo_BlendTopoCondition.h/.cpp | base (`Initialize`, `Suppress`, `kev/kef/kfmv` Euler wrappers) | topological configuration of a blend for Euler-op suppression | BSD-3 | OCC | low (suppression) |
| asiAlgo_BlendTopoConditionFF.h | `Initialize`: exactly 2 spring edges, one support face each | - | BSD-3 | OCC | low (suppression) |
| asiAlgo_BlendTopoConditionFFOrdinaryEBF.h | 2 cross, or 1 cross + 1 terminating | - | BSD-3 | OCC | low (suppression) |
| asiAlgo_BlendTopoConditionFFIsolated.h | 0 cross, 2 terminating, terminating faces exist | - | BSD-3 | OCC | low (suppression) |
| asiAlgo_BlendTopoConditionFFIsolatedShell.h | 2 terminating with no faces, straight side edges, valence 3 | - | BSD-3 | OCC | low (suppression) |
| asiAlgo_BlendTopoConditionFFIsolatedShellComplex.h | terminating edges without faces | - | BSD-3 | OCC | low (suppression) |
| asiAlgo_BlendTopoConditionFFOrdinaryVBF.h | Kind == Vertex | - | BSD-3 | OCC | low (suppression) |
| asiAlgo_SuppressBlendChain.h/.cpp, SuppressBlendsInc.h/.cpp, SuppressBlendShell.h/.cpp, RebuildIsolatedEdgeShell.h/.cpp | blend suppression by Euler ops + edge rebuild | defeaturing side (another area) | BSD-3 | OCC | low (other area) |

#### A.3 Engine glue and commands

| file / command | function | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiEngine/asiEngine_Features.h/.cpp | `FindIsolated(baseFaces)` | wraps `RecognizeIsolated` on the part AAG | BSD-3 | OCC | low (glue) |
| asiEngine/asiEngine_Isomorphism.h/.cpp | `Compute(featureName, faces, flags)` | removes convex-only and base faces from G (flags), then runs isomorphism per connected component | BSD-3 | OCC, Eigen | medium (graph reduction) |
| cmd `recognize-blends` (cmdEngine_Inspection.cpp:7026, impl :2887) | `-radius -fid -ebf/-vbf -store -cdev` | Perform / PerformSingleFace / GetChains(cdev) | BSD-3 | - | high |
| cmd `recognize-holes` (:7044, impl :3074) | `-radius` | `RecognizeDrillHoles(G, doHard = true)`, radius default infinite | BSD-3 | - | high |
| cmd `recognize-shafts` (:7052) | `-radius` | RecognizeShafts | BSD-3 | - | low |
| cmd `recognize-cavities` (:7060) | `-size -volume` | AABB max size or OBB volume limit | BSD-3 | - | medium |
| cmd `recognize-base-faces` (:7161, impl :3965) | - | faces with more than one wire | BSD-3 | - | low |
| cmd `recognize-hull` (:7317) | `-toler -num` | RecognizeConvexHull | BSD-3 | - | low |
| cmd `recognize-probes` (:7444) | - | RecognizeProbes | BSD-3 | - | none |
| cmd `check-edge-vexity` (:6982, impl :2501) | `-allow-smooth`, smooth tol | CheckDihedralAngle on one edge's face pair | BSD-3 | - | medium |
| cmd `check-vertex-vexity` (:7340) | `-classifySmooth` | CheckVertexVexity | BSD-3 | - | low |
| cmd `check-min-width` (:7355) | `-fid` | CheckMinWidth | BSD-3 | - | medium |
| cmd `isolate-real-parts` (:7112, impl :3612) | - | `asiAlgo_Utils::IsolateRealParts`: recursion until identity location (assembly flattening) | BSD-3 | - | none |
| cmd `find-isomorphisms` (:7280) | - | asiEngine_Isomorphism | BSD-3 | - | medium |

---

### B. Deep dives

#### B1. AAG and dihedral angle (`AAG`, `CheckDihedralAngle`, `FeatureAngleType`, `AAGIterator`) vs `kernel/edit_graph.face_graph`

**AS algorithm.**
- Construction `asiAlgo_AAG::init` (AAG.cpp:2151-2254): maps faces (and optionally edges, vertices,
  edge-face ancestors: `CachedMap_*` flags, default only faces, AAG.h:95-108, 362-364); for every
  face with a seam edge it binds a **node** angle attribute (self-adjacency, 2213-2235); then for every
  edge, `addMates` (2258-2329) links every pair of faces sharing it, and computes the arc attribute
  **once per face pair**: `AngleBetweenFaces(F, G, allowSmooth, smoothAngularTol, commonEdges, angRad)`.
  Constructor defaults: `allowSmooth = false`, `smoothAngularTol = 1e-4` (AAG.h:362-363, 382-383).
  For assemblies (> 1 solid) the per-face edge cache is disabled (2165-2169).
- `AngleBetweenFaces` (CheckDihedralAngle.cpp:69-442):
  1. Common edges by double loop over both faces' edge maps with `IsSame` (136-148), **only the first
     common edge is analysed** ("A single common edge is enough", 144-145).
  2. Sample at `A = C(mid - 1 % range)`, `B = C(mid + 1 %)` on the 3D curve (199-206);
     `Vx = B - A` oriented as the co-edge in each face (224-225, 305-306).
  3. UV of A from the pcurve if the edge is SameParameter (231-247), else point inversion
     `ShapeAnalysis_Surface::ValueOfUV(A, 0.1)` (248-252).
  4. Face normal `N = D1U x D1V` (flipped for REVERSED faces); in-face tangent
     `TF = N_F x Vx_F` points into F (similarly `TG`) (254-281, 326-349).
  5. `angle = TF.AngleWithRef(TG, Ref = Vx_F)` (353); negative = convex, positive = concave
     (435-441).
  6. Smooth band: `| |angle| - pi | < max(smoothAngularTol, 3 deg)` (362-364). With
     `allowSmooth = true` it returns `Smooth`. With `allowSmooth = false` (the default, used by every
     recogniser except `RecognizeIsolated`) it refines: steps **0.4 model units** along TF and TG
     (`inStep = 0.4`, 391), projects both points onto the **untrimmed** surfaces
     (`ValueOfUV(..., 0.1)`, 401-405) and takes the angle between the chords A->S1_P, A->S2_P
     (418); its sign gives `SmoothConvex` / `SmoothConcave`.
  7. Seam edges of cylinder/cone/torus/revolution/sphere: probe along the normal by 5 % of the
     diameter and compare distances to the axis (`checkSeamVexity`, 501-627).
- Graph services: subgraph stack (`PushSubgraph/PushSubgraphX/PopSubgraph`, 553-626), BFS
  connected components (1935-1984), `Collapse` that removes nodes and re-links their neighbours
  with a deduced angle type (1623-1837), vertex-adjacency arcs of type NonManifold (630-684),
  `FindConvexOnly/ConcaveOnly/BaseOnly` (1414-1555), `HasIncidentEdgeOfVexity` (2030-2073),
  `AAGNeighborsIterator` DFS with a blocking rule (AAGIterator.h:246-358).

**ReShape counterpart.** `kernel/edit_graph.py:face_graph` (99-195) and `_vexity` (85-96);
also `kernel/feature_geom.py:describe_solid` (115-189) with `_edge_normals` (100-112).
Per **edge** (not per face pair): `edge_angle` = largest angle between outward normals at 20/50/80 %
of the pcurve range (SAMPLES, 31; loop 175-192), planes use the exact plane normal (120-122,
166-170); `edge_convex` = sign of `t . (n0 x n1)` at the middle with `|n0 x n1| < 1e-4` treated as
tangent (TANGENT_SIN, 32; 85-96); seam edges flagged (`edge_seam`, 159-162) with angle NaN, vexity 0.

**Comparison (evidence: read).**
- Sign conventions are equivalent: on a box's top/side edge both give convex (checked by hand:
  ReShape `t = +y, n0 x n1 = z x x = +y` -> +1; AS `TF = -x, TG = -z`, angle about `+y` = -90 deg ->
  convex).
- Granularity: AS gives one angle type per face pair from one edge (CheckDihedralAngle.cpp:144-145);
  a face pair whose common edges differ in vexity (possible after face merging on reconstructed
  models) gets the type of whichever edge comes first. ReShape is per edge. ReShape better here.
- Sampling: AS one sample near the middle; ReShape takes the worst of three samples for the angle,
  so a joint tangent in the middle but kinked toward the ends is not called smooth. ReShape better
  for "is it tangent"; both take vexity at one point.
- Smooth vexity: AS classifies near-tangent joints (< 3 deg) by a second-order chord test; ReShape
  returns 0 below 0.0057 deg and, above it, the first-order sign, which on a reconstructed G1 joint
  with a 0.5 deg fitting kink is the sign of the fit error, not of the design. AS's test, however, is
  scale-dependent: the fixed 0.4 mm step (391) lands beyond a fillet of radius < 0.4 mm or a face
  narrower than 0.4 mm (the projection is onto the untrimmed surface, so it can wrap round a small
  cylinder) - magic constant, no relation to model size. A scale-free equivalent exists: for small
  step `d`, the chord deviates from the tangent by `kappa * d / 2`, so the chord-angle sign is
  `sign(kappa_F(w_F) + kappa_G(w_G))` (normal curvatures across the edge, signed against the outward
  normals) whenever the kink is below that term. ReShape already computes exactly these curvatures
  (`edit_blends._curvatures`, 42-67). No ReShape backend consumer uses `edge_convex` today (only
  exported, edit_graph.py:73; grep over `edit/`, `api.py`), so this matters only for ports that need
  convex/concave rims (B5).
- Non-SameParameter edges: AS inverts the 3D point (0.1 precision); ReShape samples each face's
  pcurve at the same fraction of its own range, which can be a slightly different 3D point (within
  the edge tolerance). Undecided which is more robust; both are adequate at 0.10 mm.
- Cost: AS's common-edge search is `O(n_E(F) * n_E(G))` per arc (136-148), slow on faceted planar
  faces with thousands of edges; ReShape is linear in edges but computes area and centre by
  `brepgprop.SurfaceProperties` for every face (113-118), costly on B-spline faces. Undecided;
  targeted test: time `face_graph` on one 2 000-face B-spline-heavy reconstructed solid with and
  without the area/centre pass (minutes).

**Integration potential.** The graph itself: nothing to port (ReShape's per-edge arrays are the
better data structure for selection). Port only (a) the scale-free smooth-vexity classification
(into `edit_graph`, 1-2 h, low risk, needed by B5) and (b) per-face outer/inner wire edge sets
(needed by B5/B6; `describe_solid` already orders wires outer-first, `feature_geom.py:133-150`).

#### B2. Blend recognition vs `kernel/edit_blends.blend_faces` (line-by-line)

**AS pipeline** (`RecognizeBlends::Perform`, RecognizeBlends.cpp:445-570):
AAG with `allowSmooth = false` (460) -> EBF pass: DFS from the **first key of the adjacency
matrix** with a non-blocking rule that calls `RecognizeEBF::Perform` on every unattributed face
(473-499; rule 138-230) -> VBF pass on all faces, attributed or not (506-525; rule 233-304) ->
terminating-to-cross pass (532-544; rule 308-385) -> extraction filtered by max radius only
(551-569; filter 94-130). `PerformSingleFace` (574-696) uses the EBF rule in **blocking** mode, so
only the blend chain connected to the seed is recognised. `GetChains` (700-854) builds chains.

`RecognizeEBF::Perform` (RecognizeEBF.cpp:95-358): reject planes (109), cones if disallowed (112),
linear extrusions unless allowed (116-118); smooth edges (152-162); spring edges (182-199); bind the
`AttrBlendCandidate` (205-214); kind by spring count (220-235); vexity (238); return false for
uncertain (240-241); mark support faces (255-273); cross edges (282-316); terminating edges
(325-352); length (355).

`FindSpringEdges::PerformForFace` (FindSpringEdges.cpp:76-262): for every smooth neighbour B of A,
one common edge E (`GetMinimalMapped`, 129-130); `T = C(mid + 10 %) - C(mid - 10 %)` (144-158);
UV of `C(mid)` on A and B by `ShapeAnalysis_Surface::ValueOfUV(P, 1e-2)` (161-172);
`BRepLProp_SLProps(.., 2, 1e-5)` (175-176); `a1` = principal curvature whose direction is closer
to T, `a2` = the other, `b2` = B's principal curvature of the direction farther from T (204-228);
spring if `|a2| > |a1|`, `|a2 - a1| > 1e-7` and `|a2| > 1.5 |b2|` (239-243); the radius is
`1/|a2|` of the **first** spring neighbour (247-251).

`RecognizeVBF::Perform` (RecognizeVBF.cpp:62-259): H1 not plane/cone (87-88); H2 not a support
face (94-98); H3 at least 3 neighbours with a blend attribute through any edge, none of kind Vertex
(130-182, 148-149); H4 no such neighbour shares a terminating edge with it (188-214); then the shared
edges become cross edges of those EBFs (221-225); EBFs can be promoted (the rule runs on attributed
faces, 74-80, 228-244); radii = set of neighbour radii (252), torus VBF: minor radius and length from
U-iso edges (275-380).

**ReShape** (`kernel/edit_blends.py`): spring edge = non-seam edge with two faces and
`edge_angle <= 5 deg` (78-80); for every curved face and every such edge, normal curvatures of the
face along `t` and across `n x t` by Euler's formula from principal values and directions
(`_curvatures`, 42-67), the neighbour's across curvature (0 for a plane), spring if
`a2 > a1`, `a2 > 1.5 b2`, `1/a2 <= max_radius` (113-115); edge blend if at least two spring edges,
radius = mean, convex if the mean signed across curvature is negative (116-120); vertex blend =
curved face, not an edge blend, tangent (<= 5 deg) to at least 3 edge blends, radius = min,
convexity by majority (121-129). `blend_table` default `max_radius = inf` (133-143), consumed by
`edit/facade.py:44-45` and `select.fillet_faces` (select.py:104-107).

**Every difference (evidence: read on both sides unless marked).**

| # | topic | AS | ReShape | assessment |
|---|---|---|---|---|
| D1 | eligible faces | not plane; cones allowed by default (RecognizeBlends.cpp:395, EBF.cpp:68); linear extrusions excluded by default (EBF.cpp:116-118) | every type except `plane` (edit_blends.py:73): cones, extrusions, revolutions, offsets, B-splines | ReShape broader; extrusions of tangent-continuous profiles can pass the spring test (false positive risk, inferred) |
| D2 | smooth/tangent edge | arc type Smooth*, `abs(angle - pi) < 3 deg` at one sample on the first common edge, applied to all common edges of the pair (FindSmoothEdges.cpp:181-194) | per edge, worst of 3 samples <= 5 deg | ReShape finer; thresholds differ (U2) |
| D3 | spring count unit | per neighbour face (one representative edge, FindSpringEdges.cpp:129-130) | per edge (edit_blends.py:98-115) | ReShape counts a split spring side twice: a cliff blend whose single tangent side is split in two edges is called an edge blend |
| D4 | probe point | 3D mid + 2 point inversions per test | pcurve mid, no inversion (92-96) | ReShape cheaper and cannot fail in inversion |
| D5 | curvature values | principal curvatures picked by alignment with T | exact normal curvatures along/across the edge | equal on canal surfaces (cylinder, torus, rolling-ball); differ when principal directions are skewed to the edge (variable-radius, B-spline blends). Undecided (U1) |
| D6 | tests | `abs(a2) > abs(a1)`, `abs(a2 - a1) > 1e-7`, `abs(a2) > 1.5 abs(b2)`; SLProps tol 1e-5 | `a2 > a1`, `a2 > 1.5 b2`; umbilic returns equal values (52-53); tol 1e-9 | equivalent |
| D7 | radius | first passing neighbour; max-radius check on it (EBF.cpp:198-199) and on `GetMaxRadius` at extraction (RecognizeBlends.cpp:114) | each spring edge filtered by `1/a2 <= max`, then mean (114-120) | ReShape averages, more stable on fitted blends |
| D8 | kind by spring count | 1 = cliff, 2 = ordinary, >= 3 = uncertain; the attribute is bound before `return false` (EBF.cpp:210, 240-241) and the filter only checks radius, so **uncertain faces stay in the result** - effectively ">= 1 spring neighbour" | >= 2 spring edges (117-118) | **ReShape misses cliff blends** (one tangent side, e.g. a fillet running into a step, or one side's tangency lost to fit error above 5 deg) |
| D9 | vexity | all neighbour arcs concave -> concave; torus REVERSED -> concave; cylinder `IsInternal` probe; else **Uncertain** (EBF.cpp:439-503) | sign of the mean signed across curvature (50, 67, 120) | ReShape better: works for B-spline and other blends (read) |
| D10 | support faces | neighbours through spring edges get `AttrBlendSupport` (EBF.cpp:255-273) | not recorded | needed by D14 |
| D11 | cross edges | smooth non-spring edges with along-curvature radius equal to the blend radius within **1e-5 absolute** (FindCrossEdges.cpp:129-134; "TODO: NYI" 138); 1-2 cross edges -> Confirmed (EBF.cpp:297-303) | none | AS's 1e-5 tolerance fails on fitted blends (inferred) |
| D12 | terminating edges | all non-smooth edges (FindTermEdges.cpp:96-115; "TODO ... cliff blends" 112); turned into cross edges when shared with another blend (RecognizeBlends.cpp:308-385) | none | - |
| D13 | lengths | mean spring-edge length (EBF.cpp:408-417), cylinder-height fallback (421-435), cross length (302, 307, 507-523) | none | - |
| D14 | vertex blends | H1 no plane/cone; **H2 not a support face**; H3 >= 3 blend neighbours through any edge, **no VBF neighbour**; **H4 no sharp (terminating) edge to an EBF**; EBF -> VBF promotion; torus special case | curved, not an edge blend, >= 3 edge-blend neighbours through tangent edges; radius = min (121-129) | **ReShape has a false-positive class**: any curved support face tangent to >= 3 fillets (a cylindrical or freeform roof filleted all round) becomes a "vertex" blend with the fillets' radius and is then selected by `fillet_faces`. AS rejects it by H2. Also no promotion: a setback patch with >= 3 spring edges is reported as an edge blend |
| D15 | coverage | only the connected component of the first face (RecognizeBlends.cpp:489-499) | all faces | ReShape better on multi-solid inputs |
| D16 | chains | connected components -> split by radius rounded to 1e-3 and `rDevPerc` -> re-split by connectivity -> drop VBFs with one neighbour, re-add orphans (700-854) | none (fillet_faces = all <= R) | capability gap (C5) |
| D17 | seeded chain | `PerformSingleFace` blocking rule (574-696) | none | capability gap (C5) |
| D18 | topological conditions | `BlendTopoConditionFF*::Initialize` need exact spring/cross/terminating counts for Euler-op suppression | ReShape removes faces with `BRepAlgoAPI_Defeaturing` + guards (`feature_geom.defeature`, 232-276) | not needed in ReShape |
| D19 | constants | 3 deg, 1.5, 1e-5 (radius match), 1e-2 / 0.1 (inversion), 0.4 mm (refinement) | 5 deg, 1.5, 1e-9 | ReShape has no absolute length constants (scale-free) |

**Integration potential.** Port D10 + D14 (support exclusion, no VBF neighbour, no sharp edge to an
EBF, no plane/cone VBF, promotion of faces with >= 3 spring neighbours), D3 (count per neighbour), and
add the cliff kind (D8) as a separate, not-selected-by-default kind. Where: `kernel/edit_blends.py`
(146 lines now, stays < 300). Effort 2-3 h. Risk low (selection data only). Do not port D9 (ReShape
is better) or the 1e-5 cross-edge tolerance (use a relative one, see C5).

#### B3. Drilled holes (`RecognizeDrillHoles`, `RecognizeDrillHolesRule`, `FindFeatureHints`) vs `recon/parametric_features.find_holes`

**AS algorithm.** Driver (RecognizeDrillHoles.cpp:143-330): AAG with `allowSmooth = false`;
`linToler` = user value or `BRep_Tool::MaxTolerance(shape, EDGE)` (200-205); every face is a seed
unless already traversed (219-240); afterwards any face whose neighbours are all hole faces is added
("floating isolation"), except a planar face whose outer wire has no hole neighbours (257-322).
Rule `recognize` (RecognizeDrillHolesRule.cpp:223-487):
1. a single neighbour must be a cylinder (245-252);
2. seed must be a bore cylinder: analytic, or B-spline recognised by
   `RecognizeCanonical::CheckIsCylindrical(prec 1e-3)` from vertex UV ranges (503-592); soft mode
   also requires no imprints (`FindFeatureHints::IsPuzzled`: one wire and a rectangular UV domain,
   FindFeatureHints.cpp:60-125); bore test = probe 5 % of the diameter along the normal gets closer
   to the axis (786-826); in "pure conical" mode a cone may seed (282-290);
3. seam self-adjacency must be concave (299-307); radius <= target (310);
4. patches: neighbours through axis-parallel edges (`GetVerticalEdges`, 1 deg), same radius within
   `linToler`, concave arc, `IsCoaxial(1 deg, linToler)` or opposite, **and axis origins closer
   than `linToler`** (629-706, 694); angular ranges summed;
5. soft mode: exactly 2 support faces (333); completeness `sum >= 2 pi - 1 deg` (337);
6. coaxial tori of radius `R + r = refRadius` collected (710-768);
7. endings = planar, conical or toroidal neighbours of hole faces (364-380); a bottom face (outer
   wire concave with circles concentric within 0.1, `IsConcaveConcentric` 62-149) with a concave
   inner wire rejects the hole (385-408); endings whose neighbours are all hole faces/endings, or
   coaxial cones/tori, join the hole (414-476).
Output: face set and radius only; no depth, entry or direction. Command `recognize-holes` runs in
hard mode with infinite radius (cmdEngine_Inspection.cpp:3095-3110).

**ReShape.** `find_holes` (parametric_features.py:87-152): cylinders grouped globally by
`same_surface` (axis within 0.5 deg, axis-line distance and radius within `tol`, 38-58), all must be
concave (normal . radial < 0 at an interior point, 102-107), angular coverage of edge samples with no
gap > 60 deg (108-113), ends classified from the boundary edges' neighbour normals: `open` or `flat`
(plane across the axis facing into the hole), else rejected "hole ends are not open/flat-bottom"
(120-146); output diameter, depth, entry, direction, through (149-150), replayed as a flat-bottom
cylinder cut (`history_build.hole_tool`, 119-128) and verified by replay comparison
(`parametric._judge`, 158-163). Circular patterns `find_patterns` (173-217): circle fit of entries,
equal steps, partial arcs. Mesh level: `recon/intent._features` (168-203) "hole" = concave cylinder.

**Comparison.**
- Coaxial grouping: AS requires the patches' axis **origin points** to coincide within `linToler`
  (694; same in `RecognitionRuleShaft.cpp:314`), on top of `IsCoaxial`; patches fitted separately
  (reconstructed models) have different axis origins along the same line, so they would not merge
  and the hole would fail the completeness test (inferred from code, evidence read). ReShape uses
  the axis-line distance (`_line_dist`, 33-35, 48). ReShape better.
- Grouping scope: AS by adjacency (only touching patches), ReShape global by surface; for coaxial
  bores separated by a gap (clevis lugs) ReShape makes one through hole whose cut also passes through
  the gap - harmless for the replay (inferred).
- Shapes recognised: AS accepts cone and torus endings (drill-point bottoms, countersinks, entry
  rounds) and "floating" bottoms; ReShape rejects any non-plane end. A blind drilled hole with a
  118 deg cone tip is therefore rejected by ReShape and stays in the base, which then usually fails
  the extrusion test (`parametric_profile.extrusion` side faces must be planes/cylinders parallel to
  the direction, 136-142) -> imported body. Counterbores probably already work in ReShape as two holes
  (larger blind hole with the annulus as flat bottom + smaller through hole; the annulus is removed
  because all its neighbours are removed, `removal_faces` 391-393) - inferred, to be checked by C4's
  test.
- B-spline cylinders: AS recognises them (canrec); ReShape only analytic (`read_primitive`). For
  ReShape's own reconstructed solids (fitted analytic faces) this is not a gap; for imported
  spline-converted CAD it is (refer to the canonical-recognition area).
- Parameters and verification: ReShape measures replayable parameters and verifies the replay;
  AS recognition is a face set. ReShape better for parametric reconstruction.
- Radius bound and imprint test: AS has both; ReShape has neither but the replay verification makes
  a wrong hole harmless (rejected attempt), at a cost of extra attempts.
- Patterns: ReShape only (AS has no pattern recognition in the open tree).

**Integration potential.** Reimplement (not port) the ending rules for coaxial cones (tip, countersink)
and tori (entry round) in `find_holes`, measure cone half-angle/depth, extend `hole_tool` with an
optional tip cone and countersink cone (`BRepPrimAPI_MakeCone`, fused to the cylinder), and the IR
(`ir/history.py` hole params). 6-10 h, medium risk (replay verification guards). See C4.

#### B4. Shafts (`RecognizeShafts`, `RecognitionRuleShaft`, `Shaft`) vs `parametric_profile.revolution`

AS: mirror of the hole rule with `IsInternal == false` (RecognitionRuleShaft.cpp:239-243), convex
arcs between patches (304-305), radius <= target, completeness `>= 2 pi - 1 deg` (131-132);
descriptor axis, diameter, length = range of the patch vertices projected on the axis
(RecognizeShafts.cpp:184-257). Same axis-origin limitation as B3 (307-322).
ReShape: no boss/shaft feature; turned parts are handled as a `revolve` base when **every** face is a
surface of revolution about one axis (`parametric_profile.revolution`, 247-289). Relevance low: a
"boss" feature (extrude-add cylinder) would need a new replay op; not proposed.

#### B5. Cavities (`RecognizeCavities`, `RecognizeCavitiesRule`) vs `parametric_features.find_pockets`

**AS.** Seeds = faces with an inner wire all of whose edges lead to convex (incl. smooth-convex)
neighbours (RecognizeCavities.cpp:196-279). Rule (RecognizeCavitiesRule.cpp:113-186): from one edge
of the convex inner wire, `propagate` (208-294) adds neighbours whose shared edges all lie on the
neighbour's **outer** wire; if the shared edges are on an inner wire of the neighbour the arc must be
convex, else the candidate fails; returning to the start face through its outer wire fails
(245-256); at most `MaxNumOfFeatureFaces = 100` faces (57, 161); not the whole shape (335-358);
optional limits: AABB max size or **oriented** box volume via `Bnd_OBB` (362-411). Cavities are the
connected components with their base faces (283-320). Geometry-agnostic: fillets, drafts, curved
floors are all fine; open-sided pockets/slots (not entered through an inner loop) are not found.

**ReShape.** `find_pockets` (parametric_features.py:234-278): planar floor with one wire; walls are
planes with `abs(n_wall . n_floor) < 1e-3` (0.057 deg) facing into the pocket or concave cylinders
parallel to the floor normal; every wall opens onto planes parallel to the floor at one level.
Pockets with floor or rim fillets, draft, or a non-planar rim are not recognised. Output is
replayable (floor profile from neighbour traces, `parametric_profile.face_profile`, 178-196).

**Comparison.** Different purposes: ReShape needs replayable pockets (narrow but verified); AS gives
generic cavity face sets (wide, not replayable). For the CAD repair workspace (select/remove small
features), AS's cavity recogniser fills a real gap; for parametric reconstruction it does not help
the replay. AS's propagation needs convex/smooth-convex rim classification - ReShape's `edge_convex`
gives 0 or a noise sign for filleted (tangent) rims (B1), so a port needs the scale-free smooth
vexity first. Integration: `edit/select.py` helper on FaceGraph extended with wire membership,
4-6 h, medium risk (C6).

#### B6. Isolated features (`RecognizeIsolated`, `asiEngine_Features`, `CheckInsertion`, base faces) vs `select.tangent_faces` islands

**AS.** `Perform(seeds)` (RecognizeIsolated.cpp:81-203), AAG with `allowSmooth = true` (no vexity
needed): outer and inner contours of the base face (`getFaceEdges`, 207-248; for several base faces
the free boundary of their shell, the longest wire being the outer one, `extractContours` 311-414,
`ConnectEdgesToWires` tol 1e-3); remove the base faces from the graph (`PushSubgraphX`), take
connected components; keep a component if it contains no neighbour of the base across its outer
contour and covers all edges of at least one inner contour (`checkInnerBoundaryInclusion`,
252-307). Finds bosses and depressions alike; purely topological, so tolerance-insensitive.
Separability is only logged (114-127). `CheckInsertion::Check` (CheckInsertion.cpp:52-125) and
`recognize-base-faces` (faces with > 1 wire, `FindBaseOnly` AAG.cpp:1414-1435) complete the picture.

**ReShape.** No equivalent. Closest: `select.tangent_faces` "enclosed islands" (select.py:58-76):
components of unselected faces surrounded by the selection with edge angles <= 2x the angle, which
by design excludes bosses and holes (sharp walls). `operations.delete_faces` /
`feature_geom.defeature` remove a chosen face set with validity and confined-volume guards.

**Comparison / integration.** AS's algorithm is exactly the missing "features in this face"
selection for one-click defeaturing (holes, bosses, pockets inside a base face) and is robust on
imperfect models because it uses no geometry. Port onto FaceGraph: add per face the edge ids of
its outer wire and of each inner wire (`breptools.OuterWire`, `TopExp_Explorer` on wires; edit_graph,
~20 lines), then a ~60-line pure-NumPy helper in `select.py`. 3-4 h, low risk (C3).

#### B7. Graph isomorphism (`Isomorphism`, `AdjacencyMxEigen`, `asiEngine_Isomorphism`) vs `select.similar_faces/similar_edges`

**AS.** Ullmann's algorithm with dense Eigen matrices (Isomorphism.cpp): candidate matrix
`M0(p, g) = areMatching(p, g)` (491-512) with heuristics: valence of p <= valence of g (394);
multiset of arc angle types of p contained in g's (404-436); **equal** numbers of vertices, edges
and wires (444-451); same surface `DynamicType` (461); optionally cylinder radius within 1e-3 (476);
refinement `prune` (550-600); depth-first `recurse` row by row with used columns (604-688); accepted
if `M (M G)^T == P` (induced subgraph, 539-546); `collectFeatures` additionally requires equal angle
types on every pattern arc (707-777). Memory/time: `G` is a dense `N x N` double matrix (32 MB at
N = 2 000, 3.2 GB at N = 20 000) and each leaf test costs `O(K N^2)`; `asiEngine_Isomorphism`
mitigates by removing convex-only and base faces and matching per connected component
(asiEngine_Isomorphism.cpp).

**ReShape.** `similar_faces` (select.py:89-101): same surface type, area and perimeter within 1 %;
`similar_edges` (110-125): length within 1 %, same sharp/smooth class, same face-type pair.
Per face/edge, `O(F)` per seed, tolerant by design.

**Comparison.** AS matches multi-face features structurally; ReShape matches single entities
metrically. AS's exact counts (vertices/edges/wires), exact surface class and 1e-3 radius make it
brittle on reconstructed models where equal holes are split differently (inferred). Integration:
not as a port; a feature-level "select similar" can compare descriptors of features recognised by
C3/C5/C6 (face-type multiset, radius, area within 1 %), which is cheaper and tolerant. Not in the
top six.

#### B8. Minimum width (`CheckMinWidth`) vs `select.small_faces`

AS (2026 code): discretise the face (UV grain 1 % of the UV extent, 1 deg), min-area rectangle
of the UV boundary to orient rays, probes along pcurves, two passes (aspect direction and
perpendicular), in-face classifier to pick the inward direction, `Geom2dAPI_InterCurveCurve` hits
with an odd-parity rule, a "ride-along" filter for parallel straight pcurves; results `minWidth`
(concave-to-concave) and `minSurfWidth` (any boundary) (CheckMinWidth.cpp:195-505, 545-660,
651-860, 877-921). Limitations from the code: the distances are **UV distances**
(`probe.Distance(hit)`, 826, 856), not 3D, contrary to the header's "measure its arc length"
(CheckMinWidth.h:72), so exact only for unit-speed parametrisations (planes); faces with a UV extent
below `DegenToler = 0.1` are skipped (60, 240); `HitToler = 0.1` in UV units (61, 624, 910).
ReShape: width `2 A / P` (select.py:80-86) used by `check_geometry` (edit/check.py:95-97) - finds
uniform slivers, misses a face that is narrow only in a neck. A 3D variant (boundary samples, nearest
non-adjacent boundary point, inside the face) would be straightforward with `TriangleIndex`; relevance
medium, effort 3-4 h; not in the top six (no reported failure case).

#### B9. Fillet rules elsewhere in ReShape vs the AS spring test

- `recon/intent._features` (168-203), mesh level (Mode 1 design intent): a non-concave cylinder or
  a torus whose boundary is at most 50 % sharp by length is a **fillet** (189-194; docstring line 9).
  No tangent-neighbour count, no span limit, no curvature-dominance test. A convex cylindrical boss
  with filleted top and bottom has 0 % sharp boundary -> labelled "fillet" with the boss radius
  (inferred from code, evidence read). AS's spring test rejects it: along the boss's circular
  boundaries `a1 = 1/R` (along) and `a2 = 0` (across), so `a2 > a1` fails (FindSpringEdges.cpp:239).
  Mesh-level equivalent: a fillet cylinder's tangent boundaries run parallel to its axis, a fillet
  torus's along its major circles.
- `parametric_features.find_fillets` (281-332): cylinders/tori with >= 2 tangent (3 deg) edges and
  exactly 2 tangent non-candidate neighbours (rails); the rails rule already rejects the boss case
  (its tangent neighbours are the end fillets, which are candidates); no span limit, so obround slot
  ends become candidates and fail later in `fillet_edges`/replay (wasted attempts, guarded).
- `kernel/arrangement_blends.find_blends` (129-182): >= 2 tangent neighbours and a cylinder span
  < 170 deg (BLEND_SPAN_DEG, 40; 145-146) - the span test rejects bosses and slot ends; better than
  AS here (AS has no span test).

#### B10. Smaller items

- `CheckVertexVexity` (CheckVertexVexity.cpp:101-302): planar faces only (`IsPlanar`, 194; else
  Undefined), probe shifted by an absolute 0.05 along both edges (47, 191-192), PMC with
  `BRepClass_FClassifier`; smooth vertices by curvature side. ReShape `edge_chains` uses the turn
  angle only (select.py:134-168). Low.
- `RecognizeConvexHull` (RecognizeConvexHull.cpp:156-330): hull (QuickHull, no licence header),
  20 x 20 UV samples + vertices + midpoint per face projected on the hull BVH, a face is a hull face
  if all samples are within 0.1 mm. ReShape: none; `scipy.spatial.ConvexHull` would do; low.
- `RecognizeProbes`: one random point per face; none.
- `AAG::Collapse` keeps deduced angle types when removing faces; ReShape rebuilds `face_graph` after
  every operation (e.g. `operations.py:452-460`, `heal.py:116`); geometry changes after defeaturing,
  so a graph-only collapse is not a valid replacement. Low.
- `PartBodyType`: enum only; the classifier is not in the open tree. None.

#### B11. Design-intent extraction (ReShape-only)

AS's open feature library has no relation inference (parallel/coaxial/equal radius/symmetry),
no patterns and no recognition verification (grep over `features/` and `blends/`: only comments match
"pattern"; no chamfer recogniser: planes/cones are "left for chamfers", RecognizeEBF.cpp:108,
RecognizeVBF.cpp:86). ReShape has `recon/intent.infer_intent` (relations accepted only after a
constrained refit keeps the max vertex distance within tolerance, intent.py:1-12, 63-67),
circular patterns (`_circular_patterns` 206-228, `find_patterns`), and replay verification of the
whole parametric history (`parametric._judge`, `_attempt`). Nothing to port; ReShape is ahead here
(read).

#### B12. Undecided comparisons and the tests that decide them

- U1 (D5): principal-direction pick (AS) vs exact normal curvatures (ReShape) on skewed blends.
  Test: one box with a variable-radius fillet (`BRepFilletAPI_MakeFillet.Add(r1, r2, edge)`) and one
  B-spline-converted fillet (`BRepBuilderAPI_NurbsConvert`); compute both `a2` at each spring edge;
  minutes. Expect equality on constant-radius blends.
- U2 (D2): 3 deg (AS) vs 5 deg (ReShape) tangency on reconstructed solids. Test: 3-5 Mode 1 outputs
  with known fillets at 0.10 mm; count fillets found at 3/5/8 deg.
- U3 (B1 cost): profile `face_graph` with/without the area/centre pass on one 2 000-face solid.

---

### C. Ranked improvement candidates

#### C1. Vertex-blend false positives and cliff blends in `kernel/edit_blends.py` (robustness)
- **What:** port AS's VBF rules: record support faces (neighbours across spring edges,
  RecognizeEBF.cpp:255-273); a vertex blend must not be a support face (RecognizeVBF.cpp:94-98),
  not a plane/cone (87-88), have no vertex-blend neighbour (148-149) and no sharp edge to an edge
  blend (188-214); promote faces with >= 3 spring neighbours to vertex blends; count spring edges per
  neighbour face (FindSpringEdges.cpp:129-130); add kind `"cliff"` for one spring neighbour
  (RecognizeEBF.cpp:224-227), excluded from `fillet_faces` unless asked.
- **Benefit:** removes a concrete false-positive class: today a curved face tangent to >= 3 fillets
  (cylindrical or freeform roof filleted all round) is labelled a vertex blend with the fillets'
  radius (edit_blends.py:121-129) and is then selected by "select fillets <= R" and offered for
  removal. Adds cliff blends.
- **Evidence:** read on both sides (B2 D3, D8, D10, D14).
- **Effort / risk:** 2-3 h; low (selection data; removal still goes through `defeature` guards).
- **Test:** (1) extrude a profile with an R 200 arc top, fillet its 4 top edges r = 3: the arc face
  must get no blend kind, the 4 fillets kind "edge"; (2) box with all 12 edges filleted r = 2:
  12 edge + 8 vertex blends unchanged; (3) a fillet ending at a step (one tangent side): kind "cliff";
  plus `tests` touching `edit_blends`/`facade`.

#### C2. Curvature-dominance test for mesh-level fillets in `recon/intent._features` (robustness)
- **What:** apply the spring rule on fitted regions: a cylinder region is a fillet only if its
  tangent boundaries run along its axis (boundary direction within a few degrees of the axis) and
  its across curvature exceeds 1.5x the neighbour's; a torus only if its tangent boundaries run along
  its major circles; optionally the 170 deg span limit already used in `arrangement_blends`.
- **Benefit:** stops convex bosses/pins with filleted ends (0 % sharp boundary) being reported as
  fillets with the boss radius in Mode 1 design intent (intent.py:189-194).
- **Evidence:** ReShape read (B9); AS rule read (FindSpringEdges.cpp:204-255); the false positive is
  inferred from the rule, not observed.
- **Effort / risk:** 1-2 h; low (labels only; `imported_geometry` fallback).
- **Test:** Mode 1 intent on a meshed plate with a filleted-ends cylindrical boss (expect: no fillet
  of the boss radius, the two end fillets still found) and on a filleted box (regression).

#### C3. "Features inside this face" selection (port of `RecognizeIsolated`) for the CAD repair workspace (capability)
- **What:** extend `FaceGraph` with per-face outer-wire and inner-wire edge ids; add
  `select.isolated_features(graph, base_faces)`: drop the base faces, connected components over
  two-face edges, keep components that touch no outer-contour neighbour and cover one full inner
  contour (RecognizeIsolated.cpp:81-203, 252-307); multi-base via free boundary of the base set,
  longest loop = outer (311-414). Expose via `edit/facade.py`.
- **Benefit:** one-click selection of holes, bosses and pockets in a face for `delete_faces`
  (validated `defeature`); purely topological, hence insensitive to tolerances of reconstructed
  models.
- **Evidence:** read (B6); ReShape has no counterpart.
- **Effort / risk:** 3-4 h; low (selection only).
- **Test:** plate with a through hole, a filleted blind pocket, a filleted boss and an edge slot
  breaking the outer boundary: selecting the top face returns hole + pocket + boss faces, not the
  slot; then `delete_faces` on the result gives one valid solid with a confined volume change.

#### C4. Drill-point, countersunk and entry-rounded holes in parametric reconstruction (capability)
- **What:** in `find_holes`, accept coaxial ending faces as AS does (RecognizeDrillHolesRule.cpp:
  364-476): a cone with apex on the axis closing the hole (tip; measure half-angle), a cone at the
  open end widening outward (countersink; measure angle and outer diameter), a coaxial torus of
  `R + r = hole radius` at the entry (entry round, could become a fillet); validate bottoms as AS
  does (concentric concave circular outer wire, no concave inner wire, 62-217). Extend
  `history_build.hole_tool` with a tip cone / countersink cone and the IR hole params.
- **Benefit:** blind drilled holes with 118 deg tips are currently rejected ("hole ends are not
  open/flat-bottom", parametric_features.py:144-146) and usually push the whole part to an imported
  body; with this they become verified hole features. Keep ReShape's axis-line coaxiality (AS's
  axis-origin check, 694, is a weakness).
- **Evidence:** read (B3); counterbore behaviour inferred.
- **Effort / risk:** 6-10 h; medium (new replay geometry; the replay verification rejects mistakes).
- **Test:** block with a blind hole (118 deg tip), a 90 deg countersunk through hole and a
  counterbore: before, rejections in `history.rejected`; after, three verified hole features at
  0.10 mm; existing parametric tests unchanged.

#### C5. Blend chains and seeded chain selection (capability, UI)
- **What:** in `edit_blends` / `select`, chains as in `GetChains` (RecognizeBlends.cpp:700-854):
  connected blend faces through tangent edges, split by radius with a relative deviation
  (AS `rDevPerc`), re-split by connectivity, vertex blends with a single chain neighbour handled as
  AS does; a seeded variant ("this fillet chain", `PerformSingleFace` blocking rule, 574-696). Cross
  edges with a **relative** radius tolerance (not AS's 1e-5 absolute, FindCrossEdges.cpp:133) and
  terminating edges if the UI needs them; chain length = sum of mean spring-edge lengths
  (RecognizeEBF.cpp:408-417).
- **Benefit:** "select this fillet chain" / "all chains of R 2" instead of "all fillets <= R";
  removal of one chain at a time through `defeature` is more likely to succeed than removing all.
- **Evidence:** read (B2 D11-D13, D16-D17).
- **Effort / risk:** 2-3 h; low.
- **Test:** box with a 4-edge r = 2 fillet loop and a separate r = 3 fillet: seeded selection on one
  r = 2 face returns exactly the loop (with its corner patches), radius grouping keeps r = 3 apart.

#### C6. Cavity recognition with scale-free smooth-edge vexity (capability)
- **What:** (a) classify tangent edges in `edit_graph` as smooth-convex/concave by
  `sign(kappa_F(w_F) + kappa_G(w_G))` (normal curvatures across the edge against the outward normals,
  reusing `edit_blends._curvatures`), the scale-free limit of AS's 0.4 mm chord test
  (CheckDihedralAngle.cpp:364-441); (b) port `RecognizeCavities` (seeds: inner wires with convex or
  smooth-convex rims; propagation over outer-wire edges; inner-wire edges must be convex; <= 100
  faces; AABB size / OBB volume limits; RecognizeCavitiesRule.cpp:113-411) as a selection helper.
- **Benefit:** automatic "all pockets/holes smaller than X" for defeaturing, including filleted and
  drafted pockets that `find_pockets` cannot see (parametric_features.py:234-278).
- **Evidence:** read (B1, B5); the smooth-vexity formula is derived, not taken from AS.
- **Effort / risk:** 4-6 h; medium (vexity of noisy reconstructed joints; the size limits and the
  100-face cap bound the damage).
- **Test:** plate with a rim-filleted pocket, a drafted pocket, holes and a boss (boss must not be a
  cavity), plus one reconstructed (Mode 1) solid: rim edges classified smooth-convex, cavities found
  with `-size` limit, no propagation over the outer surface.

Not proposed: porting the AAG data structure, Ullmann isomorphism (Eigen, brittle exact counts),
`BlendTopoCondition*` (ReShape suppresses with `BRepAlgoAPI_Defeaturing`), shafts, hull faces,
probes, vertex vexity, min width (possible later, B8).

## 9. Area 6: mesh processing, retopology/remeshing, segmentation, point clouds, discretisation, distance fields, BVH and mesh queries

Audit of Analysis Situs (AS, `references/AnalysisSitus/src`) and Mobius (`deps/mobius/src/poly`) against ReShape
(`src/reshape`). Read-only; nothing was built or run. Paths below are relative to those roots:
`AS:` = `references/AnalysisSitus/src/`, `MOB:` = `references/AnalysisSitus/deps/mobius/src/`, `RS:` = `src/reshape/`.
Evidence levels: **read** (both sides read), **partly read**, **inferred**.

Headline findings

1. AS/Mobius contain **no automatic mesh segmentation and no mesh curvature estimation** in this scope. Region growing
   (`poly_Mesh::GrowRegion`) is a criterion-free flood fill over *vertex* adjacency; reverse engineering in AS is driven
   by user-drawn contours (cmdRE `re-define-contour` + `asiAlgo_MeshProjectLine`). Nothing in AS replaces ReShape's
   automatic pipeline (`recon/edges.py`, `creases.py`, `topology.py`, `segment.py`, `partition.py`).
2. Mobius `poly_Mesh` has local topological operators (midedge/midpoint refinement, edge flip with a scaled-Jacobian
   guard, edge collapse, edge split, Laplacian smoothing, domain-edge queries). They are prototype quality: O(E) linear
   edge lookup, stale adjacency after edits, no fold-over check on collapse, smoothing without reprojection (only safe on
   planar CAD faces, which is the only domain `poly-refine-inc` uses), and two indexing/guard bugs. Nothing to port
   wholesale; one idea (local conforming red-green midedge refinement) fixes a concrete limitation of
   `RS:edit/refit.py:subdivided`.
3. Point-to-mesh distance: AS (BVH + Ericson closest point) and ReShape (`RS:mesh/spatial.py`, kd-tree seeds + R-tree +
   vectorised Ericson) are both exact. ReShape is more robust on CAD needles (keeps slivers as segments; AS's Mobius-mesh
   BVH path drops them with absolute thresholds). Speed: undecided without a timing test.
4. The most valuable AS items for ReShape are *checks*, not geometry algorithms: `asiAlgo_MeshCheckDeviation::Measure`
   (measured tessellation deflection via UV mid-points, which ReShape currently assumes rather than measures), the
   triangle-triangle self-intersection checks (`asiAlgo_MeshCheckInter`, `collision/*`), `asiAlgo_MeshCheckTopology`
   (crack detection), the UV-forward evaluation pattern (`Measure`, `asiAlgo_Cloudify::Sample_Faces`) and covering
   thinning (`asiAlgo_RelievePointCloud`).
5. Licences: everything in scope carries a BSD-3 header except `AS:asiAlgo/mesh/occt62/*` (OCCT 6.2 Public Licence +
   Shewchuk's Triangle, non-commercial: must not be copied). Several BSD-headed files are visibly adapted from OCCT
   (LGPL-2.1) sources (`MeshCheckTopology`, `MeshComputeShapeNorms`, parts of `BVHAlgo`); `poly_Mesh.cpp` links the
   LGPL embedded OCC subset (`mobius/Intf_*`, `ElSLib`). Port ideas from papers/textbook, not code, for those.

---

### A. Inventory

Columns: file | classes/functions | what it does | licence | deps | relevance (reason).

#### A.1 `AS:asiAlgo/mesh` (21 modules + `occt62`)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo_FacetQuality.h | `asiAlgo_FacetQuality` enum, `asiAlgo_FacetQualityNames`, quality-to-(lin, ang deg) mapping (h:99-138) | LOD presets for the faceter (lin = minLinDefl x {10, 2.5, 1, 0.1, 0.01}, ang 10..0.1 deg) | BSD-3 (Slyadnev 2021) | OCC | low (presets; degrees are later passed as radians, see MeshGen) |
| asiAlgo_MeshCheckDeviation.h/.cpp | `asiAlgo_MeshCheckDeviation::Perform` (cpp:100), `Measure` (cpp:162), `GetMaxDeviation`, `GetNumUnmeasured` | measured deviation of each face's own triangulation from its surface (centroid + mid-edges via UV, edge polygons via curve parameters) | BSD-3 (Slyadnev 2026) | OCC, TBB (opt.) | **high** (ReShape assumes deflection, never measures it) |
| asiAlgo_MeshCheckInter.h/.cpp | `asiAlgo_MeshCheckInter::Perform` (cpp:75), `FillElementsTree` (160), local `TriangleIntersection` (180-385), `AreTrianglesIntersected` (388) | self-intersection of one `Poly_Triangulation`: UB-tree of AABBs + Moller tri-tri test | BSD-3 header (style of OCCT code; provenance not stated) | OCC (NCollection_UBTree) | **high** (no mesh-level SI check in ReShape) |
| asiAlgo_MeshCheckTopology.h/.cpp | `asiAlgo_MeshCheckTopology::Perform` (cpp:74), `GetFreeLink`, `GetCrossFaceError` | B-Rep triangulation consistency: free links inside faces, cross-face node mismatch, asynchronous edge polygons, free nodes, tiny triangles | BSD-3 header, structure of OCCT `MeshTest_CheckTopology` (LGPL, inferred) | OCC | medium (crack check for `RS:kernel/tessellate.py` weld) |
| asiAlgo_MeshComputeNorms.h/.cpp | `Perform` (cpp:49), `computeElemNorm` (101), `elementNodes` | element normals; node normals = **unweighted** mean of unit element normals (cpp:80-91) | BSD-3 | OCC, ActData | low (ReShape's area weighting is better) |
| asiAlgo_MeshComputeShapeNorms.h/.cpp | `IsTriangulated`, `IsClosed`, `ComputeNormals` | node normals of B-Rep triangulations from the surface (`GeomLib::NormEstim`), else `Poly::ComputeNormals` | BSD-3 header, adapted from OCCT `StdPrs_ToolTriangulatedShape` (LGPL, inferred) | OCC | low (visualisation) |
| asiAlgo_MeshConvert.h/.cpp | `ToPersistent`/`FromPersistent`, `ToVTK`/`FromVTK`, `ToBRep` (cpp:342-482) | data-structure conversions; `ToBRep` = faceted shell/solid with shared vertices/edges | BSD-3 | OCC, ActData, VTK (opt.) | low (same as `RS:kernel/facets.py:faceted_solid`, weaker degeneracy test) |
| asiAlgo_MeshDistanceFunc.h/.cpp | `asiAlgo_MeshDistanceFunc::Init` (cpp:105, 138), `Eval` (167-219) | implicit distance function to a facet BVH; sign by majority vote of random-ray parities | BSD-3 | OCC, Mobius | medium (signing strategy vs `RS:validation/field.py`) |
| asiAlgo_MeshExtractPortion.h/.cpp | `Perform(elemIds, subMesh)` | sub-mesh from element ids | BSD-3 | OCC, ActData | none (numpy one-liner in ReShape) |
| asiAlgo_MeshField.h | `asiAlgo_MeshField`, `asiAlgo_MeshScalarField` | per-node/element scalar field container | BSD-3 | OCC | none |
| asiAlgo_MeshGen.h/.cpp | `AutoSelectLinearDeflection`, `AutoSelectAngularDeflection` (returns 0.5 "in degrees", cpp:119), `DoNative` (cpp:153 `BRepTools::Clean`, 195 `params.Angle = angularDeflection_deg`, 196 `InParallel = true`) | BRepMesh wrapper (in place, parallel), optional OCCT 6.2 mesher | BSD-3 | OCC | low (note: degrees passed to a radian parameter; meshes the input shape in place) |
| asiAlgo_MeshGen62.h/.cpp | `IsAvailable`, `Perform` | wrapper of the OCCT 6.2 + Triangle port (USE_TRIANGLE) | BSD-3 wrapper of OCPL/Triangle code | OCC, occt62 | none (prohibited code behind it) |
| asiAlgo_MeshInfo.h/.cpp | `asiAlgo_MeshInfo::ExtractInfoFrom`, `Dump` | node/facet counts, max stored deflection | BSD-3 | OCC | none |
| asiAlgo_MeshInterPlane.h/.cpp | `Perform(plane, doSort)` | plane cut via `vtkCutter`, points ordered by a concave k-hull | BSD-3 | VTK, OCC | low (ReShape's topological `slice_loop` is sounder) |
| asiAlgo_MeshLink.h | `asiAlgo_MeshLink` (HashCode = N1+N2) | unoriented link key | BSD-3 | OCC | none |
| asiAlgo_MeshMerge.h/.cpp | `asiAlgo_MeshMerge::build` (cpp:368, 529) | merges face triangulations into one welded mesh (cell-filter coincidence) with face back-refs | BSD-3 | OCC, Mobius | low (= `RS:kernel/tessellate.py`) |
| asiAlgo_MeshMergeNodes.h/.cpp | `GetNodeId` (cpp:36), `Perform` | tolerance weld with `NCollection_CellFilter` (first-come, order-dependent) | BSD-3 (Malyshev 2021) | OCC | low |
| asiAlgo_MeshOBB.h/.cpp | `Perform` (cpp:93), `calculateByCovariance` (233-340) | OBB from vertex covariance PCA (`Eigen::EigenSolver`, not self-adjoint) | BSD-3 | OCC, Eigen | low |
| asiAlgo_MeshOffset.h/.cpp | `Perform(dist)` | offset nodes along (unweighted) node normals | BSD-3 | OCC, ActData | none |
| asiAlgo_MeshOrient.h/.cpp | `Perform` (cpp:51) | placement into OBB principal axes (not winding orientation) | BSD-3 (Quaoar 2024) | OCC | low |
| asiAlgo_MeshParams.h/.cpp | `asiAlgo_MeshParams` | deflection parameter struct | BSD-3 | OCC | none |
| asiAlgo_MeshProjectLine.h/.cpp | `Perform(P1, P2, res, resIndices, diagRatio)` (cpp:52) | curve on mesh by recursive midpoint projection (max 10000 iterations) | BSD-3 | OCC | low (belongs to curve-network area) |
| asiAlgo_MeshSlice.h/.cpp | `Perform(numSlices)` (cpp:262) | slices a shape/mesh by parallel planes into planar faces with hole hierarchy (UB-tree + Boolean cut) | BSD-3 | OCC | low |
| asiAlgo_MeshSmooth.h/.cpp | `DoVTK` | `vtkSmoothPolyDataFilter` wrapper | BSD-3 | VTK | none |
| asiAlgo_MeshWithFields.h | `asiAlgo_MeshWithFields` | mesh + fields container | BSD-3 | OCC | none |
| occt62/BRepMesh62_* (BiPoint, Classifier, Collections, FastDiscret, GeomTool, IncrementalMesh, ShapeTool, Status, Vertex, meshchrono, meshtriangle) | OCCT 6.2 BRepMesh classes | 2007 BRepMesh port for illustration | OCCT 6.2 Public Licence (README.txt) | OCC | none (copyleft; do not copy) |
| occt62/GCPnts62_TangentialDeflection, MeshShape62_Couple, MeshShape62_CurvatureType, MeshDS62_DegreeOfFreedom | OCCT 6.2 helpers | curve discretisation / types for the 6.2 mesher | OCCT 6.2 Public Licence | OCC | none |
| occt62/triangle.c, triangle.h, Triangle.hxx, occcallback.cxx | Shewchuk Triangle 1.4 + OCC glue | 2D constrained Delaunay | **Triangle: non-commercial** (README.txt) | none | none (prohibited) |
| occt62/README.txt | - | provenance and licence notes | - | - | none |

#### A.2 `AS:asiAlgo/points`

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo_BaseCloud.h/.cpp | `asiAlgo_BaseCloud<T>`: `AddElement`, `ComputeBoundingBox` (cpp:199), `ComputeInertiaAxes` (280), `Load`/`SaveAs` | flat point container with I/O | BSD-3 | OCC | low |
| asiAlgo_CloudRegion.h | `asiAlgo_CloudRegion` | index set of a cloud region | BSD-3 | OCC | none |
| asiAlgo_Cloudify.h/.cpp | `Sample_Faces` (UV grid, step from a 3-point circle radius, `asiAlgo_ClassifyPointFace`), `Sample_Facets` (cpp:171, parametric alpha/beta steps 238-241), `chooseParametricStep` | point cloud from a CAD model (UV-forward) or from its facets | BSD-3 | OCC | medium (UV-forward evaluation idea; facet sampler weaker than ReShape) |
| asiAlgo_KHull2d.h/.cpp | `asiAlgo_KHull2d<T>::Perform` | concave hull, k-nearest-neighbours (Moreira & Santos) | BSD-3 | OCC | low |
| asiAlgo_PlaneOnPoints.h/.cpp | `Build`, `internalBuild` (cpp:87-191) | PCA plane: unweighted covariance + `Eigen::EigenSolver` | BSD-3 | OCC, Eigen | low (`RS:recon/fits.py:fit_plane` is better) |
| asiAlgo_PlateOnPoints.h/.cpp | `Perform` | GeomPlate thin-plate surface interpolating every point, then B-spline approximation | BSD-3 | OCC | low (interpolates noise; fitting area) |
| asiAlgo_PointCloudUtils.h/.cpp | conversions between cloud types | utilities | BSD-3 | OCC | none |
| asiAlgo_PointWithAttr.h/.cpp | `asiAlgo_PointWithAttr<T>`, `asiAlgo_PointWithAttrCloud<T>` | point + attribute container | BSD-3 | OCC | none |
| asiAlgo_PurifyCloud.h | `asiAlgo_PointWithAttrInspector2d<T>`, `asiAlgo_Inspector3d`, `asiAlgo_PurifyCloud` | cell-filter removal of coincident points (2D/3D) | BSD-3 | OCC | low |
| asiAlgo_QuickHull2d.h/.cpp | `asiAlgo_QuickHull2d<T>::operator()` | 2D convex hull | BSD-3 | OCC | none |
| asiAlgo_RelievePointCloud.h/.cpp | `operator()(pc, tol)` (cpp:171), `operator()(axes, tol)` (197), `relieve::filterPoint` | greedy minimum-distance thinning with a cell filter (a point is kept iff no kept point within tol) | BSD-3 | OCC | medium (covering thinning, certified sampling bounds) |
| asiAlgo_ReorientNorms.h/.cpp | `Perform` (cpp:51-77) | stub: the reorientation loop is commented out | BSD-3 | OCC | none |

#### A.3 `AS:asiAlgo/discr` (AS's own boundary discretiser)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo_DiscrBuilder.h/.cpp | `discr::Builder::Tessellate` (cpp:87), `DiscretiseWire` (384), `DiscretiseEdge` (516, 626), `IsSignificant` (861), `FixFaceWires` (893), `GetMinSizeForFace` (1021); 24 status bits (h) | discretises 3D edges, pcurves and wires of every face (same-parameter re-checks, wire reordering); no face triangulation | BSD-3 (Quaoar 2022) | OCC | low (ReShape uses BRepMesh + `BRepTopAdaptor_FClass2d`) |
| asiAlgo_DiscrTessellateCurve.h/.cpp | `TessellateCurve::ApproximateCurveByPolyline` (cpp:148-462), `AddPointsToPolyline` (68), `Perform` (469), `IsSegmentValid` (551), `CheckDeflection2d` (678) | adaptive polyline: uniform abscissa start, then bisection until max size, mid-chord deflection and turning angle hold | BSD-3 | OCC | low |
| asiAlgo_DiscrClassifier2d.h/.cpp | `Classifier2d` (cpp:248, 333), `ClassifierRow::Locate` (101), `Locate` (482), `IsOut` (522) | row-banded crossing-number point classifier with ON status | BSD-3 | OCC | low (= FClass2d role) |
| asiAlgo_DiscrModel.h/.cpp | `discr::Model` (Init/Remove/Dump) | container of discrete vertices/edges/faces | BSD-3 | OCC | none |
| asiAlgo_DiscrFace.h/.cpp, asiAlgo_DiscrWire.h/.cpp, asiAlgo_DiscrEdge.h/.cpp, asiAlgo_DiscrVertex.h, asiAlgo_DiscrFaceNode.h/.cpp | `Face`, `Wire`, `Edge`, `Vertex`, `FaceNode` | discrete topology entities | BSD-3 | OCC | none |
| asiAlgo_DiscrCurve.h/.cpp, asiAlgo_DiscrCurve2d.h/.cpp, asiAlgo_DiscrCurveAdaptor.h/.cpp | `Curve`, `Curve2d`, `CurveAdaptor` | polyline curves and adaptor | BSD-3 | OCC | none |
| asiAlgo_DiscrSeg.h, asiAlgo_DiscrSeg2d.h, asiAlgo_DiscrEdgeSeg2d.h, asiAlgo_DiscrPolySeg2d.h/.cpp, asiAlgo_DiscrPolyEdgeSeg2d.h/.cpp, asiAlgo_DiscrSegAddress.h, asiAlgo_DiscrSegOnFace.h | segment types and addresses | 2D/3D segment bookkeeping for the classifier | BSD-3 | OCC | none |
| asiAlgo_DiscrBgrMesh.h, asiAlgo_DiscrBgrNode.h, asiAlgo_DiscrBgrTriangle.h, asiAlgo_DiscrVectorOfBgrNode.h | "background mesh" containers | unused-by-builder containers attached to faces | BSD-3 | OCC | none |
| asiAlgo_DiscrParams.h/.cpp, asiAlgo_DiscrMetrics.h, asiAlgo_DiscrLocation.h, asiAlgo_DiscrPolParameter.h, asiAlgo_DiscrSequenceOfPointer.h | `Params::Update`, `Metrics`, `Location` enum, `PolParameter` | parameters and small types | BSD-3 | OCC | none |

#### A.4 `AS:asiAlgo/collision`

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo_CollideUtils.h/.cpp | `collide::Utils::IsOutBBox` (cpp:45, 62), `SqDistPntTri` (80, 152), `SqDistLineLine` (163), `IntersectLineTri` (217), `IntersectTriTri` (251-350) | AABB and triangle primitives; tri-tri via plane-plane line (`IntAna_QuadQuadGeo`) and interval overlap | BSD-3 (Quaoar 2024) | OCC | medium (reference only; tolerance defects) |
| asiAlgo_IntersectMeshMesh.h/.cpp | `collide::IntersectMeshMesh::Perform` (cpp:148), `intersectLeaves` (99) | dual-BVH traversal (`asiAlgo_BVHIterator2`), leaf pairs tested in parallel (OpenMP), sorted pairs | BSD-3 (Quaoar 2024) | OCC, OpenMP | medium |

#### A.5 `AS:asiAlgo/auxiliary` (BVH, queries, fields, sampling)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo_BVHFacets.h/.cpp | `asiAlgo_BVHFacets` (`BVH_PrimitiveSet<double,3>`): `init` x4 (cpp:354, 391, 417, 464), `addFace` (550), `addTriangulation` (561-622), `Box`, `Center`, `Swap`, `Dump` | facet primitive set for OCCT BVH (binned SAH, 32 bins, leaf 5, depth 32: cpp:361-364) | BSD-3 | OCC (BVH), ActData, Mobius | medium (needle handling differs by input path) |
| asiAlgo_BVHAlgo.h/.cpp | `projectPointTriangle` (cpp:83-149, Ericson), `intersectTriangle` (205-240), `rayMeshHitCount` (245-352), `squaredDistanceToBox` (356), `squaredDistanceToTriangle` (376-443), `squaredDistanceToMesh` (447-557) | point/segment/triangle distances, ray tests, ordered BVH nearest-distance traversal | BSD-3 header; traversal and tests resemble OCCT BVH tools (LGPL, inferred) | OCC | medium (equivalent to `RS:mesh/spatial.py`) |
| asiAlgo_BVHBuilderType.h | `asiAlgo_BVHBuilderType` {Binned, Linear} | builder choice | BSD-3 | - | none |
| asiAlgo_BVHIterator.h/.cpp | `asiAlgo_BVHIterator` (Next, BlockLeft/Right) | stack traversal with external pruning, left-first | BSD-3 | OCC | low |
| asiAlgo_BVHIterator2.h/.cpp | `asiAlgo_BVHIterator2` | simultaneous traversal of two BVHs | BSD-3 | OCC | low |
| asiAlgo_ProjectPointOnMesh.h/.cpp | `Perform(P)` (cpp:149-205), `IntersectLeaves` (132), `ProjectionInfoMesh::UpdateValues` (77-103) | exact nearest point on facets; returns all tied facets (within 1e-7 mm) | BSD-3 | OCC | medium |
| asiAlgo_HitFacet.h/.cpp | `operator()` ray hits (cpp:66, 86, 227), `isIntersected` (Moller-Trumbore, 604-648), `FindNear` thick ray (691-735), `testNear` (760-856) | ray / thick-ray picking on facets | BSD-3 | OCC | low |
| asiAlgo_HitFace.h/.cpp | `asiAlgo_HitFace` (cached `IntCurvesFace_Intersector` per face) | exact ray-face hits | BSD-3 | OCC | low |
| asiAlgo_IntersectBoxMesh.h/.cpp | `asiAlgo_IntersectBoxMesh` | triangle-box SAT (Akenine-Moller 2001) over BVH | BSD-3 | OCC | low |
| asiAlgo_ResampleADF.h/.cpp | `Perform(step)` | resample an SVO-based ADF on a uniform grid | BSD-3 | OCC, Mobius | none |
| asiAlgo_BoundaryDistanceField.h/.cpp | `asiAlgo_BoundaryDistanceField::Build`, split task (cpp:46-380) | ADF variant that also splits voxels crossing the mesh (box-mesh test) | BSD-3 | OCC, Mobius, OpenMP | low |
| asiAlgo_UniformGrid.h | `asiAlgo_UniformGrid<T>` | 3D scalar array | BSD-3 | OCC | none |
| asiAlgo_FaceGrid.h | `asiAlgo_FaceGrid` | UV grid samples of a face | BSD-3 | OCC | none |
| asiAlgo_SampleFace.h/.cpp | `Perform(numBinsU, numBinsV, withPoints, withNorms)` (cpp:248), `Wire2Polygon` (124); PMC precise / Haines / discrete | uniform UV-grid sampling with point classification (ML features) | BSD-3 | OCC | low |
| asiAlgo_AttrFaceUniformGrid.h | `asiAlgo_AttrFaceUniformGrid` | AAG attribute holding a face grid | BSD-3 | OCC | none |

#### A.6 `AS:asiEngine`

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiEngine_Triangulation.h/.cpp | `CreateTriangulation`, `Import` (cpp:86: STL via `RWStl::ReadFile`, PLY/OBJ via Mobius), `BuildBVH` (168), highlight helpers | data-model API for the Mobius mesh | BSD-3 | OCC, ActData, Mobius | none |
| asiEngine_Tessellation.h/.cpp | `CreateTessellation`, normals nodes | data-model API for tessellations | BSD-3 | ActData | none |
| asiEngine_Octree.h/.cpp | octree node API | data-model API for SVO/ADF | BSD-3 | ActData, Mobius | none |
| func/asiEngine_BuildOctreeFunc.h/.cpp | `execute` (cpp:86) | tree function: build ADF (BVH, domain, min/max cell, precision, uniform, rays, CSG operands) | BSD-3 | ActData, Mobius | none |

#### A.7 `AS:cmdMobius`

| file | commands (cmdMobius.cpp line) | what they do | licence | deps | relevance |
|---|---|---|---|---|---|
| cmdMobius.cpp/.h | `poly-init` (475: merge part facets to a Mobius mesh, planar-domain SurfAdapter), `poly-compute-norms` (524), `poly-flip-edges` (575: `FlipEdges(1 deg, 5 deg)`), `poly-find-adjacent` (681), `poly-grow-region` (763: criterion-free), `poly-count-ccomps` (822), `poly-find-boundary` (848), `poly-refine-midpoints` (915), `poly-refine-midedges` (1041), `poly-collapse-edge` (1201), `poly-collapse-edges` (1281: length < maxlen, one pass), `poly-smooth` (1379), `poly-refine-inc` (1427-1678: planar domain only, midedge x4 + flips + midpoint + flips + smooth), `poly-check` (1682: max length, area, scaled Jacobian), `poly-split-edge` (1727), `poly-split-boundary` (1799), `poly-find-domain-edges` (1876), `poly-check-domain-inter` (1958), `poly-check-inter` (2058: UV edge crossings), `poly-make-plane` (2099), `poly-orient` (2167: OBB placement), `poly-intersect-meshes` (2228: `IntersectMeshMesh`), plus 2D polygon / NFP commands (2334-3168: decimate/decompose polygon, convex/decomp NFP, collide polygons) | Tcl front-ends showing how the poly operators are chained | BSD-3 | all | low (usage evidence only); NFP commands none |
| cmdMobius_Mesh.cpp/.h | `cmdMobius_Mesh` Tcl variable | mesh variable wrapper | BSD-3 | Mobius | none |

#### A.8 `MOB:poly` (Mobius mesh library)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| poly_Mesh.h (2958 lines) | `poly_MeshUtils` (ComputeCenter/Normal/Area/PyramidProps); `poly_Mesh<Traits>`: `ExtractRegion` (245), `Merge` (333), `GrowRegion` (367, 402), `ComputeCComponents` (422), `ComputeProps` (629), `RefineByMidpoint` (689), `RefineByMidedges` (742-929), `GetOppositeVertex` (945), `ComputeScaledJacobian` (1039, 1078), `ComputeMaxLen`, `IsDegenerated` (1133-1211), `Subdivide` (1218, non-conformal), `ComputeEdges` (1263-1341), `FindAdjacentByEdges` (1423, "DO NOT USE"), `FindAdjacent` x3 (1470, 1496, 1576), `FindAdjacentByVertices` (1596), `CanFlip` (1629-1798), `FlipEdge` (1812), `FlipEdges` (1873), `FindEdge` (1896, linear), `FindBoundaryEdges` (1958), `FindDomainEdges` (1992), `FindVertex` (2030), `CollapseEdge` (2067-2292), `SplitEdge` (2297-2448), `Smooth` (2454-2543), element access/add/remove (2551-2823), iterators (2828-2905), `updateLink` (2910) | handle-based triangle mesh with CAD face back-references and local edit operators | BSD-3 (Slyadnev) | Mobius core | medium (reference for local refinement; operators not portable as is) |
| poly_Mesh.cpp | `AreSelfIntersecting` x3 (211, 256, 282), `ComputePyramidProps` (132), `ComputeNormal` (105) | UV-domain edge crossing check via `occ::Intf_InterferencePolygon2d`; volume/inertia by Gauss points | BSD-3 file, links embedded OCC (LGPL) | Mobius core/occ (LGPL) | low |
| poly_Jacobian.h/.cpp | `poly_Jacobian::Compute` (cpp:38-111) | per-corner Jacobian of a triangle mapped to 2D; scaled Jacobian `2 det / (sqrt3 max(LiLj))` | BSD-3 | Mobius core | low (ReShape's aspect metric is equivalent for its use) |
| poly_Edge.h/.cpp, poly_Vertex.h/.cpp, poly_Triangle.h, poly_Quad.h/.cpp, poly_Handles.h, poly_Flag.h, poly_Traits.h | element and handle types (vertex keeps `unordered_set` of triangle refs; triangle keeps 3 vertex + 3 edge handles, flags, face ref, traits) | mesh entities | BSD-3 | Mobius core | none |
| poly_SurfAdapter.h | `poly_SurfAdapter::InvertPoint(tag, xyz, uv)` | link of a mesh domain to its CAD surface | BSD-3 | Mobius core | none |
| poly_ReadSTL.h/.cpp | `poly_ReadSTL::Perform`, `NodeMerger` (cpp:83-139) | STL reader with tolerance node merge through a hash with at most 1024 values (`core::hasher::HashCode(tmp, 1024)`, core.cpp:304-319) | BSD-3 | Mobius core | none (AS itself uses `RWStl`); see B9 |
| poly_ReadOBJ.h/.cpp, poly_ReadPLY.h/.cpp | readers (no merge; quads kept) | OBJ / PLY input | BSD-3 | Mobius core | none |
| poly.h, CMakeLists.txt | export macros / build | - | BSD-3 / none | - | none |
| bvh/poly_BVHNode.h/.cpp, bvh/poly_HitInfo.h | `poly_BVHNode` (stub: no builder), `poly_HitInfo` | placeholders | BSD-3 | Mobius core | none |
| fields/poly_AdaptiveDistanceField.h/.cpp | `poly_VoxelSplitTask::execute` (cpp:105-315), `poly_AdaptiveDistanceField::Build` (373), `Eval` (432) | Frisken-style ADF on an SVO (27 probes, split while mid-point linear interpolation error > precision; OpenMP over children) | BSD-3 | Mobius core, OpenMP | low |
| fields/poly_SVO.h/.cpp | `poly_SVO` (Split, Eval trilinear, cpp:322) | sparse voxel octree node with 8 corner scalars | BSD-3 | Mobius core | low |
| fields/poly_BaseDistanceField.h/.cpp, poly_RealFunc.h, poly_DistanceFunc.h/.cpp | base classes; `Mode_Signed/Unsigned` | function/field interfaces | BSD-3 | Mobius core | none |
| fields/poly_BooleanFunc.h, poly_UnionFunc, poly_CommonFunc, poly_DifferenceFunc (.h/.cpp) | min / max / max(l, -r) | SDF Booleans | BSD-3 | Mobius core | none |
| fields/poly_MarchingCubes.h/.cpp, poly_GridTessellator.h/.cpp, poly_Tessellator.h/.cpp, poly_ScalarMembership.h | classic Lorensen MC on a uniform grid | isosurface extraction | BSD-3 | Mobius core | none |
| grid/poly_Quadtree.h/.cpp | `poly_Quadtree` | 2D quadtree with corner scalars | BSD-3 | Mobius core | none |

---

### B. Deep dives (high and medium items)

#### B1. Point-to-mesh distance and its acceleration (BVHFacets, BVHAlgo, ProjectPointOnMesh, BVHIterator, MeshDistanceFunc) vs `RS:mesh/spatial.py`, `RS:validation/field.py`

**AS implementation.**
- Primitive set: `asiAlgo_BVHFacets` stores each facet's three nodes, a unit normal and a face index; OCCT `BVH_BinnedBuilder<double,3,32>(5, 32)` (SAH over 32 bins, leaf size 5, max depth 32) or `BVH_LinearBuilder` (`BVHFacets.cpp:361-364`).
- Degenerate facets: two different rules by input path. From `Poly_Triangulation`/B-Rep (`addTriangulation`, cpp:599-616) only facets with height `< 1e-12 x longest side` are skipped (relative; the comment says absolute thresholds were removed so the BVH has no holes). From a Mobius mesh (`init(t_mesh)`, cpp:517-535) the old absolute rules remain: a side with `|P1-P0|^2 < 1e-8` or `|P2-P0|^2 < 1e-8` (side < 1e-4 mm), or `|unit(P0P1) x unit(P0P2)|^2 < 1e-8` (angle at P0 < 1e-4 rad = 0.0057 deg) drops the facet. On a CAD-exported mesh with needle fans this leaves holes in every query built from a Mobius mesh (e.g. `asiAlgo_CheckDeviations` via `asiAlgo_MeshMerge` Mode_MobiusMesh).
- Closest point: `projectPointTriangle` (`BVHAlgo.cpp:83-149`) is Ericson 5.1.5 with an explicit guard: when `|va+vb+vc| < 1e-300` (no inside) the closest of the three segment projections is taken (133-146). `squaredDistanceToTriangle` (376-443) is a second Voronoi-region implementation with **no** zero-denominator guard in the general case (440-442); it relies on degenerate facets having been dropped.
- Nearest-distance query `squaredDistanceToMesh` (447-557): ordered depth-first traversal, nearer child first, the farther pushed with its box distance; popped entries whose box distance exceeds the current best are discarded (499-507, 544-552). Exact; complexity ~O(log n) for well-shaped meshes.
- `asiAlgo_ProjectPointOnMesh::Perform` (149-205): seeds the bound from 7 facets chosen by **index** spread (`0, n/6, ..., n-1`, cpp:163), then left-first traversal blocking children whose box, grown by the current distance (a cube test, `isOut`, cpp:189-196), excludes the point. Exact, returns *all* facets within `1e-7` mm (squared 1e-14) of the minimum (`UpdateValues`, 77-103), so callers can tell that the foot lies on a shared edge/vertex. The tie branch overwrites the stored distance with the latest tied value (94-95), letting the minimum drift by up to the tie tolerance per tie (negligible).
- Signed distance (`asiAlgo_MeshDistanceFunc::Eval`, cpp:167-219): unsigned distance by `squaredDistanceToMesh`; sign by up to `numRays` random rays (`asiAlgo_BullardRNG`, seed 128, h:128), each ray's hit parity votes, early exit when a majority exceeds `ceil(n/2)`. `rayMeshHitCount` (245-352) counts every Moller-type hit without de-duplicating hits on shared edges/vertices, and `intersectTriangle` rejects `|N.D| < 1e-7` with **unnormalised** `N` (|N| = 2 x area, cpp:214-221), so triangles of area below ~5e-8 mm^2 are invisible to rays (inferred from code). Voting compensates for single-ray errors; on open meshes parity is meaningless.

**ReShape implementation.** `RS:mesh/spatial.py`:
- `closest_points_on_triangles` (38-82): vectorised Ericson; slivers detected relatively (`|ab x ac|^2 <= 1e-24 |ab|^2 |ac|^2`, line 71) or by non-finite results, then the best of the three segment projections (73-81). No triangle is ever dropped.
- `TriangleIndex` (92-226): kd-tree on centroids for 4 seed triangles per point (139, 148), exact seed distance as upper bound `d_ub` inflated by `1e-9` relative (154), R-tree (libspatialindex, bulk loaded, 110-116) box query `P +- d_ub` (155), exact minimum over candidates plus seeds (159-168), batched 2048 points (26, 143). `within` (171-204) for bounded queries. The kd-tree-only method is kept but not default because its candidate radius `d_ub + r_max` explodes on needles (module docstring 4-8).
- `signed_distance_to_mesh` (`RS:validation/field.py:92-111`): sign = side of the **nearest triangle's** face normal at the foot.

**Comparison (read).**
- Exactness: both exact. ReShape's seeds are spatially local (kd-tree), AS's `ProjectPointOnMesh` seeds are index-spread (looser first bound), `squaredDistanceToMesh` starts unbounded; all converge to the same minimum.
- Robustness on anisotropic CAD meshes: ReShape keeps needles and degenerate triangles and handles them as segments (spatial.py:70-81); AS drops them on the Mobius-mesh path (BVHFacets.cpp:517-535). Concrete advantage ReShape.
- Tie information: AS returns the tied facet set; ReShape returns one triangle (first minimum, spatial.py:163-168). The tie set is what a correct sign needs (see below).
- Sign: both "nearest facet normal" (ReShape; AS's `asiAlgo_CheckDeviations` does the same, `re/asiAlgo_CheckDeviations.cpp` normal test) are wrong for points whose foot is on an edge or vertex shared by facets with different normals (outside a concave or convex corner, any facet adjacent to the foot can be chosen). AS's DDF path uses ray voting (robust on closed meshes, costly, invalid on open meshes). The standard exact fix is the angle-weighted pseudonormal of the closest feature (Baerentzen and Aanaes 2005), which neither side implements. In ReShape the sign is used only for the display field (`field.py:139`); `RS:recon/reconstruct.py:182` takes `abs`. Low impact.
- Speed: undecided. AS is compiled, per point, SAH BVH; ReShape is batched numpy + R-tree. Both use AABBs, so a long diagonal needle inflates the candidate set equally (AS: large leaf boxes; ReShape: large R-tree boxes). Targeted test: 1e5 query points against a 2e5-triangle CAD-exported STL with needle fans; record mean R-tree candidates per point and seconds; if candidates per point exceed ~50, index needle triangles by several sub-boxes along their long edge (Ernst and Greiner style split clipping; not in AS).

**Licence/integration.** BSD-3 headers; the traversal and tests are textbook and resemble OCCT BVH tools (LGPL), so re-implement from Ericson/Baerentzen if needed. ReShape needs nothing from here except (optionally) returning the tie set to support a pseudonormal sign (candidate C6).

#### B2. Measured tessellation deflection (`asiAlgo_MeshCheckDeviation`) vs ReShape's assumed deflection

**AS implementation** (`MeshCheckDeviation.cpp`):
- `Perform` (100-133): per face (TBB parallel when available), `tiny = 1e-9 x box diagonal` (117-122).
- `Measure` (162-254): for each triangle with UV nodes, skip if two nodes coincide within `tiny` (199-206); compare `S(u_c, v_c)` with the 3D centroid `P_c` where `(u_c, v_c)` is the UV centroid (208-211), and `S(uv_mid)` with each 3D mid-edge (213-219). For each non-degenerated edge with `Poly_PolygonOnTriangulation` parameters, compare `C((t_k + t_k+1)/2)` with the chord midpoint (223-247). Returns the maximum; `-1` when a face has no triangulation/UV/surface or throws.
- Mathematics: for any point `X` on the surface, `|S(uv) - P| >= dist(P, S)`, so each sample is an upper bound of that mid-point's distance to the surface (sampled, not a bound between samples).

**ReShape counterpart.** `RS:kernel/tessellate.py` (55-167) calls `BRepMesh_IncrementalMesh(copy, lin, False, ang, parallel)` and records the *requested* deflection. Consumers then treat it as a guarantee:
- `RS:kernel/sampling.py:tessellation_points` (94-116) docstring: "each point is within `deflection_mm` of its face".
- `RS:recon/reconstruct.py:mesh_distance` (168-182) adds `deflection_mm` to the measured point-to-mesh maximum as an upper bound of the face-to-mesh distance.
- `RS:kernel/arrangement.py:check_against_mesh` (250-283) tessellates at `0.5 tol` (266) and allows `DEVIATION_TOL x tol + defl` (278, 281).
- Fallback angles are relaxed when a face has no triangulation (`ANGULAR_FALLBACKS_RAD`, tessellate.py:52, 70-94); the linear deflection is never relaxed, but nothing verifies that BRepMesh met it on every face.

**Comparison (read).** OCCT controls the deflection at its own control points during meshing; whether it can be exceeded on ReShape's inputs (B-spline faces at angular fallbacks, faces limited by minimum size) is undecided from reading. AS measures it independently; ReShape assumes it. If a face exceeds the requested deflection, ReShape's `mesh_distance` and `check_against_mesh` bounds are optimistic, i.e. a validity check would be weaker than stated.

**Advantages / limitations.** AS's measure is cheap (4 surface evaluations per triangle plus one curve evaluation per edge segment) and uses only data BRepMesh already stores (UV nodes, polygon parameters). It is sampled (centroid + mid-edges), like OCCT's own control, so it is evidence, not proof, between samples. It does not cover the trimmed boundary beyond the edge polygons.

**Licence.** BSD-3 (Slyadnev 2026); simple enough to re-implement directly.

**Integration.** In `RS:kernel/tessellate.py` (the only OCC module involved): add `face_deflection_mm` (per face, measured) to `FaceMesh`, computed from `tri.UVNode(k)`, `BRep_Tool.Surface(face).Value(u, v)` (respecting location) and `BRep_Tool.PolygonOnTriangulation(edge, tri, loc).Parameters()` with `BRepAdaptor_Curve`. Consumers use `max(requested, measured)` in their bounds. Planar faces can skip the triangle-interior samples (their interior chords lie on the plane) but not the edge polygons. Effort 4-6 h; risk low (bounds only become more conservative; borderline cases may flip to fail, which is the honest outcome). Candidate C1.

#### B3. Tessellation topology check (`asiAlgo_MeshCheckTopology`) vs `RS:kernel/tessellate.py` weld

**AS** (`MeshCheckTopology.cpp:74-251`): for every edge shared by two faces, the two `PolygonOnTriangulation` must have equal node counts ("asynchronous edge" otherwise, 119-123) and matching 3D nodes within the edge tolerance ("cross-face error", 126-147); per face, free links not lying on the face boundary polygons (219-237), triangles with 3D area `< 1e-14` or UV area `< 1e-18` (200-217), unused nodes (241-249).

**ReShape** welds nodes by exact coordinate equality (`np.unique(..., axis=0)`, tessellate.py:157-159) on the premise that BRepMesh builds shared edge nodes once (module docstring 7-8). It does not check the premise. A crack (asynchronous polygons) would leave boundary edges inside the welded `FaceMesh`; `RS:edit/refit.py:region_mesh` (54-64) and `fit_bspline` (133-153, tube detection by boundary loops) would then see a false boundary.

**Comparison (partly read):** AS checks, ReShape assumes. Whether cracks occur on ReShape inputs is undecided; a cheap equivalent in ReShape is to count welded-mesh boundary edges per face pair against the B-Rep free edges.

**Licence.** Header BSD-3, code structure matches OCCT `MeshTest_CheckTopology` (LGPL, inferred): re-implement the idea only. Integration: 1-2 h inside the C1 work (report, do not repair). Risk low.

#### B4. Triangle-triangle self-intersection (`asiAlgo_MeshCheckInter`, `collision/*`) vs ReShape (no mesh-level check)

**AS `MeshCheckInter`** (`MeshCheckInter.cpp`):
- Candidates: `NCollection_UBTree` of triangle AABBs enlarged by `Precision::Confusion()` (160-174), one query per triangle, pairs with `j > i` (87-93).
- Test (`TriangleIntersection`, 180-385, Moller 1997): signed distances of each triangle's vertices to the other's plane, snapped to 0 below `TOLERANCE_PLANARITY = 1e-4` (absolute, 212-219, 278-282); separated if all three on one side (318-323); coplanar case: edge-edge crossing with tolerance and containment (367-376); shared-edge case (both triangles have all vertices on one side or on the plane) treated as non-intersecting (325-334, 302-303); otherwise intervals on the plane-plane line must overlap by more than `TOLERANCE = 1e-7` (305-313). Degenerate triangles (normal length `< 1e-7`) are skipped (284-288, 399-400).
- Limitations: absolute tolerances (scale-dependent: a mesh in metres is judged at 1e-4 m planarity); adjacency is excluded geometrically, not by vertex indices; degenerate triangles are never reported; one result list, diagnostics printed to stdout.

**AS `collide::IntersectMeshMesh`** (`IntersectMeshMesh.cpp:148-308`): dual-BVH traversal collecting leaf-leaf candidates, OpenMP evaluation, sorted results; `Utils::IntersectTriTri` (`CollideUtils.cpp:251-350`) computes the plane-plane line with `IntAna_QuadQuadGeo` and overlaps the two triangles' intervals on it (`IntersectLineTri` via line-line distances with a 0.01 rad parallel tolerance, 217-247). Defects from the code: `tol = max(1e-7 x min(l1, l2), 1e-13)` where `l1, l2` are **squared** lengths (257-263), so the tolerance has units of mm^2 used as mm; the parallel-plane branch tests `distance > tol` without `Abs` (319-321); the coplanar branch only tests vertex-in-triangle, so two coplanar triangles crossing like a star (no vertex inside the other) are missed (323-347).

**ReShape.** No triangle-level self-intersection check exists (`grep` over `RS:` finds none). Input STLs are checked for watertightness and winding (`RS:mesh/stl.py:138-142`) only. The S4 rule (`RS:validation/selfint.py`, frozen v3) is B-Rep-based and `RS:recon/reconstruct.py:solid_checks` reports it as **inconclusive above `MAX_S4_FACES = 2000` faces** (245, 266-272), which is the usual case for the faceted fallback solid of a curved mesh (`RS:kernel/facets.py:faceted_solid`, one planar face per non-coplanar triangle). For a faceted solid the B-Rep *is* the triangle set, so a triangle-triangle test is an exact S4 for it.

**Comparison (read).** AS has two working but tolerance-fragile implementations; ReShape has a gap. Concrete benefit for ReShape: (1) a diagnostic on input meshes (a self-intersecting STL guarantees a self-intersecting faceted fallback); (2) verified S4 witnesses for faceted solids that are now `inconclusive`.

**Licence.** BSD-3 headers; the Moller test is a published algorithm (re-implement from the paper with index-based adjacency and relative tolerances, avoiding both sets of AS tolerance defects).

**Integration.** New `RS:mesh/selfint.py` (<= 300 lines): candidate pairs from an R-tree (`intersection_v` on triangle boxes, as `spatial.py` already does) or sort-and-sweep; exclude pairs by shared vertex **indices**; vectorised Moller interval test with tolerance scaled by local edge length; pairs sharing one vertex: test the two opposite edges against the other triangle (segment-triangle) excluding the shared vertex; pairs sharing an edge: intersect only when coplanar and folded back (opposite normals). Call it (a) in Mode 1/2 read as an `Issue` and (b) in `solid_checks` for faceted solids above `MAX_S4_FACES`, where a verified witness gives `fail`; a `clear` verdict must not be emitted until a study validates a rule (the S4 rule is frozen: `RS:validation/selfint.py:43-46`). Effort 8-12 h; risk medium (false positives at shared vertices/edges are the classic failure; the index-based exclusion addresses them). Candidate C2.

#### B5. Mobius `poly_Mesh`: data structure, local operators, retopology vs ReShape

**Data structure (read).** Vectors of vertices, edges, triangles, quads with deletion flags and no compaction; each vertex holds an `unordered_set` of triangle handles; `__links` is an `unordered_map<edge, vector<triangle>>` built by `ComputeEdges` (1263-1341, nested hash maps keyed by sorted vertex indices). Every triangle carries a CAD face reference (`iFaceRef`), so operators can respect B-Rep face domains.
ReShape: immutable numpy arrays; `RS:recon/meshgraph.py:build_edge_table` (61-92) builds the unique-edge table with `np.unique`, keeps only edges with exactly two triangles (72: boundary and non-manifold edges are excluded from adjacency, which is conservative), dihedral via `arctan2(|n0 x n1|, n0.n1)` (77-80, accurate near 0), convexity sign, aspect; `RS:recon/meshctx.py:MeshCtx` (19-84) adds a CSR triangle adjacency (27-30). ReShape cannot edit topology locally; it never needs to (see below).

**Operators (read, with defects found).**
- `RefineByMidpoint` (689-727): 1 -> 3 split at the centroid; edges/links not updated; repeated use produces needle fans. `Subdivide` (1218-1259): 1 -> 4, non-conformal (documented).
- `RefineByMidedges` (742-929): red 1 -> 4 split of the target, green 1 -> 2 split of each neighbour across a split edge, orientation by comparing each new triangle's normal with the old one (861-885), link bookkeeping (887-926). Conformal. Cost: `FindEdge` is a linear scan over all edges (1896-1906), called 3x per refined triangle (763-765) and 2x per neighbour via `updateLink(FindEdge(...))` (894-895): a pass over the mesh is O(T x E). No closure rule (Rivara longest-edge): a neighbour bisected twice degrades.
- `CanFlip`/`FlipEdge` (1629-1867): flip if the two normals differ by at most `normDevRad` (default 1 deg), the minimum scaled Jacobian does not decrease, and a "wing" (convexity) test passes; `planeDevRad` is unused (`(void) planeDevRad`, 1644). No Delaunay criterion. After a flip, the flipped edge keeps its old vertices in `__edges` and the four rim edges keep links to deleted triangles; `CanFlip` then refuses them through the `IsDeleted` guard (1684-1685), so `FlipEdges` (1873-1891) flips an independent set per pass and clears all links at the end.
- `CollapseEdge` (2067-2292): new vertex at the edge midpoint (no quadric error metric); refuses border edges, multi-face neighbourhoods and out-of-domain neighbours (2155-2196); degeneracy test of modified triangles with `IsDegenerated(prec)` where `prec` is compared with **squared** lengths (1144-1184; the Tcl command passes 0.01, i.e. 0.1 mm sides). **No fold-over (normal inversion) test**, so a collapse can invert neighbours. The new shared edge is not registered in `__links`, so later `CountTriangles` on it returns 0 and further collapses nearby are refused; `poly-collapse-edges` runs one pass with recomputation commented out (`cmdMobius.cpp:1345`): order-dependent results.
- `SplitEdge` (2297-2448): midpoint split of the edge's triangles, orientation via normal test. **Bug:** the "do not touch corners" loop runs twice on `e.hVertices[0]` (2311-2323, `k` unused), so the second vertex is never checked.
- `Smooth` (2454-2543): Gauss-Seidel uniform Laplacian over interior vertices of one face domain (domain-boundary vertices fixed via `FindAdjacent` 1497-1569); **no reprojection** to the CAD surface, so it is shape-preserving only on planar domains; optional UV self-intersection check through `poly_SurfAdapter` (`poly_Mesh.cpp:211-295`, O(n_inner x n_bnd) segment pairs via LGPL `Intf_InterferencePolygon2d`) with whole-domain revert.
- `GrowRegion`/`ComputeCComponents` (367-455): flood fill over **vertex** adjacency (`FindAdjacentByVertices`, 1596-1605): two regions touching at one vertex become one component.
- Accessors: `GetVertex/GetEdge/GetTriangle/RemoveEdge/RemoveTriangle` test `idx > size` instead of `>=` (2555, 2569, 2592, 2606, 2699, 2761): off-by-one bound checks.
- `poly_Jacobian::Compute` (`poly_Jacobian.cpp:38-111`): maps the triangle to 2D, `J_det_n = 2 det / (sqrt3 max(L_i L_j))` (1 for equilateral); returns false (J = 0) for degenerate triangles.
- How AS uses them: `poly-refine-inc` (`cmdMobius.cpp:1427-1678`) works **only on planar CAD faces** (`ComposePlanarDomain`, 236-254, used at 1442): 4 rounds of midedge refinement + flips, midpoint refinement, flips, smoothing (1 then 10 iterations) with UV intersection checks. It is FE-style remeshing of planar faces, not retopology of scanned or curved meshes.

**ReShape counterpart.** `RS:edit/refit.py:subdivided` (76-104): global conforming 1 -> 4 midpoint subdivision (vectorised via unique edges), applied only when the median aspect is at least `ASPECT_GATE = 6` (88), while any edge exceeds `share x diagonal`, at most 4 rounds, and **no round when `4 x len(T) > MAX_SUBDIVIDED = 60 000` (92)**. Consequence (read): a region with more than 15 000 triangles is never subdivided, even when a few long facets leave a refit unconstrained between their ends (the failure documented in its own docstring: 0.18 mm between corners on an ellipse prism, 82-87). Merge-Faces regions tessellated at `0.1 tol` (`region_tessellation`, 107-109) easily exceed 15 000 triangles.

**Comparison and verdict.**
- ReShape has no remeshing and should not adopt AS's: in Mode 1 the vertices are the measured data judged at 0.10 mm; smoothing or collapsing moves or deletes data, and AS's smoothing/collapse lack reprojection and fold-over guards. No AS operator is portable as is (prototype defects above).
- The one transferable idea is **local conforming refinement** (red on long-edge triangles, green on neighbours) applied only to edges longer than the limit, which removes the 15 000-triangle cliff of `subdivided`. Implement vectorised in numpy (per triangle, the pattern of split edges 0/1/2/3 selects a template: keep / bisect / 3 triangles / 4 triangles, orientation preserved by construction), not by porting the C++ (which is O(T x E)). Effort 3-5 h in `RS:edit/refit.py`; risk low. Candidate C4.
- Triangle quality metric: ReShape's `triangle_aspect` (`meshgraph.py:45-58`, longest edge^2 / (2 area)) carries the same information as the scaled Jacobian for gating purposes. No change.

#### B6. Segmentation and curvature: AS (interactive) vs ReShape (automatic)

**AS (read, plus usage).** Within scope, segmentation primitives are `GrowRegion` (criterion-free flood fill over vertex adjacency), `ComputeCComponents`, `FindBoundaryEdges`/`FindDomainEdges` (face-ID boundaries, 1958-2020) and `poly-grow-region` (`cmdMobius.cpp:763`), which grows from a picked facet with no geometric criterion. AS's reverse-engineering workflow is interactive: the user defines contours on the mesh (cmdRE `re-define-contour`, `re-contour-to-wire`, `re-build-patches`; curves pulled onto the mesh by `asiAlgo_MeshProjectLine`, recursive midpoint projection, `MeshProjectLine.cpp:52-142`), then patches are filled and approximated. There is **no mesh curvature estimator** in `asiAlgo/mesh`, `asiAlgo/points` or `MOB:poly` (only the OCCT 6.2 port mentions curvature), and no dihedral-angle classifier on meshes (AS's dihedral logic lives on the B-Rep AAG).

**ReShape (read).**
- Edge classification: `RS:recon/edges.py:classify_ta` (70+) with rules R0-R4 (`TAParams` 26-41: coplanar facets merged at 0.25 deg with a drift check 80-97, strips of parallel creases, theta/2 tangent signature, Gauss-map circle, isotropic patch statistics).
- Crease confirmation: `RS:recon/creases.py` (84-107): candidate sharp edges below 60 deg must show turning on both sides (`_spread`, 60-81) and an implicit quadric fitted by SVD to the edge's 2-ring (`_quadric_distance`, 39-57: uniqueness `sv[-2] > 1e-6 sv[0]`, regular gradient on the edge, first-order geometric distance `|D p| / |grad|`) within the fit tolerance; this is ReShape's local curvature model.
- Topology proposal: `RS:recon/topology.py` (Dijkstra gap closure over cost `length x (1 - strength)` limited to 4 local edge lengths, 98-147; iterative pruning of dangling chains, 154-168).
- Regions: `RS:recon/segment.py:segment` (468-589): connected groups between cuts, whole-group simplest analytic fit, seeded growing with refits (`_grow` 162-189), merges, B-spline/tube alternatives, cross-group merges; `RS:recon/partition.py:refine` (32-102): VSA-style reassignment of boundary triangles with refits and rollback.
- Local chordal (sagitta) estimate per facet `d_perp x alpha / 8` (`meshctx.py:34-40`, `stl.py:59-121`): the curvature proxy used by the facet test.

**Comparison (read).** The two systems solve different problems: AS lets a designer impose a patch layout (what Coons/Gordon skinning of blades needs, per the 2019 turbomachinery paper as summarised in the brief), ReShape infers faces automatically from fits within tolerance. There is no AS algorithm in this scope that ReShape could port for segmentation or curvature; ReShape's components have no AS counterpart to compare numerically. One correctness point in ReShape's favour: components are built over **edge** adjacency (`segment.py:_components` 222-225, `topology.regions_of` 171-175), while AS's vertex-adjacency growth merges regions that touch at a single vertex.

**ReShape-internal observations from this reading (not from AS).** (1) `segment.py:_Ctx` (69-134) duplicates `meshctx.MeshCtx` (19-84) line for line (maintenance risk). (2) `segment.py:_merge_regions` (306-339) rebuilds a Python dict of triangle owners and the pair set after **every** single merge (`break` at 338), i.e. O(merges x m) Python work per group; inferred to matter only on groups with many small regions; a targeted timing on one large freeform group would decide it.

#### B7. Sampling and point clouds (Cloudify, SampleFace, RelievePointCloud, PurifyCloud, PlaneOnPoints, PlateOnPoints) vs `RS:kernel/sampling.py`, `RS:recon/fits.py`

**AS.**
- `asiAlgo_Cloudify::Sample_Faces`: uniform grid in (u, v) with steps from a 3-point circle radius estimate, membership by `asiAlgo_ClassifyPointFace`, points by **forward evaluation** `bas.Value(u, v)` (no inversion). Non-uniform in 3D when the parameterisation is non-uniform.
- `asiAlgo_Cloudify::Sample_Facets` (171-245): `P = r0 + beta (r1 + alpha (r2 - r1) - r0)` with fixed parametric steps `m_fLinStep` in [0, 1] regardless of triangle size: density depends on triangle size and clusters at `r0` (the map is not area-preserving).
- `asiAlgo_MeshCheckDeviation::Measure` (B2) also evaluates the surface at UV interpolated from `UVNode`s.
- `asiAlgo_RelievePointCloud` (cpp:171-195): greedy thinning with `NCollection_CellFilter`: a point is kept iff no kept point lies within `tol`. Every dropped point is within `tol` of a kept one (a covering at radius `tol`), O(N) expected.
- `asiAlgo_PlaneOnPoints::internalBuild` (87-191): unweighted covariance, `Eigen::EigenSolver` (general, complex output, real parts taken).
- `asiAlgo_PlateOnPoints::Perform`: GeomPlate with every point as a C0 pinpoint constraint (interpolation of noise), then approximation.

**ReShape.**
- `area_samples` (`sampling.py:26-91`): fine tessellation (`min(0.25 spacing, 0.01)`), rows along the longest edge (anisotropy-aware, 54-69), de-duplication, then **per-point inversion** `ShapeAnalysis_Surface.ValueOfUV` (74) with a fallback to `GeomAPI_ProjectPointOnSurf` when the result is farther than `2 defl` (78-83), dropping points that still fail. One Python call chain per point.
- `tessellation_points` (94-116): barycentric grids per triangle sized by the longest edge (vectorised, capped at 64 rows), rounded de-duplication; not projected (relies on the deflection: B2).
- Subsets for deviation checks are **random**: `RS:recon/reconstruct.py:solid_distance` (233-242, 20 000 points) and `RS:kernel/arrangement.py:_subsample` (76-79).
- `RS:recon/fits.py:fit_plane` (115-127): area-weighted, SVD of the centred (weighted) data.

**Comparison (read).**
- Plane fit: ReShape's SVD on centred data avoids squaring the condition number and is area-weighted (tessellation-independent); AS forms the covariance, uses a non-symmetric eigensolver and weights by vertex count. Concrete advantage ReShape.
- Facet sampling: ReShape's longest-edge rows / barycentric grids give near-uniform 3D spacing; AS's fixed parametric steps do not. Advantage ReShape.
- Face sampling: AS evaluates forward from (u, v); ReShape inverts every point. Forward evaluation from UV barycentric interpolation of the triangle's `UVNode`s would remove the inversion cost and its failure mode (a projection landing on another sheet of a periodic or closed surface, which ReShape detects and drops, 78-83) while keeping ReShape's 3D spacing. Advantage AS's pattern for speed and robustness; candidate C3 (effort 3-4 h; risk low-moderate: UV triangles near trims follow the polygonal UV boundary, the same order of error ReShape already accepts with its fine tessellation).
- Subsets: a maximum over a random subset gives no statement about unsampled points. A covering thinning at radius `h` gives one: the distance to a fixed set is 1-Lipschitz, so `max_all <= max_kept + h`. ReShape's random subsets can be replaced by a voxel-grid thinning (cell `h / sqrt3`, one point per cell: every point within `h` of a kept one), O(N) in numpy, reporting the certified bound. Candidate C5 (1-2 h, risk very low).
- Thin-plate on points: not useful for ReShape (interpolates noise; B-spline fitting is another area).

**Licence.** BSD-3; ideas are elementary, re-implement.

#### B8. Normals (`asiAlgo_MeshComputeNorms`) vs ReShape

AS node normals are the unweighted mean of unit element normals (`MeshComputeNorms.cpp:80-91`), biased toward densely tessellated sides of a vertex. ReShape uses area weighting (`meshctx.py:77-83`; trimesh `vertex_normals` in `stl.py:159`, inferred to be area/angle weighted by trimesh) and unweighted **facet** normals for the cylinder axis (`fits.py:175`, `eigh(FN.T @ FN)`, an initialisation refined afterwards). Neither uses angle weighting (Thurmer and Wuthrich 1998), which is tessellation-independent on CAD fans; that would be a ReShape-own refinement, not an AS port, with small expected effect because normals only seed the fits. Evidence: read. No candidate.

#### B9. STL input, welding and faceted B-Rep (poly_ReadSTL, MeshMergeNodes, MeshMerge, MeshConvert::ToBRep) vs `RS:mesh/stl.py`, `RS:kernel/tessellate.py`, `RS:kernel/facets.py`

- `poly_ReadSTL::NodeMerger` (`poly_ReadSTL.cpp:83-139`) uses an `unordered_map` whose hash returns at most 1024 distinct values (`HashCode(tmp, 1024)` -> `(bits % 1024) + 1`, `core.cpp:304-319`) and a tolerance equality: O(N^2 / 1024) comparisons and a non-transitive equality (undefined behaviour for `unordered_map`); points within tolerance in different buckets are not merged. AS's application path uses OCCT `RWStl::ReadFile` instead (`asiAlgo_Utils.cpp:3288-3298`), so this reader is effectively unused. ReShape reads with trimesh (`process=True`, hashing/rounding merge, O(N log N)) (read on ReShape side, trimesh internals inferred).
- `asiAlgo_MeshMergeNodes` (cell filter, first-come) gives a true tolerance weld, order-dependent. ReShape welds tessellations by exact equality (B3) and STL vertices by trimesh's merge; adequate unless ASCII STLs carry near-duplicates (undecided; rare).
- `asiAlgo_MeshConvert::ToBRep` (342-482) builds a faceted shell with shared vertices/edges like `RS:kernel/facets.py:faceted_solid` (87-104), but its degeneracy test only compares `P0 == P1` and `P0 == P2` exactly (374-375): `P1 == P2` or collinear triangles produce degenerate faces. ReShape tests the cross product (`facets.py:76`) and degenerate edges (61-62) and merges coplanar faces (`ShapeUpgrade_UnifySameDomain`, 100-101). Advantage ReShape (read).
- ReShape robustness note (read on ReShape side): `read_stl` drops degenerate faces (`stl.py:135-137`) before computing `watertight`. A zero-area triangle with two coincident vertices (sphere pole) is harmless to drop; one with three **distinct collinear** vertices (a T-vertex sliver) leaves a crack, which ReShape reports as `watertight = False` rather than repairs. Mobius's `CollapseEdge`/`FlipEdge` are the operators that would repair it topologically (collapse the short edge or flip the long one), but with the defects in B5. Targeted test: a closed mesh with one collinear sliver: check `watertight` after `read_stl` and whether Mode 1 then falls back. Not ranked (frequency unknown).

#### B10. Plane sections (`asiAlgo_MeshSlice`, `asiAlgo_MeshInterPlane`) vs `RS:recon/sections.py:slice_loop`

`MeshInterPlane` cuts with `vtkCutter` and orders points by a concave k-hull (`MeshInterPlane.cpp`, Stage 4): ordering is heuristic and can fail on thin or concave sections (the k-hull doc itself warns it may get stuck, `KHull2d.h`). `MeshSlice` (`MeshSlice.cpp:262-698`) intersects every link with each plane, builds segments per triangle, chains them into wires, and makes faces with a hole hierarchy (UB-tree + Boolean cut): general (multi-loop) but heavy. ReShape's `slice_loop` (`sections.py:100-130`) chains crossing edges topologically through shared triangles and refuses anything but one closed loop, which is exactly what the tube loft needs. ReShape's approach is sound for its use; nothing to port (read).

#### B11. Distance fields (`poly_AdaptiveDistanceField`, `poly_SVO`, MC, `asiAlgo_BoundaryDistanceField`, `asiAlgo_ResampleADF`)

ADF per Frisken et al.: 27 probes per cell, split when the mid-point linear interpolation error exceeds `precision` (`poly_AdaptiveDistanceField.cpp:197-245`), halt when all corner distances exceed half the cell diagonal (156-163; sound for an exact 1-Lipschitz distance), trilinear evaluation (`poly_SVO.cpp:322-390`), OpenMP over children. The error is controlled only at the probes, so an ADF gives no certified bound between them; ReShape's validation requires exact distances (`TriangleIndex`), and it has no CSG/voxel workflow. Not useful (read).

#### B12. Discretiser (`asiAlgo/discr`)

A self-contained boundary discretiser (3D curves, pcurves with same-parameter re-checks, wires) and a banded crossing-number classifier with ON status; it does not triangulate faces. ReShape relies on BRepMesh plus `BRepTopAdaptor_FClass2d`, which play the same roles. `TessellateCurve::ApproximateCurveByPolyline` (148-462: max size, mid-chord deflection with `1e-5` floor, turning angle, bisection with `GOLD2`) is a reasonable adaptive polyline, but ReShape samples edges at fixed counts for its validations by design (outside this area). Low (partly read).

---

### C. Ranked improvement candidates for ReShape (this area)

#### C1. Measured tessellation deflection and crack check in `kernel.tessellate`
- **Benefit:** robustness of validation claims. `mesh_distance` (`RS:recon/reconstruct.py:168-182`), `check_against_mesh` (`RS:kernel/arrangement.py:266-283`) and `tessellation_points` (`RS:kernel/sampling.py:94-116`) add or assume the *requested* deflection; a measured per-face deflection makes those bounds honest.
- **Evidence:** B2, B3. AS `asiAlgo_MeshCheckDeviation::Measure` (`MeshCheckDeviation.cpp:162-254`), `asiAlgo_MeshCheckTopology::Perform` (74-251); ReShape `tessellate.py:111-167` never measures.
- **What/where:** `FaceMesh.face_deflection_mm` from UV centroid/mid-edge surface evaluations and edge-polygon mid-parameter curve evaluations; boundary-edge count of the welded mesh vs B-Rep free edges. Consumers take `max(requested, measured)`.
- **Effort/risk:** 5-8 h; low (only more conservative; cost ~4 surface evaluations per curved-face triangle).
- **Targeted test:** 4 STEP models (SimJEB 121 with its angular-fallback face, a turbine blade, a filleted part, one ABC part) at the deflections ReShape uses (`0.1 tol`, `0.5 tol`): per-face measured/requested ratio, crack count; check one face against a dense brute force (50 barycentric points per triangle projected with `GeomAPI_ProjectPointOnSurf`). Decides whether violations occur at all.

#### C2. Exact mesh triangle-triangle self-intersection (input diagnostic; S4 witnesses for large faceted solids)
- **Benefit:** capability and robustness: S4 is `inconclusive` for faceted solids above 2000 faces (`RS:recon/reconstruct.py:245, 266-272`); a faceted solid is its triangles, so a verified tri-tri witness is an exact S4 `fail`. Self-intersecting input STLs are detected before reconstruction.
- **Evidence:** B4. AS `MeshCheckInter.cpp:180-385` (Moller structure) and `collision/*` show the design and its tolerance pitfalls (absolute 1e-7/1e-4; squared-length tolerance at `CollideUtils.cpp:257-263`; missed coplanar crossings 323-347).
- **What/where:** new `RS:mesh/selfint.py` (R-tree candidates, index-based adjacency exclusion, vectorised Moller with edge-length-relative tolerances, shared-vertex and shared-edge special cases). Use in Mode 1/2 read (Issue) and in `solid_checks` for faceted solids above `MAX_S4_FACES` (witness only; no `clear` without a study, the S4 rule being frozen).
- **Effort/risk:** 8-12 h; medium (false positives at shared vertices/edges; mitigated by index-based exclusion and brute-force cross-check).
- **Targeted test:** synthetic: two interpenetrating closed boxes in one STL, a fan folded through a shared vertex, coplanar overlapping pair, coplanar star crossing (no vertex inside), a clean 2e5-triangle CAD tessellation (expect 0); brute-force O(n^2) agreement on <= 5k-triangle cases; 2 benchmark faceted fallbacks.

#### C3. UV-forward evaluation in `kernel.sampling.area_samples`
- **Benefit:** speed and robustness of Mode 2 reference samples and `solid_distance`: one forward `D1` per point instead of an iterative inversion per point plus a global-extrema fallback, and no dropped points from projections onto another sheet of a periodic/closed surface.
- **Evidence:** B7. ReShape `sampling.py:72-90` (`ValueOfUV`, fallback `GeomAPI_ProjectPointOnSurf`, drop beyond `2 defl`); AS forward pattern in `MeshCheckDeviation.cpp:183-219` and `asiAlgo_Cloudify::Sample_Faces`.
- **What/where:** keep the row construction (54-69) but carry barycentric weights; interpolate the triangle's `UVNode`s, evaluate `D1(u, v)`; keep a consistency check `|S(uv) - P_bary| <= reach` (a failed check signals a bad UV triangle, logged, then fall back to the current projection for that point).
- **Effort/risk:** 3-4 h; low-moderate (seam/pole triangles: BRepMesh duplicates seam UV nodes per side, so per-triangle UVs are consistent; points near trims follow the UV boundary polygon, as now).
- **Targeted test:** 4 models: runtime old vs new, number of points, max BRepDistance of new points to their face (expect ~0), normal agreement, Mode 2 correspondence result unchanged within 1e-4 mm on 3 cases.

#### C4. Local conforming (red-green) midedge refinement in `edit.refit.subdivided`
- **Benefit:** geometry quality of Merge-Faces refits on large regions: today a region with more than 15 000 triangles is never subdivided (`RS:edit/refit.py:92`), leaving long facets unconstrained between their ends (the 0.18 mm effect the docstring documents, 82-87).
- **Evidence:** B5. AS `poly_Mesh::RefineByMidedges` (`poly_Mesh.h:742-929`) shows the local conforming scheme (red target, green neighbours, orientation preserved); its C++ is O(T x E) and must not be ported, the template idea is enough.
- **What/where:** per round, split only edges longer than `lim`; per triangle select template by the number of split edges (0/1/2/3 -> 1/2/3/4 triangles), vectorised; the cap limits added triangles, not total triangles.
- **Effort/risk:** 3-5 h; low.
- **Targeted test:** the ellipse-prism case of the docstring, plus one Merge-Faces region > 15 000 triangles with long facets (an extruded B-spline face tessellated at 0.01 mm): refit max deviation to the original faces and runtime, before/after; existing refit tests.

#### C5. Covering thinning instead of random subsets in deviation checks (certified bound)
- **Benefit:** robustness of validation: `max_all <= max_kept + h` holds for a covering subset (1-Lipschitz distance), while a random subset (`RS:recon/reconstruct.py:235-238`, `RS:kernel/arrangement.py:76-79`) supports no statement about the dropped points.
- **Evidence:** B7. AS `asiAlgo_RelievePointCloud` (cell-filter thinning, `RelievePointCloud.cpp:171-195`).
- **What/where:** a 15-line numpy voxel thinning (cell `h / sqrt3`, first point per cell) in `RS:mesh/spatial.py` or a small helper; report `h` with the maximum; adopt in verdicts only after the test.
- **Effort/risk:** 1-2 h; very low.
- **Targeted test:** 3 cases incl. one with a small local defect: full maximum vs random-20k maximum vs thinned maximum + h at equal budget over 20 seeds; the bound must hold every time.

#### C6. Correct sign of `signed_distance_to_mesh` at edges and vertices (display)
- **Benefit:** correctness of the deviation colour field near sharp edges and corners (display only: `RS:validation/field.py:92-111`; verdicts use `abs`).
- **Evidence:** B1. ReShape takes the nearest triangle's normal; AS either does the same (`re/asiAlgo_CheckDeviations.cpp`) or votes with random-ray parities (`MeshDistanceFunc.cpp:184-216`: costly, invalid on open meshes, with tiny-triangle and shared-edge parity issues). Better than both: angle-weighted pseudonormals of the closest feature (Baerentzen and Aanaes 2005), feature type from the foot's barycentric coordinates.
- **Effort/risk:** 2-3 h in `RS:validation/field.py` (precompute vertex and edge pseudonormals once); low.
- **Targeted test:** a closed cube and a cylinder mesh: points outside near edges/corners must be positive, inside negative (currently some outside points near convex edges can come out negative).

Not ranked (no AS port justified): remeshing/retopology operators (B5: they move or delete measured data; AS versions lack reprojection and fold-over guards), ADF/SVO (B11: no certified bound), AS segmentation (B6: interactive, nothing automatic to port), AS plane/OBB PCA (B7/A.1: ReShape's SVD fits are better), the 6.2 mesher and Triangle (prohibited licences).

## 10. Area 7: healing, validation, tolerance analysis, classification/intersection, interop, performance infrastructure

Roots used for citations: AS = `references/AnalysisSitus/src\` (paths below start at
`asiAlgo/...`, `asiEngine/...`, `cmdEngine/...`); ReShape = `src\` (paths start at
`reshape/...`). OCCT claims were checked against the OCCT 8.0.1 headers shipped with ReShape's pythonocc
(`.venv/Library/include/opencascade/*.hxx`, `OCC_VERSION_COMPLETE "8.0.1"`) and the
pythonocc 8.0.1 stubs (`.venv\Lib\site-packages\OCC\Core\*.pyi`). Nothing was built or run.
`docs/GOTCHAS.md` of AS holds only Linux/pixi build notes (VTK, rapidjson, RPATH, Tcl): no geometry
pitfalls; nothing to take from it.

Licence shorthand: **BSD** = BSD-3 header text present (Quaoar Studio / S. Slyadnev); **LGPL** = OCCT or
FreeCAD LGPL text; **GPL** = GPL-3 (KiCad); **prop.** = "All rights reserved" with no licence grant;
**none** = no header (repo LICENSE is BSD-3, but see notes where the code is visibly derived from LGPL OCCT).

---

### A. Inventory

#### A.1 `asiAlgo/auxiliary` (71 modules)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| AnalyzeWire.h/.cpp | `asiAlgo_AnalyzeWire` | copy of OCCT `ShapeAnalysis_Wire` (order, connectivity, small edges, gaps, self-intersection of a wire) with AS progress hooks | LGPL (OCCT, 1998-2014) | OCC | low (pythonocc has `ShapeAnalysis_Wire` natively; do not copy) |
| AttrFaceColor/Name/Probe/UniformGrid.h | AAG node attributes | colour, name, probe point, UV grid attached to AAG faces | BSD | OCC | none (data model) |
| BVHAlgo.h/.cpp | `asiAlgo_BVHAlgo` | point-segment/point-triangle distance helpers over OCCT BVH | BSD | OCC | low (ReShape has vectorised Ericson, `reshape/mesh/spatial.py`) |
| BVHBuilderType.h | enum | binned vs linear BVH builder | BSD | – | none |
| BVHFacets.h/.cpp | `asiAlgo_BVHFacets` | `BVH_PrimitiveSet` over facets of a shape or Mobius mesh | BSD | OCC, Mobius | low (rtree/cKDTree in ReShape) |
| BVHIterator.h/.cpp | `asiAlgo_BVHIterator` | depth-first BVH traversal with block-left/right pruning | BSD | OCC | low |
| BVHIterator2.h/.cpp | `asiAlgo_BVHIterator2` | simultaneous traversal of two BVH trees (pair broad phase), stack depth 132 | BSD | OCC | medium (idea for S4 broad phase, C.2) |
| BoundaryDistanceField.h/.cpp | `asiAlgo_BoundaryDistanceField` | voxel distance field (Mobius ADF) | BSD | Mobius | none |
| BuildConvexHull.h/.cpp | `asiAlgo_BuildConvexHull` | 3D hull via bundled QuickHull | BSD | OCC | none (scipy Qhull) |
| BuildHLR.h/.cpp | `asiAlgo_BuildHLR` | hidden-line removal feature lines | BSD | OCC | none |
| BuildMinAreaRect.h/.cpp | `asiAlgo_BuildMinAreaRect` | rotating-calipers min-area rectangle (CNC stock) | BSD | OCC | none |
| BuildOBB.h/.cpp | `asiAlgo_BuildOBB` | OBB from CNC orientation heuristics (`OrientCnc`) | BSD | OCC | none |
| BuildOptBoundingCyl.h/.cpp | `asiAlgo_BuildOptBoundingCyl` | bounding cylinder for turned stock | BSD | OCC | none |
| BullardRNG.h | `asiAlgo_BullardRNG` | fast RNG | BSD | – | none |
| CSG.h | enum + helpers | CSG op type | BSD | OCC | none |
| CheckClearance.h/.cpp | `asiAlgo_CheckClearance::Perform` | per-facet outward ray to the first hit = clearance field | BSD | OCC, Mobius | low (capability only) |
| CheckThickness.h/.cpp | `Perform_RayMethod`, `Perform_SphereMethod` | wall thickness by inward rays or shrinking inscribed spheres on a BVH | BSD | OCC, Mobius | medium (capability, B.8) |
| CheckToler.h/.cpp | `asiAlgo_CheckToler::PerformRanges` | bins stored vertex/edge/face tolerances into ranges | BSD | OCC | high (tolerance analysis, B.3) |
| CheckValidity.h/.cpp | `CheckBasic`, `CheckTriangulation`, `IsFinite`, `HasAllClosedWires`, `IsClosedGeometrically`, `HasEdgesWithoutVertices`, `HasDistinctVertexOrientations`, `HasDomainSelfIntersections`, `MaxTolerance` | all shape validity checks of AS | BSD | OCC | high (S1-S4 comparison, B.1/B.2) |
| Classifier.h/.cpp | `asiAlgo_Classifier::CastRay` | random ray for "panic" PMC | BSD | OCC | low |
| ClassifyPointFace.h/.cpp | `asiAlgo_ClassifyPointFace` | point-face membership: project (extended surface) + `BRepTopAdaptor_FClass2d` or discrete classifier | BSD | OCC | medium (B.5) |
| ClassifyPointSolid.h | `ModelBvh`, `MeshDist`, `asiAlgo_ClassifyPointSolid` | signed mesh distance; sign by voting over random rays | prop. ("All rights reserved", no grant) | OCC | low (do not copy) |
| CodeReporter.h | `asiAlgo_CodeReporter` | accumulates diagnostic codes | BSD | – | low (ReShape `Issue` codes) |
| Collections.h | TShape-keyed maps | maps by TShape pointer | BSD | OCC | none |
| CompleteEdgeLoop.h/.cpp | `asiAlgo_CompleteEdgeLoop` | grows an edge loop from seed edges | BSD | OCC | low |
| ComputeNegativeVolume.h/.cpp | `ComputeNegativeVolumeAlgo`, `FillGap` | negative volume of features by extending/trimming adjacent faces | none, but `FillGap` is OCCT `BOPAlgo_RemoveFeatures` code (LGPL-derived) | OCC | low here (defeaturing area) |
| ComputeOutline.h/.cpp, Outline.h/.cpp | outline wires | view outline | BSD | OCC (rapidjson) | none |
| ConcurrentSet.h/.cpp | mutex set | thread-shared set | BSD | TBB | none |
| ConvertCurve.h/.cpp | `Convert2ArcLines`, `Convert2Polyline`, `FixGaps` | splines/ellipses to arcs+lines (DXF/CNC) | BSD | OCC | low |
| DesignLaw.h/.cpp, FuncUnivariate.h/.cpp | law functions | scalar laws | BSD | OCC | none |
| DivideByContinuity.h/.cpp | `Perform` | wrapper of `ShapeUpgrade_ShapeDivideContinuity` | BSD | OCC | low |
| FaceGrid.h, UniformGrid.h | typedef / template | uniform 3D grid, **float** coordinates | BSD | – | none |
| FaceProbe.h/.cpp | struct | probed point+normal on a face | BSD | OCC | none |
| FindOptimalOrientation.h/.cpp, OrientCnc.h/.cpp | orientation search | CNC stock orientation | BSD | OCC | none |
| FindVisibleFaces.h/.cpp | `asiAlgo_FindVisibleFaces` | ray-based face visibility | BSD | OCC | none |
| GeomSummary.h, TopoSummary.h | counters | entity/type counts | BSD | – | low (ReShape `TopologyIndex.counts`) |
| HitFace.h/.cpp | `asiAlgo_HitFace` | exact ray-face hits with cached `IntCurvesFace_Intersector`; documents OCCT pitfalls | BSD (2026) | OCC | low (B.6) |
| HitFacet.h/.cpp | `asiAlgo_HitFacet` | ray / "thick ray" vs BVH facets | BSD | OCC | low |
| IntersectBoxMesh.h/.cpp | `asiAlgo_IntersectBoxMesh` | AABB-triangle overlap (Akenine-Moller) | BSD | OCC | none |
| IntersectCC/CS/SS.h/.cpp, IntersectionCurveSS.h, IntersectionPointCC/CS.h | thin wrappers | `GeomAPI_ExtremaCurveCurve`, `IntCurveSurface_HInter`, `GeomAPI_IntSS` | BSD | OCC | low (B.6) |
| Membership.h | enum | IN/ON/OUT flags | BSD | – | none |
| ModelRefine.h/.cpp | FreeCAD refine | merge coplanar/cocylindrical faces | LGPL-2+ (FreeCAD) | OCC | low here (merging area; do not copy) |
| OBB.h/.cpp | `asiAlgo_OBB` | OBB data | BSD | OCC | none |
| PartHasher.h/.cpp | `asiAlgo_PartHasher` | geometric part hash (inertia, counts, handedness) | BSD | OCC, Eigen | none |
| PluginPath.h | `Env::PrependToRuntimePath` | DLL path | prop. | – | none |
| PointInPoly.h/.cpp | Haines `ptinpoly.c` | crossings, grid, trapezoid point-in-polygon | none (Graphics Gems code) | – | low (ReShape `validation/trimdomain.py` already bins) |
| ProjectPointOnMesh.h/.cpp | `asiAlgo_ProjectPointOnMesh` | nearest point on BVH mesh | BSD | OCC | low |
| QuickHull.h/.cpp | `quickhull::QuickHull` | 3D convex hull (akuukka QuickHull, inferred) | none | – | none |
| RTCD.h/.cpp | Ericson algorithms | closest point / sphere-AABB tests | BSD (algorithms from Ericson's book) | – | low (already vectorised in ReShape) |
| ResampleADF.h/.cpp | ADF resampling | voxelization | BSD | Mobius, TBB | none |
| SampleFace.h/.cpp | `asiAlgo_SampleFace` | UV grid sampling with classification (float grid; classifier tolerance = 3D max tolerance) | BSD | OCC | low |
| SegmentsInfo*.h/.cpp | wire segment info | DXF-oriented segment summary | BSD | OCC | none |
| SemanticCode.h/.cpp | codes | diagnostic code table | BSD | OCC | low |
| ShapeSerializer.h/.cpp | binary/base64 BRep | serialization | BSD | OCC | none (ReShape BinTools bytes) |
| UnifySameDomain.h/.cpp | `asiAlgo_UnifySameDomain` | fork of `ShapeUpgrade_UnifySameDomain` + cylinder protection + closed-contour post-check | LGPL (OCCT) | OCC | low here (merging area) |
| Utils.h/.cpp (7697 lines) | `asiAlgo_Utils::*` (groups below) | toolbox | BSD | OCC, Mobius, Eigen, TBB, rapidjson | mixed (B.4) |
| VisualSettings.h | struct | snapshot settings | BSD | – | none |

`asiAlgo_Utils.cpp` function groups (line of definition): Str/Env/Json/Verify/Graphics/Range/Binary
(538-1563, 7214-7542, no geometry); naming/printing (1563-2028); **type tests** `IsPlanar..IsStraightPCurve`
(2035-2571, wrap `asiAlgo_RecognizeCanonical`, other area); transforms/assembly (2722-2878);
**bounds** `Bounds` (2902-2986; note at 2925-2926 `Enlarge(tolerance)` is applied after `Get`, so the
tolerance never reaches the outputs), `ComputeWireUVBounds` (3082, `ShapeAnalysis_Curve::FillBndBox`
on pcurves), `CacheFaceUVBounds` (3121); area/length (3044-3205); file I/O (3236-3537);
**healing** `Sew` (3702), `SewMaximize` (3789), `MaximizeFaces` x3 (3870-3943), `ConvertCanonical`
(3947), `RebuildBounds` (5607: remove 3D curves, `ShapeFix_Edge::FixAddCurve3d` from pcurves),
`InvertFace` (4765); approximation/filling `InterpolatePoints`, `ApproximatePoints`, `FillCoons`,
`FillContourPlate` (3992-4281, other area); Booleans (4355-4749); curvature/energy (5277-5589);
topology queries `GetCommonEdge(s)/Vertex`, `MapTShapes*` (5642-6029); **validity helpers**
`HasInternalLocations` (6065), `IsolateRealParts` (6088), `FindNonmanifoldFaces` (7655, faces whose
TShape occurs more than once); sampling `GetRandomPoint`, `GetFacePoints*`, `IsInternal`
(6274-7017); `IntersectSurfaces` (7621).

#### A.2 `asiAlgo/interop` (19 modules)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| STEP.h/.cpp | `asiAlgo_STEP::Read/Write/SetHeaders/SetProductName` | `STEPControl_Reader/Writer`, optional `ShapeFix_Shape` healing, memory purge | BSD | OCC | medium (B.10) |
| ReadSTEPWithMeta*.h/.cpp | `asiAlgo_ReadSTEPWithMeta` | names/colours via the transfer process; bridges `xstep.cascade.unit` to `SetSystemLengthUnit` | BSD header, but `transfer()` follows OCCT `STEPCAFControl_Reader::Transfer` (LGPL-derived, inferred from its comments) | OCC | medium (B.10) |
| WriteSTEPWithMeta*.h/.cpp | writer with names/colours | XDE-free styled writing | BSD (same caveat, inferred) | OCC | low |
| BaseSTEP.h/.cpp | `asiAlgo_BaseSTEP` | unit-name parsing shared by readers | BSD | OCC | low |
| STEPReduce.h/.cpp | `Peform` | textual STEP compression | .cpp **GPL-3 (KiCad)**, .h BSD | – | none (must not copy) |
| IGES.h/.cpp | IGES read/write | `IGESControl` wrappers | BSD | OCC | none |
| InteropVars.h | defines | descriptions of `read.precision.*`, `read.step.*` statics (UI only; never set by algorithms) | BSD | – | low |
| FileFormat.h/.cpp | format sniffing | extension/content detection | BSD | OCC | none |
| JsonDict.h, JsonDocument.h/.cpp | JSON | metadata JSON | BSD | rapidjson | none |
| OBJ, PLY .h/.cpp | mesh I/O | mesh readers | BSD | OCC | none |
| WriteDXF.h/.cpp | DXF writer | FreeCAD ImpExpDxf port | LGPL-2+ (FreeCAD) | OCC | none |
| dxf.h/.cpp, dxf_plate.cpp | DXF library | Dan Heeks dxf lib / template blocks | BSD / none | – | none |
| WriteREK.h/.cpp, WriteSVG.h/.cpp | REK / SVG export | exports | BSD | OCC | none |

#### A.3 `asiAlgo/utils` (13 modules)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| BudgetedWorker.h/.cpp | `asiAlgo_BudgetedJob`, `asiAlgo_BudgetedWorker::Start/Wait/Run` | time budget for a job in a thread; abandon by atomic CAS; abandoned threads keep running | BSD (2026) | OCC | medium (B.11) |
| Thread.h/.cpp | `asiAlgo_Thread` | patched copy of OCCT `OSD_Thread` with timed join | none; derived from OCCT `OSD_Thread` (LGPL) | OCC | low |
| CascadeMessageIndicator.h/.cpp | `Message_ProgressIndicator` subclass | bridges OCCT progress/`UserBreak` to AS cancellation | BSD | OCC | low (no pythonocc directors, inferred) |
| ProgressNotifier, MobiusProgressNotifier .h/.cpp | progress + `IsCancelling` | progress/cancel | BSD | OCC, Mobius | low |
| MemChecker.h | `MEMCHECK_COUNT_MIB` | working set via `GetProcessMemoryInfo` | BSD | – | low |
| MemTracker.h/.cpp | `IMemTracker` | checkpoint memory tracker, compiled out (`#undef MEMTRACKER`) | none | OCC | none |
| Timer.h | `TIMER_*` macros | `OSD_Timer` wall/CPU | BSD | OCC | low |
| FileDumper, JSON, Logger, TimeStamp, Variable | utilities | dumps, JSON, logging | BSD | OCC (TBB in Logger) | none |

#### A.4 `asiAlgo/opt` (9 modules)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| Function, FunctionWithGradient | interfaces | objective interfaces | BSD | – | none |
| ArmijoRule, GradientDescent | line search, GD | generic GD | BSD | – | none (scipy) |
| PSO.h | particle swarm | generic PSO | BSD | – | none (scipy) |
| IneqOpt, IneqOptParams, IneqSystem | Prilutskii resource distribution | inequality-system optimiser | BSD | – | none |
| SurfaceMeetingPoint.h/.cpp | `asiAlgo_SurfaceMeetingPoint`, `Residual` | point where two surfaces meet on a station plane, Tikhonov-regularised LM | BSD (2026) | OCC, Mobius `core_LMSolver`, Eigen | high (idea for snapping, B.7 / C.4) |

#### A.5 Engine glue and commands

| file | function | what it does | licence | relevance |
|---|---|---|---|---|
| asiEngine/asiEngine_TolerantShapes.cpp | `Populate` (46-) | linear bins from `Precision::Confusion` to max tolerance, VTK colouring | BSD | low |
| asiEngine/asiEngine_Thickness.cpp, func/asiEngine_CheckThicknessFunc.cpp | ray (117) or sphere (143) method on a Mobius mesh | BSD | low |
| asiEngine/asiEngine_Clearance.cpp | clearance node | BSD | low |
| asiEngine/asiEngine_Editing.cpp:42 | `CheckEulerPoincare` -> `asiAlgo/editing/asiAlgo_EulerPoincare.cpp:44-60` | BSD | medium-low (B.1) |
| asiAlgo/editing/asiAlgo_SmallEdges.cpp:56-66 | `heal-small-edges` | `ShapeFix_Wireframe::FixSmallEdges`, `SetLimitAngle(ang_deg)` | BSD | medium (B.4) |
| asiAlgo/mesh/asiAlgo_MeshCheckDeviation.cpp:125,162-250 | `check-mesh-deviation` | measured mesh-to-face deviation, TBB per face | BSD (2026) | medium (C.5) |
| asiAlgo/appsurf/asiAlgo_AppSurfUtils.cpp:381-389 | deviation measurement | `Extrema_ExtPS` initialised once, `Perform` per point | BSD | high as evidence for C.1 |

`cmdEngine/cmdEngine_Inspection.cpp` handlers: `check-dist` 610 (`BRepExtrema_DistShapeShape`),
`check-curvature` 671 (combs), `check-continuity` 835 (draws isolines at knots of multiplicity > 1;
ends with `// TODO`), `check-euler` 954, `check-toler` 1936, `check-validity` 2225, `check-finite`
2256, `check-contours` 2326, `get-tolerance` 2380, `check-open-edges` 2734, `check-vertices-ori`
2803, `check-internal-locations` 2856, `check-self-inter` 3890, `check-thickness` 4100,
`check-clearance` 4169, `check-mesh-deviation` 4513, `check-facets` 5299.
`cmdEngine/cmdEngine_Editing.cpp`: `repair` 1459 (plain `ShapeFix_Shape`), `repair-shifted` 1507
(`ShapeFix_Face` with `FixShiftedMode`, result only drawn), `set-face-tolerance` 1582 and
`set-tolerance` 1624 (`ShapeFix_ShapeTolerance::SetTolerance`, forced), `heal-small-edges` 2214,
`sew` 3649, `sew-maximize` 3709. All BSD.

---

### B. Deep dives (high / medium items)

#### B.1 Validity checks: AS `CheckValidity` + check commands vs ReShape S1-S6 and Check Geometry

AS (`asiAlgo/auxiliary/asiAlgo_CheckValidity.cpp`):
- `CheckBasic` (630-656): `BRepCheck_Analyzer(shape)` with default flags (not parallel, not exact),
  `catch(...)` returns false; on failure `StructuralDump` (332-607, copied from DRAW `checkshape`)
  counts statuses per type and draws faulty sub-shapes.
- `IsFinite` (997-1006): `BRepClass3d_SolidClassifier::PerformInfinitePoint(Precision::Confusion())`,
  IN means an inside-out solid.
- `HasAllClosedWires` / `IsClosedGeometrically` (1010-1244): UV extremities of every coedge (from the
  pcurve, not `UVPoints`, to avoid periodic ambiguity), an O(n^2) valence map; closed iff every
  extremity has valence >= 2. UV tolerance = max(UResolution, VResolution) of `5 x MaxTolerance(face)`
  (comment admits "weak check"). Valence > 2 (T-junction) is not rejected.
- `HasDistinctVertexOrientations` (1270-1286): one FORWARD and one REVERSED vertex per edge.
- `HasEdgesWithoutVertices` (1248-1259).
- `CheckTriangulation` (660-993): free links, cross-face errors, async edges, free nodes, small triangles
  (`asiAlgo_MeshCheckTopology`) plus free mesh edges inside faces.
- Euler-Poincare (`asiAlgo/editing/asiAlgo_EulerPoincare.cpp:44-60`): `V - (E - E_degen) + F - R = 2(S - H)`
  with the genus `H` supplied by the user.

ReShape (`reshape/validation/strict.py`, `reshape/kernel/checks.py`, `reshape/edit/check.py`):
- S1 `analyzer_report` (`kernel/checks.py:80-106`): same `BRepCheck_Analyzer`, default flags, but
  keeps per-entity statuses with stable `TopologyIndex` ids (own and contextual) for highlighting.
- S2 `closure_report` (`kernel/checks.py:131-152`): edge-face incidence (seam counted twice,
  degenerate excluded): free (1) and non-manifold (>2) edges, plus an independent count from
  `ShapeAnalysis_FreeBounds(shape, 1e-9, ...)` (the sewing-forecast constructor; header
  `ShapeAnalysis_FreeBounds.hxx:68-78`).
- S3 `solid_report` (`kernel/checks.py:166-184`): solid count, closed shells, **signed** volume > 0,
  a far point (box.hi + diag) classified OUT by `BRepClass3d_SolidClassifier`.
- S5 (`strict.py:269-289`): full topology signature equal to the reference (counts, ids, adjacency,
  seam/degenerate flags, wire counts), order-independent invariants after STEP.
- Check Geometry (`edit/check.py:66-125`): validity, closure, solids, small faces, short edges,
  entity tolerance, S4 (time-capped), deviation from the target mesh.

| check | AS | ReShape | comparison (evidence: read) |
|---|---|---|---|
| kernel validity | `CheckBasic` | S1 | same OCCT call and flags; ReShape keeps ids per entity, AS draws |
| orientation / finiteness | `PerformInfinitePoint` | far point + signed volume | AS uses the API OCCT documents "for compute the orientation of a solid" (`BRepClass3d_SolidClassifier.hxx:53-56`); ReShape adds the signed volume, which alone detects inversion. Undecided whether the far-point test is ever decisive; test: reverse a box solid, run both classifiers (1 min) |
| closed contours | UV valence | BRepCheck_Wire `Closed`/`Closed2d` inside S1 (`BRepCheck_Wire.hxx:40-72`) + S2 | ReShape covers it through S1; AS's own check is weaker (resolution-based UV tolerance, no T-junction rejection) |
| vertex orientations | `HasDistinctVertexOrientations` | none | gap, see "other observations" (latent `-1` index in `kernel/update.py:200-201`, `kernel/convert.py:363-364`) |
| topology invariants | Euler with user genus | S5 equality vs reference | ReShape stronger for morphs; no genus readout for Mode 1/2 or edits (cheap diagnostic, unranked) |
| triangulation | `CheckTriangulation` | none | ReShape delivers B-Rep, not meshes: not needed |
| non-manifold | `FindNonmanifoldFaces` (Utils.cpp:7655) | S2 non-manifold edges | equivalent for single bodies |
| continuity | `check-continuity`: draws knot isolines of multiplicity > 1, `// TODO` | `projection.normal_jump` across edges (`kernel/projection.py:248-285`) | neither checks geometric G1 inside a face at C0 knot lines; AS's command is a stub |

Licence: all BSD; nothing worth porting except the vertex-orientation guard (trivial reimplementation).

#### B.2 Self-intersection: AS `HasDomainSelfIntersections` vs ReShape S4

AS `asiAlgo_CheckValidity.cpp:1290-1409` (the whole of `check-self-inter`, one face at a time,
`cmdEngine_Inspection.cpp:3890-3961`): every pcurve gets a `Bnd_Box2d`; for every ordered pair
(i, j), i != j, with overlapping boxes, `Geom2dInt_GInter(c1, c2, Confusion, tol)` with
`tol = MaxTolerance(face)` (a 3D tolerance used as a 2D one, line 1362); hits that are not at the
extremities of both edges (3D distance to the vertices < tol) count. Limitations from the code: each
unordered pair is intersected twice (`checked` only skips `i`, 1342/1405); a single self-looping pcurve
(i == j) is never tested (1349); 2D tolerance has the wrong units; O(n^2) per face. AS has **no 3D
self-interference check of a solid** (no use of `BOPAlgo_ArgumentAnalyzer`/`CheckerSI` anywhere in
`src`, grep). BRepCheck already reports `SelfIntersectingWire` and `IntersectingWires`
(`BRepCheck_Analyzer.hxx:53-58`), so AS's check mostly duplicates S1.

ReShape S4: independent three-valued check (`reshape/validation/selfint.py`, frozen rule v3),
kernel queries in `reshape/kernel/selfint.py` (`SIGeometry`), plus the relative check
(`validation/selfint_rel.py`) with exact stages: Bezier hull separation (`hullsep.py`), tangent-cone
injectivity (`facesep.py`), verified witnesses (`witness.py`). `intersecting` only with a witness
verified by exact evaluation, `clear` only with a stated margin, else `inconclusive`. The kernel
analyzer runs alongside (`kernel/selfint.py:73-96`) but never decides.

Comparison (read): ReShape detects 3D face-face and within-face self-intersection with witnesses;
AS detects only 2D crossing of pcurves within one face. ReShape is strictly broader here; nothing to
port.

ReShape-side finding (read), relevant to the BVH/broad-phase comparison: in the absolute check the
pair loop is pure Python over all `n(n-1)/2` pairs (`validation/selfint.py:345-360`), and
`_pair_nonadjacent` recomputes `a.pts.min(0)`, `b.pts.min(0)`, `a.pts.max(0)`, `b.pts.max(0)` over
all samples of both faces **for every pair** (`validation/selfint.py:156-157`; up to
`max_pts_face = 60000` points per face, `:56`). Work is O(F^2 P). `recon/reconstruct.py:245-274`
therefore caps S4 at `MAX_S4_FACES = 2000` and builds a list of all ~2e6 pairs for `restricted_check`.
The relative check already vectorises this row-wise (`validation/relstages.py:228-255`). AS's
analog is a BVH dual-tree traversal (`asiAlgo_BVHIterator2.cpp`); in NumPy a cached per-face box
plus a row-wise vectorised gap test gives the same decisions with the same formula. -> C.2.

Second ReShape observation (read, not ranked because the rule is frozen): when `_refine` reaches the
point cap it stops with triangles still above the sag limit (`validation/selfint.py:84-85`), and
`_cover_radius` measures the sagitta only on 750 longest + 750 random triangles (`:112-116`), so
`h_cov` can be underestimated on capped faces. AS `MeshCheckDeviation::Measure` evaluates every
triangle. A conservative patch that keeps the frozen rule: if a face hit the cap, its `clear`
cannot be issued by the sampled stage (it becomes `inconclusive`). Needs a decision by the owner of
the frozen rule.

#### B.3 Tolerance analysis and tolerance repair

AS:
- `asiAlgo_CheckToler::PerformRanges` (`CheckToler.cpp:55-90`, `analyzeSubShape` 92-156): reads
  `BRep_Tool::Tolerance` of every vertex, edge, face and bins them; `asiEngine_TolerantShapes::Populate`
  (46-) uses **linear** bins between `Confusion - 1e-8` and max tolerance (tolerances span orders of
  magnitude, so most entities fall into the first bin).
- `MaxTolerance` (`CheckValidity.cpp:613-619`): `ShapeAnalysis_ShapeTolerance::Tolerance(shape, 1)`.
- Repair of tolerances: `set-tolerance` / `set-face-tolerance` call
  `ShapeFix_ShapeTolerance::SetTolerance` (forced value, up or down, no geometric check;
  `cmdEngine_Editing.cpp:1582-1669`; `set-face-tolerance` mutates the TShape outside the data-model
  transaction). `repair` = `ShapeFix_Shape` defaults (1459-1503).
- No measurement of the actual curve-on-surface gap anywhere in scope (grep: no
  `BRepLib_CheckCurveOnSurface`, no `ShapeAnalysis_Edge::CheckSameParameter` in `CheckToler`).

ReShape:
- S6 (`validation/strict.py:292-344`): per-entity **increase over the reference** <= target, warning
  above 0.25 tau; absolute maxima reported (`kernel/checks.py:245-281`).
- Tolerances after the morph are **measured**: `kernel/update.py:_set_tolerances` (357-394):
  `ShapeAnalysis_Edge.CheckSameParameter` at 23/47/101/257 points per edge-face (375-376), vertex
  distances to every curve end, `x 1.02 + 1e-8`, rounded up to 1e-9 mm, set (not only raised).
  `edge_curve_deviation` (`kernel/projection.py:227-245`) states "Exact at the control points, no claim
  between them".
- Repair: `recompute_edge_tolerances` (`kernel/edit_heal.py:249-292`) resets to 1e-7, runs
  `breplib.SameParameter`, keeps the old tolerance if the new one would rise, reports the face gap.

Comparison (read): ReShape is stronger on every point with evidence (measured vs stored; never raises
a tolerance to pass; per-entity attribution). AS's forced `SetTolerance` is the opposite of
ReShape's policy and must not be adopted.

Gap (ReShape, read + OCCT header): the measured tolerance is a sample maximum. OCCT offers an
optimisation-based maximum of `|C3d(t) - S(C2d(t))|`: `BRepLib_CheckCurveOnSurface` (header
`BRepLib_CheckCurveOnSurface.hxx:20-72`, wrapped in pythonocc `BRepLib.pyi:171-182`), the same
engine `BRepCheck_Analyzer` uses when constructed with `theIsExact = true`
(`BRepCheck_Analyzer.hxx:17-24, 42-47`: "Calculating in finite number of points ... possible not
correct result" vs "exact ... more correctly"). The VS2 log names a between-sample failure mode
(`docs/architecture/18_phase4_implementation_log.md`: faces drifting apart between G0 samples, C0
knots inside converted patches). Not from AS (AS has nothing comparable). -> C.3.

#### B.4 Healing helpers: sewing, face maximization, small edges, 3D curve rebuild

AS:
- `asiAlgo_Utils::Sew` (`Utils.cpp:3702-3785`): `BRepBuilderAPI_Sewing(tol)`, non-manifold mode
  optional; history from `IsModifiedSubShape/ModifiedSubShape` (`BuildSewingHistory`, 493-532); if the
  input's first-level children are solids, **rebuilds one solid per original solid** from the history
  (`GetLastModifiedOrArg`) instead of taking the sewn shells. No orientation fix, no validity check.
- `SewMaximize` (3789-3866): sew with `max(1e-2, tol)` then `MaximizeFaces` (UnifySameDomain fork
  with 1 degree angular tolerance); a contract fallback returns a shell when more than one face
  remains.
- `asiAlgo_UnifySameDomain::Build` (`UnifySameDomain.cpp:3120-3160`, LGPL): after unification it
  requires `CheckClosedContours` (1984-2006, UV valence test) to hold; "protection mode" checks that
  merged cylinders do not lose V span (2880-2899).
- `heal-small-edges` (`asiAlgo/editing/asiAlgo_SmallEdges.cpp:56-66`): `ShapeFix_Wireframe` with
  `SetPrecision(len)`, `SetLimitAngle(ang_deg)`. The OCCT header documents the limit as "maximum
  allowed tangency discontinuity between adjacent edges" (`ShapeFix_Wireframe.hxx:70-72`); OCCT angles
  are radians, so passing degrees (e.g. 30) effectively disables the limit (inferred unit bug).
- `RebuildBounds` (5607-5640): drop 3D curves and rebuild them from pcurves (`FixAddCurve3d`).

ReShape:
- `edit_ops.finish` (`kernel/edit_ops.py:84-113`): result accepted only as one valid closed solid per
  body: as is, after `ShapeFix_Shape`, or re-sewn (single body only), closed B-spline faces normalised
  through STEP, volume cross-checked against a tessellation; `unify_same_domain` (129-164) with
  `KeepShapes` restricting removable edges, then `finish`.
- `drop_short_edges` (`kernel/edit_heal.py:298-318`): `ShapeFix_Wireframe` with drop mode and
  `FixWireGaps`, **no limit angle** (default -1 = not taken into account); the change is measured both
  ways and held to the tolerance by `_outcome` (`edit/operations.py:180-225`).
- `_solid_from_shell_shape` (`kernel/build.py:80-109`) takes the **first** shell only.
- 3D curves after a morph: built from the mean of the adjacent new surfaces along fixed pcurves
  (`kernel/update.py:258-279`), more accurate than `FixAddCurve3d` from one pcurve.

Comparison (read): ReShape's acceptance (validity + measured change) is stronger than AS's (AS checks
only UV closure after USD, nothing after sewing). AS has one capability ReShape lacks: multi-solid
re-assembly after sewing via history (ReShape sews only for one body, `edit_ops.py:95`). Small:
ReShape could pass a limit angle (radians) to `ShapeFix_Wireframe` so short edges are not merged across
sharp corners before `_outcome` has to reject the result (undecided benefit; test: 3 imported parts
with short edges at sharp corners, compare accepted outcomes). Licence: ideas only; USD fork and
ModelRefine are LGPL.

#### B.5 Classification and point projection

AS:
- `asiAlgo_ClassifyPointFace::operator()(gp_Pnt, ...)` (`ClassifyPointFace.cpp:192-247`): copies the
  surface and extends it by the face's box diagonal (`GeomLib::ExtendSurfByLength` x4, 211-214, marked
  `// TODO: is the following useful?`), then projects with `GeomAPI_ProjectPointOnSurf(P, S, Umin..Vmax)`
  restricted to the **original** UV box (222) (so the extension cannot matter), takes solution 1 only,
  rejects if distance > `100 x inaccuracy` (230), classifies the UV with `BRepTopAdaptor_FClass2d` or a
  discrete classifier. A new projector (and grid) per call.
- `asiAlgo_ClassifyPointSolid.h` (prop.): BVH mesh; unsigned distance; sign by voting over `numRays=3`
  random rays drawn from a cube (not normalised, not uniform; 401-403); `barrier = ceil(n/2)` makes the
  early exit unreachable for n = 3 (392-396).
- `asiAlgo_Classifier::CastRay`: `psi` drawn in [0, 2 pi] (non-uniform directions).

ReShape:
- `BRepDistance` (`kernel/queries.py:193-328`): for every point, faces ordered by box lower bound with
  exact pruning (`lb >= best`), **all** critical points of `GeomAPI_ProjectPointOnSurf` classified by
  `BRepTopAdaptor_FClass2d` (built once per face, periodic re-framing), edges by `Extrema_ExtPC` plus end
  points. `FaceProjector` (`kernel/projection.py:55-195`) is the same with ties for multi-face nodes.
- Both call `proj.Init(point, surface)` **per point and face** (`queries.py:263`, `projection.py:88`)
  and `Extrema_ExtPC.Initialize(...)` per point and edge (`queries.py:286`, `projection.py:106`).

Comparison: correctness (read): ReShape is more robust (all solutions, exact boundary handling, no
`100 x inaccuracy` acceptance); AS's projection takes only the nearest solution, which can be OUT while
a farther one is IN. Performance (partly read): OCCT documents a reuse mode, "Init the projection for
many points on a surface" (`GeomAPI_ProjectPointOnSurf.hxx:99`; pythonocc `Init(Surface, Umin, Usup,
Vmin, Vsup)` + `Perform(P)`, `GeomAPI.pyi:226-235`). `Extrema_GenExtPS` keeps `myInit`, the sample
grid `myPoints` and a sphere UB-tree (`Extrema_GenExtPS.hxx:150-175`); `Initialize` resets them, so a
per-point `Init` rebuilds the grid (NbU x NbV surface evaluations) every time. AS uses the reuse pattern
where it projects many points (`asiAlgo_AppSurfUtils.cpp:381-389`: `Extrema_ExtPS::Initialize` once,
`Perform` per point). In Mode 3 every face is a B-spline (NurbsConvert), so every interior query pays
the grid build. Magnitude undecided -> C.1.

#### B.6 Intersection utilities and ray-face

AS: `IntersectCC` (`IntersectCC.cpp`): `GeomAPI_ExtremaCurveCurve::TotalNearestPoints`, so at most
**one** intersection point is returned; `IntersectCS`: `IntCurveSurface_HInter` with a tangency flag
from `acos`; `IntersectSS`: `GeomAPI_IntSS`. `asiAlgo_HitFace.h:36-55` documents OCCT pitfalls:
`IntCurvesFace_Intersector` reports nothing for a ray lying in a plane or along a cylinder/cone
generatrix, its parallel flag is not reset between calls, and its two-stage classification builds a
new face classifier for each hit just outside the face (tens of ms on many-edge faces).

ReShape: `kernel/edit_split.py:76-90` (`face_ray_point`, UI picking via
`IntCurvesFace_ShapeIntersector`), `_inside` (93-117, `Geom2dAPI_InterCurveCurve` + one
`BRepClass_FaceClassifier` per segment midpoint). Comparison (read): ReShape's uses are few and
interactive; the in-plane-ray case is unlikely for a click ray. Nothing to port. Related small speed
point (read): `kernel/sampling.py:150-164` (`local_maxima`) builds a new `ShapeAnalysis_Surface` per
point and a new `BRepClass_FaceClassifier` per candidate inside nested loops; a per-face `BRepTopAdaptor_FClass2d`
(as used in `queries.py:226`) is the cheaper OCCT tool (unranked).

#### B.7 Meeting point of two surfaces (vertex/edge snapping)

AS `asiAlgo/opt/asiAlgo_SurfaceMeetingPoint.h:38-58, .cpp:70-163` (BSD, 2026): unknowns
`(u, v, s, t)`; residual rows `SA - SB` (3), signed distance of SA to a station plane (1),
`mu (SA - H)` (3, Tikhonov toward the guess H); analytic Jacobian from first derivatives; Mobius
Levenberg-Marquardt, 100 iterations default; parameters clamped to natural domains (`Project`,
104-110); start from `ShapeAnalysis_Surface::ValueOfUV` of the guess. The header gives the stability
argument: near tangency (angle theta) a normal shift delta moves the intersection by `delta/sin(theta)`;
with Tikhonov weight mu the point moves toward the exact intersection only by the fraction
`sin^2(theta) / (sin^2(theta) + mu^2)`.

ReShape `geometry/primitives.py:167-200` `snap_to_primitives`: implicit signed distances of the kept
primitives, minimum-norm Gauss-Newton `dY = J^T (J J^T + 1e-10 I)^-1 (-f)` (184-186), 60 iterations,
accepted if residual < 1e-6 and move < 1 mm, else alternating projections. In
`kernel/update.py:241-253` (vertices) and `:264-269` (edge samples) the snap is **all or nothing**:
`if np.abs(S - Q).max() <= cap(fks)` (comment: "shallow angles amplify the move"); a rejected edge keeps
the morphed samples, and its measured tolerance can then trigger a kept-face revert.

Comparison (read): both solve the same ill-posed problem; ReShape's damping 1e-10 gives no
regularisation near tangency (G1 fillet edges are exactly that case), so the cap rejects the whole
edge if one sample moves too far. AS's formulation bounds the move continuously. For implicit
primitives the Tikhonov GN step is `(J^T J + mu^2 I) dY = -(J^T f + mu^2 (Y - Y0))`, a batched 3x3
solve; its minimiser never increases `sum f_i^2` above the unsnapped start (Y0 is feasible), so the
edge's distance to the kept surfaces can only fall. Undecided magnitude -> C.4. Licence: BSD idea; the
Mobius LM solver and Eigen are not needed.

#### B.8 Thickness and clearance (capability)

AS `asiAlgo_CheckThickness.cpp`: ray method (107-337): centroid of each facet, inward ray, distance to
the first hit (`HitFacet` on BVH, the facet itself skipped). Sphere method (341-725): start diameter
from the inward ray (probe shifted 0.05 inward, magic absolute constant 359/440; start kept only if
`startDiameter - dist > 0.1`, 458), then up to 200 shrink iterations (481, 690), each a pruned BVH
traversal (`TestSphereAABB`); the new centre is found through a 2D plane built with a probe point 20
units along the axis (563-650). The closed form is one line: centre `C + t n` with
`t = |q - C|^2 / (2 n.(q - C))`. Clearance (`CheckClearance.cpp:86-236`): outward ray per facet.
All on a faceted Mobius mesh: a sampled, unbounded estimate.

ReShape: none. Mode 3 thinning that leads to contact is caught by S4; thickness is not a validity
criterion. Integration potential: a "minimum wall thickness" readout in Check Geometry
(`edit/check.py`) from ReShape's own samples + `cKDTree` or the exact `BRepDistance`, 4-6 h, low risk;
capability only, not ranked. Licence: BSD; reimplement, do not port the 2D-plane construction.

#### B.9 Tessellation deviation

AS `asiAlgo/mesh/asiAlgo_MeshCheckDeviation.h:50-58` states that `BRepMesh` takes its deflection
"as a target, not as a bound (the mesh of a cylinder can deviate from it thirty times as much)";
`Measure` (`.cpp:162-250`) compares every triangle's centroid and side midpoints with `S` at the same
`(u, v)`, and every edge polygon segment midpoint with the edge curve; faces in parallel (TBB, 125).

ReShape: `kernel/tessellate.py` returns the nominal `linear_deflection_mm` only. Uses that treat the
deflection as a bound: `kernel/arrangement.py:266-279` (`check_against_mesh`: `mesh_to_solid_mm >
DEVIATION_TOL * tol + defl` with `defl = 0.5 tol`); others measure instead (`morph/validate.py:374-379`
reports `mesh_vs_exact_max_diff_mm` on a sample; `validation/selfint.py:69-117` measures sagitta;
`kernel/edit_heal.py:206-215` uses only tessellation vertices, which lie on the face). Comparison:
partly read (AS's factor 30 is their observation on their OCCT fork; undecided for OCCT 8.0.1).
-> C.5.

#### B.10 Interop: STEP import/export and import tolerances

AS `asiAlgo/interop/asiAlgo_STEP.cpp:106-205`: `ReadFile`, `FileUnits` (`lengthNames.First()` at 167
without an emptiness check), `TransferRoots` in try/catch, `OneShape`, then
`reader.WS()->NewModel(); Standard::Purge()` to release memory (193-194), optional `ShapeFix_Shape`.
Writer: `STEPControl_AsIs`, header fields; no `write.precision.mode`. `ReadSTEPWithMeta.cpp:147-172`:
in OCCT 7.6+ the `xstep.cascade.unit` static is bridged to `STEPControl_Reader::SetSystemLengthUnit`
(comment: without it the static is a no-op for scaling). Read precision statics are only described
(`InteropVars.h:157-219`), never set.

ReShape `reshape/kernel/io.py`: `read_step` (157-201): `xstep.cascade.unit = MM`, status checked
(`check_status`), units recorded with `INPUT.STEP_UNIT_CONVERTED`, located faces flattened
(103-143), no healing on import (geometry is not altered silently), typed `InputError` codes.
`write_step` (204-229): AP242 with AP214 fallback, `write.precision.mode = 1` (largest entity
tolerance) with the recorded reason (zero-length edges added by the reader at closed B-spline faces,
VS3 gap b).

Comparison (read): ReShape's inch-to-mm conversion is covered by a test
(`tests/reshape/kernel/test_kernel_io.py:50-61`), so AS's unit bridge closes no observed gap; calling
`reader.SetSystemLengthUnit(1.0)` (pythonocc `STEPControl.pyi:108`) would make the assumption explicit
(5 min, unranked). ReShape's writer precision setting is evidence-backed and AS lacks it. AS's
memory purge after transfer is the only extra; in ReShape the reader object dies with the function
scope (inferred: no measurable gain). STEPReduce is GPL-3: excluded.

#### B.11 Performance infrastructure: budgets, threads, memory, parallelism, BVH

AS:
- `asiAlgo_BudgetedWorker` (`utils/asiAlgo_BudgetedWorker.cpp:49-151`): job in a thread, timed join,
  result handed over by one atomic compare-exchange (68, 125). Header: "A worker cannot be killed
  safely, so an abandoned one runs until its work returns, keeping a CPU busy"; no memory budget.
- `asiAlgo_CascadeMessageIndicator`: `Message_ProgressIndicator::UserBreak` -> cooperative cancel inside
  OCCT algorithms that accept a progress range.
- Memory: `MEMCHECK_COUNT_MIB` (working set, Windows only); `MemTracker` compiled out. Timing:
  `OSD_Timer` macros.
- Parallelism: TBB in `MeshCheckDeviation` (125), `ResampleADF` (194), `CheckVisibility`; OCCT Boolean
  `SetRunParallel(isParallel)` options in Utils (4439, 4645, 4718). BVH: `BVHFacets`, `BVHIterator`
  (pruned DFS), `BVHIterator2` (pair traversal), `HitFacet`, `ProjectPointOnMesh`.

ReShape:
- `pipeline/worker.py:312-536`: one spawned process per job, events over a pipe, heartbeats with the
  last stage/entity, cooperative cancel then terminate after `grace_s`, wall-time budget, separate
  validation budget (result kept, `INCONCLUSIVE`), working-set budget sampled by the supervisor
  (`pipeline/resources.py:38-80`), BLAS threads per worker; `pipeline/_jobobject.py:52-107`:
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so the worker dies with the supervisor.
- In-algorithm caps: S4 time caps, sample caps, pair caps (`validation/selfint.py:428-523`), hull
  work units (`validation/hullsep.py:57-78`), face stage caps (`facesep.py:55-65`).
- Spatial: `cKDTree`, R-tree over triangle boxes with exact Ericson distance (`mesh/spatial.py`), box
  lower bounds for B-Rep faces/edges (`kernel/queries.py:175-178`).

Comparison (read): ReShape's budget infrastructure is stronger with concrete evidence (it can stop a
stuck OCCT call and bound memory; AS cannot kill a thread and has no memory budget). AS's advantage is
native parallelism, which ReShape cannot use from Python, but OCCT's own parallel switches are
reachable without new dependencies and ReShape leaves them off: `BRepCheck_Analyzer(S, true,
theIsParallel=false, ...)` (`kernel/checks.py:83`; header `BRepCheck_Analyzer.hxx:17-24, 53`),
`BOPAlgo_ArgumentAnalyzer` (`BOPAlgo_Options::SetRunParallel`, header 114) not set in
`kernel/selfint.py:77-82`, `BRepMesh_IncrementalMesh(..., isInParallel=False)` in
`kernel/selfint.py:167` and `kernel/tessellate.py:122` (parameter exists, default False).
`BRepExtrema_DistShapeShape::SetMultiThread` (header 162) matters only for multi-face arguments
(`queries.reference_distance`). -> C.6.

#### B.12 `opt` module

`PSO`, `GradientDescent`/`ArmijoRule`, `IneqOpt` are generic textbook implementations (BSD); scipy
covers them. Only `SurfaceMeetingPoint` is relevant (B.7). Evidence: read (headers), relevance none
otherwise.

#### Other observations (not ranked; each under 1 h)

- **Latent negative index** (read): `kernel/update.py:200-201` and `kernel/convert.py:363-364` use
  `FindIndex(topexp.LastVertex(e)) - 1`; an edge without a REVERSED vertex gives a null vertex,
  `FindIndex` returns 0 and NumPy silently addresses the last vertex (`-1`). AS checks this case
  (`HasDistinctVertexOrientations`). Guard: raise `KernelError` if an index is < 0. Undecided whether
  BRepCheck rejects such edges first; test: build an edge with two FORWARD vertices via `BRep_Builder`,
  run `BRepCheck_Analyzer`.
- `kernel/checks.py:147` uses the sewing-forecast constructor of `ShapeAnalysis_FreeBounds` on a solid;
  the "actual free bounds" constructor (shells, `ShapeAnalysis_Shell`) is the direct tool
  (header 84-90). Keep unless timing shows S2 matters.
- Tolerance map for Check Geometry: AS bins stored tolerances (linear); a log-binned per-entity list
  with ids would let the CAD repair UI highlight inexact edges (capability).
- AS `Utils::Bounds` (2925-2926) and `SampleFace` (float grid, 3D tolerance as UV tolerance) have small
  defects; ReShape's `bounding_box` (`kernel/queries.py:73-85`, `AddOptimal`, no triangulation) is
  correct.

---

### C. Ranked improvement candidates

#### C.1 Reuse the point-projection structures per face (and per edge) in `BRepDistance` / `FaceProjector`
- **What**: per face, one `GeomAPI_ProjectPointOnSurf` initialised once with
  `Init(surface, *surface.Bounds())` (identical domain to today's `Init(P, S)`, which also uses
  `Surface->Bounds()`), then `Perform(P)` per point; per edge one `Extrema_ExtPC` initialised once.
  Where: `kernel/queries.py:249-293`, `kernel/projection.py:84-113`.
- **Benefit**: speed of Mode 3 association (every FE node), deviation validation, Check Geometry
  target deviation; results should be bit-identical (same grid, same algorithm).
- **Evidence**: per-point `Init` at `queries.py:263`, `projection.py:88`, per-call `Initialize` at
  `queries.py:286`, `projection.py:106`; OCCT `GeomAPI_ProjectPointOnSurf.hxx:99` ("for many points"),
  `Extrema_GenExtPS.hxx:150-175` (grid and UB-tree cached behind `myInit`); AS uses the reuse pattern
  (`asiAlgo_AppSurfUtils.cpp:381-389`). Evidence level: partly read (OCCT .cxx not available).
- **Effort / risk**: 2-3 h; low (keep per-point Init for surfaces whose `Bounds()` are infinite if the
  test shows any difference).
- **Test**: 2 000 points near a NurbsConvert'ed SimJEB part and 500 near an analytic part: max
  |d_new - d_old| (expect 0 or <= 1e-12 mm), same face/edge ids, wall time old vs new.

#### C.2 Vectorised broad phase for the absolute S4 check
- **What**: in `validation/selfint.py`, store each face's sample box once in `_samples`, and in
  `_run_level` compute the non-adjacent box gap `|max(lo - hi, 0)| - h_cov_i - h_cov_j` row-wise for all
  `j > i` (as `validation/relstages.py:228-255` already does), calling `_pair_nonadjacent` only for pairs
  the box does not clear. Same formula, same verdicts, same margins.
- **Benefit**: speed of Mode 1 `solid_checks` and CAD-repair Check Geometry on many-face solids; may
  let `MAX_S4_FACES` (`recon/reconstruct.py:245`) rise and fewer checks end `inconclusive` by time cap.
- **Evidence**: per-pair recomputation of four reductions over up to 60 000 points per face
  (`selfint.py:156-157`), pure-Python pair loop (`:345-360`); AS analog `asiAlgo_BVHIterator2` (idea).
  Level: read (ReShape); magnitude inferred.
- **Effort / risk**: 2-3 h; low (frozen rule untouched: parameters and decision order unchanged).
- **Test**: `independent_check` on 3 solids (~50, ~500, ~2 000 faces): `components` lists identical,
  wall time before/after.

#### C.3 Optimisation-based curve-on-surface maximum for measured tolerances
- **What**: in `kernel/update._set_tolerances` (375-376) and `kernel/projection.edge_curve_deviation`
  (241-243) take `max(sampled, BRepLib_CheckCurveOnSurface(edge, face).MaxDistance())`; optionally
  report `BRepCheck_Analyzer(shape, True, False, True)` (exact) next to S1 as a diagnostic first, S1
  decision unchanged.
- **Benefit**: robustness: entity tolerances cover deviations between the 23-257 samples (the VS2
  between-sample failure mode), so the delivered B-Rep stays valid for exact checkers and other CAD
  systems; strengthens, never weakens S6. Provenance: OCCT-native; AS has no equivalent (it only reads
  stored tolerances).
- **Evidence**: `BRepLib_CheckCurveOnSurface.hxx:20-72`, `BRepCheck_Analyzer.hxx:42-47`, pythonocc
  `BRepLib.pyi:171-182`; ReShape docstring "no claim between them" (`projection.py:230`). Level: read.
- **Effort / risk**: 2 h; medium: tolerances may rise slightly (more S6 warnings), extra time per edge.
- **Test**: 5 Mode 3 cases at 0.10 mm: per edge sampled vs exact maximum, count edges where exact >
  1.02 x sampled, S1 default vs exact verdict, time of `_set_tolerances`.

#### C.4 Tikhonov-regularised snapping onto kept analytic faces
- **What**: replace the minimum-norm step in `geometry/primitives.snap_to_primitives` (184-186) by the
  regularised GN `(J^T J + mu^2 I) dY = -(J^T f + mu^2 (Y - Y0))` (batched 3x3 solves), with mu
  dimensionless (~0.1-0.3); in `kernel/update.py:250-253, 266-268` keep the cap as a backstop but accept
  the bounded partial snap per sample instead of rejecting the whole edge.
- **Benefit**: geometry quality: smaller edge/vertex tolerances on near-tangent kept-face edges (G1
  fillets), fewer kept-face reverts, more analytic faces preserved.
- **Evidence**: AS `asiAlgo_SurfaceMeetingPoint.h:44-58` (ill-posedness `delta/sin(theta)`, fraction
  `sin^2/(sin^2 + mu^2)`), `.cpp:70-101`; ReShape binary cap at `update.py:251, 267`, damping 1e-10 at
  `primitives.py:184`. Level: read; benefit undecided.
- **Effort / risk**: 3-4 h; medium (moves kept-face vertices and edges; must keep S6/revert logic).
- **Test**: 3-5 Mode 3 cases with fillets tangent to kept planes/cylinders: rejected snaps, max edge
  tolerance, kept faces reverted, nodal misfit, before/after.

#### C.5 Measured tessellation deviation instead of the nominal deflection
- **What**: add to `kernel/tessellate.FaceMesh` the measured per-face deviation (centroid and mid-sides
  vs `S(u, v)`, edge polygon midpoints vs the curve, as AS does), and use it instead of `defl` in
  `kernel/arrangement.check_against_mesh` (266-279).
- **Benefit**: robustness of Mode 1/2 mesh-vs-solid acceptance (no spurious accept or reject when
  `BRepMesh` exceeds its deflection).
- **Evidence**: AS `asiAlgo_MeshCheckDeviation.h:50-58`, `.cpp:162-250`; ReShape `arrangement.py:266-279`.
  Level: partly read (AS's factor 30 not verified on OCCT 8.0.1).
- **Effort / risk**: 3 h; low (only a margin changes; Python evaluation cost ~4 surface evaluations
  per triangle, can be restricted to faces near the limit).
- **Test**: tessellate 5 Mode 1/2 results at their `check_against_mesh` deflection, report max measured
  deviation / `defl` per surface type; if > 1 anywhere, rerun `check_against_mesh` with the measured
  margin and compare outcomes.

#### C.6 Enable OCCT's internal parallelism in checkers and meshing
- **What**: `BRepCheck_Analyzer(shape, True, True)` in `kernel/checks.py:83` (and `face_status`,
  `update.invalid_faces`), `an.SetRunParallel(True)` in `kernel/selfint.py:77-82`, `parallel=True` in
  `kernel/tessellate.py` callers and `kernel/selfint.py:167` **only if** the triangulation is identical
  (the S4 frozen rule depends on it).
- **Benefit**: speed of S1, the reported kernel SI analysis and tessellation on large shapes; no new
  dependency (AS reaches the same with TBB/OCCT parallel flags).
- **Evidence**: OCCT headers `BRepCheck_Analyzer.hxx:17-24, 53`, `BOPAlgo_Options.hxx:114`; ReShape
  calls with defaults (read). Level: read; gain undecided.
- **Effort / risk**: 1 h; low for BRepCheck/BOP (same statuses expected), medium for meshing
  (determinism must be shown).
- **Test**: 3 large shapes: S1 statuses and kernel SI reports identical with/without parallel;
  triangulations identical (node/triangle arrays equal); wall time.

## 11. Area 8: NURBS core and numerical methods (Mobius `bspl`, `core`, `geom` primitives, `cascade`; AS `asiAlgo/opt`) against ReShape

Path prefixes: `M:` = `references/AnalysisSitus/deps/mobius/src/`, `AS:` = `references/AnalysisSitus/src/`,
`RS:` = `src/reshape/`. Line numbers are those of the files as read. Evidence levels: **read** (both sides
read), **partly read**, **inferred**. Nothing was built or run; all magnitudes are derived on paper.

### Findings in brief

1. **Basis evaluation**: both sides implement Piegl–Tiller A2.2/A2.3; ReShape's is vectorised over points.
   Nothing to port. Both silently mis-handle derivative order > degree (latent only).
2. **Model coverage**: Mobius B-splines are non-rational and clamped-only, with no degree elevation and no
   periodic support. Its OCC conversion drops the weights without any warning. ReShape handles rational,
   periodic, elevation and domain extension.
3. **Point inversion**: Mobius `core_Newton2x2` has no pivot guard, no PD check and a single seed. It is weaker than every ReShape inversion path.
   By contrast, ReShape's `FreeformSurface._newton` returns the *normal component* of the residual as the
   distance. That component underestimates the distance at clamped or unconverged feet, and it feeds the
   acceptance tests (candidate C1).
4. **Regularisation**: Mobius integrates bending energy exactly per span with Gauss–Legendre. Its surface
   fairing uses only 3 nodes for bicubic surfaces, so it under-integrates them (−16 % on degree-6 terms).
   ReShape penalises index-space second differences. These are equivalent to the exact energy on uniform
   interior knots (within a factor of 1–3). They are not knot-invariant: the null space is wrong at clamped
   ends, non-uniform knots produce a spurious curvature `(h_{i+4}−h_{i+1})/(3h̄²)`, and the weight relative
   to physical energy scales as `(h_i/h̄)³` (candidate C2).
5. **Linear least squares**: Mobius `geom_ApproxBSurf` assembles a dense normal matrix pair by pair over all
   points, at O(n_poles²·N), and solves it with dense QR, at O(n_poles³). ReShape uses sparse normal equations
   with SuperLU (banded ordering for closed surfaces) and QR/TSVD in the morph. ReShape is algorithmically far
   cheaper. Within ReShape, `lsqi` re-factors all data rows at every multiplier rung (candidate C4).
6. **Nonlinear least squares**: Mobius LM forms the normal equations and solves them by LDLᵀ, with
   projection, analytic Jacobians and a Taylor test. ReShape uses scipy MINPACK LM, which is QR-based (better
   conditioned) but uses finite-difference Jacobians. Its `max_nfev=120` therefore caps the iterations at about
   120/(n+1), i.e. ≈15 for the torus (candidate C3).
7. **Mobius defects found** (do not port as-is):
   - uninitialised accumulators in the grid centripetal parameterisation;
   - surface knot insertion refuses legal insertions when p ≠ q;
   - `SurfaceOfRevolution` ignores the axis position;
   - pinned poles in `ApproxBSurf` are not constrained;
   - `KnotsAverage` D1/D2 hard-codes p = 3;
   - `UnifyBCurves` neither elevates degree nor tolerates knot rounding.

---

### A. Inventory

Licence key: **BSD-3** (Slyadnev or OPEN CASCADE SAS under BSD terms; portable with attribution),
**LGPL-2.1** (OCCT; do not copy), **OCCT-derived** (BSD header but code states or appears copied from OCCT; do not
copy), **Haines/GG** (Graphics Gems code, permissive, no explicit licence header), **Khronos** (MIT-style).
Deps: Mobius core = `core` only (STL); "Eigen" = needs Eigen (not allowed as a ReShape runtime dependency; numpy/scipy
equivalents exist).

#### A1. Mobius `bspl` (43 files)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| bspl/bspl.h, bspl.cpp | `bspl::M, N, NumberOfKnots, Check, CheckClampedKnots, SerialIndexFromPair, PairIndicesFromSerial`; `mobiusBSpl_MaxDegree 25` | index bookkeeping, clamped check | BSD-3 | core | low (trivial) |
| bspl/bspl_excMaxDegreeViolation.h | exception | degree > 25 | BSD-3 | core | none |
| basis/bspl_FindSpan.h/.cpp | `bspl_FindSpan::operator()` | binary-search span (A2.1 variant) | BSD-3 | – | medium (compare) |
| basis/bspl_EffectiveN.h/.cpp | `bspl_EffectiveN::operator()` | non-zero basis values (A2.2) | BSD-3 | – | medium (compare) |
| basis/bspl_EffectiveNDers.h/.cpp | `bspl_EffectiveNDers::operator()` | basis derivatives (A2.3), optional memory arena | BSD-3 | core_HeapAlloc | medium (compare) |
| basis/bspl_N.h/.cpp | `bspl_N::operator()` | recursive Cox–de Boor, O(2^p), "not optimal" | BSD-3 | – | low (inferior) |
| basis/bspl_NDiscrete.h/.cpp | `bspl_NDiscrete` | samples one basis function (plotting); chord strategy NYI | BSD-3 | bspl_N | none |
| basis/bspl_Decompose.h/.cpp | `bspl_Decompose::operator()` | Bézier decomposition (A5.6) | BSD-3 | – | low (not needed) |
| basis/bspl_InsKnot.h/.cpp | `bspl_InsKnot::operator()` (curve, surface) | r-fold knot insertion (A5.1/A5.3) | BSD-3 | core_HeapAlloc | medium (compare) |
| basis/bspl_RefineKnots.h/.cpp | `bspl_RefineKnots::operator()` | knot refinement (A5.4) | BSD-3 | bspl_FindSpan | low |
| basis/bspl_KnotMultiset.h/.cpp | `bspl_KnotMultiset` (Unite/Subtract/Inject/Convert) | knot multiset algebra, exact `==` | BSD-3 | – | low |
| basis/bspl_MultResolver.h/.cpp | `bspl_MultResolver::Resolve` | knots → (value, multiplicity), DBL_EPSILON abs | BSD-3 | – | low |
| basis/bspl_UnifyKnots.h/.cpp | `bspl_UnifyKnots::operator()` | knots to insert to make vectors compatible | BSD-3 | KnotMultiset | medium (compare lofting) |
| basis/bspl_ParamDirection.h | enum | U/V selector | BSD-3 | – | none |
| laws/bspl_ScalarLaw.h | abstract `Eval, Eval_D1` | 1D scalar law | BSD-3 | core | none |
| laws/bspl_ConstLaw.h/.cpp | `bspl_ConstLaw` | constant law | BSD-3 | core | none |
| laws/bspl_HermiteLaw.h/.cpp | `bspl_HermiteLaw` | 4 cubic Hermite blending polynomials (Coons cubic) | BSD-3 | core | low (other area) |
| parameterization/bspl_ParamsUniform.h/.cpp | `Calculate(n, t)` | uniform parameters | BSD-3 | – | low |
| parameterization/bspl_ParamsChordLength.h/.cpp | `Calculate` (curve, grid), `Calculate_V` | chord-length, grid averaging (P&T 9.2.5) | BSD-3 | core | medium (compare) |
| parameterization/bspl_ParamsCentripetal.h/.cpp | `Calculate` (curve, grid), `Calculate_V` | centripetal (Lee); grid variant uses uninitialised sums | BSD-3 | core | medium (compare) |
| parameterization/bspl_ParamsSelection.h | enum (Uniform/ChordLength/Centripetal/Exponent) | selector; Exponent NYI | BSD-3 | – | none |
| parameterization/bspl_KnotsUniform.h | `Calculate(n,p,m,U)` | uniform clamped knots on [0,1] | BSD-3 | – | low |
| parameterization/bspl_KnotsAverage.h/.cpp | `Recognize`, `Calculate` | interpolation knot averaging (P&T 9.8) ± end derivatives | BSD-3 | – | medium (compare) |
| parameterization/bspl_KnotsSelection.h | enum | selector | BSD-3 | – | none |
| bspl/CMakeLists.txt | – | build | – | – | none |

#### A2. Mobius `core` (excluding `core/occ`)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| core.h/.cpp | `core::str` helpers, type aliases, `t_ptr` | utilities | BSD-3 | – | none |
| core_excMaxGaussPtsExceeded.h, core_excMsgInit.h | exceptions | – | BSD-3 | – | none |
| base/core_Integral.h/.cpp | `ComputeRect`, `gauss::GetPointsMax/GetPoints/GetWeights/Compute` (1D, 2D) | Gauss–Legendre ≤ 61 points, tensor 2D by nesting | BSD-3 header; table/indexing appear OCCT-derived (`math::GaussPoints`, max 61) | – | high (energy integration) |
| base/core_Newton2x2.h | `core_Newton2x2::Perform/internalPerform` | 2×2 Newton with domain snapping | BSD-3 | core | high (inversion) |
| base/core_Precision.h/.cpp | `Resolution3D 1e-6`, `Resolution2D 1e-8`, `Infinity 1e100` | absolute tolerances | BSD-3 | – | low |
| base/core_Continuity.h | enum C0..CN | – | BSD-3 | – | none |
| base/core_UnivariateFunc.h, core_TwovariateFunc.h, core_TwovariateFuncWithGradient.h, core_TrivariateFunc.h | abstract functions | integrands/objectives | BSD-3 | – | low |
| base/core_ILogger.h, core_IProgressNotifier.h | logging/progress | – | BSD-3 | – | none |
| base/core_OBJECT.h/.cpp, core_Ptr.h/.cpp | ref-counted base, intrusive pointer | – | BSD-3 | – | none |
| base/core_Vars.h | `core_VarBase/Int/Real...` | named variables | BSD-3 (OPEN CASCADE SAS copyright) | – | none |
| base/core_PackedMapOfInteger.h/.cpp | packed int map | "Copied from OpenCascade" (header comment) | OCCT-derived | – | none |
| base/core_PointInPoly.h/.cpp | Haines ptinpoly (crossings, angle sum, grid...) | 2D point-in-polygon | Haines/GG | – | none (OCC classifier used) |
| blas/core_SolveLinearSystem.h/.cpp | `operator()(A,b,x,dim)` | dense `colPivHouseholderQr` | BSD-3 | Eigen | medium (compare) |
| blas/core_SolveCovarianceEigens.h/.cpp | `operator()(pts, center, Dx, Dy, Dz)` | covariance + general EigenSolver (PCA) | BSD-3 | Eigen | medium (compare) |
| optim/core_LMFunction.h/.cpp | `core_LMFunction` (`Evaluate, Project`), `CheckJacobian`, `core_LMJacobianReport` | LM objective with analytic J; Taylor-order Jacobian test | BSD-3 | Eigen | high |
| optim/core_LMSolver.h/.cpp | `core_LMSolver::Perform`, `core_LMOptions` | projected Levenberg–Marquardt | BSD-3 | Eigen | high |
| optim/core_LMStatus.h | enum | exit reasons | BSD-3 | – | low |
| primitives/core_XYZ, core_UV, core_Axis, core_BBox, core_BBox2d, core_Color, core_IsoTransform, core_IsoTransformChain, core_Quaternion (.h/.cpp) | vector types, boxes, rigid transforms, quaternions | basic math types | BSD-3 | – | none (numpy) |
| utils/core_HeapAlloc.h/.cpp | `core_HeapAlloc`, `core_HeapAlloc2D` | memory arenas to avoid allocation in evaluation loops | BSD-3 | – | low (C++ only; numpy vectorisation is the analogue) |
| utils/core_Chronometer, core_Timer, core_TimeStamp, core_MemChecker | timing/memory | – | BSD-3 | – | none |
| utils/core_JSON, core_JsonValue, core_StringBuffer, core_FileDumper | JSON/IO | – | BSD-3 | – | none |
| core/CMakeLists.txt | – | build | – | – | none |

#### A3. Mobius `core/occ` (≈200 files, all LGPL-2.1 OCCT copies; inventory only)

| group | files | what it is | licence | relevance |
|---|---|---|---|---|
| gp | `gp*.cxx/.hxx/.lxx` (gp, Ax1/2/2d/3, Circ, Cone, Cylinder, Dir/2d, GTrsf/2d, Lin/2d, Mat/2d, Pln, Pnt/2d, Quaternion(+NLerp/SLerp), Sphere, Torus, Trsf/2d, TrsfForm, Vec/2d, XY, XYZ) | OCCT geometric primitives | LGPL-2.1 | none (pythonocc available) |
| ElSLib | ElSLib.cxx/.hxx | elementary-surface evaluation/inversion | LGPL-2.1 | none |
| Intf | Intf, Intf_Interference, Intf_InterferencePolygon2d, Intf_Polygon2d, Intf_SectionLine/Point, Intf_TangentZone, Intf_Seq*/Array1OfLin, Intf_PIType | 2D polygon interference | LGPL-2.1 | none |
| Bnd | Bnd_Box2d | 2D box | LGPL-2.1 | none |
| NCollection | Array1, BaseAllocator, BaseList, BaseMap, BaseSequence, DataMap, DefaultHasher, DefineAlloc, IncAllocator, List, ListNode, Map, Sequence, Shared, StlIterator, TListIterator/Node, TypeDef | containers | LGPL-2.1 | none |
| OSD | OSD, OSD_Exception_* (19 headers), OSD_PThread, OSD_Parallel(+_Threads), OSD_SignalMode, OSD_Thread, OSD_ThreadFunction, OSD_ThreadPool | threads, signals | LGPL-2.1 | none |
| Standard | Standard_* (≈60 files: Handle, Transient, Type, Failure, ErrorHandler, MMgr*, Mutex, Condition, Strtod, Real, Integer...) | kernel base | LGPL-2.1 | none |
| misc | occMathDefs.hxx | math macros | LGPL-2.1 | none |

#### A4. Mobius `geom` (in-scope files only; Coons, Gordon, skinning, fairing and approximation are other areas, read here only for numerics)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| primitives/geom_BSplineCurve.h/.cpp | `Eval, Eval_D1, Eval_Dk, K, CheckContinuityByKnots, InvertPoint, InsertKnot, RefineKnots, Split, ReparameterizeLinear, ComputeStrainEnergy, SplitToBezier, ConcatenateCompatible, MakeBezier`; helper `geom_CuuSquared`, `BSplCurveProj::F/dF/g` | non-rational clamped B-curve | BSD-3 | core, bspl | high |
| primitives/geom_BSplineSurface.h/.cpp | `Eval, Eval_D1, Eval_D2, InvertPoint, InsertKnot_U/V, Iso_U/V, ComputeBendingEnergy, ExchangeUV, ConcatenateCompatible, FindMaxSpan_U/V, GetContinuity, Compare`; helpers `geom_ThinPlateEnergies`, `BSplSurfProj::func_f/func_g/Newton2x2` | non-rational clamped B-surface | BSD-3 | core, bspl | high |
| primitives/geom_Curve.h/.cpp, geom_Surface.h/.cpp, geom_Geometry.h/.cpp | abstract bases (`Eval`, bounds, parameter ranges) | interfaces | BSD-3 | core | low |
| primitives/geom_Line.h/.cpp | `geom_Line` | infinite line | BSD-3 | core | none |
| primitives/geom_PlaneSurface.h/.cpp | `Eval, Iso_U/V, InvertPoint, ToBSurface, TrimByPoints` | plane, inversion by dot products | BSD-3 | bspl | low |
| primitives/geom_SurfaceOfRevolution.h/.cpp | `Eval, GetMeridian` | revolution surface (axis position ignored in `Eval`) | BSD-3 | core_Quaternion | low |
| common/geom_UnifyBCurves.h/.cpp | `AreCompatible, Perform` | make curves knot-compatible for skinning | BSD-3 | bspl | medium (compare) |
| interpolation/geom_InterpolateCurve.h/.cpp | `Perform, Interp` (A9.1 ± end derivatives) | global curve interpolation, dense QR | BSD-3 | bspl, Eigen | medium (compare) |
| (read for numerics) approximation/geom_ApproxBSurf*.cpp, fairing/geom_FairBSurf*.h/.cpp, fairing/geom_FairBCurve*.cpp | normal-matrix and energy assembly | – | BSD-3 | Eigen | high (numerics) |

#### A5. Mobius `cascade` (14 files)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| cascade.h/.cpp | `GetOpenCascadeBCurve/BSurface/Plane/RevolSurf/Face/Wire`, `GetMobius*`, `GetMobiusPgon*` | Mobius ↔ OCC conversions | BSD-3 | OCC | medium (compare convert) |
| cascade_BSplineCurve.h/.cpp | `DirectConvert, ReApproxMobius`, evaluator `cascade_BSplineCurve_Eval` | curve conversion; AdvApprox re-approximation (orders 1–2 NYI) | BSD-3 | OCC | medium |
| cascade_BSplineSurface.h/.cpp | `DirectConvert` | surface conversion (weights dropped, periodic unsupported) | BSD-3 | OCC | medium |
| cascade_MultResolver.h/.cpp | `GetOpenCascadeKnots/Mults` | flat knots → OCC knots + mults | BSD-3 | OCC | low |
| cascade_JSON.h/.cpp | `cascade_JSON` | OCC B-splines ↔ JSON | BSD-3 | OCC | none |
| cascade_Polygon.h, cascade_PolygonPart.h, cascade_Triangulation.h | converters | nesting polygons, triangulations | BSD-3 | OCC | none |
| CMakeLists.txt | – | build | – | – | none |

#### A6. Mobius `nest`, `visu`, `test` (inventory only)

| file / group | classes | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| nest/algo/nest_BLF | `nest_BLF` | bottom-left-fill nesting heuristic | BSD-3 | core, geom | none |
| nest/algo/nest_Utils, nest_VariantFactory, nest_VariantFilter | helpers | rotated-part variant cache, placement reports | BSD-3 | core | none |
| nest/primitives/nest_Direction, GridPattern, GridPt, Nbh, Part, Pos, Sheet, SheetGrid, SuperPart | data types | 2D sheets, grids, parts | BSD-3 | core, geom | none |
| nest/interop/nest_JSON, nest/nest.h, CMakeLists | IO | – | BSD-3 | core | none |
| visu/actors/bspl (ActorBSplBasis, ActorBSplBasisDers, ActorFunction, ActorFunctionLevels) | OpenGL actors | basis plots | BSD-3 | OpenGL | none |
| visu/actors/geom (13 actors: BSplCurve, BSplSurface, BezierOnRailsSurface, InsensitiveSurface, KleinBottle, Line, PolyLine, PositionCloud, SectionCloud, SphereSurface, Surface, SurfaceOfRevolution, VectorField, DataPositionCloud), actors/misc (CartesianAxes), actors/nest (Polygon, PolygonPart, Sheet, DataPolygon, DataPolygonPart), actors/poly (Mesh) | OpenGL actors | viewer | BSD-3 | OpenGL | none |
| visu/commands/console (7: Dump, Exit, Explode, HelloWorld, List, Pload, Save), commands/view (42: Actors … Unify, incl. InsertKnot, RefineKnots, Reparam, SplitCurve, Interpc01–03, InterpSurf, Fit) | console commands | test-bed UI | BSD-3 | OpenGL, Win32 | none |
| visu/engine (≈25 classes: Actor, Camera, Scene, Picker, CommandQueue/Repo, ConsoleWindow, ViewWindow, VarRepo, …), engine/GL/glext.h, wglext.h | viewer engine | – | BSD-3; GL headers Khronos; ARB_Multisample.h credits NeHe/McAnlis | OpenGL | none |
| test/bspl: test_Decompose, EffectiveN, EffectiveNDers, FindSpan, InsKnot, KnotMultiset, KnotsAverage, KnotsUniform, N, ParamsCentripetal (curve only), ParamsChordLength (curve + grid), ParamsUniform, UnifyKnots | unit tests | **no tests**: RefineKnots, MultResolver, NDiscrete, laws, grid centripetal | BSD-3 | – | low (reference cases) |
| test/core: test_Core, Integral, IsoTransform, LMSolver (14 cases: Jacobian checker, Rosenbrock, Powell singular, Brown badly scaled, box, start outside box, partial projection, zero/non-zero residual, zero J, underdetermined, NaN, max iterations, determinism), Quaternion, XYZ | unit tests | **no tests**: Newton2x2 (only through InvertPoint), SolveLinearSystem, CovarianceEigens | BSD-3 | – | low (LM test set is a good template) |
| test/geom: ApproxSurf, BSplineCurve, BSplineSurface (InvertPoint, InsertKnot_V, ComputeBendingEnergy), FairCurve, FairSurf, InterpolateCurve, JSON, Line3D, MakeBicubicBSurf, PlaneSurface, PointOnLine, PositionCloud, SkinSurface; test/nest: NestingPart; test/poly: Mesh, SVO; harness test_Main, CommonFacilities, CaseIDs, ProgressNotifier | unit tests | **no tests**: UnifyBCurves directly, SurfaceOfRevolution | BSD-3 | – | low |

#### A7. AS `src/asiAlgo/opt` (18 files)

| file | classes / functions | what it does | licence | deps | relevance |
|---|---|---|---|---|---|
| asiAlgo_SurfaceMeetingPoint.h/.cpp | `Residual::Evaluate/Project`, `Perform` (2 overloads) | point on S_A ∩ S_B ∩ station plane near a guess, LM with Tikhonov term | BSD-3 | OCC, Mobius LM, Eigen | medium |
| asiAlgo_GradientDescent.h/.cpp | template `Perform` | steepest descent ± Armijo | BSD-3 | – | low |
| asiAlgo_ArmijoRule.h/.cpp | template `Perform` | backtracking line search (β 0.2, μ 1e-2) | BSD-3 | – | low |
| asiAlgo_Function.h/.cpp, asiAlgo_FunctionWithGradient.h/.cpp | abstract objectives | – | BSD-3 | – | none |
| asiAlgo_IneqOpt.h/.cpp, asiAlgo_IneqOptParams.h/.cpp, asiAlgo_IneqSystem.h/.cpp | Prilutskii multicriteria resource distribution; relaxation solver for linear inequalities | test command only | BSD-3 | OCC, ActiveData | none |
| asiAlgo_PSO.h/.cpp | particle swarm optimiser | global heuristic | BSD-3 | BullardRNG | none |

---

### B. Deep dives (high and medium items)

#### B1. Basis functions and span search (read)

**Mobius.**
- `M:bspl/basis/bspl_FindSpan.cpp:66-118` is a binary search over the whole knot vector. The end cases are
  `u ≤ U[0]` → `p` and `u ≥ U[n+1]` → `n`. It returns the largest `i` with `U[i] ≤ u`.
- `bspl_EffectiveN.cpp:41-91` is A2.2. Its stack arrays are sized `mobiusBSpl_MaxDegree = 25` (`bspl.h`).
- `bspl_EffectiveNDers.cpp:47-183` is A2.3. On every call it memsets a 25×25 `ndu` table (5 KB). An arena
  (`core_HeapAlloc2D`) can be passed in to avoid heap allocation of the `a` rows.
- `bspl_N.h:49-100` is recursive Cox–de Boor: about 2^p calls, each repeating `FindSpan`, with absolute 1e-10
  special cases. Its header comment calls it "not optimal". It is nevertheless what `geom_InterpolateCurve.cpp:343`
  (and `geom_InterpolateSurface`) use to fill their matrices.

**ReShape.** `RS:geometry/bspline.py:31-81 basis_ders` is A2.3, vectorised over m points with arrays of shape
`(p+1, p+1, m)`. The span comes from `searchsorted(side="right")` clipped to `[p, len−p−2]`, which has the same
semantics as `FindSpan` for clamped vectors, right end included.

**Comparison.** Same algorithm, same denominators. All A2.2/A2.3 denominators are knot differences
`u_{i+a} − u_{i−b}` (a ≥ 1, b ≥ 0) that contain the current non-empty span, so neither side can divide by zero,
including for points outside the domain. `bspline._extend_axis0` (`:347`) relies on that.

Neither side handles derivative order `k > p`:
- Mobius indexes `ndu[pk+1][rk]` with `pk+1 ≤ 0` (`bspl_EffectiveNDers.cpp:142`), which is undefined behaviour.
- ReShape's numpy negative indexing wraps silently and gives wrong values.

Current ReShape callers stay within `nd ≤ p`: `bspline.py:149` (nd ≤ 1), `bcurve.py:59` (nd ≤ 1),
`bsurface.py:63` (nd ≤ 2 with p = 3), `freeform.py:265` (nd 0). The p = 0, nd = 1 case returns zero correctly
(empty loops, `fac = 0`). The defect is latent for p = 1 with nd = 2. The fix is to zero rows k > p (C5).

**Performance.** ReShape's single vectorised pass is the numpy analogue of Mobius' arenas. Porting gains nothing.
Licence: BSD-3; nothing to port.

#### B2. Knot insertion, refinement, decomposition, unification (read)

**Mobius.**
- `bspl_InsKnot.cpp:39-91` inserts a knot r times at once on a curve (A5.1). The surface version at `:95-256`
  precomputes the alphas once for all rows.
  - **Defect:** `:114 if (r + s > p || r + s > q) return false` also tests the *other* direction's degree. A U
    insertion on a surface with q < r+s (for example p = 3, q = 1) is refused although it is legal.
  - The multiplicity is counted with exact `==` (`geom_BSplineSurface.cpp:943-990`).
- `bspl_RefineKnots.cpp:50-106` is A5.4. `bspl_Decompose.cpp:39-127` is A5.6.
- `bspl_KnotMultiset.cpp:63, 239` uses exact `==`. `bspl_MultResolver.cpp:57` uses an absolute DBL_EPSILON.
- `bspl_UnifyKnots.cpp:41-64` computes `X_i = (∪_{j≠i} U_j) − U_i`.
- `geom_UnifyBCurves.cpp:90-150` maps every curve to [0,1] (`ReparameterizeLinear`), then refines. It has no
  degree elevation: `AreCompatible` notices a degree mismatch, but `Perform` still only refines knots. It is also
  exposed to rounding: after the affine map, 0.3 and 0.30000000000000004 become two knots with a 1e-17 span (an
  almost singular basis), and the union of all section knot vectors inflates the pole count.

**ReShape.**
- `bspline.py:236-249 _insert_one` is Boehm insertion of a single knot, with multiplicity `|k−x| < 1e-14`.
  `insert_knots` is at `:252-260` and `refine_to_spans` (midpoints of the longest spans) at `:263-279`. The curve
  versions are `bcurve.py:119-132`.
- Exact elevation and clamping: `_reparam_axis0` (`:296-313`, collocation at Greville abscissae) and
  `clamp_and_elevate` (`:320-332`, which also handles unrolled periodic forms). `extend_domain` is at `:354-366`.
- Lofting does not unify per-section curves. `sections.loft` (`:406-417`) fits one tensor-product least squares
  on common u knots laid out from a curvature profile (`_profile :371-389`, `tube._layout :358-367`).

**Comparison.**
- Insertion is equivalent (exact up to rounding).
- ReShape additionally has degree elevation, periodic handling and domain extension. Mobius refuses unclamped
  vectors (`geom_BSplineSurface.cpp:1323-1327`).
- For lofting, Mobius' unification route grows the poles with the union of the section knots. ReShape avoids
  that by design, since its common knots are chosen rather than unified.
- Shared minor fragility: knot identity uses absolute 1e-14 (ReShape) or exact `==` (Mobius). It is benign in
  ReShape because OCC deduplicates knots, and `freeform._knots` (`:246`) and `tube._layout` (`:365`) guard a
  1e-6 minimum span.

Nothing to port.

#### B3. Knot vector construction (read)

**Mobius.**
- `bspl_KnotsUniform.h:70-115` gives uniform knots on [0,1].
- `bspl_KnotsAverage.h:89-150` is interpolation averaging (P&T Eq. 9.8), with D1/D2 end-condition variants.
  `:143` hard-codes `U[n+4]` (valid only for p = 3), and a TODO says "test this algo".
- There is no approximation knot placement (P&T Eq. 9.68–9.69) and no adaptive refinement in this scope.
- `geom_InterpolateCurve.cpp:284` throws "NYI" for `KnotsSelection_Uniform`, and `:247` throws for
  `ParamsSelection_Exponent`.
- `geom_ApproxBSurf` without an initial surface uses an average plane converted by `PlaneSurface::ToBSurface`
  with degree+1 poles, i.e. a single Bézier span (`geom_ApproxBSurf.cpp:321-345`).

**ReShape.**
- `freeform._knots` (`:236-248`) takes equal shares of `cdf = 0.4·t + 0.6·ECDF(parameters)` and falls back to
  uniform below a 1e-6 span. The refinement runs through fixed divisions (`:466-469`).
- `tube._layout` (`:358-367`) equidistributes `ρ = 0.85·prof/mean + 0.15`, where `prof = speed·(κ + k0)^{3/4}`
  (`density :314-355`, error model h ~ κ^{−3/4} for a cubic span). The global factor `K` grows by
  `(err/target)^{1/4}` clipped to [1.25, 2.5] (`:443`).
- Sections: u knots come from the curvature profile, v knots sit at the inner stations (`:411-412`), and
  stations are bisected where off (`:546-595`).

**Comparison.** These solve different problems. Averaging serves interpolation and guarantees
Schoenberg–Whitney. ReShape solves penalised least squares, where the penalty provides regularity. Note that v
knots at the data stations give stations+2 poles per column, so the penalty is what determines the poles past
the end stations (as the sections docstring says). ReShape's curvature-equidistributed placement has no Mobius
counterpart. Nothing to port.

#### B4. Parameterisation (read)

**Mobius.**
- Uniform: `bspl_ParamsUniform.h:69-90`.
- Chord length: curve at `bspl_ParamsChordLength.h:100-127`; grid at `:139-285` (P&T 9.2.5: per-isoline
  parameters averaged; the sums are zeroed at `:162-163`).
- Centripetal (Lee, √chord): curve at `bspl_ParamsCentripetal.h:78-104`; grid at `:117-250`.
  - **Defect:** in the grid variant, `d_isoU/d_isoV` are allocated with `doNullify = false` (`:137-138`; see
    `core_HeapAlloc.h Allocate`) and then accumulated with `+=` (`:148, :160`). The sums start from
    uninitialised memory.
  - That variant is used by `geom_InterpolateSurface.cpp:280` and is untested (`test_ParamsCentripetal.cpp:67,
    126` test only the curve variant).
- No variant guards a zero total length or a zero-length isoline (sphere pole rows), which gives a division by
  zero.

**ReShape.**
- `freeform.parametrise` (`:161-180`): PCA projection for a height field (tilt < 80°), else LSCM (`:71-119`, two
  pins, sparse normal equations). Flipped triangles are rejected.
- `tube.parametrise_tube` (`:191-282`): a Floater/Tutte harmonic map with floored cotangent weights
  (`:172-188`) on the cut-open disk.
- Sections: u = arc length from the anchor divided by the section length (`sections.py:363-364`); v = station
  height (`:449-450`).

**Comparison.** Mobius parameterises ordered point sequences or grids, whereas ReShape maps unordered mesh
regions, for which Mobius has nothing. For section polylines both offer chord-length-type parameters.
Centripetal is not invariant under resampling: refining a segment of length L into k pieces turns its weight √L
into k·√(L/k) = √(kL), while chord length converges to arc length. Section points are mesh-edge crossings whose
density varies by station, so centripetal u would disagree across stations. ReShape's arc length is the
consistent choice for a common-u loft followed by parameter correction. No port.

#### B5. Point inversion (read)

**Mobius, `core_Newton2x2.h:89-205`.** Newton on `F = (r·S_u, r·S_v)` with the full Hessian (`func_f`/`func_g`,
`geom_BSplineSurface.cpp:150-288`: `S_u·S_u + r·S_uu` etc.).
- The step is computed by elimination (`:149-152`). `v_next` divides by the determinant without a check, and
  `u_next` divides by `f_u` without pivoting: `f_u = 0` with `det ≠ 0` gives inf/NaN.
- There is no positive-definiteness test, so it can converge to maxima or saddles of the distance.
- Stopping:
  - `|f|, |g| < prec` is unscaled (units mm²/parameter); `ApproxBSurf` passes 1e-6.
  - A step below `Resolution2D = 1e-8` in absolute parameter units (`core_Precision.cpp:52`) stops the
    iteration and declares success, including when the iteration merely stalls.
  - At most 100 iterations.
- It runs two passes: first clamping every iterate to the domain, then unclamped with a final clamp (`:89-99`).
- The seed is the middle of the support of the closest control point (`geom_BSplineSurface.cpp:869-897`); there
  is only one seed.

**Mobius, other inversions.**
- Curve (`geom_BSplineCurve.cpp:501-547`): starts at the mid-parameter and applies raw `u −= f/df` (`:529`)
  without a `df` guard. Leaving the domain jumps to the *other* end (`:513-518`).
- `geom_PlaneSurface.cpp:158-168` computes dot products with D1, D2, which is correct only for orthonormal axes.
- `geom_ApproxBSurf.cpp:155` aborts the whole fit on a single inversion failure.

**ReShape.**
- `RS:recon/bsurface.py:137-176 _newton` uses the full Newton Hessian and falls back to Gauss–Newton where
  `det ≤ 1e-30` or `a ≤ 0` (`:154-158`), which is a PD safeguard. It clips periodic u steps to a quarter turn
  (`:161-162`), has an optional trust region (`:163-169`), clips or wraps every iterate, and runs 12 iterations
  with an active set (stop at |Δ| < 1e-12).
- `closest` (`:83-120`) seeds from the 6 nearest region vertices, then a 200×200 surface grid for points still
  beyond `RESEED_MM`. `newton` (`:122-135`) retries the other sheet at a C0 seam.
- Mode 3: `bspline.project_points` (`:200-220`) is Gauss–Newton with a relative det guard, 8 fixed iterations,
  no convergence test and a Euclidean distance.
- `bcurve.Curve.project` (`:89-107`) is Newton with a finite-difference second derivative (h = 1e-7 of the
  range) and 8 fixed iterations.
- B-Rep queries go through OCC: `GeomAPI_ProjectPointOnSurf` and `Extrema_ExtPC` (`kernel/projection.py:87-113`),
  which return all extrema.

**Comparison.** ReShape has every safeguard Mobius lacks: PD fallback, determinant guard, multi-seed with a
global grid, periodic and seam handling, trust region. Nothing to port.

**ReShape defect found by contrast.** `_newton` returns `einsum((X−S), n)` (`bsurface.py:173-176`): the normal
component of the residual. It equals ±|X−S| only at an interior stationary foot. At a foot clamped to the
parameter box, a foot on the wrong sheet of a C0 seam, or an unconverged foot after 12 iterations,
`|(X−S)·n| < |X−S|`. For example, a facet midpoint at tangential offset t beyond the box edge and height z
reports |z| instead of √(z²+t²).

This value is the residual used by:
- the vertex test (`fits.dist_bspline :81-83` → `_finish` max_resid);
- the facet test (`fits.facet_distance :360-370` → `facet_ok :373-399`);
- the reseed decision (`bsurface.py:98-99`);
- the C0 sheet choice (`:133-134`).

AS measures |P − S(uv)| (for example `AS:cmdMisc/cmdMisc.cpp:1526-1534`), as do ReShape's own
`project_points` (`bspline.py:219`) and `Curve.project` (`bcurve.py:107`). The fix is
`sign((X−S)·n)·|X−S|` (C1). How often feet clamp is undecided; the margin keeps most vertex feet interior, but
boundary-triangle midpoints and C0 seams can reach the box.

#### B6. Energy integrals and regularisation (read; analytic quantification)

**Mobius.**
- `core_Integral.cpp` holds Gauss–Legendre tables up to 61 points (`:1998-2001`). The 1D `gauss::Compute` is at
  `:2051-2090`; the 2D version (`:2166-2177`) nests 1D rules with one virtual `Eval` per node.
- Users:
  - `ComputeStrainEnergy` (`geom_BSplineCurve.cpp:748-768`): 2p−1 nodes per span; exact (|C''|² has degree 2p−4).
  - `ComputeBendingEnergy` (`geom_BSplineSurface.cpp:1148-1176`): (2p−1)×(2q−1) nodes; exact for p, q ≥ 2.
  - `geom_FairBCurve.cpp:83`: 2p−1 nodes; exact.
  - `geom_FairBSurfCoeff.h:88-89`: `max(p, 3)` nodes per direction for the integrand
    `λ(N_k,uu N_l,uu + 2N_k,uv N_l,uv + N_k,vv N_l,vv) [+ N_k N_l]` (`geom_FairBSurfAkl.cpp:62-81`).
- **Under-integration:** for bicubic surfaces, `N_uu N_uu` has degree 6 in v, `N_vv N_vv` degree 6 in u and
  `N_k N_l` degree 6 in both, so 4 nodes are needed. Three-node Gauss gives 0.24 for ∫x⁶ on [−1,1] instead of
  2/7 = 0.286 (−16 %). The matrix stays positive semidefinite because the weights are positive, but it is
  inaccurate. `geom_ApproxBSurf` (`:218-246`) and `geom_FairBSurf` use it.
- Assembly is entry by entry, evaluating both basis functions at every node of every support span.

**ReShape.**
- `freeform._second_differences` (`:279-305`) builds rows `(1, −2, 1)/hu²` along u and `/hv²` along v, plus a
  mixed 4-point row × √2/(hu·hv). `hu`, `hv` are the mean physical span lengths. The weight is
  `lam = smooth·(hu·hv)²·N/(ns·nv)` (`:333`), with smooth = 1e-4 (1e-7 under MDL). Tube (`:420`) and sections
  (`:413`, `:496`) share it.
- `morph/solve.second_differences` (`:457-471`) uses unscaled index rows weighted at the data σ (`lsqi :420-422`).

**Analysis** (cubic, 1D; the tensor product follows term by term). Applying P&T Eq. 3.8 twice gives
`C'' = Σ Q_i N_{i+2,1}` with

`Q_i = 6/(u_{i+4}−u_{i+2}) · [ΔP_{i+1}/(u_{i+5}−u_{i+2}) − ΔP_i/(u_{i+4}−u_{i+1})]`.

The exact energy is `E = Σ Q_i·Q_j G_ij`, where G is the hat-function Gram matrix (`G_ii = (h_{i+2}+h_{i+3})/3`,
`G_{i,i+1} = h_{i+3}/6`).

- **(a) Uniform interior spacing h.** `Q_i = Δ²P_i/h²` exactly, so ReShape's rows are the exact control values
  of C''. Its penalty is the lumped-mass form `h·Σ|Q_i|²`. The eigenvalues of `tridiag(1/6, 2/3, 1/6)` lie in
  [1/3, 1], so `E_lumped/E_exact ∈ [1, 3]`: equal for smooth bending, up to 3× on the zig-zag mode.
  This is spectrally equivalent and **not a defect**.
- **(b) Clamped end (0,0,0,0,h,2h,…).**
  - Exact: `Q_0 = (6P_0 − 9P_1 + 3P_2)/h²` and `Q_1 = (1.5P_1 − 2.5P_2 + P_3)/h²`.
  - ReShape: `(P_0 − 2P_1 + P_2)/h²` and `(P_1 − 2P_2 + P_3)/h²`.
  - For a linearly parametrised line, the poles sit at the Greville abscissae (0, h/3, h, 2h): exact
    `Q_0 = Q_1 = 0`, while each ReShape row equals slope/(3h).
  - So the discrete null space is "affine in pole index", the exact one "affine in parameter". The mixed term's
    first leg is off by a factor of 3 in the same way.
- **(c) Non-uniform knots.**
  - For a linear field (`P_i = ξ_i`, the Greville abscissae), the ReShape row is
    `Δ²ξ_i/h̄² = (h_{i+4} − h_{i+1})/(3h̄²)`: a spurious curvature per unit slope.
  - On curved data, the exact weight per span is ∝ 1/h_i³, while ReShape's is uniform per pole. The ratio
    discrete/exact is ∝ `(h_i/h̄)³`.

**Ranges produced by ReShape's own knot generators.**
- `freeform._knots`: `h_i/h̄ = 1/(0.4 + 0.6ρ)` ∈ [≈0.16 at ρ = 10, 2.5 in the data-free margin]. This gives a
  spurious curvature of ≈0.5–0.8/h̄ at the margin-to-data transition and weight ratios from 0.004 to 15.6.
- `tube._layout`: `h_i/h̄ = 1/(0.85·prof/mean + 0.15)`, which is ≤ 6.7 on flat spans and 0.029 at a trailing edge
  with prof/mean = 40. Relative to physical bending energy, flat and trailing-edge spans are then weighted
  ≈ 300 : 2.5e-5, i.e. about 7 orders of magnitude apart.

**Magnitude where data exist.** The penalty is about smooth·‖ΔᵀΔ‖ (≤ 16) per pole relative to the data, so the
bias is ≲ 1e-3·h̄. It is mainly tangential, and parameter correction absorbs it. That is negligible at 0.10 mm
for h̄ ≤ 10 mm.

**Where it matters.** Poles that the data do not determine:
- the 4 % margin (`MARGIN`, `freeform.py:38`) where neighbouring surfaces are intersected;
- poles past the end stations;
- hole fans;
- trailing-edge spans with few vertices per pole.

There the penalty alone shapes the surface. The discrete form continues the last control-polygon leg; the exact
form continues the surface tangent (natural spline). The difference is O(κ·h·L_m) for curvature κ, span h and
margin length L_m, and neither reproduces the true continuation of a curved surface. **Undecided**: the C2 test
decides it.

**Morph S.** Its rows are index-based on purpose (Δ² of the correction in mm against σ in mm), which is
dimensionally consistent. A physical energy would need an extra length scale, so there is no recommendation
without a test (undecided, lower priority).

**Integration (C2).**
- Assemble the exact tensor energy from 1D Gram matrices: `K = A₂⊗B₀ + 2A₁⊗B₁ + A₀⊗B₂`, with
  `A_k = ∫N_i^{(k)} N_j^{(k)}`.
- Integrate each non-empty span with `numpy.polynomial.legendre.leggauss(p+1)`, which is exact (unlike Mobius'
  `max(p, 3)` for p = 3), evaluating with `basis_ders(nd=2)`.
- Scale to physical units: `A₂/ext_u³, A₁/ext_u, A₀·ext_u` (likewise B with ext_v).
- Closed u: build on the unrolled knots over [0,1] and fold with `umap` (`T`: nu×ns, `A ← TᵀAT`).
- Calibrate `λ' = smooth·hu·hv·N/(ns·nv)`, which matches today's penalty for smooth modes on uniform knots.
- K has the same sparsity as BᵀB (≤ 49 per row for bicubic), so there is no extra fill.
- Size: about 80 lines in a new module (`freeform.py` is already 511 lines).
- Licence: the idea is in BSD-3 Mobius and is textbook; no code would be copied.

#### B7. Linear least squares: assembly, conditioning, solvers (read)

**Mobius.**
- `core_SolveLinearSystem.cpp:59-87` solves with a dense `colPivHouseholderQr` (`:76`).
- `geom_InterpolateCurve.cpp:309-475` builds a dense dim×dim matrix with the recursive `bspl_N` (`:343-385`) and
  re-factors it per coordinate (`:405-449`; the code's own TODO calls separate solving "a bad idea"). That is
  O(n³) per coordinate against O(n·p²) for a banded solve.
- `geom_ApproxBSurf.cpp:180-300` computes the normal matrix entry by entry. `M_ij = Σ_k N_i N_j` loops over
  *all* points for every pair (`geom_ApproxBSurfMij.cpp:47-58`): O(n_poles²·N) basis evaluations and dense
  storage. It then applies ColPivHouseholderQR to the *normal* matrix (`:291`), which is O(n³) and does not undo
  the squared condition number.
- Pinned poles are solved for and simply not written back (`:308`), so they are not actually constrained.
  `geom_FairBSurf.cpp:76-160` handles them correctly by solving for perturbations of the free poles only.
- The fairing λ is not scaled to data or units.

**ReShape.**
- `freeform._design` (`:262-276`) builds sparse COO rows (16 non-zeros per row). The system is
  `M = BᵀWB + λDᵀD` plus facet rows (`:335-340`).
- `_factor` (`:352-390`) uses SuperLU with COLAMD for open surfaces. For closed surfaces it picks the narrower of
  two natural band orders, factors with SymmetricMode and no pivoting, and falls back to pivoted LU.
- `_edf` (`:393-403`) estimates the effective degrees of freedom with Hutchinson probes.
- The morph uses a chunked dense QR (`r_factor :248-263`), TSVD (`:233-245`), lexicographic null-space levels
  (`lexlsq :332-383`) and the discrepancy principle (`:279-307`).

**Comparison.** Both sides use the same normal-equation formulation for surface fitting. ReShape assembles in
O(16·N) and factors sparse. Mobius is quadratic in poles×points and cubic in poles. At ReShape's
`MAX_POLES = 6000`, Mobius' dense matrix alone would take 288 MB. The morph's QR/TSVD avoids normal equations
altogether. ReShape is better on all three counts, with evidence read on both sides.

**Conditioning (inferred).** `cond(M) = cond(B)²`, regularised by the penalty. With smooth = 1e-7 (MDL), the
lowest regularised modes of DᵀD over a gap of w poles are ≈ (π/w)⁴, giving `cond(M)` of perhaps 1e9–1e10. Solving
with raw coordinates (‖X‖ up to 1e3 mm) then gives errors of about cond·ε·‖X‖ ≈ 1e-4 mm in data-free poles.
Centring X first is exact, by affine invariance through the partition of unity, and removes the ‖X‖/extent
factor (C5).

**`lsqi` multiplier ladder** (`morph/solve.py:386-455`).
- Every rung re-runs `r_factor` over all stacked rows `[Ad; Gd; √λC]` (`:433`), and `Rdata` is factored once
  more at the end (`:452`).
- Only the `√λC` block depends on λ. Factoring `R₀ = QR([Ad; Gd])` once and then `QR([R₀; √λC])` per rung gives
  the identical problem (orthogonal invariance, same singular values for the TSVD cut). The cost per rung drops
  from O(m·n²) to O((n+c)·n²), over about 6–10 rungs (λ from 1/bnd_disc² by ×10 up to 1e12).
- The first passing rung may also overshoot the necessary λ by up to 10×. Two or three log-bisection steps would
  find a smaller λ that still meets the constraint (effect undecided).
- There is no AS counterpart (C4).

#### B8. Nonlinear least squares (read)

**Mobius.**
- `core_LMSolver.cpp:64-188` is Marquardt with damping `λ·max(diag(JᵀJ), 1e-12)` (`:126`). It forms JᵀJ
  explicitly (`:98-114`) and solves with LDLᵀ (`:130`).
- Every trial step is projected by `fun.Project` (`:142`) and accepted only if |F|² decreases. λ moves ×10/×0.1
  within its bounds, and the solver stops when the relative decrease falls below 1e-12 (`:165`). Defaults are 100
  iterations with 10 trials each.
- `core_LMFunction` requires analytic Jacobians. `CheckJacobian` (`core_LMFunction.cpp:59-150`) is a Taylor test:
  along seeded random directions, the central-difference error must fall with an observed order ≥ 1.5 as eps
  halves, ignoring pairs at round-off level `100·ε·(1+|F|)/eps`.
- 14 unit tests (`test_LMSolver.h:92-105`).

**ReShape.** `fits._refine` (`:154-165`) calls `least_squares(method="lm")`, i.e. MINPACK `lmdif`: QR with column
pivoting, Moré trust region with column scaling and a finite-difference Jacobian. Settings are
`xtol = ftol = 1e-14`, `max_nfev = 120`, and `sol.status` is never inspected. The parametrisations are
unconstrained (axis tilts in a fixed frame, `fits.py:47-58`).

**Comparison.** MINPACK's QR step is better conditioned than Mobius' JᵀJ with LDLᵀ, which squares cond(J).
ReShape allows `COND_MAX = 1e4` (`geometry/primitives.py:35`), i.e. 1e8 squared, which is still safe. ReShape's
parametrisation removes the need for Mobius' projection.

**The concrete ReShape issue.** With a finite-difference Jacobian, scipy's `'lm'` counts the Jacobian evaluations
against `max_nfev`. That is why its documented default is 100·n·(n+1). So `max_nfev = 120` allows about 120/(n+1)
Jacobians:

| type | parameters n | iteration budget |
|---|---|---|
| cylinder | 5 | ≈ 20 |
| cone | 6 | ≈ 17 |
| torus | 7 | ≈ 15 |

With tolerances of 1e-14, the budget is often what stops the solver (status 0), silently. Narrow cone bands and
tori are exactly the slow cases. Whether results change is **undecided**.

**Port.** Closed-form parameter gradients of the five distance functions (chain rule through `_axis`) mean one
evaluation per iteration and exact derivatives. A numpy version of the `CheckJacobian` idea (BSD-3, about 40
lines) would serve as the unit test (C3).

**Side note (out of area).** `fit_sphere` (`:130-143`) is an algebraic (Kåsa) fit without geometric refinement.
That is fine on exact vertices, but biased on noisy scans.

#### B9. AS `asiAlgo/opt` (read)

**SurfaceMeetingPoint** (`AS:asiAlgo/opt/asiAlgo_SurfaceMeetingPoint.cpp:70-165`).
- Unknowns `x = (u, v, s, t)`; 7 residuals: `S_A − S_B` (3), `N·(S_A − O)` (1) and `μ(S_A − H)` (3).
- Analytic J from D1. `Project` clamps finite, non-periodic directions (`:45-56`, `:104-112`).
- It starts from `ShapeAnalysis_Surface::ValueOfUV(H)` and is solved by `core_LMSolver`. Bridge edges use it via
  `asiAlgo_SuppressBridged.cpp:316-330` with μ = 1e-2 (`:246`).

**ReShape counterpart.** `primitives.snap_to_primitives` (`:167-200`) is a minimum-norm damped Gauss–Newton
(`JJᵀ + 1e-10 I`) on closed-form signed distances of 1–3 analytic primitives, with an alternating-projection
fallback. Its callers (`kernel/update.py:250, 266`) pass analytic faces only.

**Comparison.**
- ReShape's implicit form handles three surfaces at once and needs no parameters, but it requires closed-form
  distances, so it cannot handle B-spline surfaces.
- AS's form works for any parametric pair. Both pick the solution nearest the guess (μ term vs minimum-norm
  steps).
- Whether ReShape needs freeform meeting points is outside this area (inferred), so this is C6.

**Other files.**
- `GradientDescent` (`asiAlgo_GradientDescent.h:108-180`) with `ArmijoRule` (`:77-135`, β = 0.2, μ = 1e-2) leaves a
  debug print active (`pos.Dump(std::cout)`, `:159`).
- `IneqSystem::nextX` (`:371-401`) relaxes by projecting onto the first violated inequality with an
  over-relaxation of 1.5. It is used by one test command.
- `PSO` is a swarm heuristic.

None is needed: scipy.optimize covers them.

#### B10. Conversions and model coverage (read)

**Mobius.**
- `cascade_BSplineSurface.cpp:115-171/175-230` and `cascade_BSplineCurve.cpp` copy poles and knots as doubles,
  so there is no numeric loss (`MultResolver` merges knots within DBL_EPSILON absolute).
- **Weights are dropped silently** in OCC→Mobius, with no `IsRational` check. A rational OCC surface becomes a
  different surface.
- Periodic forms are not supported: OCC surfaces are built with `periodic = false` (`:166-167`), and the Mobius
  constructor throws on unclamped knots (`geom_BSplineSurface.cpp:1323-1327`).
- `ReApproxMobius` (`cascade_BSplineCurve.cpp:182-…`) uses AdvApprox, but the evaluator raises for derivative
  orders 1–2 (`:135`), so only C0 requests work.
- Mobius B-splines have no weights and no degree elevation anywhere in `bspl` or `geom/primitives`.
- `geom_SurfaceOfRevolution::Eval` (`:105-117`) rotates about the axis *direction* through the world origin;
  the axis position is ignored.

**ReShape.** `kernel/convert.py:69-91` copies the weights, removes periodicity through OCC and keeps the periods.
`patch_to_geom` (`:106-127`) writes the weights back. `bspline.clamp_and_elevate` and `extend_domain` are
available. ReShape's model is strictly broader. Nothing to port.

#### B11. PCA / average plane (read)

Mobius `core_SolveCovarianceEigens.cpp:71-178` builds the covariance matrix and solves it with the *general*
`Eigen::EigenSolver` (`:125`), keeping real parts. That squares the conditioning and uses a non-symmetric solver.
ReShape uses an SVD of the centred points (`freeform.py:56-58`; area-weighted `fits.py:115-127`), which is better
conditioned. No port.

#### B12. Interpolation (read)

Mobius `geom_InterpolateCurve` (B7) is dense and works on the [0,1] domain only: the end-derivative rows use
`U[p+1]` and `1 − U[m−p−1]`. ReShape delegates interpolation to OCC's banded solvers: `GeomAPI_Interpolate`
(`kernel/update.py:94`, `kernel/build.py:518`) and `Geom2dAPI_Interpolate` (`kernel/pcurves.py:40-48`). No port.

---

### C. Ranked improvement candidates

#### C1. Report the Euclidean signed distance from `FreeformSurface._newton`

Use the Euclidean signed distance in the reseed and C0-sheet comparisons too.

| | |
|---|---|
| **Benefit** | Robustness. The vertex and facet acceptance tests become conservative at clamped or unconverged feet, and the reseed and sheet choices use the true distance. Validity checks are strengthened, never weakened. |
| **Evidence** | Read: `bsurface.py:173-176`; consumers `fits.py:81-83, 360-399`, `bsurface.py:98-99, 133-134`. Contrast: `bspline.py:219`, `bcurve.py:107`, AS `cmdMisc.cpp:1526-1534`. |
| **Effort** | 1 h |
| **Risk** | Low. Reported distances can only grow, so a fit that passed through a clamped foot may now refine further or be rejected, which is correct. |

**Test.**
- Unit: a planar surface with points beyond the box edge must report √(z²+t²).
- A C0 tube with points near the seam.
- Three Mode 1 freeform cases at 0.10 mm: compare accepted faces and maximum vertex distances. Any change exposes a
  previously hidden clamped foot.

#### C2. Exact thin-plate energy instead of index second differences

Applies to `recon/freeform`, `tube` and `sections` (Kronecker of 1D Gauss–Legendre Gram matrices with p+1 nodes;
folded for closed u).

| | |
|---|---|
| **Benefit** | Geometry quality where the penalty alone shapes the surface: margins where neighbours are intersected, holes, poles past the end stations, trailing-edge spans with dense knots. The penalty becomes knot-invariant, gets the correct affine null space at clamped ends, and keeps a physical calibration across refinement rounds and MDL comparisons. |
| **Evidence** | Analytic (B6): lumped-mass equivalence on uniform knots; the clamped-end rows; spurious curvature (h_{i+4} − h_{i+1})/(3h̄²); weight ratio (h_i/h̄)³ spanning about 7 orders of magnitude in `tube._layout`. Read both sides. |
| **Effort** | 5–8 h |
| **Risk** | Medium. Smooth needs recalibration (the formula is given), and the MDL edf changes. |

**Test (minutes).**
- (a) A synthetic R = 20 mm cylinder patch with a punched hole and the default margin: fit with both penalties and
  compare the maximum deviation from the exact cylinder inside the hole and in the margin.
- (b) One blade (tube) and one sections case: maximum vertex distance, facet test, `_regular` failures and pole
  count at 0.10 mm.
- (c) Unit: a plane on non-uniform knots must have exact energy 0 (the discrete penalty is > 0).

#### C3. Analytic Jacobians and status-aware budgets in `fits._refine`

| | |
|---|---|
| **Benefit** | Robustness: removes the hidden ≈15–20-iteration cap for cylinder, cone and torus. Speed: one residual evaluation per iteration instead of n+1. |
| **Evidence** | Read: `fits.py:162`, plus scipy's documented `max_nfev` semantics for `'lm'` (the default 100·n·(n+1) exists precisely because finite-difference evaluations count). The effect on results is undecided. |
| **Effort** | 15 min diagnostic; 4–6 h implementation |
| **Risk** | Low (same objective function). |

**Test.**
- First, on 5 cone and torus regions, log `sol.status` and `nfev`, and compare the maximum residual with
  `max_nfev = 120·(n+1)`.
- Implement only if status 0 occurs and the maximum residual changes.
- Verify with a numpy port of the Taylor test (order ≥ 1.5) and with identical fits on 5 regions.

#### C4. `lsqi`: factor the λ-independent rows once

Factor `[Ad; Gd]` once, then per rung only `QR([R₀; √λC])`, and reuse `Rdata`. Optionally add 2–3 log-λ
bisection steps between the last failing and the first passing rung.

| | |
|---|---|
| **Benefit** | Speed of Mode 3 face solves (≈ m/(n+c) per rung, over 6–10 rungs). Possibly a lower data residual from a smaller λ. |
| **Evidence** | Read: `morph/solve.py:430-452`. The refactor is algebraically identical. |
| **Effort** | 2–3 h |
| **Risk** | Low for the refactor. The bisection changes results and needs checking. |

**Test.** Three SimJEB faces with many rungs: the solution x must be identical to 1e-9 after the refactor, and
time each face. With bisection: data maximum residual and `boundary_max_mm` at 0.10 mm.

#### C5. Numerical hygiene in the B-spline core

- Centre X before `freeform._solve` (add the centroid back to the poles).
- Zero the derivative rows k > p in `basis_ders`.
- Use a relative knot-identity tolerance in `_insert_one` and `convert._distinct`.

| | |
|---|---|
| **Benefit** | Robustness: data-free poles at smooth = 1e-7, and the latent wrong derivatives. |
| **Evidence** | Read for the code; inferred for the 1e-4 mm error estimate (B7). |
| **Effort** | 1 h |
| **Risk** | Very low. |

**Test.**
- Fit one region with `mdl_sigma0` set, once at the origin and once translated by 1e3 mm: after shifting back,
  the poles must agree to 1e-9 mm.
- Unit: `basis_ders(p=1, nd=2)` returns zero second derivatives.

#### C6. Parametric surface-meeting-point solver

A numpy/scipy port of the AS `SurfaceMeetingPoint` formulation (BSD-3), using `least_squares(method='trf')` with
bounds, for pairs of `FreeformSurface`, `Patch` or primitive.

| | |
|---|---|
| **Benefit** | Capability: vertex and edge points on freeform–analytic and freeform–freeform intersections near a guess, within a station plane. `snap_to_primitives` handles analytic surfaces only. |
| **Evidence** | Read on the AS side. The need on the ReShape side is inferred. |
| **Effort** | 4–6 h |
| **Risk** | Low (additive). |

**Test.** A cylinder and a plane, each refitted as a freeform surface: at 20 stations, the meeting points must lie
within 1e-6 mm of the closed-form intersection. Compare with `snap_to_primitives` on the analytic originals.

#### Not recommended (evidence above)

- Porting Mobius' basis evaluation, knot insertion and unification, parameterisations, `Newton2x2`, LM solver,
  dense solvers, covariance PCA or conversions: ReShape is equal or better (B1–B5, B7, B8, B10–B12).
- Centripetal parameters for sections: they are not invariant to resampling (B4).
- Mobius' `max(p, 3)` surface-energy quadrature: it under-integrates for p ≥ 3 (B6). Use p+1 nodes if energy
  integration is adopted (C2).

#### Licence notes for any port

- Mobius `bspl`, `core/base` (except as noted), `core/optim`, `core/blas`, `geom`, `cascade` and AS `asiAlgo/opt`
  are BSD-3. Ideas and code may be ported with attribution. All candidates above are reimplementations in numpy.
- Do not copy:
  - `core/occ/*` (LGPL-2.1);
  - `core_PackedMapOfInteger` (states it is copied from OCCT);
  - the `core_Integral` tables, which appear to be OCCT-derived. Use `numpy.polynomial.legendre.leggauss`
    instead.
- Eigen-dependent code (`core_LMSolver`, `core_SolveLinearSystem`, `core_SolveCovarianceEigens`,
  `geom_ApproxBSurf`) cannot be used as a runtime dependency. scipy provides better-conditioned equivalents.

## 12. Claims verified by the coordinator

The claims behind every high-priority candidate were re-read in the sources (file:line as of the
commits in section 1). All held.

| area | claim | checked at | result |
|---|---|---|---|
| 1 | APPSURF2's validity check tests the output argument `face`, not the face it built (`newF`) | `asiAlgo_AppSurf2.cpp`, stage 3 | confirmed: `GetMaxTolerance(face)`, `HasAllClosedWires(face, tol)` |
| 1 | JOINSURF trims S2 with S1's parameter | `asiAlgo_JoinSurf.cpp:705, 718` | confirmed: `S2->Segment(..., S1_vMin, ...)` |
| 2 | edge-chain ends are held by overwriting poles after an unconstrained fit | `kernel/edit_ops.py:264-270` | confirmed (`SetPole` after `GeomAPI_PointsToBSpline`; the deviation is measured afterwards) |
| 3 | AS's canonical recognition is derived from OpenCascade code | `asiAlgo_ConvertCanonical.cpp:67` ("a copy of `ShapeCustom::ApplyModifier`"), `asiAlgo_RecognizeCanonical.cpp:295` ("based on `GeomLib_IsPlanarSurface`") | confirmed; ReShape's environment has OCCT 8.0.1 (`occt-8.0.1`, `pythonocc-core-8.0.1.2`) |
| 4 | a Delete Face result is checked by `BRepCheck_Analyzer` up to three times | `kernel/feature_geom.py:271`, `edit/operations.py:222`, `kernel/edit_ops.py:79, 107, 111` | confirmed |
| 4 | the Fill fallback sews at the repair tolerance, not at the measured gap | `kernel/edit_heal.py:393` | confirmed |
| 5 | a curved face tangent to three or more fillets is labelled a vertex blend; AS excludes support faces | `kernel/edit_blends.py:121-129`; `asiAlgo_RecognizeVBF.cpp:94-98` | confirmed |
| 5 | blind holes with a drill tip are rejected by the feature history | `recon/parametric_features.py:140-146` | confirmed ("hole ends are not open/flat-bottom") |
| 6 | the achieved tessellation deflection is never measured | `kernel/tessellate.py:55-167` | confirmed (only faces without triangles are detected) |
| 7 | the point projectors are re-initialised for every point | `kernel/queries.py:263`, `kernel/projection.py:88` | confirmed (`Init(point, surface)` per point) |
| 8 | the freeform distance is the normal component of `X - S`, not the distance | `recon/bsurface.py:173-176`, used by `closest`/`distance` (83-179), `recon/fits.py:83, 369`, `recon/sections.py:501, 570` | confirmed; the final Mode 1 gate measures exact distances (`recon/reconstruct.py:240-241`), so a fit that hangs past its surface's edge is caught there, late, not delivered |

Not re-checked: magnitudes the agents inferred (speed-ups, the 7-orders weight spread, AS's corpus
numbers) and OpenCascade behaviour judged from headers only (its `.cxx` sources are not available
locally). Those carry the evidence level stated in their sections.

## 13. Prioritised improvements

Ordered by what they buy per hour and by how certain the evidence is: correctness first, then speed
that must give identical results, then honest validation bounds, then geometry quality whose benefit a
targeted test must establish, then new capability. "Ref" points to the candidate in sections 4-11
(area.candidate). Effort is the agents' estimate including tests. None of these is implemented yet.

### Tier 1: correctness and guards

| # | improvement | ref | effort | risk | decided by |
|---|---|---|---|---|---|
| 1 | Euclidean signed distance from `FreeformSurface._newton` (clamped and unconverged feet); also in the reseed and sheet choices | 8.C1 | 1 h | low (distances only grow) | unit test beyond the patch edge; 3 Mode 1 freeform cases |
| 2 | Fillet recognition: AS's vertex-blend rules (no support face, no plane/cone, no vertex-blend neighbour, no sharp edge to an edge blend), spring edges counted per neighbour, "cliff" blends kept out of the Fillets selection | 5.C1 | 2-3 h | low | arc-topped prism with filleted edges; filleted box unchanged; a fillet ending at a step |
| 3 | Removal and merge guard pack: face count must drop; volume change of the expected sign; no unintended genus change (Euler-Poincare); refuse a Fill that only re-creates a blend; sew Fill at the measured gap | 4.C1 | 4-6 h | low (each is an extra refusal) | chamfer ring, pocket and boss, unremovable fillet chain, existing Fill cases |
| 4 | Numerical hygiene: centre the data before `freeform._solve`; zero derivative rows above the degree in `basis_ders`; relative knot-identity tolerance | 8.C5 | 1 h | very low | translated-fit identity; `basis_ders(p=1, nd=2)` |
| 5 | Guard the vertex index in `kernel/update.py:200-201` and `kernel/convert.py:363-364` (an edge without a FORWARD/REVERSED vertex gives index -1) | 7 (B) | < 1 h | very low | unit case with an infinite/half-bounded edge |

### Tier 2: speed with identical results

| # | improvement | ref | effort | risk | decided by |
|---|---|---|---|---|---|
| 6 | Initialise each face's (and edge's) projector once, then `Perform(point)`: `BRepDistance`, `FaceProjector` (change measure, Mode 3 association, deviation checks; the change measure took 116 s on HPT vane 2 medium, the share spent re-initialising projectors is not measured) | 7.C1 | 2-3 h | low | 2 000 + 500 points: identical distances and ids, wall time |
| 7 | Vectorised broad phase in the absolute S4 check (face boxes cached, pair gaps row-wise) | 7.C2 | 2-3 h | low (rule unchanged) | `independent_check` on 50/500/2 000 faces: identical components |
| 8 | One validity analysis per edit (cached per handle) and a vertex-to-edge map in `repair_pcurves` | 4.C5 | 2-3 h | low | identical outcomes, wall time on a 2 000-face solid and SimJEB 9 |
| 9 | `lsqi`: factor the multiplier-independent rows once per face | 8.C4 | 2-3 h | low | identical solutions to 1e-9 on 3 SimJEB faces |
| 10 | Closed-form verification distances in `canonical_surface` (Simplify) | 3.C3 | 1-2 h | low | identical recognised sets and gaps within 1e-9 mm |
| 11 | OCCT's own parallel flags for `BRepCheck_Analyzer` and the kernel self-interference analysis (meshing only if triangulations are identical) | 7.C6 | 1 h | low | identical statuses and reports on 3 large shapes |
| 12 | Forward evaluation of area samples from the triangles' (u, v) instead of projecting each point | 6.C3 | 3-4 h | low-moderate | 4 models: time, points on their faces, Mode 2 correspondence unchanged |

### Tier 3: honest validation bounds

| # | improvement | ref | effort | risk | decided by |
|---|---|---|---|---|---|
| 13 | Measured tessellation deviation (and crack count) per face; consumers use max(requested, measured) | 6.C1 = 7.C5 | 3-8 h | low | diagnostic first: measured/requested ratio on 4-5 models; act only if > 1 occurs |
| 14 | Covering thinning (voxel cell h/sqrt 3) instead of random subsets, so max_all <= max_kept + h holds | 6.C5 | 1-2 h | very low | 20 seeds on 3 cases incl. a local defect |
| 15 | Exact curve-on-surface maximum (`BRepLib_CheckCurveOnSurface`) next to the sampled one for measured edge tolerances | 7.C3 | 2 h | medium (tolerances may rise) | 5 Mode 3 cases: edges where exact > 1.02 x sampled |
| 16 | Angle-weighted pseudonormals for the sign of the deviation field (display) | 6.C6 | 2-3 h | low | cube and cylinder meshes near edges and corners |

### Tier 4: geometry quality (benefit to be shown by the stated test)

| # | improvement | ref | effort | risk | decided by |
|---|---|---|---|---|---|
| 17 | Exact thin-plate energy (Kronecker Gram, Gauss-Legendre with p+1 points per span) instead of second differences at the mean spacing, in `freeform`, `tube`, `sections` and the morph | 1.C1 = 8.C2 | 5-10 h | medium (recalibrate `smooth`) | plane on uneven knots has zero energy; cylinder patch with a hole; one tube, one sections case, one morph face |
| 18 | Exact concatenation of G1 edge chains (`GeomConvert_CompCurveToBSplineCurve` + `RemoveKnot`) before the least-squares refit | 2.C4 = 4.C3 | 2-6 h | low | split B-spline edges: deviation 0; faceted chains unchanged |
| 19 | Constrained least-squares chain curves (ends and corners held by elimination, `lexlsq`) | 2.C3 | 4-6 h | low | Remove Extra Edges on the faceted cylinder, HPT vane 2 seams, SimJEB 22 |
| 20 | Simplify placement: seam of recognised periodic surfaces on the old seam, pcurve fixes (`FixShifted`, `FixDegenerated`, `FixLacking`), one surface per shared surface | 3.C2 | 3-5 h | low | rod, half pipe, hemisphere, torus ring, AS `canconv` cases: faces kept, edge tolerances |
| 21 | MinGap conversion when OCCT's simplest result is not within 0.1 x tol | 3.C4 | 1 h | low | large-radius band, shallow cone |
| 22 | Fairness at fixed tolerance: raise `smooth` while the residual stays within the target | 1.C3 | 4-6 h | low | bending energy and largest curvature on 4 regions |
| 23 | Regularised (Tikhonov) snapping onto kept analytic faces | 7.C4 | 3-4 h | medium | 3-5 Mode 3 cases with fillets tangent to kept faces |
| 24 | Local conforming refinement in `refit.subdivided` (regions above 15 000 triangles) | 6.C4 | 3-5 h | low | ellipse prism; one large region with long facets |
| 25 | Analytic Jacobians in `fits._refine` (only if the 15-minute `nfev`/status diagnostic shows the cap binding) | 8.C3 | 4-6 h | low | 5 cone and torus regions |

### Tier 5: new capability

| # | improvement | ref | effort | risk |
|---|---|---|---|---|
| 26 | Lines, circles and ellipses for edges on analytic faces (Simplify, Mode 1 analytic solids) with OCCT's `GeomConvert_CurveToAnaCurve` | 3.C1 | 10-14 h | medium |
| 27 | Leading edge at a common u in the section loft (paper's presegmentation): the cheaper candidate for LPT vane 5; run its diagnostic (spread of s_LE/L) first | 2.C1 | 6-10 h | low-medium |
| 28 | Shared seam curve for the two-sided blade merge (cause: the kept faceted seam chain) | 2.C2 | 14-20 h | medium |
| 29 | Exact join of B-spline faces sharing an iso boundary (knot unification, concatenation, knot removal) as a Merge Faces route | 1.C2 | 10-14 h | low |
| 30 | "Features inside this face" selection (topological, AS `RecognizeIsolated`) | 5.C3 | 3-4 h | low |
| 31 | Soft suppression: features attached through inner wires removed topologically, no Boolean | 4.C2 | 3-4 h | low |
| 32 | Blend chains and seeded chain selection (split by radius, relative cross-edge tolerance) | 5.C5 | 2-3 h | low |
| 33 | Drill-point, countersunk and entry-rounded holes in the feature history | 5.C4 | 6-10 h | medium |
| 34 | Cavity recognition with scale-free smooth-edge vexity | 5.C6 | 4-6 h | medium |
| 35 | Spring curvature test in Mode 1 design intent (bosses with filleted ends are no fillets) | 5.C2 | 1-2 h | low |
| 36 | Exact triangle-triangle self-intersection for faceted solids and input STLs (S4 witnesses above 2 000 faces) | 6.C2 | 8-12 h | medium |
| 37 | Fill fallbacks where `BRepFill_Filling` fails: Coons for four-sided C0 loops, constrained thin-plate otherwise (only if such failures occur) | 2.C6, 1.C5 | 3-14 h | low-medium |
| 38 | Canonical pre-pass of B-spline reference faces before Mode 2/3 (exact primitives stay analytic) | 3.C5 | 4-6 h | medium |
| 39 | Linear-extrusion recognition (a new method, not AS's) | 3.C6 | 8-12 h | medium |
| 40 | Boundary-conforming refit of four-sided trimmed faces (Mode 3, Untrim edit) | 1.C4 | 16-24 h | medium |
| 41 | Bridged suppression (close the gap on the neighbours' own surfaces) between Defeaturing and Fill | 4.C4 | 20-30 h | medium |
| 42 | Fair Face edit (pole displacements under a tolerance-bounded thin-plate energy, edges held) | 1.C6 | 12-16 h | medium |
| 43 | Sharp-edge restoration for isolated fillets (supports re-intersected, tolerances measured) | 4.C6 | 30-40 h | medium-high |
| 44 | Smaller: compact edge curves in the Mode 2/3 update (2.C5); a surface meeting-point solver (8.C6); a time budget around Defeaturing (needs a process per call) | 2.C5, 8.C6 | 4-8 h each | - |

### Recommended order

1. Tier 1 entirely (about 10 h): it fixes a measured-distance defect in fit acceptance and a defect in
   the fillet selection shipped in report 32, and turns several classes of valid-but-wrong edits into
   refusals.
2. Tier 2, items 6-11 (about 12 h): identical results, shorter runs; item 6 shortens every change
   measure and Mode 3 association.
3. The three diagnostics that decide later work, each minutes: measured vs requested tessellation
   deviation (13), the `nfev`/status log of the primitive fits (25), and the leading-edge spread and
   seam sagitta on LPT vane 5 (27, 28).
4. Then by the diagnostics: 17 (exact energy) with its test, 18-21 (edges and Simplify), and 26-27.

Not recommended for porting, on the evidence in sections 4-11: Mobius' surface approximation, fairing
quadrature, basis and knot code, Newton and LM solvers, `poly_Mesh` remeshing operators; AS's Gordon,
JOINSURF, UNTRIM and APPSURF2 as written, `PatchJointAdaptor`, `RepatchFaces`, `JoinEdges`,
`Join3dEdges`, the Euler manual tools, the canonical-recognition code (OpenCascade-derived) and every
LGPL, GPL, non-commercial or proprietary file in section 2.

### Roadmap addition: interactive Retopology workspace

Not among the 44 candidates above, which improve existing modes: a workspace to edit the
automatic segmentation, draw boundary curves on the mesh, split and merge regions, define patches,
keep shared boundary curves, refit regions independently and sew them into solids. Design and
phases: report 34 (AS's interactive reverse-engineering workflow is its technical reference).

## 14. Corrections to report 32

- **Licence of the canonical recognition.** Report 32 listed the AS core as BSD-3. The canonical
  recognition (`canrec`), `BRepNormalizer`, the helpers of `JoinEdges`/`Join3dEdges`, `Thread`,
  `ComputeNegativeVolume`, parts of `MeshCheckTopology`, `MeshComputeShapeNorms` and `BVHAlgo`, and
  Mobius' `core_PackedMapOfInteger` and `core_Integral` tables are derived from OpenCascade code (some
  inferred, sections 6-11) and are treated as LGPL; `ClassifyPointSolid` has no licence grant.
- **B-spline fitting.** "Ours is faster and more capable" now rests on read evidence (section 4:
  sparse factorisation against dense QR with O(n^2 m) assembly; parameter correction, tolerance-driven
  spans and facet constraints against one projection on a plane and fixed knots). The quality of the
  regularisation is not settled: ReShape's second differences mis-weight uneven knots (section 11),
  which candidate 17 addresses.
- **Gordon surfaces.** They do not "interpolate noise": their network curves are cubic interpolants of
  100 samples of the input curves; the limit is that nothing between the curves is fitted or measured,
  and closed sections are not handled (section 5).
- **Coons patches.** As a fallback for four-sided C0 loops where `BRepFill_Filling` fails they are exact
  on the boundary, and OpenCascade provides them (`GeomFill_BSplineCurves`) (section 5).
- **LPT vane 5.** The cause visible in the code is the faceted seam chain kept between the two fitted
  sides, off any smooth surface by its sagitta; the constrained solve TiGL would provide is already in
  ReShape (`morph.solve.lexlsq`); the cheaper untried candidate is the leading edge at a common u in
  the section loft (section 5, candidates 27-28).
- **Validation.** "Equal" was wrong in both directions: AS has no 3D self-interference check (only
  pcurve intersections within a face), while ReShape does not measure its tessellation deviation and
  re-initialises its projectors per point (sections 9-10).
- **Fillet recognition.** The port in report 32 differs from AS in 19 points (section 8, B2); one is a
  false-positive class (candidate 2).

## 15. Implementation status (2026-12-20)

What was implemented after the audit, with the evidence each change was kept on (targeted tests
and a few representative geometries; no full benchmark), and what was tried and not kept.

| item | change | evidence | commit |
|---|---|---|---|
| 1 | Euclidean signed freeform distance at clamped and unconverged feet | unit test beside the patch edge; tube and sections tests unchanged | 88fb4c2 |
| 2 | Analysis Situs' corner-patch rules, per-side spring count, cliff blends (out of the Fillets selection) | a filleted arc roof is no longer a "vertex blend" (it was); filleted box 12 + 8 unchanged | dea6eac |
| 3 | removal guards: face count, rim volume sign, genus (Euler-Poincare), no re-blend of an unremovable fillet, Fill sewn at the measured gap | guard tests; genus right on 8 solids incl. spheres, tori, two-hole plates | 18b4703 |
| 4 | centred freeform solve, relative knot identity, explicit zero derivatives above the degree | translated fit 1.4e-8 -> 5e-11 mm; `basis_ders` rows were already zero (the audit's "wrong values" claim was false) | d165558 |
| 5 | an edge without an end vertex fails clearly (index -1) | code read | d22eeda |
| 6 | projectors built once per face and edge | identical distances (1.5e-11 mm), faces, edges; 2.6x on a 69 x 29-pole face | a9a26d3 |
| 7 | S4 broad phase with cached boxes, a row at a time | identical components (116k, 232k, 3.2M); 311 -> 158 s, 421 -> 291 s | b0ad376 |
| 8 | checks memoised per handle: one validity analysis per edit; vertex map in `repair_pcurves` | 322 affected tests pass | a32be83 |
| 9 | `lsqi` reduces the multiplier-independent rows once | max diff 3.2e-13 mm on 18 SimJEB calls; 222 -> 32 ms per call (SimJEB 22) | 35d95be |
| 10 | closed-form distances to bare planes, cylinders, spheres, tori (cones keep OCC) | agree with OCC to 2e-14 mm; minor saving (OCC is ~8 us/point on these) | 3775985 |
| 11 | OCC's parallel BRepCheck and self-interference analysis | identical statuses and interferences; BRepCheck 2-3x faster. *Withdrawn for BRepCheck in report 39 (section 10): with several threads it called a sound solid invalid in 22 of 3600 checks* | 517681d |
| 17 | exact thin-plate energy (`geometry.energy`) | Gram error < 1e-12, affine energy zero; **not wired into the fitters**: as their smoothing it worsened the HPT vane 1 tube (47 x 18 -> 76 x 28 poles, facet points 0.072 -> 0.249 mm), a bracket and one morph face (0.063 -> 0.131 mm); used by Fair Face and Untrim | a25d81a |
| 18 | exact concatenation of G1 edge chains before the refit (Remove Extra Edges, seam joins) | SimJEB 22: 33 runs joined exactly, change 0.044 -> 0.0007 mm, edge tolerance 0.043 -> 0.019 mm | b4020ed |
| 19 | constrained least-squares chain curves (ends exact by elimination, exact bending term, parameter correction) | HPT vane 1 coarse: change 0.146 -> 0.024 mm, edge tolerance 0.063 -> 0.027 mm; faceted prisms 2-3x lower tolerances | 2c4d919 |
| 28 | shared seam for the two-sided merge: one curve per seam path laid on both side fits, both sides held to it, both faces rebuilt sharing it (fallback: the side-by-side route) | HPT vane 1 coarse in parts: refused -> 4 faces, seam gap 0.0008 mm, change 0.224 mm at 0.65 % (local, warned), 97 -> 23 s; **LPT vane 5 still refused** (side fits disagree along the seam by 0.11-0.13 mm; the hub and tip edges shared with the faceted caps are chords 0.38-0.43 mm off a smooth blade); next: re-bound the planar caps on the blade, or leading/trailing-edge strips | 631c373, b0e4233 |
| 21 | MinGap conversion when the simplest is not exact | a 600 mm band 20 mm wide stays a cylinder (gap 0) instead of a plane (0.042 mm) | 76c6ab1 |
| 26 | Simplify turns spline edges of analytic faces into lines, circles, ellipses (seams kept) | NURBS block: 12 lines + 2 circles, change 0; all-NURBS SimJEB 22: 674 of 681 faces analytic, 1 682 edges converted, valid | 5062c58 |
| 29 | exact join of B-spline faces sharing a whole boundary (Merge Faces: Join, and Auto after Exact) | two faces of one curve join with change < 1e-6 mm | 18b4703 |
| 40 | Untrim Face: four-sided faces on boundary-conforming B-splines (Coons + interior fit) | a cylinder patch trimmed at 25 degrees: 11 x 9 poles within 6.4e-7 mm | b6a5552 |
| 42 | Fair Face: least change plus exact bending energy, edges held, budget on the change of shape | 0.04 mm bumps more than halved within 0.09 mm, edges held | 5d13855 |

Also found and fixed while testing: the change measure sampled points outside a face where its
boundary is concave (chords of a hole's circle), 1.2e-4 mm of false change (3775985).

Tried and not kept: seam placement of recognised periodic surfaces in Simplify (item 20; no
measurable gain on SimJEB 22 or 10 synthetic cases). Deferred: item 12 (forward evaluation of area
samples) and item 13 (measured tessellation deviation), which need the triangles' parameters in
the tessellation; the diagnostic justifies item 13: BRepMesh exceeded the requested deflection by
up to 3.5x on SimJEB 22 and 8x on a closed B-spline blade face (0.080 mm at 0.01 mm requested).

**Mode 3's localised deviations** (the question raised with the audit): not explained by the
numerical defects. The clamped-foot distance is not used by the morph; the smoothing weighting is
irrelevant there (uniform single spans with 79-2068 nodes; the exact energy changed SimJEB 148 by
0.0003 mm). The cause is edges with no or one FE node: the morph fits edges first and their faces
must follow them. SimJEB 148 at 0.05 mm: faces 14 and 64 share edge 85 (16.9 mm, no node), whose
interpolated displacement differs by up to 0.067 mm from the face nodes beside it; SimJEB 121
face 6: edge 5 (41.6 mm, one node), up to 0.35 mm. Without the boundary rows the same faces fit to
0.006 and 0.037 mm. **Fixed** (d0a8077, merged): where an edge's own nodes and vertices leave a
gap, the training nodes of its adjacent faces within one node spacing of it become edge data at
their feet, carried by the gradient of the local affine field, weighted up from zero at one spacing
from an own node to full at two (``morph.edges.band_samples``). Traced edges: 148 edge 85 0.067 ->
0.007 mm, 121 edge 5 0.35 -> 0.056 mm. Full Mode 3 runs, Eq. 21 training: 148 at 0.05 mm 0.0569 ->
0.0243 (local share 0.014 % -> 0; still failed by the STEP round trip of report 29), 148 at 0.10 mm
0.0583 -> 0.0499, 121 at 0.10 mm 0.103 -> 0.064 (success with warnings -> success), 55 0.0418 ->
0.0438 (within the target, verdict unchanged), 515, 22 and the VS2 B-spline solid identical.

**Interactive Retopology (roadmap addition, report 34): built.** `reshape.retopo` plus the GUI
workspace (Ctrl+T) on Mode 1's own segmentation, fitters and assembly (no second pipeline). From
the AS references: the RE data model's idea that patches share their boundary curves (made
structural here: curves are derived from the region labels, so they cannot diverge), curves pulled
onto the mesh between picked points (`asiAlgo_MeshProjectLine`; here a path on the mesh's edges
weighted towards the segment), independent per-patch reconstruction (cached by content), and
G1 at patch joints (`asiAlgo_PatchJointAdaptor` aligns poles approximately; here tangency rows in
the B-spline fit, kept only when the fit still meets the tolerance). AS's absolute thresholds and
missing fold checks are not carried over: every patch passes Mode 1's acceptance and every solid
Mode 1's checks. Results and limits: report 34 section 7.
