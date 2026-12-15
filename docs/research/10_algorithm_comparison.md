# 10 — Algorithm comparison and selection

This document compares candidate algorithms for every reconstruction stage and states
which are selected, which are alternatives, which are deferred, and why. It does not
assign numeric scores: where published evidence is insufficient, the matrices say so in
words. Evidence is cited by key and detailed in the stage documents (03–09) and the
literature notes.

**Status labels.** **Initial**: recommended first implementation. **Alternative**:
implement when the initial method proves insufficient on a class of inputs, or as a
baseline. **Future**: valuable but not needed first, or blocked by a dependency.
**Rejected**: evidence or constraints argue against it for ReShape.

All recommendations are **provisional until validated** on the benchmarks of
[12](12_benchmark_and_validation_strategy.md).

## 1. Classical versus modern approaches

| Criterion | Classical geometry and numerical optimisation | Graph-based reasoning | Statistical model selection | Learned (deep) methods | Hybrid (learned proposals, classical verification) |
|---|---|---|---|---|---|
| geometric accuracy | reaches rounding level on exact CAD vertices (ReShape fit study); metrology-grade fitting exists [Shakarji1998] | exact where the B-Rep is exact (zone graphs: median error 0.50 %) [Xu2021] | depends on the underlying fit | residuals near 1 % of part size, about the injected noise [L7 §2.6]; pure regression an order of magnitude worse than least squares in SHREC 2022 [Romanengo2022SHREC] | accuracy of the classical stage |
| explainability | full: every decision is a residual, an eigenvalue or a tolerance | full | full | low | proposals opaque, acceptance explainable |
| determinism | deterministic (randomised RANSAC can be seeded) | deterministic | deterministic | sampling-based selection, time-limited ILPs, no run-to-run variance reported [L7 §2.3] | deterministic acceptance |
| robustness on clean CAD/FEA meshes | high when tolerance-aware; weak spots are tangent edges and narrow fillets | sensitive to inexact topology attributes on reconstructed B-Reps [L5 §2.2] | untested on systematic residuals [L2 §6] | **no evaluation on CAD tessellations, FEA meshes or deformed geometry exists** [L7 §2.6] | untested |
| robustness on noisy scans | needs robust estimators (RANSAC, M-estimators) | — | — | demonstrated advantage in segmenting noisy, unsegmented clouds [L7 §2.2] | promising |
| performance and memory | linear-algebra scale; per-call OpenCascade overhead must be avoided in loops [probe] | combinatorial search, bounded by heuristics | negligible | GPU training (Titan Xp to 8×H100), billion-parameter bases for code generation [L7 §2.6] | both |
| training data | none | none | none | large labelled corpora; random splits inflate scores (near-duplicates) [L7 §2.2] | as learned |
| generalisation | governed by explicit assumptions (types, tolerances) | as classical | as classical | drops 15–25 IoU points from synthetic sets to real scans [L5 §2.5] | as learned for proposals |
| industrial applicability | the documented basis of commercial tools (segment, fit, sketch, transfer) [L8 §2.1] | used in CAD feature recognition | — | no commercial use documented in the reviewed material | — |
| implementation complexity | moderate per stage; large overall | moderate | low | high (training pipelines, data) | highest |
| dependencies | NumPy, SciPy, OpenCascade (in stack) | in stack (`BOPAlgo_CellsBuilder`, `scipy.optimize.milp`) | in stack | PyTorch-class frameworks, GPUs, sometimes Gurobi [L7] | both |
| licensing | in stack: LGPL / BSD / MIT | in stack | in stack | code under GPL-3.0, CC BY-NC, or no licence in several cases [L8 §4] | as learned |
| OpenCascade compatibility | direct: outputs are kernel surfaces | direct | — | mostly point clouds, polylines or neural fields, not kernel B-Reps; no paper reports a kernel validity rate for learned topology [L4 §6] | via the classical stage |
| suitability for deformed geometry | the only family with published deformed-CAD methods (L6) | breaks on inexact coplanarity [L5 §2.8] | could choose analytic vs freeform | none trained or tested on deformed geometry | unknown |

**Conclusion.** The evidence favours a classical, deterministic pipeline for ReShape's main
inputs. Machine learning has a demonstrated advantage only for segmenting and classifying
noisy, unsegmented point clouds (the secondary scan use case), and in SHREC 2022 learned
*type classification* of pre-segmented primitives was the strongest component, while
parameter estimation remained better by least squares [Romanengo2022SHREC]. Learned methods
are therefore **deferred**; the first place they could be reconsidered is type
classification or segmentation proposals for scans, behind deterministic verification.

## 2. Preprocessing and edge classification ([03](03_mesh_preprocessing.md))

| Candidate | References | Mathematical basis | Inputs → outputs | Accuracy / robustness evidence | Cost | Complexity | Dependencies | Failure modes | Nominal | Deformed | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed dihedral threshold | [Yan2012; Xu2026; GmshDoc] | angle between facet normals | mesh → edge labels | ReShape study: smooth facets reach 13.9° > a 10° sharp edge at coarse settings | O(E) | trivial | trimesh | merges tangent faces; fails both ways on coarse exports | baseline | baseline | Alternative (baseline) |
| tessellation-aware classifier (runs, Gauss-map circles, θ/2 tangent signature) | [L1 §2.4 own analysis; ReShape study] | sag–angle relation $\theta=2\arccos(1-s/R)$ | mesh (+ exporter tolerances) → sharp / smooth / tangent / undecided | consistent with the measured θ/2 pattern; **not yet validated** | O(E) | moderate | NumPy | shallow sharp edges below the angular resolution (resolved after fitting) | yes | yes | **Initial** |
| per-vertex curvature thresholds | [Meyer2003; Rusinkiewicz2004; Lavoue2005] | discrete operators | mesh → curvature | no pointwise convergence guarantee [Hildebrandt2006]; unstable on strips and needles | O(V) | low | NumPy | CAD tessellations | no | dense FEA only | Alternative (dense FEA) |
| feature-preserving denoising | [Sun2007; Zheng2011] | normal filtering + vertex update | mesh → mesh | standard for scans | O(V·it) | moderate | NumPy | moves exact vertices | no | no | Rejected for CAD/FEA; Alternative for scans |
| remeshing / decimation | [Garland1997] | quadric error | mesh → mesh | removes exact samples | — | — | extra package | information loss | no | no | Rejected |
| sharpness indicator for $C^1$ vs $C^0$ (SmI) | [DiAngelo2010, P15] | observed vs curvature-predicted facet tilt, per vertex | mesh → smoothness index | best of compared methods on scan meshes by tenths of a percent; no CAD tessellations, no tangent class | O(V) | low | NumPy | thresholds still mesh dependent; tangent junctions score like sharp edges (reviewer proxy) | partly | yes | Alternative feature; benchmark in E2 |

## 3. Segmentation ([04](04_segmentation_and_recognition.md))

| Candidate | References | Basis | Inputs → outputs | Evidence | Cost | Complexity | Deps | Failure modes | Nominal | Deformed | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sharp-edge partition + recognition + fit-while-grow + Lloyd refinement + merge test | [L1 §4.1; Benko2001; Yan2012; Vieira2004] | alternate segmentation and type-specific fitting | mesh + edge labels → regions with types | components each documented; combined pipeline **unvalidated** | near-linear per pass | moderate–high | NumPy, SciPy, trimesh | narrow fillets; tangent chains; seeds | yes | yes (with deformation-aware tolerances) | **Initial** |
| direct segmentation (P03) | [Benko2001] | planarity filtering, hypothesis tests | points/mesh → regions | one synthetic object; thresholds unpublished | linear | moderate | NumPy | threshold choice | yes | partly | merged into Initial |
| hierarchical fitting | [Attene2006] | greedy dual-edge contraction by fit cost | mesh → cluster tree | ~8 s / 100k faces; qualitative comparison only | O(n log n) | moderate | NumPy | level choice; early blend merging [Yan2012] | yes | yes | Alternative |
| variational shape approximation with quadric/hybrid proxies | [CohenSteiner2004; WuKobbelt2005; Yan2012] | Lloyd minimisation of $E_d+E_n$ | mesh → regions + proxies | Tesa: RMS Hausdorff $3.3\times10^{-3}$ with 22 quadrics vs $2.1\times10^{-2}$ with 80 VSA planes [Yan2012] | iterative | moderate | NumPy | region count, seeds, no tori/blends in Yan | yes | yes | part of Initial (refinement step) |
| curvature clustering + RAG merging | [Lavoue2005] | K-means on principal curvatures | mesh → regions | Fandisk 128 → 25 regions | linear | moderate | NumPy | vertex curvature on CAD meshes | dense meshes | dense FEA | Alternative |
| Efficient RANSAC | [Schnabel2007] | minimal sets, localised sampling, scoring | points+normals → shapes + remainder | robust to noise; leaves freeform/blends; jagged mesh boundaries | $O(N/n)$ candidates | moderate | NumPy (re-implementation; reference code research-only) | over/under-segmentation; untuned baselines lose 15–35 mIoU to learned methods [L7] | scans | scans | Alternative (scans) |
| Hough voting in canonical pose | [Raffo2022; Romanengo2023] | canonical pose + low-dimensional voting | segments → types and parameters | better Dice than ParSeNet/HPNet on Fit4CAD (box plots) [L7] | 50.7 s/model | moderate | re-implementation (reference is GPL MATLAB) | needs segments | scans | ? | Alternative |
| learned segmentation (ParSeNet, HPNet, …) | [L7; Liu2024] | networks on point clouds | points → labels | surface F 0.78–0.79 vs 0.947 with GT in Point2CAD | GPU | high | PyTorch, GPUs | out of distribution; meshes unsupported | no evidence | no evidence | Rejected now; Future for scans |

## 4. Recognition and model selection ([04](04_segmentation_and_recognition.md) §3, §5)

| Candidate | References | Basis | Evidence | Failure modes | Status |
|---|---|---|---|---|---|
| Gauss-map pattern + line-element / slippage null space (Taubin-normalised) | [Hofer2005; Gelfand2004; AndrewsSequin2013; Benko2001] | eigen-analysis of $7\times7$ / $6\times6$ matrices of points and normals | classifies plane, sphere, cylinder, cone (spiral-centre test), extrusion, revolution, helix; exact on clean CAD normals | small patches look planar; heuristic eigenvalue gaps | **Initial** (hypotheses and initial values) |
| simplest type within vertex tolerance (CAD exports) | [AndrewsSequin2014; Benko2001; BeslJain1988] | nested hypothesis tests | sharp test when vertices are exact | systematic residuals (deformed) | **Initial** for CAD exports |
| G-MDL / G-AIC | [Kanatani2004] | penalised residual | G-MDL prefers degenerate models; untested on meshes | systematic, non-Gaussian residuals | **Initial** for imperfect data (Design Intent: G-MDL; As-Is: G-AIC with deformation bound) — provisional |
| lowest residual | [Liu2024; Raffo2022] | — | biased towards complex types for nested families [L2 §2.4] | over-complex types | Rejected |
| learned type classifier | [Romanengo2022SHREC] | networks | macro accuracy 0.9935 on pre-segmented clouds | ML runtime | Future (scans) |

## 5. Analytic fitting ([05](05_surface_fitting.md))

| Candidate | References | Basis | Evidence | Failure modes | Status |
|---|---|---|---|---|---|
| reduced direct fits for initial values (SVD plane, Pratt sphere, Hyper/Pratt circle after axis) | [Shakarji1998; AlSharadqahChernov2009; Lukacs1998 R2] | generalised eigenproblems | Pratt sphere = faithful sphere optimum (P07 review, verified); Hyper has zero essential bias for circles | Kåsa-type fits on short arcs | **Initial** (initialisation) |
| faithful curvature parametrisation + Levenberg–Marquardt | [Lukacs1998; Marshall2001] | $\tilde d=d+d^2/(2h)$, flattening as interior limit | formulas verified numerically; paper evidence thin | torus $s\to0$ singular; cone apex plane; polar singularities | **Initial** (hypothesis tests near degeneracy) |
| orthogonal distance fitting (NIST distance functions) | [Shakarji1998; Ahn2002] | exact distances, LM with restart | metrology reference; small-patch cylinders/cones hardest | initial values | **Initial** (final parameters, reports) |
| general quadric fit | [AndrewsSequin2014; Birdal2020] | algebraic | loses the surface type | wrong types | Rejected |
| PCA axis for cylinders | [Eberly2024; Nurunnabi2017] | point covariance | wrong for oblique cuts; 3.63 m vs 1 m radius with outliers | partial arcs | Rejected |
| learned parameter regression | [Romanengo2022SHREC] | networks | ~10× worse than least squares; catastrophic outliers in unsafeguarded hybrids | | Rejected |
| robust loss (Huber / soft-L1) scaled by $\tau_v$ | [L2 §2.5] | M-estimation | handles boundary leakage | scale choice | **Initial** |

## 6. Constraints and regularisation ([05](05_surface_fitting.md) §5)

| Candidate | References | Basis | Evidence | Failure modes | Nominal | Deformed | Status |
|---|---|---|---|---|---|---|---|
| detection by clustering with consistent tolerances + greedy selection with DOF check | [Langbein2004SMI] | clustering, solvability test | major regularities robust; minor ones often ambiguous (14–45 of 25–287 selected) | minor regularities | yes | report only | **Initial** (detection) |
| sequential prioritised elimination | [Benko2002; BenkoVarady2002] | linearised constraints eliminated in priority order | handles redundancy and contradiction; order dependent | no residual check (added by ReShape) | yes | no | **Initial** (enforcement) |
| statistical acceptance per constraint | [L2 §2.6 proposal] | residual increase vs tolerance model | none published | thresholds from tolerance model | yes | yes (as reporting gate) | **Initial** (ReShape addition) |
| staged relation graphs + interior point | [Li2011] | orientation → placement → equality | erased a real 0.1 mm difference | over-regularisation | planar-dominated parts | no | Alternative |
| three-stage datum regularisation (frame, positions, dimensions) | [Gauthier2018thesis, via L8] | area-weighted orientation graph, quantised angles | deterministic, explainable | angle quantisation | yes | no | Alternative |
| penalty with increasing weights | [Werghi2002; Fisher2004] | penalties | 60 mm radius recovered as 59.54 mm with seven constraints | ill-conditioning | yes | no | Alternative |
| integrated detection and enforcement for mesh RE | [Kovacs2015, P17] | hard tolerance gate + Benkő elimination + alignment, grid, symmetry | worked examples; deviation growth accepted without criterion | over-regularisation; no As-Is evidence | yes (Design Intent only) | no | Alternative (alignment step optional for Design Intent) |

## 7. Freeform surfaces ([06](06_freeform_reconstruction.md))

| Candidate | References | Basis | Evidence | Failure modes | Nominal | Deformed | Status |
|---|---|---|---|---|---|---|---|
| per-face regularised least squares + parameter correction + knot insertion, boundary curves first, mean-value parametrisation | [L3 §4.1; Pottmann2003; Greco2018; FloaterHormann2005; Eck1996] | sparse linear LSQ with thin-plate fairness; Newton projection | components well documented; two-sided stopping rule | smoothing weight choice; folding on coarse starts | yes | yes (main As-Is tool) | **Initial** |
| gridded resampling + `GeomAPI_PointsToBSplineSurface` | [Krishnamurthy1996; probe] | grid approximation | works on grids; raises degree to 7–8 by default | non-four-sided regions | four-sided faces | yes | Alternative |
| GeomPlate / `BRepOffsetAPI_MakeFilling` | [OCCT docs via L3; probe] | plate energy + constraints | accepts scattered points; G0–G2 errors reported | "if possible"; ignores incompatible constraints | N-sided fills | small regions | Alternative |
| Gordon surface through a curve network | [`GeomFill_Gordon`, probe] | transfinite interpolation | available; not evaluated | needs a compatible curve network | ? | ? | Future (evaluate) |
| automatic G1 patch network (Peters scheme) | [Eck1996] | quad base complex + $G^1$ construction | max error 0.27–1.44 % of diameter; no creases | creases; ambiguous appendix formulas | large sculpted regions | whole-part As-Is | Future |
| THB-spline adaptive fitting | [Giannelli2023; Kiss2014] | hierarchical refinement | ~70 % fewer DOFs at equal tolerance | must be converted to tensor-product for OCCT/STEP export | yes | yes | Future (G+Smo, MPL-2.0) |
| field-guided quad-layout multipatch | [Wei2025; Bommes2013] | QuadriFlow layout + Floater + LSQ | C0 only in the open pipeline | continuity | large regions | yes | Future |
| implicit neural surfaces | [Liu2024] | per-face INR | best residual on ABC freeform; **not CAD-exchangeable** | export | no | no | Rejected |
| learned spline fitting (SplineNet, NURBS-Diff) | [L3 §4.3] | networks | ParSeNet's final surfaces use classical least squares anyway | | no | no | Rejected |

## 8. B-Rep topology ([07](07_brep_reconstruction.md))

| Candidate | References | Basis | Evidence | Failure modes | Status |
|---|---|---|---|---|---|
| topology first from the region adjacency graph; sharp edges by exact intersection with mesh-selected branch; smooth edges constructed; shared edges; validity checks | [Benko2001; Beniere2013; Varady2008; L4 §4.1] | combinatorial topology + kernel geometry | the documented basis of every working pipeline [L4] | vertices of valence ≥ 4; slivers; segmentation errors | **Initial** |
| ComplexGen identities + small ILP repair | [Guo2022; `scipy.optimize.milp`] | integer programming on the complex | removed all inconsistency in ComplexGen | — | **Initial** (consistency check) |
| cell complex with inside/outside labelling (`BOPAlgo_CellsBuilder`, `MakerVolume`) | [NanWonka2017; Bauchet2020; probe] | arrangement + labelling | valid by construction; planar-only in published methods | tangent contacts; needs all surfaces | Alternative (validation, repair, fillet-free parts) |
| independent faces + sewing | [L4 §2.5] | sewing | simple | gaps hidden in tolerances | Alternative (fallback) |
| all-pairs intersection without adjacency | [L4 §2.1] | arrangement of curves | spurious branches | — | Rejected |
| learned chain complex (ComplexGen, Split-and-Fit) | [Guo2022; Liu2024SF] | networks + ILP | no kernel validity rates; contradictory benchmark numbers | ML, Gurobi | Rejected now |
| faceted conversion + `UnifySameDomain` | [probe] | one face per triangle, coplanar merge | 126 faces for 126 triangles | no analytic faces | Baseline only |
| smooth edges by surface intersection | [Benko2001; probe; Patrikalakis2004] | SSI | 0/1/2 curves within $10^{-6}$ | ill-posed | **Rejected** |
| smooth edges by constrained fitting / rolling-ball / profile / polyline fit | [Benko2002; Kos2000, P19; Benko2001; Park2019] | auxiliary objects, blend geometry | documented; maximum ball exact for exact data (P19) | 1-facet fillets; accuracy of fitted primaries | **Initial**, improved in Phase 1B |

## 9. Parametric features ([08](08_parametric_feature_reconstruction.md))

| Candidate | References | Basis | Evidence | Failure modes | Status |
|---|---|---|---|---|---|
| rule-based blend/chamfer identification + `BRepAlgoAPI_Defeaturing` | [Venkataraman2002; Shi2020; OCCT docs; probe] | B-Rep rules + kernel defeaturing | defeaturing restored exact sharp-box volume (probe) | tangent neighbours; vertex blend networks | **Initial** |
| zone-graph sketch-extrude search with heuristic scoring | [Xu2021] | face extension, cell decomposition, best-first search | ~80 % of 8,625 Fusion 360 models; median error 0.50 % (heuristic) vs 0.72 % (network) | no revolve/taper; GFA numerics 14–16 % of failures; overshadowed operations | **Initial** |
| revolves from coaxial face groups; profiles by sectioning; constraint inference | [Hofer2005; Benko2001; Zhao2024] | geometry | documented components | — | **Initial** |
| B-Rep-native symmetry with validity intervals; patterns by progression fitting | [Li2010; Nandi2020] | consistent clustering, polynomial fits | documented | tolerance choice | **Initial** |
| minimal CSG (InverseCSG, boundary-to-CSG) | [Du2018; ShapiroVossler1993] | program synthesis / separation | all 50 benchmark meshes < 7 % relative error | editability; size limits | Alternative |
| template fitting through the native API | [Buonamici2018b] | PSO on template parameters | 0.0846 mm mean parameter error; hours to days | needs a template; fixed topology | Alternative (part families) |
| evolutionary CSG | [Fayolle2016] | genetic search | minutes to hours | bloat, parameter sensitivity | Alternative (fallback) |
| learned sequence / code generation (DeepCAD, CAD-Recode, cadrille) | [L5 §2.5] | networks, LLMs | 90 % IoU synthetic, 68–74 % real scans; no revolve/fillet | approximate; inconsistent published figures | Rejected now; Future as proposal generator |
| STEP construction-history exchange | [Kim2007NIST; L8 §2.4] | ISO 10303-55/108/111/112 | no current CAx-IF practice; no evidence of NX/CATIA import | — | Rejected; macro-parametric replay instead |

## 10. Deformed geometry ([09](09_deformed_geometry_reconstruction.md))

| Scenario | Candidate | References | Evidence | Failure modes | Status |
|---|---|---|---|---|---|
| S3 | material-coordinate refit: least squares on control-point displacements with fixed $(u,v)$; edges sequential (Gaun) or joint penalty (Baumgärtner) | [Gaun2014, P25; Baumgartner2020, P24; Louhichi2015] | Louhichi: max 0.002–0.015 mm on 0.17–3 mm; Gaun: max $10^{-4}$–$8\times10^{-3}$ mm (training residuals); Baumgärtner: gaps $4.6\times10^{-6}$ units, 0.011° with coupling | trims, empty knot spans, uncoupled edges open gaps; analytic types lost | **Confirmed core**, edge variant to benchmark (E8) |
| S3 | per-face lattice refit | [Louhichi2009EJCM; Louhichi2015] | as above | separate edge fits | Alternative |
| S3 | global composition with a Bézier volume | [Hube2023] | max 0.15 mm on 18.9 mm deflection (high degree) | degree growth to 24; single span; moderate deformations | Future |
| S3 | control-point morphing + G0/G1 repair | [Gagliardi2019; Lingbeek2005] | < 0.2 mm on 4.2 mm springback; gaps | non-affine field ≠ surface map | Alternative (when only morphing tools exist) |
| S2 | rigid + non-rigid registration (NICP), then S3 | [Amberg2007; Sabri2013] | no published accuracy for FEA meshes | thin parts, symmetry | **Initial** |
| S2 | FE-based virtual fixtures (GNIF, IDI) | [RadvarEsfahlan2012; Abenhaim2011] | metrology practice | needs material data and boundary conditions | Rejected (out of scope for a geometry tool) |
| S1 | standard pipeline + per-face analytic/freeform rule with the deformation bound | [09 §6; ReShape deformation-preservation study, 02 §9.5] | no published S1 accuracy | unvalidated rule | **Initial** |

## 11. Unresolved questions that affect selection

Listed with their consequences in [14](14_open_research_questions.md). The three that most
affect the selections above are: the tessellation-aware edge classifier (unvalidated), model
selection with systematic residuals (untested in the literature), and the analytic-versus-
freeform rule for deformed faces (proposed, not published).

## 12. Phase 1B reassessment of the selections

Status of every Phase 1 selection after the eleven supplementary papers (P15–P25), the
deformation-preservation correction and the three-mode structure
([11 §0](11_proposed_reconstruction_methodology.md)). Classes: **Confirmed**,
**Improved** (same method, evidence-based additions), **Replaced**, **Still provisional**
(no decisive evidence), **Requires benchmark verification** (the decisive evidence can only
come from a Phase 2 experiment, E1–E10 in [12 §8](12_benchmark_and_validation_strategy.md)).
No method was replaced only because a newer paper proposes a different one. Details and
evidence: [17](17_supplementary_review_and_scientific_audit.md) and section 14 of each review.

| Stage | Phase 1 selection | Phase 1B status | Reason | Modes |
|---|---|---|---|---|
| preprocessing | weld, topology, validity only; vertices treated as exact | **Confirmed**; benchmark E1 for other exporters | no new source contradicts; Mesh2Brep's inputs are remeshed, not CAD tessellations [P22] | 1, 2, 3 |
| edge classification | tessellation-aware run classifier ($\theta/2$ signature, Gauss-map circles) | **Still provisional; requires benchmark E2** | Di Angelo confirms that single thresholds fail and supports predicting facet tilt from curvature, but tests no CAD tessellation and has no tangent class; a reviewer proxy shows a vertex smoothness index scores a coarse tangent junction above a 45° sharp edge [P15]; Jiao & Bayyana 2008 requested (High) | 1 |
| segmentation | sharp-edge partition + recognition + fit-while-grow + refinement + merge | **Improved; requires benchmark E3** | add Benkő–Várady direction, apex and axis filters to split smooth regions without a dihedral angle [P21]; optional Mesh2Brep σ-loop outlier removal with a σ floor from the chord tolerance (σ → 0 on exact data) [P22]; Gauss-map axis proposals and set-cover selection as candidates [P23]; Le & Duan's tolerances (0.5 % of the diagonal, 20°) are far too loose for CAD | 1 |
| recognition and model selection | Gauss map + line-element / slippage; simplest type within vertex tolerance (CAD); G-MDL/G-AIC (imperfect data) | **Confirmed** (recognition), **Still provisional** (selection for imperfect data); E3 | Gauss-map classes confirmed [P21]; the literature uses different type orders (plane, sphere, cylinder, cone, torus [P20]; plane, cylinder, cone, sphere, torus [P21]), so ReShape must fix and state one; Mesh2Brep's lowest-σ choice without complexity penalty is unsuitable for nested types [P22] | 1; type recovery in 2, 3 |
| analytic fitting | closed-form starts, faithful parametrisation + LM, orthogonal-distance final fit | **Confirmed**; E4 | Marshall 2001 printed formulas agree with the support script to $10^{-14}$; adds an explicit axis-from-normals initialiser (Eqs. 41–44; one of its two roots is spurious) and the sphere Jacobian; the Pratt claim and the torus singularity remain as in P07 [P20] | 1, 2, 3 |
| constraints | detection + greedy selection with DOF check; Benkő sequential elimination; ReShape statistical acceptance | **Improved**; E6 | Langbein, Kovács and Mesh2Brep have no residual or statistical test and show over-regularisation (3° accepted, 11° imposed for 10° [P16]; deviation rising 0.996 → 1.132 called negligible [P17]); order: statistical acceptance first, DOF test as consistency filter; catalogue extended by Mesh2Brep's offset tangency, auxiliary-point common vertex and collinearity [P22]; Kovács alignment optional for Design Intent; never snap in As-Is | 1 (Design Intent); optional idealisation in 2 |
| fillet radius | rolling ball (spine or maximum ball), flagged poorly conditioned | **Improved**; E5 | per-vertex maximum ball against fitted primaries is exact for exact data; an $n$-facet fillet has $n-1$ interior vertices, so 1-facet fillets need other evidence; curvature method rejected (8.5 % mean, 41.9 % max error on noisy data) [P19]; Mesh2Brep Eq. 6 as a cheap cross-check (+19 % at the smallest radius) [P22] | 1 |
| freeform faces | per-face regularised LSQ + parameter correction + knot insertion | **Confirmed**; minor improvement | rank-revealing or damped solver (Gaun's truncated SVD, `lsmr`) instead of normal equations [P25] | 1, 2, 3 |
| B-Rep topology | topology first; sharp edges by intersection; smooth edges constructed; ILP consistency repair | **Confirmed**, **Improved**; E7 | all new sources build topology first and avoid intersecting smooth edges [P16, P18, P21, P22]; add Mesh2Brep's auxiliary-point constraint for vertices of valence ≥ 4 and Várady's blend-network vocabulary [P22, P18] | 1 |
| parametric features | blend removal + zone-graph search + revolves | **Still provisional** | no new evidence | 1 |
| Mode 3 (S3) | material-coordinate refit, edges first | **Confirmed core, Improved**; edge treatment **requires benchmark E8** | Gaun Eqs. 26–38 are this method; add shared edges solved once, truncated SVD, artificial displacement nodes, G1 repair on both faces, held-out error [P25]; Baumgärtner's joint penalty coupling is a second edge variant (works for trimmed edges; gaps $4.6\times10^{-6}$ units and 0.011° with coupling, > 0.1 units and ~3° without) [P24]; analytic faces by free analytic refit within $\tau_{\text{rec}}$ (neither source keeps analytic types) | 3 |
| Mode 2 (S2) | rigid + non-rigid registration, then the Mode 3 refit | **Still provisional**; E8 | no new source; Gaun gives no method without correspondence; projecting the deformed STL onto the original CAD and solving the Mode 3 system is a reviewer interpretation needing iteration and tests [P25] | 2 |
| As-Is analytic-or-freeform rule | $\tau<\rho_mA_{\min}$ | **Replaced** (mathematical correction) | the free-fit reconstruction error bounds the lost normal deformation for every mode; the Phase 1 rule was unsatisfiable when representable modes were included ([02 §9.5](02_mathematical_foundations.md)) | 1, 2, 3 |
| hot-to-cold | not addressed | **New** | geometric morphing vs inverse thermo-mechanical analysis; naive reversal flagged ([11 §0.2](11_proposed_reconstruction_methodology.md)); E10 | 2, 3 |
| validation | two-sided distances, CAx-IF thresholds | **Improved** | add lost deformation $\ell$, held-out errors, edge gaps and normal-angle jumps (shown necessary by P24); ISO 10360-6 still missing (C12) | 1, 2, 3 |

## 13. Phase 2 evidence

The Phase 2 experiments changed or qualified several selections of §12 (tangent edges found by
fitting rather than a local rule; facet evidence mandatory for type selection; normalisation of
fit data; torus acceptance criterion; tangent-contact fillet estimator; joint edge coupling and
control-net smoothing in Mode 3 with analytic faces converted by default). The table of changes
and the evidence are in [20 §11](20_phase2_experiments.md). Validated and provisional findings are
distinguished there; no selection is final before Phase 3 integration tests. Phase 3
superseded "analytic faces converted by default": analytic faces are kept when a free refit
meets the target ([../architecture/11_architecture_decisions.md](../architecture/11_architecture_decisions.md), ADR-008).
