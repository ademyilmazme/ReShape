# 14 — Open research questions

Consolidated from the stage documents (03–09), the reviews and the literature notes. Each
question says why it matters, what is known, and how ReShape can resolve it: by
**experiment** (benchmark phase), by **acquisition** of a paper
([15](15_additional_papers_required.md)), or by **design decision** (architecture phase).
Questions marked ★ affect a provisional selection in
[10_algorithm_comparison.md](10_algorithm_comparison.md).

## 1. Mesh input and preprocessing

| # | Question | Known | Resolution |
|---|---|---|---|
| Q1 ★ | Does the tessellation-aware edge classifier (runs, Gauss-map circles, θ/2 tangent signature) separate sharp from smooth edges on real CAD exports? | single global thresholds fail at coarse settings (ReShape study); no paper states the test [L1 §6] | experiment; acquisition C1 |
| Q2 | Do commercial exporters (NX, CATIA, the ABC/Onshape pipeline) place STL vertices exactly on the surface, as OpenCascade does? | verified for OpenCascade only | experiment (ABC STEP/mesh pairs) |
| Q3 | Do FEA exporters preserve vertex order between undeformed and deformed exports? | undocumented in the vendor pages read [L6 §6.1] | experiment per solver |
| Q4 | How should welding tolerances be bounded so that tiny gaps close without collapsing small features? | must be tied to float32 resolution and the shortest legitimate edge [L1 §4.1] | experiment |

## 2. Segmentation and recognition

| # | Question | Known | Resolution |
|---|---|---|---|
| Q5 ★ | How does the proposed segmentation pipeline compare with alternatives on CAD tessellations with ground-truth faces? | **no such benchmark exists**; published comparisons are qualitative or semantic [L1 §6] | experiment (synthetic generator, ABC) |
| Q6 ★ | Does model selection behave sensibly when residuals are systematic (chord error, deformation) rather than Gaussian? | G-AIC / G-MDL derived for Gaussian noise; never tested on meshes [L2 §6] | experiment |
| Q7 | Which cone/cylinder disambiguation works best on narrow patches: faithful parametrisation, spiral-centre test, or scaling-parameter threshold? | three remedies, never compared [L2 §6] | experiment |
| Q8 | How should fillets one to three facets wide be recognised and their radius estimated? | vertices exact, but few samples; blend radius estimation poorly conditioned [L5 §2.8] | experiment; acquisition C5 |
| Q9 | Which eigenvalue-gap thresholds for kinematic recognition follow from a tolerance model, rather than the heuristic $g=100$–$300$? | all published thresholds are scale dependent heuristics [L2 §6] | derivation + experiment |

## 3. Fitting and constraints

| # | Question | Known | Resolution |
|---|---|---|---|
| Q10 | Below which $\lvert s\rvert$ must the torus hypothesis yield to the cylinder at ReShape's working scales? | the faithful torus is singular as $s\to0$; identity error $1.7\times10^{-6}$ at $s=10^{-5}$ on unit-scale data ([02 §2.4](02_mathematical_foundations.md)) | experiment |
| Q11 | Do the Hyper-fit bias advantages for circles carry over to cylinders, cones and tori in 3D? | shown for circles only [AlSharadqahChernov2009] | literature / experiment (relevant to scans and deformed parts) |
| Q12 ★ | Is the per-constraint statistical acceptance test (residual increase within the tolerance model) sufficient to prevent over-regularisation? | classical methods accept constraints without such a check [Benko2002]; GlobFit erased a real 0.1 mm difference [Li2011] | experiment; acquisitions C2, C3 |
| Q13 | Is there an order-independent, global constraint selection with a statistical criterion? | greedy, priority-dependent methods only [L2 §6] | research |
| Q14 | Which printed formulas of Benkő et al. 2002 (cone and torus $S$ vectors, two table entries) are wrong? | flagged by the P09 reviewer | rederivation before use |

## 4. Freeform reconstruction

| # | Question | Known | Resolution |
|---|---|---|---|
| Q15 | How should the smoothing weight be chosen for noise-free, faceted meshes? | no rule exists; statistical rules assume random noise [L3 §6] | experiment |
| Q16 | Do squared- or tangent-distance terms keep the degree-of-freedom savings of parameter correction on surfaces without its risks (folding)? | curve evidence only [L3 §6] | acquisition H7; experiment |
| Q17 | How much accuracy does exact G1 cost compared with G1 within tolerance between fitted patches? | not quantified in any source [L3 §6] | experiment |
| Q18 | Which CAD systems read `locally_refined_spline_surface` (ISO 10303-42:2021) from STEP? | OpenCascade appears not to [L3 §6] | vendor inquiry |

## 5. B-Rep topology

| # | Question | Known | Resolution |
|---|---|---|---|
| Q19 ★ | At what dihedral angle between fitted surfaces is intersection safe for an edge ("sharp")? | no source gives a threshold [L4 §6]; tangent intersection is ill-posed (probe) | experiment (calibrate on synthetic parts) |
| Q20 | How should vertices with four or more edges be treated: short-edge insertion, constrained common vertex, or tolerance enlargement? | three options, never compared [L4 §6] | experiment |
| Q21 | What sewing tolerance is safe for coarse FE meshes? | not addressed in the sources [L4 §6] | experiment |
| Q22 | Is OpenCascade 8.0.1 robust enough on near-tangent configurations, or is 8.0.2 needed? | anecdotal issues; tolerance-growth fix in 8.0.2 [L8 §2.5] | experiment; environment decision when pythonocc builds against 8.0.2 |

## 6. Parametric features

| # | Question | Known | Resolution |
|---|---|---|---|
| Q23 | How robust is face extension and cell building (`BOPAlgo_CellsBuilder`) on approximately coplanar, reconstructed faces? | 14–16 % of zone-graph failures come from numerics even on exact models [Xu2021] | experiment |
| Q24 | How can editability be measured? | no validated metric exists [L5 §2.6] | design (ReShape edit-robustness test, [12 §3.4](12_benchmark_and_validation_strategy.md)) + experiment |
| Q25 | Do NX or CATIA import STEP construction history today? | no evidence found; no current CAx-IF practice [L5 §2.7; L8 §2.4] | acquisition H22; vendor inquiry |
| Q26 | How should blend suppression behave on approximate B-Reps (tangent neighbours, vertex blend networks)? | no published comparison [L5 §6] | experiment; acquisitions H4, H26 |

## 7. Deformed geometry

| # | Question | Known | Resolution |
|---|---|---|---|
| Q27 ★ | When should a deformed face stay analytic? Is the bound $\tau<\rho_mA_{\min}$ adequate beyond the cylinder modes tested? | no published criterion [L6 §6.1]; ReShape derived the bound from one cylinder experiment | experiment (more surface types and modes, SimJEB) |
| Q28 | What is the accuracy of S1 reconstruction (deformed STL only)? | unknown [L6 §6.1] | experiment (SimJEB) |
| Q29 | What error does projecting a C0 FE displacement field onto a spline space introduce, and what knot refinement does a tolerance require? | unanalysed [L6 §6.1] | analysis + experiment |
| Q30 | How large are edge gaps and G1 angle jumps after deformed reconstruction? | never reported quantitatively [L6 §6.1] | experiment (new metric in [12](12_benchmark_and_validation_strategy.md)) |
| Q31 | How accurate is face-label transfer after non-rigid registration (S2)? | unevaluated [L6 §6.1] | experiment |
| Q32 | What geometric accuracy and continuity does re-analysis on deformed geometry need? | undefined in the literature [L6 §2.8] | user requirement |
| Q33 | How are contact-induced topology changes and defeatured FE models handled? | largely untreated [L6 §6.1] | research |
| Q34 | Can design intent and deformation be separated in feature recovery (Design Intent from deformed parts)? | no source addresses it [L5 §6] | research |

## 8. Benchmarks and metrics

| # | Question | Known | Resolution |
|---|---|---|---|
| Q35 | What do the ABC files actually contain (mesh format, units, watertightness, label schema)? | not stated in the paper [Koch2019] | inspection in the benchmark phase; acquisition H24 |
| Q36 | Have the CAx-IF validation thresholds changed since release 4.2? | release 4.6 could not be fetched | acquisition H21 |
| Q37 | How should least-squares residuals relate to ISO form tolerances (minimum zone)? | stated from memory only in L7 | acquisition C12 |

## 9. Contradictions recorded in the literature

| Topic | Contradiction | Sources |
|---|---|---|
| geometric vs algebraic fitting | Hyper algebraic circle fit had lower MSE than the geometric fit, against the common view that orthogonal fitting is best | [AlSharadqahChernov2009] vs [Fisher2004; Shakarji1998] |
| LSCM injectivity | the LSCM abstract says no flips; the survey says folds are possible | [Levy2002] vs [FloaterHormann2005] |
| IGA scope | "limited to 2D linear elasticity" vs nonlinear IGA on trimmed multi-patch B-Reps | [Louhichi2015] vs [Breitenberger2015] |
| exact composition | "mathematically exact" composition vs degree reduction and single-span limits | [Hube2023] (L6 §6.2) |
| learned B-Rep benchmarks | ComplexGen face–edge F1 0.599 in one paper, 0.186 in another | [L4 §6] |
| CAD-Recode results | 92.0 % vs 87.1 % IoU on DeepCAD; 74.2 % vs 60.5 % on CC3D, by source | [L5 §6] |
| curvature estimator stability | normal-cycle tensor "most stable" on CAD meshes vs degrading most under irregular tessellation | [Lavoue2005] vs [Rusinkiewicz2004] |
| Pratt sphere fit | the paper says terms of Pratt's form diverge as curvature vanishes; the reviewer derivation shows they stay bounded under Pratt's normalisation (Eq. 9) and diverge only under $A=1$ | [Lukacs1998] (P07 review R2) |
