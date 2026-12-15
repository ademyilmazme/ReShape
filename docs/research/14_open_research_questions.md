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
| Q27 ★ | When should a deformed face stay analytic, and which $\tau_{\text{rec}}$ suits which use case? | no published criterion [L6 §6.1; Gaun2014 treats freeform faces only]; Phase 1B replaced the Phase 1 bound by $e_{\max}\le\tau_{\text{rec}}$, which bounds lost normal deformation for every mode (02 §9.5); the tolerance value is a requirement | experiment (more surface types and modes, SimJEB) |
| Q28 | What is the accuracy of S1 reconstruction (deformed STL only)? | unknown [L6 §6.1] | experiment (SimJEB) |
| Q29 | What error does projecting a C0 FE displacement field onto a spline space introduce, and what knot refinement does a tolerance require? | unanalysed [L6 §6.1] | analysis + experiment |
| Q30 | How large are edge gaps and G1 angle jumps after deformed reconstruction? | never reported quantitatively [L6 §6.1] | experiment (new metric in [12](12_benchmark_and_validation_strategy.md)) |
| Q31 | How accurate is face-label transfer after non-rigid registration (S2)? | unevaluated [L6 §6.1] | experiment |
| Q32 | What geometric accuracy and continuity does re-analysis on deformed geometry need? | undefined in the literature [L6 §2.8] | user requirement |
| Q33 | How are contact-induced topology changes and defeatured FE models handled? | largely untreated [L6 §6.1] | research |
| Q34 | Can design intent and deformation be separated in feature recovery (Design Intent from deformed parts)? | no source addresses it [L5 §6] | research |

### 7.1 Questions added in Phase 1B (modes and hot/cold workflows)

| # | Question | Known | Resolution |
|---|---|---|---|
| Q38 | Which field semantics does each user workflow deliver to Mode 3 (forward field on the cold geometry, converged inverse field, or a field from analysing the hot shape), and can ReShape detect a mismatch? | only the converged inverse field makes hot-to-cold a geometric problem; naive reversal errs at second order in strain and rotation (0.03–0.76 mm for 1–5° untwist at 100 mm in the idealisation) ([11 §0.2](11_proposed_reconstruction_methodology.md)) | B: workflow definition with the user; P2: E10 on analytic fields; a CAE partner dataset for a real inverse case |
| Q39 | Does repeated Mode 3 morphing inside a CAE hot-to-cold loop accumulate fitting error, and is morphing from the original CAD with the accumulated field sufficient to avoid it? | no source reports it; Gaun applies one field once [P25] | P2: E10 |
| Q40 | How should analytic faces be updated in Mode 3: free analytic refit, constrained update of selected parameters (radius, position), or conversion to B-spline? | neither Gaun nor Baumgärtner keeps analytic types [P25, P24]; the free refit preserves rigid and size modes exactly (02 §9.5) | P2: E8 |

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

## 10. Phase 1B reassessment and Phase 2 readiness (2026-12-15)

The eleven supplementary papers (P15–P25) were checked against every question (Q1–Q37,
plus Q38–Q40 added in §7.1). **No
question is fully resolved by the literature.** Several are partly answered; the evidence
is in section 14 of each review and in
[17](17_supplementary_review_and_scientific_audit.md). Categories:

- **R**: resolved through supplementary literature (none);
- **B**: must be resolved before implementation of the stage concerned (a requirement,
  a derivation or a data check that no benchmark can replace);
- **P2**: should be resolved through Phase 2 benchmarks;
- **D**: can be deferred to later development phases.

| Q | Category | Phase 1B evidence (partial answers) | What remains |
|---|---|---|---|
| Q1 ★ | P2 | Di Angelo 2010 confirms that single thresholds fail across meshes and supports predicting facet tilt from curvature; it has no tangent class and no CAD tessellations [P15]; Várady 2007 argues the same, without criteria [P18] | per-edge precision/recall on CAD tessellations (experiment E2) |
| Q2 | P2 | — | check ABC and SimJEB meshes against their STEP files (E1) |
| Q3 | P2 / D | SimJEB sample: OBJ vertex order = CSV node order (02, 12 §2.2) | all SimJEB models (E1); commercial FE exporters deferred |
| Q4 | P2 | — | E1, E2 |
| Q5 ★ | P2 | Le & Duan 2017 is the only new source with numbers against Efficient RANSAC and GlobFit, on 18 scan-like models without ground-truth faces (GlobFit's error exceeds RANSAC's on 11 of 16) [P23]; Mesh2Brep and Várady 2007 report no segmentation accuracy [P22, P18] | E3 |
| Q6 ★ | P2 | Mesh2Brep chooses the type with the lowest σ, without a complexity penalty [P22] | E3 |
| Q7 | P2 | Benkő–Várady: the distance of the Gauss-circle plane equals the sine of the cone half-angle, ≈ 0 means cylinder, but no tolerance is given [P21]; Marshall's parametrisation links cone and cylinder smoothly, untested on narrow patches [P20] | E3, E4 |
| Q8 | P2 | Kós 2000: an *n*-facet fillet has *n*−1 interior vertices; the maximum-ball estimate is exact for exact vertices and exact primaries; a 1-facet fillet has no usable vertex (reviewer derivation, checked) [P19]; Mesh2Brep Eq. 6 as a cheap estimator, +19 % error at the smallest radius [P22] | E5 |
| Q9 | P2 | not answered: the axis-filter eigenvalues scale with sample count and length unit (reviewer check), so absolute tolerances cannot transfer [P21] | E3 |
| Q10 | P2 | Marshall 2001 gives the $s\to0$ limit but no threshold; the identity gap of the faithful distance grows from $1.3\times10^{-10}$ at $s=10^{-3}$ to $1.8\times10^{2}$ at $10^{-9}$ (reviewer run of the support script) [P20] | E4 |
| Q11 | D | — | only relevant for noisy (scan) input |
| Q12 ★ | P2 | Langbein 2004, Kovács 2015 and Mesh2Brep all accept constraints without a residual or statistical test; Langbein's own results show a 3° tolerance accepted and 11° imposed for a 10° design angle [P16, P17, P22] | E6 |
| Q13 | D | Langbein's selection is greedy and order dependent; the authors call for a global method [P16] | research question |
| Q14 | B | — | re-derive the flagged formulas before implementing constrained fitting |
| Q15 | P2 | Gaun 2014 uses truncated SVD without smoothing; Baumgärtner uses α/β regularisation with scale issues [P25, P24] | E8 |
| Q16 | D | — | freeform refinement phase |
| Q17 | P2 / D | Gaun's second-row G1 repair; Baumgärtner's rotation coupling [P25, P24] | E8 for deformed faces; rest deferred |
| Q18 | D | — | vendor inquiry |
| Q19 ★ | P2 | no new source gives an angle; Mesh2Brep decides "not tangent" per primitive pair [P22] | E2, E7 |
| Q20 | P2 | Mesh2Brep's auxiliary-point constraint for a common vertex [P22] | E7 |
| Q21 | P2 | — | E7, E8 (SimJEB meshes) |
| Q22 | P2 | — | E7 |
| Q23 | D | — | feature phase |
| Q24 | D | — | feature phase |
| Q25 | D (B for the CAD adapters) | — | vendor inquiry before the adapter phase |
| Q26 | D | Várady 2007 vocabulary for blend networks [P18] | feature phase |
| Q27 ★ | B + P2 | Phase 1B corrected the acceptance rule: a free fit with reconstruction error $\le\tau_{\text{rec}}$ bounds the lost normal deformation for every mode (02 §9.5); Gaun and Baumgärtner keep no analytic faces [P25, P24] | B: the user's accuracy requirement $\tau_{\text{rec}}$ (with Q32); P2: other surface types and SimJEB fields (E8) |
| Q28 | P2 | — | E8 (SimJEB, S1) |
| Q29 | P2 | Gaun: training residuals $10^{-4}$–$8\times10^{-3}$ mm; Baumgärtner: refinement rule and mapping errors [P25, P24] | E8 with held-out nodes |
| Q30 | P2 | Baumgärtner: without coupling gaps > 0.1 units and kinks up to about 3°; with coupling $4.6\times10^{-6}$ units and 0.011° [P24] | E8: sequential (Gaun) vs joint penalty (Baumgärtner) |
| Q31 | P2 | — | E8 (S2 on SimJEB) |
| Q32 | B | Gaun and Baumgärtner state G1/G2 needs for flow analysis, without numbers [P25, P24] | user requirement for each use case |
| Q33 | D | — | research |
| Q34 | D | — | research |
| Q35 | B | — | inspect the ABC files before any ABC benchmark (first step of E1) |
| Q36 | D | — | acquisition (CAx-IF practice v4.6) |
| Q37 | D | C12 (ISO 10360-6) still missing | acquisition before the validation protocol is fixed |

| Q38 | B + P2 | new in Phase 1B (§7.1) | workflow definition; E10 |
| Q39 | P2 | new | E10 |
| Q40 | P2 | new | E8 |

Summary over Q1–Q40: R 0; B 6 (Q14, Q25 for the adapters, Q27 tolerance requirement, Q32,
Q35, Q38 workflow definition); P2 25; D 11, plus Q3, Q17 and Q25 partly deferred (some
questions fall in two categories). The prioritised Phase 2 experiments
E1–E10 are listed in [12 §8](12_benchmark_and_validation_strategy.md).

## 11. Phase 2 status (2026-12-15)

Evidence from the Phase 2 experiments ([20](20_phase2_experiments.md)); "answered" means for
the conditions tested (exact or float32 synthetic data, the stated datasets).

| Q | Phase 2 status | Evidence |
|---|---|---|
| Q1 ★ | partly answered: sharp edges yes (F1 0.996; equal to a single threshold on this catalogue); tangent edges **no** (θ/2 signature F1 0.09) | E2 |
| Q2 | answered for ABC (Onshape), SimJEB (Gmsh) and Fusion 360: vertices on the B-Rep; NX and CATIA not tested | E1 |
| Q3 | answered for SimJEB (row order, all 381 models); exporter undeformed/deformed order untestable | E1 |
| Q4 | open (kernel meshes share vertices exactly) | — |
| Q5 ★ | baseline: oracle partition 0.983, classified 0.903–0.934 on synthetic test parts; no CAD-tessellation benchmark of published methods | E3 |
| Q6 ★ | partly: tolerance acceptance with the facet-consistency rule works on large faces; narrow bands alias; G-AIC/G-MDL equal to the simplest rule on noise-free data | E3, E4 |
| Q7 | answered on exact data: a tolerance decision; no half-angle threshold needed | E4 |
| Q8 | answered on exact data: exact from 2 facets; 1 facet by the tangent-contact relation | E5 |
| Q9 | open | — |
| Q10 | answered: torus only when $s>16\tau/L^2$; faithful torus stable to $s=10^{-5}$ mm⁻¹ | E4 |
| Q12 ★ | partly: statistical acceptance beats fixed thresholds (false acceptance 0.020 vs 0.094); provisional | E6 |
| Q15 | answered for Mode 3 morphing: control-net smoothing required (weight 0.01–0.1) | E8 |
| Q17 | partly: G1 within tolerance costs about 10 % reconstruction error; exact G1 not shown | E8 |
| Q19 ★ | partly: plane–plane kinks separable from 1°; next to a tangent arc only from about 30° | E2 |
| Q20–Q22 | open (E7 not run) | — |
| Q27 ★ / Q40 | partly: in Mode 3, conversion beats free analytic refit for non-rigid fields (refit loses tangential motion); keeping analytic types needs edge re-intersection | E8 |
| Q28 | open (no Mode 1 pipeline yet) | — |
| Q29 | partly: SimJEB held-out error 0.1–0.3 % of the displacement; about 4 nodes per pole best | E8 |
| Q30 | answered: joint coupling needed (gaps 7.6e-5 mm vs 0.016 mm uncoupled) | E8 |
| Q31 | partly: registration recovers the normal, not the tangential displacement | E8 |
| Q35 | answered | E1 |
| Q38 | partly: the algorithm is direction-agnostic and round-trips within two morph errors; a naively reversed field (test data) errs 1.2–30× more in RMS; the field semantics must be supplied and recorded; no real inverse-analysis data tested | E10 |
| Q39 | answered on synthetic parts: chaining morphs accumulates error (up to 23×); morph once from the original with the accumulated field | E10 |

Questions not listed are unchanged from §10.

## 12. Phase 3 status (2026-12-15)

The Phase 3 architecture assigns every open question to a package and a phase. It closes Q21,
Q32 and Q38 by policy or by the user's decisions, and adds architectural questions A1–A12:
[../architecture/16_open_questions.md](../architecture/16_open_questions.md).
