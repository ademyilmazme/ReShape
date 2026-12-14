# 17 — Supplementary review and scientific audit (Phase 1B)

Date: 2026-12-15. Scope: review of the papers acquired after Phase 1
(`references/Papers2/`), a critical audit of the Phase 1 findings, the deformation-
preservation correction, the three reconstruction modes and hot/cold workflows, the
SimJEB and `rtree` assessments, and Phase 2 readiness. Phase 1 documents were updated in
place; this report records what changed and why.

Method. Eleven papers were reviewed in full by Sonnet subagents with the Phase 1
template plus a new section 14 (impact on Phase 1). Every page and every figure was
examined (for the thesis: the chapters relevant to ReShape; the rest scanned). Numbers
quoted below were spot-checked against the PDFs. Reviewer derivations are labelled and
were checked numerically by the reviewers. Two ReShape studies were added
([support/deformation_preservation_study.py](support/deformation_preservation_study.py),
[support/hot_to_cold_inversion_study.py](support/hot_to_cold_inversion_study.py)).

## 1. Inventory of `references/Papers2/`

| File | Identity (title, authors, year, DOI checked) | Item | Review |
|---|---|---|---|
| `4. Di Angelo & Di Stefano (2010).pdf` | C1 continuities detection in triangular meshes, CAD 42(9), 10.1016/j.cad.2010.05.005 | C1 | [P15](papers/P15_diangelo2010.md) |
| `1. Langbein et al. (2004).pdf` | Choosing consistent constraints for beautification…, CAD 36(3), 10.1016/s0010-4485(03)00108-8 (author manuscript) | C2 | [P16](papers/P16_langbein2004.md) |
| `2. Kovács et al. (2015).pdf` | Applying geometric constraints for perfecting CAD models…, Graph. Models 82, 10.1016/j.gmod.2015.06.002 | C3 | [P17](papers/P17_kovacs2015.md) |
| `7. Várady, Facello & Terék (2007).pdf` | Automatic extraction of surface structures…, CAD 39(5), 10.1016/j.cad.2007.02.011 | C4 | [P18](papers/P18_varady2007.md) |
| `8. Kós, Martin & Várady (2000).pdf` | Methods to recover constant radius rolling ball blends…, CAGD 17(2), 10.1016/s0167-8396(99)00043-6 | C5 | [P19](papers/P19_kos2000.md) |
| `3. Marshall, Lukács & Martin (2001).pdf` | Robust segmentation of primitives from range data…, IEEE TPAMI 23(3), 10.1109/34.910883 | C6 | [P20](papers/P20_marshall2001.md) |
| `5. Benkő & Várady (2004).pdf` | Segmentation methods for smooth point regions…, CAD 36(6), 10.1016/s0010-4485(03)00159-3 | C7 | [P21](papers/P21_benkovarady2004.md) |
| `9. Shen et al. (2025).pdf` | Mesh2Brep…, IEEE TVCG 31(10), 10.1109/TVCG.2025.3525844 | C8 | [P22](papers/P22_shen2025_mesh2brep.md) |
| `6. Le & Duan (2017).pdf` | A primitive-based 3D segmentation algorithm for mechanical CAD models, CAGD 52–53, 10.1016/j.cagd.2017.02.009 (accepted manuscript) | C9 | [P23](papers/P23_leduan2017.md) |
| `11. Daniel Baumgärtner (2020).pdf` | doctoral thesis, TU München, 2020 (no DOI found) | C11 | [P24](papers/P24_baumgartner2020.md) |
| `10-gaun2014.pdf` | Hot-to-cold CAD geometry transformation… B-spline morphing, ASME Turbo Expo 2014, 10.1115/gt2014-26683 | C10 | [P25](papers/P25_gaun2014.md) |

- **Newly available Critical publications:** 11 of 12 (C1–C11), all previously
  inaccessible (paywalls or blocked repositories in Phase 1).
- **Duplicates:** none. Marshall 2001 is the journal successor of P07 (Lukács 1998) and
  Benkő–Várady 2004 extends P03 (Benkő 2001); both are distinct publications.
- **Still missing:** C12 (ISO 10360-6), the Mesh2Brep supplement, the P11/P13 supplements.
- **New requests** (none Critical): Jiao & Bayyana 2008 (High, CAD-mesh C1/C2
  discontinuity detection), Mesh2Brep supplement (High), Brujic 2002 and Yi 2014 (Medium),
  Yang 2004 and the persistence papers (Low); details in
  [15 §0](15_additional_papers_required.md).
- Both paper folders are Git-ignored (`/references/`); nothing was moved or modified.

## 2. New scientific evidence

| Paper | Main evidence | Effect on ReShape |
|---|---|---|
| Di Angelo 2010 [P15] | curvature-predicted facet tilt vs observed; thresholds still mesh dependent (0.02–0.25); single thresholds fail; no tangent class, no CAD tessellations | confirms the problem, does **not** validate the tessellation-aware classifier; SmI usable as one feature |
| Langbein 2004 [P16] | greedy priority selection with a generic DOF test; no residual test; accepted 3°, imposed 11° for 10° | constraint order changed: statistical acceptance first |
| Kovács 2015 [P17] | hard tolerance gate + Benkő elimination + alignment, grid, symmetry; deviation 0.996 → 1.132 accepted without criterion | optional alignment for Design Intent; never for As-Is |
| Várady 2007 [P18] | Morse-based structure, feature skeleton, setback vertex blends; one example, no numbers | confirms topology first; blend-network vocabulary |
| Kós 2000 [P19] | maximum ball and spine estimators; curvature method poor (8.5 % mean, 41.9 % max noisy) | fillet estimator improved; 1-facet fillets need other evidence |
| Marshall 2001 [P20] | journal faithful fitting; formulas agree with the support script to $10^{-14}$; explicit axis from normals | fitting confirmed; P07 open items mostly remain |
| Benkő–Várady 2004 [P21] | direction, apex and axis filters for smooth regions; tolerances not quantified | segmentation improved |
| Mesh2Brep 2025 [P22] | VSA segmentation, 4σ outlier loop, lowest-σ type, threshold constraints, auxiliary-point vertices; inputs are reconstructed or remeshed meshes, not CAD tessellations; no code or licence stated | several additions; no replacement; Phase 1 description ("closest to ReShape's input") corrected to "closest in functionality" |
| Le & Duan 2017 [P23] | only numeric comparison with RANSAC and GlobFit (18 scan-like models, no ground-truth faces); loose tolerances | candidate generators for E3 |
| Baumgärtner 2020 [P24] | isogeometric B-Rep morphing with penalty coupling; without coupling gaps > 0.1 units and ~3° kinks, with coupling $4.6\times10^{-6}$ units, 0.011°; all faces NURBS | second Mode 3 edge variant; gap/G1 metrics required |
| Gaun 2014 [P25] | control-point least squares at fixed parameters, edges first, truncated SVD, artificial nodes, G1 repair; training residuals only; non-iterative; no analytic faces | **confirms** the Mode 3 core; key reference for Mode 3 |

## 3. Errors identified in Phase 1 and corrections

### 3.1 Deformation preservation (main correction)

**Previous conclusion** (Phase 1, 02 §9.5, 09 §6 and the Phase 1 final report): an
analytic cylinder fit "absorbs" uniform expansion; preserving a deformation of amplitude
$A_{\min}$ requires $\tau<\min_m\rho_mA_{\min}$ ("roughly $A_{\min}/2$"). The Phase 1
final report even stated that uniform expansion "disappears silently".

**Errors.**

1. *Terminology and interpretation.* A zero fit residual was read as loss. For a freely
   fitted cylinder the uniform expansion is carried exactly by the fitted radius: the
   residual is zero because the deformation is represented, not because it vanished.
2. *Unsatisfiable rule.* $\min_m\rho_m$ over modes that include rigid motion or uniform
   expansion ($\rho_m=0$) gives $\tau<0$. The "roughly $A_{\min}/2$" value was taken from
   bending only and had no stated justification.
3. *Wrong framing.* The rule tied the tolerance to mode-dependent residual fractions
   ("detection of deformation") instead of bounding the deformation that is lost.
4. *Missing cases.* Constrained fits, tangential displacement, rigid motion, axial
   elongation, local and combined modes were not analysed.

**Correction** ([02 §9.5](02_mathematical_foundations.md),
[support/deformation_preservation_report.md](support/deformation_preservation_report.md)).
Five quantities are kept apart: physical deformation relative to the nominal geometry
(normal and tangential parts), fit residual, reconstruction error relative to the deformed
geometry, represented deformation, lost deformation $\ell=u_n-d$. To first order,
$\max\lvert\ell\rvert\le\max e$ for every mode. Results for a cylinder ($A$ = 0.1 mm):

| Mode | free fit $P$ | radius fixed at nominal | all parameters nominal |
|---|---|---|---|
| rigid translation / rotation | 1 | 1 | 0 |
| translation along the axis | tangential only, invisible | — | — |
| uniform expansion | 1 | 0 | 0 |
| axial elongation (Poisson) | 1 (radius); elongation only at end faces | 0 | 0 |
| ovalisation | 0 | 0 | 0 |
| parabolic bending | 0.344 | 0.344 | 0 |
| local bump (5 mm) | 0.113 | 0.072 | 0 |
| combined | 0.822 (max lost deformation 0.057 mm = max reconstruction error) | 0.502 | 0 |

**New rule (As-Is).** Accept an analytic face only if its *free* fit reproduces the
deformed geometry within $\tau_{\text{rec}}$ and no parameter is tied to a nominal value.
$\tau_{\text{rec}}$ is a use-case requirement ($\le\eta A_{\min}$ if the smallest deformation
and its relative accuracy are given), above the noise floor; ReShape does not invent it.
Residual fractions explain which modes force a freeform face; they do not set the
tolerance. Updated in 02, 04, 05, 06, 09, 10, 11, 12, 14.

### 3.2 Other corrections

| Phase 1 statement | Correction | Where |
|---|---|---|
| "No paper reports edge gaps or G1 angles quantitatively" | Baumgärtner reports both, with and without coupling [P24] | 09 §3.2 |
| S3 "edges first" attributed to Gaun without reading it | confirmed (Gaun Eqs. 26–38); edge handling reopened as a benchmark question (sequential vs joint penalty) | 09 §10.1, 10 §12 |
| Mesh2Brep is "the closest published system to ReShape's input" | closest in functionality; its inputs are reconstructed or remeshed meshes | 15 |
| Fillet radius "poorly conditioned when one or two facets wide" | precise statement: exact for exact data when interior vertices exist; an $n$-facet fillet has $n-1$ interior vertices; accuracy limited by the fitted primaries [P19] | 08, 10 |
| Kovács 2015, Langbein 2004, Di Angelo 2010 described from metadata | replaced by reviewed content | 03, 05, 08, 10 |
| Design Intent / As-Is called "modes" | now "intents"; "mode" means Modes 1–3 | 00, 09, 11 |
| Type preference order unspecified | fixed by parameter count (plane, sphere, cylinder, cone, torus), provisional | 04 §7.1 |

### 3.3 Claims checked and confirmed

- Faithful-fit formulas: independent journal version agrees with the support script
  [P20]. The Pratt-boundedness derivation (P07 R2) stands; the journal repeats the
  original claim without new argument.
- Tangent edges must not come from surface–surface intersection: confirmed by four
  independent sources [P16, P18, P21, P22].
- Single dihedral thresholds fail across meshes: confirmed [P15, P18].
- GlobFit-type regularisation can increase the fitting error: confirmed [P23].

### 3.4 Premature or provisional selections (now labelled)

The edge classifier, the segmentation pipeline, model selection for imperfect data, the
constraint acceptance test, the Mode 3 edge treatment and the Mode 2 method rest on
reasoning and component evidence, not on a benchmark. They are labelled "still
provisional" or "requires benchmark verification" in [10 §12](10_algorithm_comparison.md).

### 3.5 Errors found in the papers (recorded in the reviews)

Mesh2Brep Eq. 1 lacks the plane offset and Eqs. 3/5 use a signed distance; its Eq. 6
fillet radius is exact only for one convention of α [P22]. Gaun's "FLT_EPSILON about
$10^{-8}$" matches neither float32 nor double, and its errors are training residuals only
[P25]. Langbein's Table 2 prints parallelism as $\mathbf d_1^{\mathsf T}\mathbf d_2=0$ [P16].
Marshall's axis method has a spurious second root [P20].

## 4. Changed algorithm recommendations

Full matrix: [10 §12](10_algorithm_comparison.md). Summary:

| Stage | Previous | Updated | Class |
|---|---|---|---|
| edge classification | tessellation-aware classifier | unchanged; Di Angelo's SmI and merit function as candidate features; Jiao & Bayyana requested | still provisional; E2 |
| segmentation | partition + fit-while-grow + refine + merge | + Benkő–Várady smooth-region filters; optional σ-loop with σ floor; candidate generators from Le & Duan | improved; E3 |
| model selection | simplest type within tolerance; G-MDL/G-AIC | fixed type order; lowest-σ selection rejected | confirmed / provisional |
| analytic fitting | faithful + ODF | + axis-from-normals initialiser, sphere Jacobian | confirmed |
| constraints | greedy + DOF + Benkő; statistical test | statistical test first, DOF as consistency filter; extended catalogue | improved; E6 |
| fillets | spine or maximum ball | per-vertex maximum ball with fitted primaries + spread indicator; Mesh2Brep Eq. 6 cross-check | improved; E5 |
| B-Rep | topology first | + auxiliary-point vertices, blend-network vocabulary | confirmed, improved |
| Mode 3 | refit at fixed parameters, edges first | + Gaun's robustness measures; two edge variants to compare; analytic faces by free refit | confirmed core; E8 |
| As-Is rule | $\tau<\rho_mA_{\min}$ | $e_{\max}\le\tau_{\text{rec}}$ with a free fit | replaced |
| hot-to-cold | — | field semantics recorded; naive reversal flagged | new; E10 |

## 5. Modes, deformed geometry and hot/cold workflows

**Three modes** ([11 §0](11_proposed_reconstruction_methodology.md)): Mode 1 Mesh
Reconstruction (STL → B-Rep and features where feasible; Phase 1 nominal pipeline and S1),
Mode 2 Reference-Assisted Reconstruction (original CAD + deformed STL; S2), Mode 3 CAD
Morphing (original CAD + FE nodes and displacements; S3; key reference Gaun 2014). All
three share the geometry kernel, the fitting infrastructure (the fixed-parameter
control-point solve serves Mode 3 morphing and Mode 2 refinement), tolerance management and
the validation framework.

**Updated deformation-preservation methodology.**

1. Mode 3: associate nodes with faces; analytic faces refitted freely and kept within
   $\tau_{\text{rec}}$; other faces morphed by control-point least squares at fixed
   parameters with Gaun's robustness measures; edges sequential (Gaun) or joint penalty
   (Baumgärtner), to be decided by E8; report held-out errors, lost deformation, gaps,
   normal-angle jumps.
2. Mode 2: registration (rigid, then non-rigid), then the Mode 3 solve on the registered
   field and a refit against the STL; provisional.
3. Mode 1 As-Is: standard pipeline with the corrected acceptance rule; no constraint
   snapping.
4. Design Intent on deformed input: idealise deliberately and report the removed
   deviation per face, which equals the lost deformation.

**Hot-to-cold vs inverse analysis** ([11 §0.2](11_proposed_reconstruction_methodology.md),
[09 §10.6](09_deformed_geometry_reconstruction.md)). Cold-to-hot is geometric. Hot-to-cold
is an inverse thermo-mechanical problem: the field depends on the unknown cold geometry.
Mode 3 is correct for hot-to-cold only with a converged inverse field from the CAE side
(Gaun's case). Naive reversal of a field computed on the hot shape errs at second order: in
closed-form idealisations 4.2×10⁻³ mm (thermal), 1.1×10⁻² mm (rotating ring), 3.1×10⁻² mm
(both) at 300 mm, and 0.03–0.76 mm for 1–5° untwist at 100 mm
([support/hot_to_cold_inversion_report.md](support/hot_to_cold_inversion_report.md)). ReShape
records the field semantics, flags naive reversal, and can act as the geometry update in an
external CAE loop; it does not replace re-analysis.

## 6. Remaining uncertainties and Phase 2 readiness

- **No open question is fully resolved by the literature.** Partly answered: Q5, Q7, Q8,
  Q20, Q26, Q29, Q30, Q32; the new sources only bear on Q1, Q6, Q10, Q12, Q13, Q15, Q17,
  Q19, Q27 ([14 §10](14_open_research_questions.md)).
- **Must be resolved before implementation (6):** Q14 (rederive flagged formulas), Q25
  (before the CAD adapters), Q27/Q32 (accuracy requirement $\tau_{\text{rec}}$ per use case,
  from the user), Q35 (inspect ABC files), Q38 (field semantics of the user's workflows).
- **Phase 2 benchmarks (25 questions)** and the minimum experimental programme E1–E10
  ([12 §8](12_benchmark_and_validation_strategy.md)), in priority order: E1 data audit; E2
  edge classification; E3 segmentation and recognition; E8 deformed geometry per mode;
  E10 hot/cold; E5 fillets; E6 constraints; E4 fitting near degeneracy; E7 B-Rep assembly;
  E9 proximity backend.
- **Deferred (11).**
- **Readiness.** Phase 2 can start: data for every mode are local (§7), the synthetic
  generator is specified (12 §2.1), and every provisional selection has an assigned
  experiment. Two user inputs are needed first: the accuracy requirements per use case
  (Q32) and the hot-to-cold workflow semantics (Q38).

## 7. Datasets and SimJEB

SimJEB assessment: [12 §2.2](12_benchmark_and_validation_strategy.md). Verified on the
downloaded sample: surface node order of the OBJ equals the CSV node order; loads are in
the FEM deck (vertical, horizontal, diagonal forces and a torsional moment); stress values
are in N/mm² despite the README's "GPa"; displacements are linear and small (≤ 2.5 mm on a
~180 mm part). SimJEB suffices for deformation-preservation benchmarks in all three modes,
with the limits listed there. Local inventory and checksums: [12 §2.3](12_benchmark_and_validation_strategy.md).

Downloads in Phase 1B (official sources, resumable, verified): SimJEB 7.81 GB (ten files,
all MD5-matched; the proprietary `.h3d` results and raw CAD were not needed), Thingi10K
9.6 GB (SHA-256 matched), Fit4CAD dataset folder 226 MB (git object hashes). The existing
ABC chunk 0000 archives match their published MD5s and the Fusion 360 archives their
official sizes. SHREC 2022 was removed at the user's request after its dataset checkout
exceeded 50 GB; comparisons with it use published numbers. CC3D needs a signed licence
agreement and was not requested.

## 8. `rtree`

Assessment: [13 §6.3](13_technology_compatibility.md). MIT; conda-forge dry run adds only
`rtree` 1.4.1 and `libspatialindex` 2.1.0 (348 KB) and changes nothing else; enables
trimesh proximity, ray, `contains`, ICP and mean-curvature functions. Not needed for the
reconstruction core; needed for validation metrics and Mode 2 registration.
Recommendation: add at the start of Phase 2. Not installed.

## 9. Documentation changes

New: 17 (this report); reviews P15–P25; studies `deformation_preservation_study.py`
(replaces `deformation_absorption_study.py`) and `hot_to_cold_inversion_study.py` with
reports. Updated: 00 (index, modes, coverage), 01 (coverage matrix 2.1b), 02 §9.5
(rewritten), 03 §§7.1, 10.3, 04 §7.1, 05 §§5, 7.1, 06 §10, 07 §7.1, 08 §§3–4, 09 (modes, §6, §3.2,
§10.1, §10.6), 10 (§12 and stage rows), 11 (§0 modes, shared infrastructure, hot/cold),
12 (§2.2 SimJEB, §2.3 inventory, §8 experiments and per-mode benchmarks), 13 (§6.3
`rtree`), 14 (§7.1 Q38–Q40, §10 readiness), 15 (§0 status, new requests), 16 (new local
records).
