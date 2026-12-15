# 20 — Phase 2 experiments (E1–E10)

Results of the Phase 2 experiments planned in [12 §8](12_benchmark_and_validation_strategy.md).
All are isolated research prototypes (`research/prototypes/`) built on the benchmark
framework (`benchmarks/rsbench/`, [19](19_benchmark_specification.md)); none is production
code. Ground truth comes from exact constructions or exact analytic evaluation; tuning used
dev/val parts only; numbers are reported on the test split unless stated. Each experiment's
README holds the full tables; the committed JSON manifests in `benchmarks/manifests/` hold the
per-case results.

**Validated** below means: exact ground truth, held-out test split, reproducible script.
**Provisional** means: limited coverage, a modelling assumption, or a small test split.

## Summary

| # | Topic | Questions | Status | Headline |
|---|---|---|---|---|
| E1 | data audit | Q2, Q3, Q35 | done | vertices lie on the B-Rep in ABC, SimJEB, Fusion 360; SimJEB node order verified for all 381 models; ABC `stl2` has no triangle labels |
| E2 | edge classification | Q1, Q19 | done | single threshold = tessellation-aware classifier on sharp edges (F1 0.997 / 0.996); tangent signature **not validated** (F1 0.09) |
| E3 | segmentation baseline | Q5, Q6 | done (baseline) | oracle partition 0.983 accuracy, classified 0.90–0.93; type accuracy 0.73; facet check essential |
| E4 | fitting near degeneracy | Q7, Q10 | done | 1e-14 mm on exact vertices after centring and scaling; cylinder vertices alias to a sphere; torus only if $s>16\tau/L^2$ |
| E5 | fillet radius | Q8 | done | exact from 2 facets; 1-facet fillets only via the tangent-contact relation |
| E6 | constraint acceptance | Q12 | done (provisional) | statistical test: false acceptance 0.020 vs 0.094 for fixed thresholds |
| E7 | B-Rep assembly | Q19–Q22 | **not done as planned**; partial evidence from E8 | needs a reconstruction pipeline (Phase 3); E8 morph assembly valid in 8 of 24 cases |
| E8 | Mode 3 (and Mode 2) | Q15, Q17, Q27, Q29–Q31, Q40 | done | joint edge coupling + smoothing: Hausdorff median 5.1e-3 mm; SimJEB held-out error 0.1–0.3 % of displacement; Mode 2 loses tangential motion |
| E9 | proximity backend | — | done | rtree and cKDTree both exact; kd-tree faster on regular, slower on needle meshes |
| E10 | hot/cold round trips | Q38, Q39 | done | same algorithm both directions; round trip within two morph errors; naive reversal (test data) 1.2–30× worse in RMS; chaining morphs accumulates error (up to 23×) |

## 1. E1 — data audit ([18](18_dataset_audit.md))

- **Q2 (validated on samples):** mesh vertices lie on the exact B-Rep in all three CAD-derived
  sources tested; per-model maxima of sampled vertex-to-B-Rep distances have medians of
  2.0e-6 mm (ABC, 60 models), 1.4e-3 mm (SimJEB, 40), 3.9e-7 mm (Fusion 360, 150); worst cases
  0.045, 0.079 and 0.52 mm. Triangle centroids deviate up to 1 mm (chord error). NX and CATIA
  exports were not tested.
- **Q3:** SimJEB OBJ vertex *i* = CSV row *i* in all 381 models (max difference 5.07e-4 mm, the
  CSV rounding); the CSV `id` column is not a valid index in two models; one empty FEM deck.
  Undeformed-versus-deformed exporter order (the original Q3) is not testable with SimJEB.
- **Q35:** ABC `stl2` = binary STL in metres, 79 % watertight; the `feat` labels index a different
  mesh that was not downloaded, so `stl2` has no triangle labels; `feat` surfaces match the STEP
  faces by count in 299 of 300 models. Fusion 360 JSON/OBJ are in centimetres. 6 of 40 SimJEB
  STEP files are invalid for OpenCascade.
- Subsets: 7.57 GB extracted; manifests with SHA-256 per file.

## 2. E2 — edge classification

Data: 96 synthetic parts × 14 tessellation settings, plus 60 dedicated shallow-angle parts.

| Classifier (tuned on dev/val) | sharp P / R / F1 | tangent F1 |
|---|---|---|
| dihedral threshold 25° | 0.995 / 1.000 / 0.997 | — |
| tessellation-aware (03 §7) | 0.992 / 1.000 / 0.996 | 0.090 |
| Di Angelo SmI, h = 1 / 2 / 3 | F1 0.81 / 0.70 / 0.66 | — |

- **Validated:** on OpenCascade tessellations of this catalogue a single threshold equals the
  tessellation-aware classifier for sharp edges, because every sharp edge has a dihedral of at
  least 15° and smooth facet angles stay below 13.8°. The Phase 1 claim that a single threshold
  fails needs sharp angles below the facet angle; it was reproduced only on the dedicated
  shallow parts.
- **Validated:** the tessellation-aware rules detect plane–plane kinks down to 1° at every
  setting; next to a tangent arc only from about 30°.
- **Validated (negative):** the θ/2 tangent signature does not identify tangent edges (recall
  0.078, precision 0.105): at fine settings θ/2 falls below the flat limit, and tangent edges
  between two curved faces lie inside a run. Tangent boundaries must be found by fitting.
- Di Angelo's SmI is not usable as an edge classifier here (precision 0.50–0.68; false alarms
  grow with triangle aspect).
- Not covered: fillets with 1–3 facets (the kernel gave at least 4), welding (Q4).

## 3. E3 — segmentation baseline (no B-Rep)

Partition, then per-region simplest-type fitting within the engineering tolerance with the
facet-consistency rule of 02 §9.3, then region growing for unfitted groups.

| Partition (test, 42 meshes) | accuracy | boundary P / R | type accuracy |
|---|---|---|---|
| oracle (true sharp + tangent edges) | 0.983 | 0.921 / 1.000 | 0.725 |
| dihedral threshold | 0.903 | 0.897 / 0.919 | 0.654 |
| tessellation-aware, sharp + tangent cuts | 0.934 | 0.826 / 0.962 | 0.654 |

- Edge classification costs about 8 accuracy points (merged faces across missed tangent and
  shallow edges).
- Type errors dominate even with the oracle partition: free-form faces fragment into small
  analytic patches, and two-row bands of cones and cylinders fit a sphere exactly.
- Disabling the facet-consistency check drops oracle type accuracy from 0.70 to 0.46: the check
  is essential. The order plane < cylinder < cone < sphere < torus scored higher (0.749) than the
  parameter-count order (0.704) adopted provisionally in 04 §7.1.
- Provisional: 2 tessellation settings, 21 test parts, a 30 s growth limit. ABC skipped (no
  triangle labels).

## 4. E4 — analytic fitting near degeneracy

- **Validated:** faithful Levenberg–Marquardt and orthogonal-distance fitting both reach
  1e-14 mm on exact vertices (float32: 5.7e-7 mm near the origin, 1.1e-4 mm 4 m away) — but only
  after centring and scaling; without it, convergence falls to 0–58 % and errors reach mm.
- **Validated:** the faithful form needs 30–100× fewer evaluations for cones and tori and is far
  better conditioned (condition number 1e1.6–1e2.9 against up to 1e6.9).
- **Validated (new):** kernel tessellations place cylinder vertices only on the two boundary
  circles; such points lie exactly on a sphere (reproduced independently at three
  deflections, residual 0). Vertex-only type selection calls every cylinder patch a sphere;
  facet normals or interior evidence are required.
- **Q7:** cone versus cylinder is a tolerance decision; cones of 0.5–10° were all identified on
  exact data, and the best-fit cylinder is within 0.01 mm for half-angles up to about 2° on a
  20 mm, 30° patch.
- **Q10:** best-fit cylinder deviation from a torus ≈ $L^2 s/16$; a torus is justified only
  when $s>16\tau/L^2$; the faithful torus is accurate down to $s=10^{-5}$ mm⁻¹ and diverges at
  $10^{-6}$, where the cylinder is correct anyway.
- Provisional: no noise beyond float32 rounding; one patch length.

## 5. E5 — fillet radius from 1–4 facets

- **Validated (exact vertices):** from two facets across, the maximum-ball, circle and free
  cylinder fits are exact; Mesh2Brep Eq. 6 is exact only at even facet counts (+8.2 % at 3).
- **1-facet fillets:** only the tangent-contact relation $R=d/(1-\cos t)$ recovers the radius
  (exact on exact data, noise sensitivity $\sigma/(1-\cos t)$); maximum ball has no vertex,
  circle fits are undetermined, Eq. 6 is biased by $1+\cos(t/2)$.
- Under vertex noise the tangent-contact estimator is 2–7× more accurate than the others.
- The kernel tessellator never produced fewer than 3 facets across a fillet; 1–2 facet cases
  were sampled from the exact surface. Provisional: Gaussian noise, plane–plane and one
  boss geometry; the fillet segment must still be found by the pipeline.

## 6. E6 — constraint acceptance

- A residual-based acceptance test (constraint accepted if the residual increase is
  insignificant against the noise model plus a tolerance term, and no vertex moves more than
  the tolerance) gives false acceptance 0.020 against 0.094 for the best fixed threshold at
  equal true acceptance, and is independent of face size; the largest erased real difference
  falls from 0.021 to 0.010 mm.
- Provisional: Gaussian noise only; small test split (2 noise-free and 36 noisy true
  regularities); priority/DOF selection (Langbein) not implemented.

## 7. E7 — B-Rep assembly

Not run as planned: it needs the Mode 1 reconstruction pipeline (fitting, topology, edge
construction), which is Phase 3 work. Partial evidence comes from E8: rebuilding morphed faces
from their pcurves and sewing at 0.01 mm gave valid solids in only 8 of 24 cases (failures on
periodic/seam faces and where analytic faces no longer meet their neighbours).

## 8. E8 — Mode 3 morphing (and a Mode 2 baseline)

Prototype after Gaun 2014 [P25]: nodes associated with faces by exact projection, fixed
$(u,v)$, linear least squares for control-point displacements; edge variants **S**
(sequential, Gaun) and **J** (joint penalty coupling, Baumgärtner [P24]); analytic faces either
**converted** to B-splines or **refitted** freely.

| Finding | Evidence | Status |
|---|---|---|
| truncated SVD alone diverges when poles outnumber well-spread data (median Hausdorff 515 mm); control-net smoothing (weight 0.1) is needed | dev tuning | validated on synthetic dev/test |
| tuned configuration (smoothing 0.1, refinement to ~4 nodes per pole, variant J, conversion): Hausdorff median 5.1e-3 mm, p90 2.5e-2, max 0.10 over 128 test runs; evaluation floor 3.5e-3 mm | synthetic test parts | validated |
| edge gaps: independent faces 0.016 mm (max 0.23), S 0.011, J 7.6e-5 mm; G1 angle J 0.05° | test, 10 cases per cell | validated |
| variant S underperforms (only iso-boundary edges; G1 repair can raise angles on real data) | synthetic + SimJEB | provisional (implementation-limited) |
| free analytic refit preserves the normal deformation but loses tangential motion and boundary positions: gaps 0.25 mm median, Hausdorff 10–40× worse than conversion for bending, torsion and combined fields | test | validated on these fields |
| SimJEB (models 329, 552; four load cases): held-out position error 0.1–0.3 % of the displacement; J gap ≤ 2.4e-3 mm; validator passes | real FE fields | validated on two models |
| B-Rep assembly after morphing valid in 8 of 24 cases | sewing of rebuilt faces | validated (negative) |
| Mode 2 (rigid ICP + non-rigid registration, then the same morph): recovers the normal part of the displacement, not the tangential part (14 % of the amplitude for a rigid slide along a cylinder; bending 7× worse than with nodal data) | 24 runs, 3 parts, untuned | provisional |

Answers (provisional unless stated): **Q15** smoothing is necessary on noise-free data (flat
optimum 0.01–0.1); **Q17** stronger coupling lowered gaps 25× at about +10 % reconstruction
error, exact G1 not demonstrated; **Q27/Q40** in Mode 3, convert analytic faces by default;
keeping them analytic needs edge re-intersection, not built; **Q29** held-out error grows about
linearly with amplitude; about 4 nodes per pole was best; **Q30** joint coupling is needed;
**Q31** registration cannot recover tangential motion.

Limit: the 3.5e-3 mm evaluation floor (0.02 mm evaluation tessellation) makes the Ultra and High
Precision tiers "not resolvable" in E8; Phase 3 needs exact surface-to-surface evaluation.

## 9. E9 — proximity backend

trimesh + rtree and a SciPy cKDTree candidate search agree with brute force to ≤ 1.3e-9 mm on
16 cases. The kd-tree is 4–8× faster on regular meshes and 1.2–2× slower on needle-heavy CAD
tessellations (aspect up to 2e4), with lower Python memory throughout (single run on a loaded
machine; ratios only). The circumradius is not a valid candidate bound; the largest
centroid-to-vertex distance is.

## 10. E10 — hot/cold round trips

The same Mode 3 algorithm (variant J, conversion) was run in both directions on three test
parts (bracket, shaft, disk); the direction is a label only. Inverse fields were supplied as
external test data (`rsbench.deform.make_inverse`; exact for affine fields, fixed-point inversion of
the analytic field otherwise, residual ≤ 2e-14 mm). Errors against the original CAD:

| Experiment | Result |
|---|---|
| (a) forward field, then the supplied inverse field | back to the original within about the sum of two morph errors: Hausdorff 0.011–0.033 mm, RMS about 1e-3 mm for 1 mm expansion and 1° torsion; 0.013–0.24 mm for 5° torsion |
| (c) naive reversal $v(Y)=-u(Y)$ (generated test data only) | RMS error 1.2–30× that of the exact inverse (median 3.9×), growing with amplitude (shaft, 5° torsion: Hausdorff 0.11 vs 0.013 mm); close to the morph error only at 1° |
| (b) four chained morphs vs one morph from the original with the accumulated field (2 mm total) | chaining accumulates error: bracket bending 1.0 mm vs 0.043 mm (23×); shaft bending 0.043 vs 0.015 mm; disk unchanged; a single morph grows linearly with the total amplitude |

**Q38 (provisional):** the geometric algorithm is direction-agnostic; correctness depends on the
semantics of the supplied field, which must be recorded and validated, not inferred. **Q39:**
morph once from the original CAD with the accumulated field; do not chain morphs. No code path
negates or reverses displacement vectors. Limits: 3 parts, two field kinds per experiment, the
3.5e-3 mm evaluation floor; chained morphs reuse deformed patches without rebuilding a B-Rep.

## 11. Consequences for the methodology

| Topic | Phase 1/1B position | Phase 2 evidence | Change |
|---|---|---|---|
| sharp edges | tessellation-aware classifier | equal to a threshold on sharp edges; better on shallow plane–plane kinks | keep a dihedral threshold derived from the tessellation's angular resolution, plus the run rules for shallow kinks; shallow kinks next to curved faces resolved by fitting |
| tangent edges | θ/2 signature | not validated | find tangent boundaries by fitting (region splitting, Benkő–Várady filters), not by a local edge rule |
| type selection | simplest type within vertex tolerance | vertex-only evidence aliases cylinder/cone bands to spheres | facet-consistency or normal evidence mandatory; revisit the type order |
| fitting | faithful + ODF | confirmed; centring and scaling mandatory | add normalisation as a hard rule |
| torus acceptance | open (Q10) | $s>16\tau/L^2$ | adopt as the criterion (provisional on noise) |
| fillets | maximum ball | exact from 2 facets; tangent-contact for 1 facet | add the tangent-contact estimator |
| constraints | statistical acceptance proposed | better than fixed thresholds | keep (provisional) |
| Mode 3 | Gaun refit; edge variant open; analytic refit within $\tau_{\text{rec}}$ | J + smoothing best; refit loses tangential motion | J coupling with control-net smoothing; convert analytic faces by default |
| B-Rep after morph | assumed solvable | 8 of 24 valid | Phase 3 risk: edge/trim rebuild needed |
| Mode 2 | registration then morph | tangential motion lost | prefer Mode 3 when nodal data exist; Mode 2 results must report the unobservable tangential component |
| evaluation | sampled distances | floor 3.5e-3 mm limits tier judgement | exact projection-based evaluation for precision tiers |

Phase 3 note: the Mode 3 recommendation "convert analytic faces by default" was replaced by
analytic preservation (ADR-008). The B-Rep-after-morph risk was addressed by the
topology-preserving update: 24/24 valid closed solids on the same test cases, 15/24 strict
([../architecture/06_brep_reconstruction_strategy.md](../architecture/06_brep_reconstruction_strategy.md)).
