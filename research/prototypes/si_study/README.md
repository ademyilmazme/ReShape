# S4 study: deciding self-interference of morphed solids (Phase 4)

Question: the kernel self-interference check (`BOPAlgo_ArgumentAnalyzer`, self-interference mode, the
test of `BRepAlgoAPI_Check`) flags 14/42 dev, 9/21 val and 8/24 test updates of the Phase 3 probe, on
closed spline faces. How should ReShape decide S4? No OCC tolerance is raised anywhere in this study.
Everything is **provisional** (synthetic parts, one morph configuration, constructed defects).

Aggregates: `benchmarks/manifests/p4_si_study_results.json`. Raw rows (Git-ignored):
`data/benchmarks/experiments/si_study/results/*.jsonl`. Tests: `tests/benchmarks/test_si_study.py`.

## Method

* `kernel.py`: the three kernel checkers as they are (`SetSelfInterMode(True)` through setters,
  all other analyzer modes off; `BRepAlgoAPI_Check(shape, False, True)`;
  `BOPAlgo_CheckerSI.HasErrors()`).
* `remedies.py`: (1) `periodize`: in-place `SetUPeriodic`/`SetVPeriodic` on closed B-spline faces whose
  seam poles coincide (gap 0 in every case; geometry change measured: 0.0 mm; TShapes, pcurves,
  tolerances untouched); (3) `split_closed`: `ShapeUpgrade_ShapeDivideClosed` (1 split point), reported
  as topology change with provenance `split of ref:Fn`. Remedy 2 is the independent check. Morphing in
  a periodic basis was **not** built: the re-imposed periodic form is geometrically identical
  (deviation 0.0), so it can only differ by seam continuity, which the checker does not use.
* `sicheck.py`: the independent check, three-valued with measured margins (see "Rule").
* `corpus.py`, `oracle.py`, `realcases.py`: labelled corpus. Constructed shapes are labelled by
  construction with a numeric label evidence (sampled heights/radii, curve crossings) and verified by a
  triangle-triangle oracle that uses no OCC distance or interference code (valid: <= 4 crossing
  triangle pairs, intersecting: >= 10; cases that disagree are `excluded`: 3 in corpus A).
* `run_study.py`: persistent child workers, hard 300 s per case (no case timed out), incremental
  JSONL. `summarize.py` builds the tables.

## Corpus

| part | cases | label |
|---|---|---|
| A: analytic primitives (box, cylinder, sphere, cone, truncated cone, torus, two revolved profiles) as exact, `NurbsConvert`, NurbsConvert with 24 extra knots, rigidly moved, scaled (0.37-0.77), NurbsConvert moved | 48 | valid |
| A: reference parts of the synthetic families (dev/val only, exact and NurbsConvert) | 34 | valid |
| A: constructed, seeds 0-1: plate with bump (depth 0.1-3 t), tube with bulge (0.2-3 wall), top face pushed through side face near the shared edge, T-profile revolved 150/270/300 deg and plain revolves, bent tube (Rp/r_o 0.45-4), looped/folded B-spline faces | 51 (28 valid, 23 intersecting) + 3 excluded | by construction + oracle |
| real: dev/val rows of the probe (all 37 kernel-flagged valid ones, 26 others), regenerated with `prepare` + `update_topology`, no face-tolerance step | 63 (58 labelled valid, 5 unlabelled) | valid if the exact field has sampled Lipschitz constant < 0.25 and 4 x Hausdorff error < smallest non-adjacent separation |
| B (seeds 100-101, generated after freezing, run once with the frozen rule) | 97 (74 valid, 23 intersecting) | as A |

A revolved profile crossing the axis is refused by `MakeRevol`; the T profile (vertices on the axis,
left arm sweeping the opposite half-planes) is the constructible equivalent and overlaps for angles > 180.
Large-amplitude morph fields were not run (no time); the plate/tube/edge cases stand in for them.

## Rates (A + real, frozen rule v3; positive = "reports a self-intersection")

FP = valid reported; FN = intersecting not reported. For the independent check FP counts `intersecting`
on valid shapes; FN counts anything but `intersecting` on intersecting shapes, split below.

| variant | valid n | FP | FP rate | intersecting n | FN | FN rate | mean s |
|---|---|---|---|---|---|---|---|
| ArgumentAnalyzer (SI mode) | 168 | 41 | 0.24 | 23 | 0 | 0.00 | 1.0 |
| BRepAlgoAPI_Check | 168 | 41 | 0.24 | 23 | 0 | 0.00 | 1.0 |
| BOPAlgo_CheckerSI.HasErrors | 168 | 0 | 0.00 | 23 | **23** | **1.00** | 1.0 |
| remedy 1 periodic + Analyzer | 168 | 30 | 0.18 | 23 | 0 | 0.00 | 0.9 |
| remedy 3 seam split + Analyzer | 168 | 14 | 0.08 | 23 | 0 | 0.00 | 0.8 |
| remedy 3 seam split + CheckerSI | 168 | 9 | 0.05 | 23 | 23 | 1.00 | 0.8 |
| independent check | 168 | **0** | 0.00 | 23 | 2 (both inconclusive, **0 clear**) | 0.00 clear | 4.3 |

Independent check on valid: 162 clear, 6 inconclusive (sphere/aerofoil creases, mesh failure).
Corpus B (fresh seeds, frozen rule): Analyzer 1/74 FP, 0/23 FN; periodic 1/74; split 0/74; CheckerSI
0/74 FP, 23/23 FN; independent 0 FP, 0 clear-on-intersecting, 3 valid and 2 intersecting inconclusive.
Per group (families, analytic, real, constructed) see the manifest. Runtime per case is the mean over the
corpus; real cases 6 s (check) and 1.6 s (kernel), max about 70 s.

The kernel false positives are concentrated where the morph produces them: **real flagged valid cases:
37**. Of these, periodic representation still leaves 26 flagged (11 cleared), the seam split leaves 9
flagged and newly flags 3 previously clean cases (median +9 faces), the independent check says
`clear` for all 37 (margins 0.04-0.5 mm). In the exact analytic set the Analyzer flags 3 of 48 (NurbsConvert
of a sphere), unchanged by periodicity; the seam split clears them.

## Rule (frozen before corpus B and the test run; `Params` defaults, sha256 in the manifest)

Three-valued, never `clear` without a stated margin; `intersecting` only with a verified witness.

* sampling: per face a triangulation refined until edges <= h and centroid sagitta <= 0.15 h
  (h = 0.02 x bbox diagonal, halved up to twice); cover radius = largest circumradius + 2 x measured sagitta.
* non-adjacent faces: cloud lower bound, else exact `BRepExtrema_DistShapeShape`; witness if d <= 1e-5 mm;
  clear if d >= 1e-3 mm (margin = d).
* adjacent faces (shared edge or vertex): samples at distance >= 3 cover radii from the shared edge; exact
  feet on the other face; witness if a foot distance <= 1e-5 mm or neighbouring samples lie on opposite sides
  of the other face; clear if all feet >= 1e-3 mm and >= 0.25 sin(wedge) x edge distance, and the opening
  angle from the outward normals is >= 0.5 deg. A pair entirely inside the near-edge band is inconclusive.
* each non-analytic face: neighbouring normals within 50 deg (sphere poles / apexes excluded), far-in-
  parameter pairs (uv path > 2 x chord + 2 cover radii, periodic wrap) separated by more than twice the cover
  radius with margin >= 1e-3; a far pair coinciding within 1e-5 mm after Newton refinement is a witness.
  Analytic plane/cylinder/cone/sphere/torus are embedded by type.
* optional reference: signed normal deviation against the reference at the same (u, v) is reported
  (`ref_normal_dev_deg`, 2.2 deg on the test cases); it is not part of the verdict.

Iteration history (honest): v1 gave hop-based far pairs (too slow, inconclusive on plates); v2 added pole
handling and the ratio rule for adjacent pairs and showed 19 false `intersecting` on refit cylinders
(seam pcurves slanted, uv bounds exceed one period by 3e-5 rad); v3 uses the surface period and a 0.5 %
period tolerance. v3 was frozen on dev/val + corpus A before B and test.

## Test cases (run once, 8 self-interference failures of the 9)

The ninth failure is an edge tolerance (no SI report). All 8 rows (shafts, disks): kernel Analyzer and API
flag, CheckerSI does not; periodic clears 1/8, seam split clears 8/8 (adding faces); independent check:
`clear` 8/8, margins 0.048-0.49 mm, `ref_normal_dev_deg` <= 2.3 deg, 1-16 s each. Details in the manifest.

## Recommendation

1. S4 = independent check verdict, with the kernel result reported next to it. `clear` (positive stated margin)
   passes S4; `intersecting` fails S4 with the witness; `inconclusive` fails S4 as `UNRESOLVED` and is never
   upgraded (3.5 % of valid cases here: creases inside one face, mesh failure, dense edge bands).
2. A kernel flag with independent `clear` is reported as a kernel false positive, not as an error.
   A kernel flag with independent `intersecting` or `inconclusive` fails. Never use `CheckerSI.HasErrors`
   alone (it missed 23/23 constructed defects).
3. Do not make periodicity or seam splitting a required step: periodic fixes 11/37, the split 28/37 and
   adds faces/edges/vertices and sometimes new flags. Re-imposing periodicity is harmless and cheap
   (geometry identical), keep it as an optional normalisation; splitting changes topology (S5) and should
   not be used to pass S4.
4. Cost: about 4 s median per case in Python (6 s real cases, up to 70 s); the kernel check costs the same.

## Limitations

Labels for real cases rest on a Lipschitz argument, not an exhaustive check. Constructed defects are
simple. No SimJEB/ABC shapes, no large-amplitude morph fields, no thin features below the sampling
resolution (a sliver poking between samples would show up only as a small foot distance, hence
`inconclusive`). The cover radius is estimated, not bounded. The near-edge band is argued by the opening
angle, not proved. `h_rel`, margins and angle thresholds are provisional. The reference test is only
reported. Two intersecting edge-crossing cases stay inconclusive (sample cap 60k points per face).

## Files

`kernel.py`, `remedies.py`, `corpus.py`, `oracle.py`, `meshing.py`, `realcases.py`, `sicheck.py`,
`run_study.py`, `summarize.py`, `common.py`.

    python research/prototypes/si_study/run_study.py --phase kernel --corpus A --workers 2
    python research/prototypes/si_study/run_study.py --phase si --corpus A --tag _v3 --workers 2
    python research/prototypes/si_study/summarize.py --corpora A,real --si-tag _v3 --write-manifest
