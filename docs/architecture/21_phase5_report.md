# 21 — Phase 5 report: Mode 3 on real FE fields

Date: 2026-12-16. Status: **complete; acceptance targets not met** (section 3). Phase 5 was
approved with the priority "real FE success at 0.05 and 0.10 mm". The per-increment record is
the [Phase 5 log](20_phase5_log.md); this page summarises the result.

## 1. What changed

- **S4 relative to the reference (D2).** Self-interference is judged as what the morph adds to
  a BRepCheck-valid reference.
  - Exact pole-displacement bounds for morphed B-spline faces, including a pairwise bound
    after a rigid fit.
  - Kernel face distances, counted as their own basis.
  - Estimated adjacent-pair and within-face conditions.
  - The frozen rule only on what stays undecided.
  - Reference contacts, including adjacent ones, are excluded and warned.
- **Per-node floor (D1).** Loose reference entities no longer block a run: nodes in their
  tolerance zones are excluded and listed, up to 5 % of the nodes.
- **Robust update on real parts (P5.2).**
  - The converted copy's pcurves are repaired.
  - Measured tolerances are set, not only raised: the vertex excess on real parts fell from
    0.136 mm to ≤ 0.012 mm.
  - No crash on knot rounding.
  - Sparse faces use a local affine field.
  - Plan evidence is deterministic.
- **Operations.**
  - Worker in a job object (no orphans).
  - Bounded harness backstops.
  - Console summary: deciding criterion, best tier passed, suggested action.

## 2. Final runs (frozen code `64c4411`)

SimJEB, one load case per model. Dev: the 27 valid dev STEPs. Val: 5 models. Test: 2 valid
models, run once. At 0.10 mm only the runs that did not succeed at 0.05 mm were re-run. A
0.05 mm success also meets 0.10 mm.

| split | n | success 0.05 mm | success 0.10 mm | main blockers |
|---|---|---|---|---|
| dev | 27 | 2 (205, 576) | 5 (+268, 348, 459) | S4 inconclusive, time budget, S1/S6 on 6 parts |
| val | 5 | 1 (280) | 1 (no change) | S4 inconclusive, S1/S6, time budget |
| test | 2 | 1 (329) | 1 (no change) | S4 inconclusive (552) |

- **Valid output with S4 undecided.** In 8 of 27 dev runs at 0.05 mm every other check
  (S1–S3, S5, S6, accuracy, STEP round trip) passes and only S4 is undecided. Their STEP is
  exported with exit code 3.
- **Time and memory.** Median wall time 328 s at 0.05 mm (dev), maximum the 600 s budget
  (5 timeouts). Peak memory ≤ 3.0 GB.
  - These were measured on a shared machine: the 0.10 mm re-runs overlapped other
    benchmarks and unrelated jobs, and 8 of them hit the budget. Their times are not
    representative.
- **Synthetic regression.** 17 of 18 succeed (the Phase 4 set with S4 clear, tier engineering;
  15 of 18 before P5.2). The one failure is aerofoil_000 bending on accuracy.

## 3. Acceptance

| criterion | target | result |
|---|---|---|
| real success, dev+val, 0.10 mm | ≥ 80 % | 6/32 (19 %): **not met** |
| real success, dev+val, 0.05 mm | ≥ 60 % | 3/32 (9 %): **not met** |
| no crash; every non-success has an issue code; invalid shape only as failed | — | met |
| median ≤ 120 s, max ≤ 300 s, ≤ 2 GB | — | **not met** (328 s, 600 s, 3.0 GB) |
| synthetic not worse than Phase 4 | — | met (17/18, none worse) |

## 4. Limitations (open)

- **S4 decidability on real parts.** Thin features with gaps of 0.1–0.6 mm on large parts are
  below the frozen rule's sampling resolution. The relative bounds still leave grazing
  adjacent pairs undecided, and deciding them soundly needs local refinement. The result
  stays `inconclusive`, never upgraded.
- **Run time.** The morph, association and validation of parts with 300–2800 faces exceed the
  120 s / 300 s goals.
- **S1/S6 on some real parts.** 2D wire defects of analytic faces (270, 9), and edge tolerances
  on parts with loose references (248, 466, 630).
- Timings measured on a shared machine.
