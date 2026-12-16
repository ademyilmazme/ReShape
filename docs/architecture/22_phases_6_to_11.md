# 22 — Phases 6–11: Mode 2, Mode 1 As-Is and Design Intent, GUI, CAD adapters, release

Phases 6–11 were approved in advance (2026-12-15) with the instruction to prioritise working
software and to document limitations rather than pursue perfection. Each phase is one short
section: what was built, how it was validated, the measured result and the open limitations.
Numbers come from the benchmark manifests named in each section (rows in Git-ignored `data/`).

## Phase 6 — Mode 2 (reference CAD + deformed STL)

**Built.** `reshape.api.morph_to_mesh`, CLI `reshape mode2`, packages `reference` and
`mesh.stl`, `kernel.sampling`:

- the STL's float32 quantisation and an estimated faceting error enter the floor;
- reference area samples on the exact faces;
- closest-point correspondence with a normal-agreement test; faces without support are a
  topology mismatch (fatal), partly supported faces are warned;
- the estimated field is a non-rigid fit: point-to-plane to the mesh plus neighbour smoothness
  (sparse least squares, re-linearised). Its tangential part is an assumption, labelled as such;
- optional rigid point-to-plane ICP; the conditioning of the exact reference geometry flags
  turned parts (`REFERENCE.REGISTRATION_ILL_CONDITIONED`);
- per-face slippage (Gelfand 2004) in the report;
- then the Mode 3 affine or morph path; the accuracy claim is the two-sided distance between
  the result and the mesh (sampled both ways), not a displacement.

**Validation.** Synthetic families: the Phase 4 dev/val cases (VS3 and VS4 builders, 53 cases)
and the test cases once (27). The STL is the exact field applied to a 0.01 mm tessellation,
written as float32 (`p6_mode2_*_standard.json`). Tier standard (0.05 mm):

| split | n | success (against the STL) | true error ≤ 0.05 mm | median / max wall |
|---|---|---|---|---|
| dev/val | 53 | 50 (two disk cases at 0.0535 mm, one bracket failed) | 42 | 95 s / 268 s |
| test | 27 | 25 (one failed, one inconclusive) | 20 | 51 s / 163 s |

The true error is measured against the exact deformed geometry. Where it exceeds the target
on a success, these are bending cases whose test STLs keep large facets on planes (a plane is
tessellated from its boundary only, then bent). The result matches the STL as claimed; the STL
itself deviates from the true shape by up to 0.1 mm, and the faceting estimate in the floor
does not catch these few large facets.

Tests: `tests/reshape/pipeline/test_pipeline_mode2.py`:
- expansion on the exact path; bending through the morph;
- registration of a rigid offset; ambiguity flagged on a turned part;
- topology mismatch on a removed feature; STL reader and slippage.

Full suite 638 passed, 1 skipped.

**Limitations.** Tangential motion is not observable (only the shape is claimed). Only
synthetic, noise-free STLs were tested (float32, 0.01 mm faceting); scans with noise, holes or
outliers are not. The faceting error that enters the floor is an estimate (99.5th
percentile of the adjacent-facet sagitta below 15°): it misses a few large bent facets,
and then `success` means "matches the STL", not "matches the true shape". Registration needs a
start within the correspondence radius (5 % of the diagonal).

