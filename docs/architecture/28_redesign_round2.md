# 28. Redesign, second round: R1-R7, the 0.10 mm default and determinism

Status (2026-12-18): in production on Development: the hybrid arrangement assembly (R4), the
section-based fit of closed freeform regions (R5), mixed solids with a validated faceted
fallback, deterministic budgets and accuracy measurement, and the 0.10 mm default target. Not
merged: the fit-driven labelling segmentation (R1/R3, branch `r3-labelling`) and the Mode 3
fixes (R7, branch `r7-mode3`, a volume-integration crash to resolve). Rows of every number below
are in `benchmarks/manifests/redesign/` (Mode 1, segmentation) and
`data/benchmarks/experiments/phase5/` (Mode 3). Runtimes were measured on a machine shared by up
to four job groups: compare them only within one table.

**Update 2026-12-22.** Neither branch will be merged as it is; both are kept in Git as history,
without a worktree. The labelling of `r3-labelling` was replaced by the global segmentation of
[report 36](36_global_segmentation.md); its rows (`r1_seg`, `r3*_seg`) are now in
`benchmarks/manifests/redesign/`. The joint solve that `r7-mode3` changes was replaced by the
Gaun morphing; the last commit of the branch holds unfinished, never validated changes and the
draft of its report.

## 1. Default target 0.10 mm

`core.tolerance.DEFAULT_TIER = "coarse"` (0.100 mm) is the one place the default lives; the API,
the CLI (a target is now optional), the NX adapter and the GUI use it; any tier or an absolute /
relative target can be given. Audit: fitting, segmentation, surface merging and assembly derive
every threshold from the run's target (fitting budget 0.5 tau, edges and vertices 0.25 tau,
assembly tolerance = fitting budget, sewing 0.1 tau); the remaining constants in mm are numerical
(convergence, grids) or the self-interference bands of S4, which were not touched. No validity,
topology or self-intersection check depends on the target.

Same code (5c5e069), both targets (`m05_mode1`, `m10_mode1`, 108 cases; `t05_seg`, `t10_seg`):

| Mode 1 | 0.05 mm | 0.10 mm |
|---|---|---|
| success | 42 | 51 |
| complete CAD (every face fitted) | 63 | 66 |
| complete and within the target of the true part | 56 | 61 |
| valid solid | 97 | 97 |
| failed | 7 | 7 |
| median faces per true face (complete) | 1.00 | 1.00 |

Segmentation: cases with unfitted regions 13 -> 9; ABC fine accuracy 0.910 -> 0.941; ABC coarse
extra segments 41 -> 14; other groups unchanged. The NASA medium and FE meshes time out at both
targets on the loaded machine (not conclusive).

## 2. Determinism

* The accuracy verdict of one solid changed between runs: the result-to-mesh maximum over area
  samples moved with 1e-15 changes of the solid (0.0464 vs 0.0531 mm across 0.05). The largest
  samples are now climbed to their local maxima (`kernel.sampling.local_maxima`): both measure
  0.05766 mm (the more truthful value). Not CPU load.
* The 1.3 segmentation's wall-clock deadline left regions unfitted under load. Its budgets now
  count fitting work (`recon/workclock.py`); a test shows a faster wall clock changes nothing.

## 3. Mode 1 in production

* **R4, arrangement assembly** (`kernel/arrangement*.py`, label assembly as fallback): on the 83
  ground-truth assemblies correct 61 -> 69, exact face/vertex counts 36 -> 54, no case lost.
  In Mode 1 (100 cases, 0.05 mm): complete within 0.05 mm 54 -> 57, exact F/V 28 -> 46, success
  42 -> 44, median wall 33 -> 21 s.
* **Mixed solids** fail over to the faceted solid when a check or the accuracy fails.
* **R5, sections** (`recon/sections.py`): a closed freeform region is sliced across its span, a
  trailing-edge corner found per section in 2D, a loft refined to the tolerance; `tube_fit` keeps
  it when accepted and closer than the map-based fit. Band solve of closed B-splines (5-65 s ->
  0.1-0.3 s). NASA HPT vane 2 at 0.10 mm: medium complete (0.028 mm from the CAD), coarse complete
  (0.079 mm; the verdict against the coarse mesh says 0.101 mm: the mesh itself lies 0.1 mm off
  the CAD at the edges). Regression (100 cases, 0.05 mm): success 42 -> 44, valid 97 -> 100,
  timeouts 3 -> 0, no case lost.

## 4. R1/R3: fit-driven labelling (not merged)

Energy: residuals at each surface's own scale with two regimes (exact surfaces at the data
scale, approximations at the tolerance scale), boundary cost from P(face boundary | edge
evidence) calibrated on 243k ground-truth edges, BIC label costs with the effective degrees of
freedom of B-splines; alpha-expansion from two starts; no wall clock. With Development merged in
(R5's section loft proposed for every region; `r3g_seg`, 114 cases, 0.05 mm) against 1.3:

| group | accuracy 1.3 -> R3 | extra segments 1.3 -> R3 | merged faces 1.3 -> R3 |
|---|---|---|---|
| ABC coarse / fine | 0.960 / 0.910 -> 0.961 / 0.959 | 41 / 70 -> 231 / 221 | 74 / 118 -> 42 / 39 |
| Fusion coarse / fine | 0.914 / 0.944 -> 0.971 / 0.977 | 2 / 12 -> 39 / 91 | 68 / 48 -> 12 / 7 |
| synthetic coarse / fine / noisy | 0.989 / 0.992 / 0.986 -> 0.968 / 0.992 / 0.991 | 13 / 0 / 0 -> 32 / 1 / 0 | 6 / 6 / 16 -> 6 / 6 / 6 |
| SimJEB FE (completed cases) | 0.617 -> 0.907 | 4599 -> 1168 | 835 -> 98 |
| NASA coarse / medium | 0.943 / 0.858 -> 0.523 / 0.386 | 1404 / 488 -> 1815 / 950 | 122 / 119 -> 139 / 0 |

Median time per group falls 3-10 fold. It misses the bar on synthetic coarse, NASA, the NASA
vane regression test, total extra+merged faces and two cases over 600 s (FE 148, combustor
medium). HPT vane 1 medium is now one section loft plus 7 cylinder tiles (0.15 -> 0.999). Two
causes remain. (a) A loft needs about 1600-2000 effective degrees of freedom on a vane, while
cylinder tiles fit closer at 5 each: nothing in the energy says that tiles of one smooth surface
meet with continuous curvature, which real CAD boundaries between different surfaces do not.
(b) Cylinders and tori through 3 generator lines or rings are exact by construction (coarse
extrusions, ABC 2562). Next round: a curvature-continuity cue calibrated like the edge prior,
and an identifiability test for exact fits (does the fit without one support cluster predict
it?).

## 5. R7: Mode 3 on SimJEB (not merged)

Fixes on `r7-mode3`: the exact S4 stages on each face's true trimmed domain (open trimming
polygons, a trimming test switched off by a tiny overshoot, sphere poles), work budgets instead
of wall-clock budgets, and a pcurve repair that measures the curve-to-surface distance densely
(473). SimJEB dev + val (32): 1.2: 5 success / 7 inconclusive / 20 failed (0.05 mm); R7: 6 / 4 /
22 at 0.05 mm, 10 / 6 / 16 at 0.10 mm. The extra failures are a regression: `solid_report`
raises `Standard_OutOfRange` in `BRepGProp::VolumeProperties` on 6 cases at 0.05 mm and 4 at
0.10 mm (none in 1.2), so these runs have no verdict. Under investigation (which of the two
commits causes it); not merged until resolved.

## 6. Mode 2 at both targets

Same code (Development with the R7 S4 fix), 53 synthetic dev+val cases (`p6_mode2_devval_*_v14`):

| Mode 2 | 0.05 mm | 0.10 mm |
|---|---|---|
| success | 46 | 49 |
| success within the target of the true part | 40 | 48 |
| inconclusive | 4 | 3 |
| failed | 3 | 1 |
| median wall | 40 s | 47 s |

The 1.0 record had 50 successes at 0.05 mm. The 4 inconclusive cases (self-interference or STEP
round-trip undecided, true errors 0.005-0.084 mm) are inconclusive with the same errors in
release 1.3.0 and on Development before R7: not a redesign regression, the stricter checks of
1.1-1.2.

## 7. R6: feature history (design intent)

Mode 1 with design intent on the 24 synthetic dev+val parts (`v14_intent_devval_*`); a feature
history is written only from a constrained model whose replay is verified (level R3):

| | 1.0 (0.05 mm) | 0.05 mm | 0.10 mm |
|---|---|---|---|
| success | 12 | 21 | 20 |
| replay-verified model | 12 | 21 | 19 |
| valid solid | 24 | 24 | 23 |
| median wall | 48 s | 77 s | 68 s |

These are ReShape's own replay checks; NX itself was not run on them in this round. One case
timed out at 0.10 mm.

## 8. Next

R3 to the bar (curvature-continuity cue, identifiability of exact fits, FE runtime), then the
replacement of the 1.3 segmentation; the R7 pcurve repair without its crash; rebuild of the
Windows executable.
