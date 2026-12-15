# Phase 5 log

## P5.0 - SimJEB dev subset and baseline (code HEAD fe25acf, tier `standard`)

Harness: `benchmarks/rsbench/mode3_p5.py` (`P5_DEV_SUBSET`), runner `benchmarks/scripts/run_mode3_p5.py
--part baseline --tier standard`, rows `data/benchmarks/experiments/phase5/p5_baseline.jsonl`,
summary `benchmarks/manifests/p5_baseline.json`. No change in `src/`.

Subset (12 dev models, load case `ver` = largest max |U| for all): 10 with reference tolerance
< 0.05 mm, evenly spaced by sorted face count (459, 417, 576, 166, 192, 275, 345, 270, 560, 394;
118..2808 faces), plus the loose references 473 (0.12 mm) and 9 (0.0501 mm). Invalid STEP, excluded:
21, 259, 316, 332, 580.

| model | faces | decided by | S6 excess mm | S4 (s) | held-out % U | wall s | MiB |
|---|---|---|---|---|---|---|---|
| 459 | 118 | S4 fail (+S6) | 0.126 | fail (7) | - | 103 | 367 |
| 417 | 138 | S4 inconcl. (+S6) | 0.104 | inconcl. (85) | - | 179 | 660 |
| 576 | 219 | accuracy (0.0648 > 0.05) | 0.011 | pass (86) | 2.35 | 372 | 621 |
| 166 | 252 | S4 inconcl. | 0.012 | inconcl. (153) | 2.48 | 589 | 941 |
| 192 | 339 | crash (INTERNAL, knot multiplicity) | - | - | - | 56 | 186 |
| 275 | 381 | timeout (product 600 s) | - | - | - | 601 | 1047 |
| 345 | 419 | S4 fail | 0.012 | fail (165) | - | 387 | 1099 |
| 270 | 650 | timeout (backstop 720 s) | - | - | - | 720 | - |
| 560 | 830 | timeout (product 600 s) | - | - | - | 601 | 1320 |
| 394 | 2808 | timeout (backstop 720 s) | - | - | - | 720 | - |
| 473 | 106 | memory budget 8000 MB | - | - | - | 191 | 8114 |
| 9 | 371 | floor (0.0501 > 0.05) | 103.3 | inconcl. (182) | - | 393 | 6608 |

Failure causes (12 runs, none succeeded): timeout 4, S4 4, accuracy 1, floor 1, crash 1, memory 1,
S1/S6 as first cause 0 (S6 also fails in 459, 417, 9). Wall median 390 s, max 720 s; peak memory
median 994 MiB, max 8114 MiB. Analytic faces kept: e.g. 14/77 (459), 56/89 (417), 54/154 (576).
Only 576 and 166 reach a held-out measurement; both pass `coarse`, 166 passes `standard`.
Orphan product processes after backstop timeouts (270, 394) had to be killed by hand.

## P5.1a - budget and orphan robustness

Measured: the product budget worked (270 wrote `RESOURCE.TIME_BUDGET` at 600.04 s, silent since
441 s). The harness backstop (`timeout + 120`) wrapped the whole case process, which first spends
160-175 s on case files and `check-nodes` (270: 17:19:28 to 17:22:08; 394: 17:31:28 to 17:34:23),
so it fired at about 550 s of product time; `subprocess.run` killed only the CLI, the worker
(grandchild) lived on. Fixes: worker in a Job Object, KILL_ON_JOB_CLOSE (`pipeline/_jobobject.py`,
ctypes, no-op off Windows); `_drain` bounded to 0.5 s; backstop = budget + measured `prepare_s`
(in each row) + 60 s, outer case timeout budget + 900 s, both kill the process tree. Tests: a
silent GIL-holding worker ends at a 3 s budget; a hard-killed supervisor leaves no worker.

## P5.1 - S4 relative to the reference (decision D2)

S4 := the morph adds no self-interference to a BRepCheck-valid reference (`validation/selfint_rel.py`,
`motion.py`, `kernel/facegeom.py`); base = the `NurbsConvert` copy (result faces are its images, same
order). A failed premise (reference invalid, face count, re-imported order) runs the absolute check.
- **Exact**: `delta_f = max|dP|` of morphed B-spline faces (same knots and weights, weights > 0,
  pcurves kept by `update.py` up to whole periods; refinement deviation measured, <= 1.2e-13 mm;
  test |S'(u,v) - S(u,v)| <= delta_f on result surfaces); result-face boxes (closed form / pole hull)
  apart by `clear_margin` 1e-3 mm; base boxes minus `delta_f + delta_g`; similarity det > 0 (affine).
- **Kernel distance, not certified**: `d_ref - delta_f - delta_g >= 1e-3 mm` with `d_ref` =
  `BRepExtrema` on the base (the frozen rule's "exact distance"), counted `distance_motion_exact`.
  20 s of queries by box gap, then only pairs whose base samples may touch (275: 43 s, 9: 56 s).
- **Estimated**: kept analytic faces (closed-form frame bound, exact, + sampled boundary motion);
  Lipschitz L sampled at the base face samples, x1.5; base samples carried by the exact
  displacement, cover (1 + L) h + slack; adjacent pairs: far samples by delta or carried samples,
  near-edge band by the wedge `sin(alpha/2)/sqrt(2) > L` (band normal spread subtracted), the
  possible contact `(eps + 1e-3)/(c - L)` must fit the near band (eps = 2 x base + result edge
  tolerance); faces: 2L < 1 and carried far pairs; round trip: + surface deviation + edge tolerance.
- **Reference contacts** (excluded, `VALIDATION.REFERENCE_SELF_CONTACT`): non-adjacent `d_ref <
  1e-3 mm`; deviation from D2: also adjacent pairs/faces with a verified frozen-rule witness on the
  base (459: inherited 9/14 contact is adjacent, 5.6e-15 mm, found at level 1 only).
- **Fallback**: frozen rule on the undecided components of the result, levels 0-2, caps 150 s (60 s
  after the round trip), 3e6 points; sample pairs counted before they are built (8e6 per face).

Synthetic (`p5_1_synth.json`): 18/18 Phase 4 cases with absolute S4 clear stay clear, in memory and
after the round trip (S4 <= 16 s). Constructed (`p5_1_constructed.json`): 9 crossing morphs ->
8 intersecting, 1 inconclusive (absolute rule also inconclusive), 0 clear; 3 controls clear.
SimJEB dev, `standard` (`p5_1.json`; 345, 473, 9 rerun after two fixes in `p5_1_rtfix.json`:
round-trip order guard by topology signature instead of face boxes, pair-count memory guard):
| model | S4 (s) | strict MiB | decided by | | model | S4 (s) | strict MiB | decided by |
|---|---|---|---|---|---|---|---|---|
| 459 | inconcl. (45), 1 ref. contact | 367 | S4 (+S6) | | 345 | inconcl. (87), RT inconcl. | 760 | S4 (acc. pass) |
| 417 | inconcl. (60) | 445 | S4 (+S6) | | 560 | inconcl. (126) | 1010 | S4 (+S6) |
| 576 | clear (22), RT clear | 498 | accuracy | | 270 | not reached (strict at 445 s) | - | timeout |
| 192 | - | - | crash | | 473 | intersecting (68), face 22 | 549 | floor (+S1,S3,S6) |
| 166 | inconcl. (51), RT inconcl. | 542 | S4 (acc. pass) | | 394 | not reached | - | timeout |
| 275 | inconcl. (144) | 1046 | S1 (+S4,S6) | | 9 | inconcl. (169) | 647 | floor (+S1,S6) |
Undecided components are faces with sampled L > 0.5 (up to 130) and adjacent pairs with a wedge
factor below L; S4 is now <= 170 s and <= 1.1 GB on every part reached, but not yet 30 s.
Coordinator check: the agent's fast suite skipped the slow determinism tests. Two failed and were
fixed: the affine one read `details["independent"]` (now `relative`), and `normal_jump` used
`arccos`, which turns last-digit noise into 1e-6 deg between identical runs (now `atan2`). Still
open, and already present before P5.1 (1 failure in 3-4 runs on both trees): the identifiability
condition of the free cylinder refit varies between identical runs (28.7 vs 12.4). The harness
gained `--tag` and `--only`, so increments re-run cases without editing it.

## P5.1b - pairwise motion bound, Lipschitz diagnosis

- Pairwise motion bound (`motion.PairBound`): |D_f(x) - D_g(y)| <= max_ij |dP^f_i - dP^g_j| (a
  convex combination; max over hull vertices), also with Q P'_i - P_i for a Kabsch rigid Q
  (distance is rigid-invariant, B-splines are affine-invariant); plus refinement deviation and
  slack; <= delta_f + delta_g. Used in the base-box, kernel-distance and adjacent far-sample tests;
  tested on result-surface sample pairs. Exact for morphed B-spline faces, estimated for kept ones.
- Basis: kernel-distance decisions count as `kernel_distance`; `exact` = boxes and pole bounds.
- Lipschitz > 0.5 is real, not an estimator artifact: the morph folds surfaces (normal reversed at
  samples) on 345 F320/137/38/94/97/155, 275 F159/231, 417 F17/41: narrow, over-refined
  fillet-like patches with few nodes. Handed to P5.2. One artifact fixed (0/0 on a collapsed pole
  row, 417 F41). The wedge test uses band-local L.
- Budget: kernel distances hard cap 30 s; fallback gets the rest of 90 s (min 15 s); a cap = inconclusive.
- Constructed: 8 intersecting / 1 inconclusive / 0 clear; controls 3/3 clear. Synthetic S4 18/18 clear.
- Replays on morphs captured before P5.2's edits: 166 non-adjacent undecided 23 -> 2 (left: two
  grazing vertex-adjacent pairs, 0.57-0.66 mm); 345 non-adjacent 134 -> 42, adjacent 303 -> 264.
- The `p5_1b` SimJEB and synthetic rows ran on P5.2's in-progress morph code (166: delta_max
  15,467 mm, S6 4.97 mm; two synthetic accuracy failures), so they are not a clean measurement
  (caveat in both manifests). S4 there: 459, 576 clear; 345, 417, 560, 275, 166 inconclusive;
  29-107 s (targets 30 s median, 90 s max: missed), <= 1.1 GB.
- Open: folds (P5.2), grazing vertex-adjacent pairs, 560's wedge-contact band, speed on large parts.

## P5.2 - converted-copy pcurves, exact tolerances, sparse faces, determinism

Causes: NurbsConvert pcurves off their edges (459 0.28 mm, 9 28.6 mm; 275 2D ends moved 0.1-0.19
in v) and `BRep_Builder.UpdateEdge/UpdateVertex(tol)` only raising tolerances, so results kept
NurbsConvert's values (459 V104 0.136 mm). Fixes: `kernel/pcurves.py` on the copy only (reference
pcurve restored on unchanged B-spline faces; re-projection above the reference tolerance, 2D ends
kept); result tolerances set to the measured deviation x 1.02 (sampled, 1200 per edge; rounded up
to 1e-9 mm), S1 still checks validity independently; kept faces rejected by BRepCheck revert. 192:
knot tests in translated parameters (no crash). Sparse faces: artificial samples, weak ties and
pole rows (weight 0.3, faces under 4 nodes per pole) use a local affine field of the training
nodes (576: 0.065 -> 0.022 mm; folds 417 F17 L 84.5 -> 2.4, 345 F320 11.5 -> 2.0). Plan:
gridded refit, cylinder condition at the centroid foot (bit-identical over 10 runs).
validate_nodes coverage vectorised (459: 21.8 -> 1.4 s); snap convergence 1e-9 mm.
Standard (three benchmark runs in parallel, wall inflated): 576 success; S6 excess <= 0.0121 mm
on 459/417/166/192/560/345; 417/166/192/560 S4 inconclusive; 345 S4 fail (faces 201/314 touch);
459 accuracy 0.068 mm; 270 S1 (2D wire closure, unmasked by exact tolerances); 275/394 timeout.
Coarse: 459, 576 success; 417 S4 inconclusive; 9 S1 + S6 0.0265; 560 timeout in export.
Synthetic 17/18 success (was 15/18), none worse. Open: folds on tiny faces (345: 15 faces with
L > 0.5, max 2.45), association time, 2D wire repair of analytic faces, median wall 262 s.

## P5.3–P5.5 - per-node floor, console summary, final runs

- **D1 per-node floor** (`validation/nodefloor.py`). Loose faces and edges (their tolerance
  alone puts the floor above the target) are dropped from the floor. Nodes within their
  tolerance (sampled edges, conservative) are excluded from accuracy and listed
  (`TOLERANCE.NODES_NOT_RESOLVABLE`). More than 5 % keeps the run NOT_RESOLVABLE. Tiers finer
  than the target keep the whole floor. 473: 0.94 % of nodes; 9: 3 nodes.
- **Console summary** (`cli.py`). Deciding criterion, best tier passed (accuracy, S1-S5, round
  trip, S6 ≤ 0.25 tier), suggested action.
- **Not done (time box).** Recovery ladder, speed work, batch input: S4 and run time are the
  open limitations (report 21).
- **Final runs** (`p5_final.json`, frozen `64c4411`). Dev 2/27 at 0.05 mm, 5/27 at 0.10 mm;
  val 1/5 and 1/5; test 1/2 and 1/2. Synthetic 17/18. Timings on a shared machine.
