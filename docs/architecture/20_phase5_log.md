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
