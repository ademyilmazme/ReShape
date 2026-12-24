# 07 — Tolerance management and propagation

Deliverable 6. The tolerance model comes from [02 §9](../research/02_mathematical_foundations.md),
[11 §6](../research/11_proposed_reconstruction_methodology.md) and
[19 §1](../research/19_benchmark_specification.md). This document turns it into rules every
stage follows. `reshape.core.tolerance` owns them. No stage may introduce a tolerance constant
of its own.

## 1. Quantities

| Symbol | Name | Source | Used for |
|---|---|---|---|
| $\tau$ | accuracy target | `ToleranceSpec` (PD-3): absolute mm, relative to the diagonal $D$, or both (stricter by default) | final verdict; budget |
| $f$ | achievability floor | input characteristics + measurement method (§2) | resolvability of $\tau$ |
| $\tau_v$ | vertex tolerance | quantisation of the input ($2^{-24}\max\lvert x\rvert$ for float32 STL) plus stated input uncertainty | fit acceptance, welding (Mode 1/2) |
| $\hat\theta$ | angular resolution | estimated from the tessellation (dihedral statistics) or exporter settings | sharp-edge threshold (Mode 1) |
| $\varepsilon_k$ | kernel confusion | `Precision::Confusion` = 1e-7 mm | lower bound of every entity tolerance |
| $t_e, t_v, t_f$ | entity tolerances | **measured** deviations of each edge/vertex/face from its representations | kernel; validity; part of the error bound |
| $\tau_{\text{sew}}$ | sewing tolerance | §5 | fallback assembly only |
| $\tau_{\text{heal}}$ | healing limit | §5 | `ShapeFix` `MaxTolerance` |

## 2. Floor and resolvability

The floor is the formula of [19 §1](../research/19_benchmark_specification.md):

$$
f=\varepsilon_c\max_i\lVert\mathbf x_i\rVert_\infty+\sqrt{(\kappa\varepsilon_{64}D)^2+\sigma_{\text{in}}^2+r_{\text{meas}}^2+\delta_{\text{tess}}^2}.
$$

Production use changes one term. The measurement resolution $r_{\text{meas}}$ is supplied by
the validation method that produced the number ([09 §3](09_validation_and_measurement.md)):

- exact kernel queries give a resolution near the numerical floor;
- sampled estimates give their certified bound or their stated uncertainty.

Each measured maximum is an interval [LB, UB] ([09 §7](09_validation_and_measurement.md)):

| Verdict | Condition |
|---|---|
| `FAIL` | LB > $\tau$ |
| `PASS` | UB ≤ $\tau$. The basis is `exact`/`bounded` (rigorous UB) or `estimated` (heuristic UB). |
| `INCONCLUSIVE` | LB ≤ $\tau$ < UB |
| `NOT_RESOLVABLE` | $\tau<f$ |

For exact queries $r_{\text{meas}}=\operatorname{hypot}(8\varepsilon_{64}\max|x|,\ t_{\text{shape}})$
and $\delta_{\text{tess}}=0$. Sampling uncertainty enters the interval, not the floor. The floor is
computed at the start of the run and reported, so a user sees immediately when a target cannot
be verified (e.g. a float32 STL 50 m from the origin cannot resolve 0.001 mm).

In Mode 1 the floor is not enough: it can miss coarse fillets. A result that follows facets whose
estimated chord error is above $\tau$ is `NOT_RESOLVABLE` as well
([38](38_accuracy_certification.md)).

## 3. Error budget

The verdict is always taken on the **measured end-to-end error**, never on a sum of
estimates. Local decisions still need limits before the end result exists: whether to keep an
analytic face, when to stop knot refinement, how far healing may enlarge a tolerance. These
use shares of $\tau$:

| Share | Default | Bounds | Reason |
|---|---|---|---|
| surface representation (fit residual, morph residual) | $0.5\,\tau$ | per face, max over dense samples | dominant, controllable by refinement or type choice |
| edge and vertex consistency ($t_e$, $t_v$) | $0.25\,\tau$ | per entity | an entity tolerance is an allowed gap and adds to the worst-case deviation |
| transfer or registration error (Modes 2, 3) | measured, not budgeted | — | input-limited (node density, FE discretisation); reported with the held-out error |
| reserve | the rest | — | export rounding, kernel evaluation |

The shares are configuration (`ErrorBudget`), recorded in the report. The defaults are
provisional. They are to be calibrated on dev/val parts in the vertical slice
([15](15_mode3_vertical_slice.md)) and never on test parts.

## 4. Propagation through the stages

| Mode | Stage | Tolerance used | Derived from | Measured output |
|---|---|---|---|---|
| all | characterise | — | — | $f$, $\tau_v$, $D$ |
| 1 | weld | exact equality first; then $\tau_v$, never collapsing an edge shorter than $10\tau_v$ | $\tau_v$ | welded count, shortest edge |
| 1 | sharp edges | $\hat\theta$-based threshold + run rules | tessellation | edge labels with angle |
| 1 | fit acceptance | vertex: $\max(\tau_v, \text{chord bound})$; facet: predicted sagitta ± $\tau_v$; As-Is: $\le 0.5\tau$ | $\tau_v$, $\tau$ | `FitReport` rms/max/facet |
| 1 | constraints (Design Intent) | statistical test: residual increase and max vertex change within the tolerance model | $\tau_v$, $\tau$ | accepted/rejected list |
| 1 | edge geometry | sharp: intersection branch within $0.25\tau$ of the chain; tangent: constructed | budget | edge-to-chain distance |
| 2 | registration | convergence on robust loss scaled by $\tau_v$ | $\tau_v$ | residual, conditioning |
| 3 | association | node-to-face distance within the validated association tolerance | nodal validation report | distance distribution |
| 3 | face plan | keep analytic if max error on dense samples $\le 0.5\tau$ | budget | `FacePlan.evidence` |
| 3 | refinement | stop when max error $\le 0.5\tau$ or nodes per pole reach the limit (≈4, E8) | budget | knots, error |
| 2, 3 | edge update | $t_e\le 0.25\tau$ | budget | per-edge tolerance |
| all | B-Rep | entity tolerances measured, $\varepsilon_k\le t\le$ budget share | measurement | max $t_e$, $t_v$ |
| all | verdict | $\tau$ vs the measured [LB, UB] bracket, $f$ | §2 | PASS/FAIL/INCONCLUSIVE/NOT_RESOLVABLE per tier |

Rule 1 of [11 §6](../research/11_proposed_reconstruction_methodology.md) applies throughout.
Every stage measures against the **input of the run** (mesh vertices, nodal field, STL), so
upstream errors are visible downstream instead of compounding silently.

## 5. Kernel tolerances, sewing and healing

- **Entity tolerances** are set from measured deviations: of a 3D curve from its pcurves, of a
  vertex from the ends of its curves. They are bounded below by $\varepsilon_k$ and are never less
  than what the proof along the whole edge finds ([39](39_surface_network.md), section 6). They state
  a deviation; none is raised to hide one. A value above the target fails (S6), one above the budget
  share is a warning.
- **Hierarchy:** OCC expects a vertex tolerance at least that of its edges and an edge
  tolerance at least that of its faces. The builders enforce this with
  `BRepLib.UpdateTolerances` after construction and report the resulting maxima.
- **Sewing** is a fallback ([06 §5](06_brep_reconstruction_strategy.md)).
  $\tau_{\text{sew}}=\min(0.25\tau,\ \tfrac12\ell_{\min})$, where $\ell_{\min}$ is the shortest
  intended edge, so sewing cannot join edges that should stay apart. The sewn result is
  measured like any other.
- **Healing** (`ShapeFix_*`) runs with precision $\varepsilon_k$ and
  $\tau_{\text{heal}}=0.25\tau$. Its effect is audited ([06 §6](06_brep_reconstruction_strategy.md)).
  A fix that changes topology counts, or needs a tolerance above $\tau_{\text{heal}}$, makes the
  result fail; healing never turns a failure into a success silently.

## 6. Scale, units and position

- Internal unit is mm; conversion factors are applied once at import and recorded.
- **Relative targets** are resolved against the diagonal of the reference model (Modes 2 and
  3) or of the input mesh (Mode 1), and the absolute value is reported.
- **Fitting** happens in local `Frame`s (centred and scaled). **Kernel geometry** is in world
  coordinates, because STEP stores world coordinates. Quantisation and conditioning at world
  coordinates therefore enter the floor even when the fits are well conditioned.
- Very small or very large parts (diagonal below 1 mm or above 10 m) get a warning when a
  tolerance is within 10× of the floor.

## 7. What is reported

Every run reports:

- $\tau$ (as specified and as resolved in mm);
- $f$ and its components;
- the error budget used;
- the max entity tolerances;
- each measured error with its method and uncertainty;
- the verdict for the requested target and, for information, for all five tiers.
