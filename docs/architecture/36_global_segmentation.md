# 36. Global, topology-aware segmentation for Mode 1: formulation, implementation, results

This report takes the research proposal "Global, topology-aware CAD surface segmentation"
(2026-12-21, written against `0ed8b3b`) as the mathematical basis of Mode 1's next
segmentation. Section 1 reviews its derivations and records what is corrected or completed
before implementation. Section 2 states the formulation as implemented, section 3 the
implementation, section 4 the measured results. The baseline is report 35 (Development
`0ed8b3b` plus the validated round-trip and planar-S4 changes of its roadmap, section
"Roadmap implementation").

## 1. Review of the derivations

### 1.1 Verified as stated

- **R3's residual imbalance (3.1).** With a per-sample cost `1 + 2 ln(s_m / sigma_0)`, two
  representations of the same `N` samples differ by `2N ln(s_B / s_C)` (`N = 50 000`, a halved
  residual: 69 315), against `k ln N` per added parameter (20 cylinders: 1 082). The data term
  grows like `N`, the penalty like `ln N` per parameter: denser meshes reward splitting more.
  Tessellation residuals are neither independent nor noise, so the likelihood does not apply.
- **Model-side curvature evidence is circular (3.2).** Two constant-curvature fits on either
  side of a station of a surface with `kappa(s) = kappa_0 + a s` differ by about `2 |a| Delta s`
  although the surface's curvature is continuous.
- **Chordal deviation of a facet (5.2).** For `z = u^T B u / 2` and a triangle with vertices on
  the surface, the linear interpolation errs at `u = sum lambda_i u_i` by
  `(1/2) |sum lambda_i (u_i - u)^T B (u_i - u)|`, a weighted variance; on a cylinder an axial
  edge contributes nothing. (The same identity bounds the chordal floor of report 35, item 4.)
- **The J2 contrast (6.3).** `J2(h) = [f(2h) - 2f(h) + 2f(-h) - f(-2h)] / h^2` annihilates
  `1, u, u^2` and returns `kappa_+ - kappa_-` exactly for a piecewise quadratic with a tangent
  curvature jump; on `d u^3` it gives `12 d h`.
- **The bias bound.** The Peano kernel of `L f = f(2h) - 2f(h) + 2f(-h) - f(-2h)` for third
  derivatives is `K(t) = (2h - t)^2 / 2` on `[h, 2h]`, `(2h^2 - t^2) / 2` on `[-h, h]` and
  `(2h + t)^2 / 2` on `[-2h, -h]`, nowhere negative, so `|L f| <= M int K = 2 M h^3` for
  `|f'''| <= M`: the smooth-continuation bound `|J2| <= 2 M h + 6 eps / h^2` is sharp (attained
  by a cubic), and `h_opt = (6 eps / M)^(1/3)`.
- **The G1 compatibility condition (6.4).** Along a regular G1 boundary the normals agree; by
  Weingarten `dn/ds = -S t`, so `(S_1 - S_2) t = 0`, and a symmetric tangent-plane tensor with
  `t` in its kernel is `Delta kappa_m m m^T`.
- **Fillet ambiguity width (7.1).** `z ~ x^2 / 2R <= tau` gives `w = sqrt(2 R tau)`
  (`R = 5`, `tau = 0.05`: 0.707 mm).
- **Rolling-ball blends (7.2), parameter counts (9.2), the constrained information
  `Z^T J^T W J Z` (8.2), the multicut cycle inequalities (10.1).**

### 1.2 Corrected or completed

1. **J2 cannot see a crease.** It annihilates `a (u - u0)_+` exactly (`f(2h) - 2f(h) = 0` for
   a ramp), so a slope jump (G0) contributes nothing: J2 separates G1 transitions from smooth
   continuation only. Creases need their own estimate. **Adopted:** one generalised
   least-squares fit per transverse profile,
   `f(u) = c0 + c1 u + c2 u^2 + c3 u^3 + a (u - u0)_+ + (b / 2) (u - u0)_+^2`, on the actual
   sample positions; `a` (slope jump) and `b` (curvature jump) come with their covariance.
   J2 is the four-point estimate of `b` without the slope-jump term: on the points `±h, ±2h`,
   `u_+` lies in the span of `1, u, u^2` (`|u| = (2 + u^2 / h^2) / 3` there), which is exactly
   why J2 cannot see a crease; separating `a` from `b` needs at least five samples across.
   The cubic term absorbs smooth curvature variation, which J2 leaves as its `2 M h` bias.
2. **The boundary position is unknown.** A jump at `u0 != 0` inside the stencil is
   attenuated (for `u0` in `(0, h)` J2 returns a fraction of `Delta kappa`). **Adopted:** `u0`
   is estimated (profile least squares over the strip). Scanning positions is a multiple
   comparison, so the threshold accounts for the number of positions tried (a scan
   statistic, section 2.2).
3. **Support across other boundaries and narrow features.** The stencil needs smooth support
   of width `2h` on both sides. A strip that reaches another candidate boundary, or a feature
   narrower than `2h` (a fillet of width `< 2 sqrt(2 R tau)`), cannot be tested at that scale:
   it is tested at the largest scale that fits, or reported **unresolved**, never "smooth".
4. **Noise model.** `6 eps / h^2` is the worst case for bounded errors; mesh vertices of CAD
   tessellations lie on the surface to within their quantisation (float32 STL: `~1e-7` of the
   coordinate), so the noise term is negligible there and the bias term decides. For noisy
   scans (secondary input) the GLS covariance carries the vertex uncertainty.
5. **The G1 condition is necessary, not evidence for a boundary.** Any smooth surface cut
   anywhere satisfies it (`Delta = 0`). **Role adopted:** it can refute a boundary between two
   fitted surfaces that claim a tangent CAD transition. A significant tangential component
   `t^T (S_1 - S_2) t` or a rank-two difference means the two models do not meet as a G1 CAD
   join, which is evidence that they tile one surface.
6. **A concrete resolution-aware residual code (3.1, 4.2).** The proposal states the
   principle; the code used here is
   `L_res = sum_i w_i log2(max(1, |r_i| / Delta_i))`: a residual below the local resolvable
   quantum `Delta_i` carries no structural information. `Delta_i` is the vertex quantisation,
   the facet's chordal allowance and a fraction of the fit tolerance, whichever is largest.
   `w_i = A_i / A_c` counts area in units of a correlation area `A_c` (the mesh's own spacing
   squared over the region), so a denser tessellation of the same surface does not buy more
   evidence. Two representations that both stay within the resolution tie on `L_res`, and
   their structure decides.
7. **Multicut constraints are not needed.** Candidate patches are connected unions of atomic
   regions and the selection is a set partition (each atom covered once), so every selected
   network is a valid partition by construction. Multicut inequalities would only be needed
   if edges were cut individually.
8. **`boundary of boundary = 0` (10.2)** holds for any consistently signed incidence; it is a
   check of the data structure, not a constraint on the network.
9. **Graph cuts.** The objective has activation, topology and compatibility terms that are not
   submodular pairwise energies. The selection here is a mixed-integer set partition on a
   reduced candidate set (`scipy.optimize.milp`, HiGHS, already a dependency), and local
   moves outside it, with deterministic work budgets.

What stays a research hypothesis: the calibration of the description lengths, the
discrimination power of the jump test on coarse meshes, and the benefit on FE meshes. They are
measured in section 4, not assumed.

## 2. Formulation as implemented

### 2.1 Boundary evidence (priority 1, `recon.evidence`)

A boundary chain between two regions is sampled at **stations** spaced at the mesh's own scale.
The station spacing is set by the spacing along the chain; the strip width, `U = 4` spacings,
by the spacing across it, so anisotropic meshes are handled. At a station with frame `t`
(along), `n` (normal), `m = n x t` (across), the vertices of the two regions in the strip give
heights `z(u, v)` over the tangent plane. Two models with the same eleven parameters are fitted
by area-weighted least squares on the actual sample positions, coordinates scaled to the strip:

- **smooth:** `1, u, v, u^2, uv, v^2, u^3` and `u^4 .. u^7`;
- **break:** the same seven and `p, p^2/2, p^3, p^4` with `p = (u - u0)_+`. Here `a` is the
  slope jump and `b` the curvature jump. The one-sided higher terms are needed because a
  circular fillet is not a parabola in the tangent chart (section 4.1). `u0` is scanned over
  ±1.5 spacings in seven steps.

The station score is `ln((RSS_smooth + floor) / (RSS_break + floor))`, where `floor` is the
coordinate quantisation. Equal parameter counts make the comparison free of a complexity
penalty. A chain's verdict uses the median score over its stations (at most 40):

| Verdict | Condition |
|---|---|
| `supported_g0` | median ratio >= 4 and slope jump >= 2 deg; or most of its edges are creases the production classifier confirmed; or it folds by more than 30 deg (the height chart is a graph only for shallow folds) |
| `supported_g1` | median ratio >= 4, slope jump below 2 deg |
| `not_supported` | median ratio <= 1.25 **and** the smooth model explains the strips within the resolution (a tenth of the fit tolerance) |
| `unresolved` | anything else: too few samples, or structure neither model explains |

Only `not_supported` counts as evidence that a boundary is artificial; uncertainty is not.

### 2.2 Network selection (priorities 2 and 3, `recon.selection`)

The production segmentation's regions are the **atoms**. Candidates are the atoms and
connected unions of atoms. Each union is refitted by the production fitters (simplest
analytic type, else a whole-union B-spline) and accepted exactly as a region's fit is: all
vertices within the fit tolerance, facets consistent.

Description length, in units of `beta = log2(1 + D / tau)` bits (`D` the part's diagonal,
`tau` the fit tolerance):

| Term | Cost |
|---|---|
| a face (patch) | `beta` |
| an analytic surface | its parameter count (plane 3, sphere 4, cylinder 5, cone 6, torus 7) |
| a B-spline surface | `max(3 edf, 16)`: its effective degrees of freedom, but at least a bicubic patch, the smallest stored B-spline |
| an unexplained (faceted) region | the mesh itself: `3` per mesh cell of area `h^2` |
| a boundary kept between two patches | `1`; or, where the data shows smooth continuation (`not_supported`) and the two surfaces do not determine the curve, a free curve: `1 + (length / h) log2(1 + h / tau)` |
| residuals within the tolerance | nothing |

Two rules protect what is known:
- **Supported boundaries are never crossed.**
- **An identified analytic face, within `fits.EXACT_FRACTION` (0.1) of the tolerance, is
  evidence of a genuine face.** A union holding one must itself be an identified analytic fit,
  unless the data shows every boundary it crosses to be smooth continuation. So a leftover
  rejoins its exact cylinder, and two pieces of one plane merge, but exact faces are never
  swallowed by a spline.

Unions grow by coordinated merges (the largest reduction first, every union refitted, at most
400 merges, a work budget of its own). The final network is an exact set partition of the
atoms over all candidates (`scipy.optimize.milp`, HiGHS): never worse than the greedy result
nor than the input segmentation, which is always feasible.

## 3. Implementation

| Module | Role |
|---|---|
| `recon/evidence.py` | boundary chains (`boundary_chains`), station fits, chain verdicts (`chain_evidence`) |
| `recon/selection.py` | candidates, coordinated merges, description length, MILP partition (`select_network`) |
| `recon/segment.py` | `SegParams.global_select` runs the selection at the end of `segment` (its own work budget, `select_work`) |
| `recon/regions.py` | `find_regions(..., global_select=...)` |

Tests:
- `tests/reshape/recon/test_evidence.py`: four profiles at three resolutions, and a crease off
  the region boundary.
- `tests/reshape/recon/test_selection.py`: an artificial split and a leftover rejoined, a
  tangent fillet kept.

## 4. Results

### 4.1 Boundary evidence (interim, 2026-12-21)

**Synthetic extrusions,** at three resolutions including a 0.3 × 3 mm anisotropic grid:

| Profile | Verdict | Measured |
|---|---|---|
| plane with a tangent R5 fillet | `supported_g1` | curvature jump 0.200-0.210 (true 0.2) |
| 20 deg crease | `supported_g0` | 19.4 deg |
| smooth cubic | `not_supported` | |
| sine (blade-like curvature variation) | `not_supported` | |

The first version, without one-sided terms beyond `p^2`, left the fillet `unresolved` at
0.5 mm spacing. A circular arc's `x^4 / 8R^3` term, 0.016 mm over a 2 mm strip, spoiled the
break model.

**Real meshes,** each boundary of the production segmentation judged against the ground-truth
faces of its two regions:

- **SimJEB 205 (FE mesh, dense).** Of 288 genuine boundaries, 190 are supported, 66
  unresolved and 7 `not_supported`; of 33 artificial ones, 4 are supported (classifier creases)
  and 29 unresolved.
  - Two changes brought the genuine `not_supported` count from 35 to 7: requiring the smooth
    model to explain the strip within the resolution, and scanning the boundary position over
    ±1.5 spacings. The region boundary of an FE mesh often lies a row or two off the geometric
    one.
  - Most artificial boundaries are short chains (3-11 mm) without enough samples.
- **NASA LPT vane 5 medium.** The blade's boundaries with its end faces fold by 85-87 deg. The
  height chart is not a graph there, hence the rule that steep folds and classifier-confirmed
  creases are creases without the profile test.
- **Coarse CAD tessellations (ABC, Fusion, synthetic coarse).** Planar faces have no interior
  vertices and cylinders only a few rows across, so most stations lack samples and boundaries
  stay `unresolved`. The profile test is a tool for dense meshes; on coarse ones the decision
  rests on exact union fits.

### 4.2 Network selection (interim)

Production segmentation with and without the selection, against the ground truth (redesign
harness metrics), at 0.10 mm (fit tolerance 0.05 mm):

| Case | Regions | Extra | Merged GT faces | Accuracy |
|---|---|---|---|---|
| synth bracket coarse | 20 → 20 | 7 → 7 | 6 → 6 | 0.894 → 0.894 |
| synth block_fillets fine | 10 → 10 | 0 → 0 | 0 → 0 | 1.000 → 1.000 |
| synth aerofoil coarse | 8 → 8 | 4 → 4 | 0 → 0 | 0.984 → 0.984 |
| synth prim_sph_torus coarse | 3 → 3 | 2 → 2 | 0 → 0 | 0.995 → 0.995 |
| ABC 302 fine | 15 → 15 | 1 → 1 | 20 → 20 | 0.583 → 0.583 |
| ABC 2556 fine | 16 → 16 | 1 → 1 | 23 → 23 | 0.783 → 0.783 |
| ABC 2562 coarse | 52 → 52 | 5 → 5 | 34 → 34 | 0.993 → 0.993 |
| Fusion 109857 coarse | 12 → 12 | 2 → 2 | 0 → 0 | 0.959 → 0.959 |
| Fusion 124815 fine | 22 → 22 | 4 → 4 | 0 → 0 | 0.974 → 0.974 |
| SimJEB 205 | 124 → 124 | 47 → 47 | 52 → 52 | 0.767 → 0.767 |
| NASA HPT vane 1 medium | 3 → 3 | 0 → 0 | 0 → 0 | 1.000 → 1.000 |

The selection as it stands changes nothing on these cases, and harms none. Two earlier
versions did harm. On Fusion 109857 coarse they merged genuine faces (accuracy 0.959 → 0.909):
- the residual term charged a loose but accepted plane fit up to 5 900 bits (R3's imbalance
  again), so B-spline unions that fit tighter won;
- an `unresolved` boundary was credited as a free curve;
- a smoothed B-spline cost less than a plane.

The cost model of section 2.2 is the corrected one.

Why nothing improves, per case:
- **Synthetic, coarse primitives.** The extra regions are 2-9 triangle pieces at poles and
  trailing edges. No union through a pole fits, and on coarse meshes those boundaries are
  classifier-confirmed creases (the facets do fold sharply there).
- **SimJEB 205.** Of 71 union fits, none was analytic. 46 B-spline unions were accepted, 38 of
  them spanning several true faces, and the identified-face rule refused 34. The 28
  unexplained regions are transitions no fitter holds, not pieces of their neighbours'
  surfaces.
- **ABC fine.** The dominant error is the opposite one, **under**-segmentation (20 and 23 true
  faces merged into others): regions that need splitting, not merging.

So, on today's segmentation, the limit is candidate generation (splits, blends, pole and edge
fits), not the selection logic. The next priorities address it (section 5).
