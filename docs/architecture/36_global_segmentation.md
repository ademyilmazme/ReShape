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

### 2.3 What identifies a surface (priority 4)

A small residual at the vertices is not enough to say which surface a region is.

- **Exact at the vertices, exact for the facets (`fits.choose`, `meshctx.facets_exact`).**
  Vertices on two circles lie exactly on a cylinder and on the sphere through both circles; the
  facets between them do not. A fit within the exact band (0.1 of the tolerance) must also leave
  the facets within the chord error, bounded by four times the region's own, not by the
  coarsest facet of the part. Otherwise the next type that is exact in both respects is taken.
- **A facet's sagitta.** The older bound, `c^2 kappa / 8`, holds for the midpoints of the edges.
  A point inside the facet lies within `rho = c / sqrt(3)` of the centre of its enclosing circle
  (Jung), so the facet reaches `R - sqrt(R^2 - rho^2)`, `c^2 kappa / 6` to first order. The
  difference never shows at the fit tolerance; at the exact band the older bound refuses true
  spheres, so the correct one is used there.
- **Redundancy.** Three points are always on a plane and four on a sphere. A region counts as an
  identified surface only with more vertices than its surface has parameters, and a piece
  without that is charged as an unknown patch (16 parameters).
- **Blocked prediction (`identify.held_out_error`)** and **rolling-ball blends**
  (`identify.rolling_ball`): a strip between two identified planes, or a plane and a coaxial
  cylinder, is fitted with its radius as the only unknown.

### 2.4 The exact faces of a mesh (priorities 2 and 6, `recon.exactsplit`)

At the fit tolerance a cylinder grows on over the plane tangent to it, no piece stays exact, and
a chain of tangent faces used to become one closed B-spline. `exact_faces` grows at the mesh's
own precision (0.002 of the tolerance, 1e-4 mm; a CAD export is exact to 1e-7) on the whole
mesh, before any grouping: a facet of another face is off by far more, so neither creases nor
smooth groups are needed to stop it. Groups are formed of what is left.

Every region that outgrows what its surface needs is kept, not only the best of each round. A
curved face needs all of:

- three planar facets and more vertices than parameters (12 more first, then 2), because a
  circle passes through any three lines and a cone through any two circles;
- for a sphere or torus, vertices inside it: a strip between two circles lies exactly on a
  sphere whatever it was cut from;
- facets as exact as its vertices, and only whole planar facets;
- a residual below a quarter of the band. A patch of another surface grows until its residual
  fills the band; its type is then chosen again on the grown region;
- an end: the facets beyond its rim are off by ten bands or more. On a dense freeform mesh any
  small patch is within the band of some torus, and there the distance drifts on instead.

Planes come last. The axial strips of a finely meshed cylinder or blade are planar facets too,
so a plane needs 60 % of its rim against curved faces or creases. A mesh whose own planar
facets are not flat to the band (nodes written with few digits) is searched at the wider exact
band, for faces with 40 excess vertices only.

**Rows (`recon.slices`).** A surface swept along a curve is meshed in rows, and a row between two
arcs is exactly a cylinder or a cone. Fusion 116576, a part of 42 faces, was given 215
cylinders this way. A row is a face when it ends at its two arcs: at a crease, at another
face, or beside rows of a quarter of its length or less. It is a slice when it carries on over
both arcs into rows whose axis has turned; slices are given back. Rows about one axis are
given back in chains of five or more, because a tapered shaft is a cylinder, a cone and a
cylinder. A torus passes through any three circles about its axis, so it needs four.

**Borrowed rows.** The rims of a flat ring and the next circle of the fillet beside it are three such circles as
well, exactly on a torus that is not there. On ABC 1913 (fine) it took a flat face and a row of each fillet
around it. A torus of three circles now needs three planar facets of its own, on none of the faces
beside it. Otherwise its rows go to those faces and the ring is judged as a plane. The part's ten
faces are now the right ones: three cylinders, four fillets and three planes. No other case of the
benchmark changes. (Added after the measurements of this report.)

**Symmetric profiles.** Four circles do not determine a torus either when the outer two rows are equal and
the middle one is not. The corners of a symmetric trapezoid always lie on one circle, so a cylinder
between two equal cones is such a case (the synthetic disk). `slices.torus_circles` counts these four as
three, and a torus without four circles that count is held to the mesh's own chord error. An arc
in equal steps keeps its four. (Added after the campaign of Report 37, section 15.7.)

**Flat rings.** A ring of facets between two circles lies exactly on a sphere too, and the sphere,
the simpler type, was tried first and then refused for want of inner vertices. Such patches
are now fitted as a cylinder or cone. The low walls that no seed fell on show as a series of
planar strips between creases, and each series is searched once more.

**Coarse spheres and tori.** The estimate of a facet's chord error from the angles across its edges
is made for strips. For equilateral facets of side `c` on a doubly curved surface it gives
`c² κ / 24`, while the facet's centre is `c² κ / 6` off, four times as much. The test allowed
twice, so it refused correct facets of coarse spheres. Exact spheres and tori with inner
vertices are now judged with the derived factor.

Regions against true faces, and the area share of each region's main true face:

| Case (0.10 mm) | True faces | Report 35 | Now | Purity |
|---|---|---|---|---|
| Fusion 124815 fine / coarse | 18 | 24 / 7 | 18 / 18 | 1.000 / 1.000 |
| Fusion 109857 fine | 10 | 11 | 10 | 1.000 |
| ABC 2238 fine | 39 | 14 | 39 | 0.998 |
| ABC 2556 fine / coarse | 36 | 49 / 14 | 34 / 34 | 0.999 / 1.000 |
| ABC 2562 fine | 81 | 94 | 80 | 0.995 |
| ABC 302 fine | 32 | 41 | 32 | 0.979 |
| NASA HPT vane 1 medium | 3 | 3 | 3 | 1.000 |
| NASA LPT vane 5 medium | 3 | timed out | 3 | 1.000 |

Freeform patches are recognised before anything is fitted: planes, spheres, cylinders and cones
are quadrics, so the ten-column matrix of a patch's vertices is singular on them
(`exactsplit.on_quadric`).

The analytic fits have closed-form Jacobians now (`fits._jacobian`), 2.7 times faster at
identical results.

### 2.5 Boundaries and repair (priorities 5 and 7, `recon.boundary`, `recon.repair`)

The mesh boundary between two regions (the Retopology workspace's `network.Curve`) and the CAD
trimming curve are separate objects. `trim_curve` moves each chain vertex to a common point of
both surfaces. `no_common_point` proves that there is none: with `g = f_A - s f_B`, a point
within `rho` of `p` and within `delta` of both surfaces requires

    |g(p)| <= 2 delta + 2 sin(theta / 2) rho + (K_A + K_B) rho^2 / 2

(`theta`: angle between the normals; `K`: Hessian bounds of the distance functions). A failed
assembly is `incompatible` with such a proof, `numerical` when OpenCascade raised, and
`unresolved` otherwise.

When a region's face cannot be built, `checked_solid` tries, in this order: give the region,
triangle by triangle, to the neighbours whose surfaces hold it (`dissolve`); a B-spline of its
own, its facets held to their own chord error; facets.

An attempt reports every region it cannot build, not only the first, and all of them that do not
touch one another are changed before the next attempt. The points already moved onto the
unchanged surfaces are kept (`tangency.Moved`). On Fusion 116576 this took 4 attempts instead
of 11 and about a tenth of the projections.

**Two networks (`reconstruct`).** The segmentation's network is assembled first. Only when it does
not become a complete solid is the selected network (section 2.2) built as well, from the
regions within the same groups (`segment.group_regions`, `join_groups`), and the more
complete solid is kept. The selection costs as much time again and seldom changes a solid that
is already complete (section 4.4).

## 3. Implementation

| Module | Role |
|---|---|
| `recon/evidence.py` | boundary chains (`boundary_chains`), station fits, chain verdicts (`chain_evidence`) |
| `recon/selection.py` | candidates, coordinated merges, description length, MILP partition (`select_network`) |
| `recon/segment.py` | `group_regions`, then `join_groups`, which runs the selection first when `SegParams.global_select` is set (its own work budget, `select_work`) |
| `recon/slices.py` | rows of swept surfaces |
| `recon/network.py` | the curves and corners of a network of regions, shared with the Retopology workspace |
| `recon/regions.py` | `find_regions(..., select_from=...)`: the selected network from the first one's groups |
| `recon/exactsplit.py` | the exact faces of a mesh, before any grouping (production) |
| `recon/identify.py` | blocked prediction, rolling-ball blends |
| `recon/boundary.py` | trimming curves against mesh boundaries, proven incompatibility |
| `recon/repair.py` | dissolving a region, B-spline replacement |
| `kernel/buildface.py`, `kernel/seam.py` | the faces of the label assembly (section 4.3) |

Tests:
- `tests/reshape/recon/test_evidence.py`: four profiles at three resolutions, and a crease off
  the region boundary.
- `tests/reshape/recon/test_selection.py`: an artificial split and a leftover rejoined, a
  tangent fillet kept.
- `tests/reshape/recon/test_slices.py`: pipes, turned profiles, tapered shafts, flat rings, coarse
  balls, an arc that borders two rows.
- `tests/reshape/kernel/test_attempts.py`: all failing regions reported at once, projections kept
  between attempts.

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

**Correction (2026-12-22).** The first version of this section gave a table "at 0.10 mm". Those
runs used the harness's default tier, 0.05 mm (fit tolerance 0.025 mm). At 0.10 mm:

| Case | Regions | Extra | Merged GT faces | Accuracy |
|---|---|---|---|---|
| ABC 302 fine | 41 → 38 | 9 → 6 | 0 → 0 | 0.980 → 0.986 |
| ABC 302 coarse | 40 → 40 | 8 → 8 | 0 → 0 | 0.976 → 0.975 |
| ABC 2556 fine | 49 → 47 | 17 → 17 | 3 → 3 | 0.918 → 0.919 |
| Fusion 109857 coarse | 12 → 12 | 6 → 5 | 3 → 3 | 0.895 → 0.892 |
| Fusion 124815 fine | 24 → 21 | 6 → 3 | 0 → 0 | 0.955 → 0.973 |
| SimJEB 205 | 81 → 94 | 12 → 13 | 61 → 49 | 0.698 → 0.778 |
| synth cover_plate noisy | 26 → 25 | 0 → 0 | 6 → 7 | 0.946 → 0.944 |
| NASA HPT vane 1 medium, vane 2 coarse | 3 → 3 | 0 → 0 | 0 → 0 | 1.000 → 1.000 |

These are modest gains at about twice the segmentation time (before section 2.4). The harness
now sets the tier explicitly in every script used here.

Notes from the 0.05 mm runs, still valid for the cost model:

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

### 4.3 Why exact segmentations did not become solids

Fusion 117695 was segmented perfectly (19 of 19 faces) and still ended faceted. Tracing such
cases found defects that no segmentation could make up for:

| Defect | Example | Change |
|---|---|---|
| Holes and rounded edges of a thin plate fitted as spheres through their two rims | Fusion 117695: 0.183 mm holes in a 0.27 mm plate | facets must be exact as well (2.3) |
| The wrong side of a face's wires accepted: its area integrates to minus the region's and the check took the absolute value; the solid's fix then made it the complement | ABC 920: 4.2 mm² of a sphere became 217 mm² | the signed area decides (`buildface.encloses`), and a face whose area changes in the solid is reported |
| Sphere faces always about the z axis, a pole inside or next to the region | ABC 302, a dimple on an edge | the axis is placed away from the region, or through its rims (`seam.sphere_axis`, `buildface.rim_axis`) |
| Bands, caps and cone tips rebuilt from their wires by ShapeFix | ABC 920, a drill's tip | made from their parameter range (`buildface.band_face`) |
| The true face refused because a few facets cover 10-25 % less area | 52 facets on a small ball | the face must hold the region's own points (`buildface.holds_region`) |
| Planar faces of two triangles meeting at 45-60 degrees left without a surface | ABC 1496, 2062, 2316 | `segment.planar_faces` |
| A chain of tangent faces taken as one closed B-spline | ABC 2238 (26 faces), Fusion 124815 (12) | section 2.4 |
| Exact planes 0.2 degrees apart turned parallel, up to 0.085 mm off | ABC 2316 | an exact surface moves at most a tenth of the tolerance (`arrangement_snap`) |
| A solid 0.07 mm off the mesh accepted although every fit was exact | Fusion 109857: wrong cells at rounded corners, failing S4 | the arrangement's limit follows from the fits (`check_against_mesh`) |
| One edge that OpenCascade cannot interpolate failed the whole solid | ABC 2562, Fusion 133712 | the failure is that region's (`build.analytic_solid`) |

### 4.4 Targeted sweep

51 cases at 0.10 mm: CAD cases that report 35 left without a complete solid, and controls that
it completed. Each case ran in its own process with a limit of 700 s.

| | Report 35 | Assembly fixes only | With exact faces | The same, selected network first |
|---|---|---|---|---|
| Complete CAD solids | 18 | 23 | 35 | 37 |
| Mixed | 13 | 14 | 4 | 4 |
| Faceted | 20 | 14 | 12 | 8 |
| Timeouts | 0 | 0 | 0 | 2 |
| Total time | – | 3 130 s | 1 825 s | 4 295 s |

This compares development versions on selected cases; it is not a benchmark. The consolidated
Mode 1 run is section 4.5.

### 4.5 Consolidated Mode 1 benchmark

All 114 cases of Report 35's Mode 1 set at 0.10 mm (fit tolerance 0.05 mm), one process per case,
900 s limit (`benchmarks/manifests/redesign/r36_mode1.jsonl`). A solid is *complete* when every
region is a fitted surface. *Not resolvable* means a valid solid whose target lies below what
the mesh can show.

| | Report 35 | Now |
|---|---|---|
| Complete CAD solids | 70 | 89 |
| of these: success or warnings | 57 | 65 |
| of these: analytic faces only | 59 | 78 |
| Mixed (part of the faces are facets) | 13 | 4 |
| Faceted | 22 | 8 |
| No result (time limit or error) | 9 | 13 |
| Status success / warnings | 55 / 4 | 66 / 2 |
| Status not resolvable | 12 | 25 |
| Status inconclusive | 32 | 6 |
| Status failed | 2 | 2 |
| Total time | 13 828 s | 17 447 s |
| Time, cases finished in both | 4 883 s | 5 747 s |
| Peak memory | 4 421 MB | 660 MB |

| Group | Cases | Complete, Report 35 → now | with success |
|---|---|---|---|
| Synthetic | 36 | 31 → 32 | 22 → 22 |
| ABC | 32 | 13 → 25 | 9 → 14 |
| Fusion | 32 | 22 → 28 | 22 → 25 |
| NASA vanes | 8 | 4 → 4 | 4 → 4 |
| FE surface meshes | 6 | 0 → 0 | 0 → 0 |

- **Accuracy.** Over the cases complete in both, the median of the largest true error fell from
  0.0038 mm to below 0.0001 mm. No case got worse by more than 0.02 mm, and no success is over
  0.1 mm.
- **Fragmentation.** The cases complete in both have 719 faces, as before; the originals have 733.
- **Lost.** Fusion 116576 fine: a success in 91 s before (one B-spline and a plane for its 42
  faces), over the time limit now. Two more cases ran into the limit that were not complete
  solids before (ABC 2562 fine, SimJEB 169), and one crashed (synthetic cover plate, noisy).
- **Won, but not faithful.** The coarse ball `prim_sph_torus:0` counts as complete with six cones
  and two spheres; it is one sphere.
- **FE surface meshes** remain without complete solids. The transitions between their faces are
  still not identified as surfaces (section 4.2).

### 4.6 After the benchmark

The benchmark pointed at the changes of sections 2.4 (rows, flat rings, coarse spheres) and 2.5
(all failing regions at once, the second network from the first one's groups). The crash is fixed as well.
The table compares single runs of the affected cases:

| Case | Original faces | Report 35 | Benchmark (4.5) | Now |
|---|---|---|---|---|
| ABC 2562 fine | 81 | faceted, inconclusive, 155 s | over the limit | faceted, success, 399 s |
| SimJEB 169 | 183 | faceted, inconclusive, 443 s | over the limit | faceted, success, 515 s |
| Fusion 116576 fine | 42 | 2 faces, success, 91 s | over the limit | faceted, success, 411 s |
| cover plate, noisy | 32 | faceted, inconclusive, 155 s | crash | mixed (30 of 32 regions), inconclusive, 177 s |
| ball `prim_sph_torus:0` coarse | 1 | faceted | 8 faces | 1 face, 11 s |
| Fusion 124815 fine | 18 | faceted, inconclusive | 18 faces | 18 faces, 30 s |

Eight more cases that the benchmark had complete (ABC 920, 2238 and 2556; Fusion 109857, 117695
and 133712; the synthetic bracket; the NASA vane `hpt_vane1`) keep their faces.

**Fusion 116576 remains the one complete solid that is lost.** The part is an embossed sheet of
20 by 17 mm whose relief is 0.14 mm high. Its solid in report 35 was one height-field B-spline of
79 by 31 spans over the whole relief: within 0.10 mm, but with none of the part's features. The
new network finds the relief's cylinders and tori. What lies between them (61 % of the area, 27
boundaries) has no single surface within the tolerance (0.114 mm where 0.05 mm is allowed), so no
complete solid follows.

*Correction ([report 38](38_accuracy_certification.md), section 6):* this is only the second cause. The
search for exact faces had also used up the work budget, so the 61 % was never fitted. The
whole relief is now fitted as one surface again when no complete solid results otherwise.

The all-mode comparison of Report 37 repeats the whole set with these changes.
