# 37. Certified S4: review of the derivations and corrected formulation

This report reviews the research proposal "Certified self-intersection validation of deformed
trimmed NURBS solids" before any of it is implemented. Baseline: report 35.

Status (2026-12-22): sections 5 to 9 describe what is implemented (S4-A to S4-D, the witnesses of
S4-F and the scheduling part of S4-H). Section 10 lists what is not.

## 1. Claims about the code, checked

| Claim | Finding |
|---|---|
| Separate shared edges are joined by artificial segments (`sharedband.Boundary`) | **Confirmed.** An intersection along such a segment was attributed to the shared boundary. Corrected: each edge is its own polyline |
| A small reference distance excludes the whole face pair | **Confirmed** (`relstages.nonadjacent_stage`: `dr < clear_margin` drops the pair for good; `selfint_rel._morph_check` does the same for faces and adjacent pairs with a reference witness) |
| An unresolved reference region counts as a reference contact | **Confirmed** (`hullsep.hull_stage`, `facesep.face_stage`: both open in overlapping boxes, reference patches below 0.01 mm) |
| `exact_lip` accepts a small additive error as injectivity | **Confirmed** (up to a tenth of the clear margin; `face_stage_early` then reports the face `exact`) |
| Acceptance by an exclusion band | **Confirmed** (0.05 mm at an edge, 0.1 mm at a vertex) |
| The pcurve sag is twice a midpoint deviation, not a bound | **Confirmed** (`bezier._sampled_pcurve`). It selects the patches examined, so an error drops a patch from the test |

## 2. Derivations

**Sound as stated:** the homogeneous difference `P = X_A W_B - X_B W_A` and its hull test; the
clearance inequality with `d W_A W_B`; the squared-distance polynomial; the projected Jacobian
bound `|S(x) - S(y)| >= (1 - q) / |P| |x - y|` on a convex rectangle; the Taylor and
strong-convexity bounds of the signed gap; the parameterised Krawczyk operator; the
non-collapse inequality `|r + d|^2 >= mu^2 |r|^2` and its directional form with a rotation.

**Corrected or completed:**

1. **Coverage (section 6 of the proposal).** The edge certificate speaks about pairs of points of
   two strips `A(s, r)`, `B(t, q)`. That the strips cover the trimmed faces near the edge is a
   separate obligation. It fails at the ends of the edge, where the foot of a face point along
   a transverse direction falls beyond the end. Extending the edge does not help: the two
   faces have no common curve there. Instead the strip's direction is chosen, per interval of
   the edge, no steeper than the face's other edge at the corner; the strip then covers a
   corner of less than 180 degrees without leaving the edge. A larger corner is split into
   sectors, tested by the vertex condition.
2. **Pairs of different intervals.** The tangent enclosure must cover the whole interval between
   `s` and `t`, not each strip's own. Neighbouring intervals are therefore certified jointly;
   distant ones are separated by their hulls.
3. **Toleranced edges.** With a boundary mismatch `eta` the certificate excludes coincidences
   only beyond `|s - t| + r + q <= eta / mu`. The proposal asks for a signed-gap test of the
   rest. For most imported solids no such test can succeed: the two surfaces really do cross
   within the edge's tolerance, and the B-Rep declares the edge there. This region is reported
   as **toleranced boundary** with its measured width, never as a certificate of separation,
   and is accepted only up to the tolerance the edge itself declares. The measured cases show
   why it matters:

   | SimJEB pair | Shared | Edge tolerance | Angle | Band used today |
   |---|---|---|---|---|
   | 518 F123/F134 | edge | 0.0067 mm | 109° | 0.05 mm |
   | 268 F79/F104 | edge | 0.012 mm | 90° | 0.05 mm |
   | 417 F16/F41 | edge | 0.0031 mm | 76° | 0.05 mm |
   | 459 F14/F93, 345 F32/F137 | vertex | – | – | 0.1 mm |

   With such angles `mu` is above 0.5: the unproven region shrinks from the band to about twice
   the edge's own tolerance.
4. **Directions suffice.** The cone test needs only directions: the averages of the derivative
   vectors are non-negative combinations of the Bernstein coefficients of their numerators
   (positive weights), so the denominators drop out. Magnitudes enter only `mu`.
5. **Rounding.** A separating vector may come from any floating-point search; what is certified
   is the sign of its products with every coefficient, evaluated with a running error bound
   (each coefficient's rounding error is at most `gamma_n` times the same expression in
   absolute values). The Bezier poles are OpenCascade's; certificates hold for the extracted
   representation and say so.

## 3. What the open pairs are

The proposal attributes the open adjacent pairs to the permanent zero set along the shared edge.
The recorded positions say otherwise:

| SimJEB pair | Open patches lie | From the shared boundary | Band less its sag |
|---|---|---|---|
| 518 F123/F134 | in a box of 0.003 mm | 0.044-0.047 mm | 0.045 mm |
| 459 F14/F93 | in a box of 0.015 mm | 0.089-0.103 mm | 0.090 mm |
| 345 F32/F137 | in a box of 0.034 mm | 0.089-0.123 mm | 0.090 mm |
| 417 F16/F41 | along 10 mm | 0.031-0.064 mm | 0.045 mm |
| 268 F79/F104 | along 3.7 mm | 0.000-0.039 mm | 0.045 mm |

In the first three the patches start exactly where the band ends. Two faces leave a corner at a
very small angle there, with a narrow third face between them. Their gap is positive but below
the clear margin (0.001 mm) until about 0.1 mm from the corner, so in a ring around it neither
rule applies: the patches are outside the band and not separable by the margin. No subdivision
decides that. The vertex condition does: the two sectors are disjoint, however narrow the
angle, so the faces meet at the corner only.

417 and 268 are different (a strip along the edge, with edge tolerances of 0.003 and 0.012 mm)
and need the edge certificate with its toleranced part.

Reference contacts are few (none in 17 of 31 cases, at most 8 in one, all between adjacent faces),
so judging them by region instead of by face pair is affordable.

## 4. One engine

The hull subdivision that existed before stays the only one. Separate edge and corner certificates
(charts along the edge, tangent cones, vertex sectors) were written and tested first, and then
removed again: they took 20-250 ms each, applied only where a chart exists, and once the
subdivision had a boundary band of the right width (section 6) they decided no pair that it did
not.

## 5. Correctness and evidence (S4-A)

- Separate shared edges are separate polylines (`sharedband.Boundary`).
- A face pair or face with a contact on the reference stays under examination. A contact found on
  the result is inherited only if the same material points (same face parameters) were within
  the clear margin on the reference (`witness.reference_gap`).
- An additive error `a` in a Lipschitz bound leaves points closer than `a / (1 - L)` unproven. The
  face counts as `exact` only when that is below the touch distance (1e-5 mm), else as
  `estimated`.
- Contact and clearance are told apart. Two non-adjacent faces that are apart by more than the
  touch distance but by less than the clear margin stay `inconclusive`, with that reason.

## 6. Beside a shared boundary (S4-B, S4-C)

Two faces that share an edge meet there, so three distances from it matter:

| Part | Width | What is required |
|---|---|---|
| tolerance band | `(eps + 1e-5) / sin(alpha / 2)`, at least 5e-4 mm; `eps` twice the edges' tolerance, `alpha` the smallest angle between the faces | nothing: the B-Rep leaves the positions undefined there |
| near part | about 1 mm (the relative check's own near band) | the faces do not touch (more than 1e-5 mm apart) |
| elsewhere | | the clear margin (1e-3 mm) |

**No pass by exclusion.** Until 1.4 everything within 0.05 mm of a shared edge and 0.1 mm of a shared
vertex was passed. That band passes nothing now. A pair not decided with the tolerance band is
open. Two strips that cross again 0.02 mm from their edge used to be clear and are now reported
(`test_hullcells`).

**One cell is enough.** Let every point of cell `A` lie within `band - 1e-5` of the boundary. A point of
the other cell that touches a point of `A` is then within `band`, so every contact of the two cells
is one at the boundary. Requiring both cells inside, as before, costs `L / r` cells on a face whose
parameter lines do not follow the edge.

**The boundary itself is proven.** OpenCascade's `GCPnts_QuasiUniformDeflection` leaves up to 117 times
the requested sag. The polylines now come from the control points of the edge's Bezier pieces
(`kernel.curvehull`): the distance of the curve from a chord is at most that of its control
points. The same holds for the trimming curves in the parameter plane.

**A cell beside a curved edge.** All control points of the cell lie within `d` of a chord of the
polyline as long as the cell. A curve that turns by `theta < pi` leaves its chord of length `c`
by at most `c / 2 tan(theta / 2)`. The cell is within `d + c / 2 tan(theta / 2) + sag` of the edge.

**Where to cut.** One of the two cells is halved, in one direction: the one whose extent along the best
separating axis is larger, and beside the boundary the one that reaches farther across it.
Halving both cells in both directions, as before, multiplied the open pairs by up to 16 per
round.

**Exact angles.** The cells of a cylinder, cone, sphere or torus are halves of rational arcs. The angle
at the Bezier parameter `t` of an arc of opening `2h` is `2 atan(t sin h / (1 - t + t cos h))`.

## 7. Within one face (S4-D)

The projected-Jacobian test of the proposal holds on a convex rectangle where one projection
serves the whole of it. A closed or strongly curved face has none, so a face is decided by a
recursion over rectangles of its parameters:

- `one(R)`: the face is one-to-one on `R`. Either the test below shows it, or `R` is halved into
  `R1`, `R2`, and `one(R1)`, `one(R2)` and `two(R1, R2)` are shown.
- `two(A, B)`: no point of `A` coincides with one of `B`, except at common parameters. Either
  their hulls are apart by the clear margin, or a rectangle that holds both is one-to-one
  (across a closed seam too), or they have only a pole in common, or one of them is halved.

By induction, a face for which `one` ends is one-to-one. The diagonal of the self-pair, where any
distance is zero, is never subdivided: it is covered by `one`.

**The one-to-one test.** From `p` to `q` in `R`, first along `u`, then along `v`: `S(q) - S(p) = x + y`. Let the
directions of `S_u` over `R` lie in a convex cone `K_u` and those of `S_v` in `K_v`; then `x` lies in `K_u` or
`-K_u` and `y` in `K_v` or `-K_v`, not both zero. If `K_u` meets neither `K_v` nor `-K_v`, then `x + y` is not zero.
The direction of `S_u` is that of `X_u w - X w_u`, whose Bernstein coefficients generate `K_u`, so the
weights drop out. Two sufficient tests:

- *circles*: circular cones about the axes `a_u`, `a_v` with half angles `t_u`, `t_v` below 90 degrees and an
  angle `phi` between the axes with `t_u + t_v < phi < 180 - t_u - t_v`;
- *fans*, for slanted parameter lines: seen along `a_v`, the directions of `S_u` span less than 180
  degrees. With `n` the middle of that fan, `m` the least `n . S_u / |S_u|` and `d` the largest
  `|n . S_v| / |S_v|`, `m cos(t_v) > d` is enough (or the same with `u` and `v` exchanged).

**Poles.** At a pole the whole side of the net is one point and a derivative vanishes. That row of
coefficients is left out: the remaining ones bound the derivative's direction everywhere else.
Two cells that meet in the pole only are told apart by their directions there. A derivative
that vanishes inside a face is not a pole and stays undecided.

**What the model leaves undefined.** Cells inside the tolerance sphere of one of the face's vertices
are not examined further. Two parts of a piece of surface less than 8 clear margins across need to
be apart by more than 1e-5 mm, not by the margin.

This replaced an all-pairs separation of the face's cells (up to 6.6e7 pairs per face).

**Creases inherited from the CAD file.** Many surfaces of the SimJEB reference parts end in a knot span a
micron wide (for example knots -1.8e-5, 0, 1). The morph fits displacements to control points; it
moved the few points that belong to such a strip on their own and folded the strip by up to 150
degrees. `geometry.bspline.without_end_slivers` removes such an end span before the morph: the
neighbouring span's polynomial is continued over it. The change is bounded exactly from the
Bernstein coefficients of the difference of the two rational pieces and accepted up to 1e-6 mm.

## 8. Common points, found and proved (S4-F)

**Finding.** Every sixth round the smallest open cells are searched for a solution of `S_A(u, v) = S_B(s, t)`
by Gauss-Newton steps of least length. A solution inside both trimmed faces and beyond the
tolerance band ends the subdivision: no refinement separates that pair. This clears nothing; a
missed solution costs time only.

**Proving.** One of the four parameters is fixed. With `F = S_A - S_B`, `x` the computed solution, `X` a
box about it, `Y` an approximate inverse of the Jacobian and `J(X)` an enclosure of it over the box,

    K = x - Y F(x) + (I - Y J(X)) (X - x)  inside  X

proves exactly one solution in `X` (Krawczyk). `J(X)` comes from the Bernstein coefficients of the
patches restricted to the box; every term is widened by a bound of its rounding error. The
condition also shows that the normals are not parallel: the surfaces cross.

- Crossings down to 0.05 degrees are proved (`test_meeting`).
- A tangential contact cannot be proved this way, by its nature: 1e-16 mm opens it. Domes that touch
  a plane, or miss it by 1e-9 to 1e-15 mm, are never "proved"; the report calls them `numerical`.
- Between the tolerance band and the old 0.05 mm band only a proved crossing is a witness.

**Common points on another edge.** Next to a corner, two nearly tangent faces can cross within the
tolerance of a third face's edge (SimJEB 192 F35/F36, 345 F52/F112 and F67/F128: angles of 0.6 to 1.6
degrees). The model does not say whether that point belongs to the face. Such a pair is neither
clear nor a witness: it stays `inconclusive`, and the report names the edge and its tolerance.

## 9. Results so far

The five pairs that report 35 left open, each on its saved result, are clear: 518 F123/F134,
459 F14/F93, 417 F16/F41, 345 F32/F137 and 268 F79/F104.

Within-face test, all faces of the saved results:

| Case | Faces | Open before | Open now | Time |
|---|---|---|---|---|
| 248 | 56 | 4 | 0 | 2 s |
| 459 | 118 | 0 | 0 | 4 s |
| 345 | 419 | 0 | 0 | 10 s |
| 275 | 381 | 6 | 1 | 18 s |

The open face of 275 (F340) has an edge that really curls back within 0.003 mm.

SimJEB 248 and 183, `inconclusive` in report 35, now succeed end to end. 473 fails, as it should:
its faces cross.

## 10. Not done, and limits

- Rounding is bounded explicitly in section 8 only. The separation tests use margins (1e-5 mm and
  more) that exceed the rounding error of their few hundred operations at part sizes of metres by
  several orders of magnitude, but they are not evaluated with interval arithmetic.
- Certificates hold for the Bezier form that OpenCascade extracts from the B-Rep, within its edge
  tolerances.
- S4-E, S4-G and the reuse of certificates for the STEP file (S4-H) follow.
