# 37. Certified S4: review of the derivations and corrected formulation

This report reviews the research proposal "Certified self-intersection validation of deformed
trimmed NURBS solids" before any of it is implemented. Baseline: report 35.

Status (2026-12-22): S4-A is implemented except for the within-face attribution, and the parts of
S4-B and S4-C listed in section 5. S4-D to S4-H are open. Section 6 has the measured results.

## 1. Claims about the code, checked

| Claim | Finding |
|---|---|
| Separate shared edges are joined by artificial segments (`hullsep._Boundary`) | **Confirmed.** An intersection along such a segment was attributed to the shared boundary. Corrected: each edge is its own polyline |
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

## 4. Order of implementation

1. S4-A: provenance and evidence classes; reference exceptions limited to the contact's own
   region; additive errors no longer count as injectivity.
2. S4-B/C: coefficient bounds, pcurve hulls, the edge and vertex certificates (518, 268, 417,
   then 459 and 345).
3. S4-E, S4-D, S4-F, S4-G, S4-H as in the proposal.

An undecided pair stays `inconclusive` throughout, and stricter exceptions may turn some of
today's passes into findings; those will be reported as such.

## 5. Implemented so far

**Correctness and evidence (S4-A).**
- Separate shared edges are separate polylines (`hullsep._Boundary`).
- A face pair or face with a contact on the reference stays under examination. A contact found on
  the result is inherited only if the same material points (same face parameters) were within
  the clear margin on the reference (`witness.reference_gap`). The sampled fallback does not
  judge such components, since it cannot tell the two apart.
- An additive error `a` in a Lipschitz bound leaves points closer than `a / (1 - L)` unproven. The
  face counts as `exact` only when that is below the touch distance (1e-5 mm), else as
  `estimated`.
- Contact and clearance are told apart. Two non-adjacent faces that are apart by more than the
  touch distance but by less than the clear margin stay `inconclusive`, with that reason
  (`apart_below_margin`).
- The report counts how many adjacent pairs needed the band (`hull_band_used`) and how many the
  not-touching rule (`hull_near_apart`).

**Not touching beside a shared boundary.** Within four bands of what two adjacent faces share, a
patch pair must be apart by more than the touch distance, not by the clear margin: two faces
that meet cannot keep a clearance next to where they do. A real contact there is not separable
and stays open. This is what decides the pairs of section 3.

**Exact angles of analytic faces (S4-B).** The cells of a cylinder, cone, sphere or torus are
halves of rational arcs. The angle at the Bezier parameter `t` of an arc of opening `2h` is
`2 atan(t sin h / (1 - t + t cos h))`. It replaces a measured bound of up to 1 % of the piece, which
kept cells outside the trimmed face (SimJEB 417: 0.06 mm of overhang).

**Edge and corner certificates (`validation.adjcert`, `kernel.trimhull`).** Written and tested on
boxes, a cylinder and synthetic corners, with control-point hulls of the pcurves and derivative
hulls; **not used by the validator yet**: at 20-250 ms each they are too slow for its budgets.
A certificate whose unproven width exceeds four times the boundary mismatch is refused.

## 6. Results so far

The five pairs that report 35 left open, each on its saved result:

| Pair | Report 35 | Now | Patch pairs tested |
|---|---|---|---|
| 518 F123/F134 | open | clear | 18 000 |
| 459 F14/F93 | open after 1 207 000 | clear | 13 000 |
| 417 F16/F41 | open | clear | 31 000 |
| 345 F32/F137 | open after 565 000 | clear | 271 |
| 268 F79/F104 | open after 1 400 000 | clear | 1 715 000 |

Two faces that touch, or cross by 0.0002 mm, again 0.2 mm from their common corner stay undecided
(`test_hullsep`), and so does a gap below the margin between non-adjacent faces.

What remains open is of a different kind: SimJEB 55 has two non-adjacent faces 0.0002 mm apart (a
clearance finding), and SimJEB 248 four faces whose parametrisation nearly folds (the speed of
face 16 drops to 0.0003 while its direction turns by 170 degrees).
