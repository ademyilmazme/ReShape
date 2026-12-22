# 37. Certified S4: review of the derivations and corrected formulation

This report reviews the research proposal "Certified self-intersection validation of deformed
trimmed NURBS solids" before any of it is implemented. Baseline: report 35.

Status (2026-12-22): **review and first correction only.** The certificates of section 3 are a
design; none is implemented yet, and no benchmark case has been recovered by this work.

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

## 3. Order of implementation

1. S4-A: provenance and evidence classes; reference exceptions limited to the contact's own
   region; additive errors no longer count as injectivity.
2. S4-B/C: coefficient bounds, pcurve hulls, the edge and vertex certificates (518, 268, 417,
   then 459 and 345).
3. S4-E, S4-D, S4-F, S4-G, S4-H as in the proposal.

An undecided pair stays `inconclusive` throughout, and stricter exceptions may turn some of
today's passes into findings; those will be reported as such.
