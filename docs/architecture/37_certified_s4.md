# 37. Certified S4: review of the derivations and corrected formulation

This report reviews the research proposal "Certified self-intersection validation of deformed
trimmed NURBS solids" before any of it is implemented. Baseline: report 35.

Status (2026-12-22): sections 5 to 14 describe what is implemented, section 15 the results, and
section 16 what is not proven or not done.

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

Mode 1 has no reference and used to judge its curved faces by the sampled rule alone. It now asks the
same stages first (`exact.settle`): nothing is inherited there, and every near-contact counts. The
sampled rule is asked only when all that is left open is a single face or a pair without a
shared boundary and without a near-contact found. Section 14 has what this showed.

## 5. Correctness and evidence (S4-A)

- Separate shared edges are separate polylines (`sharedband.Boundary`).
- A face pair or face with a contact on the reference stays under examination. What the result may
  inherit from it is decided cell by cell (section 10).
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
| near part | about 1 mm (the relative check's own near band) | the faces do not touch: more than 1e-5 mm apart, within `r` < 0.05 mm of the boundary more than `1e-5 (r / 0.05)^2` mm |
| elsewhere | | the clear margin (1e-3 mm) |

**No pass by exclusion.** Until 1.4 everything within 0.05 mm of a shared edge and 0.1 mm of a shared
vertex was passed. That band passes nothing now. A pair not decided with the tolerance band is
open. Two strips that cross again 0.02 mm from their edge used to be clear and are now reported
(`test_hullcells`).

**Opening from a corner.** Two edges that are tangent where they leave a common corner part as
`r^2 / 2R`: a fillet of radius 6 mm that ends on a flat face is closer than 1e-5 mm to it up to
0.011 mm from the corner. No fixed distance holds there, however exact the model is. The distance
asked for therefore opens with `r^2`, for radii up to 125 mm. At the rim of the narrowest band it is
1e-9 mm, still a positive distance that the hulls have to show: faces that cross or touch
0.002 or 0.02 mm from the corner stay undecided (`test_hullsep`). Before this rule, two exact
39-face solids of ABC 2238 were `inconclusive` for their fillets.

**One cell is enough.** Let every point of cell `A` lie within `band - 1e-5` of the boundary. A point of
the other cell that touches a point of `A` is then within `band`, so every contact of the two cells
is one at the boundary. Requiring both cells inside, as before, costs `L / r` cells on a face whose
parameter lines do not follow the edge.

**Passing and stopping are complements.** A cell within `band - 1e-5` of the boundary is passed. A common
point stops the subdivision only if no cell inside the band can hold it, that is beyond
`band - 1e-5 - sag`. Between the two rules there used to be a gap of twice the sag, where a contact
was neither passed nor reported and the whole work budget was used up (SimJEB 9: a contact
0.0104 mm from the edge, band 0.0113 mm).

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

## 9. Thin walls and the signed gap (S4-E)

**A separating quadric instead of a height difference.** The proposal compares the heights of two sheets
over a common plane. That needs a one-to-one projection of both and its inverse. Two cells can be
told apart without either. For `f(x) = x' M x + b.x + c` and a rational Bezier cell `S = X / w`,

    w^2 f(S) = X' M X + w b.X + c w^2

is a polynomial with known Bernstein coefficients, and those of `w^2` are positive. So `f` on the cell
lies between the least and the largest ratio of the two. If `f <= p` on `A`, `f >= q` on `B` and `q > p`,
the cells are at least `(q - p) / L` apart, `L` being the largest `|grad f|` on the hull of both. The
gradient is affine, so it is largest at a control point. `f` comes from a least-squares fit and is
only a proposal: what is shown rests on the coefficients (`validation/curvedsep.py`).

Two sheets `z = a x^2` and `z = a x^2 + g` need planar cells of size `sqrt(g / a)`. One quadric separates
them whatever their size.

| Wall | Margin | Work, planes only | Work with quadrics |
|---|---|---|---|
| free sheet, 0.003 mm thick | 0.001 mm | 50 000 | 10 000 |
| cylinder shell R = 5, 0.003 mm | 0.001 mm | – | below 500 |
| cylinder shell R = 5, 0.0001 mm | 0.00001 mm | open after 100 000 | below 2 000 |

A wall thinner than the margin, or crossed, is never passed (`test_curvedsep`).

**Collapse.** Whether a wall is turned inside out is not a question of distance: S3 checks that each
solid is closed with its outside out. The inequality `|r + d| >= mu |r|` compares a distance on the
reference with the difference of the displacements. The relative check already uses it in the
form `|d(x) - d(y)| <= delta`, `|r| - delta >= margin`, per pair of Bezier cells
(`validation/localbound.py`, removed with [report 39](39_surface_network.md), section 9: every pair is
now decided on the result itself). The proposal's version multiplies both sides out in one Bernstein
basis of four parameters. It is sharper only where the displacement varies strongly within a
cell and the wall is thin, and those pairs are decided on the result itself by the quadrics. It
was not implemented.

## 10. Contacts of the reference (S4-G)

A morph keeps the parameters of every face, so a cell of a result face, a rectangle in (u, v), is the
same piece of material on the reference. A pair of open cells is an inherited near-contact only if

- both cells are smaller than 0.01 mm,
- the same two cells of the reference are not separated by the distance asked of them, and
- for adjacent faces, both lie beyond the band of the shared boundary there too.

Everything else stays open. Until now one box around *all* open cells was compared with the reference,
so one inherited contact excused every other contact of the same two faces. The proposal's
connected contact components and their continuation from the reference to the result are not
needed for this: the cells carry the correspondence themselves. Compared cell by cell,
inherited contacts also need 40 to 60 times less work.

Face indices are never enough. Where the parameters of a re-imported face are not shown to name the
same points, the face is *loose*: it inherits nothing, and a contact on it is no witness against
the morph either (`test_inherited`).

## 11. The STEP file (S4-G, S4-H)

The verdict of the result is reused for the re-imported shape only if all of this holds:

- same topology (degenerate edges added by the reader are mapped),
- every surface within 1e-7 mm, by an exact bound,
- no edge tolerance grown by more than a quarter of the clear margin, and
- every trimming curve within a quarter of the touch distance (2.5e-6 mm, compared at points).

Pairs that part from a corner by less than 1e-5 mm (section 6) are not covered by these limits. They have to
be clear on the re-imported shape by themselves.

The last condition is new. The STEP reader computes most trimming curves anew, up to 0.02 mm away from
the written ones. Beside a shared edge the faces are only shown not to touch, which does not
survive such a shift. Otherwise the re-imported shape is examined itself.

## 12. Work (S4-H)

- **Two passes.** Every pair first gets 100 000 work units, and only what is still open gets more, up to
  3 million per pair and 15 million per check. Before, a few hopeless pairs used up the budget of
  the rest: SimJEB 55 had 48 open pairs and now has 4.
- **No clock decides.** Budgets count separation tests and cells. The wall clock is a backstop that the
  report names when it is reached. (In fact the clock could be reached first: 60 s per pair. Report 39,
  section 9.8, raised it.)
- **Exact stages before sampling.** The sampled rule and the search for contacts on the reference are
  asked only about what the exact stages leave open. That search used to take up to half of the
  time, mostly for pairs that turned out clear.
- **Cells much thinner than the distance asked** (a quarter of it) are halved along their longest side:
  cutting them across the axis gains nothing.
- **Faces:** the depth of the recursion is counted per rectangle, not for the whole face.
- **All adjacent pairs exactly?** Pairs that the sampled wedge test decides are reported as `estimated`.
  Deciding all of them exactly costs about 0.2 s per pair, about two minutes on a part like SimJEB
  417. That is not the default, and the report keeps the two kinds apart. (Since
  [report 39](39_surface_network.md) all of them are decided exactly, and the sampled test clears nothing.)

## 13. Adversarial tests

| Asked for | Test | Result |
|---|---|---|
| arbitrarily small positive gaps | bowl, sphere at its pole, cylinder at its seam, 1.02e-3 to 1e-9 mm above a plane | clear above the margin, else never clear |
| tangential contacts | the same at gap 0; contact along a whole line | never clear, never "proved" |
| tangential crossings | cubic with a common tangent plane; saddle | never clear |
| small intersection loops | loops of radius 1e-4 and 0.01 mm; a self-crossing loop of 0.01 mm in a 50 mm face | never clear |
| shared-edge local folds | strips that cross again 0.02 mm from their edge | not passed |
| shared-vertex intersections | strips that touch or cross again 0.2, 0.02 and 0.002 mm from their corner | undecided |
| disconnected shared boundaries | cell midway between two shared edges | not at the boundary |
| new intersection on faces already in contact | contact kept at one place, crossing added at another | found |
| periodic seams and collapsed poles | full cylinders, spheres, a pinch inside a face | clear; the pinch undecided |
| trimmed boundaries | loop wholly inside a hole; the hole 0.2 mm smaller; a sickle 0.03 mm wide | clear; intersecting; intersecting |
| STEP reparameterisation | faces without correspondence | nothing inherited, no witness |

They are in `test_s4_adversarial`, `test_inherited`, `test_hullsep`, `test_hullcells`, `test_facesep`,
`test_meeting` and `test_curvedsep` under `tests/reshape/validation`.

## 14. What the exact check found in Mode 1

The solids of the Report 36 benchmark with curved faces (73) were judged again by the exact stages.

| Sampled rule | Exact stages | Solids |
|---|---|---|
| clear | clear | 56 |
| clear | not clear | 12 |
| inconclusive | clear | 2 |
| inconclusive | not clear | 3 |

**Edges that were not where their tolerance said.** Mode 1 builds an edge as a spline through the mesh
vertices, each moved onto both surfaces. It was exact there and unchecked in between. Where the mesh is
coarse for the radius, it left the surfaces: on the NASA vanes the rim of the flat ends ran up to
0.031 mm off the aerofoil at the leading and trailing edges, with a stored tolerance of 0.0016 mm.
OpenCascade measures that at a few points only, so BRepCheck passed it. The aerofoil and the end
face then cross beside their edge, outside its tolerance. The sampled rule did not see it.

`kernel/edgecurve.py` now measures the curve between its points and adds points, each moved onto both
surfaces, until it stays within 1e-4 mm of them.

| Vane | Rim off the aerofoil, before | Now | Exact check, before | Now |
|---|---|---|---|---|
| HPT vane 1, coarse | 0.0314 mm | 0.0001 mm | intersecting | clear |
| HPT vane 1, medium | 0.0029 mm | 0.0001 mm | inconclusive | clear |
| HPT vane 2, coarse | 0.0171 mm | 0.0001 mm | intersecting | clear |

No tolerance is raised for this. Two kinds of edges keep the mesh vertices as their only points:

- *Shallow crossings.* An error `e` of a fit moves the intersection of two surfaces that cross at an angle
  `a` by `e / sin(a)`. Followed exactly, the edges between the two sides of the synthetic aerofoil
  (15 to 50 degrees) moved from 0.07 to 0.19 mm off the true part. Below 60 degrees where one
  surface is a B-spline, or 30 degrees between analytic surfaces, an edge keeps to the mesh
  vertices. Its tolerance band is wider by the same factor (section 6).
- *Faces that fail BRepCheck with exact edges.* Where two edges leave a corner in nearly one direction
  and the four surfaces miss each other there by a micron or two, exact edges can cross within
  that micron (ABC 2238). The solid is then built again with the plain edges of these faces.

**Planar pairs left open.** Two plane polygons closer than the clear margin and the tolerances of their
edges together were undecided. The exact stages know where the faces end and decide most of
them (ABC 2556, Fusion 133389).

**Bores that close.** The trimming curves of a bore's two rims may end 7e-9 rad apart. Such a face
overlaps itself by 3e-8 mm at its seam, less than the smallest tolerance an edge has (1e-7 mm). It was
taken for an open sheet that touches itself, which cost 43 000 work units and stayed undecided. It
now counts as closed and takes 17.

## 15. Results

One campaign at 0.10 mm over all modes, code `37a3322`, on the 199 cases of Report 35 (Mode 1: 114,
Mode 2: 53, Mode 3: 32 SimJEB parts). Each mode ran in two worker processes, and at most two modes at a
time; the last Mode 1 case, NASA LPT vane 5 medium, shared the machine with other work. Data:
`benchmarks/manifests/release_r37.json` (every case against Report 35) and
`benchmarks/manifests/redesign/r37_mode1.jsonl`. Mode 1 also contains the changes of Report 36.

### 15.1 Status

Report 35 → now:

| Status | Mode 1 | Mode 2 | Mode 3 | All |
|---|---|---|---|---|
| Success | 55 → 69 | 47 → 49 | 9 → 15 | 111 → 133 |
| Success with warnings | 4 → 3 | 0 → 0 | 0 → 0 | 4 → 3 |
| Inconclusive | 32 → 4 | 5 → 3 | 16 → 12 | 53 → 19 |
| Not resolvable (the mesh is too coarse to tell) | 12 → 28 | 0 → 0 | 0 → 0 | 12 → 28 |
| Failed, time limits included | 11 → 10 | 1 → 1 | 7 → 5 | 19 → 16 |

- **Mode 1.** Of the 32 inconclusive cases 27 are decided now, one ran into the time limit and four
  stay open. Of the 27, 11 are successes. The other 16 are "not resolvable": their S4 passes, but the
  chord error of their mesh is above 0.10 mm. Complete CAD solids: 70 → 87.
- **Mode 2.** Four aerofoils are recovered. Two cases of `bracket_000` are newly inconclusive (15.4).
- **Mode 3.** Nine parts are recovered. Three successes are now inconclusive (15.4).

### 15.2 Accuracy, apart from validation

| Largest deviation per case | Report 35 | Now | Cases within 0.10 mm |
|---|---|---|---|
| Mode 1, true error, median / 95th percentile | 0.0087 / 0.305 mm | 0.0031 / 0.283 mm | 91 of 105 → 95 of 106 |
| Mode 2, true error, median / 95th percentile | 0.0301 / 0.085 mm | the same | 51 of 52, both |
| Mode 3, Eq. 21, median / 95th percentile | 0.0438 / 0.179 mm | the same | 28 of 31, both |

In Modes 2 and 3 only the validation changed, and no deviation moved by more than 1 µm. So their gains
are decisions, not better shapes.

Of the 104 Mode 1 cases finished in both, 22 came closer to the true part by more than 1 µm and 12 moved
away. The largest losses are ABC 1349 fine (0.021 → 0.192 mm: a solid with some CAD faces in place of a
faceted one; its mesh is too coarse to tell) and the synthetic disk (15.7).

**Successes above 0.10 mm.** Three Mode 1 successes are farther than 0.10 mm from the true part: the
coarse synthetic bracket (0.452 mm on 2 % of the samples), NASA LPT vane 5 coarse (0.248 mm, 11 %) and
SimJEB 205 (0.156 mm, 0.2 %). All three are faceted. A faceted solid is the mesh itself, so its
measured deviation is zero, and the estimate of the mesh's own chord error leaves out edges sharper
than 15 degrees. In Report 35 the bracket was held back by an undecided S4, not by its accuracy, and the
other two ran into the time limit. The estimates are 0.097, 0.076 and 0.033 mm; the sharper edges give up
to 0.69, 0.22 and 0.13 mm. This gap in the accuracy verdict is closed since: the three are
`not_resolvable` ([report 38](38_accuracy_certification.md)). The tables here are from before.

### 15.3 S4 and the STEP file

| | Mode 1 | Mode 2 | Mode 3 |
|---|---|---|---|
| S4 pass | 73 → 102 | 49 → 49 | 17 → 17 |
| S4 inconclusive | 32 → 4 | 3 → 3 | 12 → 12 |
| S4 fail | 0 → 0 | 0 → 0 | 2 → 2 |
| No result to check | 9 → 8 | 1 → 1 | 1 → 1 |
| STEP round trip pass | 105 → 106 | 47 → 49 | 9 → 15 |
| STEP round trip inconclusive | 0 → 0 | 5 → 3 | 14 → 11 |
| STEP round trip fail | 0 → 0 | 0 → 0 | 2 → 0 |
| STEP round trip not run or not reached | 9 → 8 | 1 → 1 | 7 → 6 |

The unchanged totals of Mode 3 hide eight changes: SimJEB 183, 248, 466 and 630 now pass, and
9, 192, 280 and 337 no longer do.

**Recovered.** Mode 3: SimJEB 148 (failed before, when its STEP file was judged without the reference and a
contact of the reference looked like an intersection), 446 (failed before on a face type that the
STEP exchange changes, Report 35, item 8), 166, 290, 479 and 515 (S4 of the STEP file), 183 and
248 (S4), 560 (time for validation). Mode 2:
`aerofoil_000` bending and combined, `aerofoil_002` bending and local bump. Mode 1: 11 cases to
success, among them ABC 920 (both meshes), ABC 1913, and Fusion 117695, 124815 and 133712.

### 15.4 Places that passed before and are not decided now

| Case | Places | What is there | Why Report 35 passed it |
|---|---|---|---|
| SimJEB 280 | 3 | a common point, 0.20 to 0.24 mm from the shared edge | excluded: the reference was undecided at the same place |
| `bracket_000`, bending and combined | 1 each | a common point, 0.03 and 0.29 mm from the shared corner | the same |
| SimJEB 192 | 3 | a common point, 0.015 to 0.20 mm from the shared edge or corner | one as above, two by the band |
| SimJEB 9 (inconclusive in both) | 3 | a common point, 0.012 to 0.028 mm from the shared edge or corner | the band: everything within 0.05 mm of what the faces share was ignored |
| SimJEB 337 | 1 | a shared edge 0.021 mm long that folds back, its ends 0.008 mm apart | the band |

At each common point the two faces are less than 1e-13 mm apart. The points lie within the tolerance of
another edge of one of the faces, so they are not reported as intersections; they are not
passed either. They are the narrow wedges of section 16. The one defect that could be repaired, the
edges of the NASA vanes, has been (section 14).

The four open Mode 1 cases were open in Report 35 as well. In both meshes of ABC 2238 and in Fusion
117695 coarse, faces meet within the tolerance of a corner. In Fusion 117695 it is 0.0005 to 0.0007 mm
past the end of a shared edge. In ABC 2562 coarse, facets of different faces are 0.0003 to 0.0007 mm
apart, less than the clear margin of 0.001 mm.

### 15.5 Certified and estimated decisions

| Mode 3, B-Rep, 31 parts | Report 35 | Now |
|---|---|---|
| Pairs decided exactly (bounds, exact distances, hulls) | 2 311 950 | 2 310 129 |
| Pairs decided up to the tolerance of a shared edge | 2 699 | 2 774 |
| Pairs decided by a sampled estimate | 46 301 | 47 754 |
| Pairs excluded because the reference was undecided | 35 | 0 |
| Pairs open | 1 077 | 1 392 |

- 1 355 of the open pairs are of SimJEB 220, which has proved intersections and stops at its work cap.
  The other 30 parts have 219 → 37.
- **The estimates remain.** 2 % of the pairs of Mode 3 are neighbours that the sampled wedge test
  decides. They are counted as `estimated` in the report of each job. A Mode 3 pass is therefore not
  a certificate for the whole solid.
- **Mode 2** has 5 151 exact and 1 470 estimated pairs; its excluded pairs fell from 2 to 0 and its open
  ones from 11 to 3.
- **Mode 1** has no estimated neighbours. Of 102 passes 101 are exact: 32 by the plane polygons alone and
  69 by the exact stages. One (synthetic cover plate, noisy) rests on the sampled rule for one
  face. In the benchmark of Report 36, 67 of 95 passes were estimates.

### 15.6 Work and time

| Hull tests (units of work) | Report 35 | Now |
|---|---|---|
| Mode 3, B-Rep | 213.8 million | 66.6 million |
| Mode 2, B-Rep | 35.8 million | 0.11 million |
| Mode 2, STEP file | 45.8 million | 0.08 million |

The STEP files of Mode 3 took 39.7 million units for 26 parts; Report 35 had 75.9 million for the 13 it
searched.

| Time per case, median (mean) | Report 35 | Now |
|---|---|---|
| Mode 1, validation | 7.3 s (30.6 s) | 11.9 s (18.9 s) |
| Mode 2, validation | 8.7 s (13.9 s) | 5.3 s (8.4 s) |
| Mode 3, validation | 170 s (185 s) | 123 s (139 s) |
| Mode 1, reconstruction | 8.4 s (23.9 s) | 13.7 s (36.2 s) |
| Mode 3, whole run | 363 s (389 s) | 285 s (326 s) |

- Validation of Mode 1 costs more in the median, because exact tests replace a quick sampled one, and
  less in total: 3 120 s → 1 892 s over the 104 cases finished in both.
- Reconstruction of Mode 1 is slower by half (2 158 s → 3 291 s over the same cases). That is the global
  segmentation of Report 36.
- Three of the seven Mode 1 cases at the 900 s limit (SimJEB 166 and 169, NASA LPT vane 5 medium) had
  finished with `success`. The benchmark's own error measurement ran out of time after
  that. They count as failed here.

### 15.7 A regression found by this campaign, and fixed after it

The synthetic disk (fine and coarse), a complete solid of 26 faces in Reports 35 and 36, came out
faceted. A cylinder between two equal cones has four circles on one torus, as the corners of a
symmetric trapezoid always lie on a circle. The wider facet limit for coarse spheres and tori
(commit `39eaed8`, after the benchmark of Report 36) let that torus through, 4.6 mm off the mesh.
A torus now gets the wide limit only when its circles determine it (Report 36, section 2.4).

Both versions were compared on all meshes: the exact face search on 114, and every use of the changed
limit up to the finished solid on 106. (Of the other eight, one has no valid reference and seven
stopped at 700 s; six of those reach the time limit in the campaign too, the seventh is Fusion 116576
coarse.) Three results change:

| Case | Reports 35 and 36 | Campaign | With the fix |
|---|---|---|---|
| disk, fine | 26 faces, success | 3 051 facets, success | 26 faces, success, true error 0.007 mm |
| disk, coarse | 26 faces, not resolvable | 895 facets, not resolvable | 26 faces, not resolvable, true error 0.007 mm |
| ABC 2562, coarse | faceted, inconclusive | faceted, inconclusive | the same |

ABC 2562 lost two false tori; the original part has none. The limit also decides differently somewhere in
ABC 920 coarse, ABC 1913 fine, the shaft coarse and Fusion 116576 fine. These four and Fusion 116576
coarse, run again, keep their status, faces and true error. The rows of all eight are in
`benchmarks/manifests/redesign/r37c_mode1.jsonl`. With the fix 89 of the 114 cases are complete CAD
solids.

The tables above are of the campaign as it ran, without this fix. One complete solid of Report 35
remains lost, Fusion 116576 fine; [report 38](38_accuracy_certification.md), section 6, has its cause and
repair.

## 16. What is not proven, and limits

- **Narrow wedges are the leading cause of `inconclusive`.** Beside a corner, a third face can be narrower
  than an edge's tolerance. Its two neighbours then have a common point within that tolerance. On
  the reference the same two faces are apart, by 0.00006 to 0.011 mm. Measured on 17 such places
  of six parts (SimJEB 9, 192, 268, 345, 417, 459), the gap on the reference is smaller than the
  reference's own tolerance there in 13, so the reference file does not decide them either. On
  the result the faces do meet (16 to within rounding, one to 2e-7 mm), so none of the 17 is
  passed. A remedy belongs in the morph, not in the check: hold the gap of such faces while fitting.
  The campaign of section 15 adds SimJEB 55, 280 and 518 and two cases of a Mode 2 bracket.
- **Accuracy of faceted results.** In this campaign a faceted solid could count as a success although
  it is more than 0.10 mm from the true part (section 15.2). Fixed in
  [report 38](38_accuracy_certification.md); accuracy against the original stays an estimate.
- **Rounding.** Interval arithmetic is used only to prove crossings (section 8). The separation tests are
  ordinary floating point against margins of 1e-5 mm and more, close to a corner down to 1e-9 mm. At
  coordinates of 1 m, a few hundred operations are off by about 1e-11 mm. That is an estimate of
  the error, not an enclosure.
- **Tangential contacts** are never proved, by their nature; they are reported as numerical. An exact
  algebraic fallback was not added: it could prove a contact of the stored coefficients, which
  are rounded themselves.
- **Trimming curves after STEP** are compared at points, not bounded.
- **Extracted form.** Certificates hold for the Bezier form that OpenCascade extracts from the B-Rep,
  within its edge tolerances.
- **SimJEB 275, face 340:** an edge that really curls back within 0.003 mm on a sliver 0.02 to 0.1 mm
  wide. It stays open.
