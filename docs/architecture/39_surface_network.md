# 39. One surface network: compatible faces before the B-Rep is built

This report covers the third large mathematical change after the global segmentation (report 36) and the
certified self-intersection check (report 37): faces, edges and vertices are made to fit each other
*before* OpenCascade gets them, and what it then stores is read back and proved. It reviews the research
proposal "Globally constrained surface fitting and watertight B-Rep assembly", describes what is
implemented, and gives the results at 0.10 mm.

Sections 1 to 11 describe what is implemented, section 12 the tests and the review, section 13 the results,
section 14 what is not proven or not done.

## 1. The idea in one page

A boundary representation holds each edge three times: as a curve in space and as a curve in the
parameter plane of each of its two faces. OpenCascade accepts a difference between them and writes it
down as the edge's *tolerance*. Until now ReShape computed good faces one by one, handed them over, and
let the kernel's update average edges, move vertices and raise tolerances until the solid closed. That
was a second approximation problem with its own goal, and nobody checked its result against the first.

Now there are three separate steps:

1. **Prediction.** The existing algorithms (Gaun's morph, the surface fits of Mode 1) give a candidate:
   vertices, edge curves, faces.
2. **Constrained solution.** One shared *skeleton* of vertices and edge curves is fixed. Every face must
   follow it within a stated budget. One that does not is corrected by a small change. All faces are then
   led through their corners (section 4.5). That changes most of them a little, few by more than 0.01 mm,
   and the run report lists those.
3. **Realization.** The solved geometry is stored as it is and read back. The distance of every edge from
   both faces is *proved* along its whole length, and that is the tolerance the edge states. This step
   solves nothing.

Error budgets at the target of 0.10 mm: 0.050 mm for a surface against its data (0.075 mm for a single node, if
an edge cannot be followed otherwise), 0.025 mm for an edge, so 0.0125 mm for each of its two faces.

## 2. Review of the proposal

**Sound as stated:** the error identity `T1 - C1 = b + (dT - dC) - a` (section 1.3 of the proposal); the
lower bound of half the distance of the two traces; the composition degree `r (p + q)` of a trimming
curve in a surface; the constraint order (identities, inequalities, continuity, preferences); the
rolling-ball relations of fillets; the offset roots `sqrt(2 R d - d^2)`.

**Gaps closed before or during the implementation:**

| Point | What was missing | What is done |
|---|---|---|
| Exact equality of shared traces | On the nets at hand a free face has 4 to 30 poles on its boundary. Joint exact equality moves the surfaces by 0.1 to 0.55 mm | Equality only for shared vertices and edge curves; faces within a proved budget |
| Rank of the boundary equations | A face can have full column rank on its boundary and still miss it by 0.002 to 0.3 mm. Rank alone does not say whether poles are missing | A lower bound of the largest violation over *all* choices of the poles (dual weights). Above 1, only more poles help |
| Finite rows | A bound at samples proves nothing between them | Certificate over the whole span (section 6) |
| Trimming curves on analytic faces | Circles in OpenCascade's angle parameters are not rational: the composition has no Bernstein form | Taylor form with a remainder bound for sine and cosine |
| Conditioning of a Bernstein form of degree 21 and more | Coefficients of 1e6 for values of 1e-3 | Values at Chebyshev points and the bound of Ehlich and Zeller |
| Snapping onto two nearly tangent surfaces | The exact intersection moves by `sqrt(2 R d)`: 0.7 mm for 0.05 mm at R = 5 mm, and it has two branches | The least move that brings the point close enough (section 4.1) |
| Budgets where two edges meet tangentially | A constant budget is wider than the gap between the edges; the faces cross | Budget = 0.2 of the distance to the next edge; at corners judged by the solved edges (section 4.5) |
| Differences the reference file already has | Not covered by the budget of the morph | Measured first, closed where the file's own statements allow it (section 5), otherwise carried along and reported |
| Second-order cone solver | None is in the environment | Weighted least squares. Modes 2 and 3 take the first small change that meets every budget. Mode 1 then asks for the least one, proved within 10 % where the bound closes |

**Not taken over:** solving all faces of a part at once. With the skeleton fixed the faces are independent,
and local corrections suffice for all but a few faces at cusps and very narrow strips (section 14).

## 3. Where consistency is lost (P0)

`kernel/consistency.py` and `surfnet/diagnose.py` describe every stage by its topology (open edges, edges of more
than two faces, corners that touch at a point), by what the kernel's check says of its loops and curves, and by the
largest tolerances it states. For the file and for its B-spline copy the distance of every edge from its faces is
measured as well, at points of every piece of its curves. An edge that is farther off than 0.025 mm and than it
states is a finding; one of the file is resolved when the copy has closed the gap. The first stage with an open
finding is reported with its kind: *fitting*, *trimming*, *topology* or *realization*.

The four cases of the proposal, and what turned out to be wrong:

| SimJEB | Report 37 | First stage with a defect | Cause |
|---|---|---|---|
| 220 | failed (S4, S6) | conversion; then prediction | OpenCascade's own B-spline copy of the reference was invalid before the morph; a plate with many holes needs its own poles at every hole |
| 270 | failed (S1) | conversion | The same: three wires of the copy did not close |
| 473 | failed (S4, S6) | reference | Edges of the file lie up to 0.87 mm from a face (11 places above 0.025 mm). They state 0.004 to 0.12 mm, so the file does not say so. The copy closes all of them |
| 630 | failed (S2, S3) | reference | One edge is stored twice, so two faces have a free edge |

So in none of the four cases was the morph's prediction the first thing that went wrong.

Mode 1 and the Retopology workspace have the same section in their report (`network_consistency`), with the
steps of an assembly as its stages: the fits, the shared corners, the faces, the solid, the correction. The findings
are about the solid that is delivered, one per region: its last state. A finding names its region and, where there is
one, the neighbour whose surface has no curve in common with it. A region that never had a surface is named with the
reason. What was not measured is left out. The Retopology panel shows the first six open ones and how many more there
are, whether the solid crosses itself and which regions cross, and whether separate corners touch at a point. The same
is written beside an exported STEP file. That file is read back and compared with the solid, and the panel says whether
it is the same.

What a file cannot give is said at the import: an open shell (`REFERENCE.OPEN_SHELL`), edges with more than two
faces (`REFERENCE.NON_MANIFOLD_EDGE`), an edge stored twice, which is joined (`REFERENCE.EDGES_JOINED`).

## 4. The network of a morph (P1, P2; Modes 2 and 3)

`morph/network.py` and the package `surfnet`: `clearance`, `joint`, `skeleton`, `tips`, `correction`,
`bounded`, `corners`, `tangent`.

### 4.1 Skeleton

**Faces that stay analytic come first.** Planes, cylinders, cones, spheres and tori that meet are refitted
*together*:

    min  sum_f D_f' H_f D_f  +  sum_c w_c min_x ( |x - x_c|^2 / k_c^2 + sum_i (r_ci(x) / e_c)^2 )

`D_f` is the change of the parameters of face `f` since its own fit, `H_f` the normal matrix of that fit, `x_c` a
point the faces `i` have in common, `r_ci` its distance from them. Each face moves only as far as its own
nodes cannot tell the difference. Faces that touch are also asked for a common normal. Faces that no chain of
contacts links are solved apart: the 2413 analytic faces of SimJEB 394 are 364 groups. A face that still leaves
its edges by more than 0.025 mm becomes a free face, before anything is built.

**Sizes the nodes do not show stay.** A narrow strip of a cylinder fits many radii. Where a free fit changes a
size by more than 2 %, or the problem is badly conditioned, the size of the reference is kept unless the nodes
clearly show another. (Before: a radius of 1.27 mm became 0.30, a torus 5.29/0.71 became 5.63/0.50.)

**Vertices and edges** are moved onto the analytic faces they bound, by the least move that is accurate
enough: `min sum d_i^2 / mu + |x - x0|^2` with the largest `mu` that brings the point within its
target. An edge must not jump between the two branches of a shallow intersection. Where the faces cross at a
clear angle the point is put on them exactly. A point that nothing brings near enough within 0.05 mm of its prediction
goes 0.05 mm on its way. Where an end of an edge misses its analytic faces by more than 0.005 mm, that fades out within
12 mm, so that the rest of the edge stays on them.

**Small features** are not distorted: the two ends of an edge move apart by at most 2 % of its length.

### 4.2 Faces

Each free face is solved with the skeleton as its boundary, then with its nodes. Up to now it was solved
against the edges *as predicted*, which can lie 0.02 mm beside a neighbour that stays analytic. Poles
only 0.05 mm apart turned that into kinks of 8 degrees along a whole fillet (section 4.4).

### 4.3 Correction

A face that leaves its budget somewhere is corrected (`conform`): a small change, measured at its
nodes and by the differences of neighbouring poles, with every boundary point within its budget. The least change would
cost a morph little time, but it stops at the very edge of the budgets and leaves larger kinks at smooth edges.

- **Is it possible at all?** For any weights `l >= 0` with sum 1, `min sum l_i v_i^2 <= min max v_i^2`,
  where `v_i` is the distance of point `i` in units of its budget. A value above 1 proves that no poles
  of this net can do it. The same weights bound the cost of any solution from below. If that bound says that
  neighbouring poles would have to pass each other all over the face, the net is given up at once.
- **Which poles to add.** Where the correction does not succeed the net is refined, in the direction that removes
  most violation per added pole, and only where the violation is. Before a face of a morph is given up, one or two nets
  of about the largest allowed size are tried, with their knots where the edges have most points.
- **Protection.** No node is moved beyond 1.5 times its tolerance, or its distance from the prediction if that is
  larger. A correction that folds the face more than the prediction is refused: normals turned by more than 60 degrees
  beyond the turn of the whole face, or a strip that loses more than 99 % of its area. This is looked at along the
  edges, at the nodes and at one place in every knot cell inside the face (of 219 folds in 700 random corrections two
  stay hidden from it).
- **Outcome by name:** `within`, `corrected`, `net_limit` (proved impossible on each of the largest nets tried),
  `data_conflict` (a node and an edge contradict each other; asked before the net is blamed), `fold`, `not_converged`. The numbers beside
  the name describe the face that is delivered, after the steps at its corners.
- **Its trimming curves.** All this asks a face to have its edges at the parameters they have in the reference. That is
  more than is needed: an edge may lie elsewhere on the face. For a corrected face that still misses a budget, the points
  of its edges are projected onto the solved surface and the trimming curve is laid through the feet, if that brings it
  at least 20 % closer, stays inside the surface and leaves the loop closed (`kernel/settle.solved_trims`). SimJEB 268:
  three curves, the largest tolerance of the part 0.0322 -> 0.0228 mm; 473: 22 curves of one face, 0.0134 -> 0.0060 mm.

### 4.4 Smooth edges

An edge that is smooth in the reference should be smooth in the result. Three causes of kinks were found
and removed:

1. **All or nothing.** A tangent correction that would move any pole by more than 0.05 mm was dropped
   as a whole. Edges of 48 to 65 mm kept kinks of 14 to 22 degrees. Now it is solved with its moves
   limited, in several sweeps over all faces.
2. **Faces solved against edges that moved later** (section 4.2).
3. **Close poles that share a misfit unevenly.** What a net cannot follow is spread over its poles. A
   difference of 0.004 mm between two of them 0.05 mm apart is a kink of 5 degrees. Moves of close poles
   against each other now cost as much as the kink they make.

The final benchmark (section 13), on the 31 SimJEB parts with a result in Report 37 and now, at the 10 004 edges that are
smooth in the reference:

| Kinks at smooth edges | Report 37 | Now |
|---|---|---|
| Largest | 178.2 degrees | 12.8 degrees |
| Sum over all edges | 6378 degrees | 3162 degrees |
| Edges above 1 degree | 1170 | 655 |
| Edges above 5 degrees | 120 | 19 |

Not every part gained. The largest kink grew in SimJEB 459 (2.8 to 12.8 degrees), 518 (4.9 to 8.0), 148 (6.8 to 7.7), 290
(3.8 to 4.2) and 121 (0.65 to 0.85). SimJEB 220 has more edges above one degree than before (255 to 338).

Exact tangency is not imposed as a constraint, and curvature continuity is not asked for. A kink of more than
one degree at a smooth edge is reported (`MORPH.SMOOTH_EDGE_KINKED`).

### 4.5 Corners and tips of narrow faces

Most face pairs that the self-intersection check of report 37 could not decide met at a corner. There the
distance between two edges, and so the room for errors, goes to zero. Five causes were found:

| Where | What went wrong | What is done |
|---|---|---|
| Tip of a narrow face: two edges leave a corner in one direction and part like `s^2` | The two solved edges came closer than in the reference, or crossed | `tips.py` moves both apart, by 0.0003 mm at most in all cases measured |
| The faces at such a tip | The budget was wider than the tip | Corner budgets: 0.2 of the width between the *solved* edges, down to 1e-6 mm. A face that cannot meet all of them gives up the corner with the largest dual weight |
| A narrow analytic face that ends between two walls crossing at an angle | All three tangent planes contain one line in the reference. Refitted one by one they lose it (1e-4 to 2e-3 rad), and the edges cross again 0.006 to 0.012 mm from the corner | The volume spanned by the three normals is one more condition of the joint fit |
| An obtuse corner at the end of an edge of two faces | Two faces that miss the corner by 0.004 mm go on crossing past the end of their edge | `corners.py` leads every free face exactly through its corners, as far as that does no harm |
| A corner of two nearly coplanar faces | The vertex was placed within 2e-5 mm of both, as much as the gap between them | Within 0.08 of its corner budget |

"No harm" means: no pole moves by more than 0.0125 mm, no edge is missed by more than before and than its budget, no
face turns by more than 0.05 degrees along a smooth edge or 1 degree along another. It is judged at every point of the
edges, also when a face is given the direction of its edge at a tip. A finer net is not taken for a corner if it moves
the face by more than 0.05 mm between its nodes (SimJEB 345, one face: 0.14 mm). What a face misses its edge by in the
reference is turned with the part at a corner, but not stretched.

Corners of the 15 largest stored parts but SimJEB 394 that a face meets exactly, in part or not: 3019, 45 and 0 before
this step, 2979, 43 and 1 after it, with 41 fewer free faces.

## 5. The reference model (P4, P5; Modes 2 and 3)

The morph works on a B-spline copy of the reference. Two sources of error sat there, before the morph
had moved anything.

### 5.1 The copy

OpenCascade's converter (`BRepBuilderAPI_NurbsConvert`) keeps every trimming curve as it is, although the
parameters of a B-spline circle are not angles. On ordinary CAD files (at most 80 faces each):

| Set | Files | Copied and valid | Skipped (more than 80 faces, or no solid) | Refused | Crashed |
|---|---|---|---|---|---|
| ABC | 300 | 171 | 129 | 0 | 0 |
| Fusion 360 Gallery | 300 | 295 | 4 | 1 | 0 |
| SimJEB | 38 | 36 | 0 | 2 | 0 |

With OpenCascade's converter, as ReShape 1.4 had it before, 171 ABC files were tried: 3 crashed, 6 were refused, and of
the 162 copies 43 had edges more than 0.0125 mm off, up to 53 mm. The table is from 23 December. The Fusion file that was
refused (32074) has been repaired since. The two SimJEB files are broken (section 5.2). In one ABC file (9080) two
outlines of a face touch at a point; the copy is as invalid as the file.

`kernel/exactcopy.py`, `kernel/convert.py` and `surfnet/exact.py` now make the copy. Surfaces, edges and
trimming curves of analytic faces are converted *exactly*, with the closed form of the parameter map
(`tan((a - m) / 2) / tan(h / 2)` on a span of half-width `h`; `tanh` for hyperbolas). Closed faces are cut at
their own seam, at any angle. Offset surfaces are interpolated in their own parameters to 1e-6 mm; only
the cells that miss this are halved, up to 250 000 nodes. An edge that runs over the seam of its own closed curve gets
this curve from its start on. A face or edge whose copy stays more than 0.001 mm off is
named in a warning (`REFERENCE.INEXACT_COPY`). Nothing is projected, except a trimming curve that the file does not
have, or one that lies more than twice as far from its edge as the file states (ten edges of SimJEB 473, up to 0.86 mm off).

### 5.2 Loose edges of the file

Many CAD files state edge tolerances of 0.05 to 0.9 mm. Most of such a gap is a trimming curve that runs
out of step with its edge, or an edge that lies beside both faces. `kernel/settle.py` closes it on the copy:

- Where the two trimming curves agree with each other and only the stored edge is off (377 of the 660 loose
  edges of SimJEB 466), the edge takes their common line, by at most twice the tolerance the file states (0.002 mm where
  that is more).
- Elsewhere the edge moves onto both faces, by at most the stated tolerance (0.001 mm where less is stated), and never
  where it would have to jump. An end follows its vertex, whose tolerance can be larger.
- Trimming loops stay closed: all curves of a face that end at one vertex go on ending at one point.
- An edge that does not come at least 20 % closer is left as it is.

Largest proved gap of the file, and what is left on the copy:

| SimJEB | File (mm) | Copy (mm) |
|---|---|---|
| 473 | 0.8732 | 0.0041 |
| 459 | 0.2958 | 0.0043 |
| 466 | 0.2068 | 0.0492 |
| 630 | 0.1972 | 0.0229 |
| 248 | 0.1967 | 0.0081 |
| 121 | 0.1917 | 0.0179 |
| 348 | 0.1830 | 0.0258 |
| 169 | 0.1664 | 0.0450 |
| 417 | 0.1467 | 0.0101 |
| 268 | 0.1233 | 0.0324 |
| 183 | 0.1015 | 0.0239 |
| 9 | 0.0501 | 0.0158 |
| 270 | 0.0300 | 0.0054 |

What stays open is reported (`REFERENCE.LOOSE_EDGES`), with the number of edges that stay more than 0.0125 mm from a
face and the largest distance, also where nothing could be moved. It is carried along and not blamed on the morph.

**Broken files.** SimJEB 259 and 316 contain faces without area and without trimming curves. They are
refused by name.

## 6. Proof along the whole edge (P5)

`surfnet/span.py`, `kernel/certify.py`, `kernel/stated.py`.

OpenCascade compares an edge with its face at 23 points and stores the largest value. SimJEB 9, reference
edge E1438: stated 0.00088 mm, proved 0.0208 mm.

Between two knots `r(t) = S(q(t)) - C(t)` is a quotient of polynomials whose degree `N` is known. From `M`
Chebyshev values of a polynomial of degree at most `N`, its maximum is at most `c = 1 / cos(pi N / (2 M))`
times the largest value (Ehlich and Zeller); three samples per degree give `c = 1.15`. For a quotient the
bound is

    b = max_k ((1 + c) |R_k| + (c - 1) max |R|) / ((1 + c) D_k - (c - 1) max D)

which is at most 0.9 % too large on real edges; the simple form `c max |R| / min D` was up to 10.5 % too
large. Sine and cosine of a trimming curve on an analytic face are replaced by their Taylor polynomials,
with the remainder added. An allowance for rounding is added, too; this is not interval arithmetic.

Each edge use gets one of four words: `within` and `exceeds` (both proved), `unresolved` (the work limit
ended first), `estimated` (no polynomial form, or a trimming curve that runs too far past the knots of its surface to
continue it). An estimate is never counted as a proof.

**Tolerances.** On the copy of the reference and in Mode 1 the edges state the proved distance, vertices the ball that
holds the ends of their edges. A tolerance goes down as well as up, which OpenCascade never does by itself (one edge of
ABC 2062 stated 0.283 mm during the development, long after it had been corrected to 0.02 mm). The edges of a
morphed solid state the largest of 23 to 257 samples and 2 % more; the proof after the STEP round trip does not rest on them. No tolerance is raised to close anything.

**What it means for the result.** The verdict `shared_boundary` is about the solid read back from the STEP file. An edge
that is shown to lie farther than the target from one of its faces makes the result a *success with warnings*
(`VALIDATION.SHARED_BOUNDARY_GAP`), and so does an edge for which it could not be shown
(`VALIDATION.SHARED_BOUNDARY_UNPROVEN`). Neither is a plain success. A gap that ReShape has made is worse: its edge
states the distance as its tolerance, and criterion S6 fails above the target.

## 7. Realization and STEP (P5)

`kernel/realize.py`, `kernel/update.py`. `update_geometry` only stores. Then everything is read back and
compared with the arrays that were asked for: poles, weights, knots, frames, trimming curves. A deviation
is an error of its own (stage `realization`). `kernel/preflight.py` joins edges that the reference stores twice
(SimJEB 630), before the copy is made; every solid keeps all its shells, cavities included, and a part of several bodies
keeps them all.

The STEP file is written, read again and compared. What the reader does to a sound file, measured on SimJEB
results: surfaces and edge curves come back within 5e-8 mm. But the file declares an uncertainty of 0.02 mm, and the
reader takes everything within it as equal: it re-parametrises trimming curves, moves a few sideways by up to
0.0105 mm, stops some up to 0.017 mm short of their corner, and states edge tolerances that are smaller than the true
distance at 9 to 40 % of the uses. So:

- the self-intersection check of the re-read shape is done with its *proved* tolerances;
- faces that came back unchanged keep what was shown of them on the written shape (64 to 98 % of the faces);
  everything else is examined again;
- every face is compared with the one written, and the largest distance of the two surfaces is bounded. The reader may
  number the faces anew (40 of the 109 Mode 1 results of report 37), so a face is found by the middles of its edges. A
  STEP file cannot say a left-handed frame, so the comparison does not ask for equal parameters. Before, a face 0.44 mm
  off had passed.

## 8. Mode 1 and Retopology on the same network (P1, P3, P4)

The analytic assembly of Mode 1 already intersects its surfaces. The new parts concern what was left:
surfaces that belong together but were fitted one by one, freeform faces, tangent faces, and the choice between
candidates.

**Analytic surfaces are adjusted together first** (`recon/harmonize.py`, with the joint fit of section 4.1). Two surfaces
that the mesh shows as tangent have to touch along a line, which is the rolling-ball condition of a fillet, and four or
more that share a corner have to pass through one point. A surface keeps its kind and moves only as far as the noise of
its own vertices leaves open (99.9 % confidence). A condition that the data contradicts is given up and reported.
Before, a fillet stood 0.044 mm off its face, and four planes had four different corner points.

**Turned parts get one axis** (`kernel/arrangement_snap.py`). Surfaces of nearly one direction, with axes nearly on one
line, are given one direction and one line: the least squares of all their points, with every surface's place along the
axis, its radii and its angle free. It used to be the mean of their axes. But a chamfer 1.7 mm wide hardly knows its own:
on a noisy flange it was 0.037 mm beside the part's, and the mean moved the axis of all the others with it.

### 8.1 Freeform faces follow the mesh's own edges

The vertices of an exact mesh lie on the edges of the part. The intersection of two fitted surfaces is a worse
edge than a curve through these vertices (aerofoil: 0.068 mm against 0.00000). So the skeleton of a solid
with freeform faces is taken from the mesh: corners and edge points are mesh vertices, moved onto the
*analytic* faces only. `recon/follow.py` then corrects the freeform surfaces by the least change that meets the
edges (the correction of section 4.3, with a lower bound that ends it within 10 % of the optimum), and
rebuilds the solid on the same corners and edges. The new solid replaces the old one only if every check
passes and the largest proved gap is not larger.

| Mode 1 | Largest proved gap, before (mm) | after | Share of the edges above 0.0125 mm, before | after |
|---|---|---|---|---|
| aerofoil, fine | 0.0881 | 0.0125 | 6.44 % | 0 |
| aerofoil, noisy | 0.0937 | 0.0126 | 7.8 % | 0.05 % |
| Fusion 133389, coarse | 0.039 | 0.0001 | | |
| bracket, noisy | 0.026 | 0.011 | | |

### 8.2 Most freeform faces are swept profiles

A free B-spline fitted to a coarse mesh waves between long triangles, whatever its net: 0.2 to 1.3 mm on a
turned face whose vertices are exact to 0.0002 mm. More poles do not help. What helps is what the part's
designer did: a profile turned about an axis or moved along a line. Counted over the parts with at most 400
faces:

| Set | Parts | B-spline faces | of these: extrusion | revolution | plane, cylinder ... | free |
|---|---|---|---|---|---|---|
| ABC | 300 | 1905 | 226 | 169 | 57 | 1453 |
| Fusion | 300 | 225 | 195 | 8 | 0 | 22 |
| SimJEB | 40 | 2698 | 572 | 509 | 180 | 1437 |

`recon/swept.py` and `recon/profiles.py` find the axis or direction from the facets' normals and fit only
the profile. A swept surface is accepted only if all vertices lie on it to 1e-3 mm, so never on a noisy mesh.
`recon/sweptjoin.py` joins the dozen small cylinders, spheres and planes that the segmentation makes of a
coarse bent wall, if one swept surface holds them all and its profile is shown to be smooth. A flat wall or a conical
ring that meets such a face at a kink below 45 degrees stays a face of its own: the chord error a swept face is allowed
comes from the narrower facet at each edge, and the bulges of the profile over its facets may not jump by more than a
factor of two. Before, walls were taken in with errors of up to 1.38 mm. None of 325 true swept faces of ABC and Fusion
parts is lost by it.

Example: ABC 2562, coarse, had 2571 faces, most of them facets, and 15 % of its samples were off the target. It is now a
solid of 47 faces, 0.035 mm from the part at most.

### 8.3 Where surfaces touch

- **Tangent surfaces have no intersection to speak of.** Along the contact their distance does not change, so
  a search for the nearest common point slides. Between two fillets of radius 0.17 mm (Fusion 116576)
  points moved by up to 0.18 mm along the contact, and outlines crossed. The search now moves only in
  directions in which the distance bends (`kernel/tangency.py`): at most 1e-4 mm of sliding for errors of
  1e-5 mm.
- **The edge of a contact is where the distance is least.** Whether a mesh vertex beside it stays used to be decided
  point by point: of two vertices 0.0055 mm beside the contact of a 3 mm fillet one stayed and one moved, and the curve
  through them swung out by 3 mm. Now one bound decides, from the difference of the curvatures: a vertex stays only if
  errors of the fits can explain where it lies.
- **Nearly parallel is not touching.** Along a contact the distance bends in one direction only. Where it bends in both,
  the surfaces cross, however flat: a straight fillet and one of the same radius round a corner do so at 0 to 1.8 degrees
  (ABC 302). Their points stay on the crossing.
- **Who places a corner.** A B-spline that touches its neighbours tangentially cannot say where a corner is.
  If all surfaces together would move a corner by more than three times their distance from it, the analytic
  ones place it, or the mesh.
- **Points that do not come to rest are on no intersection.** SimJEB 205 has dozens of edges between blends that differ
  by 0 to 0.2 degrees along them. Fitted to a coarse mesh, two such surfaces cross far from the part's edge. Exact
  vertices were moved by up to 0.70 mm to that crossing, the points between them went up to 0.4 mm sideways and never
  settled, and one edge crossed itself. A sound face was then given up, and the solid became partly faceted after 859 s.
  Now surfaces that would move a vertex much farther than they are off it do not place it, an edge whose points go on
  moving is measured on the mesh and lies halfway between its two faces, and where the two are parallel a point moves
  only across them. The part is one solid of 93 faces with a largest gap of 0.0375 mm, and no region is given up.
- **A torus has no outside of its own.** Two rims bound two rings of it. The kernel tells the inside of a face by a far
  point, and there is none: it turned the first rim round, whichever way it ran, and made the other ring, 2025 mm^2 for a
  fillet of 457 (SimJEB 205). The rounding at the foot of a boss whose outer rim a pocket cuts got no face in 20 of 40
  tries, and became freeform. Both rings are made now, and the one with the area of the region is taken.
- **Corners inside a border** between the same two regions split it into several edges.
- **Closed sides** of tubes get their seam past their holes, and both rims start on the same parameter line.

### 8.4 Choosing among solids

`recon/reconstruct.py` builds candidates (arrangement, label assembly, changed regions) and examines each:
closed, valid, area of every face, distance both ways, proved edge gap.

- **The distance is asked both ways.** An aerofoil that lacked 0.77 mm of its edge had passed: every vertex of
  the mesh was near the solid, but the solid was not everywhere near the mesh.
- **How far a face may leave its triangles** depends on what the vertices vouch for. An exact torus may
  leave them by their own chord error; it was turned into facets for that before (surface 0.024 mm from the
  part, facets 0.376).
- **A failed face names its region** (`recon/blame.py`). The region is dissolved, joined or fitted again; only
  if nothing helps, it alone becomes facets. This is the feedback to the segmentation. The Retopology workspace
  does the same with regions whose surface the user left automatic and that are not locked. The regions stay as drawn,
  and the user is told which are to blame and which became part of another face.
- **A gap above the target is no plain success.** A solid with a proved edge gap above 0.10 mm comes after every one
  on fitted surfaces without, even if that one has faceted regions. The same order decides between the two networks
  (`recon/ranking.py`), and the second one is also tried when the first solid has such a gap. Mode 1 judges the largest
  entity tolerance of the solid read back from the STEP file as criterion S6, as Modes 2 and 3 judge theirs, and fails
  above the target.
- **A closed cavity is a shell of its own.** The solid must have as many shells as the mesh has parts that no edge
  connects (`kernel/shells.py`). Before, a part with a cavity always ended as facets.
- **One body per file.** A mesh of several separate bodies is refused by name (`MESH.SEVERAL_BODIES`), and criterion S3
  fails for a body that lies loose in a cavity. The kernel's own check sees such a body only if the shells are stored in
  a certain order, and a ball loose in a hollow part had been a success.
- **A correction to the edges must not leave the mesh.** Where the first solid has no gap above the target, the
  corrected one is taken only if it is not farther from the mesh.
- **Design intent goes through the same builder.** The solid with the relations built in is delivered only when it is
  valid, within the target of the one without them, and its edges are as close to its faces.

### 8.5 The segmentation gets more true faces

Exact faces of an exact mesh bind all later steps. Found on the way: a torus from twelve facets (4 % -> 80 to 95 % of
patches), facets and rows borrowed from a neighbour, flat polygons at the end of rounded pins, "ears" of triangles
lying exactly on two tangent surfaces, needles at fillet corners, and the outer rows of a round groove between two
sharp edges: a triangle there has no smooth neighbour that shows its chord error, but the other half of its flat facet
has. (Without them a grooved disc got a freeform surface that cut through its rim.) A strip of facets between two
circles is a cone or a cylinder: a sphere through the two circles is as close to the vertices and has fewer parameters,
so chamfers and the sides of V-grooves were spheres before. On a mesh exact enough to tell,
`recon/sortout.py` finds the regions that are no faces of the part, because their misfit stands out from the noise of
the others. Their triangles go to the surface beside them that holds them as exactly as its own, or several of them
become one surface.

Example: a box with three different roundings that meet at its corners, 26 faces, meshed with noise. Radii and angular
step (rad) are in the first column, the true error is measured from the part and from the result. All six now have their
26 faces; one is a success, five are "too coarse to tell".

| Radii (mm), step | Before (23 December) | Largest gap now (mm) | True error now (mm) | Time (s) |
|---|---|---|---|---|
| 2, 4, 1 at 0.2 | failed after 200 s | 0.0113 | 0.0279 / 0.0126 | 131 |
| 3, 2, 1.5 at 0.2 | 2668 faces, partly facets, 0.0382 / 0.0366 mm, 285 s | 0.0026 | 0.0116 / 0.0080 | 124 |
| 4, 2, 3 at 0.2 | 10 faces, gap 0.20 mm, 0.1381 / 0.1595 mm, 84 s | 0.0045 | 0.0128 / 0.0095 | 109 |
| 3, 3, 2 at 0.2 | 13 faces, gap 0.24 mm, undecided, 135 s | 0.0033 | 0.0129 / 0.0147 | 90 |
| 3, 3, 2 at 0.35 | 11 faces, gap 0.050 mm, 73 s | 0.0040 | 0.0135 / 0.0146 | 66 |
| 3, 2, 1.5 at 0.35 | 1690 faces, partly facets, gap 0.15 mm, 234 s | 0.0023 | 0.0119 / 0.0081 | 52 |


**A wall between two equal roundings is no curved face** (`recon/bands.py`). Four parallel lines that lie symmetrically
are always on one cylinder, so a wall together with one strip of the rounding at either end fits a cylinder as closely as
the wall alone fits a plane. On a noisy block with roundings of 5.5 mm that cylinder had a radius of 90 mm. It was
within 0.003 mm of its vertices and stood 0.285 mm off the wall between them, and no check of the vertices can
see that. What gives it away is that its ends are explained twice: they are on the roundings as well, within the
noise of the mesh, and what is left without them is a plane. The same mesh then has fewer parameters, so that network is
taken. Largest true error of the block: 0.289 -> 0.006 mm. A noisy cover plate had a cone of four triangles for the same
reason; it was partly faceted (0.025 mm) and is now one analytic solid (0.007 mm). None of the other 103 parts changes.

## 9. The self-intersection check (S4)

### 9.1 Only proofs pass

Report 37 introduced proofs, but kept the older estimates in front of them. Of the pairs of faces that touch,
78 to 98 % were cleared by the angles at sample points along their edge, and most free faces by an estimate of
how much the morph can bend them. The review (section 12) built solids that cross themselves and got through: a
sheet that bulges through its neighbour between the samples, a wire ring whose ends run 0.05 mm into each
other, two walls pushed 0.56 mm through each other.

A solid is now `clear` only if every face and every pair of faces is *shown* to be free of contact, on the solid
itself:

| What | Shown by |
|---|---|
| Plane, cylinder, cone, sphere, torus | their type, if the face goes round the surface at most once |
| Other single faces | cones of the tangents, hulls of the two halves (report 37, section 7) |
| Two faces that are far apart | boxes that contain the faces, at least 0.001 mm apart |
| Two faces that share nothing | control hulls, at least 0.001 mm apart |
| Two faces that share edges or corners | the same, except in a band round what they share (9.2, 9.3) |
| A contact that the reference has at the same place | the same cells of both shapes (9.4) |

What is not shown is `inconclusive`. Samples, distances computed by the kernel and the search for common points
only *look* for a contact in what is left open. A contact that they find and confirm fails the check. Finding none
shows nothing. The estimates are gone from the code. When a query of the kernel fails that the proof needs, the
answer is `inconclusive` as well (tested for each of the eleven queries, with and without a reference).

### 9.2 Beside a shared edge

**One band per place.** Round a shared edge two faces may touch as far as the tolerance `t` of the edge leaves their
position open: up to `(2 t + 1e-5) / sin(a / 2)` from it, where `a` is the angle between them. The smallest angle and the
largest tolerance of a pair used to count for all of its edges. With an edge that opens from 1 to 60 degrees the band
was 0.96 mm wide everywhere, and a crossing 0.096 mm deep passed. Now every place of an edge has its own band.

**Boxes round the edge** (`validation/edgebox.py`). Cells beside an edge had to be halved until they were as small as
the band. One statement now covers a whole run of the edge:

- On each face, take the region between two lines across the edge at the ends of the run, up to a third line. A point
  of the face in it is reached from a point of the edge along a direction `d` of the parameter plane, so it is
  `S = S(edge point) + p`, with `p` in the cone of the derivatives along `d`. The control points give this cone.
- Let `T` be the direction of the run, `n` one across it that halves the angle between the faces, and `k` the largest
  `|n.e| / (T.e)` over the directions `e` of the edge itself. Let `m` be the least value of
  `(+-n.p - k |T.p|) / (|p| sqrt(1 + k^2))` over both cones (`+` on one face, `-` on the other).
- If `m > 0`, two points of the two faces are at least `m (|p| + |p'|) - 2 t` apart. So every common point lies within
  `(2 t + 1e-5) / m + t` of the edge, and none elsewhere in the box.

The whole edge is tried first, then halves of it. On four parts with 90 to 581 such pairs of faces, half of the pairs
need one or two boxes and none more than eleven. A box usually covers the faces as far as 1 to 9 mm from the edge and
leaves only 0.004 to 0.05 mm beside it open.

**Outlines.** A trimmed face is covered by the control hulls of its pieces, cut by a polygon round its outline. That
polygon was up to 5e-5 mm off everywhere, more than the room at a corner. It is now refined towards the ends of
every edge like `0.002 r^2`.

### 9.3 At corners

**A third face in between** (`validation/needle.py`). On five of the 32 morphed parts, all that the rules above left
open were pairs of faces with a third one that comes to a point between them. The two sides of that face leave the
corner in one direction. For 0.01 to 0.18 mm they are closer to each other than their own tolerances, so the faces beside
them may touch there on a sound B-Rep. So far, and at most for 1 mm, the two sides now count as an edge that the two
faces share, with the band of one. This is used only where the strict rule leaves a pair open, and the report lists
every case: corner, third face, length, band.

| SimJEB, faces | Third face | Length (mm) | Contact from the corner (mm) |
|---|---|---|---|
| 169 F13/F14 | F3 | 0.029 | 0.010 |
| 169 F42/F67, F46/F65 | F17 | 0.043, 0.037 | 0.003 |
| 192 F36/F93, F44/F115 | F94, F116 | 0.036 to 0.097 | 0.002 to 0.040 |
| 22 F432/F548 | F547, F433 | 0.065, 0.048 | 0.002 to 0.003 |
| 345 F52/F112, F173/F227 | F51, F272 | 0.015 to 0.178 | 0.002 |
| 220 F855/F1085 | F875 | 0.034 | 0.006 |

**Very short edges.** An edge that reaches no farther than 1e-5 mm, the distance that counts as contact, is a point, and
its ends are one corner. (A sound pyramid whose tip is an edge of 1e-15 mm was called self-intersecting.) Edges between
1e-5 and 0.001 mm keep the answer `inconclusive`.

### 9.4 Contacts that the reference has as well

Rule D2 of report 37 compares the same cells of both shapes. An open pair of cells counts as the reference's own only if
the two cells are smaller than 0.01 mm there and as close. Five things were missing:

- **The same place** (`validation/sameplace.py`). A face that stays analytic is moved as a rigid body and changes its
  radii; it does not stretch with the material. Its points of equal parameters are up to 0.7 mm from where the material
  went. Beside an edge, the edge's own parameter tells which cells belong together. SimJEB 473 has a sliver 14.7 mm long
  that is 0 to 0.0026 mm wide in the reference and 1.002 times as wide in the result.
- **The same side** (`validation/passed.py`). Two faces that are as close as before may have passed through each other.
  From the open cells both shapes are followed outwards until the faces are farther apart than the margin. There they
  must lie on the same side of each other as in the reference.
- **Nearly a contact.** Two faces of SimJEB 55 that share nothing are 0.0010035 mm apart in the reference and slightly
  less than the margin of 0.001 mm in the result. A gap below 1.25 times the margin counts as the reference's contact.
  Neighbours need the same rule: beside the sliver of SimJEB 473 the gap passes the margin somewhere, 0.00101 mm in the
  reference and 0.00099 mm in the result.
- **No crossing.** A small gap of the reference excuses a small gap of the result, but not two faces that have passed
  through each other. If they did so by less than the margin, there is no place where their sides could be compared. The
  second review pushed a pad that lay 1e-4 mm above a face 4e-4 mm through it, and the result was `clear`. The hulls must
  now also show the two faces at least 1e-5 mm apart, except where they touch in the reference: where two points of its
  cells are found within 1.25e-5 mm of each other. What cannot be shown stays open, with this reason.
- **The same crossing.** Two faces of a file may already cross (ABC 420: at 60 degrees). After a bend they cross 0.002 mm
  farther along, at other material points, because they slid along each other. So a crossing that is proved in the result
  is looked for in the reference within 0.1 mm of these points, and up to 1 mm away where the faces cross at a small
  angle. If it is there, the answer is `inconclusive`, not `failed`: the morph did not make it.

### 9.5 Single faces

- **Once round.** A face of a known type is free of contact if it goes round its surface at most once. Up to 0.5 % more
  than a full turn was allowed; the limit is now 1e-7 rad (at most 6e-8 on 5000 faces of files and results).
- **Longer than a turn** (`kernel/seams.py`). The range of a closed wall is longer than a turn if its seam is slanted,
  or if a STEP reader began it a little before the seam. No place is there twice if the seam goes all the way across the
  face, or if nothing but the seam reaches into the part of the range that comes again a turn later. All other such
  faces are left to the hulls.
- **Twice at the same place** (`validation/turns.py`). A seam that covers only part of the wall says nothing of the
  rest. In a pipe with a window at its seam, the two sides of the window had passed each other by 0.01 to 1 mm, and the
  result was `clear`. A place that lies inside the outline twice, a turn apart, is now looked for; it fails the check.
- **Two parts of one face** follow the rules of 9.4. (The walls of a slit 1e-4 mm wide, both in one spline face, had
  passed 0.05 mm through each other: `clear` before, now `inconclusive` with the proved crossing as the reason.)
- A face that is one Bezier patch all the way round is closed as well. It used to stay open at its own seam.
- At a pole the derivative along the collapsed side is rounding noise. It no longer decides how a cell is cut (a morphed
  cubic sphere: undecided after 48 cuts, now shown after 10).

### 9.6 Exact pieces

All this is as good as the pieces of the surfaces and curves it works on.

- **Closed trimming curves.** Where the range of a closed edge misses the ends of a periodic spline's period by
  rounding (2e-14), OpenCascade's `Segment` returns control points that it never wrote. Of the 38 rims that go all the
  way round in the 107 saved Mode 1 solids of Report 37, 13 had such trimming curves, up to 47 mm off. The outline of
  the face then does not close, all of the surface is examined, and a sound part ends as undecided (ABC 1349). The
  pieces are now cut from the curve's own knots and poles (`kernel/curvehull.py`).
- **Spline surfaces** have the same defect where they close (ABC 1353: 34 mm) and are cut in the same way, first in
  the direction in which a trimming curve goes on farthest past the end. On SimJEB 248 one curve goes 768 widths of a
  very narrow span past it. There the kernel's own points are up to 1.5e-5 mm off the exact value, the pieces 5e-9.
- **Turned and drawn surfaces** (`kernel/sweeps.py`). The kernel converts them, but does not say what becomes of the
  angle. That was measured, which is no proof, and such faces had no boxes beside their edges. Now every piece of the
  profile gives a patch whose parameters are known. The same holds for surfaces with a trimming round them, a sixth
  of all faces in 100 ABC files. ABC 2238 coarse: undecided after 78 s, now clear in 7 s.
- Every piece is compared with the surface at two corners and in its middle. A face for which that fails, or whose
  surface has no exact form (offset surfaces), stays undecided. In 640 CAD files with 71 911 faces that leaves 44 faces,
  all on offset surfaces.

### 9.7 After the STEP round trip

Only what changed is examined again (section 7). A trimming curve that the reader made anew may run past the end of its
surface by a few thousandths of a millimetre. The last piece of that face is then a little longer than the reference's. It
is still compared with it if the ends differ by less than a tenth of the piece; before, all contacts of such a face
counted as new (SimJEB 473).

### 9.8 Many pairs at once, and when to stop

The hulls of all pairs of faces are halved and compared together (`validation/together.py`), for faces that share nothing
as well as for faces that touch. Only what stays open after a fixed amount of work is looked at pair by pair.

The amount of work ends the search, so the answer does not depend on what else the computer does. In report 37 that was
meant to be so, but the 60 s of a pair could be over before its work was used. All single pairs of a part together need at
most 1.05 million steps (107 results of Mode 1, 32 of Mode 3), all its faces 25 000. The limits are 6 million per pair and
30 million per part, 2 million per face and 8 million for all faces, at 40 000 to 130 000 a second. The clock (now 300 s
and 900 s) is a guard against a hang. One thing still has a time limit: the search for a common point in what is left
open (150 s). It can turn `inconclusive` into `failed`, never into `clear`.

**Checked on stored shapes** (before the campaign): 30 of 32 results of Mode 3 and 105 of 107 saved Mode 1 solids of
Report 37 are shown to be clear, the latter in 317 s together. Of 135 CAD files examined without a reference 118 are clear,
14 intersect (several are bodies that touch) and 3 stay undecided. The large parts need 24 to 33 s (SimJEB 55, 268, 345,
473), 123 s (220) and 194 s (394).

## 10. Speed (P6)

| Change | Effect |
|---|---|
| Joint fit of analytic faces by groups, unchanged groups reused | SimJEB 394: 183 -> 28 s; 220: 130 -> 27 s |
| Only new active points added to the normal equations of a correction | 1847 corrections of ten parts: 199 -> 85 s; a plate with 839 holes 106 -> 33 s |
| Correction systems factored inside their band; trimming curves kept between attempts | Fusion 116576 (fine): assembly 215 -> 25 s |
| Large nets, and small nets with very many points, solved sparsely | SimJEB 268: 530 -> 17 s for the faces |
| Nearest faces and edges by groups of points (`geometry/boxes.py`) | association of SimJEB 394: 1.36 -> 0.17 ms per node |
| Nodes near each face by pieces of its triangles | 394: 95 -> 5 s |
| Conversion: searches end where a step cannot gain, restless points are given up | SimJEB 9: 224 -> 91 s; 466: more than 557 -> 60 s |
| Certificate: values shared between uses, closed form where straight | SimJEB 9: 45 -> 24 s |
| S4: closed form, pairs at once, outlines sorted into a grid, balanced halving | last stage: 394 256 -> 96 s, 220 195 -> 101 s, 192 46 -> 11 s |
| Volumes and areas: once each, to the precision that is used | eight integrals of up to 17 s each per run before |
| Areas by Green's formula with Gauss points on every smooth piece (`kernel/facearea.py`) | SimJEB 205 (Mode 1): 94 -> 2.6 s for its faces; 220: 61 -> 20 s |
| Exact pieces cut from the surfaces' own knots (section 9.6), which close at once what stayed open before | ABC 2238 coarse: S4 78 -> 7 s |
| B-spline basis functions of a degree computed together | half the time per call, the same bits |
| Distances between edges near a corner: only the points in reach | SimJEB 220: 18 -> 11 s, the same bits |
| Sample points on faces started from the mesher's own parameters | SimJEB 248: 58 -> 1.3 s, and no point is lost (section 12) |
| Nearest points on planes, cylinders, cones, spheres and tori written down (`kernel/foot.py`); on splines without arrays of three numbers | 25 -> 6 microseconds each; assembly of SimJEB 169 in Mode 1: 587 -> 181 s (not measured under equal conditions) |
| Derivatives of a fitted surface at many points: all poles of a span at once, in portions that fit into the cache | 2.6 times as fast (`recon/bsurface.py`) |
| One BLAS thread per worker | SimJEB 248 and 459: 23 and 29 s with one thread, 22 and 31 s with six. Six threads gain nothing and disturb other workers |

Two changes cost time and give more results. The edges of a solid are proved up to one million polynomial pieces, about
100 s; SimJEB 394 needs 670 000, and with the older limit its result kept a warning. A face for which the kernel's mesher
finds no triangles is tried again with a finer deflection (`kernel/tessellate.py`); before, a valid face of SimJEB 205 was
given up for facets.

Work limits are counts of operations, not times, so results do not depend on the load of the computer. The
clock only guards against a hang. One exception: the search for a common point in what S4 leaves open has a time limit
(section 9.8).

One change makes a check slower and right: OpenCascade's validity check runs in one thread. With several, which it had
used since version 1.4, it called a sound part with B-spline edges invalid in 22 of 3600 tries. One thread takes 1 to 9 s
instead of 0.2 to 3 s on parts of 400 to 2800 faces.

## 11. What did not work

- **Common end directions of edges at a vertex** (one gradient of the displacement for all edges there): no
  effect beyond the changes of section 4.4.
- **Joint exact equality of all faces on their own nets**: moves surfaces by 0.1 to 0.55 mm.
- **A free surface fitted in the axis' own parameters** instead of a swept one: still waves (1.3 mm).
- **"Complete before without gap"** as the order of candidates: delivered a coarse aerofoil with a gap of
  1.13 mm.
- **Keeping the small angle** that two nearly tangent faces have in the reference as a condition of the joint fit.
- **Counting an edge that runs on nearly straight at a corner as a narrow corner**: more faces failed than were won.
- **A finer reading precision for STEP**: the reader then projects the edges anew, moves more faces, and takes four to
  eight times as long.
- **An exchange method for the correction** (dual Newton): lost 7 of 131 corrections of one part.
- **Joining the sides of collapsed faces in the copy**: needed by none of 43 files any more, removed.
- **An own evaluation in place of the kernel's edge check**: eight times slower.
- **Letting the points of an edge slide on the face while its net is solved** (trust region, true feet after every step),
  tried on the eight faces of four parts that miss a budget. The largest share of a budget goes down, on SimJEB 268 from
  4.5 to 0.8, but not the gap in millimetres, and two of the faces fold. The solved face was closer to its edges than its
  old trimming curves said, so those are laid anew instead (section 4.3).

## 12. Tests and review

The test suite has 2833 tests. In the last full run 2831 passed, one was skipped and one failed: a test of the desktop
program that stopped waiting too early. Its wait was corrected and it passes since; the full suite was not run again
after that. The new tests are of three kinds: constructed cases with a known answer (solids that cross themselves by a
known depth, faces with a known gap, files with a known defect), the defects that were found on benchmark parts, each
as a small case, and the examples of the two reviews.

**Two reviews** read the code independently of its author and tried to get wrong results past it. The first one built
solids that cross themselves and passed (section 9.1); that ended the use of estimates in S4. The second one looked at
the repaired code and made 23 findings. Nine of them were *false passes*:

| Where | What passed | Now |
|---|---|---|
| STEP round trip | a face that came back 0.1 mm elsewhere, where the reader numbers the faces anew | every face is compared with its counterpart, whatever its number |
| STEP round trip | an extruded or turned face whose profile changed by 0.03 to 0.2 mm between the points looked at | surfaces compared by bounds |
| STEP round trip | an edge curve 0.6 mm beside the written one | edge curves are compared |
| Accuracy, coarse mesh | flat strips in place of a rounding, up to 1.3 mm from the part | a warning (`VALIDATION.STRIPS_MAY_BE_ROUND`), no plain success |
| S4 | a pipe wall that covers a place twice | fails (`validation/turns.py`) |
| S4 | two faces pushed 4e-4 to 1e-3 mm through each other where the reference has a gap | `inconclusive`, fails above the margin |
| S4 | two neighbours that swap sides on a thin blade | the same |
| Solids | a body of the file delivered as a loose shell | S3 fails; the bodies are kept as the file states them |
| Reports | the report of an earlier run stayed in the folder of a run that was stopped | the folder is cleared when a run starts |

All nine are closed, each with a test that fails on the code before. Closing them brought up one more: edges past the end
of a periodic spline were not compared where they run. It is closed as well. The other findings were
needless refusals, poor or slow results and unclear messages. Most of them are repaired; what is left is in section 14. Two
repairs were taken out again before the campaign, because they made other cases worse.
A last independent look at the repairs of the round trip and of the solids was completed, the one at the repairs of Mode 1
was not.

**An error in our own measuring.** The largest distance between a result and the part is measured at points on all
faces. These come from the kernel's mesh of the face, and a point was left out if it was more than 0.02 mm off the
surface, because it might belong to another part of it. But the mesher does not keep to its deflection on some
B-spline faces: of three faces of SimJEB 248 only a quarter to a third of the points were used, in all campaigns up to
report 38. The mesh also knows the surface parameters of its points, so none is left out now. The shapes of report
37 were measured again in this way for the comparison in section 13 (ABC 1349 coarse: 0.069 mm, not 0.053).

## 13. Results at 0.10 mm

One campaign, run once, code `b01757b`, on the 199 cases of reports 35 and 37 (Mode 1: 114 meshes, Mode 2: 53, Mode 3:
32 SimJEB parts), with the same time limits as in report 37 (Mode 1: 900 s for a case with its error measurement). It took
1 h 29 min with four cases at a time. No case was run twice. Data:
`benchmarks/manifests/release_r39.json` (every case against report 37), `redesign/r39_mode1.jsonl`,
`p6_mode2_devval_coarse_r39.json` and `shapes_r39.jsonl` (the measurements of 13.3) in the same folder.

ReShape was developed with these cases, and its repairs were tried on many of them. They are no blind test. Parts that it
has never seen may do worse.

### 13.1 Status

Report 35 → report 37 → now:

| Status | Mode 1 | Mode 2 | Mode 3 | All |
|---|---|---|---|---|
| Success | 55 → 69 → 65 | 47 → 49 → 49 | 9 → 15 → 32 | 111 → 133 → 146 |
| Success with warnings | 4 → 3 → 10 | 0 → 0 → 1 | 0 → 0 → 0 | 4 → 3 → 11 |
| Inconclusive | 32 → 4 → 0 | 5 → 3 → 0 | 16 → 12 → 0 | 53 → 19 → 0 |
| Not resolvable (the mesh is too coarse to tell) | 12 → 28 → 33 | 0 → 0 → 0 | 0 → 0 → 0 | 12 → 28 → 33 |
| Failed, time limits included | 11 → 10 → 6 | 1 → 1 → 3 | 7 → 5 → 0 | 19 → 16 → 9 |

Report 38 changed Mode 1 only and ran 24 cases again. With these in the table of report 37, Mode 1 stood at 66 successes, 3
with warnings, 4 inconclusive, 33 not resolvable and 8 failed.

| Mode 1, what was built | Report 35 | Report 37 | Now |
|---|---|---|---|
| Complete CAD solid | 70 | 87 | 104 |
| Mixed (CAD faces and facets) | 13 | 7 | 4 |
| Faceted | 22 | 12 | 0 |
| No result | 9 | 8 | 6 |
| Valid solids | 105 | 106 | 108 |

**Why Mode 1 has fewer successes than in report 37.** 69 lost seven and gained three.

- *Four of the 69 were wrong*: more than 0.10 mm from the true part. The coarse bracket (0.44 mm) is not resolvable now.
  NASA LPT vane 5 coarse (0.24 mm) and SimJEB 205 (now 0.073 mm) are complete CAD and succeed with warnings. The fine
  aerofoil has come closer, 0.102 → 0.073 mm, and is a true success.
- *Four are held back by the new warning* that flat strips may stand for a rounding (section 8.4): the fine and the noisy
  disk and both meshes of ABC 1496. All four are within 0.006 mm of the true part. The mesh alone does not show that.
- *Three are new*: ABC 2238 fine, Fusion 117695 coarse and NASA LPT vane 5 medium.

No Mode 1 success is farther than 0.073 mm from the true part.

**Not resolvable** is a statement about the mesh, not about the solid. 30 of the 33 are complete CAD solids, and 30 are within
0.10 mm of the true part. ReShape does not know the true part and cannot claim it.

**What failed**

| Case | Reason |
|---|---|
| Mode 1: SimJEB 148, 166, 192; NASA combustor, both meshes | time limit of 900 s |
| Mode 1: SimJEB 21 | the CAD file of the part is not a single valid solid, so there is no mesh to start from |
| Mode 2: flange, rigid; disk, rigid and bending | **new, see 13.5** |

### 13.2 Accuracy

| Largest deviation per case | Report 35 | Report 37 | Now |
|---|---|---|---|
| Mode 1, true error, median / 95th percentile | 0.0087 / 0.305 mm | 0.0047 / 0.320 mm | 0.0001 / 0.130 mm |
| Mode 1, within 0.10 mm | 91 of 105 | 95 of 109 | 102 of 108 |
| Mode 2, true error, median / 95th percentile / largest | 0.030 / 0.085 / 0.100 mm | the same | 0.033 / 0.094 / 0.124 mm |
| Mode 2, within 0.10 mm | 51 of 52 | 51 of 52 | 48 of 50 |
| Mode 3, Eq. 21, median / 95th percentile / largest | 0.044 / 0.179 / 0.629 mm | the same | 0.048 / 0.054 / 0.060 mm |
| Mode 3, within 0.10 mm | 28 of 31 | 28 of 31 | 32 of 32 |

The Mode 1 values of report 37 are measured again with the corrected method of section 12, for the 109 shapes that exist. So
they differ from the table in report 37.

- **Mode 1.** Of 108 cases measured in both, 28 came closer by more than 0.001 mm and 8 moved away. The largest loss is the
  noisy aerofoil, 0.100 → 0.159 mm at 0.04 % of the points; it has a warning, as before.
- **Mode 2** is slightly less accurate than before. The likely reason is that faces now also follow the shared edges. Of the two cases above
  0.10 mm one is `block_features_000` bending, 0.100002 mm, as in report 37, a success. The other is new: `bspline_solid_002`
  combined, 0.047 → 0.124 mm at one of 20 000 points, delivered with a warning.
- **Mode 3.** The median rose by 0.004 mm. The four worst parts of report 37 (SimJEB 268 at 0.629 mm, 220, 473 and 459) are at 0.046
  to 0.060 mm.

### 13.3 Do the faces, edges and vertices fit?

The delivered shapes of both reports, measured afterwards by the same code: the proved distance of every edge from its
faces along its whole length, the tolerances the shape states, and the gaps between consecutive trimming curves.

| Report 37 → now | Mode 1 | Mode 3 | Mode 2, now only |
|---|---|---|---|
| Shapes in both | 108 | 31 | 53 |
| Faces, analytic ones | 118 101 → 4274 (facets before) | 9782, 3410 → 4592 | 1025, 992 |
| Largest proved gap between an edge and its face | 0.375 → 0.091 mm | 0.208 → 0.035 mm | 0.013 mm |
| Sum of the largest gap of each shape | 1.05 → 0.27 mm | 1.61 → 0.53 mm | |
| Edges on faces with a gap above 0.025 mm | 59 → 14 | 725 → 2 of 52 376 | 0 of 4580 |
| Corners of trimming loops open by more than 0.001 mm | 12 → 0 | 6 → 0 | 0 |

| All shapes of this campaign | Mode 1 (108) | Mode 2 (53) | Mode 3 (32) |
|---|---|---|---|
| Valid and closed | 108 | 53 | 32 |
| Largest edge or vertex tolerance, median / 95th percentile / largest | 0.0000 / 0.011 / 0.091 mm | 0.0000 / 0.010 / 0.013 mm | 0.013 / 0.025 / 0.035 mm |
| Trimming loops that close (corners looked at) | all (17 322) | all (4580) | all (67 200) |

The folder of the Mode 2 shapes of report 37 no longer exists, so there is no comparison. The 53 now include the three
solids of the failed cases. The gaps above 0.025 mm are in SimJEB 169 (0.091 mm), ABC 1349 coarse (0.048 mm) and SimJEB 205
(0.038 mm) in Mode 1, and in SimJEB 459 (0.035 mm) and 220 (0.0252 mm) in Mode 3. In 9 shapes of Mode 2 and 17 of Mode 3,
some edges (146 and 106) state a tolerance below their proved gap, as their tolerance comes from samples (section 14). The
self-intersection check of the written file uses the proved gap.

The check that each run makes on the STEP file it wrote gives the same picture: shared boundaries pass in all 190 cases
with a result, by proof along the whole edge, never by sampling.

### 13.4 Checks

| | Mode 1 | Mode 2 | Mode 3 |
|---|---|---|---|
| Closed, valid solid (S1 to S3) | 106 → 108 | 52 → 50 | 30 → 32 |
| S4 pass | 102 → 108 | 49 → 50 | 17 → 32 |
| S4 inconclusive | 4 → 0 | 3 → 0 | 12 → 0 |
| S4 fail | 0 → 0 | 0 → 0 | 2 → 0 |
| Topology as in the reference (S5) | – | 52 → 50 | 31 → 32 |
| Entity tolerances within the target (S6) | new: 108 | 52 → 50 | 29 → 32 |
| Shared boundaries, proved | new: 108 | new: 50 | new: 32 |
| STEP round trip pass | 106 → 108 | 49 → 50 | 15 → 32 |
| No result to check | 8 → 6 | 1 → 3 | 1 → 0 |

Report 37 → now. Every result that exists passes every check of this table. Accuracy is in 13.2.

**No estimate is left in S4.** In report 37, 47 754 pairs of faces in Mode 3 (2 %) and 1 470 in Mode 2 were decided from
samples. Now all are decided by bounds. In Mode 3, 6.21 million pairs are apart by their boxes, 47 665 by the hulls of their
exact pieces, and 39 950 neighbours are shown to meet only along what they share, up to the proved gap of that edge.
Two pairs are contacts that the reference has as well.

**Analytic faces.** In the 87 Mode 1 cases that are complete CAD in both reports, 1273 → 1291 of the 1310 analytic faces of the
true parts are there. Over all complete cases it is 1759 of 1798 (104 cases), against 1273 of 1310 (87 cases). In 90 of the
104 the number of planes, cylinders, cones, spheres and tori is exactly that of the true part. In Mode 3, 4592 instead of
3410 of the 9782 faces of the 31 common parts are analytic after the morph.

**Smooth edges** are in section 4.4.

### 13.5 Recovered, and lost

**Recovered in Mode 3** (17 parts): SimJEB 220, 270, 394, 473 and 630 failed before; 9, 55, 192, 268, 275, 280, 337, 345, 417, 459,
466 and 518 were inconclusive.
**Mode 2** (4): `bracket_000` bending, torsion and combined, `bracket_001` bending.
**Mode 1:** the coarse shaft and the coarse cylinder with cone failed, both meshes of ABC 2238, Fusion 117695 coarse and ABC 2562
coarse were inconclusive. NASA LPT vane 5 medium and SimJEB 169 ran out of time. Seventeen cases more are complete CAD,
among them all twelve faceted ones but three; those three (coarse aerofoil, coarse bracket, coarse spline solid) are mixed.

**Lost: three Mode 2 cases that report 37 passed.** The flange with a rigid motion, and the disk with a rigid motion and
with bending, end as `failed` with `KERNEL.TESSELLATION_FAILED`. The morphed solid exists and OpenCascade calls it valid. But
its mesher puts no triangles on one to three full-turn cone faces: at every fineness tried for the disk (0.1 to 0.005 mm),
from 0.0125 mm down for the flange. ReShape needs these triangles for its checks, so it stops. The solid is not judged and
is only kept as `unverified_result.brep`.

This is a lost result, not a wrong success. It concerns turned parts in Mode 2, and is the first thing to repair. As decided
before the campaign, no further repair was started after it.

### 13.6 Time and memory

| Time per case, median (mean) | Report 35 | Report 37 | Now |
|---|---|---|---|
| Mode 1, reconstruction | 8.4 s (23.9 s) | 13.7 s (36.2 s) | 5.0 s (15.7 s) |
| Mode 1, validation | 7.3 s (30.6 s) | 11.9 s (18.9 s) | 2.0 s (5.4 s) |
| Mode 2, reconstruction | 3.3 s (7.7 s) | 2.8 s (6.3 s) | 2.3 s (4.5 s) |
| Mode 2, validation | 8.7 s (13.9 s) | 5.3 s (8.4 s) | 4.0 s (12.7 s) |
| Mode 3, reconstruction | 152 s (174 s) | 142 s (168 s) | 67 s (94 s) |
| Mode 3, validation | 170 s (185 s) | 123 s (139 s) | 71 s (90 s) |
| Mode 3, whole run | 363 s (389 s) | 284 s (326 s) | 149 s (192 s) |

| Peak memory, median / largest | Report 35 | Report 37 | Now |
|---|---|---|---|
| Mode 1 | 276 / 4421 MB | 268 / 2487 MB | 271 / 4441 MB |
| Mode 2 | 589 / 1745 MB | 587 / 1134 MB | 479 / 1148 MB |
| Mode 3 | 1010 / 3629 MB | 735 / 3623 MB | 632 / 3136 MB |

- The 106 Mode 1 cases that finished in both took 5846 s in report 37 and 1646 s now.
- The mean validation time of Mode 2 rose because of the three lost cases: 73 to 175 s each, spent on trying finer meshes.
- The largest Mode 1 memory is SimJEB 169, which had no result in report 37. ABC 2286 needs 1.4 GB, 0.6 GB before.
- The slowest part of Mode 3 is SimJEB 394 with 904 s, 433 s of them for the check. It ran out of time in report 37.

## 14. What is not proven or not done

**First to repair: turned parts in Mode 2.** The final campaign lost three cases that report 37 passed (section 13.5).
OpenCascade cannot mesh full-turn cone faces of the morphed solid, and the run ends as `failed`. A check that measures such
a face on its exact surface, without the kernel's mesh, would decide these cases.

**Not done of the proposal**

- *Exact natural sides.* Two faces do not have the same poles along their common edge. Asking for that moves surfaces by
  0.1 to 0.55 mm on the nets at hand. Each face stays within 0.0125 mm of the shared curve instead.
- *Trust region and sliding feet* were tried on the eight faces of four parts that miss a budget, and given up
  (section 11). A free face keeps the parameters of its points.
- *New patches that conform to a boundary.* A face that no net can lead through its edges stays as it is and is named.
- *Curvature continuity* is not asked for. Tangency is a step with limited moves (4.4), not a constraint, so kinks remain.
- *Updates of a factorization.* A factor is kept and used again, or made anew.
- *Rank and ineffective directions* are reported. They decide only where a net is refined.
- *Observations of a mesh in Mode 2* enter as node pairs, as before, not as distances to a surface.
- *Retopology* has no continuity per side of a region and no ranked list of other surfaces for it.
- *Mode 1 and Retopology* place corners and edges while they build. The stored geometry is not compared with a list of
  what was asked for, as it is in Modes 2 and 3. The distance of its edges from their faces is proved all the same.

**Not proven**

- That a corrected face does not fold: looked at on a grid of points in every knot cell. The self-intersection check
  judges the finished solid.
- The edge tolerances that a morphed solid states come from samples (section 6). The proof after the round trip does not
  use them.
- Rounding is allowed for by a margin, not enclosed by interval arithmetic.
- An edge between 1e-5 and 0.001 mm long leaves the self-intersection check undecided, unless the reference has it too.
- Two faces that touch in the reference and cross at about 0.2 degrees in the result are only called undecided.
- Offset surfaces have no exact pieces. A face on one stays undecided unless it is unchanged.

**What the meshes do not tell (Mode 1)**

- An octagonal bar looks like a coarse round pin. ReShape says that the mesh is too coarse to tell.
- A fillet meshed with a single strip looks like a chamfer and is built as one. The report counts such strips. The true
  error can be up to 0.88 mm.
- A peg of six facets looks like a hexagon.
- Noise of 0.015 mm on nodes 1.5 mm apart turns smooth edges by 5 to 8 degrees (Modes 2 and 3).

**Rules that can surprise**

- A solid with an edge gap between 0.10 and about 0.14 mm can end as *success with warnings*: the STEP reader states a
  smaller tolerance than the gap that is proved.
- Of 135 CAD files examined by themselves, three stay undecided (ABC 376 and 4021, and the file of SimJEB 417).

**Found by the second review and left as future work.** None of these lets a wrong result pass.

- *Noisy corners.* Where three fillets and a ball meet on a noisy mesh, the whole corner can stay one freeform face or
  facets. A split at a band near the noise found the seven true faces on some parts, but made another noisy part faceted
  that is complete without it. It was taken out again.
- *Prism creases.* A shallow crease of a bar of 8 or 9 sides, meshed with one row, can be taken for a smooth edge. The bar
  is then called too coarse to tell without need. The rule against it was taken out: it lowered the estimated error of an
  uneven arc to 0.72 of the true one.
- *The estimate of the chord error is an estimate.* On uneven arcs of five strips it is 0.78 to 1.4 of the true one.
- *STEP round trip.* A face turned from a periodic profile that is split in two edges, and an offset of a Bezier surface,
  end as unproven, so the result is `inconclusive`. Edges on offset faces are only compared at points. A trimming curve
  that the reader moved sideways is reported, not judged.
- *S5* refuses faces on Bezier surfaces and a whole lemon-shaped torus. A body that lies wholly inside another one of the
  same compound passes S1 to S5.
- *Coarse round parts.* A 90 degree groove of two strips is a V-groove, a sphere zone of one strip a cone. Bars of 16 to
  20 flat sides become cylinders 0.04 to 0.06 mm off, which the report states. Bars with irregular sides often get the
  warning that their strips may be round. A 16-strip hole with 0.01 mm of noise is split.
- *Slow parts.* A turned nose with an ellipse of 0.1 and 0.4 mm does not finish in 160 s. In assemblies, SimJEB 192 ends
  mixed (377 s) and 166 faceted (403 s) in Mode 1, and 148 gives no solid in 1500 s.
- *Faces that still miss a budget* (0.0125 mm) by a few hundredths at most: SimJEB 121 F56, F68, F23, F73, F113; 220 F840;
  268 F16 (0.0316 mm), F12; 280 F74, F66; 345 F234, F319; 459 F60, F91; 473 F28 (0.0237 mm), F17.
- *Kinks at smooth edges.* 655 of 10 004 are above one degree, more than half of them in SimJEB 220. The largest are 12.8
  degrees (SimJEB 459) and 11.7 degrees (SimJEB 220) (section 4.4).
