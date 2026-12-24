# 38. What a Mode 1 result may claim about its accuracy

Report 37 (section 15.2) left a gap: three faceted Mode 1 results counted as verified at 0.10 mm
although they are 0.16 to 0.45 mm from the true part. This report explains why, separates the
quantities that were mixed up, and describes what is implemented. It also gives the cause of the lost
solid of Fusion 116576 (fine mesh) and its repair.

Status (2026-12-22): implemented and checked on the cases named here. The benchmark of 199 cases was
not repeated.

## 1. Five quantities

| Quantity | What it says | What Mode 1 has |
|---|---|---|
| Reconstruction to mesh | How well the triangles were reproduced | Measured; zero by construction for a faceted solid |
| Mesh discretisation uncertainty | How far the original may lie from the triangles between their vertices | An estimate (section 3) |
| Reconstruction to the original CAD | What the user wants to know | Never measured: the original is not an input |
| Certified accuracy | What is proven | None against the original (section 2) |
| Estimated accuracy | The same question, answered with the estimate | Given, and marked as an estimate |

The old verdict took the first quantity for the third. A faceted solid *is* the mesh. Its distance to
the mesh is zero however coarse the mesh is.

## 2. Limits of the old estimator

`stl.sagitta_mm` takes, over pairs of neighbouring facets, `distance * angle / 8` and keeps the
99.5th percentile. Checked against the original parts, it has six defects:

1. **It leaves out edges sharper than 15 degrees.** These are exactly the tightly curved fillets: up to
   38 degrees on the coarse bracket, 33 on SimJEB 205. A cylinder of 16 strips (22.5 degrees) gives 0.
2. **It measures between centroids.** In a strip of triangles that is two thirds of the strip's width.
3. **It assumes curvature in one direction.** On a doubly curved facet it is too low by up to a factor of 4.
4. **It counts facets, not area.** A few large coarse facets fall outside the 99.5 %.
5. **It reads a shallow crease as curvature.** Then it is too high: 0.49 mm on ABC 302 fine, where the
   facets are within 0.057 mm; 0.15 mm on Fusion 109857 coarse, where they are within 0.014 mm.
6. **It cannot be a bound, and neither can any other formula.** A mesh holds the original only at its
   vertices. A chamfer and a fillet meshed with one strip are the same triangles. So no accuracy against
   the original follows from a mesh alone; it can only be estimated under stated assumptions.

Defects 1 to 4 caused the three false successes.

## 3. The new estimate (`recon/meshlimit.py`)

It is computed per facet, over the regions Mode 1 finds.

**Where the vertices vouch for a surface.** A region on one analytic surface, with more vertices than
the surface has parameters (two more if they lie on it exactly, six if within the fit tolerance), is
taken for that surface. The distance from the facets to it is the chord error.

**Elsewhere**, the least curved surface that explains the facet angles. Every edge middle has an unknown
height `h`. Across an edge that is no crease the surface has one tangent plane, so over both facets

    sum (h_jk + h_ki - h_ij) * 2 / H = 2 tan(theta / 2)

with `H` the facet's height over the edge and `theta` the angle between the facets. The system is solved
by least squares with a small weight (0.03) on the heights, so that noise is not amplified. It is
exact for quadrics away from creases. Edges from 60 degrees and confirmed creases between regions are
left free.

**What it assumes**, and every report says so: the vertices lie on the original, a confirmed crease is a
crease of the part, and the part has no detail smaller than the facets. Beside creases it can be
too small.

Estimate against truth, in mm, with the share of the area above 0.10 mm:

| Mesh | True | Estimated | Old |
|---|---|---|---|
| bracket, coarse | 0.452 (4.3 %) | 0.436 (1.9 %) | 0.097 |
| NASA LPT vane 5, coarse | 0.242 (39 %) | 0.285 (38 %) | 0.076 |
| SimJEB 205 | 0.186 (0.65 %) | 0.168 (0.64 %) | 0.033 |
| SimJEB 166 | 0.472 (2.0 %) | 0.250 (2.2 %) | |
| SimJEB 169 | 0.152 (1.6 %) | 0.210 (1.6 %) | |
| aerofoil, coarse | 0.451 (64 %) | 0.278 (57 %) | |
| B-spline solid, coarse | 0.471 (36 %) | 0.228 (34 %) | |
| ABC 2562, coarse | 0.265 (55 %) | 0.543 (57 %) | |
| ABC 302, fine | 0.057 | 0.128 (0.6 %) | 0.486 |
| ABC 1349, fine | 0.021 | 0.127 | |
| ABC 2562, fine | 0.028 | 0.064 | |
| Fusion 116576, fine | 0.023 | 0.024 | |

The affected area is matched within a few percent. The largest value is good to about a factor of two
in both directions, one more reason not to call it a bound; ABC 1349 fine is off by a factor of six.

## 4. The verdict (`pipeline/accuracy.py`)

- **A pass is withheld** (`not_resolvable`) where the estimate, over the facets the result follows without
  a surface their vertices vouch for, exceeds the target. For a faceted solid these are all facets;
  for a complete CAD solid usually none.
- **A failure becomes `not_resolvable`** only if the solid is complete CAD, every mesh vertex is within
  the target, and the deviation from the facets is no larger than their own chord error. The mesh then
  tells nothing in either direction. The coarse `prim_cyl_cone` and shaft were `failed` this way although
  their CAD is exact to 1e-6 mm.
- **The estimate never grants a pass.** The old floor still applies, too.
- **No kind of result is rejected as such.** Faceted and coarse results whose estimate is within the
  target stay successes.

A `not_resolvable` result is a valid solid. It is delivered as `result.step`, with exit code 3 and the
warning `VALIDATION.ACCURACY_NOT_RESOLVABLE`, which names the cause and what would help. The section
`accuracy` of the JSON report, `report.md`, the command line and the desktop app give the
quantities of section 1 one by one.

**One more false success, found while testing.** A cylinder meshed with 16 strips is rebuilt as an exact
prism with 16 faces: complete CAD, distance zero to the mesh, 0.19 mm off. It was a success. A smooth row of
eleven or more vertices between planes now counts as a possible coarse cylinder, and the result is
`not_resolvable`.

That rule held only for meshes with two rows of vertices, as a later review showed
([report 39](39_surface_network.md)). Strips of like width that turn the same way (flat ones, or the
cones between the rings of a turned part) now never vouch for themselves if they begin as an arc
does, are three equal ones in a row, or are four or more, however many vertices they have
(`recon/strips.py`). An octagonal bar is the same mesh as a pin of eight strips, so it is
`not_resolvable` too; a hexagonal one is not. One strip between two faces is taken for a chamfer. The
report says how many of these there are, since a fillet of one strip looks the same.

**What the printed estimate assumes.** For a CAD result, the estimated distance to the original holds only
if the fitted surfaces are the part's own. Vertices can lie on another surface as well: the coarse shaft is
estimated at 0 mm and is 0.05 mm off. The output states this condition. Where the vertices do not vouch
for a surface, the estimate is the chord error of its facets.

## 5. Results at 0.10 mm

24 cases, run through the whole pipeline and compared with the original parts:

| Case | Before | Now | True error | Estimate |
|---|---|---|---|---|
| bracket, coarse | success, faceted | **not resolvable** | 0.452 mm | 0.436 mm |
| NASA LPT vane 5, coarse | success, faceted | **not resolvable** | 0.248 mm | 0.285 mm |
| SimJEB 205 | success, faceted | **not resolvable** | 0.156 mm | 0.168 mm |
| `prim_cyl_cone`, coarse | failed, CAD | **not resolvable** | 0.000 mm | |
| shaft, coarse | failed, CAD | **not resolvable** | 0.050 mm | |
| Fusion 116576, fine | success, faceted | **success, complete CAD** (section 6) | 0.056 mm | 0.036 mm |

The other 18 keep their status, level and true error, among them the faceted ABC 2562 fine (success), the
mixed Fusion 116576 coarse and 133389 (success), and the local-deviation cases ABC 1913 coarse, `hpt_vane2`
coarse and the noisy aerofoil (success with warnings).

Beyond these, the estimate was computed for 67 of the campaign's successes. It withholds only the three false
ones. The rows are in `benchmarks/manifests/redesign/r38_mode1.jsonl` and `r38b_mode1.jsonl` (two cases run
again with the final code).

## 6. Fusion 116576, fine mesh

The part is an embossed sheet with a relief 0.14 mm high, 42 faces. Report 35 had a complete solid of
one B-spline and one plane. Since commit `0cae7f9` (exact faces first) it was faceted. Report 36, section
4.6, gives as reason that what lies between the relief's cylinders and tori has no single surface within
the tolerance. That is true, but it is the second of two causes:

1. **The search for exact faces used up the work budget.** It tried 1 583 seeds, and 13 639 of its
   15 225 units of work went into seeds that found nothing. The remaining group (7 357 triangles, 61 % of the
   area) got no fit attempt at all. No other finished case of the campaign ran out of this budget.
2. **The faces are cut out before the relief is fitted.** With four times the budget, 47 % of the area is
   still left, and it fits no surface (0.114 mm, 0.05 mm allowed), because it is a band with 42 holes.
   The whole relief, 8 962 triangles, does fit one B-spline (0.037 mm).

More budget alone therefore does not help.

**Repair (`absorb.reunite`).** It belongs to the second network, which is only built when the first gives
no complete solid. If a smooth group still holds a region without a surface, the whole group is
tried as one B-spline, with the same acceptance test as any other fit. If the budget ended early, groups that
were never tried are tried as well. If no surface holds the group, nothing changes. The more complete of
the two solids is kept, as before. No tolerance was changed.

**The self-intersection check had to follow.** The new solid first came out `inconclusive`. Its shared edge is
accurate to 0.00005 mm, where that of Report 35 was at 0.002 mm, so the two faces have to be proved apart
much closer to it. The proof takes 12.3 million units of work, and a pair was limited to 3 million of the 15 million
that the check may use. That limit protects the other pairs. In Mode 1, a pair that is the only one left may
now use the rest. The total and the criterion are unchanged, and a pair that is still open stays open.
Modes 2 and 3 keep the old limit; it stopped one pair each in SimJEB 270 and 417.

| Fusion 116576, fine | Report 35 | Reports 36, 37 | Now |
|---|---|---|---|
| Result | complete CAD, 2 faces | faceted | complete CAD, 2 faces |
| Status | success | success | success |
| True error | 0.056 mm | 0.023 mm | 0.056 mm |
| Time | 91 s | 250 s | 303 s |

**Other cases.** On 108 of the 113 meshes the segmentation was run up to this step (two combustor meshes were
left out, three SimJEB meshes stopped at 240 s). It joins a group in one other case, SimJEB 205, which stays
faceted.

## 7. Limits

- Accuracy against the original remains an estimate in Mode 1. Certifying it needs the original
  CAD or a statement about how the mesh was made (for example the chord tolerance it was exported with).
- The estimate can be too low beside creases and for detail smaller than a facet. A result can then still be a
  success and be off. None is known among the campaign's cases.
- **The old floor is still too high in places.** 28 results of the campaign are `not_resolvable` because of it. 20 are
  complete CAD, 19 of them within 0.025 mm of the original. The other one, `block_fillets` noisy, is 0.28 mm
  off; the new estimate withholds that one as well (0.29 mm). Replacing the floor by the
  new estimate would turn some of the 19 into successes (it would for `block_fillets` fine and coarse), but then an
  estimate would grant them. That is left open.
- The B-spline of Fusion 116576 is within the tolerance, but it has none of the relief's 42 faces.
  Rebuilding those needs compatible boundaries between neighbouring surfaces, the subject of the
  separate assembly research.
