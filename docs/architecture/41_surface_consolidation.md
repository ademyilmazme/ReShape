# 41. Surface consolidation: as few faces as the data allow, and no fewer (research)

This report answers a research request: what is left of the surface-consolidation problem after reports 39 and 40, and
which algorithm should solve it. The problem: one design surface is often reconstructed as several faces. A solid should have
as few faces as the data allow, without losing real features or real deformation.

It is research only. No program code was changed, no benchmark campaign was run, no data were added. The numbers come from
the stored results of reports 39 and 40, from the program's own functions called by small scripts, and from constructed
cases. Everything refers to the default target of 0.10 mm, of which a surface may use 0.050 mm against its data.

Section 1 is the short version. Section 2 takes the nine questions of the request one by one: what is solved, what is
open, where the answer is. Section 3 has the measurements. Sections 4 to 12 develop the method. Section 13 is the algorithm,
section 14 says where it goes in the program, section 15 in which order. Section 16 separates what is new from what is
known, section 17 says what is not proven, section 18 lists defects found on the way. The longer derivations are in
appendices A and B.

## 1. In one page

**The problem is no longer where it was.** 104 of the 114 Mode 1 cases of the last benchmark end as complete CAD solids (108
have a result). 92 of these solids have exactly as many faces as the original part, 12 have fewer, *none has more*. (The
vertices of these meshes lie exactly on the part.) Needless faces are found in other places:

| Where | How much | Why |
|---|---|---|
| Mode 1, meshes with a little noise (3.8) | 5 of 13 parts. With 0.003 mm of noise a sphere of one face becomes 742 facets, a part of 22 faces gets 105 | Exact faces are searched within 0.0001 mm of their surface, and with noise nothing fits into that |
| Mode 1 solids that are partly faceted | 4 solids: 212 faces became 2459 | What gets no surface is offered at most to the surfaces beside it, and a surface that was found can be thrown away with its whole region |
| Reference files of Modes 2 and 3 | 32 parts of Mode 3: 722 of 12 590 faces | The file itself has one surface cut into several faces |
| Morphed solids | None of these faces can be joined exactly any more | Each piece was fitted by itself, so the pieces no longer lie on one surface |

**And there is an opposite danger, at least as large.** Complete solids have lost 98 of the 4425 real edges of their
originals, in 5 solids of 3 parts; with a finer count it is 10 solids of 6 parts (3.4). Creases of up to 15 degrees disappear
under freeform faces, and in one part three creases of 55 degrees beside strips of 0.02 mm. Steps of up to 0.03 mm disappear
from a clean mesh, higher ones from a noisy mesh. Mode 3 turns deformation of up to 0.05 mm back into exact cylinders. No
message says so. An algorithm that only counts faces and looks at the largest distance would remove more of all three.

**The idea.** Do not ask how good the best fit of a region is. Ask which surfaces are possible for it at all, and keep
that *set*. Joining two regions means intersecting two sets. This has three consequences:

1. The sets depend on the original observations only, not on earlier fits and not on the order. So the distance from the
   data cannot add up. For the same reason every union is measured against its *first* regions, not against earlier unions.
2. An empty set proves that an edge is needed, and a few points are enough to show it.
3. The burden of proof is on the join. "One surface holds both within the tolerance" is not enough, and "no test found a
   difference" is not enough either. A join has to show that the surface moves by no more than a small stated size (0.005 mm)
   from where each region's own data put it, at the vertices, centres and edge middles of all facets. An edge that stays
   needs no proof, as long as its place is determined.

**What small tests showed**

| Test | Result |
|---|---|
| Shaft r022 (a part of report 40 with 20 faces, not one of the 114 benchmark cases): its solid has 19 faces and 106 loose triangles. These were offered to the part's own surfaces, with one call of the assembly | 20 faces as in the original, 0.0019 mm from the true part, 2.2 s after the segmentation |
| SimJEB 169 (2010 faces instead of 183): two pairs of regions joined before the assembly, one region offered to the part's own surfaces, two surfaces stored in their true type | 466 faces, valid, 0.16 mm from the true part as before; one face that the kernel could not mesh is gone |
| Four SimJEB references joined before the morph | 1200 → 1090 faces, the largest error grows in none. The morph still gives up about as many simple faces as before (127 → 123). In two of the parts the self-intersection check is then undecided; section 10.3 decides these faces |
| The rule for joins, on 1628 pairs of touching faces of 44 true CAD parts at three noise levels, and on 487 faces cut in two | No wrong join. Only about 44 of the pairs have a common surface at all. Without noise it joined the 8 pairs that are one plane, one more that a plane holds within 0.0001 mm, and 481 of the 487 cuts. With 0.003 mm of noise it joined none of the pairs and 109 of the cuts, with 0.01 mm 7; the others stay undecided, which is the safe side |
| Exact faces searched in a band that follows the noise, in memory only (3.8) | At 0.003 mm of noise 528 instead of 457 of 669 simple faces are found with their true type, and 28 instead of 90 stay hidden under freeform regions. Of seven difficult parts four come back to their faces or closer to them, but two get worse. So it is a step to be worked out, not a finished repair |
| Proof that no cylinder or cone fits, tried 21 327 times where one does fit | None refused wrongly |
| Test for deformation below the tolerance | Names 149 of 153 cylinders that really changed, but also 61 of the 76 others, and 18 of 229 before the load. So the size has to decide, not the test (6.5) |

**What to build first** (section 15): small repairs and the missing messages; edits in Repair judged against the original;
exact faces at the noise of the part; then the rule for joins, which at first only reports; then the joint stage in Mode 1,
which uses it; then the consolidation of reference files before the morph.

**Words used here**

| Word | Meaning |
|---|---|
| `tau` | 0.050 mm, the distance that a surface may have from its data |
| Observation | A statement about the original input that no later step may change: a mesh vertex, a point of a facet, a displaced node |
| Region | A connected set of triangles that is to become one face. *Sound*: its surface holds all of them |
| Holds | A surface holds a region if it keeps the tolerance of all its observations, on the right side |
| Own surface | The surface that a region's own data give, without its neighbours |
| Loose triangle | A triangle without a surface. In the solid it is a small flat face of its own, a *facet* |
| Witness | A surface that was tested at all observations of a group |
| Assembly | The step that makes edges, corners and a solid from regions and surfaces (report 39) |
| Foot of a node | The point of the reference surface below it |
| Seam | The line where a closed surface is cut open so that a file can store it |
| Exclusion | A combination of surfaces that was shown not to work together |
| S1 to S6 | The checks of a finished solid: valid (S1), closed (S2), one body (S3), no self-intersection (S4, the certified check of report 37), expected topology (S5), tolerances within the budget (S6) |

## 2. The nine questions after reports 39 and 40

| | Question | Solved | Open |
|---|---|---|---|
| 1 | Global analytic consolidation | Exact faces first, choice of a whole network by description length, joint adjustment, common axes (reports 36, 38, 39). No complete solid has more faces than the original | A union is judged by one least-squares surface. Some joins are refused for a formal reason (3.5). No proof that a union is impossible. Surfaces of a limiting type are kept (a cylinder of radius 3 mm stored as a torus with a ring radius of 8 km). With a little noise needless faces come back (3.8) |
| 2 | Coordinated replacement of several faces | Every build makes all edges and corners anew from regions and surfaces, so faces and rims *do* change together | Nothing proposes such a change for a region that the assembly has given up, or once a solid is complete |
| 3 | Freeform consolidation | Turned and drawn faces, one freeform face for a whole smooth group, faces that follow the mesh's edges | A freeform face can hide creases and simple faces (3.4). After a morph 2795 of 5593 newly fitted faces have more poles than nodes used for the fit, 2783 of them already in the given file. In the correction of the morph knots are only added, never removed |
| 4 | Periodic surfaces | Closed walls, turned walls, tubes (reports 34, 39) | The place of the seam is prescribed. In files most needless faces are full turns cut in two. The self-intersection check does not decide every closed face whose range is longer than a turn. Three cases of two turned parts in Mode 2 (flange, disk) end as *failed*, because the kernel cannot mesh a full-turn cone face after the morph (report 39, section 13.5; not treated here) |
| 5 | Least practical complexity | Description length chooses the regions of the second network. The two solids are compared by edge gap and completeness | The ranking of solids does not count faces. No lower bound, so nobody knows how far a result is from the best |
| 6 | Real features | Faces that are exact to 1e-4 mm are protected | Steps of up to 0.03 mm disappear on a clean mesh, up to 0.045 mm on a noisy one, small pads there already in the segmentation. Creases of up to 15 degrees disappear under freeform faces, and with noise whole simple faces (3.8). No message |
| 7 | Physical deformation | Forward map, relative checks | A face stays a cylinder if its nodes are within 0.05 mm of one. The largest misfit is in `report.json`, but nothing says whether it is noise or deformation. The whole part is judged in the same way first |
| 8 | Shared boundaries | One skeleton, budgets, proof along whole edges (report 39) | Edges between nearly equal surfaces reach the assembly. Their place is not determined, and the assembly fails there |
| 9 | Native CAD features | 296 of 296 parts in NX, 255 with a fully native base (report 40) | The recognition sees the stored type only: of the 14 "turned" faces of the results 13 are tori and one is a sphere. 186 of 457 refused fillets fail because a neighbour has no recognised type |

**Where the answers are:** question 1 in 4.3, 6 and steps 3 and 4 of 13.2; 2 in 7.3, 7.4 and 8.1; 3 in 9; 4 in 10; 5 in 4.5
and 8.1; 6 in 3.4, 4.3 and 6; 7 in 6.5 and 11; 8 in 7; 9 in 12.

Reports 39 and 40 must not be done again. What follows uses their parts: the network with its budgets, the proof along an
edge, the certified self-intersection check, the feature recognition.

## 3. Measurements

### 3.1 Faces

An edge *shows nothing* if the kink across it is at most 0.5 degrees and the curvature jumps by at most 0.002 per mm
(measured at five places between 13 and 89 % of its length). This is a quick count, not the rule of section 4.3: two flats of
10 mm with a kink of 0.5 degrees are 0.02 mm away from a common plane, and by 4.3 their edge is real.

| Shapes | Faces | Faces on exactly one surface joined | Edges that show nothing removed as well |
|---|---|---|---|
| 108 Mode 1 results | 4274 | 4098 | 2538 |
| 32 Mode 3 references | 12 590 | 11 868 | 11 232 |
| 32 Mode 3 results | 12 590 | **12 590** | 11 470 |
| 53 Mode 2 references | 1025 | 977 | 977 |
| 50 Mode 2 results | 961 | 949 | 913 |
| 36 other CAD files | 1730 | 1712 | 1685 |

In Mode 1 the 176 exact joins are all in SimJEB 169. The edges that show nothing are in the four partly faceted solids and in
SimJEB 205, a complete one (93 faces, 89 without them). The four:

| Part | Faces, original | Faces, result | Largest distance to the true part (benchmark) |
|---|---|---|---|
| SimJEB 169 | 183 | 2010 | 0.158 mm |
| Aerofoil, coarse mesh | 4 | 371 | 0.478 mm |
| Bracket, coarse mesh | 19 | 55 | 0.441 mm |
| B-spline solid, coarse mesh | 6 | 23 | 0.533 mm |

In the references of Mode 3 there are 2191 edges that show nothing: 952 between two spline faces, 886 between two
cylinders, 267 between two tori, 44 between spheres, 23 between planes, 19 others. After the morph 81 % of them still show
nothing, 15 % have a jump of curvature, and 91 (4 %) a kink above 0.5 degrees, the largest 3.2 degrees. None can be joined
exactly.

### 3.2 Which edges are needed

For 35 benchmark parts that have only simple faces (plane, sphere, cylinder, cone, torus), all 1254 pairs of touching faces
of the *true* CAD part were tested: can one simple surface hold both within 0.05 mm (section 4.1)? This is numerical
evidence, not proof.

| Pairs | |
|---|---|
| No common surface found at 0.05 mm: the edge is needed | 1208 |
| A common surface exists, but none within 0.001 mm: real detail below the tolerance | 45 |
| The edge shows nothing | 1 |

So **needless faces are rare in good CAD parts, and one edge in 28 is real although the tolerance would let it go.** The lower
bound of section 4.5, *estimated* with fits instead of proofs, equals the number of faces in 28 of the 35 parts.

### 3.3 The tolerance decides as well

The number of regions of one thin freeform part: 3 at a target of 0.10 or 0.03 mm, 24 at 0.01 mm, 25 at 0.003 mm. Its mesh has
264 triangles, and by the program's own estimate (`floor` in every report) it is accurate to 0.55 mm only. When a fit within
0.005 mm is asked for, no freeform surface is accepted any more, and the wall falls apart into narrow cylinders. They say
nothing about the part.

So a target finer than the mesh can show should not make the fits finer as well. The limit must only work in this direction.
It must never *raise* the tolerance: `floor` is above 0.05 mm in 38 of the 108 runs of report 39, and up to 0.55 mm, although
the vertices lie on the true surface.

It can also be the other way round: the shaft r022 has 18 regions at 0.10 mm, two of them without a simple surface, and at
0.03 and 0.01 mm the 20 regions of the original.

### 3.4 What is lost or hidden without a word

**Small steps.** Blocks with a step on one side, or with small pads:

| Block | Regions found | Faces of the solid | Message |
|---|---|---|---|
| Step of 0.02 mm | 8 | 6 | none, status *success* |
| Step of 0.03 mm, right at the limit: lost on a mesh of 4140 triangles, kept on one of 20 | 8 | 6 or 8 | none, status *success* |
| Step of 0.045 mm, mesh with 0.003 mm of noise | 8 | 6 | none, status *success* |
| Two pads of 0.02 mm | 16 | 6 | none, status *success* |
| Steps of 0.045 and 0.2 mm, mesh without noise | 8 | 8 | kept |

The assembly puts regions within 0.10 mm of each other's surface on one surface first. A check against the mesh undoes that
only where a vertex is farther off than a limit: 0.025 mm plus three times the largest misfit, and never less than 0.030 mm.

**With noise small pads are lost earlier.** On meshes of 2400 to 4100 triangles with 0.001 mm of noise the segmentation
itself makes one region of a flat and a step or pad of 0.02 to 0.045 mm: `merge_across` (`recon/merge.py`) joins two regions
as soon as one surface holds both. Before the assembly `sort_out` (`recon/sortout.py`) takes a joined region apart again if
its misfit is above five times the noise. So the steps, which cover half of the top, come back, and the assembly treats them
as it does without noise. Small pads stay joined (2 x 2 mm at heights of 0.02 and 0.045 mm, 6 x 6 mm at 0.02 mm). For them
no pair is left that the assembly could report.

**Edges.** The stored solids of report 39 were compared with the originals edge by edge, 101 complete solids of 47 parts.
(The other three, a sphere and a torus on three meshes, have no edge between two faces.) An edge has no counterpart if more
than half of it is farther than 0.2 mm from every edge of the other solid. Seams are left out.

| Edges of the originals | Number | Without a counterpart in the result |
|---|---|---|
| Creases of 15 degrees or more | 3278 | 0, but see ABC 920 below |
| Creases of 5 to 15 degrees | 79 | **26** |
| Creases of 2 to 5 degrees | 19 | **6** |
| Creases of 0.5 to 2 degrees | 14 | 0 |
| Smooth, but the curvature jumps | 1035 | **66** |
| Show nothing | 67 | 59 (rightly) |

The 98 lost real edges are in 5 solids of 3 parts. In Fusion 133389 (both meshes, 24 → 9 faces) 16 edges with kinks of 2.5
to 15 degrees lie under freeform faces. The new face rounds them over about 0.4 mm, although the fine mesh shows them: its
facets turn by up to 15 degrees there, and by 1.3 degrees inside the faces (median; 6.7 at most). On the coarse mesh the two
are close: up to 17 degrees there, up to 14 inside the faces (median 3.9). ABC 2562 (both meshes, 81 → 48 and 47) lost 29
and 30 tangent edges between drawn faces, SimJEB 205 (124 → 93) seven. With a limit of 0.05 mm Fusion 116576 joins the list
(9 jumps of curvature, 4 creases of up to 8 degrees), and Fusion 132527 with two creases of 0.7 mm length. ABC 920 (coarse)
lost three creases of 55 degrees beside strips of 0.02 mm, too narrow for this count.

So of the 12 complete solids with fewer faces than the original 2 lost only needless edges, 2 lost a needless edge and two
tiny creases, and 8 lost real edges. In the other direction only 15 of 4114 edges of the complete solids have no counterpart
in the original, all in SimJEB 205. In the four partly faceted solids it is 3207 of 4083.

**Simple faces under freeform faces.** The triangles of the freeform regions were offered to all simple surfaces of the same
part, with the rule of section 6. In SimJEB 205, a complete solid, 607 of the 842 triangles of two freeform faces lie on
planes and a cylinder that the part has elsewhere, and in the original file they are planes and a cylinder too. In SimJEB
169 it is 2495 of 7581 triangles in 23 regions; in the original most of them lie on planes, the others on spline faces that
are cylinders to 1.3e-4 mm. In 14 other networks of 9 parts, among them three turbine vanes, it is three triangles in all, a
sliver of 0.04 mm. Such a face is within the tolerance and wrong in kind. That matters for NX and for every later change of
the model.

### 3.5 SimJEB 169, step by step

Its solid has 183 faces in the original file and 2010 in the result. The causes are not what the number suggests:

1. **Two equal planes stay two regions.** They differ by 0.0008 degrees and 0.003 mm. `merge_across` refuses to join them,
   because every triangle of an exact face has to stay in its own narrow band (`recon/meshctx.py:207-211`). Their common
   edge has no determined place (section 7.2). So the assembly fails there and gives one of them to the other and to a
   neighbour. The joined face cannot be meshed, and 987 of the 1016 triangles of both planes stay as facets.
2. **One freeform region covers at least eight true faces**, two of them planes that the part has elsewhere. Its face fails,
   and its 812 triangles stay as facets.
3. **A cylinder of radius 3 mm is stored as a torus** with radii of 7 983 944 and 7 983 941 mm. On paper it is within
   0.003 mm of the true part. In the kernel an angle of 1e-7 is 0.8 mm on it: no point of the face is found to be inside it.
   The kernel's mesh of the face is up to 0.77 mm off; the reason was not found.

| | Faces | Largest distance to the true part, 95 % |
|---|---|---|
| Result of report 39 | 2010 | 0.158 mm, 0.016 mm |
| Two pairs of equal surfaces joined before the assembly | 938 | 0.157 mm, 0.013 mm |
| The freeform region of point 2 offered to the part's own surfaces as well | 466 | not measured |
| Cylinder and sphere in their true type as well | 466 | 0.157 mm, 0.012 mm |

(Sample points against the exact surfaces, as in the benchmark.) So the joint step removes faces, and one face that the kernel
cannot mesh. It does not bring the solid nearer to the true part. 343 of the 466 faces are still facets: 320 triangles of the
freeform region have no surface yet, and one cylinder face failed. No step alone would have been enough.

### 3.6 Where consolidation is the wrong answer

The three coarse parts of 3.1 are a different problem. With more room for the facets the bracket gets 19 faces, as the
original, but edges 0.22 mm off its faces. The B-spline solid gets 6 faces and is *farther* from the true part than before
(0.88 instead of 0.53 mm). The aerofoil got no solid with more room. The mesh does not determine the surface between its
vertices. More facets are the honest answer there.

### 3.7 Joining a reference before the morph

Paired runs of Mode 3 at 0.10 mm, one load case each, a fifth of the nodes held out of the fits. The second run has the same
reference with faces on one surface joined (within 1e-6 mm). The errors are over all nodes.

| SimJEB | Faces | Largest error, mm | Simple faces given up, counted by the given file | Self-intersection check |
|---|---|---|---|---|
| 280 | 132 → 116 | 0.0345 → 0.0345 | 5 → 5 | passed, passed |
| 290 | 235 → 205 | 0.0348 → 0.0340 | 20 → 15 | passed, **not decided** |
| 337 | 414 → 388 | 0.0450 → 0.0429 | 46 → 41 | passed, passed |
| 345 | 419 → 381 | 0.0558 → 0.0420 | 56 → 62 | passed, **not decided** |

(*Simple* means plane, sphere, cylinder, cone or torus; a face is given up when it becomes a spline face. A joined face that
is given up counts with all its pieces.) In SimJEB 337 the largest distance of an edge from its faces grows from 0.012 to
0.024 mm, where 0.025 mm is allowed; in the other three pairs it stays the same. With the undecided check the status of two
runs falls from *success* to *inconclusive*. The faces in question are joined full turns; section 10.3 decides them.

For SimJEB 446 the joined solid was not valid in memory, although the file written from it is valid when read again; it was
not morphed. So a joined reference needs its own acceptance check.

### 3.8 With a little noise

The vertices of all meshes so far lie on the part, up to the rounding of the file. In other files they do not: three
decimals move them by up to 0.0005 mm in each coordinate, computed or measured meshes by more. So every third of the 44
parts of section 6.4 went through the complete Mode 1 once more (15 parts, coarse meshes), with normal noise of 0.001 and of
0.003 mm in every coordinate of every vertex. The last two columns belong to the experiment at the end of this section.

| Part, faces of the original | No noise | 0.001 mm | 0.003 mm | Experiment, 0.001 mm | Experiment, 0.003 mm |
|---|---|---|---|---|---|
| Seven parts with 8 to 22 faces | as the original | the same | the same | - | the same (six run) |
| Spline solid, 6 | 23 | 23 | 23 | - | - |
| Sphere, 1 | 1 | **845** | **742** | 1 | 1 |
| ABC 302, 32 | 32 | > 14 min | **263** | 32, then an error | 32 |
| ABC 1349, 22 | 22 | **49** | **105** | 22 | 46 |
| ABC 1724, 18 | 18 | 18 | **85** | 28 | 87 |
| Fusion 109857, 10 | 10 | > 14 min | > 14 min | 10 | 10 |
| Fusion 132527, 75 | 74 | 72 | **114** | 74 | 658 |
| ABC 2562, 81 | 47 | > 14 min | > 14 min | - | - |

(> 14 min: stopped by the time limit, on a busy computer. The error: the kernel could not mesh one of the faces.)

A few thousandths of a millimetre, far below the tolerance of 0.10 mm, bring needless faces back in 5 of the 13 parts that
finished. Three decimals are enough: of four parts written that way the sphere became 742 facets, ABC 1349 got 25 faces and
Fusion 132527 77; ABC 1724 kept its 18.

**Simple faces disappear under freeform ones.** In the segmentation alone, on all 44 parts, 88 of 778 simple faces lie with
at least 90 % of their triangles under a freeform region at 0.001 mm, and 90 of 669 at 0.003 mm (42 parts; two did not
finish). In ABC 2238 these are 24 of 35 simple faces, with 59 % of the part's area. Without noise there was none, in the
eight parts that were looked at.

**Why.** The program looks for the exact faces of a mesh first (report 36). A face grows in a band of 1e-4 mm round its
surface. The face beside it leaves this band at once, so the growth ends at the true border. With noise nothing fits into
the band. For rounded files there is a second band of 0.005 mm, but it asks for 40 vertices more than the surface has
parameters, and few faces of a coarse mesh have that many. In 23 of the 44 parts with 0.003 mm of noise the program does not
even notice the noise (section 18, no. 14). What follows is the search at the fit tolerance of 0.05 mm. There a cylinder
grows on over the flat beside it, and a chain of tangent faces ends as one freeform region.

**An experiment.** In memory only, the band was made eight times the noise, and the largest residual of a face half of that.
The limits for facets were corrected too (section 18, no. 13). The noise was told to the program.

| Simple faces of the original | 0.001 mm, as it is | Experiment | 0.003 mm, as it is | Experiment |
|---|---|---|---|---|
| In all | 778 | 778 | 669 | 669 |
| Found, with the true type | 619 | 647 | 457 | 528 |
| Found, with another type | 12 | 29 | 6 | 18 |
| Cut, or shared with a neighbour | 59 | 77 | 116 | 95 |
| Under a freeform region | 88 | 25 | 90 | 28 |

This is the right direction, but not yet a repair. Far fewer faces are hidden, and the sphere, ABC 302, ABC 1349 and Fusion
109857 come back to their faces or closer to them. But ABC 1724 and Fusion 132527 get worse. On two parts simple faces were
laid on freeform walls, at 0.003 mm on 21 and 10 % of the part's area (Fusion 133389 and an aerofoil). And in Fusion 116576
the 25 hidden faces stay hidden at 0.003 mm, because its blends are too small for a band of 0.024 mm. A narrower band of
five times the noise gave nearly the same on ten parts. Section 6.6 draws the rule from this, and section 15 makes it a step
of its own.

## 4. Sets instead of fits

### 4.1 Observations

An *observation* is a statement about the original input that no later step may change:

- **a vertex** `y` of the mesh: the surface passes within `tau` = 0.05 mm of it;
- **a point inside a facet** (its centre, the middles of its edges): within `tau` plus the chord height of the surface over
  this facet, but never more than the chord error that the mesh itself shows. Without this limit the condition would exclude
  nothing, because a surface through the corners of a facet is always within its own chord height. With the longest edge `L`
  and the largest curvature `k` this height is about `L^2 k/8` in the middle of an edge, and up to `L^2 k/6` in the middle
  of a facet if the surface curves both ways. The program measures the mesh's chord error across the edges (`facet_cap`);
  for a surface that curves both ways this has to be doubled (report 36, section 2.4; section 18, no. 13);
- **the side**: at every facet the outward normals of the facet and of the surface differ by less than 90 degrees. Facets
  narrower than six times the noise are left out, because noise can turn them over (6.4);
- in Mode 3 **a displaced node**.

With vertices alone a coarse cylinder and the shoulder beside it have all their points on three circles about one axis, and
one torus passes through all three. Without the side, the top and the bottom of a wall thinner than `2 tau`, or the two
sides of a sharp trailing edge, are one face. The program tests the first two today. The third is new: `_holds`,
`same_surface` and `dedupe` compare distances only.

For a set `U` of triangles and a surface type `k` with parameters `p` (which side is material is one of them),

    Set_k(U) = { p : the surface p keeps the tolerance and the side of every observation of U }.

**Statement 1.** (a) `Set_k(A and B together)` is the intersection of `Set_k(A)` and `Set_k(B)`. (b) A larger region has a
smaller set. (c) The set of a union does not depend on the order in which it was put together. (d) Every surface of the set
keeps the tolerance of every original observation: `tau` at a vertex, `tau` plus the allowed chord height inside a facet.

*Proof.* The set is defined by one condition per observation, and the observations of a union are those of its parts. ∎

Between the observations (d) promises nothing; that is checked on the solid. The chord height may depend on the facet and on
the surface, but not on the region. (Today the allowance of turned and drawn faces is that of the whole region,
`recon/meshctx.py:191`; for these (a) to (c) do not hold yet.)

**Statement 2.** If each step is accepted when it stays within `tau` of the *previous result*, then after `n` steps the
error can have grown by `n tau` beyond that of the first fit, and nothing smaller can be promised. If each step is accepted
when its surface is in the set of Statement 1, the error at each observation is at most its tolerance after any number of
steps.

*Proof.* The first bound is the triangle inequality. It is attained by parallel strips at heights 0, `tau`, `2 tau`, ...:
the plane at height `j tau` is within `tau` of the previous plane and holds strip `j`, and after `n` steps it is `n tau` from
strip 0. The second is Statement 1 (d). ∎

*Checked.* 60 strips on an arc of radius 3000 mm, joined one after the other at 0.05 mm: against the previous result the
error grows to 0.43 mm, against the original points it stays at 0.042 mm. The program has three places today where a step is
accepted against the step before (section 18).

### 4.2 Several regions at once

Call a group of regions *possible* if one allowed surface holds them all. Parts of a possible group are possible. The
number of faces is smallest when the regions are divided into as few connected possible groups as can be. (Connected means:
through common mesh edges. A common corner is not enough.)

- **With exact simple surfaces** (two different ones never share an area) "lies on the same surface" is an equivalence. The
  coarsest division is then unique, whatever the order (Rossignac and O'Connor 1989 for cell complexes in general; Jiang et
  al. 2026, Proposition 1, for faces on exactly recognised surfaces). It costs no tolerance. This is the definition of
  needless fragmentation that needs no judgement. For splines with knots it is not unique: two smooth splines can agree on one
  patch and differ beyond a knot.
- **With a tolerance** it is not an equivalence. Take a stepped disc: an outer ring at height 0, an inner ring at 0.08 and
  the middle at 0.16 mm. Each pair of neighbours is possible (0.04 mm), all three are not (0.08 mm). There is no "the"
  coarsest division, only a best one for a stated goal (section 8).
- **Pairs are not enough.** For planes, with distances taken along one direction, it is enough to test all groups of four
  regions, and groups of three are not enough (Helly's theorem in the space of the three unknowns). If only one number is
  unknown and each region allows an interval of it, such as the radius about a given axis, pairs do suffice. For cylinders
  above a smallest radius no fixed number is enough. Example: long upright edges above the 15 corners of a regular polygon.
  With a suitable tolerance one large cylinder holds every 14 of them, and none holds all 15 (checked up to 41 corners).
  Holmsen and Wenger (2017) say the same for lines and planes through convex sets of any shape. So a group is always tested
  as a whole.

### 4.3 The rule: when is an edge needless?

Let `sigma` be the noise of this part's data. Let `S` be a surface that holds a group of regions, and let `a` be **how far `S`
lies, anywhere on the area of a region, from where this region's own data put it**. Section 6 turns this into a number that
contains its own uncertainty. Let `a_min` be the smallest shift that matters: `tau/10` = 0.005 mm if the user says nothing
else, and never less than `sigma`.

| Kind of edge | Condition | What happens |
|---|---|---|
| **Needless** | One surface holds the group, and `a <= a_min` in every region | Joined. If the data show a pattern all the same, the join is listed with `a` |
| **Real, below the tolerance** | One surface holds the group, `a > a_min`, and the data show a pattern (6.2) | Kept. Joined only if its place is not determined and the build fails there (7.2); then listed with `a` |
| **Undecided** | One surface holds the group, `a > a_min`, and no pattern can be seen (few points, much noise) | Kept like a real one. If its place is not determined, the edge gets a stated tolerance (7.2) |
| **Necessary** | Proof that no plane, sphere, cylinder, or cone up to 45 degrees holds both sides (section 5). The proof does not cover tori | Kept. Counts in the lower bound for models without tori (4.5) |

- Where no common surface is *found* but nothing is proved, the edge stays as well. It only does not count in the bound.
- **Joins that the segmentation made itself** are judged by the same table, over all their first regions. Those that are
  real are taken back, and so are those that no surface holds. Undecided ones are the one exception: they stay joined and
  are listed with `a`. On noisy meshes nine out of ten of them are right, and taking them back would cut these faces up
  again (6.4).
- If surfaces of several types hold the group, one that makes the edge needless is enough. The edge is called real only if
  every one of them shows a pattern.
- **The regions are always the first ones**, those that the segmentation found, also after some of them have been joined. A
  later join is measured against the data of every single one of them, not against the last joint surface. Otherwise each
  stage could add another `a_min` (6.1).

**Which surfaces are allowed.** A region whose own surface is a sound plane, sphere, cylinder, cone or torus may be joined
only by one of these five types. A drawn, turned or spline surface may join only regions without such a surface, or regions
whose common edge is a smooth continuation according to the *data* (`not_supported` in `chain_evidence`, report 36, section
2.2). An edge where the data show a jump of curvature is not a smooth continuation. Without this rule a spline face with
enough poles would swallow every fillet. A joint cone or torus must not have a *tip* (a point where it meets its own axis)
in the group or within one edge length beside it, unless one of the regions has a tip there already. Without this rule a
very shallow cone with its tip in the middle joins the flats of a stepped disc.

**Why the significance test does not decide.** A test that finds nothing proves nothing. With 20 points it does not see a
step of 0.02 mm; with 10 000 it sees the rounding of the file. So the join does not ask "is there evidence for a
difference?" but "is there evidence that both are the same, up to `a_min`?" Statistics calls this an equivalence test; in
medicine it is the rule for showing that two preparations of a drug act alike (Schuirmann 1987). The pattern test only names
the reason why an edge stays.

This separates unnecessary fragmentation from edges that no joining can remove. It does not say that every model needs an edge
at this place: in the roof of section 4.5 both edges are necessary for their division, and the best model has neither.

### 4.4 What must be proved

Keeping an edge is safe if its place is determined: the solid stays as accurate as it was. An edge without a determined
place is the exception. The assembly can fail there; only then, and only if one surface holds both, are the two regions
joined, and the loss is listed (7.2). So the proofs of section 5 are not needed in normal operation. They are needed for the
claim that a result has as few faces as possible. What normal operation needs is a witness for every edge it *removes*: a
surface, tested at all observations, that moves nothing by more than `a_min`.

### 4.5 How few faces?

To find the least number is hard in the strict sense. Already "is there a convex surface of at most `g` spherical or flat
patches within a tolerance of given points in convex position?" is NP-hard, even if only misses of 100 times the tolerance
count (Buchin et al. 2007, stated there without proof). So the honest answer has three numbers: the faces found, a proved
lower bound, and the gap.

**Statement 3 (bound for joining).** Let regions be given, and let every face be a connected union of regions. Two regions are
*neighbours* if they share an edge or a corner. (A corner has to count here: within the tolerance it can open into a short
edge.) Mark two regions as *incompatible* if it is proved that no allowed surface holds both; undecided pairs count as
compatible. Then:

(a) Remove from the graph of neighbours every link between incompatible ones. The number of faces is at least the number of
connected pieces that remain.

(b) Within such a piece it is at least the size of the largest set of mutually incompatible regions, and the bounds of the
pieces add up.

*Proof.* All regions of a face are compatible with each other (Statement 1 b). So no link inside a face was removed, and a
face, being connected, lies in one piece. That gives (a). Two incompatible regions lie in different faces. That gives (b)
within a piece, and since no face reaches into two pieces the bounds add up. ∎

In the report of the program the regions are the faces of the delivered solid. The bound says that no *joining* of these
faces does better. The proofs of section 5 do not cover tori. So the *proved* number holds only among models whose faces are
planes, spheres, cylinders and cones up to 45 degrees, and the report of the program says so. *Example.* Two bands of a cone,
each 5 mm long with a slope of 0.05, meet in a waist of radius 10 mm. The proof excludes every cylinder and every cone up to
45 degrees at 0.05 mm. One torus holds both bands within 0.041 mm.

Nor does the bound exclude a different division:

**Counterexample.** The roof `y = -0.03 |x|` with a tolerance of 0.10 and the regions [-60, -5], [-5, 5], [5, 60]. Each fits
one line (0, 0.075, 0). No two do (0.138, 0.138, 0.825). Yet two lines are exact, because their border at 0 cuts the middle
region.

A bound for *every* division would have to limit how much a single surface can hold (Statement 4, appendix A.7). For planes
this can be computed exactly, but the simple way costs the fifth power of the number of points (Chin, Cai and Neumann 2018,
proof of Theorem 2). For curved types no ready method was found. So the program reports Statement 3 and says what it means.

### 4.6 For which geometry?

The sets, the size `a`, the choice and the loop of section 13 do not depend on the type of a surface or on the kind of part.
The limits are these. Proofs exist for planes, spheres, cylinders, and cones up to 45 degrees, not for tori (section 5).
Drawn, turned and freeform faces are joined only by the rule on allowed types (4.3); such a join was not carried out in any
test. A fillet with a changing radius and a lofted wall are freeform faces here. The tests used 12 constructed parts, 32 parts
of ABC and Fusion 360, brackets of SimJEB and three turbine vanes. Scanned parts were not looked at (section 17).

### 4.7 One form for all simple surfaces

Every decision above compares surfaces of different types on the same data. With the usual parameters (axis, radius, centre)
this goes wrong at the limits: a cylinder is a torus with an infinite ring, a plane is a sphere with an infinite radius. A
search ends somewhere on the way to infinity, and the program then stores a cylinder of radius 3 mm as a torus of 8 km (12.1).
One form without such limits covers all five types: *a line or a circle, the profile, turned about an axis*.

| | |
|---|---|
| `q`, `n`, `t`, `b` | A point of the surface near the data, the outward normal there, the direction of the profile there, `b = n x t` |
| `psi` | Tilt of the axis against `t`, in the plane of `n` and `t` |
| `kap` | 1 / distance from `q` to the axis, measured across the axis, positive if the axis lies on the side of `n` |
| `k1` | Curvature of the profile |

For a point `X` let `x = X - q`, `xn = x.n`, `xt = x.t`, `w = x.b`, `c = cos psi`, `s = sin psi`. Then

    u  = xt c + xn s,     v = xn c - xt s,     f = (kap/2)(v^2 + w^2) - v,     v1 = -2 f / (1 + sqrt(1 + 2 kap f)),
    yt = u c - v1 s,      yn = u s + v1 c,     g = (k1/2)(yt^2 + yn^2) - yn,   d  = -2 g / (1 + sqrt(1 + 2 k1 g)).     (19)

**Statement 22.** (a) `d` is the distance of `X` from the surface, positive on the side of `n`, as long as the nearest point
of the profile's circle or line lies on the same side of the axis as `q`. (b) The five types are special cases:

| Type | Condition | Free parameters |
|---|---|---|
| Plane | `kap = k1 = 0` | 3 |
| Sphere | `kap = k1`, `psi = 0` | 4 |
| Cylinder | `k1 = 0`, `psi = 0` | 5 |
| Cone | `k1 = 0` | 6 |
| Torus | none | 7 |

(c) So plane, cylinder, cone and torus contain each other in this order, and so do plane, sphere and torus. If the search for
a richer type also starts from the best simpler surface, it never ends with a larger sum of squares.

*Proof.* (a) `u` runs along the axis, `v` across it in the plane of `n` and `t`, `w` perpendicular to both, and the axis is
the line `v = 1/kap`, `w = 0`. Turning `X` about the axis into the plane `w = 0`, on the side of `q`, keeps `u` and gives
`v1 = (1 - sqrt((1 - kap v)^2 + kap^2 w^2)) / kap`. The root is `sqrt(1 + 2 kap f)`, and multiplying by `1 + sqrt(...)`
gives the form in (19). `yt` and `yn` are the same point along `t` and `n`. The profile touches `t` at `q` and has its
centre at `yn = 1/k1`; the same step gives `d`. (b) follows by putting in the conditions; the parameters are the six of `q`,
`n`, `t` and the three numbers, less the ways to move `q`, `n`, `t` without changing the surface. (c) The start is a surface
of the richer type, and the search only accepts steps that lower the sum. ∎

Nothing is divided by a curvature, so (19) stays exact down to a curvature of 0. The idea of such parameters is that of
Lukács, Martin and Marshall (1998) and Marshall, Lukács and Martin (2001), who give a separate approximate form for each type.
The exact derivatives of `d` with respect to all parameters follow from the chain rule.

*Checked.* On 300 random surfaces per type (19) agrees with the program's distances to a relative 4e-14 or better, and the
derivatives agree with differences. At a radius of 1e9 mm the distances are still exact to rounding.

## 5. Proof that no surface fits

A failed fit proves nothing: the fit may have stopped early. For planes, spheres and cylinders of any size, and for one
nappe of cones up to 45 degrees, there is a real proof. It covers *all* of them, wherever they lie.

Seen along its axis a cylinder is a circle, and "this circle is within the tolerance of these points" becomes a list of
linear inequalities (Statements 5 and 7; for cones Statement 8). Only the direction of the axis has to be searched, for
cones the slope as well. The directions are divided into small ranges, called *cells*. If the inequalities of no cell have a
solution, no such surface exists. The answer of the solver is checked afterwards by a sum that bounds its own rounding error
(Statement 10). A quick first test excludes all quadrics at once with one eigenvalue problem (Statement 9).

*Checked.* 21 327 cells that contain a surface that fits: none was refused. For two pieces of radius 10 and 10.2 mm on one
axis the proof takes 1.6 s for cylinders and 78 s for cones. It succeeds for tolerances up to 88 to 98 % of the smallest
distance that a search found. A few points are often enough to show the contradiction: six in three examples. Tori, turned,
drawn and freeform surfaces are not covered, and for cones many cases stay open in the time given.

Normal operation does not need these proofs (4.4). They serve the claim that a result has as few faces as possible. The
derivation is in appendix A.

## 6. Real or needless: how far does the surface move, and is there a pattern?

### 6.1 The size `a`

Let region `j` have its own surface `S_j`, fitted to all of its own vertices by least squares. For a point `x` of the region's
area (its vertices, the centres of its facets, the middles of its edges) let `d(x)` be the distance of the joint surface
along the outward normal and `d_j(x)` that of `S_j`. Then

    a_j = largest value of  | d(x) - d_j(x) | + 3 s_j(x)  over the area of the region,     a = largest a_j,        (11)
    s_j(x)^2 = sigma_j^2 * D(x) (D^T D)^-1 D(x)^T.

`D` holds the derivatives of the distances of the region's vertices with respect to the parameters of `S_j`, `D(x)` those at
`x`, and `sigma_j` is the larger of `sigma` and the region's own misfit. So `s_j(x)` is the usual standard error of the own
surface at `x`, and `a` says: *with this uncertainty included, the joint surface is at none of these points farther than `a`
from where the region's data put it.*

- For a step of height `h` between two equal flats the best common plane is `h/2` off at the edge, so `a` is `h/2` plus the
  error. For a small pad on a large flat it is about `h`.
- **The area counts, not only the vertices.** In ABC 2556 the vertices of a flat disk all lie on its rim, and the torus beside
  it holds them to 1e-6 mm. In the middle of the disk it is 0.08 mm away. A rule that looks at vertices joins the disk with
  the torus. An earlier version of this method did.
- **Few points make `a` large by themselves**, because `s_j` grows. A small region with its own surface needs no extra rule.
- **The first regions count.** A joined region keeps the list of the regions it was made of, and `a` is always taken over
  these, each with its own surface. Otherwise the shift adds up, as in Statement 2. In a test with five flats, each larger
  than the one before and 0.0046 mm higher, three joins in a row were needless when each was measured against the last joint
  surface (`a` at most 0.0045 mm). Taken at once the five are real, with `a` = 0.015 mm.

**The own surface.** A plane that holds all vertices of the region within `3 sigma` is taken at once. Otherwise: of the
types that hold them about equally well (misfit at most three times the smallest, or at most `sigma`) and have all facets on
one side, take the one its *facets* are closest to; of several about as close (within 20 %, or `2 sigma`) the first in the
order plane, sphere, cylinder, cone, torus. (Two rows of vertices on half a cylinder are also on a sphere and on a cone.) It
needs at least one vertex more than it has parameters.

**The own surface cannot be worse than the joint one** on the region's own vertices, because it is the best one for them. If
the joint surface fits them clearly better (misfit less than a third), the search for the own surface had stopped at a wrong
place. Then it starts once more from the joint surface.

**All fits here, of the own and of the joint surfaces, are least-squares fits over *all* vertices**, in the form of 4.7. The
program's own fit (`fits.fit_type`) is not: it uses at most 300 vertices of a curved region, and spheres come from a closed
formula. For a small pad on a flat this sphere misses the points twelve times as much as the best one. It serves as a start.

**Loose triangles, or a patch of a freeform region,** count as a region of their own. If one of the five types holds their
vertices within `3 sigma`, the rule above gives their own surface.

**A region without one:** low powers on it (degree 3 from 14 vertices, 2 from 9, 1 from 6) are fitted to what the joint
surface leaves over. `a` is the largest value of this fit on the area plus three standard errors, but at least the largest
distance of one of its vertices from the joint surface, less `4 sigma`, because low powers do not see a narrow bump. With
fewer vertices nothing can be estimated. Then the region joins only if its vertices are within `3 sigma` of the joint
surface and another region of the group has its own surface of the same type. This is the only join that rests on "no
difference seen" instead of a small `a`: the shift can reach `3 sigma`. The report lists it.

**The noise** `sigma` is the median misfit of the sound regions with at least three spare vertices, never below the rounding
of the file. (*Misfit*: the root of the sum of squares divided by the number of spare vertices, that is, vertices less
parameters. `misfit.noise` in the program is another number, a lower quartile over all regions.) With fewer than three such
regions it is unknown. Then no edge is called needless, and the report says so. In all other rules, (12) included, the
rounding of the file takes its place. (Without any floor the pattern test finds this rounding: of twelve exact spheres cut
in two it called four real.)

### 6.2 The pattern test

It names the reason why an edge stays: real, or undecided. Fit one surface of the joint type by least squares to all vertices
(or nodes) of the group: `n` observations, `p` parameters, residuals `e`. Take as functions the changes that the parameters of
the joint surface can make, and for every region the changes that the parameters of its *own* surface can make, on this region
and zero elsewhere (for two flats: 1, x, y on each). Let `m` be the number of independent ones, `e_1` the part of `e` that
they describe, and `e_2` the rest.

**Statement 11.** Let `n > m > p` observations deviate from one true surface of the joint type by independent normal errors of
equal size, and let the joint surface be fitted to exactly these observations by least squares with equal weights. Then

    F = ( |e_1|^2 / (m - p) ) / ( |e_2|^2 / (n - m) )                                                       (12)

has, for small deviations, the F distribution with `m - p` and `n - m` degrees of freedom.

*Proof.* For small deviations the fit is linear and `e = (I - P) z`, `P` the projection on the changes that the `p` parameters
make and `z` the errors. That space lies in the space of the `m` functions, with projection `K`. So `e_1 = (K - P) z` and
`e_2 = (I - K) z` are projections of `z` on perpendicular spaces of dimensions `m - p` and `n - m`. ∎

For regions whose own surfaces are of the joint type this is the test of Chow (1960) whether two regressions are one. The
denominator never falls below `sigma^2`, so that a file without noise does not turn 1e-9 mm into evidence. Where `sigma^2`
takes its place, the noise counts as known, and 1000 stands for `n - m`. The level is 1e-6.

- Only vertices and nodes are observations here. Points inside a facet repeat its vertices.
- The surface must be the least-squares surface of exactly these observations. With a surface from elsewhere (one with the
  smallest largest distance, or one that the part already has) the test raises a false alarm in 47 to 100 % of the cases with
  400 points or more, and in 5 % with 100 points.
- For a single face, which deformation may have changed, the functions are low powers along it and waves around its axis.
- Functions that agree to one part in a thousand count as one. The own surfaces are not exactly the joint one, so the changes
  they can make differ from those of the joint surface by tiny amounts, and these are the residuals themselves. If they count
  as one more function, they explain everything: a flat with 0.01 mm of noise, cut in two, was then called real with a chance
  of 1e-217.

*Example.* Two flats of 20 x 20 mm, 200 points each, noise 0.003 mm, step 0.02 mm. One plane holds all points within 0.016
mm. `|e_1|^2` = 0.0098, `|e_2|^2` = 0.0035 mm², `F` = 371; the limit at 1e-6 is 10.6. There is a pattern, and `a` = 0.012
mm: a real step. Without the step `F` = 0.8 and `a` = 0.002 mm: needless.

**How small a step can be seen** between two equal flats, at the level 1e-6 with a chance of 90 %:

| Points in all | 20 | 40 | 100 | 200 | 1000 | 5000 |
|---|---|---|---|---|---|---|
| Smallest visible step, in units of the noise | 11 | 5.4 | 2.9 | 2.0 | 0.85 | 0.38 |

With few points nothing is visible, with many everything, down to the rounding of the file. This is why `a` decides and (12)
only explains. A test can also be built so that it keeps too many edges: in the simulations of Bubna and Stewart (1998), with
25 points on each side, a rule that asks whether the parameters of the two separate fits agree joined only 15.4 % of the
patches that belonged together, a Bayesian rule about 99 %.

### 6.3 Loose triangles and grazing surfaces

A flat that only grazes a freeform wall also holds a patch of it within 0.05 mm. A test of distances takes such patches
over: in one trial 290 triangles in 2 patches, 202 in 28 and 697 in 6. Two tolerances tell them apart from pieces of a true
flat.

**Statement 12.** Let a wall have the height `k x^2/2 - c` above a flat, `k > 0` and `c` any number, and let it be straight
in the other direction. Let `0 < q < 1`. Take a strip of it within `t` of the flat in its whole width, not cut off by the
border of the region. The widest connected strip within `q t` takes at most the share `sqrt(2q/(1+q))` of this width.

*Proof.* Up to the factor `sqrt(2/k)` the widths are as follows. For `c <= t` there is one strip within `t`, of width `2
sqrt(c + t)`; for `c > t` there are two of width `sqrt(c + t) - sqrt(c - t)`; the same with `q t` in the place of `t`. For
`c <= q t` the share is `sqrt((c + q t)/(c + t))`, which grows with `c` up to the value stated. For `q t < c <= t` the inner
strip is split in two; its width falls and the outer one grows, so the share stays below half of that value. For `c > t` the
share is `q (sqrt(c+t) + sqrt(c-t)) / (sqrt(c + q t) + sqrt(c - q t))`, at most `q`, because the square root is concave. ∎

With `q` = 1/10 the largest share is 0.43. For a dome it is at most `2q/(1+q)` = 0.18 of the area, for a wall that crosses
the flat at an angle 0.10. On a true flat it is near 1. **So a patch is looked at only if the largest connected part of it
within `tau/10` (or `3 sigma`, if that is more) has at least half of its area.** Only this inner part is judged by (11), and
only it is taken over. The rest may lie up to `tau` away from the surface; it stays loose. If the noise is above `tau/21`, `q`
passes 1/7 and the limit has to rise with `sqrt(2q/(1+q))` (not tested).

The bound does not cover saddles, walls that are nearly flat themselves, walls that bend both ways (0.65 and more), and strips
that the border of the region cuts off (0.60 if it runs beside the crest). Such a patch can pass. That does no harm, because
only the part within `tau/10` is taken over.

### 6.4 Tests of the rule

All noise here is artificial: normally distributed, independent, and equally large in every coordinate of every vertex.
Several types can hold a group. Then the mildest verdict of all types counts: needless before undecided before real.

**Constructed cases.** 10 or 20 runs each with noise, one without. The rule was told the noise. "Needless" is the only answer
that joins.

| Case | No noise | Noise 0.003 mm | Noise 0.01 mm (`a_min` = 0.01) |
|---|---|---|---|
| Two flats 20 x 20 mm, 225 points each, no step | needless | needless | needless |
| the same, step of 0.005 mm | needless, `a` 0.0025 | needless, `a` 0.0042 | needless 16, undecided 4 |
| the same, step of 0.01 mm | real, `a` 0.0050 | real | undecided 10, real 9, needless 1 |
| the same, step of 0.02 mm | real | real | real |
| the same, crease of 0.05 degrees | needless, `a` 0.0044 | needless | needless |
| 20 points each, no step | | undecided 19, needless 1 | |
| Pad 2 x 2 mm on 40 x 40 mm, height 0 | needless | undecided | |
| the same, height 0.01, 0.02 and 0.04 mm | real | real | |
| Flat with a tangent fillet, R 20 over 5 degrees, R 100 over 3 degrees | real | real | |
| Halves of a cylinder, R 25, 10 and 3 | needless | needless 39, undecided 21 (18 of them for R 3 with 12 segments) | |
| the same, radii 0.005 mm apart | needless, `a` 0.0025 | undecided 41, real 19 | |
| the same, radii 0.01 and 0.02 mm apart | real | real | |
| Wall 0.04 or 0.08 mm thick, wedge of 1 degree: both sides | | never joined (noise 0.001 mm) | |

The step of 0.01 mm lies exactly on the limit: `a` is half of it, and `a_min` is 0.005 mm. So smaller steps between two equal
flats are joined, larger ones are kept.

**True parts.** The meshes of 44 CAD parts, split along the true faces: 1628 pairs of touching simple faces. In addition the
487 simple faces with at least 12 triangles (fine meshes: 506) were cut in two. The limit for facets (4.1) was the chord
height given to the mesher. The noise the rule had to estimate itself: for 0.003 mm it found 0.0025 to 0.0034 mm, for 0.01
mm 0.0082 to 0.0112 mm. In 13 parts with few faces or few vertices it stays unknown, and nothing is joined there.

| Noise, mesh | Pairs joined | Pairs called real | Pairs undecided | Cuts joined | Cuts called real |
|---|---|---|---|---|---|
| none, coarse | 9 of 1628 | 30 | 5 | 481 of 487 | 0 |
| 0.003 mm, coarse | 0 of 1628 | 29 | 14 | 109 of 487 | 0 |
| 0.01 mm, coarse | 0 of 1628 | 16 | 28 | 7 of 487 | 0 |
| 0.003 mm, fine | 0 of 1628 | 33 | 9 | 156 of 506 | 0 |

- **Nothing was joined wrongly.** Without noise nine pairs were joined. Eight are pairs on one plane in the constructed
  bracket. The ninth are two planes in Fusion 132527 that meet at 0.013 degrees; one plane holds both within 0.0001 mm (`a`
  0.00005 mm). With noise the eight stay undecided.
- Only 42 to 44 of the pairs have a common surface within the tolerance at all, as far as the least-squares search finds
  one. (A longer search finds one for at least 8 more; these edges stay.)
- The price: with noise most needless edges stay, because a face has few vertices. At 0.003 mm these are 378 of the 487 cuts
  on the coarse meshes and 350 of 506 on the fine ones.
- **No cut face was called real**, as the level 1e-6 of Statement 11 promises.

**All pieces of a part at once.** The simple faces with at least 12 triangles were cut into up to four pieces, and `grow`
(13.1) had to put them together again. Without noise the 1758 pieces of 633 faces became 650 groups, in 36 of 42 parts
exactly the faces. (Two of the 44 parts did not finish in 28 minutes.) In the bracket the faces on one plane came together
as well, which is right (12 groups for 18 faces). In five parts 23 pieces of 3 to 6 triangles stayed apart: a sphere or a
plane holds their few vertices as well as their cylinder does, so the rule is undecided. No two pieces of different surfaces
were joined. With 0.003 mm of noise on the fine meshes hardly anything was joined (1815 pieces, 1729 groups; three parts did
not finish), again nothing wrong: a quarter of a face says too little, and `grow` goes in steps of two groups, each of which
has to be needless by itself.

**Two limits that had to be raised.** A first version of the side test (4.1) left out only facets lower than three times the
noise. In one part a single facet of 697, measured as 0.011 mm high, had been turned over by 0.003 mm of noise. That
excluded the right torus, and the rule called a cut torus real. Of facets that are in truth lower than half the noise 2 to 3
% look higher than three times the noise and are turned over; higher than six times it is about one in 100 000. The other
limit is the chord height in the middle of a facet. With `L^2 k/8`, which the program allows there, no surface held the two
halves of a sphere with 742 triangles; with `L^2 k/6` one does.

**The program's own networks** of seven parts (eight meshes): joined were exactly the 106 loose triangles of r022 with the
cone beside them (`a` below 1e-5 mm) and the two pairs of SimJEB 169 (0.00025 and 0.00027 mm). Kept were the disks of ABC
2556 (`a` 0.081), twelve pairs of cylinder and cone in ABC 920 (0.012), and the steps and pads of 0.02 mm (0.010 to 0.017).
An earlier count on 92 networks of complete results (44 parts, 3292 touching pairs) found no two touching regions on one
surface. So the new joins of steps 3 and 4 (13.2) leave complete solids alone.

**The joins that the segmentation made itself**, as far as they are still there after `sort_out`, on the coarse meshes of
the 44 parts. Each was judged with all its first regions at once. (9 and 12 more joins gave a freeform region; they are not
counted here.)

| Noise | Joins | Needless | Undecided | Real | No simple surface holds all |
|---|---|---|---|---|---|
| none | 7, in 5 parts | 0 | 6 | 1 | 0 |
| 0.003 mm | 158, in 26 parts | 10 | 138 | 7 | 3 |

Of the 138 undecided ones 125 lie on one true face and 13 join different faces. So an undecided one stays and is listed
(4.3). Of the 10 that would be taken back 6 join different faces. 4 lie on one true face, three of them on a turned face
that no simple surface is. No limit on `a` separates right from wrong here: the right ones reach 0.9 mm, the wrong ones
start at 0.009 mm. Without noise 3 of the 6 undecided ones join a cylinder and a cone of ABC 920 (`a` 0.053 to 0.056).

**Loose triangles.** Four surfaces that only graze a freeform wall, on two meshes and at three noise levels: 140 false
patches, none taken over (largest share 0.06, where 0.5 is asked for). A true flat strip inside a smooth wall was found if
it was 20 or 8 mm wide (6 of 6 runs each), mostly if it was 4 mm wide (5 of 6), and hardly at 2 mm (1 of 6). In SimJEB 169
the region that failed gives 492 of its 812 triangles to two planes and two cylinders of the part (`a` below 1e-4 mm, shares
1.00). Beside two other regions the part has two planes that differ by 0.009 degrees, one with 72 triangles and one with 2.
The rule gave the loose triangles to the first (`a` 0.003 and 0.005). For the second it stayed undecided (0.08), because two
triangles say too little about a plane.

### 6.5 Deformation

The nodes on 229 of the 321 cylinder faces of SimJEB 290, 345 and 446, before and after the load (those with at least 40
nodes, none of them a full turn). After the load all 229 still fit one cylinder within 0.05 mm (largest 0.037 mm). In 153
the misfit really grew, to more than three times the value before plus 0.001 mm. The test names 149 of these. It also names
61 of the 76 others, and 18 of the 229 before the load: rounding is not normal noise, and the nodes of a real mesh have
patterns of about 1e-4 mm of their own. So the size has to decide here as well. (As a control of the formula, 687 sets with
an ideal cylinder and artificial noise went through the same fit: none at 1e-6, 5 below 1 % where 7 are expected, 33 below 5
% where 34 are expected.)

| Changed cylinders that the test names, with a largest misfit above | 0.001 mm | 0.005 mm | 0.01 mm | 0.02 mm | 0.05 mm |
|---|---|---|---|---|---|
| Faces, of 229 | 149 | 81 | 39 | 8 | 0 |

A limit has a price. With the largest value of `e_1` as the size, 84 of the 229 faces would have to become freeform faces at
a limit of 0.005 mm, and 43 at 0.01 mm. Section 11.3 proposes to report first and to change the default only if the user
wants it.

### 6.6 Simple faces first, at the noise

The rule for joins compares regions that exist. With noise it cannot join much (6.4), and many simple faces never become a
region (3.8). So it matters more that a face is found in one piece from the start. The program has the way: a band so narrow
that the next face leaves it at once (report 36). Only its width has to come from the noise instead of a fixed number:

    b(n) = sigma sqrt(2 ln(n / alpha)).                                                                     (20)

**Statement 23.** (a) Let the `n` vertices of a face have normal errors of size `sigma` along the normal of its surface.
With a chance of at least `1 - alpha` all of them lie within `b(n)` of it. (b) Beside a flat, a cylinder of radius `R` that
touches it stays within `b` of the flat's plane over a length of `sqrt(2 R b)`, up to higher order in `b/R`.

*Proof.* (a) A normal error is larger than `x` with a chance of at most `exp(-x^2 / (2 sigma^2))`. For `x = b(n)` that is
`alpha/n`, and there are `n` vertices. (b) At the length `s` from the line of contact the cylinder is `R - sqrt(R^2 - s^2)`,
about `s^2/(2R)`, away from the plane. ∎

With `alpha` = 0.001 the band is 4.8 `sigma` for 100 vertices and 5.3 `sigma` for 1000. While a face grows from a few
triangles its surface is not exact yet, so there twice the band is allowed. (The experiment of 3.8 had 8 `sigma` for the
growth and 4 `sigma` for the finished face.) By (b) the error at the border of a face falls only with the root of the band.
For a blend of radius 5 mm it is 0.7 mm at the fit tolerance, 0.5 mm at a band of 0.024 mm (0.003 mm of noise), and 0.03 mm
at the band for exact meshes. This is why the experiment helps, but does not reach the result of an exact mesh.

- **The noise** is known after a first pass, from its sound regions (6.1). If `2 b(n)` is wider than the band that was used,
  the search for exact faces runs once more.
- **A face found this way is a candidate, not a result.** On a freeform wall the wide band also finds simple surfaces that
  are none (3.8). So it has to win against the freeform face in the choice of section 8, where the whole network counts.
- **Its limit.** At `sigma` = 0.005 mm twice the band is as wide as `tau`, and nothing is gained any more. Small blends are
  lost earlier: the facets beside a face must leave the band clearly, and in Fusion 116576 they do not at 0.003 mm.
- **What it can hide.** A step lower than `b(n)` can be swallowed while a face grows. If enough vertices show it, the
  pattern test on the finished face finds it (6.2).

## 7. Edges follow from faces

### 7.1 How far an edge moves when its faces move

**Statement 13.** (a) Two faces meet at a point where their normals form the angle `alpha`. If each moves by at most `delta`
along its normal, the edge moves by at most `delta / min(sin(alpha/2), cos(alpha/2))`: exactly for planes, to first order
for curved faces, as long as `4 K delta` is small against `tan(alpha)^2` (`K`: difference of the curvatures across the edge)
and the movement itself is small against the radii of curvature of both faces. (b) If the faces touch smoothly along the
edge, their curvatures across it differ by `K`, and each moves by `delta` in the opposite direction, the edge moves by `2
sqrt(delta / K)`, or the faces no longer meet.

*Proof.* (a) In the plane across the edge the new position `x` solves `n_1.x = d_1`, `n_2.x = d_2`, so `|x|^2 = (d_1^2 +
d_2^2 - 2 d_1 d_2 cos(alpha)) / sin^2(alpha)`. This is a convex function of `(d_1, d_2)`, largest at a corner of the square:
`d_1 = -d_2` gives `delta / sin(alpha/2)`, `d_1 = d_2` gives `delta / cos(alpha/2)`. (b) The distance of the two surfaces
beside the edge is `K x^2 / 2`; it equals `2 delta` at `x = 2 sqrt(delta/K)`. ∎

### 7.2 Most necessary edges have a determined place

**Statement 14.** Seen across their common edge let `A` and `B` be strips of widths `L` and `l` on two planes whose outward
normals form an angle `alpha <= 90` degrees, and let their observations lie within `delta < tau/2` of these planes. If no
plane holds both within `tau`, every change of the two planes that is at most `delta` over their own strips, a tilt
included, moves the edge by less than

    delta w / (tau - 2 delta),        w the smaller of the two widths.

*Proof* (small angles). Let `B` rise above the plane of `A` with the slope `m`. The plane `y = m l (x + L/2) / (L + l)` is
within `m L l / (2 (L + l))` of both strips, so within that plus `delta` of all observations. As it does not hold them, `m >
2 (tau - delta)(1/l + 1/L)`. Let the edge move by `x` into `B`. There the new plane of `B` is within `delta` of the old one,
and the new plane of `A`, continued beyond its strip, within `delta (1 + 2x/L)`. So `m x <= 2 delta (1 + x/L)`, and with the
bound for `m`: `x (tau - 2 delta)(1/l + 1/L) < delta`. Since `1/l + 1/L > 1/w`, this is the claim. (`x > l` is impossible:
there the changes add up to at most `2 delta x (1/l + 1/L)`, less than `m x`.) The other direction is the same with `A` and
`B` exchanged. ∎

The proof holds for all faces that lie *opposite* their common edge, that is, if every point of them has its foot on the edge
(`L`, `l`: their largest distances from it). A line from the farthest point of `A` to a point of `B` then crosses the edge.

*Checked* up to 90 degrees with 86 000 random pairs of strips, 0.3 to 100 mm wide: the edge moved by at most 0.99 of the
bound. With `delta = tau/10` the edge moves by less than an eighth of the width of the narrower region.

The converse is the useful part. **If two faces lie opposite their common edge, their outward normals form an angle of at
most 90 degrees, and a change of `delta <= tau/3` can move the edge by more than the width of the narrower one, the edge is
never necessary.** There is a test for every outline, and for curved surfaces too: if the two surfaces are nowhere farther
than `2 delta` apart over the smaller region, and their outward sides agree there, the surface of the other region holds the
observations of this one within `3 delta <= tau`. Here `delta` is the uncertainty that comes from the noise, not the
tolerance: the larger of `tau/10` and the largest distance of an observation of the two regions from its own surface (with
many vertices three to four times `sigma`). If that is more than `tau/3`, the test says nothing.

Two kinds of edges can be necessary and still have no determined place. One is the *knife edge*, because its two sides must
not become one face: at 0.5 degrees a change of 0.005 mm moves it by 1.1 mm. The other lies between faces that run off
sideways. Example: an edge from (0, 0) to (0, 10) mm, a triangle with the third corner (-20, -30), beside it a face with the
corners (5, -30) and (30, -20), and 0.556 degrees between them. No plane holds both within 0.05 mm, yet a change of at most
`tau/3` over the two faces takes the edge off the second one.

The two planes of section 3.5 meet at 0.0008 degrees. If one of them moves by 0.05 mm, their edge moves by 3.6 m. No
assembly can place such an edge. It has to be removed *before* the assembly, by joining the two regions. This makes
consolidation a condition of a stable network, not a cosmetic step after it.

Between curved regions the edge moves to where the distance of the two surfaces has grown to `2 delta`. With smooth contact
that is Statement 13 (b): for `delta = tau/10` up to 47 % of the width over which the distance reaches `tau - delta`. For
pairs with a freeform region `boundary.undetermined` answers the question.

**A real, undecided or necessary edge without a determined place** is not removed. It keeps the place that the mesh gives it
(the smoothed border of the labels), and its tolerance says how uncertain that is. Only if the build fails there, and only
if one surface holds both regions, are they joined, and the loss is listed. Where no surface holds both, as at a knife edge,
nothing is joined: if nothing else can be built, one of the two regions stays without a surface.

### 7.3 Why one face after the other fails

**Statement 15.** The rim of a cylinder of radius `R` is a regular polygon of `n` segments with its corners on the circle;
`h = R (1 - cos(pi/n))` is the height of a chord. The right cylinder is `h` away from this polygon, and no cylinder about
nearly the same axis is nearer than `h/2` (that one has the radius `R - h/2`; checked numerically). So a rim that is kept as a
polygon is within a budget `b` of the right cylinder only if `n >= pi / arccos(1 - b/R)`, about `2.2 sqrt(R/b)`, and of any
such cylinder only if `n >= pi / arccos(1 - 2b/R)`, about `1.6 sqrt(R/b)`.

At `b` = 0.0125 mm (the share of one face, report 39) that means 100 segments for `R` = 25 mm, and still 71 for the best
wrong cylinder. Usual meshes have 26, with `h/2` = 0.09 mm. So every cylinder is refused, facet after facet, as long as the
rim is kept. If the cylinder and the faces at both ends are replaced together, the new rim is their intersection. It is a
circle through all `n` corners, and the error is zero. (Checked: R 25, n 26: chord height 0.18 mm, refused; replaced
together: 4e-15 mm.) As long as the rim has fewer segments than that, no path of single replacements with kept edges leads
from one valid solid to the other. The step has to be made at once.

### 7.4 What has to be changed, and what has to be checked

ReShape already has the right representation for this. The assembly gets *regions* (a label per triangle) and *surfaces*. If
every region has a simple surface, edges, corners and rims are computed from the surfaces in every build, and the mesh
borders only tell where to look. As soon as one region is freeform or has no surface, the borders of the regions on the mesh
decide which edges and corners exist, and the edges run through border points that are moved onto the surfaces
(`kernel/build.py`). So a joint replacement of any number of faces with their common edges is one change of labels and
surfaces, followed by one build. No invalid state in between is ever built. Three rules follow:

- **Coordination is automatic.** A new surface for a group of triangles takes them away from all regions that held them, and
  these must be replaced or cut down in the same step (section 8).
- **The borders have to follow.** A joint replacement also gives the triangles along the new borders to the surface that holds
  them, because beside a freeform region these borders become the edges. Between two simple regions `refine` in
  `recon/partition.py` does this today. It leaves out every border with a freeform region. There only `_give` in
  `recon/sortout.py` moves triangles, and only to the simple surface. The rest is new.
- **The whole solid is checked, not only the changed part.** In principle an edge between two unchanged faces stays. In
  practice the assembly chooses its cells for the whole part, and a change in one place can alter a face elsewhere.

## 8. Choosing among alternatives

### 8.1 The problem

Candidates are pairs of a connected set of triangles and a surface that holds it. For every candidate `c` there is a variable
`x_c`, 0 or 1.

    every triangle belongs to at least one chosen candidate, or to the candidate "no surface";
    x_c + x_d <= 1        if c and d share a border without overlapping, the assembly would not give them one surface, and
                          at a place of the border farther than rho from its ends provably no point within rho is within
                          the edge budget of both;
    x_c + x_d + x_f <= 2  if round a corner of the mesh each of c, d and f holds a triangle that the other two do not hold,
                          the triangles of each hang together there by common edges, together they hold all, no two of
                          them would get one surface, and provably no point within rho of it is within the edge budget
                          of all three;                                                                                (13)
    y_K >= x_c            for every c in K: candidates on one surface that hang together by overlapping or by a common edge;
                          y_K counts one face;
    sum over F of x_c <= |F| - 1   for every set F that was shown not to work together (an exclusion).

*At least* one, not exactly one: along a smooth edge both surfaces hold the same narrow strips. After the choice a triangle
that several chosen surfaces hold stays with its region if that surface is chosen. Otherwise it goes to the closest one,
growing from the triangles that only one of them holds. Faces are counted after this step. `rho` is the reach of the proof
(1.5 mesh edges, `recon/boundary.py`). Three candidates round a corner need a common point only if each of them lies there
in one piece. A plate between two posts whose rims share one mesh vertex does not: it runs through between the posts, and a
valid solid exists without such a point (checked). Where four or more candidates meet, three of them need no common point
either: the corner may split. Another candidate that holds a triangle at such a place can lie between them. So its `x` is
added to the right side of the second and third line.

*Example.* Flat, fillet of radius 5, flat, 2220 triangles. The three surfaces hold 840, 720 and 840 triangles, so they
overlap at both edges. All three are chosen, and the shared triangles go to the closest surface. With "exactly one" 540
triangles would stay facets.

**The goal** is a list, compared from the front. It is the same list everywhere: here, in the loop of section 13, and in the
ranking of finished solids. Before a build only 3, 5, 7 and the edges inside a candidate (a part of 4) are known, so the
choice compares these. Finished solids are compared in all seven.

1. valid, and no check S1 to S6 worse than before;
2. distance above the target, at the original observations (inside a facet the target is 0.10 mm plus the chord height that
   4.1 allows there);
3. area without a surface;
4. real detail lost: the number of edges not called needless (4.3), and of creases inside a region, that have no edge in the
   solid, then the largest `a` among them;
5. faces: 1 for a simple face, `1 + P/P_0` for a freeform face with `P` poles, and for a turned or drawn face with the poles
   of its profile (`P_0`: what one face is worth, to be set on parts);
6. edges and corners;
7. parameters.

Distances and sizes are compared in whole steps of `tau/5` = 0.01 mm. Otherwise rounding decides before the number of faces:
the delivered solid of SimJEB 169 and the first joined one (938 faces) differ by less than 1e-10 mm in their largest
distance from the mesh.

The second and third goal are close to the order of `recon/ranking.py` today (first no edge gap above the target, then
completeness); the rest is new. If two choices are equal in all goals, the one with the smaller edge gap wins (today's third
point), then the one with the smaller sum of squared distances, then the one whose groups come first by their smallest vertex
coordinates. So the numbering of the mesh has no influence.

**Accuracy per triangle.** Before the largest values are compared: no observation that was within the target of goal 2 may
leave it. Otherwise the new solid is not better. What gets worse by more than `tau/5` outside the replaced regions is listed.
By this rule neither of two solids may be better than the other. Then the earlier one stays.

Building the solid is part of the problem but cannot be written as an inequality. So the program alternates: choose, build,
check, and exclude what was tried, also after a new best solid that is not good enough yet.

**Statement 16.** Let the regions and surfaces of today's result be among the candidates. (a) If today's method was run as
well and its solid is kept as the best so far, the result is never worse than today's in the order above. (b) The loop ends.
(c) Count only conditions and exclusions that rest on a geometric proof. Count one face for every triangle without a surface
(neighbours in one plane together one). Let candidates on one surface that share only a corner belong to one group `K`, as in
Statement 3. Minimise this number plus the sum of the `y_K`, and nothing else. The least value (or the solver's own lower
bound, if it stops early) is a lower bound of the number of faces of every solid that can be built from these candidates and
in which they meet where they touch in the mesh, at most `rho` away.

*Proof.* (a) A new solid replaces the best one only if it is better. (b) There are finitely many choices, and every round
that does not end the loop excludes at least the one it tried: a failed build by its exclusion, a solid that is built but
not better by one that names all its candidates that differ from the best, a new best that is not good enough by one that
names the candidates around its worst place, or all of its candidates (13.2, step 7). (c) Such a solid satisfies all these
conditions. Every group that is used gives at least one face, the triangles without a surface give those that were counted
for them, and no face belongs to two groups. (If they were not counted, the least value would always be 0, because every
triangle can go to "no surface".) ∎

The algorithm of section 13 runs today's method only if its own best solid is not complete within the target, or does not
pass a check of step 8. For all other parts (a) promises nothing; there the acceptance test of step 3 has to show it.

For (c) the kind of an exclusion has to be kept. "The two surfaces have no common point" is a proof up to rounding
(`no_common_point`, simple surfaces only, two at a time; for three surfaces at a corner the test is new), within its reach
`rho`. "The kernel could not build it" is none. It may steer the search but must not enter the bound, and it can hide a
solution. Nor does the lower bound of `surfnet/bounded.py` count: it excludes one net with given parameters, in floating
point, not the surface with another net.

An exclusion must rule out more than the one choice that failed, so it names as few candidates as possible. In the tests of
Forbes et al. (2022) exclusions of single choices ran out of memory on all 200 cases, even together with others set up in
advance. Those strengthened by a proven property solved almost half of the cases alone, and most of them together with the
ones set up in advance.

### 8.2 Where candidates come from

The result can only be as good as the candidates. Seven sources, all judged by the original observations:

1. every region with its present surface, and a new fit of a region that lost its surface;
2. **every surface of the part**, near or far, for the triangles without a good surface: the inner parts that pass 6.3;
3. **groups of touching regions**, built by growing: start with each region and add one touching region at a time, as long
   as one surface of a type holds the group. A group that fails is not grown further. By Statement 1 (b) nothing is missed,
   as far as the search finds a surface where there is one. A least-squares surface can miss the tolerance where another
   surface keeps it. So where it misses by less than a factor of two, the surface with the smallest largest distance is
   tried as well (not tested). If the limit on the number of groups is reached, the report says so and gives no bound for
   this cluster. Groups that are not needless serve the estimated bound of 4.5. The choice gets them only after a build has
   failed at an edge inside them that has no determined place (7.2);
4. the true type of a surface (section 12.1);
5. full turns from their halves, turned and drawn surfaces, the continuation of a neighbour's polynomial (section 9.1);
6. one freeform surface for the group, with its price and the rule on allowed types (4.3);
7. **divisions**: an open freeform region cut along its creases and into its simple parts.

Source 2 exists today for direct neighbours only (`absorb_free`, `sort_out`, `repair.dissolve`), mostly for whole regions.
Missing are surfaces elsewhere on the part, parts of a region, and regions that the assembly has given up. It is the
cheapest source: a distance test per triangle and surface. It solved the shaft of section 1, and in SimJEB 169 it took the
solid from 938 to 466 faces. Source 7 is meant for section 3.4: it could bring back what a freeform face hides. It was not
tried (section 17).

**Sources 3 and 7 have forerunners** in the second network (`recon/selection.py`): `_fit_union` with its coordinated merges,
and `_refine_atoms`, which cuts a region into simple pieces. It runs only if the first solid is not complete within the
target, and it looks for new surfaces, not for those the part has. Tried on two parts of 3.4 it finds none of the 16 creases
of Fusion 133389 and leaves the five freeform regions of SimJEB 205 as they are. The new sources extend these functions.

### 8.3 Size

Edges outside the group do not change the conditions (13) or the sums in the goal. So the choice can be made for each
connected cluster alone; the solid is still built and checked as a whole. In 27 of the 35 parts of section 3.2 no touching
pair has a common surface at all, the other 8 have 2 to 18 such pairs. The number of builds is limited (section 13); each
costs as much as one *attempt* of the assembly today. One call of `checked_solid` makes up to 14 attempts.

## 9. Freeform surfaces

### 9.1 Two patches of one surface

Two spline patches that were cut from one surface have the same polynomial at their common edge, unless the cut follows a knot
line of this surface. The polynomial of one side, continued beyond the edge, *is* the other side. This can be tested without a
fit, and it says more than a comparison of normals or curvatures. (Along a knot line the two polynomials differ. Such patches
can be joined at this knot.)

*Checked* on 494 edges between spline faces (SimJEB 183, 270, 345, 466) that show nothing at five places between 17 and 83 %
of their length; with the places of section 3.1 it would be 454. The continuation was compared at three places of each edge,
half a knot interval beyond it. No join was carried out.

| | Edges |
|---|---|
| At the three places the other side is the same polynomial (1e-5 mm) | 230 |
| The same on the neighbour's whole first knot interval: candidate for an exact join | 170 |
| The edge is a parameter line of both with the same knots: can be joined at a knot | 16 |
| The continuation is within 0.001 mm | 385 (78 %) |
| The continuation is within 0.05 mm: candidate for a common fit | 483 (98 %) |

Where the continuation holds but not exactly, one surface is fitted to both patches with the continuation as its start. The
continuation says nothing beyond the neighbour's first knot interval.

### 9.2 What a join costs

**Statement 17.** (a) The number of intervals of a cubic spline with two continuous derivatives that follows a smooth
function of one variable within `t`, with the best knots, is for small `t`

    N = (768 t)^(-1/4) * integral of |f''''|^(1/4).                                                         (14)

(b) Join two patches of `N_A x N` and `N_B x rN` intervals (`r <= 1`) along the first direction. If the knots of the coarser
side are among those of the finer one, or the patch is fitted anew, the joint patch has `N_B N (1 - r) - 3 r N - 9` poles
more than the two together (fewer, if this is negative). An exact join of different knots needs their union, up to `N + rN -
1` intervals.

*Proof.* (a) Within one short interval of length `h` the fourth derivative is nearly constant. The least error of such
splines for `x^4/24` is that of the Bernoulli polynomial of degree 4, whose values span `h^4/16`: half of that over 24 is
`h^4/768`. Equal errors need `|f''''| h^4 / 768 = t`. (b) The poles are `(N_A + N_B + 3)(N + 3)` against `(N_A + 3)(N + 3) +
(N_B + 3)(rN + 3)`. ∎

(a) is the known law of free knots: the order and the integral are in Burchard (1974) and de Boor (1973), sharp errors in
Barrow and Smith (1978, mean square) and Pence and Smith (1982, other norms). The constant 768 was not found in print; it
holds for simple knots and was checked for 8, 16 and 32 intervals on two functions (ratio 1.00 to 1.02). If only the
distance counts and not the parameter, fewer intervals are enough: a quarter circle, followed within 2.7e-7 of its radius,
needs 6 where (14) asks for 13. For surfaces (14) is a guide. It says:

- Along the joined direction a join is free: the integral adds up, and three poles per row, one edge and one face are saved.
- Across it the finer net spreads over the whole patch. A join pays if both sides need about the same net (`r` near 1), and
  does not if one side is much finer. **That is when a division of a freeform face is justified.** The goal of 8.1 sees this
  because a freeform face counts `1 + P/P_0`.
- The price only grows with `t^(-1/4)`: a tolerance ten times smaller needs 1.8 times as many intervals per direction.

### 9.3 What is necessary for freeform faces

With enough poles a spline surface follows everything. So a freeform edge is never necessary in the sense of section 5.
Four things can require one:

1. **A crease** that the data show. (`chain_evidence` tests only the border of two regions. Inside a region a new search is
   needed, see section 15.) A smooth surface can round it off within 0.05 mm. That hides a real feature and costs three knots
   each time. Section 3.4 shows that this happens today.
2. **A jump of curvature** that the data show: the edge of a tangent fillet.
3. **The shape of the region.** With plane parameters a region can be one patch if it has no handles and at least one border;
   further borders are holes. On a surface that repeats (section 10) a closed wall and a full ring are one face as well. A
   region with two or more handles never is. A strongly curved region can be one patch, but its net is distorted: for a cap
   that reaches the angle `v` from its centre the ratio of the largest to the smallest scale is at least `v / sin(v)` (Milnor
   1969), 12 % at 46 degrees and 42 % at 80 degrees.
4. **The price**: the number of poles is limited (today 6000 in Mode 1, 2400 in the correction of the morph), and by 9.2 two
   patches can be cheaper.

For a given net and given parameters of the points the possible poles form a convex set. The lower bound of
`surfnet/bounded.py` ("no choice of the poles holds the data") is the proof of section 5 for this case. It is evaluated in
floating point today and would need the check of appendix A.5.

## 10. Closed surfaces

### 10.1 The place of the seam is not geometry

A wall that closes in itself needs a parameter `u` that grows by 1 on the way round. Put a jump of 1 on the mesh edges that
cross some line from one end to the other: `j(a,b) = -j(b,a)`, and the sum around every triangle is zero. On a connected
mesh, with weights `w(a,b) = w(b,a) > 0`, solve for every vertex `a`, also on the borders,

    sum over neighbours b of a:  w(a,b) (u(b) - u(a) - j(a,b)) = 0.                                          (15)

**Statement 18.** The differences `u(b) - u(a) - j(a,b)` do not depend on where the line lies.

*Proof.* A solution exists, because the right-hand sides add up to zero (`w` is symmetric, `j` changes its sign with the
direction), and it is unique up to a constant. Moving the line changes `j(a,b)` to `j(a,b) + k(b) - k(a)` with whole numbers
`k`. Then `u + k` solves the new system, and the differences are the same. ∎

This way to parametrise a tube is published (Tong et al. 2006; Groiss et al. 2021). So `u` modulo 1 depends, up to a
constant, on the mesh and its weights but not on the line. With a cyclic spline basis in `u` the fitted surface has no seam
at all. A seam is put in where the *receiver* needs one: at a crease that is there anyway, or two of them for NX (report
40). Such seams belong to the handover and are not fragmentation.

*Checked* on an oval wall that turns and shifts, neither turned nor drawn: two different lines give the same parameter to
3e-14. A cyclic net of 16 x 7 poles has neither a gap nor a kink at `u = 0`. Cut open, 19 x 7 poles leave a gap of
0.11 mm and a kink of 2.8 degrees there, unless both ends are forced together afterwards. (Both nets are about 0.1 mm off at
equal parameters; the example shows the seam, not an accepted fit.) The University of Antwerp holds a patent (inventors
Huysmans and Sijbers, US 8,933,932 B2, listed as active until December 2030). Its claim 13 is a harmonic map of a tube with a
path between the borders, and the tube is not cut along it: to be checked before use in a product.

### 10.2 Walls with further openings

Statement 18 holds with more openings in the wall: `j` is 1 around the tube and 0 around the others. **A wall need not be
divided because of its openings.** In a wall without handles `u` cannot stand still anywhere inside: the numbers of sign
changes around all vertices, triangles and borders have to add up to a fixed value (Gortler, Gotsman and Thurston 2006,
Theorem 3.5), and the two ends and the openings already use it up. With `v` from the same equations, 0 at one end and 1 at
the other, no triangle was turned over on 36 test walls with 1, 2 and 4 openings. (A triangle with two sides on a border gets
no area: (15) puts its free corner on the line between the other two.) A division is needed only where `u` has to
run round an opening as well: a branch.

What openings do cost is accuracy. (15) lets nothing flow across an open border, so beside it the steps of `u` and `v` both
run along the border, and a small net cannot follow. A round wall (radius 20 mm, height 60 mm, 16 x 7 poles):

| Opening of 20 x 18 mm | Error |
|---|---|
| none | 0.0008 mm |
| left open | 0.52 mm |
| closed by a flat fan of triangles before (15) is solved | 0.23 mm |
| closed by triangles that follow the wall | 0.0008 mm |

For a notch in an end the flat fan did not help (0.21 and 0.28 mm). How to close openings well is open.

### 10.3 How often does a face cover each place?

The self-intersection check has to know that a face which goes all the way round does not overlap itself. The question
arises if the range of the face is longer than a turn by more than 1e-7 rad. `kernel/seams.py` knows two sufficient reasons:
the seam goes across the face from one end of its range to the other, or nothing but the seam reaches into the part that is
longer than a turn. Three of the 50 closed faces in the joined solids of section 3.7 fail both. In one the seam ends 2.35 mm
short of the face's highest point, because the rim is not level, and the rim climbs by 1.8e-4 mm where 1e-4 mm is allowed.
In two the seam's two curves are 2e-7 and 3e-7 rad less than a full turn apart, so a tiny gap remains. Both reasons are
special cases of a count. (`covered_twice` in `validation/turns.py` looks for a place that is covered twice, on 255 lines.
It can show that there is one, not that there is none.)

**Statement 19.** Let a surface repeat after the period `P` in `u` and otherwise pass no place twice, except that a side of
its range may be one point (the pole of a sphere, the tip of a cone). Let a face have the domain `D`: open, bounded, its
boundary made of closed curves that run so that `D` is on their left. Sides that are one point belong to the boundary; for a
reversed face the directions are those of the unreversed one. For a point `(u, v)` not on the boundary of `D` or of its
copies, the number of times the face covers this place is

    mu(u, v) = sum over all crossings of the boundary, moved by whole periods, with the line { u, v' < v }:
               +1 if the boundary runs towards larger u, -1 if it runs towards smaller u,                    (16)

where the boundary is cut into pieces along which `u` only grows or only falls, and a piece counts as crossed if exactly one
of its two ends has `u' <= u`. No two inner points of `D` lie at one place exactly if `mu <= 1` everywhere off the boundary.

*Proof.* Far below `D` nothing is covered. Going up along the line, one enters a copy of `D` where its boundary runs towards
larger `u` (its left side is above) and leaves it where it runs towards smaller `u`. So the sum over the crossings of one copy
is 1 inside it and 0 outside, and the sum over all copies counts them. ∎

The count is the winding number of the boundary in the covering plane. Bao, Shen and Wang (2025) use it to decide whether a
point lies in a periodic trimmed face. The two uses of a seam run in opposite directions and cancel. If they are `x` off a
full turn, a sliver or a gap of that width remains: 3e-7 rad on a radius of 15 mm are 5e-6 mm, far below the 5e-4 mm by
which faces may overlap at a common edge. Level rims are not needed. Openings, slanted seams and seams of several pieces
need no special case. If the surface repeats in `v` as well (a torus), the count is the sum of (16) over the copies in `v`.

*Checked* on the whole outline (1500 pieces per edge, every level between its corners): none of the three undecided faces
lies on top of itself, and with this answer the program's own check calls all three clear. Constructed faces that really
overlap are found: a range 0.2 rad too long, and a window at the seam whose sides have passed each other by 0.05 rad.

For a check that proves something the lines must be replaced by the strips between all corners of the outline and all points
where the outline crosses its own copies. The outline's own error is the room. What is compared with 5e-4 mm is the *width*
across a place with `mu > 1`, in mm on the surface. Two pieces of a boundary can still touch each other after a turn; that
is for the check of the edges. Tori whose ring is smaller than the tube, and faces that run across the tip of a cone, do not
meet the condition.

## 11. Deformation

### 11.1 Consolidate the reference, not the result

**Statement 20.** Let two faces of the reference lie on one surface `S`, and let `D` be the deformation. (a) The deformed
faces are parts of one surface `D(S)`. A fit to `D(S)` over both has no edge between them. (b) If they are fitted
separately, each within `eps`, they differ by up to `2 eps` at the edge. If the fits are single cubics on the last interval
on each side (width `h`) and the fourth derivative of `D(S)` across the edge is at most `M` there, their slopes differ by at
most `36 eps/h + 1.5 M h^3`. (c) After that, a join that is judged against the fitted faces costs a second tolerance. A new
fit to the nodes of both avoids this, but then the first two fits were for nothing.

*Proof.* (a) is immediate. (b) Let `c` be the Taylor polynomial of degree 3 of `D(S)` at the edge. A fit minus `c` is a
cubic of size at most `eps + M h^4/24`, so by Markov's inequality its slope is at most `18/h` times that. `c` and `D(S)`
have the same slope at the edge, and there are two sides. (c) is Statement 2. ∎

The measurements agree. Before the morph 722 faces can be joined at no cost, after it none (3.1). Before it the edges that
show nothing have a kink of at most 0.5 degrees, and only 38 of the 2191 have more than 0.1. After it 91 have more than 0.5,
up to 3.2 degrees.

**It hardly helps the fits.** 997 of 1510 simple faces that the morph gives up are given up because the piece has fewer nodes
than twice its number of parameters. The exact join puts 118 of them into one face with a neighbour, and 90 then have enough
nodes. But a joined face that is given up takes all its pieces with it. Counted by the faces of the given files, the four
paired runs gave up 123 of 749 simple faces with the join and 127 without it: 14 were saved and 10 lost. By area the share
stayed the same in SimJEB 280 and 290 and grew in 337 (6.5 to 7.5 %) and 345 (45 to 49 %).

**It can also hurt.** The exact join makes 679 groups in the 32 references. After the load 48 of them no longer fit one simple
surface within 0.05 mm: SimJEB 220 (12 of 20 groups), 459 (10 of 16), 479 (8 of 24), 518 (6 of 27), 270 (6 of 51), 473 (4 of
20) and 345 (2 of 33). In 37 of the 48 at least one piece alone still fits. Such a group has to go back to its old faces.

No published method was found that joins the faces of the reference before it is deformed. Lecallard, Robinson and Marques
(2021) join faces virtually, so that a mesh can be carried from one model to another; the faces stay as they are. Two papers
name the many small faces as a problem (Chinn 2020, Baumgärtner 2020).

### 11.2 What has to hold

1. **Exact joins only** (1e-6 mm). The reference is not changed, only divided differently. No tolerance is used.
2. **The joined reference is accepted only if it is as good as the given one**: a valid solid before it is written and after
   it is read, the same volume within 1e-6, no edge farther from its faces, every old face with an image, and every old edge
   too, except those between two joined faces, which are gone. The volume is compared with that of the given file, written
   and read in the same way: writing and reading alone changes it by up to 1.3e-5 (SimJEB 280), the join by less than 5e-7.
   It has to be integrated to 1e-7; the kernel's default is up to 3e-4 off. Otherwise the given file is used (SimJEB 446).
3. **A map from old to new faces and edges** is kept, for the feet of the nodes on the given reference and for the names in
   the report. The checks of topology, tolerances and self-intersection compare the result with the joined reference, one to
   one.
4. **Accuracy is measured with the feet of the nodes on the *given* reference.** With rule 2 that differs by nothing that
   matters, but the statement stays "against the input".
5. **Every check has to be passed, and the accuracy has to be within the target.** If not, the run with the given reference
   decides. Whether the accuracy got worse than with the given reference is known only if both runs are made, as in 3.7.

### 11.3 Deformation below the tolerance

Today a face stays a cylinder if its deformed nodes are within 0.05 mm of one. Section 6.5 shows that this hides measurable
deformation in two of three tested faces, by up to 0.037 mm. The whole part is judged in the same way before: if one rigid
motion or uniform scaling meets every node within 0.05 mm, nothing is deformed at all (`morph/affine.py`). A bump of 0.049
mm on an otherwise rigid part is lost, one of 0.06 mm is not. All this is within the target. It is still a statement about
the physics that the user should see. The proposal:

- The largest misfit per face is in the report already (`fit_max_mm`). New are the verdict of section 6 and a readable line
  for every kept face, and for the whole part, if a pattern was found and is larger than a stated size, for example 0.001
  mm.
- An optional limit turns such faces into freeform faces. It is a limit for the largest value of `e_1`. Its default is a
  decision for the user, not for the program: at 0.01 mm it concerns 43 of 229 faces, at 0.005 mm 84.

## 12. Features and native CAD

### 12.1 One table of surfaces

Consolidation, assembly, self-intersection check, feature recognition and NX handover all ask the same questions about a face.
Which surface is it on? Which other faces are on the same one? What is it really? Today each has its own answer. The method
needs one table, made once per solid: *face → surface number, true type, relations (parallel, coaxial, equal radius)*.

**True type.** A surface can be stored in a type of which it is only a limiting case. Seven cylinders in the solids of
SimJEB 169 and 205 are stored as tori, with ring radii from 5.4 m to 93 km. The reason is that the two types get different
allowances for their facets: 0.109 mm for the cylinder, more for the torus, and the facets are 0.119 mm away from both. The
rule for the own surface (6.1) settles it, with *one* allowance for all types. For all seven the best cylinder holds the
vertices as well as the stored torus or better, and the two are nowhere more than 0.005 mm apart. In general the form of 4.7
shows how to look for a type: test the *limit* (a curvature, the slope or the ring at zero) as a hypothesis of its own, at
the noise level, not as the end of an iteration.

14 more faces are stored as "turned surfaces". 13 of them are exact tori whose ring is smaller than the tube. That was done on
purpose: the whole torus crosses itself, and STEP has no such form (`kernel/build.py`, `_spindle_torus`). One is a sphere of
radius 3 mm. In the table they are tori and a sphere. The 13 tori keep their stored form; the sphere is stored as a sphere.

**Relations exist today.** `infer_intent` (`recon/intent.py`) finds parallel and coaxial faces and equal radii, within 1
degree and 0.10 mm. `regularize` (`kernel/arrangement_snap.py`) finds common directions and axes before the assembly. For
equal sizes there is `one_size_mm` (`recon/parametric_sizes.py`). The rule at the noise replaces their windows. It is not
one more rule beside them.

**Equal sizes.** "How few different radii does this part need?" is one-dimensional. Take for each face the radii that its
data allow at the noise level. If they form one interval, sort by the upper ends and pick greedily: the number is the
smallest possible, and the disjoint intervals that forced a new radius prove it. (Few vertices can allow several separate
intervals. Then the greedy choice need not be the best.) At 0.05 mm instead of the noise a short arc allows almost any
radius.

### 12.2 What consolidation does for the native export

Of the 41 parts without a fully native base in NX, 5 are partly faceted solids: the four of 3.1 and the shaft r022. r022 gains
directly. SimJEB 169 stays partly faceted, and for the three coarse parts facets are the honest answer (3.6). 10 parts have
twisted or freeform walls, 16 fillets all over, 6 no common direction, 3 ran out of time, one has too many faces. For these
joining faces changes little.

Knowing the true type helps in some cases. 186 of 457 refused fillets were refused at once, because the chain of fillets
touches a face without a recognised type. Of the 178 chains that can still be found in the delivered solids only 36 touch
nothing but tori and cylinders in truth (within 0.001 mm; 73 within 0.01 mm). The others touch a face that really is freeform.
And a recognised type is not yet a native fillet: in a trial the fine ABC 2556 got one, and in ABC 2238 the kernel could not
remove the fillets.

Simple faces that a freeform face hides (3.4) are the third point. Source 7 of section 8.2 is meant to give them back (not
tried).

A consolidated face must stay recognisable. The rule on allowed types (4.3) makes sure that a join never replaces a simple
type by a freeform one, and features found on the solid are compared with the original input as well as with the solid
(section 18).

### 12.3 What the mesh tells about its mesher

A round face meshed with few strips looks like a prism, and Mode 1 warns about that. A mesher cuts all round edges of a file
with one largest angle and one chord height. The edges that are certainly round narrow this pair down. If no pair fits a
doubtful strip as well, the strip is no arc (Statement 21, appendix B). One pair explained every round edge in 56 of 62
meshes made by OpenCascade; in the other 6 the law is silent. On the constructed disk of the benchmark the doubtful strips
would need a chord height of 2.4 mm where 0.025 mm is allowed. Other meshers have more rules; there a true arc was excluded
in 2 to 4 % of the cases. So this is evidence for a warning, not a proof, and it can say "no arc", never "flat".

## 13. The algorithm

### 13.1 Building blocks

    possible(group, types):                      the surfaces that hold the group, perhaps none                  (4.1, 4.3)
        for each of these types that 4.3 allows, the simplest first:
            S <- least-squares surface of this type, in the form of 4.7, fitted to all vertices (or nodes) of the group
            if S misses the tolerance by less than a factor of two:
                S <- the surface with the smallest largest distance, searched from there
            if S holds every vertex, facet and side of the group and has no forbidden tip in it (4.3): yield S

    verdict(first regions, S):                                                                                   (6.1, 6.2)
        for each first region j of the group:
            S_j <- its own surface, else low powers on it. If S fits its vertices better than S_j: search S_j again from S
            a_j <- (11). If nothing can be estimated: 0 if its vertices are within 3 sigma of S and another region of the
                   group has its own surface of this type (listed as "no difference seen", not as a = 0), else infinite
        a <- the largest a_j
        if sigma is known and a <= a_min: return "needless", a
        p <- chance of a larger F than (12), for the least-squares surface of exactly these vertices
        return ("real" if p < 1e-6 else "undecided"), a

    best(first regions):                         one answer for a group, over all types
        of all S in possible(group, all types), each with its verdict, the first in the order needless, undecided, real;
        of equal ones the simplest. None: the edges stay

    grow(regions):                               joins what is needless                                               (6.1)
        groups <- the single regions; every group keeps the list of its first regions
        repeat:
            for each two groups that touch: best(the first regions of both)
            of the unions that are needless take the one with the smallest a (ties: by the smallest vertex coordinates)
            if there is none: return groups
            it becomes one group, with one common fit to all its vertices

    offers(regions):                             source 3: groups that one surface holds                              (8.2)
        groups <- the single regions
        for each group and each region that touches it:
            if possible(the larger group, all types) is not empty: add the larger group, with best(...), to groups
        at most G groups per cluster; if the limit is reached, say so

    patches(triangles without a good surface, S of region j):                                                         (6.3)
        for each connected patch C of them that S holds:
            C1 <- the largest connected part of C within max(tau/10, 3 sigma) of S
            if area(C1) >= area(C)/2 and verdict({j, C1}, S) is "needless": yield (C1, S)

    divide(freeform region R):                   source 7: one candidate division of R                           (3.4, 9.3)
        cut R along the chains of mesh edges that show a crease or a jump of curvature
            (open: how to find them, section 15; a chain that ends inside R; a chain with too few vertices beside it)
        for each simple surface S of the part: what patches(R, S) gives becomes a part of its own
        each connected part gets a simple surface if possible(...) finds one, else one freeform face
        yield all parts together, as one candidate; every crease that gets its edge back counts in goal 4

    joint_freeform(A, B):                        one spline surface for two freeform patches                     (9.1, 9.2)
        only if `chain_evidence` shows neither a crease nor a jump of curvature along their common edge
        continue the polynomial of A beyond the edge, half a knot interval of B, at three places
        equal to B on B's whole first knot interval (1e-5 mm): join exactly, no new fit
        within tau: fit one surface to the vertices (or nodes) of both, with the continuation as the start
        yield it if it holds both; the goals of 8.1 decide whether its poles are worth it

    closed_wall(region):                         a wall that closes in itself                                  (10.1, 10.2)
        close the openings with triangles that follow the wall (how to do this well is open)
        u <- (15) with a jump of 1 round the wall; v <- the same equations with 0 at one end and 1 at the other
        fit a net that is cyclic in u to the vertices (or nodes), and test it like every other surface
        put the seam at a crease that runs from end to end, if there is one; for NX put two

The last three were not carried out. The tests of 9.1 and 10.1 show only their parts.

### 13.2 Mode 1, Retopology, Repair

    consolidate(observations O, regions, surfaces, locks, kinds, tau = 0.05 mm)

    1  TABLE       true type of every surface (12.1); exactly equal surfaces (1e-4 mm) get one number
    2  NOISE       sigma from the sound regions; a_min = max(tau/10, sigma). At a target finer than 0.10 mm the tolerance of
                   a freeform fit does not fall below the accuracy of this mesh (its noise, its chord height). It never
                   rises above 0.05 mm: at the default target nothing changes. If 2 b(n) of (20) is wider than the band in
                   which the exact faces were searched, that search runs once more with it (6.6)
    3  JOIN        first the joins of the segmentation that are still there after `sort_out` (`Regions.groups` keeps the
                   regions before them), each judged with all its first regions. It is taken back if best(...) is "real",
                   or if no surface holds them all; both count as "real" from here on. An "undecided" one stays joined
                   and is listed (4.3). Then grow(regions).
                   A locked region takes no part in 3 and 4; a kind set by the user limits the types there as well
    4  SHARE       regions that do not touch get one surface only by the same verdict, not because they are within 2 tau
    5  OPEN SET    regions without a surface; regions whose surface leaves its data; freeform regions over a crease, or with
                   a part that a simple surface of the part holds; touching pairs whose edge has no determined place (7.2).
                   Nothing open: there is nothing to choose; step 7 builds the regions once, as they are
    6  CANDIDATES  for each connected cluster of the open set the seven sources of 8.2, each with its verdict. A group that
                   is not "needless" only after a build has failed at an edge inside it without a determined place (7.2).
                   A locked region only with its present surface and triangles; a kind set by the user limits the types
    7  SOLID       best <- none; at most N = 4 times:
                       x     <- choose by (13) and the goals 3, 4, 5 and 7 of 8.1
                       solid <- `harmonize`, then one attempt of the assembly (`checked_solid` with `most=0` and without
                                `repair`), on the regions and surfaces of x
                       if it is built and better than best (8.1): best <- solid
                       if best is within the target and no candidate is left for a triangle without a surface: leave the loop
                       exclude: after a failed build the candidates around the failing face, edge or corner, marked "proved"
                                    or "tried"; the regions there join the open set (step 6 for them);
                                after a solid that is not better, all candidates of x that differ from best;
                                after a new best that is not good enough, the candidates around the place farthest above the
                                    target or still without a surface; if that names none, all candidates of x.
                                The last three are marked "tried"
                   If best is not a complete solid within the target: today's method as well. Its solid counts as the
                   earlier one: best replaces it only if it is better (8.1)
    8  CHECK       full check of the whole solid: S1 valid, S2 closed, S3 one solid, S4 self-intersection, S5 topology,
                   S6 tolerances. If one is not passed: today's method as well, if it has not run yet, and the better of
                   both, these checks included (goal 1). The report says why
    9  REPORT      faces, and if asked for the estimated and the proved lower bound; every join and every shared surface with
                   its a; edges by kind; joins of the segmentation that are "real" or "undecided", the latter with their a;
                   every region and every crease of the mesh without a face or edge of its own in the solid; undecided
                   regions with the reason

### 13.3 Modes 2 and 3: a consolidated reference

    1  R, map <- faces of the given file R0 on one surface joined within 1e-6 mm, edges between the same two faces joined
    2  use R only if it is accepted (11.2, rule 2); else R <- R0
    3  feet of the nodes on R0 (for the accuracy) and on R (faces and parameters for the fit);
       each face of R gets the nodes of all its old faces
    4  plan for R and for R0, before anything is fitted. A joined face that cannot stay simple although one of its old faces
       could goes back to its old faces: R is made once more without this group, and accepted anew (step 2)
    5  morph R. Simple faces stay simple within tau, with the verdict of section 6 in the report
    6  accuracy with the feet on R0
    7  checks of topology, tolerances and self-intersection against R, with the count (16) for closed faces.
       If the accuracy or one of these is not passed, or a group fails only now: the run with R0 decides

### 13.4 Rules that hold everywhere

- Every surface is tested at the original observations. Nothing reads the geometry of an earlier solid.
- A join always needs a witness: one surface that holds the whole group. It also needs the verdict "needless", with two
  exceptions, and both are listed. A join that the segmentation made itself stays if it is "undecided" (4.3). And where the
  build fails at an edge without a determined place, the two regions are joined if one surface holds both (7.2). A failed
  join changes nothing.
- A real, undecided or necessary edge stays, at a determined place or with a stated tolerance (7.2).
- Accuracy comes before the number of faces. In section 3.5 all solids are 0.16 mm from the true part, whatever their number
  of faces, and none of them counts as solved for that reason.
- "Fewest faces" is claimed only where the proved bound equals the number found, and with the words of Statement 3.

### 13.5 Cost

From the tests in Python: the build of the shaft took 2.2 s. SimJEB 169 (50 556 triangles) needed 74 s of segmentation and
102 s for the joint stage, 176 s in all. This was one call of `checked_solid` with `repair`, and it made two attempts: in
the first four faces failed, then three planes went to other regions and one cylinder became facets. The loop of step 7
(`most=0`, no `repair`) was not run; it needs at least two builds here. The delivered run took 461 s, with two networks and
four cases at a time. But the result is still partly faceted, so step 7 would run today's method as well, and then it would
be about 560 s or more. The verdict took 0.2 to 0.3 s per touching pair on half of the parts and up to 2 s on nine of ten;
the slowest part needed 23 s per pair (Python, eleven programs at a time). What is saved on other parts is not known.
Complete solids pay for steps 1 to 5 only, unless a freeform face hides something (3.4). Their one build replaces today's.

## 14. Where it goes in the program

Extend, do not duplicate. The parts in the third column exist. They are used as they are, except where the last column says
what has to be repaired or added first. A new module in `geometry/` cannot import them, because `geometry` may import only
`core`: the caller in `recon`, `morph` or `kernel` asks them and hands in the result. `kernel` and `morph` must not import
`recon`; what they share belongs in `geometry`. `recon/reconstruct.py` (591 lines), `selection.py` (590) and `exactsplit.py`
(597) are at the project's limit of 600 lines, so new code goes into new modules.

| Step | Where | Uses | Change |
|---|---|---|---|
| Table, true type | new module in `geometry/` (numpy and scipy only) | handed in by the caller: `kernel/edit_heal.canonical_surface` (finds the type behind a stored surface), the two functions `same_surface` (`kernel/arrangement_surfaces.py`, `recon/parametric_features.py`), relations and equal sizes (12.1) | The form of 4.7, and one rule for the own surface (6.1), asked in `regions._accepted` (`recon/regions.py:120`), through which every accepted fit of Mode 1 passes. It replaces `_shown` there and the choice in `sortout._Mesh.exact`; `segment.straightened` is no longer needed in Mode 1. To be cleared first: at 1e-4 mm `canonical_surface` has ended the process on turned faces |
| Exact faces at the noise | new module beside `recon/exactsplit.py` | `exact_faces` with its limits `LEVELS`, `QUIET` and `JUMP`; `fits.facet_ok`; the noise from the regions of the first pass | The band (20) instead of a fixed share of the tolerance; the right limits for facets (section 18, no. 13); faces found this way are candidates for the choice (6.6) |
| Evidence, size `a`, patches | new `geometry/pattern.py` | handed in by the caller: `recon/misfit.misfit`, `evidence.chain_evidence` (borders of two regions only) | (11), (12) and 6.3, for Mode 1, `morph/plan.py`, `morph/affine.py`, Retopology. New in `recon`: the search for creases inside a region (section 15) |
| Fit tolerance | `mesh_tolerance` in `pipeline/mode1.py`, `tolerances` in `retopo/fit.py` | `floor_mm` | The limit of 13.2, step 2, as a second tolerance for freeform fits only |
| Joint stage | new `recon/consolidate.py`, called in `_assembled` after `sort_out`, for the first network only. It takes the place of the one call of `harmonize` and `checked_solid` (`recon/reconstruct.py:145-149`), which are handed in, because `reconstruct.py` imports the stage | `Regions.groups`, `merge.merge_across`, `boundary.undetermined`, `partition.refine` (borders between simple regions only), `harmonize`, `checked_solid` with `most=0` and without `repair` | The union of two regions is judged by the verdict, not by the band of one, also for the joins that the segmentation made. Triangles beside a freeform region go to the surface that holds them (new). `checked_solid` has three callers and keeps its method. It only takes one optional argument more, the pairs of the next row, and gives back the pairs that are on one surface (row Messages) |
| Common surface of regions that do not touch | `kernel/arrangement.py`, `dedupe` | `fits.fit_type` (`recon/fits.py`) as the start of the joint fit | The verdict instead of `2 tau`; computed in `recon` and handed over as an optional argument through `checked_solid` and `arrangement_solid`, the only way to `dedupe`. Without it `2 tau` as today (Retopology, Design Intent); a message for every pair |
| Whole supports | in the joint stage for every region without a surface, and in `Repair.dissolve` (`recon/repair.py`), which `checked_solid` asks before it demotes a region | `segment._simplest`, `repair._holds` | First a new fit of the region itself, then every surface of the part. The side of a facet is tested |
| Proofs | new `recon/impossible.py` | `scipy` linear programs | Appendix A, only on request |
| Choice | `recon/consolidate.py`, `recon/ranking.py` | from `recon/selection.py` the fit of a union (`_fit_union`), the split into simple pieces (`_refine_atoms`) and the integer program (`_partition`); `boundary.no_common_point` (two simple surfaces at a time); `blame.suspects` (solids that were built), `failed_regions` (faces that were not) | Order of 8.1, conditions (13), exclusions, bound from the solver. The test for three surfaces at a corner is new. Price of turned faces corrected in `selection.py` |
| Messages | `recon/reconstruct.py` (lines 358-359, in `checked_solid`, drop what the arrangement says), `kernel/arrangement.py` (`plan` hands on only the number of surfaces, not the pairs), `pipeline/mode1.py` | `core/issue_codes_modes.py` for new codes (`core/issues.py` has 600 lines) | One line for each pair of regions on one surface, for each region without a face, and for each join of the segmentation that is "real". A pair is named only if the solid came from the arrangement (`method`). If that was refused, the second assembly has given every region its own surface |
| Acceptance | `reference/estimate.py`: a new rule beside `sample_spacing`, for the accuracy in `pipeline/mode1.py:228`, `pipeline/mode2.py:144-146` and `edit/check.py:46` | `recon/accept.examine`, unchanged | Number of accuracy samples from the area, not from the number of faces. `sample_spacing` itself stays: Mode 2 takes from it the points to which the morph is fitted (`pipeline/mode2.py:66`), and a change there would change its solids |
| Reference | Steps 1 and 2 of 13.3: `kernel/preflight.py`, called in `_stage_import` of `pipeline/mode3.py` (Mode 2 uses the same function), after `join_open_edges`. Steps 3, 4 and 6: `pipeline/morph_path.py`, which calls `associate`, `plan_faces` and the accuracy measure today. At the import no nodes have been read, and `kernel` must not import `morph` | `kernel/edit_ops.unify_same_domain` (with `edges=` a group can be left out), `morph/plan.plan_faces` for the plans of R and R0 | Acceptance, and a map old → new for the names in the report, which it does not give today. The map has to be made from the geometry, because the kernel's own record is lost when the solid is repaired. `morph/associate.py` needs no map: it projects the nodes on the model it gets |
| Closed faces | `kernel/seams.py` | the outline already computed; `covered_twice` in `validation/turns.py`, which asks the same question on 255 lines and is to use the same count | The count (16) instead of the two special cases. It needs no direction: for one copy the even-odd rule says inside or outside, and (16) is the number of copies that are inside |
| Freeform | `kernel/edit_join.py`, `surfnet/correction.py`, `recon/tube.py`; divisions in `recon/consolidate.py`; knots before the morph in `kernel/convert.py` (`nurbs_convert` makes the copy that is morphed) | `join_faces_surface`, `surfnet/bounded.bounded_fit`; the cyclic basis and the weights that `recon/tube.py` has already; `RemoveUKnot`, used today only at a joint | Continuation as a start; (15) in place of the prescribed cut in `parametrise_tube`; divisions (source 7) |
| Retopology | `retopo/fit.py`, `retopo/edit.py`, `reshape_gui/retopoview.py` | `accepted`, `set_spec`, `merge_regions` | Command "same surface as region q"; kinds of edges shown in colour |
| Repair | `edit/operations.py`, `edit/check.py`, `edit/facade.py` | `target_deviation` (solid against mesh, both ways), `change_mm` (solid against solid) | The sum of all steps is judged against the mesh, the nodes, or version 0, which `edit_cad` has to be given (today it gets only the current version). Sharp edges come before Merge Faces, and each one that a merge removes is named; the verdict from step 2 on |
| Features, NX | `recon/parametric.py` | `build_history(graph=...)` | Reads the table. `reshape_adapters` gets it only through the feature history (`ir/history.py`) |
| Law of the mesher | `recon/strips.py`, `recon/meshlimit.py` | `Strips.rounds`, `strips_that_may_be_round` | (17) and (18) for every such row; a row that the law excludes gives no warning |

Repair needs the observations (the mesh, the displaced nodes, or points of version 0) and a map from faces to triangles.
Without them only exact joins are offered. Replacing several faces of a solid that has no labels is not solved here.

## 15. Order of work

The program can be released after each step. Step 3 must not be released before step 2: without the evidence it would join
more, and so would also lose more real detail. Every step has its own acceptance test on a few parts. No benchmark campaign
is needed in between, only one run of the NX parts before a release (step 7).

| | Step | Expected effect (from the tests above) | Accepted when |
|---|---|---|---|
| **1** | **Small repairs and messages.** (a) Limiting types and the core of the table. (b) Count (16) in `kernel/seams.py`. (c) A message for every pair of regions that the assembly puts on one surface, and for every region without a face of its own in the solid. (d) Price of turned faces. (e) A target finer than the mesh can show no longer splits freeform walls; the tolerance never rises above 0.05 mm (13.2, step 2) | 8 faces in 2 delivered solids; the closed faces of 3.7 decided; no silent loss in the assembly | The 7 cylinders and the sphere of 12.1 are stored as cylinders and as a sphere; the three undecided faces pass and the overlapping test faces fail; the lost steps of 3.4 are named; a turned face counts about 28 parameters, not 2412; the thin part of 3.3 keeps its 3 regions at 0.01 mm, and (e) changes no solid at 0.10 mm |
| **1b** | **Edits in Repair judged against the original input**; sharp edges tested first in Merge Faces, and every sharp edge that a merge removes is named, with the change in mm; sampling by area | No drift and no silent loss in Repair | The Fair Face steps of section 18 stop before their sum passes 0.10 mm (today it is 0.063, 0.104 and 0.134 mm); a pad of 2 x 2 x 0.08 mm is named (kept from step 2 on, by the verdict); r022 with 20 faces gets as many samples as with 125 |
| **1c** | **Exact faces at the noise of the part** (6.6): the limits for facets of surfaces that curve both ways, the noise from the first pass, a second search with the band (20), and a choice between its faces and the freeform region below them | With 0.003 mm of noise about 70 more of 669 simple faces found, about 60 fewer hidden | The noisy sphere is one face. ABC 302, ABC 1349 and Fusion 109857 have the faces of the original at 0.001 mm of noise. No part of 3.8 has more faces than today with the same noise. No simple face on the freeform walls of Fusion 133389 and the aerofoil. Exact meshes give the same regions as today, and narrow bands stay cones (report 36) |
| **2** | **The rule for joins** (section 6). At first it only reports: kinds of edges, joins of the segmentation that are "real", simple faces under freeform faces, creases inside freeform regions (a new search, see below), flattened deformation | Every lost step and crease of 3.4 has a size; 149 changed cylinders named | The table of 6.4 reproduced inside the program; the steps and pads of 3.4 named also with 0.001 mm of noise; the creases of Fusion 133389 named; the list below |
| **3** | **Joint stage in Mode 1**: "real" joins of the segmentation taken back, joins at the noise, the part's own surfaces for loose triangles, common surfaces by the rule. In Retopology the command "same surface as region q" | r022: 125 → 20 faces; SimJEB 169: 2010 → below 500 | These two; three complete parts unchanged; the largest distance to the true part not larger; the list below |
| **4** | **Consolidated reference** (Modes 2, 3) with acceptance, map and way back | 722 of 12 590 faces; hardly more simple faces kept (127 → 123 given up in the four pairs) | The four pairs of 3.7 with all checks passed; SimJEB 446 falls back to the given file (11.2, rule 2); SimJEB 220, 270, 345, 459, 473, 479 and 518 keep at least as many simple faces as today, counted by the faces of the given file |
| **5** | **Choice with complexity**, also for complete solids; both bounds in the report, the proved one on request | Better partly faceted solids; a statement about the best possible | r022, SimJEB 169; the bracket keeps its facets (3.6); estimated bound equal to the number found in 28 of the 35 parts of 3.2, the proved one beside it |
| **6** | **Freeform**: divisions at creases and simple parts, joins by continuation, knots removed before the morph, closed walls without a prescribed seam | The 32 creases and the 607 hidden triangles of 3.4; 170 of 494 tested edges exactly, up to 483 by a common fit | Fusion 133389 keeps its creases; SimJEB 205; SimJEB 183, 270, 345, 466 with errors not larger. (SimJEB 466 has 21 candidates for an exact join and one edge at a common knot: 283 → 271 faces here, 97 only with new fits) |
| **7** | **Table for features and NX** | Some of 186 refused fillets; 13 turned faces known as tori | Ten named parts of report 40, among them some with refused fillets: none worse. All 296 once, before a release (about an hour with seven NX sessions) |
| **8** | **Law of the mesher** as evidence in the accuracy report | Fewer "may be round" warnings | Disk, ABC 1496; the bracket stays "not an arc", without "flat" |

**Why this order.** Steps 1, 1b and 2 end losses that nobody is told about, and they change almost no solid. Step 1c comes
early because with noise it decides whether there are whole faces at all; the experiment of 3.8 shows that it is worth
trying, not that it is done. Step 3 removes the most faces, but on few parts. Step 6 treats the largest loss found in 3.4.
It comes late because it needs the rule of step 2 and the choice of step 5. Until then steps 1 and 2 name what they can see
of it.

**Retopology** gets its part in step 3: the command "same surface as region q", and edges coloured by kind. **Repair** gets
the test against the original in step 1b and the verdict in step 2. The certified self-intersection check (S4) stays as it
is; only the count (16) for closed faces is new (step 1). The segmentation and the networks of report 39 stay the only ones:
the joint stage works on their result.

**Creases inside a region need a new search.** None of the 98 lost edges lies on a border of two regions, and
`chain_evidence` tests only such borders. A first try: mesh edges where the facets turn, per mm of their width, at least
three times as much as at the edges on both sides, and by at least 2 degrees. In Fusion 133389 it finds 13 of 16 creases on
the coarse mesh and all 16 on the fine one, but also 11 and 41 other places. So it can ask a question, not decide. For the
66 tangent edges of ABC 2562 and SimJEB 205 there is no test yet.

**These must come out right in steps 2 and 3:** a wall of 0.08 mm, a wedge of 1 degree, pads of 2 x 2 mm that are 0.02 mm
high (lost today, see 3.4: step 2 has to name them, step 3 to keep them) and 0.08 mm high, flat, fillet and flat with radius
1 and 20, a hole of radius 1, a freeform wall that grazes a flat, two flats of one height that touch at a corner, the same
mesh with renumbered triangles, and three parts that nobody has looked at. ABC 920 (coarse), Fusion 133389: every lost
crease is kept or named. SimJEB 205: its hidden simple faces are named.

The five cases that ran out of time (SimJEB 148, 166, 192 and the combustor with both meshes) are not promised by any of
these steps; SimJEB 21 has no mesh, because its CAD file is not a valid solid. Step 3 should be tried on one of the five.

**What would show that the idea is wrong.** If step 3 makes complete solids worse in accuracy, or needs more than four
builds on most parts, the stage is limited to regions without a surface. If step 2 calls more than a few edges of good CAD
parts needless that are not, `a_min` is wrong, and the rule only reports.

## 16. New and known

The surveys and checks behind this section looked at about 65 sources. Of about half of the papers in section 19 only an
abstract or a search extract was seen; they are marked (a) there. "Not found" means: not found in a handful of searches.

| Idea | Known | Not found |
|---|---|---|
| Sets instead of fits (4.1) | For lines (O'Rourke 1981); planes, while mesh faces are joined (Kalvin and Taylor 1996); circles in pixel images (Coeurjolly et al. 2004, Andres et al. 2011); planes and axes in tolerancing (Tolerance-Maps, Davidson et al. 2002); all cylinders of a given radius round given points (Agarwal, Aronov and Sharir 1999); in system identification (Milanese and Vicino 1991). A certified search for the best sphere on a triangulated surface (Schöpfer and Chernov 2020) | The sets of cylinders, cones and tori within a tolerance of mesh facets, used to decide which faces are joined |
| Unique coarsest division for exact surfaces (4.2) | Rossignac and O'Connor 1989; Jiang et al. 2026 | |
| Lower bound of the number of faces (4.5) | For linear pieces over a height field (Duguet et al. 2026) | For faces of a solid and curved types |
| One form for all simple surfaces (4.7) | Unknowns that stay finite when a radius grows without limit, for spheres, cylinders, cones and tori: Lukács et al. 1998, Marshall et al. 2001 | One exact formula for the distance of all five types, with the simpler types as limits inside the richer ones |
| Proof by linear programs (5, appendix A) | Formula (1): Pratt 1987, Chernov and Lesort 2003; in other unknowns Lukács et al. 1998, Marshall et al. 2001. All cylinders: exact algorithms for the thinnest cylindrical shell (Agarwal, Aronov and Sharir 2001; Devillers 2003); a search over all axis directions with a geometric bound in an open-source program (metrologymaven, December 2026, not peer reviewed). Planes: width of a point set (Houle and Toussaint 1988). Planes, circles, spheres: all global solutions (Anthony et al. 1993). The best circle and the best sphere by branch and bound (Zheng 2020; Schöpfer and Chernov 2020). A linear program for a cylinder near a nominal one (Devillers and Preparata 2000) | One linear program per cell of directions with a checked certificate; slope cells for cones; use on two regions of a mesh |
| Quadric test (9) (appendix A.4) | For one point and one given quadric Taubin's distance is a proven lower bound (1994) | The weighted sum, which gives one eigenvalue problem for all quadrics at once |
| Size and pattern (6) | Tests on fitted patches before they are joined or accepted: Besl and Jain 1988, Bubna and Stewart 1998 and 2000, Boulch and Marlet 2014; in surface metrology Groch and Poniatowska 2020; for deformation Kermarrec et al. 2020. A limit on how far two surfaces are apart as the condition for a join: planes fitted to point clouds (angle, and distance of each centre from the other plane, Sun and Mordohai 2019); stored surfaces of CAD faces (OpenCascade, `ShapeUpgrade_UnifySameDomain`). False planes told from true ones by how the distances spread inside the tolerance (Xu et al. 2016). Equivalence tests: Schuirmann 1987. One regression or two: Chow 1960 | The largest shift of the joint surface from what each region's own data give, over the region's area and with its uncertainty, for all types, as the condition for a join beside a hard tolerance; to keep a deformation from being flattened; the test with two tolerances for surfaces that only graze a curved wall |
| Band from the noise (6.6) | Limits taken from the noise are usual in robust fitting | |
| Several faces with their edges at once (7) | As a kernel operation with given surfaces (Parasolid, ACIS); polygon rims in two open-source tools (mesh2step, monstertruck); a common fit of several surfaces to the data (Benkő et al. 2002; Kovács and Várady 2020; Shen et al. 2025); patches, curves and corners chosen together by an integer program (Guo et al. 2022); triangles of several faces shared out anew in one step, before the surfaces are fitted and intersected (Dong et al. 2026, no limit for the largest deviation) | The replacement of a whole group in a valid solid, accepted by the largest deviation from the original mesh |
| Choice with exclusions from failed builds (8) | Integer selection of faces: planes (Nan and Wonka 2017), simple types (Jiang et al. 2023), patches with curves and corners (Guo et al. 2022), parametric surfaces (Qin et al. 2026). Exclusions from failed subproblems (Hooker 2019). A search over combinations of recovered bodies, repeated with new test points where the solid built by the kernel differs from the target (Bharathi and Muthuganapathy 2026; no integer program, no bound) | An integer program with exclusions from failed kernel builds, and a gap reported for a CAD model |
| Closed walls (10.1) | Tong et al. 2006; Groiss et al. 2021; patent of the University of Antwerp (Huysmans and Sijbers) | |
| Covering count (10.3) | Winding number in the covering plane, for point containment (Bao, Shen and Wang 2025) | Its use as a proof that a face covers no place twice, with the sliver at an inexact seam bounded |
| Consolidation before the morph (11) | Faces joined virtually (Lecallard, Robinson and Marques 2021); two papers describe the need | A real join in the reference before it is deformed |
| Law of the mesher (12.3) | Chord height from bands (mesh2step, open source) and facet angle from the histogram of angles (SOLID evidence, not open source: non-commercial use only), both 2026 | One pair for the whole file as a set, with a test whether such a pair exists |

## 17. What is not proven

- **The statements were checked on constructed and on few real cases.** The prototypes are scripts, not program code.
- The proof of section 5 is complete for planes, spheres and cylinders, and for one nappe of cones up to 45 degrees. Steeper
  cones and tori are not covered. For cones many cases stay open within 20 s in Python.
- The table in 3.2 rests on fits, not on the proofs of section 5. So does the *estimated* bound of the number of faces.
- `a` in (11) is not a certificate. It rests on a standard error, that is on independent noise, and it is taken at the
  vertices, centres and edge middles of the facets, not at every point.
- The limits (`tau/10`, three standard errors, level 1e-6, half of a patch) were chosen, not derived; only for the last one
  there is a proved bound, 0.43, below it. They were tested on 44 parts, on coarse and fine meshes.
- Two numbers are not set: `P_0`, the number of poles that is worth one face (8.1), and `G`, the limit on the number of groups
  (13.1). Until step 5 has set them on parts, goal 5 cannot say whether one large freeform face is better than two small ones.
- FE nodes and STL vertices have rounding and the mesher's own regularities. The controls with artificial noise say nothing
  about that.
- With noise the rule leaves most needless edges of a coarse mesh undecided, so they stay (6.4). How it behaves on scanned
  data was not looked at.
- The complete Mode 1 with noise was tried on 15 coarse parts with one run each (3.8). In the experiment with the band the
  program was told the noise. The first pass and the second search were not yet put together, and neither was the choice
  between the new faces and the freeform region.
- Nothing is known about how much the joint stage helps on parts that were not looked at. r022 and SimJEB 169 were chosen
  because they are bad. The joint stage did not bring SimJEB 169 nearer to its true part. Which joins of the segmentation
  would be taken back was counted on 44 parts (6.4); what that does to the solids was not tested.
- Statement 16 compares solids that can be built from the candidates. It says nothing about candidates that nobody proposed.
- Statement 14 is proved for planes that meet at a small angle and for faces opposite their common edge. Up to 90 degrees it
  was only checked numerically, on strips.
- Statement 17 (a) is a law for small tolerances and functions of one variable. For surfaces it is a guide.
- The covering count was checked on lines and at the corners of the outline. The version that proves something, with strips
  and the outline's error, is described, not written.
- The four pairs in 3.7 are one load case each in Mode 3. Mode 2 was not tried with a joined reference.
- The blocks `divide`, `joint_freeform` and `closed_wall` of 13.1 were not carried out, and neither was the loop of step 7
  (13.5). The 466 faces of SimJEB 169 come from today's assembly with better regions. Divisions of a freeform region were
  not tried beyond what `_refine_atoms` does in the second network.

## 18. Defects found on the way

None was repaired, since this was research only. All are in released code.

1. **Cylinders stored as tori** in SimJEB 169 and 205, 7 faces (12.1). In the kernel no point is inside the three largest, and
   the mesh of two is up to 0.77 mm off. The benchmark did not show it, because it uses the exact surfaces.
2. **Small real steps disappear without a message** (3.4). On a clean mesh `dedupe` in `kernel/arrangement.py` puts the
   regions on one surface, and `reconstruct.py:358-359` drops the count. With noise `merge_across` in `recon/merge.py` joins
   them already in the segmentation; `sort_out` takes larger ones apart again, and then `dedupe` joins them. Small pads stay
   joined.
3. **Real edges disappear without a message**: 98 edges in 5 solids (3.4), among them creases of up to 15 degrees in Fusion
   133389. 69 of them lie under freeform faces, 25 under cylinders and 4 under planes. Three of the five solids end as
   *success*; the messages of the other two are about something else.
4. **A surface that was found is lost** when a few triangles of its region do not fit (r022: 30 of 136). `regions._accepted`
   gives up the whole region, and the second look refuses the cone for the other 106 triangles because two facets miss the
   limit by 0.0008 mm. A new fit of these 106 alone gives the same cone.
5. **Edits in Repair are accepted against the version before.** Three accepted Fair Face steps added up to 0.134 mm in a
   test. For results of Modes 1 and 2 Check Geometry shows the sum against the mesh after every Apply, but does not refuse
   it. For Mode 3 results, opened CAD files and `edit_cad` it is not measured. Two other places can add up in the same way,
   with small effects so far: features and the NX body are compared with the solid, not with the input (at most 0.015 and
   0.061 mm measured).
6. **Merge Faces** (Auto) puts a pad of 0.08 mm onto the face below it. The preview shows the change of 0.08 mm but no
   warning. The surface of the largest face is tried before the test for sharp edges (`edit/operations.py:294-306`), against
   the rule of report 31. That test alone would not keep the pad: `_sharp_sides` counts only regions with more than 5 % of
   the selected area.
7. **Mode 3 drops local deformation of up to 0.05 mm** of a part that passes as rigid or uniformly scaled (11.3).
8. **Turned faces are overpriced** in the description length: 2412 parameters, 3 for each of 67 x 12 stored poles, instead
   of about 28. Many torus pieces then look cheaper than the one right face.
9. **Closed faces whose range is a little longer than a turn** stay undecided in the self-intersection check (10.3).
10. **Number of accuracy samples by faces**: 300 points per face, 3000 to 30 000 in all. r022 with 20 instead of 125 faces
    gets 6000 instead of 30 000.
11. **The two sides of a thin wall** can be put on one surface (4.1). On a fin of 0.08 mm the check against the mesh refused
    that solid, and the second assembly saved the part.
12. **A work budget that ends early is not reported in detail.** The budget of the segmentation (15 000 units) is fixed by
    design. One case is known where it ended early (Fusion 116576, report 38); SimJEB 169 needs half of it. The report does
    not say then which joining steps were left out.
13. **A coarse sphere with a little noise falls apart.** A sphere of radius 38 mm with 742 triangles is one face without
    noise. With 0.001 mm of noise (two runs; a third gave 845 faces) and 0.003 mm (one run) Mode 1 delivered 742 flat
    facets. The segmentation makes a spline region and two small spheres at the poles, and the assembly fails. The reason:
    in the middle of a facet a sphere is up to `L^2 k/6` away (4.1). `fits.facet_ok` allows `L^2 k/8`, and `facet_cap` is
    measured across the edges, which shows less still. For exact meshes the program has had the right factors since
    report 36. With both corrected, in memory only, Mode 1 delivered one face at both noise levels. A larger allowance has a price:
    a sphere can then pass for a narrow band between two circles (`recon/meshctx.py:200-202`). So it belongs together with
    the rule for the own surface (6.1), which takes the surface that is closest to the facets.
14. **The program does not notice small noise.** `precision` in `recon/exactsplit.py` (lines 472-483) measures how exact a
    mesh is on flat facets of three and more triangles in one plane, within 0.05 degrees. Some parts have no such facets,
    and in others noise breaks them up. The answer is then 0, which means exact: in 23 of 44 coarse meshes with 0.003 mm of
    noise and in 14 of 42 with 0.001 mm. So the band for exact meshes is used, and nothing fits into it (3.8).
15. **An error in `sort_out` when no region has a surface.** `recon/sortout.py:223` takes the largest of an empty list then.
    It was reached only in a test with changed limits, not in seven meshes with strong noise and the unchanged program.

## 19. Sources

Read, unless noted otherwise. (a): abstract or extract only.

- Agarwal, Aronov, Sharir (1999), Line transversals of balls and smallest enclosing cylinders in three dimensions, Discrete
  and Computational Geometry 21, 373-388 (a); (2001), Exact and approximation algorithms for minimum-width cylindrical
  shells, the same journal 26, 307-320 (a).
- Andres, Largeteau-Skapin, Rodríguez (2011), Generalized perpendicular bisector and exhaustive discrete circle recognition,
  Graphical Models 73(6), 354-364 (a).
- Anthony et al. (1993), Chebyshev best-fit geometric elements, report CWI NM-R9317.
- Bao, Shen, Wang (2025), Fast and robust point containment queries on trimmed surface, arXiv 2510.25159.
- Barrow, Smith (1978), Asymptotic properties of best L2[0,1] approximation by splines with variable knots, Quarterly of
  Applied Mathematics 36, 293-304 (a).
- Baumgärtner (2020), On the grid-based shape optimization of structures with internal flow and the feedback of shape
  changes into a CAD model, dissertation, TU München.
- Benkő et al. (2002), Constrained fitting in reverse engineering, CAGD 19 (a).
- Besl, Jain (1988), Segmentation through variable-order surface fitting, IEEE PAMI 10(2) (a).
- Bharathi, Muthuganapathy (2026), ABRA-CAD: geometry-guided reconstruction of CAD solids and construction programs, arXiv
  2611.37420 (section 3.3, appendix B.1).
- de Boor (1973), Good approximation by splines with variable knots, ISNM 21, 57-72.
- Boulch, Marlet (2014), Statistical criteria for shape fusion and selection, ICPR, 936-941 (a).
- Bubna, Stewart (1998), Model selection and surface merging in reconstruction algorithms, ICCV, 895-902; (2000), Model
  selection techniques and merging rules for range data segmentation algorithms, Computer Vision and Image Understanding
  80(2), 215-245 (a).
- Buchin, Plantinga, Rote, Sturm, Vegter (2007), Convex approximation by spherical patches, 23rd European Workshop on
  Computational Geometry, 26-29.
- Burchard (1974), Splines (with optimal knots) are better, Applicable Analysis 3(4), 309-319 (a).
- Chernov, Lesort (2003), Least squares fitting of circles and lines, arXiv cs/0301001.
- Chin, Cai, Neumann (2018), Robust fitting in computer vision: easy or hard?, ECCV, arXiv 1802.06464.
- Chinn (2020), Back to CAD: Robust morphing of CAD geometry based on simulation results, white paper, ITI.
- Chow (1960), Tests of equality between sets of coefficients in two linear regressions, Econometrica 28(3), 591-605 (a).
- Coeurjolly, Gérard, Reveillès, Tougne (2004), An elementary algorithm for digital arc segmentation, Discrete Applied
  Mathematics 139(1-3), 31-50 (a).
- Davidson, Mujezinović, Shah (2002), A new mathematical model for geometric tolerances as applied to round faces, Journal
  of Mechanical Design 124(4), 609-622 (a).
- Devillers (2003), The number of cylindrical shells, Discrete and Computational Geometry 30(3), 453-458 (a). Devillers,
  Preparata (2000), Evaluating the cylindricity of a nominally cylindrical point set, SODA, 518-527 (a).
- Dong et al. (2026), BrepRevise: agentic mesh-to-B-rep reconstruction via 3D feedback-guided surface instance refinement,
  arXiv 2612.26389.
- Duguet, Ngueveu, Lamothe (2026), On the minimum number of linear pieces ..., arXiv 2609.28794.
- Forbes, Harris, Jansen, van der Schoot, Taimre (2022), Combining optimisation and simulation using logic-based Benders
  decomposition, arXiv 2107.08390.
- Gortler, Gotsman, Thurston (2006), Discrete one-forms on meshes and applications to 3D mesh parameterization, CAGD 23(2),
  83-112.
- Groch, Poniatowska (2020), Simulation tests of the accuracy of fitting two freeform surfaces, IJPEM 21, 23-30.
- Groiss, Jüttler, Mokriš (2021), 27 variants of Tutte's theorem ..., CAGD 85, 101975.
- Guo et al. (2022), ComplexGen: CAD reconstruction by B-Rep chain complex generation, arXiv 2205.14573 (a).
- Holmsen, Wenger (2017), Helly-type theorems and geometric transversals, Handbook of Discrete and Computational Geometry,
  3rd ed., ch. 4, 91-123.
- Hooker (2019), Logic-based Benders decomposition for large-scale optimization, arXiv 1910.11944.
- Houle, Toussaint (1988), Computing the width of a set, IEEE PAMI 10(5), 761-765 (a).
- Huysmans, Sijbers (inventors; owner: University of Antwerp), Method for mapping tubular surfaces to a cylinder, US patent
  8,933,932 B2, 13 January 2015.
- Jiang, Mohamed, Hitt, Lomakina, Jiang, Jang (2026), Learn the solid, not the file ..., arXiv 2609.11573. Jiang et al.
  (2023), Structure-aware surface reconstruction via primitive assembly, ICCV, 14171-14180 (a).
- Kalvin, Taylor (1996), Superfaces: polygonal mesh simplification with bounded error, IEEE CG&A 16(3), 64-77 (as described
  in Heckbert and Garland 1997).
- Kermarrec, Kargoll, Alkhatib (2020), Deformation analysis using B-spline surface with correlated terrestrial laser scanner
  observations: a bridge under load, Remote Sensing 12(5), 829 (a).
- Kovács, Várady (2020), Constrained fitting with free-form curves and surfaces, Computer-Aided Design 122, 102816 (a).
- Lecallard, Robinson, Marques (2021), Mesh and geometry manipulation for optimization and inverse design, AIAA SciTech
  Forum, 2021-1901 (section II.B read).
- Lukács, Martin, Marshall (1998), Faithful least-squares fitting of spheres, cylinders, cones and tori for reliable
  segmentation, LNCS 1406, 671-686; Marshall, Lukács, Martin (2001), Robust segmentation of primitives from range data in
  the presence of geometric degeneracy, IEEE PAMI 23(3), 304-314.
- Milanese, Vicino (1991), Optimal estimation theory for dynamic systems with set membership uncertainty, Automatica 27(6)
  (a).
- Milnor (1969), A problem in cartography, American Mathematical Monthly 76(10), 1101-1112 (not opened; the bound as
  restated in Petrunin 2026, Milnor's cartography problem, arXiv 2608.20265).
- Nan, Wonka (2017), PolyFit: polygonal surface reconstruction from point clouds, ICCV, 2372-2380.
- Neumaier, Shcherbina (2004), Safe bounds in linear and mixed-integer linear programming, Math. Program. 99, 283-296
  (section 4, in the preprint).
- O'Rourke (1981), An on-line algorithm for fitting straight lines between data ranges, CACM 24(9), 574-578.
- Pence, Smith (1982), Asymptotic properties of best Lp[0,1] approximation by splines, SIAM Journal on Mathematical Analysis
  13(3), 409-420 (a).
- Pratt (1987), Direct least-squares fitting of algebraic surfaces, SIGGRAPH, Computer Graphics 21(4), 145-152 (a).
- Qin et al. (2026), Autoregressive B-Rep shape generation with parametric surfaces, arXiv 2607.17093 (a).
- Rossignac, O'Connor (1989), SGC: a dimension-independent model for pointsets with internal structures and incomplete
  boundaries, in: Geometric Modeling for Product Engineering, 145-180 (as described in course notes of Rossignac, 1996).
- Schöpfer, Chernov (2020), Certified efficient global roundness evaluation, Journal of Optimization Theory and Applications
  186(1), 169-190 (a).
- Schuirmann (1987), A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence
  of average bioavailability, Journal of Pharmacokinetics and Biopharmaceutics 15(6), 657-680, doi 10.1007/BF01068419 (a,
  from PubMed).
- Shen, Zhao, Yan, Wang (2025), Mesh2Brep: B-Rep reconstruction via robust primitive fitting and intersection-aware
  constraints, IEEE TVCG 31(10), 6661-6676 (a).
- Sun, Mordohai (2019), Oriented point sampling for plane detection in unorganized point clouds, ICRA, arXiv 1905.02553.
- Taubin (1994), Distance approximations for rasterizing implicit curves, ACM Transactions on Graphics 13(1), 3-42 (a).
- Tong, Alliez, Cohen-Steiner, Desbrun (2006), Designing quadrangulations with discrete harmonic forms, SGP (a).
- Xu, Jiang, Shan, Zhang, Li (2016), Investigation on the weighted RANSAC approaches for building roof plane segmentation
  from LiDAR point clouds, Remote Sensing 8(1), 5.
- Zheng (2020), A simple unified branch-and-bound algorithm for minimum zone circularity and sphericity errors, Measurement
  Science and Technology 31, 045005 (a).
- Open-source tools, 2026: metrologymaven, mesh2step, monstertruck (pull request 300). Not open source: the program behind
  Armstrong (2026), SOLID evidence, an article on dev.to (version 1.30, 8 December 2026). Its licence (PolyForm Noncommercial
  1.0.0) does not allow commercial use of the code. The public documentation of Parasolid, ACIS and OpenCascade.
- Not opened: Drieschner (1993), Chebyshev approximation to data by geometric elements, Numerical Algorithms 5(10), 509-522.
  It may contain more than the report of Anthony et al.

## Appendix A. The proofs of section 5

### A.1 One formula for circles and lines, spheres and planes

Let a circle (in space: a sphere) have centre `c` and radius `R`. Put `A = 1/(2R)`, `b = -2 A c`, `e = A (|c|^2 - R^2)`. For
a line (a plane) let `A = 0`, `b` the unit normal and `e` the offset. Let `d` be the signed distance of a point `q`
(outside positive). Then

    f(q) = A |q|^2 + b.q + e = d + A d^2,        |b|^2 - 4 A e = 1.                                        (1)

(`A |q-c|^2 - A R^2 = A (d + R)^2 - A R^2 = 2 A R d + A d^2`, and `2 A R = 1`.) A plane is the case `A = 0`, not a limit at
infinity: nothing becomes singular. This form is known (Pratt 1987; Chernov and Lesort 2003). Lukács et al. (1998) and
Marshall et al. (2001) use the same idea with other unknowns for cylinders, cones and tori.

**Statement 5.** Let the circle or line, with `R >= r`, be within `t_i` of the points `q_i`, and let the origin be one of the
points, with tolerance `t_0 < r`. Then

    -t_i <= f(q_i) <= t_i + A t_i^2,                                                                        (2)
    1 - 2 A t_0 <= |b| <= 1 + 2 A t_0.                                                                      (3)

Let `u_1 ... u_K` be unit vectors such that every direction is within an angle `s` of one of them. Then for one `k`

    b.u_k >= (1 - 2 A t_0) cos s,   |b - (b.u_k) u_k| <= tan s (b.u_k).                                      (4)

(2), (4) and `0 <= A <= 1/(2r)` are linear in the unknowns `(A, b, e)` (in space the second part of (4) is a cone, to be
replaced by a circumscribed pyramid). **If these inequalities have no solution for any `k`, no circle with `R >= r` and no
line is within `t_i` of the points.**

*Proof.* (2): `d >= -R` gives `1 + A d >= 1/2`, so `f = d (1 + A d)` has the sign of `d`; for `d < 0` it is at least `d`, for
`d >= 0` at most `t + A t^2`. (3): `|b| = 2 A |c| = |c| / R` and `|c| = R + d_0`. (4): the direction of `b` is within `s` of
some `u_k`, and `|b| >= 1 - 2 A t_0 > 0`. ∎

**Statement 6 (little is lost).** Let the inequalities have a solution `(A, b, e)` for some `k`, let `t_0 < 0.24 r` (for 16
directions), and put `B^2 = |b|^2 - 4 A e`. Then `B > 0`, and a circle or line with a radius of at least `B r` exists that
keeps all tolerances enlarged by a factor of, to first order, at most `1 + s^2/2 + 2.5 t/R`.

*Proof.* From (4) and `e = f(0) <= t_0 + A t_0^2` follows `B^2 >= (1 - 2 A t_0)^2 cos^2 s - 4 A t_0 (1 + A t_0)`. The numbers
`(A, b, e)/B` satisfy (1), so they are a true circle or line, with distances `d + (A/B) d^2 = f/B`. To first order `1/B` is at
most `1 + s^2/2 + 4 A t_0`, and with (2) `|d|` is at most `(t/B)(1 + A t)`. With `A = 1/(2R)` this is the factor above. ∎

With 16 directions and `t` = 0.05 mm the factor is at most 1.02 for `R` = 100 mm, 1.03 for 10 mm, 1.07 for 3 mm, 1.18 for 1 mm
and 1.47 for 0.5 mm.

### A.2 Cylinders: only the direction has to be searched

A cylinder has five numbers. Seen along its axis it is a circle, and Statement 5 deals with circles without any search. What
is left is the direction of the axis. The half sphere of directions is covered by cells.

**Statement 7.** Let `w` be a direction, `P_0` an observation (the pivot), and for each point `P_i` let `h_i` be its height
above `P_0` along `w`, `q_i` its position in the plane across `w`, `rho_i = |q_i|`. If a cylinder whose axis is within the
angle `eps <= pi/2` of `w` is within `tau` of all points, then a circle is within

    t_i = tau + |h_i| sin(eps) + rho_i (1 - cos(eps))                                                       (5)

of all `q_i`. The pivot keeps `t_0 = tau`.

*Proof.* Turn the cylinder by the angle `phi <= eps` between the two directions, about the line through `P_0` that is
perpendicular to both. Now its axis has the direction `w`, and it is within `tau` of the turned points. In coordinates `x`
along the line of rotation, `y` across it in the plane, and `h`, the turned point has the in-plane position
`(x, y cos(phi) -+ h sin(phi))`. It has moved in the plane by at most `|h| sin(phi) + |y| (1 - cos(phi))`, which grows with
`phi`. The distance to a cylinder of direction `w` depends on the in-plane position only and changes at most as fast. ∎

So: if for every cell of a cover the inequalities of Statement 5 with (5) have no solution, **no cylinder of radius `r` or
more holds the points, and no plane either** (a plane contains directions; one of them lies in some cell, and seen along it
the plane is a line). Cells that are not empty are divided into four. Smaller radii are excluded as soon as three
observations form a triangle whose three heights exceed `2 (r + tau)`: a triangle inside a round bar of radius `r + tau`
lies in a strip of twice that width. A sphere of radius below `r` is excluded by two observations farther apart than `2 (r +
tau)`.

The search ends with a decision up to a small gap: once `|h| sin(eps) + rho (1 - cos(eps))` is below `eta tau`, either
Statement 6 gives a cylinder within `(1 + eta)` times its factor times `tau`, or the cell is empty.

### A.3 Cones, and turned surfaces in general

A cone here is one nappe, the points with a radius `>= 0`. The two nappes count as two surfaces, although a CAD kernel
stores them as one. Let the axis have the direction `w` and pass the plane of the pivot at `c`. Let the radius be `R(h) =
R_0 + m h`, where `m` is the tangent of the half angle and `R_0 >= r`. With `D_i = |q_i - c| - R(h_i)` the distance to the
cone is at least `|D_i| / sqrt(1 + m^2)`. Put `A = 1/(2 R_0)`, `b = -2 A c`, `e = A (|c|^2 - R_0^2)`, `g = 2 A m`, `n = A
m^2`. Then

    f_i = A |q_i|^2 + b.q_i + e - m h_i - n h_i^2 = D_i (1 + g h_i) + A D_i^2.                               (6)

**Statement 8.** Let `R_0 >= r`, `T_i = t_i sqrt(1 + max(m_0^2, m_1^2))` and `T_0 < r`. Every cone (one nappe) with
`m_0 <= m <= m_1` that is within `t_i` of all points satisfies

    -T_i (1 + g h_i) - 3 A T_i^2 <= f_i <= T_i (1 + g h_i) + A T_i^2,                                        (7)
    2 A m_0 <= g <= 2 A m_1,      A min(m^2) <= n <= A max(m^2),      m_0 <= m <= m_1,                        (8)

`0 <= A <= 1/(2r)`, and (3), (4) with `T_0`. All of this is linear in `(A, b, e, m, n, g)`. If the axis may deviate from `w`
by `eps`, use `t_i = tau + 2 sin(eps/2) |P_i - P_0|`.

*Proof.* Let `R = R(h_i)`, so `2 A R = 1 + g h_i` and `f_i = A ((R + D)^2 - R^2)` with `0 <= R + D <= R + T`. This gives the
upper bound. Because `R >= -D`, `f_i + 2 A R T + 3 A T^2 = A (2 R (D + T) + D^2 + 3 T^2) >= A (3 T + D)(T - D) >= 0`, which
is the lower bound. (8) are the products of `A >= 0` with the limits of the cell. A rotation by `phi` moves a point at the
distance `|P_i - P_0|` from the pivot by `2 sin(phi/2) |P_i - P_0|` at most. ∎

Three numbers are searched instead of six (direction and slope). `m = 0` is the cylinder. Slopes of both signs are searched;
then half the sphere of directions is enough. Slopes above 1 need a second form of (6) with the roles of `h` and the radius
exchanged; that is not worked out.

**Cones that are narrow at the pivot.** Let three observations form a triangle whose three heights exceed `2 (r + T)`, with
`T = tau sqrt(1 + m_max^2)`. If the proof succeeds with each of the three as the pivot, no cone of these slopes holds the
points, whatever its size. *Proof.* If its radius were below `r` at the heights of all three, they would lie in a round bar
of radius `r + T` about its axis, and the triangle in a strip of width `2 (r + T)`. So the radius is at least `r` at one of
them, and that run excludes the cone. ∎

For a torus, and for every surface turned from one arc or one line, the axis itself is searched: its direction and its
place, four numbers. In the half plane beside the axis the profile is again a circle or a line, and Statement 5 applies with
`t_i = tau + 2 sin(eps/2) |P_i - P_0| + (size of the cell of places)`. The place has no limit of its own. But if the axis is
farther from the pivot than `D + D^2/(2 eta tau)`, `D` being the largest distance of a point from the pivot, the surface is
within `eta tau` of a cylinder or plane on these points, and A.2 covers it with the tolerance `(1 + eta) tau`. This is
derived but not tested; it will be slow.

### A.4 A quick test for all quadrics at once

Planes, spheres, cylinders, cones and pairs of planes are quadrics: `x.Q x + l.x + z = 0`, ten coefficients `v`. Let
`phi_i` be the ten monomials at the point `x_i` and `G_i` the matrix of their gradients, so that the quadric has the value
`phi_i.v` and the gradient `G_i v` there. Let `E` be the diagonal matrix with `v.E v = |Q|^2`: 1 for `x^2, y^2, z^2`, 1/2 for
`xy, xz, yz`, 0 for the rest.

**Statement 9.** Let `w_i >= 0`, `M = sum w_i phi_i phi_i^T`, `N = sum w_i G_i^T G_i`, `W = sum w_i`. If for one `L > 0` the
matrix

    M - t^2 [ (1 + L) N + (1 + 1/L) t^2 W E ]                                                               (9)

is positive definite, there is no quadric (no `v` other than 0; planes, pairs of planes and other degenerate cases included)
that has, for every `i`, a point within `t` of `x_i`.

*Proof.* Let `y_i` be a point of the quadric with `|x_i - y_i| <= t`. Taylor's formula is exact for quadrics, so the value at
`x_i` is `(G_i v).(x_i - y_i) - (x_i - y_i).Q (x_i - y_i)`, at most `t |G_i v| + t^2 |Q|` in size. Its square is at most
`(1+L) t^2 |G_i v|^2 + (1+1/L) t^4 |Q|^2`. Add up with the weights: `v.M v <= v.(...) v`, which contradicts (9). (For a single
point and a single quadric this inequality is Taubin's, 1994.) ∎

The weights are free; more weight on the worst points sharpens the bound. One eigenvalue problem per try, about 0.3 s
altogether.

| Two pieces | Proved above | Largest distance of the best quadric found |
|---|---|---|
| Flat and tangent fillet of radius 5 | 0.0988 mm | 0.1014 mm |
| Flat and tangent fillet of radius 1 | 0.0244 mm | 0.0253 mm |
| Two coaxial cylinders, radii 10 and 10.5 | 0.244 mm | 0.250 mm |
| Cylinder and coaxial cone of 5 degrees | 0.0551 mm | 0.0555 mm |
| Same cylinder, two pieces (control) | 0 | 0 |

For large misfits the bound can be weaker. For three planes of a box corner 2.07 mm are proved, and the best quadric found is
3.3 mm off. For a sphere cap of radius 10 beside a flat it is not weaker: 1.68 mm are proved, and a pair of planes holds both
within 1.87 mm. The test can never separate two flats, since a pair of planes is a quadric. A general quadric also follows
some pairs that no sphere, cylinder or cone does. So it is a first test, not a replacement for A.2 and A.3.

### A.5 What counts as proof

"The solver says infeasible" is no proof. **Statement 10.** Let the inequalities be `H x <= a`, and let `x` lie in the box
`l <= x <= u`. If for some `y >= 0`, with `c = H^T y`,

    sum_j min(l_j c_j, u_j c_j) - y.a > 0,                                                                  (10)

no `x` in the box satisfies them. *Proof.* For such an `x`, `y.(H x - a) <= 0`, but its least value over the box is the left
side of (10). ∎

The vector `y` comes from the solver, and it may be wrong in any way: only (10) counts, and the rounding error of evaluating
it is bounded in advance. This idea is standard for linear programs (Neumaier and Shcherbina 2004). The box follows from the
geometry (`A <= 1/(2r)`, (3), `|e| <= t_0 + A t_0^2`, (8)). The numbers that go into (10) have rounding of their own. The
half angle of a cell must be computed from its sine (from the cosine it loses 1.6e-8 rad); after that, 1e-9 mm added to the
tolerance was enough in 3166 constructed limit cases with parts of up to 2 m.

The nonzero entries of `y` name the observations that contradict each other in one linear program; at most as many are
needed as there are unknowns plus one. A whole proof uses other observations in other cells: for the radii 10 and 10.2 mm
782 programs and 29 of 32 points. But points can be left out as long as the proof still succeeds. In three cases six points
were left, and such a handful can be shown as the reason for a necessary edge.

### A.6 Tests

A set may be thinned out before the proof: a refusal of some points is a refusal of all. This does not hold for "exists": a
surface found for the thinned set has to be tested at all observations. In the prototype 24 to 72 points are used. Python, one
core, all runs with `r` = 0.5 mm. In every row with "none" three points form a triangle with all heights above 18 mm, where
1.1 mm is needed, so smaller cylinders are excluded as well.

| Test (tolerance 0.05 mm) | Cylinder | Cone or cylinder |
|---|---|---|
| Two pieces of one bore of radius 10 | exists | exists |
| Radii 10 and 10.08, one axis | exists, 0.040 mm | exists, 0.032 mm |
| Radii 10 and 10.2, one axis | none, 1.6 s | none for radii of 0.5 mm and more at the pivot, 18 s; none of any size with three pivots, 78 s |
| Radius 10 twice, axes 0.3 mm apart | none, 1.7 s | the same, 17 s; with three pivots 54 s |
| Radius 10 twice, axes 0.08 mm apart | exists, 0.032 mm | exists |
| Flat and fillet of radius 3 beside it | none, 1.8 s | open after 22 s |
| Two flats, step 0.08 mm | exists, 0.040 mm | open after 6 s |
| Two flats, step 0.3 mm | none, 6.4 s | open after 22 s |
| Cone of 3 degrees | none, 1.2 s | exists |

The cone column was run with the safer constants 4 and 5 in place of 3 and 1 in (7), except the 54 s. With (7) as written the
two proofs take 9 and 8 s, and 12 134 cone cells were tried again: none came out empty.

**Is the proof sound?** Cells that contain the axis (and slope) of an admissible surface must never come out empty. 21 327
such cells of 1479 sets were tried, and none did. The sets include short arcs, narrow bands, radii from 0.5 to 1e7 mm,
planes, tips between the points, slopes from -1 to 1, points and pivot exactly at the limit. In 174 000 further random cells
the true surface satisfied every inequality up to rounding.

**Is it sharp?** In 10 pairs without a common cylinder it succeeded for tolerances up to 88 to 98 % (median 96.5 %) of the
smallest largest distance that a search found. For cones it is slower: for two flats, and for a flat beside a small fillet,
the search over the slopes did not reach a decision in the time given.

### A.7 Bounds for every division

**Statement 4 (bounds for every division).** (a) If for each pair of `n` disjoint sets of observations no allowed surface
holds a share of at least `1/(n-1)` of both, every model has at least `n` surfaces. (b) If weights `>= 0` on the
observations are chosen so that no allowed surface holds more than 1 in total, every model has at least as many surfaces as
the sum of all weights.

*Proof.* (a) With at most `n-1` surfaces each set has one that holds at least `1/(n-1)` of it; two of the `n` sets must share
that surface. (b) Add up the weights held by the surfaces of a model: at most 1 each, and together all. ∎

## Appendix B. The law of the mesher (12.3)

A mesher cuts a circular edge of radius `R` and angle `phi` into

    n = the larger of phi/phi_0 and phi / (2 arccos(1 - h_0/R)), rounded up       (for h_0 < 2R),              (17)

with one largest angle `phi_0` and one chord height `h_0` for the whole file. Every edge that is certainly round restricts
the pair:

    phi_0 >= phi/n,   h_0 >= R (1 - cos(phi/(2n))),   and, for n > 1, not both
    phi_0 >= phi/(n-1)  and  h_0 >= R (1 - cos(phi/(2(n-1)))).                                               (18)

**Statement 21.** Let all circular edges of a file be cut by (17) with one pair and by no further rule. If some pair
satisfies (18) for all certain edges, but none satisfies (18) for these and for a doubtful strip with the values `(R', phi',
n')`, the strip is no arc with these values. If no pair satisfies (18) even for the certain edges, the file was not meshed
by (17), and nothing follows. One pair decides, the smallest: the largest `phi/n` and the largest `R (1 - cos(phi/(2n)))` of
all edges considered.

This is the method of section 4 again: sets of possible settings, intersected.

*Checked* on 62 meshes with round edges (31 parts, fine and coarse), all made by OpenCascade. One pair explains every
circular edge in 56 of them. In the other 6 the certain edges contradict each other, because this mesher gives a circle at
least three segments and some edges more than the law asks for; there the law is silent. The settings found are not the ones
that were given: OpenCascade works with half of both. Applied to strips that reports call doubtful ("may be round"): on the
constructed disk of the benchmark they would need a chord height of 2.4 mm where the law allows 0.025 mm (fine) and 0.25 mm
(coarse); on the fine ABC 1496 0.65 mm where it allows 0.011 mm. On the coarse ABC 1496 only the turn of 45 degrees to the
next strip excludes them. None of them is round in the true part.

**Limits.** On the coarse bracket the law excludes an arc, correctly: the true face there is freeform, not flat. So the law
can say "no arc", never "flat". Other meshers have more rules: a longest edge, a least size, a chord height that shrinks
with the radius. In random files with such rules a true arc was excluded in 2 to 4 % of the cases. So it is evidence for a
warning, not a proof.
