# 44. The cooled blade in NX: what NX found wrong, and faces that are whole

The rehearsal of report 42 gave a closed solid of the cooled turbine blade, 1039 faces, valid for OpenCascade. NX read it
as one solid and refused it: 64 entries of self-intersecting faces and edges, 7 faces without an area, and four places
where the certified test for self-intersection (S4) could not decide. This report says what each of them was, where it
came from, what was changed, and what the corrected code makes of the blade. The part is not in the repository; all
tests use geometry of their own.

In short: **the faults were real, and they were ours.** Neither the STEP file nor NX's import made them. They sat on faces
that the part does not have: stand-ins, several simple surfaces beside each other for one smooth wall. Most of the
correction is therefore the surface consolidation of report 41, on exact fine meshes. One complete run from the STL file with
the corrected code took 30 minutes. Its solid has 809 faces and not one flat triangle, passes S1 to S4, S6 and the STEP round trip,
and NX accepts, saves and reopens it without a fault (section 6).

## 1. What NX found, mapped to our faces and edges

NX numbers faces and edges anew at every import. So each reported object was sampled in NX (points on its curve or face),
and found again in our solid by position: same border edges, distance of the points, and the triangles of the mesh under it.
Because the original CAD is known, each triangle also says which face of the part it is on.

| NX's finding | Objects | What they are in our solid |
|---|---|---|
| Self-intersecting edges | 18 (listed 40 times) | 11 run inside one face of the part, 7 between two faces of one film hole that go over into each other smoothly. They go back and forth, some with hooks: corners of up to 175 degrees |
| Self-intersecting faces | 24 | 12 on the wall of the shank (one face of the part), 9 at film holes, 2 on the skin, 1 on a plane of the shank |
| Faces without an area | 7 | 3 slivers of 0.002 to 0.003 mm^2; 3 stand-ins of 0.8 to 15 mm^2 whose border crosses itself, so that NX finds no area; 1 that NX made when it cut such a face |
| Undecided by S4 | 4 | Two wedges between stand-ins, thinner than the accuracy of the surfaces; two nearly coincident faces less than 0.001 mm apart; a pair that used up its work limit |

Of 7114 mm of borders in our solid, 1165 mm were no borders of the part.

**The possible origins, one by one:**

| Possible origin | Finding |
|---|---|
| Real self-intersection of the geometry | **Yes**, in the borders. Where two stand-ins run beside each other on one smooth wall they cross at almost no angle. Their common edge follows the triangles, goes back and forth, and has hooks of 0.02 to 0.05 mm. Within our edge tolerance that is one line, but as a curve it crosses itself |
| Self-intersecting trimming curves | The same places: the trimming curve is the image of that edge |
| Seams of periodic surfaces | No. 2 of the 18 edges are seams of a face, with the same hooks as the others |
| Invalid or overlapping trimming curves (pcurves) | No. Every one is within the tolerance of its edge (part of OpenCascade's validity test, which the solid passes) |
| Degenerate edges or loops | The 3 slivers. They were left over when triangles were sorted between neighbouring regions |
| STEP translation | No. NX's importer reports no error, and each fault is in our solid before it is written |
| Sewing or healing by OpenCascade | No. The regions had these borders before anything was sewn |
| NX's reading of tolerances | It shows the faults, it does not cause them. Where an edge is not on both of its faces to NX's precision, NX replaces it by their intersection and gives it about three times our tolerance. Between two surfaces that cross at 2 to 9 degrees that line may be 0.1 mm away, and with a hook in it there is no valid one |

OpenCascade accepts all this, because its test asks whether an edge is within its tolerance of both faces. It does not ask
whether the tolerance is wide enough to hide a loop. So passing OpenCascade says little about NX, and the check in NX stays part
of the export.

## 2. Why there were stand-ins

The mesh is exact: its vertices lie on the part to 0.00003 mm, its facets are at most 0.0034 mm off it. The segmentation
still judged everything by the fit tolerance of 0.05 mm. There a cylinder, a cone and a torus together hold a freeform wall as well
as one spline does, and simple surfaces came first. Nine causes were corrected:

| Cause | What was changed | Where |
|---|---|---|
| Simple surfaces were taken for a freeform wall because they are within the tolerance | On a mesh that shows itself to be exact, a simple surface counts as a face of the part only if it holds most of its vertices within 0.001 mm, or as well as the one surface of the whole group does | `segment` |
| The wall of the shank had no surface at all: it changes from a rounded rectangle into the outline of the airfoil, and openings cut 30 to 50 % of every section | Sections across the direction whose planes hold most of the wall; a section may be of several pieces; the parameter round the wall is a harmonic function on it, which needs no corner to start from | `spanaxis`, `slicing`, `harmonic`, `sections` |
| Flat floors that run out into the skin pulled its surface 0.15 mm off | The first fit is to the curved triangles alone; planar pieces are then judged by it | `walls` |
| Slivers of a plane hung on the walls beside it | Triangles whose corners are on the plane go to it, whatever their own normal says (9800 triangles, 49 mm^2, to 226 planes) | `borrowed` |
| The end of a slot was taken for a cylinder that misses it by 0.02 mm | A region whose simple surface misses most of its vertices by more than 0.001 mm gets the extruded or turned one it shows | `sweptjoin` |
| Single triangles of the skin at the mouth of a film hole made its rim a hook | A triangle that its own surface misses by five times what is usual there, and by five times what the neighbour does, goes to the neighbour | `sortout` |
| Pointed ends of faces were given to a wall that misses them | They stay, unless their own surface holds them no better | `narrow` |
| The first row of a rounding turned a flat side of 98 mm^2 into a freeform face | A freeform region that one plane holds within a tenth of the tolerance is that plane | `sortout` |
| Slivers of a wall went to an exact plane that meets it at 3 degrees, and made a notch of 0.02 mm in their edge | What is not on an exact face does not go to it where another neighbour holds it as well as its own triangles | `merge` |

None of this lowers a tolerance or removes a feature. The rules apply to meshes that show their own accuracy (a CAD
tessellation, a finite-element mesh). A scan is treated as before.

## 3. Surfaces as close as the mesh can tell

When the faces were whole, a last kind of fault remained: a film hole whose rim met the flat ground beside it at 2 degrees
instead of 90. The hole's surface was within the tolerance at every vertex, but 0.086 mm off its own facets: between the
far corners of a wide facet nothing holds a spline. An edge lies where two surfaces meet. If one of them is off by *e*, the edge
moves by *e* / sin(angle), so at a small angle a small error moves it far.

On an exact mesh with fine facets every freeform surface that is more than its chord error off a vertex or a facet of its region
is now fitted once more at the end (`closer`). The fit starts from the surface there is, adds knots only in the spans
that need them, and takes points from the inside of the facets as well. A surface that folds is never taken. On the blade
26 of the 88 freeform surfaces were fitted again; the wall of one film hole went from 0.087 to 0.013 mm, the skin from 0.039 to 0.022 mm.

## 4. The export to NX

Two faults of the export itself came to light, both on a part that NX had already found faultless:

- NX gives the volume of a solid by an integral, with an uncertainty of its own: for the blade 1 % after 30 s, though the value
  was right to 0.0000003. The check compares volumes to 0.0001, so it could not decide, called the part "open" and tried
  three more ways to read it. Now NX's own triangulation of the part decides where the integral is that vague: its volume has to
  agree within the integral's uncertainty and the error of the triangles. The integral alone is never enough.
- These tries used up the time limit, and the good part, already saved, was lost while it was being checked again.
  The batch job now knows how long it has. It stops looking for a better form when the time left is less than 2.5 times that of
  the slowest try, as long as it has one without a fault.

No check was relaxed: a part is still written only if NX's data structure, consistency, face-face, sheet and self-intersection
tests all find nothing, no face is without an area, and points, area and volume agree in both directions after it was saved and opened again.

## 5. The search for faces, and one edge

**Order of the work.** The segmentation has a budget of work, not of time, so that a result does not depend on the computer. On
meshes with many loose pieces the new rules used it up before every group had had its turn: on the coarse combustor mesh some faces that
had a surface before had none. Now every group first gets the one surface that may hold all of it; other cutting directions are
tried only where that fails; loose groups are looked at a second time at the end. The budget is 16 500 units for each mesh
instead of 15 000 (times the factor of report 42 for large meshes). Four of the 114 test meshes reach it.

**An edge with a hook at its end.** Where two surfaces run into each other tangentially their edge is drawn through points found one
by one. The last of them could lie beyond the end of the edge, which gave a hook of 0.0004 mm; S4 found it. The points are now put
in order along the edge, and those past its ends are left out (`tangency`).

**Revolved features in NX.** The export makes some parts as features of their own. NX refused to open its revolved ones for editing
("Tolerance error"): in a batch job NX gives such a feature the tolerance zero, unless one is set. It is set now.

## 6. The blade: one complete run

From the STL file alone, tolerance 0.10 mm, commit `7f2409a`, limit 90 minutes. The original CAD file was used only afterwards, to compare.

| | Rehearsal of report 42 | Complete run |
|---|---|---|
| Time | 46 to 50 min, added up from single stages | 29 min 49 s: segmentation 11.6, sorting and joining 3.1, solid 6.8, S1 to S4 2.5, STEP written and read back 2.4, deviation 3.3 |
| Peak memory | not measured | 6.7 GB |
| Faces | 1039 | 809: 432 planes, 272 cylinders, 16 cones, 1 torus, 88 splines |
| Flat triangles | none | none |
| S1, S2, S3 | pass | pass |
| S4 | undecided at 4 places | pass |
| STEP round trip, S6 | pass | pass; the largest tolerance is 0.033 mm |
| Faces of the original that are one piece | 1401 of 1542 | 1467 of 1542; no face has more than 4 pieces |
| Wall of the shank | 95 faces | 1 face, at most 0.010 mm off, beside three slivers of up to 0.1 mm^2 |
| Holes, pins, through-openings | 91, 134, 239 | 91, 134, 239, as in the original |
| Volume (original 17 218.96 mm^3) | 17 217.9 | 17 218.86 |
| Area (original 16 340.37 mm^2) | 16 333.1 | 16 331.01 |
| Largest distance of the solid from the original | 0.074 mm | 0.037 mm, RMS 0.0017, P99 0.0057 |
| Largest distance of the original from the solid, without its defective skin | 0.073 mm | 0.054 mm, RMS 0.0018, P99 0.0054 |
| NX | refused | one solid, 811 faces, no fault, 171 s |

The run ends as `success_with_warnings`. 0.03 % of the judged points are above 0.10 mm, up to 0.76 mm, all at one place: the original has a
skin of 5 mm^2 there that is at most 0.018 mm thick. Within this tolerance no solid can contain it. The run says so and names the place.

**In NX** the part was imported from the STEP file, checked, saved, opened again and measured. NX's checks of the data
structure, consistency, crossing faces and self-intersection find nothing, before and after. 9950 points of our solid are at most
0.010 mm from NX's body, 2729 points of NX's faces at most 0.0052 mm from ours. What remains are remarks, not faults: 5
very small objects, 37 slightly misaligned ones, 82 edges with a larger tolerance. NX has two faces more than we have, because it
divides two of them.

## 7. Other meshes

The rules apply to exact fine meshes in general, so they were compared with the code before on others:

- **114 meshes, the search for faces alone:** 102 give the same regions. 11 differ; of the six that were compared with the known faces of
  their parts, five have more regions of the true kind (combustor coarse 160 to 169, SimJEB 148 181 to 193, 166 126 to 130, 205 79 to 82, 192
  195 to 196) and one as many as before (169: 84). One mesh was in one of the two sets only.
- **15 complete runs:** 13 give the same result, 2 a closer one (rms 0.033 to 0.015 mm, and 0.023 to 0.0075 mm). No result class changed.
- **All tests:** 3719 passed, 1 skipped.

## 8. Which steps of report 41 are done

For exact fine meshes: whole freeform faces (its step 3, in part), exact faces at the noise of the mesh, freeform walls with openings (6.1),
and surfaces fitted once more on what they finally hold (6.6). Not done: the messages of step 1, the comparison of a repaired part with its
original (1b), noisy meshes (1c), the rule for joins as a report of its own (2), the joint stage for noisy meshes (3), a consolidated
reference before Mode 3 (4), a choice that weighs the number of faces (5), and the steps 6 to 8 that build on them.

## 9. Limits

- About 40 small true planes of the blade (up to 2.4 mm^2, mostly in slots) lie inside freeform walls that miss them by 0.01 to 0.05 mm.
- One hardly curved side of the platform is divided into a plane and a spline, with a jagged border between them. Both are within the
  tolerance, and NX accepts them, but it is one face of the part.
- 81 true creases, ledges 0.02 to 0.055 mm deep at the mouths of film holes, are held within the tolerance and not split off.
- Sides of slots with only 8 to 12 facets stay divided into 3 or 4 exact planes or cylinders. These are the faces with 4 pieces, apart from the shank's wall.
- One true plane of the coarse mesh `nasa:lpt_vane5` (91.5 mm^2) is a freeform face, because the vertices at its border lie 0.02 mm off it.
- A cylinder and the plane tangent to it can become one extruded face. It is closer to the mesh than the cylinder was, but it is one kind less.
- Five large benchmark cases still run out of time, and SimJEB 205 still fails at the STEP round trip, as before.
- NX was asked about this one part and the parts of report 40. That a solid passes our checks says that OpenCascade accepts it. What NX says
  is known only after its own check, which the export makes every time.
