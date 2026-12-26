# 42. A mesh of two million triangles: five causes and what was changed

Mode 1 was tried on an internally cooled turbine blade: a public CAD part of 1542 faces (91 holes, 134 pins,
239 through-openings), tessellated at 0.01 mm and 5 degrees into 1 900 166 triangles. The run was stopped at
its limit of 45 minutes without a solid: 48 % of the area had no surface and stood as 753 083 flat triangles.
The test named five causes. This report says what each of them was, what was changed, how it was checked, and
what the blade gives now. The part itself is not in the repository; all tests use geometry of their own.

## 1. The five causes

| Cause | What was seen | What was changed | Where |
|---|---|---|---|
| The work budget was the same for every mesh | Four groups of 140 000 to 470 000 triangles used it up; more than 19 000 smaller ones were not even tried for a plane | Every group is first looked at for a plane, cylinder, cone, sphere or torus, with a budget of its own; the budget for the rest grows with the mesh above 300 000 triangles | `segment` |
| Two thirds of the time went into spline fits without a result | The openings of a wall (slots, film holes, feet of ribs) pulled its sections 0.6 mm inward; every fit failed at 0.15 to 0.8 mm, and was tried again by the next stage | Sections with bridges over the openings, anchors on true corners, a fit that starts from 20 000 evenly chosen vertices and is judged on all; a set of triangles that failed is not tried again | `slicing`, `anchors`, `sections`, `groupspline`, `sortout` |
| A wall was accepted only as a whole | The airfoil skin missed the tolerance at 1 to 2 % of its points, so all of its triangles stayed without a surface | A wall of more than 40 000 triangles keeps what one surface holds; the rest are groups of their own | `gaps`, `walls` |
| The accuracy of the mesh was measured wrongly | 0.0047 mm instead of 0.00002 mm, so exact faces were not found exactly | The noise is read from the quietest quarter of the planar facets, not from the largest ones, which bend | `precision` |
| Nothing stopped a hopeless assembly | Hours of work on a solid of 753 083 flat faces that no CAD system can use | Above 200 000 flat faces the run ends with `BREP.TOO_MANY_FLAT_FACES`, the regions found so far and the advice what to do | `facets`, `reconstruct`, `mode1` |

## 2. Exact faces of a large mesh

Exact faces are looked for from random starting triangles. Of a million triangles nearly all lie on a few
faces, so random starts found one in six of the blade's cylinders. In a mesh of more than 300 000 triangles
each patch of facets that join without a crease now gets starts of its own first, the largest patch first. Four
in five cylinders are found this way.

The usual random starts follow, for the parts of which everything is one smooth patch (a box with rounded
edges: its first start is on a plane, and says nothing about the rest). On a free-form skin they have no end:
every tenth start finds a slice of a few facets that happens to be a cylinder. A round of starts whose faces
are smaller than its starts therefore counts as one without a face. On the blade that is 18 s instead of
355 s, and 200 slices fewer in its skin.

## 3. Walls

A **wall** is a smooth group of more than 40 000 triangles. Three things were wrong with such groups.

**Their creases have errors.** The edge classifier misses an edge of a crease here and there, and one missed
edge joins two faces. A small group is parted again by its surfaces; a wall held the planes of a hundred ribs.
`gaps` therefore looks at the creases of a wall again. The chord error of the mesh tells which edges cannot lie
inside a smooth face, however small their angle, and a group is parted where its creases are almost closed.

**Their sections were bad.** A wall that goes round is fitted by plane sections across it. Where a section
runs over an opening it now follows a bridge, tangent to the wall on both sides, which gives the section its
length but is hardly data. An end that is not flat (a window in the rim, two slanted ends) leaves no room for
sections between the two ends. Such a wall is also cut across the direction it runs along, and there the
sections go on beside the opening. A group of ordinary size keeps the released direction first. A wall starts
with its own direction, because each fit of 400 000 triangles takes a minute.

**Their rims held foreign triangles.** A single triangle of a neighbouring plane made the outline of a wall
of 140 000 triangles go there and back, and the face could not be built. What hangs on a wall only over
creases is therefore left out, but only if it rises above the wall by more than the chords of two facets.
The slivers along the rim of a smooth wall have any angle to it, and leaving those out made the outline
ragged. Measured on the blade: foreign pieces rise by up to 37 chords, the wall's own slivers by at most 1.2.

**Walls that are only nearly extruded had loops in their profile** (of any size, on every mesh). ReShape tries an
extruded or turned surface first, and takes it if all vertices are within 0.001 mm of it. Three walls of the blade
miss an extruded one by up to 0.0016 mm. Their profile was held to 0.001 mm all the same, with 300 knots and loops
0.001 mm large between vertices that are close to each other. No vertex tells: they are all on it. But the surface
has any direction there, and one face of 1386 triangles was triangulated into 325 000. A profile whose direction
differs by more than 20 degrees from the way it goes over 0.02 mm is now refused, and fitted once more to 0.005 mm.
If it has loops then too, the wall is none, and gets a free surface. Two of the three are extruded from a profile of
49 and 30 poles now, and the third has a free surface.

**One wall crossed itself** (`pleats`, for every wall fitted by sections). Where a wall turns sharply the knots of its
surface are closer together than the vertices of the mesh. Beside the nose of the inner passage the poles went back and
forth by 0.01 mm. That made a pleat 0.2 mm long and 0.02 mm wide: within the tolerance of every vertex, valid for the
kernel, and proven to be a crossing by criterion S4. The poles about such a pleat are now moved towards the lines
through their neighbours, if no vertex gets farther from the surface than it was and than half the tolerance. Here 16
poles move by at most 0.03 mm, and the same check then proves the surface free of crossings.

## 4. The assembly of a very fine, exact mesh

With surfaces everywhere, 145 of about 1100 faces could still not be built. Their causes were general, not
the blade's. Most lay in what happens where a surface only stands in for the part's own one (a spline 0.03 mm
off, a cylinder for a prism of 24 sides). On an ordinary mesh a chord is farther from the part than a fit is,
and the surfaces say better where a corner is. On this mesh the chords are ten times closer than the fits, and
the vertices say it better. So the first four rules hold only for a **large network** (more than 100 000
vertices on all borders) of a mesh whose vertices are the part's own points. Below that size edges and
corners are made as before.

- **Corners changed places.** The common point of such surfaces lies about 0.1 mm beside the vertex, while a
  fine mesh has borders 0.005 mm long there. A corner now stays at its vertex where the moves would change a
  piece of border by more than 0.6 of its length.
- **The border of two planes was always a straight line**, also where the two planes stand in for a curved
  wall.
- **Edges swung out.** The curve of an edge goes only through the vertices that its shape needs, or it would
  have thousands of poles. From a dense row of them into a long straight piece such a curve left the border by
  up to 0.33 mm. Points of the border are now put back where the curve leaves it.
- **The second try** of a failed region, which uses the mesh vertices alone, still moved its corners.
- **The seam of a closed wall went through its openings** (for every mesh). OpenCascade places the seam of a
  face that goes all round at the corner nearest to the start of the surface, whatever else is on that line. On
  the wall of the largest cooling passage slots and film holes were on it: the face had an area of 0.03 instead
  of 826.86 mm². Where the line is not free, the surface now begins at a vertex whose line is. It is the same
  surface with another start: the face has 827.22 mm². One of the two ends of the wall may have corners. The line
  has to be free in the wall beside it as well, but only where the common edge is an end of that wall too: a tube
  that opens into the side of a wall says nothing about the wall's seam.
- **A wall whose two ends touch in one point was filled at both ends** (for every mesh). Two film-hole walls of the
  blade are like that: a hole cut at a slant leaves nothing of them on one side. The kernel puts no seam between
  two borders with a common vertex, but makes a face inside each. From the common vertex on the two borders are now
  one, and the surface begins there.
- **A closed spline did not begin where it was told to** (for every mesh) when the place was the very end of its
  period: it began a knot earlier, and all trimming curves of the face were off by up to 0.35 mm.
- **A cut rim came back wrong from the STEP file** (for every mesh). A hole through two free-form walls has a closed
  edge at each end. The kernel puts the seam where one of them begins and cuts the other there. Both parts keep the
  whole closed curve, and the STEP file only says where each begins and ends. The kernel's reader then gave one part
  the trimming curve of the other, up to 0.67 mm off: about 70 of the blade's tubes came back with a tenth or twice of
  their area. ReShape noticed it, since it builds on what the STEP file holds, and gave the holes rougher edges until it
  went well. Each part now has a curve of its own (`pieces`), exact, with the same parameters: all tubes come back as
  they were, and the file is read in half the time. And both ends of a hole now begin on one line of it
  (`rims.tube_lines`), so that nothing is cut: 194 holes and pins of the blade are like that.
- **The trimming curve of an edge got stuck in a small fold of a spline** (for every mesh). Where the nearest point
  jumps over such a fold, ReShape gave the edge to the kernel, whose own curve ended up 0.27 mm from it. The way
  through the fold is now measured closely and taken if it stays as near to the edge as the surface is elsewhere:
  0.08 mm here. An edge that goes through the part (a line through an aerofoil) still gets none: there the two nearest
  points are farther from each other than the edge is from the surface.
- **A trimming line jumped over the apex of a cone** (for every mesh). A cone goes on beyond its apex, turned round.
  One region of the blade is held by a cone of 85 degrees, nearly a plane, and an edge passes its apex at 0.37 mm. The
  two halves of the cone are 0.06 mm apart there, and the edge was nearer to the wrong one. The kernel found nothing
  wrong with the face, but it lay over itself, and in one millionth of its length the edge was 0.4 mm from its trimming
  line. That line now stays on the half on which the region is. A face with a border beyond the apex is refused.
- **Vertices were merged** (for every mesh). `BRepBuilderAPI_MakeWire` joins edges at their common vertex, but
  also at any vertex closer than its tolerance, and it moves that vertex. Beside a surface 0.05 mm off a vertex
  has a tolerance of 0.06 mm, and the edges here are 0.005 mm long: borders were folded together, and the
  facets beside them had no edges. The edges share their vertices already, so `wires` puts them together as
  they are.
- **A plane with holes was wrongly oriented** (for every mesh) when a hole came first among its borders:
  OpenCascade turns the first border of a face round if it encloses nothing. The repair of the finished solid
  used to put that right. Until then the face counted as faulty, and it was blamed, and changed, for whatever
  else was wrong. It is now made from the border that goes round the others.

In a large mesh three rules remove what is no border of a face, before and while the borders are made:

- **A strip without width** (`narrow`). A step in a wall that is lower than the tolerance stands between two
  borders that are one and the same line for the surfaces: a plane across a wall cuts the wall's surface once.
  Its triangles stand across the wall's surface, lie within the tolerance of it, and are slim or reach from
  border to border. They go to the wall when this makes its border shorter by more than twice the sewing
  tolerance. On the blade: 198 strips, 0.6 mm² in all, 10 s.
- **Crumbs** (`narrow`). Single triangles are left over where the neighbours have taken what was between: slivers of
  1e-7 mm² inside a wall, and pieces cut off a region. All their corners belong to the wall, and its surface holds
  them, so they go to it. A small face of its own, or one with a corner between other faces, stays. On the blade: 43.
- **A fold** (`folds`). Where such a strip opens into a slot that has a width, its last few hundredths of a
  millimetre remain. The border of the wall runs there to a point and back on one line, and the face's outline
  crosses itself. Edges now go past the point and past the vertices beside it. On the blade: 12 such points.

A region that still fails is made again from the vertices of its border alone, as before. In a large network
there is now a third way: **the mesh's own lines** (`lines`). A smooth curve needs room to turn. The border of a
region of a few facets, or one that runs in teeth of 0.06 mm through a strip of thin triangles, gives it none: the
curve makes a loop at the tip of a tooth. The lines between the vertices cross nothing, because the border of a
mesh region does not. Only the edges that cross become lines, or all edges of a region with no more than 40. A
border that crosses itself is now told when its face is made, not when the solid is complete, which on the blade
takes two minutes each time. After sewing only a face with a fault of its own is blamed; before, 160 regions were
blamed for two.

**Edges that cross beside their corner** (`crossing`). The first complete solids of the blade were valid for the
kernel, and still up to 15 of their 1183 faces could not be triangulated. Two were crumbs. In the others a corner had
been moved to the common point of its surfaces, and that was beyond the next points of its edges: both turn back at once
and cross each other up to 0.1 mm from it. The kernel's check ignores what lies within the tolerance of a vertex, the
kernel's mesher does not. The trimming curves of every new face are therefore looked at themselves, which takes 9 s for
the whole blade. Which crossing stops the mesher cannot be told from its size: loops of 0.1 mm at a corner did no harm
to some faces, and one of 0.006 mm was enough for another. So every loop larger than 0.001 mm counts. The remedy is
local, because one with all edges of a wall would change a thousand faces: the corner stays at its vertex, and if the
two edges still cross, these two become lines. A face whose edges cross even then, and that gets no triangles, is not
accepted, and its region gets another surface.

**A skin that no face can hold** (`skins`). One slot of the blade stops just before the other side of the wall. The
original CAD model has a skin of 5 mm² there, 0 to 0.014 mm thick. Its two sides belong to the region of the wall, whose
face therefore has a hole: the solid is open where the mesh has the skin. Two faces, each up to 0.05 mm from the mesh,
could not hold it without crossing each other. A solid that misses such a skin (thinner than the fit tolerance) and
nothing else is now accepted if the mesh has more than 200 000 triangles. A smaller one gets its faceted solid, as
before. The report says so (`BREP.SKIN_LEFT_OUT`: where, how large, how thick), and the run is at best a success with
warnings. The distance measured there, 0.8 mm, counts like any other.

**Three kinds of wrong blame** are gone, the first two in a large network:

- An edge has a 3D curve and a trimming curve on each face, and states how far apart they are. The kernel measures
  this at 23 points of the edge. When the edge is cut later (by the seam of the face beside it, or by sewing) the
  parts keep the number, and the kernel's own check, which takes 23 points of each part, finds slightly more: 0.000078
  instead of 0.000053 mm. It then calls the whole face unorientable. Of 125 faces of one attempt 102 had nothing
  else. The distance is now measured at 257 points of each edge and stated, as long as it is within the sewing
  tolerance of 0.01 mm or twice what was stated. What is farther apart remains a fault.
- A shell with a gap passes the kernel's check, because the check does not ask whether a shell is closed. The attempt
  failed without a culprit, and all regions with fitted surfaces were suspects. The faces beside the gap are now named.
- A solid that does not reach some triangles of the mesh is itself nowhere too far from it, because that is asked first.
  All its faces were sampled again all the same, with an allowance added to the distances. On the blade that took two
  minutes, and a wall of 470 000 triangles was given up although it was within its limit. The regions of the triangles
  answer now.

The repair loop also treats a wall differently: it is not dissolved into its neighbours (that took minutes and
never helped), and it is given up last, when nothing beside it can be changed any more. An attempt does not count
as one of the five when a surface could not even be made, or when it fails for less than a thousandth of the
triangles: in a large network an attempt makes only what has changed. There are 14 attempts at most in any case.

But for the skin above, no limit was enlarged and no check was relaxed: a face is accepted under the same conditions as
before (its area, its edges, the kernel's check, its distance from the mesh). One check became stricter. The finished
solid's edges are compared with its faces on at most 60 000 pieces of edges, which was enough for all edges of an
ordinary part, but only for a fifth of the blade's. The number now grows with the mesh.

Criterion S4 decides more than before (for every solid). It has to know whether a face goes round its cylinder more than
once. The range of a face as the kernel gives it holds the poles of its trimming curves, and a curve of degree 11 has
poles up to 12 beyond its ends: a film hole that goes round once seemed to go round three times, and stayed undecided.
The range is now that of the outline itself.

**A second network** (report 36) is assembled where the first one leaves regions without a surface, and the better solid
is taken. For a mesh of more than 200 000 triangles this takes many minutes, and it is now left out where the first solid
lacks a surface for no more than a thousandth of the area. Such a rest is what the split of a group leaves over between
its surfaces, pieces of a few facets. They had never been tried as a whole. In such a mesh they are now: all 13 pieces
of the blade are a plane, a cylinder or a torus within the tolerance (`regions`).

## 5. Time

Many steps went over the whole mesh once per region, which is quadratic for a part of a thousand regions.
They now look at the region's own triangles. The results are the same by construction and were compared where
that was possible: the borders of 26 regions of the blade are identical, 1.5 s instead of 32 s.

A triangulation of the whole blade takes three minutes. When a face has none, larger angles and smaller distances are
tried. That was done with the whole solid each time, five to eight times, also when nothing helps the one face. Now the
faces without triangles are asked alone first, the simplest of them before the others.

## 6. Checks

**Released against new code, on what the released code can do:**

| What | Cases | Result |
|---|---|---|
| Search for exact faces | all 114 meshes of the benchmark | the same faces on all 113 that can be built; 1074 s before, 834 s now |
| Segmentation | the same 114 | 109 the same; 4 better (below); 1 cannot be built, before and now |
| Whole Mode 1 | 15, among them the known failures and passing controls | all 15 the same: status, surfaces, distances, the checks S1 to S6; most in two thirds of the time |
| Criterion S4 | 108 solids of an earlier benchmark run | the same: all 108 free of crossings, before and now |

The four better ones have less area without a surface: SimJEB 148 from 5989 to 2552 mm², SimJEB 166 from 1968 to
1899 mm², the combustor from 23 625 to 3246 mm² (coarse) and from 39 262 to 2658 mm² (medium).

**Tests:** 3569 pass (kernel 931, reconstruction 687, pipeline 214, morph and edit 515, validation and geometry
526, adapters, benchmarks and release 342, all others 354). One of them compares two results of a morphed edge bit for
bit, and fails at random in about one of a hundred runs, by 1e-16 mm, with the released code too. Each rule of sections
2 to 4 has tests of its own on constructed geometry. Before the assembly rules were finished, the change was also
reviewed independently. Ten defects were found and corrected.

## 7. The blade

The parts of the run up to the assembly, on the same mesh and the same computer:

| | First run | Now |
|---|---|---|
| Area without a surface | 48 % | none |
| Triangles without a surface | 753 083 | none |
| Regions with a surface | 1326 | 1036 |
| Time to find the regions (`group_regions`) | 1120 s | 752 s |
| Time to join and to sort them | 1519 s | 290 s |

The assembly: of these faces 145 could not be built at first. With the rules of section 4 the third network is one
closed solid of 1032 faces, all of them on fitted surfaces, which the final check accepts. The film holes (91) and pins
(134) are all there. The blade is run again as a whole after this change; its result is added here.

## 8. Limits

- A mesh of more than 200 000 triangles whose assembly fails ends without a solid. Before, a solid of flat
  triangles was built from it, which no CAD system could use.
- The rules for a large network hold only for a mesh whose vertices are the part's own points. A scanned part of a
  million triangles is assembled as before.
- Two million triangles still take the greater part of an hour: about 18 minutes until the regions are found, and
  the assembly makes the whole network again for every change of a region.
- An edge along the mesh's own lines is a polyline. It is as close to the part as the mesh is, but not smooth.
- The kernel's own check does not see every border that crosses itself. In a constructed case it called a border
  with six small loops valid.
