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
  surface with another start: the face has 827.22 mm². One of the two ends of the wall may have corners.
- **Vertices were merged** (for every mesh). `BRepBuilderAPI_MakeWire` joins edges at their common vertex, but
  also at any vertex closer than its tolerance, and it moves that vertex. Beside a surface 0.05 mm off a vertex
  has a tolerance of 0.06 mm, and the edges here are 0.005 mm long: borders were folded together, and the
  facets beside them had no edges. The edges share their vertices already, so `wires` puts them together as
  they are.
- **A plane with holes was wrongly oriented** (for every mesh) when a hole came first among its borders:
  OpenCascade turns the first border of a face round if it encloses nothing. The repair of the finished solid
  used to put that right. Until then the face counted as faulty, and it was blamed, and changed, for whatever
  else was wrong. It is now made from the border that goes round the others.

In a large mesh two rules remove what is no border of a face, before and while the borders are made:

- **A strip without width** (`narrow`). A step in a wall that is lower than the tolerance stands between two
  borders that are one and the same line for the surfaces: a plane across a wall cuts the wall's surface once.
  Its triangles stand across the wall's surface, lie within the tolerance of it, and are slim or reach from
  border to border. They go to the wall when this makes its border shorter by more than twice the sewing
  tolerance. On the blade: 198 strips, 0.6 mm² in all, 10 s.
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

The repair loop also treats a wall differently: it is not dissolved into its neighbours (that took minutes and
never helped), and it is given up last, when nothing beside it can be changed any more. An attempt does not count
as one of the five when a surface could not even be made, or when it fails for less than a thousandth of the
triangles: in a large network an attempt makes only what has changed. There are 14 attempts at most in any case.

No tolerance was enlarged and no check was relaxed: a face is accepted under the same conditions as before
(its area, its edges, the kernel's check, its distance from the mesh).

## 5. Time

Many steps went over the whole mesh once per region, which is quadratic for a part of a thousand regions.
They now look at the region's own triangles. The results are the same by construction and were compared where
that was possible: the borders of 26 regions of the blade are identical, 1.5 s instead of 32 s.

## 6. Checks

**Released against new code, on what the released code can do:**

| What | Cases | Result |
|---|---|---|
| Search for exact faces | all 114 meshes of the benchmark | the same faces on all 113 that can be built; 1074 s before, 834 s now |
| Segmentation | the same 114 | 109 the same; 4 better (below); 1 cannot be built, before and now |
| Whole Mode 1 | 15, among them the known failures and passing controls | all 15 the same: status, surfaces, distances, the checks S1 to S6; most in two thirds of the time |

The four better ones have less area without a surface: SimJEB 148 from 5989 to 2552 mm², SimJEB 166 from 1968 to
1899 mm², the combustor from 23 625 to 3246 mm² (coarse) and from 39 262 to 2658 mm² (medium).

**Tests:** 3490 pass (kernel 890, reconstruction 654, pipeline 214, morph and edit 515, validation and geometry
521, adapters, benchmarks and release 342, all others 354). Each rule of sections 2 to 4 has tests of its own on
constructed geometry. Before the assembly rules were finished, the change was also reviewed independently. Ten
defects were found and corrected.

## 7. The blade

The parts of the run up to the assembly, on the same mesh and the same computer:

| | First run | Now |
|---|---|---|
| Area without a surface | 48 % | 0.02 % (3.5 of 16 340 mm²) |
| Triangles without a surface | 753 083 | 93 |
| Regions with a surface | 1326 | 1066 |
| Time to find the regions (`group_regions`) | 1120 s | 752 s |
| Time to join and to sort them | 1519 s | 308 s |

The assembly: of these 1066 faces 145 could not be built at first. With the rules of section 4 all are built and
sewn into one shell of about 10 600 faces, 1050 of them on fitted surfaces and 9500 flat triangles where two
pieces of film-hole walls were given up. The state of this report is that the shell still has gaps at one to three
film holes, where the kernel's repair of a face has cut an edge. The blade is run again as a whole after this change;
its result is added here.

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
