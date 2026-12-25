# 40. Siemens NX: a part that is written, exact, and says what it is

This report covers the export to Siemens NX: why it failed, what NX 2506 does with ReShape's geometry, and
the design that follows from it. Everything stated about NX was measured in NX 2506 in batch, on 108 solids
of earlier runs and on parts made for the purpose. The order of work was the user's: a part that is
reliably written first, then exact geometry, native features, native features on a freeform body, a check
inside NX, and a front end that says what happened.

## 1. What failed, and why

The first step was to repeat the failing exports, not to change the exporter. There were four causes, three
of them outside the NX adapter.

| What was seen | Cause | Where it is mended |
|---|---|---|
| "A curve is larger than or extends outside the size of the part", an empty part | The mesh unit of the *previous* STL ("m", set for an Ansys file) was kept for the next file, which was in mm: a part of 2.2 km. The other way round, a ring in metres read as mm is 0.36 mm across, below what NX can sketch | `mesh.stl`, GUI: a unit belongs to its file (section 2) |
| A wing arrives with an area of 187 mm² instead of 1.65e8, up to 805 mm away, and NX calls it valid | The wall is one B-spline face closed in itself; NX loses it on import. Cut into two faces, it arrives exactly | hand-over (section 4) |
| A fillet arrives as the *rest* of its torus: 5838 mm² instead of 3666 | OpenCascade's STEP writer turns the boundary of a torus face whose surface has a left-handed frame. Its own reader repairs that silently, so ReShape's round trip did not see it; NX reads what the file says | `kernel.stepfile` (section 3) |
| The feature export of the wing ends in a Python error | The comparison of two solids went through a mesh of 535,000 triangles, which could fail | `kernel.facepoints`: points without a mesh |

Two properties of NX matter for everything below:

- **NX does not notice.** `ValidateBody` and `Examine Geometry` accept a body whose main face has no area.
  Volume, area and face count catch that, but not a face replaced by one of nearly the same size. Only a
  comparison with ReShape's own geometry decides, so points of ReShape's solid are measured inside NX.
- **NX's modelling tolerance is 0.01 mm, and its box is 1 km.** Both limits are checked before NX starts.

## 2. Units

An STL carries no unit, except where its writer puts one into the header (`<stl unit=MM>`: Ansys SpaceClaim and
Discovery). ReShape converts nothing on a guess. What changed: a newly opened STL starts from mm, or from the
unit its header states, instead of inheriting the previous file's; the GUI and the runs report a unit that
contradicts the header (`UNITS.DECLARED_MISMATCH`), a mesh under 1 mm (`UNITS.MESH_EXTENT_SMALL`) and one over
100 m (`UNITS.MESH_EXTENT_LARGE`). A part's name in the header (`Unit: In Line Pump`) is not taken for a unit.

## 3. A STEP file that says what the solid is

In a closed shell every edge is used exactly once in each direction (ISO 10303-42). That can be tested from
the text of the file alone, without the kernel that wrote it. Of 108 files of earlier runs, two failed the
test, both of one part, and they were exactly the two NX read wrongly.

The kernel's fillets make tori with a left-handed frame. A STEP placement is always right-handed, so the
writer mirrors the surface, and with it a face whose boundary runs against the face loses its sense: on a
surface closed in both directions the other side of the boundary is a face too, and that is what the file then
describes. `stepfile.writable` stores such a boundary forwards, with its edges reversed: the same points,
edges and tolerances, in a form the writer writes rightly. The round-trip check of every run now also reads
the text of the file. In NX both solids arrive with a deviation of 0.

A closed wall whose face crosses the end of its surface is written begun at the face, for NX's sake (section 6 tells
what such faces do to integrals). The round-trip check now knows that the surface in the file may begin elsewhere:
before, it called two right files wrong, one of them by 0.36 mm, and left three undecided.

## 4. What is handed over

`kernel.handover.hand_over(step, folder)` puts into one folder what another CAD system needs, and what its
body will be measured by. It knows no CAD system: NX's limits are arguments.

| Content | Why |
|---|---|
| Up to three forms of the solid, in the order to try them | `solid`: as it is, but circles above the system's limit (1e7 mm in NX) as spline curves. `turned`: tori as surfaces of revolution. `halved`: every closed face and closed edge in two halves. NX takes the first form rightly in nearly all cases. A bent shaft needed the second, a mirrored wing the third |
| Volume, area, edge length, box, numbers of faces and edges, largest tolerance | volume and area with what is uncertain about them (section 6) |
| About 2000 points on the faces, by area, at least one on every face and two on nearly all; about 200 along the edges, at least three on each | in random order: a system that has time for some of them only has still seen the whole body |
| `HandOver.off(points)` | the way back: points that the other system drew on *its* faces, measured against ReShape's solid |

## 5. One job in NX, measured twice

The export is one batch job in a folder of its own (`nx_batch`). The job imports or builds the body, measures
it, saves the part, closes it, opens the file again, compares the body with what it was, and draws about a thousand
points on NX's own faces. ReShape measures these. Only then does the finished part take its place at the target,
in one step. A failed or cancelled export therefore leaves an earlier part untouched.

Per point, up to 0.01 mm (NX's modelling tolerance) counts as the same, more than 0.10 mm as wrong. The
verdict on the part is one of three: **verified**; **not fully checked** (nothing speaks against it, but something could
not be decided; the message says what); or **no part**, with a reason, a hint and a log folder.

What had to be learned about NX's own functions, all measured:

- `Save` does not raise when the disk refuses the file. The journal asks how many parts are unsaved.
- The STEP importer writes its errors only into a log beside the STEP file.
- The distance from a point to a *body* can be a local minimum, up to 0.04 mm too large on parts that are right.
  Asked face by face it is right, so every point above 1e-4 mm is asked again that way.
- `AskPointContainment` says "on the boundary" for points that lie off the face by the edge's tolerance.
- `run_journal` ends with exit code 1 after a finished session now and then. Only the job's own record counts.

## 6. When two volumes disagree

A volume is a quick check, and five times it was the check that was wrong. All five were found because two
independent numbers were compared.

| Whose integral | When | Error | What is done |
|---|---|---|---|
| NX | a torus between edges on splines (bent shaft) | a groove of 246 mm² counts as 0.05 mm², the body 4 % too light, NX's own error estimate says 3e-6 | NX's triangles of the same body decide; the form `turned` avoids it |
| OpenCascade | a face that crosses the end of its closed spline surface | 0.2 to 5 % on 4 of 108 solids | the face is put on the same surface, begun at the face (`ownperiod`) |
| OpenCascade | a flat end whose closed spline edge starts late on its curve | 15 to 34 % on 15 of 24 such solids | the box of the edge is computed from the curve itself |
| OpenCascade | a wall swept from a spline | volume 15 to 32 %, area 2 to 10 % | the wall is put on the B-spline surface that is the same (`swept`) |
| OpenCascade | a wall offset from a spline surface | on 2 of 15 such ABC files the volume was 4 % too small or, asked for more coarsely, 10 % too large | the wall is put on a B-spline surface within 1e-4 mm of it |

In the last four cases ReShape's *geometry* was right; only the number was wrong. The corrected integrals are
used everywhere, in the run reports too. The hand-over also says what stays uncertain: each number carries the
difference between two accuracies and, where a closed triangulation contradicts it, that difference too. On one
ABC file two ordinary spline faces still leave 0.05 % of the volume open.

## 7. The feature history

`ir/history.py` (version 2) is the interface between the recognition and any CAD system: a JSON file, with STEP
files next to it for whatever is not a number. It contains no notion of NX.

| Kind | Meaning |
|---|---|
| `extrude`, `revolve` | a sketch of lines, arcs, circles and splines; new, added or cut |
| `imported_body` | what could not be made of features, as STEP |
| `pocket`, `hole`, `pattern_circular`, `fillet` | with their sizes, places and, for fillets, the sharp edges they replace |
| `replace_face` | a flat face takes the shape of a freeform surface (section 10) |

A history is `verified` only when OpenCascade has replayed it and the result is the exported solid: the distance
both ways at about 4000 points within the tolerance, and the volume within the tolerance times the area. The
history also holds the volume after every single feature. Whoever builds it elsewhere can compare step by step, and
does not find out at the end that the third feature cut nothing.

## 8. Recognising the features

`recon.parametric` makes the history from the solid alone. Where the solid came from (Mode 1, 2 or 3, or an
edit) does not matter.

**In rounds.** Fillets, holes and pockets are taken off the solid; after each round the solid is looked at
again. A hole below a rounded rim shows only when the rounding is gone. Every removal is proved: the feature is
built again on the solid without it, and the result compared.

**The base.** What is left is tried, in this order, as one extrusion, one revolution, several extrusions along one
direction that add and cut, and the same in several directions with turned pieces between them. For several
extrusions the solid is cut into slabs at its flat faces. One section is the base; what the others have more is
added and what they have less is cut, by as few prisms as fill it. Walls that follow a curve become splines,
fitted to a tenth of the tolerance from kink to kink, so a wing is one sketch and one Extrude. Where extrusions along
one direction fit, a turned blank with cuts is looked for too, and taken if it has fewer features: a clevis is a blank,
a slot and a hole. A part that a freeform face closes is cut flat first (section 10). If nothing fits, the solid
without its features stays as an imported body.

**Shafts, hubs and what stands on them.** Most machine parts are not made of prisms. What a keyway with round ends took
from a shaft has the shaft's round surface on top, and a rib ends at a round hub. A look at ordinary parts, late in
this work, showed that nearly all turned parts with such details stayed imported. Three rules changed that:

1. A piece that ends at a round wall is taken with the prism that holds it: its largest section along a direction, from
   end to end, if that takes nothing else away from the part, or adds nothing else to it. Of several directions the one
   counts whose prism the piece fills best: a flat across the chamfer of a shaft is cut along the shaft.
2. The blank of a turned part is a half section through its axis, turned once around. It is read at regular angles and
   where the largest turned faces are: between the four flats of a square end, the round shows for five degrees only. It
   is also tried without the hollow about the axis, because after a slot through the middle no section shows that the
   blank was solid there.
3. A piece of a piece is measured against the whole part. A pipe branch with a flange begins at the axis of the main
   pipe, which is no part of the branch.

The bases are tried in the order of what they leave, few pieces first, and a good one with its pieces split comes
before a bad one. Once there is a history, built and compared, only shorter ones are looked for. One that begins with
the turned blank and only cuts may have a feature more than another: a shaft with two flats is easier to change than a
round bar with a flat one joined to it. Of two histories with as many features the one counts whose blank is nearer to
the part, or whose profiles have fewer sides: thin ribs stay ribs, and their thickness a number. This search ends
after 40 s.

**Solids from a mesh.** What Mode 1 makes of an STL is within the tolerance of the part, but it is not what a designer
drew. A circle comes in several arcs. Two faces of one plane are 1e-7 to 1e-4 mm apart. The strip that two flats leave
of a chamfer has become a plane, and a strip of a shaft between two facets looked like a fillet. The 32 ordinary parts
of the table below and 24 random ones were meshed to an STL and taken through Mode 1: 44 of the 56 got a native base
at first, 55 do now. The main cause was OpenCascade. Its subtraction and intersection fail without an error where
faces are nearly the same: they gave back the whole of a solid that lies inside the other one, or found that two
solids share nothing. So no solid is subtracted from another here any more (`kernel.leftover`). The two are cut up by
each other's faces, and at several points inside each piece it is asked on which side it lies. The pieces must have
the volume of the solid, and what the two have in common must be as large seen from one as from the other. If that is
not so, faces up to 0.001 mm apart are taken for one; if that does not help either, the step has failed, and says so.
The replay has the same guard: a cut that changes nothing is made again with what nearly touches as touching. And
OpenCascade's joining of faces that lie on one surface changes the solid it is *given*: a shaft lost 0.8 % of its
volume that way, and every later comparison was made with the damaged one. It gets a copy now, and the final
comparison uses a copy that no other step has seen.

**Room for changes.** A history that is read from the walls of a solid is exact and brittle, because every cut ends
where the material ends. When one step of a random shaft was made 5 % thicker, 16 of 27 parts kept a skin over a
flat, or a keyway became a closed cavity, and nothing said so. Now each profile is led on where that changes
nothing: the open sides of a cut into the open, a rib into its hub, a branch to the axis of its pipe
(`recon.parametric_room`). It goes half as far as it could, so that what lies beyond may be changed as well. The price:
the place of a side that lies in the open is a number without effect, and the export names such numbers. Two equal holes
in line are one feature only if it is empty between them, as in the arms of a fork.

Two tests, both by replaying changed histories in OpenCascade. Every step of 24 random shafts was made 5 and 20 %
thinner and 2, 5 and 20 % thicker, and compared with the part that a person would then have modelled: 4 of 251 results
differ, all of one part and by 10 mm³ at most, and none has a cavity. And every number of 159 histories was changed by
5 % both ways, one at a time, and the result judged without knowing the part: is it one valid solid, without a new
cavity, a new thin wall, or a face more or less?

| 159 histories, one number changed by 5 % | before | now |
|---|---|---|
| changes tried | 3080 | 3392 |
| something is suspicious | 33.5 % | 11.4 % |
| of these, a closed cavity | 44 | 5 |

Much of what is left is right, like a step that gets as thick as its neighbour and loses its shoulder, or due to the
test: in 54 cases the replay did not find the edge of a fillet at its old place, where NX follows the edge.

**Nothing is believed.** Each candidate is built and compared, as in section 7. A candidate that fails costs only
itself. One in several directions may use only half of the tolerance, because NX adds a deviation of its own. After 90 s
nothing new is looked for, and the best history so far is the result. On parts with more than a hundred faces, what is
found therefore depends on the speed of the machine.

**Sizes that are one.** The equal radii of a noisy part differ by up to 0.02 mm, and one number should drive them. In an
exact part, fillets of 1.98 and 2 mm are two sizes, and the check cannot tell them from their mean: a radius that is
0.05 mm off moves the surface by only 0.02 mm. So the part itself decides which it is. In an exact part most radii that
have a near one also have an equal one; then sizes are one within 0.005 mm, else within 0.03 mm. A group
gets a number that one of its members has, never a mean.

**Straight lines.** The walls of a part from a noisy scan are off by a few thousandths of a degree, and NX takes a
line for horizontal only when it is. Lines that are off by noise only are put on the axes, lines on one line
get one position, and nearly equal radii one value. Where most lines follow the axes exactly, one
that does not was meant to lean, and stays. No vertex moves by more than 0.03 mm, and the straight history
counts only when it passes the same check as any other.

**Through all.** A hole through a plate of 10 mm, written as a cut 10.2 mm deep, silently becomes a blind hole when
the plate is made 12 mm thick. Whether a cut may go through everything is measured on the bodies of the replay:
nothing else of the part, now or after a later feature, may lie in its way. Where nothing lies there a cut begins well
outside of the part, else half the way to what does: a hole in one half of a clamp must not mark the other half.

**In a process of its own.** OpenCascade can fail without a word. On one of 36 unseen parts its fillet builder ended
the process; on another one the removal of a few faces was not done after seven minutes. No error handling reaches
either. Such calls are therefore announced before they are made (`kernel.guard.announced`), and the recognition runs
in a spawned process (`pipeline.history`). If that process ends on a call, or stays on one for 30 s, another one
begins anew without it. After six such calls, or when two of the five minutes are left, the last attempt makes only
the calls that have come back before, so that what was found is not lost. A process that ends anywhere else is started
once more. The second part now has its holes as features; the first, with 393 faces, gets none in the time there is.
The export of the solid never depended on this. A run of Mode 1 writes its report before the features are looked for,
gives them the time its caller leaves, and stands without them.

| 108 solids of the last Mode 1 benchmark (49 parts) | before | now |
|---|---|---|
| history verified by replay | 107 | 108 |
| base made of native features | 60 | 79 |
| imported body with native features on it | 13 | 3 |
| nothing recognised | 34 | 26 |

| 32 ordinary machine parts, modelled for this check: native base | without the rules for round walls | now |
|---|---|---|
| 18 turned ones: shafts with keyways of all kinds, flats, splines, a square end, a cross hole; a fork, a ribbed hub, a valve body, a pipe with a boss | 4 | 18 |
| 14 others: flange, brackets, plates with countersunk and counterbored holes, housing, pulleys, bearing block, pipe tee, lever, a plate with chamfered edges, hexagon bolt and nut | 9 | 14 |

64 more parts were put together at random by a program: stepped shafts with keyways, flats, cross holes and slots,
hubs with ribs, keyways and holes, pipes with flanged branches, and blocks with bosses, walls, slots, chamfers and
holes. All 64 get a native base.

What stays without features: turbine vanes with twisted walls, castings whose faces are blends throughout, bent pipes,
and parts with walls that are neither along nor across any direction.

## 9. Native features in NX

`nx_features.plan` turns the history into steps, and the journal builds them one by one:

| In the history | In NX | If that fails |
|---|---|---|
| `extrude`, `revolve`, `pocket` | sketch and Extrude or Revolve, on the face it stands on | the same on a fixed plane |
| `hole` | Hole (simple, one feature for equal holes on one plane) | circles, extruded |
| `fillet` | Edge Blend on the edges found by their points | the same with the tolerance of the recognition |
| `pattern_circular` | Pattern Feature | none |
| `replace_face` | Replace Face with the imported surface | the same from its other side |
| `imported_body` | the solid from STEP, in the forms of section 4 | the next form |

**NX reports success for wrong features.** A cut that misses, a hole beside the body and a blend on the wrong
edge raise nothing. So after every step the number of bodies and the volume are compared with the history (with
section 6 in mind: NX's triangles are asked before a feature is refused). A way that fails is undone
completely, and the next one starts from the same state.

**A sketch that NX calls fully defined can still be wrong.** NX accepts a relation that the curves do not have, and
leaves them where they are. The first edit then tears the profile apart, or does nothing: this happened in 2 of
33 histories with the earlier exporter. Now:

1. A relation (horizontal, tangent, equal radius, ...) is made only where the curves have it to 1e-6.
2. Relations and dimensions are equations between the coordinates of the curves. ReShape's code computes which
   are independent and makes only those. NX knows this too, but takes 0.2 s per question; for a sketch
   with 117 dimensions that was the difference between 45 s with 43 dimensions lost, and 9 s with none lost.
3. All dimensions are changed at once, up and down, and read back from the curves. If one does not follow, the group is
   split, between loops first and then in halves, until the dimension at fault is found, and left out.
4. Radii and centres are what people expect to edit. But arcs that almost touch where they meet lose their corner when
   one radius changes by 1 %. A loop where that happens is given by its corners instead.

**The finished part is tried out.** Every named number is changed by 1 % both ways, the part is updated, and the
change is undone. What the part cannot take is reported by name with NX's reason, for example a pocket that
would break through a thin wall. After the test the body must be the one from before.

**If a feature cannot be built, the part is still right.** The same job then imports the verified solid instead,
and the message says which feature failed and why. If NX itself crashes or hangs on the features, a second job makes
that part. The part is never a mixture of features and a wrong body.

## 10. Native features on a freeform body

Two cases, both decided by the recognition and not by NX:

- **The base is freeform.** The body without its recognised features is imported; the holes, fillets, pockets
  and patterns on it are native.
- **Only the end is freeform.** Where all faces around one freeform face run along one direction, the body is a
  prism up to there. It is cut flat below the lowest point of the face, at a round height, and gets a native base with
  everything that stands on it. The last feature gives the flat face the shape of the freeform surface. Two such
  faces, above and below, work as well.

For the second case three NX commands were compared on real parts. *Replace Face* won: the walls follow when the sketch
is changed, and NX refuses a surface it cannot use. *Trim Body* silently keeps the wrong side now and then, and fails
when the part outgrows the surface. Sewing sheets into a solid gives no features at all. The surface is
handed over whole and 10 % wider than the face, so that the walls can move outwards and still meet it. It stays in
the part as a hidden open body.

One consequence is visible to the user: the height of the prism no longer changes the part, since the
surface decides where it ends. The export reports such numbers ("no effect") instead of leaving the user to find out.

## 11. Command line and GUI

- `reshape-adapters nx --step result.step --out part.prt [--features]`. Exit code 0 only if the part is verified, is
  where it was asked for and, with `--features`, has them; 3 if there is a part but not all of that; 1 if there is none.
- The GUI shows the step it is at, and the time. Cancel ends NX and removes the temporary files, and so does
  the end of the program that waits for it. The message log lists every feature with its numbers.
- Every failure has a code, a sentence and, where there is one, something to do: licence, read-only target, a
  name or path that NX or Windows does not accept, a part that is too large or too small (with the hint at the unit),
  a full drive at the target or for the temporary files, a crash, a timeout.
- If another program locks the earlier part, the new one is saved beside it as `<name>_new1.prt`, and the
  result says so.
- Beside a part with features stands the folder `<name>_nx` with the history, its STEP files and NX's account. An
  export without features removes the history of the part it replaces.

## 12. Results in NX 2506

Every part below was built in NX 2506 in batch, measured there against ReShape's solid, saved, opened again, and tried
out. 205 of the 296 were built by the final code. The other 91 were built by the two versions before it, and what NX is
told to do for them has not changed since. The four slowest parts were built again with little else running.

| Solids | Verified in NX | Native base | Imported body with native features | Solid only | Largest deviation in mm |
|---|---|---|---|---|---|
| 108 solids of the last Mode 1 benchmark | 108 | 79 | 3 | 26 | 0.037 |
| 36 unseen CAD models | 36 | 25 | 6 | 5 | 0.061 |
| 32 ordinary machine parts | 32 | 32 | 0 | 0 | 0.00006 |
| 64 random parts | 64 | 64 | 0 | 0 | 0.0000005 |
| 56 of these ordinary and random parts, made from an STL by Mode 1 | 56 | 55 | 0 | 1 | 0.008 |

- **From an STL to native features.** The last row is the whole way: mesh, Mode 1, recognition, NX. The one part without
  features is a shaft that Mode 1 made with 107 small facets.
- **Unseen parts.** 36 CAD models were drawn at random (fixed seed) from the ABC, Fusion 360 and SimJEB sets,
  leaving out every part used before. Their first run found three faults that no earlier part had shown: the two of
  the kernel (section 8), and one of the exporter. On a face too small for a point inside it, the journal called an NX
  function that is not in the class it was asked of, and there was no part. The table shows the run after the
  repairs, so for these three faults it is no independent test.
- **The user's parts**, exported by the released program: the ring is one sketch and one Extrude with six numbers,
  1e-7 mm off; the wing is one Extrude of a spline profile with its span as a number, 0.011 mm off.
- **Dimensions.** The parts have 4614 named numbers. 4129 of them were changed by 1 % both ways within the time that
  this test gets, and every part came back to what it was. NX refused 14 changes, in six parts: in three cases a cut
  or a boss would no longer meet the body properly, in the others NX could not build the feature, or one after it. The
  message names the number and the feature. 206 numbers have no effect on the part (sections 8 and 10).
- **Time.** With seven NX sessions at once, half of the parts were finished within 67 s, nine of ten within 109 s, and
  the slowest in 333 s. An NX session takes 8 to 90 s to start; the recognition takes 5 to 30 s on most parts, and up
  to 265 s on a few large ones. The released program made native parts of two STL files in 76 and 131 s, Mode 1
  included.

## 13. What is not proven, and what is missing

- NX was driven in batch only. That a part looks right and edits well in the interactive NX is for a person to
  see. Nothing was changed in the NX installation, its licences or its settings.
- Whoever ends the adapter itself by force (Task Manager) leaves NX to finish its job alone, without a time limit.
- NX does not lock a part it has open. Between two batch sessions the file was replaced without a word, and the other
  session heard of it when it saved. The interactive NX was not tried.
- A locked part and a full drive are only simulated in the tests. Tried in NX: a path on the network, a STEP file in
  inches, and one with two bodies. These arrive in one part, but features are recognised on a single body only.
- The numbers are changed one at a time, by 1 %, for at most half a minute. Larger changes, and several at once, are
  not tested.
- A boss that does not stand on a flat face of the body, and every turned one, lies in a fixed plane: it does not
  follow when the base gets higher.
- Coaxial bores whose diameters differ by less than 0.2 mm are taken for one hole.
- What is recognised depends on time: nothing new is looked for after 90 s, and in several directions after 40 s. One
  unseen part with 204 faces gets four blends and eight Hole features on a quiet machine, in 229 s with NX. With a dozen
  jobs beside it, the recognition was not finished after 300 s, and the part got none. A part gets fewer features that
  way, but never wrong ones.
- Without features in the trials: castings and turbine vanes (section 8), pipe elbows and other bent pipes, an eyebolt,
  whose ring meets its shank in curves that no prism has, and a shaft that Mode 1 made with 107 small facets. A slot
  between two flats that both lie aslant to it gets a history that is right, but not the one a designer would draw.
- The command line, the GUI and the runs recognise features in a process of its own. Whoever calls
  `parametric_history` in a Python program has to ask for that (`isolated=True`), or a crash of the kernel ends the
  program.
- Features that repeat are single ones: the six slots of a splined shaft are six cuts and not a pattern.
- Holes are plain cylinders without thread or drill point; a countersink is a turned cut of its own. Patterns are
  circular; equal holes in a row are one Hole feature with a sketch point each. Blends have a constant radius. Drafts
  and chamfers are lines of a sketch.
- The curves of a spline profile are fixed in their sketch and have no dimensions.
- Lofted and twisted bodies stay imported bodies.
- Numbers are those of the reconstruction. On a noisy scan the diameter is 7.98, not 8: ReShape does not guess
  the intended value.

## 14. What this leaves open for others

**CATIA.** The hand-over (section 4), the history (section 7) and the recognition (section 8) know nothing of NX. A
CATIA adapter needs a journal that builds the features of the history and measures its body, which is what
`nx_journal` does for NX in about 2000 lines. The existing CATIA import is unchanged and still untested.

**Surface Consolidation** is not part of this, and nothing here waits for it. It will help where one design surface was
reconstructed as several faces: fewer faces give the recognition more to find. The exporter needs no change for that.
