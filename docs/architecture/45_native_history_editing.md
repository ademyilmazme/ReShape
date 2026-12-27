# 45. Editing the feature history of the original NX part

[Report 43](43_feature_history_morphing.md) proposed how the feature history of an original CAD part could be kept while the
part takes the cold shape of Mode 3. This report says what was built from it, and what was measured in NX 2506.

In short: **the original part can be edited instead of replaced.** Of 16 test cases, 15 end with a verified NX part within 0.10 mm
of the cold shape. All 98 features are the same objects as before, and all 730 dependencies, 69 formulas and 312 sketch constraints and
dimensions are still there. Of the 139 numbers that moved a face in the originals, 134 still do what they did; the other five
belong to faces that had to be replaced, and the report names them. The sixteenth case, a bent shaft, is refused. The parts are small
and were made for this test. How it does on production parts is not known.

The Mode 3 solver, its checks and its results are unchanged (section 10). The new step comes after Mode 3, is optional, and reads the
original part without ever writing to it. If it cannot do the job, it says why, and the Mode 3 result stays as it is.

## 1. What it does

Given are the hot NX part, the hot STEP and the displacements that Mode 3 was given, and the finished Mode 3 result. The
target is the solid of that result; it is read, checked by its checksums, and never changed. NX opens a copy of the part.

1. **Read.** Features, dependencies, expressions with their formulas, sketches with curves, constraints and dimensions, selections of edges.
   The part has to update without an edit and without a change, and has to be the hot reference.
2. **Ask.** Every number that is not a formula is changed up and down once, to know what it does in the original.
3. **Search.** The lowest level that is enough:
   - *Numbers*: values of free expressions. Formulas stay formulas.
   - *Definitions*: curves of sketches as far as their constraints leave them free, splines, sketch planes, directions, axes, tapers,
     all in place. No feature is made anew.
   - *Single faces*: a face that nothing else brings near enough takes its cold surface (Replace Face), next to its feature if the features
     behind it can still be built, otherwise at the end of the tree. At most half of the surface.
4. **Make it once more.** The edits that were kept are made again on an untouched copy, which is saved under a new name.
5. **Verify.** A second NX session opens the saved part and judges it from the start (section 3).

A trial in NX is an undo mark, the edit, an update, a measurement, and the way back. The update takes 0.05 to 0.25 s, so the search measures
the real part and needs no model of its features. If NX ends, or does not come back to where it was, the session is started
again and the kept edits are made again.

**How the search finds its edits.** Some 1500 points on the cold faces and nodes are held against the face of the part that has their
place. Which face that is was settled on the hot part, not by the nearest wall. The slopes come from real trials. A step minimises the
largest miss, not the mean, and goes only as far as the slopes were seen to hold. What improves nothing is left out in the end,
and values are written with as few digits as the shape can tell apart. A sketch has a motion of its own for everything that its curves
show but no constraint says, such as an upright line or a smooth joint. It is given up only if the cold shape needs that.

**When a level is not enough**, the report says how much is known:

| Label | What is known |
|---|---|
| excluded in domain | No plane, or no cylinder, within a declared range of tilts comes near enough to the cold face. This bound comes from the points alone, so it holds for every number and every definition that leaves the face a plane or a cylinder |
| locally inadequate | The best that the slopes allow here is still too far off, by a dual bound of the linear model |
| unresolved | The search found nothing better. That proves nothing |

## 2. How to use it

- **GUI:** *Export > Edit the original NX part's feature history*, or *NX history...* at a Mode 3 result. It asks for the part, a name for the
  new one, the levels allowed, and the numbers and features that must stay.
- **Command line:** `reshape-adapters nx-history --part hot.prt --result job3 --reference hot.step --nodes field.csv --out cold.prt`, with
  `--protect NAME`, `--range NAME=LOW:HIGH`, `--levels 1|12|123` and `--edits fewest`.
- **Python:** `reshape_adapters.nx_history.edit_nx_history`, or `reshape.api.edit_native_history` with a session of another CAD system.

The new part comes with `report.md`, `report.json` and the feature histories before and after. Details are in the
[user guide](../user_guide.md#edit-the-feature-history-of-the-original-part).

## 3. What is checked before a part is handed out

In a second NX session, on the saved file, nothing the search found is believed:

- It updates without an edit, without a fault and without a change, and NX's own checks of the solid find nothing.
- Every feature is the same object as before, by NX's lasting handle, with the same kind and name. Every dependency, formula, selection
  rule, sketch constraint and dimension of the original is still there. A deleted constraint fails even if the shape agrees.
- No number, curve or feature differs that no edit changed.
- Both ways, the largest distance to the cold shape is at most 0.10 mm, at fresh points (at least 40 on every face), at the edges and
  at the nodes: some 13 000 points in all. Nothing is moved to fit.
- A STEP export is read back and has to pass S1 to S5; where S4 cannot decide, the report says so. OpenCascade then measures the
  distances once more on its own.
- Every number that is not a formula is changed up and down again. The faces have to move as they did in the original. A protected number that does not do what
  it did ends it; for the others the report says what became of them.

A failure means no part. The original file is compared by its checksum at the end.

## 4. Measured in NX 2506

Twelve parts were built in NX with sketches, expressions and formulas between them; the freeform ones have splines and lofts. Each was
exported, given a displacement field, and brought to its cold shape by an ordinary Mode 3 run at 0.10 mm. All 16 cases were then run once
with the final code. (One correction came after that. It concerns only which faces are replaced when several stand against each other;
the two runs that need it were repeated.)

| Part and cold shape | Off before (mm) | Highest level used | Off after (mm), in NX | in OpenCascade | Features | Dependencies | Numbers that do what they did |
|---|---|---|---|---|---|---|---|
| Flange: rim grown, holes larger | 0.215 | 1 numbers | 0.0627 | 0.0627 | 7 of 7 | 95 of 95 | 9 of 9, 7 dormant |
| Shaft with keyway, swollen | 0.170 | 1 numbers | 0.0200 | 0.0200 | 7 of 7 | 50 of 50 | 17 of 17, 3 dormant |
| Bracket, swollen | 0.135 | 1 numbers | 0.0008 | 0.0008 | 6 of 6 | 40 of 40 | 13 of 13 |
| Housing, swollen | 0.079 | 1 numbers | 0.0375 | 0.0375 | 10 of 10 | 61 of 61 | 18 of 18, 4 dormant |
| Split ring, gap opened | 0.305 | 1 numbers | 0.0001 | 0.0001 | 2 of 2 | 12 of 12 | 5 of 5 |
| Plate and post, two solids, swollen | 0.148 | 1 numbers | 0.0065 | 0.0065 | 7 of 7 | 40 of 40 | 12 of 12 |
| Cover with a spline profile, swollen | 0.120 | 2 definitions | 0.0007 | 0.0007 | 5 of 5 | 72 of 72 | 3 of 3, 7 dormant |
| Bracket, arm opened | 0.160 | 2 definitions | 0.0697 | 0.0695 | 6 of 6 | 40 of 40 | 13 of 13 |
| Airfoil, twisted | 0.326 | 2 definitions | 0.0756 | 0.0733 | 5 of 5 | 8 of 8 | it has none |
| Vane, twisted | 0.318 | 2 definitions | 0.0667 | 0.0667 | 5 of 5 | 8 of 8 | it has none |
| Blade with platform, twisted | 0.313 | 2 definitions | 0.0668 | 0.0668 | 9 of 9 | 41 of 41 | 11 of 11 |
| Blade with root and rounding, twisted | 0.308 | 2 definitions | 0.0702 | 0.0743 | 10 of 10 | 46 of 46 | 12 of 12 |
| Plate whose top became wavy | 0.300 | 3 single faces | 0.0128 | 0.0128 | 5 of 5 | 27 of 27 | 7 of 8 |
| Flange: three holes out, three in | 0.331 | 3 single faces | 0.0058 | 0.0058 | 7 of 7 | 95 of 95 | 6 of 9, 7 dormant |
| Flange: rim with three lobes | 0.349 | 3 single faces | 0.0615 | 0.0615 | 7 of 7 | 95 of 95 | 8 of 9, 7 dormant |
| Shaft, bent | 0.211 | refused | 0.211 | | | | |

*Dormant* numbers moved no face in the original either. The housing was within 0.10 mm before; by default the numbers are still brought to
their best values.

**The bent shaft is the refusal that was expected.** A turned feature cannot have a bent axis. Its walls stay 0.21 mm off, and replacing them
would mean 75 % of the surface. More than half is not an edit of the part any more.

**What was preserved**, over the 15 verified parts:

| Of the original | Still there | Share |
|---|---|---|
| Features, same object, kind and name | 98 of 98 | 100 % |
| Features inside of others (sketches of an extrusion, for example) | 153 of 153 | 100 % |
| Dependencies between features | 730 of 730 | 100 % |
| Selection rules of edges and curves | 48 of 48 | 100 % |
| Numbers, same name and unit | 259 of 259 | 100 % |
| Numbers of pattern instances, invisible to users | 59 of 191, 132 not known | 31 % to 100 % |
| Formulas | 69 of 69 | 100 % |
| Sketch constraints | 222 of 222 | 100 % |
| Sketch dimensions | 90 of 90 | 100 % |
| Sketches or parts of them left free | 45 of 45 | 100 % |

NX makes numbers of its own for the instances of a pattern, anew at every update and under other names. No user sees them. Those that
could not be found again are counted as "not known", not as kept. The other counts are complete because anything less is a failure: a part that lost a
constraint is not handed out.

**Numbers.** 134 of 139 still do what they did, when each is changed by itself (96 %); in the 12 cases without a replaced face it is 113 of
113. The five exceptions all belong to replaced faces: a surface from outside does not follow the number that drove the face before. That is
the price of level 3. In the wavy plate, `Height` moves nothing any more; the other four still move the rest of their faces.

## 5. What each level can do on the same target

Largest distance from the cold shape (mm) after the best that each level found:

| Part and cold shape | Before | Numbers | Numbers and definitions | With single faces | Replaced |
|---|---|---|---|---|---|
| Flange: rim grown, holes larger | 0.215 | 0.0627 |  |  |  |
| Shaft with keyway, swollen | 0.170 | 0.0200 |  |  |  |
| Bracket, swollen | 0.135 | 0.0008 |  |  |  |
| Housing, swollen | 0.079 | 0.0375 |  |  |  |
| Split ring, gap opened | 0.305 | 0.0001 |  |  |  |
| Plate and post, two solids, swollen | 0.148 | 0.0065 |  |  |  |
| Cover with a spline profile, swollen | 0.120 | 0.1203 | 0.0007 |  |  |
| Bracket, arm opened | 0.160 | 0.1598 | 0.0697 |  |  |
| Airfoil, twisted | 0.326 | 0.3264 | 0.0756 |  |  |
| Vane, twisted | 0.318 | 0.3201 | 0.0667 |  |  |
| Blade with platform, twisted | 0.313 | 0.3264 | 0.0668 |  |  |
| Blade with root and rounding, twisted | 0.308 | 0.3088 | 0.0700 |  |  |
| Plate whose top became wavy | 0.300 |  |  | 0.0128 | 1 face, 23.8 % of the surface |
| Flange: three holes out, three in | 0.331 | 0.1212 | no gain | 0.0058 | 3 faces, 3.3 % of the surface |
| Flange: rim with three lobes | 0.349 |  |  | 0.0615 | 1 face, 14.5 % of the surface |
| Shaft, bent | 0.211 | 0.2106 | no gain |  |  |

An empty cell means that the level was not needed, or known beforehand to be useless: where no plane or cylinder can follow a cold face, that face
is replaced first and the numbers are fitted to the rest. The twisted parts have no number that turns a section, so numbers alone leave them where they
were. In the flange with holes in and out, 0.12 mm are left whatever the size of the common pitch circle. The search found the three holes that
stand against the others and replaced them; the pitch circle serves the other three.

## 6. Refusals

| Given | Answer |
|---|---|
| A part without a history (an imported solid) | refused: no number and no sketch that could be edited |
| A part in inch | refused: nothing is converted without being told |
| An assembly | refused: the part refers to other part files |
| Another part than the one that Mode 3 was given | refused: up to 60 mm apart |
| A cold shape computed in a frame that is 5 mm off | refused: up to 5 mm apart |
| Files that the Mode 3 result was not made from | refused by their checksums |
| A name to protect that does not exist | refused, with the name |
| Wavy plate, no faces may be replaced | refused: no plane comes nearer than 0.143 mm |
| Wavy plate, `Height` protected | refused: replacing the face would take the effect from `Height` |
| Flange, `Ro` protected | refused for the same reason |
| Every number of the flange locked in NX | none was touched. Verified with 7 replaced faces (21 % of the surface), 0.036 mm off. The report says that they no longer follow the locked numbers |

The program's window was driven through one edit, one refusal and one cancellation with NX as well. A cancelled edit leaves no file and no
NX session behind.

Faults that NX does not produce on demand were tried with a second CAD system, a small parametric plate on OpenCascade that answers the same
questions: an undo that does not undo, a session that dies during a trial, a saved copy that differs, a formula that became a number, a feature made again under
the same name, a hole pattern whose seed moved by one pitch with the same shape. Each was found, and no part was handed out.

## 7. What it costs

Seconds per run, up to five runs at the same time on a computer with six cores. A start of NX is 17 to 25 s and is needed twice.

| Part and cold shape | Opening and reading | Trying the original's numbers | Search | Trials in it | Making it once more | Verifying | All |
|---|---|---|---|---|---|---|---|
| Flange: rim grown, holes larger | 26 | 10 | 12 | 32 | 3 | 41 | 94 |
| Shaft with keyway, swollen | 26 | 11 | 14 | 37 | 3 | 43 | 97 |
| Bracket, swollen | 23 | 5 | 7 | 20 | 2 | 36 | 75 |
| Housing, swollen | 26 | 11 | 24 | 68 | 2 | 41 | 106 |
| Split ring, gap opened | 29 | 2 | 7 | 11 | 3 | 27 | 70 |
| Plate and post, two solids, swollen | 20 | 3 | 5 | 15 | 1 | 24 | 54 |
| Cover with a spline profile, swollen | 32 | 7 | 51 | 87 | 10 | 51 | 153 |
| Bracket, arm opened | 27 | 5 | 20 | 56 | 3 | 28 | 85 |
| Airfoil, twisted | 32 | 0 | 87 | 177 | 13 | 40 | 172 |
| Vane, twisted | 33 | 0 | 107 | 208 | 13 | 42 | 195 |
| Blade with platform, twisted | 31 | 5 | 85 | 205 | 9 | 41 | 173 |
| Blade with root and rounding, twisted | 33 | 6 | 123 | 213 | 16 | 56 | 235 |
| Plate whose top became wavy | 25 | 3 | 24 | 57 | 5 | 41 | 98 |
| Flange: three holes out, three in | 22 | 8 | 46 | 168 | 2 | 33 | 112 |
| Flange: rim with three lobes | 25 | 10 | 54 | 105 | 8 | 52 | 151 |
| Shaft, bent | 23 | 11 | 37 | 106 | 0 | 0 | 72 |

**Trying numbers together.** The slopes are the costly part of a search. Report 43 proposed to try controls that share no face in one trial.
Measured in NX, with each control tried by itself as the reference (one that the part refuses is tried the other way and with a smaller step, so
there are more trials than controls):

| Part | Controls | Trials, one by one | First pass | Later passes | Seconds, one by one | Later passes | Largest difference of an answer (mm) |
|---|---|---|---|---|---|---|---|
| Flange, numbers | 16 | 22 | 22 | 4 | 3.9 | 1.0 | < 0.0001 |
| Flange, numbers and definitions | 26 | 32 | 32 | 14 | 7.2 | 4.5 | < 0.0001 |
| Housing, numbers | 22 | 29 | 26 | 6 | 5.3 | 1.5 | 0.0041 |
| Housing, numbers and definitions | 49 | 70 | 70 | 14 | 13.2 | 4.0 | 0.0041 |
| Blade with root, numbers | 12 | 12 | 12 | 3 | 2.9 | 0.9 | < 0.0001 |
| Blade with root, numbers and definitions | 153 | 155 | 155 | 53 | 37.3 | 17.0 | < 0.0001 |
| Shaft, numbers | 20 | 28 | 27 | 4 | 4.3 | 0.9 | < 0.0001 |
| Shaft, numbers and definitions | 45 | 75 | 72 | 9 | 15.2 | 3.2 | < 0.0001 |

The structure of a part says little about which numbers share a face, so the first pass costs as much as trying them one by one. It learns
what each of them moves, and which way and how far the part accepts it. Later passes use that. They need 2 to 8 times fewer trials and give the same
slopes. The next level also asks nothing again that the same part has answered before. Together this took the trials of all 16 cases
from 2530 to 1565, with results as good or better.

## 8. What had to be learned about NX

- **NX does not solve a sketch again** when its curves are moved directly. The new places have to fulfil every constraint beforehand, so ReShape has the constraints as equations.
- **A spline through points** needs both its points and its poles set, or it comes back different.
- **Opening a feature's builder creates numbers** that nobody asked for. The history is read first, and that look is rolled back.
- **Tags of faces are not safe** across versions of the part, nor after a part was closed: asking about one can damage the part that is open. Lasting handles are.
- **Large flat walls hide small ones.** Eight points on a trailing edge did not see a bulge of 0.69 mm. OpenCascade's own measurement did. Hence at least 40 points on every face.
- **An edge is farther off than its faces.** Two faces at right angles, each 0.08 mm off, put their edge 0.11 mm off. The faces there get a tighter limit.
- **A sketch does not say all it shows.** The cover's rim was an upright line without a constraint. The first version tilted it by 0.002 mm and made a cone of a cylinder; the check of the STEP export refused the part.

## 9. The stages of report 43

| Stage | State |
|---|---|
| 1 Read-only baseline | done: an unchanged part is read, saved, reopened and compared without a difference |
| 2 Numbers | done: made-up targets are recovered with all responses; changes of protected numbers are refused |
| 3 Efficient search | done: agrees with single trials (section 7) |
| 4 Definitions | done for lines, arcs, splines, points, sketch planes, extrusion directions and tapers, axes. Not for studio splines outside of sketches |
| 5 Single faces | done: at the end, and upstream of features that stand on the face. Not where one face of the reference is several in NX, or the reverse |
| 6 Wider use | two solids in one part, a second system (the OpenCascade plate), independent distances. Not done: industrial parts, assemblies, CATIA |

The three decisions about the flange in section 28 of report 43 come out as derived there: the common growth is recovered; for the alternating holes
numbers alone are not enough (0.121 mm; the derived bound is 0.120 mm); a hole pattern turned by one pitch, which no distance can tell, is found in the record.

## 10. Modes 1 to 3

**The code.** No file of the solver, its checks, the pipeline, the reconstruction or the mesh code was changed (`morph`, `surfnet`, `validation`,
`pipeline`, `recon` and `mesh` are the same in `c60a018` and `2100d16`). The kernel can now also give the areas of all faces and tell to which edge a point on an edge
belongs. A function that leads a spline surface on, used by the features of report 40, moved into a module of its own and leaves closed
directions alone.

**The 32 cases of report 39**, run once with `2100d16`:

| | Report 39 | Now |
|---|---|---|
| Successful | 32 of 32 | 32 of 32 |
| Same status, verdicts, surface types, issues and lengths (to 0.000001 mm) | | 31 of 32 |
| Largest distance of a node (mm) | 0.0599 | 0.0599 |
| Largest distance measured independently (mm) | 0.0579 | 0.0579 |

The one case that differs, `simjeb_479__ver`, went from 0.04986 to 0.04984 mm. It was run again with the code from before this work and gave
0.04984 there too, so the difference is older. Times cannot be compared, because other jobs ran at the same time.

**The test suite**, run once at the end: 3914 passed, 1 skipped, 1 failed. The one that failed compares two solves of the same edge bit by bit.
The same solve repeated 2293 times differs by at most 8e-17 mm, so this test fails about once in a hundred runs. It is older than this work and
passed when it was repeated. It was left as it is.

## 11. Limits

- The parts of section 4 are small, have 2 to 10 features, and were made for this. How it does on production parts with hundreds of features is not known.
- One part in mm that stands alone. Assemblies, linked parts and inch parts are refused.
- The distances are the largest of the points measured, not proved bounds. Only the exclusions of section 1 are bounds, and only for the points used.
- "Does what it did" is tested for one number at a time, by small steps around the new values. Large changes and combinations are not tested.
- The search changes a number in small steps. It does not get past values where the part has other faces, for example a shaft that outgrows its keyway.
- What a designer meant but did not write into the part cannot be checked.
- A replaced face is a surface from the Mode 3 result. It does not follow the numbers of the part.
- CATIA has parameters and features of the same kind, but there is no session for it here.
- All runs are batch runs. How the edited parts look and behave in the interactive NX was not tried.
