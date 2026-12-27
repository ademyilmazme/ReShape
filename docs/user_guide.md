# ReShape user guide

ReShape turns meshes and displacement data into valid CAD solids on OpenCascade. It has
three modes. Each mode is available as a CLI command, a Python function in `reshape.api`, and a
task in the desktop GUI. Every run writes a job folder: `report.json`, `report.md`, and
`outputs/` (`result.step`, `result.brep`; a `partial_` prefix when the run failed).

## Install

ReShape runs in the project's Conda environment (`environment.yml` or `conda-win-64.lock`; see
the [README](../README.md#environment)). pythonocc-core comes from conda-forge, not PyPI, so the
package declares no pip dependencies. From the repository root, in the activated environment:

```powershell
pip install --no-deps .
```

This installs the `reshape`, `reshape-gui` and `reshape-adapters` commands (version 1.4.0; check
with `reshape --version`). Without installing, use the launchers `python scripts/reshape.py` and
`python scripts/reshape_gui.py`, or `python -m reshape` with `src` on `PYTHONPATH`. On Windows,
`run.bat` in the repository root activates the environment and starts the GUI (no arguments) or
the command line (`run.bat mode1 ...`, `run.bat adapters nx ...`).

### Windows executable

The finished program is on the [release page](https://github.com/ademyilmazme/ReShape/releases). Download the zip, unpack it and
start `ReShape.exe`. It is not signed, so Windows may warn at the first start.

To build it yourself: `packaging/build.ps1` builds `dist\ReShape\` with `ReShape.exe` (the GUI; a project file
given on its command line is opened) and `reshape-cli.exe` (the command line:
`reshape-cli.exe mode1 ...`, `reshape-cli.exe adapters nx ...`). The folder needs no Python or
Conda. `reshape-cli.exe --self-test FOLDER` runs one job of each mode on the bundled samples
and opens the window offscreen; `FOLDER\selftest.json` reports each check. Logs of the GUI go
to `%LOCALAPPDATA%\ReShape\logs`. Building needs the Conda environment and PyInstaller in a
separate folder (`-PyInstallerSite`, see `packaging/requirements-build.txt`).

## Modes

| Mode | Input | Output | Command | API |
|---|---|---|---|---|
| 3 CAD morphing | reference STEP + nodal CSV/TXT (`Node ID, X, Y, Z, UX, UY, UZ`) | morphed solid, reference topology and ids | `reshape morph` | `morph_cad` |
| 2 reference-assisted | reference STEP + deformed STL | morphed solid matching the STL | `reshape mode2` | `morph_to_mesh` |
| 1 mesh to CAD | closed STL | valid solid (analytic faces where they fit, B-spline faces for freeform regions, else faceted) | `reshape mode1` | `reconstruct_mesh` |

```powershell
reshape morph --reference part.step --nodes field.csv --semantics forward --out job3
reshape mode2 --reference part.step --mesh deformed.stl --tier standard --out job2   # 0.050 mm
reshape mode1 --mesh scan.stl --out job1                     # default target 0.100 mm
reshape mode1 --mesh scan.stl --design-intent --out job1f    # with relations and a feature history
reshape-gui
reshape-adapters nx --step job1/outputs/result.step --out part.prt
reshape-adapters nx --step job1/outputs/result.step --out part.prt --features   # native NX features
reshape-adapters nx-history --part hot.prt --result job3 --reference hot.step --nodes field.csv --out cold.prt
```

- **Tiers.** `ultra` 0.001, `high` 0.005, `engineering` 0.010, `standard` 0.050, `coarse`
  0.100 mm; or `--target-mm` / `--target-rel`. Without one, the target is 0.100 mm (`coarse`);
  every threshold of a run (fitting, segmentation, assembly, entity tolerances) follows the
  target chosen, and the validity checks (S1-S6, round trip) are the same at every target.
- **Worker mode.** `--worker` runs the job in a cancellable process with `--timeout-s` and
  `--memory-budget-mb`. A Mode 1 run with `--design-intent` always has a process of its own.
- **Mode 3 labels.** `--semantics` and `--direction` are recorded labels; vectors are never
  reversed.
- **What the reference should be.** Modes 2 and 3 keep the topology of the reference, its faults
  included. The import warns when the shell is open (no solid can come out of it) or an edge
  bounds more than two faces, and when edges of the file lie beside the faces they bound: the
  run then starts from a copy in which they lie where the faces meet, moved by at most twice the
  tolerance the file states (or a few micrometres where it states less).
- **Mode 2.** `--register` first aligns the STL rigidly with the reference. Mesh vertices and
  sharp feature edges anchor the estimated field; facets are weighted by their chordal error, so
  coarse STLs bias the result less. A target finer than the STL's faceting is
  `not_resolvable`.
- **The unit of an STL.** STL has no field for it, so ReShape reads mm unless told otherwise:
  `--unit-factor 1000` for metres (Ansys Mechanical writes metres), 25.4 for inches; in the GUI
  Settings > Mesh units. A few programs write the unit into the header (`<stl unit=MM>`, SpaceClaim and
  Discovery): the GUI takes it from there, and a run whose factor contradicts it says so
  (`UNITS.DECLARED_MISMATCH`). A mesh less than 1 mm or more than 100 m across is reported too.
  In the GUI the unit belongs to its file: the next file starts again from mm. Nothing is ever
  converted without being asked.
- **One body per file.** Mode 1 and the Retopology workspace build one solid. Cavities closed on all
  sides are part of it; a mesh with several bodies, one of them perhaps loose in a cavity of another,
  is refused with `MESH.SEVERAL_BODIES`: save each body as a file of its own.
- **Mode 1 accuracy.** The original CAD is not an input, so accuracy against it is only estimated,
  never certified. A solid built from the facets is at distance zero from the mesh and still as
  far from the part as the mesh is. The output lists the quantities one by one: distance to the
  mesh, discretisation uncertainty of the mesh, estimated distance to the original CAD, certified
  accuracy. See [report 38](architecture/38_accuracy_certification.md). Flat strips beside each other
  that turn the same way may be chamfers, or a rounding on a coarse mesh. ReShape builds them flat and says so
  (`VALIDATION.STRIPS_MAY_BE_ROUND`, with the place and how far a round face would be from them); the run is
  then `success_with_warnings`. Look at the place, or use a finer mesh.
- **Mode 1 options.** `--design-intent` adds relations, features and a replay check, and writes
  `outputs/feature_graph.json` when verified, and `outputs/feature_history.json` (see
  [Siemens NX](#siemens-nx)). The solid with the relations built in is delivered only when it is
  valid, lies within the target of the solid without them and its edges are as close to its faces;
  else the solid without them is. The report is written before the features for the history are
  looked for. If that fails or time runs out, the run stands as it is and the report says so
  (`RECOGNITION.NO_FEATURE_HISTORY`).

## Desktop GUI

`run.bat` (no arguments), `reshape-gui` or `python -m reshape_gui` opens the window.

- **Mode first.** The mode selector on the toolbar (or the Mode node) decides the inputs: Mode 1
  the STL, Mode 2 the reference CAD and the STL, Mode 3 the reference CAD and the nodal field.
  Inputs the mode does not use are greyed in the tree, their Open buttons and toolbar actions
  are disabled, and their files are kept for when you return to a mode that needs them. Run is
  enabled only when every required input exists and can be read; its tooltip says what is
  missing.
- **Navigator (left).** The project tree over a property panel that follows the selected node:
  file information and counts of an input, the mode, the settings, and for a run its status,
  verdicts and suggested action. Clicking a face in the viewer selects its body in the tree and
  shows the face's surface type, area and extent there.
- **Hide and show.** Every geometry object (reference CAD, STL or nodal field, the result) and,
  when a CAD file holds several solids, each body (`Body 1`, `Body 2`, ...) can be hidden and
  shown: right-click in the tree (Hide, Show, Show only, Show all, Hide all; several nodes may be
  selected) or use the Visible check box in the property panel. Hidden objects are drawn in
  italics with a faded icon. The states are kept when you switch results or display modes; a new
  result hides the inputs it lies on (the STL in Modes 1 and 2, the reference in Modes 2 and 3)
  to avoid overlapping surfaces, and you can show them again.
- **Viewer (right).** An OpenCascade 3D view: left drag rotates, middle drag pans, right drag and
  the wheel zoom, F fits the visible objects; inputs and results are fitted when they load. Its
  toolbar has the standard views, shaded (default) / wireframe / shaded with edges, transparency,
  the object toggles, overlay (the reference as a ghost over the result), mesh edges, the
  deviation contour and a screenshot.
- **Deviation contour and colour scale.** The contour button colours the result by its signed
  distance to the STL (Modes 1 and 2; positive outside the mesh) or by the displacement magnitude
  (Mode 3); before a run it colours the nodal points. The scale is OpenCascade's colour scale in
  the top-left corner of the view: ten bands over the field's own minimum and maximum (tagged
  Min and Max), the same colours as the surface, which is cut exactly along the band
  boundaries. It is shown only while the contour is on and follows the window size. The field
  is computed in a separate process and is a visual aid; the accuracy claim stays with the report.
- **Export.** The Export menu (toolbar, File menu, the result's property panel or its context
  menu) writes the result, or the selected bodies, as STEP or BREP, or as a Siemens NX part (see
  [Siemens NX](#siemens-nx)): the imported solid, or the feature tree. NX runs in the background
  with a moving progress bar, the current step and the elapsed time; Cancel (Shift+F5) ends it, the
  NX process and its temporary files.
  The message log says what was built: an imported solid (not parametric), a native, editable
  feature tree (sketch-based base feature), or an imported body with native features; an export
  that is not verified is reported as such and never as a parametric model.
- **Bottom panel.** Progress, the message log and the diagnostics (issue codes with suggested
  actions); it is short by default and collapses to a strip with the arrow.

![Mode 2 result coloured by its signed distance to the deformed STL](images/gui/mode2_deviation.png)

![Context menu of the project tree; the hidden reference in italics](images/gui/tree_context_menu.png)

## Repair and edit CAD

After a run, the result can be improved by hand before it is exported: **Repair & Edit CAD**
(toolbar, Run menu, Ctrl+R, or the result's context menu in the tree). The panel takes the
property panel's place under the tree; the layout is otherwise unchanged. It works on Mode 1, 2
and 3 results, inconclusive ones included. Design notes: [report 31](architecture/31_cad_repair_workspace.md).

- **What you see is the topology.** The viewer draws no iso-lines: every line is a B-Rep edge.
  A fragmented-looking airfoil is made of real faces (a faceted solid has one planar face per
  mesh triangle), and the workspace can merge them.
- **Selecting.** Faces or edges (the radio buttons). Click selects one, Ctrl+click adds or
  removes, Shift+drag selects every one inside the box. **Tangent** adds the faces reached across
  smooth edges (normals turning by at most the smooth angle, default 30 degrees) and the small
  islands they enclose; **Small faces** selects faces narrower than the tolerance; **Extra
  edges** selects the edges Remove Extra Edges would consider; **Similar** adds the faces like
  the selected ones (same surface type, area and perimeter: every hole of one size) or the edges
  like them (same length, sharpness and face types); **Fillets** selects the fillets and rounds
  up to the fillet radius (default 5 mm), and the corner patches where they meet: faces that bend
  round a tangent edge more than along it and more than their neighbours (Analysis Situs' test);
  a fillet with only one tangent side (one that runs into a sharp edge) is not selected, and a
  curved face that fillets merely surround is not taken for a corner patch.
  Delete Face & Heal removes them; delete a whole tangent chain (a fillet alone cannot be removed
  from the corner patches it runs into, and is then refused rather than patched over), and expect
  long chains to take minutes (Cancel stops them). **Hide** and **Show all** hide
  selected faces to reach those behind them.
- **Tolerance.** The repair tolerance (default 0.10 mm) bounds every operation: a refit must fit
  within it, and an edit that would move the geometry farther (measured both ways between the
  faces before and after) is refused. Deleting and filling faces change the shape on purpose:
  their change is measured and shown, not refused; the result must still be one valid solid
  whose volume changes no more than the region of the deleted faces can hold (an extended
  neighbour that wraps round a cylinder through the part is refused), and in the direction the
  deleted faces' rim implies (a hole or pocket removed adds material, a boss removes it). Edits
  that are not meant to change the shape (merges, edge and small-face removal, Simplify, Split)
  must keep the number of holes through the solid.
- **Tools.** *Merge Faces* (Auto: the exact merge of faces on one surface, then the largest
  face's own surface, then the simplest analytic surface, then one B-spline, closed round a tube
  such as an airfoil, then the selection's two sides, a blade split at its leading and trailing
  edges; or one of them by choice. Faces that sharp edges part into separate regions are never
  merged into one surface). *Remove Extra Edges* (edges between faces on one
  surface, and runs of edges along one boundary joined into one curve; a sharp boundary stays
  sharp). *Remove Small Faces*, *Delete Face & Heal* (the neighbours are extended, else the hole
  is filled), *Stitch / Repair Gaps* (sewing within the tolerance), *Split Face* (at the point
  clicked on the face, else its centre: by the plane normal to X, Y or Z, along the u- or v-iso
  line of its surface, or through the last two points clicked on it), *Simplify* (freeform faces, such as the B-spline faces a Mode 2 or 3
  morph leaves, moved back onto the plane, cylinder, cone, sphere or torus they lie on within the
  tolerance; a face that would leave the tolerance keeps its surface; then the spline edges of
  analytic faces become lines, circles and ellipses where they lie within half the tolerance of
  their curves and faces), *Fix Inexact Edges* (edge
  tolerances recomputed from the geometry and lowered where possible; edges whose faces are
  really apart are named with their gap, for Stitch or a refit), *Remove Short Edges* (edges
  shorter than the tolerance merged into their neighbours), *Fill* (the selected faces removed
  and the hole closed by a plane or a patch tangent to the faces it continues smoothly; with
  nothing selected, the missing faces of an open shell), *Fair Face* (the selected B-spline
  faces, or all, smoothed as far as their shape changes by at most 0.9 of the tolerance, their
  edges held: least change plus an exact bending energy), *Untrim Face* (a selected four-sided
  face rebuilt on a B-spline whose natural boundary is its outline: the Coons patch of its sides
  with its inside fitted to the old surface within 0.9 of the tolerance), *Check Geometry*.
- **Preview, Apply, Cancel.** Every operation runs in a separate process and comes back as a
  preview: the new and changed faces in green, the face and edge counts before and after, the
  change of the geometry, the largest edge tolerance and whether the result is a valid closed
  solid. Apply makes it the next version; Cancel drops it. **Undo** and **Redo** (Ctrl+Z,
  Ctrl+Y) move between versions; every version is a BREP and STEP file in the run's `edits`
  folder.
- **Checked again.** Applying an edit runs Check Geometry on the new version: validity, closure,
  solids, small faces, short edges, entity tolerances, self-intersection (S4) and, in Modes 1
  and 2, the deviation from the target mesh. Failing faces are selected.
- **What an edit makes outdated.** The deviation contour is cleared (compute it again for the
  edited version). The run's report and its feature history describe the original result; Check
  Geometry describes the current version, and an export to NX with features recognises them
  again in it.
- **Export.** STEP, BREP and NX in the panel (and the usual Export menu) take the current
  version. Closing the workspace keeps the current version as the run's result; the tree marks
  it `Result solid (edited, version N)`.

![Merge Faces on a faceted NASA HPT vane: 4 579 planar faces refitted as one closed B-spline; the faces the preview changes in blue](images/gui/repair_merge_preview.png)

![The repair panel: version, selection, tolerance, tools; the preview with Apply and Cancel stays in view](images/gui/repair_panel.png)

## Retopology

When Mode 1's automatic segmentation is not what the part needs (a region that should be two
faces, two regions that are one surface, a boundary in the wrong place), the mesh can be rebuilt
as CAD by hand: **Retopology** (toolbar, Run menu, Ctrl+T; Modes 1 and 2, with a mesh open). The
panel takes the property panel's place. It starts from Mode 1's own segmentation at the
tolerance (default 0.10 mm) and builds with Mode 1's own steps, so an untouched session gives
Mode 1's result (two exceptions: see **Compared with Mode 1** below); every edit then changes only
what you touch. Design notes: [report 34](architecture/34_retopology_workspace.md).

- **What you see.** Each region (the mesh data of one face) in its own colour; the boundary
  curves between regions (G1 curves blue); topology vertices as dots (the ones you added
  orange). A boundary curve always belongs to exactly the two regions it separates, so
  neighbouring patches share it.
- **Selecting.** Regions, curves or vertices (the radio buttons). Click selects; Ctrl+click
  adds or removes regions.
- **Regions.** **Merge** the selected regions (they must touch). **Draw curve**: click points on
  the mesh, starting near the region's boundary (the first and last points move onto it); the
  curve runs straight over the surface between your clicks, exactly where you drew it (the mesh is
  refined along it, so this works on coarse meshes too); **Finish curve** (Enter) splits the
  region along it, **Cancel curve** (Esc) drops it. A closed tube needs two curves along it to
  split. **Brush**: each click moves the triangles within the radius into the
  selected region (with none selected, into a new region). A region that an edit would break
  into separate pieces is refused, with the reason.
- **Surfaces.** For the selected regions: **Automatic** (Mode 1 chooses), plane, cylinder, cone,
  sphere, torus, B-spline or closed tube. A forced kind that does not fit within the tolerance is
  reported as refused, not stretched. **Locked** keeps a region's triangles out of later edits
  and of the build's repairs (below).
- **Curves.** **Continuity** of the selected curve: G0 (the patches meet) or G1 (they meet
  tangentially; a B-spline patch is fitted to its neighbour's tangent plane along the curve);
  Automatic takes it from the mesh's edges there.
- **Topology vertices.** Junctions of three regions are always vertices. **Add** makes a point
  of a boundary a vertex (its curve is split there), **Move** slides one along the boundaries,
  **Remove** takes it away again.
- **Reconstruct.** **Fit selected** fits only the selected regions and shows their errors;
  **Build solid** fits every region (regions that did not change since the last fit come from
  the session's cache, so each patch is reconstructed independently), adjusts surfaces that meet
  to each other as far as the mesh leaves it open, sews the patches into a solid with Mode 1's
  builder and checks, and measures every mesh vertex against it. Show **Regions**, **Solid** or
  **Deviation** (the mesh coloured by its distance from the solid). Where a region gets no sound
  face the report below the buttons lists up to six regions, and says how many more there are, with
  the kind of problem (no surface fits, no common curve with a neighbour, the face could not be
  trimmed) and the neighbours concerned: these are the regions or curves to edit.
- **Repairs of a build.** Where the face of a region cannot be built, the build does what Mode 1
  does: it gives the region to its neighbours, fits it again or fits one surface to it and a
  neighbour. It does so only with regions whose surface is **Automatic** and that are not
  **Locked**, and the report names every region that became part of another face; your regions stay
  as they are. A region that you decided on keeps its triangles and its kind of surface: where its
  face cannot be built it becomes facets, and the report says so.
- **Checks of a build.** The kernel's validity, a closed shell, separate corners that touch at a
  point, and whether the solid crosses itself. A solid that crosses itself is shown all the same:
  the report says **crosses itself** and names the regions whose faces cut through each other
  (often two walls closer together than the error of the fits, or a mesh that crosses itself).
  This check can take longer than the build when faces are curved, above all freeform. **Export
  STEP** writes the solid, reads the file back and compares the two. Beside it comes
  `NAME.report.json` with these checks, that comparison, the deviation and the regions concerned;
  read it before you use a solid with a warning.
- **Compared with Mode 1.** An untouched session gives Mode 1's faces, with two exceptions. A
  B-spline patch beside a tangent boundary may be refitted for G1 within the tolerance. And where
  the regions do not give a complete solid whose edges lie on its faces, Mode 1 divides the mesh a
  second time and delivers the better of both; the workspace keeps the regions it shows you.
- **A split along one surface stays one face.** Splitting a plane in two gives two regions on the
  same plane, and the solid keeps one face there (that is the right CAD). Split the built face
  with Split Face in the repair workspace if you need two.
- **Undo and Redo** (Ctrl+Z, Ctrl+Y) step through every edit. The session's versions, fits and
  solids are kept in `retopo/` under the output folder.

## Results

| Status | Exit code | Meaning |
|---|---|---|
| `success` | 0 | valid solid and every check passes at the target |
| `success_with_warnings` | 4 | valid, verified solid; deviations above the target are local (at most 5 % of the judged points); delivered as `result.step` with a `VALIDATION.LOCAL_DEVIATION` warning. Also a solid within the target with edges that could not be shown to lie within the target of both their faces, or (Modes 2 and 3) with an edge that lies farther off in the reference already ("Edges and faces" below) |
| `failed` | 1 | an invalid solid (S1-S3, S5), a confirmed self-intersection (S4 witness), a failed STEP round trip, a tolerance of an edge or vertex above the target (S6), or a deviation above the target that is not local; outputs carry a `partial_` prefix |
| `inconclusive` | 3 | unverified: the solid is exported, but a check could not be decided (usually self-interference, S4) or the validation budget (`--validation-timeout-s`) ended; never a success |
| `not_resolvable` | 3 | valid solid, delivered as `result.step`, but its accuracy cannot be verified: the target is below what the inputs can resolve, or (Mode 1) the mesh is too coarse to tell. Use a finer mesh or a coarser tier |
| `cancelled` | 130 | cancelled by the user |

Acceptance (1.4): the default target is 0.10 mm in all three modes. A run is judged on the
final geometric accuracy and the validity of the solid, never on the internal fitting or edge
sub-budgets: an edge or vertex tolerance within the target is a warning
(`VALIDATION.ENTITY_TOLERANCE_ABOVE_SHARE`), not a failure. Each report names the deciding case in
`verdicts.result_class` (`within_target`, `local_deviation`, `unverified`, `invalid_solid`,
`self_intersection`, `entity_tolerance_above_target`, `step_roundtrip_failed`,
`accuracy_above_target`, `shared_boundary_unproven`, `shared_boundary_gap`, `strips_may_be_round`).
Mode 3 measures accuracy as Gaun et al. (2014) Eq. (21): the distance of each displaced foot point to the
result, at training and held-out nodes; the distance of the displaced FE nodes and the fixed-parameter
residual are reported, not judged.

`reshape-adapters` exits 0 only when NX's part was measured to be the solid (see
[Siemens NX](#siemens-nx)) and, with `--features`, has the features. A CATIA part is never
checked, so CATIA exits 3. A part of which something could not be checked, a part without the
features that were asked for and a missing CAD system also exit 3; a failed export exits 1.

The console summary names the deciding criterion, the finest tier the result meets, a suggested
action, and three separate statements: **valid solid** (S1–S3), **geometrically accurate** (a
tier met with S4 clear; `undecided` while S4 is open) and **parametric model** (`verified` only
when a feature history was rebuilt and matched the solid). Checks: S1 kernel validity, S2 closed shell, S3 one solid, S4 no
self-interference, S5 topology and ids (Modes 2–3), S6 entity tolerances (Modes 2–3: what they add
to the reference's; Mode 1: the largest in the written STEP file), STEP round trip, accuracy. In Mode 3 accuracy is measured at the nodes; in Modes 1–2 it is the two-sided
distance to the mesh.

**Edges and faces.** The written STEP file is read again and the distance of every edge from each of
its faces is bounded along the whole edge, not only at samples. An edge that lies farther from a face
than the target as a rule states that distance as its tolerance in the file, and the run fails by S6. If
the file states less, or if the reference (Modes 2 and 3) has the gap already, the run is
`success_with_warnings`: the warning gives the size of the gap, so look at that edge before you use the
part. If it cannot be shown for every edge that it lies within the target, the run is
`success_with_warnings` as well: no gap was found then, but it is not excluded either. The section
`network_consistency` of `report.json` lists what was measured at each stage, from the reference to
the finished solid, and names the first stage at which something did not fit together, with its kind
(topology, trimming, fitting or realization) and its faces. The summary of a run that is not a plain
success repeats it ("first inconsistent stage"). Look there first when a run fails.
[Report 39](architecture/39_surface_network.md) describes how edges and faces are made to agree.

**The STEP file is the same solid.** Every face and every edge that is read back is compared with the one that
was written. A difference above 1e-6 mm fails the run (`IO.STEP_ROUNDTRIP_MISMATCH`). If it cannot be shown for a
face that it is the same, the run is `inconclusive` (`IO.STEP_ROUNDTRIP_UNPROVEN`).

**Faces without nodes (Mode 3).** A face that has no node of its own follows from its edges only. Such faces are
named in a warning (`NODAL.UNCOVERED_FACES`): nothing is known of the displacement inside them.

**Smooth edges.** Where two faces go over smoothly in the reference, the result may have a small kink:
the displacements can demand more than the faces can follow. A kink above 1 degree is reported
(`MORPH.SMOOTH_EDGE_KINKED`, with the edges); both faces are still within the target there.

## Siemens NX

`reshape-adapters nx` runs an NX Open journal in batch (`run_journal.exe` of the newest NX
installation, or `UGII_BASE_DIR`). A start of NX takes half a minute to a minute and a half, most
of it for the licence. The stages are shown as they come, and the export can be cancelled at any
time (`--cancel-file` on the command line). Every run has a hard timeout (420 s for the import,
600 s with features); on timeout the whole NX process tree is ended.

- **Import (default).** The solid becomes a body in a new millimetre part. NX measures it against
  ReShape's solid: number of solids, volume, area, its own checks, and the distance to about 2000
  points on the faces and to points along every edge. The part is saved, opened again and measured
  once more, and points that NX draws on its own faces are measured against ReShape's solid.
  *Verified* means that both ways agree within 0.10 mm (normally far below NX's own 0.01 mm). If NX
  takes the file wrongly, other forms of the same solid are tried in the same session.
  The part holds the B-Rep and no feature history; in NX its faces can be changed with Move Face,
  Offset Region, Resize Face, Resize Blend and Delete Face.
- **Your file is safe.** The new part takes the place of an earlier one only when it is complete and
  was not found wrong. After a failure or a cancel the earlier part is as it was. If another program
  has locked it, the new one is saved beside it as `<name>_new1.prt`, and the message says so. NX
  itself does not lock a part it has open: the file is replaced, and NX still shows the earlier one.
  Close the part there and open it again.
- **When it fails**, the message says why and what can be done: no licence, a target folder that
  cannot be written, a name NX refuses, a part larger than NX's 1 km box (almost always a wrong
  unit). The records of the run are kept in `%LOCALAPPDATA%\ReShape\logs\nx` (the newest ten).

### Native features

*Export to NX (feature tree)* in the GUI, `--features` on the command line. ReShape recognises the features of
the solid, checks that rebuilding them gives the solid within the tolerance (`--tier`, default `coarse`,
0.100 mm), and lets NX build them one by one:

| in the solid | in NX | what you can change |
|---|---|---|
| extruded or turned base; walls that follow a curve are splines of its sketch | `Base`: Sketch + Extrude or Revolve | height, angle, the dimensions of the sketch |
| what stands on the base, and steps, slots and other cuts in it, in any direction; also where it ends at a round wall: keyways, flats and splines of a shaft, ribs on a hub, pipe branches | `Boss_1`, `Cut_1`: Sketch + Extrude or Revolve | height or depth, the dimensions of the sketch |
| a base that is none of these | `Body`: the imported solid without the features below | with Move Face and the like |
| pocket | `Pocket_1`: Sketch on the face + Extrude | depth, the dimensions of the sketch |
| hole | `Hole_1`: Hole (equal holes on one plane are one feature) | diameter, depth, places |
| holes around an axis | `Pattern_1`: Pattern Feature | number, angle |
| fillet | `Blend_1`: Edge Blend | radius |
| a freeform face that closes the base | `Freeform_1`: Replace Face | the base's sketch; its height has no effect, the surface decides where the body ends |

- **Where to change it.** Every number has a name (`Base_Height`, `Hole_1_Diameter`, `Base_Width`): *Tools >
  Expressions*, or a double click on the feature or sketch. In a sketch, `D1` and `R1` are diameters and radii;
  `Width` and `Length` go between its outermost lines, `X0` and `Y0` say where the first of them lies, `X1` or `Y1`
  how far another one is from it, `C1_X` and `C1_Y` where a centre is.
- **Profiles reach beyond the part** where that changes nothing: a slot out into the open, a rib into its hub, a pipe
  branch to the axis of the main pipe. So they still fit when another number changes. The dimensions of such a side
  have no effect for now, and the message says which or how many these are.
- **What was tested.** The body is measured after every feature, and the finished part like an imported solid.
  Then the saved part is opened again and its numbers are changed by about 1 %, up and down, for at most half a
  minute; the message says how many. If NX refuses a change, the message names it. In every sketch the
  dimensions are changed and read back when it is made; one that does not drive its curve is left out. Arcs
  have a radius and a centre, or the positions of their ends where a small change of the radius would tear
  the profile.
- **If it does not work out.** When no features are recognised, or NX cannot build one, the part holds the
  solid without features, checked in the same way. The GUI shows that in amber with the reason; the command
  line ends with exit code 3. The features are recognised in a process of its own: 5 to 30 s on most parts, up to five
  minutes on one with hundreds of faces. After 90 s nothing new is looked for, so such a part may get fewer features
  on a slow or busy computer. Whatever happens to that process, the solid is still exported. If NX itself crashes or
  hangs on the features, it is started a second time for the solid alone.
- **Beside the part**, in `<name>_nx`: `feature_history.json` with its STEP files, a description of the
  features without anything of NX in it, and `nx_record.json`, what NX built and measured.
- **Limits.** Holes have a flat bottom and no thread; a countersink is a turned cut; patterns are circular ones of
  holes; blends have a constant radius. Chamfers and drafts are lines of a sketch, cuts along the edge, or part of the
  imported body. Bent pipes, turbine vanes and castings have no features here and stay imported solids.
- **Parts from a noisy scan** have the numbers of the scan (6.5694 mm rather than 6.5). Only what is off by no
  more than the noise is made regular, if the solid then still agrees within the tolerance: a line that is almost
  horizontal or vertical becomes so, lines that almost meet end to end lie on one line, radii that are almost equal are equal.
  In a part with exact sizes nothing is averaged: fillets of 1.98 and 2 mm stay two features.

### Edit the feature history of the original part

After Mode 3, if you have the NX part that the hot reference was exported from. ReShape changes its features until
the part is the cold shape: the same sketches, constraints, expressions and features, with other values. This step
is optional. The Mode 3 result is its target and stays as it is, whatever happens here.

In the GUI: *Export > Edit the original NX part's feature history*, or *NX history...* at a Mode 3 result. On the
command line:

```
reshape-adapters nx-history --part hot.prt --result job3 --reference hot.step --nodes field.csv --out cold.prt
```

What may be edited, in this order (`--levels`, or the three check boxes):

1. **Numbers.** The values of free expressions. A formula stays a formula, and what it gives follows.
2. **Definitions**, where the numbers are not enough: curves of sketches with their constraints kept, splines, sketch
   planes, directions, axes, tapers. The features stay the same objects.
3. **Single faces**, where nothing else comes near enough, for example a plane that has become wavy: the face takes its
   cold surface from the Mode 3 result (*Replace Face*). The numbers that drove it no longer move that face; the report
   names them and the share of the surface. At most half of the surface is replaced, otherwise there is no part.

- **What must stay** (`--protect NAME`, once for each number or feature): it is not edited, has to keep its value, and has
  to do in the end what it did before. `--range NAME=LOW:HIGH` limits a number. Locked expressions are not edited either.
- **Your part is only read.** The edited part is a new file. The original is never overwritten, not even when it is named
  as the target.
- **What is checked.** All edits are made once more on an untouched copy, which is saved and opened in a second NX session.
  There the part must update without a fault, pass NX's own checks, and be within 0.10 mm of the cold shape in both
  directions and at the nodes, in the coordinates of the files (nothing is moved to fit). Features, dependencies, formulas,
  constraints and dimensions are compared with the original one by one. Every number is changed up and down, and the faces
  have to follow as they did in the original. Otherwise there is no part, and the message gives the reason.
- **Beside the part**, in `<name>_history`: `report.md`, `report.json` and the two feature histories. Without a part, the
  report says for every face that is still off whether no plane or cylinder at all can follow it, or only the numbers
  and definitions of this part cannot.
- **`--edits fewest`** changes as few numbers as the 0.10 mm allow, instead of bringing each to its best value.
- **Exit codes:** 0 verified, 1 no part, 3 NX is missing or the part was saved beside a locked one. It takes 1 to 5 minutes.
- **Limits.** One part in mm that stands alone: assemblies, linked parts and inch parts are refused. Splines outside of
  sketches are not edited. Two reference faces that are one face in NX, or the reverse, cannot be replaced.
  The distances are measured at some 10 000 points; they are not proved bounds.

[Report 45](architecture/45_native_history_editing.md) has the measurements.

## What ReShape does not do

- It performs no FEM, thermal or structural analysis.
- In Mode 2 the tangential part of the motion is not observable.
- Mode 1 fits planes, spheres, cylinders, cones, tori and freeform B-spline faces. Regions without
  a surface, or whose face cannot be built, stay faceted (a mixed solid), or the whole solid does;
  the report says which regions and why.
- S4 may stay `inconclusive` where two faces come very close to each other beside a corner. The
  report names the faces, the edge, its tolerance and the place.
- A morph does not repair the reference: faces of the file that do not meet, or that touch each
  other, do so in the result as well, and the report says so.
- Design Intent records holes, fillets and circular hole patterns. The feature history adds extrusions and
  revolutions that add or cut, spline profiles, pockets, and a freeform face that closes a prism. It has no lofts,
  drafts, chamfers or freeform walls of their own: they stay in the base.
- The CATIA adapter was not run (no CATIA installation); the NX adapter (import and feature
  tree) was verified with NX 2506.

**Known defect in Mode 2.** A turned part (disk, flange) can end as `failed` with `KERNEL.TESSELLATION_FAILED`: the kernel cannot
mesh a full-turn cone face of the result. The solid was not checked. It is in the job folder as
`outputs/unverified_result.brep` ([report 39](architecture/39_surface_network.md), section 13.5).

Measured results and open limitations: [final benchmark](architecture/39_surface_network.md), section 13,
[release benchmark](architecture/35_release_benchmark.md),
[Mode 1 segmentation](architecture/36_global_segmentation.md),
[self-intersection check](architecture/37_certified_s4.md),
[accuracy of Mode 1 results](architecture/38_accuracy_certification.md) and
[shared edges and assembly](architecture/39_surface_network.md).
