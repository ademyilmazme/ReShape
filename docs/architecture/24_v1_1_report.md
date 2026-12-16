# 24 — Release 1.1: what changed and what was measured

Plan: [report 23](23_v1_1_plan.md). Each section names the change, how it was validated and the
measured result. Benchmarks ran on a shared machine (finite-element jobs of another project used
8 of the 12 cores), so wall times are as measured there.

## 1. Mode 3 on real FE fields: S4 decided exactly

**Problem.** In 1.0.0, a SimJEB run was most often blocked by S4 left undecided. 8 of 27 dev runs
at 0.05 mm failed only on S4. What stayed undecided were face pairs closer than the sampled
fallback's spacing (about 1.1 mm on these parts): thin walls, fillets meeting at small angles.
None of them was an observed contact.

**Change** (`validation/hullsep.py`, `kernel/bezier.py`):
- Every face of the result is split into its rational Bezier patches. Analytic faces are
  converted exactly, in pieces of at most 1/16 turn, so all weights stay positive.
- Two patches are separated when the boxes of their control points, or their projections on the
  line through the control-point centroids, are at least `clear_margin` (1 µm) apart. This is
  exact by the convex-hull property. Otherwise the larger patch is halved (de Casteljau).
- Patches outside a face's trimmed domain are dropped. The test uses the pcurve polygon, refined
  to a measured sag; rectangles are grown by the measured error of the conversion's
  parametrisation.
- Adjacent faces: patches within a band of the shared edge are attributed to the edge. The band
  is `(eps + clear_margin) / sin(wedge / 2)`, where `eps` is twice the edge tolerance and the
  wedge is measured from the face normals along the edge. It is at least 0.05 mm and at most the
  relative check's near band.
- A pair left open on the result is tested on the reference. If the reference is open in the same
  region, it is a reference contact (excluded and warned, decision D2). Otherwise it stays
  undecided and goes on to the sampled fallback as before.
- Nothing in this stage declares an intersection or upgrades a verdict without the hull
  argument.

**Other changes.**
- After a STEP round trip whose surfaces are pole-for-pole identical (exact comparison, 1e-9 mm)
  and whose edge tolerances did not grow, S4 is reused instead of recomputed.
- The node-to-surface distance of the deviation stage is no longer re-projected for nodes on
  morphed faces: their misfit is the distance to a point of the result face, an upper bound.

**Measured.** (filled in after the SimJEB runs)

## 2. Mode 2: coarse meshes and sharp edges

**Change** (`reference/correspond.py`, `mesh/stl.py`):
- Facet equations are weighted by `1 / sqrt(1 + (sag / sigma)^2)`, with `sag` each facet's
  chordal estimate.
- Each mesh vertex of a mesh with at most 20 000 vertices adds `n_v . (x + U(x) - v) = 0`. Here
  `x` is the vertex's foot on the reference (exact projection) and `U(x)` the interpolated field.
  So the field is fitted through the vertices, which lie on the surface, not through the facet
  interiors, which do not.
- The sharp edges of the reference are matched to the mesh's feature edges (dihedral > 30°).
  Each edge point fixes the motion across the edge, in both directions normal to it.

- Only for coarse meshes, where the faceting estimate is at least 0.015 mm (coarser than a
  0.01 mm export). On a fine STL, the anchors changed the fit of shaft_001 (bending) enough for
  one morphed face to fail tessellation. Fine meshes are fitted exactly as in 1.0.

**Measured.** 16 non-affine synthetic dev/val cases, coarse STL (0.1 mm, 0.35 rad), tier
standard. The true error is the exact deformed surface's distance to the result, against 1.0 on
the same inputs (`p6_mode2_devval_standard_coarse_{v11,base10}.json`):

| | 1.0 | 1.1 |
|---|---|---|
| median true error | 0.054 mm | 0.042 mm |
| largest true error | 0.136 mm | 0.100 mm |
| true error ≤ 0.05 mm | 8 | 11 |
| success / not resolvable / failed | 6 / 4 / 6 | 6 / 5 / 5 |

**Limitations.**
- The faceting estimate (99.5th percentile of adjacent-facet sagittas) still misses large
  facets. block_features_000 succeeds against the STL with a true error of 0.10 mm.
- Tangential motion away from sharp edges stays an assumption.
- Only noise-free synthetic STLs were tested.

## 3. Mode 1: freeform B-spline faces and construction fixes

**Change** (`recon/freeform.py`, `recon/{segment,reconstruct,fits}.py`, `kernel/build.py`):
- **Freeform faces.** A smooth region with no analytic fit becomes one clamped bicubic
  B-spline. It is parametrised over its best-fit plane when that is one-to-one, else by a
  least-squares conformal map cut open along internal sharp edges. It is fitted by least
  squares with smoothing, with knots refined until every vertex is within half the fit
  tolerance. It is accepted by the same vertex and facet tests as an analytic fit.
  Wrapped regions (an aerofoil cut at its trailing edge) become two faces on one surface. The
  solid level is `analytic_freeform`; the faceted fallback stays, labelled.
- **STEP round trip.** The lost edge was a degenerated edge: `ShapeFix_Face` put a band face's
  seam through one loop's start vertex, which split the other loop a micron from a vertex.
  Fixed in the construction: closed edges start at a scrambled vertex, regions one surface fits
  are merged, and periodic seams are placed in the largest gap.
- **Spindle torus** (major radius below the minor). The face is now only the outer part, a
  surface of revolution of the exact rational arc. Before, the inner tube made the solid
  self-intersect, 9.7 mm off.

**Measured** (synthetic families, tier standard, `benchmarks/manifests/v11_mode1_*`):

| split | run | valid | analytic / freeform | faceted | success | inconclusive | failed | true error ≤ 0.05 mm |
|---|---|---|---|---|---|---|---|---|
| dev/val (24) | 1.0 | 24 | 14 / 0 | 10 | 11 | 11 | 2 | 23 |
| dev/val (24) | 1.1 | 24 | 15 / 6 | 3 | 21 | 3 | 0 | 24 |
| test (12) | 1.0 | 12 | 8 / 0 | 4 | 6 | 4 | 2 | 12 |
| test (12) | 1.1 | 12 | 8 / 3 | 1 | 11 | 1 | 0 | 12 |

- Freeform true error against the original CAD: 0.007–0.040 mm. Analytic cases stay at most
  0.007 mm.
- The test split was run twice. A sliver fix followed the first test run, which had 9 successes
  and 1 accuracy failure, so the final test row is not a clean held-out measure.

**Limitations.**
- Narrow fillet tori break into small sphere and plane patches, and the solid then stays faceted:
  shaft_001, shaft_007, block_fillets_002.
- A closed ring band (block_fillets_005) is not parametrised.
- Some freeform parts get over-segmented planes: valid and accurate, but not the original face
  count.
- Only noise-free synthetic meshes were tested.

## 4. Parametric feature history and native NX features

**Change.**
- `ir/history.py`, `recon/parametric*.py`, `kernel/feature_geom.py` and
  `kernel/history_build.py` turn a solid into an ordered history: an extrude or revolve base
  (else an imported body), then pockets, holes, fillets and circular patterns. Recognised
  features are removed with `BRepAlgoAPI_Defeaturing` before the base is recognised.
- The history is replayed in OpenCascade and compared with the solid (two-sided distance
  within the tier, and volume). It is `verified` only then. Otherwise it falls back to features
  that verify, then to the base alone, then to the imported body (`parametric: false`).
- Mode 1 with `--design-intent` writes `feature_history.json`.
- `reshape_adapters/nx_features.py` generates an NX Open journal that builds native, editable
  features: sketches (lines, arcs, circles), Extrude, Revolve, Extrude-subtract for holes and
  pockets, Edge Blend, and Pattern Feature [Circular].
- The NX body is exported to STEP and compared with the history solid and the input. The NX
  part is verified only within the tier and with volume within 1e-4.
- Every NX and CATIA call kills its whole process tree on timeout.

**Measured** on NX 2506, 17 Mode 1 design-intent parts:
- every OCC replay was verified, and every NX part was built and verified;
- 13 got an extrude or revolve base, the 4 others an imported body;
- largest NX distance to the history solid 2.8e-7 mm; largest volume difference 6.9e-10;
- 50–120 s per part in NX.

**Limitations.**
- Holes are extruded cuts, not NX Hole features. Only flat-bottom and through holes are recognised.
- Patterns are circular only.
- Fillets must be of constant radius, on an edge of the defeatured base.
- Chamfers are not features: on an extrusion they force an imported base.
- Sketches carry coincident constraints, but no driving dimensions. The editable values are
  the feature parameters.
- Values are the fitted ones, not snapped to design values.

## 5. Desktop GUI

**Change.** `reshape_gui` was rewritten after the TurboDisc interface (its theme, QPainter icons
and splitter layout adapted, not imported):
- a navigator with a project tree over a context-sensitive property panel;
- a large OpenCascade viewer with its own toolbar: standard views, shading, transparency,
  reference / deformed / result layers, overlay, mesh edges, a deviation contour with a legend,
  face picking and screenshots;
- a compact main toolbar, menus and a collapsible progress, message and diagnostics panel;
- project files (`*.rsproj`, also opened from the command line);
- a three-way result classification;
- jobs in the cancellable worker process, the deviation field in its own process (timeout,
  cancel, reaped);
- Export to NX with a tree kill on timeout.

**Validated.**
- `tests/gui`, offscreen: window, tree and properties, project round trip, a Mode 3, Mode 2 and
  Mode 1 run each end to end with the event loop ticking, cancel, the deviation worker and the
  NX export timeout.
- Screenshots on the real display for the three modes (`docs/images/gui/`).

**Limitations.**
- Large meshes are thinned for display above 120k triangles, without a notice yet.
- File information is read in the GUI thread.

## 6. Windows executables

`packaging/` builds `ReShape.exe` (GUI) and `reshape-cli.exe` (command line, `adapters`,
`--self-test`) with PyInstaller, in one folder. PyInstaller runs from a separate site folder,
so the Conda environment is not modified. The self-test of the built folder passed:
- imports;
- one job of each mode in the frozen worker process (Mode 3 19 s, Mode 2 31 s, Mode 1 18 s);
- the main window offscreen.

The folder is 1.2 GB, most of it Intel MKL. Only Windows x64 was built.
