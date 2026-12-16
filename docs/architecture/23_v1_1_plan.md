# 23 — Plan after 1.0.0 (toward 1.1)

Date: 2026-12-16. Release 1.0.0 is the working baseline. This plan orders the open
limitations of reports 21 and 22 by their effect on users. All phases are approved in advance.

## Evidence used

- **Mode 3 on real FE fields** (report 21): 6 of 32 SimJEB runs succeed at 0.10 mm.
  - S4 undecided blocks 13 of 27 dev runs. In 8 of them, S4 is the only failing check.
  - The undecided pairs are adjacent pairs ("far samples closer than the clear margin")
    and within-face Lipschitz estimates (up to 1e13 on degenerate parametrisations). They
    are artefacts of the estimate, not observed contacts.
  - 5 runs time out at 600 s. The median run takes 328 s.
  - Per run, `export` takes up to 170 s: the STEP round trip repeats S4 for 30–60 s. The
    `deviation` stage takes 50–110 s and strict validation 50–140 s.
- **Mode 1** (report 22): freeform regions stay faceted (R1). Three of 22 analytic solids
  lose an edge in the STEP round trip. One analytic solid is wrong.
- **Mode 2**: tangential motion is assumed, coarse STL facets bias the result, and only
  noise-free synthetic STLs were tested.
- **Adapters**: NX gets a dumb imported body. No feature tree is created.
- **GUI**: a form with tabs, not a viewer-centric engineering application.
- **Packaging**: no frozen executable.

## Order of work

| # | Work | Measure of done |
|---|---|---|
| 1 | Mode 3: decide S4's undecided pairs and faces with an exact local kernel check (result pair against reference pair); stop repeating S4 after a geometry-preserving round trip; profile and cut the `deviation`, `export` and validation time | real success at 0.10 mm and 0.05 mm on dev+val up; median time down; no verdict upgraded without an exact basis |
| 2 | Mode 1: freeform regions fitted as B-spline faces bounded by the shared edges (R2 with freeform faces instead of the R1 faceted fallback); find and fix the root cause of the edge lost in the STEP round trip | aerofoil and bspline families give analytic+freeform solids within the target; round-trip failures gone |
| 3 | Parametric reconstruction: base features (extrude or revolve profile) plus holes, circular patterns and fillets as an ordered feature history; the NX Open journal builds it as native, editable NX features | NX 2506 builds the history; the body matches the ReShape solid; a fallback to the imported body is reported |
| 4 | GUI redesign in the TurboDisc visual language: project tree and properties on the left, a large OCC viewer on the right, a compact toolbar, a collapsible message and progress panel; overlay, transparency, edges, deviation contours, standard views | rendered screenshots of the representative workflows; responsive during runs; cancel works |
| 5 | Mode 2: correspondence robust to coarse facets (facet-aware floor, normal and edge-feature agreement), tangential estimate anchored on sharp edges | coarse-STL family added to the synthetic benchmark; no regression |
| 6 | Robustness: every background process tracked, bounded and cleaned up; actionable messages | tests; process check at every milestone |
| 7 | Windows executable (PyInstaller in a separate build folder; the Conda environment is not modified) with a self-test | the executable runs the GUI and one job of each mode on a clean start |

Items 2, 3 and 4 run in parallel in separate worktrees (disjoint write scopes). Item 1 runs in
the main checkout. Benchmarks run on a shared machine (the FE jobs of another project use 8 of 12
cores), so wall times are reported as measured there.

## Status labels kept apart

Every result reports three things separately:
- **valid solid**: S1–S3, closure;
- **geometrically accurate**: the tier's accuracy and S4/S6;
- **verified parametric model**: R3 replay within the target; for the NX history, the native
  body compared with the ReShape solid.
