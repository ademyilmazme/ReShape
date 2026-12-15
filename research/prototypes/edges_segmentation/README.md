# E2 / E3: edge classification and segmentation baseline

Prototype code, not production code. Units: millimetres. All numbers below come from
`run_e2.py` / `run_e3.py` (manifests `benchmarks/manifests/e2_edge_results.json` and
`e3_segmentation_results.json`; raw records in `data/benchmarks/experiments/edges_segmentation/`).

## Data and protocol

- Catalogue: 12 synthetic families x 8 parts = 96 parts (`rsbench.synth.generate_part`, same
  deterministic parts as `generate_synthetic.py --per-family 8`; STEP + gt.json for the medium
  variant are in `data/.../edges_segmentation/synthetic/`). Splits by `rsbench.manifest.split_of`:
  dev / val / test.
- Tessellation sweep (`catalogue.SETTINGS`, 14 settings, kernel tessellation, vertices on the exact
  surface): linear deflection 0.005 to 1.0 mm at 0.5 rad; angular 0.05 to 0.8 rad at 0.05 mm;
  relative deflection 0.0005, 0.002, 0.01 at 0.5 rad.
- Dedicated shallow-angle parts (exact OCC constructions, split `analysis`, never used for
  tuning): plane-plane kinks and kinks next to a tangent arc (R = 5 mm, 60 deg sweep), exterior
  angles 1, 2, 3, 5, 8, 12, 15, 20, 30, 45 deg, convex and concave, 60 parts.
- Ground truth per mesh edge (`gt_edges.py`): interior (both triangles from one face), sharp
  (B-Rep edge with measured C0), tangent (measured G1). The generator's measured continuity is
  used, not the kernel flag. Where several B-Rep edges join the same face pair with different
  continuity, the nearest sampled B-Rep edge decides.
- Tuning: only on dev (ranking) and val (choice among the three best on dev). Objective: macro
  mean over tessellation settings of sharp-vs-smooth F1 on a subset of 8 settings. Test parts are
  evaluated once with the selected parameters. Per-family tables on test have few parts per family
  (about 1 to 4) and are indicative only.

## Classifiers

(a) Single dihedral threshold: sharp iff the angle between the two triangle normals exceeds T.
No tangent class (tangent edges count as smooth). T swept over 17 values.

(b) Tessellation-aware (TA), `classifiers.classify_ta`. Rules as implemented (the docs give the
ideas, not the rules; every rule and constant is stated here):

- R0 flat: triangles joined by edges with dihedral <= `alpha_flat` form one facet (a facet is
  split again if a triangle deviates from its mean normal by more than `alpha_flat`). Edges inside
  a facet are interior.
- Creases: mesh edges between the same two facets form one crease (dihedral = length-weighted
  mean, sign convex/concave, direction by PCA, straightness).
- R1 strip links: two creases of one facet are linked if they are parallel within `beta`,
  straight, of the same sign, side by side (offset across the facet larger than along it) and the
  partner is unique per facet. A link whose facet width exceeds `width_ratio` times a neighbouring
  link is dropped (planes between strips). Links form chains (runs of generators).
- R2 runs: along a chain, consecutive creases with dihedrals within relative spread `rho` form a
  segment (value theta). A segment with at least 3 creases and theta <= `cap` is a smooth run
  (interior). A segment with 1 or 2 creases is a smooth run only if both neighbours are half-steps.
- R3 theta/2 tangent signature: a crease next to a run whose dihedral is theta/2 within
  `tang_rel * theta/2 + 0.3 deg`, with the same sign, is a tangent boundary (pattern
  theta/2, theta, ..., theta, theta/2). A run with one facet across (theta/2, theta/2) is
  geometrically a chamfer and is therefore labelled sharp (not resolvable).
- Gauss-map circle test: the facet normals of the run (and of the matched tangent ends) must lie
  in one plane within `gauss` degrees (only applied when at least 4 normals exist).
- R4 isotropic patches (sphere, torus, free-form): unresolved creases below `patch_cap` that share
  facets with at least `patch_k` creases form a patch; a crease is smooth if it is at most
  `kappa` times the cluster median.
- Everything else (isolated creases, runs failing the tests) is sharp. There is no separate
  fallback threshold. The estimate of the facet angle is local (per run), not global.

Tuned (dev/val): `rho`, `cap`, `kappa`, `patch_k`, `beta`, `width_ratio`, `alpha_flat`
(coordinate-wise sweeps, two rounds; levels in the manifest).

(c) Di Angelo SmI (`smi_vertices`): Eq. 4 per triangle of the h-ring with the paraboloid
zeta = a xi^2 + b xi psi + c psi^2 fitted by least squares to the h-ring vertices, k_i by Euler's
formula in the direction of the barycentre, SmI = mean over the ring. Deviation from the paper:
vertex normal = area-weighted mean of incident triangle normals (no medial quadric). An edge is
sharp iff both end vertices have SmI above the threshold and its triangles are not coplanar (SmI
is vertex based and has no tangent class). Threshold: tuned on dev/val per h, and the merit
function F (Eq. 6, weights 0.25 / 1 / 0.25 / -0.5; end-ridge, ridge, corner, band = 1, 2, 3, >3
non-smooth neighbours) maximised per mesh over 50 log-spaced thresholds ("merit" variants, no
tuning). h = 1, 2, 3.

(d) A combination was not built (optional in the brief).

## E2 results (test split unless stated; 19 test parts, 14 settings pooled)

Selected on dev/val: threshold 25 deg; TA `rho=0.4, kappa=32, patch_k=3, beta=20, width_ratio=1.25,
cap=45, alpha_flat=0.1`; SmI thresholds h1 0.02, h2 0.08, h3 0.3. Dev / val sharp-vs-smooth F1
(macro over 8 tuning settings): threshold 0.984 / 0.990, TA 0.994 / 0.979, SmI h1 0.793 / 0.802,
h2 0.693 / 0.634, h3 0.668 / 0.565, SmI merit 0.45 to 0.56.

| classifier | sharp P / R / F1 | tangent P / R / F1 | interior R |
|---|---|---|---|
| dihedral threshold 25 deg | 0.995 / 1.000 / 0.997 | n/a / 0 / 0 | 1.000 |
| tessellation-aware (tuned) | 0.992 / 1.000 / 0.996 | 0.105 / 0.078 / 0.090 | 0.996 |
| SmI h=1 (tuned) | 0.676 / 0.999 / 0.806 | n/a / 0 / 0 | 0.956 |
| SmI h=2 (tuned) | 0.539 / 0.984 / 0.697 | n/a / 0 / 0 | 0.923 |
| SmI h=3 (tuned) | 0.499 / 0.958 / 0.656 | n/a / 0 / 0 | 0.912 |
| SmI h=1..3, merit threshold | F1 0.575 / 0.572 / 0.573 | n/a | 0.95 to 0.97 |

Test confusion (rows GT interior, sharp, tangent): threshold `[[1765968, 744, 0], [73, 162745, 0],
[7876, 0, 0]]`; TA `[[1760130, 1366, 5216], [60, 162758, 0], [7262, 0, 614]]`. Full per-setting,
per-family, per-aspect and per-dihedral tables are in the manifest; `report_tables.py e2` prints them.

Findings.

1. On this catalogue a single dihedral threshold (25 deg) is as good as TA for sharp edges
   (F1 0.997 vs 0.996 on test; 0.985 to 1.000 for every setting). The reason is the catalogue,
   not the threshold: every true sharp edge has a dihedral >= 15 deg, and the largest smooth facet
   angle (p99 per setting) is 2 to 13.8 deg (OCC never reaches the 0.5 rad cap). The hypothesis
   that a single threshold fails (docs 03 section 7.2) is therefore not reproduced on
   OCC tessellations of these parts; it needs sharp angles below the facet angle, which only the
   dedicated shallow parts contain.
2. Shallow sharp edges (dedicated parts, recall >= 0.95 from the stated angle upwards, all 14
   settings): threshold 25 deg: smallest reliable plane-plane kink 30 deg (45 deg next to an arc at
   coarse settings). TA (tuned): plane-plane kinks down to 1 deg (the smallest tested) at every
   setting, but a kink next to a tangent arc only from 30 deg, because tuned R4 (`kappa=32`)
   absorbs unresolved creases into the neighbouring smooth patch. Dev/val contained no sharp edge
   below 15 deg, so the tuning could not penalise this. The untuned default constants
   (`tessellation_aware_default`, kappa 8) reach 15 deg next to an arc at some settings (fine angular
   deflection, very coarse linear) but cost precision (sharp P 0.980 vs 0.992, F1 0.990). SmI
   "reaches" 1 deg only because its precision is 0.5 (it flags many smooth edges).
   Inherent limit: a kink next to a faceted run of facet angle theta is locally indistinguishable
   from a run end when phi + theta/2 is within `rho` of theta.
3. The theta/2 tangent signature works only at coarse tessellation and for plane-to-fillet
   junctions: TA tangent recall 0.078 and precision 0.105 pooled; by setting recall 0.02 to 0.21.
   At fine settings theta/2 is below the 0.1 deg flat limit, so a tangent edge is
   indistinguishable from an interior edge; tangent edges between two curved faces (pocket
   fillets, cylinder-fillet) are inside a run and are missed. A tangent edge is a face boundary
   that no local rule separates reliably; it must be found by fitting (E3). Block fillets with all
   facets coarse are recovered exactly.
4. SmI (Di Angelo) is not usable as an edge classifier here: precision 0.50 to 0.68 at the best
   tuned threshold, and the merit-function threshold gives F1 0.57. As predicted in P15 it has no
   tangent class and is shape-sensitive on thin triangles (sharp FP rate grows with aspect ratio:
   aspect >= 10 has 57654 sharp false alarms in 305238 smooth edges for h=2, against 448 for the
   threshold). The vertex-normal simplification (no medial quadric) may lower its score.
5. Triangle aspect ratio: false sharp calls of the threshold and TA grow with aspect (aspect >= 10:
   0.15 % and 0.24 % of smooth edges), still small.
6. Facets across fillets 1 to 5: not populated. The kernel gives at least 4 facets across the 90
   deg fillets of the catalogue and 6 or more in the 14 settings (bins 1 to 5 are empty in all
   tables). Fillets with 1 to 3 facets (Q8) were not tested; by construction a 1-facet fillet is a
   chamfer for TA.
7. Q4 (welding tolerance): not addressed; kernel meshes have exactly shared vertices.

Q1 status: answered only partly. Provisional: on exact CAD-kernel tessellations of this synthetic
catalogue a tessellation-aware classifier separates sharp from smooth with F1 0.996 and finds
shallow plane-plane kinks down to 1 deg, but it does not beat a single threshold on sharp edges,
fails for shallow kinks next to arcs, and its tangent class is weak (F1 0.09). The claim "tangent
edges are identified by the theta/2 signature" is not validated. Q19 input (provisional): a sharp
edge between two planes is separable down to 1 deg at all tessellations; next to a curved face
a sharp angle is reliable only above about 30 deg for the tuned TA and 30 to 45 deg for a threshold;
below about 15 deg (default TA) it is not reliable at any setting. Intersection of fitted surfaces
should therefore be used for shallow edges (resolved by fitting, as docs 03 section 7.3 state).

## E3 results (`run_e3.py`)

Method (`segment.py`, `fits.py`): cut edges, smooth groups = components over uncut edges; each
group tries the simplest of plane, sphere, cylinder, cone, torus (parameter-count order) whose
maximum vertex distance is <= tau (engineering tier, 0.010 mm, from `rsbench.tolerances`; the floor
for float64 data is far below it) and whose triangles pass the facet-consistency rule of docs 02
section 9.3. Fits: SVD plane; algebraic sphere; cylinder from the Gauss-map axis plus circle fit;
cone from a Gauss-map axis and the facet planes' apex; torus from the Pluecker axis of the vertex
normal lines; cylinder, cone and torus refined by Levenberg-Marquardt on the exact distance (on
at most 300 sampled vertices for big regions, residual then evaluated on all). A group that no type
fits is split by seeded region growing (4 seeds of >= 20 triangles, growth while all vertices are
within tau, refit, 30 s limit per mesh), same-type neighbours are merged if a joint fit passes,
leftovers are `freeform`. Metrics: `rsbench.metrics.segmentation` (optimal matching).
Settings: linear 0.05 and 1.0 mm at 0.5 rad (the 14-setting sweep was too slow, an earlier
four-setting run was aborted after 23 min); partitions: oracle (true sharp + tangent edges),
best E2 classifier by val F1 (the dihedral threshold, cuts sharp only), TA with sharp + tangent
cuts, and the threshold again as a check. Not tuned.

| test, pooled (42 meshes, 494 faces) | accuracy | IoU | extra segs | merged faces | boundary P / R | type acc | timeouts |
|---|---|---|---|---|---|---|---|
| oracle partition | 0.983 | 0.986 | 110 | 0 | 0.921 / 1.000 | 0.725 | 9 |
| threshold (best E2) | 0.903 | 0.855 | 116 | 97 | 0.897 / 0.919 | 0.654 | 9 |
| TA, sharp + tangent cuts | 0.934 | 0.883 | 217 | 71 | 0.826 / 0.962 | 0.654 | 9 |

Dev (128 meshes): oracle 0.971, threshold 0.912, TA 0.942; val (22 meshes): 0.966, 0.837, 0.904.

Findings.

- Classification errors cost about 8 points of accuracy (oracle 0.983 vs 0.903): merged faces
  (97, tangent faces and missed shallow edges) are caused by the partition, not the fitting. TA
  with tangent cuts merges fewer faces (71) but fragments more (217 extra segments).
- Fitting errors dominate the type results: oracle type accuracy is only 0.725. Causes (confusion
  matrix in the manifest): free-form GT faces (B-spline, aerofoil, revolution) are fragmented
  into many small planar or cylindrical patches (the 110 extra segments and 9 timeouts);
  strips of two vertex rows (cones, cylinders) fit a sphere exactly, so the parameter-count order
  picks sphere (12 cylinder and 17 cone faces called sphere); large flat faces are called
  `freeform` where a timeout truncated growth (68 planes).
- Ablations (test, settings 0.05 only): alternative order (plane, cylinder, cone, sphere, torus)
  raises oracle type accuracy 0.704 to 0.749; disabling the facet check lowers it to 0.462
  (the check is essential); tau 0.001 mm gives 0.989 / 0.696, tau 0.05 mm 0.975 / 0.680 (accuracy /
  type accuracy, oracle); with the classifier partition tau 0.001 gives 0.913 vs 0.872.
- Q6 (model selection under systematic residuals): tolerance acceptance with exact vertices plus
  the facet rule works when the face is large; it is not sharp for narrow bands, where sag and
  tolerance cannot separate sphere from cylinder or cone. No information criterion was tested.
- Provisional: these numbers come from 2 settings, a 30 s growth limit and 21 test parts; the
  per-family table is in the manifest (`report_tables.py e3`).
- ABC: skipped. The feature files give labels as vertex indices into the OBJ meshes; the subset
  contains only STL (`stl2`), STEP, feat, ofs, so no per-triangle labels exist.

## Validated vs provisional

Validated (exact ground truth, test split, reproducible): the threshold and TA results for sharp
edges on OCC tessellations of this catalogue; plane-plane kinks detected from 1 deg by TA;
SmI precision problem; facet-consistency rule needed in model selection; oracle partition is
about 8 accuracy points better than any classified partition in this baseline.
Provisional: tangent detection (weak, tuned on a catalogue with little tangent signal), kinks next
to arcs (not in tuning data), every statement about free-form faces, E3 type accuracies (time
limit, two settings), conclusions about Q1 beyond the synthetic OCC catalogue (no ABC or scanned
meshes), SmI conclusions (simplified vertex normal).

## Run

    python research/prototypes/edges_segmentation/run_e2.py [--reuse-tuning]   # about 9 min
    python research/prototypes/edges_segmentation/run_e3.py                    # about 24 min
    python -m pytest -q tests/benchmarks/test_edges_prototypes.py

Runtime note: E3 took 24 min (above the 20 min guideline; primary 19 min).
