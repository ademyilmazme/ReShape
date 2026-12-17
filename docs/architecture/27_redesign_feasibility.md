# 27. Reconstruction redesign: feasibility experiments (Phases 0, 1, 2a, 2b, topology)

Status: experiments done against the tagged baseline `v1.3.0`; Phase 1 (mixed solids) is in
production; the partition, the arrangement assembly and the topology stage are prototypes.
All numbers below are from `benchmarks/manifests/redesign/` (rows) and reproduce with the
commands at the end. Runtimes were measured with 10–16 benchmark processes sharing 12 cores:
compare them only within one table (report 26 has unloaded NASA timings).

## 1. Phase 0: benchmark with ground truth (114 cases)

`benchmarks/scripts/select_redesign_cases.py` fixes the case list
(`benchmarks/manifests/redesign_cases.json`); `rsbench/redesign/cases.py` builds every case as
Mode 1 reads it (binary STL written and read back) with the ground-truth face of every triangle:

| group | cases | mesh | ground truth |
|---|---|---|---|
| synthetic | 12 families x fine / coarse / noisy | kernel tessellation | generator B-Rep |
| ABC | 16 parts x fine / coarse (dev split, 6–81 faces) | kernel tessellation of the STEP | STEP faces |
| Fusion 360 | 16 parts x fine / coarse (dev split, 6–75 faces) | kernel tessellation of the STEP | STEP faces |
| SimJEB | 6 FE surface meshes (uniform elements, 100k triangles) | as published | STEP faces by projection (p99 0.14 mm) |
| NASA EEE | 4 geometries x coarse / medium | as published (report 26) | the reference CAD |

Metrics (`rsbench/redesign/summary.py`): segmentation accuracy and IoU, extra / merged faces,
boundary precision and recall by length (exact and within one vertex ring), surface-type
accuracy, regions per face; for Mode 1: level, status, the `cad_reconstruction` verdict,
F/E/V against the ground truth, BRepCheck validity of the STEP round trip, continuity, the
true two-sided distance to the ground-truth B-Rep, wall time and peak working set.
Baseline rows: `v130_seg.jsonl`, `v130_mode1.jsonl` (run from a `git archive v1.3.0` export).

**1.3.0 baseline.** Segmentation accuracy: synthetic 0.989 / 0.992 / 0.986 (coarse / fine /
noisy), ABC 0.960 / 0.910, Fusion 0.914 / 0.944, NASA 0.943 / 0.858 (1404 and 488 extra
segments), SimJEB FE 0.617 (4599 extra segments, 8.6 GB peak memory). Complete CAD (every
face fitted) from Mode 1: synthetic 8 / 11 / 10 of 12, ABC 6 / 6 of 16, Fusion 7 / 10 of 16,
NASA 0 of 8, SimJEB FE 0 of 6 (5 time out at 900 s).

## 2. Topology stage (prototype in production code: `recon/topology.py`)

Evidence per mesh edge (tessellation-aware classifier with crease confirmation, soft dihedral
otherwise), feature chains between junctions, gap closure of crease chains by cheapest paths
over uncut edges, dangling chains pruned into open features, regions between closed chains.
Experiment `exp_topology.py` (`topo_t3.jsonl`), means per group, 1.3 cut -> topology stage:

| group | precision | recall C0 | recall G1 | regions / face | C0 leaky area |
|---|---|---|---|---|---|
| ABC fine | 0.997 -> 1.000 | 0.992 -> 0.988 | 0.953 -> 0.820 | 0.92 -> 0.92 | 0.035 -> 0.035 |
| Fusion fine | 0.998 -> 0.999 | 0.991 -> 0.980 | 0.974 -> 0.889 | 1.08 -> 1.13 | 0.097 -> 0.097 |
| NASA coarse | 0.479 -> 0.590 | 0.999 -> 0.998 | 0.973 -> 0.901 | 35.9 -> 40.9 | 0.087 -> 0.063 |
| NASA medium | 0.544 -> 0.780 | 0.992 -> 0.988 | 0.813 -> 0.783 | 2.9 -> 15.7 | 0.050 -> 0.049 |
| SimJEB FE | 0.879 -> 0.873 | 0.970 -> 0.957 | 0.757 -> 0.607 | 2.2 -> 2.7 | 0.313 -> 0.223 |
| synthetic noisy | 0.977 -> 0.989 | 1.000 -> 1.000 | 1.000 -> 1.000 | 1.34 -> 1.53 | 0 -> 0 |

Findings:
* **The feature angle alone is not sufficient** (HyperMesh "Simple"): at 30 degrees the G1
  recall is 0.66–0.75 on ABC / Fusion and 0.17 on the FE meshes (`topo_t0.jsonl`).
* **Leaks are not gaps.** On ABC part 00000302 the missed boundaries are runs of 10–20 edges
  of tangent edges with dihedral angles of 2–9 degrees, below the smooth facet angles of the
  same part (up to 24 degrees); the missed C0 edges are creases of 0.7–3 degrees. No edge
  test separates them: fitting must (Section 4). Closing gaps lowers C0 leakage only where
  creases really have gaps (FE: 0.31 -> 0.22).
* Chains, junctions and pruning give a clean feature graph and higher precision (NASA medium
  0.54 -> 0.78); closure still over-cuts the NASA medium meshes (2.9 -> 15.7 regions per face).

## 3. Phase 2a: B-Rep assembly from a surface arrangement (`rsbench/redesign/arrangement.py`)

Same input for both methods: the ground-truth regions with the surfaces ReShape fits to them
(cases with a region no analytic type fits are left out: 83 of 108 assembled). Arrangement:
blends (cylinder / torus / sphere regions tangent to two primary neighbours) set aside, the
primary surfaces extended over the mesh box and intersected (`BOPAlgo_MakerVolume`), cells
kept by a ray-parity inside test against the mesh, the boundary of the kept cells unified,
blends rebuilt as fillets (`BRepFilletAPI_MakeFillet`) with the fitted radius.
Rows `exp2a_a2.jsonl`:

| | 1.3 (labels) | arrangement |
|---|---|---|
| valid closed solid | 64 / 83 | 72 / 83 |
| ... and within 0.05 mm of the true part ("correct") | 61 | 54 |
| face and vertex counts equal to the true part | 36 | 46 |
| median true error, ABC fine / coarse | 9.9e-5 / 3.2e-4 mm | 3.6e-6 / 2.4e-6 mm |
| median / max assembly time | 0.34 / 7.4 s | 0.55 / 134 s |

Findings: where it applies, topology from the surfaces is exact (G1 edges exactly tangent,
edges the true intersections) and it builds parts the label assembly cannot ("area is not the
region's" on 3 Fusion parts with perfect labels). It loses on (a) blends: 63 fillet plans find
no edge (the two tangent neighbours do not meet in the primary solid, or a blend chain), and
(b) revolved parts with cones and tori (disk: 281 cells, a wrong selection). Both are
implementation problems (blend graph, cell classification); none is a limit of the method.

## 4. Phase 2b: global fit-driven partition (`rsbench/redesign/partition.py`)

Energy over a labelling of the triangles with candidate surfaces and an outlier label:
truncated squared vertex / facet residuals over sigma = tau / 2, a Potts term weighted by the
topology evidence (lambda 8; a crease costs a tenth), BIC label costs (k ln n per surface;
3 per pole for B-splines), outlier cost 32 per triangle. Minimised PEARL-style: proposals from
topology regions and from patches grown from farthest-point seeds (blocked by evidence),
whole-region B-spline and closed-tube proposals, alpha-expansion (min cut, SciPy), label
removal, refit, re-proposal where triangles are unexplained; deadline 400 s.
Rows `p1_seg.jsonl` (cases both methods completed):

| group | n | accuracy 1.3 -> partition | extra segments | merged faces | median / max s |
|---|---|---|---|---|---|
| ABC coarse | 16 | 0.960 -> 0.962 | 41 -> 27 | 74 -> 91 | 3.2 -> 2.0 / 58 -> 293 |
| ABC fine | 16 | 0.910 -> 0.937 | 70 -> 98 | 118 -> 91 | 3.9 -> 3.4 / 121 -> 465 |
| Fusion coarse | 16 | 0.914 -> 0.909 | 2 -> 1 | 68 -> 71 | 0.7 -> 0.2 / 20 -> 38 |
| Fusion fine | 16 | 0.944 -> 0.949 | 12 -> 95 | 48 -> 38 | 0.8 -> 0.2 / 112 -> 412 |
| synthetic coarse | 12 | 0.989 -> 0.978 | 13 -> 31 | 6 -> 6 | 1.7 -> 0.6 / 9 -> 130 |
| synthetic fine | 12 | 0.992 -> 0.958 | 0 -> 39 | 6 -> 6 | 0.9 -> 0.7 / 17 -> 98 |
| synthetic noisy | 12 | 0.986 -> 0.943 | 0 -> 0 | 16 -> 34 | 2.8 -> 12.8 / 34 -> 76 |
| NASA coarse | 3 | 0.948 -> 0.393 | 1061 -> 368 | 122 -> 257 | 162 -> 110 / 179 -> 419 |
| HPT vane 1 medium | 1 | 1.000 -> 1.000 | 2 -> 0 | 0 -> 0 | 154 -> 76 |
| SimJEB FE (205) | 1 | 0.670 -> 0.803 | 23 -> 6 | 65 -> 42 | 122 -> 344 |

Not completed by the partition within 600 s: 4 SimJEB FE meshes, the combustor medium.
Peak memory: 2.4 GB (SimJEB 205) against 8.6 GB for the 1.3 segmentation.

Findings: one objective replaces the split / merge / refine / absorb thresholds and does what
the greedy chain cannot (FE mesh: 23 -> 6 extra segments, type accuracy 0.48 -> 0.78; the
vane medium as one closed B-spline and two planes in 76 s). The prototype loses where its
proposals do not cover the part: a facet-consistent fit is not found on coarse or noisy facets
(noisy fillets, a coarse sphere / torus) or a freeform region gets no B-spline (fine aerofoil,
NASA coarse), and those triangles fall to the outlier label in fragments. Its runtime has long
tails (B-spline proposals, SciPy min cuts in Python loops). Two mistakes of the first energy
were fixed by the model, not by tuning: area weights (a fillet of small facets was cheaper
unexplained) and a boundary cost of 1 (a freeform face tiled by 86 cylinders cost less than
one B-spline).

After the run, two follow-ups on single cases (not yet in `p1_seg.jsonl`): denser seeds (one
per 12 triangles, coverage by grown patch) fix the proposal coverage (block_fillets noisy
0.601 -> 0.992, Fusion 128996 coarse 0.828 -> 1.000). They expose the **analytic / freeform
ambiguity**: a freeform surface is tiled within tolerance by local cylinders and tori, and a
chain of true analytic faces joined by tangent edges is held within tolerance by one B-spline.
Offering a freeform surface only where no analytic proposal explains the mesh fixes ABC 1913
(0.79 -> 1.000) and breaks the aerofoil (0.59 -> 0.27), the vane (1.0 -> 0.17) and
bspline_solid; offering both lets the energy choose and it chooses the B-spline on ABC 1913.
Neither label costs nor a Potts boundary cost can separate the two: the discriminator is the
curvature across the boundary (distinct CAD faces meet with a curvature jump, a tiling of one
smooth surface meets G2-continuously), i.e. a boundary cost that depends on the two surfaces.
That term is not a metric, so it needs a merge / fusion move rather than alpha-expansion: the
main research item of the partition (Section 8).

## 5. Phase 1: mixed solids and per-region degradation (production)

`kernel.build.analytic_solid` takes regions without a fit as facets (`kernel/facets.py`):
their vertices on a fitted neighbour are moved onto its surface, the border is a polyline
shared by the fitted face and the facets (no tolerance sewing between them). Mode 1 builds
such a mixed solid instead of the faceted fallback; a region whose face cannot be built is
demoted to facets and the assembly retried (at most 8). The result is level `mixed`, issue
`BREP.PARTIAL_RECONSTRUCTION`, verdict `cad_reconstruction: partial` (`complete` / `none`
otherwise): a partial result is never reported as a complete CAD model. Checks are unchanged
(mesh distance, volume, S1–S5, round trip). Results: Section 7.

## 6. Fundamental limits and implementation problems (evidence)

Fundamental (no algorithm removes them): tangent and very shallow boundaries carry no edge
evidence in a tessellation (Section 2) and can only be found by competing fits; the model
choice between an exact primitive and a freeform surface needs a prior (made explicit as
BIC costs); exact G1 edges cannot come from intersecting fitted surfaces (they are built as
blends, Section 3).
Implementation (fixable, with the evidence above): greedy segmentation and its thresholds
(replaced by one energy); label-derived topology and fragile face construction (arrangement
builds what labels cannot); proposal coverage on coarse / noisy facets; blend chains; cell
selection on revolved parts; runtime of Python-level min cuts and fits.

## 7. Phase 1 results

Mode 1 on the 100 synthetic, ABC and Fusion cases (`ph1_mode1.jsonl`; the cases rerun after
the bound change in `ph1b_mode1.jsonl`), against `v130_mode1.jsonl`:

* levels: 53 analytic and 5 analytic + freeform unchanged; 15 faceted results became mixed
  solids, 27 stay faceted; no result lost a level;
* the mixed solids are valid; 9 of 15 within 0.002 mm of the true part with 24–31 faces where
  the part has 22–25 (one or two faceted pieces), others keep large faceted areas
  (115–3011 faces); all carry `cad_reconstruction: partial`;
* status: success 42 -> 44, failed 3 -> 5. A first version accepted mixed solids with the
  analytic solid's facet allowance and turned five faceted results (inconclusive) into failed
  ones (0.13–0.44 mm from the true part); without the allowance they stay faceted. Still open:
  ABC 00002556 fine (a mixed solid within the mesh bound, 0.18 mm from the true part: the
  pipeline should fall back to the faceted solid when a mixed solid fails its accuracy
  verdict) and synth bracket fine, the same solid as 1.3 (true error 0.020 mm in both) whose
  accuracy verdict changed under the benchmark load: the deviation measurement varies between
  runs and needs a look.

The per-region degradation (demoting a region whose face fails) is in, with a cap of 8;
per-region time budgets belong to the partition, which is an anytime method (every iteration
leaves a valid labelling), rather than to the 1.3 segmentation's global deadline.

## 8. Revised roadmap (evidence-based)

Effort in execution hours of the AI-assisted workflow (implementation, targeted tests and
case runs; a full benchmark is 2–4 h of wall time and overlaps other work). Research items
have the wider ranges; each ends with a go / no-go on the benchmark above.

| step | kind | hours | needs | acceptance |
|---|---|---|---|---|
| R1 partition: surface-dependent boundary cost (curvature continuity) with merge / fusion moves | research | 12–20 | – | ABC 1913, aerofoil fine, vane medium, bspline_solid correct; no group below 1.3 |
| R2 partition speed: superfacets + local expansions, fit cache, compiled min cut | research -> production | 10–18 | R1 | every case within 300 s, max <= 3 x median, FE <= 2.5 GB |
| R3 partition in production: Mode 1 = topology + partition; segment / regions / absorb and their thresholds removed | production | 10–15 | R1, R2 | accuracy >= 1.3 - 0.005 on every group; FE and NASA >= 1.3 + 0.1 |
| R4 hybrid assembly: arrangement for analytic clusters, the label assembly for freeform / mixed, a blend graph (chains, vertex blends), winding-number cell selection | research -> production | 20–30 | parallel to R1 (ground-truth labels) | correct on >= 66 / 83 assemblies (the union of both today), exact F/V >= 46 |
| R5 freeform: blades by sections (trailing-edge corner per section, loft), multi-patch G1 network | research -> production | 15–25 | R3 | NASA vanes complete at medium and coarse within 0.05 / 0.1 mm |
| R6 feature history to NX: sketches, extrudes, revolves, holes, fillets, patterns, Through Curves from R4's construction | production | 15–25 | R4 | >= 80 % of prismatic parts editable in NX 2506; imported B-Rep and native features reported apart |
| R7 Mode 3: S4 decidability (SimJEB 515), timeouts | production | 10–20 | parallel | dev + val success at 0.05 mm from 16 % to >= 40 % |

Critical path R1 -> R2 -> R3 -> R5 with R4 -> R6 beside it: about 70–110 h; all steps about
100–155 h. Open decision: GPL libraries (CGAL bindings, PyMaxflow, pymeshlab on conda-forge are
GPL-3; Open3D is MIT) would make the distributed executable GPL; R2 plans a permissive route
(SciPy on a smaller graph, or our own compiled min cut) unless that changes.

## Reproduction

    python benchmarks/scripts/select_redesign_cases.py
    RESHAPE_BENCH_SRC=<git archive v1.3.0>/src python benchmarks/scripts/run_redesign_bench.py --job seg --tag v130
    RESHAPE_BENCH_SRC=<git archive v1.3.0>/src python benchmarks/scripts/run_redesign_bench.py --job mode1 --tag v130
    python benchmarks/scripts/run_redesign_bench.py --job seg --tag p1 --method partition
    python benchmarks/scripts/run_redesign_bench.py --job mode1 --tag ph1 --filter synth,step
    python benchmarks/scripts/exp_topology.py --tag t3
    python benchmarks/scripts/exp_2a_assembly.py --tag a2 --filter synth,step
    python benchmarks/scripts/compare_redesign.py --job seg --base v130 --new p1
