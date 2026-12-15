# 18 — Dataset audit (experiment E1)

Scope: what the five local datasets contain, what was measured on them, which ground truth
they give for which reconstruction mode and intent, and how the benchmark subsets were
chosen. Plan: [12 §2 and §8 (E1)](12_benchmark_and_validation_strategy.md).

Everything below was measured by `benchmarks/scripts/audit_datasets.py` (numbers are in
`benchmarks/manifests/dataset_audit.json`; per-model records are in the Git-ignored
`data/benchmarks/audit/`). Subsets are built by `benchmarks/scripts/build_subsets.py`; their
manifests are `benchmarks/manifests/subset_<name>.json`. Units: millimetres unless stated.
"Validated" means measured here; "inferred" and "not verified" are marked as such.

## 1. Summary of E1

| Question | Answer | Basis |
|---|---|---|
| **Q2**: do exporters other than OpenCascade put mesh vertices on the exact surface? | **Yes, in all three CAD-derived mesh sources tested, to within numerical precision of the stored coordinates; the mesh surface between vertices is not on the CAD surface.** ABC `stl2` (Onshape pipeline): sampled vertex-to-B-Rep distance, per-model maximum, median 2.0×10⁻⁶ mm, 57 of 60 models below 10⁻³ mm, worst 0.045 mm (a 16-face model). SimJEB OBJ (Gmsh): median of per-model maxima 1.4×10⁻³ mm, worst 0.079 mm (40 models, 200 vertices each). Fusion 360 segmentation meshes: median 3.9×10⁻⁷ mm, worst 0.52 mm (150 parts, 100 vertices each). Triangle centroids deviate much more (chord error): ABC median of maxima 1.4×10⁻³ mm, worst 1.0 mm; SimJEB 0.054–0.26 mm. Commercial exporters (NX, CATIA) were **not** tested. | §3.1, §4.1, §5.2 |
| **Q3**: is vertex order preserved between mesh and field data? | **SimJEB: yes for all 381 models, by row, not by node id.** OBJ vertex *i* equals CSV row *i*, maximum coordinate difference 5.07×10⁻⁴ mm in every model (rounding of the stored values), no model above 10⁻³ mm, no missing file, all 381 OBJ faces use only surface nodes. Two models (123, 388) have gaps in the CSV `id` column inside the surface-node block, so `id − 1` is **not** a valid index there. This tests mesh-versus-result order of one solver pipeline only; undeformed-versus-deformed exporter order (the actual Q3) is not testable with SimJEB. | §4 |
| **Q35**: what is in ABC chunk 0000? | 10,000 models. `step`: STEP AP214 per model (declared SI metre, read by OpenCascade as mm-scale values). `stl2`: **binary STL in metres** (header zero-filled), not the mesh that the `feat` indices refer to. `feat`: YAML with `surfaces` and `curves` (type, analytic parameters, `face_indices`, `vert_indices`, `vert_parameters`) for 7,168 models, **indexing a finer mesh that is not in the downloaded archives** (inferred to be the ABC `obj` mesh). `ofs`: Onshape FeatureScript feature tree (parametric history) for 9,852 models. STL is watertight for 79 % of the 300 sampled models. **No per-triangle face labels exist for `stl2`.** | §3 |

Consequences for the benchmark:

1. ABC `stl2` is usable as a Mode 1 input with the STEP as geometric ground truth (exact
   evaluation against the B-Rep), but triangle-to-face labels must be derived from the STEP
   (project triangles to faces, or re-tessellate), they are not given.
2. The ABC `feat` surfaces equal the STEP faces (299 of 300 models by count, 285 of 300 by
   count per type), so they are usable as per-face type and parameter labels attached to the
   STEP face set. The correspondence of their order to the OpenCascade face order was **not**
   tested.
3. SimJEB supports Modes 2 and 3 as planned; its CAD faces carry no labels.

## 2. Inventory

| Dataset | Archive | Members | Notes |
|---|---|---|---|
| ABC 0000 | `step` | 10,000 (13.7 GB unpacked) | `<id8>/<id8>_<hash24>_step_<part>.step` |
| | `stl2` | 10,000 (43.1 GB) | `..._trimesh_<part>.stl` |
| | `feat` | 7,168 (23.6 GB) | `..._features_<part>.yml` |
| | `ofs` | 9,852 (2.5 GB) | `..._featurescript_<part>.yml` |
| Fusion 360 | `r1.0.1` | 8,625 designs: json, obj, step, smt, png (27,958 each; 19,333 are intermediate timeline steps) | `<project>_<hash>_<component>` |
| | `r1.0.1_extrude_tools` | 19,333 tool bodies (obj, smt, step) | not inspected further |
| | `r1.0.1_regraph_05` | 11,644 graph JSON (5,108 sequence files) | not inspected further |
| | `s2.0.1` | 35,680 parts: B-Rep step/smt/seg, timeline JSON, mesh obj/seg/fidx, point cloud xyz/seg/fidx; `train_test.json` (30,314 / 5,366), `segment_names.json` | |
| | `s2.0.1_extended_step` | 42,912 parts: stp, seg, JSON only (35,680 are the `s2.0.1` parts) | extra 7,232 parts not inspected |
| SimJEB | 8 zips | 381 models: stp, obj, vtk, fem, csv (+ README, metadata CSV) | ids 0–634 with gaps |
| Fit4CAD | folder | 225 clouds × 4 files (points, implicit, parametric, primitives) | 190 train, 35 test |
| Thingi10K | `tar.gz` | 10,000 meshes in `raw_meshes/` + README: 9,956 STL (37.5 GB), 42 OBJ (1.3 GB), 1 OFF, 1 PLY | no metadata files, no per-object licences |

Each ABC model number appears exactly once in each archive; the stem
`<id>_<hash>_<part>` is the join key (7,096 models are in all four archives).

## 3. ABC chunk 0000

Audited on the 300-model subset (§7). Source: `benchmarks/manifests/dataset_audit.json`, key `abc`.

### 3.1 Formats, units, correspondence

| Item | Finding |
|---|---|
| STEP | AP214, declared length unit SI metre in all 300 files. OpenCascade returns coordinates 1000× the raw `stl2` numbers, i.e. mm-scale values. Valid per `BRepCheck`: 298 of 300. Faces per model: min 3, median 59, p95 717, max 2,318. |
| STEP surface types (300 models) | plane 23,485; cylinder 16,102; torus 4,128; bspline 3,584; sphere 1,498; cone 1,490; extrusion 1,067; offset 44; revolution 27 |
| `stl2` | binary STL in **metres** (bounding-box diagonal ratio to the STEP is 1.0 after ×1000; quantiles min 0.38, median 1.0000, p95 1.0000, max 2.34, 4 models outside ±1 %). Header zero-filled, generator not stated (file names say `trimesh`). Triangles 12 – 991,978 (median 20,978). |
| `stl2` quality | watertight (every welded edge shared by exactly 2 triangles) 237 of 300; 59 models have non-manifold edges (median 932 such edges); 5 have boundary edges; no degenerate triangles. Signed mesh volume over STEP volume: 288 of 300 within 1 %, 12 outside (range 0.15 – 38.6). |
| vertices on STEP surfaces | exact extrema (`BRepExtrema_DistShapeShape`, no sampling or tessellation) for 100 evenly spaced welded vertices of 60 models (every 5th): per-model maximum: median 2.0×10⁻⁶ mm, p95 2.9×10⁻⁴ mm, max 0.045 mm (model 00000420); 57 of 60 below 10⁻³ mm; maximum relative to the bounding-box diagonal 1.6×10⁻³. |
| triangle centroids to STEP | same 60 models, 100 centroids: per-model maximum median 1.4×10⁻³ mm, p95 0.040 mm, max 1.0 mm (this is the tessellation chord error of the supplied mesh) |
| `feat` | YAML (no PyYAML here: parsed with `rsbench.datasets.miniyaml`, 300 of 300 parsed). Top-level keys `curves`, `surfaces`. Surface types over 300 models: Plane 23,485; Cylinder 16,102; Torus 4,128; BSpline 3,584; Sphere 1,499; Cone 1,490; Extrusion 1,067; Revolution 27; Other 44. Curve types: Line 60,154; Circle 41,754; BSpline 22,065; Ellipse 2,931. Per surface: analytic parameters (plane `coefficients` a,b,c,d with ax+by+cz+d=0, `location`, axes; radius, apex, ... for quadrics; poles and knots for BSpline), `face_indices`, `vert_indices`, `vert_parameters`. Curves carry `sharp` flags and `vert_indices`. Coordinates are in mm (checked against the STL on one model only). |
| `feat` versus STEP | number of surfaces equals number of STEP faces in 299 of 300 models (one model 450 vs 449); per-type counts equal in 285 of 300 |
| `ofs` | Onshape FeatureScript feature tree (YAML), present for 299 of 300; contains parameter expressions with units (e.g. `depth` `30 mm`). Feature types over 300 models: newSketch 1,885; extrude 1,856; fillet 695; booleanBodies 229; cPlane 228; revolve 168; chamfer 156; mirror 115; others fewer. No face mapping was found (not exhaustively checked). |

### 3.2 Which mesh do the `feat` indices refer to?

| Test (300 models) | Result |
|---|---|
| number of labelled faces (`sum len(face_indices)`) equals number of `stl2` triangles | **0 of 300**; ratio quantiles min 0.027, median 2.6, p95 593, max 8,894 |
| maximum `vert_indices` + 1 over welded `stl2` vertices | quantiles min 0.027, median 2.6, p95 505, max 9,597 |
| `face_indices` all smaller than the `stl2` triangle count | 91 of 300 (so an out-of-range test alone does not exclude `stl2`) |
| for those, planarity of the triangles that the plane entries label, if the indices were `stl2` triangles | maximum point-to-plane residual per model: min 0.28 mm, median 69 mm, **none below 0.01 mm** |

Conclusion (validated): the `feat` indices do **not** refer to the `stl2` meshes; they index
a different, mostly finer mesh. That it is the ABC `obj` mesh (a separate archive that was
not downloaded) is an inference from the dataset layout; it was not checked.

## 4. SimJEB

Full checks: all 381 models (streamed from the zips). Source: `dataset_audit.json`, key `simjeb`.

### 4.1 Findings

| Item | Finding |
|---|---|
| files | STP, OBJ, VTK, FEM, CSV for each of the 381 models; no missing file, no read error |
| node order | OBJ vertex *i* = CSV **row** *i* for all models; max coordinate difference 5.07×10⁻⁴ mm (identical to 4 digits in all 381 models, so it stems from a common fixed region such as the bolt interfaces; its origin was not traced); no model above 10⁻³ mm |
| node ids | CSV `id` is 1…n contiguous in 379 models. Models **123** and **388** have missing ids inside the surface block (ids 56314–56315, and 28185–28188) — row order still matches the OBJ, so always index by row |
| surface flag `surf` | values 0–3 in every model. Derived on model 148 from the FEM deck: 0 interior; 1 free surface; 2 nodes tied by the four RBE2 bolt-hole elements (594 nodes = 157+148+142+147); 3 nodes tied by the RBE3 load element (690). Verified on that one model only. |
| surface nodes | the surface nodes are the first rows of the CSV in all models; OBJ vertex count equals the number of surface nodes; OBJ faces reference only surface nodes; no unreferenced OBJ vertex. Surface nodes per model: min 9,065, median 31,624, max 308,930 |
| displacements | `magdisp` column equals the norm of (xdisp, ydisp, zdisp) to 1.2×10⁻⁵ mm. Maximum \|u\| per model (min / median / p95 / max, mm): ver 0.23 / 1.11 / 4.19 / **32.5**; hor 0.18 / 0.88 / 4.27 / 29.4; dia 0.09 / 0.48 / 2.07 / 14.3; tor 0.04 / 0.30 / 0.95 / 5.09. These are much larger than the 2.5 mm of the earlier sample (12 §2.2); 22 % of the models exceed 1.9 mm in the vertical case. Maximum von Mises stress per model: median 1,045 N/mm² (ver), up to 15,869 N/mm² (hor) |
| FEM decks | load cases identical in 380 of 381 decks: four subcases; forces (0, 0, 35,585.77) N, (−37,809.9, 0, 0) N, (−28,276.2, 0, 31,403.9) N; moment (0, 0, 564,924.2) N·mm; MAT1 E = 113,800 N/mm², ν = 0.342, ρ = 4.43×10⁻⁹; 4 SPC and 4 RBE2 cards and 1 RBE3. **Deck of model 293 is an empty file (0 bytes).** |
| OBJ versus STEP | 40 subset models: distance from 200 evenly spaced OBJ vertices to the exact STEP B-Rep (OpenCascade extrema): per-model maximum min 2.5×10⁻⁴, median 1.4×10⁻³, p95 0.016, max 0.079 mm; p95 of each model ≤ 4×10⁻⁴ mm. Gmsh nodes lie on the CAD surfaces. Centroids: per-model maximum 0.054 – 0.26 mm |
| STEP validity | 6 of 40 subset STEPs fail `BRepCheck` (models 21, 123, 259, 316, 332, 580; cause not examined) |

### 4.2 Ground truth and limits

Mode 3 inputs (undeformed STEP, nodal positions, displacement vectors per case) are exact
FE results; the deformed positions are `x + u` (linear small-displacement theory). The CSV
`x,y,z` are 7 significant digits, the OBJ is float32 text. No CAD-face labels. One part
family. README states stress in "GPa" but values are N/mm² (MPa).

## 5. Fusion 360 Gallery

Audited on 150 designs (reconstruction) and 150 parts (segmentation).

### 5.1 Reconstruction (`r1.0.1`)

| Item | Finding |
|---|---|
| per design | final `json`, `obj`, `step`, `smt`, `png`; intermediate timeline states as `<stem>_<NNNN>.{obj,step,smt,png}` |
| JSON | `metadata`, `timeline`, `entities` (Sketch with points, curves, constraints, dimensions, profiles; ExtrudeFeature with operation, extent, faces), `properties` (bbox, volume, face_count, surface_types), `sequence`. Only Sketch and ExtrudeFeature entities occur (150 designs: 367 sketches, 342 extrudes; operations New 177, Join 85, Cut 80) |
| **units** | JSON and OBJ are in **centimetres**; STEP read by OpenCascade is in mm. STEP volume / JSON volume: median 1000.0 (min 999.6, max 1009.9); STEP diagonal / JSON diagonal 10.0; OBJ diagonal / STEP diagonal 0.1 |
| STEP | 149 of 150 valid; face count equals JSON `face_count` in 149 of 150. Faces per design: min 3, median 9, p95 39, max 104. Surface types in the 150: plane 1,444; cylinder 540; Nurbs 17; elliptical cylinder 4 (the paper states that fillets are suppressed in this set; not otherwise checked) |
| OBJ | per-face triangulation: vertices raw / welded median 2.1 (range 2.0 – 4.0). After exact welding (rounded to 10⁻⁹) the mesh is watertight in 142 of 150 (94.7 %); 8 have non-manifold edges. So the meshes are manifold after welding, unlike what 12 §2 assumed from the paper |

### 5.2 Segmentation (`s2.0.1`)

| Item | Finding |
|---|---|
| labels | 8 classes (`segment_names.json`): ExtrudeSide, ExtrudeEnd, CutSide, CutEnd, Fillet, Chamfer, RevolveSide, RevolveEnd. They are **modelling-operation labels per B-Rep face** (`breps/seg/<part>.seg`, one integer per face), **not surface types**. Counts over 150 parts: 997, 318, 240, 17, 252, 32, 96, 4 |
| mesh labels | `meshes/<part>.seg` (per triangle) and `.fidx` (face index per triangle). Mesh `.seg` equals B-Rep `.seg[fidx]` in 150 of 150; line counts equal triangle counts in 150 of 150; `fidx` < STEP face count in 150 of 150 |
| face order | `fidx` follows the OpenCascade face order of the `.stp`: the largest per-face mesh-area / B-Rep-area error in OpenCascade order equals the one after sorting both lists in 147 of 150 parts (median error 0.5 %; the maxima come from coarsely tessellated small curved faces); in 3 parts the ordered error is larger (0.43 vs 0.22, 0.036 vs 0.033, 0.029 vs 0.029), not examined further |
| units | mesh OBJ in centimetres in the STEP frame (scale to STEP ×10; bbox centre offset after ×10: median 10⁻¹⁵, max 0.019 mm). Vertex to B-Rep distance after ×10: per-part maximum median 3.9×10⁻⁷, p95 0.0079, max 0.52 mm |
| mesh quality | watertight after exact welding in 150 of 150 |
| faces per part | min 3, median 10, p95 32, max 129 |
| split | `train_test.json`: 30,314 train, 5,366 test (kept as `official_split`) |
| extended step | 42,912 parts with `.stp`, `.seg`, JSON only (no meshes) — contents beyond naming **not verified** |

Reconstruction ground truth: sketch-and-extrude programs (Design Intent), exact STEP (As-Is
shape); segmentation ground truth: face labels by operation (the segmentation set does
contain Fillet, 252, and Chamfer, 32, labels). No deformation.

## 6. Fit4CAD and Thingi10K

### 6.1 Fit4CAD (all 225 clouds)

| Item | Finding |
|---|---|
| files per cloud | `PC<n>.txt` (`Points:=[[x, y, z], ...]`), `_implicit` (implicit coefficients per primitive), `_parametric` (type and parameters), `_primitives` (1-based point indices per primitive) |
| split | 190 training, 35 test (as shipped) |
| points per cloud | min 1,000, median 15,671, p95 29,163, max 251,360 |
| primitives | 3,510 in total: Plane 1,920; Cylinder 1,338; Cone 137; Torus 90; Sphere 23; BSpline 2. Per cloud: min 1, median 12, max 104. Parameter counts: plane 9, cylinder 12, sphere 12, cone 18, torus 18 (BSpline has none) |
| coverage | points belonging to no primitive: 0.5 % on average; primitive point sets overlap (211,432 point memberships beyond one) |
| bounding box | maximum extent min 2.8, median 52, max 600 (units not stated in the dataset; **not verified**) |
| defects | `training_set/PC1_parametric.txt` has a malformed line (type name repeated: `[Torus, [Torus, [...]]`), tolerated by the reader; `test_set` cloud PC31 has an **empty** parametric file (22 primitives exist in the index file) |
| licence | GPLv3 or commercial; research use free |

Point clouds only: usable for primitive recognition and fitting (Mode 1-like input without
connectivity), not for mesh-specific stages.

### 6.2 Thingi10K (150-mesh subset)

| Item | Finding |
|---|---|
| formats | STL 9,956; OBJ 42; OFF 1; PLY 1; named `<file_id>.<ext>`; README only, no licence or metadata files |
| subset (150) | STL binary 54 %, ASCII 46 % (of STL); watertight after exact welding 76.5 %; consistently wound 96.6 %; more than one connected component 31.5 %; faces min 28, median 10,528, p95 490,370, max 1,121,772; bounding-box diagonal 2.8 – 600 |
| defects | 1 OBJ (id 81313) has no faces and was not parsed |
| licence | per-object (Thingiverse: CC BY, CC BY-SA, CC BY-NC and others), not included in the archive; code Apache-2.0 |
| ground truth | none (no CAD); robustness of preprocessing only |

## 7. Subsets

Selection is deterministic: within each stratum, items are ranked by
`stable_fraction("<dataset>:<key>", "reshape-subset-v1")` and the first *n* are taken; the
split is `manifest.split_of("<dataset>:<key>")` (60/20/20 by hash). Strata use only cheap
metadata (file sizes, category), never any result. Re-running gives the same ids
(`tests/benchmarks/test_datasets.py`). Extraction touches only the selected members;
sha256 of every file is in the manifest; a re-run skips files whose size matches.

| Subset | Candidates | Selected | Strata | dev / val / test | Extracted |
|---|---|---|---|---|---|
| `abc` | 7,165 (step+stl2+feat, STEP ≤ 30 MB, stl2 ≤ 10⁶ triangles) | 300 (+ ofs for 299) | stl2 triangles: <2k, 2k–10k, 10k–50k, 50k–200k, ≥200k, 60 each | 167 / 80 / 53 | 3.29 GB |
| `fusion_recon` | 8,625 | 150 | terciles of STEP size, 50 each | 91 / 31 / 28 | 0.03 GB |
| `fusion_seg` | 35,680 | 150 | terciles of STEP size, 50 each | 86 / 32 / 32 | 0.07 GB |
| `simjeb` | 381 | 40 | metadata category: flat 15, block 10, beam 5, butterfly 5, arch 4, other 1 | 32 / 5 / 3 | 3.09 GB |
| `thingi` | 9,921 (200 B – 60 MB) | 150 | STL size <100 kB, 100 kB–1 MB, 1–10 MB, 10–60 MB (35 each); non-STL 10 | 85 / 31 / 34 | 1.09 GB |
| `fit4cad` | 225 | 225 | shipped split (train 190, test 35), no extraction | 120 / 52 / 53 | 0 (in place) |

Total extracted: 7.57 GB under `data/benchmarks/subsets/` (target was < 15 GB). SimJEB's
full-dataset checks (381 models) are in the audit, not in the subset. The small SimJEB
split sizes (test 3) come from hashing 40 items; use the full 381-model hash split for
SimJEB statistics where the whole dataset is processed. Each subset manifest also records
the dataset's own split (`official_split`, SimJEB `official_test_split_0`) where one exists;
these are not used for the dev/val/test assignment.

## 8. Ground truth by mode and intent

| Dataset | Mode 1 (STL → CAD) | Mode 2 / 3 (deformed) | As-Is | Design Intent | Metrics enabled |
|---|---|---|---|---|---|
| ABC | `stl2` + STEP | none | STEP exact shape | `feat` surface types/parameters per face; `ofs` feature tree | vertex/point-to-B-Rep distance, face type and parameter accuracy (via face association), volume ratio |
| Fusion recon | `obj` + STEP | none | STEP | sketch + extrude sequence | reconstruction IoU, extrude count, sketch constraints |
| Fusion seg | `obj` + face labels | none | STEP | operation label per face | face segmentation accuracy (per triangle and per face) |
| SimJEB | OBJ + STEP | undeformed STEP + FE displacement, per node | STEP + exact displacement | none | deformation preservation, node-to-surface distance |
| Fit4CAD | point cloud | none | primitive parameters | primitive types and parameters | primitive recognition, fitting error |
| Thingi10K | mesh | none | none | none | defect robustness only |

## 9. Problems found

- ABC `stl2` meshes: 21 % not watertight, 59 of 300 with non-manifold edges, 12 of 300 whose
  volume disagrees with the STEP by more than 1 % (models with mesh and B-Rep that do not
  match; 4 also differ in bounding-box diagonal). These cases should be flagged in the
  benchmark, not silently dropped.
- ABC `feat` indices refer to an absent mesh: no triangle labels for `stl2`.
- SimJEB: CSV `id` unreliable as an index (2 models); one empty FEM deck (293); 6 of 40 STEP files invalid per OpenCascade.
- Fusion 360: units are centimetres in JSON and OBJ; segmentation labels are operations, not surface types.
- Fit4CAD: one malformed and one empty parametric file.
- Thingi10K: one OBJ without faces; no licence metadata.

## 10. Not verified

- Origin of the 5×10⁻⁴ mm OBJ/CSV difference in SimJEB; SimJEB VTK content; `surf` flag meaning beyond model 148.
- That the ABC `feat` indices refer to the ABC `obj` mesh; face order correspondence between `feat` surfaces and OpenCascade faces; `feat` units beyond one model; `ofs` face mapping.
- Fusion `extrude_tools`, `regraph_05`, `extended_step` contents; the 3 segmentation parts where the ordered area error exceeded the sorted one.
- Fit4CAD and Thingi10K units.
- Licences were read from READMEs and file headers (12 §2.3), not legally reviewed.
- Vertex-to-B-Rep distances sample at most 100 – 200 vertices per model (evenly spaced by index); ABC covers 60 of 300 models, SimJEB 40 of 381, Fusion 150 parts.
- Commercial exporters (NX, CATIA) and FE exporters other than the one that produced SimJEB.

## 11. How to reproduce

```
python benchmarks/scripts/build_subsets.py all
python benchmarks/scripts/audit_datasets.py inventory
python benchmarks/scripts/audit_datasets.py simjeb-nodes 0   # and 1
python benchmarks/scripts/audit_datasets.py simjeb-fem 0     # and 1
python benchmarks/scripts/audit_datasets.py simjeb-geom
python benchmarks/scripts/audit_datasets.py abc <shard> <n>  # e.g. 0 8 ... 7 8
python benchmarks/scripts/audit_datasets.py fusion-recon
python benchmarks/scripts/audit_datasets.py fusion-seg
python benchmarks/scripts/audit_datasets.py fit4cad
python benchmarks/scripts/audit_datasets.py thingi
python benchmarks/scripts/audit_datasets.py summary          # writes dataset_audit.json
```

The full SimJEB node check takes about 2 minutes, the ABC audit about 10 minutes with 8
shards, the Thingi10K pass over the 9.6 GB archive about 5 minutes.
