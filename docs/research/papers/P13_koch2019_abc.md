# P13 — ABC: A Big CAD Model Dataset For Geometric Deep Learning

| Field | Value |
|---|---|
| Citation key | Koch2019 |
| Authors | Sebastian Koch, Albert Matveev, Zhongshi Jiang, Francis Williams, Alexey Artemov, Evgeny Burnaev, Marc Alexa, Denis Zorin, Daniele Panozzo |
| Title | ABC: A Big CAD Model Dataset For Geometric Deep Learning |
| Venue | IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). The PDF names only "CVPR" in the CVF watermark (p. 1). Crossref: CVPR 2019, pp. 9593–9603 |
| Year | Not printed in this PDF as a publication year (Crossref: 2019; the reference list cites an access date of 2019-03-20, ref. [1]) |
| DOI | Not printed in this PDF (Crossref: 10.1109/CVPR.2019.00983) |
| Local file | `references/Papers/13 — ABC Dataset.pdf` (local only, not in Git) |
| Version read | CVF Open Access version (watermark: identical to the accepted version except for the watermark; final version on IEEE Xplore) |
| Page mapping | PDF page n = printed page 9600 + n (pp. 9601–9611). These CVF page numbers differ from the IEEE Xplore pagination 9593–9603 given by Crossref |
| Pages read | 1–11 of 11 (body pp. 1–8, references pp. 9–11). The supplementary material referred to in the text is **not** part of this PDF |
| Review status | Fully reviewed |

Reading note: the Read tool refused the PDF as "password-protected"; pages were rendered with `pdftoppm` at 130 dpi, and Table 2 (p. 8) and Figs. 3–4 (p. 5) re-rendered at 220–300 dpi. All pages legible.

## 1. Problem addressed

Geometric deep learning lacks large datasets with reliable ground truth. Existing 3D datasets are acquired or synthesised point clouds or meshes, so they have no exact parametric description from which ground-truth quantities (normals, curvature, patch decomposition, sharp features) can be computed or resampled at arbitrary resolution (Sec. 1, pp. 1–2; Sec. 3, p. 3). The authors list six desirable properties of an "ideal" dataset: (1) large size, (2) ground-truth signals, (3) parametric representation, (4) expandable, (5) variation, (6) balanced (Sec. 3, p. 3). ABC is claimed to satisfy 1–4, to be restricted to one model type (CAD), and to have considerable variation within it (p. 3).

## 2. Proposed methodology

Three contributions (Sec. 1, p. 2):

1. **Dataset**: over one million CAD models gathered through Onshape's public interface, each defined by parametric curves and surfaces, with ground truth on patch decomposition, sharp-feature annotations and analytic differential properties; resampleable as point clouds or meshes (p. 2).
2. **Benchmark**: surface-normal estimation, local (on patches) and global (whole model), comparing 7 deep-learning methods with 5 traditional ones, studying scaling with training-set size (p. 2; Sec. 5).
3. **Processing pipeline**: open-source, built on Open Cascade and Gmsh, designed to run in parallel on clusters (Sec. 3.2, p. 4); the authors promise to keep updating the dataset as Onshape grows (p. 2).

Acquisition: Onshape models were collected over a period of 4 months, giving over 1 million models; Onshape's public models are described as freely usable for research (Sec. 3, p. 3).

## 3. Mathematical foundation

The paper has no numbered equations. The relevant formal content is:

**B-Rep definitions used** (Sec. 3.1, p. 4). Topology is hierarchical: solids are bounded by sets of oriented faces called shells; faces are bounded by wires, which are ordered lists of edges whose order defines face orientation; edges are oriented connections between two vertices; vertices are points. Geometry: each surface is a plane, cone, cylinder, sphere, torus, surface of revolution or extrusion, or NURBS patch; each curve is a line, circle, ellipse, parabola, hyperbola or NURBS curve [26]; patches may be trimmed (p. 4).

**Benchmark loss** (Sec. 5.1 Protocol, p. 6; Table 2 caption, p. 8):

$$ L = 1-\left(\mathbf{n}^{\top}\hat{\mathbf{n}}\right)^{2} $$

with $\mathbf{n}$ the estimated normal and $\hat{\mathbf{n}}$ the ground-truth normal (p. 6; the Table 2 caption phrases the pair in the opposite order, the expression is symmetric). The squared dot product makes the loss blind to inverted normals (flipped by $180^\circ$); the authors treat orientation as a separate post-processing problem [31] (p. 6).

**Angle deviation** (Table 2 caption, p. 8): $\angle(\mathbf{n},\hat{\mathbf{n}})$ in degrees between ground-truth and estimated normal. Reported statistics: **mean** loss over all models, **median** angle deviation over all models (p. 8).

**Analytic normal estimators compared** (Sec. 2, p. 3), described verbally:
- Covariance (tangent-plane) normals: direction of smallest covariance of a neighbourhood, i.e. the total-least-squares plane.
- Weighted triangle normals for meshes: vertex normal as weighted average of adjacent face normals with uniform, area or angle weights [34] ("Uniform" in the benchmark).
- Osculating jets [21]: fit a tangent plane, then a polynomial height function over it, recompute the normal from the polynomial's tangents; mesh and point-set variants differ only in how neighbours are collected.
- Robust statistical estimation (RoSt) [35]: robust statistics weight neighbourhood points.
- Implementations: libigl [33] for weighted triangle normals, CGAL [45, 10] for covariance normals and jets, authors' code for RoSt (p. 3). K-ring neighbourhoods were replaced by K-nearest neighbours for the point-cloud variants of RoSt and Jets (Sec. 5.1, p. 6); the value of K is not given in the main text.

## 4. Inputs and outputs (what the dataset provides)

Only what the paper states:

| Item | Content as stated | Format as stated | Locator |
|---|---|---|---|
| CAD model | Boundary representation from Onshape | STEP files [8] | Step 1, p. 4 |
| Patch/curve parameterisations | Explicit parameterisation for each surface patch and curve segment, generated when translating the STEP via Open Cascade [6]; sampleable at arbitrary resolution | not stated | Step 1, p. 4 |
| Triangle mesh | Patches sampled and triangulated with Gmsh [28]; option of **uniform** sampling (respecting a maximal edge length) or **curvature-adaptive** sampling | file format **not stated** | Step 2, p. 4 |
| Topology labels | For each mesh triangle, the surface patch it belongs to; mesh edges labelled as sharp feature edges from B-Rep curves | yaml files with a "simple structure" (details in supplementary material, not in this PDF) | Step 3, p. 4 |
| Differential quantities | Ground-truth differential quantities computable at all samples, because the correspondence continuous ↔ discrete is tracked | not stated | Step 3, p. 4 |
| Post-processing tools | Filter meshes by quality or number of patches; compute mesh statistics; resample surfaces to a desired number of vertices [27] (Garland–Heckbert quadric simplification) | tools | Step 4, p. 4 |
| Meta information | Lists the copyright owners (the models' creators) | not stated | Sec. 7, p. 7 |
| Rendering module | Blender-based [2]; physically static poses on a flat plane, varied lighting, materials, camera placement (half-dome, random), modes depth, colour, contour | module | Sec. 4, p. 5 |

Distribution (Sec. 7, p. 7): https://deep-geometry.github.io/abc-dataset; split into chunks of 10k models for each data type.

**On the meshes (important for interpreting STL files).** The paper does not name STL, OBJ or any mesh file format; it does not state Gmsh parameter values (maximal edge length, curvature tolerance), units, whether triangulations of adjacent patches share vertices along common edges, or whether the meshes are watertight. It does state that generating triangle meshes for 1 million models takes about 2 CPU years (Sec. 3.2, p. 4). The benchmark meshes are at fixed vertex budgets of 512, 1024 and 2048 vertices (Fig. 5, p. 6).

## 5. Algorithm steps

**Dataset pipeline** (Sec. 3.2, p. 4):

1. *B-Rep loading and translation*: load each Onshape STEP file with Open Cascade; produce an explicit parameterisation for every surface patch and curve segment.
2. *Meshing/discretisation*: sample each patch parameterisation and triangulate with Gmsh, uniform (max edge length) or curvature-adaptive.
3. *Topology traversal/data extraction*: walk the B-Rep topology; transfer patch identity to triangles and curve identity to mesh edges (sharp features); compute ground-truth differential quantities at samples; export labels to yaml.
4. *Post-processing*: filter (quality, patch count), statistics, resample to a target vertex count.

Filtering of defective models uses geometric and topological criteria described only in the supplementary material (p. 4).

**Normal benchmark construction** (Sec. 5, p. 6):

1. Randomly sample points on the meshed B-Reps and grow patches of 512, 1024, 2048 vertices up to the whole model ("patches" here are local mesh neighbourhoods, not B-Rep faces).
2. For each patch size build 4 benchmarks with 10k to 250k patches (Table 2 reports only the 10k, 50k and 100k sets).
3. Split 80 % training / 20 % test at random; the split is published.
4. Protocol: original or reimplemented code; default or hand-tuned hyper-parameters; code modified where a method does not output normals; the same loss for all methods; training capped at 72 hours; only valid (non-degenerate) normals counted (p. 6).

## 6. Computational complexity

- Mesh extraction: about 2 CPU years for 1 million models; pipeline parallelised on clusters (p. 4).
- Benchmark: for the 10k dataset most networks converge within 24 h on one NVIDIA GeForce GTX 1080 Ti; all training capped at 72 h; the Laplace surface network did not converge after 3 days at the highest resolution (p. 6). Entries marked * in Table 2 used partially trained networks.
- Loss standard deviation over several runs is of order $10^{-3}$ (p. 6).

## 7. Accuracy and robustness (as reported)

- The Onshape collection is uncurated: a small percentage of models have broken boundaries, self-intersecting faces or edges, or duplicate vertices; there are many duplicate models and many single-primitive models (plane, box, cylinder) presumably made by novice users (Sec. 3.2, p. 4).
- Most evaluated methods produce invalid normals (zero length or NaN) on at least one model (Sec. 4, p. 5).
- Even the Uniform method fails to produce valid normals on roughly 100 models because of floating-point errors (Sec. 6, p. 7).
- The authors present the dataset as a stress test for geometry-processing robustness (pp. 5, 7).

**Dataset statistics** (Sec. 3.3, p. 5). Fig. 3 gives the distribution of patch and curve types over about 1M models. Percentages below are read by the reviewer from the bar chart and are approximate (±1 %):

| Surface type | ≈ % of patches | Curve type | ≈ % of curves |
|---|---|---|---|
| Plane | 50 | Line | 47–48 |
| Cylinder | 19 | Circle | 28 |
| Other | 15 | BSpline | 24 |
| BSpline | 10 | Ellipse | 1 |
| Torus | 2 | | |
| Cone | 2 | | |
| Sphere | 1 | | |
| Revolution | < 1 | | |

"Other" is not defined in the paper. Fig. 4 (p. 5): histograms of patches and curves per model, truncated at about 115 patches and 230 curves; many simpler models have fewer than 30 patches or 100 curves (caption), the patch histogram peaks at roughly 10–15 patches. Updated statistics are on the website [1] (p. 5).

## 8. Experimental methodology and results

Methods (Sec. 5.1, p. 6): traditional — RoSt [35] on point clouds (PC) and meshes (M), Osculating Jets [21] (PC and M), Uniform weighting of adjacent face normals [34] (mesh). Learning — PointNet++ (PN++) [47], DGCNN [55], Pointwise CNN (PwCNN) [32], PointCNN (PCNN) [38], Laplacian Surface Network (Laplace) [37] (triangle-mesh input), PCPNet (PCPN) [29], Point Convolutional Neural Networks by Extension Operators (ExtOp) [11]. PCPNet and ExtOp output one normal for the patch centre; the rest output one normal per vertex.

**Table 2 (p. 8), full models.** Rows: method / vertex count; columns: training-set size. Loss = mean of $1-(\mathbf{n}^\top\hat{\mathbf{n}})^2$; angle = median degrees. * = training not completed within the time limit; – = not run.

| Method | V | Loss 10k | Loss 50k | Loss 100k | Angle 10k | Angle 50k | Angle 100k |
|---|---|---|---|---|---|---|---|
| PN++ | 512 | 0.168 | 0.155 | 0.142 | 7.83 | 7.32 | 6.43 |
| PN++ | 1024 | 0.180 | 0.163 | 0.160 | 7.49 | 6.06 | 6.17 |
| PN++ | 2048 | 0.171 | 0.156 | 0.149 | 6.75 | 5.47 | 5.08 |
| DGCNN | 512 | 0.177 | 0.167 | 0.144 | 9.61 | 8.32 | 7.13 |
| DGCNN | 1024 | 0.126 | 0.104 | 0.099 | 5.91 | 4.59 | 4.34 |
| DGCNN | 2048 | 0.090 | 0.070 | 0.068 | 4.54 | 2.80 | 2.77 |
| PwCNN | 512 | 0.273 | 0.260 | 0.252 | 18.73 | 17.27 | 16.36 |
| PwCNN | 1024 | 0.217 | 0.218 | 0.198 | 12.78 | 13.10 | 11.38 |
| PwCNN | 2048 | 0.188 | 0.176* | 0.168* | 11.34 | 10.54* | 10.05* |
| PCNN | 512 | 0.146 | 0.153 | 0.139 | 6.47 | 6.96 | 6.15 |
| PCNN | 1024 | 0.104 | 0.099 | 0.103 | 3.56 | 3.46 | 3.69 |
| PCNN | 2048 | 0.065 | 0.070 | 0.067 | 2.05 | 2.44 | 2.22 |
| Laplace | 512 | 0.282 | 0.203 | 0.133 | 20.01 | 11.94 | 8.47 |
| Laplace | 1024 | 0.211 | 0.138 | 0.146* | 34.24 | 9.43 | 9.85* |
| Laplace | 2048 | 0.197 | 0.148* | 0.158* | 9.99 | 9.95* | 10.57* |
| RoSt PC | 512 | 0.298 | 0.300 | – | 21.32 | 21.36 | – |
| RoSt PC | 1024 | 0.220 | 0.223 | – | 14.47 | 14.63 | – |
| RoSt PC | 2048 | 0.164 | 0.166 | – | 9.96 | 10.18 | – |
| Jets PC | 512 | 0.260 | 0.261 | – | 17.84 | 17.97 | – |
| Jets PC | 1024 | 0.183 | 0.186 | – | 12.19 | 12.39 | – |
| Jets PC | 2048 | 0.129 | 0.132 | – | 8.41 | 8.63 | – |
| RoSt M | 512 | 0.082 | 0.084 | 0.084 | 2.15 | 2.17 | 2.18 |
| RoSt M | 1024 | 0.053 | 0.055 | 0.056 | 0.25 | 0.29 | 0.29 |
| RoSt M | 2048 | 0.047 | 0.048 | 0.050 | 0.08 | 0.08 | 0.08 |
| Jets M | 512 | 0.175 | 0.176 | 0.175 | 7.26 | 7.29 | 7.29 |
| Jets M | 1024 | 0.118 | 0.118 | 0.117 | 0.10 | 0.10 | 0.11 |
| Jets M | 2048 | 0.078 | 0.079 | 0.079 | 0.01 | 0.02 | 0.02 |
| Uniform | 512 | 0.024 | 0.025 | 0.024 | 0.26 | 0.29 | 0.28 |
| Uniform | 1024 | 0.013 | 0.013 | 0.013 | 0.00 | 0.00 | 0.00 |
| Uniform | 2048 | 0.009 | 0.010 | 0.009 | 0.00 | 0.00 | 0.00 |

PCPNet and ExtOp were not run on full models (one normal per patch).

**Table 2 (p. 8), patches.** † = PCPNet/ExtOp, loss computed only at the patch-centre vertex.

| Method | V | Loss 10k | Loss 50k | Loss 100k | Angle 10k | Angle 50k | Angle 100k |
|---|---|---|---|---|---|---|---|
| PN++ | 512 | 0.034 | 0.032 | 0.025 | 1.70 | 1.42 | 1.10 |
| PN++ | 1024 | 0.056 | 0.052 | 0.048 | 2.11 | 1.57 | 1.51 |
| PN++ | 2048 | 0.081 | 0.071 | 0.063 | 2.48 | 1.77 | 1.44 |
| DGCNN | 512 | 0.054 | 0.049 | 0.025 | 3.20 | 3.00 | 1.12 |
| DGCNN | 1024 | 0.048 | 0.036 | 0.024 | 2.98 | 2.15 | 1.13 |
| DGCNN | 2048 | 0.045 | 0.035 | 0.023 | 2.66 | 1.95 | 0.98 |
| PwCNN | 512 | 0.092 | 0.069 | 0.067 | 4.71 | 3.45 | 3.43 |
| PwCNN | 1024 | 0.107 | 0.110 | 0.089 | 5.50 | 6.11 | 4.58 |
| PwCNN | 2048 | 0.107 | 0.120* | 0.094 | 5.98 | 6.36* | 4.83 |
| PCNN | 512 | 0.037 | 0.043 | 0.028 | 1.84 | 1.84 | 1.42 |
| PCNN | 1024 | 0.025 | 0.030 | 0.025 | 0.94 | 1.37 | 0.92 |
| PCNN | 2048 | 0.023 | 0.025 | 0.023* | 0.88 | 1.01 | 0.83* |
| Laplace | 512 | 0.041 | 0.047 | 0.022 | 1.93 | 3.13 | 1.12 |
| Laplace | 1024 | 0.030 | 0.027 | 0.029* | 1.65 | 1.36 | 1.46* |
| Laplace | 2048 | 0.031 | 0.040 | 0.040* | 1.60 | 1.67 | 1.81* |
| PCPNet | 512 | 0.098† | 0.081† | – | 9.95† | 9.28† | – |
| PCPNet | 1024 | 0.123† | 0.097† | – | 13.89† | 9.55† | – |
| PCPNet | 2048 | 0.142† | 0.200† | – | 16.24† | 16.45† | – |
| ExtOp | 512 | 0.074† | 0.073† | – | 2.42† | 2.05† | – |
| ExtOp | 1024 | 0.095† | 0.096† | – | 3.32† | 2.50† | – |
| ExtOp | 2048 | 0.091† | – | – | 3.00† | – | – |
| RoSt PC | 512 | 0.083 | 0.082 | – | 0.82 | 0.79 | – |
| RoSt PC | 1024 | 0.078 | 0.077 | – | 0.74 | 0.72 | – |
| RoSt PC | 2048 | 0.073 | 0.072 | – | 0.59 | 0.62 | – |
| Jets PC | 512 | 0.050 | 0.050 | – | 0.05 | 0.05 | – |
| Jets PC | 1024 | 0.048 | 0.048 | – | 0.05 | 0.05 | – |
| Jets PC | 2048 | 0.045 | 0.044 | – | 0.04 | 0.04 | – |
| RoSt M | 512 | 0.108 | 0.103 | 0.102 | 0.06 | 0.06 | 0.06 |
| RoSt M | 1024 | 0.107 | 0.105 | 0.105 | 0.06 | 0.06 | 0.06 |
| RoSt M | 2048 | 0.112 | 0.108 | 0.107 | 0.06 | 0.06 | 0.06 |
| Jets M | 512 | 0.036 | 0.036 | 0.036 | 0.00 | 0.00 | 0.00 |
| Jets M | 1024 | 0.033 | 0.033 | 0.033 | 0.00 | 0.00 | 0.00 |
| Jets M | 2048 | 0.029 | 0.031 | 0.031 | 0.00 | 0.00 | 0.00 |
| Uniform | 512 | 0.007 | 0.007 | 0.007 | 0.00 | 0.00 | 0.00 |
| Uniform | 1024 | 0.005 | 0.005 | 0.005 | 0.00 | 0.00 | 0.00 |
| Uniform | 2048 | 0.004 | 0.005 | 0.004 | 0.00 | 0.00 | 0.00 |

Reviewer note on extraction: the pdftotext layout of this table is misaligned for the patch columns of the mesh-based rows; the values above were taken from the 220-dpi rendering of p. 8.

**Findings stated** (pp. 6–7):
- Learning methods improve with more training data, but modestly (Figs. 6–7).
- DGCNN, PCNN and PwCNN benefit from higher sampling resolution; PN++ does not, attributed to its spatial subsampling (p. 6).
- Analytic methods are consistent across dataset sizes and improve with mesh resolution; connectivity-based (mesh) variants heavily outperform K-nearest-neighbour variants (p. 6).
- Learning methods beat analytic methods on point clouds, especially at low resolution; with connectivity, analytic methods beat all learning methods by a large margin, including Laplace, which also uses connectivity. A similar result on a synthetic set of 10k and 50k random NURBS patches is in the supplementary material (p. 7).
- Conclusion: existing graph architectures do not exploit connectivity well; the simplest method (Uniform averaging of neighbouring face normals) wins (p. 7).

## 9. Limitations

### 9.1 Stated by the authors

- Restricted to CAD models, so property 6 (balance across object types) is not met (p. 3).
- Uncurated source with defective, duplicate and trivial models; filtering criteria only in the supplementary material; semantic, crowd-sourced filtering left for future work (p. 4).
- The benchmark trains for a single normal per point; multiple normals at sharp edges/corners are left for future work (p. 3, p. 7).
- The loss ignores inverted normals (p. 6).
- Mesh-to-B-Rep conversion is named an open research direction where data-driven methods are in their infancy (Sec. 4, p. 5).

### 9.2 Observed by the reviewer (interpretation)

- The paper does not specify the delivered mesh format, Gmsh settings, mesh conformity across patch boundaries, units, or the yaml schema. These must be checked against the actual files before any ABC STL is used as ReShape test input.
- The ground truth is CAD-exact geometry. It contains no measurement noise, no deformation and no tessellation chordal error of the type produced by CAD-system STL export; the Gmsh triangulations differ in character from typical exported STL.
- The "Other" surface category (≈15 %) is undefined, which matters for planning which surface classes ReShape must handle.
- No construction history or feature tree is described in this paper; ABC cannot validate parametric feature reconstruction on its own.
- Mean loss and median angle respond differently to outliers (e.g. Jets M at 512 vertices: loss 0.175 but median angle 7.26°), so both statistics are needed.

## 10. Relevance to ReShape (reviewer interpretation)

How each provided annotation can serve as ground truth for ReShape stages, limited to what the paper states exists:

| ReShape stage | ABC ground truth (as stated) | Validation idea |
|---|---|---|
| Normal / curvature estimation on the STL | Analytic differential quantities at samples (p. 4) | Angle error and $1-(\mathbf{n}^\top\hat{\mathbf{n}})^2$ exactly as in Table 2; curvature error at vertices |
| Mesh segmentation into B-Rep faces | Per-triangle patch labels (yaml, p. 4) | Segmentation IoU with Hungarian matching of predicted regions to patches; over/under-segmentation counts |
| Sharp-edge / feature-curve detection | Mesh edges labelled as sharp feature edges (p. 4) | Precision/recall of detected sharp edges |
| Surface-type classification | Surface type per patch from the STEP (plane, cone, cylinder, sphere, torus, revolution, extrusion, NURBS; p. 4) | Confusion matrix; class frequencies from Fig. 3 to weight effort |
| Primitive fitting | Analytic surface parameters in the STEP (radius, axis, apex angle, etc.) | Parameter error vs. ground truth (radius, axis angle, position) |
| Boundary-curve fitting | Curve types and parameters (line, circle, ellipse, parabola, hyperbola, NURBS; p. 4) | Type accuracy and parameter error |
| Final B-Rep | The STEP B-Rep | Two-sided Hausdorff/Chamfer distance, face/edge/vertex counts, solid validity |
| Robustness | Defective and degenerate models (p. 4), ~100 models that break even Uniform normals (p. 7) | Regression test set for crash-free behaviour |

**Design Intent mode.** ABC gives exact analytic targets: if ReShape recovers a cylinder, its radius and axis can be compared with the STEP surface. Fig. 3 suggests prioritising planes, cylinders and B-splines, which together cover roughly 80 % of patches, then tori, cones, spheres.

**As-Is mode.** ABC contains no deformed geometry. A reviewer-proposed use: apply known smooth displacement fields to ABC meshes, so that the deformed analytic surfaces become the reference for freeform fitting tests; the undeformed STEP still provides segmentation and topology labels.

**Normal estimation choice.** The benchmark's strongest result is that simple connectivity-based averaging (Uniform) achieves near-zero median error on meshes at 1024–2048 vertices (Table 2). For STL input, ReShape should start from mesh-connectivity normals rather than K-nearest-neighbour point-cloud estimators; jets on meshes are also near-exact at these resolutions.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

- **OpenCascade**: `STEPControl_Reader` loads the ABC STEP files; `TopExp_Explorer` walks faces and edges; `BRepAdaptor_Surface` / `BRepAdaptor_Curve` expose surface and curve types and parameters; `GeomLProp_SLProps` gives analytic normals and curvatures at (u, v); `BRepMesh_IncrementalMesh` with per-face `Poly_Triangulation` can produce ReShape's own meshes with exact face correspondence, an alternative to depending on the Gmsh meshes and yaml labels; `BRepCheck_Analyzer` validates the reconstructed solid (all listed "yes" in the stack capability report).
- **NumPy/SciPy**: angle errors, losses, medians; `scipy.optimize.linear_sum_assignment` for segmentation matching; `scipy.spatial.cKDTree` for nearest-sample transfer of ground truth onto ReShape's mesh vertices and for Chamfer/Hausdorff distances.
- **trimesh**: loading meshes, `merge_vertices` if patch triangulations are delivered unwelded, `face_adjacency` for connectivity normals. `proximity.closest_point` needs `rtree`, which is not installed (stack report), so use `cKDTree` instead.
- **Custom development**: a yaml reader. The fixed stack lists no YAML library, and the Python standard library has none; either verify that PyYAML is present or write a minimal parser once the file structure is known. Gmsh is not in the stack, so ABC-style meshes cannot be regenerated locally; ReShape would use the shipped meshes or OCC meshing.
- Scale: 1M models in chunks of 10k (p. 7); a curated subset (filtered by patch count and surface types) is the practical target.

## 12. Key cited references worth following

- [4] NIST CAD Models and STEP Files with PMI. https://catalog.data.gov/dataset/nist-cad-models-and-step-files-with-pmi. Accessed: 2018-11-11. — Small (≤ 30) industrial STEP set with PMI; useful high-quality test parts.
- [6] Open CASCADE Technology OCCT. https://www.opencascade.com/. Accessed: 2018-11-11. — The kernel ABC used; same family as ReShape's kernel.
- [21] F. Cazals and M. Pouget. Estimating differential quantities using polynomial fitting of osculating jets. Computer Aided Geometric Design, 22(2):121 – 146, 2005. — Jet fitting for normals/curvature, near-exact on meshes here.
- [25] T. Du, J. P. Inala, Y. Pu, A. Spielberg, A. Schulz, D. Rus, A. Solar-Lezama, and W. Matusik. Inversecsg: Automatic conversion of 3d models to csg trees. ACM Trans. Graph, 37(6):213, 2018. — Cited for mesh-to-B-Rep/CSG conversion.
- [27] M. Garland and P. S. Heckbert. Surface simplification using quadric error metrics. In Proceedings of the 24th Annual Conference on Computer Graphics and Interactive Techniques, SIGGRAPH '97, pages 209–216, New York, NY, USA, 1997. ACM Press/Addison-Wesley Publishing Co. — Resampling to fixed vertex counts.
- [28] C. Geuzaine and J. F. Remacle. Gmsh: a three-dimensional finite element mesh generator with built-in pre- and post-processing facilities. International Journal for Numerical Methods in Engineering, 2009. — Mesher that produced ABC meshes.
- [34] S. Jin, R. R. Lewis, and D. West. A comparison of algorithms for vertex normal computation. Vis. Comput., 21(1-2):71–82, Feb. 2005. — Weighted face-normal schemes (Uniform/area/angle).
- [35] E. Kalogerakis, P. Simari, D. Nowrouzezahrai, and K. Singh. Robust statistical estimation of curvature on discretized surfaces. In Proceedings of the Fifth Eurographics Symposium on Geometry Processing, SGP '07, pages 13–22, Aire-la-Ville, Switzerland, Switzerland, 2007. Eurographics Association. — RoSt estimator.
- [49] V. Shapiro and D. L. Vossler. Construction and optimization of csg representations. Comput. Aided Des., 23(1):4–20, Feb. 1991. — Cited for B-Rep to CSG conversion.
- [56] C. Weber, S. Hahmann, and H. Hagen. Sharp feature detection in point clouds. In Proceedings of the 2010 Shape Modeling International Conference, SMI '10, pages 175–186, Washington, DC, USA, 2010. IEEE Computer Society. — Sharp-feature detection task enabled by ABC labels.
- [13] M. Berger, J. A. Levine, L. G. Nonato, G. Taubin, and C. T. Silva. A benchmark for surface reconstruction. ACM Transactions on Graphics (TOG), 32(2):20, 2013. — Simulated-scanning evaluation methodology.
- [17] A. Boulch and R. Marlet. Fast and robust normal estimation for point clouds with sharp features. Comput. Graph. Forum, 31(5):1765–1774, Aug. 2012. — Normals near sharp features.

## 13. Open questions and items needing verification

- Mesh file format(s) actually distributed, Gmsh settings, units, conformity of patch triangulations along shared edges, watertightness: not stated in the paper; inspect the downloaded files.
- yaml schema (exact keys for patch labels, sharp-edge labels, surface/curve parameters, differential quantities): only in the supplementary material, not in this PDF.
- The geometric/topological filtering criteria and the benchmark hyper-parameters (including K for KNN neighbourhoods): supplementary material.
- Definition of the "Other" surface class in Fig. 3.
- Whether construction history/feature information is available for ABC models: not stated in this paper (P14 reports that some proprietary Onshape construction information exists).
- Licensing: dataset under MIT; copyright of each model belongs to its creator as listed in the meta information; pipeline under GPL (Sec. 7, p. 7). Whether using ABC models as committed test fixtures in the ReShape repository is compatible with these terms needs a check.
- The 250k-patch benchmarks are announced (p. 6) but not reported in Table 2.
