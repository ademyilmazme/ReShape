# P12 — A Survey on Deep Learning in 3D CAD Reconstruction

| Field | Value |
|---|---|
| Citation key | Lin2025 |
| Authors | Ruiquan Lin, Yunwei Ji, Wanting Ding, Tianxiang Wu, Yaosheng Zhu, Mengxi Jiang |
| Title | A Survey on Deep Learning in 3D CAD Reconstruction |
| Venue | Applied Sciences (MDPI), 15(12), article 6681 (issue number 12 from Crossref; the PDF prints "Appl. Sci. 2025, 15, 6681") |
| Year | 2025 (received 1 April 2025, accepted 11 June 2025, published 13 June 2025; p. 1) |
| DOI | 10.3390/app15126681 (printed, p. 1) |
| Local file | `references/Papers/12 — A Survey on Deep Learning in 3D CAD Reconstruction.pdf` (local only, not in Git) |
| Version read | Publisher version (MDPI, CC BY 4.0) |
| Page mapping | PDF page n = article page "n of 25" |
| Pages read | 1–25 of 25 (body, back matter, references [1]–[124]) |
| Review status | Fully reviewed |

Reading note: the PDF was refused by the Read tool as "password-protected"; all pages were rendered to PNG with `pdftoppm` (130 dpi) and the metric equations on p. 15 re-rendered at 300 dpi. All pages were legible.

## 1. Problem addressed

The survey sets out to summarise deep-learning methods that produce 3D CAD models from other data (point clouds, sketches, "other forms"), and, because the authors find few 3D studies, it also covers 2D CAD sketch generation (Abstract, p. 1; Sec. 5, p. 7). It names the open difficulties of the field as data scarcity and labelling difficulty, model complexity, and lack of generality and adaptability (Abstract, p. 1). It positions traditional reconstruction as relying on manual tool operations, which need experts and do not scale to industrial needs (Sec. 1, p. 2). The authors claim it is the first survey that focuses on CAD reconstruction with deep learning (Abstract, p. 1).

## 2. Proposed methodology (survey structure and taxonomy)

The survey is a narrative review; no search protocol, inclusion criteria or time window is stated. Fig. 2 (p. 3) is a bar chart titled as annual citation data of CAD papers for 2015–2025 (approximate bar heights read from the figure: 3, 7, 3, 8, 14, 16, 13, 13, 9, 5, 1); the caption does not say what is counted.

**Primary taxonomy — by input modality** (Fig. 3, p. 4; paper outline, p. 3):

| Branch (Fig. 3) | Methods listed in Fig. 3 | Paper section |
|---|---|---|
| Point cloud → CAD model | Point2cyl, PS-CAD (autoregression), PC2WF (wireframe reconstruction), BIM alignment reconstruction, PVDeConv, ComplexGen | Sec. 2, pp. 4–5 |
| Sketch → CAD model | Sketch2CAD, "PtankAssembly" (printed so; ref. [31] is PlankAssembly) | Sec. 3, pp. 5–6 |
| Other forms → CAD model | DeepCAD (sequence of operations), CSGNet (voxel to CSG), BrepGen (diffusion generation B-rep), Secad-net, HNC, Capri-net | Sec. 4, pp. 6–7 |
| Design and generation of CAD sketches | SketchGen, Vitruvion, CurveGen/TurtleGen, procedural synthesis generation | Sec. 5, pp. 7–8 |

**Secondary taxonomy — by representation** (Sec. 6, pp. 8–11; Fig. 4, p. 8): B-Rep (6.1), polygon mesh (6.2), sequence representation (6.3), CSG (6.4), sketch representation as vector graphics or graph (6.5). The survey does not cross-tabulate methods against output representation; the output column in the table of Section 5 below is compiled by the reviewer from the method descriptions.

## 3. Mathematical foundation (evaluation metrics as given)

The survey gives formulas only for the Point2Cyl metrics (Sec. 8.1, p. 15). They are transcribed as printed. Symbols that the survey does not define are marked.

Segmentation IoU (Seg.), matched with the Hungarian algorithm (p. 15):

$$ \frac{1}{K}\sum_{k=1}^{K}\mathrm{RoIU}\left(1(\widehat{W}_{::,k}),\,W_{::,k}\right) \tag{1} $$

$1(\cdot)$ is one-hot encoding (defined, p. 15). $K$, $W$, $\widehat{W}$ are not defined in the survey (from context: number of extrusion segments, ground-truth and predicted segment membership). "RoIU" is printed in the equation while the text calls it "RloU loss"; probably a typo for an IoU-based term. Reviewer note: definition must be taken from ref. [30].

Normal angle error (Norm.) (p. 15):

$$ \frac{1}{N}\sum_{i=1}^{N}\cos^{-1}\left(\mathbf{1}\left(\widehat{\mathbf{N}}_{i,:}^{\top}\mathbf{N}_{i,:}\right)\right) \tag{2} $$

$N$ (number of points), $\mathbf{N}$, $\widehat{\mathbf{N}}$ (ground-truth / predicted normals) are not defined explicitly. The meaning of bold $\mathbf{1}(\cdot)$ here is not defined (the one-hot definition does not fit a scalar argument); ambiguous as printed.

Base/barrel classification accuracy (B.B.) (p. 15):

$$ \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left(\widehat{\mathbf{B}}_i == \mathbf{B}_i\right) \tag{3} $$

$\mathbf{B}_i$, $\widehat{\mathbf{B}}_i$: true and predicted base/barrel label of point $i$; $\mathbf{1}$ acts as an indicator here.

Extrusion axis angle error (E.A.) (p. 15):

$$ \frac{1}{\kappa}\sum_{k=1}^{K}\cos^{-1}\left(\mathbf{1}\left(\hat{\mathbf{e}}_k^{\top}\mathbf{e}_k\right)\right) \tag{4} $$

$\mathbf{e}_k$, $\hat{\mathbf{e}}_k$: ground-truth and predicted extrusion axis of segment $k$. The prefactor is printed as $1/\kappa$, almost certainly a typo for $1/K$; a stray small circle follows the closing parenthesis.

Extrusion center error (E.C.) (p. 15):

$$ \frac{1}{K}\sum_{k=1}^{K}\left\lVert \hat{\mathbf{c}}_{k,:}-\mathbf{c}_{k,:}\right\rVert_2 \tag{5} $$

Per-extrusion cylinder fitting loss (Fit Cyl.) (p. 15):

$$ \frac{1}{K}\sum_{k=1}^{K}\left| \mathcal{F}=\sum_{s_i\in\hat{S}_k} S\left(f_\beta(\hat{S}_k),\,s_i\right)\right| \tag{6} $$

The text says $s_k$ "is the segment point after projecting the extrusion parameters" while the equation uses $s_i$; $S$, $f_\beta$ and $\hat S_k$ are undefined. The "$\mathcal{F}=$" inside the absolute bars is malformed as printed.

Global fitting loss (Fit Glob.) (p. 15):

$$ \frac{1}{\lvert\mathbf{P}_{\mathrm{barr}}\rvert}\sum_{\mathbf{p}_i\in\mathbf{P}_{\mathrm{barr}}}\ \min_{k=\{1,\dots,K\}}\left|\mathcal{S}\left(f_\beta(\hat{\mathbf{S}}_k),\,\mathbf{q}_i\right)\right| \tag{7} $$

with $\mathbf{q}_i=\hat{s}_k\,\Pi(\mathbf{p}_i,\hat{\mathbf{e}}_k,\hat{\mathbf{c}}_k)$. $\mathbf{P}_{\mathrm{barr}}$: barrel points; $\Pi$ (a projection), $\hat{s}_k$ (a scale) and $\mathcal{S}$ are not defined in the survey.

All other metrics are defined verbally only (pp. 15–19):

| Metric | Survey definition (paraphrased) | Locator |
|---|---|---|
| Chamfer distance (CD) | mean nearest-neighbour distance between points randomly sampled on two shapes | p. 15; p. 18 |
| Hausdorff distance (HD) | largest of the nearest-pair distances between sampled points, i.e. maximum deviation | p. 15 |
| Edge chamfer distance (ECD) | chamfer distance between points on the edges of the two CAD models | p. 16 |
| Normal consistency (NC) | similarity of corresponding normals, usually cosine similarity | p. 16 |
| Inefficiency (IR) [sic; used as invalid ratio] | proportion of generated operation sequences that cannot be executed | p. 16 |
| Precision / Recall / F1 | standard definitions; F1 in [0, 1] | p. 16 |
| Log-likelihood, NLL, predictive accuracy | standard generative-model scores | p. 17 |
| Bits per vertex / bits per sketch | NLL per vertex / per sketch in bits | p. 17 |
| Unique / Valid / Novel (sketches) | fractions of generated sketches that are unique, valid, not in training set; invalid = fails to fit the curve, more than four vertices, or duplicate vertices | p. 17 |
| COV | as worded: fraction of generated samples that have a matching reference sample after assigning each generated sample to its nearest reference by chamfer distance (reviewer note: the usual COV counts covered reference shapes; check the source paper) | p. 18 |
| MMD | mean distance from each reference shape to its closest generated shape | p. 18 |
| JSD | Jensen–Shannon divergence between generated and reference point distributions after voxelisation | p. 18 |
| Valid (B-Rep) | percentage of generated B-rep data that is a sealed solid | p. 18 |
| ACCcmd / ACCparam | fraction of correctly generated commands / closeness of command parameters | p. 19 |
| Invalid Ratio | fraction of generated CAD models that cannot be converted to a valid point cloud | p. 19 |

## 4. Inputs and outputs (what the survey says per modality)

- **Point clouds** (Sec. 2, pp. 4–5): the dominant 3D input. Point clouds come from a 3D sensor, then are decomposed into primitives or surfaces (p. 4).
- **Meshes**: the survey has **no category and no method for triangle-mesh input**. Meshes appear only (a) as an intermediate step of the "traditional approach": point cloud → mesh → boundary representation → infer the CAD program [44,45] (p. 4); (b) as a representation (Sec. 6.2, p. 9); (c) as an output that DeepCAD sequences can be converted to [80] (p. 6); (d) as a dataset attribute (Table 1, p. 11; CC3D "mesh data", p. 12; datasets that "focus on providing mesh geometry", p. 13; mesh/voxel datasets are not modifiable in parametric settings, p. 14). Sec. 6.2 contains an apparent typo: it says B-rep approximates surfaces with discrete triangles for rendering, where "polygon mesh" is clearly meant (p. 9).
- **Images / drawings**: three orthographic vector line drawings (Hu et al. [31], p. 5); sketch strokes in context (Sketch2CAD [67], p. 5).
- **Text**: no text-to-CAD method is covered. Text appears only as missing drawing content (layers, annotations, symbols, text not used by [31], p. 6) and as "language guidance" for future sketch generation (p. 8).
- **Voxels / implicit fields / "3D surface data"**: CSGNet (voxels), ComplexGen (point clouds or implicit representations), CAPRI-Net (3D surface data), SECAD-Net ("input original geometry") (pp. 5–6).
- **Outputs**: extrusion cylinders, operation sequences (sketch + extrude), CSG trees, wireframes, B-Reps, 2D constrained sketches.

## 5. Method catalogue (compiled from the survey)

Years are from the survey's reference list. "Output" is the reviewer's compact summary of the survey's description.

| Method [ref] | Year / venue (as printed) | Input | Output | Properties the survey reports | Locator |
|---|---|---|---|---|---|
| DeepCAD [10] | 2021, ICCV | (autoencoder of) CAD command sequences; listed under point cloud and "other" | CAD operation sequence | Transformer; first generative model of shapes as CAD operation sequences; convertible to point clouds and meshes | pp. 4, 6 |
| Point2Cyl [30] | 2022, CVPR | raw 3D point cloud | set of extrusion cylinders with extrusion parameters | supervised; supports user edits of result | p. 4 |
| PVDeConv [48] | 2020, ICIP | dense voxel or point-cloud features | structured CAD configurations | neural module | p. 4 |
| PS-CAD [49] | 2024, arXiv | point cloud | CAD modelling sequence | autoregressive; local geometric guidance; lacks design-rule constraints between sketch extrusions | p. 4 |
| ComplexGen [13] | 2022, ACM TOG | point clouds or implicit representations | B-rep (chain complex) | "high-quality" B-rep | p. 5 |
| PC2WF [51] | 2021, arXiv | 3D point cloud | vector wireframe (3D junctions + edges) | wireframe can drive CAD model creation | p. 5 |
| Yu et al. [57] | 2025, Autom. Constr. | poorly scanned point cloud | pipeline geometry | DL segmentation + BIM-driven alignment | p. 5 |
| Sketch2CAD [67] | 2020, ACM TOG | sketch strokes in context | sequence of CAD operations / regular CAD model | cannot reach the modelling level of modern CAD software | p. 5 |
| Hu et al. (PlankAssembly) [31] | ICCV 2023 in ref. list; "CVPR'23" in Table 5 | three orthographic vector line drawings | structured 3D CAD model | attention mechanism and domain knowledge help; better than traditional pipeline with noise or missing information; ignores layers, annotations, symbols, text | pp. 5–6, 16 |
| HNC [81] | 2023, arXiv | (generation) | hierarchical CAD sequence | controllable, hierarchical | p. 6 |
| SECAD-Net [26] | 2023, CVPR | raw geometry | 2D sketches + extrusion parameters | end-to-end; title says self-supervised | p. 6 |
| CAPRI-Net [82] | 2022, CVPR | 3D surface data | assembled parametric primitives | adaptive primitive assembly | p. 6 |
| CSGNet [83] | 2022, TPAMI (ref. [83]); 2018 CVPR (ref. [11]) | voxelised shape | CSG operation sequence | — | p. 6 |
| BrepGen [84] | 2024, arXiv ("CVPR'24" in Table 7) | (unconditional generation) | B-rep directly | diffusion; closed solid needs correct topology | pp. 6–7 |
| D2CSG [110] | 2023, NeurIPS | 3D shape | compact CSG tree | unsupervised | p. 10 |
| UV-Net [16] | 2021, CVPR | B-rep | learned features | unified B-rep representation; combines image and graph CNNs | p. 9 |
| SketchGen [91] | 2021, NeurIPS | — | constrained 2D sketch | sequential language of primitives + constraints; autoregression prevents correcting early errors | p. 7 |
| Ganin et al. [92] | 2021, NeurIPS | — | structured sketches | language modelling + serialisation protocol | p. 7 |
| Vitruvion (Seff et al.) [93] | 2021, arXiv | — | parametric sketch | autoregressive sampling of primitives and constraints | p. 7 |
| CurveGen / TurtleGen [32] | 2021, CVPR | — | engineering sketch | no constraint solver; output contains topology | p. 7 |

Methods cited only in passing: ExtrudeNet [27] and CADParser [28] (extrusion-based generation, p. 2), SolidGen [14], SkexGen [15], BRepNet [17], BRep-BERT [102], zone graphs [45] (pp. 2, 4, 9).

## 6. Computational complexity

The survey reports no run times, hardware or complexity analysis. The only size figures are network parameter counts in Table 6 (p. 17): CurveGen 2,155,542; TurtleGen 2,690,310; SketchGraphs 18,621,560.

## 7. Accuracy and robustness (as reported)

The survey re-prints numbers from the original papers (Sec. 8, pp. 14–18). Its qualitative statements:
- Point-cloud methods are limited by high noise and uneven point distribution, so reconstruction accuracy cannot be assured [60,61] (p. 5).
- Expressive power for complex structures and industrial parts is limited, and integrating geometric constraint modelling with actual CAD systems is immature [62,63] (p. 5).
- Generation from voxels/geometry has deficiencies in generalisation and interpretability [82,87] (p. 7).
- Sketch generation suffers from weak error correction and insufficient constraint modelling [94,95] (pp. 7–8).

## 8. Experimental methodology and results (tables copied)

**Table 3 (p. 14)** — Point2Cyl vs. jet-fit baseline (NJ) and hand-crafted H.V.; ↑ higher better, ↓ lower better.

| Method | Pub. | Dataset | Seg.↑ | Norm.↓ | B.B.↑ | E.A.↓ | E.C.↓ | Fit Cyl↓ | Fit Glob↓ |
|---|---|---|---|---|---|---|---|---|---|
| Point2Cyl [30] | CVPR'22 | Fusion Gallery | 0.736 | 8.547 | 0.911 | 8.137 | 0.0525 | 0.0704 | 0.0305 |
| H.V.+NJ [121] | – | Fusion Gallery | 0.409 | 12.264 | 0.595 | 58.868 | 0.1248 | 0.1492 | 0.0683 |
| Point2Cyl | CVPR'22 | DeepCAD | 0.833 | 8.563 | 0.919 | 7.923 | 0.0267 | 0.0758 | 0.0308 |
| H.V.+NJ | – | DeepCAD | 0.540 | 13.573 | 0.577 | 59.785 | 0.0435 | 0.1664 | 0.0459 |

**Table 4 (p. 16)** — point cloud → CAD sequence; CD, HD, ECD "scale is $10^2$" (as printed).

| Method | Dataset | CD↓ | HD↓ | ECD↓ | NC↑ | IR (%)↓ |
|---|---|---|---|---|---|---|
| DeepCAD [10] | DeepCAD | 4.25 | 39.25 | 19.33 | 0.49 | 7.14 |
| HNC-CAD [81] | DeepCAD | 1.09 | 20.23 | 5.94 | 0.75 | 0.32 |
| Point2cyl [30] | DeepCAD | 1.00 | 20.93 | 20.45 | 0.73 | 0.0 |
| SECAD-Net [26] | DeepCAD | 0.42 | 9.96 | 5.54 | 0.73 | 0.38 |
| PS-CAD [49] | DeepCAD | 0.21 | 8.66 | 4.65 | 0.89 | 0.43 |
| HNC-CAD | Fusion360 | 1.38 | 20.61 | 9.24 | 0.52 | 0.33 |
| SECAD-Net | Fusion360 | 0.69 | 12.76 | 5.15 | 0.64 | 3.82 |
| PS-CAD | Fusion360 | 0.57 | 12.0 | 5.02 | 0.67 | 1.51 |

**Table 5 (p. 16)** — orthographic views to 3D, visible-edge inputs only.

| Method | Pub. | Precision | Recall | F1 |
|---|---|---|---|---|
| Hu et al. [31] | CVPR'23 | 84.12 | 82.05 | 82.62 |
| Sakurai and Shin et al. [71,74] | – | 99.64 | 26.47 | 39.31 |

**Table 6 (p. 17)** — sketch generation (bits not comparable across models, p. 17).

| Method | Parameters | Bits/Vertex | Bits/Sketch | Unique% | Valid% | Novel% |
|---|---|---|---|---|---|---|
| CurveGen [32] | 2,155,542 | 1.75/0.20 | 176.69/30.64 | 99.90 | 81.50 | 90.90 |
| TurtleGen [32] | 2,690,310 | 2.27 | 54.54 | 86.40 | 42.90 | 80.60 |
| SketchGraphs [113] | 18,621,560 | – | 99.38 | 76.20 | 65.80 | 69.10 |

**Table 7 (p. 18)** — unconditional generation.

| Method | Pub. | COV%↑ | MMD↓ | JSD↓ | Novel%↑ | Unique%↑ | Valid%↑ |
|---|---|---|---|---|---|---|---|
| BrepGen [84] | CVPR'24 | 71.26 | 1.04 | 0.09 | 99.8 | 99.7 | 62.9 |
| DeepCAD [10] | ICCV'21 | 65.46 | 1.29 | 1.67 | 87.4 | 89.3 | 46.1 |

**Table 8 (p. 18)** — DeepCAD autoencoder ablation (variants defined on p. 18: Alt-Rel relative curve positions, Alt-Trans adds loop/plane origin to extrude command, Alt-ArcMid three-point arcs, Alt-Regr direct MSE regression, +Aug random command-sequence augmentation).

| Method | ACCcmd↑ | ACCparam↑ | Median CD↓ | Invalid Ratio↓ |
|---|---|---|---|---|
| DeepCAD + Aug | 99.50 | 97.98 | 0.752 | 2.72 |
| DeepCAD | 99.36 | 97.47 | 0.787 | 3.30 |
| Alt-ArcMid | 99.34 | 97.31 | 0.790 | 3.26 |
| Alt-Trans | 99.33 | 97.56 | 0.792 | 3.30 |
| Alt-Rel | 99.50 | 97.66 | 0.863 | 3.51 |
| Alt-Regr | – | – | 2.142 | 4.32 |

**Datasets (Table 1, p. 11; links in Table 2, p. 11; descriptions Secs. 7.1–7.11, pp. 12–14).**

| Dataset | Year | Scale | Features | B-Rep | Mesh | Seq. | CSG | Sketch |
|---|---|---|---|---|---|---|---|---|
| ShapeNetCore | 2015 | 51,300 | category labelling | – | ✓ | – | – | – |
| CSGNet Synthetic | 2018 | "23,500 K" | program expression | – | – | – | ✓ | – |
| ABC | 2019 | 1,000,000+ | parametric description | ✓ | ✓ | – | – | – |
| SketchGraphs | 2020 | 15,000,000 sketches | constraint graph annotation | – | – | ✓ | – | ✓ |
| CC3D | 2020 | 50,000+ | no category restrictions | ✓ | ✓ | – | – | – |
| DeepCAD | 2021 | 178,238 | command-sequence annotation | – | – | ✓ | – | – |
| Fusion 360 Gallery reconstruction | 2021 | 8625 | build history | ✓ | ✓ | ✓ | – | ✓ |
| MFCAD++ | 2022 | 59,655 | machining ("processing") feature annotation | ✓ | – | – | – | – |
| CC3D-ops | 2022 | 37,000+ | operation and step label | ✓ | ✓ | ✓ | – | – |
| Fusion 360 Gallery assembly | 2022 | 8251 assemblies / 154,468 parts | assembly labelling | ✓ | ✓ | – | – | – |
| Furniture | 2024 | 6171 | category labelling | ✓ | – | – | – | – |

Further dataset facts stated: CC3D contains real 3D scans with associated CAD models (50k+ STEP models) but no construction steps (pp. 12–13); CC3D-ops adds operation types and steps derived from actual construction history and is described as closer to industrial use than Fusion 360 (p. 13); MFCAD++ models contain 3–10 planar and non-planar machining features, MFCAD has 15,488 models from a stock cube with 16 planar feature classes (p. 13); the assembly dataset has 32,148 joints between 23,029 parts (p. 14); ABC lacks construction history, which must be queried from the Onshape API (p. 12). Table 2 gives no download link for CC3D.

## 9. Limitations

### 9.1 Stated by the authors

- Field-level: scarcity of well-annotated datasets, limited cross-modal modelling, difficulty with complex constraints (Sec. 9, p. 19); data scarcity, labelling difficulty, lack of generality (Abstract, p. 1).
- Validity of generated B-Reps: B-reps are harder to generate than CSG or sketches because of many surface/curve types and because topology must be correct to close a solid, which is why many models generate extrusions instead (pp. 6–7). Valid rates of 62.9 % (BrepGen) and 46.1 % (DeepCAD) in Table 7 quantify this.
- Training data: DeepCAD's authors judged ABC (no recoverable operation history) and Fusion 360 Gallery (described as holding only about 8000 CAD models) unsuitable for training a generalised generative model (p. 13).
- Mechanical/industrial parts: limited expressiveness for industrial parts (p. 5); MFCAD too simple, no intersecting features (p. 13).
- Future directions: geometric priors, topological constraints, multimodal fusion, design-rule constraints, interactive modelling, Transformers (pp. 5, 7, 8, 19).

### 9.2 Observed by the reviewer (interpretation)

- The survey is shallow: methods are described in one or two sentences, without architectures, losses, training sizes or failure analyses. It should be used as an index, not as a source of method detail.
- Several factual or editorial errors: ref. [83] lists "Geometry, C.S." as author and the text says "Geometry et al." (p. 6, p. 23); Table 5 labels [31] CVPR'23 while the reference list says ICCV 2023; Fig. 3 prints "PtankAssembly"; Eq. (4) uses $\kappa$; Sec. 6.2 swaps mesh and B-rep (p. 9); Sec. 6.1 says B-rep cannot use edge convexity and curve type (p. 9), which reads oddly because these are B-rep attributes; the Fusion 360 Gallery is called an "artificial" dataset (p. 13) whereas its source paper (P14) stresses human designs; the Furniture dataset is called the first with human-designed CAD models (p. 14), contradicting ABC and Fusion 360.
- Tables mix inputs: Table 4 compares methods trained under different settings (DeepCAD autoencoder vs. point-cloud methods) without stating protocols; numbers are copied from source papers and are not re-evaluated.
- Nothing in the survey addresses deformed, scanned-then-meshed, or FEA-derived geometry, nor dimensional accuracy targets (tolerances) of the reconstructed CAD.

## 10. Relevance to ReShape (reviewer interpretation)

- **Mesh input is a gap in the surveyed literature.** None of the surveyed learning methods takes a triangle mesh as its stated input; the closest are point-cloud methods (a mesh can be sampled into a point cloud) and ComplexGen/CAPRI-Net/SECAD-Net, which take implicit or "surface" data. ReShape's STL-first pipeline therefore cannot lean on an established learned method from this survey.
- **Design Intent mode.** The survey confirms that the community's preferred editable output is a sketch-and-extrude sequence (pp. 2, 4, 9–10), because it avoids direct B-rep validity problems. For ReShape this supports a feature-tree output built from sketch + extrude (and Boolean) operations, with explicit 2D constraint graphs (SketchGraphs-style, p. 11) as the representation for design intent. Point2Cyl's "extrusion cylinder" (base/barrel segmentation, axis, centre, profile) is a geometric decomposition that ReShape can reproduce with classical fitting: segment barrel faces, fit a common extrusion axis, project to a 2D profile.
- **As-Is mode.** No surveyed method handles geometry that is no longer exactly analytic; the survey only names noise and uneven sampling as point-cloud problems. As-Is reconstruction (freeform/NURBS fitting of FEA-deformed surfaces) must rely on classical reverse-engineering literature, e.g. refs [33] and [44].
- **Validation metrics.** The metric list is directly reusable for ReShape's test harness: CD and HD between input mesh and reconstructed B-Rep (sampled), normal consistency, edge chamfer distance (sharp-edge fidelity), segmentation IoU with Hungarian matching (face-segmentation quality), a Valid/sealed-solid ratio and an executable/invalid ratio for generated feature trees.
- **Test corpora.** ABC (P13), Fusion 360 Gallery (P14), CC3D/CC3D-ops and MFCAD++ are candidate ground-truth sources; Fusion 360 Gallery and CC3D-ops provide construction history, MFCAD++ provides machining-feature labels relevant to mechanical parts.
- **Training-data reality.** All surveyed methods require large labelled datasets and GPU training; this, together with the fixed stack, argues against learning-based reconstruction in ReShape's first versions.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

- **NumPy/SciPy**: CD/HD/ECD via `scipy.spatial.cKDTree` nearest-neighbour queries; Hungarian matching for segmentation IoU via `scipy.optimize.linear_sum_assignment`; normal angle errors and axis errors (Eqs. 2, 4) in NumPy; JSD on voxel occupancy histograms; MMD/COV on sets of shapes. Extrusion-cylinder style fitting (axis from barrel normals via SVD/`scipy.linalg.svd`, profile projection) is classical least squares.
- **trimesh**: `trimesh.sample.sample_surface` for point sampling of meshes; `trimesh.graph.facets` for planar regions. Per the stack capability report, `trimesh.proximity.closest_point` fails without `rtree`, so point-to-mesh distances should use `cKDTree` on dense samples or OCC.
- **OpenCascade**: `BRepCheck_Analyzer` for the Valid (sealed solid) criterion; `BRepMesh_IncrementalMesh` to tessellate reconstructed B-Reps before sampling; `brepgprop` for volumes; `BRepClass3d_SolidClassifier` for inside/outside tests; `BRepPrimAPI_MakePrism` and `BRepAlgoAPI_Fuse/Cut/Common` for executing sketch-extrude sequences (all listed "yes" in the stack report).
- **Custom development**: any learned model (Transformers, diffusion, GNNs) is out of scope: no ML framework is installed and the survey gives no implementable detail. Only the metric definitions and representation ideas are transferable.

## 12. Key cited references worth following

- 8. Koch, S.; Matveev, A.; Jiang, Z.; Williams, F.; Artemov, A.; Burnaev, E.; Alexa, M.; Zorin, D.; Panozzo, D. ABC: A big CAD model dataset for geometric deep learning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Long Beach, CA, USA, 16–20 June 2019; pp. 9601–9611. — Ground-truth B-Rep/mesh corpus (reviewed as P13).
- 9. Willis, K.D.; Pu, Y.; Luo, J.; Chu, H.; Du, T.; Lambourne, J.G.; Solar-Lezama, A.; Matusik, W. Fusion 360 gallery: A dataset and environment for programmatic CAD construction from human design sequences. ACM Trans. Graph. TOG 2021, 40, 1–24. — Construction-history ground truth (reviewed as P14).
- 13. Guo, H.; Liu, S.; Pan, H.; Liu, Y.; Tong, X.; Guo, B. Complexgen: CAD reconstruction by B-rep chain complex generation. ACM Trans. Graph. TOG 2022, 41, 1–18. — Direct B-rep (faces/edges/corners with topology) from point data.
- 30. Uy, M.A.; Chang, Y.Y.; Sung, M.; Goel, P.; Lambourne, J.G.; Birdal, T.; Guibas, L.J. Point2Cyl: Reverse engineering 3D objects from point clouds to extrusion cylinders. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), New Orleans, LA, USA, 19–24 June 2022; pp. 11850–11860. — Source of Eqs. (1)–(7) and the extrusion-cylinder decomposition.
- 26. Li, P.; Guo, J.; Zhang, X.; Yan, D.M. SECAD-Net: Self-supervised CAD reconstruction by learning sketch-extrude operations. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Vancouver, BC, Canada, 18–22 June 2023; pp. 16816–16826. — Sketch-extrude recovery from raw geometry.
- 45. Xu, X.; Peng, W.; Cheng, C.Y.; Willis, K.D.; Ritchie, D. Inferring CAD modeling sequences using zone graphs. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Nashville, TN, USA, 20–25 June 2021; pp. 6062–6070. — Infers extrusion sequences from a B-rep; relevant once ReShape has a B-Rep.
- 115. Dupont, E.; Cherenkova, K.; Kacem, A.; Ali, S.A.; Arzhannikov, I.; Gusev, G.; Aouada, D. Cadops-net: Jointly learning CAD operation types and steps from boundary-representations. In Proceedings of the 2022 International Conference on 3D Vision (3DV), Prague, Czech Republic, 12–15 September 2022; pp. 114–123. — Operation-type/step labels on B-rep faces (CC3D-ops).
- 118. Colligan, A.R.; Robinson, T.T.; Nolan, D.C.; Hua, Y.; Cao, W. Hierarchical CADNet: Learning from B-reps for machining feature recognition. Comput.-Aided Des. 2022, 147, 103226. — MFCAD++ and machining features of mechanical parts.
- 33. Buonamici, F.; Carfagni, M.; Furferi, R.; Governi, L.; Lapini, A.; Volpe, Y. Reverse engineering modeling methods and tools: A survey. Comput.-Aided Des. Appl. 2018, 15, 443–464. — Classical (non-learning) reverse engineering survey; closer to ReShape's stack.
- 44. Benkő, P.; Várady, T. Segmentation methods for smooth point regions of conventional engineering objects. Comput.-Aided Des. 2004, 36, 511–523. — Classical segmentation of engineering objects.
- 121. Cazals, F.; Pouget, M. Estimating differential quantities using polynomial fitting of osculating jets. Comput. Aided Geom. Des. 2005, 22, 121–146. — Jet fitting for normals/curvature; baseline in Table 3 and in P13.
- 84. Xu, X.; Lambourne, J.G.; Jayaraman, P.K.; Wang, Z.; Willis, K.D.; Furukawa, Y. BrepGen: A B-rep Generative Diffusion Model with Structured Latent Geometry. arXiv 2024, arXiv:2401.15563. — Shows how often learned B-Reps fail to be closed solids.

## 13. Open questions and items needing verification

- Exact definitions of $K$, $W$, $f_\beta$, $S/\mathcal{S}$, $\Pi$, $\hat s_k$ and of bold $\mathbf{1}(\cdot)$ in Eqs. (1)–(7) must be taken from Point2Cyl [30]; the survey's versions contain typos.
- The meaning of "The scale of the CD, HD, and ECD is $10^2$" (Table 4) and the unit/scaling of Median CD (Table 8) are not stated; check the source papers before comparing ReShape numbers to them.
- Whether Table 4's DeepCAD row refers to point-cloud input or autoencoding is not stated.
- Fig. 2's counted quantity is undefined.
- "23,500 K" for the CSGNet synthetic dataset (Table 1) is ambiguous.
- No surveyed method was checked by the survey for dimensional accuracy against a tolerance; whether any of them meets engineering tolerances is open.
