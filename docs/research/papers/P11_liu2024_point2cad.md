# P11 — Point2CAD: Reverse Engineering CAD Models from 3D Point Clouds

| Field | Value |
|---|---|
| Citation key | Liu2024 |
| Authors | Yujia Liu (ETH Zürich), Anton Obukhov (ETH Zürich), Jan Dirk Wegner (University of Zürich), Konrad Schindler (ETH Zürich) |
| Title | Point2CAD: Reverse Engineering CAD Models from 3D Point Clouds |
| Venue | CVPR (the watermark names CVPR; proceedings pages 3763–3772 are printed in the page footers). Per the Crossref record supplied with the assignment: CVPR 2024, pp. 3763–3772 |
| Year | Not printed in this PDF (Crossref: 2024) |
| DOI | Not printed in this PDF (Crossref: 10.1109/CVPR52733.2024.00361) |
| Local file | `references/Papers/11 — Point2CAD Reverse Engineering CAD Models from 3D Point Clouds.pdf` (local only, not in Git) |
| Version read | Computer Vision Foundation Open Access version. The header states it equals the accepted version except for the watermark, and the final version is on IEEE Xplore (p. 1). Code URL printed: https://github.com/YujiaLiu76/point2cad (p. 1) |
| Page mapping | PDF p. 1 = proceedings p. 3763 … PDF p. 10 = p. 3772 |
| Pages read | 1–10 of 10 (rendered to PNG at 200 dpi because the Read tool refused the PDF; Fig. 4 and Tables 1–5 re-rendered at 300–450 dpi) |
| Review status | Fully reviewed (main paper only; the supplementary material it refers to is not in the PDF) |

## 1. Problem addressed

The goal is to reverse engineer a complete CAD model (surfaces, edges, corners and their topology) from a raw 3D point cloud, including freeform surfaces (Abstract, p. 1; Sec. 1, p. 2). The authors argue that earlier work treats geometrically complex freeform fitting and topologically complex assemblies of simple surfaces separately. Freeform fitting methods mostly stop before assembling a full B-rep ([8], [39], [47]), and learning-based end-to-end methods such as ComplexGen [9] produce geometry and topology that can be inconsistent, for example edges that do not lie on their surfaces (Sec. 1, p. 2; Sec. 3, p. 3; Sec. 4.4, p. 7). Terminology: surface (2D), edge (1D), corner (0D) (footnote 1, p. 2).

## 2. Proposed methodology

A modular, hybrid pipeline: neural networks are used only where needed, and well-understood analytic operations are kept classical (Sec. 3, pp. 3–4). Stages (Sec. 3, p. 3; Fig. 1, p. 1):

1. Segmentation: partition the point cloud into clusters, one per topological face, with an existing pretrained network (ParSeNet [39] or HPNet [47]), or with ground-truth labels as an oracle (Sec. 4, p. 5).
2. Surface fitting per cluster, hybrid: closed-form fits of standard primitives (plane, sphere, cylinder, cone) plus a new implicit neural representation (INR) for freeform surfaces. The type is chosen by exhaustive comparison, not by the network's type prediction (Sec. 3.1, p. 4).
3. Extension and clipping: identify the effective area of each (infinite or extrapolated) surface, keeping enough margin that adjacent surfaces still intersect (Sec. 3, p. 3).
4. Edges: pairwise surface intersection gives topologically plausible edges; parts not supported by input points are removed (Sec. 3, p. 3).
5. Corners: pairwise intersection of edges gives corners; edges are clipped with them (Sec. 3, p. 3).

The output is a B-rep with analytic surfaces for the faces, compatible edges and corners, and adjacency matrices that encode the topology (Sec. 3, p. 3).

### Learned vs classical components

| Component | Nature | Locator |
|---|---|---|
| Point-cloud segmentation into face clusters | Learned, pretrained (ParSeNet or HPNet); oracle GT labels as alternative | Sec. 3, p. 3; Sec. 4, p. 5 |
| Surface type classification | Network prediction deliberately not used; replaced by fitting every type and comparing errors | Sec. 3.1, p. 4 |
| Plane / sphere / cylinder / cone fitting | Classical closed-form fitting; parameterizations as in [39], details in sup. mat. A2 | Sec. 3.1, p. 4 |
| Freeform surface (INR) | Neural network architecture, but pure test-time optimization per surface from random initialization; no learned prior | Sec. 3, p. 3; Sec. 3.2, p. 5 |
| Surface extension, tessellation, mesh intersection, re-meshing, edge/corner computation, clipping | Classical geometry on triangle meshes | Sec. 3.3, p. 5 |

The authors' conclusion is that the main role of learning in CAD reconstruction is segmentation, and the later steps are adequately solved by classical geometry (Sec. 5, p. 8).

## 3. Mathematical foundation

The main text contains only two numbered equations, both evaluation metrics (Eqs. 1–2, p. 6). No fitting objective, loss function, primitive parameterization or selection threshold is written as an equation in the main paper. They are either deferred to the supplementary material (A1 notation, A2 primitive parameterizations, A3 topology algorithm) or not given at all (see Sec. 13). What the paper does specify:

### 3.1 Standard primitives

Planes, spheres, cylinders and cones. Their exact parameterizations are taken from ParSeNet [39] and given in sup. mat. A2 (Sec. 3.1, p. 4). The fitting formulations are therefore not in this PDF. The paper describes them only as admitting efficient closed-form fitting (Sec. 3, p. 3).

### 3.2 Surface-type selection rule

Using the segmentation network's predicted type can harm reconstruction because the prediction is not always correct. Instead every primitive type, including the INR, is fitted to each cluster, and the simplest model with the lowest reconstruction error is selected (Sec. 3.1, p. 4). The main text gives no numerical threshold, no complexity ordering and no tie-break rule.

### 3.3 Freeform surface INR

Stated requirements (Sec. 3.2, p. 4): (1) resilience to noise; (2) an inverse mapping, so that the latent space can be traversed; (3) flexible interpolation for high fidelity without over-smoothing; (4) strong regularization in extrapolation, giving smooth plausible margins for later intersection; (5) fast, low-cost fitting.

Architecture (Sec. 3.2, pp. 4–5; Fig. 4, p. 5):

- One autoencoder per surface, fitted independently. 3D points $(X,Y,Z)$ pass through a 1-layer MLP encoder to a 2D bottleneck, the manifold coordinates $(u,v)$, and a matching decoder maps back to $(X,Y,Z)$. A single hidden layer is justified by citing [13] (Sec. 3.2, p. 4).
- The hidden layer mixes activations: some neurons use sinusoidal activation (SIREN-like [40]), the rest SiLU [12]. The authors report that this combination emerges as faithful in interpolation and smooth in extrapolation without any dedicated coordination mechanism (Sec. 3.2, p. 4). The numbers of neurons, the sine/SiLU split and sine frequency scaling are not given in the main text.
- The latent space is regularized to the square $[-1,1]\times[-1,1]$. Open and closed surfaces, independently in $u$ and $v$, are supported by pre-configured routing (Sec. 3.2, p. 5).
- From the block diagram only (Fig. 4, p. 5; the text does not describe these blocks): the encoder's last linear layer outputs four values $U_1,U_2,V_1,V_2$. A switch controlled by flags $U_{closed}$/$V_{closed}$ routes them either to an "atan2, div $\pi$" block (closed direction, presumably $u=\operatorname{atan2}(U_1,U_2)/\pi$) or to a "tanh" block (open direction). The decoder inverts this with "mul $\pi$, cos, sin" (closed) or "split" (open) blocks before its linear, sine/SiLU, linear layers. The exact argument order of atan2 and the meaning of "split" are not stated.

Optimization (Sec. 3.2, p. 5): template INR weights are initialized randomly for each surface; mini-batch (or full-batch) descent with Adam [18], 1000 steps, a learning-rate warm-up of 50 steps, then linear decay to zero at the last step. The full optimization takes a few seconds on a single GPU (model not stated), and several surfaces can be fitted in parallel. The training loss is not written anywhere in the main text. Reviewer interpretation: for an autoencoder the obvious candidate is a point reconstruction error between input and decoded points, but this is not stated.

Extension for intersection (Sec. 3.2, p. 5): all cluster points are encoded into $uv$, and the $uv$ bounding box is stored with the autoencoder. For closed dimensions the range is reset to $[-1,1]$. The bounding box is enlarged by 10 % in both dimensions and decoded to produce the extended surface samples.

Inspiration and ablated alternatives (Fig. 3, p. 4; Sec. 3.2, p. 4):

- UMAP [28] gives the manifold and its inverse but not a smooth analytic representation.
- ReLU [7] has a low-frequency bias [33] and is piecewise linear.
- SiLU is smoother but still has the low-frequency bias.
- SiLU with positional encoding [29] fixes the bias but adds artifacts from the fixed set of frequencies.
- SIREN [40] fits precisely but extrapolates poorly.

### 3.4 Topology reconstruction

The authors call deterministic geometric methods necessary, because independent edge detection cannot guarantee complete edges consistent with the surfaces (Sec. 3.3, p. 5). Analytic intersection of multiple freeform surfaces is described as extremely complicated and potentially unstable, so a generic solver on triangle meshes is used instead (Sec. 3.3, p. 5):

1. Each infinite primitive is trimmed to a margin of width $\epsilon$ around its supporting points (value not given in the main text). INR surfaces are extended as above. Each surface is then meshed by tessellation and triangulation.
2. For each meshed surface, all intersecting surfaces are found. Pairwise mesh intersections give polyline edges, and the surfaces are re-meshed along those edges.
3. Adjacent edge polylines are intersected to get corner points, which then trim the edges (the edges still overhang because they came from unclipped surfaces).
4. Parts not supported by input points are removed (Sec. 3, p. 3). The support criterion is not specified in the main text.

The detailed algorithm is in sup. mat. A3 (p. 5). The authors note that this discretization temporarily side-steps the B-rep format. They state that computing the true analytic intersections from the discrete approximations is possible and leave it for future work (Sec. 3.3, p. 5).

### 3.5 Evaluation metrics

Residual error (Sec. 4.2, pp. 5–6). Reconstructed and ground-truth surfaces are put in correspondence by Hungarian matching. Points are densely sampled on each ground-truth surface and projected onto the reconstructed surface:

$$
Err_i=\frac{1}{N_i}\sum_{\mathbf s_{i,k}\in S_i^{gt}} d(\mathbf s_{i,k},S_i^{r}), \tag{1}
$$

- $N_i$: number of sampled points on surface $i$.
- $\mathbf s_{i,k}$: $k$-th sample on the $i$-th ground-truth surface $S_i^{gt}$.
- $S_i^{r}$: the matched reconstructed surface.
- $d(\cdot,\cdot)$: Euclidean distance between a sample and its projection on $S_i^r$.

The model-level error is $Err=\frac{1}{M}\sum_{i=1}^{M}Err_i$ over the $M$ surfaces (p. 6).

P-coverage (p. 6), the fraction of input points covered by the reconstruction:

$$
Pcov=\frac{1}{|P|}\sum_{k=1}^{|P|}\mathbb I\{d(p_k,S^{r})\le r\}, \tag{2}
$$

- $|P|$: number of input points.
- $S$ (printed as $S^r$ in the formula): all reconstructed surfaces.
- $r=0.01$, "following previous works".

Surface precision / recall / F-score: adopted from ComplexGen [9]. A reconstructed surface is a true positive if its distance to the closest ground-truth surface is below the threshold $\theta$ (p. 6). The surface-to-surface distance is not defined in the main text.

Edge and corner precision / recall / F-score are computed analogously on the edges from pairwise surface intersection and on the corners from edge intersection (p. 6). Thresholds: $\theta_{surface}\in\{0.08,0.06,0.03\}$, $\theta_{edge}\in\{0.05,0.03,0.02\}$, $\theta_{corner}\in\{0.03,0.02,0.01\}$, chosen so that corner < edge < surface (Table 5 caption, p. 8).

Chamfer distance: both the whole reconstructed model and the ground-truth object are sampled, and the chamfer distance between the two point sets is computed (p. 6). No formula, sample count or squared/unsquared convention is given.

Units are not stated for any threshold. Reviewer interpretation: they are presumably in normalized model coordinates, as is usual on ABC.

## 4. Inputs and outputs

- Input: an unstructured 3D point cloud (ABC samples). For the "GT" setup, ground-truth per-point face labels are also used (Sec. 4, p. 5). Normals are not mentioned as an input in the main text.
- Intermediate: a clustering; one fitted surface per cluster (analytic primitive or INR); a meshed and extended version of each surface.
- Output: a B-rep-like model with surfaces, polyline edges, corner points and adjacency matrices (Sec. 3, p. 3). The edges and clipped surfaces come from mesh intersection, so the final boundaries are discrete. The authors acknowledge this side-steps the B-rep format (Sec. 3.3, p. 5).

## 5. Algorithm steps

Pseudocode in the reviewer's words; the detailed version is in sup. mat. A3, which is not available:

```
Input: point cloud P
1. labels <- pretrained segmenter(P)            # ParSeNet or HPNet; or GT labels
2. for each cluster C_j:
       candidates <- {plane, sphere, cylinder, cone fitted in closed form (params as in [39]),
                      INR(C_j) with open/closed routing}
       S_j <- simplest candidate with lowest reconstruction error   # rule only, no threshold given
3. for each S_j:
       if primitive: trim the infinite surface to a margin eps around the supporting points
       if INR: encode C_j -> uv, take the bounding box (closed dims -> [-1,1]),
               enlarge by 10 %, decode a uv grid -> 3D samples
       tessellate and triangulate -> mesh T_j
4. for each pair (T_j, T_k) that intersects:
       polyline edge e_jk <- mesh-mesh intersection
   re-mesh each T_j along its edges; remove parts not supported by input points
5. for each pair of adjacent edges: corner <- polyline intersection
   trim edges at corners
Output: surfaces, edges, corners, adjacency matrices
```

INR fitting (Sec. 3.2, p. 5): random init → Adam, 1000 steps, 50-step LR warm-up, linear decay to 0 → store the encoder, decoder and $uv$ bounding box.

## 6. Computational complexity

- INR fitting takes a few seconds per surface on one GPU and can run in parallel across surfaces (Sec. 3.2, p. 5).
- No timings are given for segmentation, primitive fitting, meshing, intersection or the full pipeline, and none for model size. The authors claim that avoiding parameter-heavy networks where possible makes the method computationally less demanding (Sec. 3, p. 4), but they give no numbers.
- Pairwise intersection is done for each meshed surface against all surfaces it intersects (Sec. 3.3, p. 5). The candidate-pair search strategy is not described. Reviewer interpretation: quadratic in the number of surfaces unless a bounding-box filter is used.

## 7. Accuracy and robustness (as reported)

- Per-surface freeform fitting (Table 1, p. 7): Res-err 0.002 (open) and 0.003 (closed) against 0.006/0.008 for ParseNet and 0.021/0.023 for ComplexGen. P-coverage 0.999/0.998.
- Noise (Table 2, p. 7): with $\sigma=0.05$ the INR keeps the lowest Res-err (0.011 open, 0.013 closed), but P-coverage of all variants falls to about 0.51–0.59. Reviewer interpretation: the coverage radius $r=0.01$ is much smaller than the noise, so this drop is expected. The units of $\sigma$ are not stated.
- Extrapolation (Table 3, p. 7): with margin $c=10\%$ (the setting used by Point2CAD), Res-err is 0.0156 against 0.0376 for SIREN and 0.0565 for SiLU.
- Full models (Tables 4–5, pp. 7–8): with a predicted segmentation, Point2CAD is best on most metrics. With GT segmentation it is clearly better still. The authors read this as headroom: the method will improve as segmentation improves (Sec. 4.4, p. 7).
- Sensitivity: the method depends on segmentation quality, and outliers in a cluster degrade both fitting and topology (Sec. 5 "Limitations", p. 8).

## 8. Experimental methodology and results

Dataset (Sec. 4.1, p. 5): the ABC dataset [19] (about 1,000,000 CAD models), using the same split as ParSeNet, in which every model contains at least one freeform surface. The number of test models and the number of points per model are not given in the main text.

Setups (Sec. 4, p. 5): "Point2CAD GT" uses ground-truth segmentation, to isolate the effect of sampling sparsity and noise. "Point2CAD ⟨method⟩" runs on ParSeNet [39] or HPNet [47] clusters.

Baselines: ComplexGen [9] and ParseNet [39] for freeform fitting. Both represent a freeform surface as a 20×20 control-point grid regardless of scale (Sec. 4.3, p. 6). ComplexGen [9] is also the baseline for full CAD reconstruction (Sec. 4.4, p. 7). ComplexGen needs the whole cloud, so for per-cluster evaluation it is run on the full cloud and the predicted surface nearest to the queried cluster is used (Sec. 4.3, pp. 6–7). The freeform comparison is averaged over a subset of ABC freeform surfaces of unstated size (p. 7).

Table 1 — surface fitting (p. 7):

| Method | Open Res-err ↓ | Open P-cover ↑ | Closed Res-err ↓ | Closed P-cover ↑ |
|---|---|---|---|---|
| ComplexGen | 0.021 | 0.938 | 0.023 | 0.900 |
| ParseNet | 0.006 | 0.930 | 0.008 | 0.902 |
| Ours (INR) | 0.002 | 0.999 | 0.003 | 0.998 |

Table 2 — INR activation ablation with and without input noise (p. 7):

| Noise | Activation | Open Res-err ↓ | Open P-cover ↑ | Closed Res-err ↓ | Closed P-cover ↑ |
|---|---|---|---|---|---|
| $\sigma=0.05$ | ReLU | 0.016 | 0.519 | 0.018 | 0.509 |
| | SiLU | 0.024 | 0.522 | 0.030 | 0.543 |
| | SiLU+PosEnc | 0.014 | 0.561 | 0.015 | 0.516 |
| | SIREN | 0.012 | 0.524 | 0.014 | 0.521 |
| | Ours | 0.011 | 0.585 | 0.013 | 0.581 |
| No noise | ReLU | 0.006 | 0.986 | 0.008 | 0.981 |
| | SiLU | 0.020 | 0.905 | 0.023 | 0.887 |
| | SiLU+PosEnc | 0.004 | 0.992 | 0.007 | 0.982 |
| | SIREN | 0.003 | 0.996 | 0.006 | 0.990 |
| | Ours | 0.002 | 0.999 | 0.003 | 0.998 |

Table 3 — Res-err under margin extrapolation by a fraction $c$ of the model diameter (p. 7). Protocol: fit on a central subset of a freeform patch and leave a margin of $c$ % for extrapolation evaluation (Sec. 4.3, p. 7).

| Res-err ↓ | $c=0\%$ | $c=10\%$ (used) | $c=20\%$ |
|---|---|---|---|
| SiLU | 0.0582 | 0.0565 | 0.0714 |
| SIREN | 0.0195 | 0.0376 | 0.1205 |
| Ours | 0.0052 | 0.0156 | 0.0474 |

Table 4 — geometric evaluation of reconstructed CAD models (p. 7):

| Method | Segmentation | Res-err ↓ | P-cover ↑ | Chamfer ↓ |
|---|---|---|---|---|
| ComplexGen | N/A | 0.020 | 0.950 | 0.042 |
| Point2CAD | ParSeNet | 0.018 | 0.942 | 0.017 |
| Point2CAD | HPNet | 0.020 | 0.937 | 0.018 |
| Point2CAD | GT | 0.011 | 0.968 | 0.016 |

Without the final clipping, P-coverage rises to 0.956 (ParSeNet), 0.953 (HPNet) and 0.971 (GT). The authors attribute ComplexGen's higher coverage to its many spurious surfaces, and note that ComplexGen does not trim (Sec. 4.4, p. 7).

Table 5 — precision / recall / F-score (p. 8):

| Element | θ | Method (segmentation) | Precision | Recall | F-score |
|---|---|---|---|---|---|
| Surfaces | 0.08 | ComplexGen | 0.732 | 0.732 | 0.731 |
| | | Point2CAD (ParSeNet) | 0.817 | 0.750 | 0.782 |
| | | Point2CAD (HPNet) | 0.836 | 0.745 | 0.788 |
| | | Point2CAD (GT) | 0.976 | 0.920 | 0.947 |
| Surfaces | 0.06 | ComplexGen | 0.633 | 0.641 | 0.637 |
| | | Point2CAD (ParSeNet) | 0.764 | 0.693 | 0.727 |
| | | Point2CAD (HPNet) | 0.796 | 0.695 | 0.742 |
| | | Point2CAD (GT) | 0.962 | 0.898 | 0.929 |
| Surfaces | 0.03 | ComplexGen | 0.370 | 0.388 | 0.379 |
| | | Point2CAD (ParSeNet) | 0.624 | 0.562 | 0.591 |
| | | Point2CAD (HPNet) | 0.697 | 0.593 | 0.641 |
| | | Point2CAD (GT) | 0.873 | 0.801 | 0.836 |
| Edges | 0.05 | ComplexGen | 0.620 | 0.576 | 0.597 |
| | | Point2CAD (ParSeNet) | 0.636 | 0.596 | 0.615 |
| | | Point2CAD (HPNet) | 0.637 | 0.586 | 0.611 |
| | | Point2CAD (GT) | 0.863 | 0.774 | 0.816 |
| Edges | 0.03 | ComplexGen | 0.421 | 0.397 | 0.409 |
| | | Point2CAD (ParSeNet) | 0.523 | 0.486 | 0.504 |
| | | Point2CAD (HPNet) | 0.526 | 0.473 | 0.498 |
| | | Point2CAD (GT) | 0.766 | 0.673 | 0.717 |
| Edges | 0.02 | ComplexGen | 0.291 | 0.279 | 0.285 |
| | | Point2CAD (ParSeNet) | 0.440 | 0.414 | 0.427 |
| | | Point2CAD (HPNet) | 0.449 | 0.397 | 0.421 |
| | | Point2CAD (GT) | 0.686 | 0.597 | 0.639 |
| Corners | 0.03 | ComplexGen | 0.667 | 0.633 | 0.650 |
| | | Point2CAD (ParSeNet) | 0.661 | 0.641 | 0.651 |
| | | Point2CAD (HPNet) | 0.646 | 0.613 | 0.629 |
| | | Point2CAD (GT) | 0.780 | 0.696 | 0.736 |
| Corners | 0.02 | ComplexGen | 0.483 | 0.454 | 0.468 |
| | | Point2CAD (ParSeNet) | 0.553 | 0.529 | 0.541 |
| | | Point2CAD (HPNet) | 0.549 | 0.521 | 0.535 |
| | | Point2CAD (GT) | 0.704 | 0.662 | 0.661 |
| Corners | 0.01 | ComplexGen | 0.217 | 0.203 | 0.210 |
| | | Point2CAD (ParSeNet) | 0.398 | 0.392 | 0.395 |
| | | Point2CAD (HPNet) | 0.389 | 0.386 | 0.388 |
| | | Point2CAD (GT) | 0.581 | 0.515 | 0.546 |

Reviewer note: the GT corner F-score at $\theta=0.02$ (0.661) is lower than the harmonic mean of the printed precision and recall (about 0.68). This may be a typo, or F-scores may be averaged per model. The paper does not say how the averaging is done.

The authors summarize that HPNet-based Point2CAD gives the best overall surface performance and that GT segmentation gives the best results (Sec. 4.4, p. 8). Qualitatively, Fig. 5 (p. 6) compares input points, ground truth, ComplexGen and Point2CAD with HPNet, ParSeNet and GT segmentations on five ABC models. ComplexGen outputs are often invalid, meaning predicted geometry and topology are inconsistent (Sec. 4.4, p. 7).

## 9. Limitations

### 9.1 Stated by the authors

- Sensitive to segmentation quality; outliers in a cluster harm surface fitting and topology reconstruction (Sec. 5, p. 8).
- Not end-to-end trainable, by design (Sec. 5, p. 8).
- The topology step works on meshes and so temporarily side-steps the B-rep format. True analytic intersections are left for future work (Sec. 3.3, p. 5).
- P-coverage is slightly below ComplexGen because Point2CAD trims surface margins (Sec. 4.4, p. 7).
- The network's predicted surface type is unreliable, which is why it is not used (Sec. 3.1, p. 4).
- Future work: use the INR in a feedback loop to drive the point-cloud partitioning, and bring back learned priors or end-to-end training (Sec. 5, p. 8).

### 9.2 Observed by the reviewer (interpretation)

- The primitive set lacks torus, surfaces of revolution/extrusion and fillet/blend surfaces. These would be classified as freeform (INR).
- The INR is a neural map, not a NURBS. It cannot be exported to STEP or edited in CAD without a further conversion that the paper does not discuss.
- Final edges are polylines from mesh intersection and trimming is mesh-based. The result is not an exact, watertight B-rep, and solid validity is not evaluated.
- Every metric uses unit-free thresholds. There is no tolerance-based statement such as maximum deviation in mm.
- Evaluation covers ABC synthetic samples only. Noise is tested only in the per-surface INR ablation, not on full models. No scanned or real data are used.
- Reproducibility of the main text alone is limited: missing are the loss, layer widths, sine/SiLU ratio, learning rate, batch size, margin $\epsilon$, selection rule details, support criterion and test-set size.
- No design constraints (parallelism, coaxiality, tangency) are imposed or recovered.

## 10. Relevance to ReShape (reviewer interpretation)

- Pipeline template. Segment, fit per segment with model selection, extend, intersect pairwise, trim by point support, compute corners: this is the canonical B-rep reconstruction chain, and the paper is evidence that the post-segmentation steps can be fully classical. For ReShape (no ML frameworks) the key transferable message is that segmentation is the hard part. ReShape's input is a triangle mesh with connectivity, which supports classical segmentation (dihedral angles, curvature, region growing) better than a raw point cloud does.
- Model selection. The paper's rule (fit all types, keep the simplest with the lowest error; Sec. 3.1, p. 4) fits both ReShape modes. ReShape needs an explicit tolerance-based form of it, for example: keep the simplest type whose max/RMS deviation is within tolerance. The paper gives no threshold to copy.
- Design Intent mode. Analytic primitives are fitted unconstrained. ReShape would add constraint detection and snapping (parallel, coaxial, equal radius) after this stage, which the paper does not cover.
- As-Is mode. FEA-deformed analytic faces fail the primitive fits and fall back to freeform. That is the desired behaviour, but ReShape must use a B-spline representation instead of the INR (see Sec. 11). The INR's design requirement of smooth, plausible extrapolation over a margin (Table 3) is directly relevant: a freeform fit for As-Is faces must extend well enough for robust intersection with neighbours, and plain B-spline polynomial extrapolation is known to behave poorly here (reviewer judgement).
- Evaluation protocol. Residual error (Eq. 1), P-coverage (Eq. 2), Chamfer distance and the precision/recall/F-score of surfaces, edges and corners under graded thresholds are a usable benchmark template for ReShape's test suite. They should be complemented by absolute deviation tolerances and B-rep validity checks.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

Assessment of the classical parts and whether OpenCascade can replace the paper's mesh-based intersection. Names marked "yes" are listed as available in `docs/research/support/stack_capability_report.md`.

| Pipeline part | Paper's approach | ReShape-stack replacement | Feasibility |
|---|---|---|---|
| Segmentation | Pretrained ParSeNet / HPNet | Not reproducible (no ML framework). Custom classical mesh segmentation: dihedral-angle and curvature region growing, using `trimesh.graph.face_adjacency`, `trimesh.graph.connected_components`, `trimesh.curvature.vertex_defects` (yes; `discrete_mean_curvature_measure` fails without `rtree` per the probe) | Custom development |
| Plane / sphere / cylinder / cone fit | Closed form, params of [39] (sup. mat.) | NumPy SVD (plane), algebraic sphere fit, `scipy.optimize.least_squares` (yes) for cylinder/cone refinement; `trimesh.points.plane_fit`, `trimesh.nsphere.fit_nsphere` (yes) | NumPy/SciPy, straightforward |
| Freeform fit | INR autoencoder on a GPU | B-spline least squares: custom sparse LS with `scipy.interpolate.BSpline` / `scipy.sparse` (yes), or `GeomPlate_BuildPlateSurface` + `GeomPlate_MakeApprox` (yes; accepts scattered points per the probe). Gridded data only: `GeomAPI_PointsToBSplineSurface` (yes). Parameterization of scattered points needs custom work (see P10) | Custom + OCC. The INR itself is not reproducible in the fixed stack; a NumPy MLP with hand-written Adam would be possible but is not recommended |
| Surface extension | Trim infinite primitive to margin $\epsilon$; INR $uv$ box +10 % | Analytic: `Geom_Plane`, `Geom_CylindricalSurface`, `Geom_ConicalSurface`, `Geom_SphericalSurface` (yes) are natively unbounded or periodic, so no margin is needed before intersection. B-spline extension: candidate OCCT API (to be verified), e.g. a GeomLib surface-extension routine; or refit on an enlarged parameter domain with fairness regularization | OCC for analytic; custom for freeform |
| Tessellation | Generic mesher | `BRepMesh_IncrementalMesh` (yes). Only needed for support tests and visualization in an OCC route | OCC |
| Pairwise surface intersection | Mesh-mesh intersection → polylines, then re-meshing | Exact curves: `GeomAPI_IntSS`, `GeomInt_IntSS`, `IntAna_QuadQuadGeo` (closed form for quadric pairs), `BRepAlgoAPI_Section` (all yes). The probe shows plane×cylinder → circle/ellipse/lines, cylinder×cylinder → B-spline curves | OCC. Mesh-mesh intersection is not easily available in the stack anyway: trimesh's boolean backend `manifold3d` is not installed |
| Clipping / trimming by support | Remove mesh parts without input-point support | Split extended faces by each other with `BRepAlgoAPI_Splitter`, `BOPAlgo_Builder` or `BOPAlgo_CellsBuilder` (yes). Keep cells supported by mesh samples (custom test: sample the cell, `scipy.spatial.cKDTree` distance to the input). Assemble with `BOPAlgo_MakerVolume` or `BRepBuilderAPI_Sewing` + `BRepBuilderAPI_MakeSolid` (yes; both passed the probe) | OCC + custom support criterion |
| Corners | Intersect edge polylines | Produced as vertices by the Boolean/splitting operators. Explicitly: `IntTools_EdgeEdge`, `GeomAPI_ExtremaCurveCurve` (yes) | OCC |
| Topology / adjacency | Adjacency matrices | `TopExp_Explorer`, `topexp`, `TopTools_IndexedDataMapOfShapeListOfShape` (yes) | OCC |
| Validation | None reported | `BRepCheck_Analyzer`, `ShapeFix_Shape`, `ShapeAnalysis_FreeBounds` (yes) | OCC |

Reviewer judgement on OCC versus mesh-based intersection:

- Every classical stage after segmentation (extension of analytic surfaces, pairwise intersection, trimming, corners, adjacency) can be reproduced with OpenCascade and gives an exact B-rep. That is the "true analytic intersection" the authors left for future work (Sec. 3.3, p. 5).
- The main risk is near-tangent intersections. The capability probe shows `GeomAPI_IntSS` returning 1, 2 or 0 curves for a plane/cylinder pair moved by $10^{-6}$ around tangency. Tangent configurations are common in fillets and in deformed As-Is geometry, so ReShape needs tolerance-aware handling there, such as snapping near-tangent pairs or intersecting with relaxed tolerances.
- The paper's mesh route avoids exact-solver failures but produces polylines that ReShape would have to re-fit as curves anyway.
- Freeform–freeform intersections via `GeomAPI_IntSS` return approximated B-spline curves. Their robustness on extended, extrapolated B-spline patches should be tested early.

## 12. Key cited references worth following

(Given exactly as printed in the reference list, pp. 9–10.)

- [9] Haoxiang Guo, Shilin Liu, Hao Pan, Yang Liu, Xin Tong, and Baining Guo. ComplexGen: CAD reconstruction by B-rep chain complex generation. ACM TOG, 41(4):1–18, 2022. — Main baseline; source of the surface/edge/corner P/R/F metrics.
- [39] Gopal Sharma, Difan Liu, Subhransu Maji, Evangelos Kalogerakis, Siddhartha Chaudhuri, and Radomír Měch. ParSeNet: A parametric surface fitting network for 3d point clouds. In ECCV, 2020. — Primitive parameterizations and closed-form fits used here; segmentation backbone and data split.
- [47] Siming Yan, Zhenpei Yang, Chongyang Ma, Haibin Huang, Etienne Vouga, and Qixing Huang. HPNet: Deep primitive segmentation using hybrid representations. In ICCV, 2021. — Best-performing segmentation backbone.
- [2] Pál Benkő, Ralph R Martin, and Tamás Várady. Algorithms for reverse engineering boundary representation models. Computer-Aided Design, 33(11):839–851, 2001. — Classical sequential B-rep reverse-engineering procedure; directly relevant to a non-ML pipeline.
- [19] Sebastian Koch, Albert Matveev, Zhongshi Jiang, Francis Williams, Alexey Artemov, Evgeny Burnaev, Marc Alexa, Denis Zorin, and Daniele Panozzo. ABC: A big CAD model dataset for geometric deep learning. In CVPR, 2019. — Benchmark dataset, also usable as a ReShape test source.
- [35] Chiara Romanengo, Andrea Raffo, Silvia Biasotti, and Bianca Falcidieno. Recognising geometric primitives in 3d point clouds of mechanical CAD objects. Computer-Aided Design, page 103479, 2023. — Classical (Hough-based) primitive recognition.
- [25] Jin Liu. An adaptive process of reverse engineering from point clouds to CAD models. International Journal of Computer Integrated Manufacturing, 33(9):840–858, 2020. — Iterative RANSAC-based reverse engineering.
- [40] Vincent Sitzmann, Julien Martel, Alexander Bergman, David Lindell, and Gordon Wetzstein. Implicit neural representations with periodic activation functions. In Advances in Neural Information Processing Systems, pages 7462–7473. Curran Associates, Inc., 2020. — SIREN, one half of the INR's mixed activations.
- [42] Mikaela Angelina Uy, Yen-Yu Chang, Minhyuk Sung, Purvi Goel, Joseph G Lambourne, Tolga Birdal, and Leonidas J Guibas. Point2cyl: Reverse engineering 3d objects from point clouds to extrusion cylinders. In CVPR, 2022. — Feature-level (extrusion) reconstruction, relevant to feature trees.

## 13. Open questions and items needing verification

1. Deferred to the supplementary material (not in this PDF): notation (A1), exact primitive parameterizations and fitting (A2), the detailed topology algorithm (A3), and the terminology list (footnote 1). Obtain the supplement and/or the code repository to fill these gaps.
2. Not specified anywhere in the main text: the INR training loss, hidden-layer width, number of sine vs SiLU neurons, sine frequency, learning rate, batch size, and how the open/closed routing flags are chosen per cluster (fixed, detected, or both fitted and compared).
3. The selection rule (Sec. 3.1) has no numerical threshold or complexity ordering: how is "simplest" traded against "lowest error"?
4. The margin $\epsilon$ for trimming infinite primitives, and the criterion for "parts not supported by input points", are not given.
5. Margin definitions disagree: Sec. 3.2 extends the $uv$ bounding box by 10 %, while Table 3 defines $c$ as a fraction of the model diameter and Sec. 4.3 as a held-out margin of the patch. The relation is not stated.
6. Units and normalization of $r=0.01$, $\sigma=0.05$ and all $\theta$ values; whether models are scaled to a unit box or sphere.
7. Definitions of the surface-to-surface distance (surface P/R/F) and of the Chamfer distance (sampling density, squared or not), and the averaging scheme behind the Table 5 F-scores (GT corner F-score 0.661 at $\theta=0.02$ looks inconsistent with P = 0.704, R = 0.662).
8. Size of the ABC test split and of the freeform subset used in Tables 1–3.
9. Which mesh-intersection library was used, and how the pipeline behaves with tangent or nearly coincident surfaces: not discussed.
