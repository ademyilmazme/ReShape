# P14 — Fusion 360 Gallery: A Dataset and Environment for Programmatic CAD Construction from Human Design Sequences

| Field | Value |
|---|---|
| Citation key | Willis2021 |
| Authors | Karl D.D. Willis, Yewen Pu, Jieliang Luo, Hang Chu, Tao Du, Joseph G. Lambourne, Armando Solar-Lezama, Wojciech Matusik |
| Title | Fusion 360 Gallery: A Dataset and Environment for Programmatic CAD Construction from Human Design Sequences |
| Venue | ACM Transactions on Graphics 40(4), Article 54, 24 pages (printed on p. 1 and in every footer) |
| Year | 2021 (publication date August 2021, printed) |
| DOI | 10.1145/3450626.3459818 (printed, p. 1) |
| Local file | `references/Papers/14 — Fusion 360 Gallery.pdf` (local only, not in Git) |
| Version read | arXiv:2010.02392v2 [cs.LG], 17 May 2021, typeset in the ACM TOG layout |
| Page mapping | PDF page n = article page 54:n |
| Pages read | 1–24 of 24 (body pp. 1–13, references pp. 13–14, Appendix A pp. 15–24) |
| Review status | Fully reviewed |

Reading note: the Read tool refused the PDF as "password-protected"; pages were rendered with `pdftoppm` (130 dpi) and the equation regions of pp. 7–9 re-rendered at 300 dpi. All pages legible. Percentages marked "≈" below are read by the reviewer from bar charts and are approximate.

## 1. Problem addressed

Learning-based CAD work lacked a dataset of human-designed CAD programs (construction sequences) in a simple domain-specific language (DSL) together with an environment that can execute them (Sec. 1, p. 2). Existing datasets give meshes or B-Reps without construction history; ABC has some construction information in a proprietary Onshape format that must be queried through the Onshape API and is hard to rebuild (Sec. 2, p. 2). The paper contributes (p. 2): (1) the Fusion 360 Gallery reconstruction dataset of 8,625 human CAD programs in a sketch-and-extrude language; (2) the Fusion 360 Gym execution environment; (3) a standardised CAD reconstruction task (recover a program from target geometry) with a neurally guided search baseline.

## 2. Proposed methodology

**Dataset creation** (Sec. 3, p. 4; App. A.1.1, p. 15): designs come from users of Autodesk Fusion 360 who submitted them to the public Autodesk Online Gallery. About 20,000 native designs were processed with the Fusion 360 Python API. Sketch and extrude are the two most common operations (used in 84 % and 79 % of designs in the original data, more than 3× as common as fillet or chamfer). Multi-component assemblies are split into separate designs (Fig. 19, p. 15). Operations other than sketch and extrude are **suppressed** to enlarge the dataset (e.g. fillets suppressed so a design can be included; Fig. 3, p. 4); colour and material are removed (p. 15). Each extracted sequence is re-executed and compared with the original; failures and duplicates are excluded (p. 15).

**Duplicate definition** (p. 15): exact match on body count, face count, surface area (1 decimal), volume (1 decimal), and, for every extrude, profile count, body count, face count, side-face count, end-face count, start-face count. This matches translated or rotated copies, while designs with equal geometry but different sequences remain distinct. Duplicates were about 5,000 designs.

**DSL** (Table 2, p. 5): a stateful language with one global variable $G$ (current geometry) and a command list $[X]$:

```
P := G; [X]
X := S | E
S := add_sketch(I); [D]
D := L | A | C
L := add_line(N, N, N, N)
A := add_arc(N, N, N, N, N)
C := add_circle(N, N, N)
E := add_extrude([I], N, O)
I := identifier
N := number
O := new body | join | cut | intersect
```

- **Sketch** (Sec. 3.2, p. 5): `add_sketch(I)` chooses a plane: canonical XY, YZ, XZ or a planar face of $G$. Line: 4 numbers (start, end). Circle: 3 numbers (centre, radius). Arc: 5 numbers (start point, centre point, subtended angle). Coordinates are in the sketch-plane frame. Executing a sketch creates a list of profiles (enclosed regions). Line, arc and circle represent 95 % of curves.
- **Extrude** (Sec. 3.3, p. 6): `add_extrude([I], N, O)` extrudes the listed profiles by signed distance $N$ along the normal with Boolean operation $O$: new body, join, cut, intersect (Fig. 6, p. 5). Further options (two-sided, symmetric, tapered) are in App. A.1.6.
- **Execution** (Sec. 3.1, p. 5): after each command the interpreter calls the Fusion 360 Python API to update $G$; after all commands the result is $G_t$.

**Fusion 360 Gym** (Sec. 4, p. 6; App. A.2, pp. 19–22): environment formalised as a Markov decision process:
- *state*: current geometry and optionally the target; represented as a B-Rep face-adjacency graph;
- *action*: a modelling operation; two action representations, sketch extrusion and face extrusion;
- *transition*: applies the operation to update the current geometry;
- *reward*: user-defined, e.g. 1 if the current geometry exactly matches the target.

**Action representations** (Sec. 4.2, pp. 6–7; Fig. 9):
- *Sketch extrusion* mirrors the DSL: choose a plane, draw curves to form closed loops, choose a profile, extrude. Can build novel geometry, but mechanical sketches need constraints, which would require coupling learning with a constraint solver (citing Benko et al. [2002] and Liao et al. [2019]).
- *Face extrusion*: action $a=\{\mathrm{face}_{start},\mathrm{face}_{end},\mathrm{op}\}$ with start and end faces being **parallel faces of the target**; the start face gives the profile, the end face the distance; op ∈ {new body, join, cut, intersect}. Shorter sequences and simpler actions, but not every geometry can be built: e.g. Extrude 3 in Fig. 2 cuts across the whole design without a start or end face in the target (p. 7).

**Synthetic data** (Sec. 4.3, p. 7): procedural synthetic designs, and semi-synthetic designs made by perturbing sketches and distances, grafting sketches between designs, and matching distributions (number of faces etc.) to the human data.

## 3. Mathematical foundation

**Task** (Sec. 5.1, p. 7). Given target geometry $G_t$, find a sequence of operations $\mathcal{A}=\{a_0,a_1,\dots\}$ whose execution yields $G$ such that every point of space is interior to $G$ if and only if it is interior to $G_t$. Input may be B-Rep, mesh or point cloud, which the paper ranks in decreasing order of fidelity; the evaluated method uses B-Rep input.

**Metrics** (Sec. 5.2, p. 7):

$$ \mathrm{iou}(G,G_t)=\frac{\lvert G\cap G_t\rvert}{\lvert G\cup G_t\rvert} $$

Exact reconstruction holds when $\mathrm{iou}(G,G_t)=1$.

$$ \mathrm{conciseness}(\mathcal{A},\hat{\mathcal{A}}_t)=\frac{\lvert\mathcal{A}\rvert}{\lvert\hat{\mathcal{A}}_t\rvert} $$

$\hat{\mathcal{A}}_t$ is the ground-truth sequence; $|\cdot|$ is sequence length for $\mathcal{A}$, $\hat{\mathcal{A}}_t$ and volume for $G$, $G_t$. Score ≤ 1: exact reconstruction with equal or fewer steps; > 1: less efficient. Conciseness is measured for exact reconstructions (p. 7).

**Imitation learning objective** (Sec. 5.3.1, p. 8). Ground-truth actions $\hat{\mathcal{A}}_t=\{\hat a_{t,0}\cdots\hat a_{t,n-1}\}$ are replayed from the empty geometry $G_0$, giving partial constructions $G_{t,1}\cdots G_{t,n}$ with $G_{t,n}=G_t$ and the supervised set $\mathcal{D}=\{(G_0,G_t)\to\hat a_{t,0},\ (G_{t,1},G_t)\to\hat a_{t,1},\cdots\}$. Agent $\pi_\theta$ maps the pair (current $G_c$, target $G_t$) to an action $a_c$. Objective (maximised):

$$ E_{(G_c,G_t)\sim\mathcal{D}}\left[\log\pi_\theta\left(\hat a_c \mid (G_c,G_t)\right)\right] \tag{1} $$

**Agent output** (Sec. 5.3.2, p. 8). $\{\mathbf{h}^i_c\}$, $\{\mathbf{h}^j_t\}$ are node embeddings from two separate message-passing networks (MPNs) for current and target graphs:

$$ P^k_{op}=F_{op}(\mathbf{h}_c),\qquad \mathbf{h}_c=\sum_i\mathbf{h}^i_c \tag{2} $$

$$ P^j_{start}=\operatorname*{softmax}_j\left(F_{start}(\mathbf{h}^j_t,\mathbf{h}_c)\right) \tag{3} $$

$$ P^j_{end}=\operatorname*{softmax}_j\left(F_{end}(\mathbf{h}^j_t,\mathbf{h}^{\tilde j}_t,\mathbf{h}_c)\right),\quad s.t.\ \tilde j=\operatorname*{argmax}_j P^j_{start} \tag{4} $$

$P^k_{op}$: probability of operation type $k$; $P^j_{start}$, $P^j_{end}$: probability that target face $j$ is the start/end face; $F_{op}$, $F_{start}$, $F_{end}$: linear layers on concatenated vectors. The end face is conditioned on the predicted start face $\tilde j$. Eq. (2) is printed without an explicit softmax.

**Beam score** (Sec. 5.3.3, p. 9, unnumbered):

$$ P_\theta(a_1\dots a_r)=\prod_{i=1\dots r}\pi_\theta(a_i\mid G_i,Gt) $$

(printed "Gt" without subscript; presumably $G_t$).

**Random-rollout length** (p. 8): $N=\max(f_p/2,\,2)$, $f_p$ = number of planar faces of $G_t$.

## 4. Inputs and outputs

**Per-design files** (Sec. 3.1 Storage, p. 5; App. A.1.2, A.1.4, p. 15):

| Content | Format | Notes |
|---|---|---|
| Construction sequence (program) | JSON text file | each step stores its parameters, e.g. sketch curves; ≥ 1 sketch and ≥ 1 extrude |
| Final B-Rep $G_t$ (ground truth) | `.smt` | native format of Autodesk Shape Manager, the Fusion 360 kernel; minimises conversion errors |
| Final B-Rep, neutral | `.step` | alternative neutral format |
| Mesh | `.obj` | triangulated B-Rep; triangles grouped per B-Rep face with the face identifier as group name; each face triangulated separately, so the mesh is **not manifold** |
| Thumbnail | `.png` | convenience |
| Intermediate geometry | same formats | exportable through the API; files named `XXXXX_YYYYYYYY_ZZZZ[_1234].ext` (project, file, component, extrude index; no index = final design) |

Point clouds and voxels are not included (p. 15). The Gym can export meshes as `.obj` or `.stl`, B-Reps as `.step`, `.smt` or `.f3d`, sketches as `.png` or `.dxf`, screenshots, and face-adjacency graphs (App. A.2.6, p. 22).

**Sketch data** (App. A.1.5, pp. 17–19): points (UUID + `Point3D`, local 2D frame, z = 0); curves (UUID + `SketchCurve`: SketchArc, SketchCircle, SketchConicCurve, SketchEllipse, SketchEllipticalArc, SketchFittedSpline, SketchFixedSpline, SketchLine); profiles (original curves plus trimmed closed-loop profiles; loops flagged as holes); dimensions (UUID + `SketchDimension`; types Angular, ConcentricCircle, Diameter, EllipseMajorRadius, EllipseMinorRadius, Linear, OffsetCurves, Offset, Radial); constraints (UUID + `GeometricConstraint`; types CircularPattern, Coincident, Collinear, Concentric, Equal, Horizontal, HorizontalPoints, MidPoint, Offset, Parallel, Perpendicular, Polygon, RectangularPattern, Smooth, Symmetry, Tangent, Vertical, VerticalPoints). Parameters follow the Fusion 360 API documentation.

**Extrude data** (App. A.1.6, p. 19): one side, symmetric, two sides with different distances, optionally tapered; the first extrude always creates a new body.

**Agent input** (Sec. 5.3.2, p. 8; App. A.3.2, p. 22): face-adjacency graph, vertices = B-Rep faces, edges = B-Rep edges. Vertex features: 10×10 grid of 3D points sampled in UV space (normalised to the target bounding box), 10×10 grid of normals, 10×10 binary trimming mask, one-hot surface type (Cone, Cylinder, Elliptical, EllipticalCylinder, Nurbs, Plane, Sphere, Torus).

## 5. Algorithm steps

**Neurally guided search for reconstruction** (Sec. 5.3, pp. 7–9):

1. Convert training designs to face-extrusion sequences (only 59.2 % of the training set converts directly; p. 9).
2. Train $\pi_\theta$ offline by imitation (Eq. 1).
3. At test time call `set_target` with the target B-Rep, receive its face-adjacency graph.
4. Search with budget = number of Gym environment steps (100):
   - *Random rollouts*: sample actions from $\pi_\theta$ for up to $N=\max(f_p/2,2)$ steps; if the target is not reached, restart.
   - *Beam search*: keep top-k sequences ranked by $P_\theta$; extend each by one action, re-rank, keep top-k, execute k steps; each run costs $kN$ steps; on failure restart with doubled beam width.
   - *Best-first search*: priority queue ordered by $P_\theta$; pop, extend by one action, push back; the environment step is taken lazily when a sequence is popped.
5. Masked actions (App. A.3.3, p. 23): non-planar start faces, non-planar end faces, any operation other than new body on empty geometry. Co-planar start/end faces are rejected by the Gym and count against the budget.
6. Track the best IoU so far and whether exact reconstruction was reached.

**Training details** (App. A.3.2, pp. 22–23): two MPN layers; mlp and gcn hidden size 256; gin with two 256-dim linear layers in its graph-convolution layer; gat 8 heads × 64; dropout 0.1; learning rate 0.0001; 100 epochs; LR × 0.1 on plateau within the last 10 epochs; Adam; NVIDIA Tesla V100; 6–8 hours. Parameters: gcn 3.02M, mlp 2.24M, gat 3.03M, gin 3.62M (Table 6, p. 24).

## 6. Computational complexity

- Reconstruction takes 5–35 s per design on average; most time is spent inside the Gym executing operations and building graphs (p. 11). The headline result averages under 20 s per design (p. 2).
- Hard limit of 10 minutes per design, reached by 0–14 designs depending on agent and search; 0–15 designs crash the software; 17 test designs cannot be represented as graphs because edges with more than two adjacent faces are unsupported; failures receive the best seen IoU (or 0) and count as not exactly reconstructed (App. A.3.4, p. 23).
- Fig. 31 (p. 24), average seconds per design (≈): gin-beam 33, gat-beam 30.5, gin-best 30, gcn-beam 28, mlp-best 27.5, gcn-best 27, mlp-beam 27, gat-rand 23, gat-best 23, gin-rand 21.5, gcn-rand 19.5, mlp-rand 19, rand-beam 19, rand-best 9, rand-rand 5.

## 7. Accuracy and robustness (as reported)

**Dataset statistics** (Sec. 7.1, p. 13; App. A.1.3–A.1.6, pp. 15–20):
- Train/test split 6,900 / 1,725 designs (p. 2; test set of 1725 in A.3.4).
- Sequence length: mean 4.74, median 4, mode 2, max 61 steps (p. 15).
- 3267/8625 (38 %) designs have one extrude; of these 347 have > 1 sketch profile, giving ≥ 1 bodies from a single extrude, and 998 have ≥ 8 sketch curves (p. 13).
- Spline curves: 4 % of curves, not supported by the high-level DSL, rebuildable with `reconstruct_curve()` (p. 13).
- Bodies per design (Fig. 21): ≈ 88 % single body, ≈ 7 % two. Faces per design: peak between 5 and 10 faces (≈ 33 %); ≈ 18 % below 5; long tail with ≈ 1.5 % at 95+.
- Sequence patterns (Fig. 22): SE ≈ 38 %, SESE ≈ 12 %, SESESE ≈ 7 %, SES ≈ 5 %, SEE ≈ 4 %, other ≈ 26 %.
- Curve types (Fig. 25): SketchLine ≈ 70 %, SketchCircle ≈ 14 %, SketchArc ≈ 11 %, SketchFittedSpline ≈ 4 %, others ≈ 0.
- Dimensions (Fig. 26, left chart): Linear ≈ 40 %, Diameter ≈ 34 %, Offset ≈ 12.5 %, Radial ≈ 8 %, Angular ≈ 5 %. Constraints (right chart): Coincident ≈ 28 %, Horizontal ≈ 13.5 %, Perpendicular ≈ 12.5 %, Tangent ≈ 12 %, Vertical ≈ 10 %, Parallel ≈ 7 %, Concentric ≈ 5 %, Symmetry ≈ 4.5 %. The caption says "constraint (left) and dimension (right)", the reverse of the chart titles.
- Extrudes (Fig. 28): one-side ≈ 17,000, symmetric ≈ 1,800, two-sides ≈ 500, taper ≈ 150 occurrences; operations new body ≈ 53 %, join ≈ 24.5 %, cut ≈ 22.5 %, intersect ≈ 0 %.

**Multiple valid sequences.** The paper states explicitly that several correct sequences can produce the same geometry, so a reconstruction need not match the ground-truth sequence; exact reconstruction is judged by geometry (IoU = 1) and efficiency by conciseness (Sec. 5.2, p. 7). Fig. 30 (p. 22) shows three sequences (A–C) for one part: B and C cannot be expressed as face extrusions because an intermediate face (the top face of Extrude 1, merged away or cut through) does not exist in the target. The authors keep the user's sequence, except that they may reverse an extrusion's direction; they do not search for alternative face-extrusion sequences when converting (p. 22). They estimate that about 80 % of designs could be reconstructed with alternative face-extrusion sequences and plot this "Estimated Representation Upper Limit" at 0.8 (p. 9; Figs. 12, 14, 17).

## 8. Experimental methodology and results

Evaluation on the full test set (1,725 designs); budget 100 steps; best IoU and exact reconstruction tracked per step; training on the convertible 59.2 % (p. 9). "Exact Recon. %" values are printed as fractions.

**Table 3 (p. 9)** — agents, random rollouts, human training data.

| Agent | IoU @20 | IoU @100 | Exact @20 | Exact @100 | Concise. |
|---|---|---|---|---|---|
| gat | **0.8742** | **0.9128** | 0.6191 | 0.6742 | 1.0206 |
| gcn | 0.8644 | 0.9042 | **0.6232** | **0.6754** | 1.0168 |
| gin | 0.8346 | 0.8761 | 0.5901 | 0.6301 | 1.0042 |
| mlp | 0.8274 | 0.8596 | 0.5658 | 0.5965 | **0.9763** |
| rand | 0.6840 | 0.8386 | 0.4157 | 0.5380 | 1.2824 |

All learned agents beat the random baseline; topology-aware MPNs help; gat and gcn are best but far from full exact reconstruction (Sec. 6.1, p. 10). Step 20 is where all ground-truth sequences of the test set are complete (p. 10).

**Table 4 (p. 10)** — gcn trained on different data (random rollouts). real = human; syn = random rectangles/circles extruded; semi-syn = human sketches re-extruded, matched to the face-count distribution; aug = real + semi-syn (more data).

| Data | IoU @20 | IoU @100 | Exact @20 | Exact @100 | Concise. |
|---|---|---|---|---|---|
| real | 0.8644 | **0.9042** | 0.6232 | **0.6754** | 1.0168 |
| aug | **0.8707** | 0.8928 | **0.6452** | 0.6701 | **0.9706** |
| semi-syn | 0.8154 | 0.8473 | 0.5780 | 0.6104 | 1.0070 |
| syn | 0.6646 | 0.7211 | 0.4383 | 0.4835 | 1.0519 |

Human data gives a clear advantage; augmentation helps early, attributed to 1–2-extrusion semi-synthetic designs resembling human ones (pp. 10–11).

**Table 5 (p. 11)** — gcn with different search.

| Search | IoU @20 | IoU @100 | Exact @20 | Exact @100 | Concise. |
|---|---|---|---|---|---|
| best | **0.8831** | **0.9186** | 0.5971 | 0.6348 | **0.9215** |
| rand | 0.8644 | 0.9042 | **0.6232** | **0.6754** | 1.0168 |
| beam | 0.8640 | 0.8982 | 0.5739 | 0.6122 | 0.9275 |

Random rollouts win on exact reconstruction under the small budget, explained by sampling more distinct sequences; beam repeats half its sequences after doubling (p. 11).

**Table 6 (p. 24)** — all agent/search combinations (human data).

| Agent | Search | IoU @20 | IoU @100 | Exact @20 | Exact @100 | Concise. | Params |
|---|---|---|---|---|---|---|---|
| gcn | rand | 0.8644 | 0.9042 | **0.6232** | **0.6754** | 1.0168 | 3.02M |
| gcn | beam | 0.8640 | 0.8982 | 0.5739 | 0.6122 | 0.9275 | 3.02M |
| gcn | best | 0.8831 | **0.9186** | 0.5971 | 0.6348 | 0.9215 | 3.02M |
| mlp | rand | 0.8274 | 0.8596 | 0.5658 | 0.5965 | 0.9763 | 2.24M |
| mlp | beam | 0.8619 | 0.8995 | 0.5525 | 0.5884 | 0.9271 | 2.24M |
| mlp | best | 0.8712 | 0.8991 | 0.5675 | 0.5977 | 0.9305 | 2.24M |
| gat | rand | 0.8742 | 0.9128 | 0.6191 | 0.6742 | 1.0206 | 3.03M |
| gat | beam | 0.8691 | 0.9016 | 0.5791 | 0.6133 | 0.9261 | 3.03M |
| gat | best | **0.8895** | 0.9139 | 0.5994 | 0.6354 | 0.9290 | 3.03M |
| gin | rand | 0.8346 | 0.8761 | 0.5901 | 0.6301 | 1.0042 | 3.62M |
| gin | beam | 0.8500 | 0.8913 | 0.5594 | 0.5983 | 0.9299 | 3.62M |
| gin | best | 0.8693 | 0.9007 | 0.5803 | 0.6122 | 0.9340 | 3.62M |
| rand | rand | 0.6840 | 0.8386 | 0.4157 | 0.5380 | 1.2824 | – |
| rand | beam | 0.4785 | 0.6277 | 0.2812 | 0.3896 | 0.9118 | – |
| rand | best | 0.6334 | 0.7994 | 0.3693 | 0.4887 | **0.8979** | – |

**Qualitative** (Fig. 18, p. 12): e.g. on a USB connector the gcn reconstruction reaches IoU 0.99 but omits the small holes; the authors therefore recommend treating IoU as a secondary metric and always reading conciseness together with exact reconstruction (Sec. 6.5, p. 12).

## 9. Limitations

### 9.1 Stated by the authors

- Only sketch and extrude; other operations suppressed (Sec. 7.1, p. 13; Sec. 3, p. 4).
- Many short sequences (38 % single extrude); simple designs (washers, pegs, plates) not filtered out (p. 13).
- Splines (4 %) not supported by the high-level DSL (p. 13).
- The random agent succeeds partly because of the face-based action representation, masking of invalid actions, and simple designs; e.g. a washer has four faces and the random agent has a 2/2 chance by choosing planar-top→planar-bottom or the reverse (p. 13).
- All agents struggle with sequences of length ≥ 4 within the budget (p. 13).
- Face extrusion cannot represent all designs (≈ 80 % upper limit; 59.2 % directly convertible) (pp. 7, 9, 22).
- Graph pipeline fails for edges with more than two adjacent faces (17 test designs) (p. 23).
- Future work: sample-efficient search, constraint-guided synthesis, reconstruction from point cloud, image or mesh input, conditional representations with self-attention, richer operations (p. 13).

### 9.2 Observed by the reviewer (interpretation)

- The evaluated reconstruction receives the exact target B-Rep, so face geometry and topology are given; actions merely choose pairs of existing planar faces. This is a far easier problem than reconstruction from an STL, where the faces must first be segmented and fitted. The paper's mesh and point-cloud input settings are defined but not evaluated.
- How IoU is computed (exact Boolean volumes or sampling) and the numerical tolerance for "IoU = 1" are not stated.
- Reproducing the Gym requires the Fusion 360 desktop application (macOS/Windows; App. A.2, p. 19), which is outside ReShape's stack.
- Units of distances/dimensions are not stated.
- Fig. 26's caption swaps the two charts.

## 10. Relevance to ReShape (reviewer interpretation)

**What the dataset can validate (Design Intent mode).**
- *Prismatic feature reconstruction*: every design is a sketch-extrude program with Boolean ops, so ReShape's inferred feature tree can be checked against a known program. Comparison should be geometric (volumetric IoU of rebuilt vs. ground-truth solid, plus Hausdorff distance) with exact reconstruction as the primary score and conciseness against the ground-truth length as a secondary score, as the paper does, because the paper establishes that a given geometry has several valid sequences and that intermediate faces may be absent from the final shape (Sec. 5.2; Fig. 30).
- *Sketch reconstruction*: JSON sketches carry curves, trimmed profiles, dimensions and constraints. These can validate ReShape's 2D profile extraction (lines, arcs, circles cover 95 % of curves) and constraint inference (coincident, horizontal/vertical, perpendicular, tangent, parallel, concentric, symmetry dominate Fig. 26).
- *Extrusion-type inference*: one-side, symmetric, two-side and taper statistics give the expected frequency of each extrude form; operations (new body/join/cut) allow testing ReShape's decision between boss and pocket features.
- *Segmentation ground truth*: the `.obj` groups triangles by B-Rep face, so per-triangle face labels are available, as with ABC (P13). Each face is triangulated separately, so the mesh is not manifold; feeding it to ReShape requires welding vertices, and the welded result is not guaranteed watertight if neighbouring face triangulations do not share vertices. A cleaner STL-like input is obtained by tessellating the `.step` with OpenCascade, which keeps face correspondence.
- *Face-extrusion idea*: the "extrude between two parallel planar target faces" action is directly usable as a classical heuristic for prismatic parts once ReShape has a B-Rep (after segmentation and fitting).

**What it cannot validate.**
- Fillets and chamfers (suppressed at dataset creation), revolve, sweep, loft, shell, hole and pattern features: absent, so blend recognition and rotational features need other data (e.g. ABC, MFCAD++).
- Freeform surfaces: only extruded spline curves (4 % of curves); no NURBS faces of general type.
- As-Is mode: no deformed, noisy or scanned geometry; any FEA-deformation test must be synthesised by deforming meshes made from these designs.
- Assemblies: split into separate parts; multi-body designs are rare (≈ 12 %).
- Exact sequence recovery: the paper itself rules out sequence identity as a criterion.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

- **OpenCascade**: `STEPControl_Reader` reads the `.step` ground truth; no `.smt` or `.f3d` reader appears in the stack capability report, so `.step` (and the JSON) are the usable formats. Re-executing JSON programs without Fusion 360 needs an OCC interpreter: `GC_MakeSegment`, `GC_MakeArcOfCircle`, `GC_MakeCircle`, `BRepBuilderAPI_MakeEdge/MakeWire/MakeFace` for sketch profiles with holes, `BRepPrimAPI_MakePrism` for one-side, symmetric and two-side extrudes, `BRepAlgoAPI_Fuse/Cut/Common` for join/cut/intersect (all "yes" in the stack report). Tapered extrusion: candidate OCCT API (to be verified), e.g. a draft operation. Volumetric IoU: `BRepAlgoAPI_Common` and `BRepAlgoAPI_Fuse` with `brepgprop` volumes. Face-adjacency graph: `topexp` with `TopTools_IndexedDataMapOfShapeListOfShape`. UV-grid features: `BRepAdaptor_Surface` with `GeomLProp_SLProps`. `BRepMesh_IncrementalMesh` produces STL-like test inputs; `BRepCheck_Analyzer` validates rebuilt solids.
- **NumPy/SciPy**: conciseness and IoU bookkeeping; `scipy.spatial.cKDTree` for Hausdorff/Chamfer checks; 2D profile fitting and constraint detection (parallelism, perpendicularity, tangency tolerances) with least squares.
- **trimesh**: loading `.obj` (whether trimesh keeps OBJ group names as face labels is to be verified), `merge_vertices`, `facets` for planar regions.
- **Python stdlib**: `json` for construction sequences (schema follows the Fusion 360 API; no full schema is printed in the paper).
- **Custom development**: the JSON-to-OCC interpreter, a sequence-free geometric evaluation harness, and any face-extrusion search (classical heuristics; the learned agents are out of scope without an ML framework).

## 12. Key cited references worth following

- Sebastian Koch, Albert Matveev, Zhongshi Jiang, Francis Williams, Alexey Artemov, Evgeny Burnaev, Marc Alexa, Denis Zorin, and Daniele Panozzo. 2019. ABC: A big CAD model dataset for geometric deep learning. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 9601–9611. — Companion B-Rep/mesh dataset (P13).
- Pal Benko, Geza Kos, Pál Benkő, Laszlo Andor, Géza Kós, Tamas Varady, László Andor, and Ralph Martin. 2002. Constrained Fitting in Reverse Engineering. — Constraints in reverse-engineered sketches; authors listed twice as printed.
- Francesco Buonamici, Monica Carfagni, Rocco Furferi, Lapo Governi, Alessandro Lapini, and Yary Volpe. 2018. Reverse engineering modeling methods and tools: a survey. Computer-Aided Design and Applications 15, 3 (2018), 443–464. https://doi.org/10.1080/16864360.2017.1397894 arXiv:https://doi.org/10.1080/16864360.2017.1397894 — Classical reverse engineering context.
- Pradeep Kumar Jayaraman, Aditya Sanghi, Joseph Lambourne, Thomas Davies, Hooman Shayani, and Nigel Morris. 2020. UV-Net: Learning from Curve-Networks and Solids. arXiv preprint arXiv:2006.10211 (2020). — UV-grid face features used in the state encoding.
- Silvia Ansaldi, Leila De Floriani, and Bianca Falcidieno. 1985. Geometric modeling of solid objects by using a face adjacency graph representation. ACM SIGGRAPH Computer Graphics 19, 3 (1985), 131–139. — Face-adjacency graph representation.
- Jami J Shah, David Anderson, Yong Se Kim, and Sanjay Joshi. 2001. A discourse on geometric feature recognition from CAD models. J. Comput. Inf. Sci. Eng. 1, 1 (2001), 41–51. — Feature recognition from B-Reps.
- Autodesk. 2012. Inventor Feature Recognition. https://apps.autodesk.com/INVNTOR/en/Detail/Index?id=9172877436288348979 — Commercial heuristic feature recognition that cannot rebuild the full sequence (p. 3).
- Dassault. 2019. Solidworks FeatureWorks. https://help.solidworks.com/2019/english/SolidWorks/fworks/c_Overview_of_FeatureWorks.htm — Same, for SolidWorks.
- Vadim Shapiro and Donald L Vossler. 1993. Separation for boundary to CSG conversion. ACM Transactions on Graphics (TOG) 12, 1 (1993), 35–55. — Classical B-Rep to CSG conversion.
- Tao Du, Jeevana Priya Inala, Yewen Pu, Andrew Spielberg, Adriana Schulz, Daniela Rus, Armando Solar-Lezama, and Wojciech Matusik. 2018. Inversecsg: Automatic conversion of 3d models to csg trees. ACM Transactions on Graphics (TOG) 37, 6 (2018), 1–16. — Program synthesis from meshes.
- Changjian Li, Hao Pan, Adrien Bousseau, and Niloy J. Mitra. 2020b. Sketch2CAD: Sequential CAD Modeling by Sketching in Context. ACM Trans. Graph. (Proceedings of SIGGRAPH Asia 2020) 39, 6 (2020), 164:1–164:14. https://doi.org/10.1145/3414685.3417807 — Sequential sketch-and-extrude modelling.
- Ari Seff, Yaniv Ovadia, Wenda Zhou, and Ryan P. Adams. 2020. SketchGraphs: A Large-Scale Dataset for Modeling Relational Geometry in Computer-Aided Design. In ICML 2020 Workshop on Object-Oriented Learning. — Sketch constraint graphs for constraint inference.

## 13. Open questions and items needing verification

- The JSON schema of construction sequences (exact keys, units, coordinate conventions, how profiles reference curves) is not printed; check the dataset repository (footnote 1, p. 4: github.com/AutodeskAILab/Fusion360GalleryDataset).
- Whether `.obj` face triangulations share vertices along common edges, and whether trimesh preserves OBJ group labels.
- IoU computation method and the tolerance used for exact reconstruction.
- Licence: described as allowing non-commercial research, similar to the ImageNet licence (p. 4). Whether committing derived test fixtures to the ReShape repository is allowed needs checking.
- Units of sketch coordinates and extrude distances.
- How tapered extrusions are parameterised in the JSON (angle sign, reference side).
