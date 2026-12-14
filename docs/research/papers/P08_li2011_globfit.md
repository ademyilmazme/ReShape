# P08 — GlobFit: Consistently Fitting Primitives by Discovering Global Relations

| Field | Value |
|---|---|
| Citation key | Li2011 |
| Authors | Yangyan Li, Xiaokun Wu, Yiorgos Chrysathou, Andrei Sharf, Daniel Cohen-Or, Niloy J. Mitra (spelling as printed in the author line and the ACM Reference Format, p. 1). Affiliations: SIAT China, Zhejiang Univ., Cyprus Univ., Ben-Gurion Univ., TAU, KAUST. Li and Wu did most of the work as visiting students at KAUST (footnote, p. 1). The acknowledgements on p. 10 spell the third author "Chrysanthou"; the author line and Crossref use "Chrysathou". |
| Title | GlobFit: Consistently Fitting Primitives by Discovering Global Relations |
| Venue | ACM Transactions on Graphics, Vol. 30, No. 4, Article 52 (July 2011), 11 pages (printed, p. 1 and page footers). Crossref also lists it among the ACM SIGGRAPH 2011 papers; the SIGGRAPH name is not printed in this PDF. |
| Year | 2011 |
| DOI | 10.1145/1964921.1964947 (printed, p. 1) |
| Local file | `references/Papers/08 — GlobFit Consistently Fitting Primitives by Discovering Global Relations.pdf` (local only, not in Git) |
| Version read | Publisher version (ACM, with copyright notice "© 2011 ACM 0730-0301/2011/07-ART52") |
| Page mapping | PDF page $k$ = article page 52:$k$ for $k=1\dots11$. PDF page 12 is blank. |
| Pages read | 1–12 of 12 (p. 12 is an empty page) |
| Review status | Fully reviewed |

Reading note: the Read tool refused the PDF as "password-protected". All pages were rendered to PNG (150 dpi), and every equation, Table 1, Table 2 and the Fig. 1 dimension labels were re-rendered at 300–400 dpi. One label in Fig. 1 (the leftmost height on the scanned-object photo, possibly "10.5") has low contrast and cannot be read reliably. Everything else was legible. Only Eq. (1) is numbered in the paper; the labels (G1)–(G7) were added by the reviewer.

## 1. Problem addressed

The input is a noisy, incomplete point scan of a man-made engineering object. The task is to recover a set of locally fitted primitives *together with* their global mutual relations: parallel and orthogonal orientations, equal angles, coplanarity, coaxiality, and equal lengths or radii (Abstract, p. 1; Sec. 1, pp. 1–2).

The authors' argument runs as follows (Sec. 1, p. 1):
- Mechanical parts consist of simple primitives that obey precise inter-part relations arising from design and fabrication.
- In noisy scans, especially from cheap devices (Handyscan 3D, Kinect), these relations get lost.
- Local RANSAC fitting [Schnabel et al. 2007/2009] is unreliable in regions with biased noise or little data, and gives globally inconsistent reconstructions.
- Global relations span larger parts of the object, so they are less easily disturbed than local fits.

Smoothness priors, as in implicit surface reconstruction, are unsuitable for piecewise-smooth CAD shapes. Local shape priors [Gal et al. 2007] ignore global relations (Sec. 1, p. 1; Sec. 2, p. 2).

## 2. Proposed methodology

The method is a pipeline that alternates between RANSAC fitting and constrained optimization (Fig. 3, p. 2; Sec. 3, p. 3):

1. **Initial RANSAC** [Schnabel et al. 2007] partitions the points into $P=\cup_iP_i\cup P^*$. Each $P_i$ gets a primitive $\chi_i$ with initial parameters, and $P^*$ holds the unclaimed points (Sec. 3, p. 3).
2. **Three alignment stages run in sequence.** Each stage handles one relation class and respects everything learned in earlier stages (Fig. 3, p. 2; Sec. 3, p. 3):
   - **Orientation** (Sec. 3.1): parallel and orthogonal directions, then equal angles.
   - **Placement** (Sec. 3.2): coaxial (including a sphere centre on an axis) and coplanar.
   - **Equality** (Sec. 3.3): equal cylinder radii, and equal distances between parallel plane pairs (equal lengths).

   Stages go from the most robust relation class to the least robust, based on each class's sensitivity to noise (Sec. 3, p. 3).
3. **Within each stage:**
   - (i) build a *relationship graph* of candidate relations, each with a confidence score;
   - (ii) extract a maximal subset $C^*$ of relations that is non-redundant and conflict-free;
   - (iii) solve a non-linear optimization over all primitive parameters. It minimizes the data-fitting error subject to *exact* satisfaction of all relations learned so far. Point-to-primitive assignments stay fixed during this step (Sec. 3, p. 3).
4. **re-RANSAC** (Sec. 3.4, pp. 6–7). Points are reassigned to the aligned primitives, RANSAC runs again on the unclaimed points with a lower minimum-size threshold, and the loop repeats while keeping all relations found so far. It stops when the remaining point set is small, the candidate relation graph is empty, or a maximum iteration count is reached (3 in the experiments) (p. 4).

The method is explicitly contrasted with two simpler strategies (Sec. 3, p. 3; Fig. 4; Fig. 12):
- a **greedy** sequential alignment, which fixes primitives one at a time in order of confidence;
- a **weighted least-squares** penalty formulation, in which no relation is exactly satisfied.

## 3. Mathematical foundation

### 3.1 Input and primitive parameterization (Sec. 3, pp. 3–4)

- $P:=\{\mathbf p_1,\mathbf p_2,\dots\}$: the points. Each has a normal $\mathbf n_i$ and a confidence $w_i$ from standard local covariance analysis. Consistently oriented normals are not required (p. 3).
- Primitives (p. 4, Fig. 6):

| Primitive | Parameters |
|---|---|
| Plane | unit normal $\mathbf n$, signed distance from origin $d$ (normal-intercept form) |
| Cylinder | axis $\mathbf n$, point on axis $\mathbf p$, radius $r$ |
| Right circular cone | axis $\mathbf n$, apex $\mathbf p$, apex angle $\phi$ |
| Sphere | centre $\mathbf p$, radius $r$ |

- **Clipping (p. 4).** A plane is bounded by the convex hull of its projected member points. A cylinder or cone is bounded by planes aligned along its axis that enclose its projected member points. A sphere is bounded by a pair of parallel planes.

### 3.2 Data term and the constrained problem (Sec. 3.1 iii, p. 5)

**(G1)** Per-primitive data error:

$$
E_d(P_i,\chi_i):=\sum_{\mathbf p\in P_i} w_{\mathbf p}\,d^2(\mathbf p,\chi_i)
$$

Here $d(\mathbf p,\chi_i)$ is the distance from point $\mathbf p$, with weight $w_{\mathbf p}$, to primitive $\chi_i$ [Kanatani 2008]. The total data error is $\sum_iE_d(P_i,\chi_i)$.

At the orientation stage the only explicit constraints are orthogonality, $g_c:=\mathbf n_i^T\mathbf n_j=0$ for $c\in C_o^*$, plus unit normals $\mathbf n_i^T\mathbf n_i=1$.

**Eq. (1)**

$$
\min_{\{\chi_i\}}\ \sum_i E_d(P_i,\chi_i),\quad\text{such that}\quad g_c=0\ \ \forall c\in C_o^*,\qquad \mathbf n_j^T\mathbf n_j=1\ \ \forall j
$$

The solver is a trust-region method based on interior-point non-linear programming [Byrd et al. 2000; Ziena 2010] (p. 5). The Performance paragraph says the implementation used Matlab's `fmincon` (p. 9).

Parallel relations do not appear as constraints. They are enforced by collapsing graph nodes (Sec. 3.3 below), and the text states that only orthogonality constraints exist at this stage (p. 5). *Reviewer reading:* collapsed primitives therefore share one direction variable.

The later stages solve the same problem with the union of all constraint sets learned so far: $C_e^*\cup C_o^*$, then $C_p^*\cup C_e^*\cup C_o^*$, then $C_l^*\cup C_p^*\cup C_e^*\cup C_o^*$ (p. 6).

### 3.3 Orientation: parallel / orthogonal relations (Sec. 3.1 a, pp. 4–5)

**Candidates (i).** Build an undirected graph $G_o:=(V_o,E_o)$ with one node $v_i$ per primitive $\chi_i$. Each edge $e_{ij}$ is classified by the angle

**(G2)**

$$
\theta_{ij}=\cos^{-1}\bigl(|\mathbf n_i\cdot\mathbf n_j|\bigr)
$$

- If $\theta_{ij}\le\pi/4$: a **parallel** edge with score $s_{ij}=-\theta_{ij}$.
- Otherwise: an **orthogonal** edge with score $s_{ij}=(\theta_{ij}-\pi/2)$.
- **Weak edges** are dropped using a default threshold of $\pi/12$ for moderate noise.

The candidates $C_o:=\{c_1,c_2,\dots\}$ are sorted by decreasing score (p. 4). *Reviewer reading:* with these scores, dropping weak edges means keeping parallel edges with $\theta\le15^\circ$ and orthogonal edges with $\theta\ge75^\circ$.

**Biconnected decomposition (ii), p. 4.** A *cut-vertex* is a node whose removal increases the number of connected components. In $G_o$, cut-vertices stand for outlier primitives that align with isolated primitives by chance. $G_o$ is split into biconnected components [Hopcroft and Tarjan 1973], and each component is processed separately (each is called $C_o$ from then on). No explicit relations cross components; the components are held together only by the data term.

**Conflicts and redundancy (p. 4).** Accumulated errors can create conflicting relations. For example, three nodes may end up linked by one orthogonal and two parallel relations (Fig. 7). A weighted least-squares solution would satisfy none of the relations exactly, and outlier constraints would spoil it (Fig. 12). Instead, a subset $C_o^*\subset C_o$ is built that is free of redundancy and conflicts, i.e. with no multi-edges or self-loops in the reduced graph. "Maximal" means a complete constraint set without redundancy, $\max|C^*|$ over all non-conflicting subsets (p. 3). Exact extraction is hard (the boolean SAT problem is NP-complete), so the method uses an iterative approximation (p. 3).

Properties of the maximal reduced graph $C_o^*$ (p. 5):
1. No two nodes are joined by a parallel edge. All remaining edges are orthogonal, because parallel-joined nodes are collapsed.
2. A clique has at most three nodes, since any orthogonal basis in 3D has three elements.
3. If two loops $ABC$ and $ACD$ share an edge, then $BD$ must be parallel; otherwise they conflict. This is stronger than forbidding 4-cliques.

**Reduction algorithm (p. 5; Fig. 5 for a cube, Fig. 7).** Start with $C_o^*\leftarrow\emptyset$ and process $c_k\in C_o$ in decreasing score order:
- **Parallel edge** $c_k:=e_{ij}$: collapse $v_j\to v_i$ and update edge connectivity.
- **Orthogonal edge** that creates 3-loops $ABC$ and $ACD$: check whether a parallel edge $BD$ remains in $C_o$. If it does, add $c_k$ and $BD$ to $C_o^*$ and collapse $B$ and $D$. If not, there is a conflict, and the lowest-confidence edge involved is removed.
- If $c_k$ conflicts with an edge created by earlier collapses, ignore $c_k$.
- Stop when all of $C_o$ has been considered.

In Fig. 7, edge $BC$ (rank 3) is removed after the parallel collapse $B\to A$ because it conflicts with the higher-confidence $AC$.

### 3.4 Orientation: equal-angle relations (Sec. 3.1 b, pp. 5–6)

Equal angles are not known in advance. Clustering pairwise angles in a histogram proved unreliable because of outliers and spurious peaks (Fig. 8). The method therefore detects equal-angle relations directly, without fixing a target value (p. 5).

- **Graph $G_e$.** Each node is an unordered pair of primitives. A pair $(\chi_i,\chi_j)$ is removed if the two primitives are farther apart than **10% of the larger bounding-box length**. After this pruning, $G_e$ usually has $O(m)$ nodes instead of $O(m^2)$, for $m$ primitives (p. 5).
- **Edges.** For pairs $(\chi_i,\chi_j)$ and $(\chi_k,\chi_l)$, which may be far apart:

**(G3)**

$$
s_c=-\bigl|\angle\mathbf n_i\mathbf n_j-\angle\mathbf n_k\mathbf n_l\bigr|,\qquad g_c:=(\mathbf n_i^T\mathbf n_j)^2-(\mathbf n_k^T\mathbf n_l)^2=0
$$

  Edges whose angle difference exceeds a threshold of **5–10°** are dropped. The threshold depends on how the noise level compares with the separation between angle modes in the ground truth, i.e. on the object's regularity (p. 5).
- **Reduction.** Equality is transitive, so the relation graph should have no cycles. Edges are added to $C_e^*$ in decreasing confidence order only if they create no cycle. $C_e^*$ usually has $O(m)$ edges (p. 6).
- **Feasibility.** $C_e^*$ can still contain conflicts. Interior-point non-linear programming is used to test whether Eq. (1) has any feasible solution under $C_e^*\cup C_o^*$. If not, the lowest-score relation in $C_e^*$ is removed and feasibility is tested again. Typically 1–2 relations were dropped (p. 6).

*Example (Fig. 8, p. 5; text p. 6):* $G_o$ had 84 edges, reduced to 21 relations in $C_o^*$. In the equal-angle stage, 33 initial candidates were recovered and conformed to, and a feasible solution was found without discarding any relation of $C_e$. Total time was 680 s, mostly spent in the constrained solver.

### 3.5 Placement: coaxial and coplanar (Sec. 3.2, p. 6)

**Coaxial.** Applies to two cylinders, or a cylinder and a cone. After orientation alignment their axes are already exactly parallel, so they are coaxial candidates. With $\mathbf p_i,\mathbf p_j$ points on the two axes:

**(G4)**

$$
s_p=-\Bigl|\,\bigl|(\mathbf p_i-\mathbf p_j)^T\cdot\mathbf n_i\bigr|-\lVert\mathbf p_i-\mathbf p_j\rVert\,\Bigr|,\qquad
g_p:=\bigl((\mathbf p_i-\mathbf p_j)^T\cdot\mathbf n_i\bigr)^2-\lVert\mathbf p_i-\mathbf p_j\rVert^2=0
$$

Edges are pruned when the deviation lengths exceed **2–5% of the point-set bounding-box length**. A sphere is aligned with a cone or cylinder axis by constraining the sphere centre to lie on that axis.

**Coplanar.** Cylinders and cones are clipped by axis-aligned planes, so every coplanar relation reduces to coplanarity between two planes. For planes $\chi_i,\chi_j$ with exactly parallel normals:

**(G5)**

$$
d_i=d_j\ \ (\text{normals point the same way}),\qquad d_i=-d_j\ \ (\text{opposite}),\qquad s_p=-\bigl|\,|d_i|-|d_j|\,\bigr|
$$

These relations go into the same set $C_p$. They can group primitives that RANSAC found independently, even far apart in space.

**Extraction.** The relations are sorted by decreasing confidence. As in the equal-angle case, $C_p^*\subset C_p$ is extracted by aligning to $C_p^*\cup C_e^*\cup C_o^*$ while minimizing the data error. Low-confidence relations are removed progressively until the problem is feasible.

### 3.6 Equality: radii and lengths (Sec. 3.3, p. 6)

- **Equal radii.** For two cylinders $\chi_1,\chi_2$ with comparable radii (no numeric tolerance is given):

**(G6)**

$$
g_l:=r_1-r_2=0,\qquad s_l=-|r_1-r_2|
$$

- **Equal lengths.** For two pairs of parallel planes, $\{(\mathbf n_{12},d_1),(\mathbf n_{12},d_2)\}$ and $\{(\mathbf n_{34},d_3),(\mathbf n_{34},d_4)\}$, including clipping planes. Signs of $d_i$ are adjusted so that all normals point the same way:

**(G7)**

$$
g_l:=(d_1-d_2)^2-(d_3-d_4)^2=0,\qquad s_l=-\bigl|\,|d_1-d_2|-|d_3-d_4|\,\bigr|
$$

Both kinds go into $C_l$. Redundant relations are discarded by transitivity, as for equal angles. A feasible $C_l^*$ is extracted that minimizes the data error under $C_l^*\cup C_p^*\cup C_e^*\cup C_o^*$.

### 3.7 re-RANSAC (Sec. 3.4, pp. 6–7)

Points in $P$ are reassigned to the aligned primitives. Points with high data error to every primitive become the unclaimed set $P^*$. No further spatial-consistency check is needed, because the primitives are already clipped and bounded. RANSAC is then rerun on $P^*$ with two changes:
1. The minimum allowed primitive size is lowered, based on the extent of connected components in $P^*$.
2. The relation set starts from $C_1^*:=C_l^*\cup C_p^*\cup C_e^*\cup C_o^*$ instead of empty.

The previous primitives and their points also take part in the new global alignment. Small primitives found in later passes have unstable initial parameters because of limited support; aligning them to $C_1^*$ stabilizes them (Fig. 10, p. 6).

### 3.8 Scan registration with relations (Sec. 4.3, p. 9)

ICP between scans $S_1,S_2$ can show rotational *slippage* [Gelfand and Guibas 2004]. The procedure is:
1. Learn $C^*_{S_1}$ and $C^*_{S_2}$ separately.
2. In an outer loop, extract relations on $S_1\cup T(S_2)$, where $T$ is restricted to the slippage transforms (here, rotation about the axis of $S_2$).
3. Each iteration takes the top candidate relation $c$, computes the $T$ that minimizes the data cost on $S_1\cup T(S_2)$ subject to $c$ and the established constraints, sets $S_2\leftarrow T(S_2)$, and continues.
4. A final round of global alignment on the merged data handles placement and equality.

In Fig. 15, an orthogonality relation between two cylindrical holes removes the ambiguity.

## 4. Inputs and outputs

**Inputs.** Points with unoriented normals and confidence weights. RANSAC primitives (plane, cylinder, cone, sphere) with their point sets. The thresholds below.

**Outputs.** Primitives whose parameters exactly satisfy the extracted relation sets $C_o^*,C_e^*,C_p^*,C_l^*$, the relation graphs themselves, and the clipped primitives. A clean model can be built from these (Discussion, p. 9).

**Thresholds and parameters (all values as printed):**

| Item | Value | Locator |
|---|---|---|
| Parallel vs orthogonal classification | $\theta_{ij}\le\pi/4$ is parallel, otherwise orthogonal | Sec. 3.1 a(i), p. 4 |
| Weak-edge cut-off for parallel/orthogonal | $\pi/12$ default, for moderate noise | p. 4 |
| Equal-angle node pruning | primitive pair farther apart than 10% of the larger bounding-box length | p. 5 |
| Equal-angle edge pruning | angle difference > 5–10° | p. 5 |
| Coaxial pruning | deviation > 2–5% of point-set bounding-box length | p. 6 |
| Coplanar, equal-radius, equal-length candidate tolerances | not given numerically (radii only required to be comparable) | p. 6 |
| Max outer iterations (RANSAC + alignment) | 3 | p. 4 |
| Relations dropped for infeasibility (equal angle) | typically 1–2 | p. 6 |
| Evaluation tolerance for a correct recovery | 0.1° (normals) or 0.5% of primitive bounding-box length | Table 1 caption, p. 8 |
| Synthetic normal noise | $U[-\theta^\circ,\theta^\circ]$, $\theta\in\{2,4,6,8,10\}$, 10 runs | Table 1, p. 8 |

## 5. Algorithm steps

The pseudocode below restates the pipeline in the reviewer's words:

```
input: points P with normals n_i, weights w_i
C1* <- {}                                     # relations carried across iterations
for iter = 1 .. 3:                            # or until P* small / no candidate relations
    primitives, P_i, P* <- RANSAC(P* or P, min size lowered from iter 2)   # [Schnabel 2007]
    # --- orientation: parallel / orthogonal ---
    G_o <- complete graph on primitives; classify edges by theta_ij (pi/4); drop weak (pi/12)
    for each biconnected component of G_o:
        C_o* <- reduce(sorted candidates): collapse parallel edges, add orthogonal edges,
                resolve 3-loops (ABC, ACD need parallel BD), drop lowest-confidence conflicts
    solve Eq. (1) with C1* ∪ C_o*            # interior-point NLP; P_i fixed
    # --- orientation: equal angles ---
    G_e nodes <- primitive pairs closer than 10% bbox; edges if angle diff < 5-10 deg
    C_e* <- add edges by confidence if no cycle forms
    while Eq. (1) infeasible under C_e* ∪ C_o*: drop lowest-score relation of C_e*
    # --- placement ---
    C_p <- coaxial (axis distance, prune > 2-5% bbox), sphere-on-axis, coplanar (d_i = ±d_j)
    C_p* <- feasible subset by confidence, solving with C_p* ∪ C_e* ∪ C_o*
    # --- equality ---
    C_l <- equal radii (cylinders), equal plane-pair distances
    C_l* <- non-redundant (transitivity) feasible subset, solving with C_l* ∪ C_p* ∪ C_e* ∪ C_o*
    C1* <- C_l* ∪ C_p* ∪ C_e* ∪ C_o*
    reassign points to aligned primitives; P* <- points with high error to all primitives
return aligned primitives, relation sets; optionally intersect primitives into a model
```

## 6. Computational complexity

- The exact maximal non-conflicting subset problem is related to SAT and is NP-complete; an iterative approximation is used (p. 3; Limitations, p. 10).
- Equal-angle and equal-length relations involve pairs of primitive pairs. These can produce $O(m^4)$ relations for $m$ primitives, especially in regular, closely packed configurations, which costs significant time (Limitations, p. 9). Distance pruning reduces $G_e$ to $O(m)$ nodes in most cases, and $C_e^*$ usually has $O(m)$ edges (pp. 5–6).
- Running time depends more on the complexity of the relational structure than on the sampling resolution (Performance, p. 9).
- Graph reduction makes the solver more robust and faster. For the boxy model, the parallel/orthogonal optimization took 164 s without reduction and 64 s with it. For the pipe model (696 original relations), the unreduced optimization may take hours (p. 9).

**Table 2 (p. 10).** Laptop with an Intel Core at 2.53 GHz and 2 GB RAM. Relation counts are shown before → after reduction.

| Model | Points | Primitives | parallel/ortho. | eq. angle | placement | eq. length | eq. radii | Time (s) |
|---|---|---|---|---|---|---|---|---|
| wheel | 283K | 39 | 741→0(38) | N/A | 359→75 | N/A | 66→18 | 227.3 |
| foam | 382K | 56 | 544→14(58) | 128→37 | 25→18 | 68→20 | N/A | 875.6 |
| clutch | 841K | 21 | 205→8(25) | 26→17 | 27→18 | 8→3 | 4→3 | 573.1 |
| pipe | 529K | 43 | 696→7(44) | 40→21 | 90→43 | 222→19 | 88→27 | 838.5 |
| boxy | 100K | 26 | 121→13(28) | 250→44 | 11→9 | 20→8 | 7→4 | 319.3 |

The number in parentheses in the parallel/ortho. column is not explained in the caption or the text. For the wheel model, all directions end up parallel, so no equal-angle relations exist. Coplanarity already makes all trimming-plane lengths equal, so no equal-length relations are detected either (p. 9).

## 7. Accuracy and robustness (as reported)

**Synthetic Platonic solids and boxy model (Table 1, p. 8).** Each cell shows *correct among RANSAC primitives* / *correct among optimized primitives*. In the paper these are red / blue. "nor:k" is the number of distinct ground-truth normal directions, and "len:k" the number of ground-truth equal-length groups. Correct means within 0.1° or 0.5% of the primitive bounding-box length. An asterisk means that many groups converged to equal lengths, but to a value different from the ground truth. Normal noise is $U[-\theta^\circ,\theta^\circ]$, averaged over 10 runs.

| | θ=2 | θ=4 | θ=6 | θ=8 | θ=10 |
|---|---|---|---|---|---|
| octahedron (nor:8) | 3/8 | 2/8 | 2/8 | 0/8 | 0/8 |
| (len:4) | 2/4 | 0/4 | 0/4 | 0/4* | 0/4* |
| dodecahedron (nor:12) | 5/12 | 4/12 | 3/12 | 2/12 | 2/4 |
| (len:6) | 1/6 | 0/6 | 0/6 | 0/6* | 0/2 |
| icosahedron (nor:20) | 11/20 | 7/20 | 5/20 | 5/10 | 4/7 |
| (len:10) | 5/10 | 3/10 | 1/10* | 1/10* | 0/10* |
| boxy (nor:36) | 19/36 | 10/36 | 7/36 | 5/30 | 4/15 |
| (len:66) | 49/66 | 34/66 | 24/66 | 17/36 | 9/16 |

*Reviewer reading of Table 1:*
- Up to θ = 6°, the optimized primitives recover every ground-truth normal direction for all four models, while RANSAC alone gets 19–55%.
- At θ ≥ 8°, recovery drops for the models with many closely spaced directions: icosahedron 10/20 and then 7/20, boxy 30/36 and then 15/36, dodecahedron 4/12 at 10°.
- Starred entries show that lengths can be made equal to each other while all being wrong.

**Comparison strategies (Fig. 12, p. 7).** Initial RANSAC, a greedy strategy (start from the best primitive and align the next strongest parallel/orthogonal edges, keeping aligned ones fixed), a least-squares penalty method (data term plus confidence-weighted penalties for all candidate edges), and GlobFit were compared on a CAD model scanned with a virtual scanner plus noise. The evaluation is visual: the ground-truth boundary is overlaid in black. With structured (biased) noise or misaligned scans, GlobFit favours the global relations (p. 7).

**Histograms.** The pairwise angle histograms become clean spikes after alignment (Figs. 8, 11, 13). For the wheel, RANSAC pairwise angles fall in $[0,\pi/6]$, and all of them vanish after global alignment (Fig. 14, p. 8).

## 8. Experimental methodology and results

- **Ground truth.** Where precise models exist, recovered face normals and distances between parallel primitive pairs are compared with ground truth. Otherwise the physical object was measured (Sec. 4, p. 7).
- **Synthetic (Sec. 4.1, p. 7).**
  - Octahedron, dodecahedron and icosahedron. Face normals were perturbed (to mimic misaligned multiple scans), the surfaces sampled, and independent noise added per sample. Only the top relevant number of RANSAC planes was kept, e.g. 8 for the octahedron. Results are in Table 1.
  - Two CAD models with regular angles and repeated parts, scanned virtually with noise. Results are in Figs. 3 and 12; the boxy model is also in Table 1.
- **Scanned (Sec. 4.2, pp. 7–9).**
  - *Wheel* (Fig. 14). All major axes become parallel, so the reduced orientation graph is trivial. There are many coaxial and coplanar relations and equal attributes for cones and cylinders. The equality relations produce a natural segmentation into subparts and allow exploded views along the recovered axes.
  - *Foam box* (Figs. 1, 11). Detected lengths and angles agreed with the physical model. One protrusion (the right feature in Fig. 1) differed from the other flanks by about 0.1 mm in the physical object. All such protrusions were grouped and made identical. In Fig. 1 the physical measurement 6.4 becomes 6.3 in the final model; Fig. 1 gives all lengths in mm. The authors take this as support for their prior that "if primitives are in near alignment, they are likely to be in exact alignment" (p. 8).
  - *Clutch* (Fig. 9). Small features and a poor scan: the dark material could not be painted white. Various relations were still detected correctly. Where sample points were almost absent, primitives stayed separate, because there was not enough data to justify a connection (Fig. 9 caption, p. 6; p. 8).
  - *Machine part* (Fig. 13). Coaxial, coplanar, parallel/orthogonal, equal-angle and equal-length relations converged after two RANSAC + optimization iterations. RANSAC failed to fit primitives within tolerance in parts of the top region, which were shown as an MLS surface for comparison (pp. 8–9).
- **Scan alignment** (Sec. 4.3, Fig. 15). Qualitative: the slippage ambiguity is resolved with an orthogonality relation.
- **Timings:** Table 2 above. No accuracy numbers (e.g. deviation in mm) are reported for the scanned objects beyond the Fig. 1 dimensions and the qualitative agreement statements.

## 9. Limitations

### 9.1 Stated by the authors

- **Cost of relations between pairs of pairs.** These can reach $O(m^4)$ relations for $m$ primitives, with significant computation times (Limitations, p. 9). Higher-order relations (pairs of triplets) are left to future work for the same reason (Discussion, p. 9).
- **Closely spaced values.** When the angle or length histograms have closely spaced values, more noise can hide the differences, and relations become hard to recover correctly. These errors can accumulate across primitives (pp. 9–10; Fig. 8, Table 1).
- **Chance alignments.** Alignments among several outlier primitives can get high confidence and still be undesirable. If such groups are large, biconnected decomposition cannot isolate them, and the false relations pollute the real constraints (p. 10).
- **Approximate extraction.** The approximate relation-group extraction can miss global relations or add outlier relations with high confidence (Fig. 16). The best feasible subset is not guaranteed, given the link to NP-complete satisfiability. A large data error can signal the problem, though it did not occur in the experiments (p. 10).
- **Poor data.** With poor enough data the method may not recover all global relations, and the reconstruction is only partly correct (Fig. 16, p. 9).
- **When regularization is wrong for the data (as stated).**
  - The authors acknowledge a trade-off between approximation quality and the extent of regularity detected. The method may align relations at the cost of a slightly higher data-fitting error (Discussion, p. 9).
  - The user can require that large increases in data error be disallowed, and the corresponding relations are then dropped. Pareto-optimal solutions are named as future work (p. 9).
  - Thresholds depend on the noise level relative to the separation between true modes, i.e. on how regular the object is (p. 5).
  - The foam-box example shows a real 0.1 mm difference being erased (p. 8). The starred Table 1 entries show values made equal to each other but different from the truth (p. 8).
  - Aligning to regular configurations is also proposed as a way to *find defects* in scanned models and to encode shapes as deviations from regular configurations (p. 9).
- Model reconstruction is not the primary goal. Intersections are extrapolated pairwise. For complex pairs such as cylinder–cone, only a simple numerical method that extracts a polygonal intersection curve is used (Discussion, p. 9).
- Future work: use partial relations for importance sampling inside RANSAC, and bring global relations into surface reconstruction (Sec. 5, p. 10).

### 9.2 Observed by the reviewer (interpretation)

- **The prior is design intent by construction.** Every near-relation within the thresholds becomes an exact equality constraint. There is no statistical test of whether a relation is supported beyond the noise level. That is exactly wrong for as-is geometry, where small real deviations (bending, thermal growth, FEA displacement) are the information to keep.
- **Thresholds are absolute or bounding-box-relative and set by hand per noise level.** $\pi/12$, 5–10° and 2–5% vary between experiments, and the tolerances for coplanarity and equal radii are not given at all.
- **Hard constraints only.** Once a relation is in $C^*$ it is satisfied exactly. The only escape is to drop it for infeasibility; nothing reacts to a large increase in residual (the user-controlled data-error limit is mentioned but not specified).
- **Sequential stages.** A wrong parallel collapse in stage 1 cannot be undone in later stages. Only infeasibility of later constraint sets is checked.
- **No quantitative accuracy on real scans** beyond the Fig. 1 dimensions. Timings of minutes per model (Table 2) with a commercial solver.
- **No tori.** Primitive types are plane, cylinder, right circular cone and sphere.

## 10. Relevance to ReShape (reviewer interpretation)

- **Design-intent mode (high relevance).** This is the clearest model for turning independently fitted primitives (from P05 RANSAC or P06 clustering) into a design-intent-consistent set. Useful elements:
  - the relation taxonomy: parallel, orthogonal, equal angle, coaxial, coplanar, equal radius, equal length;
  - confidence scores (G2)–(G7);
  - graph reduction to a non-redundant, conflict-free set: collapse parallels, limit orthogonal cliques to 3, cycle-free equality graphs, biconnected components against outlier primitives;
  - exact enforcement via constrained optimization with the data term.

  The output relations are also the raw material for parametric feature trees and CAD constraints (e.g. NX or CATIA sketch and assembly constraints): coaxial and equal-radius cylinders, and equal plane distances as dimensions.
- **As-is (FEA-deformed) mode (use with care).** Applied unchanged, GlobFit would snap deformed geometry back to the idealized configuration, as the foam-box example shows. For as-is reconstruction, the same relation *detection* is valuable as a diagnostic: the residual between the constrained (ideal) fit and the unconstrained fit measures deformation per feature. The paper itself suggests this when it proposes encoding shapes as deviations from regular configurations (p. 9). A ReShape implementation should keep both solutions and expose the relation set as optional, reversible constraints.
- **Mesh input.** STL meshes give dense, typically well-distributed points with reliable face normals. The noise-driven difficulties of the paper are milder, but closely spaced angles (Table 1) remain relevant for complex parts.
- **Thresholds.** ReShape should derive candidate thresholds from fit uncertainty (parameter covariance) rather than fixed angles or percentages. This is a design suggestion, not from the paper.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

**NumPy / SciPy**
- Candidate generation and scoring (G2)–(G7) are elementwise NumPy operations on primitive parameters.
- Constrained optimization of Eq. (1) and its successors: `scipy.optimize.minimize` with `NonlinearConstraint` (both available). The `trust-constr` method is a trust-region interior-point / SQP solver, similar in spirit to the solver used [Byrd et al. 2000].
- Feasibility tests (dropping the lowest-score relation until solvable) map onto repeated solves. Their cost is the main risk, given the minutes per model reported with `fmincon` (Table 2).
- Exact point-to-primitive distances for plane, cylinder, cone and sphere are closed-form in NumPy.
- An alternative is to *eliminate* constraints by reparameterization: shared normals for parallel groups, an orthonormal frame per orthogonal clique, shared radius or offset variables. Then `scipy.optimize.least_squares` (available) can be used, which is likely faster than general NLP. This is a design idea, not the paper's method.

**Graph algorithms**
- Biconnected components (Hopcroft–Tarjan) are not provided by `scipy.sparse.csgraph`, and `networkx` is not installed (capability report). They require custom code, roughly 50 lines of DFS.
- Node collapsing, 3-loop checks, cycle-free insertion (union-find for transitive equality) and conflict bookkeeping are custom.

**trimesh**
- Source of points and normals: vertices or face centroids with face normals.
- `trimesh.bounds.oriented_bounds` (available) for the bounding-box lengths used by the relative thresholds.

**OpenCascade**
- Final aligned primitives map to `gp_Pln`, `gp_Cylinder`, `gp_Cone`, `gp_Sphere` with shared `gp_Ax3` frames, and `Geom_*` surfaces (all available).
- Pairwise intersections for model building: `GeomAPI_IntSS` and `IntAna_QuadQuadGeo` (available). The probe shows exact circles, ellipses and lines for plane–quadric pairs, and B-spline curves for general cylinder–cylinder pairs. Either is preferable to the paper's polygonal approximation for complex pairs (reviewer judgement; cylinder–cone was not probed).
- B-Rep assembly from the bounded primitives could use `BOPAlgo_MakerVolume` or `BRepAlgoAPI_Splitter` (available).

**Custom development**
- The whole relation-discovery layer: graph construction, pruning, reduction, conflict resolution and staging.
- The staged constrained solve with infeasibility handling.
- The re-RANSAC loop with relation carry-over.
- For as-is mode, a dual-solution workflow (ideal vs measured) and relation acceptance tests based on fit uncertainty.

## 12. Key cited references worth following

Entries are given exactly as printed in the reference list (pp. 10–11):

- SCHNABEL, R., WAHL, R., AND KLEIN, R. 2007. Efficient ransac for point-cloud shape detection. *Computer Graphics Forum 26*, 2, 214–226. — The RANSAC front end (P05).
- SCHNABEL, R., DEGENER, P., AND KLEIN, R. 2009. Completion and reconstruction with primitive shapes. *CGF Eurographics 28*, 2, 503–512. — Primitive-guided hole filling and reconstruction; next step after detection.
- BYRD, R., GILBERT, J. C., AND NOCEDAL, J. 2000. A trust region method based on interior point techniques for nonlinear programming. *Mathematical Programming 89*, 1, 149–185. — The constrained solver used for Eq. (1).
- KANATANI, K. 2008. Statistical optimization for geometric fitting: Theoretical accuracy bound and high order error analysis. *Int. Journal of Computer Vision 80*, 167–188. — Basis of the point-to-primitive distance and fitting-accuracy view; relevant to uncertainty-based thresholds.
- HOPCROFT, J., AND TARJAN, R. 1973. Algorithm 447: efficient algorithms for graph manipulation. *Comm. of the ACM 16* (June), 372–378. — Biconnected components algorithm.
- BENKO, P., MARTIN, R. R., AND VÁRADY, T. 2001. Algorithms for reverse engineering boundary representation models. *Computer-Aided Design 33*, 11, 839 – 851. — B-Rep reverse engineering by local fitting; complementary pipeline.
- WERGHI, N., FISHER, R., ASHBROOK, A., AND ROBERTSON, C. 2002. Shape reconstruction incorporating multiple nonlinear geometric constraints. *Constraints 7*, 117–149. — Earlier constrained-fitting formulation with geometric constraints.
- FISHER, R. 2004. Applying knowledge to reverse engineering problems. *Computer-Aided Design 36*, 501–510. — Domain-knowledge constraints in reverse engineering.
- GELFAND, N., AND GUIBAS, L. J. 2004. Shape segmentation using local slippage analysis. In *Symp. on Geometry Processing*, 214–223. — Slippage, used in the scan-alignment section.
- GAL, R., SORKINE, O., MITRA, N. J., AND COHEN-OR, D. 2009. iWIRES: An analyze-and-edit approach to shape manipulation. *ACM SIGGRAPH 28*, 3, #33, 1–10. — Global relations for editing man-made shapes; relevant to feature-tree editing.
- PAULY, M., MITRA, N. J., WALLNER, J., POTTMANN, H., AND GUIBAS, L. 2008. Discovering structural regularity in 3D geometry. *ACM SIGGRAPH 27*, 3, #43, 1–11. — Detection of repeated structure (patterns), which GlobFit does not cover.

## 13. Open questions and items needing verification

1. Exact tolerances for coplanar, equal-radius (comparable radii) and equal-length candidates are not given. Nor are the tolerance for high data error in point reassignment, or the user-settable limit on data-error increase.
2. Meaning of the number in parentheses in Table 2's parallel/ortho. column (e.g. 741→0(38)).
3. How parallel collapses are parameterized in the solver (shared variable vs explicit constraint). The text implies shared variables (reviewer reading).
4. The weights $w_{\mathbf p}$ and per-point confidences $w_i$ (from a standard local covariance analysis) are not defined precisely. Is $w_{\mathbf p}$ the same as $w_i$?
5. Exact distance functions $d(\mathbf p,\chi)$ for the cone and the handling of unoriented normals in the data term are not specified; only the [Kanatani 2008] citation is given.
6. How sign ambiguity is resolved for orthogonality when normals are unoriented. $\mathbf n_i^T\mathbf n_j=0$ is sign-free, but the equal-angle constraint uses squares to avoid sign issues, and the coplanar $d_i=\pm d_j$ case depends on the normal directions.
7. Author spelling: "Chrysathou" (author line, ACM reference) vs "Chrysanthou" (acknowledgements, p. 10). Use the printed author-line spelling for citation consistency with Crossref.
8. Fig. 1: the leftmost dimension label on the scanned-object photo cannot be read reliably.
