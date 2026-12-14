# P06 — Hierarchical mesh segmentation based on fitting primitives

| Field | Value |
|---|---|
| Citation key | Attene2006 |
| Authors | Marco Attene, Bianca Falcidieno, Michela Spagnuolo (Istituto per la Matematica Applicata e le Tecnologie Informatiche, CNR, Genova) |
| Title | Hierarchical mesh segmentation based on fitting primitives |
| Venue | The Visual Computer, vol. 22, pp. 181–193. The PDF prints "Visual Comput (2006) 22: 181–193". The issue number 3 comes from Crossref; it is not printed in this PDF. |
| Year | 2006 (published online 3 February 2006, p. 1) |
| DOI | 10.1007/s00371-006-0375-x (printed, p. 1) |
| Local file | `references/Papers/06 — Hierarchical Mesh Segmentation Based on Fitting Primitives.pdf` (local only, not in Git) |
| Version read | Publisher version (Springer-Verlag 2006, "Original Article") |
| Page mapping | PDF page 1 = journal page 181, so PDF page $k$ = journal page $180+k$ (PDF p. 13 = p. 193) |
| Pages read | 1–13 of 13 (p. 13 contains the end of the reference list and the author biographies) |
| Review status | Fully reviewed |

Reading note: the Read tool refused the PDF as "password-protected". All pages were rendered to PNG (150 dpi), and every equation and the Fig. 6 error box were re-rendered at 300 dpi. All pages were legible. The paper does not number its equations; the labels (E1)–(E8) below were added by the reviewer.

## 1. Problem addressed

The paper splits a triangle mesh into connected regions, each approximated by one primitive from a given, arbitrary set. The tested set is planes, spheres and cylinders (Abstract, p. 1; Sec. 1, p. 2). The target is *regular models* (CSG-like shapes, assemblies of physical primitives) for reverse engineering. In that setting, a user normally has to draw feature lines by hand or clean up automatic results (Sec. 1, pp. 1–2).

The authors want a method that is fully automatic, needs no seeds and no user parameters, produces a whole hierarchy of segmentations, and is fast (Sec. 2.2, p. 3; Sec. 9, p. 12). It should avoid the main problems of the two families of prior methods:

- Feature-line methods leave gaps in region boundaries (Sec. 2.1, p. 2).
- Region growing depends on the choice and number of seeds and can get stuck in local minima (Sec. 2.2, p. 3).

## 2. Proposed methodology

The method is a variant of Hierarchical Face Clustering (HFC) of Garland et al. [8] (Sec. 3, p. 3; Sec. 4, p. 3):

1. **Dual graph.** Each triangle is a node. A dual arc connects two triangles that share an edge (Sec. 3, p. 3; Fig. 1).
2. **Clusters and contractions.** A cluster is a connected set of triangles, not necessarily simply connected (Sec. 3, p. 3). Merging two adjacent clusters is a contraction of a dual edge: the two nodes are identified and adjacency is updated (Fig. 1, p. 3).
3. **Priority queue.** Every dual edge has a cost. The edge with the lowest cost is popped and contracted. The costs of all edges incident to the new node are recomputed, and their queue positions updated (Sec. 3, p. 3).
4. **Cost of merging (the paper's change to HFC).** For each primitive type, the best-fitting primitive for the union of the two clusters is computed and its approximation error evaluated. The cost is the **minimum of these errors** over all primitive types (Sec. 4, p. 4). The same error metric is used for all primitives, so the errors can be compared directly (Abstract, p. 1).
5. **Binary cluster tree.** Repeating this until one cluster remains gives a binary tree of clusters. Each cluster is fitted by one of the primitives (Abstract, p. 1). Any level can then be browsed interactively (Sec. 7.1, p. 8).

Original HFC [8] used only planes (PCA fit), with the integral $L^2$ distance of the vertices to the plane as cost (Sec. 3, p. 3). Here the primitive type of a merged cluster does not depend on the types of its two children: it is chosen only by which primitive best fits all its triangles (Sec. 7.1, p. 8).

## 3. Mathematical foundation

### 3.1 Notation (Sec. 3, p. 3; Sec. 4, p. 4)

- $M=(V,E,T)$: a manifold triangle mesh, possibly with boundary.
- $D=(C,A)$: its dual graph. Nodes $C$ are triangles; arcs $A$ join triangles that share an edge.
- $v_i$: a vertex of the cluster.
- $a(v)$: the **restricted Voronoi area** of vertex $v$. It is one third of the total area of the triangles that are incident at $v$ *and belong to the cluster under consideration* [15] (Sec. 4, p. 4). If a non-integral error is wanted, $a(v_i)=1$ for all vertices (Sec. 5.1, p. 4).

### 3.2 Error metric (Sec. 4, p. 4)

Two error models are discussed:

- If the mesh interpolates scattered points, only vertex positions are reliable. The $L^2$ error is then the sum of squared vertex distances to the primitive [8].
- If the mesh comes from simplification, integrating the squared distance over the whole surface [7] is more appropriate.

Closed forms for integral squared distances are hard to derive for some primitives, and numerical integration costs too much. The paper therefore approximates the integral $L^2$ error by the **area-weighted sum of squared vertex distances**, i.e. a numerical integration discretized at the vertices.

### 3.3 Planes (Sec. 5.1, pp. 4–5)

The plane is fitted by PCA [7, 8].

**(E1)** Weighted covariance of the cluster vertices:

$$
Cov_v=\sum_i a(v_i)\,(v_i-\bar v)(v_i-\bar v)^T,\qquad \bar v=\frac{\sum_i a(v_i)\,v_i}{\sum_i a(v_i)}
$$

The plane passes through $\bar v$. Its normal $n$ is the eigenvector of the **minimum** eigenvalue of $Cov_v$.

**(E2)** Plane error:

$$
L^2=\sum_i a(v_i)\,\bigl(n(v_i-\bar v)\bigr)^2
$$

Here $n(v_i-\bar v)$ is the dot product of the unit normal with $v_i-\bar v$.

### 3.4 Spheres (Sec. 5.2, pp. 5–6)

Let $P$ be $n$ points $(x_i,y_i,z_i)$. The sphere $S$ with centre $c=(c_x,c_y,c_z)$ and radius $r$ is $(x-c_x)^2+(y-c_y)^2+(z-c_z)^2-r^2=0$.

**(E3)** Squared Euclidean distance of $p_i$ to the sphere:

$$
d^2(p_i,S)=\left(\sqrt{(x_i-c_x)^2+(y_i-c_y)^2+(z_i-c_z)^2}-r\right)^2
$$

The geometric fit $\min\left(\sum_{i=1}^n d^2(p_i,S)\right)$ is non-linear and could be solved by Gauss–Newton [25]. The authors say this is too expensive inside the clustering loop, so they use the **algebraic distance** [20] instead. Expanding the sphere equation gives

$$
x^2+y^2+z^2+c_x^2+c_y^2+c_z^2-2c_xx-2c_yy-2c_zz-r^2=0
$$

**(E4)** In vector form, linear in four unknowns:

$$
\begin{bmatrix}2x & 2y & 2z & 1\end{bmatrix}
\begin{bmatrix}c_x\\ c_y\\ c_z\\ r^2-c_x^2-c_y^2-c_z^2\end{bmatrix}=x^2+y^2+z^2
$$

**(E5)** Over all points this is the overdetermined system $Aw=b$:

$$
A=\begin{bmatrix}2x_1&2y_1&2z_1&1\\2x_2&2y_2&2z_2&1\\ &\vdots& & \\2x_n&2y_n&2z_n&1\end{bmatrix},\quad
b=\begin{bmatrix}x_1^2+y_1^2+z_1^2\\x_2^2+y_2^2+z_2^2\\ \vdots\\x_n^2+y_n^2+z_n^2\end{bmatrix},\quad
w=\begin{bmatrix}c_x\\c_y\\c_z\\r^2-c_x^2-c_y^2-c_z^2\end{bmatrix}
$$

It is solved in the least-squares sense as $w=(A^TA)^{-1}A^Tb$. For weighted points, each equation (row) is multiplied by its weight (p. 5). Recovering $r$ from $w_4$, as $r=\sqrt{w_4+c_x^2+c_y^2+c_z^2}$, follows from the definition of $w$ but is not written out in the paper.

Stated properties (p. 5):
- If all points lie exactly on a sphere, the solution is exact.
- Otherwise it is close enough to an iterative (Gauss–Newton) solution for segmentation purposes. It can be used to initialize a regression when more precision is needed.

**Alternative tested: Pratt's direct fit [20]** (p. 5). The sphere is written as $A(x^2+y^2+z^2)+Bx+Cy+Dz+E=0$ and minimized under the constraint

$$
B^2+C^2+D^2-4AE=1
$$

(Here $A,\dots,E$ are scalar coefficients, not the matrix $A$ above.) This is much more precise when there are few points, and virtually equivalent to the unconstrained version ($A=1$) when there are many. It needs a $5\times5$ eigensystem via Lagrange multipliers instead of a $4\times4$ inversion. The authors judge the extra cost unjustified for segmentation of dense models with few primitives.

**(E6)** Sphere error, once $c$ and $r$ are known (p. 6):

$$
L^2=\sum_i a(v_i)\,\bigl(\lVert v_i-c\rVert_2-r\bigr)^2
$$

### 3.5 Cylinders (Sec. 5.3, pp. 6–7)

A cylinder is represented by its radius, a unit vector parallel to the axis, and a point on the axis called the *center* (p. 6).

**Axis direction from normal variation.** A cluster's normal field looks like that of an ideal cylinder if the normal variation is roughly zero in one direction and maximal and roughly constant in all orthogonal directions. For a piecewise-linear cluster, normals change only across edges, so the variation is integrated over the internal edges:

**(E7)**

$$
Cov_c=\sum_i |e_i|\,\beta(e_i)\,\bar e_i\bar e_i^{\,T}
$$

- $e_i$: an internal edge of the cluster; $|e_i|$: its length.
- $\bar e_i$: the unit vector parallel to $e_i$.
- $\beta(e_i)$: the signed angle between the normals of the two triangles sharing $e_i$, positive if convex and negative if concave.

If the cluster is the intersection of the mesh with a ball of radius $B$ centred at a vertex $v$, then $Cov_c$ divided by the cluster area is the curvature tensor at $v$ of [1], as long as the cluster is homeomorphic to a disk (p. 6).

The axis direction $n$, the direction of **minimal normal variation**, is the eigenvector of the **maximum** eigenvalue of $Cov_c$. The paper calls $Cov_c$ symmetric and positive semi-definite (p. 6).

**Centre and radius by a 2D circle fit.** Let $c_m$ be the cluster's centre of mass. Build an orthonormal basis $\langle n,e_x,e_y\rangle$, where $e_x,e_y$ may be the other two eigenvectors of $Cov_c$ or any orthonormal pair orthogonal to $n$. Map each vertex to

$$
\wp(v_i)=\langle (v_i-c_m)e_x,\ (v_i-c_m)e_y\rangle
$$

These are dot products, i.e. the projection onto the plane through $c_m$ with normal $n$. Fit a 2D circle with centre $(c_x,c_y)$ to these points with the sphere method reduced by one dimension. Map back with $c=c_m+e_xc_x+e_yc_y$ (p. 6).

**(E8)** Cylinder error:

$$
L^2=\sum_i a(v_i)\,\bigl(\lVert (v_i-c)\times n\rVert_2-r\bigr)^2
$$

where $\times$ is the cross product.

**Why not the Gaussian-image method (pp. 6–7; Fig. 3, p. 6).** Earlier work [28], [5] fits a plane through the origin to the normals on the Gaussian sphere; the axis is that plane's normal. This works when normals are estimated with a large support and the data has already been roughly segmented. In a hierarchical, bottom-up setting neither holds, and a small amount of noise can ruin the axis: Fig. 3b shows the plane normal nearly orthogonal to the true axis. The authors report that the normal-variation tensor stays robust even when noise grows significantly (p. 7). They also note that noise at one scale may be a surface feature at a finer resolution (p. 7).

### 3.6 Primitive selection

For every candidate merge, all primitives are fitted to the union and the minimum error defines both the cost and the cluster's type (Sec. 4, p. 4; Sec. 7.1, p. 8). Initially, each triangle is its own planar cluster, best fitted by a plane (Sec. 7.1, p. 8).

## 4. Inputs and outputs

**Input.** A manifold triangle mesh, possibly with boundary (Sec. 3, p. 3), and the set of primitive types (planes, spheres, cylinders in the prototype). The user sets no parameters for the clustering itself (Sec. 2.2, p. 3). An internal numerical threshold of $1.0\times10^{-15}$ is used (Sec. 6, footnote 1, p. 7).

**Output.** A binary tree of clusters. Each node is a connected triangle set with a primitive type, its parameters and its error (Abstract, p. 1). A flat segmentation is taken from the tree by choosing the number of clusters, or a threshold error, with an interactive slider (Sec. 7.1, p. 8; Figs. 4 and 11). The paper does not describe automatic level selection. It says the number of clusters needed for a fair approximation must currently be set by the user from his or her own knowledge (p. 8).

## 5. Algorithm steps

The paper describes the algorithm in prose only (Secs. 3, 4, 6). The restatement below is the reviewer's:

```
input : manifold triangle mesh M = (V, E, T); primitive types {plane, sphere, cylinder}
init  : every triangle t is a cluster (type plane, error 0)
        build dual graph D = (C, A)
        for each dual edge (a, b): cost(a,b) = min over types of L2_type(a ∪ b)   # E2, E6, E8
        push all dual edges into a min-priority queue
while queue not empty:
    (a, b) <- pop edge with lowest cost
        # costs below 1e-15 are snapped to 0 (Sec. 6, footnote 1)
        # among zero-cost edges, prefer the contraction giving the node of lowest degree
    c <- a ∪ b ; record tree node c with children a, b, best type, parameters, error
    update adjacency: arcs of a and b now point to c (merging parallel arcs)
    for each neighbour x of c:
        refit every primitive type to c ∪ x using incrementally maintained
        sums (Cov_v, Cov_c, A^T A, A^T b, ...); cost(c,x) = min error; reposition in queue
output: binary cluster tree; a segmentation with k clusters = state after |T| - k contractions
```

Implementation details from Sec. 6 (p. 7):
- After each contraction, new primitives must be fitted for all edges incident to the new node. To keep this affordable, entities such as $Cov_c$, $A^TA$ and $A^Tb$ are computed incrementally and partial results are stored in the data structure.
- **Unbalanced tree on flat regions.** On a perfectly flat mesh, every contraction has (near-)zero error. One cluster may then grow alone and become a dual node of very high degree, causing many unused queue updates. To prevent this, errors below a threshold count as numerical noise and are set to zero. Ties between zero-cost edges go to the contraction producing the node of lowest degree, instead of being broken at random.
- Footnote 1: on the Linux-i686 test system, a threshold of $1.0\times10^{-15}$ worked well with integral $L^2$ metrics. A different system may behave differently.

## 6. Computational complexity

The paper gives no asymptotic analysis. Reported timings:

- A 100K-face mesh's complete binary tree is built in about 8 s on a P4 1.7 GHz, 512 MB RAM, Linux (Abstract, p. 1; Sec. 6, p. 7).
- Table 1 (p. 11), same machine; time is for the whole hierarchy:

| Model | Triangles | Seconds |
|---|---|---|
| Fandisk (Fig. 2, left) | 12 946 | 0.64 |
| Casting (Fig. 2, right) | 10 224 | 0.66 |
| Drill (Fig. 4) | 14 090 | 1.29 |
| Mechanical Part (Fig. 11) | 24 822 | 1.88 |
| Bunny (Fig. 10) | 69 449 | 7.01 |
| Fandisk remeshed 1 | 101 207 | 8.51 |
| Fandisk remeshed 2 | 207 136 | 22.15 |

- A variational (Lloyd [13]) refinement starting from a given resolution, as in [7], took nearly 20 times longer than the greedy version with comparable results. For comparison, Wu and Kobbelt [31] report nearly three minutes for models up to 100k faces (Sec. 8, p. 10).

*Reviewer interpretation:* time per triangle grows from about 49 µs (fandisk) to 84 µs (101k) and 107 µs (207k), so scaling is mildly superlinear. That is consistent with a priority-queue method plus refits whose cost grows with cluster size. The error terms (E6) and (E8) contain square roots, so they cannot be accumulated from moment sums. Each cost evaluation must therefore touch the cluster's vertices unless an approximation is used. The paper does not say how this is handled.

## 7. Accuracy and robustness (as reported)

- **Noise and type convergence.** Clusters of different types can merge, and the merged type depends only on the best fit. This makes the method robust on noisy meshes. Small early clusters may get the wrong type (Fig. 4d), but as clustering proceeds their type quickly converges to the expected one (Fig. 4c) (Sec. 7.1, p. 8).
- **Too few clusters.** With too few clusters, the primitives can no longer approximate the shape fairly (Fig. 4a, b; p. 8).
- **Irregular sampling.** Fig. 9 (p. 10) shows a useful segmentation of a model with an extremely non-uniform vertex distribution, and Sec. 8 (p. 10) claims suitability for irregular sampling.
- **Cylinder axis robustness.** The normal-variation tensor is robust where the Gaussian-image method fails on a slightly perturbed patch (Fig. 3, p. 6; p. 7). No numbers are given.
- **Denoising (Sec. 7.2, p. 8; Figs. 5–6).** Each vertex is snapped onto the primitive of its cluster. Boundary vertices are snapped once for each incident cluster. This spreads the error and sharpens chamfered features. For the test, meshes were resampled by intersecting a uniform grid with the surface and then perturbed with noise. Snapping reduced the $L^2$ distortion against the original by up to one order of magnitude. Fig. 6 (p. 9) reports Metro [6] symmetric distortions in units of the bounding-box diagonal:

| Comparison | $L^2$ | $L^\infty$ |
|---|---|---|
| original [a] vs resampled+perturbed [b] | $5\times10^{-4}$ | $6.2\times10^{-4}$ |
| original [a] vs de-noised [d] | $4.8\times10^{-5}$ | $7.1\times10^{-5}$ |

## 8. Experimental methodology and results

- **Test models.** Fandisk segmented into 21 clusters and a casting into 45 clusters, with planes, spheres and cylinders (Fig. 2, p. 4). Other models: drill (Fig. 4, p. 7); mechanical part at 2, 6, 26 and 139 clusters (Fig. 11, p. 11); bunny (Fig. 10, p. 11); a resampled chamfered model denoised with 12 regions (Fig. 5, p. 8); the Fig. 6 test piece (p. 9); horse, human and hand abstracted by cylinders (Fig. 7, p. 9); horse with 87 clusters for skinning (Fig. 8, p. 10); and a model with extremely non-uniform vertex distribution (Fig. 9, p. 10).
- **Comparison with variational methods (Sec. 8, pp. 10–12).** Lloyd-based refinement [13] after the greedy hierarchy gave too little improvement for its cost (about 20× slower). The authors concede that when the *globally* best $n$ primitives are needed, a greedy hierarchy is not appropriate and well-designed variational methods do better. Fig. 10 (top row) illustrates this with a 2D U-shape and two rectangles: the greedy result would need its red cluster cut to give three clusters. For the bunny, 31 clusters were extracted and Wu–Kobbelt's vertex-to-proxy projection [31] was applied to make a stylized bunny (Fig. 10, bottom; p. 12). This is a qualitative comparison only.
- **Applications.** Reverse engineering (Sec. 7.1): primitive plug-ins and a slider (Fig. 4). Mesh denoising and fairing (Sec. 7.2). Cylinder-only segmentation for character skinning (Sec. 7.3, pp. 8–9). For skinning, the skeleton $S=(J,B)$ is the dual of the cluster adjacency graph: joints are arcs between clusters and bones are clusters. Virtual joints are added for clusters with one neighbour. Joints with at most two incident bones are *sensitive* (movable); the rest are *locked*. Bones between two locked joints are hidden. Deformation follows [12].
- No numerical segmentation-quality metric (such as a comparison with ground-truth segmentations) is reported.

## 9. Limitations

### 9.1 Stated by the authors

- The method is greedy. It does not compute *the* correct segmentation automatically; the user chooses the level (Sec. 7.1, p. 8).
- How many clusters a fair approximation needs depends on threshold errors that the user must currently set from his or her own knowledge (p. 8).
- It is not suitable when the globally best set of $n$ primitives is needed (Sec. 8, p. 10; Fig. 10).
- Only planes, spheres and cylinders are implemented. Tori, cones and geons are named as straightforward extensions [17, 28] (Sec. 9, p. 12).
- Zero-error regions can unbalance the tree. This is handled with a machine-dependent threshold (Sec. 6, p. 7).
- The algebraic sphere and circle fit is approximate. It can initialize a geometric regression when higher precision is needed (Sec. 5.2, p. 5).
- Future work (Sec. 9, p. 12): study how the error evolves along the hierarchy. For regular objects there are jumps in the error-versus-resolution graph, which could reveal the most significant resolutions. Other directions are $L^\infty$ metrics and compression.

### 9.2 Observed by the reviewer (interpretation)

- **Sign issue in the cylinder tensor.** (E7) uses the *signed* dihedral angle $\beta$. For a concave cylindrical cluster, such as the inner wall of a hole seen from the solid side, all $\beta<0$. $Cov_c$ is then negative semi-definite, and taking the eigenvector of the maximum eigenvalue would pick a direction near zero variation that is perpendicular to the axis. The paper's claim that $Cov_c$ is positive semi-definite only holds when all internal edges are convex. An implementation should take the eigenvalue of largest magnitude, or use $|\beta|$, for cylinder fitting. This needs verification.
- **Degenerate sphere fit on flat clusters.** For coplanar vertices, the columns of $A$ in (E5) are linearly dependent: the plane equation is a null combination. So $A^TA$ is singular, and $(A^TA)^{-1}$ fails exactly on the many early, nearly flat clusters. A rank-revealing least-squares solve or a guard is needed. The paper does not discuss this.
- **No complexity penalty in type selection.** Spheres and cylinders have more degrees of freedom than planes. A huge-radius cylinder or sphere can fit a gently curved or noisy planar region almost as well as a plane. The min-error rule then picks the type with the lowest raw error and no Occam or MDL term. Type stability is shown only qualitatively (Fig. 4).
- **Vertex weights depend on the cluster.** $a(v)$ counts only triangles inside the cluster, so boundary vertices are weighted partially. This is consistent, but it means a vertex's weight changes with every merge.
- **Boundaries follow mesh edges.** Region borders are mesh edges, so on coarse or irregular meshes they zig-zag, and true intersection curves between primitives are not computed. Snapping boundary vertices once for each incident cluster (Sec. 7.2) does not specify how the multiple snapped positions are combined.
- **Wording of the error trend.** On p. 8 the text says the user knows that "the error grows proportionally to the number of clusters". In a merge hierarchy, the approximation error actually grows as the number of clusters *decreases*. The sentence is reported as printed.

## 10. Relevance to ReShape (reviewer interpretation)

- **Mesh-native and parameter-light.** The method works directly on triangle connectivity, exactly ReShape's STL input. It gives the full hierarchy in a few seconds for 100k faces, with no seed choice. It is a strong candidate for the initial face segmentation step, or for producing an over-segmentation to feed RANSAC (P05) or a global-relation stage (P08).
- **Design-intent mode.** Clusters with primitive type and parameters map directly to analytic B-Rep faces (plane, sphere, cylinder). Snapping vertices to primitives (Sec. 7.2) is a simple way to sharpen chamfered or sampled edges before intersection-based edge reconstruction. Cones and tori must be added, which the authors say fits the framework. A complexity penalty in type selection would help produce the simplest correct primitive.
- **As-is (FEA-deformed) mode.** Because the error is an area-weighted integral $L^2$, the hierarchy degrades gracefully. A deformed cylinder merges into one cluster as long as it is still the best fit, and the residual tells how far the cluster is from analytic. The jumps in the error curve the authors observed for regular objects (Sec. 9) suggest a way to choose the level automatically. For deformed parts the jumps will be smaller, which needs testing. Clusters with large residual are natural candidates for B-spline fitting instead of an analytic primitive.
- **FEA meshes** usually have fairly uniform elements without the extreme anisotropy of Fig. 9. Voronoi-area weighting (Sec. 4) still matters at mesh-density transitions.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

**NumPy / SciPy**
- Plane PCA via `scipy.linalg.eigh` (available) on a 3×3 matrix. Sphere and circle algebraic fits via `scipy.linalg.lstsq` (available), which also handles the rank deficiency noted above. The cylinder tensor (E7) and its eigen-decomposition are 3×3 operations.
- All moment sums ($\sum a$, $\sum a v$, $\sum a vv^T$, $A^TA$, $A^Tb$, $\sum|e|\beta\bar e\bar e^T$) are additive over the merge. Each cluster can keep them as small NumPy arrays.
- `scipy.cluster.hierarchy.linkage` (available) is **not** suitable: it does not respect mesh adjacency or a custom merge cost.

**trimesh**
- `trimesh.graph.face_adjacency` (available) gives the dual-graph arcs. `face_adjacency_angles` (working in the probe) gives the dihedral angles, but they are unsigned. Convexity must come from `face_adjacency_convex` (not in the probe list, to be verified) or from a custom sign test.
- Face areas for $a(v)$: the `area_faces` attribute (standard trimesh, not in the probe list). Connected components via `trimesh.graph.connected_components` (available).

**OpenCascade**
- Final primitives map to `gp_Pln`, `gp_Sphere`, `gp_Cylinder` and `Geom_Plane`, `Geom_SphericalSurface`, `Geom_CylindricalSurface`. Faces are built with `BRepBuilderAPI_MakeFace`. Boundary curves between neighbouring primitive clusters can be computed with `GeomAPI_IntSS` / `IntAna_QuadQuadGeo`. All are available per the capability report.
- OCCT has no role in the clustering itself.

**Custom development**
- The HFC core: a dual graph with mutable adjacency, a priority queue with lazy invalidation (Python `heapq` plus version stamps), the zero-cost tie-breaking by node degree, the merge tree, and level extraction.
- Exact error evaluation per candidate merge, (E2), (E6) and (E8), needs a pass over vertices. Performance in pure Python/NumPy for 100k+ faces is the main risk and needs prototyping. Batching all incident edges of a new node into one vectorized evaluation is one mitigation.
- Additional primitives (cone, torus) with the same weighted metric, and a model-selection penalty.

## 12. Key cited references worth following

Entries are given exactly as printed in the reference list (pp. 12–13):

- 8. Garland, M., Willmott, A., Heckbert, P.S.: Hierarchical face clustering on polygonal surfaces. Proceedings ACM Symposium on Interactive 3D Graphics, pp. 49–58 (2001) — The HFC algorithm this paper extends (dual-edge contraction, quadric-based costs).
- 7. Cohen-Steiner, D., Alliez, P. and Desbrun, M.: Variational Shape Approximation. ACM Trans. Graph. 23(3), 905–914 (2004) — Variational (Lloyd) alternative and the integral-$L^2$ error view.
- 31. Wu, J., Kobbelt, L.: Structure recovery via hybrid variational surface approximation. Proc. Eurographics 2005, Comput. Graph. Forum 24(3), 277–284 (2005) — Variational fitting with planes, spheres, cylinders and rolling-ball blends; main competitor.
- 1. Alliez, P., Cohen-Steiner, D., Devillers, O., Levy, B., Desbrun, M.: Anisotropic polygonal remeshing. ACM Trans. Graph. 22(3), 485–493 (2003) — Source of the edge-based curvature tensor behind the cylinder axis estimate (E7).
- 20. Pratt, V.: Direct least-squares fitting of algebraic surfaces. Computer Graphics 21(4), 145–152 (Proceedings of SIGGRAPH'87) (1987) — Algebraic sphere fitting and the constrained variant.
- 28. Várady, T., Benkö, P., Kós, G.: Reverse engineering regular objects: simple segmentation and surface fitting procedures. Int. J. Shape Modeling 4(3), 127–141 (1998) — Regular-object reverse engineering and the Gaussian-image cylinder method.
- 5. Chaperon, T., Goulette, F.: Extracting cylinders in full 3D data using a random sampling method and the Gaussian image. Proceedings of VMV 2001, held in Stuttgart, Germany, pp. 35–42 Aka GmbH (2001) — Gaussian-image cylinder extraction that the paper argues against in a hierarchical setting.
- 17. Petitjean, S.: A survey of methods for recovering quardics in triangle meshes. ACM Comput. Surv. 34(2), 211–262 (2002) — Survey for adding further quadric primitives ("quardics" is a typo printed in the reference list).
- 15. Meyer, M., Desbrun, M., Schröder, P., Barr, A.H.: Discrete differential geometry operators for triangulated 2-manifolds. Visualization and Mathematics III, 35–57 (2003) — Source of the restricted Voronoi area weights.
- 6. Cignoni, P., Rocchini, C., Scopigno, R.: Metro: measuring error on simplified surfaces. Comput. Graph. Forum 17(2) (Proceedings of Eurographics '98), 167–174 (1998) — The symmetric mesh-distance tool used for Fig. 6; useful for ReShape validation.
- 3. Attene, M., Falcidieno, B., Rossignac, J., Spagnuolo, M.: Sharpen&bend: recovering curved sharp edges in triangle meshes produced by feature-insensitive sampling. IEEE Trans. Vis. Comput. Graph.11(2), 181–192 (2005) — Recovery of chamfered sharp edges; relevant to edge reconstruction.

## 13. Open questions and items needing verification

1. How the sphere and cylinder errors (E6, E8) are evaluated incrementally, given the square roots. Is each cost evaluation a full pass over the merged cluster's vertices?
2. The sign of $\beta$ in (E7) versus the maximum-eigenvalue rule for concave cylinders (Sec. 9.2). Test on a hole.
3. Handling of singular $A^TA$ for (near-)planar clusters in the sphere fit (E5), and for the 2D circle fit when the projected points are collinear.
4. Whether both arcs between two clusters (when clusters share several boundary segments) are merged into one dual edge. Implied by the dual-graph contraction (Fig. 1) but not stated.
5. How boundary vertices snapped to several primitives (Sec. 7.2) get their final position.
6. Whether the minimum-error rule includes any normalization by cluster area. The integral $L^2$ grows with area, which affects the merge order between large and small clusters. The paper does not discuss it.
7. The $1.0\times10^{-15}$ zero-error threshold depends on scale and machine (footnote 1, p. 7). ReShape should use a threshold relative to model size.
8. Multiple connected components of the mesh would give a forest, not a single tree. Not discussed.
