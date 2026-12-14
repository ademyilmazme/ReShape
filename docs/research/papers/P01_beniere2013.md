# P01 — A comprehensive process of reverse engineering from 3D meshes to CAD models

| Field | Value |
|---|---|
| Citation key | Beniere2013 |
| Authors | Roseline Bénière, Gérard Subsol, Gilles Gesquière, François Le Breton, William Puech |
| Title | A comprehensive process of reverse engineering from 3D meshes to CAD models |
| Venue | Computer-Aided Design, 45(11), pp. 1382–1393 (issue number 11 is not printed in this PDF; it is from the Crossref record supplied with the assignment) |
| Year | 2013 (received 23 December 2011, accepted 8 June 2013, p. 1) |
| DOI | 10.1016/j.cad.2013.06.004 (printed on p. 1 as `http://dx.doi.org/10.1016/j.cad.2013.06.004`) |
| Local file | `references/Papers/1-A comprehensive process of reverse engineering from 3D meshes to CAD models.pdf` (local only, not in Git) |
| Version read | Publisher version (Elsevier typeset, with CrossMark) |
| Page mapping | PDF page 1 = journal page 1382; PDF page n = journal page 1381 + n; PDF page 12 = journal page 1393 |
| Pages read | 1–12 of 12 (body, figures, tables, reference list) |
| Review status | Fully reviewed |

Reading note: the Read tool refused the PDF as password-protected, so every page was rendered to PNG (150 dpi) and Table 1, the equations of p. 5 and the result tables of Figs. 14, 16 and 19 were re-rendered at 300 dpi. All pages were legible.

## 1. Problem addressed

The paper reconstructs a topologically consistent B-Rep from a triangular mesh that was produced by discretizing a CAD model (a "3D CAD mesh"), as opposed to a dense, noisy scan (Sec. 1, p. 2). Its motivation is industrial: in user tests of the C4W converter *3D Translate*, about 90 % of requests asked for a continuous format (IGES, STEP) from a mesh, and half of those concerned CAD meshes (Sec. 1, p. 2). One motivating case is a B-Rep that was meshed for a metal-press stamping simulation, after which the deformed mesh no longer matches the original CAD model (Fig. 1, p. 2).

CAD meshes differ from scans: vertex positions are treated as exact, but the mesh may be very sparse because the tessellator adds no unnecessary points (Sec. 1, p. 2). The authors argue that most reverse engineering methods target dense scans and fail on sparse CAD meshes (Sec. 1, p. 2). The target output is a B-Rep whose faces lie on planes, spheres, cylinders and cones, with boundaries ("wires") made of edges that adjacent faces share (Sec. 1, p. 2).

## 2. Proposed methodology

Three steps (Sec. 3.1, Fig. 4, p. 4):

1. **Primitive extraction.** Compute discrete principal curvatures and directions at each vertex. Grow "point areas" of vertices with matching curvature signatures, classify each area as plane, sphere, cylinder or cone, and fit its parameters (Sec. 3.2, pp. 4–6). An optional dihedral-angle pre-segmentation improves curvature on sparse meshes (Sec. 3.2.3, p. 6).
2. **Wire construction.** Extend the point areas, derive "common points" between primitive pairs, and build an adjacency graph. Intersect adjacent primitives with Open CASCADE, validate each intersection curve against the common points, find "junctions" (vertices shared by three primitives), cut curves into edges, and assemble edges into closed wires, using a weighted greedy path when several are possible (Sec. 3.3, pp. 6–8).
3. **B-Rep creation.** Combine primitives, wires and the adjacency graph into a B-Rep in which each edge is stored once and referenced by the wires of both adjacent faces (Sec. 3.4, p. 8).

The method was implemented in the C4W package *3D Shop* and runs without user interaction (Sec. 4, p. 8).

## 3. Mathematical foundation

### 3.1 Curvature signatures of primitives

Each surface point has principal curvatures $k_{\min}$, $k_{\max}$ and principal directions $\mathbf{d}_{\min}$, $\mathbf{d}_{\max}$ (Sec. 3.2, p. 4). The paper uses these signatures (Table 1, p. 5):

| Primitive | $k_{\min}$ | $k_{\max}$ | $\mathbf{dir}_{\min}$ | $\mathbf{dir}_{\max}$ |
|---|---|---|---|---|
| Plane | $=0$ | $=0$ | Not defined | Not defined |
| Sphere | $=1/\text{Rayon}$ | $=1/\text{Rayon}$ | Not defined | Not defined |
| Cone/cylinder (first row) | $=0$ | $=1/\text{dist(Point,Axis)}$ | $=$ generating line | Not used |
| Cone/cylinder (second row) | $=1/\text{dist(Point,Axis)}$ | $=0$ | Not used | $=$ generating line |

"Rayon" (French for radius) is printed as such. The paper does not say why cone/cylinder has two rows. Reviewer interpretation: the rows probably cover the two signs of the nonzero curvature (convex versus concave), so that the zero curvature can be either the minimum or the maximum. Also, for a cone the nonzero principal curvature is the inverse of the distance *along the normal* to the axis, not of the perpendicular point-to-axis distance. The printed "dist(Point,Axis)" is exact only for cylinders. The text of Sec. 3.2.2 uses the along-normal version, which is the correct one.

**Curvature estimation.** The method combines the estimators of [25] and [26]: a discrete curvature is computed for each neighbour vertex, then a regression based on the Euler formula yields the principal curvatures (Sec. 3.2, p. 4). No formula, neighbourhood size or weighting is printed. Reviewer note: the Euler formula is $k_n(\theta) = k_1\cos^2\theta + k_2\sin^2\theta$. Fitting it by least squares to per-neighbour normal-curvature samples is the standard reading of this description, but the paper gives no details.

### 3.2 Plane and sphere fitting (Sec. 3.2.1, p. 5)

A plane is fitted by linear regression of the implicit equation

$$
ax + by + cz + d = 0. \qquad (1)
$$

Here $(a,b,c)$ is the plane normal, $d$ the offset and $(x,y,z)$ a vertex of the point area. The normalization used to avoid the trivial solution is not stated.

The sphere is written as

$$
r = \sqrt{(x_c - x)^2 + (y_c - y)^2 + (z_c - z)^2} \qquad (2)
$$

with centre $(x_c,y_c,z_c)$ and radius $r$. This form is nonlinear in the unknowns, so the authors use the variable change of Pratt [27]:

$$
x^2 + y^2 + z^2 + xA_1 + yA_2 + zA_3 + A_0 = 0, \quad \text{with: } \begin{cases} A_0 = x_c^2 + y_c^2 + z_c^2 - r^2 \\ A_1 = -2x_c \\ A_2 = -2y_c \\ A_3 = -2z_c . \end{cases} \qquad (3)
$$

This form is linear in $A_0,\dots,A_3$ and is solved by least squares (Sec. 3.2.1, p. 5).

### 3.3 Cone/cylinder point criterion (Sec. 3.2.2, Fig. 6, p. 5)

For a cone or cylinder, $k_{\min}=0$, $\mathbf{d}_{\min}$ follows the generating line, and $P + \mathbf{n}\cdot\frac{1}{k_{\max}}$ lies on the rotation axis, where $P$ is a surface point and $\mathbf{n}$ its normal (p. 5). The test for whether two neighbouring points $P1$ and $P2$ lie on the *same* cone or cylinder works as follows:

$$
P1' = P1 + \mathbf{n1}\cdot\frac{1}{\mathrm{Cur1}}, \qquad P2' = P2 + \mathbf{n2}\cdot\frac{1}{\mathrm{Cur2}}
$$

$P1'$ and $P2'$ define a candidate axis $A$. $(P1,\mathbf{d_0 1})$ and $(P2,\mathbf{d_0 2})$ define two candidate generating lines, where $\mathbf{n1}$, $\mathbf{n2}$ are the normals, $\mathrm{Cur1}$, $\mathrm{Cur2}$ the (nonzero) curvatures and $\mathbf{d_0 1}$, $\mathbf{d_0 2}$ the zero-curvature principal directions. The two points belong to the same cone or cylinder if the angles $\alpha 1$ and $\alpha 2$ between $A$ and the two generating lines are identical. For a cylinder both angles are close to 0 (p. 5; Fig. 6 shows the apex $S$ and $\alpha 1=\alpha 2$). No tolerance on $|\alpha1-\alpha2|$ is given. The authors present this as a new criterion that rejects points of other ruled surfaces that also have one zero curvature (p. 5).

### 3.4 Axis, radius and angle from the Gaussian image (Secs. 3.2.2–3.2.3, pp. 5–6)

For each cone/cylinder point area the normals are mapped to the Gaussian sphere. For a cylinder the Gaussian image is a circle (Fig. 7, p. 6). The normal of the plane fitted to the Gaussian image is the axis direction, and for the cone the same construction also gives the angle (p. 6). For the cylinder radius, the area's points are projected onto the plane perpendicular to the axis. They form a circle whose radius is the cylinder radius and whose centre is an axis point (p. 6). The circle-fitting method, the cone apex computation and the definition of the reported cone "angle" (full or half angle) are not given.

## 4. Inputs and outputs

| Item | Description | Locator |
|---|---|---|
| Input | Triangular mesh from CAD discretization; vertex coordinates assumed exact; may be sparse and irregular | Sec. 1, p. 2; Sec. 4.2, p. 9 |
| Input parameters | Set of thresholds ($\epsilon_{SP}$, $\epsilon_{PL}$, $\epsilon_{Co}$, dihedral angle, extension distance); the authors say these *could* be derived from mesh characteristics, e.g. proportional to maximal or mean edge length, and from mesh type (CAD or scan) | Sec. 3.2, p. 5; Sec. 4, p. 8 |
| Intermediate | Point areas, extended areas, common points, adjacency graph, valid intersection curves, junctions, edges, wires | Secs. 3.2–3.3 |
| Output | B-Rep with faces on plane/sphere/cylinder/cone, each face with its type, parameters, one outer wire and zero or more inner wires; shared edges | Sec. 3.4, p. 8 |
| Export | Can be stored in IGES or STEP via C4W software | Sec. 1, p. 2 |

Surface types supported: plane, sphere, cylinder, cone. **Torus is not supported.** It is named only as future work (Sec. 5, pp. 10–11). Freeform surfaces, fillets and blends are also not supported (Sec. 5, p. 11).

## 5. Algorithm steps

Reviewer-written pseudocode of the described procedure:

```
INPUT mesh M (exact vertices), thresholds eps_SP, eps_PL, eps_Co, theta_dihedral, d_ext

# Step 1a (optional, needed for sparse meshes): pre-segmentation (Sec. 3.2.3, p. 6)
for each unused triangle t: start sub-mesh; grow to neighbour triangles while the
    dihedral angle between neighbour and sub-mesh triangle > theta_dihedral
compute curvature per vertex using only neighbours inside the same sub-mesh

# Step 1b: curvature (Sec. 3.2, p. 4)
for each vertex: k_min, k_max, d_min, d_max via Euler-formula regression [25,26]

# Step 1c: point areas by propagation (Secs. 3.2.1-3.2.2, p. 5)
plane/sphere areas: grow over neighbours with |k_max - k_min| < eps_SP
    if |(k_max + k_min)/2| < eps_PL: plane, fit Eq. (1) by linear regression
    else: sphere, fit Eq. (3) by least squares
cone/cylinder areas: neighbours with k_min < eps_Co and k_max > eps_Co
    accept neighbour only if the alpha1 = alpha2 criterion (Fig. 6) holds
    fit axis from Gaussian-image plane, radius from projected circle
(vertices on primitive limits are not admitted; their curvature is disturbed)

# Step 2a: extended areas and adjacency (Sec. 3.3.1, p. 6)
extend each point area: add adjacent vertex if distance(vertex, primitive) < d_ext,
    then also examine its neighbours
common_points(Pi,Pj) = vertices lying in both extended areas
adjacency graph: node per primitive; edge if common_points non-empty

# Step 2b: intersection curves (Sec. 3.3.2, p. 6)
for each graph edge (Pi,Pj): curves = OpenCascade intersection of the untrimmed surfaces
    keep a curve only if consistent with common_points(Pi,Pj)

# Step 2c: junctions and edges (Sec. 3.3.3, pp. 6-7)
intersect all valid curves pairwise -> candidate junctions
keep a junction only if the two curves involve exactly 3 distinct primitives,
    mutually adjacent (a 3-cycle in the adjacency graph)
fuse junctions that represent the same vertex
cut curves at junctions -> edges; delete edges with a free (unconnected) end

# Step 2d: wires (Sec. 3.3.4, pp. 7-8)
for each primitive: find closed paths of its edges (1 outer + 0..n inner wires)
    if unique: take it
    else: weight(edge) = mean distance between edge and extended areas
          start from lowest-weight edge; repeatedly append connected edge of lowest weight
          stop when closed (keep wire) or no candidate (reject)

# Step 3: B-Rep (Sec. 3.4, p. 8)
face = (primitive type, parameters, wires); each edge stored once, referenced by both faces
check: model closed, i.e. every face fully bounded by edges
```

Notes on the wire step from the paper:

- In Fig. 11 (p. 8), a junction with three edges triggers weighting. The figure labels two edges near the ambiguous corner with weight 5 and the others with 0.1, and the path through the low-weight edges is chosen.
- Wires built this way are closed and cannot self-intersect, because a self-intersection would have produced an extra junction (Sec. 3.3.4, p. 8).
- The 14-plane test object of Fig. 10 (p. 8) and the wires of Fig. 12 (p. 8) illustrate the procedure.
- A highlight claims that B-Rep creation works even for an outline on a periodic surface (p. 1). The body does not explain how seams or periodicity are handled.

## 6. Computational complexity

No asymptotic analysis is given. The authors state that run time depends on the number of primitives and, strongly, on the number and complexity of wires. Topology creation and wire construction dominate (Sec. 4.3, p. 10). They contrast *PlanesAndCylinders* (736 triangles, 22 primitives, 3 s) with *Plate* (3220 triangles, 39 primitives, 2 s) and attribute the difference to edge weighting and best-path extraction (Sec. 4.3, p. 10).

Reviewer interpretation: junction detection intersects all valid curves pairwise, so it scales at least quadratically with the number of valid intersection curves unless restricted to adjacency 3-cycles. The greedy wire search is cheap per face, but its cost grows with the number of candidate edges around high-valence faces, such as the *Tree* plane adjacent to 16 primitives.

## 7. Accuracy and robustness (as reported)

- Recovered parameters match design values to three decimals for axes, radii and plane offsets. Cone angle 45 → 45.019 and plane offset 116.5 → 116.514 are the largest deviations shown (Figs. 14, 16, 19, pp. 9–11).
- The mesh-to-B-Rep distance (B-Rep densely sampled, distance to the mesh, p. 9) has mean ≈ 0. Maxima are 0.266 mm, 0.275 mm and 0.052 (units not printed for the last; presumably mm). The authors attribute the maxima to discretization error located along salient edges, not to the reconstruction (p. 9).
- Pre-segmentation is credited with making extraction work on sparse meshes. Without it, some primitives are not found at all (Sec. 3.2.3, p. 6; Sec. 4.2, p. 9).
- The authors claim good results whatever the mesh structure, dense or sparse, regular or not (Sec. 5, p. 10). Only sparse CAD meshes are tested.
- No noise, scan or deformed-mesh experiments, failure statistics or sensitivity studies of the thresholds are reported.

## 8. Experimental methodology and results

All test meshes come from CAD models with known parameters (Secs. 4.1–4.2, pp. 8–9). Two are synthetic and two are real robot parts designed and meshed in SolidWorks 2010 (p. 9). Hardware: Intel Core 2 Duo 2.33 GHz, 4 GB RAM (Table 2, p. 10).

| Mesh | Vertices | Triangles | Primitives extracted | Time | Locator |
|---|---|---|---|---|---|
| PlanesAndCylinders | 358 | 736 | 22 (6 cylinders, 16 planes) | 3 s | Fig. 13, p. 9; Table 2, p. 10 |
| Tree | 966 | 1928 | 78 (1 cone, 6 cylinders, 71 planes) | 1 min 32 s | Fig. 15, p. 9; Table 2 |
| Cylinder adaptor | 268 | 540 | 10 (3 cylinders, 7 planes) | 1 s | Fig. 18, p. 10; Table 2 |
| Plate | 1585 | 3220 | 39 (21 cylinders, 18 planes) | 2 s | Fig. 20, p. 11; Table 2 |

Parameter recovery (design value → recovered value), with distance statistics between mesh and reconstructed B-Rep:

| Model | Primitive | Design | Recovered | Distance min / mean / max | Locator |
|---|---|---|---|---|---|
| PlanesAndCylinders (8 mm × 24 mm labels) | Cylinder axis / radius | (0;1;0) / 2 | (0.000;1.000;0.000) / 2.000 | 0.000 / ≈0.000 / 0.266 | Fig. 14, p. 9 |
| | Plane 1 $(a;b;c;d)$ | 0;1;0;5 | 0.000;1.000;0.000;5.000 | | |
| | Plane 2 | 0;0;1;2 | 0.000;0.000;1.000;2.000 | | |
| Tree (154 mm, 591 mm labels) | Cylinder1 axis / radius | (0;1;0) / 77 | (0.000;1.000;0.000) / 77.000 | 0.000 / ≈0.000 / 0.275 | Fig. 16, p. 10 |
| | Cylinder2 axis / radius | (0;1;0) / 209 | (0.000;1.000;0.000) / 209.000 | | |
| | Cone axis / angle | (0;1;0) / 45 | (0.000;1.000;0.000) / 45.019 | | |
| | Plane 1 | 0;1;0;116.5 | 0.000;1.000;0.000;116.514 | | |
| Cylinder adaptor (34 mm, 75 mm labels) | Cylinder1 axis / radius | (0;0;1) / 17 | (0.000;0.000;1.000) / 17.000 | 0.000 / ≈0.000 / 0.052 | Fig. 19, p. 11 |
| | Cylinder2 axis / radius | (0;0;1) / 7.5 | (0.000;0.000;1.000) / 7.500 | | |
| | Plane 1 | 0;0;1;29 | 0.000;0.000;1.000;29.000 | | |
| | Plane 2 | 1;0;0;5 | 1.000;0.000;0.000;5.000 | | |

No quantitative table is given for *Plate* or for the sphere-containing demonstration object of Figs. 3–9. The colour bars of Figs. 14 and 16 span ±0.06 and that of Fig. 19 spans ±0.006, below the reported maxima, so the maps saturate. In *Tree*, one large plane is linked to 16 other primitives (9 planes, 6 cylinders, 1 cone), and wires are still extracted (p. 9).

## 9. Limitations

### 9.1 Stated by the authors

- Primitives limited to planes, spheres, cones and cylinders. Ruled surfaces [29] and tori [12] are proposed as extensions. For tori, the idea is that all points share one principal curvature equal to the inverse minor radius, and the second curvature gives major radius and centre (Sec. 5, pp. 10–11).
- Fillets and blends are not reconstructed. The proposal is to label adjacency-graph edges as blends and insert the blend during B-Rep construction (Sec. 5, p. 11).
- Freeform (B-spline/NURBS) regions are not handled; this is listed as a major future improvement (Sec. 5, p. 11).
- Curvature at sparse meshes is unreliable without the dihedral pre-segmentation (Sec. 3.2.3, p. 6).
- Vertices on primitive limits get disturbed curvature, hence the extended-area step (Sec. 3.3.1, p. 6).

### 9.2 Observed by the reviewer (interpretation)

- **No threshold values are printed.** $\epsilon_{SP}$, $\epsilon_{PL}$, $\epsilon_{Co}$, the dihedral angle, the extension distance and the $\alpha1=\alpha2$ tolerance are all unspecified (Sec. 3.2, p. 5; Sec. 3.3.1, p. 6; Sec. 4, p. 8). The method is therefore not reproducible as published.
- **Junctions assume exactly three primitives per vertex** (Sec. 3.3.3, p. 6). Vertices where four or more faces meet, such as pyramid apices or some symmetric corners, are not discussed. The authors criticise Huang and Menq [7] for exactly this case (Sec. 2.1, p. 3).
- **Intersections are computed on untrimmed surfaces.** Tangent configurations, such as a cylinder tangent to a plane, are numerically ill-conditioned. The stack probe for `GeomAPI_IntSS` on a tangent plane/cylinder returns 0, 1 or 2 curves under a 1e-6 perturbation (`docs/research/support/stack_capability_report.md`, Part 2). The paper does not discuss tangency, although filleted CAD parts are full of it.
- **The intersection-curve validity test is not specified.** The paper only says curves are compared with the common points (Sec. 3.3.2, p. 6), without giving a metric or tolerance.
- **Greedy wire assembly is not globally optimal.** The paper itself says it finds a path "closer to the optimal" (p. 8), and a wrong early choice leads to rejection of the wire.
- **The test set is small**: 4 meshes, at most 78 primitives, no spheres in the quantitative tests, all CAD-tessellated and axis-aligned. The claimed independence from mesh structure (dense, irregular) is not tested.
- **The industrial motivation is not tested.** Fig. 1 cites stamping-simulation meshes, but no deformed mesh is processed. Exact-primitive assumptions and fixed curvature thresholds will not hold on such meshes.
- **Recovered values are reported to three decimals against axis-aligned design values.** No constraint snapping (parallelism, coaxiality) is performed; the closeness comes from the exactness of the vertices.
- **Text and data do not match on timing.** The text describes PlanesAndCylinders as taking far longer than Plate (p. 10), but Table 2 shows 3 s versus 2 s.

## 10. Relevance to ReShape (reviewer interpretation)

This is the closest published end-to-end analogue of ReShape's analytic B-Rep path. The input is a tessellated CAD mesh, the output a closed B-Rep of analytic faces, and Open CASCADE is used for the intersections.

**Design Intent mode.**
- The pipeline transfers almost directly: curvature classification, region growing, analytic fitting, adjacency graph, OCC intersections, junction-based edge cutting and shared-edge B-Rep assembly.
- Points to adopt:
  - Dihedral-angle pre-segmentation before curvature estimation on sparse meshes.
  - The axis-consistency criterion $\alpha1=\alpha2$, which separates true cones and cylinders from other ruled regions.
  - Gaussian-image plane fitting for the axis.
  - "Extended areas" and "common points", which give an evidence-based adjacency graph and a validity test for intersection branches.
  - The 3-cycle condition for junctions, which is a cheap topological consistency check.
- What ReShape must add:
  - Tori (very common as fillets in tessellated CAD).
  - Fillets and blends.
  - Explicit design-intent constraints (snapping recovered axes to parallel or coaxial, radii to nominal values). P01 has no constraint step.
  - Robust handling of tangent intersections and of vertices with four or more faces.
- The validation format is a direct template for ReShape's test reports: known parameters versus recovered values, plus min/mean/max mesh-to-B-Rep distance obtained by densely sampling the B-Rep.

**As-Is mode (FEA-deformed geometry).**
- P01 assumes exact analytic surfaces and exact vertices. After deformation, $k_{\min}$ of a "cylinder" is no longer 0 and $|k_{\max}-k_{\min}|$ of a "plane" is no longer below a tight $\epsilon$. Point areas will fragment or be misclassified, and fitted analytic surfaces will not interpolate the boundaries.
- Intersections of best-fit analytic surfaces will not coincide with the deformed mesh's actual edges. P01's wire logic, built on intersecting fitted primitives, therefore yields idealized edges, not as-is edges.
- For As-Is, P01 is useful mainly for its first half (segmentation and adjacency via extended areas and common points). The face geometry would need freeform (B-spline) surfaces or analytic-plus-deviation representations, and the edges would come from mesh boundaries between regions rather than from analytic intersections.
- The Fig. 1 use case (simulation-deformed meshes) matches ReShape's As-Is application, but P01 offers no evidence for it.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

**NumPy / SciPy**
- Per-vertex Euler-formula curvature regression: vectorized least squares on 1-ring samples, eigen-decomposition with `numpy.linalg.eigh`. Must be custom; the paper gives no formula.
- Plane fit (SVD), Pratt algebraic sphere fit (Eq. 3, linear `lstsq`), Gaussian-image plane fit for the axis, 2D circle fit after projection.
- Optional geometric refinement of all fits: `scipy.optimize.least_squares` (verified available).
- Region growing and connected components: `scipy.sparse.csgraph.connected_components` on a masked vertex or face adjacency matrix (verified). Nearest-point queries: `scipy.spatial.cKDTree` (verified).
- Adjacency graph, 3-cycle test, junction fusion and weighted greedy wire search are plain graph code. `networkx` is not installed, so these must be written by hand.

**trimesh**
- `face_adjacency` and face adjacency angles (verified working) give the dihedral pre-segmentation. Vertex normals and `vertex_defects` are available.
- `trimesh.curvature.discrete_mean_curvature_measure` and `proximity.closest_point` fail without `rtree` (stack report, Part 2). Curvature and point-to-surface distance must be computed with NumPy or cKDTree instead.

**OpenCascade (pythonocc-core 8.0.1.2)**
- Analytic surfaces: `Geom_Plane`, `Geom_CylindricalSurface`, `Geom_ConicalSurface`, `Geom_SphericalSurface` (and `Geom_ToroidalSurface` for the torus extension). All verified.
- Surface/surface intersection: `GeomAPI_IntSS` and closed-form `IntAna_QuadQuadGeo` (verified). The probe shows that tangent cases are ill-conditioned and that cylinder/cylinder intersections come back as B-splines.
- Edges, wires, faces, solid: `BRepBuilderAPI_MakeEdge`, `BRepBuilderAPI_MakeWire`, `BRepBuilderAPI_MakeFace` (surface + wire, verified valid in probe), `BRepBuilderAPI_Sewing`, `BRepBuilderAPI_MakeSolid`, `ShapeFix_Face`/`ShapeFix_Shell` (seams on periodic faces), validation with `BRepCheck_Analyzer`, export with `STEPControl_Writer`. All verified.
- A possible alternative to P01's hand-made junction and wire logic: bound the infinite primitives, split them against each other with `BRepAlgoAPI_Splitter`, `BOPAlgo_Builder` or `BOPAlgo_CellsBuilder`, then keep the face fragments supported by mesh evidence. `BOPAlgo_MakerVolume` (verified on loose faces) can close the solid. This trades custom topology code for Boolean robustness and should be prototyped.
- Validation sampling: `BRepMesh_IncrementalMesh` (verified) to tessellate densely, then distances via cKDTree or point-to-triangle code.

**Custom development**
- Curvature estimator with neighbourhood restricted to pre-segments.
- The $\alpha1=\alpha2$ propagation test.
- Extended areas and common points.
- Intersection-branch validation metric (must be defined; the paper does not give one).
- Junction extraction and fusion, wire search with fallback for vertices with four or more faces.
- Threshold scaling from mesh edge length.
- Torus, fillet and freeform extensions.

## 12. Key cited references worth following

- [1] Várady T, Martin R, Cox J. Reverse engineering of geometric models—an introduction. Computer-Aided Design 1997;29(4):255–68. — Canonical survey defining the segmentation/classification/fitting pipeline P01 follows.
- [6] Benkö P, Martin R, Várady T. Algorithms for reverse engineering boundary representation models. Computer-Aided Design 2001;33(11):839–51. — The main earlier complete mesh-to-B-Rep pipeline; P01 positions itself against it.
- [7] Huang J, Menq C. Automatic CAD model reconstruction from multiple point clouds for reverse engineering. Transactions of the ASME 2002;2:160–70. — Alternative complete pipeline; its limit on vertices shared by four or more primitives is relevant to junction handling.
- [9] Benkö P, Kós G, Várady T, Andor L, Ralph RM. Constrained fitting in reverse engineering. Computer Aided Geometric Design 2002;19(3):173–205. — Constraint-based fitting, the step P01 lacks for design intent.
- [10] Bénière R, Subsol G, Gesquière G, Le Breton F, Puech W. Recovering primitives in 3D CAD meshes. In: SPIE electronic imaging 2011, 3D imaging, interaction and measurement, Vol. 7864. 2011. 0R-1–9. — Earlier, more detailed description of P01's Step 1.
- [12] Lavva I, Hameiri E, Shimshoni I. Robust methods for geometric primitive recovery and estimation from range images. IEEE Transactions on Systems, Man, and Cybernetics 2007;37(3):826–45. — Curvature-based classification including tori; cited for the torus extension.
- [14] Lukács G, Martin R, Marshall D. Faithful least-squares fitting of spheres, cylinders, cones and tori for reliable segmentation. In: Computer vision—ECCV'98, Vol. 1406. 1998. p. 671–86. — Geometric (not algebraic) fitting of all quadric primitives including tori; needed beyond Pratt's fit.
- [17] Chaperon T, Goulette F. Extracting cylinders in full 3D data using a random sampling method and the Gaussian image. In: Proceedings of the vision modeling and visualization conference 2001, VMV-01. 2001. p. 35–42. — Source of the Gaussian-image axis estimation.
- [19] Chappuis C, Rassineux A, Breitkopf P, Villon P. Improving surface meshing from discrete data by feature recognition. Engineering with Computers 2004;20:202–9. — Adjacency graph of primitives and intersection-guided processing.
- [20] Patrikalakis N, Maekawa T, Mukundan H. Surface to surface intersections. IEEE Computer Graphics and Applications 1993;13(1):89–95. — Background for robust intersection computation.
- [22] Miller JR. Incremental boundary evaluation using inference of edge classifications. IEEE Computer Graphics and Applications 1993;0272(17):71–8. — Boundary-evaluation analogue for wire construction (volume as printed).
- [25] Dong C, Wang G. Curvatures estimation on triangular mesh. Journal of Zhejiang University—Science A 2005;6(1):128–36. — One of the two curvature estimators P01 combines.
- [26] Chen X, Schmitt F. Intrinsic surface properties from surface triangulation. In: ECCV, Vol. 588. 1992. p. 739–43. — Second curvature estimator (Euler-formula regression).
- [27] Pratt V. Direct least-squares fitting of algebraic surfaces. In: ACM SIGGRAPH computer graphics, Vol. 21. ACM; 1987. p. 145–52. — Source of the linearized sphere fit, Eq. (3).
- [29] Joumaa W, Harik R, Derigent W, et al. Identification of ruled surfaces in a model reconstruction step. Computer-Aided Design and Applications 2009;6(4):461–70. — Proposed extension to ruled surfaces.

## 13. Open questions and items needing verification

1. Values (or scaling rules) of $\epsilon_{SP}$, $\epsilon_{PL}$, $\epsilon_{Co}$, the dihedral-angle threshold, the extension distance and the $\alpha1=\alpha2$ tolerance are not printed. They need either reference [10] or our own calibration.
2. Dihedral-angle convention: the paper adds a neighbour when the angle "is greater than a threshold" (Sec. 3.2.3, p. 6). This only makes sense if the angle is the interior angle (180° for coplanar faces). Needs confirmation.
3. The exact curvature estimator (neighbourhood, weights, normal estimation) is inherited from [25,26] without detail.
4. Cone apex and angle computation from the Gaussian image, and whether "Angle 45" in Fig. 16 is the half-angle, are not stated.
5. Metric and tolerance used to validate intersection curves against common points (Sec. 3.3.2) are not stated.
6. Handling of vertices with four or more faces, of tangent (G1) face pairs, and of seams on periodic surfaces (claimed in the highlights, p. 1) is not described.
7. Whether Open CASCADE is also used to build and export the B-Rep, or only for intersections, is not stated. The B-Rep is described as a 3D Shop data structure (Sec. 3.4, p. 8).
8. Meaning of the "591 mm" label in Fig. 16 (p. 10) is unclear.
9. No results on scanned, noisy or deformed meshes. Applicability to As-Is reconstruction is untested.
