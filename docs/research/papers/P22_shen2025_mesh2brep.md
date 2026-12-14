# P22 — Mesh2Brep: B-Rep Reconstruction via Robust Primitive Fitting and Intersection-Aware Constraints

| Field | Value |
|---|---|
| Citation key | Shen2025Mesh2Brep |
| Authors | Zeyu Shen, Mingyang Zhao, Dong-Ming Yan, Wencheng Wang |
| Title | Mesh2Brep: B-Rep Reconstruction via Robust Primitive Fitting and Intersection-Aware Constraints |
| Venue | IEEE Transactions on Visualization and Computer Graphics 31(10):6661–6676 |
| Year | 2025 (received 7 May 2024; accepted 23 Dec 2024; published online 6 Jan 2025) |
| DOI | 10.1109/TVCG.2025.3525844 (Crossref-confirmed) |
| Local file | `references/Papers2/9. Shen et al. (2025).pdf` (local only, not in Git) |
| Version read | Published IEEE Xplore PDF (16 pp.). The supplementary material (primitive parameterisations, SVD fitting formulas, more results) was NOT available and was not read. |
| Page mapping | PDF page n = journal page 6660 + n (PDF p1 = 6661 ... p16 = 6676). References on pp. 6675–6676. |
| Pages read | 1–16, all. Text via pdftotext; equations, Algorithm 1, Tables I–II and all figures (Figs 1–18) inspected in rendered page images. |
| Review status | Fully reviewed (main paper). Supplementary material not read; statements that depend on it are marked "not in main text". |

Reading note: equations were taken from rendered images (pp. 6665–6668), not from the text layer. Locators give section, equation, figure, table and journal page. Numbers read from bar charts or curves are marked "(chart reading, approximate)".

## 1. Problem addressed

- B-Rep reconstruction from a triangle mesh. Existing methods mis-classify triangles in smoothly blended regions, and the intersections of the fitted primitives then fail or produce wrong curve types, so "intensive manual post-processing" is needed (Abstract, p. 6661; Sec. I).
- Two contributions are claimed (Sec. I, p. 6662; Sec. III): (a) outlier-resistant primitive fitting by iterating a noise-distribution estimate; (b) "intersection-aware" constraints (tangency, same-intersection-point, collinearity) next to the usual similarity-aware constraints, with a variable-reduction scheme to speed up the constrained optimisation.
- Secondary applications: blend recovery, edge sharpening, parametric editing of the input mesh (Sec. VI-B, VII-D).

## 2. Proposed methodology

Pipeline (Fig. 1, Sec. III, p. 6663; Fig. 1(a)–(e) shows segmentation, per-patch primitives, constraint refinement with vertex projection, B-Rep wireframe, and edited model with generated blends):
1. Segment the mesh with Quadric VSA [13] (Yan et al. 2006). Only the partition is kept; the types and parameters from VSA are discarded because VSA "may occasionally misclassify simple primitives as complex ones" (Sec. IV, p. 6664). Extra proxies "can be manually added" for complex models.
2. For every patch, sample points (position and normal) and fit each of five types (plane, cylinder, cone, sphere, torus) by SVD-based direct fitting [64] with iterative re-fitting (Alg. 1). Pick the type with the lowest estimated sigma.
3. Detect intersection-aware and similarity-aware constraints from the patch adjacency graph, accept those whose "uncertainty" is below a threshold t_c, and optimise all primitive parameters under equality constraints with Ipopt (Sec. V).
4. Build the B-Rep with OpenCASCADE: surface-surface intersection, boundary tracing, vertices by curve-surface intersection (Sec. VI-A).
5. Blends: where a fillet was not recovered, the intersection edge shows a larger projection error; radius from Eq. (6); add the blend with any CAD kernel (Sec. VI-A, Fig. 18).
6. Project mesh vertices onto the B-Rep elements with a non-linear projection plus smoothing (Sec. VI-B). This gives a mesh consistent with the B-Rep and is also used for editing.

Implementation: C++ with OpenCASCADE [68] and Ipopt [66] (Sec. VII, p. 6668). No statement about code or licence release in the paper.

## 3. Mathematical foundation

Notation (paper): Omega = sample set of a patch; omega_ij = sample point (position p, normal n); theta = primitive parameter set; d(p, theta) = signed distance of p to the primitive; e_i = residual; Psi = inlier set; k_sigma = inlier threshold factor.

### 3.1 Outlier-resistant fitting (Alg. 1, Sec. IV, p. 6665)

Algorithm 1 (printed; line numbers as in the paper):
```
Require: sample point set Omega, inlier threshold k_sigma
Ensure: primitive s
1: s <- null, sigma_min <- inf
2: for each primitive type T:
3:   Psi <- Omega                                  (inlier set)
4:   s_T <- FitPrimitive_T(Omega, Psi)
5:   repeat
6:     sigma <- ( 1/(|Psi|-1) * sum e_i^2 )^0.5
7:     Psi_prev <- Psi
8:     Psi <- { omega_i in Omega | e_i < k_sigma * sigma }
9:     s_T <- FitPrimitive_T(Omega, Psi)
10:  until Psi = Psi_prev
11:  if sigma < sigma_min: sigma_min <- sigma; s <- s_T
15: end for
```
Model (text, p. 6665): inlier residuals are assumed e ~ N(0, sigma^2); sigma is the "unbiased estimate" of line 6; P(e_i > k sigma | inlier) < 0.01 "when k >= 3"; default k_sigma = 4. Iterate until the inlier set is unchanged. The residuals e_i are not defined further in the main text (distance of the sample to the current fit; sum over Psi implied). The sum in line 6 is taken without mean subtraction.

Equations (rendered, p. 6665–6667):

| Eq. | Content |
|---|---|
| (1) | c_tan(theta_p, theta_c) = k_d (n_p . c_c - r_c)^2 + k_a (n_p . n_c)^2 — plane/cylinder tangency; n_p plane normal, c_c a point on the cylinder axis, r_c radius, n_c axis direction, k_d, k_a balance weights (values not given). |
| unnumbered | c_sip(a,b) = \|\|c_a - c_b\|\|_2^2 — same-intersection-point, on adjacent corners c_a, c_b. |
| unnumbered | c_lin(i,j,k) = (det(n_i . (n_j x n_k)))^2 — collinearity of three planes sharing a corner. |
| (2) | c_sim(s_i, s_j) = \|\|theta_i^k - theta_j^k\|\|_2^2 — similarity of the k-th parameter of two primitives. |
| (3) | min_theta E_f(theta) = 1/\|Omega\| sum_{p in Omega} w_i d(p, theta_j), s.t. c_i = 0 for all c_i in C. w_i = 0 for outliers, else 1. C = intersection-aware and unit-vector constraints. |
| (4) | c_unit(n) = (\|\|n\|\|_2^2 - 1)^2 |
| (5) | c*_sip = 1/N_c sum_{j=1..N_c} d(p_aux, theta_j) — differentiable replacement of c_sip; p_aux is an auxiliary point optimised together with the parameters. |
| (6) | r_blend = eps * cos(alpha) / (1 - cos(alpha)); alpha = "dihedral angle near the sharp edge", eps = mean projection error from edge points to the input mesh. |
| (7)–(9) | E = E_p + lambda_s E_s; E_p = 1/\|P\| sum \|\|p - p*\|\|^2 (p* nearest point on the B-Rep element: patch interior = primitive, border = intersection curve, corner = intersection point); E_s = 1/\|P\| sum_p 1/\|Nbr(p)\| sum_{q in Nbr(p)} \|\|p - q\|\|^2, Nbr = one-ring points of the same type; gradient descent. lambda_s not given. |
| (10) | d_P = \|\|theta_gt - theta_res\|\|_2, after scaling model and primitives to [-1,1]^3. |
| (11) | d_H = max( max_{p in S_gt} min_{q in S_res} \|\|p-q\|\|, max_{p in S_res} min_{q in S_gt} \|\|p-q\|\| ) |
| (12) | MFE(phi_i) = 1/\|Omega_i\| sum \|d(omega_ij, s_i)\| / L; L = diagonal of patch i. |

Reviewer observations on the printed equations (reviewer interpretation unless numerically checked):
- Eq. (1) has no plane offset. Tangency of a plane and a cylinder needs the distance from the axis to the plane to equal r_c, i.e. (n_p . c_c - d_p) = +-r_c with the plane offset d_p and a sign choice. As printed, the term is only correct for a plane through the origin. Likely a notation shortcut; not stated.
- Eq. (3) and (5) use d(.) (signed distance) without absolute value or square. A signed sum can cancel. The text calls E_f "the average projection distance". A squared or absolute distance is presumably meant; not stated.
- Eq. (6), reviewer derivation, checked numerically (reviewer working script `eq6.py`, not kept in the repository): for a constant-radius fillet r between two planes with turning angle t (t = pi - interior angle), the distance from the sharp edge line to the fillet arc is r(1/cos(t/2) - 1). Setting alpha = t/2 gives eps = r(1 - cos alpha)/cos alpha, which is Eq. (6) rearranged. Eq. (6) therefore holds exactly if alpha is half the turning (exterior) angle and eps is the peak distance. Checked for t = 30, 60, 90, 120 deg: recovered r = 2.0 in all four. If alpha is the full dihedral turning angle, or the interior angle, the formula gives wrong radii (r = 0 at a 90 deg corner). The paper's wording "dihedral angle near the sharp edge" does not fix the convention. The paper uses the MEAN projection error of edge points, which is less than the peak, so a bias is expected.
- The 4-sigma rule, reviewer simulation (reviewer working script `trim.py`, not kept in the repository, 1-D offset analogue, not the paper's data): for Gaussian inliers the iteration is stable; the fixed point of "re-estimate sigma from points inside k sigma" is 0.9995 of the true sigma for k = 4. But with 15 % one-sided contamination at offsets 0.01–0.05 and noise sigma 0, 0.002 or 0.008, the starting sigma (about 0.0115 from the contaminated fit) is large enough that 4 sigma covers all points, and the loop stops at iteration 0–6 with 0–0.17 % of points rejected and an offset error of 0.0043. So the rule can mask outliers when the first fit is contaminated and the contamination offset is below 4 sigma of the contaminated residuals. The paper's own test (Fig. 2, 9) uses two cylinders on both sides and shows convergence to 20–40 % rejected in about 15 iterations; the masking limit is not discussed.

## 4. Inputs and outputs

- Input: triangle surface mesh M "that may contain noise or imperfections" (Sec. III). Not CAD tessellations as such. Most experiments first sample 15,000 points and reconstruct a mesh with Screened Poisson Reconstruction (SPR) (Sec. VII-A, VII-B, VII-C). The 3 real scans: about 1 M points reduced to 50k-vertex meshes by isotropic remeshing [71]. ABC models: "58 representative mesh models" with "high quality surface meshes" (Sec. VII-C, p. 6673); the text does not say whether SPR is applied to them.
- Noise tests: Gaussian (mu = 0, sigma = 0.8 %) and uniform U(-1.39 %, 1.39 %) applied to point clouds, then SPR (Sec. VII-A, p. 6668). The reference length of "%" is not stated (presumably model scale or diagonal). My check: uniform of half-width 1.39 % has sigma = 0.80 %.
- Output: valid B-Rep from OpenCASCADE (planes, cylinders, cones, spheres, tori only), the constrained primitive parameters, optionally a projected consistent mesh, estimated blend radii.
- Freeform surfaces: not supported (Sec. VII-E, p. 6674; Conclusion).

## 5. Algorithm steps

See Sec. 2 above and Alg. 1 in Sec. 3.1. Further details:
- Constraint detection (Sec. V): candidates come from adjacency (tangency, same-intersection-point from pairs of adjacent corners, collinearity among surfaces already in a same-intersection-point set); similarity-aware constraints (parallel, coplanar, orthogonal, coaxial, same-direction, axis-align, same-radius/angle) are searched globally over all primitive pairs (O(n^2) uncertainty evaluations). A constraint is accepted when its uncertainty is below t_c. t_c values are not given in the main text.
- Variable reduction (Sec. V-C, Fig. 5): similarity constraints are grouped into equivalence classes with a disjoint-set structure (linear time and memory); one proxy variable per class in a "parameter pool"; optimised; values written back. Only intersection-aware and unit-vector constraints remain as explicit equality constraints for Ipopt. Stop when the energy change is below 1e-7 (typical, all experiments).
- B-Rep creation (Sec. VI-A, p. 6667): adjacency from neighbouring patches. "Whenever possible" intersections are solved analytically, "especially" planar quadric curves, using coaxial, orthogonal and tangent constraints to fix the intersection type. Other cases: OpenCASCADE surface-intersection package, B-spline curves by tracing in a parameter domain. Closed boundaries of each patch traced along edges; base curves from neighbouring primitives; vertices by curve-surface intersection. The B-Rep is then assembled with "fundamental functionalities provided by OpenCASCADE", which "ensure" validity. No named API calls, no validity check (BRepCheck), no sewing, no tolerances are reported.
- Sharp vs smooth: "In cases where the adjacent surface patches are not tangent, a sharp feature line is detected" (p. 6667). So the decision is made between fitted primitives via the tangency constraint (uncertainty below t_c), not from mesh dihedral angles.
- Blends: after the main B-Rep, edges with high projection error are blend candidates; radius from Eq. (6); a CAD kernel adds the fillet.

## 6. Computational complexity

- No formal analysis. Claims: fitting time "typically linearly related to the number of faces"; constraint equivalence classes in linear time; pairwise similarity detection is O(n^2) in the number of primitives; mesh deformation time depends on the distance between the input and target geometry (Sec. VII-A, p. 6669).
- Table I (p. 6669), seconds, AMD Ryzen 9 3950X, 32 GB; stages t_fit / t_det / t_opt / t_brep / t_proj / Total:

| Model | faces | primitives | t_fit | t_det | t_opt | t_brep | t_proj | Total |
|---|---|---|---|---|---|---|---|---|
| #1 | 111,520 | 42 | 1.1 | 0.004 | 0.148 | 0.138 | 2.538 | 3.928 |
| #2 | 42,476 | 20 | 0.27 | 0.002 | 0.031 | 0.05 | 0.879 | 1.232 |
| #3 | 34,274 | 24 | 1.4 | 0.005 | 0.069 | 0.142 | 0.977 | 2.593 |
| #4 | 18,304 | 40 | 0.47 | 0.001 | 0.106 | 0.098 | 0.865 | 1.54 |
| #5 | 26,696 | 23 | 0.36 | 0.001 | 0.025 | 0.047 | 1.571 | 2.004 |
| #6 | 200,012 | 26 | 0.023 | 0.001 | 0.021 | 0.062 | 1.194 | 1.301 |
| #7 | 41,176 | 52 | 0.22 | 0.001 | 0.04 | 0.086 | 2.548 | 2.895 |
| #8 | 73,428 | 12 | 0.14 | 0.001 | 0.047 | 0.072 | 0.622 | 0.882 |
| #9 | 7,342 | 5 | 0.185 | 0.003 | 0.095 | 0.096 | 0.879 | 1.258 |
| #13 | 63,806 | 5 | 0.215 | 0.001 | 0.038 | 0.215 | 1.719 | 2.188 |
| #14 | 36,024 | 6 | 0.473 | 0.001 | 0.018 | 0.228 | 1.766 | 2.486 |
| #15 | 8,378 | 13 | 0.04 | 0.001 | 0.097 | 0.126 | 1.418 | 1.682 |
| #16 | 60,018 | 38 | 0.49 | 0.004 | 0.141 | 0.097 | 0.907 | 1.639 |

Reviewer observations: the text says 12 meshes, the table has 13 columns. The fitting time is not linear in faces in the table (#6: 200,012 faces, 0.023 s; #3: 34,274 faces, 1.4 s); what t_fit contains (VSA or only re-fitting) is not stated. Constraint detection and optimisation are 1–150 ms for up to 52 primitives. B-Rep creation is 0.05–0.23 s. Mesh projection (t_proj) dominates.

## 7. Accuracy and robustness (as reported)

- Parameters and thresholds: k_sigma = 4 (Sec. IV); optimiser energy tolerance 1e-7 (Sec. V-C); t_c, k_d, k_a, lambda_s, number of VSA proxies: not given in the main text.
- Accuracy test (Sec. VII-A, Fig. 6, p. 6668): 4 CAD-exported models (#3–#6) with ground-truth primitive parameters; 15,000 samples + SPR. With and without noise (Gaussian sigma 0.8 %, uniform U(-1.39 %, 1.39 %)): "Hausdorff distances to the ground truth below 0.64 % of the model's diagonal length". d_P bar values are read on an axis up to about 6.4e-3 (chart reading, approximate). Parameter error and outlier percentages over iterations: Fig. 9 (see Sec. 8).
- Re-fitting test (Fig. 2, 9): a point plane with two cylinders as outliers on opposite sides; noise sigma = 0, 0.2 %, 0.4 %, 0.8 %. Parameter error converges within 15 iterations; the estimated sigma is "approximately proportional" to the input noise (dotted line in Fig. 9); higher noise gives a lower rejected fraction and a higher final parameter error. Rejected fraction (chart reading, approximate): about 40 % at noise 0, falling to about 20–25 % at 0.8 %. With noise 0 the estimated sigma goes to about 0.
- Real scans (Fig. 8, p. 6669): qualitative only. Fig. 2 (p. 6664, synthetic plane and cylinder with adjacent-patch outliers) shows direct plane fit pulled toward the outliers and the re-fit recovering the inlier plane; no numbers.
- Robustness limits stated: partial models, non-manifold models and sparse point clouds give high errors (Fig. 14, p. 6672); meshes with significant missing regions break adjacency (Sec. VII-E).

## 8. Experimental methodology and results

| Test | Data | What is shown | Reported result |
|---|---|---|---|
| Accuracy, noise | 4 CAD-exported meshes (#3–#6), 15k samples, SPR; Gaussian and uniform noise | d_H and d_P (Fig. 6) | d_H < 0.64 % of diagonal in all cases; bars only, no table |
| Re-fit analysis | synthetic plane + 2 cylinders as outliers, sigma 0–0.8 % | outliers %, sigma, parameter error per iteration (Fig. 9) | converges within 15 iterations; sigma_est approximately proportional to noise |
| Real scans | 3 models, handheld scanner, about 1 M points reduced to 50k vertices | qualitative (Fig. 8) | no numbers |
| Efficiency | 13 meshes (text says 12) | Table I | see Sec. 6 |
| vs ComplexGen [6] | models #13, #14, #15, #3; 15,000 points for ComplexGen, SPR mesh from the same points for Mesh2Brep | d_H (divided by diagonal) and times, Table II (p. 6670) | d_H: ComplexGen 0.1387 / 0.0243 / 0.0895 / 0.0730; ours 0.0017 / 0.0072 / 0.0172 / 0.0055. Total time (s): ComplexGen 5.83 / 11.97 / 12.35 / 546.16; ours 2.19 / 2.49 / 1.68 / 2.59 |
| vs GlobFit [37] | models #2, #3, #16 | qualitative (Fig. 11) | GlobFit has no tangency constraint; tangent surfaces get wrong intersection type, too close or too far, and wrong initial type cannot be corrected. No numbers |
| vs SED-net [53] + Point2CAD [72] | models #17, #18, #19 | qualitative (Fig. 12) | baselines give inconsistent borders and no watertight manifold mesh; no numbers |
| Fit4CAD [74] | 35 test point clouds (of 225); SPR first; baseline = HT (Hough transform) of [74] | cumulative MFE and d_H (Fig. 14) | fraction with MFE < 0.002: about 0.7 (ours) vs about 0.4 (HT). HT has more models with low d_H (< 0.002). Both have max d_H < 0.0033. Poor cases: partial, non-manifold, sparse inputs |
| ABC [73] | 58 selected meshes, only supported surface types, "certain complexity" | d_H (Fig. 13b) | maximum error < 0.007; example d_H 0.002568, 0.005996, 0.002070 for mesh-00001214, -1108, -1143 |
| Edge sharpening | model #6 with marching cubes (50^3), SPR from 10k Poisson-disk samples, isotropic remeshing | vs EdgeSharpener [76] (Fig. 16), RFEPS [61], EC-Net [60] (Fig. 15) | qualitative |
| Blend radius | model #22 (Fig. 18f) | ground truth vs estimated radius | 1.00 -> 1.19; 2.00 -> 2.06; 6.00 -> 5.31; 16.00 -> 16.01 (units not stated; errors +19 %, +3 %, -11.5 %, +0.06 %, computed by reviewer) |

Not reported: any ablation of the constraints (with vs without intersection-aware constraints) by numbers, any ablation of k_sigma, any topological-validity statistic (valid solid fraction), any segmentation accuracy against ground-truth faces (Fit4CAD and ABC provide labels, but only MFE and d_H are reported), any comparison with Efficient RANSAC or a mesh-region-growing baseline.

## 9. Limitations

### 9.1 Stated by the authors (Sec. VII-E, p. 6674; Sec. VII-C; Conclusion)
- Not designed for meshes with significant missing regions (adjacency lost, invalid topology).
- No freeform surfaces; B-spline or neural implicit patches suggested as future work, with the extra need to guarantee intersections (extension of B-splines).
- Complex models may need manually added VSA proxies (Sec. IV).
- Partial, non-manifold, sparse inputs degrade accuracy (Sec. VII-C).
- Future: incomplete scans, B-spline and sweep surfaces.

### 9.2 Observed by the reviewer
- Input is smoothed (SPR or remeshed), so the method never uses the exactness of CAD tessellation vertices. It samples points with normals on each patch rather than using vertices (Sec. IV).
- Type selection takes the lowest sigma over five types without a complexity penalty (Alg. 1, lines 11–13). Nested types (plane within cylinder as r grows, cylinder within cone and torus) tend to win on noisy or deformed data. The paper reports no such failure; it also does not discuss it.
- The residual model is Gaussian and zero-mean. Systematic errors (chord sag of a faceted cylinder, deformation) are not Gaussian and are one-sided (Q6). A noise-free input drives sigma to 0 (Fig. 9, noise 0 curve), so a numerical floor or tolerance model is needed.
- Constraint acceptance is a bare threshold t_c on a parameter-space residual; no statistical test, no check of the fit residual after imposing the constraint (Q12). Similarity classes via disjoint sets are transitive closures of pairwise thresholded relations, so chains of near-equal values merge into one class; the paper does not discuss it (reviewer interpretation). All accepted constraints are imposed as exact equalities, so a real small difference is erased (ReShape finding for GlobFit).
- Blend handling is a post-hoc estimate from a mean projection error with a local-linear assumption; the convention for alpha is ambiguous (Sec. 3.1); the largest error in Fig. 18f is +19 % at the smallest radius.
- Validity of the solid is asserted, not demonstrated: no count of valid solids, no tolerances, no description of what happens when an intersection branch is ambiguous (Q22, Q23).
- The comparisons are qualitative except ComplexGen (4 models) and HT on Fit4CAD (35). The ComplexGen comparison feeds Mesh2Brep a mesh from SPR with the same 15,000 points; a learning-based baseline trained on different data and a method needing a mesh are not like for like.
- Table II/I inconsistencies listed in Sec. 6 (12 vs 13 meshes; linearity claim).

## 10. Relevance to ReShape (reviewer interpretation)

- It is the closest published system: mesh in, analytic B-Rep out through OpenCASCADE, fitted primitives refined by constraints, intersections for edges. It therefore sets the baseline for the "analytic B-Rep from mesh" part and shows what is feasible with OpenCASCADE intersection (Sec. VI-A).
- Differences that matter: it targets smoothed or scanned meshes; ReShape targets exact CAD tessellations and FE meshes. It has no deformed-mesh scenarios, no freeform fitting and no tolerance model.
- The intersection-aware constraints and the primitive-level sharp/smooth decision (tangency accepted or not) are the new useful ideas for ReShape.

## 11. Implementation feasibility with the ReShape stack

- Re-fitting loop (Alg. 1): trivial in NumPy.
- Quadric VSA: not available; a plane/cylinder/sphere-proxy Lloyd refinement is custom work (already planned in ReShape). Efficient RANSAC not in stack.
- Union-find variable reduction: trivial (about 20 lines).
- Constrained optimisation: Ipopt is not in the stack; SciPy `minimize(method="trust-constr")` or `SLSQP` handle equality constraints; after variable reduction the problems are small (Table I: t_opt <= 0.15 s with 52 primitives in C++/Ipopt; Python will be slower, not measured). Gradients can be written by hand or by finite differences; no SymPy or autodiff.
- Intersection and B-Rep: pythonocc `GeomAPI_IntSS`, `IntPatch`-based functions, `BRepAlgoAPI_Section`, `BRepBuilderAPI_MakeEdge/Wire/Face`, `BRepBuilderAPI_Sewing` or `ShapeFix`, as already planned.
- Eq. (5) auxiliary-point trick for common vertices is a few lines.
- Code of the paper: not stated; the paper gives no repository.

## 12. Key cited references worth following

- Guo et al. 2022, ComplexGen (ACM Trans. Graph. 41(4):129) [6]: already in ReShape (consistency identities); DOI not looked up here.
- Li et al. 2011, GlobFit (ACM Trans. Graph. 30(4):52) [37]: already known to ReShape.
- Kovács, Várady, Salvi 2015, Applying geometric constraints for perfecting CAD models in reverse engineering, Graphical Models 82:44–57, DOI 10.1016/j.gmod.2015.06.002 (Crossref-confirmed). Cited here [21] for tangent cases and symmetry; not yet in ReShape's list as far as the brief shows.
- Romanengo et al. 2022, Fit4CAD, Computers & Graphics 102:133–143, DOI 10.1016/j.cag.2021.09.013 (Crossref-confirmed): benchmark with ground-truth primitives and labels, usable for ReShape's Q5.
- Yan, Liu, Wang 2006, Quadric surface extraction by variational shape approximation [13]; Wu and Kobbelt 2005 [18]: DOIs not confirmed.
- Shakarji 1998, NIST least-squares fitting [64]: direct SVD fits; DOI not confirmed.

## 13. Open questions and items needing verification

- Supplementary material: parameterisations of the five primitives, the SVD fit for cone and torus, and ABC per-model results.
- Definition of the residual e_i, of the "uncertainty" thresholds t_c per constraint type and of VSA settings.
- Convention of alpha in Eq. (6); whether eps is mean or peak.
- Whether the ABC meshes were used directly or after SPR.
- Whether any B-Rep failed validity (BRepCheck) in the tests.
- Whether the sharp-edge intersection branch is chosen by the mesh (not described).

## 14. Impact on the ReShape Phase 1 findings

### 14.1 Open questions addressed
- Q5 (segmentation comparison with ground-truth faces): does not answer. It uses Quadric VSA, never reports segmentation accuracy, and compares parameters and Hausdorff distance only (Sec. VII-A, Table II, Fig. 14). Only bears on it: labels exist in Fit4CAD and ABC and were not used.
- Q12 (statistical acceptance of constraints): does not answer. Constraints accepted by fixed threshold t_c and imposed as equalities (Sec. V, Eq. 3); no residual-increase check; GlobFit comparison is qualitative (Fig. 11). Supports the need for ReShape's test.
- Q19 (safe dihedral angle for intersection): does not answer. No dihedral threshold; sharp is "not tangent" by constraint (p. 6667). It does show the failure modes of near-tangent configurations (wrong curve type, too close, too far; Fig. 3a, Fig. 11).
- Q20 (vertices with >= 4 edges): partly answers. "Same-intersection-point" constraint for "four or more" surfaces with p_aux (Eq. 5) is one of the three options named in Q20 (constrained common vertex), with qualitative examples (Fig. 3b, Fig. 4b) and no accuracy numbers.
- Q21 (sewing tolerance): only bears on it. The method avoids gaps at the geometry level by constraints and never mentions sewing or a tolerance.
- Also bears on Q6 (Gaussian sigma model, Sec. 3.1), Q8 (Eq. 6, Fig. 18f), Q26 (re-adding blends after the main B-Rep) and Q22/Q23 (OpenCASCADE intersection use, no robustness data).

### 14.2 Confirms or contradicts
- Confirms: constraint handling needs a consistent catalogue plus type awareness; GlobFit-style constraints without tangency give wrong topology (Fig. 11) — consistent with the ReShape view that the B-Rep needs tangent/edge awareness.
- Confirms: blends are better recovered after the main B-Rep (defeature then re-add) — fits ReShape's blend-suppression plan.
- Confirms: tangent edges must not be left to blind intersection; it fixes the intersection type from the constraints (p. 6667), as in ReShape's "construct, never intersect" rule for tangent edges. The paper still uses OpenCASCADE intersection for the other cases.
- Does not contradict any recommendation. It does not test the tessellation-aware classifier, the Gauss-map recognition, or any exactness argument, because it never gets exact CAD tessellations.

### 14.3 Recommendation change (reviewer judgement)
- Preprocessing: confirm. The paper's SPR/remeshing preprocessing is the opposite of ReShape's weld-only rule and loses vertex exactness; it is right for scans, wrong for CAD tessellations.
- Edge classification: confirm ReShape's classifier plan; the paper offers no better evidence. A primitive-level tangency check after fitting (accept tangent when c_tan below a tolerance) is a useful second stage, to be combined, not substituted. Improve: add it as a consistency check of the edge classification.
- Segmentation: no replacement. For exact tessellations the sharp-edge partition is better founded than Quadric VSA. Improve (optional): the Alg. 1 loop as a border clean-up, with sigma floored by the tessellation tolerance model (chord sag), because estimated sigma goes to 0 on exact data and the 4-sigma rule can mask contamination (Sec. 3.1 simulation).
- Recognition: confirm ReShape's rule (simplest type within tolerance). The paper's "lowest sigma over five types" lacks a complexity penalty and is weaker.
- Fitting: no change (SVD direct fit is the paper's starting step, same as ReShape's closed-form starts; its supplementary was not read).
- Constraints: improve. Add three intersection-aware constraint types to ReShape's catalogue: plane-cylinder tangency (with the missing offset term and sign choice), same-intersection-point with an auxiliary point, collinearity of three planes. Use union-find variable elimination as an implementation device. Keep ReShape's statistical acceptance and prioritised elimination; the paper has neither.
- Topology-first B-Rep: confirm. The paper builds topology from patch adjacency and then intersects, which is the same order; ReShape's rules (branch chosen by mesh polyline, smooth edges constructed, ILP repair) are more specific than anything printed here.
- Fillets: confirm the plan; add Eq. (6) (with a fixed alpha convention, Sec. 3.1) as one cheap estimator to benchmark for Q8. Its input is a distance, not the facet-resolved radius, so it may be better conditioned than a radius fit on 1–3 facets, but it assumes constant-radius plane-plane blends; the paper's own errors reach +19 % and -11.5 % (Fig. 18f).
- No licensing concern (paper only).

### 14.4 Implementable with the current stack?
Partly. Yes: re-fitting loop, union-find, constraint formulas, SciPy constrained optimisation, OpenCascade intersection and B-Rep building. Missing: Quadric VSA (custom), Ipopt (SciPy substitute, speed unknown), the supplementary details.

### 14.5 Still needs experimental verification
- Re-fitting loop on exact CAD tessellations of cylinders at coarse tessellation: does the loop reject real border triangles or true data, and what sigma floor is needed?
- Masking test: contaminated first fit with 5–30 % outliers at 1–10 sigma offsets, comparing the 4-sigma loop with a robust start (median/LMedS).
- Constraint acceptance: tangency, same-radius and coaxial thresholds with a statistical acceptance versus bare t_c, on ReShape parts with a planted 0.1 mm difference.
- Eq. (6) radius estimator against exact fillet radii for fillets 1–3 facets wide and at several dihedral angles, with both alpha conventions.
- Tangent plane-cylinder construction versus OpenCascade intersection at 0 and +-1e-6 separation (extends the existing probe).
- Validity (BRepCheck) rate of the assembled solids on the ABC subset, and the effect of the same-intersection-point constraint on vertices with 4+ faces.
