# P21 — Segmentation methods for smooth point regions of conventional engineering objects

| Field | Value |
|---|---|
| Citation key | BenkoVarady2004 |
| Authors | Pál Benkő, Tamás Várady (Geometric Modelling Laboratory, Computer and Automation Research Institute, Budapest) |
| Title | Segmentation methods for smooth point regions of conventional engineering objects |
| Venue | Computer-Aided Design 36(6):511–523 |
| Year | 2004 |
| DOI | 10.1016/s0010-4485(03)00159-3 (Crossref-confirmed; printed as 10.1016/S0010-4485(03)00159-3) |
| Local file | `references/Papers2/5. Benkő & Várady (2004).pdf` (local only, not in Git; non-ASCII name, ASCII copy used) |
| Version read | Publisher PDF (Elsevier layout), 13 PDF pages |
| Page mapping | PDF page N = journal page 510+N (PDF p. 1 = p. 511; PDF p. 13 = p. 523) |
| Pages read | All 13 (pp. 511–523). Text layer for all pages; pp. 513, 516, 519, 520, 521 rendered and viewed (Eq. 1, apex-filter equations, Figs. 1–2, 15–22). All figures (Figs. 1–22) were rendered and inspected (pp. 513, 516–522 and the figure pages of 519–521). |
| Review status | Fully reviewed |

**Reading note.** The text layer garbles formulas; Eq. (1), the apex-filter normal equations and the histogram-interval formula were taken from rendered pages. The paper has one numbered equation (Eq. 1). All other formulas are unnumbered; they are cited by section. Reviewer checks used working scripts not kept in the repository (`chk_bv.py`, `chk_axis.py`).

## 1. Problem addressed

Segment a point cloud (with a triangulation) of a "conventional engineering object" into regions each approximable by one surface, especially when **smoothly connected** regions (tangent or near-tangent) must be separated (abstract, p. 511). The object class: planes, cylinders, cones, spheres, tori; general linear extrusions and surfaces of revolution; small blends (Sec. 1, p. 511). The paper is the extended journal version of the "direct segmentation" procedure of [4, 17] (Sec. 1, p. 512) and companion to the constrained-fitting paper [5] (Benkő et al. 2002) and to Benkő et al. 2001 (P03).

## 2. Proposed methodology

"Direct segmentation": rather than growing regions or detecting edge curves, **discard strips of triangles** around sharp edges, small blends and smooth edges, so the cloud falls apart into disjoint stable regions (Sec. 1, p. 512). Each region is then classified in a fixed order of hypotheses; regions that are "smooth, multiple" (several surfaces joined with at least G1) are filtered again with a more specific indicator until all regions are simple (Sec. 3, pp. 514–515). No edge curves are computed during this phase and the edge type is not determined (Sec. 1, p. 512). Edges are later obtained from the fitted surfaces by intersection (sharp) or by constrained fitting (smooth) (Secs. 1, 8).

## 3. Mathematical foundation

### 3.1 Concepts and indicator types (Sec. 2, pp. 512–514)

- A **test/filter** classifies a point as stable or unstable from an **indicator** computed on a neighbourhood of at least n points (rings of triangles).
- **Geometric indicators:** normal, principal curvatures, best-fit extrusion direction, best-fit axis of revolution. **Error indicators:** normalised least-squares errors (planarity, axis error). **Similarity indicators:** average difference of an indicator vector between a point and its neighbours: (1/n) Σ_j |X_i − X_ij| (p. 513).
- Thresholds are set by experience, interactively with a histogram (Fig. 15), or by statistical tests that replace a unit-bound value by a probability: "a point is considered stable if 90 % of its neighbours are similar to it" (Sec. 2.3, p. 514).

### 3.2 Statistical tests (Sec. 2.4, p. 514)

| Test | Rule | Parameter |
|---|---|---|
| I | Histogram of a scalar indicator; discard points whose indicator value has low probability | threshold chosen in [0,1], percentage of points to drop |
| II | Standard deviation of the indicator in each neighbourhood; discard points where it is significantly larger than the mean of the standard deviations over the region | "significantly" not quantified |
| III | Compute indicator X₁ in neighbourhood E₁ and X₂ in E₂ (E₂ twice as large); stable if \|X₁ − X₂\|/X₁ < "say 0.1" | 0.1 |
| IV | Compare two distributions by \|M₁ − M₂\|/M₁ (means) and/or \|s₁ − s₂\|/s₁ (standard deviations) | "moderately small", not quantified |

### 3.3 Edge/blend filters (Sec. 4, pp. 515–516)

- **Similarity on normals**: "provides good results".
- **Planarity**: average squared error of the least-squares plane, which equals the smallest eigenvalue of [Σ_{p∈N} p pᵀ − (Σp)(Σp)ᵀ/|N|] / |N|. "A really small neighbourhood (around 10 points) suffices" (p. 516). An alternative planarity indicator is cited from Hoschek et al. [11].
- **Larger principal curvature** as indicator: a model-dependent threshold is "often available" and "more useful than model independent thresholds" (p. 516).

### 3.4 Dimensionality tests (Sec. 5, pp. 516–517)

Normals of a region are mapped to the Gaussian sphere: a plane gives a cluster (dimension 0), a cylinder or cone a circle (1), a sphere or torus a scattered 2D subset (2).
- **Eq. (1):** dimensionality indicator at a point with normal n_p: log₂ ( |{n : ‖n_p − n‖ < 2ϱ}| / |{n : ‖n_p − n‖ < ϱ}| ), with ϱ "significantly larger than the error of normal vector estimation, so large enough to ensure a non-zero denominator, but reasonably small" (p. 516).
- **Curvature variant:** planar if |κ₁| < ε and |κ₂| < ε; ruled if |κ₁| < ε and |κ₂| > ε; doubly curved if |κ₁| > ε* and |κ₂| > ε* (values not given, p. 516).
- **Angular deviation:** project the neighbourhood normals on the tangent plane, take the covariance eigenvalues of the projected points: both small, plane; one small, ruled; both large, doubly curved (p. 516). The paper says this indicator "provided good results" while dimensionality and curvature were "not too successful" for the object of Fig. 6 (p. 517).
- A torus has two circles of zero Gaussian curvature; Eq. (1) and angular deviation both return dimension 1 there, so thin strips of dimension 1 between regions of dimension 2 need post-processing (p. 517).

**Reviewer check of Eq. (1):** on a noiseless unit-normal sample, plane 0.0, circle 1.02, sphere 2.04 at ϱ = 0.05 (20 000 points; expected 0, 1, 2). The formula gives the dimension of the normal image, as claimed.

### 3.5 Direction and apex filtering for ruled regions (Sec. 6, pp. 517–519)

- **Direction filtering (6.1):** a circle on the Gaussian sphere, fitted in the least-squares plane of a neighbourhood of normal images. The plane's normal is the axis direction and its distance from the origin is the sine of the semi-apex angle; if about zero, the region is a cylinder or extrusion. Reviewer check: for a cone with half angle ψ the normals satisfy n·a = −sinψ, so the distance is sinψ in absolute value, as stated.
- Cylinders (great circles) are segmented as linear extrusions in the profile plane. A multiple conical region is projected along the rulings onto a plane orthogonal to the common axis; problems: a profile plane that contains a cone apex degenerates that segment to a point, two cones can map to the same circle, and the projection depends on the noisy normals so the projected curve is thicker (Figs. 11–12). Points whose normal image is farther from the fitted plane than the average plane-fit error are discarded (p. 518).
- **Apex filtering (6.2):** apex a = argmin Σ_{p∈N} (⟨n_p|a⟩ − ⟨n_p|p⟩)², from the linear system (Σ n_p n_pᵀ) a = Σ δ_p n_p with δ_p = ⟨n_p|p⟩; minimum Σδ_p² − ⟨Σ δ_p n_p | a⟩ (p. 519). Large values of the error indicate an unstable smooth edge between adjacent cones. Reviewer check: on 400 exact points and normals of a cone the apex is recovered to machine precision (1, 2, 3) and the minimum is −2×10⁻¹³. For a cylinder the matrix Σ n_p n_pᵀ is singular (eigenvalue 0), so the apex is undetermined, as expected.

### 3.6 Axis filtering for doubly curved regions (Sec. 7, pp. 519–520)

Lines in Plücker form: direction l, moment l̄, ‖l‖ = 1, ⟨l̄|l⟩ = 0. Penalty for axis (a, ā) and normal line (l, l̄): ⟨a|l̄⟩ + ⟨l|ā⟩ (zero when the lines are coplanar). It is linear in the axis but constrained, so the second constraint is dropped for an initial value, giving a generalised eigenproblem "which requires computing an eigenvector of a 3×3 matrix" (after eliminating ā, a Schur complement; reviewer interpretation). Only the eigenvalues are needed for filtering: if the least one is greater than a tolerance the point is near a smooth edge and its triangles are discarded. If even the largest eigenvalue is close to zero for all points of a component, it is a sphere (all three eigenvalues are ideally zero); otherwise a torus or a multiple surface of revolution (p. 520). **Reviewer check** (Schur complement of the 6×6 line matrix, exact normals): sphere eigenvalues about 10⁻¹⁴ (all three); torus (R = 3, r = 1) 10⁻¹³, 4.4×10³, 4.6×10³ with the axis recovered as z; cylinder 10⁻¹³, 2.9×10³, 3.1×10³; ellipsoid (not revolution) 3.7×10², 6.0×10², 2.2×10³. The eigenvalues scale with the number of points and the squared length unit, so "tolerance" is not dimensionless: a tolerance model is needed (Q9).

### 3.7 Appendix: normals and curvatures (p. 522)

- **Normal:** least-squares quadric to a large neighbourhood: minimise Σ_q (qᵀAq + ⟨d|q⟩)² over a symmetric A and unit d, with the point at the origin; 9-vector formulation with constraint d̃ᵀ D d̃ = 1, D = diag(0,…,0,1,1,1); "eigenvectors of a 3×3 symmetric positive semi-definite matrix".
- **Curvature:** local least-squares osculating cubic z = a₀x³ + a₁x²y + a₂xy² + a₃y³ + a₄x² + a₅xy + a₆y² in a frame with the estimated normal as z-axis; curvatures are the eigenvalues of the matrix [2a₄, a₅; a₅, 2a₆].

## 4. Inputs and outputs

- Input: point cloud with a triangular mesh ("a triangular mesh which carries the data points", Sec. 1, p. 511); the paper's examples are scanned objects; neighbourhoods by rings of triangles.
- Output: a collection of simple regions (plane, cylinder, cone, sphere, torus, linear extrusion, surface of revolution) plus the record of smooth multiple regions and their tangential constraints for simultaneous constrained fitting (Sec. 8, p. 520).

## 5. Algorithm steps

Hierarchy (Sec. 3, pp. 514–515):

1. **Edge/blend filtering** (Sec. 4) on the whole cloud. Check each component: simple region; linear extrusion or surface of revolution; smooth multiple region.
2. **Dimensionality test** (Sec. 5) on each smooth multiple region: planar (0), ruled (1), doubly curved (2). Planar parts need no further work (two different planes cannot join smoothly). Ruled parts: cylinder or cone (simple), linear extrusion, or multiple conical-cylindrical (go to 3). Doubly-curved parts: sphere or torus (simple), surface of revolution, or multiple toroidal-spherical (go to 5).
3. **Direction filtering** of multiple ruled regions (Sec. 6.1); components are cylinders, cones, linear extrusions, or multiple conical regions.
4. **Apex filtering** of multiple conical regions (Sec. 6.2).
5. **Axis filtering** of multiple doubly-curved regions (Sec. 7): spheres, tori, surfaces of revolution.

**Hypothesis order** for a simple region: plane, cylinder, cone, sphere, torus; the first that fits within tolerance is accepted (p. 514). For profile-based regions: "if all normals are orthogonal to a common translational direction (within a prescribed tolerance), the related hypothesis is considered true" (p. 514); linear extrusions and surfaces of revolution are then segmented in the profile plane [3]. Note: "the surface of revolution case does not need to be checked" for ruled regions and "the linear extrusion case does not need to be checked" for doubly-curved regions (p. 517).

Constrained fitting (Sec. 8): smooth multiple regions are fitted simultaneously with algebraic tangency constraints, so smoothness is guaranteed, and smooth edges can be computed explicitly. Surface–surface intersection is not used for tangent surfaces because noise makes them non-tangent, and the intersection "is likely to fail" (p. 520).

## 6. Computational complexity

Not discussed. No timings. Neighbourhood sizes: about 10 points for planarity (p. 516); "a large neighbourhood" for the quadric normal (p. 522).

## 7. Accuracy and robustness (as reported)

No quantitative accuracy is reported. Thresholds and tolerances stated with values:
- Planarity neighbourhood: about 10 points (p. 516).
- Test III: relative difference below "say 0.1"; E₂ twice E₁ (p. 514).
- Test I/statistical criterion: "90 % of its neighbours are similar" given as an example (p. 514).
- Cone projection: keep points whose normal-image distance to the fitted plane is smaller than the average plane-fit error (p. 518).
- Histogram: positive errors (e_min, e_max) split into n intervals [e_min q^(i−1), e_min q^i], q = (e_max/e_min)^(1/n) (p. 520).
- ϱ in Eq. (1): "significantly larger than the error of normal vector estimation" (no value).
- Everything else (ε, ε*, "tolerance" for axis eigenvalues, extrusion tolerance) has no value.

Robustness statements: similarity indicators are "independent of the dimensions of the objects and noise in the measurement" (p. 513). Setting thresholds "needs user experience, particularly for unevenly distributed point clouds with many outliers and noise" (Sec. 10, p. 522).

## 8. Experimental methodology and results

| Test | Data | What is shown | Reported result |
|---|---|---|---|
| Fig. 1–2 | 2D synthetic arcs | Curvature and plane-fit error indicators separate corners; similarity indicator for tangent arcs; histogram | Qualitative |
| Figs. 3–4 | A measured dataset (not named) | Planarity filter: most blends vs small blends only, depending on the threshold | Qualitative; different multiple regions per threshold |
| Fig. 6 | One object | Angular deviation works; dimensionality and principal curvature "not too successful" | Qualitative |
| Figs. 7–12 | Artificial conical-cylindrical region | Direction filtering, projection, apex filtering | Qualitative |
| "Pocket" (Figs. 13–18) | A halved part | Edge/blend filter, then dimensionality filter (plane, ruled, doubly curved), apex filter (five cones), axis filter (three tori and two spheres) | Qualitative; "nicely" |
| "Stamp" (Figs. 19–22) | A moulded part | Edge/blend (planes, extrusion, smooth region), dimensionality (extrusion with a profile of four smoothly connected arcs, Fig. 21), axis filter (hemisphere, torus, torus) | Qualitative |

No point counts, noise levels, ground-truth labels, accuracy numbers or timings are given for any example.

## 9. Limitations

### 9.1 Stated by the authors
- "The setting of various thresholds and diameters of neighbourhoods needs user experience"; fully automatic neighbourhood size needs further research (p. 522).
- Different thresholds give totally different segmentations (Figs. 13 vs 14, p. 520).
- Blend networks are not reconstructed; only simple blends via data discarded earlier (p. 522).
- The method assumes sufficient samples on every face (p. 522).
- Apex filtering and direction projection have degenerate cases (profile plane through an apex; two cones on one circle; noisy normals thicken the projected curve, pp. 517–518).
- A torus gives dimension-1 strips along its zero-Gaussian-curvature circles (p. 517).

### 9.2 Observed by the reviewer
- No quantitative evidence at all: the claim "robust" rests on two objects shown visually.
- Many indicators have thresholds without units or values; eigenvalue and error tolerances are absolute, not dimensionless (reviewer check in Sec. 3.6).
- Planarity neighbourhoods of about 10 points are small for coarse tessellations; if a face has few vertices per ring the indicator is dominated by the discretisation (reviewer interpretation).
- The Gauss-map counts of Eq. (1) assume many normals per region. With facet normals of a CAD tessellation (exact, but few distinct values on coarse fillets) the two circle counts are small integers, and the ratio is unstable (reviewer interpretation).
- The cone profile projection depends on the normal at every point, so noisy normals blur the profile (acknowledged).
- Figure inspection: the Gaussian-sphere image of the conical-cylindrical region (Fig. 8, p. 518) is a set of scattered, partly sparse arcs, not clean circles, which shows how noisy the circle fit of Sec. 6.1 is even on the authors' own artificial example. The cone segmentation of Fig. 9 has ragged, irregular boundaries between patches. The example segmentations (Figs. 13–22) have visible black discarded strips of several triangles width around every edge, so the method leaves wide unassigned bands (reviewer interpretation: boundary assignment is a separate step not shown).
- Hypothesis order (plane, cylinder, cone, sphere, torus) differs from Marshall et al. (plane, sphere, cylinder, cone, torus; P20, p. 304); the paper does not argue for its order beyond frequency of occurrence.

## 10. Relevance to ReShape (reviewer interpretation)

- This is the origin of ReShape's Gauss-map-circle and kinematic recognition ideas, in a form that is explicit enough to re-implement. The indicators are normal-based, which suits meshes whose facet normals are exact.
- The "discard strips around edges, segment the rest" idea matches ReShape's "sharp-edge partition then recognise" step, but ReShape keeps all triangles and assigns boundary triangles by fit-while-grow; this avoids the paper's separate boundary reconstruction (reviewer interpretation).
- The treatment of **smooth edges** (apex filter between cones, axis filter between tori and spheres, direction filter between cylinders) is the part with no counterpart in an edge-threshold classifier. It separates tangent-joined patches of different primitives by their fitted indicators. This bears directly on ReShape's tangent-edge problem.
- Relation to Benkő 2001 (P03): the P03 review already records planarity filtering, translational-direction estimation, the Plücker rotational axis (generalised eigenproblem), the least-squares cone apex, the Gaussian-sphere plane fit and "dimensionality filtering". This paper adds the similarity and statistical tests (Sec. 2), the explicit hierarchy of Sec. 3, Eq. (1), angular deviation, the use of eigenvalues of the axis problem as a filter (sphere: all three near zero), and the treatment of the torus strips. It is an extension of P03, not a new method. Relation to slippage/line-element recognition: the dimensionality of the Gaussian image (0, 1, 2) and the number of near-zero axis eigenvalues (reviewer check: 0 for a general surface, 1 for a surface of revolution, 3 for a sphere) are a normals-only version of kinematic (slippable motion) analysis. Slippage analysis as recommended for ReShape uses points and normals and also covers helical surfaces; this paper does not mention helical surfaces.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

- All filters are linear algebra on neighbourhoods: NumPy and `scipy.linalg.eigh` / `scipy.spatial.cKDTree` (SciPy has no rtree dependence). trimesh provides vertex/face adjacency for ring neighbourhoods.
- Gauss-sphere counting (Eq. 1): `cKDTree.query_ball_point` on unit normals, trivial.
- Apex filter: 3×3 normal equations per neighbourhood. Axis filter: 6×6 line matrix with Schur complement, verified in `chk_axis.py`.
- Circle fit on the Gaussian sphere in a least-squares plane: SVD.
- No OpenCascade use. Custom work: the hierarchy, tolerance model and region bookkeeping (about 300–500 lines).

## 12. Key cited references worth following

| Reference (as cited) | Why | DOI status |
|---|---|---|
| Benkő P, Martin RR, Várady T. Algorithms for reverse engineering boundary representation models. CAD 33(11):839–851, 2001 [2] | P03, already reviewed | Not re-checked here |
| Benkő P, Andor L, Kós G, Martin RR, Várady T. Constrained fitting in reverse engineering. CAGD 19:173–205, 2002 [5] | P09, already reviewed | Not re-checked here |
| Benkő P, Várady T. Best fit translational and rotational surfaces for reverse engineering shapes. In: The Mathematics of Surfaces IX, Springer, 2000, pp. 70–81 [3] | Profile-plane segmentation for extrusions and revolutions | DOI not confirmed |
| Pottmann H, Randrup T. Rotational and helical surface approximation for reverse engineering. Computing 60(4):307–322, 1998 [14] | Plücker-based axis estimation; includes helical surfaces | 10.1007/bf02684378 (Crossref-confirmed) |
| Kós G, Martin RR, Várady T. Recovery of blend surfaces in reverse engineering. CAGD 17:127–160, 2000 [12] | Rolling-ball blends (ReShape's fillet radius question, Kos2000) | DOI not confirmed |
| Csákány P, Wallace AM. Computation of local differential parameters on irregular meshes. In: The Mathematics of Surfaces IX, 2000 [8] | Normal and curvature estimators | DOI not confirmed |

## 13. Open questions and items needing verification

1. Values of ε, ε*, ϱ, axis-eigenvalue tolerance and extrusion tolerance: not stated.
2. How the "tolerance" for the axis-filter eigenvalues depends on neighbourhood size and units (reviewer check shows absolute scaling).
3. How the neighbourhood size n is chosen per test (only "about 10 points" for planarity).
4. What the measured datasets of the figures are (point counts, scanners): not stated.
5. Whether Eq. (1) behaves with facet normals of coarse CAD tessellations.

## 14. Impact on the ReShape Phase 1 findings

### 14.1 Open questions addressed

| Q | Answer level | Evidence |
|---|---|---|
| Q5 (segmentation pipeline vs alternatives with ground truth) | **Only bears on it.** Gives a qualitatively demonstrated alternative hierarchy; no quantitative comparison. | Sec. 9 (Figs. 13–22), no numbers |
| Q7 (cone/cylinder disambiguation on narrow patches) | **Partly.** Direction filtering gives the axis and the distance of the Gauss-circle plane equals sin(half angle); "approximately zero" means cylinder (Sec. 6.1, p. 518). No tolerance, no narrow-patch test. | p. 518 |
| Q9 (eigenvalue-gap thresholds from a tolerance model) | **Not answered.** Axis filtering uses an absolute "tolerance" on the eigenvalues; none is given. Reviewer check shows eigenvalues scale with sample count and length unit. | pp. 519–520; `chk_axis.py` |
| Q1 / Q19 (edge classification, intersection safe angle) | **Only bears on them.** Smooth edges are not detected by an angle but by failure of a fit indicator (apex, axis, direction) across the edge; no angle is given. | Secs. 6–7 |
| Q8 (fillets 1–3 facets wide) | **Not addressed**; blends are "small" and discarded as strips, rebuilt later (p. 522). | Sec. 10 |

### 14.2 Confirms or contradicts

- **Confirms** the Gauss-map-based recognition (plane = point, cylinder/cone = circle, sphere/torus = 2D set) and the hypothesis order "simplest first" with tolerance acceptance (p. 514).
- **Confirms** that surface–surface intersection should not be used for smooth edges (p. 520), consistent with ReShape's probe (tangent plane/cylinder gives 1/2/0 curves at 0/±1e-6).
- **Confirms** the constrained-fitting route for smooth multiple regions (Sec. 8), consistent with Benkő2002 and Langbein2004 in the constraint recommendation.
- Contradicts nothing. It does not supply the quantitative evidence that Q1, Q5 and Q9 require.

### 14.3 Recommendation change

No replacement. Additions to the Phase 1 recognition and segmentation recommendations:
1. For **smooth edge separation**, adopt the paper's three indicators as post-sharp-partition filters on merged regions: direction filter (ruled regions), apex filter (conical), axis filter (doubly curved). They detect that a smooth region is not one primitive without relying on a dihedral angle. Use them only after the sharp-edge partition.
2. For ReShape's tessellated input, evaluate them on **facet normals** and face centroids/vertices with exact vertex positions; set tolerances from the tessellation tolerance model (chord sag), not from absolute values.
3. Keep slippage/line-element analysis as the primary recogniser, because it covers helices and extrusions with one formalism; use the Gauss-map dimensionality (Eq. 1) as a cheap pre-test.

### 14.4 Implementable with the current stack?

Yes (NumPy, SciPy, trimesh adjacency). Missing: the tolerance model for each filter (open research, Q9) and the region-bookkeeping logic.

### 14.5 Still needs experimental verification

1. Eq. (1) and angular deviation on facet-normal sets of CAD tessellations at several deflections: fraction of correctly classified plane, cylinder/cone, sphere/torus regions.
2. Apex and axis filters across tangent junctions of known B-Rep faces (cone–cone, torus–sphere, torus–torus) on ABC or generated CAD parts: detection rate, false splits inside a single face, versus facets per face.
3. Eigenvalue tolerance as a function of sampling and scale; compare a dimensionless normalisation with a chord-error model (Q9).
4. Comparison of direction/apex/axis filters with slippage-based splitting on the same junctions (Q5).

## Reviewer scripts (working scripts, not kept in the repository)

`chk_bv.py` (apex least squares, Eq. (1)), `chk_axis.py` (Plücker axis eigenvalues) (reviewer working scripts, not kept in the repository).
