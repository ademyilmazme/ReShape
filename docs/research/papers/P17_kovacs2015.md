# P17 — Applying Geometric Constraints for Perfecting CAD Models in Reverse Engineering

| Field | Value |
|---|---|
| Citation key | Kovacs2015 |
| Authors | István Kovács, Tamás Várady, Péter Salvi (Budapest University of Technology and Economics) (title block, p. 44) |
| Title | Applying geometric constraints for perfecting CAD models in reverse engineering |
| Venue | Graphical Models 82:44–57 |
| Year | 2015 (received 12 Nov 2014, revised 15 Apr 2015, accepted 10 Jun 2015, online 16 Jun 2015) |
| DOI | 10.1016/j.gmod.2015.06.002 (printed p. 44; Crossref-confirmed) |
| Local file | `references/Papers2/2. Kovács et al. (2015).pdf` (local only, not in Git) |
| Version read | Typeset journal version (Elsevier), with journal page numbers |
| Page mapping | PDF p. N = journal p. 43 + N (PDF p. 1 = p. 44, PDF p. 14 = p. 57). Locators below use journal pages. |
| Pages read | 1–14 of 14 (text of all pages; Table 1, Eqs. (2)–(11) and algorithm text from renders; all figures, Figs. 1–16, inspected in renders) |
| Review status | Fully reviewed |

Reading note. Text from `pdftotext`; equations, Table 1 and the Gauss-map algorithm checked in 80–110 dpi renders. The text layer scrambled the columns of Table 1; the values below come from the render. Tolerance symbols (ε, δ) and some inequality signs are lost in the text layer; they are named by role.

## 1. Problem addressed

Independent fits of segmented regions give surfaces that are not exactly parallel, orthogonal, concentric or symmetric (Abstract; Sec. 1, p. 44–45). The paper "perfects" a segmented, classified mesh by detecting likely constraints automatically and enforcing them with constrained least-squares fitting. A key point: the set of surfaces that take part in the constraints is not known in advance (Abstract). Constraints are local (pairwise: parallel, perpendicular, tangent, concentric, line-through-point) and global (best-fit coordinate system, reference grid for snapping, symmetry planes).

Assumptions (Sec. 1, p. 44): (i) input is a segmented mesh with disjoint regions; fillet and sharp-edge strips are already removed; (ii) a surface type is already assigned; (iii) planes, quadrics (cylinder, cone, sphere), extruded/drafted, rotational; free-form and general sweeps are future work.

## 2. Proposed methodology

1. Constrained fitting framework taken from Benkő et al. 2002 (Sec. 3): minimise the weighted squared distances subject to c(x) = 0, constraints sorted by priority, Gauss-elimination-like treatment of the linearised constraints. The paper "extends" this work (Abstract).
2. Local constraint detection (Sec. 4): for every object pair and every constraint type, add the constraint wrapped in a tolerance gate s_ε. Out-of-tolerance constraints become zero equations and drop out. In-tolerance constraints enter and are filtered for redundancy and contradiction by the elimination.
3. Best-aligned coordinate system (Sec. 5): cluster growing on the area-weighted Gauss map; refit with an auxiliary orthonormal triple.
4. Snapping and reference grid (Sec. 6): rounding constraints with fixed or unknown cell size h, and with unknown grid origin; objective minimised by exhaustive search over breakpoints.
5. Reflective symmetry planes (Sec. 7): candidate planes from surface pairs, clustering with tolerances (ε, δ), weights from approximate overlap computed on bit matrices, then constrained fitting with the plane as auxiliary object.

## 3. Mathematical foundation

| Symbol | Meaning |
|---|---|
| s_i, x_i, p_ij | surface i, its parameters, its data points |
| x | all parameters (primary and auxiliary) |
| c(x) | constraint vector, ordered by priority |
| α_i | positive weight of surface i (e.g. area) |
| ε | tolerance of a constraint type (angular, distance, ...) |
| s_ε | tolerance gate |
| d̃ = (d, 1), M | Newton step in homogeneous form, null-space basis of the constraints |
| A_i, d_i | area and direction of region i |
| h, (x0,y0,z0) | grid cell size and origin |

**Eq. (1)** (p. 47): f_i(x_i) = Σ_j d(p_ij, s_i(x_i))². **Eq. (2)**: c(x) = 0, each c_k(x) = 0 an algebraic equation linking parameters of some surfaces. **Eq. (3)**: f(x) = Σ_i α_i Σ_j d(p_ij, s_i)². "Constraints have high priority and get satisfied with a very tight tolerance, while approximating the data is 'secondary' and accuracy can be ensured only in best-fit (least-squares) sense" (p. 47).

Circle example (p. 47–48): circle f_i = A_i(x²+y²) + B_i x + C_i y + D_i = 0, normalisation B_i² + C_i² − 4A_iD_i = 1 (faithful distance, |∇f| = 1), tangency 2A_jD_i + 2A_iD_j − B_iB_j − C_iC_j ± 1 = 0. Seven independent variables remain for three arcs.

**Eqs. (4)–(5)** (p. 48): c(x0+d) ≈ c(x0) + c′(x0)d; f(x0+d) ≈ f(x0) + f′(x0)d + ½ dᵀ f″(x0) d. **Eqs. (6)–(8)**: C d̃ = 0, d̃ᵀ A d̃ → min, with d̃ = (d1,…,dn,1), C = [c′(x0) | c(x0)], A = [[f″(x0), f′(x0)],[f′(x0)ᵀ, 0]], size (n+1)×(n+1). Reduction d = M d*, CM = 0; dimension of d* = number of independent variables; solve d*ᵀ A* d* → min, A* = MᵀAM, as a linear system. The paper states the minimisation "is always solvable" because f″(x0) is symmetric positive definite (p. 48).

**Tolerance gate** (unnumbered, p. 49): s_ε(x) = x if |x| < ε, 0 otherwise. A pair constraint c(x) = 0 is within tolerance iff |c(x)| < ε. c(x) must be a faithful (≈Euclidean) distance, e.g. line–point distance c_pl = |Ax0 + By0 + C| / √(A²+B²). s_ε is piecewise continuous; derivatives are taken piecewise (p. 49).

**Alignment** (unnumbered, p. 50–51): I(nx,ny,nz) = {i : |d_i × nx| < ε ∨ |d_i × ny| < ε ∨ |d_i × nz| < ε}; Coverage = Σ_{i∈I} A_i / A; ApprErr = Σ_{i∈I} A_i min(|d_i×nx|, |d_i×ny|, |d_i×nz|) / A. Gauss-map cluster vector p′ = Σ A_i d_i, p = p′/‖p′‖. Weights: W1(p) = Σ_{i∈G(p)} A_i with G(p) = {i : |d_i × p| < ε}; W2(p) = Σ_{k∈H(p)} A_k with H(p) = {k : |⟨p_k, p⟩| < ε} (orthogonal clusters); W3(p_k) analogous within the orthogonal plane. nz = argmax W1+W2; nx = argmax W1+W3 among clusters orthogonal to nz; ny = −nx × nz. Refit objective: Σ_{i∈I} A_i min(|d_i×nx|², |d_i×ny|², |d_i×nz|²).

**Snapping** (p. 52–53): ratio constraint r_i/h − round(r_i/h) = 0 (h given). **Eq. (9)**: δ(h) = Σ_{i,j} min({(z_i−z_j)/h}, 1 − {(z_i−z_j)/h}), {·} the fractional part. **Eq. (10)**: δ(h,z0) = Σ_i min({(z_i−z0)/h}, 1 − {(z_i−z0)/h}). **Eq. (11)**: δ(u0) = Σ_i (w_i/h) min({(u_i−u0)/h}, 1 − {(u_i−u0)/h}). Pair weights w_i = min(A_k, A_l). Symmetry overlap measure (unnumbered, p. 54): 2 Area(s1 ∩ P(s2)) / (Area(s1)+Area(s2)).

No printed derivation is relied on here; no reviewer derivation was needed.

## 4. Inputs and outputs

- Input: segmented mesh regions with assigned types and initial fitted parameters; the points of each region; user tolerances per constraint type (and ε, δ for symmetry, h_min/h_max for the grid).
- Output: refitted parameters of the surfaces that took part in a constraint group (constrained least squares), optionally a transformed (aligned) model. The final B-rep (edges, loops) is not built here (Sec. 2, p. 47).

## 5. Algorithm steps

1. Pair constraints: for all object pairs and all constraint types c_j, form C_j = { s_εj(c_j(s1,s2)) } (Sec. 4, p. 49). Combine with explicit constraints. Complex (non-pairwise) constraints use auxiliary objects (e.g. three lines meeting in a point via three pairwise auxiliary intersection points, Fig. 5, p. 51).
2. Run the Benkő iteration: linearise, eliminate constraints row by row in priority order, detect redundant and contradictory rows (Fig. 3, p. 48), solve reduced system, iterate (Sec. 3.2).
3. Alignment: Gauss-map cluster growing (Steps 1–6, p. 50–51): add d_i to a cluster if the angle between ±p and d_i is below ε, else open a cluster; compute W1, W2, W3; choose nz, nx, ny; refit; repeat for the complementary surface group to get a second local coordinate system (Fig. 10, p. 52).
4. Grid: (two-step) find h by minimising Eq. (9)-type sum over pair distances d_i with weights; the function is piecewise monotone with breakpoints at d_i/k, so only these are tested, O(N² d_max / h_min); then origin via Eq. (11) per coordinate; (single-step) minimise δ(x0,h) over breakpoints h = (x_i−x0)/l and x0 = x_i − kh. Select surfaces matching the grid within tolerance: (u_i − (u0 + k h))² < ε (planes) or (u_i − (u0+kh))² + (v_i − (v0+lh))² < ε (axes) (p. 54). Fit with auxiliary object (x0,y0,z0,h).
5. Symmetry: candidate planes from pairs of same-type surfaces (bisecting plane for plane pairs; halving plane of two coplanar axes), cluster planes identical within (ε, δ) (normal angle < ε, offset difference < δ), primary weights = overlap measure, secondary weights from self-symmetric supporting faces, tertiary from discarded pairs; overlap computed on a regular grid bit matrix by mapping cell centres and testing the distance to the other surface; take strongest plane and fit with the plane as auxiliary object; repeat for further planes above a coverage threshold (Sec. 7, pp. 54–56).

## 6. Computational complexity

- Grid, two-step: O(N³) (cell size O(N² d_max/h_min) breakpoints × O(N) per evaluation); for 1–3 origin coordinates O(N⁴ (max Σ x_ij / h_min)²) is quoted; the full single-step (h, x0, y0, z0) algorithm is O(N⁵) and "may be very expensive for a high number of surfaces" (p. 53–54).
- Local detection: O(n²) pairs per constraint type; no explicit complexity given. The example reduces 36 candidate equations to 21 and then to 6 independent ones (p. 49).
- Runtime: "fast (apart from the single-step grid algorithm)… produce results in a few seconds" (Conclusion, p. 56). No table of timings.

## 7. Accuracy and robustness (as reported)

- Tolerances: all tolerances are user-set per constraint type and per object scale ("depending on the quality of measured data and the dimensions of the object", p. 45). No numeric values are printed for ε, δ, the grid tolerance, h_min/h_max, or the symmetry coverage threshold. Fig. 4 shows the effect of tight versus loose angular and tangency tolerances qualitatively.
- Detection is a hard threshold |c(x)| < ε; the tolerance is not related to the measurement noise or the fit covariance.
- Table 1 (p. 49, three-arc profile; units not stated): average deviation from data 0.996 (independent) → 1.046 (tangency) → 1.132 (tangency plus radii multiples of 10), a rise of about 4.8 % and 13.6 % (reviewer arithmetic); radii 125.762 / 50.590 / 145.962 (independent) → 155.810 / 51.683 / 156.278 → 160 / 50 / 160. The tangency constraint therefore moved radius 1 by 30 units for a deviation increase of 0.05 (reviewer interpretation: radii of short arcs are poorly determined by the data, so a large parameter change costs little residual; a residual-increase test would accept this constraint but would also not warn that the radius moved by 30 units). The rounding step forced radii 1 and 3 to equal values (the paper notes this, p. 53).
- Alignment results: Fig. 1 object: aligned surfaces 6 → 18, coverage 29.82 % → 86.11 %, ApprErr 1.864 → 0.078 (Sec. 5.3, p. 51); second object coverage 96.34 % unchanged, ApprErr 0.419 → 0.041 (5.4); Darmstadt: coverage 91.53 %, ApprErr 0.179 (5.5, p. 52). ApprErr has the units of sine of an angle (dimensionless) from its definition (reviewer interpretation).
- Grid results: Darmstadt coverage 66.82 %, error 0.66 % of cell size (6.4, p. 54); prismatic object coverage 77.45 %, error 0.25 % relative to bounding box, cell 1/6 of width (6.5).
- Symmetry: two planes at 86.74 % and 79.52 % symmetric (7.6, p. 56).
- Residual / statistical acceptance test: none. The only post-check is reported coverage and approximation error after the fit (the Table 1 "average deviation" and ApprErr). No rule rejects a constraint whose fit penalty is large relative to noise; acceptance rests on the tolerance gate before the fit.

## 8. Experimental methodology and results

| Test | Data | What is shown | Reported result |
|---|---|---|---|
| Three-arc profile (3.4, Table 1, p. 49) | Gear profile points | Tangency and radius snapping | Table 1 values above |
| L-shaped object (4.1, Fig. 6, p. 49) | 9 entities (8 planes, 1 cylinder) | Tolerance effect | Tight tolerance leaves out 2 vertical planes; 7 entities, 21 constraints, 15 redundant eliminated, 6 independent remain |
| Best alignment (5.3–5.5, Figs. 8–11) | Scanned/simulated parts, Darmstadt benchmark | Coverage and ApprErr | See Sec. 7 |
| Grid (6.4–6.5, Figs. 11–12) | Darmstadt, prismatic part | Partial and good grid | See Sec. 7 |
| Symmetry (7.5–7.6, Figs. 13, 15, 16) | Single- and double-symmetry parts | Partial symmetry | 86.74 % and 79.52 % |

Test data: "simulated and scanned data sets" (Conclusion, p. 56); no per-model point counts, scanner accuracy, or ground-truth comparison. No candidate-versus-selected constraint counts are given (except the L-shaped example). No comparison with other methods.

Figure notes (renders inspected). Fig. 1 (p. 45) segmented bracket, fillet strips removed (assumption i). Fig. 2 (p. 47) gear-wheel profile; (c) independent fit shows a visible gap, (d) constrained fit smooth. Fig. 3 (p. 48) redundant and contradictory three-line cases. Fig. 4 (p. 50) three circles and three lines under tight and loose tolerances, scattered noisy points. Figs. 8–10 (p. 52) coordinate frames before/after; Fig. 9 marks a visible tilt of a face boundary. Figs. 11–12 grid overlays; Figs. 13–16 symmetry planes and the bit-matrix overlap (red = mutually symmetric cells, green = not). The figures show only qualitative results; they add no numeric values beyond the text, and none shows an error map or ground-truth comparison.

## 9. Limitations

### 9.1 Stated by the authors
- Free-form surfaces, general sweeps and lofts not handled (p. 44, Conclusion).
- Extruded and drafted surfaces cannot yet generate symmetry candidate planes; ICP-based mapping suggested (7.1, p. 55).
- Single-step grid search is O(N⁵) and impractical (6.2, p. 54).
- Semi-automatic: users set tolerances and approve results (p. 45).
- Symmetry overlap on bit matrices is "very rough and depends on the resolution of the matrix" (7.3, p. 56).
- Efficiency for large objects: hierarchical processing of large faces first is under investigation (p. 56).
- Common profile curves for constrained entities are future work (p. 56).

### 9.2 Observed by the reviewer
- No consistency (DOF) test; redundancy and contradiction are detected only through numerical elimination at the current linearisation point. Benkő's own paper lists degeneracy hazards (P09), and this paper does not address them.
- The prioritisation of constraints is not described: the text relies on Benkő's "ordered by priority" and on user tolerances. The order among simultaneously valid regularities (which pair to eliminate first) is unspecified here.
- The hard gate s_ε is not differentiable; the paper does not say whether the gate is evaluated once on the initial surfaces or re-evaluated in every Newton step. If re-evaluated, constraints near the threshold could switch on and off (reviewer interpretation; not stated).
- Tolerances are absolute and user-chosen; no link to the data noise or the fit uncertainty.
- Table 1 "average deviation" is a mean over points; a worst-case or per-surface residual is not reported.
- The alignment approach forces approximate alignment to exact for every surface within ε; for deformed bodies this suppresses real rotation or tilt.
- Statements of "fast" are not backed by timings.

## 10. Relevance to ReShape (reviewer interpretation)

- Provides the "constraint detection" front end that Benkő 2002 lacked: an automatic way to decide which surfaces enter a constrained fit, using tolerance gates on the initial fit parameters. Closest to ReShape's plan of detection by clustering plus sequential elimination.
- Strong for Design Intent mode on near-exact data. For nominal CAD tessellations the initial parameters are near exact, so the tolerance gate would separate true regularities from non-regularities cleanly and constrained refit is almost free.
- The global parts (best-fit coordinate system, reference grid, symmetry planes) are relevant for aligned mechanical parts, but grid snapping and unit snapping would be harmful in As-Is mode.
- No evidence on enforcing constraints on deformed geometry. The authors' goal is the opposite: removing deviations they treat as noise.

## 11. Implementation feasibility with the ReShape stack

- Constrained fitting: reuse the Benkő machinery planned from P09 (SciPy `least_squares` or a dedicated null-space SQP using `scipy.linalg.null_space`; no new library). The elimination logic of Figs. 3 is straightforward with SVD/QR and a rank tolerance.
- Tolerance-gated detection: simple NumPy; the cost is O(n²) per constraint type.
- Gauss-map alignment: weighted clustering on S², trivial with NumPy/SciPy.
- Grid search: breakpoint enumeration is simple NumPy; limit to the two-step form.
- Symmetry: bit-matrix overlap needs a UV grid per face; with OpenCascade faces one can use parametric grids (`BRepAdaptor_Surface`) or, for mesh regions, a plane-projected raster. Custom work.

## 12. Key cited references worth following

- Benkő, Kós, Várady, Andor, Martin, "Constrained fitting in reverse engineering", Computer Aided Geometric Design 19(3):173–205, 2002 (already P09).
- Langbein, Marshall, Martin 2004 (this review set, P16).
- Li, Langbein, Martin, "Detecting design intent in approximate CAD models using symmetry", Computer-Aided Design 42(3):183–201, 2010, DOI 10.1016/j.cad.2009.10.001 (Crossref-confirmed). Listed as [18] in this paper.
- Li et al. GlobFit 2011 ([11], P08).
- Ke, Fan, Zhu, Li, Liu, Shi, "Feature-based reverse modeling strategies", Computer-Aided Design 38(5):485–506, 2006 ([12]); Liu, Pottmann, Wang, "Constrained 3D shape reconstruction using a combination of surface fitting and registration", Computer-Aided Design 38(6):572–583, 2006 ([13]). DOIs not confirmed.

## 13. Open questions and items needing verification

- Numeric values of ε, δ, grid and symmetry thresholds (not printed).
- Whether the gate is re-evaluated each Newton step.
- Units and scale of Table 1 and the ApprErr values.
- How constraint priority is assigned in this paper.
- Point counts and scan accuracy of the test data.

## 14. Impact on the ReShape Phase 1 findings

### 14.1 Open questions addressed
- **Q12**: Bears on it only. The paper has no residual-based acceptance test; its only protection against over-regularisation is the fixed tolerance gate |c(x)| < ε on the initial parameters and the user's final approval (Sec. 1, p. 45; Sec. 4, p. 49). Table 1 shows how residual cost can be monitored: average deviation 0.996 → 1.046 (tangency) → 1.132 (snapping), and the authors call the rise "negligible" without a criterion (Sec. 3.4, p. 49). That is the kind of residual-increase evidence ReShape's test would formalise; the paper does not test it. It also shows an over-regularisation artefact: radii 1 and 3 forced equal at 160 (p. 53).
- **Q13**: Only bears on it. The selection is sequential through Benkő elimination with fixed priority order and a user tolerance; no global or order-independent criterion. Langbein 2004 is cited as the work that cleans inconsistencies "by graph operations" (Sec. 2, p. 46).
- Q27: no evidence; no deformed geometry.

### 14.2 Confirms or contradicts
- Confirms the Phase 1 choice "sequential prioritised elimination [Benko2002]" as the working method for enforcing constraints; this paper builds directly on it (Abstract; Sec. 3.2).
- Confirms the Phase 1 view that detection via tolerance-gated candidates plus elimination is practical (L-shaped example: 36 → 21 → 6 independent constraints).
- Confirms the concern raised for GlobFit: hard thresholds with no noise model. Nothing here contradicts Phase 1. Both this paper and GlobFit enforce everything within the tolerance, so a real small difference would be erased.

### 14.3 Recommendation change
- No replacement. Optional additions to the Design Intent pipeline: Gauss-map best-aligned coordinate frame (Sec. 5) as a cheap global orientation step; reference-grid snapping only on explicit user opt-in.
- The data-aware acceptance test proposed for ReShape remains an addition; this paper confirms the need but gives no method. Table 1-style monitoring (residual before and after) is the right quantity to record.
- Not appropriate as-is for As-Is mode.

### 14.4 Implementable with the current stack?
Yes for local constraints, alignment and grid; partly for symmetry (needs per-face rasterisation). No missing library.

### 14.5 Still needs experimental verification
- Gate thresholds and their sensitivity on CAD tessellations with seeded near-regularities (0.1°–2°, 0.05–0.5 mm).
- Residual rise per accepted constraint (Table 1-style) against fit covariance; find the rise at which true deformation is erased.
- Behaviour on deformed (S1–S3) meshes: does tangency/concentricity enforcement distort the deformation field beyond FE displacement magnitude?
