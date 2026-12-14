# P16 — Choosing Consistent Constraints for Beautification of Reverse Engineered Geometric Models

| Field | Value |
|---|---|
| Citation key | Langbein2004 |
| Authors | F. C. Langbein, A. D. Marshall, R. R. Martin (Cardiff University) (title page) |
| Title | Choosing Consistent Constraints for Beautification of Reverse Engineered Geometric Models |
| Venue | Computer-Aided Design 36(3):261–278 |
| Year | 2004 |
| DOI | 10.1016/s0010-4485(03)00108-8 (Crossref-confirmed: title, authors, vol. 36 issue 3, pp. 261–278) |
| Local file | `references/Papers2/1. Langbein et al. (2004).pdf` (local only, not in Git) |
| Version read | Author manuscript, dvi/LaTeX-generated, footer "Preprint submitted to Computer-Aided Design 15 April 2003" (p. 1). It is not the typeset journal version. Wording, numbering and figures may differ from the published paper. |
| Page mapping | Manuscript PDF pp. 1–34 are the preprint's own page numbers. The journal's 18 pages (261–278) cannot be mapped page by page. All locators below are preprint sections, equations, tables and PDF pages. |
| Pages read | 1–34 of 34 (text of all pages; Eqs. 1–5, Tables 2, 5, 6 and all figures, Figs. 1–6, inspected in renders) |
| Review status | Fully reviewed (manuscript version) |

Reading note. Text came from `pdftotext`. Equations (1)–(5), Table 2, Table 6 and Fig. 5 were taken from 110–300 dpi renders. Table 4 (distribution options), Table 5 (priority constants) and Algorithms 1–2 are taken from the text layer and cross-checked against the surrounding prose. Several symbols (inequalities, Greek letters) are lost in the text layer; where a symbol matters it was checked in a render.

## 1. Problem addressed

Reverse-engineered B-rep models (planes, spheres, cylinders, cones, tori; sharp edges or fixed-radius rolling-ball blends) carry noise and fitting errors. Intended regularities (parallel, orthogonal, aligned axes, equal lengths, special values) are only approximately present (Sec. 1, p. 2). The paper asks how to pick a subset of detected approximate regularities that (a) is mutually consistent and (b) is likely the original design intent, without solving the constraint system after every addition (Abstract; Sec. 1, p. 3). An earlier method [9] (GMP 2002) tested consistency by numerical solving and needed "many hours" (p. 3); this paper replaces that test by a degrees-of-freedom (DOF) solvability test and reports "a few minutes at most".

Beautification is a post-process on the fitted model. It does not touch the point data (Sec. 1, p. 2). Blends are assumed recognised and are ignored (p. 2).

## 2. Proposed methodology

Three steps (Sec. 1, pp. 2–3): (1) detect approximate regularities as geometric constraints; (2) "hypothesizer": choose a consistent, high-priority subset; (3) solve the chosen constraint system numerically and rebuild the B-rep.

1. Elements are described by type plus features: position, direction, length, angle (Table 1, p. 5). Extended features are derived (torus radii sum and difference, polygonal loop root points, circle segment angle).
2. Regularities are expressed with constraint types from Table 2 (p. 6). Auxiliary objects (auxiliary line, plane, cylinder, position, direction, angle, length) avoid pairwise constraint blow-up. For a cluster of parallel directions, each member is constrained equal to one auxiliary direction (Sec. 2, p. 4).
3. Required constraints (Sec. 2.1, pp. 5–7) keep the topology: each vertex lies on its edges and faces; loop root points are centroids; and so on. Faces' exact mutual relation is supplied by regularities, not by inequality constraints (p. 6).
4. Regularity types (Table 3, p. 7): parallel directions, symmetric directions, orthogonal system, special angle, equal positions, partially equal positions, equal lengths/angles, aligned axes, axis intersections, axes on grid / equi-spaced on a line / symmetric on a cylinder, special ratio, special values.
5. Selection by Algorithm 1 (greedy, priority-ordered, solvability-checked). Solvability by a directed constraint graph with redistribution (Algorithm 2) and a DOF test (Sec. 4).
6. Priorities by merit functions, Eqs. (1)–(5), Table 5 (Sec. 5).
7. Numerical solution by quasi-Newton / Gauss-Newton hybrid; rebuild by surface-surface intersection guided by the initial model (Sec. 6).

## 3. Mathematical foundation

| Symbol | Meaning |
|---|---|
| R, w(r) | set of potential regularities, priority of regularity r |
| w_e(r) | accuracy measure (how well constraints hold in the initial model) |
| w_q(r) | quality/desirability merit of the regularity |
| w_b(r) | minimum desirability constant of the regularity type |
| w_c(r) | commonness of the type (from a part survey), in [0,1] |
| c_e, c_q, c_b | weights, sum 1 |
| e_r, e_l | average angular error, average length error of the regularity's constraints |
| L_m | maximum model length (bounding-box diagonal or longest edge); c_l base length unit |
| w_sv(m,r,b) | quality of special value v = ±(n/m)^{1/(r+1)} b |
| w_a(X,p), w_t(O), w_ra(r) | adjacency, object-type and regular-arrangement quality factors |

Constraint types (Table 2, p. 6): direction relations d1ᵗd2 = cos α (constant or variable angle); position equalities ‖p1−p2‖₂ = 0 or = l; ‖p1−p2‖₂ = νl; n p0 = Σ pk; s = α; s1 − s2 = 0; Σ αk sk = 0; p ∈ O. Reviewer note: the printed row "Parallel directions d1, d2: d1ᵗd2 = 0" (render checked) states orthogonality, not parallelism. It is probably a cross-product symbol lost in the manuscript; Table 4 treats the case as "d1 or d2 in S0", consistent with parallel.

**Eq. (1)** (p. 21): w(r) = w_c(r) [ c_e w_e(r) + c_q w_q(r) + c_b w_b(r) ], all in [0,1], c_e+c_q+c_b = 1, e.g. c_e = 3/6, c_q = 2/6, c_b = 1/6. Maximum w_c; minimum for an undesirable high-error regularity w_c w_b c_b.

**Eq. (2)** (p. 21): w_e(r) = 1 / (1 + c_l (L_m sin(e_r) + e_l)), c_l = 1 or 2.54 as examples. Angle error converted to length by L_m.

**Eq. (3)** (p. 22): w_sv(m,r,b) = 3 q(b) / (3 + c0 l + c1 (m/M^K − 1) + c2 r). q(b) in [0,1] (q(π)=1, q(π/180)=0.8, q(1)=1); M base (usually 10); l = digits of m minus one; K = trailing zeros of m in base M; examples c0 = 0.01, c1 = 0.005, c2 = 0.7.

**Eq. (4)** (p. 22): w_a(X,p) = exp(−(c_w (p|X| − n(X)))^{c_p}); examples c_w = 0.11, c_p = 4; p = 1 for loops, 0.5 for adjacent pairs. n(X) = number of elements with a common boundary element.

**Eq. (5)** (p. 23): w_t(O) = (1/|O|) Σ_t c(t) exp(−(t_w(|O| − c(t)))^{t_p}); examples t_w = 0.05, t_p = 2.

**Regular arrangement quality w_ra** (p. 23): if all consecutive positions are occupied, w_sv(m,1,b); otherwise a sum over smallest integers k of m/(kn) · w_sv(m/gcd(m,kn), 1, b).

**Table 5** (p. 24) gives w_c, w_b and w_q per type. Selected rows as printed: parallel directions w_c 1.00, w_b 1.00, w_q 0.8 w_sv(0,1,π) + 0.2 w_t; orthogonal system 1.00, 1.00, 0.6 + 0.3 w_a(F,1) + 0.1 w_t; equal positions 0.80, 0.55, w_t; aligned axes 0.97, 0.85, w_t; equal lengths/angles 0.90, 0.75, w_t; special values for lengths/angles 0.85, 0.70, w_sv(m,r,b); special ratios 0.80, 0.55, w_sv(m,r,1); special angle between directions 0.90, 0.60; symmetric directions (planar) 1.00, 1.00; (conical) 0.90, 0.70.

**Generic DOF counting** (Sec. 4.1–4.3, pp. 12–20). Parameter spaces: position R³, direction S², length R⁺, angle S¹; planes have a 1-D position space, cylinders and lines a 2-D one (p. 17). Two subsets of a d-dimensional space with dimensions m and n generically intersect in dimension m + n − d (p. 17). A distance constraint reduces one point's space R³ → S²; S² ∩ S² → S¹; S¹ ∩ S² → R⁰ (two points, one chosen near the initial model) (p. 12–13). Table 4 (p. 16) lists the allowed distributions per constraint type (e.g. parallel: d1 or d2 in S⁰; constant angle: S¹; equal positions: R⁰; constant distance: S²).

**Solvability criterion** (pp. 14, 19–20): for a node n and a newly distributed edge e, the dependency sub-graph S(n,e) must keep at least 6 DOF for general 3-D objects, 5 for collinear point sets, 3 for a single point, and 3 for two or more directions only (a single direction: 2). Variable scalar parameters do not change the minimum (p. 20). The paper has no proof: "We do not have a rigorous proof… The theoretical issues are still being investigated" (p. 20). No equation numbers are given for this part.

## 4. Inputs and outputs

- Input: initial B-rep (valid topology) with fitted planes, spheres, cylinders, cones, tori; a list of detected regularities with tolerance levels (from earlier work [10–12]); the required topological constraints; constants of Table 5.
- Output: a set of selected consistent regularities/constraints (active set), a numerical solution, and a rebuilt B-rep (new faces, vertices; sharp edges by surface-surface intersection with the branch chosen by the initial model; tangential edges by special-case formulas per surface-type pair) (Sec. 6, p. 25). Optional re-placement in a canonical position/orientation.

## 5. Algorithm steps

**Algorithm 1 `select(R, T)`** (p. 9), reproduced:
I. Build a constraint hyper-graph g from regularities R and topology T. Mark all inactive.
II. Detect multiple constraints between the same objects: (1) identical constraints become one, with references from each regularity; (2) inconsistent constraints between the same objects (different constants): keep only the highest-priority regularity, remove the others from R.
III. `distribute(t,g)` for all topology constraints t in T; mark active (no solvability check; the initial B-rep is valid).
IV. Repeat until R is empty: (1) remove from R the regularity r of highest priority whose dependencies are all active; (2) call `distribute(i,g)` for each inactive constraint i of r and check solvability: (a) if unsolvable, reject r, remove its inactive constraints and all regularities depending on r; (b) otherwise mark r and its constraints active.
V. Report active regularities.

The method does not maximise the priority sum; priorities only order the tests (p. 10). Rejected regularities removed in step II can in rare cases need reactivation; an algorithm for this is in [9] (p. 10).

**Algorithm 2 `distribute(c,g)`** (p. 18): (I) try direct distribution per Table 4. (II–III) otherwise reset visited flags, activeE = {c}. (IV) breadth-first search backwards along directed edges: A mark constraint visited, add its unvisited nodes to activeN with predecessor links; B for each node and each unvisited constraint restricting it, seek a directly applicable redistribution that frees DOF in the node, remember the one with the largest DOF gain; C if found, apply it and redistribute the constraints along the predecessor path, try to distribute c directly, else restart the search. (V) failure. The graph is a flow-network view of the "dense" algorithm [20] (pp. 13–14), but kept as a directed hyper-graph.

**Solvability test** (Sec. 4.3): after a successful distribution to node n, compute the dependency sub-graph S(n,e) by following edges backwards greedily, relabel n using only the edges in S, and check that remaining DOF meet the minimum (6/5/3). Worked example Fig. 3(c) (p. 20): the added plane-point edge leaves 5 DOF < 6, so the constraint is rejected (the four points and plane were already fixed up to rigid motion).

**Numerical solution** (Sec. 6, pp. 24–25). Equations of Table 2 plus one unit-length equation per direction vector. Quasi-Newton (variable metric) minimisation; PWS line search chosen over Goldstein-Armijo (more stable with BFGS); Cholesky-based BFGS update with condition-guard restarts; damped BFGS [13] for stability; hybrid BFGS / Gauss-Newton switching improved convergence [15]. Start value is the initial model, so "only a few iterations" (p. 25). Convergence "occurs if a discrete set of solutions exists, which was the case in all examples" (p. 25). The paper gives no numerical tolerance value ("predetermined numerical tolerance", p. 27, 31).

**Detection** (Sec. 2.2, p. 7; details in earlier papers, not read): hierarchical clustering per feature class (parallel directions, equal positions, equal lengths/angles). "Instead of setting maximum tolerances, we only use two tolerances giving the minimum value for when two angles or lengths should be considered as potentially different." Hierarchies are truncated at a large jump in tolerance values between clusters. Special values (e.g. integers) are searched near the cluster mean. A regularity can enter only after its cluster children (tree dependency) and after listed prerequisite regularities (e.g. parallel before aligned axes).

## 6. Computational complexity

No big-O is given. Reported times (Pentium III 700 MHz, 256 MB, Linux; Sec. 7, p. 26, Table 6 p. 28): selection is far cheaper than the earlier solve-per-addition scheme ("many hours" → "a few minutes at most", pp. 3, 31). Table 6: selection 12.9–38.5 s, solving 24.4–113.3 s, analysis 0.2–0.9 s. Solving dominates ("Most of the time … is used in numerically solving", p. 31). Reviewer interpretation: selection time rises with the number of constraints (743 → 2555 constraints: 12.9 → 38.5 s), roughly linear in this small sample; no scaling study was made.

## 7. Accuracy and robustness (as reported)

- Detection tolerance: no global absolute threshold; a "tolerance level" is attached to each detected regularity and used in w_e (Eq. 2). Fig. 5 (p. 26) lists levels for the cube: orthogonal system 3°, parallel pairs 1° and 3°, special angles 0.1°–3°, aligned axes 1° and 3°, axis intersections 0.15 and 0.05 (length units), equal lengths 0.1 and 0.04, special edge lengths 0.001–0.1.
- Simulated cube: edge 2, normals perturbed up to 3°, face positions up to 0.1 length units (p. 26).
- Real scans: initial angular errors usually 1°–2°, positional errors 0.5–1 length unit (mm); scanned points about 1 mm apart (Sec. 7.3, p. 31). Model (a) needed about 3° tolerance because of a registration error between two scanner views (p. 28).
- Priority constants: examples c_e/c_q/c_b = 3/6, 2/6, 1/6; c_l = 1 or 2.54; c0 = 0.01, c1 = 0.005, c2 = 0.7; c_w = 0.11, c_p = 4; t_w = 0.05, t_p = 2. These were "derived from a part survey [18] … and further refined to produce desired priorities in various example models" (p. 23). In Sec. 7.2 "quality only slightly emphasized over tolerance" gave the best results (p. 28).
- Solvability is generic only: special (non-generic) configurations are not detected (pp. 3, 11, 15). The authors expect it may fail for more complex models (p. 31).
- Residual or statistical acceptance test: none. Acceptance is by DOF counting (generic solvability) plus priority. The error-based measure w_e only influences ordering; a regularity with large error is still accepted if it is solvable and nothing of higher priority conflicts (reviewer interpretation from Algorithm 1 and Eq. 1; the paper nowhere states a cut-off on w_e). The only post-check is that the solver converges "up to the given numerical tolerance", which the authors take as evidence of consistency (p. 31).

## 8. Experimental methodology and results

| Test | Data | What is shown | Reported result |
|---|---|---|---|
| Cube (Sec. 7.1, Fig. 5, p. 26–27) | Simulated, edge 2, normals ±3°, positions ±0.1 | Effect of priority settings | 21 regularities detected; time 3.8 s (analysis 0.1, select 1.6, solve 2.1). With priorities favouring orthogonal system and integer lengths the exact cube (edge 2) is recovered. Favouring small tolerance: integer angles ≠ 90° chosen; equal-length groups rejected for solvability. Neutral priorities: one axis at 88° to the others; group of three lengths set to 1.9. |
| Models (a)–(d) (Table 6, p. 28) | Four real-scan models, 11/19/14/25 faces | Detected vs selected | Regularities detected/selected: (a) 229/67, (b) 382/164, (c) 216/156, (d) 487/227. Constraints detected/selected: (a) 743/217, (b) 1808/683, (c) 1263/910, (d) 2555/1453. Times 37.5(?)/86.1/64.9/152.7 s (the manuscript prints "37-.5"; (a) components 0.2+12.9+24.4 = 37.5). |
| Model (b) angle (p. 30) | Real | Special value selection | Design angle 10°; chosen plane pair had 45+10.8°, so 11° was imposed (integer-degree preference). |
| Solver check (Sec. 7.3, p. 31) | All | Consistency | "In all cases… the numerical solver was able to solve the selected constraint system up to the given numerical tolerance". |

No accuracy comparison against ground-truth CAD is reported. Success is judged visually and by whether major regularities (orthogonal system, parallel faces, symmetric arrangements) were imposed.

Figure notes (renders inspected). Figs. 1–3 (pp. 13, 15, 19) are DOF-graph diagrams that match the text (Fig. 3(c): plane s becomes R0 x S0 after three point-on-plane constraints; the fourth is rejected). Fig. 4 (p. 22) plots w_sv(m,0,1) (separate curves for m = p*1000, p*100, p*10, p) and w_a(X,0.5) (a bell, about 0 at n(X) <= 2 and >= 8, peak 1 near 5 for |X| = 10). Fig. 6 (p. 29) shows the four test models (a)-(d) as coloured CAD reconstructions next to photographs of the physical parts; no quantitative information. The figures add no numbers beyond the text.

## 9. Limitations

### 9.1 Stated by the authors
- Generic solvability only; special cases not detected; no rigorous proof of the DOF algorithm (pp. 3, 20, 31).
- Special values for lengths and angles cannot be guaranteed; choice between high-quality regularities and values near the initial model is ambiguous (pp. 31–32).
- Where major regularities involve similar face sets and neither tolerance nor quality differ clearly, no clear decision is possible; alternative models may be as plausible (p. 31).
- Priorities are only an ordering heuristic and do not maximise a global score; a "global" selection could do better (pp. 10, 24, 31).
- No topological changes; global symmetries not handled here (pp. 3, 5).
- Priority constants hand-tuned; effects of changes hard to predict (p. 23).

### 9.2 Observed by the reviewer
- The test set is small (4 real models, 1 simulated); no ground truth, no error metric.
- Regularity acceptance has no statistical or residual criterion. A regularity with a 3° deviation is accepted when it has priority; there is no check that the shift the constraint forces is compatible with measurement noise or with the underlying data. This is why a real, small difference can be erased (as with GlobFit).
- Constraints are enforced on the model parameters only; the original points are not consulted, so the fit residual of the data is not controlled after beautification.
- Table 2's "parallel directions" equation is misprinted in this manuscript.
- The manuscript version may differ from the journal version; the numbers (times, counts) should be verified against the typeset paper.
- Special-value regularities (integers, "nice" angles) are applied to scan-scale numbers in mm. For CAD-exported nominal meshes the equivalent would be exact already; for deformed geometry, snapping to special values would erase deformation.

## 10. Relevance to ReShape (reviewer interpretation)

- This is the main source in the literature for a solvability-checked, priority-ordered constraint selection, which is what Phase 1 recommends for "consistent tolerances + greedy selection with DOF check".
- Highly relevant to Design Intent mode (nominal CAD tessellations): the detection side (hierarchical clustering with tolerance-jump truncation) and the solvability test directly apply. Because CAD tessellation vertices lie on the surfaces, the "average error" inputs to w_e would be very small and detection would be nearly exact.
- Not suitable as-is for As-Is mode: the whole design aim is to force approximate regularities to be exact. For deformed (As-Is) geometry the paper offers no evidence at all, and its priority scheme actively rewards snapping.
- The DOF test is a cheap pre-filter, not a replacement for a statistical test. It answers "is the set consistent?", not "is the constraint supported by the data?".

## 11. Implementation feasibility with the ReShape stack

- Clustering and tolerance-jump truncation: SciPy `cluster.hierarchy` (single/average linkage on angles or lengths), a few dozen lines. Feasible.
- Constraint graph, redistribution and DOF counting: custom Python (NetworkX is not in the stack; a plain dict-based directed hyper-graph and BFS suffice). Moderate effort. Special-case DOF minima (6/5/3 and direction-only cases) must be implemented per node class.
- Numerical solution: `scipy.optimize.least_squares` (Gauss-Newton / trust region) with analytic or `jac` finite differences replaces the BFGS hybrid; this is simpler and standard. Feasible.
- B-rep rebuild: OpenCascade `BRepAlgoAPI`, surface-surface intersection by `GeomAPI_IntAS`/`IntPatch`; the paper's own note that smooth (tangential) edges cannot be intersected matches the Phase 1 probe result. Custom work for tangent-edge construction.
- Alternative to the DOF graph that is easier with SciPy: rank test of the stacked constraint Jacobian (SVD) at the initial model, instead of symbolic DOF counting (reviewer interpretation). This is numeric, not generic, and detects non-generic dependence at the actual configuration.

## 12. Key cited references worth following

- Langbein, Marshall, Martin, "Numerical methods for beautification of reverse engineered geometric models", Geometric Modeling and Processing 2002, IEEE, pp. 159–168 ([9] here): the earlier numerical-test version and the reactivation algorithm. DOI not confirmed.
- Langbein, Mills, Marshall, Martin, "Approximate geometric regularities", Int. J. Shape Modeling 7(2):129–162, 2001 ([10]): the detection and tolerance method. DOI not confirmed.
- Sitharam, Hoffmann, Lomonosov, "Finding dense subgraphs of constraint graphs" ([20]), and Kramer 1992 ([8]) for DOF analysis. DOI not confirmed.
- Li, Langbein, Martin, "Detecting design intent in approximate CAD models using symmetry", Computer-Aided Design 42(3):183–201, 2010, DOI 10.1016/j.cad.2009.10.001 (Crossref-confirmed). Cited by Kovács 2015 as [18].

## 13. Open questions and items needing verification

- Is the typeset journal version identical in Table 5 constants, Eq. numbering and Table 6 times? Check against the published version.
- Exact tolerance rules and numeric values of the two minimum tolerances used in detection are in [10] (not read).
- Value of the numerical solver tolerance (not printed).
- Whether w_e has any cut-off in [9]/[10].

## 14. Impact on the ReShape Phase 1 findings

### 14.1 Open questions addressed
- **Q12 (per-constraint statistical acceptance prevents over-regularisation?)**: Only bears on it, negatively. The paper has no residual or statistical acceptance test. Acceptance depends on generic solvability and priority (Algorithm 1, p. 9; Sec. 3, p. 10: priorities "only used to compare the regularities in case of an inconsistency"). Over-regularisation is acknowledged indirectly: 3° tolerance accepted to force parallel planes (Sec. 7.2, p. 28), and a wrong special angle 11° imposed instead of 10° (p. 30). The paper therefore supplies a baseline that ReShape's proposed test would improve, but no evidence for or against the test.
- **Q13 (order-independent, global selection with a statistical criterion?)**: Only bears on it. The authors state the greedy selection is order dependent and "does not maximize the priority sum" (p. 10) and call for "a more sophisticated decision process … globally" (p. 24, p. 31). No global method is given.
- Q6 (model selection with systematic residuals): bears only slightly: w_e uses average error without a noise model.
- Q27 (when should a deformed face stay analytic): no evidence; deformation is never treated.

### 14.2 Confirms or contradicts
- Confirms: "greedy selection with DOF/solvability check, priority ordered" is exactly this paper (Phase 1 recommendation, constraints bullet). Confirms the Phase 1 note that it was reviewed only at metadata level before; the content supports the recommendation for Design Intent.
- Confirms the Phase 1 statement that smooth (tangent) edges must be constructed, not intersected (Sec. 6, p. 25: "For smooth edges, the intersection is tangential and cannot be computed in this way").
- Confirms that sharp edges use surface-surface intersection with the branch chosen by the initial model (p. 25), matching the B-rep recommendation.
- Contradicts nothing in Phase 1. It also shows the same risk as GlobFit: no check that an enforced regularity is supported by the data.

### 14.3 Recommendation change
- Keep the recommendation, with refinements: (1) use the DOF/solvability test only as a fast consistency filter; (2) place ReShape's statistical acceptance test before the DOF test, so the candidate set is already data-supported; (3) replace the hand-tuned merit constants (Table 5) by an ordering based on the statistical evidence (fit residual increase relative to tolerance) plus a small prior on regularity type (reviewer interpretation). The merit functions encode CAD-survey priors on scan data and mm-scale "nice" values; they are not transferable to ReShape's tolerance model without re-derivation.
- Optionally replace symbolic DOF counting by a numerical Jacobian rank test (simpler in SciPy, handles non-generic cases at the actual configuration).
- Special-value snapping (integers, nice angles) should be off in As-Is mode.

### 14.4 Implementable with the current stack?
Partly yes: clustering, DOF graph, constraint solve and B-rep rebuild are all feasible; the DOF algorithm and merit functions are custom code. No missing library.

### 14.5 Still needs experimental verification
- Run detection + greedy DOF selection on nominal CAD tessellations with ground-truth regularities (ABC/own models): precision/recall of selected regularities, count of candidate vs selected, runtime scaling beyond 25 faces.
- Seed deliberate small real differences (0.05–0.5 mm, 0.1°–1°) and measure how often the greedy-priority scheme erases them, with and without the statistical acceptance test.
- Compare DOF-count solvability with a numerical Jacobian rank test on the same constraint sets; count disagreements.
- Check that constrained least squares converges to residual of the DOF-accepted systems at 1e-10 level.
