# P20 — Robust segmentation of primitives from range data in the presence of geometric degeneracy

| Field | Value |
|---|---|
| Citation key | Marshall2001 |
| Authors | David Marshall, Gabor Lukács, Ralph Martin |
| Title | Robust segmentation of primitives from range data in the presence of geometric degeneracy |
| Venue | IEEE Transactions on Pattern Analysis and Machine Intelligence 23(3):304–314 |
| Year | 2001 |
| DOI | 10.1109/34.910883 (Crossref-confirmed) |
| Local file | `references/Papers2/3. Marshall, Lukács & Martin (2001).pdf` (local only, not in Git) |
| Version read | Publisher PDF (IEEE Xplore copy), 11 PDF pages |
| Page mapping | PDF page N = journal page 303+N (PDF p. 1 = p. 304; PDF p. 11 = p. 314) |
| Pages read | All 11 (pp. 304–314). Page 1 by text layer; pp. 2–11 rendered and viewed (all equations, Tables 1–3 read from images). All figures (Figs. 1–12) were inspected; page 1 has none. |
| Review status | Fully reviewed |

**Reading note.** The text layer garbles mathematics, so every equation was taken from rendered pages (pp. 305–310 of the journal). Comparison with the ECCV'98 paper uses the existing review `P07_lukacs1998.md`, Sections 3 and 13 only (Sections 5 and 8 of P07 were not compared). All fitting formulas were checked numerically against `docs/research/support/check_fitting_formulas.py` (read, not edited) with the reviewer script `chk_marshall.py` (not kept in the repository). Equation numbers below are the journal's; the ECCV numbers in P07 differ (map in Sec. 3.4).

## 1. Problem addressed

Least-squares fitting of spheres, cylinders, cones and tori to 3D point data, robust in "geometric degeneracy": as principal curvatures drop or become equal, the fit tends to a simpler primitive (plane, cylinder, cone, sphere) instead of diverging (abstract, p. 304; Fig. 1, p. 305). The fits are embedded in a recover-and-select segmentation of range images for reverse engineering (Sec. 2, p. 304). Real data: laser-scanner depth maps (Sec. 7.2, pp. 311–313).

## 2. Proposed methodology

Same method as the ECCV'98 paper (P07): replace the true distance d = √g − h by the faithful approximation d̃ = (g − h²)/(2h) (Eq. 6) and parametrise each primitive by an unconstrained vector built from a reference point ρn on the surface, its normal n(φ,θ), the principal curvature k (not the radius) and, where needed, an axis direction. The journal adds: a fuller description of the segmentation framework (Sec. 2), the derivatives of the sphere residual (Eqs. 18–21), the cone derivation with the apex substituted (Eqs. 34–37), an explicit method for the rotational axis from points and normals (Sec. 6.1, Eqs. 41–44), noise simulations (Sec. 7.1.1), real-data segmentations (Sec. 7.2) and a low-curvature test (Sec. 7.3).

## 3. Mathematical foundation

### 3.1 Notation

| Symbol | Meaning | Where |
|---|---|---|
| p_i, m | data points, count | Sec. 3, p. 305 |
| s ∈ G ⊆ ℝ^s | surface parameter vector | Sec. 3 |
| d(s,p), d̃(s,p) | true distance, faithful approximation | Eqs. 5–6 |
| g, h | d = √g − h | Eq. 5 |
| ρ, n(φ,θ), k | distance of reference point from origin along n, normal, principal curvature (1/k = radius for sphere, cylinder; minor radius for torus) | Secs. 5.2–5.5 |
| a(α) or a(σ,τ) | unit axis (cylinder: ⟨n,a⟩ = 0, angle α; cone and torus: spherical angles σ,τ) | Eqs. 27, 28 |
| p̂ = p − ρn | point relative to reference point | Eq. 13 |
| ψ, ω, c | cone half angle, angle between axis and p − c, apex | Fig. 4 |
| s (torus) | second principal curvature, centre of curvature on axis | Sec. 5.5 |
| ε ∈ {+1, −1} | torus sheet selector (apple, lemon) | Eq. 40 |

### 3.2 Equations (journal numbering) and check status

Verification: "OK" = equals the corresponding function of the support script to ≤ 1×10⁻¹⁴ on 300 random points (reviewer script). Journal equations printed on pp. 305–309 were read from rendered images.

| Eq. | Content | Check |
|---|---|---|
| 1–4 | d(s,p_i) = 0; minimise Σd²; constraints H(s) = 0; implicit f(s,x) = 0 (p. 305) | text |
| 5–7 | d = √g − h; d̃ = (g − h²)/2h; minimise Σ (g − h²)²/(4h²) (p. 306) | identity d̃ = d + d²/(2h) is tested by the support script for all primitives |
| 8–9 | Pratt's algebraic sphere objective Σ(A(x²+y²+z²) + Dx + Ey + Fz + G)² under D² + E² + F² − 4AG = 1; the paper says it is "basically equivalent to our minimization in (7)" (p. 306) | P07 R2 proved exact equivalence; not re-derived here |
| 10 | ⟨a×b, c×d⟩ = ⟨a,c⟩⟨b,d⟩ − ⟨a,d⟩⟨b,c⟩ (p. 306) | standard identity |
| 11 | Sphere distance d = √⟨p − (ρ+1/k)n, p − (ρ+1/k)n⟩ − 1/k (p. 307) | = support `sphere_true` |
| 12, 14 | d̃ = (k/2)(\|p\|² − 2ρ⟨p,n⟩ + ρ²) + ρ − ⟨p,n⟩ = (k/2)\|p̂\|² − ⟨p̂,n⟩ | OK (gap 9×10⁻¹⁶) |
| 15–17 | n(φ,θ) = (cosφ sinθ, sinφ sinθ, cosθ); n^φ, n^θ | = support `unit_from_angles` |
| 18–21 | **Sphere derivatives** ∂d̃/∂ρ = k(ρ − ⟨p,n⟩) + 1; ∂/∂φ = (−kρ − 1)⟨p,n^φ⟩; ∂/∂θ = (−kρ − 1)⟨p,n^θ⟩; ∂/∂k = ½(\|p\|² − 2ρ⟨p,n⟩ + ρ²) | OK vs central finite differences of the script's sphere residual (max gap 6.6×10⁻¹⁰, finite-difference noise) |
| 22–23 | Cylinder: d and d̃ = (k/2)\|p̂ × a\|² − ⟨p̂,n⟩ | OK (9×10⁻¹⁶) |
| 24–25 | Σ d̃²; constraints \|n\| = \|a\| = 1, ⟨n,a⟩ = 0 | text |
| 26–27 | n̄^φ = n^φ/sinθ; a = n^θ cosα + n̄^φ sinα (cylinder axis, one angle) | = support `cylinder_axis` |
| 28 | a = (cosσ sinτ, sinσ sinτ, cosτ) (cone, torus) | = support `unit_from_angles` |
| 29–32 | Cone true distance: d = \|p−c\| sin(ω−ψ) = \|(p−c)×a\| cosψ − \|⟨p−c,a⟩\| sinψ; cosψ = \|n×a\|, sinψ = \|⟨n,a⟩\| | = support `cone_true` (code read; zero set verified by the script) |
| 33 | d̃ = (\|p−c\|² \|n×a\|² − ⟨p−c,a⟩²)/(2⟨p−c,a⟩⟨n,a⟩) | OK vs Eq. 37 (6×10⁻¹⁵) |
| 34–35 | Apex c = (ρ + 1/k)n − a/(k⟨n,a⟩) | OK = support `cone_frame` (gap 0) |
| 36 | d̃ in terms of p̂ − n/k | OK vs Eq. 37 (3×10⁻¹⁵) |
| 37 | **Cone**: d̃ = [ (k/2)(\|n×a\|²\|p̂\|² − ⟨p̂,a⟩²) − ⟨p̂,n⟩\|n×a\|² ] / [ k⟨p̂,a⟩⟨n,a⟩ + \|n×a\|² ] | OK = support `cone_faithful` (9×10⁻¹⁶) |
| 38–39 | Torus d̃ = d̃₀ − δ_ε, d̃₀ = (k/2)\|p̂\|² − ⟨p̂,n⟩ | OK |
| 40 | δ_ε = (k/s − 1)[ ε·sign(k²/s − k)\|(p̂ − n/s)×a\|\|n×a\| + ⟨(p̂ − n/s)×a, n×a⟩ ] | OK = support `torus_faithful`, ε = ±1 (9×10⁻¹⁶, 7×10⁻¹⁵) |
| 41–44 | Axis from lines: coplanarity of (p₀+t₀n₀−p_i, p₁+t₁n₁−p₀−t₀n₀, n_i) and its bilinear expansion | OK (R3 below) |

### 3.3 Limit behaviour stated (Secs. 5.2–5.5, pp. 307–309)

- k → 0: sphere (Eq. 12) and cylinder (Eq. 23) reduce to the plane residual ρ − ⟨p,n⟩. Eq. 22 "subtracts two large quantities as k becomes small" (p. 307).
- Cone with ⟨n,a⟩ → 0 gives the cylinder (Eq. 37 reduces to Eq. 23; support script run by the reviewer: gap 6.7×10⁻¹⁶).
- Torus: k = s gives the sphere (δ = 0); k → 0 with s bounded gives the cone of Eq. 32; s → 0 gives the cylinder with axis direction n × a (p. 309).
- Cylinder residual (Eq. 23) is linear in k when other parameters are fixed: a separable nonlinear least-squares problem, so k can be initialised by a linear solve (p. 307).

### 3.4 Map of equation numbers: journal versus ECCV'98 (P07)

| Object | Journal | ECCV'98 (P07) |
|---|---|---|
| sphere d̃ | 12, 14 | 11, 13 |
| cylinder d, d̃ | 22, 23 | 17, 18 |
| cone d | 32 | 24 |
| cone d̃ | 33 (via ψ), 37 | 25, 27 |
| cone apex | 35 | 26 |
| torus d̃ | 38–40 | 28–29 |

The printed formulas for sphere, cylinder, cone apex, cone d̃ and torus are identical in content (checked: the journal's printed forms agree with the support script, which was written from the ECCV equations). The journal's Eq. 36 (intermediate, with p̂ − n/k) is new in print; it agrees with Eq. 37.

### 3.5 Reviewer derivation R3 — the axis from normal lines (Sec. 6.1, Eqs. 41–44)

Paper: given lines with points p_i and directions n_i of a surface of revolution, all lines meet the axis. Take the first two lines, parameters t₀, t₁, so the candidate axis passes through p₀ + t₀n₀ and p₁ + t₁n₁. A third line meets it when the triple product (Eq. 41) vanishes, which expands to (Eq. 42):

[n₀ n₁ n_i]·t₀t₁ + [(p_i − p₁) n₀ n_i]·t₀ + [(p₀ − p_i) n₁ n_i]·t₁ + [(p₀ − p_i)(p₁ − p₀) n_i] = 0.

Using i = 2 and 3 gives two bilinear equations (Eqs. 43–44). Eliminating t₀t₁ leaves a linear relation between t₀ and t₁; substituting gives a quadratic with two roots, "two solutions for the rotational axis" (p. 310). Numerical check on 6 normal lines of a cylinder (R = 1.3, random axis): Eq. 41 and Eq. 42 agree to 2×10⁻¹⁶. Of the two roots, one returns the true axis (direction error below 10⁻⁶, coplanarity residual 1.5×10⁻¹⁵ over all six lines) and the other is spurious (residual 10). So an extra test (residual over the remaining lines, or fitting with both axes) is needed, as the paper says (p. 310: "simpler just to try to fit the rotational surface using both axes and select the result with the smaller least-squares residual"). The paper's four-line method uses exactly four lines; how many tuples to use and how to combine them under noise is not stated.

## 4. Inputs and outputs

- Input: 3D points with surface normal estimates (needed for the initial values, Sec. 6); depth maps from laser scanners.
- Output: for each primitive, parameter vector s (sphere 4, cylinder 5, cone 6, torus 7 parameters) and fit error; segmentation into regions.

## 5. Algorithm steps

### 5.1 Fitting (Sec. 6, pp. 309–310)

1. Choose a "base point" with a normal estimate, put the origin there; ρ = 0, φ, θ from the normal. For a sphere, k comes from a linear LSQ (separable problem).
2. For other surfaces estimate the rotational axis (method of [19], [20] from four-tuples of normals, Sec. 6.1 above, or Pottmann–Randrup [21] least-squares axis).
3. Cylinder: adjust n to be perpendicular to the axis; α is the angle between a and n^θ; 1/k is the distance of the base point from the axis, signed with the direction of n. Cone: after the axis, take the distance of the base point from the axis **along the estimated normal line** to get 1/k. Torus: choose the base point where the normal subtends as large an angle as possible with the axis; 1/s is the distance along the normal from the base point to the axis; start with k = 0 (a cone) and try both ε = +1 and ε = −1, or estimate k from Gaussian curvature and set ε = +1 if |k| > |s| or ks < 0, else ε = −1. If the point set may contain both sheets, split it first using curvature estimates (p. 309).
4. Refine with Levenberg–Marquardt [7] ("we use the Levenberg-Marquardt method"; no settings given, p. 309).

### 5.2 Segmentation (Sec. 2, pp. 304–305)

Recover-and-select (Jaklič–Leonardis–Solina [13,15,16,17]):
1. Seed regions placed at arbitrary positions; models of each primitive type (plane, sphere, cylinder, cone, torus) are fitted; grossly mismatching models rejected.
2. All valid models grow for an equal number of steps and may overlap; they are evaluated and some selected for further growth.
3. Selection uses a weighted sum of four criteria: Area (number of surface points in the model), Error of Fit ("the maximum or average distance between data points and the model"), Parameters of Model (count) and Surface Type (preference order, by default increasing complexity: plane, sphere, cylinder, cone, torus; can be overridden, for example cylindricity first).
4. Models with a poor error of fit are rejected, even if they do not overlap others.

The weights of the cost-benefit sum, thresholds of rejection, growth step and number of iterations are **not given**.

## 6. Computational complexity

No analysis. "At the expense of some computing time" (p. 306); segmentation "is time consuming" (p. 312). No timings reported.

## 7. Accuracy and robustness (as reported)

Reading of the noise study (Sec. 7.1.1, p. 311): Gaussian noise of 0–50 standard deviations in steps of 10 s.d. (Simulation 1: scanner accuracy 10 µm at about 100 mm range; Simulation 2: 150 µm at about 700 mm). Test objects are about 500 mm, radii 10–200 mm. The reported errors appear to be errors of the estimated surface relative to the true one, not residuals, and the "SD" column appears to count multiples of the quoted accuracy. The paper does not define either point; the real-data remark on p. 312 ("standard deviation in error is 10–20 times the quoted accuracy") agrees with the multiples reading (reviewer interpretation).

**Table 1 (Simulation 1), values as printed (distance in mm, curvature in mm⁻¹, angle in degrees):**

| Error measure | SD = 10 | SD = 30 | SD = 50 |
|---|---|---|---|
| Sphere: fit | 0.013 | 0.035 | 0.083 |
| Sphere: curvature | 5×10⁻⁶ | 2×10⁻⁵ | 2×10⁻⁴ |
| Sphere: position | 0.005 | 0.021 | 0.084 |
| Cylinder: fit | 0.014 | 0.041 | 0.088 |
| Cylinder: curvature | 2×10⁻⁶ | 2×10⁻⁵ | 2×10⁻⁴ |
| Cylinder: angular | 0.005 | 0.025 | 0.086 |
| Cone: fit | 0.012 | 0.049 | 0.089 |
| Cone: curvature | 8×10⁻⁵ | 2×10⁻⁴ | 8×10⁻⁴ |
| Cone: angular | 0.006 | 0.022 | 0.063 |
| Torus: fit | 0.003 | 0.018 | 0.182 |
| Torus: curvature s | 0.021 | 0.024 | 0.028 |
| Torus: curvature k | 0.010 | 0.012 | 0.018 |
| Torus: axis | 0.002 | 0.08 | 0.23 |

**Table 2 (Simulation 2):**

| Error measure | SD = 10 | SD = 30 | SD = 50 |
|---|---|---|---|
| Sphere: fit | 0.06 | 0.173 | 0.31 |
| Sphere: curvature | 0.068 | 0.41 | 0.83 |
| Sphere: position | 0.04 | 0.37 | 0.98 |
| Cylinder: fit | 0.07 | 0.155 | 0.30 |
| Cylinder: curvature | 0.089 | 0.46 | 0.88 |
| Cylinder: angular | 0.054 | 0.136 | 0.63 |
| Cone: fit | 0.02 | 0.05 | 0.33 |
| Cone: curvature | 0.01 | 0.43 | 0.91 |
| Cone: angular | 0.02 | 0.12 | 0.89 |
| Torus: fit | 0.189 | 0.83 | 2.01 |
| Torus: curvature s | 0.05 | 0.2 | 0.86 |
| Torus: curvature k | 0.04 | 0.14 | 0.36 |
| Torus: axis | 0.2 | 1.05 | 3.7 |

(The unit of "Torus: Axis" is not stated; the curvature entries in Table 2 are printed without the 10⁻ⁿ factors of Table 1, so curvature in mm⁻¹ would be implausibly large; the scale of the curvature rows in Table 2 is unclear.) The paper's statement: errors in fit, curvature and localisation "are of the same order and comparable to those for plane fitting" (p. 311). Fig. 6 shows plane-fit errors in the same experiments.

**Degenerate (low-curvature) test (Sec. 7.3, p. 313, Table 3):** cylindrical patches of radius 1000–5000 mm (curvature 0.001 and 0.0002 mm⁻¹), 300×300 simulated depth map at 1 mm grid spacing; seeds 25×25 pixels (45×45 for R = 5000 mm); regions grown to about 50 pixels. RMS fit error in mm, plane versus cylinder (seed / grown):

| Radius | Fit | SD = 0 | SD = 1 | SD = 10 |
|---|---|---|---|---|
| 1000 | plane | 0.020 / 0.985 | 0.021 / 0.991 | 0.041 / 1.010 |
| 1000 | cylinder | 0.000 / 0.000 | 0.002 / 0.003 | 0.021 / 0.026 |
| 2000 | plane | 0.01 / 0.626 | 0.014 / 0.627 | 0.003 / 0.685 |
| 2000 | cylinder | 0.000 / 0.000 | 0.002 / 0.002 | 0.020 / 0.025 |
| 2500 | plane | 0.01 / 0.580 | 0.014 / 0.582 | 0.032 / 0.585 |
| 2500 | cylinder | 0.00 / 0.000 | 0.002 / 0.002 | 0.029 / 0.30 (printed; possibly 0.030) |
| 3000 | plane | 0.01 / 0.505 | 0.012 / 0.507 | 0.024 / 0.510 |
| 3000 | cylinder | 0.00 / 0.00 | 0.002 / 0.002 | 0.022 / 0.029 |
| 5000 | plane | 0.003 / 0.280 | 0.010 / 0.288 | 0.021 / 0.298 |
| 5000 | cylinder | 0.00 / 0.00 | 0.002 / 0.002 | 0.024 / 0.028 |

The unit of "SD" in Table 3 is not stated. The paper states curvature was "always correct to four significant figures even with large standard deviation in the noise", and that planar data yield a cylinder fit with curvature "within a numerical tolerance of zero" (p. 313). Real data: a printer housing (nominal radius about 1000 mm): seed fit error 0.0014 mm; grown region: plane 0.538 mm, cylinder 0.145 mm; estimated curvature 0.0011 mm⁻¹ (radius 909 mm); the surface is not truly cylindrical (p. 313).

## 8. Experimental methodology and results

| Test | Data | What is shown | Reported result |
|---|---|---|---|
| Simulation 1 (Sec. 7.1.1, p. 311, Fig. 6, Table 1) | Gaussian noise on known surfaces, one scanner-accuracy model (10 µm, 100 mm range) | Fit and parameter errors vs noise | See Table 1; "extremely well" |
| Simulation 2 (Fig. 6, Table 2) | 150 µm, 700 mm range | Same | See Table 2 |
| Artificial objects (Sec. 7.1.2, p. 311, Fig. 2) | ACIS solid models, simulated depth data accurate to five significant digits | Segmentation + fit | Models fitted to at least four significant digits; segmentations consistent with the primitives |
| Replica scanner (Sec. 7.2.1, pp. 311–312, Figs. 7–8) | Heriot-Watt test part; RECCAD object with translational surfaces | Segmentation | Fit error about 0.03 mm RMS on large good surfaces; errors about 100 µm and many outliers although the quoted accuracy is 10 µm; top surface split into two planes; small surfaces near edges not segmented; translational surfaces approximated by three cylinders |
| Edinburgh range data (Sec. 7.2.2, pp. 312–313, Figs. 9–12) | Soap dish, ventilator, optical stand, light bulb; quoted accuracy 150 µm s.d., 600 µm maximum | Segmentation | Fit error about 0.2 mm RMS for the primary surfaces; torus rim + sphere for the soap dish; sphere + planes for the ventilator; cylinder, sphere and toroidal blend for the light bulb; blocky boundaries (segmentation at depth-map resolution, boundaries not refined) |
| Degeneracy (Sec. 7.3, Table 3) | Cylinders of radius 1000–5000 mm; printer housing | Plane vs cylinder fit | See Sec. 7 |

No comparison with other fitting methods or segmentation methods. No quantitative segmentation accuracy (no ground-truth labels). No run times. No point counts for the real objects.

## 9. Limitations

### 9.1 Stated by the authors
- Generalising the approach to more complex surfaces "would be hard, if not impossible" (Sec. 8, p. 314).
- Initial values matter: a bad start "will lead to problems of local minima or long convergence times" (p. 309); a seed covering two surfaces gives poor results (p. 311).
- Very low curvature needs a larger seed (about 3,000 mm radius with 25×25 pixels at 1 mm; 45×45 for 5,000 mm); "obtaining reliable estimates of curvature for such low curvatures is difficult regardless of the estimation technique" (p. 313).
- The torus is the one primitive where singularities remain: "except in the case of the torus, for which the problem can readily be overcome by choosing the origin appropriately" (Sec. 8, p. 314). A cylinder as the limit of a torus with major radius → ∞ is "singular, but mathematically close to the cylinder fit" (p. 308).
- Both torus sheets in one point set must be separated before fitting (p. 309).

### 9.2 Observed by the reviewer
- Error of Fit, selection weights, rejection thresholds, Levenberg–Marquardt settings and growth parameters are still not specified.
- The noise study reports errors of unstated definition and unstated unit for the SD column (Sec. 7). Table 2's curvature rows have no scale factor.
- Noise is Gaussian; no outliers or systematic (chord) error are tested, so Q6 is not touched.
- Table 3 has one probable misprint (2500 mm, cylinder, SD = 10, grown: "0.30" against 0.022–0.029 at neighbouring radii).
- The Q10 question (below which |s| is the cylinder the right model) is not answered: the paper gives the s → 0 limit but no threshold.
- The cone denominator k⟨p̂,a⟩⟨n,a⟩ + |n×a|² vanishes on the plane through the apex perpendicular to the axis (P07 Sec. 3 reviewer note); the journal does not discuss this pole.
- The torus ε formula contains sign(k²/s − k), which is zero at k = 0 and at k = s (P07 R6); the journal repeats the suggestion to start at k = 0.

## 10. Relevance to ReShape (reviewer interpretation)

The journal adds one practically useful item beyond P07 (an explicit axis-from-normals method) and no change to the fitting formulas. The segmentation framework is not suited as a pipeline for CAD tessellations (random seeds, depth-map grid, undisclosed weights), but its model-preference rule (prefer the simpler type when errors are similar) and its low-curvature test are relevant for the "simplest type within vertex tolerance" recommendation.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

- Residuals (Eqs. 12/14, 23, 37, 38–40) in NumPy; LM via `scipy.optimize.least_squares(method="lm")` (supports analytic or finite-difference Jacobians). Sphere Jacobian: Eqs. 18–21. Jacobians for cylinder, cone, torus are not printed in the journal ("details in [19]"); use finite differences or automatic derivation by hand (the residuals are rational in the parameters).
- Axis from normals: Eqs. 41–44 are about 30 lines of NumPy. Under noise combine many tuples (median of directions) or use the Pottmann–Randrup/Plücker eigen approach of Benkő–Várady (P21, Sec. 7).
- OpenCascade: map the final parameters to `gp_Sphere`, `gp_Cylinder`, `gp_Cone`, `gp_Torus` (conventions open, P07 item 11).

## 12. Key cited references worth following

| Reference (as cited) | Why | DOI status |
|---|---|---|
| Lukács G, Marshall AD, Martin RR. Geometric least-squares fitting of spheres, cylinders, cones and tori. RECCAD Deliverable Docs 2 and 3, COPERNICUS project 1068, Budapest, 1997 [19] | Jacobians and proofs the journal omits ("details may be found in [19]") | Technical report; no DOI; availability unknown |
| Pottmann H, Randrup T. Rotational and helical surface approximation for reverse engineering. Computing 60(4):307–322, 1998 [21] | Least-squares axis from normals, alternative to Sec. 6.1 | 10.1007/bf02684378 (Crossref-confirmed) |
| Taubin G. Estimation of planar curves, surfaces, and nonplanar space curves defined by implicit equations... IEEE TPAMI 13(11):1115–1138, 1991 [25] | Gradient-normalised algebraic fit that the paper contrasts with its approach | DOI not confirmed |

## 13. Open questions and items needing verification

1. Does the journal resolve the open items of P07 (Section 13)? See Sec. 14.1 below: one (axis from normals) yes; the rest no.
2. Meaning and unit of "SD" in Tables 1–3 and of the quantities in Table 2.
3. Number of normal-line tuples and the combination rule under noise for Sec. 6.1.
4. Whether the "sign(k²/s − k)" singularity at k = s and k = 0 is what the authors call the torus singularity (Sec. 8).
5. Behaviour near the cone apex plane (denominator of Eq. 37).

## 14. Impact on the ReShape Phase 1 findings

### 14.1 Open questions addressed

| Item | Status | Evidence |
|---|---|---|
| **Axis from normals** (P07 item 1: method of [16] unavailable) | **Resolved in part.** An explicit method is printed: Eqs. 41–44, p. 310. Verified numerically (R3). The combination of many tuples under noise is not given. Pottmann–Randrup [21] is named as an alternative. | pp. 309–310 |
| **Error of Fit definition** (P07 item 2) | **Not resolved.** "Error of Fit — the maximum or the average distance between data points and the model" (p. 304); whether the true d or d̃ is used is not stated. | Sec. 2, p. 304 |
| **Levenberg–Marquardt settings** (P07 item 3) | **Not resolved.** "we use the Levenberg-Marquardt method [7]" (p. 309); no damping, stopping rule or iteration count. | Sec. 6, p. 309 |
| **Torus singularity** (P07 item 5) | **Not resolved.** Same sentence as ECCV: only the torus keeps a singularity, "readily overcome by choosing the origin appropriately" (p. 314). The base-point rule (large angle between normal and axis, p. 309) is the only added hint. | pp. 309, 314 |
| **Pratt claim** (P07 item 7) | **Not resolved.** The journal repeats that Eqs. 8–9 are "basically equivalent" to Eq. 7 (p. 306) and that "some of the terms will tend to infinity both in the objective function given in (8) and in the constraint given in (9)" (p. 307). P07 R2 showed exact equivalence and bounded terms under Eq. 9; the journal does not address this. | pp. 306–307 |
| Q10 (|s| threshold torus vs cylinder) | **Only bears on it.** s → 0 gives the cylinder with axis n × a; no threshold, no numerical test of the near-cylinder torus. | p. 309 |
| Q7 (cone/cylinder disambiguation on narrow patches) | **Only bears on it.** The faithful parametrisation connects cone and cylinder smoothly (Eq. 37 → Eq. 23 as ⟨n,a⟩ → 0). Section 7.3 tests plane versus cylinder only, not cone versus cylinder. | Eq. 37; Table 3 |
| Q14-adjacent (formulas of Benkő 2002) | **No bearing**; but the journal's printed cone and torus formulas (Eqs. 33–40) were checked against the support script and agree. | Sec. 3.2 above |
| Q6 (model selection with systematic residuals) | **Only bears on it.** Selection by weighted sum of area, error of fit, parameter count and a type preference; "information theoretic criteria that less parameters are required to represent a plane" (p. 313). No statistical test, weights not given. | pp. 304, 313 |
| Q11 (Hyper-fit advantages beyond circles) | Not addressed. | — |

### 14.2 Confirms or contradicts

- **Confirms** the faithful-parametrisation recommendation (Eqs. 12, 23, 37, 38–40) and the transcription in `check_fitting_formulas.py`: the journal's printed forms and the script agree on 300 random points to ≤ 1×10⁻¹⁴.
- **Confirms** the stated robustness to k → 0: Table 3 shows the cylinder fit stable for radius up to 5000 mm at about 1 mm sampling, with errors of 0.002–0.03 mm against 0.28–1.0 mm for the plane on the same data (p. 313).
- Contradicts nothing. The torus sheet selector and the k = 0 start are as in P07, so the reviewer cautions of P07 R6 stay valid: do not evaluate sign(k²/s − k) at k = 0 literally, and let ε follow sign(k) (smooth variant).
- Note the type preference order: Marshall et al. prefer plane, sphere, cylinder, cone, torus (p. 304); Benkő–Várady use plane, cylinder, cone, sphere, torus (P21, p. 514). ReShape's "simplest type within vertex tolerance" should fix one order and state it.

### 14.3 Recommendation change

None to the analytic-fitting recommendation. Small additions:
- Use Eqs. 18–21 as the analytic Jacobian of the sphere fit; use finite differences for the others until their Jacobians are derived by hand and checked.
- Add the Sec. 6.1 axis estimator as a candidate initialiser for cylinder, cone, torus from mesh facet normals, with a robust combination over tuples (open). For CAD tessellations the Gauss-map circle (Benkő–Várady) gives the same axis directly and is probably better conditioned (reviewer interpretation); compare experimentally.
- Do not use this paper's segmentation framework.

### 14.4 Implementable with the current stack?

Yes (NumPy/SciPy `least_squares`). Missing: printed Jacobians for cylinder, cone, torus.

### 14.5 Still needs experimental verification

1. Axis-from-4-lines estimator on facet normals of CAD tessellations (cylinder, cone, torus patches of 1–4 facets across, 5–30 facets along): direction error versus tessellation and versus number of tuples; compare with Gauss-map circle.
2. Near-cylinder torus: error and iteration count for s = 10⁻³ … 10⁻⁹ on vertex data (Q10). The support script (run by the reviewer) already shows the loss: the identity gap of d̃ = d + d²/(2h) grows from 1.3×10⁻¹⁰ at s = 10⁻³ to 1.7×10⁻⁶ at 10⁻⁵, 1.5×10⁻² at 10⁻⁷ and 1.8×10² at 10⁻⁹ (major radius 9.6×10² to 9.6×10⁸).
3. Cone versus cylinder on narrow patches near ⟨n,a⟩ → 0 (Q7).
4. Faithful versus orthogonal-distance final fits on vertex data with chord error.

## Reviewer scripts (working scripts, not kept in the repository)

`chk_marshall.py` (reviewer working scripts, not kept in the repository) (imports the support script read-only via importlib).
