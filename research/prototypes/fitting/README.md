# Fitting prototypes: E4 (degenerate fits), E5 (fillet radius), E6 (constraint acceptance)

Isolated research prototypes for Phase 2 (not production code). Units mm, float64 in memory.
Ground truth is the exact OpenCascade construction (exact surface parameters, exact tessellation
vertices); predictions come from independent fitting code in this directory.

## Layout

| File | Purpose |
|---|---|
| `geom.py` | patch builders (cylinder, cone, sphere cap, torus) via OCC + `occ_utils.tessellate`, exact distance functions, parametric grid sampling |
| `fit.py` | seeds (Pratt, normals/Gauss-map), faithful LM (imports the verified formulas of `docs/research/support/check_fitting_formulas.py` read-only), orthogonal-distance LM, G-AIC / G-MDL, type-selection rules |
| `fillet.py` | fillet builders (plane-plane prism, boss/plate torus), exact sampling, estimators |
| `constraints.py` | constrained fits and acceptance rules |
| `run_e4.py`, `run_e5.py`, `run_e6.py` | experiments (seeded, dev/val/test via `manifest.split_of`) |

Run (repository root, activated env): `python research/prototypes/fitting/run_eN.py`.
Outputs: `benchmarks/manifests/e{4_fitting,5_fillet,6_constraint}_results.json`; large per-case data in
`data/benchmarks/experiments/fitting/`. Runtime: E4 about 11 min, E5 about 14 min, E6 about 20 s.
Tests: `tests/benchmarks/test_fitting_prototypes.py` (about 2 s).

Splits: E4 and E5 hash the base case id (variants and noise draws stay together); E6 hashes the full
case id including the noise seed (a geometry can appear in several splits with different noise draws).
Hyper-parameters tuned on dev only (E4: LM stopping tolerance per method, tolerance tau of the simplest
rule, eps of G-AIC/G-MDL; E5: max-ball ratio filter and tangent-line tolerance; E6: operating point of
every rule by Youden index). Test numbers below are from the test split unless stated.

---------------------------------------------------------------------------------------------------

## E4: analytic fitting near degeneracy (Q7, Q10)

**Method.** 53 base cases: cylinder patches R=5/20, sweep 5-90 deg, length 20 mm; cones 0.5-10 deg half
angle (R0=10, sweeps 30/90 deg); tori approaching a cylinder (r=10, R=20 ... 1e6 mm, 20 mm major arc,
minor sweep 60/180 deg); tori approaching a sphere (R/r=0.01-0.5); sphere caps 5-90 deg (R=10/50).
Two samplings: `occ` = kernel tessellation vertices (`occ_utils.tessellate`, 0.005-0.02 mm / 0.05-0.1 rad),
`grid` = 8x8 uniform parametric grid of exact points (FE-node-like). Variants: `near64`, `near32`
(float32-rounded), `far32` (shifted by (3000,-4000,2500) mm, float32), `far64_raw` (far, float64, no
centring or scaling). Rigid random rotation per case. At most 500 points per case (seeded thinning).
456 instances, 10 candidate fits each (5 types x 2 methods).

* (a) faithful LM: Lukacs/Marshall residuals, polar-angle frame rotated so n and a sit on the equator,
  torus sheet selector `eps = sign(k (k - s))` re-evaluated every call, `scipy.optimize.least_squares(method="lm")`.
* (b) orthogonal-distance LM: exact distances, standard parametrisation (cylinder: axis point + tilt + R;
  cone: apex + tilt + half angle; torus: centre + tilt + R + r), NIST-style re-framing restarts.
* Both start from the same seeds: Pratt sphere; cylinder = smallest eigenvector of sum nn^T plus Pratt circle;
  cone = Gauss-map plane fit (axis, sin beta) + tangent-plane apex, and cylinder-seeded cones (beta=1 deg,
  both tapers); torus = cylinder-seeded (s=+-0.05) and sphere-seeded.
* Type selection: (1) simplest type (fewest parameters: plane 3 < sphere 4 < cylinder 5 < cone 6 < torus 7)
  whose max exact vertex distance <= tau; (2) G-AIC `J + 2(dN+m) eps^2`; (3) G-MDL
  `J - (dN+m) eps^2 ln((eps/L)^2)`; J = sum of squared exact distances, d=2, N points, m parameters,
  L = bounding-box diagonal; (4) Gauss-map sin(beta) threshold (Benko-Varady style; cylinder if sin beta < thr).
  The spiral-centre test of Q7 was not implemented.
* Metrics: patch error = max exact distance of the fitted surface from dense exact ground-truth patch points,
  judged with `tier_report` (float32 / max coordinate taken into account); parameter errors; LM function
  evaluations (numerical Jacobian, so nfev counts them); Jacobian condition number.

### Results (all validated on this synthetic set unless noted)

**Fit accuracy (true type, near64):** both methods reach patch error <= 1.1e-14 mm for cylinders (5-90 deg),
cones (0.5-10 deg), sphere caps, and radius/half-angle errors <= 1e-13. float32 near origin: <= 5.7e-7 mm;
float32 far: <= 1.1e-4 mm (the float32 quantisation floor at |x|~4000 mm is 2.4e-4 mm). All five tiers pass
(100 % pass rate, none `not_resolvable`) for cylinders, cones and sphere caps in near64, near32 and far32.

| Case (true type) | Method | Converged | median nfev | median log10 cond |
|---|---|---|---|---|
| cylinder patches (occ near64, 10 cases) | faithful / ODF | 1.00 / 1.00 | 12 / 12 | 2.2 / 2.6 |
| small-angle cones (occ near64, 12 cases) | faithful / ODF | 1.00 / 1.00 | 112 / 3640 | 1.6 / 6.1 |
| tori to cylinder (occ near64) | faithful / ODF | 0.90 / 0.55 | 239 / 23326 | 1.8 / 6.9 |
| tori to sphere (occ near64) | faithful / ODF | 1.00 / 1.00 | 201 / 12123 | 2.9 / 3.1 |

(ODF "converged" = max vertex residual <= 1e-6 mm + 8 eps_mach |x|max, strict; the ODF torus misses it at
large R while still having patch error <= 1.7e-3 mm. The faithful torus failures are the R=1e6 cases, below.)

**Centring and scaling are essential.** Without translating to the centroid and scaling (far64_raw,
|x| ~ 5000 mm, float64), convergence falls to 0-0.58 (faithful) and 0.2-1.0 (ODF), condition numbers reach 1e9-1e12,
and median patch errors reach 0.01-4.9 mm (maximum 7 mm). Centred + scaled far placement in float64 or float32 is as accurate as near
origin (limited only by float32 quantisation).

**Faithful versus ODF.** Same accuracy where both converge; the faithful form needs 30-100x fewer function
evaluations for cones and tori and has condition numbers 1e1.6-1e2.9 against 1e2.6-1e6.9 for ODF. In the
cylinder limit of the torus the ODF major radius diverges (curvature error 1e12 in `grid:near64` for R >= 1e4 mm and for one case at R=3000 mm),
the faithful curvature `s` stays accurate (error <= 1.7e-7 mm^-1 up to R=1e5 mm).

**Aliasing of cylinder, sphere and torus on coarse CAD vertex sets (new finding).** The kernel
tessellation of a cylinder face has vertices only on its two boundary arcs (no interior rows). Such points lie
exactly on a sphere (and torus), so sphere/cylinder/torus all fit with 1e-14 residual. With `occ` vertices only,
every cylinder patch is typed as sphere by the simplest rule and by G-AIC/G-MDL (type accuracy 0.00-0.13 on
`cyl_patch`); with interior rows (`grid`) the cylinder is chosen in 30/30 cases. Vertices alone cannot
disambiguate; facet normals or interior samples are required (the facet-consistency check of 02 section 9.3 or
a normal-residual term). This changes any design that fits types to vertices only.

**Type selection (test split, 33 instances per sampling, raw placement excluded).**

| Sampling | Rule (tuned on dev) | hp | faithful: accuracy / within 0.01 mm | ODF: accuracy / within 0.01 mm |
|---|---|---|---|---|
| occ | simplest within tau | 3e-4 | 0.91 / 0.91 | 0.91 / 0.91 |
| occ | G-AIC | eps 1e-4 | 0.91 / 0.91 | 0.91 / 0.91 |
| occ | G-MDL | eps 3e-5 | 0.91 / 0.91 | 0.91 / 0.91 |
| grid | simplest within tau | 3e-4 | 1.00 / 1.00 | 1.00 / 1.00 |
| grid | G-AIC | eps 3e-4 | 1.00 / 1.00 | 1.00 / 1.00 |
| grid | G-MDL | eps 1e-4 / 3e-5 | 1.00 / 1.00 | 1.00 / 1.00 |
| grid | simplest, tau = 0.010 (engineering tier, not tuned) | 1e-2 | 0.73 / 1.00 | 0.73 / 1.00 |

With the engineering tolerance as tau the simplest rule picks a simpler type than the generator in 27 % of
cases but always within 0.01 mm of the true surface: "wrong" label, harmless geometry. The three rules agree
to within one case; none is better than the others on this noise-free data (eps was only varied from 3e-5 to 3e-2).

**Q7 (cone versus cylinder, narrow patches; as far as the data allow).** All cone instances (12 base cases x 3 non-raw variants per sampling; half angles 0.5-10 deg, 30/90 deg sweep, 20 mm length) are typed as cones by all rules and both methods
(float32 far included), and the half angle is recovered to 1e-14 deg (exact) and 9e-4 deg (float32 far).
The best-fit cylinder deviates by 1.7e-3 mm (0.5 deg, 30 deg sweep) to 0.33 mm (10 deg, 90 deg): the cylinder is
inside the engineering tier (0.01 mm) for half angles up to about 2 deg at 30 deg sweep and 20 mm length, so
a tolerance-aware "simplest" rule legitimately returns a cylinder there. The Gauss-map sin(beta) threshold works
for thresholds <= 3e-3 (beta ~ 0.17 deg; 100 % on the 17 dev and 3 test cylinder/cone base cases of near64, both samplings) and fails at 0.01 on the 0.5 deg cone (test 67 %).
The faithful parametrisation converged from the Gauss-map or cylinder-seeded start in every cone case with
about 100 evaluations; ODF needed 2000-6000. Conclusion: on exact data the faithful parametrisation links cone and
cylinder smoothly and no half-angle threshold is needed; the type decision is a tolerance decision.

**Q10 (torus versus cylinder; r=10 mm, 20 mm arc).** Best-fit cylinder deviation: 3.3e-1 mm (R=100),
2.8e-2 (1e3), 9.5e-3 (3e3), 2.9e-3 (1e4), 9.5e-4 (3e4), 2.8e-4 (1e5), 2.8e-5 (1e6). This follows
`dev ~ L^2 s / 16` (s = 1/R, L = arc length; measured 9.3e-3 at R=3000 against 8.3e-3). A torus is justified only when
`s > 16 tau / L^2`: for L=20 mm, tau 0.01 mm gives s > 4e-4 mm^-1 (R < 2500 mm). The faithful torus is accurate
(patch error <= 5.2e-6 mm) down to s = 1e-5 mm^-1 (R=1e5 mm), then diverges at 1e-6 (patch error 20 mm), as the singular
limit predicted in 02 section 2.4; there the cylinder is correct anyway. The rule "test the cylinder first, accept the torus
only when s exceeds 16 tau / L^2, or when s exceeds ~1e-5 / (data scale)" is therefore consistent with the data.
Selection accuracy on tori-to-cylinder cases: 0.83-0.93 (labels), 0.98 within 0.01 mm. Torus approaching a sphere
(R/r 0.01-0.5): label accuracy 1.00 (all splits).

**Provisional.** Everything here uses exact or float32-rounded vertices without noise, one patch length (20 mm),
and a small set of cases (type-selection test split: 33 per sampling). Hyper-parameters (tau, eps) are
tuned on dev and are not general; behaviour under real noise (E4 has none beyond float32) is untested.
The numeric Jacobian cost comparison depends on the SciPy `lm` implementation.

---------------------------------------------------------------------------------------------------

## E5: fillet radius from 1-4 facets (Q8)

**Method.** Plane-plane fillets of a prism (interior angle phi = 60, 90, 120, 150, 170, 210, 270 deg; R = 0.5,
1, 2, 3, 5 mm) and boss/plate torus fillets (boss radius 10 mm, R as above). The kernel tessellator never produced
fewer than 3 facets across a fillet (tested: 90 deg fillet gives 3 facets at ang=1.6 rad, 4 at 0.8), so 1-4
facet fillets are sampled by exact evaluation of the OCC fillet face at uniform parameters (vertices on the exact
surface); 27 `occ_native` cases use `occ_utils.tessellate` (3-7 facets). Variants: exact, float32, Gaussian vertex
noise sigma = 0.002 and 0.010 mm (2 seeds; noise is shared by coincident vertices). Primaries are fitted from the
vertices of the adjacent faces (SVD planes, ODF cylinder for the boss); "exact" primaries come from OCC.
1122 estimates.

Estimators: `maxball` (Kos 2000 plane-plane quadratic, larger root, filter 1/10 <= d1/d2 <= 10; plane-cylinder: per-vertex
Newton on the four conditions d1=d2=|c-b|=R and coplanarity), `maxball_unfiltered` (all vertices), `tangent_line`
(vertices with d_i <= tol on one primary give R = d_other / (1 - cos t); needs the boundary vertices of the
fillet face), `eq6` (Mesh2Brep Eq. 6 with alpha = t/2, t = turning angle between the fitted planes; epsilon = mean
distance from 25 sample points of the sharp edge to the local mesh), `circle_axis` (Pratt circle of vertices
projected along n1 x n2), `cylinder_free` (ODF cylinder), `meridian` (Pratt circle in the (rho, z) half plane about the
boss axis). Tuned on dev: ratio filter 10, tangent tolerance 0.008 mm.

### Results (exact vertices; absolute radius error in mm; test split)

| Facets across | max-ball (fitted / exact primaries) | circle, free cylinder | Eq. 6 | tangent line |
|---|---|---|---|---|
| 1 | no admissible vertex (availability 0 %) | not determined (2 distinct section points) | median +71 % (90 deg: exactly 1+cos 45 deg) | 9e-16 median, but p90 0.13 mm (tolerance 0.008 mm accepts nearby interior vertices) |
| 2 | 2e-15 / 2e-15 | 2e-14 / 1e-15 | 4e-15 (apex vertex exists) | 1e-16 median, p90 0.11 |
| 3 | 2e-15 / 3e-15 | 8e-15 / 2e-16 | median +8.2 % (chord sag) | p90 0.14 |
| 4 | 9e-16 / 2e-15 | 6e-15 / 9e-16 | 7e-16 | p90 0.26 |

Boss/plate (torus) fillets: max-ball with fitted plane and cylinder and meridian circle are exact (<= 2e-9 mm) for n >= 2;
n = 1 gives no max-ball estimate and a meridian fit that is wrong by 0.47-0.58 mm under noise.
Float32 rounding adds <= 6.5e-7 mm for n >= 2 for every estimator (all pass every tier).

Noise, median absolute radius error in mm (test split; `maxball_fit` / `tangent_line_fit` / `eq6` / `circle_axis`):

| sigma | n=1 | n=2 | n=3 | n=4 |
|---|---|---|---|---|
| 0.002 | n/a (0.17 avail.) / 3.1e-3 / 1.4 / 0.99 | 5.7e-3 / 2.5e-3 / 5.7e-3 / 5.7e-3 | 6.3e-3 / 1.8e-3 / 0.12 / 3.7e-3 | 6.5e-3 / 1.9e-3 / 8.1e-3 / 8.3e-3 |
| 0.010 | n/a (0.25 avail.) / 1.1e-2 / 1.2 / 1.3 | 4.3e-2 / 5.9e-3 / 4.3e-2 / 3.0e-2 | 3.1e-2 / 1.8e-2 / 0.16 / 3.6e-2 | 3.7e-2 / 7.5e-3 / 2.2e-2 / 3.6e-2 |

The tangent-line error scales like sigma / (1 - cos t): at sigma = 0.010 mm and 1 facet the median error is 0.003 mm (phi 60),
0.005 (90), 0.015 (120), 0.029 (150) and 0.45 mm (170).

**What is recoverable for a 1-facet fillet (validated on exact vertices):** the per-vertex maximum ball of
Kos (filtered) has no vertex to work on; Eq. 6 is biased by a factor 1 + cos(t/2) (+71 % at 90 deg turning angle, +50 % at 120 deg, +97 % at 30 deg; the factor is exact for the chord of the single facet) because
the mesh chord replaces the arc; circle and cylinder fits are undetermined. The radius is recoverable only from the
tangent-contact geometry, R = d / (1 - cos t), using the two boundary vertices of the fillet face that lie on the neighbouring planes;
it is exact for exact data and has noise sensitivity sigma/(1 - cos t), so at 0.01 mm noise it stays below 0.015 mm for turning angles of 60 deg and more, reaches 0.03 mm at 30 deg and 0.45 mm at 10 deg. The unfiltered max-ball on boundary vertices reduces to the same relation (double root) and is exact on
exact data (error 1e-8 from sqrt of rounding), but not robust to noise.
For n >= 2 all estimators except Eq. 6 (n odd) are exact on exact vertices, so the choice among them is about noise: the tangent-line estimator is the most noise-robust
(2-7x smaller median error than max-ball or the circle fit at both noise levels, 1.8e-3 to 2.5e-3 mm at sigma 0.002), Eq. 6 is as noisy as max-ball for n = 2, 4.

**Provisional.** The vertex-noise model (independent Gaussian) is an assumption; the exact-sampling generator is not the kernel tessellator;
the tangent-line estimator uses the known set of fillet boundary vertices (a real pipeline must find the fillet segment first);
only constant-radius, convex/concave plane-plane and one concave boss geometry were tested; tuning grids were small.

---------------------------------------------------------------------------------------------------

## E6: constraint acceptance (Q12)

**Method.** Pairs of surfaces with exact vertices (CAD tessellation; square plane faces with a hole, cylinder patches of 120 deg):
perpendicular planes (90 deg + delta, delta 0-1 deg, face edge 10-80 mm), coaxial cylinders (axis offset 0-0.5 mm, radii 5-30 mm),
equal radii (difference 0-0.5 mm, radii 5-30 mm, skew axes). delta=0 / offset 0 / difference 0 are the true regularities. Vertex noise sigma = 0, 0.002, 0.010 mm
(6 seeds). 1430 cases. Primaries are fitted independently (free fit) and with the constraint imposed (joint LM, 1, 4 and 1 degrees of freedom).

Rules: **fixed** = accept iff the deviation (angle in degrees, lengths in mm; coaxial needs offset and angle) <= t, t in 0.01-3
(Langbein / Kovacs / Mesh2Brep style). **Statistical** with dJ = J_constrained - J_free, q constraint DOF,
sigma_hat = sqrt(J_free / (n - n_free_params)) floored at the float32 achievability floor (6e-6 mm), chi2_q the 0.95 quantile:
S1: `dJ / sigma_hat^2 <= chi2_q` (significance only); S2: max per-vertex shift <= tau (harm bound only);
**S3 (ReShape policy): `dJ / (sigma_hat^2 + (tau/3)^2) <= chi2_q` and max per-vertex shift <= tau**.
Operating points (t, alpha or tau) were chosen on dev by maximising TPR - FPR pooled over kinds and noise levels.
Two labelings: *design* (true regularities should be accepted, every planted deviation rejected) and *material* (a planted deviation whose exact enforcement would move a
vertex by <= 0.010 mm counts as acceptable; larger ones must be rejected). "Erased" = max vertex shift imposed by a falsely accepted constraint.

### Results (test split)

| Label | Rule (dev-chosen) | noise-free TPR / FPR | noisy TPR / FPR | largest erased difference of accepted false cases |
|---|---|---|---|---|
| design | fixed t = 0.02 | 1.00 / 0.103 (n 2 / 29) | 0.944 / 0.151 (36 / 219) | 0.0042 mm |
| design | S1 alpha = 0.05 | 1.00 / 0.000 | 1.000 / 0.096 | 0.0065 mm |
| design | S2 tau = 0.01 | 1.00 / 0.138 | 1.000 / 0.329 | 0.0104 mm |
| design | S3 tau = 0.01 | 1.00 / 0.000 | 1.000 / 0.110 | 0.0065 mm |
| material 0.01 | fixed t = 0.05 | 1.00 / 0.000 (6 / 25) | 0.915 / 0.094 (106 / 149) | 0.0210 mm |
| material 0.01 | S1 | 0.33 / 0.000 | 0.783 / 0.047 | 0.0153 mm |
| material 0.01 | S2 tau = 0.01 | 1.00 / 0.000 | 0.991 / 0.020 | 0.0104 mm |
| material 0.01 | S3 tau = 0.075 | 1.00 / 0.000 | 0.981 / 0.020 | 0.0104 mm |

The fixed angle or length threshold ignores face size and noise. At the dev-chosen t = 0.02 deg a true 90 deg constraint on a 10 mm face with
sigma = 0.010 mm noise is accepted in 0 % of draws (20 mm: 83 %, 30 mm and up: 100 %), and a 0.05 deg planted deviation on
a 10-20 mm face is accepted in 17 % of noisy draws although its exact enforcement moves vertices by only 0.002-0.004 mm. S3 accepts the true constraint in
all noisy draws at tau = 0.01 and rejects every noise-free planted deviation, at the price that deviations below the noise are indistinguishable (FPR 0.11 under noise,
unavoidable). Under the material label S3 and S2 cut false acceptances from 0.094 to 0.020 and the largest erased difference from 0.021 to 0.010 mm.

**Q12 as far as the data allow (validated on this synthetic set):** the statistical acceptance test (S3) prevents erasing
differences larger than its tau (it bounds the erased difference by tau up to noise: observed 0.0104 mm at tau 0.01), rejects every
planted difference in noise-free data, and accepts true regularities under noise independent of face size, whereas the
fixed threshold both falsely accepts real differences on small faces and falsely rejects true regularities on small noisy faces. The significance-only form S1 is
too strict when the achievability floor is tiny (true 'material' regularities rejected, TPR 0.33 noise-free) and
needs the tolerance term. The shift clause (S2) carries much of the benefit; the chi-square clause matters for the design label.

**Provisional.** Only three constraint types, isotropic Gaussian noise (a real mesh has facet-chord and systematic errors), and
a small number of true-regularity cases in the test split (2 noise-free, 36 noisy). The conventions `tau/3` and alpha = 0.05 are not tuned.
Statistical independence of the vertex residuals (assumed by the chi-square) is not checked for float32-quantised meshes.
No priority or DOF selection (Langbein, Benko) was run: each constraint is tested in isolation.
