# 05 — Analytic surface fitting and geometric constraints

Scope: estimating the parameters of planes, spheres, cylinders, cones, tori and swept
surfaces from a segmented region, and enforcing (or deliberately not enforcing)
relations between surfaces. Formulas are in
[02_mathematical_foundations.md](02_mathematical_foundations.md); recognition, which
decides *which* type to fit, is in [04](04_segmentation_and_recognition.md).

Sources: [L2](literature_notes/L2_recognition_fitting_constraints.md); local papers
P03, P07, P08, P09; ReShape experiments in [support/](support/).

## 1. Algebraic versus geometric fitting

| Approach | Objective | Strengths | Weaknesses |
|---|---|---|---|
| algebraic, Kåsa normalisation | $\sum f(\mathbf c,\mathbf x_i)^2$ with the leading coefficient fixed | closed form | pulled to small radii; bias diverges as the arc shrinks [AlSharadqahChernov2009, via L2] |
| algebraic, Pratt | normalisation $B^2+C^2-4AD=1$; lines and planes are regular members | closed form (generalised eigenvector), similarity invariant | essential radius bias $2\sigma^2/R$ for circles |
| algebraic, Taubin | normalise by the mean squared gradient | closed form, first-order distance approximation [Taubin1991] | bias $\sigma^2/R$ |
| algebraic, Hyper | $N=2T-P$ | **zero essential bias**; lowest MSE in Al-Sharadqah and Chernov's circle experiment, below the geometric fit | shown for circles only |
| geometric (orthogonal distance) | $\sum d_i^2$ with the true distance | the engineering quantity; metrology reference [Shakarji1998] | nonlinear, needs initial values; bias $\sigma^2/(2R)$ for circles |
| faithful | $\sum\tilde d_i^2$, same zero set and first derivatives as $d$ | degrades gracefully to simpler types [Lukacs1998, P07] | approximation error $d^2/(2h)$ off the surface |

Biases from [AlSharadqahChernov2009, via L2], for circles. **Relevance to ReShape:**
these biases are second order in the noise $\sigma$. For CAD exports the vertex noise is
float32 rounding, so all methods agree to rounding level once the type is right; the
differences matter for scans and for deformed parts where the residual is real.

Two facts drive the design:

1. **General quadric fits lose the surface type.** A noisy sphere patch was best fitted
   by a hyperboloid of two sheets, and general quadric fitting almost never returns
   cylinders, cones or rotational types [AndrewsSequin2014; Birdal2020, via L2]. CAD
   reconstruction needs **type-specific** fits.
2. **There is no linear method for right cylinders and cones from positions alone**
   [Lukacs1998, P07; AndrewsSequin2014]. With normals, a two-step method works:
   find the axis, apex or rotation from a kinematic fit, then a reduced algebraic fit in
   a canonical frame [AndrewsSequin2014, via L2].

## 2. Fitting pipeline per region

| Step | Plane | Sphere | Cylinder | Cone | Torus |
|---|---|---|---|---|---|
| samples | area-weighted vertices (02 §9.2) | same | same | same | same |
| axis / centre initialisation | — | Pratt (02 §2.5): global optimum of the faithful objective | axis from facet normals ($\sum\mathbf n\mathbf n^T$ null vector, or line-element analysis) | apex from tangent planes; axis from a plane fit to the normals [Benko2001; AndrewsSequin2014] | axis from the rotational field; meridian circle fit [Lukacs1998; Raffo2022] |
| reduced direct fit | SVD (exact orthogonal fit) [Shakarji1998] | — | Hyper or Pratt circle fit in the plane perpendicular to the axis | 2D line fit in the meridian plane | circle fit of the meridian section |
| refinement | — | — | faithful Eq. 18 or ODF | faithful Eq. 27 or ODF | faithful Eqs. 28–29 or ODF |

Refinement uses Levenberg–Marquardt or a trust-region method
(`scipy.optimize.least_squares`, `method="lm"` or `"trf"`) with analytic Jacobians where
available, the data translated to a base point and scaled to unit size. The NIST
reference algorithms parametrise the axis by unnormalised direction numbers, normalise
after each step, reset the axis point to the one closest to the origin, use Nash's
damping and restart the cylinder and cone searches once from the converged solution
[Shakarji1998, via L2]. Use exact distances for all reported deviations.

### 2.1 Faithful or orthogonal-distance refinement?

The two agree to first order near the solution. The faithful curvature
parametrisation is preferred for **near-degenerate** regions, because flattening is an
interior limit ($k\to0$) rather than a divergence of radius and axis position
[Lukacs1998; Marshall2001, via L2]. The orthogonal-distance form with Shakarji's
distance functions is simpler and is the metrology reference. ReShape's provisional
choice: faithful parametrisation for the sphere, cylinder and cone hypothesis tests
(where degeneracy matters most), exact orthogonal distance for the final parameters and
all reports. The torus hypothesis is tested only after the cylinder, because the
faithful torus is singular in the cylinder limit ([02 §2.4](02_mathematical_foundations.md)).

### 2.2 Conditioning problems documented in the literature

- Cylinders and cones sampled over a small patch were the hardest cases for commercial
  CMM software [Shakarji1998, via L2].
- Cones and tori were the hardest classes in SHREC 2022, with near-zero half-angle cones
  as outliers [Romanengo2022SHREC, via L2].
- Axis estimates degrade on narrow meridian strips [Pottmann2004, via L2].
- PCA of the points gives the wrong axis for an obliquely cut cylinder [Eberly2024, via
  L2]; PCA-based cylinder fits on quarter cylinders with outliers returned a radius of
  3.63 m for a true 1 m [Nurunnabi2017, via L2].
- Eberly's widely copied cylinder fit uses a Kåsa-type error and inherits its short-arc
  bias; the geomfitty library has no cone fit [L2 §6, item 10]. Library fits must be
  validated on partial arcs before adoption.

On CAD exports the vertices are exact, so these problems appear as *ill-conditioning*
rather than as noise amplification: a 90° fillet strip fitted from 16 exact vertices
recovered its radius to $3\times10^{-8}$
([support/fit_sampling_report.md](support/fit_sampling_report.md)). The conditioning of
each fit (Jacobian condition number, or the eigenvalue gaps of the recognition matrix)
must be reported and used in type selection.

## 3. Robust estimation

For clean CAD and FEA meshes, "outliers" are mostly vertices from a neighbouring face
leaking in at region boundaries, sliver vertices, or locally deformed zones [L2 §2.5].
Recommended: a bounded-influence loss (`soft_l1` or `huber` in
`scipy.optimize.least_squares`) with its scale tied to $\tau_v$, plus re-assignment of
boundary vertices after the fit. RANSAC variants (MSAC, MLESAC, LO-RANSAC, USAC)
[TorrZisserman2000; Chum2003; Raguram2013, via L2] are needed only for scans or when the
segmentation is unreliable.

## 4. Swept surfaces and profiles

After recognition (04 §3.2) gives an extrusion direction or a rotation axis, project the
region's vertices into the sweep plane, or rotate them into a meridian plane, and fit
the profile:

1. Order the projected points with the mesh connectivity (the guiding polygon of
   [Benko2001, P03]); a thick projected point set reflects both noise and axis error
   [BenkoVarady2002, via L2].
2. Segment the profile into lines and arcs (Pratt form; arcs with very large radius
   become lines).
3. Fit all elements **simultaneously** under tangency constraints between smooth
   neighbours ([02 §4](02_mathematical_foundations.md)); sequential fitting accumulates
   error and can contradict itself on a closed profile [Benko2001].
4. Fall back to a 2D B-spline profile (`Geom2dAPI_PointsToBSpline`) when no line-arc
   chain fits within tolerance.
5. Build `Geom_SurfaceOfLinearExtrusion` or `Geom_SurfaceOfRevolution`, or, for Design
   Intent, keep the profile as a sketch for a prism or revolve feature
   ([08](08_parametric_feature_reconstruction.md)).

Profile vertices (where line meets arc) are the smooth edges of the swept face; they come
from the profile, never from surface intersection ([Benko2001]; see 07).

## 5. Geometric constraints and regularisation

### 5.1 Formulations

| Formulation | Mechanism | Handles redundant / conflicting constraints | Source |
|---|---|---|---|
| sequential elimination | linearise constraints, eliminate in priority order; skip redundant rows, drop and report contradictory ones | yes, but the result depends on the order (four orders gave four outcomes in a worked example) | [Benko2002, P09; BenkoVarady2002] |
| penalty with increasing weights | $\mathbf p^TH\mathbf p+\sum\lambda_kC_k(\mathbf p)^2$, $\lambda_k$ increased gradually | implicitly; Hessian ill-conditioned for large $\lambda$ | [Werghi2002; Fisher2004, via L2] |
| staged hard constraints on relation graphs | detect relations with thresholds, reduce the graph (merge parallel nodes, limit orthogonal cliques, spanning forests for equalities), solve with an interior-point method | yes, by graph reduction | [Li2011, P08] |
| detection and greedy selection (beautification) | cluster directions, axes and scalar values with automatically found tolerances; rank by accuracy, merit and frequency; add greedily while a degrees-of-freedom solvability test passes | yes | [Langbein2004SMI, via L2] |
| integrated detection and enforcement for mesh-based reverse engineering | detect with a hard gate $\lvert c(\mathbf x)\rvert<\varepsilon$ on the initial fit, enforce by Benkő's sequential elimination, plus best-aligned frame (Gauss map), grid snapping and symmetry planes; no residual or DOF test; average deviation rose 0.996 → 1.046 → 1.132 as constraints were added, called negligible without a criterion | yes | [Kovacs2015, P17] |
| Lagrange multipliers / SQP | standard | poorly with dependent constraints [Benko2002] | SciPy `minimize` with `NonlinearConstraint` |

### 5.2 Evidence on benefit and harm

- **Benefit with noisy data:** a cylinder of true radius 60 mm fitted as an elliptic
  cylinder with radii 33–46 mm without constraints, and as 59.54 mm with seven relation
  constraints [Fisher2004, via L2].
- **Harm:** GlobFit erased a real 0.1 mm difference (6.4 mm became 6.3 mm), and some
  entries converged to equal but wrong lengths [Li2011, P08 review]. Beautification
  recovers major regularities (global symmetry, dominant orthogonal systems) robustly,
  but minor regularities (special angles between two faces) are often ambiguous and do
  not always represent the design; on four models 25–287 regularities were detected and
  14–45 selected [Langbein2004SMI, via L2]. A near-90° angle may be a deliberate draft
  [Varady1997, P04].
- **No acceptance test in the classical methods:** Benkő et al. accept a constraint
  without checking how much it worsens the fit [Benko2002, P09 review].
- **No study** measures how constraint enforcement distorts worn or deformed parts;
  Langbein et al. list wear among the inaccuracies that beautification removes, which is
  the opposite of what As-Is reconstruction needs [L2 §2.6].

### 5.3 ReShape policy (provisional)

**Statistical acceptance per constraint** [L2 §2.6, own proposal; adopted]: accept a
candidate constraint only if the increase in residual it causes,
$J_{\text{constrained}}-J_{\text{free}}$, and the maximum per-vertex change it causes,
are both within the tolerance model ([02 §9](02_mathematical_foundations.md)).
Contradictions are reported, never silently resolved.

| Relation | Design Intent | As-Is |
|---|---|---|
| surface type (plane, cylinder, …) | enforced when accepted by 04 §5 | accepted only if the free fit reproduces the deformed geometry within $\tau_{\text{rec}}$ ([02 §9.5](02_mathematical_foundations.md)); parameters never snapped to nominal values |
| tangency at smooth edges | enforced (needed for valid smooth edges) | enforced only where the faces are still analytic and the residual allows |
| parallel, perpendicular, coaxial, concentric, coplanar | enforced if accepted | **detected and reported, not enforced** |
| equal radii, equal lengths, symmetry, patterns | enforced if accepted | reported |
| snapping to preferred values (round numbers, standard sizes) | optional, user controlled | never |

Detection follows Langbein (clustering with consistent tolerances, priority by accuracy
and frequency); enforcement uses sequential elimination (P09) for its handling of
redundancy and contradiction, with the acceptance test added. The detected relations are
also the geometric constraints handed to the CAD adapters
([08](08_parametric_feature_reconstruction.md)).

## 6. Validation pattern (from metrology)

The NIST Algorithm Testing System combines a data generator with form-error models,
reference orthogonal-distance algorithms and a comparator, and supported the ASME
B89.4.10 software evaluation standard; solutions are checked by $\nabla J=0$
[Shakarji1998, via L2]. Forbes treats parameter uncertainty under structured coordinate
uncertainty [Forbes2006, via L2]. ReShape adopts the pattern: synthetic surfaces with
known parameters, tessellated with controlled chord and angle tolerances (including
narrow arcs, small cone angles and partial tori), a gradient check at the optimum,
parameter comparison with ground truth, and a cross-check of each fitted face against
OpenCascade's `ShapeAnalysis_CanonicalRecognition`
([12](12_benchmark_and_validation_strategy.md)).

## 7. Recommendations

### 7.1 Initial implementation

1. Area-weighted vertex samples per region; data centred at a base point and scaled to
   unit size.
2. Initial values from facet normals (kinematic or Gauss-map analysis) and reduced direct
   fits (Pratt / Hyper circles and spheres, SVD planes).
3. Faithful-parametrisation hypothesis fits (P07) with the pitfalls of 02 §2.4 handled;
   exact orthogonal-distance refinement for the accepted type.
4. Bounded-influence loss scaled by $\tau_v$; reassign boundary vertices and refit once.
5. Swept surfaces through constrained line-arc profiles; 2D B-spline fallback.
6. Constraints by Langbein-style detection, P09 elimination, and the acceptance test of
   Section 5.3; mode-dependent enforcement.

### 7.2 Alternatives

- Penalty method with increasing weights [Werghi2002] as a simpler constrained solver.
- SLSQP or `trust-constr` for small constraint sets.
- GlobFit-style staged relation graphs [Li2011] for planar-dominated parts.

### 7.3 Future improvements

- Parameter covariance from the Jacobian, extended to structured uncertainty
  [Forbes2006], to set acceptance thresholds per face.
- HEIV or iterated maximum-likelihood fits [AndrewsSequin2013].
- A global (non-greedy) constraint selection with a statistical criterion; none exists in
  the reviewed literature [L2 §6, item 7].

### 7.1 Phase 1B additions

- Constraint selection order: ReShape's statistical acceptance test first, then
  Langbein's degrees-of-freedom test as a consistency filter, enforcement by Benkő's
  sequential elimination. None of Langbein 2004, Kovács 2015 or Mesh2Brep has a residual
  test, and their examples show over-regularisation [P16, P17, P22].
- Catalogue additions from Mesh2Brep: plane–cylinder tangency with an offset term,
  common intersection point through an auxiliary point, collinearity [P22]. Kovács'
  best-aligned frame (Gauss-map clustering) is optional for Design Intent [P17].
- Faithful fitting: the journal version confirms the formulas (agreement with the support
  script to $10^{-14}$) and adds an axis-from-normals initialiser (Eqs. 41–44, one
  spurious root) and the sphere Jacobian (Eqs. 18–21) [Marshall2001, P20].

## 8. Open questions

1. Which disambiguation of the cone/cylinder degeneracy works best on narrow patches.
2. Whether Hyper-type bias advantages carry over from circles to cylinders, cones and
   tori in 3D [L2 §6, item 1]; relevant to scans and deformed parts only.
3. A principled, order-independent constraint selection.
4. Quantified distortion of real deformation by constraint enforcement: no published
   study; ReShape's deformation-preservation experiment (02 §9.5, corrected in Phase 1B) is a first step.
