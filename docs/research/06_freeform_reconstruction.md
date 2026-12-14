# 06 — Freeform surface reconstruction

Scope: representing regions that no analytic surface explains, as B-spline (NURBS)
faces. Under Design Intent these are the genuinely sculpted faces. Under the As-Is intent they
include every face whose deformation exceeds the analytic acceptance bound
([02 §9.5](02_mathematical_foundations.md)), so freeform fitting carries a large share of
the deformed-geometry workload.

Sources: [L3](literature_notes/L3_freeform_reconstruction.md) (61 verified
publications); local paper P10 (Eck & Hoppe); ReShape capability probe
([support/stack_capability_report.md](support/stack_capability_report.md)).

## 1. The core problem

A tensor-product B-spline surface $S(u,v)=\sum_i\sum_jN_{i,p}(u)M_{j,q}(v)\mathbf P_{ij}$ is
linear in its control points. With parameters $(u_k,v_k)$ assigned to the data points and
fixed knots, fitting is a sparse linear least-squares problem with collocation rows
$N_i(u_k)M_j(v_k)$, each with $(p+1)(q+1)$ non-zeros, usually regularised by a quadratic
fairness term such as the simplified thin-plate energy
$\iint(\mathbf x_{uu}^2+2\mathbf x_{uv}^2+\mathbf x_{vv}^2)\,du\,dv$ [Pottmann2003;
Greiner1994; Eck1996, via L3 and P10]. Greco et al. give the full normal equations with
control-net, membrane and bending terms [Greco2018, via L3].

**Conditioning.** Without regularisation the normal matrix is singular whenever a basis
function has no data in its support (holes, extension beyond the data, refinement ahead
of the data density); one published example had rank 12,628 for a $20{,}790\times20{,}790$
matrix [LinCaoZhang2018, via L3]. A positive-definite fairness term removes the
singularity; iterative solvers (LSQR/LSMR, or LSPIA, which converges to a pseudo-inverse
solution even when the matrix is singular) avoid forming it [LinCaoZhang2018, via L3].

**Smoothing weight.** No source gives a rule for noise-free, faceted data. Greco et al.
chose weights by trial and error with a continuation scheme (global multiplier decreased
from $10^3$ to 1) [Greco2018]; FITPACK's smoothing budget assumes random noise of known
variance [Dierckx1981; SciPyBisplrep]; Eck and Hoppe use a small constant $\lambda$ of 0.05
or 0.1 for data scaled into a unit cube [Eck1996, P10]. This is an open question for
ReShape (Section 9).

## 2. Parameter correction

| Method | Error term | Convergence | Evidence |
|---|---|---|---|
| point distance minimisation (alternating fit and projection, Hoschek-type correction) | $\lVert\mathbf P(t_k)-\mathbf X_k\rVert^2$ | linear; can stall in poor minima | ~400 iterations against ~50 for SDM on 1,630 noisy points (curves) [Wang2006, via L3] |
| tangent distance minimisation | $((\mathbf P-\mathbf X)\cdot\mathbf N)^2$ | Gauss–Newton; fast for small residuals, unstable near high curvature without damping | [Wang2006] |
| squared distance minimisation | curvature-based quadratic approximant of the squared distance | quasi-Newton, stable | [Wang2006; Pottmann2003] |
| joint optimisation of control points and parameters | full objective, L-BFGS | no linear system, no projection per iteration; 1.02 s against 9.28 s for SDM on 2,500 points | curves only [Zheng2012, via L3] |
| parameterisation-free active surfaces | squared-distance field of the target | one linear solve per step; needs an initial surface of the right topology | [Pottmann2003, via L3] |

Foot-point projection dominates the cost (over 95 % of an iteration in [Wang2006]). In the
ReShape stack, `GeomAPI_ProjectPointOnSurf` costs about 180–215 µs per point
[probe], so a projection pass over $10^5$ points would take about 20 s; projection inside
the fitting loop must be a vectorised Newton iteration in NumPy, warm-started from the
previous parameters.

Surface evidence is thinner than curve evidence: the PD/TD/SD comparison for surfaces
[BoLingWang2012] could not be read in full. Giannelli et al. show that parameter
correction inside adaptive THB fitting cut degrees of freedom by about 70 % at equal
tolerance (8,164 → 2,314), raised the maximum error from $2.1\times10^{-5}$ to
$4.0\times10^{-5}$ m (still within their stopping rule), and folded the surface when
applied to a too-coarse initial fit [Giannelli2023, via L3].

## 3. Parametrising a mesh region

For a disk-like region, a convex-combination (Tutte-type) map with the boundary fixed on a
convex polygon is **bijective whenever the weights are positive** [FloaterHormann2005,
Thm. 7, via L3]. Weight choices:

| Weights | Property |
|---|---|
| uniform | simplest; does not reproduce planar meshes |
| cotangent (discrete harmonic) | one-to-one only if opposite angles sum below π; can flip on obtuse triangles |
| Floater's shape-preserving, mean-value | positive, reproduce planar meshes, robust with long thin triangles [Floater1997; Floater2003] |

Eck and Hoppe use harmonic maps [Eck1996, P10]. For ReShape's anisotropic CAD and FE
meshes, **mean-value or shape-preserving weights** are the default. Boundary vertices are
distributed by chord length along each side; a convex fixed boundary distorts strongly on
non-convex regions, and LSCM's injectivity is disputed between its own abstract and the
survey [L3 §6, item 1], so it is not the default.

Non-four-sided regions: either map to a convex polygon, fit an **untrimmed patch that
extends beyond the region** (the extension is controlled only by the fairness term), and
trim it with the fitted boundary curves; or project onto a planar or Coons base surface
when the region is near-planar or near-four-sided [Greco2018, via L3]. The first matches
how CAD models represent freeform faces: one trimmed face per segmented region.

## 4. Knots, size and stopping

- Averaging knot placement follows the parameter distribution; dominant-point placement
  gave 69 % less deviation at equal control-point count on a 251-point curve
  [ParkLee2006, via L3]; sparse optimisation reportedly recovers a true knot vector
  [Kang2015, abstract].
- Adaptive refinement: mark spans or cells containing points with error at or above
  tolerance, refine, refit, repeat [Kiss2014 via Giannelli2023; Eck1996, P10].
- **Two-sided stopping rule** [L3 §2.4]: the maximum point-to-surface distance at the data
  *and* the maximum surface-to-mesh distance at samples of the surface inside the region
  must be within tolerance. The second test catches oscillation and bulges between data
  points, which the data-only test of Eck and Hoppe cannot see [Eck1996, Sec. 5].
- **Degree.** OpenCascade's approximators default to `DegMax = 8` and raise the degree to
  meet a tolerance (degree (8,7) and (7,8) in the probe). CAD exchange and editing expect
  cubic (or at most quintic) surfaces with more knots; ReShape fixes the degree and adds
  knots instead.

## 5. Local refinement and exchange

THB-splines, T-splines and LR B-splines refine locally; THB fitting saves roughly 70 % of
the degrees of freedom on industrial data [Giannelli2023, via L3]. **ISO 10303-42:2021**
defines a `locally_refined_spline_surface` entity covering T-splines, hierarchical and LR
B-splines, so STEP can carry them [STEP Tools schema pages, via L3]. OpenCascade 8.0 has
no class for them (only `Geom_BSplineSurface` was found as a freeform class [probe]), and
a 2023 forum request for T-spline support had no official answer [via L3]. Any locally
refined result must be converted to tensor-product patches before B-Rep construction and
export, which gives up the savings in the exported model.

## 6. One trimmed patch or a patch network; continuity

| Option | Use | Continuity | Source |
|---|---|---|---|
| single untrimmed patch on a four-sided region | near-four-sided faces | — | [Greco2018] (36×90 control points on ~100,000 points) |
| extended patch trimmed by fitted boundary curves | general faces; the CAD-native representation | G0 through shared boundary curves | [L3 §2.6] |
| automatic G1 patch network over a whole smooth region | large freeform regions without design structure | G1 by construction (Peters' scheme) | [Eck1996, P10] |
| field-guided quad layout + per-patch fit | large freeform regions | C0 in the open pipeline of Wei & Wei | [Wei2025; Bommes2013; Campen2017, via L3] |
| N-sided plate filling | small N-sided regions, corner blends, holes | G0/G1/G2 *within tolerance*, errors reported | OpenCascade `BRepOffsetAPI_MakeFilling` [OCCT docs via L3; probe] |

**G0** comes from fitting each boundary curve once and reusing it as fixed boundary control
points of both adjacent faces [Pottmann2003; Krishnamurthy1996; Wei2025, via L3].
**G1** between least-squares patches is a set of linear constraints on the two control
rows next to a shared edge when the knot vectors along the edge match; at vertices where
several patches meet, vertex-enclosure and twist compatibility constraints apply
[Peters2002, via L3]. CAD practice is continuity *within* position and normal tolerances
[Krishnamurthy1996, Sec. 6]. No source quantifies the accuracy lost by imposing exact G1
on fitted patches [L3 §6, item 5].

## 7. OpenCascade capabilities

Documented [OCCT docs via L3] and probed [probe]:

| Tool | Does | Limits |
|---|---|---|
| `GeomAPI_PointsToBSplineSurface` | approximates a **regular grid** of points (`Array2`) | not usable on raw mesh vertices; default `DegMax` 8 |
| `GeomAPI_PointsToBSpline` | curve approximation with explicit parameters, optional variational smoothing | behaviour when the tolerance cannot be met is undocumented |
| `AppDef_Variational` | constrained, smoothed curve approximation with knot insertion | curves only |
| `GeomPlate_BuildPlateSurface` + `GeomPlate_MakeApprox` | plate through scattered points and curve constraints (G0–G2), then B-spline approximation | targets met "if possible"; probe returned degree (7,8) |
| `BRepOffsetAPI_MakeFilling` | N-sided face with boundary, point and free constraints, reporting G0/G1/G2 errors | incompatible constraints are silently ignored; recommended degree is highest constraint order + 2 |
| `GeomFill` | Coons, stretch and curved filling of 2–4 boundary curves | not a data-fitting tool |
| `ShapeAnalysis_CanonicalRecognition`, `GeomConvert_SurfToAnaSurf` | detect analytic surfaces hidden in B-splines | used to downgrade fitted freeform faces that are analytic within tolerance |

**OpenCascade has no general scattered-data least-squares surface fitter with parameter
correction and adaptive knots.** The fitting loop is written with NumPy/SciPy
(`scipy.interpolate.BSpline.design_matrix`, sparse solvers); OpenCascade builds
`Geom_BSplineSurface` objects from poles and knots, constructs and trims faces, fills
N-sided regions, and validates. The documentation read was for 8.0.2; signatures must be
checked against the installed 8.0.1 when used [L3 §6, item 10].

## 8. Specifics of ReShape's input

1. **Few data points per region on coarse meshes.** The vertex-only problem can be
   underdetermined at the target control-point count, so fairness is required, and facet
   samples may be added with low weight where vertices are too sparse.
2. **Systematic error.** For CAD tessellations, vertices are exact and facet interiors
   carry the chord error (up to the linear deflection). Vertices are the primary data;
   facet samples, if used, carry a known bias.
3. **Anisotropic triangles** favour shape-preserving or mean-value parametrisation over
   cotangent weights [FloaterHormann2005].
4. **As-Is accuracy.** FE nodes are the solution values, so fairness must stay small
   enough that nodal deviations remain well below the deformation of interest. A uniform
   fairness weight cannot tell real local deformation from artefacts; adaptive local
   refinement is the better match [L3 §2.9].
5. **Known reference geometry (deformed scenarios 2 and 3).** When the nominal face is
   known, the deformed face can be fitted as the nominal surface's parametrisation plus a
   displacement, keeping the original $(u,v)$; see
   [09](09_deformed_geometry_reconstruction.md).

## 9. Recommendations

### 9.1 Initial implementation: one freeform face per segmented region

Following L3's recommendation [L3 §4.1], adapted to the vertex-exactness finding:

1. **Boundary curves first**, fitted once per region boundary as cubic B-splines (chord
   length parameters, small second-derivative fairness, 2–5 correction steps, knot
   insertion), and shared by both adjacent faces (G0 by construction). Boundaries with an
   analytic neighbour use the exact intersection curve or the analytic face's iso-curve
   instead ([07](07_brep_reconstruction.md)).
2. **Parametrise** the region with mean-value or Floater weights: onto the unit square
   for four-sided regions, otherwise onto a convex domain and fit an extended patch for
   trimming.
3. **Regularised linear least squares**, bicubic, modest initial grid, vertices as primary
   data with area weights, thin-plate fairness with a continuation on $\lambda$ scaled to
   the patch size, boundary control rows fixed.
4. **Parameter correction** by vectorised Newton projection, 2–5 rounds, applied only once
   the fit is reasonable.
5. **Adaptive knot insertion** with the two-sided stopping rule and a control-point budget;
   tolerance from the tolerance model ([02 §9](02_mathematical_foundations.md)).
6. **B-Rep face**: `Geom_BSplineSurface` from poles and knots, pcurves by projection,
   `BRepBuilderAPI_MakeFace(surface, wire)`, sewing, `BRepCheck_Analyzer`, independent
   deviation check; then test with `ShapeAnalysis_CanonicalRecognition` whether the face is
   analytic within tolerance (Design Intent downgrade).

### 9.2 Alternatives

- Gridded resampling plus `GeomAPI_PointsToBSplineSurface` (degree capped at 3–5) for
  four-sided regions [Krishnamurthy1996 style].
- Squared- or tangent-distance refinement when the parametrisation is poor [Pottmann2003;
  Wang2006].
- `BRepOffsetAPI_MakeFilling` / GeomPlate for small N-sided regions and where G1/G2 to
  neighbours is required; always verify the reported errors independently.
- Exact G1 constraints on control rows adjacent to shared edges [Krishnamurthy1996;
  Peters2002].
- LSPIA for very large or rank-deficient systems.

### 9.3 Future improvements

- THB-spline fitting (G+Smo / pygismo, MPL-2.0, as a candidate dependency) with conversion
  to tensor-product patches before export [Giannelli2023; Kiss2014].
- Quad-layout multi-patch fitting for large freeform regions [Wei2025; Eck1996].
- Joint L-BFGS optimisation of control points and parameters for surfaces [Zheng2012].
- Learned spline fitting is not recommended: ParSeNet itself falls back on classical least
  squares for the final surface, and learned methods are not benchmarked against
  classical fitting at CAD tolerances [L3 §4.3].

## 10. Open questions

1. A smoothing-weight rule for noise-free, systematically faceted meshes.
2. Whether squared- or tangent-distance terms keep the degree-of-freedom savings of
   parameter correction on surfaces without its risks [L3 §6, item 2].
3. The accuracy cost of exact G1 versus G1 within tolerance between fitted patches.
4. Which CAD systems read `locally_refined_spline_surface` from STEP.
5. How much fairing erases real deformation on coarse FE meshes (As-Is); to be measured
   with ReShape's own experiments, extending the deformation-preservation study of 02 §9.5 to freeform
   fits.
