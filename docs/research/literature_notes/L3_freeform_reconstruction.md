# L3: Freeform surface and curve reconstruction with B-splines / NURBS from triangle meshes

Literature research for the ReShape literature review. Compiled 2026-12-14. All claims below are tied to a source and an access level. "From memory, unverified" marks anything not checked against a source in this session. "Secondary: X" marks content taken from source X rather than from the cited work itself.

---

## 1. Scope and search log

### Scope
Questions A to G of the L3 assignment: least-squares B-spline curve and surface fitting, parameterisation of mesh regions, knot selection and adaptive refinement, local-refinement spline representations and their exchange through STEP/IGES, trimmed versus patch-network fitting and inter-patch continuity, accuracy/size/stability/runtime trade-offs, and the OpenCascade (OCCT) fitting toolset.

### Sources and tools used
- **Crossref API** (`api.crossref.org/works?query.bibliographic=`): used to verify every seed lead and every added paper (titles, authors, venue, volume, pages, DOI). The first batch hit HTTP 429 rate limiting. A retry with back-off fixed it. Crossref gave abstracts only for Wiley (Campen 2017). It gave none for Elsevier titles.
- **OpenAlex API** (`api.openalex.org/works/doi:` and `works?search=`): used for abstracts (inverted index) and open-access locations. Its `from_publication_year` filter syntax returned HTTP 400. `publication_year:>2016` worked. Elsevier abstracts are generally missing there too.
- **Semantic Scholar batch API**: used for open-access PDF links. It returned no abstracts for most Elsevier/ACM items.
- **arXiv API** (`export.arxiv.org`): plain HTTP returned nothing; HTTPS worked.
- **WebSearch / WebFetch**: used for the OCCT documentation, SciPy documentation, the STEP Tools ISO 10303-42 pages, an OCCT forum archive, GitHub pages, and to locate open PDFs.
- **Full-text PDFs**: downloaded into the scratch work folder (not the project) and converted with `pdftotext` (Git-Bash mingw64).

Example queries: "Fitting B-spline curves to point clouds by curvature-based squared distance minimization pdf"; "parametric surface fitting which avoids the parametrization problem pdf"; "Surface parameterization: a tutorial and survey pdf"; "Adaptive CAD model (re-)construction with THB-splines pdf"; "T-splines STEP IGES export converted to NURBS"; "ISO 10303-42 t_spline_surface"; "Knot calculation for spline fitting via sparse optimization"; OpenAlex searches "triangle mesh to NURBS surface conversion quad layout", "B-spline surface fitting quadrilateral patch layout reverse engineering", "neural B-spline surface fitting point cloud", "NURBS fitting finite element deformed mesh shape optimization CAD".

### Failures and blocks (relevant to what could not be read)
- **ACM Digital Library** (dl.acm.org PDFs): HTTP 403 for both curl and WebFetch. Krishnamurthy & Levoy was instead read from a university course mirror. Forsey & Bartels and the T-spline papers stayed at abstract level.
- **ScienceDirect / linkinghub**: HTTP 403. No Elsevier full texts or abstracts were obtained directly.
- **Springer link pages**: cookie/authorisation redirect. One Springer LNCS PDF (Park & Lee 2006) was openly downloadable.
- **TU Wien `dmg.tuwien.ac.at`**: connection refused. The same file was reachable under `geometrie.tuwien.ac.at`.
- **Stanford graphics server**: connection refused.
- **JKU Linz** (`ag.jku.at`, `dk-compmath.jku.at`): connection refused or expired TLS certificate. Certificate checks were not bypassed. As a result, the Kiss et al. 2014 preprint and the THB-spline 2012 paper could not be read.
- **flore.unifi.it**: HTTP 403 (Giannelli et al. 2016 CMAME manuscript).
- **USI Hormann page**: Cloudflare challenge. The Floater–Hormann survey was read from the ISTI-CNR copy.
- **GitHub REST API**: rate-limited. Repository licences were read from the GitHub web pages instead.
- **dev.opencascade.org** now redirects (301) to `occt3d.com/dev/...`. The documentation fetched there shows **OCCT 8.0.2**, while the project stack is OCCT 8.0.1. Small API differences cannot be excluded.
- **Fetch-tool summaries**: OCCT reference pages, SciPy documentation and the LSPIA convergence paper (ar5iv) were read through the fetch tool's model summary, not line by line. They are marked as such.

---

## 2. Topic synthesis

### 2.1 The core linear problem (question A)

**Fixed parameters and knots.** A tensor-product B-spline surface is S(u,v) = Σᵢ Σⱼ Nᵢ,ₚ(u) Mⱼ,q(v) Pᵢⱼ. If every data point Xₖ (mesh vertex or surface sample) is given parameters (uₖ, vₖ) and the knot vectors are fixed, the control points enter linearly. The fit then becomes a sparse linear least-squares problem with collocation matrix A, where A₍ₖ,ᵢⱼ₎ = Nᵢ(uₖ)Mⱼ(vₖ) and each row has (p+1)(q+1) nonzeros. A quadratic fairness term is usually added. [Pottmann2003] (Eq. 2–3) writes the objective as Σₖ‖x(uₖ,vₖ) − pₖ‖² + F_s. Its F_s is the simplified thin-plate energy ∫∫(x_uu² + 2x_uv² + x_vv²) du dv, which is also quadratic in the control points, so one linear system is solved. [Greco2018] (Eq. 13–16) gives the normal equations explicitly:

  (RᵀR + c(C−I)ᵀ(C−I) + m·K_m + b·K_b) B = RᵀP

Here R is the collocation matrix, K_m and K_b are membrane- and bending-type energy matrices, and the C term pulls control points towards a smooth control net. The fairness functionals in common use descend from [Greiner1994], which proposed simplified thin-plate and simplified minimum-variation functionals as cheap, high-quality fairing criteria (abstract). SciPy's FITPACK wrappers expose the same structure ([SciPyBisplrep], [Dierckx1981]).

**Conditioning.** Without regularisation, AᵀA is singular whenever some basis functions have no data in their support. This happens with holes, with regions where a rectangular domain extends beyond the data, and with refinement that outruns the data density. (The classical existence condition is the Schoenberg–Whitney condition; from memory, unverified.) [LinCaoZhang2018] state that least-squares systems become singular with very large data sets or with holes in the data. Their 3D example has a 20,790×20,790 AᵀA of rank 12,628 (fetch-tool summary of Sec. 3). A positive definite fairness term removes the singularity and is the standard cure. Iterative solvers avoid forming the normal equations, for example LSQR/LSMR in SciPy, or LSPIA: Pᵏ⁺¹ = Pᵏ + Λ Aᵀ(Q − A Pᵏ) [LinCaoZhang2018, Eq. 8]. LSPIA converges even when AᵀA is singular, to a pseudo-inverse solution that depends on P⁰ [LinCaoZhang2018, Thm. 1, Remark 4; DengLin2014 for the nonsingular case].

**Choosing the smoothing weight.** No source gives a general rule. [Greco2018] (Sec. 5.1.1) chose its three fairing weights (c = 1, m = 0.1, b = 10⁻⁴) by trial and error. The target was a mean distance comparable to scanner noise. The authors note that too much bending/membrane weight produced an irregular control net. They also used a continuation scheme: a global multiplier λ on all fairing terms (Eq. 17), decreased from 10³ to 1 while the surface moves from a Coons base surface towards the data. FITPACK instead fixes a smoothing budget s and places knots automatically ([Dierckx1981], abstract). The SciPy documentation recommends s in (m − √(2m), m + √(2m)) when the weights equal 1/σ of the data errors [SciPyBisplrep]. That rule assumes random noise of known variance. For tessellated CAD meshes the error is systematic chordal deviation, not noise, so the rule does not transfer directly. This is an inference, not a finding of any paper. [Wang2006] and [Zheng2012] use small fixed fairing coefficients, for example β = 0.001 on ∫‖P''‖² for curves scaled to a unit box. [Giannelli2023] uses λ = 10⁻⁸ with thin-plate energy on metre-scale blade data.

### 2.2 Parameter correction and parameterisation-free fitting (question A)

**Point distance minimisation (PDM).** This is the classical alternation: fix parameters, solve the linear problem, project the data onto the new surface (foot points), and repeat. Hoschek's intrinsic parameterisation is a first-order parameter-correction variant (secondary: [Wang2006] Sec. 2.1; [Giannelli2023] Sec. 3.3). [Wang2006] (Sec. 6.1) shows that PDM is the alternating method for a separable nonlinear least-squares problem and therefore converges only linearly. In their experiments it often stalled in poor local minima. Example 3 (1,630 noisy points) needed about 400 PDM iterations against about 50 for SDM. An open-curve example needed about 600 PDM iterations against 20 for SDM (Fig. 9, Fig. 14 captions).

**Tangent distance minimisation (TDM).** The error term is e_TD = ((P(tₖ) − Xₖ)·Nₖ)² [Wang2006, Eq. 4]. TDM is a Gauss–Newton method. It is fast for small-residual problems but unstable near high curvature unless step-size control (Armijo) or Levenberg–Marquardt damping is added (Sec. 6.2, 6.4). [Zheng2012] (Sec. 2) quotes an empirical LM damping of μ = tr(A_TDM)/(80n).

**Squared distance minimisation (SDM).** SDM uses a curvature-based quadratic approximant of the squared distance. For curves [Wang2006, Eq. 10]:
- e_SD = d/(d−ρ)·((P−X)·T)² + ((P−X)·N)² if d < 0;
- e_SD = TD term if 0 ≤ d < ρ.

The surface analogue in the principal frame is F_d = d/(d−ρ₁)x₁² + d/(d−ρ₂)x₂² + x₃² [Pottmann2003, Eq. 5], with a nonnegative variant in Eq. 6. SDM is a quasi-Newton method with a positive-semidefinite Hessian approximant [Wang2006, Sec. 6.3, 7]. It converges about as fast as TDM and more stably. Per-iteration cost is close to PDM, and foot-point computation dominates: more than 95% of the 0.15 s per iteration in Example 3 (Sec. 4).

**Avoiding the parameterisation entirely.** [Pottmann2003] (and [Pottmann2002], abstract) treat the spline as an active surface. Surface sample points sₖ = Lₖ(d) are pulled towards the model shape by local quadratic approximants of the squared distance field of the target, so data points never need parameters. Each step is one linear solve (Sec. 3). Their example is a triangulated scan fitted by a closed bicubic surface with 24×6 control points. It converged in 20 iterations to a mean squared deviation of 2.2·10⁻⁶ in a unit box (Sec. 4.3). The method needs an initial surface with the right topology and enough flexibility, plus explicit boundary conditions and anti-shrinking measures (Sec. 3, items 1–3).

**Simultaneous optimisation.** [Zheng2012] optimises control points and foot-point parameters together with L-BFGS (memory m = 20, Wolfe line search). No linear system is formed and no per-iteration projection is needed. On 2,500 noisy points it reached an error of 0.01796 in 1.02 s, against 9.28 s for SDM (error 0.01805) and 87.6 s for the Gauss–Newton method of Speer et al. (Fig. 5). Per-iteration cost grows linearly with the number of control points, against quadratic growth for the linear-system methods (Sec. 5.2). Curves only. The surface extension is stated as future work.

**Surface evidence is thinner than curve evidence.** The PDM/TDM/SDM comparison for B-spline surfaces is [BoLingWang2012], which reports that TD and SD converge much faster than PD (secondary: search-engine summary of the abstract). Its full text was not reachable. [Giannelli2023] shows that parameter correction inside an adaptive THB loop can cut degrees of freedom by about 70% at equal tolerance (Table 3: 8,164 → 2,314 DOFs). It also shows the cost: the maximum error rose from 2.1·10⁻⁵ to 4.0·10⁻⁵ m, still within the stopping rule of 95% of points under 2·10⁻⁵ m. Correction applied to a too-coarse initial fit produced a self-intersecting surface (Fig. 1). Foot-point projection settings also mattered (Table 1).

### 2.3 Parameterising a mesh region (question B)

For a disk-like mesh region, the standard tool is the convex-combination (Tutte-type) map [FloaterHormann2005, Sec. 6]. The boundary is mapped to a convex polygon (a rectangle for four-sided patches). Each interior vertex is then a convex combination of its neighbours (Eq. 9). That gives one sparse linear solve per coordinate.

Weight choices:
- **Uniform (Tutte barycentric).** Simplest; does not reproduce planar meshes.
- **Cotangent (discrete harmonic).** Eq. 8. One-to-one only if opposite angles sum to less than π (Prop. 2); otherwise triangles can flip.
- **Floater's shape-preserving weights** [Floater1997].
- **Mean-value weights.** w_ij = (tan(α_ij/2) + tan(β_ij/2))/‖v_j − v_i‖ [Floater2003; FloaterHormann2005 Sec. 6.3].

Positive weights with a convex boundary guarantee a bijective map (Thm. 7). Shape-preserving and mean-value maps also reproduce planar meshes, which makes them the natural default. Harmonic and shape-preserving maps look similar, and the shape-preserving map is more robust with long thin triangles (Sec. 6.3). That robustness matters for FE and CAD tessellations.

Boundary choices:
- **Chord-length distribution along the sides** is the usual choice (Sec. 6.4).
- **Optimal boundary distribution** for conformality is stated as an open problem.
- **A convex fixed boundary distorts strongly** when the region is far from convex. The suggested remedy is a "virtual boundary": extra triangles around the region (Sec. 6.4).

Free-boundary linear conformal maps ([Levy2002] LSCM, Sec. 7.3 of the survey) need two pinned vertices, and the result depends on which two are chosen. The survey says LSCM "may generate folded triangles" without known sufficient conditions, which contradicts the LSCM abstract's claim that it cannot produce flips (see Section 6).

Alternatives used in reverse engineering:
- **Base-surface projection.** Parameters are taken from projection onto a plane, or onto a Coons patch built from four boundary curves, and then refined. [Greco2018] Sec. 3.1, citing Ma & Kruth 1998 and Piegl & Tiller 2001.
- **Gridded resampling.** [Krishnamurthy1996] builds a spring mesh by coarse-to-fine relaxation on the surface and then fits gridded data. The method is fast (a million-polygon mesh in under 10 minutes), but it requires four-sided, hole-free regions (Sec. 4, 7).

Distortion has a direct effect on fitting: non-uniform parameter density concentrates or starves basis functions. That is why parameter correction or parameterisation-free methods follow. This is synthesis; no source quantifies it for FE meshes.

For trimmed or non-four-sided regions, the literature describes two options:
- Parameterise onto a convex domain (or base surface), fit an untrimmed patch that extends beyond the region using fairness for the extension, then trim. [Greco2018] notes that fitting over a plane requires trimming afterwards. [HoschekDietz1996] (abstract) fit clouds with "free boundary curves" in one tensor-product surface instead of splitting the cloud into rectangles.
- Split the region into four-sided pieces (Sections 2.5–2.6).

### 2.4 Knots, control-point count and stopping (question C)

- **Averaging knot placement (AVG/KTP).** Interior knots follow the parameter distribution, with d = (m+1)/(n−p+2) [ParkLee2006, Eq. 1, citing the NURBS book]. This gives stable systems but places knots independently of shape.
- **Dominant-point placement.** Knots are averaged from parameters of selected "dominant points" (curvature maxima, then the largest-deviation segments). On a 251-point example it gave 69% less deviation than KTP for the same control-point count, and fewer control points in an error-bounded incremental scheme [ParkLee2006, Sec. 3]. The journal version is [ParkLee2007] (not read).
- **Sparse optimisation.** A convex sparse model selects active knots, then redundant knots are removed and positions adjusted. It reportedly recovers the true knot vector when data come from a spline [Kang2015] (secondary: search-engine excerpt of the abstract).
- **FITPACK.** Knots are added automatically until the smoothing budget s is met [Dierckx1981].
- **Adaptive hierarchical refinement.** [Giannelli2023] (Sec. 3.2) describes the [Kiss2014] scheme: fit, compute the pointwise error, mark cells containing points with error ≥ ε plus two surrounding rings, split them dyadically, and repeat until the maximum error is within tolerance or a level cap is reached. A practical variant stops when 95% of points are within tolerance.

**Overfitting and oscillation.** The evidence is scattered:
- [Giannelli2023] reports oscillations near sharp features with global least squares, fewer with quasi-interpolation, and fewer still after parameter correction (Fig. 3–4).
- [DevaPrasad2022] notes the error rising slightly with higher degree, which the authors attribute "probably" to overfitting oscillations (Sec. 4.2).
- [Greco2018] reports irregular control nets from badly balanced fairness weights.

A stopping rule tied to tolerance therefore needs two parts. Measure point-to-surface error at the data. Also measure surface-to-mesh distance at surface samples, to catch bulges where there are no data. This two-sided check is a recommendation; [DevaPrasad2022] uses two-sided Chamfer and Hausdorff measures for this kind of reason.

### 2.5 Local refinement beyond tensor products and CAD exchange (question D)

Representations with local refinement:
- **Hierarchical B-splines.** Overlays [ForseyBartels1988]; fitting gridded data [ForseyBartels1995]; multilevel B-spline approximation of scattered data [LeeWolbergShin1997]. These were mostly read at abstract level.
- **THB-splines** [Giannelli2012]. Truncation restores partition of unity and reduces overlap between levels (definition read in [Giannelli2023] Sec. 2.2).
- **T-splines** [Sederberg2003, Sederberg2004]. Abstracts state that they allow T-junctions, true local refinement, gap-free merging of B-spline patches with different knot vectors, and removal of superfluous NURBS control points.
- **LR B-splines** [Dokken2013] (metadata only).

The THB fitting literature shows clear savings in degrees of freedom for scattered industrial data. The public open-source implementation is G+Smo (C++, MPL-2.0, Python bindings "pygismo").

On exchange, the finding is more nuanced than the seed assumption:
- [Xiao2016] (Sec. 4, 2016) states that NURBS was then the only freeform surface model in STEP, and proposed a STEP-compliant T-spline model as research.
- **ISO 10303-42:2021** now defines `locally_refined_spline_type_enum`. Its values are analysis-suitable, standard and semi-standard T-splines, hierarchical B-splines and LR B-splines. The schema also has a `locally_refined_spline_surface` entity (subtype of `bounded_surface`), listed in the merged schema used by AP242 and AP238 (STEP Tools schema pages).

So the standard can carry these surfaces. Kernel support is another matter:
- The OCCT forum archive has a 2023 user request for T-spline support, including STEP import/export of T-spline primitives, with no official answer.
- The project's OCCT name probe found only `Geom_BSplineSurface` as a freeform class.
- No hierarchical or T-spline class was found in the OCCT documentation pages read. This was not exhaustively checked.

**Practical conclusion.** With OCCT, any THB/T/LR result must be converted to tensor-product `Geom_BSplineSurface` patches before B-Rep construction or STEP/IGES export. This can be done exactly by refining to the finest level over the whole domain, or by splitting into patches (Bézier extraction). In both cases the control-point savings are lost in the exported model. The exactness of these conversions is standard spline theory (from memory, unverified).

### 2.6 Trimmed single patch versus patch networks, and continuity (question E)

**Single untrimmed patch.** This works when the region is (nearly) four-sided, for example [Greco2018] with a Coons base surface and 36×90 control points on about 100,000 points. For other regions, fit an extended four-sided patch and trim it with fitted boundary curves. This is how CAD systems normally represent freeform faces, and it keeps one face per segmented region. The weak points are that the extension region is controlled only by fairness, and that trimming curves bring tolerance-based watertightness issues ([Wei2025] Sec. 1).

**Patch networks (quad layouts).**
- [Krishnamurthy1996]: painted four-sided boundaries.
- [Eck & Hoppe 1996]: already in the collection.
- [Varady2007] (abstract): automatic feature skeletons with primary surfaces, connecting features and vertex blends, supporting "quadrangular and trimmed surfaces".
- Field-guided quad layouts are surveyed by [Bommes2013] and [Campen2017]. [CampenZorin2017] build T-splines directly on field-guided seamless similarity maps.
- [Wei2025] is a recent, open, mesh-based pipeline. It takes a triangle mesh, builds a QuadriFlow quad mesh with boundary alignment, simplifies the patches, parameterises each patch with Floater's method, and fits least-squares B-splines. Patches start from conforming 2×2 control meshes and are refined globally in step, so interface control points coincide. The default tolerance is 10⁻³ relative to the bounding-box diagonal (App. B). The result is only C0 across patches (Sec. 5.4). Code: ScaleUntrim on GitHub; uses OpenCascade; no licence shown.

**Continuity.**
- **G0.** Shared boundary curves are fitted once and used as fixed boundary rows of control points. This needs compatible degree and knots along the edge, or exact knot insertion to merge them ([Pottmann2003] Example 1–2 fixes boundary control points after fitting the boundary curves first; [Wei2025] shares interface control points).
- **G1.** [Peters2002] defines Gᵏ as agreement of derivatives after reparameterisation. For patches meeting along an edge, the cross-boundary derivative of one patch must be a linear combination of the along-boundary derivative and the other patch's cross-boundary derivative. At vertices where several patches meet, additional "vertex enclosure" constraints and twist compatibility apply (Sec. 2.2–2.3; equations illegible in the extracted draft). [Krishnamurthy1996] (Sec. 6) obtain G1 between bicubic patches with equal control-point counts on shared edges. They align the last two control rows in a fixed ratio and project the four corner control points to a common plane, as a stitching post-process. CAD practice is described there as statistical continuity within position and normal tolerances, either as linear constraints in the fit or by iterative optimisation, citing Milroy et al. 1995 among others.
- **G1/G2 in OCCT.** These are available only approximately, through the plate-based N-sided filler (`BRepOffsetAPI_MakeFilling`, Section 2.8), which reports the achieved G0/G1/G2 errors.

### 2.7 Trade-offs (question F)

- **Run time.** In iterative fitting, foot-point projection dominates: more than 95% of per-iteration time in [Wang2006]; 13–73% in [Zheng2012] Table 1 even with warm starts. In the project's stack probe, `GeomAPI_ProjectPointOnSurf` costs about 183 µs per point. A projection pass over 10⁵ points would take about 18 s, so a vectorised NumPy Newton projection with warm starts is needed (inference). Linear-system cost grows with control-point count (quadratically per iteration in the curve study of [Zheng2012] Sec. 5.2). For surfaces the sparse normal matrix has bandwidth set by the degrees.
- **Accuracy versus size.** Adaptive local refinement plus parameter correction gives the largest documented savings: about 70% fewer DOFs in [Giannelli2023] Table 3. Dominant-point knots give 69% lower deviation at equal size for curves [ParkLee2006]. Uniform global refinement, as in [Wei2025], is simplest and keeps networks conforming, but it over-refines.
- **Stability.**
  - Pure TDM/Gauss–Newton can diverge [Wang2006].
  - Parameter correction on a coarse fit can fold the surface [Giannelli2023].
  - LSCM can fold [FloaterHormann2005].
  - High-degree defaults are a risk in OCCT: the stack probe obtained degree (8,7) from `GeomAPI_PointsToBSplineSurface` with default DegMax = 8.
  - Regularisation stabilises the fit but biases it.

### 2.8 What OpenCascade provides (question G; OCCT 8.0.2 documentation, fetched via occt3d.com/dev)

- **`GeomAPI_PointsToBSpline`** (curves). Input: an ordered array of points; optional explicit parameters or `Approx_ParametrizationType`. Parameters: DegMin 3, DegMax 8, Continuity C2, Tol3D 10⁻³. A variational overload minimises Weight1·length + Weight2·curvature + Weight3·torsion. The documentation does not describe what happens when the tolerance cannot be met.
- **`GeomAPI_PointsToBSplineSurface`**. Requires an `Array2` grid of points, where columns are V isolines. The documentation does not mention scattered input; the stack probe confirms gridded only. Parameterisation: ChordLength (default), Centripetal or IsoParametric. Same degree, continuity and tolerance defaults as the curve class. There is a smoothing overload (three weights), and an interpolation mode with C2 result and optional periodicity. Good for a resampled grid (Krishnamurthy-style). Not usable on raw mesh vertices.
- **`AppDef_Variational`**. Smooths N points with constraints using least squares plus first-, second- and third-order criteria with percentage weights (`SetCriteriumWeight`). Defaults: MaxDegree 14, MaxSegment 100, Continuity C2. `WithCutting` lets it insert knots. Explicit knots and parameters can be set. Only a single 2D or 3D line is allowed. It reports MaxError, AverageError and QuadraticError. Curves only.
- **`GeomPlate_BuildPlateSurface`**. Deforms an initial surface (computed automatically if none is given) to satisfy point and curve constraints of order G0 to G2 while minimising an energy. Defaults: Degree 3 (must be at least 3), NbPtsOnCur 10, NbIter 3, Tol3d 10⁻⁴, TolAng 0.01. It accepts scattered points (stack probe). The result is a `GeomPlate_Surface` and must be approximated.
- **`GeomPlate_MakeApprox`**. Converts the plate to a `Geom_BSplineSurface` with "Bezier pieces (n<=Nbmax)", degree ≤ dgmax, error < Tol3d, plus a G0/G1 criterion on constraint points only. All targets are met "if possible". Defaults: Continuity C1, EnlargeCoeff 1.1. In the stack probe the result had degree (7,8) and 8×9 poles.
- **`BRepOffsetAPI_MakeFilling`** (N-sided filling; API over `BRepFill_Filling`, the latter from memory, unverified). Builds a face from boundary edges (C0, G1 or G2 to adjacent faces), free constraints, point constraints and an optional initial face, which "must have orthogonal local coordinates". Defaults: Degree 3, NbPtsOnCur 15, NbIter 2, Tol3d 10⁻⁴, TolAng 0.01, TolCurv 0.1, MaxDeg 8, MaxSegments 9. The recommended Degree is the highest constraint order + 2. Incompatible constraints are silently ignored. It reports G0Error, G1Error and G2Error, per constraint or overall. The G2Error description appears copied from G1.
- **`GeomFill`**. Coons, Stretch and Curved filling of 2–4 boundary curves; `ConstrainedFilling` for 3–4 curves with tangency; sweeps (`GeomFill_Pipe`). Rational inputs may cause problems. Not a data-fitting tool.
- **Commercial plug-in.** The OCCT user guide mentions a commercial "Surfaces from Scattered Points" product (over 500,000 points) that is not supplied with OCCT.

**Implication.** OCCT has no general scattered-data least-squares surface fitter with parameter correction and adaptive knots. The core fitting loop should be written in NumPy/SciPy, using `scipy.interpolate.BSpline.design_matrix` and sparse solvers. OCCT should be used for construction (`Geom_BSplineSurface`, `BRepBuilderAPI_MakeFace` with wires), projection and validation, and plate filling for small N-sided and blend-like regions.

### 2.9 Clean coarse CAD/FE meshes and deformed geometry

Most of the literature read targets dense scans, with noise and many points per control point. ReShape's main inputs differ in three ways (this is my reasoning from the sources, not a published comparison):
1. **Few data points.** Coarse meshes carry few vertices per freeform region. The vertex-only least-squares problem can be underdetermined at the target control-point count, so fairness or area-weighted sampling of the triangles is needed. The data are nearly noise-free, so statistical smoothing rules ([SciPyBisplrep]) do not apply.
2. **Systematic, non-uniform error.** For tessellated CAD the deviation between mesh and true surface is chordal: zero at vertices and maximal mid-facet. Weighting vertices above facet samples and setting the tolerance from the estimated chord error are natural choices.
3. **Irregular, anisotropic triangles.** These favour shape-preserving or mean-value parameterisation over cotangent weights [FloaterHormann2005 Sec. 6.2–6.3].

For "As-Is" reconstruction of FEA-deformed geometry, nodal positions are the solution values. Linear elements are piecewise linear between them, so a fairness term must stay small enough that nodal deviations stay well below the deformation magnitude of interest. Uniform-λ fairing cannot tell real local deformation from artefacts. Adaptive local refinement (THB-style or knot insertion) is the better match. [Becker2011] (abstract) addresses the closely related task of converting grid-based shape-optimisation output to NURBS with a two-step fit. [Greco2018] fits deep-drawn sheet parts, including thickness distribution, for isogeometric analysis. "Design Intent" reconstruction can tolerate stronger fairing and fewer control points, and benefits from snapping near-analytic regions to analytic surfaces (outside L3).

---

## 3. Publication records

Access levels: FULL = full text read; PARTIAL = parts read (listed); ABSTRACT = abstract only; METADATA = bibliographic record only. "Confirmed" DOI = verified through Crossref, OpenAlex DOI lookup, doi.org or the publisher PDF.

### 3.1 Read at FULL or PARTIAL level

**[Wang2006]** Wang W., Pottmann H., Liu Y. (2006). Fitting B-spline curves to point clouds by curvature-based squared distance minimization. *ACM Transactions on Graphics* 25(2): 214–238.
- DOI 10.1145/1138450.1138453 (confirmed, Crossref).
- Preprint read: https://www.geometrie.tuwien.ac.at/geom/ig/papers/tr143.pdf. Other copy: HKU graphics group PDF.
- Access: PARTIAL. Read Sec. 1–4, 5.1, 6.1, 6.4 and 7. Sec. 5.2–5.3 and 6.2–6.3 were only scanned.
- Contribution: introduces the SD error term for curves. Classifies PDM as an alternating method (linear convergence), TDM as Gauss–Newton (unstable without step control) and SDM as quasi-Newton.
- Key equations:
  - Eq. 1: objective ½Σd²(P(t),Xₖ) + λf_s.
  - Eq. 3: PD term.
  - Eq. 4: TD term.
  - Eq. 10: SD term with the cases d<0 and 0≤d<ρ.
  - Eq. 11–12: fairing terms α∫‖P′‖² + β∫‖P″‖². Primes were lost in text extraction and inferred from context; α = 0 and β = 0.001 in Sec. 4.
  - Sec. 6.1: PDM as an alternating method.
  - Sec. 6.4: Armijo step control helps TDM greatly, and PDM/SDM little.
- Results: PDM needed about 100, 400 and 600 iterations where SDM needed under 10, about 50 and 20 (Examples 1 and 3, Fig. 14). 0.15 s per iteration for 1,630 points on a 2.4 GHz Pentium IV, with more than 95% of that time in foot points.
- Limitations: planar curves only. Local method that depends on initialisation. Fixed uniform knots. Control-point insertion and deletion left to other work.
- Open source: none verified.
- Relevance: high. It is the theoretical basis for choosing the error term in ReShape's iterative fitting. Priority: Critical (read).

**[Pottmann2003]** Pottmann H., Leopoldseder S. (2003). A concept for parametric surface fitting which avoids the parametrization problem. *Computer Aided Geometric Design* 20(6): 343–362.
- DOI 10.1016/S0167-8396(03)00078-5 (confirmed).
- Preprint read: https://www.geometrie.tuwien.ac.at/geom/ig/papers/pot129.pdf (also listed at dmg.tuwien.ac.at, which was unreachable).
- Access: PARTIAL. Read Sec. 1, 2.2, 3, 4.1, 4.3 and the start of 5.
- Contribution: an active B-spline surface model. Surface samples (linear in the control points) are moved by nonnegative local quadratic approximants of the target's squared distance field, with one linear solve per step. Works for B-spline, subdivision and ruled surfaces.
- Key equations:
  - Eq. 2–3: classical least squares with thin-plate fairing.
  - Eq. 5: second-order squared-distance approximant to a surface.
  - Eq. 6: nonnegative version.
  - Eq. 8–10: iteration, F = Σ F_dₖ(Lₖ(d+c)) + F_s, solved from 2AC + b = 0.
  - Boundary handling: fix boundary control points after fitting the curves, or add the boundary as a penalty. Anti-shrinking via penalties.
- Results: Example 1, bicubic 8×6, 7 iterations, mean squared deviation 6.25·10⁻⁹ (unit box). Example 4, triangulated scan, 24×6 closed bicubic, 20 iterations, mean squared deviation 2.2·10⁻⁶ and max squared 1.5·10⁻⁵. Stop when the MSE improvement falls below 0.5%.
- Limitations: needs an initial surface of the correct topology and adequate DOFs. Distance-field approximants must be precomputed (octree) for speed. Fixed knots.
- Relevance: high. It avoids mesh parameterisation and suits refitting a first-guess surface to a mesh. Priority: High (read).

**[Zheng2012]** Zheng W., Bo P., Liu Y., Wang W. (2012). Fast B-spline curve fitting by L-BFGS. *Computer Aided Geometric Design* 29(7): 448–462.
- DOI 10.1016/j.cagd.2012.03.004 (confirmed).
- Preprint read: arXiv:1201.0070.
- Access: FULL (arXiv v1).
- Contribution: joint L-BFGS optimisation of control points and foot-point parameters. No per-iteration linear solve or projection. Foot-point correction and restart when stuck.
- Key equations and algorithm:
  - Eq. 1: joint objective over P and T with fairing.
  - Eq. 6–8: PD, TD and SD terms restated.
  - TDM-LM damping μ = tr(A)/(80n).
  - Algorithms 1–2: L-BFGS two-loop recursion; Wolfe conditions c₁ = 10⁻⁴, c₂ = 0.9.
  - Sec. 4.3: foot-point re-initialisation when the relative error change exceeds 0.2.
- Results:
  - Fig. 5: 2,500 points; L-BFGS 1.02 s, SDM 9.28 s, Speer 87.6 s; errors 0.01796, 0.01805, 0.01947.
  - Table 1: in classic methods, foot points take 13–73% and matrix solving 15–79% of the time.
  - Per-iteration time linear in data size for all methods.
- Limitations: planar curves only. Fixed uniform knots. Fairing coefficients tuned per example.
- Relevance: medium-high. It points to a fast route for large surface problems. Priority: Medium (read).

**[FloaterHormann2005]** Floater M. S., Hormann K. (2005). Surface parameterization: a tutorial and survey. In *Advances in Multiresolution for Geometric Modelling* (Springer, Mathematics and Visualization), pp. 157–186.
- DOI 10.1007/3-540-26808-1_9 (confirmed).
- Copy read: https://vcg-legacy.isti.cnr.it/Publications/2005/FH05/survey_mingle04.pdf
- Access: PARTIAL. Read Sec. 6 (6.1–6.4), 7.3 and 10.
- Contribution: covers discrete harmonic, convex-combination, shape-preserving and mean-value maps; boundary mapping; linear conformal maps (LSCM/DCP).
- Key equations: Eq. 7–8 (cotangent weights); Eq. 9 and Thm. 6–7 (Tutte/Floater injectivity with a convex boundary); Prop. 2 (harmonic map injective if opposite angles sum to less than π); MVC weights (Sec. 6.3); E_C(f) = E_D(f) − A(f) (Sec. 7.3).
- Limitations: survey only to about 2004. The best boundary distribution is called open.
- Relevance: high, for choosing the parameterisation of mesh regions. Priority: High (read).

**[Krishnamurthy1996]** Krishnamurthy V., Levoy M. (1996). Fitting smooth surfaces to dense polygon meshes. *Proc. SIGGRAPH 96*, pp. 313–324.
- DOI 10.1145/237170.237270 (confirmed).
- Copy read: https://homes.cs.washington.edu/~ztatlock/599z-17sp/papers/surf-fit-krishnamurthy-siggraph96.pdf (ACM PDF was blocked).
- Access: PARTIAL. Read the abstract, Sec. 1, parts of 3–5, 6 and 7.
- Contribution: user-painted four-sided patch boundaries; coarse-to-fine spring-mesh resampling (arc-length, aspect-ratio and fairness criteria); gridded B-spline fit; displacement maps; G1 by post-process stitching.
- Key method:
  - Sec. 4.7: spring relaxation with Euclidean forces, plus subdivision via surface midpoints.
  - Sec. 6: C0 by averaging boundary control points. G1 by aligning the two rows next to the boundary in a fixed ratio. At corners, the 4 corner control points are projected to an average plane. Adjacent patches must have the same number of control points on a shared edge.
- Results: a million-polygon mesh surfaced in under 10 minutes.
- Limitations: four-sided, hole-free patches only. Interactive boundaries. G1 stitching ignores data error.
- Relevance: high. It is the template for "resample to grid, then gridded fit" (fits `GeomAPI_PointsToBSplineSurface`) and for G1 stitching. Priority: High (read).

**[Giannelli2023]** Giannelli C., Imperatore S., Mantzaflaris A., Mokriš D. (2023). Leveraging moving parameterization and adaptive THB-splines for CAD surface reconstruction of aircraft engine components. *STAG 2023* (Eurographics), pp. 125–134.
- DOI 10.2312/stag.20231301 (confirmed via OpenAlex DOI lookup and the PDF).
- OA: https://diglib.eg.org/bitstream/handle/10.2312/stag20231301/125-134.pdf ; https://inria.hal.science/hal-04313150v1/document (CC BY).
- Access: FULL.
- Contribution: adds Hoschek-type parameter correction inside adaptive THB least squares (from Kiss et al. 2014) and quasi-interpolation (Bracco et al. 2022) loops.
- Key method:
  - Sec. 2.2: THB truncation definition.
  - Sec. 3.2: penalised least squares with thin-plate energy, weight λ. Marking is pointwise error ≥ ε, then cells plus two rings, then dyadic split.
  - Sec. 3.3: foot-point equation (s(uᵢ) − pᵢ)ᵀ∇s(uᵢ) = 0.
  - Sec. 3.4: optimiser choice matters.
- Results:
  - Table 3 (27,191 blade points, ε = 2·10⁻⁵ m, 95% stop rule, λ = 10⁻⁸): LS DOFs fall from 8,164 to 2,314 with 1 correction step; MAX rises from 2.1·10⁻⁵ to 4.0·10⁻⁵ m.
  - Table 2: QI DOFs fall by up to 17%.
  - Fig. 1: a 4×4 initial mesh with parameter correction self-intersects; 16×16 works.
  - Parasolid used as foot-point benchmark (Table 1).
- Limitations: single patch, untrimmed, initial meshless parameterisation from Floater & Reimers. Industrial scans, not meshes.
- Open source: G+Smo (https://github.com/gismo/gismo, MPL-2.0; pygismo bindings), stated in the paper and on GitHub.
- Relevance: high, for adaptive refinement and stop rules. Priority: High (read).

**[Greco2018]** Greco F., Coox L., Maurin F., Balla V. K., Deckers E., Desmet W. (2018). Reverse engineering of deep drawn components with an isogeometric framework. *Computers & Structures* 201: 15–25.
- DOI 10.1016/j.compstruc.2018.02.010 (confirmed).
- OA author manuscript: https://lirias.kuleuven.be/retrieve/e67e909d-8d95-41bc-adb0-105fd70937dd
- Access: PARTIAL. Read the abstract, Sec. 1, Sec. 3 (fitting), and Sec. 5.1–5.2 partly.
- Contribution: B-spline mid-surface and thickness reconstruction from laser scans of deep-drawn steel parts for isogeometric Kirchhoff–Love shell analysis, validated by modal tests.
- Key equations: Eq. 13–16 normal equations with three fairing matrices; Eq. 17 continuation with λ on the fairing terms. Base surface is a bilinear Coons patch from four boundary curves; parameters come from projection onto it (after Ma & Kruth 1998; Piegl & Tiller 2001).
- Results: about 100,000 points, 36×90 control points, λ decreased from 10³ to 1; c = 1, m = 0.1, b = 10⁻⁴ chosen by trial and error.
- Limitations: single untrimmed patch. Manual weight tuning; the authors call automatic selection a challenging open problem.
- Relevance: high, for deformed sheet geometry, the smoothing-weight evidence and the base-surface parameterisation. Priority: High (read).

**[Wei2025]** Wei Z., Wei X. (2025). Scalable field-aligned reparameterization for trimmed NURBS. *Engineering with Computers* 41: 2043–2067.
- DOI 10.1007/s00366-025-02155-7 (confirmed). Preprint arXiv:2410.14318.
- Access: PARTIAL. Read the abstract, Sec. 1, 2, part of 5, and App. B (arXiv v1).
- Contribution: semi-automatic pipeline. Triangulate a trimmed CAD model (OCCT/Gmsh), repair the mesh, build a QuadriFlow quad mesh extended to open surfaces with boundary alignment, simplify patches, parameterise each patch with Floater's method, and fit least-squares B-splines per patch. Output is watertight multi-patch NURBS.
- Key method (App. B): start from a conforming 2×2 control mesh per patch and refine all patches globally in step until the relative error is below 10⁻³ of the bounding-box diagonal. Interfaces are conforming, but only C0 (Sec. 5.4).
- Limitations: global (non-local) refinement; C0 only; QuadriFlow magnitude factor set empirically (1.4).
- Open source: https://github.com/weixd07/ScaleUntrim (C++/CMake, depends on Boost, Eigen, OpenCascade; no licence shown on GitHub).
- Relevance: high. It is the closest recent analogue of a mesh to multi-patch NURBS route, and it uses OCCT. Priority: High (read).

**[ParkLee2006]** Park H., Lee J.-H. (2006). B-spline curve fitting using dominant points. *ICCS 2006, LNCS 3992*, pp. 362–366.
- DOI 10.1007/11758525_48 (confirmed). OA: https://link.springer.com/content/pdf/10.1007/11758525_48.pdf
- Access: FULL (5 pages).
- Contribution: knot placement by averaging parameters of adaptively chosen dominant points (curvature maxima, then the largest-deviation segments).
- Key equations: Eq. 1 (AVG/KTP knot placement); Eq. 2 (dominant-point knot averaging); Sec. 2.2 selection algorithm.
- Results (251 points): 69% lower deviation than KTP; NKTP 3% worse than KTP; fewer control points in an error-bounded incremental scheme (Fig. 2).
- Limitations: curves only; short paper. The CAD 2007 journal version [ParkLee2007] was not read.
- Relevance: medium, for boundary-curve fitting and knot placement. Priority: Medium.

**[Peters2002]** Peters J. (2002). Geometric continuity. In Farin, Hoschek, Kim (eds.), *Handbook of Computer Aided Geometric Design*, Elsevier, pp. 193–227.
- DOI 10.1016/B978-044451104-1/50009-5 (confirmed).
- Draft read: https://www.cise.ufl.edu/research/SurfLab/papers/01handbook.pdf ("Feb 08 2001" draft; not confirmed identical to the print).
- Access: PARTIAL. Text extraction lost most formulas. Read Sec. 1 (motivating examples), 2.1–2.2 and 2.3.2 (vertex enclosure) in prose.
- Contribution: Gᵏ as derivative agreement after reparameterisation; constructive edge conditions for patches; vertex-enclosure and twist-compatibility constraints where patches meet at a vertex.
- Limitations: the formulas could not be extracted.
- Relevance: medium-high, for G1 networks. Priority: High (acquire the clean version).

**[Sharma2020]** Sharma G., Liu D., Maji S., Kalogerakis E., Chaudhuri S., Měch R. (2020). ParSeNet: A parametric surface fitting network for 3D point clouds. *ECCV 2020, LNCS 12352*, pp. 261–276.
- DOI 10.1007/978-3-030-58571-6_16 (confirmed). arXiv:2003.12181.
- Access: PARTIAL. Read Sec. 3.2–3.3, the B-spline evaluation and Table 2 (arXiv).
- Contribution: SplineNet predicts a fixed 20×20 control grid per segment (open or closed). Post-processing then matches a 40×40 UV grid to points (Hungarian algorithm), deforms it with ARAP, re-fits control points by least squares, and doubles or halves the grid until a Chamfer tolerance of 5·10⁻⁴ is met.
- Results: Chamfer distance ×100 of about 0.63–5.04 depending on losses and upsampling (Table 2).
- Limitations: relies on classical least squares for the final fit. Evaluated with Chamfer distance against ground-truth patches. No comparison with classical fitting at CAD tolerances. Degrades on sparse inputs (Sec. 7.4).
- Relevance: low for ReShape (no ML stack; no demonstrated advantage). Priority: Low.

**[DevaPrasad2022]** Deva Prasad A., Balu A., Shah H., Sarkar S., Hegde C., Krishnamurthy A. (2022). NURBS-Diff: A differentiable programming module for NURBS. *Computer-Aided Design* 146: 103199.
- DOI 10.1016/j.cad.2022.103199 (confirmed). arXiv:2104.14547.
- Access: PARTIAL. Read the abstract, Sec. 4.1–4.2 and the Table 10 text.
- Contribution: derivatives of NURBS with respect to control points, weights and knots, in PyTorch. Fitting by gradient descent on L2, Chamfer or Hausdorff losses.
- Results: knot optimisation improves fits modestly. More control points reduce error. Error increases slightly at higher degree, attributed to probable overfitting. Compared with SplineNet only (Table 10). No comparison with direct linear least squares.
- Limitations: as above. Requires PyTorch.
- Relevance: low. Priority: Low.

**[Xiao2016]** Xiao W., Liu Y., Li R., Wang W., Zheng J., Zhao G. (2016). Reconsideration of T-spline data models and their exchanges using STEP. *Computer-Aided Design* 79: 36–47.
- DOI 10.1016/j.cad.2016.06.004 (confirmed via OpenAlex and the PDF).
- Copy read: https://archive.ymsc.tsinghua.edu.cn/pacm_download/53/9493-T4step.pdf
- Access: PARTIAL. Read the abstract, Sec. 1, 2.1 and 4 (excerpts).
- Contribution: three-layer T-spline data model; STEP-compliant EXPRESS entities embedded in AP238 as a research prototype. Sec. 4 states that NURBS was then the only freeform surface model in STEP.
- Limitations: predates ISO 10303-42:2021.
- Relevance: medium (question D). Priority: Medium.

**[LinCaoZhang2018]** Lin H., Cao Q., Zhang X. (2018). The convergence of least-squares progressive iterative approximation for singular least-squares fitting system. *Journal of Systems Science and Complexity* 31: 1618–1632.
- DOI 10.1007/s11424-018-7443-y (confirmed). Read as arXiv:1707.09109 (title differs slightly: "...with Singular Iterative Matrix").
- Access: PARTIAL, through the fetch tool's summary of the ar5iv HTML (Sec. 1–4).
- Contribution: LSPIA (Eq. 8) converges even with singular AᵀA, to a pseudo-inverse least-squares solution dependent on P⁰ (Thm. 1, Eq. 23–24). Example: 43,994 mesh vertices with a 30×21×33 trivariate solid, rank-deficient (rank 12,628 of 20,790), error 9.97·10⁻⁵ in 5.5 s.
- Relevance: medium (large or rank-deficient systems). Priority: Medium.

### 3.2 Abstract level

**[Pottmann2002]** Pottmann H., Leopoldseder S., Hofer M. (2002). Approximation with active B-spline curves and surfaces. *Proc. 10th Pacific Conference on Computer Graphics and Applications*, pp. 8–25.
- DOI 10.1109/PCCGA.2002.1167835 (confirmed).
- ABSTRACT.
- Content: quasi-Newton active curves and surfaces using squared-distance approximants plus an internal smoothing energy; avoids parameterisation; also curves on surfaces.
- Relevance: background for [Pottmann2003]. Priority: Low.

**[Greiner1994]** Greiner G. (1994). Variational design and fairing of spline surfaces. *Computer Graphics Forum* 13(3): 143–154.
- DOI 10.1111/1467-8659.1330143 (confirmed).
- ABSTRACT.
- Content: efficient fairness functionals, namely simplified thin-plate and simplified MVC functionals.
- Relevance: choice of fairness energy. Priority: Medium.

**[Dierckx1981]** Dierckx P. (1981). An algorithm for surface-fitting with spline functions. *IMA Journal of Numerical Analysis* 1(3): 267–283.
- DOI 10.1093/imanum/1.3.267 (confirmed).
- ABSTRACT.
- Content: automatic number and position of knots, with the user supplying a nonnegative constant that trades closeness against smoothness. This is the basis of FITPACK SURFIT, used by SciPy `bisplrep` [SciPyBisplrep].
- Open source: FITPACK inside SciPy (BSD-3).
- Relevance: high; immediately usable baseline. Priority: High.

**[HoschekDietz1996]** Hoschek J., Dietz U. (1996). Smooth B-spline surface approximation to scattered data. In *Reverse Engineering* (Vieweg+Teubner), pp. 143–152.
- DOI 10.1007/978-3-322-84819-2_12 (confirmed).
- ABSTRACT.
- Content: a single tensor-product approximation of scattered clouds with holes and arbitrary, free boundaries, as an alternative to splitting into rectangles.
- Relevance: the trimmed single-patch strategy. Priority: Medium.

**[ForseyBartels1988]** Forsey D. R., Bartels R. H. (1988). Hierarchical B-spline refinement. *ACM SIGGRAPH Computer Graphics* 22(4): 205–212.
- DOI 10.1145/378456.378512 (confirmed).
- ABSTRACT.
- Content: overlays as hierarchically controlled local refinement.
- Priority: Low.

**[ForseyBartels1995]** Forsey D. R., Bartels R. H. (1995). Surface fitting with hierarchical splines. *ACM Transactions on Graphics* 14(2): 134–161.
- DOI 10.1145/221659.221665 (confirmed).
- ABSTRACT.
- Content: gridded-data fitting decomposes into curve fits; the hierarchy adaptively restricts subproblems.
- Priority: Medium.

**[LeeWolbergShin1997]** Lee S., Wolberg G., Shin S. Y. (1997). Scattered data interpolation with multilevel B-splines. *IEEE TVCG* 3(3): 228–244.
- DOI 10.1109/2945.620490 (confirmed).
- ABSTRACT.
- Content: coarse-to-fine control lattices whose sum is folded into one equivalent B-spline by refinement. Fast, C2, functional (height-field) data.
- Relevance: fast initialiser for near-planar regions. Priority: Medium.

**[Sederberg2003]** Sederberg T. W., Zheng J., Bakenov A., Nasri A. (2003). T-splines and T-NURCCs. *ACM Transactions on Graphics* 22(3): 477–484.
- DOI 10.1145/882262.882295 (confirmed).
- ABSTRACT.
- Content: control grids with T-junctions; local refinement; gap-free merging of B-spline patches with different knot vectors; degree 3, C2.
- Priority: Medium.

**[Sederberg2004]** Sederberg T. W., Cardon D. L., Finnigan G. T., North N. S., Zheng J., Lyche T. (2004). T-spline simplification and local refinement. *ACM Transactions on Graphics* 23(3): 276–283.
- DOI 10.1145/1015706.1015715 (confirmed). OA copy listed at BYU ScholarsArchive (download blocked).
- ABSTRACT.
- Content: removing superfluous NURBS control points by converting to T-splines; a local refinement algorithm.
- Priority: Low.

**[Becker2011]** Becker G., Schäfer M., Jameson A. (2011). An advanced NURBS fitting procedure for post-processing of grid-based shape optimizations. *49th AIAA Aerospace Sciences Meeting*, AIAA 2011-891.
- DOI 10.2514/6.2011-891 (confirmed).
- ABSTRACT.
- Content: two-step NURBS curve and surface fitting of structured and unstructured grid points from shape optimisers (SYN83/SYN107) for CAD transfer.
- Relevance: high for ReShape's FEA/optimisation use case. Priority: High (acquire).

**[Campen2017]** Campen M. (2017). Partitioning surfaces into quadrilateral patches: a survey. *Computer Graphics Forum* 36(8): 567–588.
- DOI 10.1111/cgf.13153 (confirmed).
- ABSTRACT (from Crossref).
- Content: survey of quad-layout methods (manual, semi-automatic, automatic) enabling tensor-product splines; strengths and weaknesses; open problems.
- Priority: Medium.

**[Bommes2013]** Bommes D., Lévy B., Pietroni N., Puppo E., Silva C., Tarini M., Zorin D. (2013). Quad-mesh generation and processing: a survey. *Computer Graphics Forum* 32(6): 51–76.
- DOI 10.1111/cgf.12014 (confirmed). OA record: https://zenodo.org/records/14463224 (not downloaded). Author list: the first six were confirmed by Crossref; Zorin is added from memory, unverified.
- ABSTRACT.
- Priority: Low–Medium.

**[CampenZorin2017]** Campen M., Zorin D. (2017). Similarity maps and field-guided T-splines: a perfect couple. *ACM Transactions on Graphics* 36(4).
- DOI 10.1145/3072959.3073647 (confirmed).
- ABSTRACT.
- Content: T-splines with halfedge knots on seamless similarity maps, so a smooth surface with the structure of any guiding cross-field can be built.
- Priority: Low (future work).

**[Laube2018]** Laube P., Franz M. O., Umlauf G. (2018). Deep learning parametrization for B-spline curve approximation. *3DV 2018*, pp. 691–699.
- DOI 10.1109/3DV.2018.00084 (confirmed).
- ABSTRACT.
- Content: networks predicting parameters and knots, claimed to outperform state-of-the-art methods. Curves only.
- Companion paper: Laube, Franz, Umlauf (2018). Learnt knot placement in B-spline curve approximation using support vector machines. *CAGD* 62: 104–116. DOI 10.1016/j.cagd.2018.03.019 (confirmed; METADATA).
- Priority: Low.

**[Levy2002]** Lévy B., Petitjean S., Ray N., Maillot J. (2002). Least squares conformal maps for automatic texture atlas generation. *ACM Transactions on Graphics* 21(3) (SIGGRAPH 2002): 362–371.
- DOI 10.1145/566570.566590 (confirmed). Volume/issue are from memory; Crossref gave the proceedings pages.
- ABSTRACT (plus secondary: [FloaterHormann2005] Sec. 7.3).
- Content: a least-squares Cauchy–Riemann energy. The abstract claims a unique minimum and no triangle flips.
- Priority: Medium.

### 3.3 Metadata only (verified existence), with secondary content where labelled

| Key | Citation | DOI (confirmed) | Secondary content / note | Priority |
|---|---|---|---|---|
| Hoschek1988 | Hoschek J., Intrinsic parametrization for approximation, *CAGD* 5(1):27–31, 1988 | 10.1016/0167-8396(88)90017-9 | Secondary [Wang2006] §2.1: parameter correction as a first-order approximation of foot-point computation; Bercovier & Jacob proved equivalence to Uzawa's method | Medium |
| MaKruth1995 | Ma W., Kruth J.-P., Parameterization of randomly measured points for least squares fitting of B-spline curves and surfaces, *CAD* 27(9):663–675, 1995 | 10.1016/0010-4485(94)00018-9 | Not read | High |
| MaKruth1998 | Ma W., Kruth J.-P., NURBS curve and surface fitting for reverse engineering, *Int J Adv Manuf Technol* 14:918–927, 1998 | 10.1007/BF01179082 | Secondary [Greco2018] §3.1: source of base-surface projection parameterisation | Medium |
| SarkarMenq1991 | Sarkar B., Menq C.-H., Smooth-surface approximation and reverse engineering, *CAD* 23(9):623–628, 1991 | 10.1016/0010-4485(91)90038-X | Secondary [Wang2006] §6.2: an LM-type parameter update, about 10× slower per iteration than PDM | Medium |
| Weiss2002 | Weiss V., Andor L., Renner G., Várady T., Advanced surface fitting techniques, *CAGD* 19(1):19–42, 2002 | 10.1016/S0167-8396(01)00086-3 | Secondary (search-engine summary of the abstract): single B-spline surface to point clouds; initial parameterisation; tolerance/smoothness strategy; weakly defined control points; shape-dependent knot refinement | Critical |
| Floater1997 | Floater M. S., Parametrization and smooth approximation of surface triangulations, *CAGD* 14(3):231–250, 1997 | 10.1016/S0167-8396(96)00031-3 | Secondary [FloaterHormann2005]: shape-preserving convex-combination map | High |
| Floater2003 | Floater M. S., Mean value coordinates, *CAGD* 20(1):19–27, 2003 | 10.1016/S0167-8396(03)00002-5 | Secondary [FloaterHormann2005] §6.3: weights formula | Medium |
| FloaterReimers2001 | Floater M. S., Reimers M., Meshless parameterization and surface reconstruction, *CAGD* 18(2):77–92, 2001 | 10.1016/S0167-8396(01)00013-9 | Secondary [Giannelli2023] §3.1: kNN-graph convex-combination parameterisation of clouds | Low |
| PieglTiller1997 | Piegl L., Tiller W., *The NURBS Book*, 2nd ed., Springer, 1997 | 10.1007/978-3-642-59223-2 | Not read (curve/surface approximation chapter) | High |
| PieglTiller2000 | Piegl L., Tiller W., Surface approximation to scanned data, *Visual Computer* 16:386–395, 2000 | 10.1007/PL00013393 | Secondary [ParkLee2006]: NKTP knot placement | High |
| PieglTiller2001 | Piegl L., Tiller W., Parametrization for surface fitting in reverse engineering, *CAD* 33(8):593–603, 2001 | 10.1016/S0010-4485(00)00103-2 | Secondary [Greco2018]: Coons base surface from boundary curves | High |
| HoschekLasser1993 | Hoschek J., Lasser D., *Fundamentals of Computer Aided Geometric Design*, A K Peters, 1993 | DOI: not confirmed (only reviews found in Crossref) | Not read | Low |
| Dierckx1993 | Dierckx P., *Curve and Surface Fitting with Splines*, Oxford University Press, 1993 | chapter DOIs 10.1093/oso/9780198534419.003.000x confirmed | Not read | High |
| SauxDaniel2003 | Saux E., Daniel M., An improved Hoschek intrinsic parametrization, *CAGD* 20(8):513–521, 2003 | 10.1016/j.cagd.2003.06.004 | Secondary [Giannelli2023] §3.4: Newton-like foot-point step | Low |
| Speer1998 | Speer T., Kuppe M., Hoschek J., Global reparametrization for curve approximation, *CAGD* 15(9):869–877, 1998 | 10.1016/S0167-8396(98)00024-7 | Secondary [Zheng2012] Fig. 5: the Gauss–Newton joint method was slowest | Low |
| BoLingWang2012 | Bo P., Ling R., Wang W., A revisit to fitting parametric surfaces to point clouds, *Computers & Graphics* 36(5):534–540, 2012 | 10.1016/j.cag.2012.03.036 | Secondary (search summary): TD and SD error terms converge much faster than PD for surfaces | High |
| LiuWang2008 | Liu Y., Wang W., A revisit to least squares orthogonal distance fitting of parametric curves and surfaces, *GMP 2008*, LNCS 4975:384–397 | 10.1007/978-3-540-79246-8_29 | Secondary [Zheng2012] §2: Gauss–Newton-derived error terms perform like SDM | Medium |
| DengLin2014 | Deng C., Lin H., Progressive and iterative approximation for least squares B-spline curve and surface fitting, *CAD* 47:32–44, 2014 | 10.1016/j.cad.2013.08.012 | Secondary [LinCaoZhang2018]: LSPIA convergence for nonsingular AᵀA | Medium |
| LinMaekawaDeng2018 | Lin H., Maekawa T., Deng C., Survey on geometric iterative methods and their applications, *CAD* 95:40–51, 2018 | 10.1016/j.cad.2017.10.002 | Not read | Low |
| ParkLee2007 | Park H., Lee J.-H., B-spline curve fitting based on adaptive curve refinement using dominant points, *CAD* 39(6):439–451, 2007 | 10.1016/j.cad.2006.12.006 | Journal version of [ParkLee2006] | Medium |
| Kang2015 | Kang H., Chen F., Li Y., Deng J., Yang Z., Knot calculation for spline fitting via sparse optimization, *CAD* 58:179–188, 2015 | 10.1016/j.cad.2014.08.022 | Secondary (search-engine excerpts of the abstract): two stages, a convex sparse model selects active knots, then redundant knots are removed and positions adjusted; fewer knots; recovers ground-truth knots on dense spline data | Medium |
| Li2005 | Li W., Xu S., Zhao G., Goh L. P., Adaptive knot placement in B-spline curve approximation, *CAD* 37(8):791–797, 2005 | 10.1016/j.cad.2004.09.008 | Not read | Low |
| Giannelli2012 | Giannelli C., Jüttler B., Speleers H., THB-splines: the truncated basis for hierarchical splines, *CAGD* 29(7):485–498, 2012 | 10.1016/j.cagd.2012.03.025 | Secondary [Giannelli2023] §2.2: truncation, partition of unity, same span as HB | Medium |
| Kiss2014 | Kiss G., Giannelli C., Zore U., Jüttler B., Großmann D., Barner J., Adaptive CAD model (re-)construction with THB-splines, *Graphical Models* 76(5):273–288, 2014 | 10.1016/j.gmod.2014.03.017 | Secondary [Giannelli2023] §3.2: adaptive penalised LS with thin-plate energy, error-based marking plus 2 rings, dyadic split; search summary: integration into a commercial CAD environment | High |
| Bracco2018 | Bracco C., Giannelli C., Großmann D., Sestini A., Adaptive fitting with THB-splines: error analysis and industrial applications, *CAGD* 62:239–252, 2018 | 10.1016/j.cagd.2018.03.026 | Not read | High |
| Dokken2013 | Dokken T., Lyche T., Pettersen K. F., Polynomial splines over locally refined box-partitions, *CAGD* 30(3):331–356, 2013 | 10.1016/j.cagd.2012.12.005 | LR B-splines; listed as a type in the ISO 10303-42:2021 enum | Medium |
| Varady2007 | Várady T., Facello M. A., Terék Z., Automatic extraction of surface structures in digital shape reconstruction, *CAD* 39(5):379–388, 2007 (also GMP 2006, LNCS 4077, DOI 10.1007/11802914_1) | 10.1016/j.cad.2007.02.011 | Secondary (search summary of the LNCS abstract): Morse-theory segmentation, feature skeleton curve network, edge and setback vertex blends; quadrangular and trimmed surfaces; Geomagic | High |
| Milroy1995 | Milroy M. J., Bradley C., Vickers G. W., Weir D. J., G1 continuity of B-spline surface patches in reverse engineering, *CAD* 27(6):471–478, 1995 | 10.1016/0010-4485(95)00020-R | Not read | High |
| Brujic2011 | Brujic D., Ainsworth I., Ristic M., Fast and accurate NURBS fitting for reverse engineering, *Int J Adv Manuf Technol* 54:691–700, 2011 | 10.1007/s00170-010-2947-1 | Secondary [Greco2018]: cited on the difficulty of choosing fairing weights | Medium |
| LaiHuPottmann2006 | Lai Y.-K., Hu S.-M., Pottmann H., Surface fitting based on a feature sensitive parametrization, *CAD* 38(7):800–807, 2006 | 10.1016/j.cad.2006.04.007 | Not read | Medium |
| CravenWahba1978 | Craven P., Wahba G., Smoothing noisy data with spline functions, *Numerische Mathematik* 31:377–403, 1978/79 | 10.1007/BF01404567 | Not read (GCV choice of smoothing parameter; content from memory, unverified) | Low |

### 3.4 Documentation and standards consulted (not publications)

- **[OCCT-RefMan]** OCCT 8.0.2 reference manual pages for `GeomAPI_PointsToBSpline`, `GeomAPI_PointsToBSplineSurface`, `AppDef_Variational`, `GeomPlate_BuildPlateSurface`, `GeomPlate_MakeApprox` and `BRepOffsetAPI_MakeFilling` (https://occt3d.com/dev/doc/refman/html/...). Read through fetch-tool summaries.
- **[OCCT-UG]** OCCT 8.0.2 user guides "Modeling Data" (approximation sections) and "Modeling Algorithms" (Plate, GeomFill). Only the first 100,000 characters of each page were read.
- **[OCCT-Forum2023]** "Request to support T-splines", OCCT forum archive, 14 June 2023.
- **[SciPyBisplrep]** SciPy v1.18.0 documentation of `scipy.interpolate.bisplrep` (SURFIT wrapper; smoothing factor guidance).
- **[ISO10303-42:2021]** STEP Tools rendering of ISO 10303-42:2021(E) clause 4.4.9 `locally_refined_spline_type_enum`. Also the STEP Tools `step_merged_ap_schema` pages for `locally_refined_spline_surface` (AP242/AP238).
- **[StackProbe]** [`../support/stack_capability_report.md`](../support/stack_capability_report.md) (project-internal probe results).

---

## 4. Candidate algorithms for ReShape (my recommendation)

### 4.1 Recommended initial implementation: "boundary-first, constrained, regularised least squares with parameter correction and knot insertion" for one freeform face

1. **Boundary curves first, shared between faces.**
   - Fit each segmented boundary edge (ordered polyline from the mesh) once, as a cubic B-spline curve. Use chord-length parameters, least squares with a small second-derivative fairness term, 2–5 foot-point correction iterations, and knot insertion where the error is above tolerance. Dominant-point knots are an optional upgrade [ParkLee2006].
   - Adjacent faces reuse the same curve, which gives watertight G0 by construction.
   - OCCT alternative: `GeomAPI_PointsToBSpline` with explicit parameters and DegMax = 3–5 (the default 8 is too high for CAD exchange).
   - Reason: [Pottmann2003] Ex. 1–2, [Krishnamurthy1996], [Wei2025] all fix or share boundary control points.
2. **Parameterisation of the face region.**
   - Four-sided regions: map the region's mesh to the unit square with mean-value or Floater shape-preserving convex-combination weights. Put the corners at the four curve junctions and distribute the boundary by chord length on each side. Solve one sparse system (`scipy.sparse.linalg.spsolve`).
   - Other regions: map to a convex polygon or disk (bijective by Thm. 7 of [FloaterHormann2005]), take the parameter-domain bounding rectangle, and fit an **untrimmed patch that extends beyond the region** (option a). Option b is a planar or Coons base-surface projection [Greco2018; PieglTiller2001] when the region is near-planar or near-four-sided.
   - Reason: guaranteed injectivity, linear, robust to thin triangles.
3. **Linear least squares with fixed knots.**
   - Bicubic, uniform or averaged knots, a modest initial grid (for example 8×8).
   - Data: mesh vertices plus area-weighted samples on triangles. Weights correct for non-uniform FE/CAD tessellation; give vertices higher weight for As-Is.
   - Sparse collocation matrix from `scipy.interpolate.BSpline.design_matrix` (Kronecker rows).
   - Fairness: simplified thin-plate energy (Gram matrices of 2nd derivatives) [Pottmann2003 Eq. 3; Greiner1994].
   - Boundary control rows are eliminated as known values (hard G0 constraint).
   - Solve the regularised normal equations by sparse Cholesky or `splu`, or use LSQR/LSMR.
   - λ continuation: start large, decrease by decades while monitoring the maximum error, as in [Greco2018] Eq. 17. Scale λ to the patch size so it is unit-free. The fairness term also controls the empty extension zone of trimmed patches.
4. **Parameter correction.** After each solve, project the data to the surface with vectorised Newton steps in NumPy, warm-started from the previous parameters, rather than 183 µs/point OCCT projections. Refit. Use 2–5 iterations. Apply correction only once the surface is already a reasonable fit ([Giannelli2023] Fig. 1 warns against early correction). Upgrade path: replace the PD data term by the TD term with Levenberg–Marquardt damping or by the SD term (Section 4.2).
5. **Adaptive knot insertion with a tolerance stop.**
   - Compute the maximum distance per knot span in u and v. Insert knots at the midpoints of spans exceeding tolerance (rows and columns propagate). Refit and repeat.
   - Stop when (i) the maximum point-to-surface distance ≤ tol, and (ii) the maximum surface-to-mesh distance at surface samples inside the region ≤ tol (oscillation check). Also stop at a control-point budget.
   - Tolerance: derived from the mesh's estimated chordal deviation for CAD tessellations; from a user deformation tolerance for FEA As-Is.
6. **B-Rep construction.**
   - Create `Geom_BSplineSurface` directly from poles and knots.
   - Compute pcurves of the shared boundary curves by projection (`ShapeConstruct_ProjectCurveOnSurface`) or from the parameterisation.
   - Build the face with `BRepBuilderAPI_MakeFace(surface, wire)`, sew, and run `BRepCheck`.
   - Validate deviations again with `BRepExtrema`/projection.
   - Export STEP via OCCT (tensor-product NURBS only).

Why this first: every step is linear or a well-understood projection, deterministic, explainable and implementable with the existing stack. It matches what the reviewed industrial THB and IGA works use (penalised least squares plus parameter correction plus error-driven refinement). It keeps one face per segmented region, matching how CAD models are structured.

### 4.2 Alternatives (implement when the first version shows the need)

- **Gridded route (Krishnamurthy style).** Resample the parameterised region on a regular (u,v) grid by barycentric lookup in the parameter-domain triangulation. Then call `GeomAPI_PointsToBSplineSurface` (DegMax 3–5, Tol3D) or SciPy `RectBivariateSpline`/`bisplrep`. Fast and simple, but only for four-sided regions, and the grid hides the original data weights.
- **Squared-distance (active surface) refinement** [Pottmann2003]. Use it when the parameterisation is poor (long thin or highly curved regions). Start from the step-3 result and iterate with SD or TD error terms. This avoids reliance on foot-point parameters and converges faster than PDM according to the curve evidence [Wang2006] and the surface evidence of [BoLingWang2012] (abstract-level).
- **GeomPlate / MakeFilling** for small N-sided regions (corner blends, holes, setback vertices) and wherever **G1/G2 to neighbouring faces** is required. Supply mesh points as point constraints and boundary edges with GeomAbs_G1. Read back G0Error/G1Error and reject results above tolerance. The documented limits are approximation "if possible", silently ignored incompatible constraints, and an initial surface that must have orthogonal coordinates.
- **G1 between least-squares patches.** If knot vectors along a shared edge match, add linear equality constraints on the two control rows next to the edge (collinearity with a fixed ratio per [Krishnamurthy1996] Sec. 6, the C1-type special case of G1), solved by KKT or elimination. At multi-patch vertices, handle the vertex-enclosure constraints [Peters2002] or fall back to G1 within tolerance via MakeFilling.
- **FITPACK `bisplrep`/`LSQBivariateSpline`** as a quick baseline or initialiser for height-field-like regions (automatic knots by smoothing factor).
- **LSPIA** as a drop-in solver for very large or rank-deficient systems [LinCaoZhang2018].

### 4.3 Future improvements

- **Local refinement.** THB-spline fitting via pygismo (G+Smo, MPL-2.0) or an own implementation [Giannelli2023; Kiss2014]. Convert to tensor-product patches (refine to the finest level, or split) before OCCT/STEP export, since OCCT 8.0 has no hierarchical/T-spline class. Revisit when OCCT (or another kernel) supports the ISO 10303-42:2021 `locally_refined_spline_surface`.
- **Quad-layout multi-patch fitting for large, complex freeform regions.** Field-aligned quad layout (QuadriFlow-style, [Wei2025]; surveys [Bommes2013; Campen2017]), then per-patch Floater parameterisation and conforming least squares, then G1 constraints or plate-based G1 repair. Note that [Wei2025] stops at C0.
- **Joint optimisation** of control points and parameters with L-BFGS (`scipy.optimize.minimize(method='L-BFGS-B')`) for speed on large problems [Zheng2012], extended to surfaces (unproven in the literature read).
- **Knot placement by dominant points or sparse optimisation** [ParkLee2006; Kang2015] for boundary curves, and as a seed for surface knot lines.
- **Learned methods** ([Sharma2020], [DevaPrasad2022], [Laube2018]): not recommended. They need ML frameworks, are evaluated at Chamfer-level accuracy against learned baselines rather than classical least squares, and ParSeNet itself falls back on classical least squares for the final surface.

---

## 5. Acquisition requests

| # | Title | Authors, year, venue | DOI / publisher link | OA link | Why it matters / problem | Priority |
|---|---|---|---|---|---|---|
| 1 | Advanced surface fitting techniques | Weiss V., Andor L., Renner G., Várady T., 2002, *CAGD* 19(1):19–42 | 10.1016/S0167-8396(01)00086-3; https://doi.org/10.1016/S0167-8396(01)00086-3 | none found (SZTAKI eprint has no full text) | The industrial reference for single-surface fitting: initial parameterisation, tolerance vs smoothness strategy, extension beyond boundaries, shape-dependent knot refinement. Problem: freeform face fitting (A, B, C, E) | Critical |
| 2 | Adaptive CAD model (re-)construction with THB-splines | Kiss G. et al., 2014, *Graphical Models* 76(5):273–288 | 10.1016/j.gmod.2014.03.017 | JKU preprint "GMP-preprint.pdf" at dk-compmath.jku.at (unreachable here) | Adaptive THB fitting and its integration into a commercial CAD system; how THB results are exported (D) | High |
| 3 | Adaptive fitting with THB-splines: error analysis and industrial applications | Bracco C., Giannelli C., Großmann D., Sestini A., 2018, *CAGD* 62:239–252 | 10.1016/j.cagd.2018.03.026 | none found | Error analysis and refinement rules (C, F) | High |
| 4 | A revisit to fitting parametric surfaces to point clouds | Bo P., Ling R., Wang W., 2012, *Computers & Graphics* 36(5):534–540 | 10.1016/j.cag.2012.03.036 | none found | The surface-case PDM/TDM/SDM comparison (A) | High |
| 5 | Parameterization of randomly measured points for least squares fitting of B-spline curves and surfaces | Ma W., Kruth J.-P., 1995, *CAD* 27(9):663–675 | 10.1016/0010-4485(94)00018-9 | none | Base-surface parameterisation of scattered data (B) | High |
| 6 | G1 continuity of B-spline surface patches in reverse engineering | Milroy M. J. et al., 1995, *CAD* 27(6):471–478 | 10.1016/0010-4485(95)00020-R | none | Constraint formulation of G1 between fitted patches (E) | High |
| 7 | Parametrization for surface fitting in reverse engineering; Surface approximation to scanned data | Piegl L., Tiller W., 2001 *CAD* 33(8):593–603; 2000 *Visual Computer* 16:386–395 | 10.1016/S0010-4485(00)00103-2; 10.1007/PL00013393 | none | Base surfaces from boundary curves; knot placement (NKTP) (B, C) | High |
| 8 | An advanced NURBS fitting procedure for post-processing of grid-based shape optimizations | Becker G., Schäfer M., Jameson A., 2011, AIAA 2011-891 | 10.2514/6.2011-891 | none | Closest to ReShape's optimisation/FEA-output use case (As-Is) | High |
| 9 | Automatic extraction of surface structures in digital shape reconstruction | Várady T., Facello M. A., Terék Z., 2007, *CAD* 39(5):379–388 | 10.1016/j.cad.2007.02.011 | none | Patch structure (primary surfaces, feature skeleton, vertex blends) for patch-network layout (E) | High |
| 10 | Parametrization and smooth approximation of surface triangulations | Floater M. S., 1997, *CAGD* 14(3):231–250 | 10.1016/S0167-8396(96)00031-3 | none | Exact shape-preserving weights and the smoothing step used after parameterisation (B) | High |
| 11 | The NURBS Book (2nd ed.), Ch. 9 Curve and surface fitting | Piegl L., Tiller W., 1997, Springer | 10.1007/978-3-642-59223-2 | none | Reference algorithms for least-squares fitting, knot averaging and error-bounded approximation (A, C) | High |
| 12 | Curve and Surface Fitting with Splines | Dierckx P., 1993, Oxford University Press | e.g. 10.1093/oso/9780198534419.003.0005 | none | Theory of FITPACK smoothing/knot placement used by SciPy (A, C) | High |
| 13 | Geometric continuity (printed version) | Peters J., 2002, Handbook of CAGD, pp. 193–227 | 10.1016/B978-044451104-1/50009-5 | draft at cise.ufl.edu (formulas illegible after extraction) | Clean G1/vertex-enclosure formulas (E) | High |
| 14 | Polynomial splines over locally refined box-partitions | Dokken T., Lyche T., Pettersen K. F., 2013, *CAGD* 30(3):331–356 | 10.1016/j.cagd.2012.12.005 | none | LR B-splines; now an ISO 10303-42:2021 type (D) | Medium |
| 15 | Knot calculation for spline fitting via sparse optimization | Kang H. et al., 2015, *CAD* 58:179–188 | 10.1016/j.cad.2014.08.022 | none verified (an unverified third-party mirror exists) | Knot selection (C) | Medium |
| 16 | B-spline curve fitting based on adaptive curve refinement using dominant points | Park H., Lee J.-H., 2007, *CAD* 39(6):439–451 | 10.1016/j.cad.2006.12.006 | none | Full method and evaluation behind the 2006 short paper (C) | Medium |
| 17 | Fast and accurate NURBS fitting for reverse engineering | Brujic D., Ainsworth I., Ristic M., 2011, *Int J Adv Manuf Technol* 54:691–700 | 10.1007/s00170-010-2947-1 | none | Fairing-weight selection and NURBS weight fitting (A, F) | Medium |
| 18 | Variational design and fairing of spline surfaces | Greiner G., 1994, *CGF* 13(3):143–154 | 10.1111/1467-8659.1330143 | none | Exact simplified thin-plate/MVC functionals (A) | Medium |
| 19 | Progressive and iterative approximation for least squares B-spline curve and surface fitting | Deng C., Lin H., 2014, *CAD* 47:32–44 | 10.1016/j.cad.2013.08.012 | none | Iterative LS solver for large data (A, F) | Medium |
| 20 | Partitioning surfaces into quadrilateral patches: a survey | Campen M., 2017, *CGF* 36(8):567–588 | 10.1111/cgf.13153 | none verified | Quad-layout methods for patch networks (E) | Medium |
| 21 | Surface fitting based on a feature sensitive parametrization | Lai Y.-K., Hu S.-M., Pottmann H., 2006, *CAD* 38(7):800–807 | 10.1016/j.cad.2006.04.007 | none | Parameterisation that concentrates DOFs near features (B, C) | Medium |
| 22 | THB-splines: the truncated basis for hierarchical splines | Giannelli C., Jüttler B., Speleers H., 2012, *CAGD* 29(7):485–498 | 10.1016/j.cagd.2012.03.025 | ag.jku.at/pubs/2012gjs.pdf (unreachable here) | Basis properties (D) | Low |

---

## 6. Open questions and contradictions

1. **LSCM injectivity.** The LSCM abstract [Levy2002] says the method "cannot generate triangle flips". The survey [FloaterHormann2005, Sec. 7.3] says it may generate folded triangles and that no sufficient conditions for injectivity are known. For ReShape, prefer fixed-convex-boundary convex-combination maps, which have a proof of bijectivity.
2. **Parameter correction helps or hurts.** [Wang2006] presents PDM-type correction as slow and prone to poor local minima, while it remains the industrial default ([Giannelli2023] even benchmarks it against Parasolid). [Giannelli2023] shows it cutting DOFs by about 70% while increasing the maximum error and occasionally causing self-intersection on coarse initial fits. Whether SD/TD terms keep the DOF savings without those risks on surfaces has not been shown in the sources read ([BoLingWang2012] is not read).
3. **Smoothing weight.** No source offers an automatic rule suitable for noise-free but systematically faceted meshes. [Greco2018] uses trial and error. FITPACK/GCV-type rules assume random noise of known or estimable variance. This gap matters most for ReShape's tessellated CAD inputs.
4. **Exchange of locally refined splines.** [Xiao2016] (2016) says STEP had only NURBS. ISO 10303-42:2021 now contains `locally_refined_spline_surface` with T-spline, hierarchical and LR types. Open: which kernels and CAD systems (including OCCT 8.0's STEP translator) read and write these entities. A 2023 OCCT forum request suggests OCCT does not. Until verified, THB/T-spline results must be converted to tensor-product patches.
5. **Continuity target.** [Wei2025] accepts C0 multi-patch output. [Krishnamurthy1996] achieves G1 by post-hoc stitching that ignores data error. CAD practice is described as continuity within tolerances [Krishnamurthy1996, Sec. 6]. No source read quantifies how much accuracy is lost when G1 is imposed exactly on fitted patches versus approximately.
6. **Default degrees in OCCT.** OCCT approximators default to DegMax = 8 (PointsToBSpline/Surface, MakeFilling MaxDeg 8, MakeApprox in the stack probe returning degree 7–8). Most fitting literature uses cubics. The effect of high-degree patches on downstream CAD editing and exchange is not studied in the sources read.
7. **Learned versus classical.** The learned methods read ([Sharma2020], [DevaPrasad2022]) are not benchmarked against classical least squares at CAD tolerances, and ParSeNet's final surfaces come from classical least squares. A head-to-head comparison is missing.
8. **Coarse FE meshes.** None of the read papers targets coarse, noise-free, non-uniform FE surface meshes, or the As-Is requirement that nodal positions be honoured. Data weighting (vertices versus facet samples), tolerance setting from element size, and over-smoothing of real deformation need ReShape's own experiments.
9. **OCCT documentation gaps.** The `BRepOffsetAPI_MakeFilling::G2Error()` description appears copied from G1Error. `GeomPlate_MakeApprox` guarantees nothing ("if possible"). MakeFilling silently ignores incompatible constraints. Results must therefore always be checked by independent distance and angle measurements.
10. **Documentation version.** The documentation read is OCCT 8.0.2; the installed version is 8.0.1. Signatures were not re-checked against 8.0.1 headers.
