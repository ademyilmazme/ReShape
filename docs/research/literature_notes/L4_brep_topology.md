# L4: B-Rep topology reconstruction

Scope: going from a segmented triangle mesh with one fitted surface per region to trimmed faces, edges, vertices, a sewn closed shell and a valid solid. Prepared 2026-12-14 for the ReShape literature review.

Legend for access levels: FULL (full text read), PARTIAL (named parts read), ABSTRACT (abstract only), METADATA (bibliographic record only). "Known [Kn]" means paper n of the local collection listed in the brief. Those papers are not re-reviewed here. I consulted their topology sections in the local text copies only to anchor the synthesis.

---

## 1. Scope and search log

### Questions covered
A: how topology is obtained (region adjacency, surface intersection, cell complex or CSG, learned chain complex). B: edge geometry. C: vertices, loops, pcurves, seams. D: tolerances, sewing, healing. E: valid closed solids and fall-backs. F: OpenCascade (OCCT) specifics.

### Tools and sources
- **Crossref API.** Used to verify existence, DOI and pages. The first batch returned HTTP 429. With 1.5 s throttling and retries, all later queries succeeded.
- **OpenAlex API.** Used for DOI lookups, open-access locations, abstracts (inverted index) and 2014+ keyword searches. Works.
- **arXiv API.** Used for title searches and abstracts. Works.
- **Semantic Scholar API.** Every query failed with rate limiting.
- **GitHub API.** Rate-limited. I read repository licences from the GitHub web pages with WebFetch instead.
- **WebSearch and WebFetch.** Used for full texts.
- **Full texts read:**
  - ar5iv HTML: ComplexGen.
  - arXiv HTML: Split-and-Fit, BRepFacetGen.
  - cad-journal.net open PDFs: Várady 2008, Patrikalakis et al. 2004, Vaitkus and Várady 2019.
  - AIMS open PDF: Hube et al. 2023.
  - OUP open PDF: Park et al. 2019.
  - PMC HTML: Marussig and Hughes 2018, first 100k of 380k characters.
  - Fisher's HTML pages at Edinburgh.
  - Google Patents: US11016470B2.
  - CGAL 6.2.1 manual pages: PolyFit and Kinetic Surface Reconstruction.
- **OCCT documentation.** dev.opencascade.org/doc now redirects with HTTP 301 to occt3d.com/dev/doc. The pages state OCCT 8.0.2, while the installed version is 8.0.1. Pages read:
  - Modeling Algorithms guide (read fully, in two parts).
  - Shape Healing guide (read fully, in two parts).
  - Boolean Operations specification (read fully).
  - BRep format specification (topology section).
  - Reference pages for BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepCheck_Analyzer, ShapeUpgrade_UnifySameDomain, GeomAPI_IntSS, IntAna_QuadQuadGeo, BOPAlgo_BuilderSolid, BOPAlgo_MakerVolume, BOPAlgo_CellsBuilder, BRepAlgoAPI_Section, BRepLib, ShapeFix_Face, ShapeFix_Solid and ShapeFix_Shape.
  - I fetched the reference pages with curl and stripped them to text in my work folder.
- **Local collection texts.** Read only for the topology steps of K1 (Bénière 2013), K3 (Benkő 2001), K11 (Point2CAD) and K2 (Zhao 2024).
- **Stack capability report** ([`../support/stack_capability_report.md`](../support/stack_capability_report.md)). Used for OCCT behaviour on test geometry.
- **Environment check.** `scipy.optimize.milp` exists in the project's Python 3.14.11 / SciPy 1.18.1 (`hasattr` returned True).

### Blocked or failed (no circumvention attempted)
- ACM Digital Library returned HTTP 403 to both WebFetch and curl. This blocked Jackson 1995, Shapiro and Vossler 1993, InverseCSG, SED-Net and Kinetic Shape Reconstruction, even though OpenAlex lists several of them as free.
- HAL (Kinetic Shape Reconstruction PDF) showed an Anubis bot block.
- Cardiff ORCA (Kós, Martin, Várady 2000 open PDF) returned HTTP 403.
- CVF open access (PolyFit PDF) returned HTTP 403.
- ScienceDirect (Chen et al. 2026) returned HTTP 403.
- SSRN (Liu et al. 2024) returned HTTP 403.
- The Iowa State CNDE poster was rejected.
- The MIT hyperbook (Patrikalakis, Maekawa, Cho) has script-obfuscated chapter links, so I read only the table of contents.

### Main queries
- Seed titles verbatim on Crossref.
- OpenAlex: "B-rep reconstruction mesh reverse engineering topology", "point cloud to B-rep CAD reconstruction", "mesh to CAD conversion analytic surfaces watertight", "finite element mesh to CAD model reconstruction deformed geometry".
- arXiv: `abs:"B-rep" AND abs:"point cloud" AND abs:reconstruction`, `abs:"chain complex" AND abs:CAD`, `ti:"boundary representation" AND abs:reconstruct`.
- Web: "triangle mesh to B-rep conversion analytic surfaces ...", "Topology preserving fitting of trimmed NURBS", "Butlin Stops CAD data repair".
- Crossref for SSI classics: Barnhill–Kersey, Miller–Goldman, Krishnan–Manocha, Dupont et al.
- Crossref for tolerant-modelling classics: Jackson, Qi–Shapiro, Bischoff–Kobbelt, Sederberg.

### Seed verification results
- **All seeds exist except one.** Butlin and Stops 1996 ("CAD data repair") could not be confirmed. Only a secondary mention in a web-search summary was found.
- **Fisher 2004:** exists (CAD 36:501-510). An earlier GMP 2002 version also exists.
- **Buchele and Crawford:** CAD 36(11) 2004, with an earlier ACM SM 2003 version.
- **Wu, Xu, Wang 2018:** the seed's author list "Wu, Xiao, Zheng" is wrong. Crossref gives Qingxian Wu, Kai Xu, Jun Wang (CGF 37(5)).
- **Liu et al. 2024 Split-and-Fit:** first author Yilin Liu (Crossref: Liu, Chen, Pan, Cohen-Or, Zhang, Huang).
- **Huang and Menq 2001 / 2002:** both confirmed (IEEE TRA 17(3); JCISE 2(3)).
- **Patrikalakis and Maekawa 2002:** Springer DOI confirmed.
- **Hoffmann 1989:** verified through a library catalogue only (Morgan Kaufmann, xxi+338 pp.).

---

## 2. Topic synthesis

### 2.1 Four ways to obtain topology

**(1) Topology from the segmentation's region adjacency graph (RAG).** This is the classical engineering route and the best documented.

- **Benkő, Martin and Várady [K3]** first "fatten" the regions until every triangle is classified, then read the topology directly from the mesh:
  - mesh edges shared by two regions form polylines, which become model edges;
  - mesh vertices shared by three or more regions at polyline ends become model vertices;
  - connected triangle sets become faces.
- **Geometry on that topology (K3).** Sharp edges come from surface-surface intersection (SSI). Smooth edges come from constrained fitting, because SSI "is likely to fail" there. Vertices come from curve-surface intersection.
- **More than three edges at a vertex (K3).** The fattened topology can disagree with the geometry. K3 orders the intersections along the edge and inserts a short edge.
- **Stitching (K3)** is then "quite a straightforward process", because every edge of a face loop is shared by exactly one edge of a neighbour.
- **Huang and Menq [HuangMenq2002]** (ABSTRACT) follow the same order. They build a watertight mesh, segment it, extract the "manifold topology" between surfaces, compute the geometry, and assemble the result in ACIS.
- **Várady's functional decomposition [Varady2008]** (FULL; technical detail in [Varady2007], METADATA only) is the most mature version.
  - A Morse-complex segmentation gives regions whose ragged boundaries are covered by triangle strips ("separator sets"). A smooth "feature skeleton" is traced through the separators.
  - Contours are classified as sharp (single edges, computed by SSI) or smooth (replaced by connecting features such as fillets). Corners become setback vertex blends.
  - Várady stresses that this "always processes a topologically valid structure of regions". Primary faces are trimmed by the boundaries of the fitted transition surfaces, so final trimming and stitching is "fairly straightforward".
- **Bénière et al. [K1].** They build an adjacency graph, intersect only adjacent primitive pairs in OCCT, and validate each intersection curve against the mesh points the two primitives share. A junction vertex is accepted only if its three primitives form a 3-cycle in the adjacency graph. Wires are assembled by a minimum-weight path search.
- **Recent learned pipelines use the same pattern.** Point2CAD [K11] intersects adjacent surfaces. BRepFacetGen [Hui2026] (PARTIAL) produces a face segmentation and then delegates fitting and topology to Point2CAD.
- **What family (1) needs.** A segmentation that covers the mesh and has the right region count. It then gives exactly one CAD face per region.
- **Typical failure modes:**
  - vertices with more than three edges, which noise turns into short spurious edges [K3; Varady2008 §4];
  - tiny or sliver regions;
  - regions that touch only at a point;
  - smooth boundaries where SSI is ill-conditioned (§2.2).

**(2) Topology from intersections of extended fitted surfaces.**
- **Pure form.** Intersect all extended surfaces and let faces emerge from the arrangement of the curves. I did not find any system that uses this without adjacency information, because all-pairs SSI produces spurious branches.
- **The hybrid form is universal.** The RAG decides which pairs to intersect. The mesh boundary polyline or the shared points then select the branch: K1 validates with common points, and [Liu2024SF] (FULL, Alg. 4) keeps the intersection curve closest to the common points.
- **Split-and-Fit's thresholds** for deciding adjacency (Table 6): ε2 = 0.02 for surfaces and ε3 = 0.05 for curves on normalised shapes.
- **Freeform intersections.** Point2CAD [K11] replaces analytic intersection of freeform patches with intersection of their triangulations, because analytic intersection of freeform surfaces is complicated and potentially unstable.

**(3) Arrangement or cell-complex formulations with inside/outside labelling, including CSG.**
- **PolyFit [NanWonka2017]** (ABSTRACT, plus the CGAL manual) intersects all detected planes pairwise into candidate faces and selects a subset by binary linear programming (data fitting, complexity, coverage).
  - The hard constraint is that every candidate edge has 0 or 2 selected incident faces, which guarantees a watertight 2-manifold.
  - The cost is a huge candidate set. The integer program dominates runtime beyond about 5,000 candidates (CGAL manual).
- **Kinetic Shape Reconstruction [Bauchet2020]** (ABSTRACT, plus the CGAL manual) replaces the exhaustive arrangement with a kinetic partition, in which polygons grow until they collide.
  - Cells are labelled by min-cut on E(l) = (1−λ)D(l) + λU(l). D is the inlier points' inside/outside votes; U = (I/A)·Σ a_ij(1−δ(l_i,l_j)) penalises surface area.
  - The output is watertight but, per CGAL, not guaranteed 2-manifold.
- **Both are planar-only.** A missing primitive makes a cell disappear or expand.
- **The curved-surface version is CSG or half-space conversion:**
  - Shapiro and Vossler [ShapiroVossler1993] (ABSTRACT) show that converting a B-rep to CSG needs extra separating half-spaces whose boundaries do not appear on the solid. They give a complete construction only for faces on convex surfaces, and call the general curved case "poorly understood".
  - Buchele and Crawford [BucheleCrawford2004] (METADATA) build half-space CSG trees from implicit B-reps.
  - InverseCSG [Du2018] (ABSTRACT) poses the problem as program synthesis.
  - Wu et al. [Wu2018] (ABSTRACT) select bounded primitive candidates by binary optimisation.
  - Fayolle and Pasko [FayollePasko2016] (METADATA) use evolutionary search.
- **The OCCT equivalent is available in ReShape's stack.**
  - The General Fuse algorithm splits any set of shapes into parts with shared sub-shapes.
  - BOPAlgo_CellsBuilder lets the caller keep or discard cells and merge cells of the same material.
  - BOPAlgo_MakerVolume builds "elementary volumes (solids)" from connected, intersecting or nested shapes, and "creates only closed solids". The capability probe built a valid solid of the expected volume (6000) from loose faces.
- **Strength of family (3):** validity by construction.
- **Weaknesses:**
  - It needs every bounding surface, including all fillets.
  - It cannot represent a face that is not supported by a closed arrangement.
  - Tangent (smooth) contacts are degenerate inputs to an arrangement. Near-tangent surfaces create slivers or missed cells.

**(4) Learned topology.**
- **ComplexGen [Guo2022]** (FULL) predicts a B-rep chain complex directly: existence vectors for corners, curves and patches, and adjacency matrices FE, EV and FV.
  - Validity constraints (Eqs. 2–4): Σ_i FE[i,j] = 2E[j] (every curve bounds two patches); Σ_j EV[i,j] = 2E[i]O[i] (an open curve has two corners, a closed one none); FE·EV = 2FV (patch boundaries close).
  - An integer linear program (ILP, Gurobi) maximises w·F_topo + (1−w)·F_geom under these constraints. It solved all but one of 3k test samples and removed all topological inconsistency, at a small cost in curve accuracy.
- **Split-and-Fit [Liu2024SF]** (FULL) learns a Voronoi partition of space by the primitives (boundary voxels on a 256³ unsigned-distance grid). It fits one analytic primitive per cell and gets curves and vertices by intersecting adjacent ones. B-splines are not reconstructed.
- **Edge-first networks** predict feature curves that could seed family (1): PIE-NET [Wang2020], NerVE [Zhu2023], DEF [Matveev2022] and SED-Net [Li2023] (all ABSTRACT).
- **None of the learned papers reports how many outputs pass a kernel validity check or form closed solids.** None describes a STEP or kernel export. All are trained on ABC point clouds, and ReShape's stack has no ML framework.

**Published comparisons** (numbers in §3.1):
- On ComplexGen's Table 3 (clean ABC point clouds), ComplexGen has the lowest patch-to-patch topology error (0.191 vs HPNet 0.343 and ParSeNet 0.376) but a higher residual (0.019 vs 0.009).
- On Split-and-Fit's Table 2, Split-and-Fit has the best FE/EV topology F1 (0.778/0.753), ahead of HPNet+Point2CAD (0.739/0.674) and ComplexGen (0.599/0.572).
- BRepFacetGen's Table 2 uses another protocol and gives very different absolute values. Cross-paper rankings are therefore not reliable (§6).

### 2.2 Edge geometry
- **Analytic pairs.**
  - Plane–quadric intersections are conics.
  - Quadric–quadric intersections are in general degree-4 space curves.
  - OCCT's IntAna_QuadQuadGeo returns closed forms for natural quadrics: one point, one or two lines, a point and a line, a circle, an ellipse, a parabola, or one or two hyperbolas. It also has plane, cylinder, cone and sphere constructors against a torus.
  - It returns NoGeometricSolution when "an analytic algorithm" (IntAna_IntQuadQuad) is needed.
  - Its tolerances are explicit. For plane–cylinder, TolAng decides parallelism, and Tol decides whether an ellipse within Tol of a circle is reported as a circle.
  - GeomAPI_IntSS, according to the stack report: plane×cylinder gives circle, ellipse or two lines; plane×sphere and plane×cone give circles; cylinder×cylinder with unequal radii gives B-splines; equal radii give ellipses.
  - The literature has dedicated geometric algorithms for detecting all conic components of quadric pairs [MillerGoldman1995] (METADATA).
- **General parametric pairs** [Patrikalakis2004] (FULL; also [Marussig2018] §3.1, PARTIAL):
  - Lattice methods can miss small features, and subdivision is slow at high precision.
  - **Marching** traces each branch from a start point. Border points plus "collinear normal points" ((p_σ×p_t)·q_u = (p_σ×p_t)·q_v = (p−q)·p_σ = (p−q)·p_t = 0, Eq. 4) give a start on every loop and every singular point. The transversal direction is c′ = (P×Q)/|P×Q|, with P = p_σ×p_t and Q = q_u×q_v (Eq. 8).
  - **At a tangential intersection,** P×Q vanishes. Equating normal curvatures gives the quadratic b11σ′² + 2b12σ′t′ + b22t′² = 0 (Eq. 13). Its discriminant d = b12² − b11b22 classifies the contact:
    - d < 0: isolated contact point;
    - d > 0: branching;
    - d = 0 with non-zero coefficients: a tangential curve;
    - all coefficients zero: contact of at least second order.
  - Conventional ODE marching (Runge–Kutta, Adams) strays or loops near such points. Validated interval ODE solvers fix this but are not available in the stack.
- **Robust lower-dimensional formulations:** Krishnan and Manocha [KrishnanManocha1997] (ABSTRACT).
- **Why exact trimmed geometry cannot be closed** [Marussig2018]:
  - The intersection of two bicubic patches has algebraic degree 324.
  - CAD systems store approximations. The model-space curve and the two parameter-space trims are computed separately, with "no connection" between them, so "gaps and overlaps may occur".
- **Choosing the right branch.**
  - Every reconstruction system I read uses the mesh evidence: common points [K1], closest curve to shared points [Liu2024SF], or a bounding box from the boundary polyline [K3].
  - For a clean CAD or FE mesh, the boundary polyline between two regions is an exact sample of the true edge, up to the chord error. Branch selection by Hausdorff distance to that polyline is therefore well-founded (my inference).
- **Smooth (tangent-continuous) transitions are the hard case:**
  - The stack report shows OCCT GeomAPI_IntSS on a plane tangent to a cylinder returning 1 curve at exact tangency, 2 curves when the plane cuts 1e-6 into the cylinder, and 0 curves when it is 1e-6 away.
  - A fitted fillet is never exactly tangent, so SSI is ill-posed there.
- **Alternatives used in the literature:**
  - **Constrained fitting that makes the smooth edge a by-product.** [K3] for sweeps and multiple smooth regions; constrained fitting [K9].
  - **Blend-specific construction.** The connecting surface is fitted with prescribed tangency, and its boundaries become the primaries' trims [Varady2008 Steps 3, 7]. Rolling-ball fillets are recovered by intersecting offset primary surfaces (spine) and iterating the radius, or by "maximum ball" radius estimates [Kos2000; secondary: K3 §6]. K3 hands the radius to the solid modeller instead of building the blend itself.
  - **Fitting the boundary polyline.** Park et al. [Park2019] (FULL) interpolate B-spline boundary curves through the boundary vertices between corner points, then fit a Coons-initialised trimmed B-spline. K3 does the same for silhouette edges.
  - **Snapping and perfecting.** Align axes, round radii, enforce tangency within positional and angular tolerances [Varady2008 Step 6].
  - The differential geometry of tangential intersection curves is treated in [YeMaekawa1999] and in [PatrikalakisMaekawa2002] ch. 6 (both METADATA, plus the hyperbook table of contents).

### 2.3 Vertices, loops, pcurves, seams
- **Vertices.**
  - Three-surface vertices are well defined: curve–surface intersection [K3], three planes in closed form (IntAna_Int3Pln is available), or Newton iteration.
  - At a smooth edge, the smooth edge curve is intersected with the third surface [K3].
  - Fully smooth vertices come from constrained fitting or curve–curve intersection [K3].
  - Point2CAD and Split-and-Fit (Alg. 6) intersect adjacent edge curves and keep the candidate nearest to both curves.
  - For vertices with four or more edges, noise breaks the common point:
    - K3 orders intersections and inserts the short edge.
    - Várady notes that a constrained fit forcing a common point is "not so easy" for curved types and leads to "over-constrained" systems [Varady2008 §4].
    - OCCT tolerates small mismatches by enlarging vertex tolerance. Its BOP specification warns that vertex tolerances used to bridge gaps leave edge trajectories undefined, which can make face building fail.
- **Loops.**
  - BRepCheck requires that wires of a face be closed and not self-intersect, and that "one wire which contains all other wires" exists.
  - K1 builds one outer and zero or more inner wires per primitive by path search.
  - Park et al. state that their method handles only regions "that have no inner holes".
- **Pcurves.**
  - For a non-planar surface, BRepBuilderAPI_MakeFace(surface, wire) needs pcurves on every edge already, "otherwise the wrong shape will be created" (OCCT reference). It projects them itself only for planes.
  - Inside a face, BRepCheck requires SameParameter and checks |C(t) − S(P(t))| ≤ edge tolerance.
  - Tools: BRepLib::BuildPCurveForEdgeOnPlane, BRepLib::SameParameter, ShapeFix_Wire FixAddPCurve, ShapeConstruct_ProjectCurveOnSurface.
  - On planes, cylinders and cones, lines and circles have closed-form pcurves, so building them directly avoids projection error (my inference).
  - Marussig and Hughes hold that trims must be defined in parameter space [Marussig2018 §3.2.1].
- **Periodic surfaces and seams.**
  - The BREP format stores an edge on a closed surface with two 2D curves (representation type 3).
  - ShapeFix_Face inserts missing seams (FixMissingSeamMode, default True). It shifts inner-wire pcurves by whole periods.
  - ShapeFix_Face adds natural bounds for sphere or torus faces when needed (FixAddNaturalBoundMode). It never reverses the single wire of a sphere or torus face when natural bounds will be added.
  - Closed faces without boundary (a full sphere, a torus) are built from the surface with natural bounds (MakeFace(surface)).

### 2.4 Tolerances, sewing, healing, validity
- **OCCT is a tolerance-based kernel (BREP format specification):**
  - vertex tolerance: maximum distance from the vertex to its representations;
  - edge tolerance: maximum distance from the edge to its representations (3D curve and pcurves on each face);
  - face tolerance: maximum distance from the face to its surface.
- **Boolean interference rules.** Two shapes interfere when the distance between their underlying geometries is at most the sum of their tolerances. Tolerances only grow: for a vertex on an edge, Tol(V) = max(Tol(V), D + Tol(E)) (BOP specification §§ on interferences).
- **Tolerance propagation.** BRepLib::UpdateTolerances replaces each face, edge and vertex tolerance with the maximum over connected shapes. The commonly quoted rule Tol(V) ≥ Tol(E) ≥ Tol(F) is from memory, unverified: I did not find it stated in the pages I read, though it is consistent with UpdateTolerances.
- **Sewing, ShapeFix and BRepCheck** (details in §3.5). Sewing merges coincident free boundaries within a working tolerance (default 1e-6) without changing geometry, and does not fill gaps. A large tolerance sews wrong neighbours. ShapeFix tolerances default to 1e-7, and fixes needing more than MaxTolerance are skipped. BRepCheck_Analyzer checks topology rules and SameParameter consistency.
- **Literature view of tolerances.**
  - Marussig and Hughes conclude that "tolerances cannot guarantee robust algorithms".
  - They report ACIS defaults of 1e-6 for point comparison and 1e-3 for approximate-to-exact differences (secondary in [Marussig2018]).
  - They recommend that topological decisions use a precision tighter than that of the input data.
  - Hoffmann [Hoffmann2001] (ABSTRACT) traces robustness failures to ambiguous incidence decisions.
  - Gu et al. [Gu2001] (ABSTRACT) found geometry errors more common than topology errors in 140 industrial parts, and link errors to "inconsistent system accuracy settings".
  - Jackson's local-tolerance B-rep [Jackson1995] and Qi and Shapiro's ε-topology [QiShapiro2006] are the theory sources, but I could read only their metadata.
  - Sederberg et al. [Sederberg2008] (ABSTRACT) remove gaps altogether by converting trimmed NURBS to one watertight T-spline.
- **How reconstruction systems choose tolerances (as read):**
  - K3 grows regions within a distance tolerance and leaves the remaining "threshold and tolerance values" to the user.
  - Várady snaps with "positional and angular tolerances" and fits free-form surfaces to a "prescribed tolerance value".
  - K1 sets parameters proportional to the maximum or mean mesh edge length.
  - The learned methods use fixed thresholds on unit-normalised shapes (ComplexGen 0.02 and 0.03; Split-and-Fit 0.001, 0.02 and 0.05).
  - Autodesk's patent [Marinov2021pat] refines the boundary of a fitted surface to a tight tolerance tied to the kernel resolution, freezes the boundary control points, and fits the interior to a tolerance at least ten times looser.

### 2.5 Avoiding one face per triangle; guaranteeing a valid solid; fall-backs
- **One face per region.** One CAD face per triangle arises only when the mesh is converted facet by facet. In the probe, BRepBuilderAPI_MakeShapeOnMesh gave 126 planar faces for 126 triangles. ShapeUpgrade_UnifySameDomain merged a 12-face triangulated box into 6 faces.
- **UnifySameDomain details.** It merges only faces on "coincident surfaces" within a linear tolerance (default Precision::Confusion(), used as chord error) and an angular tolerance (default Precision::Angular()). It preserves shell structure, and AllowInternalEdges defaults to false. It is therefore a clean-up tool, not a recognition step.
- **Region-level faces.** The RAG approach (family 1) gives one face per region by construction. Cyclic faces (full cylinders) need a seam, which ShapeFix_Face can insert.
- **Validity routes:**
  - **(a) Build the topology so that it is shared.** Create each edge once and reuse it in both faces with opposite orientation, then make the shell and solid. This is the route K3 and Várady 2008 describe as straightforward once consistency holds.
  - **(b) Build faces independently, then sew.** Sew (BRepBuilderAPI_Sewing), then MakeSolid, ShapeFix_Solid / BRepLib::OrientClosedSolid, and BRepCheck. The probe found 3 sewn faces, 0 free edges and a valid solid.
  - **(c) Hand extended faces to BOPAlgo_MakerVolume or BuilderSolid**, which keep only closed shells or solids and report unused faces as a warning.
- **Fall-backs for unfittable regions** found in the sources:
  - N-sided patches: Várady's setback vertex blends with 2n sides; in OCCT, GeomPlate and BRepOffsetAPI_MakeFilling are in the stack.
  - Freeform fits with frozen boundaries matched to neighbours [Marinov2021pat].
  - Polyline-interpolated boundary curves with a Coons-initialised B-spline [Park2019].
  - Approximate "silhouette" edges made from projected polyline approximations [K3].
- **Joining analytic and freeform faces.** In Várady's workflow the analytic primaries are fitted first. Transitions are then fitted with tangent or curvature continuity to them, so the freeform face takes its boundaries from the analytic neighbours, not the other way round.
- **Quad patch layouts.** Várady notes that all-NURBS quadrilateral surfacing is watertight but loses the "natural" multi-sided faces with holes.

### 2.6 Clean, coarse CAD and FE meshes, and deformed geometry
- **Clean, coarse meshes.** For tessellated CAD and FE surface meshes, mesh vertices lie on the true surfaces, and sharp CAD edges are mesh edges. So:
  - region boundary polylines are exact samples of true edges, which makes branch selection and vertex seeding reliable;
  - the coarse polylines are poor for curve fitting along curved edges, which favours computing sharp edges by SSI and using polylines only to select branches and parameter ranges;
  - tolerances should scale with chord error and edge length (as K1 does), not with scanner noise;
  - on sparse meshes, K1 notes that vertices on an edge belong to several primitives, so curvature-based labelling of boundary vertices is unreliable.
- **Deformed geometry.** After deformation (FEA "As-Is"), planes, cylinders and fillet tangencies are no longer exact:
  - SSI between refitted freeform surfaces of formerly tangent faces becomes even more ill-conditioned;
  - analytic intersections lose meaning;
  - the RAG topology of the undeformed or segmented model remains valid.
- **Published routes keep that topology fixed and move the geometry:**
  - Hube, Pohlmann and Elgeti [Hube2023] (FULL) fit one trivariate Bézier map T from undeformed to deformed FE nodes by least squares (L-BFGS, Eq. 4). They compose it exactly with every spline of the original NURBS-only IGES model.
  - Because every entity is mapped by the same continuous T, the model stays watertight, even when the FE mesh was defeatured.
  - The cost is degree growth up to 24 (Eq. 11), followed by a low-degree approximation (errors in §3.1).
  - "CADConform" [LiuLJ2024] keeps intersections consistent in the parameter space of trimmed NURBS while fitting to deformed solids (secondary: web-search summary of an Iowa State poster; full text not obtained).
- **Without an original CAD model.** The literature suggests RAG topology from the deformed mesh, freeform faces with shared boundary curves fitted to boundary polylines [Park2019; Marinov2021pat], and SSI only where the dihedral angle is clearly sharp. This is my synthesis.

---

## 3. Publication records

### 3.1 Read at FULL or PARTIAL level

**[Varady2008]** Várady, T. Automatic procedures to create CAD models from measured data. *Computer-Aided Design and Applications* 5(5):577–588, 2008.
- **DOI:** 10.3722/cadaps.2008.577-588 (confirmed by Crossref and printed in the PDF).
- **URL:** https://www.cad-journal.net/files/vol_5/CAD_5(5)_2008_577-588.pdf (publisher, open).
- **Access:** FULL.
- **Contribution:**
  - Compares five reconstruction paradigms: polygon meshes, quad patch layouts, manual segmentation, functional decomposition, and redesign over meshes.
  - Details the 10-step functional-decomposition workflow of Geomagic Studio 10: region detection, contour detection, surface structure generation, region classification, primary fitting, primary enhancement, transitional fitting, QA, trimming and stitching, export.
- **Key algorithm:**
  - §3 Step 1: Morse-complex segmentation of a curvature indicator with persistence, giving a hierarchy of valid region structures. Separator sets are triangle strips over ragged boundaries.
  - Step 2: the feature skeleton is traced in the middle of the separators. Contours are classified sharp (edge by SSI) or smooth (connecting feature). Collinear contour pairs are detected at T-nodes.
  - Step 3: each smooth contour becomes a pair of longitudinal boundaries (constant or variable width). Corners become setback vertex blends with up to 2n sides (profile and spring curves).
  - Step 6: snapping by positional and angular tolerances.
  - Step 7: four-sided transitions with prescribed G1 or G2 continuity.
  - Step 9: trimming and stitching is automatic, because primary trims are transition boundaries.
- **Limitations:**
  - No equations or numbers.
  - Needs a complete mesh (missing data must be filled).
  - §4 lists open problems: switching between sharp and filleted edges, degree-4 vertices under noise, high-level feature segmentation, and perfecting.
- **Code:** commercial (Geomagic).
- **Relevance:** the best documented industrial topology-first pipeline, and the blueprint for ReShape's structure. **Priority: High.**

**[Guo2022]** Guo, H., Liu, S., Pan, H., Liu, Y., Tong, X., Guo, B. ComplexGen: CAD reconstruction by B-rep chain complex generation. *ACM Transactions on Graphics* 41(4), 2022 (SIGGRAPH).
- **DOI:** 10.1145/3528223.3530078 (confirmed by Crossref).
- **URLs:** arXiv 2205.14573; read at ar5iv.
- **Access:** FULL for the main text. Appendix B (ILP linearisation) was not available.
- **Contribution:** predicts corners, curves, patches and their adjacency as a chain complex, then enforces validity with an ILP.
- **Key equations:**
  - §3.2 Eqs. 2–4: Σ_i FE[i,j] = 2E[j]; Σ_j EV[i,j] = 2E[i]O[i]; FE·EV = 2FV.
  - §5.1: maximise wF_topo + (1−w)F_geom with w = 0.5, where F_topo = Σ_X w_X(2X̃−1)·X. Proximity scores are S = exp(−d²/ε²) with ε = 0.1. Candidates with validness below 0.3 are dropped.
  - Dependency constraints: FE[i,j] ≤ F[i] ≤ Σ_j FE[i,j].
  - §5.2: geometric refinement, first spline fits, then typed primitives with topology-derived regularisers (e.g. cylinder axis parallel to its line boundaries).
- **Results:**
  - Table 3, clean ABC, residual / recall % / patch coverage % / patch-to-patch error: ComplexGen 0.019 / 87.9 / 95.6 / 0.191; HPNet 0.009 / 81.8 / 94.3 / 0.343; ParSeNet 0.011 / 79.7 / 93.0 / 0.376; Efficient RANSAC 0.022 / 68.3 / 83.4 / 0.514.
  - Table 2: topology inconsistency for Eqs. 2/3/4 drops from 4.51/4.66/2.47 (baseline) to 0/0/0 after the ILP.
  - Table 4: with noise σ = 0.02, recall is 84.2 vs ParSeNet 52.4.
  - The ILP dominates runtime (about 545 s average, as extracted; section not recorded).
- **Limitations:**
  - One of 3k test samples needed a relaxed threshold.
  - Fixed element budget (100 corners, 150 curves, 100 patches).
  - Misses small features (§6.7).
  - No kernel export, and no closed-solid rate reported.
- **Code:** https://github.com/guohaoxiang/ComplexGen, MIT licence (GitHub page). The README outputs .complex/.json to OBJ only.
- **Relevance:** the Eqs. 2–4 consistency constraints and the ILP idea can be reused without learning, as a topology repair over a RAG (`scipy.optimize.milp` is present). **Priority: High.**

**[Liu2024SF]** Liu, Y., Chen, J., Pan, S., Cohen-Or, D., Zhang, H., Huang, H. Split-and-Fit: Learning B-Reps via structure-aware Voronoi partitioning. *ACM TOG* 43(4), 2024.
- **DOI:** 10.1145/3658155 (confirmed by Crossref).
- **URL:** arXiv 2406.05261 (HTML read).
- **Access:** FULL.
- **Contribution:** split-then-fit. A network predicts the boundary voxels of the Voronoi diagram of the B-rep primitives. Cells are grown, and one primitive is fitted per cell. Adjacency and intersections then give curves and vertices (App. A, Algs. 2–6).
- **Key details:**
  - Unsigned-distance-field input at 256³ with gradient channels.
  - Focal loss (Eq. 1).
  - Fitting order: plane, then curve types, then other surfaces, then RANSAC fall-back.
  - Thresholds ε1 = 0.001, ε2 = 0.02, ε3 = 0.05 (Table 6).
  - Curve kept is the one closest to the common points. Vertex = nearest intersection of adjacent curves.
  - A footnote links to the OCCT modelling-algorithm documentation; the kernel is not named in the text.
- **Results:**
  - Table 2, topology F1 FE / EV: Split-and-Fit 0.778 / 0.753; HPNet+Point2CAD 0.739 / 0.674; SED-Net+Point2CAD 0.696 / 0.647; ComplexGen 0.599 / 0.572.
  - Table 3, detection F1 V / C / S: 0.785 / 0.790 / 0.821 vs ComplexGen 0.5 / 0.513 / 0.502.
  - Table 5 (1% noise): topology is only comparable to HPNet (the authors' own wording, paraphrased).
  - Table 1's column mapping was garbled in the HTML extraction, so it is not quoted.
- **Limitations:** no B-splines at test time, voxel resolution, noise, unstable meshing, G2 assumption (§5.5).
- **Code:** https://github.com/yilinliu77/NVDNet, GPL-3.0 (GitHub page).
- **Relevance:** shows that a partition with a unique target plus intersection beats direct topology prediction. ML is needed, so not directly usable. **Priority: Medium.**

**[Patrikalakis2004]** Patrikalakis, N. M., Maekawa, T., Ko, K. H., Mukundan, H. Surface to surface intersections. *Computer-Aided Design and Applications* 1(1–4):449–457, 2004.
- **DOI:** 10.1080/16864360.2004.10738287 (confirmed by Crossref).
- **URL:** https://www.cad-journal.net/files/vol_1/CAD_1(1-4)_2004_449-457.pdf (open).
- **Access:** FULL.
- **Contribution:** classifies SSI into implicit/implicit, parametric/implicit and parametric/parametric cases. Formulates marching for transversal and tangential intersections, with starting points from border and collinear-normal points. Shows the straying and looping of conventional ODE marching and a validated interval ODE remedy.
- **Key equations:**
  - Eq. 4: collinear-normal conditions.
  - Eqs. 6–8: ODE system and transversal direction c′ = P×Q/|P×Q|.
  - Eqs. 9–13: tangential case. The quadratic b11σ′² + 2b12σ′t′ + b22t′² = 0 with discriminant classification.
  - §4: validated solver; Figs. 3–10 give torus–cylinder and Bézier examples with relative model-space error bounds 0.0187 and 0.002.
- **Limitations:** short overview. The interval method is not available in OCCT or SciPy.
- **Relevance:** the theory for detecting and handling tangential edges (B). **Priority: High.**

**[Marussig2018]** Marussig, B., Hughes, T. J. R. A review of trimming in isogeometric analysis: challenges, data exchange and simulation aspects. *Archives of Computational Methods in Engineering* 25:1059–1127, 2018 (online 2017).
- **DOI:** 10.1007/s11831-017-9220-9 (confirmed by Crossref).
- **URLs:** https://pmc.ncbi.nlm.nih.gov/articles/PMC6209080/ (open).
- **Access:** PARTIAL: Introduction, §2 and §3.1–3.5 (first 100k of about 380k characters). Data-exchange and later sections not read.
- **Contribution:**
  - B-rep and trimming fundamentals. Trims are defined in parameter space and the surface is never modified.
  - SSI survey: bicubic-pair intersection has degree 324 and genus 433. Lattice, subdivision, marching and algebraic methods, with their failure modes.
  - The three inconsistent representations of an intersection (one 3D curve, two pcurves), hence gaps and overlaps.
  - Tolerance strategies, interval and exact arithmetic, and watertight alternatives (T-splines, subdivision).
  - Kernel conventions (ACIS, Parasolid, C3D).
- **Limitations:** an analysis-oriented review, not reconstruction.
- **Relevance:** the authoritative explanation of why gaps exist and why tolerances cannot fully fix them (C, D). **Priority: High.**

**[Hube2023]** Hube, S., Pohlmann, R., Elgeti, S. Seamless integration of analysis and design – automatic CAD reconstruction of post-analysis geometries. *Advances in Computational Science and Engineering* 1(2):162–179, 2023.
- **DOI:** 10.3934/acse.2023007 (printed on the publisher PDF; OpenAlex record).
- **URL:** https://www.aimsciences.org/data/article/export-pdf?id=6497f44d1778ab0a95224847 (open).
- **Access:** FULL (§§1–4.3 read; the remainder of §4.3 and §5 were skimmed).
- **Contribution:** reconstructs CAD after shape optimisation by reusing the initial CAD topology and splines. A global trivariate Bézier deformation T is fitted to the undeformed and deformed FE nodes and composed with every NURBS entity (Alg. 1). This works even from defeatured meshes (Fig. 8).
- **Key equations:**
  - Eqs. 2–4: least-squares control-point fit, solved with L-BFGS in NLopt.
  - Eq. 5: linear alternative.
  - Eqs. 7–8: T∘S_i.
  - Eq. 11: composed degrees.
  - Table 1, plate with hole (18.88 mm maximum deflection, T degrees [3,2,1]): mean error 0.296 mm, max 1.08 mm. With degrees [19,18,1]: mean 2.1e-2 mm, max 0.15 mm (§4.1).
  - Table 3, sensor box: mean 3.5e-3 mm, max 4.6e-2 mm.
  - The global fit is about 3 orders faster than per-spline fitting (Table 2: 23.7 s vs 4.3e4 s).
- **Limitations:** degrees up to 24; a single knot span for T; NURBS-only IGES input; kinks not representable; needs the original CAD model.
- **Relevance:** "As-Is" deformed reconstruction when the original CAD exists. Topology preservation by construction. **Priority: High** (for the deformed-geometry path).

**[Park2019]** Park, J. M., Lee, B. C., Chae, S. W., Kwon, K. Y. Surface reconstruction from FE mesh model. *Journal of Computational Design and Engineering* 6(2):197–208, 2019.
- **DOI:** 10.1016/j.jcde.2018.05.004 (confirmed by Crossref).
- **URL:** OUP open PDF (CC BY-NC-ND).
- **Access:** FULL (body read, some figure-heavy parts skimmed).
- **Contribution:** reconstruction from FE surface meshes (triangles and quads):
  - k-means segmentation on principal-curvature pairs, then region growing and merging, then boundary straightening;
  - four corner points per region, with B-spline boundary curves interpolating the boundary vertices between corners (§5.2);
  - a Coons patch to parameterise the points, then a trimmed B-spline base surface (§5.3);
  - loft and sweep feature-curve extraction (§6).
- **Results:** Table 2 gives mean, max and std deviations for three industrial panels (e.g. mean 0.0014, max 0.0165, std 0.0037 for one model; units as in the paper).
- **Limitations:** freeform only (plane plus B-spline); only regions "that have no inner holes"; no explicit sewing or solid step described.
- **Relevance:** one of the few papers explicitly about FE meshes, including deformed meshes (§7). It shows the "fit the boundary polyline" alternative. **Priority: Medium.**

**[Hui2026]** Hui, K.-H., Thamizharasan, V., Jayaraman, P. K., Xu, X. BRepFacetGen: Reverse engineering B-Reps by generative face segmentation. arXiv 2612.03899, 2026. OpenAlex lists an LNCS chapter.
- **DOI:** not confirmed (OpenAlex lists 10.1007/978-3-032-37258-1_35).
- **URL:** https://arxiv.org/html/2612.03899 (CC BY 4.0 paper).
- **Access:** PARTIAL (§3.3, Table 2, §5).
- **Contribution:** a generative face segmentation. Each segment then goes to Point2CAD fitting, adjacent-patch intersection, trimming and curve-intersection vertices.
- **Results:** Table 2 topology FE 0.315 / EV 0.304, vs HPNet+Point2CAD 0.245/0.231, ComplexGen 0.186/0.298, Split-and-Fit 0.167/0.182. No validity rate.
- **Limitations:** no kernel; no watertightness metric.
- **Code:** none stated.
- **Relevance:** 2026 confirmation that "segment → fit → intersect adjacent" remains the standard topology back end. **Priority: Low.**

**[Vaitkus2019]** Vaitkus, M., Várady, T. A labeling algorithm for trimmed surface fitting. *Computer-Aided Design and Applications* 16(4):720–732, 2019.
- **DOI:** 10.14733/cadaps.2019.720-732 (confirmed by Crossref).
- **URL:** https://www.cad-journal.net/files/vol_16/CAD_16(4)_2019_720-732.pdf.
- **Access:** PARTIAL (abstract and introduction).
- **Contribution:** to fit one tensor-product surface to an irregular trimmed region, boundary segments are labelled as the four parametric sides. Six admissible configurations; virtual corners classified weak or strong. The labelling drives the parameterisation and the extension of the region to a quadrilateral, so the surface extends smoothly beyond the trims.
- **Relevance:** C and E. Freeform faces must extend beyond their trims for intersection or trimming. **Priority: Medium.**

**[Fisher2004]** Fisher, R. B. Applying knowledge to reverse engineering problems. *Computer-Aided Design* 36(6):501–510, 2004. Earlier version: GMP 2002, pp. 149–155, DOI 10.1109/gmap.2002.1027506.
- **DOI:** 10.1016/s0010-4485(03)00158-1 (confirmed by Crossref).
- **URL:** https://homepages.inf.ed.ac.uk/rbf/CVonline/LOCAL_COPIES/FISHER/CAD03/cvon.html (author HTML).
- **Access:** PARTIAL (front matter and §4 "Inference of unobservables").
- **Contribution:**
  - Uses domain knowledge to enforce known relationships during fitting.
  - Extracts features from very noisy data.
  - Improves parameter estimates.
  - Infers unseen surfaces by extending visible planar and cylindrical surfaces and estimating their unobserved boundary.
- **Limitations:** the section read says nothing about topology or joining faces. Scanner-oriented.
- **Relevance:** low for L4. **Priority: Low.**

**[Marinov2021pat]** Marinov, M. C., Amagliani, M., Charrot, P. H. (Autodesk, Inc.). Conversion of mesh geometry to watertight boundary representation. US Patent 11,016,470 B2. Granted 2021-05-25; filed 2019-04-18; priority 2018-11-09.
- **DOI:** none (patent).
- **URL:** https://patents.google.com/patent/US11016470B2/en.
- **Access:** PARTIAL (first 100k of about 230k characters).
- **Contribution:**
  - Smooth boundary curves are obtained by projecting mesh boundaries onto adjacent B-rep faces and interpolating.
  - An integer-grid-map quad layout gives a C0 patch network, then T-NURCC or T-spline fitting.
  - The boundary is refined to a tolerance tied to the kernel resolution, and its control points are frozen. The interior is fitted at 10× or more looser tolerance.
  - The result is stitched with the existing solids.
- **Relevance:** E (joining freeform to analytic and existing B-rep faces, tolerance policy). The related paper [Marinov2019] is METADATA only. **Priority: Medium.**

### 3.2 Read at ABSTRACT level (some with secondary documentation)

**[HuangMenq2002]** Huang, J., Menq, C.-H. Automatic CAD model reconstruction from multiple point clouds for reverse engineering. *Journal of Computing and Information Science in Engineering* 2(3):160–170, 2002.
- **DOI:** 10.1115/1.1529210 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** watertight mesh integration, mesh segmentation, then automatic extraction of the "manifold topology" between surfaces, geometry computation, and an ACIS model.
- **Secondary:** K1 (§2) says Huang and Menq replace common mesh edges by the real intersections.
- **Relevance:** an early fully automatic RAG-to-kernel pipeline. **Priority: High** (acquire).

**[HuangMenq2001]** Huang, J., Menq, C.-H. Automatic data segmentation for geometric feature extraction from unorganized 3-D coordinate points. *IEEE Transactions on Robotics and Automation* 17(3):268–279, 2001.
- **DOI:** 10.1109/70.938384 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** mesh reconstruction, then curvature-based detection of sharp (tangent-discontinuous) and smooth (curvature-discontinuous) borders, then patch grouping, with multilevel segmentation.
- **Relevance:** the segmentation that feeds the 2002 topology step (the border classification matters for B). **Priority: Medium.**

**[NanWonka2017]** Nan, L., Wonka, P. PolyFit: Polygonal surface reconstruction from point clouds. *ICCV 2017*, pp. 2372–2380.
- **DOI:** 10.1109/iccv.2017.258 (confirmed by Crossref).
- **Access:** ABSTRACT, plus the CGAL 6.2.1 manual "Polygonal Surface Reconstruction" (read). The CVF PDF returned 403.
- **Contribution:** candidate faces from pairwise plane intersections. Binary linear programming with data-fitting, coverage and complexity terms. The per-edge constraint (0 or 2 selected faces) guarantees a watertight manifold.
- **Limitations:** planes only; candidate explosion; MIP cost.
- **Code:** https://github.com/LiangliangNan/PolyFit, GPL-3.0 (HiGHS/SCIP bundled, Gurobi optional). A CGAL implementation also exists.
- **Relevance:** template for an "arrangement + selection" fall-back for prismatic parts. The selection can be done with `scipy.optimize.milp`. **Priority: Medium.**

**[Bauchet2020]** Bauchet, J.-P., Lafarge, F. Kinetic shape reconstruction. *ACM TOG* 39(5):1–14, 2020.
- **DOI:** 10.1145/3376918 (confirmed by Crossref).
- **OA:** https://inria.hal.science/hal-02924409v1/file/tog2020.pdf (bot-blocked).
- **Access:** ABSTRACT, plus the CGAL 6.2.1 manual "Kinetic Surface Reconstruction" (read).
- **Contribution:** kinetic partition of space into convex polyhedra (shapes grow until collision), avoiding the O(n³) exhaustive partition. Min-cut inside/outside labelling (energy in §2.1).
- **Guarantees:** watertight, but not necessarily 2-manifold (CGAL manual).
- **Limitations:** planar; missing shapes distort cells; λ needs tuning.
- **Relevance:** cell-complex family (A3). **Priority: Medium.**

**[ShapiroVossler1993]** Shapiro, V., Vossler, D. L. Separation for boundary to CSG conversion. *ACM TOG* 12(1):35–55, 1993.
- **DOI:** 10.1145/169728.169723 (confirmed by Crossref).
- **Access:** ABSTRACT (ACM 403).
- **Contribution:** B-rep→CSG needs separating half-spaces. A sufficient set of linear separators exists when all edges are planar. A complete construction exists for faces on convex surfaces. The general curved case is "poorly understood".
- **Relevance:** explains why half-space/CSG labelling is hard for curved mechanical parts. **Priority: Medium.**

**[Du2018]** Du, T., Inala, J. P., Pu, Y., Spielberg, A., Schulz, A., Rus, D., Solar-Lezama, A. InverseCSG: automatic conversion of 3D models to CSG trees. *ACM TOG* 37(6), 2018.
- **DOI:** 10.1145/3272127.3275006 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** CSG recovery as program synthesis after geometric discretisation; handles over 100 primitives.
- **Relevance:** CSG route (A3, feature trees). **Priority: Low** for L4.

**[Wu2018]** Wu, Q., Xu, K., Wang, J. Constructing 3D CSG models from 3D raw point clouds. *Computer Graphics Forum* 37(5):221–232, 2018.
- **DOI:** 10.1111/cgf.13504 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** bounded primitive candidates, pruning, binary optimisation of error plus complexity, from which a CSG tree is derived.
- **Priority:** Low.

**[Sederberg2008]** Sederberg, T. W., Finnigan, G. T., Li, X. S., Lin, H., Ipson, H. Watertight trimmed NURBS. *ACM TOG* 27(3), 2008 (SIGGRAPH).
- **DOI:** 10.1145/1360612.1360678 (confirmed by Crossref; the SIGGRAPH papers DOI 10.1145/1399504.1360678 also exists).
- **Access:** ABSTRACT.
- **Contribution:** converts each trimmed NURBS to an untrimmed T-spline and merges them into one watertight model. Exportable as NURBS.
- **Relevance:** D (gap-free alternative to tolerances). Not available in OCCT. **Priority: Low.**

**[Hoffmann2001]** Hoffmann, C. M. Robustness in geometric computations. *JCISE* 1(2):143–155, 2001.
- **DOI:** 10.1115/1.1375815 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** fragility comes from ambiguous incidence decisions and many special cases. Reviews remedies.
- **Priority:** Medium (acquire for D).

**[Gu2001]** Gu, H., Chase, T. R., Cheney, D. C., Bailey, T., Johnson, D. Identifying, correcting, and avoiding errors in computer-aided design models which affect interoperability. *JCISE* 1(2):156–166, 2001.
- **DOI:** 10.1115/1.1384887 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** a catalogue of interoperability errors. In 140 parts, geometry errors exceeded topology errors. Errors come from inconsistent accuracy settings.
- **Priority:** Low.

**[KrishnanManocha1997]** Krishnan, S., Manocha, D. An efficient surface intersection algorithm based on lower-dimensional formulation. *ACM TOG* 16(1):74–106, 1997.
- **DOI:** 10.1145/237748.237751 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** marching plus algebraic formulation. Start points on every component, singularity detection, branch recovery, and step control that prevents component jumping.
- **Priority:** Low.

**[Li2023]** Li, Y., Liu, S., Yang, X., Guo, J., Guo, J., Guo, Y. Surface and edge detection for primitive fitting of point clouds (SED-Net). *SIGGRAPH 2023 Conference Papers*, pp. 1–10.
- **DOI:** 10.1145/3588432.3591522 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** a joint surface and edge network whose output is assembled into a "seamless CAD model".
- **Priority:** Low.

**[Wang2020]** Wang, X., Xu, Y., Xu, K., Tagliasacchi, A., Zhou, B., Mahdavi-Amiri, A., Zhang, H. PIE-NET: Parametric inference of point cloud edges. NeurIPS 2020; arXiv 2007.04883.
- **DOI:** not confirmed.
- **Access:** ABSTRACT.
- **Contribution:** edges as lines, circles and B-splines; proposal-and-ranking network.
- **Priority:** Low.

**[Zhu2023]** Zhu, X., Du, D., Chen, W., Zhao, Z., Nie, Y., Han, X. NerVE: Neural volumetric edges for parametric curve extraction from point cloud. *CVPR 2023*, pp. 13601–13610.
- **DOI:** 10.1109/cvpr52729.2023.01307 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** volumetric edges, then piecewise-linear curves via graph search, then spline fitting.
- **Priority:** Low.

**[Matveev2022]** Matveev, A., Rakhimov, R., Artemov, A., Bobrovskikh, G., Egiazarian, V., Bogomolov, E., Panozzo, D., Zorin, D. DEF: Deep estimation of sharp geometric features in 3D shapes. *ACM TOG* 41(4), 2022.
- **DOI:** 10.1145/3528223.3530140 (confirmed by Crossref).
- **Access:** ABSTRACT (arXiv 2011.15081).
- **Contribution:** regresses distance-to-feature fields, then explicit feature lines.
- **Priority:** Low.

**[Yan2021]** Yan, S., Yang, Z., Ma, C., Huang, H., Vouga, E., Huang, Q. HPNet: Deep primitive segmentation using hybrid representations. *ICCV 2021*, pp. 2733–2742.
- **DOI:** 10.1109/iccv48922.2021.00275 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** segmentation using a sharp-edge adjacency matrix and mean-shift.
- **Priority:** Low.

**[Sharma2020]** Sharma, G., Liu, D., Maji, S., Kalogerakis, E., Chaudhuri, S., Měch, R. ParSeNet: A parametric surface fitting network for 3D point clouds. *ECCV 2020*, LNCS, pp. 261–276.
- **DOI:** 10.1007/978-3-030-58571-6_16 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** segmentation with B-spline and primitive fitting. No topology.
- **Priority:** Low.

**[Lambourne2022]** Lambourne, J. G., Willis, K. D. D., Jayaraman, P. K., Zhang, L., Sanghi, A., Malekshan, K. R. Reconstructing editable prismatic CAD from rounded voxel models. *SIGGRAPH Asia 2022 Conference Papers*.
- **DOI:** 10.1145/3550469.3555424 (confirmed by Crossref).
- **Access:** ABSTRACT (arXiv 2209.01161).
- **Contribution:** profile images and envelopes are matched to constrained sketches, then extruded and combined by Booleans. Validity comes from the kernel's Boolean operations.
- **Relevance:** A3/feature-tree route. **Priority:** Low for L4.

**[Buonamici2018]** Buonamici, F., Carfagni, M., Furferi, R., Governi, L., Lapini, A., Volpe, Y. Reverse engineering modeling methods and tools: a survey. *CAD&A* 15(3):443–464, 2018.
- **DOI:** 10.1080/16864360.2017.1397894 (confirmed by Crossref).
- **OA:** https://www.cad-journal.net/files/vol_15/CAD_15(3)_2018_443-464.pdf.
- **Access:** ABSTRACT.
- **Relevance:** survey including commercial tools. **Priority:** Low.

**[Thompson1999]** Thompson, W. B., Owen, J. C., de St. Germain, H. J., Stark, S., Henderson, T. Feature-based reverse engineering of mechanical parts. *IEEE TRA* 15(1):57–66, 1999.
- **DOI:** 10.1109/70.744602 (confirmed by Crossref).
- **Access:** ABSTRACT.
- **Contribution:** manufacturing features as primitives, so the topology comes from feature-based CAD.
- **Priority:** Low.

### 3.3 Verified at METADATA level (content not read)

| Key | Citation | DOI (Crossref-confirmed unless noted) | Why it matters |
|---|---|---|---|
| Varady2007 | Várady, Facello, Terék. Automatic extraction of surface structures in digital shape reconstruction. CAD 39(5):379–388, 2007 (also GMP 2006, LNCS, 10.1007/11802914_1) | 10.1016/j.cad.2007.02.011 | Feature skeleton, separators, setback vertex blends (summarised in Varady2008) |
| Kos2000 | Kós, Martin, Várady. Methods to recover constant radius rolling ball blends in reverse engineering. CAGD 17(2):127–160, 2000 | 10.1016/s0167-8396(99)00043-6 | Fillet recovery; open copy at Cardiff ORCA (403 to automated fetch). Secondary description in K3 §6 |
| Jackson1995 | Jackson. Boundary representation modelling with local tolerances. Proc. 3rd ACM SMA, 247–254, 1995 | 10.1145/218013.218067 | Parasolid tolerant modelling; ACM marks it free access, but fetch got 403 |
| YeMaekawa1999 | Ye, Maekawa. Differential geometry of intersection curves of two surfaces. CAGD 16(8):767–788, 1999 | 10.1016/s0167-8396(99)00018-7 | Tangential intersection curves |
| MillerGoldman1995 | Miller, Goldman. Geometric algorithms for detecting and calculating all conic sections in the intersection of any 2 natural quadric surfaces. GMIP 57(1):55–66, 1995 | 10.1006/gmip.1995.1006 | Robust closed-form quadric intersections |
| BarnhillKersey1990 | Barnhill, Kersey. A marching method for parametric surface/surface intersection. CAGD 7:257–280, 1990 | 10.1016/0167-8396(90)90035-p | Classical marching |
| PatrikalakisMaekawa2002 | Patrikalakis, Maekawa. Shape Interrogation for Computer Aided Design and Manufacturing. Springer, 2002 (hyperbook ed. with Cho, 2009: ch. 5 Intersection problems, ch. 6 Differential geometry of intersection curves, TOC read) | 10.1007/978-3-642-04074-0 | SSI reference text |
| Hoffmann1989 | Hoffmann. Geometric and Solid Modeling: An Introduction. Morgan Kaufmann, 1989 (library catalogue) | none | Boundary evaluation and robustness |
| BucheleCrawford2004 | Buchele, Crawford. Three-dimensional halfspace CSG tree construction from implicit boundary representations. CAD 36(11):1063–1073, 2004 | 10.1016/j.cad.2004.01.006 | Half-space route for curved solids |
| ShapiroVossler1991 | Shapiro, Vossler. Construction and optimization of CSG representations. CAD 23(1):4–20, 1991 | 10.1016/0010-4485(91)90077-a | B-rep→CSG |
| FayollePasko2016 | Fayolle, Pasko. An evolutionary approach to the extraction of object construction trees from 3D point clouds. CAD 74:1–17, 2016 | 10.1016/j.cad.2016.01.001 | OA: eprints.bournemouth.ac.uk/23373 (not fetched) |
| QiShapiro2006 | Qi, Shapiro. ε-Topological formulation of tolerant solid modeling. CAD 38(4):367–377, 2006 | 10.1016/j.cad.2005.10.010 | Theory of tolerant B-reps |
| BischoffKobbelt2005 | Bischoff, Kobbelt. Structure preserving CAD model repair. CGF 24(3):527–536, 2005 | 10.1111/j.1467-8659.2005.00878.x | Gap and overlap repair |
| Marinov2019 | Marinov, Amagliani, Barback, Flower, Barley, Furuta, Charrot. Generative design conversion to editable and watertight boundary representation. CAD 115:194–205, 2019 | 10.1016/j.cad.2019.05.016 | Mesh to watertight B-rep (see patent) |
| LiuLJ2024 | Liu, Shen, Zhang, Holland, Li, Krishnamurthy. Topology preserving fitting of trimmed NURBS CAD model to deformed solids. SSRN preprint 2024; IISE Annual Conf. 2025 (10.21872/annual2025_5396) | 10.2139/ssrn.4993462 | Deformed reconstruction with topology kept |
| Chen2026 | Chen, Du, Xu, Yan, Yang, Sun, Chen. Robust B-Rep reverse modeling from feature-level point-cloud instances to STEP-compatible CAD solids. Advanced Engineering Informatics 78:105505 (Crossref issue year 2027) | 10.1016/j.aei.2026.105505 | Directly on L4; paywalled |
| BenkoVarady2004 | Benkő, Várady. Segmentation methods for smooth point regions of conventional engineering objects. CAD 36(6):511–523, 2004 | 10.1016/s0010-4485(03)00159-3 | Smooth multiple regions |
| VaitkusVarady2018 | Vaitkus, Várady. Parameterizing and extending trimmed regions for tensor-product surface fitting. CAD 104:125–140, 2018 | 10.1016/j.cad.2017.11.008 | Surface extension beyond trims |
| VaradyRockwood1997 | Várady, Rockwood. Geometric construction for setback vertex blending. CAD 29(6):413–425, 1997 | 10.1016/s0010-4485(96)00070-x | Corner patches |
| MejiaParra2018 | Mejia-Parra, Ruiz-Salguero, Sánchez, Posada, Moreno, Cadavid. Hybrid geometry/topology based mesh segmentation for reverse engineering. Computers & Graphics 73:47–58, 2018 | 10.1016/j.cag.2018.03.004 | Mesh segmentation to trimmed NURBS |
| Yu2022 / Chen2020 | CAPRI-Net (CVPR 2022, 10.1109/cvpr52688.2022.01147); BSP-Net (CVPR 2020, 10.1109/cvpr42600.2020.00012) | as given | Learned half-space assemblies |

### 3.4 Documentation records (OCCT and CGAL), read for this report

- **OCCT-MA.** Modeling Algorithms user guide, OCCT 8.0.2. https://occt3d.com/dev/doc/overview/html/occt_user_guides__modeling_algos.html (redirect target of dev.opencascade.org). FULL.
- **OCCT-SH.** Shape Healing user guide, 8.0.2. FULL.
- **OCCT-BOP.** Boolean Operations specification, 8.0.2. FULL.
- **OCCT-BREP.** BRep format specification (topology part). PARTIAL: the formulas are images and were lost in text extraction.
- **OCCT-REF.** Reference manual class pages listed in §1. Detailed descriptions read.
- **CGAL-PSR and CGAL-KSR.** CGAL 6.2.1 manuals for Polygonal Surface Reconstruction and Kinetic Surface Reconstruction. FULL. No licence statement on those pages; CGAL licensing was not verified.

### 3.5 OpenCascade findings (question F)

Probe results come from the stack capability report.

| Class | Documented behaviour | Documented limits and notes |
|---|---|---|
| GeomAPI_IntSS | Intersection curves of two Geom_Surface "with respect to a given tolerance"; NbLines/Line. Domain is the natural parametric domain unless the surface is a RectangularTrimmedSurface (REF) | No failure modes documented. Probe: tangent plane/cylinder gives 1, 2 or 0 curves for offsets 0, −1e-6, +1e-6. Cylinder×cylinder with unequal radii gives B-splines |
| IntAna_QuadQuadGeo | Closed-form intersections of natural quadrics, plus constructors with torus. Results: point, line(s), circle, ellipse, parabola, hyperbola(s); Empty; Same; NoGeometricSolution. TolAng/Tol semantics per constructor (REF) | NoGeometricSolution means IntAna_IntQuadQuad is needed (e.g. general quartics). Probe: plane/cylinder done for perpendicular, oblique and parallel cases |
| BRepAlgoAPI_Section | Section of two shapes, giving a compound of edges (MA); results are vertices and edges only (BOP) | Pcurves are not attached by default. ComputePCurveOn1/2 are marked "Obsolete" (REF) |
| BRepBuilderAPI_MakeEdge | Edge from curve, two vertices, two parameters. Errors: PointProjectionFailed, ParameterOutOfRange, DifferentPointsOnClosedCurve, PointWithInfiniteParameter, DifferentsPointAndParameter, LineThroughIdenticPoints (MA) | Vertex-to-curve distance must be below the default precision |
| BRepBuilderAPI_MakeWire | Connects by shared vertex or coincident vertices within vertex tolerance. Errors: DisconnectedWire, NonManifoldWire, EmptyWire (MA) | |
| BRepBuilderAPI_MakeFace | From surface, surface+UV bounds, or surface+wire; planar from wire. Errors NoFace, NotPlanar, CurveProjectionFailed, ParametersOutOfRange (MA) | For non-planar surfaces, edges must already carry pcurves, otherwise "the wrong shape will be created" (REF). Projection only for planes (MA). Probe: valid face, area error 4e-16 |
| BRepBuilderAPI_MakeShell / MakeSolid | Shell from faces ("each face should have the required continuity"); solid from shells (MA) | No error statuses documented in the guide |
| BRepBuilderAPI_Sewing | Constructor (tolerance=1e-6, sewing on, analysis of degenerated shapes, cutting of free edges, non-manifold=false). Outputs free and multiple edges. Result is a shell if all faces sew, else a compound; coherent orientation (REF, MA) | Does not fill gaps. "Sewing will not be done in case of multiple edges". Use the smallest working tolerance and the largest minimal tolerance. A large tolerance mis-sews. Probe: 3 faces, 0 free edges, valid solid |
| ShapeFix_Shape / _Face / _Wire / _Shell / _Solid | Precision, MaxTolerance and MinTolerance default 1e-7. Face: FixOrientation, FixMissingSeam (True), FixAddNaturalBound (False for single-wire faces), FixIntersectingWires, FixSplitFace. Wire: ordered fixes listed in §2.4; FixLacking compares 2D gaps with vertex tolerance; FixGaps2d/3d. Shell: coherent orientation. Solid: SolidFromShell, CreateOpenShellMode False (SH, REF) | Fixes needing more than MaxTolerance are not done. FixGaps "may fail"; ShapeFix_Wireframe expects topologically correct input |
| ShapeAnalysis | FreeBounds (edges used by one face); Wire checks; CheckSmallFace (spot, strip); ShapeTolerance statistics (SH) | Wire self-intersection between non-adjacent edges is not detected |
| ShapeUpgrade_UnifySameDomain | Merges faces/edges on coincident surfaces/curves; UnifyFaces/UnifyEdges True, ConcatBSplines False; linear tol default Precision::Confusion (chord error), angular default Precision::Angular; AllowInternalEdges False; SafeInputMode True; keeps shell/solid structure (REF, SH) | Merges only same geometry, so it does not recognise analytic surfaces. Probe: 12→6 faces on a triangulated box |
| General Fuse / BOPAlgo_Builder | Splits any number of arguments, sharing sub-shapes. Tolerance-sum interference rules; vertex tolerances grow. Fuzzy value; gluing modes (BOP) | Arguments must pass BRepCheck, be non-self-interfered and have C1 geometry. Validity is "necessary but insufficient". Large vertex tolerances leave trajectories undefined |
| BOPAlgo_CellsBuilder | Select split parts (cells) into the result; material IDs; RemoveInternalBoundaries; MakeContainers (BOP) | Mixed-dimension materials are a limitation |
| BOPAlgo_MakerVolume | Collects faces (twice, both orientations), adds a bounding-box solid, runs BuilderSolid, removes the box solid; "creates only closed solids"; optional no-intersection mode; avoid-internal-shapes (REF, BOP) | Without intersection, non-interference must be guaranteed or the result is unpredictable. Probe: valid solid, exact volume |
| BOPAlgo_BuilderSolid | Faces must be non-intersecting with coinciding parts shared. Builds closed shells (ShellSplitter), classifies holes and growths, puts unused faces into a warning (REF) | Warnings: ShellSplitterFailed, SolidBuilderUnusedFaces |
| BRepCheck_Analyzer | Checks topology (vertices in range, edges shared, closed non-self-intersecting wires, one outer wire, orientation, closed shells) and parameterisation: SameParameter/SameRange true and \|C(t)−S(P(t))\| ≤ edge tolerance (REF) | Tolerance-value checks are "NYI" in the GeomControls list |
| Tolerance model | Vertex/edge/face tolerances as max distance to their representations (BREP). BRepLib::UpdateTolerances sets max over connected shapes (REF) | Explicit V ≥ E ≥ F inequality not found in pages read |

---

## 4. Candidate algorithms for ReShape (my recommendation)

### 4.1 Recommended initial implementation: topology-first, from the region adjacency graph

1. **Topology extraction from the segmented mesh** (NumPy/SciPy only; follows K3 §5.1 and K1 §3.3).
   - Boundary half-edges between different labels form chains.
   - Chain endpoints at mesh vertices with three or more incident labels are model vertices.
   - Closed chains with no such vertex are closed edges (e.g. a circle where a cylinder meets a plane).
   - Loops per region come from chaining. Classify outer vs inner loops in the region's own parameter domain (plane: projected signed area; cylinder or cone: (θ, h) unwrapped). The loop with winding around a periodic direction is a seam-crossing loop.
   - Check the ComplexGen identities on this complex: every edge has two faces, open edges have two vertices, loops close. Any violation means the segmentation must be fixed before geometry. A small ILP with `scipy.optimize.milp` (verified present) can select the most likely consistent label changes. This adapts Guo2022 Eqs. 2–4 without learning.
2. **Edge classification.** Along each chain, compare the fitted surfaces' normals at polyline samples.
   - **Sharp:** angle clearly above a threshold. The threshold is not given numerically in any source read; calibrate it on test meshes.
   - **Smooth:** otherwise.
3. **Sharp edges by intersection.**
   - Analytic pairs: IntAna_QuadQuadGeo, falling back to GeomAPI_IntSS on rectangular-trimmed surfaces bounded by the region's bounding box plus margin.
   - General pairs: GeomAPI_IntSS.
   - Select the branch with the smallest Hausdorff distance to the chain polyline and reject it if that distance exceeds the edge tolerance (K1, Liu2024SF).
   - Restrict the parameter range by projecting the end vertices.
4. **Smooth edges without SSI.**
   - If one side is a recognised fillet (cylinder or torus with known radius), compute the contact curve in closed form from the rolling-ball construction (Kos2000 via K3: spine = intersection of offset surfaces).
   - Otherwise fit a curve to the chain polyline and project it onto both surfaces. Set the edge tolerance to the measured maximum deviation (Park2019, K3 silhouette edges).
   - Never call SSI on near-tangent pairs (StackReport probe; Patrikalakis2004 Eq. 13).
5. **Vertices.**
   - Valence 3: solve three surfaces by Newton from the mesh vertex (closed form for three planes). Accept if the residual is below tolerance.
   - Valence above 3, or a residual above tolerance: least-squares point with enlarged vertex tolerance. If the gap is larger than the tolerance, insert a short edge after ordering the intersections (K3). Log as a "perfecting" candidate (Varady2008 §4).
6. **Edges and pcurves.**
   - Build each edge once (BRepBuilderAPI_MakeEdge).
   - Attach pcurves explicitly: closed-form 2D lines and circles for planes, cylinders and cones; ShapeConstruct_ProjectCurveOnSurface otherwise. Then BRepLib::SameParameter.
   - Do not rely on MakeFace to project for non-planar faces (REF).
7. **Faces.**
   - MakeFace(surface, outer wire), then Add inner wires.
   - ShapeFix_Face with FixMissingSeam and natural bounds for sphere and torus faces.
   - Closed faces with no boundary are built from the surface's natural bounds.
8. **Shell and solid.**
   - Assemble with BRep_Builder, reusing the shared edges, then MakeSolid and ShapeFix_Solid / BRepLib::OrientClosedSolid, then BRepCheck_Analyzer and a free-bounds check.
   - Fall back to BRepBuilderAPI_Sewing at a tolerance equal to the maximum measured edge or vertex tolerance (not a global guess), then the same checks.
9. **Tolerance policy.**
   - Linear tolerance per model ≈ k × the measured chord error of the input mesh (vertex-to-fitted-surface RMS / max), bounded below by the kernel's Precision::Confusion (1e-7).
   - Per-entity tolerances are set from measured deviations, not a global constant (K1 scales with edge length; Marinov2021pat uses a tight boundary and a loose interior).
10. **Fall-backs for unfittable regions.**
    - First, a freeform B-spline with boundary curves frozen to the neighbours' edges (Marinov2021pat; GeomPlate / BRepOffsetAPI_MakeFilling for N-sided regions).
    - Last resort, keep the triangles as planar faces sharing the region's boundary edges, merged by UnifySameDomain, and flag the face. The solid stays closed and the defect is localised.

**Why this order.** For CAD and FE meshes the segmentation, not SSI, is the reliable source of topology. SSI is well conditioned only for sharp edges. Every step has a direct OCCT or SciPy implementation that the stack report shows working on test geometry.

### 4.2 Alternatives

- **Cell-complex route for prismatic or sharp-edged parts.**
  - Extend all faces to bounded surfaces and run BOPAlgo_CellsBuilder or MakerVolume.
  - Label cells inside or outside with a generalised winding number or ray parity of the input mesh, or a PolyFit-style 0-or-2 edge constraint solved with `milp`.
  - Merge with UnifySameDomain.
  - This guarantees a closed solid, but needs every surface and fails at tangent transitions (Bauchet2020, NanWonka2017, ShapiroVossler1993).
  - Use it as a validation or repair path, and for parts without fillets.
- **Sew independently built faces.** Build each face from its own boundary curves (with SSI or polyline fits) and rely on Sewing with a measured tolerance. Simpler, but gaps are hidden in tolerances (Marussig2018).
- **Deformed "As-Is" with the original CAD model available:** global deformation map composed with the original NURBS, then degree reduction (Hube2023). Topology is preserved by construction.

### 4.3 Future improvements

- Constrained re-fitting at vertices of valence four or more and along smooth edges (shared-vertex and tangency constraints, K9 and Varady2008 §4), instead of tolerance enlargement.
- Setback vertex blends and transition surfaces fitted with G1 constraints (Varady2008, VaradyRockwood1997).
- Tangential-intersection detection using the discriminant test of Patrikalakis2004 Eq. 13 on fitted surfaces, to choose SSI versus constructive edges automatically.
- Learned edge or face proposals (Split-and-Fit, BRepFacetGen) only if an ML dependency is ever accepted. No published validity rates justify it now.

---

## 5. Acquisition requests

| Priority | Title | Authors, year, venue | DOI | Publisher link | Open-access link | Why it matters (problem) |
|---|---|---|---|---|---|---|
| Critical | Automatic extraction of surface structures in digital shape reconstruction | Várady, Facello, Terék, 2007, Computer-Aided Design 39(5):379–388 | 10.1016/j.cad.2007.02.011 | https://doi.org/10.1016/j.cad.2007.02.011 | none found | Detailed algorithms for separators, feature skeleton, contour classification and vertex-blend topology (A1, B) |
| Critical | Methods to recover constant radius rolling ball blends in reverse engineering | Kós, Martin, Várady, 2000, CAGD 17(2):127–160 | 10.1016/s0167-8396(99)00043-6 | https://doi.org/10.1016/s0167-8396(99)00043-6 | https://orca.cardiff.ac.uk/id/eprint/13565/1/blend%20radius.pdf (403 to automated fetch; manual download should work) | Fillet-to-face edges without SSI (B, E) |
| Critical | Boundary representation modelling with local tolerances | Jackson, 1995, Proc. 3rd ACM Symp. Solid Modeling and Applications, 247–254 | 10.1145/218013.218067 | https://dl.acm.org/doi/10.1145/218013.218067 | ACM lists free access (403 to automated fetch) | Tolerant B-rep theory used by Parasolid (D) |
| High | Automatic CAD model reconstruction from multiple point clouds for reverse engineering | Huang, Menq, 2002, JCISE 2(3):160–170 | 10.1115/1.1529210 | https://doi.org/10.1115/1.1529210 | none | Automated manifold-topology extraction into ACIS (A1, E) |
| High | Robust B-Rep reverse modeling from feature-level point-cloud instances to STEP-compatible CAD solids | Chen, Du, Xu, Yan, Yang, Sun, Chen, 2026, Advanced Engineering Informatics 78:105505 | 10.1016/j.aei.2026.105505 | https://doi.org/10.1016/j.aei.2026.105505 | none | The most recent work aimed at valid STEP solids (A, D, E) |
| High | Differential geometry of intersection curves of two surfaces | Ye, Maekawa, 1999, CAGD 16(8):767–788 | 10.1016/s0167-8396(99)00018-7 | https://doi.org/10.1016/s0167-8396(99)00018-7 | none | Tangential intersection curves (B) |
| High | Kinetic shape reconstruction | Bauchet, Lafarge, 2020, ACM TOG 39(5) | 10.1145/3376918 | https://doi.org/10.1145/3376918 | https://inria.hal.science/hal-02924409v1/file/tog2020.pdf (bot-blocked) | Cell-complex construction and labelling (A3) |
| High | Generative design conversion to editable and watertight boundary representation | Marinov et al., 2019, CAD 115:194–205 | 10.1016/j.cad.2019.05.016 | https://doi.org/10.1016/j.cad.2019.05.016 | none | Mesh to watertight B-rep joined to existing faces (E) |
| High | Topology preserving fitting of trimmed NURBS CAD model to deformed solids | Liu, Shen, Zhang, Holland, Li, Krishnamurthy, 2024 (SSRN) / IISE 2025 | 10.2139/ssrn.4993462 | https://doi.org/10.2139/ssrn.4993462 | SSRN (403 to automated fetch) | Deformed geometry with consistent trims |
| High | Shape Interrogation for CAD and Manufacturing, ch. 5–6 | Patrikalakis, Maekawa, 2002, Springer | 10.1007/978-3-642-04074-0 | https://doi.org/10.1007/978-3-642-04074-0 | MIT hyperbook (links script-obfuscated) | SSI methods, tangential intersections (B) |
| Medium | PolyFit: Polygonal surface reconstruction from point clouds | Nan, Wonka, 2017, ICCV | 10.1109/iccv.2017.258 | https://doi.org/10.1109/iccv.2017.258 | CVF open access (403 to automated fetch) | Exact ILP formulation (A3) |
| Medium | ε-Topological formulation of tolerant solid modeling | Qi, Shapiro, 2006, CAD 38(4) | 10.1016/j.cad.2005.10.010 | https://doi.org/10.1016/j.cad.2005.10.010 | none | Tolerance theory (D) |
| Medium | Separation for boundary to CSG conversion | Shapiro, Vossler, 1993, ACM TOG 12(1) | 10.1145/169728.169723 | https://doi.org/10.1145/169728.169723 | ACM free (403) | Curved half-space limits (A3) |
| Medium | Robustness in geometric computations | Hoffmann, 2001, JCISE 1(2) | 10.1115/1.1375815 | https://doi.org/10.1115/1.1375815 | none | Robust decisions (D) |
| Medium | Structure preserving CAD model repair | Bischoff, Kobbelt, 2005, CGF 24(3) | 10.1111/j.1467-8659.2005.00878.x | https://doi.org/10.1111/j.1467-8659.2005.00878.x | none found | Gap and overlap repair (D) |
| Medium | Geometric algorithms for detecting and calculating all conic sections in the intersection of any 2 natural quadric surfaces | Miller, Goldman, 1995, GMIP 57(1) | 10.1006/gmip.1995.1006 | https://doi.org/10.1006/gmip.1995.1006 | none | Robust quadric pairs (B) |
| Medium | Parameterizing and extending trimmed regions for tensor-product surface fitting | Vaitkus, Várady, 2018, CAD 104 | 10.1016/j.cad.2017.11.008 | https://doi.org/10.1016/j.cad.2017.11.008 | none | Freeform faces extended beyond trims (C, E) |
| Low | Three-dimensional halfspace CSG tree construction from implicit boundary representations | Buchele, Crawford, 2004, CAD 36(11) | 10.1016/j.cad.2004.01.006 | https://doi.org/10.1016/j.cad.2004.01.006 | none | A3 |
| Low | An evolutionary approach to the extraction of object construction trees from 3D point clouds | Fayolle, Pasko, 2016, CAD 74 | 10.1016/j.cad.2016.01.001 | https://doi.org/10.1016/j.cad.2016.01.001 | https://eprints.bournemouth.ac.uk/23373/1/tree_recovery.pdf | A3 |
| Low | CAD data repair (seed lead) | Butlin, Stops, 1996, 5th International Meshing Roundtable (unverified) | not confirmed | not found | not found | Existence unverified; D |

---

## 6. Open questions and contradictions

1. **Benchmark numbers disagree across papers.**
   - Split-and-Fit Table 2 gives ComplexGen FE/EV F1 = 0.599/0.572 and itself 0.778/0.753.
   - BRepFacetGen Table 2 gives ComplexGen 0.186/0.298 and Split-and-Fit 0.167/0.182.
   - The protocols differ, so learned methods cannot be ranked across papers.
   - None reports the share of outputs that form valid closed solids in a CAD kernel. That is the metric ReShape needs.
2. **SSI vs mesh intersection.** Point2CAD [K11] avoids analytic SSI for freeform surfaces as potentially unstable, while classical systems (K1, K3, Varady2008) use kernel SSI for sharp edges. Both agree that SSI must not be used for smooth edges, but the literature I read gives no numeric threshold for "sharp".
3. **Vertices of valence four or more.** K3 inserts short edges, Várady calls constrained common-vertex fitting hard and over-constrained, and OCCT allows tolerance enlargement but warns that it leaves trajectories undefined. No source compares these options quantitatively.
4. **Tolerances.** Marussig2018 argues that tolerances "cannot guarantee robust algorithms", OCCT is entirely tolerance-based, and Sederberg2008 removes gaps with T-splines (not available in OCCT). How large a sewing tolerance is safe for coarse FE meshes is not addressed in any source read.
5. **OCCT tolerance inequality.** The widely cited rule Tol(V) ≥ Tol(E) ≥ Tol(F) was not found explicitly in the current documentation pages read. Only UpdateTolerances (max over connected shapes) and the BREP definitions were found.
6. **Arrangement guarantees differ.** PolyFit guarantees a 2-manifold through the 0-or-2 constraint, while KSR (CGAL) guarantees only watertightness, not 2-manifoldness. Extending either to curved surfaces with tangent contacts is not covered by the sources read. Shapiro and Vossler call general curved separation poorly understood.
7. **Deformed geometry.** Hube2023 preserves topology through an exact composition but needs degree reduction (degrees up to 24). The effect of that reduction on watertightness was not quantified in the parts I read. CADConform's method could not be read.
8. **FE meshes without inner holes.** Park2019 handles only regions without inner holes. Varady2008 states that natural engineering faces are non-four-sided and have hole loops. Methods that rely on four-sided parameterisation (quad layouts, Coons) therefore need region-splitting or trimming strategies. Vaitkus2019 addresses this for one trimmed surface.
9. **Documentation version.** The OCCT pages read are for 8.0.2, while the stack has 8.0.1. Behaviour claims for 8.0.1 rest on the stack report probes.
