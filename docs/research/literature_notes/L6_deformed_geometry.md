# L6. Reconstruction of CAD geometry from deformed shapes (FEA-deformed geometry)

Prepared for the ReShape literature review. Date of search: 2026-12-14.
All statements are labelled by access level. "Secondary: X" means the statement comes from source X, not from the cited paper itself. "From memory, unverified" marks my own background knowledge. "Own analysis" marks reasoning that is mine and not taken from any paper.

---

## 1. Scope and search log

### 1.1 Scope

Three input scenarios were examined:

- **S1.** Only the deformed STL is available.
- **S2.** The original CAD (B-rep) and the deformed STL are available, with no displacement field.
- **S3.** The original CAD, the original FE mesh and the nodal displacement field are available.

Questions A to G of the assignment are answered in Section 2 and tracked in Section 6. I searched the following communities: CAD/CAE integration, grid-based (vertex) shape optimisation and CAD feedback, aerodynamic shape parameterisation (FFD, RBF), sheet-metal springback compensation, AM distortion compensation, turbomachinery hot-to-cold, aeroelastic jig shape, non-rigid metrology, skin model shapes, isogeometric analysis, and graphics deformation and registration. I also searched the documentation of commercial FEA and CAD tools.

### 1.2 Queries and sources

- **Crossref** (`query.bibliographic`). About 45 queries. These covered every seed lead, plus "hot-to-cold blade geometry", "jig shape aeroelastic", "Sarraga displacements prescribed", "mesh-based geometry Owen", "functional composition blossoming", "crossing knot lines composition", "trimming isogeometric review", "parametric effectiveness", "vertex morphing", "isogeometric B-Rep analysis", "form defects natural modes", "DCT form error", "shape shrinkage compensation", "NURBS distortion compensation additive" and "fixtureless inspection". I also used about 25 DOI look-ups (`/works/<DOI>`) to confirm DOIs.
- **OpenAlex** (`/works?search=`, `/works/doi:`). About 30 queries, used for abstracts and open-access locations. Many Elsevier abstracts are withheld in OpenAlex. One OpenAlex abstract was wrong: the abstract attached to Larsen2009 belongs to another paper, so I ignored it.
- **Semantic Scholar.** The search endpoint returned HTTP 429 (rate-limited). One batch call worked. It returned machine-generated "TLDR" summaries but no abstracts, and those are labelled secondary where used.
- **arXiv API.** Queries: `all:deformed AND CAD AND reconstruction`, `abs:"CAD reconstruction" AND "shape optimization"`, `abs:B-Rep AND deformation AND NURBS`, `abs:as-built AND CAD AND deviation`. Few hits; the key hit was arXiv:2205.04356 (Hube2023).
- **NASA NTRS API.** Samareh2004 (full text) and the jig-twist record Xiong2023.
- **WebSearch.** About 20 queries: B-Rep morphing, Sieger constrained deformation, the Becker NURBS-fitting title, Lingbeek springback CAD, deformed-CAD reconstruction 2020-2025, the CADfix deformed mesh page, documentation for Ansys, Abaqus, COMSOL, HyperMesh and Simcenter, hot-to-cold, AM compensation, skin model shapes, the Sarraga abstract, and Gaun/Bestle.
- **WebFetch / curl + pdftotext.** Full texts were read for Louhichi2015, Louhichi2009EJCM, Hube2023, Baumgartner2017, Gagliardi2019, Lingbeek2005, Samareh2004, Sieger2015, Sieger2016, Botsch2008, Sabri2013 and Bushra2026. Vendor pages were also fetched (Section 2.7).

### 1.3 Tools and sites that failed (no circumvention attempted)

- mediaTUM (Baumgärtner dissertation), hal.science (Abenhaim2015 and the Hughes2005 open-access copy), and ETS espace for one 10 MB+ file. These are protected by an "Anubis" bot challenge, or the file was too large for WebFetch.
- BYU ScholarsArchive (Doolin 2015 thesis) and Springer link (Marussig2018 open-access PDF), both blocked by Cloudflare or a client challenge. dl.acm.org (Sederberg1986, DeRose1993 open-access PDFs) returned an HTML challenge page.
- ScienceDirect returned HTTP 403 (Zhang2020 open access, Babanezhad 2016 Procedia open access). mechanics-industry.org returned HTTP 403 (Louhichi2009MI open-access PDF).
- abaqus-docs.mit.edu returned HTTP 410. A 2016 mirror at ceae-server.colorado.edu was used instead.
- Ansys "innovation space" knowledge pages are JavaScript-rendered, so no content was retrieved. The public ansyshelp pages worked.
- A USPTO scanned patent PDF (US 12190023) contained only page images, so its text was not read.

I did not install any software, did not touch the project directory, and stored temporary files only in a temporary working folder.

---

## 2. Topic synthesis

### 2.1 What the problem really is, and why it differs from ordinary reverse engineering

A deformed FE result differs from a scan in three ways.

1. It is clean and noise-free, but faceted at FE resolution. Curved CAD faces are replaced by chords, so the deformed STL carries both discretisation error and the physical deformation.
2. In S3 it carries an exact material correspondence. Every node of the deformed mesh is the image of a known node of the undeformed mesh, and the undeformed mesh was generated from the CAD.
3. The topology of the B-rep is normally unchanged: same faces, edges, vertices and adjacency.

The published CAD/CAE-integration work builds on point 3 explicitly. [Louhichi2015] (FULL) states that the reconstructed deformed model has the same number of faces and edges as the nominal model, so "only the geometry changes". [Louhichi2009EJCM] (FULL) makes the same assumption and lists topology change as future work. [Hube2023] (FULL) reframes the task as a *shape modification* problem rather than a reconstruction problem, because the initial CAD data is available. This framing is the most useful one for ReShape. In S3 (and in S2 after registration) the reconstruction is not a fit from scratch; it updates the geometry under a fixed topology.

The literature is small. The 2023 paper [Hube2023] (FULL) says the few existing reconstruction methods "mainly rely on spline fitting". Its citations name [Louhichi2009IJCC], [Louhichi2015] and [Becker2011] as essentially all of the dedicated prior work. My searches added the turbomachinery hot-to-cold work ([Gaun2014], [Holder2020], [Holder2022]), the TUM "isogeometric B-Rep mapping" ([Baumgartner2017], [Baumgartner2020]), RBF morphing of B-reps ([Gagliardi2019]), springback CAD modification ([Lingbeek2005]), AM compensation on native NURBS ([Zhang2020]) and [Sarraga2004]. I found no benchmark that compares these methods on common data.

### 2.2 Families of methods for S3 (CAD + mesh + displacement field)

**Family A: per-face sampling, then refit on a regular lattice.** [Louhichi2009EJCM, §5.1.1] and [Louhichi2015, §3.3-3.4] take this route. The steps are:

1. Generate a regular (u,v) lattice on each *undeformed* CAD face.
2. Find each lattice point's location in the undeformed mesh.
3. Move the point using the mesh deformation.
4. Interpolate a B-spline surface through the moved lattice, then trim it with the separately rebuilt edges.

Two published variants exist for step 3:

- [Louhichi2009EJCM] projects the lattice point onto the undeformed triangulation. It computes barycentric coordinates (u,v,w) in the triangle, places the point with the same barycentric coordinates in the deformed triangle, and refines it with Walton and Meek's G1 triangular patch. Lattice points that fall inside holes (inner loops) have no supporting triangle, so they are taken from a Coons patch built on the inner loop.
- [Louhichi2015, eq. 5-7] uses "weighted displacement estimation" (WDE). Each lattice point is moved by a distance-weighted mean of the displacements of the n_j mesh nodes within a radius R_j. The weighting exponent is not legible in the extracted text; inverse-distance weighting is the plausible reading but is unverified. R_j is "set depending on the surface curvature and the lattice grid".

Edges are rebuilt first, by centripetal-parameterised B-spline interpolation of the boundary nodes [Louhichi2015, eq. 1-4]. The surface is then trimmed by projecting the 3D edges to p-curves. Element shape functions of higher-order elements and RBF/thin-plate interpolation of the displacement field are *not* used in the papers I could read. The Louhichi group uses TPS only to optimise control-point locations in a fitting setting [BenMakhlouf2019IV] (ABSTRACT).

**Family B: per-face least squares on control-point displacements.** In [Gaun2014] (ABSTRACT) FE nodes are assigned to part-surfaces and projected onto them to get (u,v). The FE displacement is applied to the projected points, and the control-point displacements are found by "solving linear fitting problems". Position and tangent continuity come from "special treatment of the edge curves and their neighboring control points". The abstract flags singularities of the linear system at trimmed surfaces and with inadequate FE meshes.

[Baumgartner2017] (FULL) formulates the same mapping as one linear system over the whole B-rep. Its inputs are the initial CAD (NURBS), the surface discretisation and the nodal displacement vector field. The unknowns are control-point displacements. Continuity across trimmed edges and patch borders is imposed weakly with penalty or Lagrange terms taken from isogeometric B-Rep analysis (IBRA, [Breitenberger2015]). In the paper's words, the mapping is IBRA of the initial CAD "with a right-hand-side vector" holding the shape change. Knots are inserted beforehand where the original control net is too coarse. The paper states that G0 and G1 are maintained, that G2 is future work, and that the result inherits the polynomial degree of the original surfaces.

[Zhang2020] (ABSTRACT) does the same for AM pre-distortion. It uses "nonlinear least square fitting" on distorted FEA nodes "using the original NURBS parameters".

In generic form (own analysis, consistent with the descriptions above), with sample parameters (u_k, v_k) held fixed, these methods solve

  min over ΔP of  Σ_k w_k ‖Σ_i R_i(u_k,v_k) ΔP_i − d_k‖² + λ E_smooth(ΔP) + μ Σ_edges Σ_t ‖S_a(c_a(t)) − S_b(c_b(t))‖².

Here d_k is the displacement of the material point at (u_k,v_k), and the last term is the IBRA-style or penalty coupling along shared edges. The problem is linear and sparse. Because (u,v) is held fixed, the deformed surface stays parameterised by *material* coordinates. This means the original p-curves remain (approximately) valid trimming curves, and adjacent faces that track the same material edge stay close.

**Family C: one global deformation map composed with every spline.** [Hube2023] (FULL) fits a single trivariate Bézier volume T that maps the initial mesh vertices X to the deformed vertices X̂, by least squares (L-BFGS, or the linear system X̂ = R·D). It then composes T with every curve and surface of the IGES file. The composition T∘S is "mathematically exact", so the original watertightness is "largely preserved". T is defined in space, so features removed before meshing (defeaturing) are deformed too. Their Fig. 8 shows stiffeners absent from the FE model being carried along.

The paper states the cost: the composed degrees are [m1(n1+n2+n3), m2(n1+n2+n3)] (eq. 11, attributed to [Elber2017]). A bi-quadratic surface composed with a degree-4 trivariate already reaches degree 24, so the authors degree-reduce to (4,4) with knot insertion (Algorithm 2). T must be a single Bézier span: an inner spline that crosses a knot line of T gives, in general, an invalid result (§2.4). Crossing knot lines needs techniques such as [vanSosin2018], which they did not use. The method is therefore limited to "moderate, smooth deformations".

**Family D: space deformation of control points (FFD, RBF) followed by continuity repair.** [Gagliardi2019] (PARTIAL) moves the NURBS control points of a STEP B-rep with an RBF field d_M: S′(u,v) = Σ R_ij(u,v)(P_ij + d_M(P_ij)) (eq. 4-5). They state that this "generally violates continuity" between patches, and their Fig. 7 shows gaps on a wing B-rep. Their repair has three parts:

- G0 is restored per surface. They minimise Σ_t ‖Ŝ(Ĉ_pc(u_t)) − Ĉ_cs(u_t)‖² over a subset of control points near the trimming curve (eq. 6) and propagate the corrections with compactly supported Wendland C0 RBFs.
- G1 is restored with an SQP problem on the coplanarity determinant of tangent vectors (eq. 7).
- Surfaces that stay fixed are re-trimmed.

[Lingbeek2005] (FULL) applies a smooth springback-compensation field to the control points of die CAD in ICEM Surf. The modified CAD "will not be exactly identical to the modified mesh" because control points lie off the surface. They mitigate this by refinement (more control points, closer to the surface) and by raising surface degrees to 8. "Two small gaps" appeared at trimmed surfaces. [Brune2017] (secondary: Gagliardi2019) applies the same FFD box to CAD and mesh. The resulting CAD "only approximates" the grid surface and was demonstrated only for small modifications. [Sarraga2004] (METADATA; secondary: Semantic Scholar machine TLDR and Louhichi2009EJCM citing it) modifies CAD/CAM surfaces according to displacements prescribed at a finite set of points, such as FE node displacements, based on Sederberg-Parry morphing.

**The exactness issue (question D).** Moving control points by a non-affine field d is not the same as moving the surface: Σ R_i (P_i + d(P_i)) ≠ S + d∘S unless d is affine. This is own analysis, but it matches the observations of [Lingbeek2005] and [Gagliardi2019]. The discrepancy grows with the curvature of d and with the distance between the control polygon and the surface, and it shrinks under knot refinement. Exactness is possible only when d is itself a polynomial or B-spline map and the composition is computed symbolically ([Hube2023], [DeRose1993], [Elber2017]). Even then the degree explodes and must be reduced approximately. A NURBS composed with an RBF or a piecewise-linear FE field is not a NURBS of any degree (own analysis). So every practical route for FE displacement fields is an *approximation* whose error has to be measured. Trimmed faces add a further error source: p-curves live in the parameter domain, while the 3D edge curves and the two adjacent surfaces are deformed or fitted independently, so the shared edge no longer coincides ([Gagliardi2019] §2.2, [Lingbeek2005] §5).

### 2.3 Accuracy reported for S3-type methods

| Source | Case | Deformation magnitude | Reported error | Where measured |
|---|---|---|---|---|
| Louhichi2015 | Connecting rod, 16 faces | nodal displacement 0-0.17 mm | max 0.002 mm | Table 1; distance from interpolation nodes to the fitted surface |
| Louhichi2015 | Rocker toggle, 30 faces | 0-3.0 mm | max 15.0e-3 mm | Table 2; same metric |
| Louhichi2009EJCM | Bars in tension/bending, pressurised cylinder, plastic regime (3-15 % volume change) | not given | "order of 1e-4" for parts of size "order of 1e2" | §6; nodes projected on the fitted surface |
| Hube2023 | Plate with hole, 3352 pts, max deflection 18.88 mm | | T degree [3,2,1]: mean 0.296 mm, max 1.08 mm; T degree [19,18,1]: mean 0.021 mm, max 0.15 mm | §4.1, Table 1 |
| Hube2023 | Sensor box, 26177 pts, max 6.59 mm, mean 1.70 mm | | T degree [3,3,2]: mean 3.52e-3 mm, max 4.58e-2 mm; T degree [7,3,4]: mean 7.11e-4 mm, max 1.02e-2 mm; degree reduction to (4,4) adds ≈1e-8 mm to the max | §4.2-4.3, Table 3 |
| Lingbeek2005 | DaimlerChrysler flange part, die CAD in ICEM Surf | springback max 4.2 mm | normal distance between modified CAD and modified mesh < 0.2 mm; two small gaps | §5 |
| Baumgartner2017 | Crane hook compliance optimisation | n/a | compliance improvement 24.00 % (mesh) vs 24.01 % (reconstructed CAD); no geometric error reported | §5.2 |
| Holder2022 | sCO2 compressor, hot-to-cold | n/a | cold shapes deform to within 0.01 mm of hot-shape curves | abstract only |

Two cautions apply. First, the Louhichi errors are residuals at the fitted nodes themselves, not independent errors between nodes; this is a limitation of the metric, not a hidden error. Second, none of the papers reports edge gaps (watertightness) quantitatively, except qualitatively [Lingbeek2005] and through re-meshing success [Baumgartner2017].

### 2.4 S2: CAD + deformed STL without a displacement field (question B)

Here a correspondence has to be manufactured. The mature engineering literature is non-rigid metrology of compliant parts. [Sabri2013] (FULL) reviews it as follows:

- [Weckenmann2005] deforms the *scan* into the nominal using FE with manually identified fixation points ("virtual distortion compensation"). Its 2007 follow-up deforms the *CAD* toward the scan.
- GNIF [RadvarEsfahlan2012] assumes isometric deformation: geodesic distances are preserved. It finds CAD-to-scan correspondences by generalised multidimensional scaling and then performs FE non-rigid registration with boundary conditions.
- IDI [Abenhaim2011] is "based on the optimal step non-rigid ICP" of [Amberg2007]. It iteratively deforms the meshed CAD until it matches the scan, keeping it smooth so that surface defects are not absorbed. A threshold test then separates defects from distortion.

[Sabri2013]'s own pipeline is manual pre-alignment, then rigid ICP [Besl1992], then GNIF correspondences, then displacement boundary conditions on fixation areas, then FE (Ansys) non-rigid registration, then nearest-point deviation.

The assumptions are explicit. GNIF needs near-isometry. IDI needs smoothness and thickness-dependent flexibility parameters. FE-based methods need material data and boundary conditions. Abenhaim's compliance scale (secondary: Sabri2013, Table 1) classes a part as non-rigid when a 40 N force produces a displacement of about 10 % of the tolerance.

From graphics, [Amberg2007] (secondary: trimesh source code, which states that it implements "the core algorithm ... at the end of page 3") solves per-vertex affine transforms. The energy has a data term, a stiffness term on differences of the transforms of neighbouring vertices (node-arc incidence matrix, with γ weighting translation against rotation/skew), and an optional landmark term. The stiffness is decreased in steps. [Sumner2004] (correspondence part) and [Li2008] are alternatives. [Myronenko2010] (CPD) handles point sets probabilistically. [Tam2013] is the survey (all METADATA).

For ReShape the transfer of CAD face labels onto the deformed mesh follows from any of these registrations. After non-rigid registration of the CAD tessellation, each deformed-mesh triangle takes the label of the nearest registered CAD triangle. This is own analysis; no paper I read evaluated label-transfer accuracy at face boundaries.

An alternative route that avoids an explicit displacement field is to fit the nominal B-rep's control points directly to the deformed STL, with the nominal as initial guess and regularisation. Examples are Levenberg-Marquardt per face [BenMakhlouf2019] (ABSTRACT) and an RBF/IBRA-like mapping driven by closest-point residuals. I found no published accuracy for S2 specifically on FEA-exported meshes.

### 2.5 S1: deformed STL only (question C)

Published approaches either rebuild every face as a B-spline after identifying the per-face triangulation ([BenMakhlouf2019], [BenMakhlouf2019IV], [Elloumi2024]; all ABSTRACT), or build "mesh-based geometry". Mesh-based geometry places topology extracted from the FE model, using boundary conditions and surface features, over faceted or G1 quartic Bézier triangular patches [Owen2003] (ABSTRACT). Commercial equivalents are listed in §2.7.

The only explicit decision rule I found for keeping a face analytic is [Louhichi2009EJCM, §3 and §7]:

- for "small deformations" the face type is kept (a circular edge stays circular) and only its parameters are updated;
- for "large deformations" NURBS are used;
- at present the choice is made up front, not automatically, and making it automatic and per-face is listed as future work.

[Lingbeek2005, §5] makes the converse point. A planar (linear-by-linear) face "will remain flat" unless converted to freeform with raised degrees. So keeping analytic types silently discards the deformation.

For "analytic base surface plus a low-order deviation field", the closest published templates come from other communities:

- [Samareh2004] (FULL) parameterises a perturbation as a NURBS displacement surface over the (ξ,η) coordinates of a "marking surface": r_n = r_n^b + Σ_m C_m(ξ_n,η_n) v_m (eq. 1-4). The displacement can optionally be restricted to the normal direction, which cuts the unknowns by a factor of three.
- In tolerancing, form deviations are expanded in modes of the nominal: natural vibration modes [Samper2007] or DCT modes [Huang2002] (both METADATA).
- [Schleich2014] and [Anwer2013] (METADATA) define non-ideal "skin model shapes", which follow-up work represents as discrete point clouds or meshes (secondary: search snippet of FAU records).

None of these papers addresses FEA-deformed STL directly.

**Relating tolerance to deformation and mesh resolution.** I found no published guidance; this is an open research question. Own analysis: a linear FE mesh of a cylinder of radius R with edge length h has chordal sag s ≈ h²/(8R). Any deformation component smaller than about s cannot be distinguished from discretisation. A residual test against a best-fit primitive is therefore informative only when the tolerance τ exceeds about s. A face whose residual exceeds max(τ, k·s) has demonstrably left its primitive class.

The "over-idealising" risk follows directly. Snapping such a face to a primitive, or adding GlobFit-style relations (parallelism, coaxiality), removes exactly the physical deformation the As-Is mode must keep. Some deformations do preserve the primitive class, for example uniform radial expansion of a pressurised cylinder, which is [Louhichi2009EJCM]'s small-deformation case. These should be detected as "same type, new parameters", not as freeform.

### 2.6 Isogeometric analysis as the limiting case (question E)

In IGA the analysis basis is the CAD spline basis, so the deformed geometry is the CAD geometry with displaced control variables [Hughes2005] (from memory, unverified in this session; METADATA verified). [Louhichi2015, §2.1] (FULL) notes that in IGA "the deformed model ... is a CAD model on its own". However, it describes IGA as limited to 2-D linear elasticity and simple topology. That is outdated, since [Breitenberger2015] (METADATA) performs nonlinear IGA on trimmed multi-patch B-reps.

For ordinary FE results, the relevant bridge is to *project* the FE displacement field onto the CAD's spline spaces with weak edge coupling. This is exactly the "isogeometric B-Rep mapping" of [Baumgartner2017]. The projection error depends on the FE field's regularity (C0, piecewise linear or quadratic) and on the spline refinement. I found no published error estimate for this mapping (open question). Trimming remains the weak point for watertightness; [Hube2023] cites [Marussig2018] for the statement that all trimmed CAD data are inherently approximate.

### 2.7 Commercial tools (question G; pages fetched this session)

- **Ansys Mechanical, "Geometry from Deformation Results" (2024 R2 help, public page).**
  - What it does: links the deformed geometry and mesh from an upstream Static Structural, Transient Structural, Modal, Eigenvalue Buckling, Explicit Dynamics or LS-DYNA result into a downstream Mechanical system.
  - Settings and transfers: a displacement scale factor and a time/mode setting; named selections transfer.
  - Stated limitations: rigid and gasket bodies do not transfer; line-body orientation nodes are not updated; "deformed geometry carries the same limitations as importing mesh-based geometry". In other words, the output is mesh-based, not NURBS.
- **Ansys Mechanical, Data Export (2025 R1 help).** STL export of results follows the display scale; when deformation is scaled in, "the model is exported in the deformed shape". Binary STL loses body information; ASCII keeps it.
- **Ansys forum posts (vendor staff, not official documentation).** Converting a deformed STL to a solid in SpaceClaim works through facet tools, is "not recommended for geometries having curved faces", and is "not robust". These are reported, not verified.
- **Ansys inverse solving (hot-to-cold; 2025 R1 Technology Demonstration Guide ch. 55).** The iterative hot-to-cold loop is "resource- and time-intensive". Inverse solving obtains the cold geometry "in a single solution". The output format and CAD export are not described.
- **Abaqus/CAE (2016 documentation mirror).** "Import deformed configuration" from an ODB creates an *orphan mesh* part at a chosen step and frame. Geometry is rebuilt manually with Geometry Edit "Face from element faces" (one shell face per selection, stitched to neighbours), followed by clean-up and "Create solid from shell". No surface type or fitting tolerance is documented. The scripting call `PartFromOdb(shape=DEFORMED)` appears in an MIT-hosted example script (secondary: search snippet).
- **COMSOL (6.3 reference page; 2016 blog).** "Remesh Deformed Configuration" creates "a new geometry" from the deformed mesh, mainly for remeshing. Any 3-D surface plot with a deformation node can be exported as STL and re-imported as a geometry object. The remeshed shape is treated as stress-free ("not considering residual stresses"). Conversion to NURBS/STEP is not mentioned.
- **Altair HyperMesh, "FE Geometry".** "Topology on top of mesh". Features are created from element-normal angles ("Simple", "Connected", "Curvature Based"). Many operations are listed as unsupported on FE geometry (offset, fillets, Boolean, midsurface, tetra/hex meshing). STEP/IGES export is not mentioned. The Deformed tool is for display.
- **Siemens (Simcenter blog, R. Braun, 31 Oct 2024; vendor marketing).** Cold-to-hot: export the deformed mesh as STL from Simcenter 3D, then morph the *cold CAD* to match it with NX global deformation or "OmniFree". The CAD "retains its attributes ... including naming conventions". No accuracy figures are given.
- **CADfix (CAD Interop reseller page; vendor claim).** Input is a deformed mesh (STL, Ansys, Abaqus, Nastran, LS-DYNA formats); output is STEP, Parasolid or ACIS with NURBS surfaces and reconstructed fillets. Topology is preserved "when it exists". The stated mesh-to-B-rep gap is "below the typical mesh edge length", and local mesh refinement is recommended for sub-millimetre accuracy.

**Overall picture.** The FEA vendors export a *faceted or mesh-based* deformed body. NURBS-quality CAD of the deformed state comes either from morphing the nominal CAD (Siemens NX; academically [Gaun2014], [Hube2023], [Baumgartner2017]) or from third-party surface fitting (CADfix).

### 2.8 Use cases and required accuracy (question F)

- **Assembly or interference checks in the deformed state** [Louhichi2015]. Errors two orders below the displacements were judged adequate; there is no formal requirement.
- **Shape optimisation feedback.** The criterion is preservation of the performance gain (24.00 % vs 24.01 %) plus G0/G1 continuity and meshability [Baumgartner2017].
- **Springback die compensation.** Class-A panels need smoothness across trimmed patches, and CAD-to-mesh deviation must stay below 0.2 mm on a 4.2 mm springback [Lingbeek2005]. The authors stress that the compensation cannot be more accurate than the FE springback prediction (an 80 % accurate FE and 70 % compensation give 56 % overall).
- **AM distortion compensation.** Feature-based CAD compensation reached a mean absolute percent error of 0.087 % vs 1.82 % for STL-based compensation, with a maximum error of 0.195 mm vs 0.255 mm on one part [Bushra2026, Table 2 and text] (PARTIAL). Native-NURBS compensation [Zhang2020] targets flatness and cylindricity (GD&T) values.
- **Hot-to-cold.** Results are "well below machining tolerances" after nine iterations [Holder2020], with deformed cold shapes within 0.01 mm of the hot shape [Holder2022] (both ABSTRACT).
- **Re-analysis on deformed geometry.** The COMSOL blog warns that the remeshed configuration carries no residual stress. The Ansys feature transfers named selections but not rigid or gasket bodies. No paper states the geometric accuracy re-analysis needs.
- **Tolerance analysis with deformed parts** [Korbi2021] (METADATA) and skin model shapes [Schleich2014] (METADATA). Requirements are not documented in what I could read.

---

## 3. Publication records

Access levels: FULL = read the full text; PARTIAL = sections named; ABSTRACT = abstract only; METADATA = bibliographic record only. "DOI confirmed" means confirmed through the Crossref API (or DataCite where stated). Review priority: 1 = must study, 2 = useful, 3 = background.

### 3.1 Dedicated deformed-CAD reconstruction

**[Louhichi2015]** Louhichi B., Abenhaim G.N., Tahan A.S. "CAD/CAE integration: updating the CAD model after a FEM analysis." *Int. J. Adv. Manuf. Technol.* 76(1-4):391-400. Online 2014-08-31; issue 2015.
- DOI 10.1007/s00170-014-6248-y (confirmed, Crossref). Author accepted manuscript at https://espace2.etsmtl.ca/id/eprint/8690/1/CADCAE-integration-Updating-the-CAD-Model-after-a-FEM-analysis.pdf
- Access: **FULL** (author manuscript, 16 pp.).
- Contribution: updates a nominal B-rep from an FE result under fixed topology. Edges are rebuilt by centripetal B-spline interpolation of boundary nodes. Faces are rebuilt by moving a regular (u,v) lattice of the undeformed face with "weighted displacement estimation" (WDE), interpolating a B-spline surface and trimming with the projected edges. Implemented with the SolidWorks API (mesh-to-entity identification and B-rep construction) and Matlab.
- Equations: eq. 1-4 (curve interpolation, centripetal parameters, averaging knots); eq. 5-7 (WDE: distance-weighted mean of nodal displacements within radius R_j; P′_j = P_j + δ_j); eq. 8-9 (surface interpolation, Piegl and Tiller).
- Accuracy: Tables 1-2, see §2.3.
- Limitations: needs per-entity node identification from the FE tool (mesh-geometry associativity); the R_j choice is heuristic; the error is measured only at the nodes; no gap or continuity measurement; no higher-order shape functions.
- Open source: none found.
- Relevance: S3 baseline that is directly implementable in OCC (GeomAPI_PointsToBSplineSurface on a lattice, then BRepBuilderAPI_MakeFace with projected wires). **Priority 1.**

**[Louhichi2009EJCM]** Louhichi B., BenAmara A., François V. "Reconstruction automatique des entités d'un modèle BREP à partir d'un maillage déformé." *European Journal of Computational Mechanics* 18(2):177-194, 2009.
- DOI 10.3166/ejcm.18.177-194 (printed on the paper; confirmed, Crossref). Also 10.13052/ejcm.18.177-194 (River Publishers; confirmed, Crossref). OA: https://journals.riverpublishers.com/index.php/EJCM/article/download/1767/995
- Access: **FULL** (in French).
- Contribution:
  - Defines the small/large-deformation split. Small: keep entity types and update parameters. Large: rebuild as NURBS.
  - Approach 1 (§5.1.1): parametric lattice, then projection on the undeformed mesh, then barycentric transfer to the deformed triangle with a Walton-Meek G1 patch, plus a Coons patch for holes.
  - Approach 2 (§5.1.2): Open CASCADE energy-based ("plate") surface constrained by the rebuilt deformed edge curves and the interior nodes. It works from an inertia plane to an initial and then a final surface.
  - Approach 2 is retained. Approach 1 loses accuracy for large deformations and leaves faces that "do not stick perfectly" to the edges.
- Accuracy: errors "order 1e-4" for parts of size "order 1e2" in the plastic regime (§6).
- Limitations: the deformation regime is chosen manually up front; bulges or peaks appear on coarse meshes (refinement or point insertion advised); fixed topology.
- Open source: no.
- Relevance: the GeomPlate route is directly available in pythonocc (GeomPlate_BuildPlateSurface, GeomPlate_MakeApprox, BRepOffsetAPI_MakeFilling). **Priority 1.**

**[Louhichi2009MI]** Louhichi B., Tlija M., BenAmara A., François V. "Reconstruction d'un modèle CAO à partir d'un maillage déformé" (application to large displacements). *Mécanique & Industries* 10(6):477-486, 2009.
- DOI 10.1051/meca/2010007 (confirmed). OA PDF listed (https://www.mechanics-industry.org/articles/meca/pdf/2009/05/mi0451-2008.pdf), but automated access returned 403.
- Access: **ABSTRACT** (OpenAlex). Rebuilds geometric and topological entities from a deformed mesh, for large displacements.
- **Priority 2** (acquisition).

**[Louhichi2009IJCC]** Louhichi B., Aifaoui N., Hamdi M., BenAmara A., François V. "An optimization-based computational method for surface fitting to update the geometric information of an existing B-Rep CAD model." *International Journal of CAD/CAM* 9(1):17-24, 2009 (as cited in Louhichi2015).
- DOI: not confirmed. Not found on Crossref. OpenAlex lists it under "International Journal of CAD/CAM".
- Access: **ABSTRACT** (OpenAlex). Rebuilds the B-rep surface model from the deformed triangulation; demonstrated on a centrifugal pump.
- Contradiction: Hube2023 cites it as *Int. J. Computer Applications in Technology* 09:17-25.
- **Priority 2.**

**[BenMakhlouf2019]** Ben Makhlouf A., Louhichi B., Mahjoub M.A., Deneux D. "Reconstruction of a CAD model from the deformed mesh using B-spline surfaces." *Int. J. Computer Integrated Manufacturing* 32(7):669-681, 2019.
- DOI 10.1080/0951192x.2019.1599442 (confirmed).
- Access: **ABSTRACT**. Rebuilds faces, edges and vertices as B-splines from entities extracted from the deformed mesh (triangulations, arcs, nodes); Levenberg-Marquardt interpolation/approximation.
- Limitations unknown beyond the abstract.
- Relevance: S1/S2. **Priority 1 for acquisition.**
- Related: Makhlouf A. et al., "Approach for CAD model reconstruction from a deformed mesh", AICCSA 2017, pp. 327-333, DOI 10.1109/aiccsa.2017.181 (confirmed, METADATA).

**[BenMakhlouf2019IV]** Ben Makhlouf A., Louhichi B., Deneux D., Mahjoub M.A. "Reconstruction of the CAD model using TPS surface." *Proc. 23rd Int. Conf. Information Visualisation (IV)*, pp. 417-424, 2019.
- DOI 10.1109/iv.2019.00077 (confirmed).
- Access: **ABSTRACT**. Uses thin-plate splines to optimise control-point locations of B-spline surfaces for "complex surfaces" of a deformed mesh.
- **Priority 2.**

**[Elloumi2024]** Elloumi N., Ben Makhlouf A., Mohammed Alshuqayran N., Louhichi B. "Enhancement of B-Spline surface rebuilding for deformed CAD model reconstruction." *Int. J. Modeling, Simulation, and Scientific Computing* 15(06):2550005, 2024.
- DOI 10.1142/s1793962325500059 (confirmed). OpenAlex lists the venue as "Advances in Complex Systems"; Crossref is taken as authoritative.
- Access: **ABSTRACT**. Inserts points into the distorted mesh with Walton's method before B-spline fitting; reports accuracy gains vs no insertion (numbers not available).
- Preprint: SSRN 10.2139/ssrn.4005926 (2022; confirmed; not read).
- Related: IV 2021 paper, DOI 10.1109/iv53921.2021.00057 (METADATA).
- Relevance: coarse FE meshes. **Priority 2.**

**[Hube2023]** Hube S., Pohlmann R., Elgeti S. "Seamless integration of analysis and design: automatic CAD reconstruction of post-analysis geometries." *Advances in Computational Science and Engineering* 1(2):162-179, 2023.
- DOI 10.3934/acse.2023007 (confirmed). Preprint arXiv:2205.04356v3 (read). Data: RWTH-2023-05453 (IGES files; not checked).
- Access: **FULL** (arXiv v3).
- Contribution: global trivariate Bézier deformation T fitted to initial→deformed mesh vertices; exact functional composition with every spline of a NURBS-only IGES; low-degree approximation (Algorithm 2, knot insertion plus degree reduction to 4); reconstruction of defeatured parts.
- Equations: eq. 1 (trivariate), eq. 2-5 (fitting objective), eq. 6-8 (composition), eq. 9 (parameters by affine embedding), eq. 11 (degree growth).
- Accuracy: Tables 1-4 (see §2.3). Plate example timing: global fit 20 s vs 4.3e4 s cumulative for per-spline fitting (Table 2).
- Limitations: a single Bézier span means moderate, smooth deformations only; high degrees (up to 24) need post-reduction; slight loss of watertightness after reduction; NURBS-only IGES input; no local refinement.
- Open source: not found.
- Relevance: S3 (and S2 if a vertex correspondence is created). Elegant for global smooth deformations; impractical with OCC because there is no symbolic composition (own assessment). **Priority 1.**

**[Baumgartner2017]** Baumgärtner D., Breitenberger M., Bletzinger K.-U. "Free-form shape optimization using CAD models." *11th European LS-DYNA Conference*, Salzburg, 2017.
- No DOI. https://lsdyna.ansys.com/wp-content/uploads/2025/03/free-form-shape-optimization-using-cad-models.pdf
- Access: **FULL** (short conference paper).
- Contribution: "isogeometric B-Rep mapping". A linear mapping of nodal shape changes to control-point displacements of the original CAD, with weak penalty or Lagrange coupling at trimmed edges and patch borders (IBRA). Knot insertion adds flexibility. G0/G1 continuity of the original model is maintained.
- No equations printed.
- Accuracy: performance only (§5.2).
- Limitations: G2 not yet maintained; no geometric error figures.
- Open source: the TUM group's Kratos ShapeOptimizationApplication probably contains it (from memory, unverified).
- Relevance: the strongest formulation for S3 with watertightness control. **Priority 1.**

**[Baumgartner2020]** Baumgärtner D. "On the grid-based shape optimization of structures with internal flow and the feedback of shape changes into a CAD model." Doctoral thesis, TU München, 2020. https://mediatum.ub.tum.de/doc/1547679/
- No DOI found.
- Access: **METADATA** plus a search-engine summary (secondary: WebSearch snippet). "B-Rep morphing" handles trimmed multi-patch B-reps, with the mapping "extended by constraints". The full text was blocked by a bot challenge.
- **Priority 1 (acquisition).**

**[Gagliardi2019]** Gagliardi F., Giannakoglou K.C. "RBF-based morphing of B-Rep models for use in aerodynamic shape optimization." *Advances in Engineering Software* 138:102724, 2019.
- DOI 10.1016/j.advengsoft.2019.102724 (confirmed). Green OA: https://zenodo.org/records/3482751 (DOI 10.5281/zenodo.3482751).
- Access: **PARTIAL** (abstract, §1-4 read; §5 results skimmed).
- Contribution: RBF interpolation of handle displacements to NURBS control points of STEP B-reps (eq. 3-5; Table 1 kernels: IMQ, Wendland C2/C0, TPS); multi-step deformation; G0 repair by curve-on-surface vs p-curve minimisation (eq. 6) with RBF regularisation; G1 repair by the tangent coplanarity determinant (eq. 7) with SQP; re-trimming; CFD surface-grid update by RBF in parameter space.
- Limitations: designed for handle-driven design changes, not for fitting a given displacement field; gaps appear before repair; knot insertion sometimes needed.
- Relevance: continuity-repair recipe for S3/S2. **Priority 1.**

**[Gaun2014]** Gaun L., Bestle D., Huppertz A. "Hot-to-cold CAD geometry transformation of aero engine parts based on B-spline morphing." *ASME Turbo Expo 2014*, Vol. 2B, GT2014-26683, V02BT45A020.
- DOI 10.1115/gt2014-26683 (confirmed).
- Access: **ABSTRACT** (see §2.2 Family B). Implemented in Unigraphics NX 7.5; compressor aerofoil and exhaust mixer examples.
- Relevance: the closest published S3 method, with edge-continuity treatment. **Priority 1 (acquisition).**

**[Holder2020]** Holder J.M., Turner M.G., Celestina M.L. "Automated turbomachinery hot-to-cold transformation." *AIAA SciTech 2020*, AIAA 2020-0871.
- DOI 10.2514/6.2020-0871 (confirmed).
- Access: **ABSTRACT**. Iterative subtraction of deformations; converged after 9 iterations "well below machining tolerances".
- **Priority 2.**

**[Holder2022]** Holder J.M. et al. "Improved automated turbomachinery hot-to-cold transformation with cold-to-hot capabilities for off-design analysis." *AIAA SciTech 2022*.
- DOI 10.2514/6.2022-2436 (confirmed).
- Access: **ABSTRACT**. Cold shapes deform to within 0.01 mm of hot-shape curves; off-design efficiency differences up to 1 %.
- **Priority 3.**

**[Becker2011]** Becker G., Schäfer M., Jameson A. "An advanced NURBS fitting procedure for post-processing of grid-based shape optimizations." *49th AIAA Aerospace Sciences Meeting*, AIAA 2011-891.
- DOI 10.2514/6.2011-891 (confirmed).
- Access: **ABSTRACT**. Two-step fitting of structured and unstructured grid points with NURBS curves and surfaces (2D/3D) as a back end to Jameson's SYN83/SYN107.
- **Priority 2.**

**[Brune2017]** Brune A., Weber Martins T., Anderl R. "Morphing boxes for the integration of shape optimization in the product design process." *Computer-Aided Design and Applications* 15(2):219-226, 2017/2018.
- DOI 10.1080/16864360.2017.1375672 (confirmed).
- Access: **METADATA**; content secondary: Gagliardi2019 (§1). The same FFD is applied to the CAD and the grid; the CAD only approximates the grid surface; small modifications only.
- **Priority 2.**

**[Sarraga2004]** Sarraga R.F. "Modifying CAD/CAM surfaces according to displacements prescribed at a finite set of points." *Computer-Aided Design* 36(4):343-349, 2004.
- DOI 10.1016/s0010-4485(03)00101-5 (confirmed).
- Access: **METADATA**. Content secondary: Semantic Scholar machine TLDR (prescribed point displacements, e.g. FE node displacements; Sederberg-Parry morphing) and Louhichi2009EJCM (an "energy" method).
- **Priority 1 (acquisition).**

**[Owen2003]** Owen S.J., White D.R. "Mesh-based geometry." *Int. J. Numer. Meth. Engng* 58(2):375-395, 2003.
- DOI 10.1002/nme.773 (confirmed).
- Access: **ABSTRACT**. Topology extracted from an FE model using boundary conditions and features; geometry as linear facets or G1 4th-order Bézier patches.
- Relevance: S1 fallback representation and the meaning of the Ansys term "mesh-based geometry". **Priority 2.**

### 3.2 Manufacturing compensation

**[Lingbeek2005]** Lingbeek R., Huétink J., Ohnimus S., Petzoldt M., Weiher J. "The development of a finite elements based springback compensation tool for sheet metal products." *J. Mater. Process. Technol.* 169(1):115-125, 2005.
- DOI 10.1016/j.jmatprotec.2005.04.027 (confirmed). OA: https://ris.utwente.nl/ws/files/6615440/jmpt_2005_lingbeek.pdf
- Access: **FULL**.
- Contribution and equations:
  - DA: C = R + a(S − R) (eq. 3-4).
  - SDA: polynomial field Φ = Σ a_k x^f y^g z^h fitted by an area-weighted L2 projection (eq. 8-21) so that it can be applied to any mesh or CAD.
  - SCO: Bézier "control surfaces" fitted to the reference and springback meshes; transformation surface Ψ = P_ref + a(P_sb − P_ref) (eq. 37); tool nodes moved by projection and normal offset (eq. 39-40).
  - CAD modification (§5): convert analytic to freeform, move control points, raise degrees to 8, < 0.2 mm deviation, two gaps at trimmed surfaces.
- Limitations: global low-order fields filter detail; higher polynomial orders become unstable; continuity constraints are not stored in the CAD data.
- Relevance: evidence on control-point displacement vs surface displacement and on trimmed-face gaps. **Priority 1.**

**[Gan2004]** Gan W., Wagoner R.H. "Die design method for sheet springback." *Int. J. Mech. Sci.* 46(7):1097-1113, 2004.
- DOI 10.1016/j.ijmecsci.2004.06.006 (confirmed).
- Access: **METADATA**; the displacement-adjustment principle is secondary: Lingbeek2005.
- **Priority 3.**

**[Zhang2020]** Zhang B., Li L., Anand S. "Distortion prediction and NURBS based geometry compensation for reducing part errors in additive manufacturing." *Procedia Manufacturing* 48:706-717, 2020.
- DOI 10.1016/j.promfg.2020.05.103 (confirmed). OA (Elsevier Procedia), blocked (403) for automated access.
- Access: **ABSTRACT** (inherent-strain FE prediction; distorted FE nodes; nonlinear least squares on the native NURBS with the original parameters).
- Follow-up: Li, Zhang, Anand, *Manufacturing Letters* 49:1037-1048, 2026, DOI 10.1016/j.mfglet.2026.08.011 (ABSTRACT).
- **Priority 1 (acquisition).**

**[Afazov2017]** Afazov S., Denmark W.A.D., Lazaro Toralles B., Holloway A., Yaghi A. "Distortion prediction and compensation in selective laser melting." *Additive Manufacturing* 17:15-22, 2017.
- DOI 10.1016/j.addma.2017.07.005 (confirmed).
- Access: **METADATA**; secondary: Bushra2026 (compensation in mesh/STL form).
- **Priority 3.**

**[Bushra2026]** Bushra J., Rahman M.H., Budinoff H.D., Shafae M.S. "Reverse engineering of additively manufactured parts: integrating 3D scanning and simulation-driven distortion compensation." *Rapid Prototyping Journal* 32(6):1300-1318, 2026.
- DOI 10.1108/rpj-06-2024-0267 (confirmed). OA: arXiv:2509.05857.
- Access: **PARTIAL** (§1, Table 1, §2.2, §3.1).
- Contribution: STL-based (scale-factor) vs CAD-based (key-dimension iteration, eq. 6-7) compensation; Table 1 compares commercial tools by output format (Ansys Additive and Netfabb: STL; Simufact and Simcenter: editable CAD).
- Results: APE 0.087 % (CAD) vs 1.82 % (STL).
- Limitations: single-parameter key dimensions; scan-based.
- Relevance: evidence that design-intent (parametric) outputs beat faceted ones for compensation. **Priority 2.**

**[Huang2015]** Huang Q., Zhang J., Sabbaghi A., Dasgupta T. "Optimal offline compensation of shape shrinkage for three-dimensional printing processes." *IIE Transactions* 47(5):431-441 (online 2014).
- DOI 10.1080/0740817x.2014.955599 (confirmed).
- Access: **METADATA**.
- **Priority 3.**

### 3.3 Deformation of spline geometry (FFD, RBF, composition)

**[Samareh2004]** Samareh J.A. "Aerodynamic shape optimization based on free-form deformation." *10th AIAA/ISSMO MAO Conference*, AIAA 2004-4630.
- DOI 10.2514/6.2004-4630 (confirmed). OA: https://ntrs.nasa.gov/api/citations/20040110340/downloads/20040110340.pdf
- Access: **FULL**.
- Contribution: perturbation parameterisation with NURBS "design surfaces" over marking-surface coordinates (eq. 1-4); optional normal-only motion; analytic sensitivities.
- Limitations: "small to medium" changes; grid-based.
- Relevance: template for "base + deviation field". **Priority 2.**

**[Samareh2001]** Samareh J.A. "Survey of shape parameterization techniques for high-fidelity multidisciplinary shape optimization." *AIAA Journal* 39(5):877-884, 2001.
- DOI 10.2514/2.1391 (confirmed).
- Access: **METADATA**. Its eight-category taxonomy is secondary: Samareh2004.
- **Priority 3.**

**[Sederberg1986]** Sederberg T.W., Parry S.R. "Free-form deformation of solid geometric models." *SIGGRAPH Comput. Graph.* 20(4):151-160, 1986.
- DOI 10.1145/15886.15903 (confirmed). ACM open-access PDF blocked by a challenge.
- Access: **METADATA**; the method is described in secondary sources: Sieger2015 eq. 1-2 and Samareh2004 §III.
- **Priority 2.**

**[Coquillart1990]** Coquillart S. "Extended free-form deformation: a sculpturing tool for 3D geometric modeling." *SIGGRAPH Comput. Graph.* 24(4):187-196, 1990. DOI 10.1145/97880.97900 (confirmed). **METADATA**. **Priority 3.**

**[Hsu1992]** Hsu W.M., Hughes J.F., Kaufman H. "Direct manipulation of free-form deformations." *SIGGRAPH Comput. Graph.* 26(2):177-184, 1992. DOI 10.1145/142920.134036 (confirmed). **METADATA**; the DM-FFD pseudo-inverse is secondary: Sieger2015 eq. 3-5. **Priority 3.**

**[Lamousin1994]** Lamousin H.J., Waggenspack W.N. "NURBS-based free-form deformations." *IEEE CG&A* 14(6):59-65, 1994. DOI 10.1109/38.329096 (confirmed). **METADATA**. **Priority 3.**

**[DeRose1993]** DeRose T.D., Goldman R.N., Hagen H., Mann S. "Functional composition algorithms via blossoming." *ACM TOG* 12(2):113-135, 1993. DOI 10.1145/151280.151290 (confirmed). **METADATA**. **Priority 2.**

**[Elber2017]** Elber G. "Precise construction of micro-structures and porous geometry via functional composition." *Mathematical Methods for Curves and Surfaces*, LNCS 10521, pp. 108-125, 2017. DOI 10.1007/978-3-319-67885-6_6 (confirmed). **METADATA**; the degree formula is secondary: Hube2023 eq. 11. **Priority 3.**

**[vanSosin2018]** van Sosin B., Elber G. "Crossing knot lines in composition of freeform B-spline geometry." *CAGD* 62:217-227, 2018. DOI 10.1016/j.cagd.2018.03.009 (confirmed). **METADATA**. **Priority 2.**

**[Sieger2015]** Sieger D., Menzel S., Botsch M. "On shape deformation techniques for simulation-based design optimization." In *New Challenges in Grid Generation and Adaptivity for Scientific Computing*, SEMA SIMAI Springer Series 5, pp. 281-303, 2015.
- DOI 10.1007/978-3-319-06053-8_14 (confirmed). Author PDF: https://cg.cs.tu-dortmund.de/publications/2015-deformation.pdf
- Access: **PARTIAL** (§2, §3.4-3.5, §4, Table 3).
- Contribution:
  - FFD (eq. 1-2), DM-FFD via SVD pseudo-inverse (eq. 3-5), and RBF with the triharmonic kernel φ(r) = r³ plus a linear polynomial (eq. 6-8; globally C², exact interpolation).
  - Benchmark: RBFs reach far lower approximation error per DoF than DM-FFD (Fig. 12) and are recommended when exact constraint satisfaction is needed.
- Relevance: choice of interpolant for displacement fields (SciPy RBFInterpolator kernel="cubic", degree=1 matches this; own mapping). **Priority 1.**

**[Sieger2016]** Sieger D., Gaulik S., Achenbach J., Menzel S., Botsch M. "Constrained space deformation techniques for design optimization." *Computer-Aided Design* 72:40-51, 2016.
- DOI 10.1016/j.cad.2015.07.004 (confirmed). Author PDF: https://cg.cs.tu-dortmund.de/publications/2016-deformation.pdf
- Access: **PARTIAL** (abstract, §1, §6).
- Contribution: MLS space deformation with ShapeUp-style projection constraints that keep planar, cylindrical, circular and feature-line parts.
- Relevance: the opposite direction (keeping primitives during design changes). Useful for a Design-Intent mode that keeps prescribed primitives rigid. **Priority 2.**

**[deBoer2007]** de Boer A., van der Schoot M.S., Bijl H. "Mesh deformation based on radial basis function interpolation." *Computers & Structures* 85(11-14):784-795, 2007. DOI 10.1016/j.compstruc.2007.01.013 (confirmed). **METADATA** (cited for RBF kernels by Gagliardi2019 and Sieger2015). **Priority 3.**

**[Botsch2008]** Botsch M., Sorkine O. "On linear variational surface deformation methods." *IEEE TVCG* 14(1):213-230, 2008.
- DOI 10.1109/tvcg.2007.1054 (confirmed). Author PDF: https://igl.ethz.ch/projects/deformation-survey/deformation_survey.pdf
- Access: **PARTIAL** (abstract, §I, deformation-transfer subsection, §VI).
- Contribution: linear methods need local rotations to be inferred from positions, so they give only approximate results for large rotations. Deformation transfer is shown to be a special case of Poisson editing.
- Relevance: regularisers for S2 non-rigid fitting. **Priority 3.**

### 3.4 Registration and non-rigid metrology

**[Besl1992]** Besl P.J., McKay N.D. "A method for registration of 3-D shapes." *IEEE TPAMI* 14(2):239-256, 1992. DOI 10.1109/34.121791 (confirmed). **METADATA** (from memory, unverified: point-to-point ICP with closed-form rigid update). **Priority 2.**

**[Amberg2007]** Amberg B., Romdhani S., Vetter T. "Optimal step nonrigid ICP algorithms for surface registration." *CVPR 2007*.
- DOI 10.1109/cvpr.2007.383165 (confirmed).
- Access: **METADATA**; the algorithm structure is secondary: the trimesh 5.2.5 `registration.nricp_amberg` source in the project environment (per-vertex affine transforms; stiffness term with node-arc incidence matrix, eq. 10; data matrix, eq. 8; normal equations, eq. 12; parameters ws, wl, wn, γ).
- Implementation note (own check of source): with `use_faces=True`, nricp_amberg calls `proximity.closest_point`. The stack probe shows this fails without rtree, so use `use_faces=False` (cKDTree).
- **Priority 1** (used by IDI, Abenhaim2011).

**[Sumner2004]** Sumner R.W., Popović J. "Deformation transfer for triangle meshes." *ACM TOG (SIGGRAPH 2004)* 23(3):399-405. DOI 10.1145/1186562.1015736 (confirmed). **METADATA**; secondary: Botsch2008, and trimesh `nricp_sumner`. **Priority 3.**

**[Li2008]** Li H., Sumner R.W., Pauly M. "Global correspondence optimization for non-rigid registration of depth scans." *Computer Graphics Forum* 27(5):1421-1430, 2008. DOI 10.1111/j.1467-8659.2008.01282.x (confirmed). **METADATA**. **Priority 3.**

**[Myronenko2010]** Myronenko A., Song X. "Point set registration: coherent point drift." *IEEE TPAMI* 32(12):2262-2275, 2010. DOI 10.1109/tpami.2010.46 (confirmed). **METADATA**. **Priority 3.**

**[Tam2013]** Tam G.K.L. et al. "Registration of 3D point clouds and meshes: a survey from rigid to nonrigid." *IEEE TVCG* 19(7):1199-1217, 2013. DOI 10.1109/tvcg.2012.310 (confirmed). **METADATA**. **Priority 2.**

**[Sabri2013]** Sabri V., Tahan S.A., Pham X.T., Radvar-Esfahlan H., Louhichi B., Tahvilian A.M. "Fixtureless profile inspection of non-rigid parts." *Proc. CIE43*, Hong Kong, 2013.
- DOI 10.13140/2.1.3245.7600 (confirmed via DataCite). OA: https://espace2.etsmtl.ca/id/eprint/7825/1/Fixtureless-profile-inspection-of-non-rigid-parts.pdf
- Access: **FULL**.
- Contribution: review of virtual-fixture methods (§2) and a pipeline of rigid ICP, GNIF correspondences, boundary conditions and Ansys FE registration (§3, Fig. 5).
- Results are qualitative (Fig. 10); assumptions are listed in §2.4 of this document.
- **Priority 2.**

**[Abenhaim2011]** Abenhaim G.N., Tahan A.S., Desrochers A., Maranzana R. "A novel approach for the inspection of flexible parts without the use of special fixtures." *J. Manuf. Sci. Eng.* 133(1):011009, 2011. DOI 10.1115/1.4003335 (confirmed). **METADATA**; content secondary: Sabri2013. **Priority 2.**

**[Abenhaim2012]** Abenhaim G.N., Desrochers A., Tahan A.S. "Nonrigid parts' specification and inspection methods: notions, challenges, and recent advancements." *Int. J. Adv. Manuf. Technol.* 63:741-752, 2012. DOI 10.1007/s00170-012-3929-2 (confirmed). **METADATA**; the compliance scale is secondary: Sabri2013 Table 1. **Priority 2.**

**[Abenhaim2015]** Abenhaim G.N., Desrochers A., Tahan A.S., Bigeon J. "A virtual fixture using a FE-based transformation model embedded into a constrained optimization for the dimensional inspection of nonrigid parts." *Computer-Aided Design* 62:248-258, 2015. DOI 10.1016/j.cad.2014.12.006 (confirmed). OA copies on HAL and ETS espace, not retrieved. **METADATA**. **Priority 2.**

**[RadvarEsfahlan2012]** Radvar-Esfahlan H., Tahan S.A. "Nonrigid geometric metrology using generalized numerical inspection fixtures." *Precision Engineering* 36(1):1-9, 2012. DOI 10.1016/j.precisioneng.2011.07.002 (confirmed). **METADATA**; the GNIF/GMDS isometry approach is secondary: Sabri2013. **Priority 2.**

**[Weckenmann2005]** Weckenmann A., Gabbia A. "Testing formed sheet metal parts using fringe projection and evaluation by virtual distortion compensation." *Fringe 2005*, pp. 539-546. DOI 10.1007/3-540-29303-5_71 (confirmed). **METADATA**. The seed "Weckenmann & Weickmann 2006" was not confirmed. **Priority 3.**

### 3.5 Non-ideal geometry, tolerancing and use cases

**[Schleich2014]** Schleich B., Anwer N., Mathieu L., Wartzack S. "Skin model shapes: a new paradigm shift for geometric variations modelling in mechanical engineering." *Computer-Aided Design* 50:1-15, 2014. DOI 10.1016/j.cad.2014.01.001 (confirmed). **METADATA**. **Priority 2.**

**[Anwer2013]** Anwer N., Ballu A., Mathieu L. "The skin model, a comprehensive geometric model for engineering design." *CIRP Annals* 62(1):143-146, 2013. DOI 10.1016/j.cirp.2013.03.078 (confirmed). **METADATA**. **Priority 3.**

**[Samper2007]** Samper S., Formosa F. "Form defects tolerancing by natural modes analysis." *J. Comput. Inf. Sci. Eng.* 7(1):44-51 (Crossref issued 2006). DOI 10.1115/1.2424247 (confirmed). **METADATA**. **Priority 2** (low-order deviation basis).

**[Huang2002]** Huang W., Ceglarek D. "Mode-based decomposition of part form error by discrete-cosine-transform with implementation to assembly and stamping system with compliant parts." *CIRP Annals* 51(1):21-26, 2002. DOI 10.1016/s0007-8506(07)61457-7 (confirmed). **METADATA**. **Priority 3.**

**[Korbi2021]** Korbi A., Soued A., Ben Makhlouf A., Graa M., Tlija M., Louhichi B. "A tolerance analysis model of CAD assemblies considering thermo-mechanical deformations of non-rigid parts." *IJIDeM* 16:1-16, 2021/2022. DOI 10.1007/s12008-021-00793-x (confirmed). **METADATA**. **Priority 3.**

**[Robinson2013]** Robinson T.T., Armstrong C.G., Chua H.S. "Determining the parametric effectiveness of a CAD model." *Engineering with Computers* 29(1):111-126 (Crossref issued 2012). DOI 10.1007/s00366-011-0248-4 (confirmed). **METADATA** (secondary: Gagliardi2019 uses "parametric effectiveness" to measure how well a parameterisation reproduces a target shape). Relevant to fitting *parametric* CAD (feature-tree) values to a deformed target in Design-Intent mode. **Priority 2.**

**[Xiong2023]** Xiong J., Nguyen N., Bartels R.E. "Jig twist optimization of Mach 0.8 transonic truss-braced wing aircraft." AIAA SciTech 2023. NTRS 20220019225; DOI not confirmed. **ABSTRACT** (jig twist represented by Chebyshev polynomial shape functions; aeroelastic deformation correction). **Priority 3.**

### 3.6 Isogeometric analysis and trimming

**[Hughes2005]** Hughes T.J.R., Cottrell J.A., Bazilevs Y. "Isogeometric analysis: CAD, finite elements, NURBS, exact geometry and mesh refinement." *CMAME* 194(39-41):4135-4195, 2005. DOI 10.1016/j.cma.2004.10.008 (confirmed). OA copy on HAL, blocked. **METADATA**. **Priority 2.**

**[Breitenberger2015]** Breitenberger M., Apostolatos A., Philipp B., Wüchner R., Bletzinger K.-U. "Analysis in computer aided design: nonlinear isogeometric B-Rep analysis of shell structures." *CMAME* 284:401-457, 2015. DOI 10.1016/j.cma.2014.09.033 (confirmed). **METADATA** (secondary: Baumgartner2017 uses its weak coupling for CAD mapping). **Priority 1 (acquisition).**

**[Marussig2018]** Marussig B., Hughes T.J.R. "A review of trimming in isogeometric analysis: challenges, data exchange and simulation aspects." *Arch. Comput. Methods Eng.* 25(4):1059-1127, 2018. DOI 10.1007/s11831-017-9220-9 (confirmed). OA (Springer), blocked by a client challenge. **METADATA**. **Priority 2.**

**[Hojjat2014]** Hojjat M., Stavropoulou E., Bletzinger K.-U. "The vertex morphing method for node-based shape optimization." *CMAME* 268:494-513, 2014. DOI 10.1016/j.cma.2013.10.015 (confirmed). **METADATA**. **Priority 3.**

**[Xu2013]** Xu S., Jahn W., Müller J.-D. "CAD-based shape optimisation with CFD using a discrete adjoint." *Int. J. Numer. Meth. Fluids* 74(3):153-168 (Crossref issued 2013). DOI 10.1002/fld.3844 (confirmed). **METADATA**; secondary: Gagliardi2019 (continuity over NURBS patch interfaces by filtering control-point displacements). **Priority 3.**

### 3.7 Neighbouring area: topology-optimisation results to CAD (METADATA only, priority 3)

- [Koguchi2006] Koguchi A., Kikuchi N., *Engineering with Computers* 22:1-10, 2006, DOI 10.1007/s00366-006-0023-0.
- [Hsu2005] Hsu M.-H., Hsu Y.-L., *Computers & Structures* 83:327-337, 2005, DOI 10.1016/j.compstruc.2004.09.005.
- [Larsen2009] Larsen S., Jensen C.G., *CAD&A* 6:407-418, 2009, DOI 10.3722/cadaps.2009.407-418.
- [Cuilliere2018] Cuillière J.-C., François V., Nana A., *CAD&A* 15:107-121, DOI 10.1080/16864360.2017.1353726 (conference version CAD'17, DOI 10.14733/cadconfp.2017.17-21).
- [Subedi2020] Subedi S.C., Verma C.S., Suresh K., "A review of methods for the geometric post-processing of topology optimized models", *JCISE* 20(6):060801, 2020, DOI 10.1115/1.4047429.

All DOIs confirmed. These treat *topology generation*, not deformation of an existing B-rep. Hube2023 explicitly separates the two problems.

### 3.8 Vendor documentation actually fetched

| Tool | Page | Access |
|---|---|---|
| Ansys Mechanical 2024 R2 | "6.16 Geometry from Deformation Results", https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/wb_sim/ds_geo_from_def.html | FULL page |
| Ansys Mechanical 2025 R1 | "2.26 Data Export" (STL), https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/wb_sim/ds_ExportingData.html | PARTIAL (STL part) |
| Ansys MAPDL 2025 R1 | Tech. Demo Guide ch. 55.1, inverse solving, https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecinvsolvintro.html | FULL page |
| Abaqus/CAE 2016 | "10.7.12 Importing a part from an output database", https://ceae-server.colorado.edu/v2016/books/usi/pt02ch10s07hlb12.html | FULL page |
| Abaqus/CAE 2016 | "69.5 Creating a part from orphan elements", https://ceae-server.colorado.edu/v2016/books/usi/pt06ch69s05.html | FULL page |
| COMSOL 6.3 | "Deformed Configuration", https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_geometry.23.073.html | FULL page |
| COMSOL blog | Kindo T., "How to reuse a deformed shape as a geometry input", 2016-09-01, https://www.comsol.com/blogs/how-to-reuse-a-deformed-shape-as-a-geometry-input/ | FULL page |
| Altair HyperMesh | "FE Geometry", https://help.altair.com/hwdesktop/hwx/topics/chapter_heads/fegeometry_r.htm | FULL page |
| Altair HyperMesh 2022 | Result files import, https://help.altair.com/2022/hwdesktop/hwx/topics/post-processing/result_files_import_hmx_r.htm | FULL page |
| Siemens Simcenter blog | Braun R., "Cold to hot transformation", 2024-10-31, https://blogs.sw.siemens.com/simcenter/cold-to-hot-transformation/ | FULL page |
| CADfix (CAD Interop) | "CAD Morphing – Geometry from Deformed Mesh", https://www.cadinterop.com/en/your-needs/cad-data-reuse-for-cae/morphing-geometry-from-cae-to-cad.html | FULL page (vendor claims) |

Ansys forum statements in §2.7 come from search snippets of innovationspace.ansys.com threads; they are secondary and not official documentation.

---

## 4. Candidate algorithms for ReShape (my recommendation)

Mapping to the available stack is my own assessment, based on `stack_capability_report.md`.

### 4.1 S3: CAD + original mesh + displacement field (highest value, best supported by literature)

**Recommended initial implementation: "material-coordinate refit" per face, with edge-first watertightness.** This combines Louhichi2015, Gaun2014 and Baumgartner2017.

1. For each B-rep face, sample a regular (u,v) grid inside the trimmed domain (BRepClass_FaceClassifier). Add samples on each edge.
2. Evaluate the displacement at every sample. Locate the sample on the undeformed FE surface mesh by closest point (cKDTree over triangle centroids, then exact triangle projection; or use the FE-to-CAD node association if supplied). Interpolate with the element's shape functions: barycentric for linear triangles (trimesh `points_to_barycentric`); the quadratic shape functions if midside nodes are available.
   - Fallback when the FE surface does not coincide with the CAD (chordal gap): use a SciPy `RBFInterpolator` with kernel "cubic" (φ = r³) and a degree-1 polynomial, following Sieger2015, over nearby nodes.
3. Edges first. Rebuild each edge's 3D curve as a B-spline fitted to the displaced edge samples (GeomAPI_PointsToBSpline, approximation with tolerance), keeping the original edge parameter as the fitting parameter.
4. Faces. Convert the face surface to B-spline (BRepBuilderAPI_NurbsConvert). Refine knots so that the control net can represent the field. Then solve the linear least-squares problem for control-point *displacements* with the original (u,v) held fixed (formula in §2.2), using SciPy sparse `lsqr`. Add:
   - a small smoothing or Tikhonov term;
   - hard or heavily weighted equality constraints so that the face boundary reproduces the already-fitted edge curves (G0). This is Gaun's "special treatment of edges", implemented as constrained least squares.
5. Rebuild the face with the *original p-curves*, which remain valid because the parameterisation tracks material points. Then recompute p-curves where the error exceeds the tolerance (ShapeConstruct_ProjectCurveOnSurface), sew (BRepBuilderAPI_Sewing), fix (ShapeFix_Shape) and validate (BRepCheck_Analyzer).
6. Report the per-face maximum deviation to the deformed FE surface, the edge gaps, and the normal-angle jump across originally G1 edges.

Why this one: it is linear and deterministic, uses only verified OCC and SciPy classes, preserves topology and face identity, and yields an error report. It also supports As-Is (keep the fitted B-spline) and an analytic test. For each face, try GeomConvert_SurfToAnaSurf or ShapeAnalysis_CanonicalRecognition on the result with the user tolerance; if the face is still analytic within tolerance (e.g. a uniformly expanded cylinder), keep the analytic type with updated parameters. This mirrors Louhichi2009EJCM's small-deformation case, made per-face and automatic.

**Alternatives:**
- **Louhichi2009EJCM approach 2.** GeomPlate constrained by the deformed edges and displaced interior samples. It is simple and robust, but has no material parameterisation and may bulge on coarse data.
- **Global space map.** Fit one smooth map (RBF, or a B-spline volume) to node pairs (X, X̂), then refit each face on sampled points mapped through it. This is an approximate, numerical version of Hube2023. It is good for defeatured models and for features missing from the FE mesh.

**Future improvements:**
- Weak (penalty or Nitsche) coupling of all faces in one global system (IBRA mapping, Baumgartner2017) for G1 across edges.
- Gagliardi2019's G0/G1 repair as a post-step.
- Exact composition (Hube2023) where the deformation is low-order and global.

### 4.2 S2: CAD + deformed STL, no displacement field

**Recommended initial implementation:**
1. Rigid alignment. Use Procrustes on landmarks if available, then point-to-plane ICP written with cKDTree. `trimesh.registration.icp` fails without rtree according to the probe.
2. Non-rigid registration of the CAD tessellation (BRepMesh_IncrementalMesh, face-labelled) to the deformed STL with `trimesh.registration.nricp_amberg(use_faces=False)` and a decreasing-stiffness schedule.
3. Treat the registered vertex displacements as the S3 displacement field and run §4.1.
4. A final closest-point refinement. Refit the control points against the STL itself (point-to-surface residuals with fixed foot-point parameters, iterated, Gauss-Newton), regularised toward the S3 solution.

Face labels for the deformed STL come from the registered CAD tessellation.

**Alternatives.** Direct control-point fitting from the nominal as initial guess (BenMakhlouf2019 style). Where material properties and supports are known, FE-based virtual-fixture registration (GNIF/IDI family) is more physical, but it is out of scope for a geometry tool.

**Risks.** Large rotations of thin parts, where NICP stiffness schedules matter, and symmetric parts, where correspondences are ambiguous.

### 4.3 S1: deformed STL only

**Recommended initial implementation.**
1. Segment and fit primitives with the existing ReShape pipeline (other L-topics).
2. For every face, compare the primitive-fit residual with τ_eff = max(τ_user, k·s), where s ≈ h²/(8R) is the chordal sag of the input mesh.
   - **As-Is mode:** faces exceeding τ_eff become B-spline faces. Optionally store them as "primitive + normal deviation field" (a low-order B-spline over the primitive's (u,v), as in Samareh2004) for explainability. Edges come from intersecting fitted neighbours where the faces are analytic, or from fitted boundary polylines where they are freeform.
   - **Design-Intent mode:** snap to primitives and relations, and *report the removed deviation per face* so that over-idealisation is visible.
3. A GeomPlate fallback for faces with too few nodes, following Louhichi2009EJCM, with a warning on coarse meshes.

**Future improvement:** modal (Samper2007) or DCT (Huang2002) deviation bases for compact As-Is representation and comparison.

### 4.4 Cross-cutting

- Always output a verification report for every scenario: per-face max and RMS deviation to the input mesh, edge-gap statistics, solid validity, and volume change.
- Do not assume STL facet or vertex correspondence between undeformed and deformed exports unless verified for the exporting tool. That correspondence would turn S2 into S3; whether exporters preserve it is unverified.

---

## 5. Acquisition requests

| # | Title | Authors, year, venue | DOI / link | Why it matters | Problem addressed | Priority |
|---|---|---|---|---|---|---|
| 1 | On the Grid-Based Shape Optimization of Structures with Internal Flow and the Feedback of Shape Changes into a CAD Model | Baumgärtner D., 2020, PhD thesis TU München | https://mediatum.ub.tum.de/doc/1547679/ (OA, bot-protected) | Full formulation of B-Rep morphing / isogeometric B-Rep mapping with trimmed multi-patch coupling and accuracy studies | S3 face update with watertightness | Critical |
| 2 | Hot-to-Cold CAD Geometry Transformation of Aero Engine Parts Based on B-Spline Morphing | Gaun L., Bestle D., Huppertz A., 2014, ASME Turbo Expo GT2014-26683 | 10.1115/gt2014-26683; https://doi.org/10.1115/gt2014-26683 | Closest published S3 pipeline (FE nodes, projection, linear control-point fit, edge G0/G1, singularities at trims) | S3 | Critical |
| 3 | Reconstruction of a CAD model from the deformed mesh using B-spline surfaces | Ben Makhlouf A. et al., 2019, IJCIM 32(7):669-681 | 10.1080/0951192x.2019.1599442 | Only dedicated S1/S2 method family on FE-deformed meshes; error figures needed | S1/S2 | High |
| 4 | Modifying CAD/CAM surfaces according to displacements prescribed at a finite set of points | Sarraga R.F., 2004, CAD 36(4):343-349 | 10.1016/s0010-4485(03)00101-5 | Early CAD-kernel method for FE-displacement-driven surface modification | S3, question D | High |
| 5 | Distortion prediction and NURBS based geometry compensation for reducing part errors in AM | Zhang B., Li L., Anand S., 2020, Procedia Manufacturing 48:706-717 | 10.1016/j.promfg.2020.05.103 (OA; blocked to automation) | Native-NURBS least-squares update from distorted FE nodes, with GD&T accuracy | S3 | High |
| 6 | A review of trimming in isogeometric analysis | Marussig B., Hughes T.J.R., 2018, ACME 25:1059-1127 | 10.1007/s11831-017-9220-9 (OA; blocked) | Trim-curve inexactness, tolerances, repair strategies | Watertightness, question D | High |
| 7 | Reconstruction d'un modèle CAO à partir d'un maillage déformé (grands déplacements) | Louhichi B. et al., 2009, Mécanique & Industries 10(6):477-486 | 10.1051/meca/2010007; OA PDF at mechanics-industry.org (403 to automation) | Large-displacement variant and its errors | S3/S1 | High |
| 8 | Analysis in computer aided design: nonlinear isogeometric B-Rep analysis of shell structures | Breitenberger M. et al., 2015, CMAME 284:401-457 | 10.1016/j.cma.2014.09.033 | Weak coupling formulation reused for CAD mapping | S3 coupling | High |
| 9 | Enhancement of B-Spline surface rebuilding for deformed CAD model reconstruction | Elloumi N. et al., 2024, IJMSSC 15(06):2550005 (preprint SSRN 10.2139/ssrn.4005926) | 10.1142/s1793962325500059 | Coarse-mesh point insertion before fitting; accuracy numbers | S1 | Medium |
| 10 | Morphing boxes for the integration of shape optimization in the product design process | Brune A. et al., 2017, CAD&A 15(2):219-226 | 10.1080/16864360.2017.1375672 | FFD applied to both CAD and mesh; quantified mismatch | S3, question D | Medium |
| 11 | An advanced NURBS fitting procedure for post-processing of grid-based shape optimizations | Becker G., Schäfer M., Jameson A., 2011, AIAA 2011-891 | 10.2514/6.2011-891 | Two-step NURBS fit from optimised grids | S1/S3 | Medium |
| 12 | Crossing knot lines in composition of freeform B-spline geometry | van Sosin B., Elber G., 2018, CAGD 62:217-227 | 10.1016/j.cagd.2018.03.009 | Removes the single-span limit of exact composition | Question D | Medium |
| 13 | A virtual fixture using a FE-based transformation model ... nonrigid parts | Abenhaim G.N. et al., 2015, CAD 62:248-258 | 10.1016/j.cad.2014.12.006 (OA on HAL/ETS; not retrieved) | FE-based registration with boundary constraints | S2 | Medium |
| 14 | Optimal step nonrigid ICP algorithms for surface registration | Amberg B. et al., 2007, CVPR | 10.1109/cvpr.2007.383165 | Confirm equations behind trimesh implementation | S2 | Medium |
| 15 | Mesh-based geometry | Owen S.J., White D.R., 2003, IJNME 58:375-395 | 10.1002/nme.773 | Topology plus G1 patch representation from FE meshes | S1 | Medium |
| 16 | Automated turbomachinery hot-to-cold transformation; Improved ... (2022) | Holder J.M. et al., AIAA 2020-0871; 2022-2436 | 10.2514/6.2020-0871; 10.2514/6.2022-2436 | Convergence and accuracy of iterative inversion; geometry representation | Use case F | Medium |
| 17 | Form defects tolerancing by natural modes analysis | Samper S., Formosa F., JCISE 7(1):44-51 | 10.1115/1.2424247 | Low-order deviation basis for As-Is faces | S1 representation | Medium |
| 18 | An automated method for hot-to-cold geometry mapping | Doolin B.L., 2015, MSc thesis BYU | https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=6882&context=etd (OA; Cloudflare) | Likely detailed geometry mapping workflow | Use case F | Low |
| 19 | Skin Model Shapes | Schleich B. et al., 2014, CAD 50:1-15 | 10.1016/j.cad.2014.01.001 | Accuracy needs of non-ideal geometry in tolerance analysis | Use case F | Low |

---

## 6. Open questions and contradictions

### 6.1 Open research questions (the literature does not answer these)

1. **No benchmark.** No common dataset or metric compares lattice refit, control-point least squares, IBRA mapping, global composition and RBF morphing on the same FE results. The reported errors use different metrics: residual at the fitting nodes, pointwise error at the grid, CAD-to-mesh normal distance, and performance preservation.
2. **Edge gaps are not reported.** No read paper gives quantitative edge-gap or G1-angle statistics after reconstruction. Lingbeek2005 reports "two small gaps"; Hube2023 says "slight loss of watertightness" after degree reduction.
3. **S1 accuracy is unknown.** I found no published accuracy for reconstructing FEA-deformed STL *without* the nominal CAD; the papers that may contain it (BenMakhlouf2019, Elloumi2024) are abstract-only for me. Vendor claims (CADfix "below the typical mesh edge length") are unverified.
4. **No automatic analytic-vs-freeform decision.** No published, automatic, per-face criterion decides whether a deformed face stays analytic. Louhichi2009EJCM chooses manually and lists automation as future work. No paper relates fit tolerance to deformation magnitude and FE mesh size; the chordal-sag rule in §2.5 is my own proposal.
5. **Mapping error is unquantified.** The error of projecting a C0 FE displacement field (linear or quadratic elements) onto a CAD spline space has not been analysed, nor have the knot-refinement levels needed for a target tolerance.
6. **Re-analysis needs are undefined.** There is no stated geometric accuracy or continuity requirement for re-analysis on deformed geometry, and the loss of residual stress and state on remeshing (COMSOL blog) is untreated in the CAD-reconstruction papers.
7. **Defeatured meshes and topology change.** Only Hube2023 handles defeatured FE meshes; contact-induced topology changes (self-contact, closing gaps) are untreated everywhere.
8. **Label transfer.** S2 face-label transfer accuracy at boundaries after non-rigid registration has not been evaluated in any read source.
9. **Exporter correspondence.** Whether FEA STL exporters preserve facet and vertex order between undeformed and deformed exports, which would give free correspondence, is not documented in the vendor pages I read.

### 6.2 Contradictions and inconsistencies found

- **IGA limits.** Louhichi2015 (§2.1) says IGA is restricted to 2-D linear elasticity and simple topology. Breitenberger2015 (title: nonlinear isogeometric B-Rep analysis of shell structures) and Baumgartner2017 contradict this for the 2015+ state of the art.
- **Exactness claims.** Hube2023 claims "mathematically exact" composition, but its exactness holds only before degree reduction, only for splines inside one Bézier span of T, and only for spline-only (IGES) input. The practical pipeline is approximate (Tables 1 and 3 show the reduction changes errors only at the 1e-6 to 1e-8 mm level).
- **Control-point displacement vs surface displacement.** Gagliardi2019 and Lingbeek2005 both observe that displacing control points by a space map does not reproduce the mapped surface and opens gaps. Methods described as "applying the FE displacement to control points" (e.g. WDE in Louhichi2015, which displaces lattice *interpolation* points and then interpolates) avoid this only because they interpolate surface points, not control points. Louhichi2015 calls the lattice points "control points" in eq. 5-7, but they are used as interpolation points (§3.4); the terminology is inconsistent.
- **Citation venue for Louhichi2009IJCC.** Louhichi2015 gives "International Journal of CAD/CAM 9(1):17-24"; Hube2023 gives "Int. J. Computer Applications in Technology 09:17-25". No DOI was found.
- **Venue for Elloumi2024.** OpenAlex says "Advances in Complex Systems"; Crossref says "Int. J. Modeling, Simulation, and Scientific Computing" 15(06). Crossref is used.
- **Years.** Louhichi2015 was published online in 2014 (Crossref issued 2014-08-31), with volume 76 in 2015. Cuillière's "Automatic construction of structural CAD models" is CAD&A 15 (online 2017), not 2018 as in the seed. Xu2013 and Robinson2013 have Crossref issued years one year earlier than the volume years.
- **Seed corrections.** The seed "Weckenmann & Weickmann 2006 (virtual fixation)" was not confirmed; the confirmed nearest record is Weckenmann & Gabbia 2005 (Fringe 2005). The seed "Cuillière, François, Nana 2018" is CAD&A 15:107-121 with a 2017 conference version.
