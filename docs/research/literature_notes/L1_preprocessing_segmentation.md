# L1: Mesh preprocessing, discrete differential geometry on meshes, and mesh segmentation for CAD reconstruction

Prepared for the ReShape literature review. Date of research: 2026-12-14.
Every DOI marked "confirmed" was returned by the Crossref API (`api.crossref.org/works/<DOI>` or a bibliographic query). Access levels are stated per record. Statements from my own reasoning are labelled **[own analysis]**; statements from memory are labelled **from memory, unverified**; statements taken from a summary service are labelled **secondary: <source>**.

---

## 1. Scope and search log

**Questions covered:** A (preprocessing and repair), B (normals and curvature on coarse CAD tessellations), C (sharp/crease edge detection and how tessellation changes dihedral angles), D (segmentation families and comparisons, CAD-specific work, 2018 to 2026 work), E (how segmentation interacts with fitting).

**Tools and sources used**
- Crossref API: bibliographic queries for every seed and for about 60 more candidates. DOI lookups for about 25 records. The first batch hit HTTP 429 (rate limit). I re-ran it with throttling and all seeds resolved except Szilvási-Nagy & Mátyási "Analysis of STL files" (no match found, so it is dropped).
- Semantic Scholar Graph API (batch endpoint): open-access PDF URLs, abstracts and machine-generated TLDRs. TLDRs are labelled "secondary: Semantic Scholar TLDR".
- OpenAlex API: discovery of 2018 to 2026 work (queries: "CAD mesh segmentation", "mechanical mesh segmentation primitive", "segmentation of tessellated CAD models", "STL mesh to B-rep reconstruction segmentation", "sharp edge detection triangle mesh CAD dihedral angle"). OpenAlex returned no abstracts for Elsevier papers.
- WebSearch: used to locate open copies (author pages, course archives, institutional repositories).
- WebFetch: used for HTML pages and PDFs. WebFetch cannot decode PDF text itself, but it saves the PDF in the session's tool-results folder. I extracted the text with `pdftotext` (Git Bash mingw64) into a temporary working folder and read it directly.

**Full texts obtained and read (author or open copies):** Meyer et al. 2003 (Caltech), Rusinkiewicz 2004 (Princeton), Cohen-Steiner et al. 2004 VSA (Caltech), Lavoué et al. 2005 (LIRIS), Yan et al. 2012 (Tsinghua archive), Wu & Kobbelt 2005 (JHU course copy), Attene et al. 2006 comparative study (Technion), Campen/Attene/Kobbelt EG 2012 repair tutorial (RWTH), Gauthier et al. 2017 (LIRMM), Gelfand & Guibas 2004 (Stanford), Hildebrandt et al. 2006 (FU Berlin), Garland & Heckbert 1997 (CMU), Shamir survey (preprint, author page), Agathos et al. 2007 (CAD&A site), Raffo et al. (arXiv 1810.07451), Vieira & Shimada DETC 2004 (UConn copy), Gatzke & Grimm tech report (author site), Rabbani et al. 2006 (ISPRS). Also read: the Gmsh reference manual (classifySurfaces, createGeometry), the OCCT mesh user guide, the CGAL VSA package page, the trimesh curvature API page, the trimesh2 page, and the MDPI HTML of Xu et al. 2026 and the ar5iv HTML of Bauer et al. 2010 (both through the WebFetch summarizer, so these are PARTIAL).

**Failures and blocks (not circumvented)**
- ScienceDirect article pages: HTTP 403. Elsevier-only papers stayed at METADATA or ABSTRACT level (Le & Duan 2017, Xiao et al. 2011, Wang et al. 2012, Mu et al. 2023, Di Angelo & Di Stefano 2010/2015, Benkő & Várady 2004, Várady et al. 2007, Kim et al. 2009, Razdan & Bae 2003).
- ACM DL PDF (Attene et al. 2013 survey): HTTP 403.
- Bot-protection (Anubis) pages, which I did not try to bypass: the HAL copy of Kaiser et al. (telecom-paris.hal.science), Gmsh GitLab tutorials, UEA eprints (Hase et al. 2020).
- Springer article pages redirect to authentication.
- Eurographics Digital Library item page: HTTP 403.

---

## 2. Topic synthesis

### 2.1 What makes CAD and FEA meshes different

The segmentation and curvature literature is dominated by dense, roughly isotropic meshes from scanners (Rusinkiewicz2004, Gatzke2003, Vieira2004, Gauthier2017, Kaiser2019). ReShape's main inputs are the opposite. CAD tessellations are clean but coarse and strongly anisotropic. A plane can be two triangles. A cylinder can be N long strips whose vertices all lie on the two end circles. Fillets can be one to a few facets wide. Lavoué2005 is one of the few papers that addresses such "optimized triangulated CAD" meshes directly (a Renault data set, and the "Swivel" model). It states that sharp-edge detection is a necessary preliminary step, particularly in the case of optimally triangulated meshes (Section 3).

**[own analysis]** Three facts follow from how CAD tessellators work. OCCT, for example, bounds the chord deviation (linear deflection) and the turning angle between successive segments (angular deflection) (OCCTMeshDoc).
1. **Vertices lie on the exact surface; triangle interiors do not.** The chordal error is concentrated inside the triangles. Fitting should therefore use vertices (and boundary-vertex chains for edges), not face centroids.
2. **Facet normals are exact surface normals at interior points.** For a cylinder strip, the facet normal equals the true normal on the strip's mid-generator. The Gauss map of the face normals is therefore an exact sample of the true Gauss map, while vertex normals averaged across facets are not.
3. **Many vertices have no smooth one-ring.** On a cylinder made of long strips between planar caps, every vertex lies on a sharp edge. Any estimator that needs a smooth one-ring around a vertex has no valid support there.

FEA surface meshes are usually denser and more regular, so the classical vertex-based estimators behave better on them. After deformation, the analytic primitives are no longer exact (Section 2.6).

### 2.2 Preprocessing: what is safe and what destroys information (Question A)

The repair literature classifies defects by their upstream source. For tessellated CAD, Campen2012 (the tutorial version of Attene2013) lists gaps and intersections caused by deviation from the original curved surface, and degeneracies that depend on how the tessellator handles special cases. Gaps between patches come from tessellation, round-off and inaccurate trimming. They are usually long and narrow, and are closed by proximity-based vertex merging (Rock & Wozny 1992, cited in Campen2012; secondary) or by "zippering" boundary chains (Barequet & Kumar 1997, cited there). Campen2012 contains a warning that matters directly for ReShape: removing needles while keeping the mesh manifold can be impossible. Its example is a long thin cylinder tessellated only with triangles whose angles are below the threshold. On CAD meshes, needle and cap triangles are legitimate geometry, not defects.

**[own analysis, consistent with Campen2012 and Garland1997]** Recommended policy:
- **Safe.**
  - Welding vertices that are bitwise or near-bitwise duplicates. STL stores each facet's vertices separately (from memory, unverified: binary STL uses float32 coordinates). The weld tolerance should be tied to float32 resolution and must stay well below the shortest legitimate edge. A tolerance relative to the bounding box can collapse small features.
  - Building face-face and edge adjacency, with half-edges or an equivalent structure (Botsch2010, METADATA). trimesh `graph.face_adjacency` and OCCT `Poly_Connect` exist in the stack.
  - Detecting non-manifold edges and vertices, and splitting at them.
  - Making orientation consistent by BFS over manifold adjacency (trimesh `repair.fix_winding`, `fix_normals`).
  - Splitting into connected components.
  - Flagging (not deleting) zero-area faces. A face that is exactly degenerate can be removed only if adjacency stays valid.
- **Information-destroying for CAD input.**
  - Any smoothing or denoising. Bilateral and normal-filtering methods (Fleishman2003, Jones2003, Sun2007, Zheng2011) move vertices off the exact surfaces and soften planarity. Sun2007's two-stage scheme (filter face normals, then update vertices to agree with them) preserves sharp edges, but it still perturbs exact data.
  - Isotropic remeshing and simplification. Garland1997's quadric error metric keeps planar regions well, because a vertex's quadric is the sum of its face planes. In curved regions, though, vertices are relocated to quadric minimisers. Sharp boundaries are protected only if the edges are labelled beforehand (penalty-weighted perpendicular planes, Section 5 of Garland1997).
  - Needle collapse, and hole filling with smooth patches (this invents geometry).
  - Welding with a tolerance near the feature size.
- **For noisy scans** (secondary for ReShape), feature-preserving normal filtering followed by a vertex update (Sun2007, Zheng2011) is the standard pre-step. Vieira2004 notes that its segmentation improved after feature-preserving smoothing.

### 2.3 Normals and curvature on coarse CAD tessellations (Question B)

**Theory.** Hildebrandt2006 proves the following. If polyhedral surfaces converge to a smooth surface in Hausdorff distance, then convergence of normals, metric, area and Laplace–Beltrami operators are equivalent. Mean curvature vectors then converge only in the sense of distributions (H^-1), and the paper gives a counterexample to L2 convergence. The paper also explains why: normals are generally known only to O(h), so pointwise convergence of curvature cannot be expected without extra assumptions on the data. Bauer2010 (PARTIAL) obtains uniform O(h) convergence only for special nets aligned with curvature lines. It also notes (citing Xu et al.) that no 1-local pointwise-convergent curvature exists for general irregular meshes. Meyer2003 states that no convergence proof is known for its cotangent mean-curvature operator, and observes no divergence only while triangles do not degenerate (Section 3.5).

**Main estimator families, as read.**
- **Discrete operators (Meyer2003).**
  - Mean curvature normal: K(x_i) = (1/(2A_mixed)) Σ_j (cot α_ij + cot β_ij)(x_i − x_j) (Eq. 8).
  - Gaussian curvature: angle deficit G(x_i) = (2π − Σ θ_j)/A_mixed (Eq. 9).
  - A_mixed uses Voronoi areas for non-obtuse triangles and area/2 or area/4 rules for obtuse ones (Fig. 4).
  - Principal directions come from a least-squares fit of a 2×2 tensor to edge normal curvatures (Section 5.3).
  - Errors in Table 1 are comparable to finite differences on regular grids (for example 0.036% mean error for H on an irregular torus).
  - The cotangent weights blow up on needle triangles. The one-ring assumption fails on CAD strips.
- **Per-face finite differences of normals (Rusinkiewicz2004).**
  - For each face, solve II·e_k = Δn_k by least squares over its three edges (Section 3.1).
  - Rotate the face tensor into each vertex frame and accumulate it with Voronoi-area weights. Vertex normals use Max's weights (Max1999).
  - The estimate is exact on a sphere for any triangle shape, provided the vertex normals are exact.
  - On random cubics, RMS error was 0.30 (clean) and 0.35 (2% noise), against 0.46 and 0.51 for tensor averaging (Fig. 8 table).
  - Its weak point for CAD is that it depends on vertex normals, which are wrong at sharp edges unless they are computed per smooth region.
- **Fitting methods.** Taubin1995, Goldfeather2004 (fit to points and normals) and Cazals2005 (jets) are at METADATA level. Rusinkiewicz2004 reports that point-fitting and normal-curvature fitting become unstable when the one-ring lies near two intersecting lines (Fig. 2). That is exactly the vertex layout of strip-tessellated cylinders.
- **Normal-cycle / tensor averaging (CohenSteinerMorvan2003, METADATA).** An edge-based tensor Σ_e β(e)|e∩B| ē ēᵀ averaged over a region B. Lavoué2005 picked it as the most stable choice on badly tessellated CAD meshes. Rusinkiewicz2004 shows errors that do not shrink with refinement at certain vertex arrangements (Fig. 3), and strong degradation under irregular tessellation (Fig. 8, centre). trimesh exposes ball-restricted versions: `discrete_mean_curvature_measure` sums edge angles inside a ball, and `discrete_gaussian_curvature_measure` sums vertex defects (TrimeshDoc).
- **Comparisons.** Gatzke2003 found the discrete operator good on noise-free, well-shaped meshes, but strongly valence-dependent (significant error at valence 3, attributed to obtuse triangles). The adjacent-normal cubic fit was robust only with accurate normals. The 2-ring polynomial fit with natural parameterisation was consistently robust. Jin2005 and Magid2007 (METADATA, plus secondary: Semantic Scholar TLDR) report that the best vertex-normal and curvature methods depend on the mesh class.
- **Scale normalisation.** Gauthier2017 normalises curvature by the mean edge length, and notes the histogram is distorted when edge lengths vary. That assumption fails on CAD tessellations.

**[own analysis] Recommendation for CAD meshes.** Avoid per-vertex curvature thresholds. Use quantities that are exact on CAD tessellations:
- face normals and their Gauss map;
- per-edge dihedral angles. Across an edge on a smooth surface, the dihedral angle divided by the centroid distance perpendicular to the edge approximates the normal curvature;
- region-level fits: plane, sphere and cylinder fits to vertices; the axis of a cylinder or cone from the null direction of Σ n nᵀ over face normals;
- Gelfand2004's slippage matrix built from area-weighted face samples.

Vertex-based estimators (Meyer2003, Rusinkiewicz2004) are appropriate for dense FEA meshes and scans, with vertex normals computed per smooth region.

### 2.4 Sharp feature detection and the effect of tessellation density (Question C)

Most CAD-oriented methods mark an edge as sharp when the angle between its two face normals exceeds a threshold:
- Lavoué2005 uses a user threshold;
- Yan2012 uses 30° to pre-partition the mesh (Section 5.1);
- Xu2026 recommends 35° to 55° and takes connected components (secondary: WebFetch summary of the article);
- Gmsh `classifySurfaces` uses an angle in radians, with optional splitting so that each patch can be reparametrised by a single map, and optional curve splitting by `curveAngle` (GmshDoc).

More robust detectors exist for noisy data: tensor voting (Kim2009), multiresolution feature extraction (Hubeli2001), normal vector voting (Page2002), point-cloud sharp feature detection (Weber2010), integral invariants (Pottmann2007), and ridge and valley lines (Watanabe2001, Ohtake2004). Except where noted, these are at METADATA level. Di Angelo2010 introduces a "sharpness indicator" aimed specifically at separating C1 from C0 transitions on triangular meshes (secondary: Semantic Scholar TLDR; full text not reached). It is the most directly relevant paper I could not read.

**[own analysis] Why one global threshold fails on CAD tessellations.**
- **Tolerance-driven turning angles.** Let a circular arc of radius R be tessellated with chord sag s. The turning angle between adjacent facets is θ = 2·arccos(1 − s/R), which is capped by the exporter's angular deflection (OCCT applies both limits; OCCTMeshDoc).
  - R = 5 mm, s = 0.01 mm gives θ ≈ 7.3°.
  - R = 1 mm, s = 0.01 mm gives θ ≈ 16°.
  - R = 0.5 mm, s = 0.05 mm gives θ ≈ 52°.
  - A 16-segment cylinder has 22.5° between facets.
  - So small holes and fillets in coarse exports produce dihedral angles above the 30° to 55° thresholds used in the literature. Meanwhile a real sharp edge between nearly tangent faces (for example a 10° kink) falls below the smooth dihedrals of a coarse cylinder. Both errors happen at once.
- **The tangent-transition signature.** At a tangent (G1) transition from a plane into a cylinder or fillet whose first vertex row lies on the tangency line, the first facet's normal is the true normal at the midpoint of its angular span. The dihedral angle at the tangency edge is therefore θ/2, followed by θ, θ, … and ending with θ/2 at the other tangency edge. A genuine sharp edge appears as an isolated jump between two families of facets, each internally near 0°.
- **A tessellation-aware classifier.** This suggests testing consistency:
  - a smooth-but-coarse edge belongs to a run of near-parallel edges (generators) with similar, same-sign dihedral angles, and its adjacent face normals lie on one great circle (cylinder) or small circle (cone) of the Gauss map;
  - a sharp edge separates two Gauss-map clusters.
  - I found no paper that states this test for CAD tessellations. Di Angelo2010 may be the closest; see the acquisition requests.
- **Dihedral-only segmentation merges tangent faces.** A plane and a tangent fillet, or a cylinder and a tangent plane, end up in one component. Lavoué2005 notes that watershed and boundary-based methods fail to distinguish such curvature transitions, and Xu2026 lists over- and under-segmentation as limitations. Sharp-edge partitioning is therefore only the first stage.

### 2.5 Segmentation families and published comparisons (Question D)

Taxonomies:
- Shamir2008 separates part-type from surface-type segmentation and organises the techniques as region growing, multi-source growing, hierarchical clustering, iterative (Lloyd/k-means) clustering, spectral analysis, and implicit/boundary methods (Sections 5 and 6).
- Agathos2007 reviews methods specifically for CAD and makes the same surface-based versus part-based split. Only surface-based methods are relevant to ReShape.
- Attene2006 compared five algorithms on a common set that included CAD models. The evaluation was qualitative. Its main conclusions are that no algorithm is best for all purposes and that the right segmentation depends on the application. Of the five, only the fitting-primitives method (HFP, in the local collection) targets CAD-style decomposition.
- Chen2009's benchmark is semantic part segmentation (METADATA) and is not a suitable yardstick for CAD faces.

**Region growing.**
- Rabbani2006: grows over normals within an angle θ_th, and adds seeds only where the plane-fit residual is below r_th (Algorithm 1). It deliberately prefers under-segmentation, so it yields G1-connected smooth sets.
- Vieira2004 (journal version: Vieira2005): estimates noise and curvature, then grows seeds whose bicubic fit stays within distance and normal tolerances. Fitting and growing alternate. The authors note that bicubics cannot represent cylinders and spheres properly.
- Lavoué2005, specific to CAD meshes:
  - sharp edges are detected first, and triangles with three sharp vertices are subdivided to create interior samples (mesh enrichment);
  - vertices are clustered by K-means on (|K_min|, K_max) from the normal-cycle tensor, and triangles are grown from vertex labels;
  - regions are merged on a region adjacency graph using D_ij = DC_ij·N_ij·S_ij (Eqs. 1 to 4: a curvature distance including the boundary, a perimeter nesting term and a small-region term);
  - boundaries are then rectified using principal directions (Eqs. 5 to 7).
  - On Fandisk: 128 regions after growing, 25 after merging. With K between 5 and 20 the final count was always 15 (Table 2).
- Benkő & Várady 2004 and Várady2007 (Morse-theory-based structure extraction) are central engineering references, but I reached them only at METADATA level.

**Hierarchical clustering.** HFP (local collection) and Garland2001 (METADATA) merge face clusters greedily. Yan2012 points out that blend regions can be merged too early.

**Variational (Lloyd) shape approximation.**
- CohenSteiner2004 (VSA):
  - Minimises Σ_i E(R_i, P_i). L2,1(T_i, P_i) = ‖n_i − N_i‖²·|T_i|.
  - The optimal proxy normal under L2,1 is the normalised, area-weighted average normal (Appendix B).
  - Partitioning uses distortion-minimising flooding with a priority queue.
  - Local minima are escaped by region teleportation.
  - The paper notes it is 3 to 20 times slower than greedy simplification.
- WuKobbelt2005 adds spheres, cylinders and rolling-ball blends. Normals are evaluated on each proxy, but fitting always uses L2 because the radius is undetermined under normal-only metrics (Section 3).
- Yan2012 uses general quadrics with E = E_d + E_n:
  - E_d is a first-order (Taubin) distance integrated over each triangle; E_n is the deviation of the normalised gradient from the face normal (Eqs. 3 and 4);
  - each region is solved as a generalised eigenproblem, then refined by linear least squares;
  - initialisation is the dihedral-angle (30°) pre-partition, and flooding may not cross feature edges;
  - merging uses the test |E_ij − (E_i + E_j)| < ε, and boundaries are smoothed by graph-cut;
  - results on the Tesa model: RMS Hausdorff error 3.3e-3 with 22 quadrics, against 2.1e-2 for 80 VSA planes, 2.8e-2 for 24 hybrid proxies, and 5.9e-3 for its own 2006 version (Fig. 10);
  - using features cut the crank model's run time from over an hour to minutes;
  - stated limitation: no tori and no blends.

**Primitive and slippage-based methods.**
- Gelfand2004: a 6×6 covariance C = Σ [p×n; n][p×n; n]ᵀ (Eq. 6). The number of near-zero eigenvalues and their eigenvectors classify planes, spheres, cylinders, surfaces of revolution, helical surfaces and extrusions. Patches are merged greedily when their slippable motions match. Choosing the patch size is the main difficulty.
- RANSAC and Hough-based methods are covered by Kaiser2019 (abstract) and Romanengo2023 (abstract). Romanengo2023 aggregates primitives to reduce over-segmentation. Schnabel 2007 is in the local collection.
- Le & Duan 2017 restricts the primitive search to dominant orientations for mechanical CAD meshes (secondary: Semantic Scholar TLDR and a web-search summary saying it was compared against RANSAC and GlobFit; not verified).
- Xiao2011 and Mu2023 are CAD-mesh clustering methods at METADATA level.

**Watershed, spectral and graph-cut methods.** Mangan1999 (watershed on curvature) and Razdan2003 (watershed combined with dihedral feature loops) are METADATA. Lavoué2005 criticises watershed methods for jagged boundaries and for missing curvature transitions. Spectral and graph-cut methods (Katz2003) target semantic parts. In the CAD setting, graph-cut is used mainly for boundary clean-up (Yan2012).

**Mesh-to-geometry tools and recent work.**
- Gmsh: `classifySurfaces` followed by `createGeometry` (GmshDoc; Marchandise2012 METADATA).
- Mejia2018 (abstract): geometry-based segmentations over-segment because they are sensitive to dihedral and curvature variation, while topology-based ones give sub-meshes that cannot be parameterised. The paper proposes a heat-diffusion hybrid and reports failure on topological cylinders.
- Raffo2020: clusters NURBS patches by approximate implicitisation. It names tessellated input as future work.
- Learned methods (HPNet, ParSeNet, Point2CAD in the local collection) work on point clouds. I found no learned method validated on coarse CAD tessellations that would justify adding ML.

### 2.6 How segmentation should interact with fitting (Question E), and deformed geometry

The literature converges on alternating segmentation and fitting:
- Lloyd/VSA proxies (CohenSteiner2004, WuKobbelt2005, Yan2012);
- grow-and-fit (Vieira2004, Benkő & Várady 2004);
- over-segment, then merge with a fit-error test (Lavoué2005, Yan2012's merge test, HFP's hierarchical fitting, Romanengo2023's aggregation).

Gelfand2004 states the chicken-and-egg problem directly: known surfaces give the segmentation, and a known segmentation gives the surfaces.

**[own analysis] Recommended order for CAD meshes.** Sharp-edge partition (hard constraint), then type detection within each smooth group (Gauss map and slippage), then fit-while-grow, then Lloyd refinement that is not allowed to cross sharp edges, then a merge test on the fit error. Boundaries between faces of a CAD tessellation already coincide with mesh edges, so boundary rectification (Lavoué2005, Yan2012) is mainly needed for FEA and scan meshes.

**Deformed FEA geometry [own analysis].** Sharp edges largely survive small strains, so the sharp-edge stage still works. Planarity and cylindricity tests, however, see deformation as model error.
- For "As-Is" reconstruction, segment with tolerances relative to the displacement magnitude and fit freeform (B-spline) surfaces within regions.
- For "Design Intent" reconstruction, fit primitives with residual tolerances that absorb the deformation.
- When the undeformed and deformed meshes share connectivity (common in FE exports), segment the undeformed configuration and transfer the labels. Louhichi2014 updates CAD from a deformed FE mesh (secondary: Semantic Scholar TLDR) and is the only CAD/CAE paper on this I verified.

---

## 3. Publication records

Priority scale for ReShape: **P1** (read or acquire before implementation), **P2** (useful), **P3** (background).

### 3.1 Records read at FULL or PARTIAL level

**Meyer2003**
- **Citation:** M. Meyer, M. Desbrun, P. Schröder, A. H. Barr. "Discrete Differential-Geometry Operators for Triangulated 2-Manifolds." In *Visualization and Mathematics III* (Mathematics and Visualization), Springer, 2003, pp. 35–57.
- **DOI:** 10.1007/978-3-662-05105-4_2 (confirmed, Crossref).
- **Open copies:** http://multires.caltech.edu/pubs/diffGeoOps.pdf ; Caltech TR https://authors.library.caltech.edu/119207/1/cit-asci-tr153.pdf (from Semantic Scholar).
- **Access:** FULL (Sections 1 to 6.1 read).
- **Contribution:** A unified mixed finite-element/finite-volume derivation of normals, mean and Gaussian curvature, and principal curvatures and directions.
- **Key equations:**
  - Eq. 5: integrated Laplace–Beltrami (cotangent) operator.
  - Eq. 7: Voronoi area. Fig. 4: pseudo-code for A_mixed.
  - Eq. 8: K = (1/2A_mixed)Σ(cot α + cot β)(x_i − x_j).
  - Eq. 9: G = (2π − Σθ_j)/A_mixed.
  - Eq. 10: κ1,2 = H ± sqrt(H² − G).
  - Section 5.3: least-squares fit of the tensor B to edge normal curvatures.
  - Table 1: mean percent errors, for example H on an irregular torus 0.036, and G 0.05.
- **Limitations:**
  - No convergence proof for K (Section 3.5).
  - Requires non-degenerate triangles.
  - Uses a one-ring, which on CAD strip meshes straddles sharp edges.
- **Open-source:** Widely reimplemented. trimesh provides an angle-defect function (`vertex_defects`).
- **Relevance:** P1 for FEA and scan meshes. Not suitable as a per-vertex feature on coarse CAD meshes.

**Rusinkiewicz2004**
- **Citation:** S. Rusinkiewicz. "Estimating Curvatures and Their Derivatives on Triangle Meshes." *Proc. 2nd Int. Symp. 3D Data Processing, Visualization and Transmission (3DPVT)*, 2004, pp. 486–493.
- **DOI:** 10.1109/tdpvt.2004.1335277 (confirmed).
- **Open copy:** https://gfx.cs.princeton.edu/pubs/Rusinkiewicz_2004_ECA/curvpaper.pdf
- **Access:** FULL.
- **Contribution:** Per-face second fundamental tensor from finite differences of vertex normals along the three edges (least squares), rotated into vertex frames and Voronoi-weighted. Extends to derivatives of curvature.
- **Key equations:**
  - Eq. 4: II = [D_u n, D_v n].
  - Section 3.1: the system II·e_k = n_{k+1} − n_k.
  - Eqs. 6 and 7: change of frame by rotating coplanar frames.
  - Section 3.3: weights (Voronoi area for curvature; Max weights for normals).
  - Fig. 8 table: RMS error on random cubics (clean / 2% noise) was 0.30 / 0.35 for this method, 0.24 / 0.38 for points+normals, 0.29 / 0.36 for normal-curvature fitting, and 0.46 / 0.51 for tensor averaging.
- **Limitations:** Depends on the accuracy of vertex normals. On CAD meshes, vertex normals must be split per smooth region.
- **Open-source:** trimesh2 (C++, GPL v2; the page lists curvature estimation but does not name the method).
- **Relevance:** P1 (with region-split normals) for FEA and scan meshes.

**CohenSteiner2004 (VSA)**
- **Citation:** D. Cohen-Steiner, P. Alliez, M. Desbrun. "Variational Shape Approximation." *ACM Transactions on Graphics* 23(3), 2004, pp. 905–914 (SIGGRAPH 2004).
- **DOI:** 10.1145/1015706.1015817 (confirmed).
- **Open copy:** http://www.geometry.caltech.edu/pubs/CAD04.pdf
- **Access:** FULL text obtained; Sections 1 to 3, the limitations and Appendix B read.
- **Contribution:** Treats shape approximation as variational partitioning with planar proxies. Introduces the L2,1 metric and Lloyd iteration with distortion-minimising flooding and teleportation.
- **Key equations:**
  - Total distortion E(R, P) = Σ E(R_i, P_i).
  - L2,1(T_i, P_i) = ‖n_i − N_i‖²|T_i| (Appendix B, Eq. 4).
  - The proxy normal is the normalised Σ|T_i| n_i.
  - The L2 proxy comes from the covariance eigenvector.
  - The paper relates the anisotropy of optimal elements to principal curvature ratios (Appendix A).
- **Limitations:** Planes only. Iterative, and 3 to 20 times slower than greedy simplification. Local minima need teleportation.
- **Open-source:** CGAL Surface_mesh_approximation implements VSA with L2 and L2,1 metrics, random, incremental and hierarchical seeding, and teleportation (CGALVSADoc; the license is not stated on that page, and CGAL is not in ReShape's stack).
- **Relevance:** P1 (as the framework).

**WuKobbelt2005**
- **Citation:** J. Wu, L. Kobbelt. "Structure Recovery via Hybrid Variational Surface Approximation." *Computer Graphics Forum* 24(3), 2005, pp. 277–284.
- **DOI:** 10.1111/j.1467-8659.2005.00852.x (confirmed).
- **Open copy:** http://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Wu05.pdf
- **Access:** PARTIAL (abstract, Sections 1 to 3, conclusions).
- **Contribution:** VSA with plane, sphere, cylinder and rolling-ball blend proxies. Primitive types are introduced progressively: planes first, then spheres and cylinders, then blends.
- **Key equations:** Eq. 1: per-triangle L2 = (|T|/6)(d1² + d2² + d3² + d1d2 + d1d3 + d2d3). Eq. 2: L2,1 with the proxy normal evaluated at the triangle barycentre. Fitting always uses L2.
- **Limitations:** Occasionally needs manual teleporting. Blend fitting is slow and blend regions are hard to find.
- **Relevance:** P1. Its primitive set is close to ReShape's analytic targets.

**Yan2012**
- **Citation:** D.-M. Yan, W. Wang, Y. Liu, Z. Yang. "Variational mesh segmentation via quadric surface fitting." *Computer-Aided Design* 44(11), 2012, pp. 1072–1082.
- **DOI:** 10.1016/j.cad.2012.04.005 (confirmed).
- **Open copy:** https://archive.ymsc.tsinghua.edu.cn/pacm_download/38/283-2012_CAD_quadric.pdf
- **Access:** FULL.
- **Contribution:** Lloyd segmentation with general quadric proxies and a hybrid metric. Designed for, and evaluated on, tessellated and scanned CAD models.
- **Key equations and algorithm:**
  - Eq. 1: energy.
  - Eqs. 3 and 4: E = E_d + E_n, with E_d = ∫ f²/|∇f|² and E_n = ∫‖∇f/|∇f| − n_t‖².
  - Section 3.2: initial fit as an eigenproblem of M − N, then linear least squares with the gradient frozen at barycentres.
  - Section 3.3: exact plane formulas.
  - Section 4.3: maximum 30 Lloyd iterations; accept a plane if its error is below 1e-6 in the unit cube; merge if |E_ij − (E_i + E_j)| < ε; reject hyperboloids of two sheets.
  - Section 4.4.1: graph-cut boundary smoothing.
  - Section 5.1: dihedral threshold 30° for feature pre-partition.
  - Normal weight 0.5.
  - Fig. 10: RMS Hausdorff error comparison (see Section 2.5).
- **Limitations:** No tori or blends, no global symmetry, random seeding.
- **Relevance:** P1.

**Lavoue2005**
- **Citation:** G. Lavoué, F. Dupont, A. Baskurt. "A new CAD mesh segmentation method, based on curvature tensor analysis." *Computer-Aided Design* 37(10), 2005, pp. 975–987.
- **DOI:** 10.1016/j.cad.2004.09.001 (confirmed).
- **Open copy:** https://perso.liris.cnrs.fr/fdupont/publications/2005-CAD.pdf ; HAL record hal-01528453.
- **Access:** FULL.
- **Contribution:** Segmentation targeted at optimally triangulated CAD meshes:
  - sharp-edge detection, and subdivision of triangles with three sharp vertices;
  - normal-cycle curvature tensor, and K-means on (|K_min|, K_max);
  - triangle growing from vertex labels;
  - region adjacency graph merging;
  - boundary rectification using principal directions.
- **Key equations:** Eq. 1: D_ij = DC_ij·N_ij·S_ij. Eq. 2: DC_ij = ‖c_i − c_ij‖ + ‖c_j − c_ij‖. Eq. 3: N_ij = min(P_i, P_j)/P_ij. Eq. 4: S_ij. Eqs. 5 to 7: boundary score.
- **Results:** Tables 1 and 2 (Fandisk 128 → 25 regions; insensitive to K).
- **Limitations:**
  - The sharp-edge threshold is user-set.
  - Curvature-constant patches are not type-identified primitives.
  - K-means seeding is random.
- **Relevance:** P1 (the most directly CAD-mesh-specific classical method I read).

**Attene2006**
- **Citation:** M. Attene, S. Katz, M. Mortara, G. Patanè, M. Spagnuolo, A. Tal. "Mesh Segmentation – A Comparative Study." *IEEE Int. Conf. Shape Modeling and Applications (SMI'06)*, 2006 (Crossref lists page 7).
- **DOI:** 10.1109/smi.2006.24 (confirmed).
- **Open copy:** https://www.ee.technion.ac.il/~ayellet/Ps/SMI06.pdf
- **Access:** FULL.
- **Contribution:** Qualitative comparison of five algorithms (Katz & Tal 2003, Katz et al. 2005, Tailor, Plumber, HFP) on medical, CAD, human, animal and miscellaneous models. Defines evaluation criteria: type, correct segments, boundaries, hierarchy, pose sensitivity, complexity and parameters.
- **Limitations:** No quantitative ground truth. Only algorithms whose code was available.
- **Relevance:** P2.

**Campen2012 (and the survey Attene2013)**
- **Citation:** M. Campen, M. Attene, L. Kobbelt. "A Practical Guide to Polygon Mesh Repairing." Eurographics 2012 Tutorial.
- **DOI:** not confirmed. Eurographics diglib item found by search.
- **Open copy:** https://www.graphics.rwth-aachen.de/media/papers/eg2012_tutorial_meshrepair_021.pdf
- **Access:** PARTIAL (introduction, defect taxonomy, upstream sources, gap closing, degeneracy and self-intersection slides, summary table).
- **Contribution:** Organises defects by upstream source and downstream requirement, and maps them to repair algorithms (local versus global, with parameters and guarantees).
- **Key content:**
  - tessellation causes gaps, intersections and some degeneracies;
  - gaps are closed by proximity-based vertex merging or boundary zippering;
  - needle removal for tessellated CAD (Botsch & Kobbelt 2001 slicing) and its manifoldness limit;
  - Bischoff2005: local voxel-based remeshing of self-intersections and gaps, suitable for tessellated CAD with approximated trims;
  - feature restoration: Sharpen&Bend (Attene2005).
- **Relevance:** P1.
- **The journal survey:** M. Attene, M. Campen, L. Kobbelt, "Polygon mesh repairing: An application perspective," *ACM Computing Surveys* 45(2), 2013, pp. 1–33, DOI 10.1145/2431211.2431214 (confirmed). Access: METADATA (ACM PDF returned 403). See the acquisition requests.

**Gauthier2017**
- **Citation:** S. Gauthier, W. Puech, R. Bénière, G. Subsol. "Analysis of digitized 3D mesh curvature histograms for reverse engineering." *Computers in Industry* 92–93, 2017, pp. 67–83.
- **DOI:** 10.1016/j.compind.2017.06.008 (confirmed).
- **Open copies:** https://www.lirmm.fr/~subsol/WWW/CompInIndustry.1117.pdf ; HAL hal-01575669 (from Semantic Scholar).
- **Access:** PARTIAL (abstract, introduction, Section 3.1, conclusion).
- **Contribution:** Kernel-density histograms of curvature (using the Bénière et al. estimator), normalised by mean edge length. Peaks and valleys give automatic thresholds for segmentation (salient edges), primitive-type detection and quality measures.
- **Limitations:** The normalisation assumes near-uniform edge lengths (Section 3.1.1), which is not true of CAD tessellations. Designed for scans.
- **Relevance:** P2 (automatic thresholds for scans and FEA meshes).

**Gelfand2004**
- **Citation:** N. Gelfand, L. J. Guibas. "Shape segmentation using local slippage analysis." *Eurographics/ACM SIGGRAPH Symposium on Geometry Processing*, 2004 (Crossref: pp. 214–223; the EG page lists 219–228).
- **DOI:** 10.1145/1057432.1057461 (confirmed). The EG DOI 10.2312/SGP/SGP04/219-228 is not confirmed.
- **Open copy:** https://geometry.stanford.edu/lgl_2024/papers/gg-ssulsa-04/gg-ssulsa-04.pdf
- **Access:** PARTIAL (Sections 1 to 4 and conclusions).
- **Contribution:** Kinematic-surface (slippage) descriptor for segmenting mechanical parts.
- **Key equations:** Eq. 5: point-to-plane objective. Eq. 6: 6×6 C = Σ[c_i; n_i][c_i; n_i]ᵀ with c_i = p_i × n_i. The eigenvectors with small eigenvalues are the slippable motions (Fig. 1 table). Patches are centred and scaled before analysis. Greedy patch merging when signatures match.
- **Limitations:** The initial patch size is critical and is chosen by trial. Shallow cylinders get misclassified (Fig. 3).
- **Relevance:** P1 (type detection within smooth groups, using face samples).

**Hildebrandt2006**
- **Citation:** K. Hildebrandt, K. Polthier, M. Wardetzky. "On the convergence of metric and geometric properties of polyhedral surfaces." *Geometriae Dedicata* 123(1), 2006, pp. 89–112.
- **DOI:** 10.1007/s10711-006-9109-5 (confirmed).
- **Open copies:** https://page.mi.fu-berlin.de/polthier/articles/convergence/convergence.pdf ; ZIB-Report 05-24.
- **Access:** PARTIAL (abstract and introduction).
- **Contribution:** Given Hausdorff convergence, the following are equivalent: convergence of normals, metric, area and Laplace–Beltrami operator (Theorem 2). Mean curvature vectors converge only in H^-1, with a counterexample to L2 convergence. Normals are generally O(h), so pointwise curvature convergence is not expected.
- **Relevance:** P2 (the theoretical basis for not relying on pointwise curvature).

**Bauer2010**
- **Citation:** U. Bauer, K. Polthier, M. Wardetzky. "Uniform Convergence of Discrete Curvatures from Nets of Curvature Lines." *Discrete & Computational Geometry* 43(4), 2010, pp. 798–823.
- **DOI:** 10.1007/s00454-009-9237-4 (confirmed).
- **Open copy:** arXiv 0901.2822 (ar5iv HTML).
- **Access:** PARTIAL, through the WebFetch summarizer.
- **Contribution:** Uniform O(h) convergence of principal curvatures for nets of curvature lines. Reports (citing Xu et al.) that no 1-local pointwise-convergent curvature exists for general irregular meshes.
- **Relevance:** P3.

**Garland1997**
- **Citation:** M. Garland, P. S. Heckbert. "Surface simplification using quadric error metrics." *Proc. SIGGRAPH 97*, 1997, pp. 209–216.
- **DOI:** 10.1145/258734.258849 (confirmed).
- **Open copy:** https://www.cs.cmu.edu/~garland/Papers/quadrics.pdf
- **Access:** PARTIAL (Sections 1, 4 and 5).
- **Key equations:** Δ(v) = Σ_p (pᵀv)² = vᵀ(Σ K_p)v with K_p = ppᵀ (Eq. 2). Boundaries and discontinuities are preserved by penalty-weighted perpendicular constraint planes.
- **Limitations for ReShape:** Relocates vertices off curved CAD surfaces. Should not run before reconstruction.
- **Relevance:** P3 (the QEM idea is useful as a plane-fit accumulator).

**Shamir2008**
- **Citation:** A. Shamir. "A survey on Mesh Segmentation Techniques." *Computer Graphics Forum* 27(6), 2008, pp. 1539–1556.
- **DOI:** 10.1111/j.1467-8659.2007.01103.x (confirmed).
- **Open copies:** https://faculty.runi.ac.il/arik/shamirpapers/segmentshamir.pdf (2007 submitted version, the one read); https://www.cs.princeton.edu/courses/archive/fall10/cos526/papers/shamir08.pdf
- **Access:** PARTIAL (preprint: Sections 1 to 5 and 8).
- **Contribution:** Formulates segmentation as optimisation. Separates surface-type from part-type segmentation. Gives generic algorithms (region growing, multi-source growing, hierarchical clustering, iterative clustering, spectral, top-down).
- **Relevance:** P2.

**Agathos2007**
- **Citation:** A. Agathos, I. Pratikakis, S. Perantonis, N. Sapidis, P. Azariadis. "3D Mesh Segmentation Methodologies for CAD applications." *Computer-Aided Design and Applications* 4(6), 2007, pp. 827–841.
- **DOI:** 10.1080/16864360.2007.10738515 (confirmed).
- **Open copy:** http://www.cad-journal.net/files/vol_4/CAD_4(6)_2007_827-841.pdf
- **Access:** PARTIAL (abstract, introduction, classification, conclusions).
- **Contribution:** A survey that classifies methods by suitability for CAD: surface-based (for known-geometry and free-form CAD types) versus part-based. Points to Inoue et al. 2001 (face clustering of CAD for meshing) and to Benkő & Várady's direct segmentation.
- **Relevance:** P2.

**Raffo2020**
- **Citation:** A. Raffo, O. J. D. Barrowclough, G. Muntingh. "Reverse engineering of CAD models via clustering and approximate implicitization." *Computer Aided Geometric Design* 80, 2020, 101876.
- **DOI:** 10.1016/j.cagd.2020.101876 (confirmed).
- **Open copy:** arXiv 1810.07451 (v3 read).
- **Access:** PARTIAL (abstract, introduction, conclusion).
- **Contribution:** Clusters B-spline/NURBS patches by similarity of low-degree approximate implicit forms, to recover the underlying primitives. Tolerances are tuned to the data.
- **Limitations:** Input is patches, not tessellations. The authors list tessellated input as future work.
- **Relevance:** P2 (a merge criterion for over-segmented regions).

**Vieira2004 (and Vieira2005)**
- **Citation:** M. Vieira, K. Shimada. "Segmentation of Noisy Laser-Scanner Generated Meshes With Piecewise Polynomial Approximations." *Proc. ASME DETC 2004, 30th Design Automation Conference*, pp. 927–934.
- **DOI:** 10.1115/DETC2004-57475 (confirmed).
- **Open copy:** https://cdl.engr.uconn.edu/asmeda/DAC2004.BestPaper.pdf
- **Access:** PARTIAL (abstract, introduction, Section 3 noise estimation, conclusions).
- **Contribution:** Estimates noise (G0 and G1) and curvature. Selects seeds, then grows regions while each vertex stays within distance and normal tolerances of a bicubic fit. A vertex counts as a feature candidate if its radius of curvature is below 10 average edge lengths (Eq. 8).
- **Limitations:** Bicubics only; uses planar projection parameterisation.
- **Journal version:** "Surface mesh segmentation and smooth surface extraction through region growing," *CAGD* 22(8), 2005, pp. 771–792, DOI 10.1016/j.cagd.2005.03.006 (confirmed). Access: METADATA, plus secondary: Semantic Scholar TLDR.
- **Relevance:** P2.

**Gatzke2003**
- **Citation:** T. Gatzke, C. Grimm. "Improved Curvature Estimation on Triangular Meshes." Tech. Report WUCSE-2004-9, Washington University in St. Louis (dated September 2003; formatted as an SGP 2003 paper).
- **DOI:** none.
- **Open copy:** https://cindygr.github.io/files/tech20049.pdf
- **Access:** PARTIAL (abstract, Sections 1 to 4 skimmed, conclusions).
- **Contribution:** A test suite for noise, resolution and valence.
  - The discrete operator is accurate on clean, well-shaped meshes but valence-dependent (significant error at valence 3, attributed to obtuse triangles).
  - The adjacent-normal cubic fit fails to converge with mesh-computed normals.
  - The 2-ring polynomial fit is robust.
- **Journal version:** "Estimating curvature on triangular meshes," *Int. J. Shape Modeling* 12(1), 2006, pp. 1–28, DOI 10.1142/s0218654306000810 (confirmed). Access: METADATA.
- **Relevance:** P2.

**Rabbani2006**
- **Citation:** T. Rabbani, F. A. van den Heuvel, G. Vosselman. "Segmentation of point clouds using smoothness constraint." *ISPRS Commission V Symposium*, Dresden, 2006 (ISPRS Archives XXXVI-5; pp. 248–253 per a web-search summary).
- **DOI:** not confirmed.
- **Open copy:** https://www.isprs.org/proceedings/XXXVI/part5/paper/RABB_639.pdf
- **Access:** FULL (algorithm and conclusions read).
- **Contribution:** Region growing over normals with angle threshold θ_th. Seeds are restricted to points whose plane-fit residual is below r_th (Algorithm 1). Deliberately prefers under-segmentation.
- **Relevance:** P2. Its mesh analogue (face adjacency) gives the "smooth groups" stage.

**Xu2026**
- **Citation:** L. Xu, H. Gao, F. Wu, Q. Zhang, S. Dong. "Developable Surface Segmentation for CAD Models via Sparse Normal Discontinuity Detection." *Mathematics* 14(5), 2026, 757.
- **DOI:** 10.3390/math14050757 (confirmed).
- **Open copy:** https://www.mdpi.com/2227-7390/14/5/757
- **Access:** PARTIAL (the HTML was read through the WebFetch summarizer, not directly).
- **Contribution (secondary: WebFetch summary):**
  - Marks an edge as a boundary when θ_ij = arccos(n_i·n_j) exceeds τ (35° to 55° recommended), then takes connected components (O(N)).
  - 16 CAD meshes with 517 to 64,024 faces, 0.019 to 2.242 s (Table 1).
  - Comparison is qualitative only.
- **Limitations:** Over- and under-segmentation at creases. Tangent transitions are not separated (my inference from the method).
- **Relevance:** P2. Shows that a 2026 CAD-mesh paper still relies on a fixed dihedral threshold.

### 3.2 Records at ABSTRACT level

**Sun2007**
- **Citation:** X. Sun, P. L. Rosin, R. R. Martin, F. C. Langbein. "Fast and Effective Feature-Preserving Mesh Denoising." *IEEE TVCG* 13(5), 2007, pp. 925–938.
- **DOI:** 10.1109/tvcg.2007.1065 (confirmed).
- **Access:** ABSTRACT (Semantic Scholar).
- **Contribution:** Filters face normals iteratively with a trimmed-quadratic weight, then updates vertices by least-squares integration of the normals. Convergence of the vertex update is proven. Step size chosen automatically.
- **Relevance:** P3 (scans only).

**Mejia2018**
- **Citation:** D. Mejia (Mejia-Parra), O. Ruiz-Salguero, J. R. Sánchez, J. Posada, A. Moreno, C. A. Cadavid. "Hybrid geometry / topology based mesh segmentation for reverse engineering." *Computers & Graphics* 73, 2018, pp. 47–58.
- **DOI:** 10.1016/j.cag.2018.03.004 (confirmed; listed as open access by Semantic Scholar and OpenAlex, but ScienceDirect returned 403).
- **Access:** ABSTRACT.
- **Contribution:** Heat-transfer (temperature-field) segmentation of mechanical parts. Constraints sit in low-frequency neighbourhoods, giving large but parameterisable sub-meshes. The abstract argues that geometric segmentations over-segment and topological ones under-segment. Fails on topological cylinders without a user-introduced seam.
- **Relevance:** P2.

**DiAngelo2019**
- **Citation:** L. Di Angelo, P. Di Stefano, A. E. Morabito. "Fillets, rounds, grooves and sharp edges segmentation from 3D scanned surfaces." *Computer-Aided Design* 110, 2019, pp. 78–91.
- **DOI:** 10.1016/j.cad.2019.01.003 (confirmed).
- **Open copy:** http://hdl.handle.net/11697/134157 (from Semantic Scholar; not fetched).
- **Access:** ABSTRACT.
- **Contribution:** Segments secondary features (fillets, rounds, chamfers, grooves) of tessellated models from differential properties, with strategies to reduce sensitivity to noise and non-ideal geometry.
- **Relevance:** P1 (blends are a key CAD failure mode).

**Romanengo2023**
- **Citation:** C. Romanengo, A. Raffo, S. Biasotti, B. Falcidieno. "Recognizing geometric primitives in 3D point clouds of mechanical CAD objects." *Computer-Aided Design* 157, 2023, 103479.
- **DOI:** 10.1016/j.cad.2023.103479 (confirmed).
- **Preprint:** arXiv 2301.04371 (found in search; not read).
- **Access:** ABSTRACT.
- **Contribution:** Hough-transform recognition of simple and complex primitives. Robust to noise, outliers and missing parts. Aggregates primitives into maximal or compound ones to reduce over-segmentation.
- **Relevance:** P2.

**Kaiser2019**
- **Citation:** A. Kaiser, J. A. Ybanez Zepeda, T. Boubekeur. "A Survey of Simple Geometric Primitives Detection Methods for Captured 3D Data." *Computer Graphics Forum* 38(1), 2019 (Crossref issue date 2018), pp. 167–196.
- **DOI:** 10.1111/cgf.13451 (confirmed).
- **Open copy:** an author draft is linked from https://perso.telecom-paristech.fr/boubek/papers/GeoPrimFitSurvey/ ; the HAL copy was blocked by bot protection.
- **Access:** ABSTRACT.
- **Contribution:** Reviews primitive extraction from captured data with an application-oriented classification. Gives hints on evaluation.
- **Relevance:** P2 (scans).

### 3.3 Records at METADATA level, with secondary summaries where available (verified bibliographic data)

| Key | Citation | DOI (Crossref-confirmed) | Note / relevance |
|---|---|---|---|
| Botsch2010 | Botsch, Kobbelt, Pauly, Alliez, Lévy. *Polygon Mesh Processing*. A K Peters/CRC, 2010 | 10.1201/b10688 | Data structures, curvature, remeshing, repair. P2 |
| CohenSteinerMorvan2003 | Cohen-Steiner, Morvan. Restricted Delaunay triangulations and normal cycle. SoCG 2003, pp. 312–321 | 10.1145/777792.777839 | Edge-based curvature tensor used by Lavoue2005 and trimesh. P2 |
| Taubin1995 | Taubin. Estimating the tensor of curvature of a surface from a polyhedral approximation. ICCV 1995, pp. 902–907 | 10.1109/iccv.1995.466840 | P3 |
| Goldfeather2004 | Goldfeather, Interrante. A novel cubic-order algorithm for approximating principal direction vectors. ACM TOG 23(1), pp. 45–63 | 10.1145/966131.966134 | Fit to points and normals. P3 |
| Cazals2005 | Cazals, Pouget. Estimating differential quantities using polynomial fitting of osculating jets. CAGD 22(2), pp. 121–146 | 10.1016/j.cagd.2004.09.004 | HAL hal-00103047. P3 |
| Pottmann2007 | Pottmann, Wallner, Yang, Lai, Hu. Principal curvatures from the integral invariant viewpoint. CAGD 24(8–9), pp. 428–442 | 10.1016/j.cagd.2007.07.004 | Multi-scale and robust. P3 |
| Max1999 | Max. Weights for computing vertex normals from facet normals. J. Graphics Tools 4(2), pp. 1–6 | 10.1080/10867651.1999.10487501 | Used by Rusinkiewicz2004. P3 |
| Jin2005 | Jin, Lewis, West. A comparison of algorithms for vertex normal computation. Visual Computer 21(1–2), pp. 71–82 | 10.1007/s00371-004-0271-1 | Secondary (S2 TLDR): the best method depends on mesh class. P3 |
| Magid2007 | Magid, Soldea, Rivlin. A comparison of Gaussian and mean curvature estimation methods on triangular meshes of range image data. CVIU 107(3), pp. 139–159 | 10.1016/j.cviu.2006.09.007 | P3 |
| Fleishman2003 | Fleishman, Drori, Cohen-Or. Bilateral mesh denoising. ACM TOG 22(3), pp. 950–953 | 10.1145/882262.882368 | P3 |
| Jones2003 | Jones, Durand, Desbrun. Non-iterative, feature-preserving mesh smoothing. ACM TOG 22(3), pp. 943–949 | 10.1145/882262.882367 | P3 |
| Zheng2011 | Zheng, Fu, Au, Tai. Bilateral Normal Filtering for Mesh Denoising. IEEE TVCG 17(10), pp. 1521–1530 | 10.1109/tvcg.2010.264 | P3 |
| Zhang2015 | Zhang, Deng, Zhang, Bouaziz, Liu. Guided Mesh Normal Filtering. CGF 34(7), pp. 23–34 | 10.1111/cgf.12742 | P3 |
| Attene2010 | Attene. A lightweight approach to repairing digitized polygon meshes. Visual Computer 26(11), pp. 1393–1406 | 10.1007/s00371-010-0416-3 | MeshFix. Aimed at digitized meshes. P3 |
| Bischoff2005 | Bischoff, Kobbelt. Structure Preserving CAD Model Repair. CGF 24(3), pp. 527–536 | 10.1111/j.1467-8659.2005.00878.x | Local repair for tessellated CAD (per Campen2012). P2 |
| Attene2005 | Attene, Falcidieno, Rossignac, Spagnuolo. Sharpen&Bend: recovering curved sharp edges in triangle meshes produced by feature-insensitive sampling. IEEE TVCG 11(2), pp. 181–192 | 10.1109/tvcg.2005.34 | P3 |
| Chen2009 | Chen, Golovinskiy, Funkhouser. A benchmark for 3D mesh segmentation. ACM TOG 28(3) | 10.1145/1531326.1531379 | Semantic parts; not CAD. P3 |
| Garland2001 | Garland, Willmott, Heckbert. Hierarchical face clustering on polygonal surfaces. I3D 2001, pp. 49–58 | 10.1145/364338.364345 | P3 |
| Katz2003 | Katz, Tal. Hierarchical mesh decomposition using fuzzy clustering and cuts. ACM TOG 22(3) | 10.1145/882262.882369 | P3 |
| Mangan1999 | Mangan, Whitaker. Partitioning 3D surface meshes using watershed segmentation. IEEE TVCG 5(4), pp. 308–321 | 10.1109/2945.817348 | Open PDF listed by S2 (idc.ac.il; not fetched). P3 |
| Razdan2003 | Razdan, Bae. A hybrid approach to feature segmentation of triangle meshes. CAD 35(9), pp. 783–789 | 10.1016/s0010-4485(02)00101-x | Watershed plus dihedral feature loops; CAD parts (S2 TLDR). P2 |
| Hubeli2001 | Hubeli, Gross. Multiresolution feature extraction for unstructured meshes. IEEE Visualization 2001, pp. 287–294 | 10.1109/visual.2001.964523 | P3 |
| Kim2009 | H. S. Kim, H. K. Choi, K. H. Lee. Feature detection of triangular meshes based on tensor voting theory. CAD 41(1), pp. 47–58 | 10.1016/j.cad.2008.12.003 | Tensor voting plus clustering and region growing (S2 TLDR). P2 |
| Weber2010 | Weber, Hahmann, Hagen. Sharp feature detection in point clouds. SMI 2010, pp. 175–186 | 10.1109/smi.2010.32 | P3 |
| Page2002 | Page, Sun, Koschan, Paik, Abidi. Normal Vector Voting: crease detection and curvature estimation on large, noisy meshes. Graphical Models 64(3–4), pp. 199–229 | 10.1006/gmod.2002.0574 | P3 |
| Watanabe2001 | Watanabe, Belyaev. Detection of Salient Curvature Features on Polygonal Surfaces. CGF 20(3), pp. 385–392 | 10.1111/1467-8659.00531 | P3 |
| Ohtake2004 | Ohtake, Belyaev, Seidel. Ridge-valley lines on meshes via implicit surface fitting. ACM TOG 23(3), pp. 609–612 | 10.1145/1015706.1015768 | P3 |
| DiAngelo2010 | Di Angelo, Di Stefano. C1 continuities detection in triangular meshes. CAD 42(9), pp. 828–839 | 10.1016/j.cad.2010.05.005 | "Sharpness indicator" (S2 TLDR). **P1, acquire** |
| DiAngelo2015 | Di Angelo, Di Stefano. Geometric segmentation of 3D scanned surfaces. CAD 62, pp. 44–56 | 10.1016/j.cad.2014.09.006 | P2 |
| BenkoVarady2004 | Benkő, Várady. Segmentation methods for smooth point regions of conventional engineering objects. CAD 36(6), pp. 511–523 | 10.1016/s0010-4485(03)00159-3 | **P1, acquire** |
| Varady2007 | Várady, Facello, Terék. Automatic extraction of surface structures in digital shape reconstruction. CAD 39(5), pp. 379–388 | 10.1016/j.cad.2007.02.011 | Morse-theory structure extraction (S2 TLDR). P1 |
| LeDuan2017 | T. Le, Y. Duan. A primitive-based 3D segmentation algorithm for mechanical CAD models. CAGD 52–53, pp. 231–246 | 10.1016/j.cagd.2017.02.009 | Planes, cylinders, cones, spheres, tori; dominant orientations (S2 TLDR). **P1, acquire** |
| Xiao2011 | D. Xiao, H. Lin, C. Xian, S. Gao. CAD mesh model segmentation by clustering. Computers & Graphics 35(3), pp. 685–691 | 10.1016/j.cag.2011.03.020 | Seed listed authors as "Xiao, Lin, Dai"; Crossref gives Xiao, Lin, Xian, Gao. P1 |
| Mu2023 | A. Mu, Z. Liu, G. Duan, J. Tan. Part-to-Surface Mesh Segmentation for Mechanical Models Based on Multi-Stage Clustering. CAD 162, 103545 | 10.1016/j.cad.2023.103545 | Recent CAD-mesh method. P1 |
| Wang2012 | J. Wang, D. Gu, Z. Yu, C. Tan, L. Zhou. A framework for 3D model reconstruction in reverse engineering. Computers & Industrial Engineering 63(4), pp. 1189–1200 | 10.1016/j.cie.2012.07.009 | Feature, constraint and history recovery (S2 TLDR). P2 |
| Louhichi2014 | B. Louhichi, G. N. Abenhaim, A. S. Tahan. CAD/CAE integration: updating the CAD model after a FEM analysis. Int. J. Adv. Manuf. Technol. 76(1–4), pp. 391–400 (online 2014) | 10.1007/s00170-014-6248-y | Deformed-mesh CAD update (S2 TLDR). P1 for As-Is |
| Inoue2001 | K. Inoue, T. Itoh, A. Yamada, T. Furuhata, K. Shimada. Face clustering of a large-scale CAD model for surface mesh generation. CAD 33(3), pp. 251–261 | 10.1016/s0010-4485(00)00124-x | P3 |
| Marchandise2012 | E. Marchandise, J.-F. Remacle, C. Geuzaine. Optimal parametrizations for surface remeshing. Engineering with Computers 30(3), pp. 383–402 (online 2012) | 10.1007/s00366-012-0309-3 | Gmsh STL reparametrisation. P2 |
| Theologou2015 | Theologou, Pratikakis, Theoharis. A comprehensive overview of methodologies and performance evaluation frameworks in 3D mesh segmentation. CVIU 135, pp. 49–82 | 10.1016/j.cviu.2014.12.008 | P3 |
| Hase2020 | V. J. Hase, Y. J. Bhalerao, M. P. Nagarkar, S. N. Jadhav. Quantitative Performance Analysis of Hybrid Mesh Segmentation. EAI/Springer, pp. 115–141 | 10.1007/978-3-030-47560-4_10 | Repository copy blocked. P3 |
| Uwimana2025 | C. Uwimana et al. Segmentation of CAD models using hybrid representation. Virtual Reality & Intelligent Hardware 7(2), pp. 188–202 | 10.1016/j.vrih.2025.01.001 | Recent; contents not read. P3 |

### 3.4 Software documentation used as sources

- **GmshDoc:** Gmsh reference manual, https://gmsh.info/doc/texinfo/gmsh.html
  - Read: the `gmsh/model/mesh/classifySurfaces(angle, boundary=True, forReparametrization=False, curveAngle=π, exportDiscrete=True)` and `createGeometry(dimTags=[])` entries.
  - classifySurfaces classifies the surface mesh by an angle threshold in radians and creates discrete surfaces, curves and points.
  - createGeometry builds a parametrisation for each discrete entity, assuming a single map per entity.
  - License: from memory, unverified (GPL).
- **OCCTMeshDoc:** OCCT mesh user guide, https://occt3d.com/dev/doc/overview/html/occt_user_guides__mesh.html
  - Linear deflection bounds the curve-to-tessellation distance.
  - Angular deflection bounds the angle between subsequent polyline segments.
  - `AngleInterior` applies to B-spline faces.
  - Relative mode scales deflection to model size.
- **CGALVSADoc:** https://doc.cgal.org/latest/Surface_mesh_approximation/index.html (VSA implementation).
- **TrimeshDoc:** https://trimesh.org/trimesh.curvature.html
  - Read: `discrete_gaussian_curvature_measure`, `discrete_mean_curvature_measure` (both cite Cohen-Steiner & Morvan) and `vertex_defects`.

---

## 4. Candidate algorithms for ReShape (my recommendation)

### 4.1 Recommended initial implementation (deterministic, NumPy/SciPy/trimesh/OCCT only)

1. **Ingest and topology.**
   - Parse STL with trimesh or OCCT `RWStl`.
   - Weld exact duplicates first; then weld with a tolerance tied to float32 resolution of the coordinates, rejecting any weld that would collapse an edge shorter than a few times the tolerance. Use `trimesh.grouping.merge_vertices` or OCCT `Poly_MergeNodesTool`.
   - Build edge-face incidence. Report non-manifold edges and vertices, boundary loops and components.
   - Orient faces consistently.
   - Flag degenerate, needle and cap faces, but do not remove them.
   - Do **not** smooth, remesh or simplify (Section 2.2).
2. **Edge classification (tessellation-aware).** For each edge, compute the signed dihedral angle (convex or concave) and the centroid separation across the edge. Classify as follows:
   - **(a) Sharp:** the angle is above a high bound, or the edge is an isolated jump between two near-flat families.
   - **(b) Smooth-tessellation:** the edge belongs to a run of near-parallel edges with similar, same-sign angles, and the face normals lie on one Gauss-map circle.
   - **(c) Tangent-boundary candidate:** the half-step pattern θ/2 next to a run of θ.
   - **Bounds:** expose the exporter's chord and angle tolerances as user inputs when known; when they are unknown, estimate them from the histogram of dihedral angles. This is a CAD-mesh variant of Gauthier2017's histogram idea, using edge angles instead of vertex curvature.
3. **Smooth groups.** Connected components over non-sharp edges (as in Rabbani2006, Gmsh `classifySurfaces`, Yan2012 Section 5.1, Xu2026). Planar sub-faces come from `trimesh.graph.facets`.
4. **Type detection inside each group.**
   - Gauss map of face normals: one point means a plane; a great circle means a cylinder or extrusion; a small circle means a cone; a 2D spread means sphere, torus or freeform.
   - Confirm with Gelfand2004's slippage matrix built from area-weighted face centroids and normals.
   - Then grow and fit with closed-form or least-squares primitive fits to **vertices**, splitting a group where the fit residual or the normal deviation exceeds tolerance (Vieira2004-style grow-and-fit, Benkő & Várady style).
   - The fitting itself is L2's topic. Use the Lukács 1998 faithful fits from the local collection.
5. **Refinement and merging.**
   - Lloyd/VSA iterations with hybrid proxies (plane, sphere, cylinder, cone, torus) using the E_d + E_n metric of Yan2012, not allowed to cross sharp edges.
   - Merge adjacent regions when a joint fit satisfies |E_ij − (E_i + E_j)| < ε (Yan2012), or when they share a primitive within tolerance (as in HFP and Romanengo2023).
6. **Evaluation harness.** Tessellate known STEP models (for example from ABC, in the local collection) with `BRepMesh_IncrementalMesh` at several linear and angular deflections. Store the source face ID of every triangle as ground truth. Measure segmentation accuracy as a function of deflection. No published benchmark of this kind for CAD tessellations was found (Chen2009 is semantic).

### 4.2 Alternatives

- Lavoue2005's pipeline (normal-cycle curvature, K-means, growing, RAG merging) for dense or FEA meshes where vertex curvature is meaningful.
- Pure VSA (CohenSteiner2004), or quadric VSA (Yan2012) with random or farthest-point seeding when no sharp edges exist (smooth freeform parts).
- Rusinkiewicz2004 per-face curvature, with normals split per smooth region, as a curvature feature for FEA meshes and for As-Is deformed shapes.
- Gmsh-style angle classification as a baseline for comparison.

### 4.3 Future improvements

- Implement Di Angelo2010's sharpness indicator and Di Angelo2019's secondary-feature segmentation once acquired.
- Recognise rolling-ball blends (WuKobbelt2005) and tori (missing in Yan2012).
- Use Morse/structure extraction (Varady2007) for complex blend networks.
- For deformed FEA meshes: label transfer from the undeformed configuration when connectivity matches. Otherwise use displacement-aware tolerances and freeform proxies.
- Robust detectors (tensor voting, integral invariants) only for scan input.

---

## 5. Acquisition requests

| # | Title / authors / year / venue | DOI | Links | Why it matters / problem addressed | Priority |
|---|---|---|---|---|---|
| 1 | "C1 continuities detection in triangular meshes", L. Di Angelo, P. Di Stefano, 2010, Computer-Aided Design 42(9):828–839 | 10.1016/j.cad.2010.05.005 | https://doi.org/10.1016/j.cad.2010.05.005 | Separates tangent-continuous from sharp transitions on triangle meshes: exactly the smooth-but-coarse versus sharp problem (Question C) | Critical |
| 2 | "A primitive-based 3D segmentation algorithm for mechanical CAD models", T. Le, Y. Duan, 2017, CAGD 52–53:231–246 | 10.1016/j.cagd.2017.02.009 | https://doi.org/10.1016/j.cagd.2017.02.009 | CAD-mesh primitive segmentation (planes to tori); reported comparison with RANSAC and GlobFit (unverified) | Critical |
| 3 | "Polygon mesh repairing: An application perspective", M. Attene, M. Campen, L. Kobbelt, 2013, ACM Computing Surveys 45(2):1–33 | 10.1145/2431211.2431214 | https://dl.acm.org/doi/10.1145/2431211.2431214 | Authoritative repair taxonomy for the preprocessing policy (only the 2012 tutorial was read) | High |
| 4 | "Segmentation methods for smooth point regions of conventional engineering objects", P. Benkő, T. Várady, 2004, CAD 36(6):511–523 | 10.1016/s0010-4485(03)00159-3 | https://doi.org/10.1016/s0010-4485(03)00159-3 | Engineering-object segmentation tests (extrusion, revolution) used in reverse-engineering practice | High |
| 5 | "Part-to-Surface Mesh Segmentation for Mechanical Models Based on Multi-Stage Clustering", A. Mu, Z. Liu, G. Duan, J. Tan, 2023, CAD 162:103545 | 10.1016/j.cad.2023.103545 | https://doi.org/10.1016/j.cad.2023.103545 | Most recent dedicated CAD-mesh segmentation found | High |
| 6 | "CAD mesh model segmentation by clustering", D. Xiao, H. Lin, C. Xian, S. Gao, 2011, Computers & Graphics 35(3):685–691 | 10.1016/j.cag.2011.03.020 | https://doi.org/10.1016/j.cag.2011.03.020 | CAD-mesh clustering method | High |
| 7 | "CAD/CAE integration: updating the CAD model after a FEM analysis", B. Louhichi, G. N. Abenhaim, A. S. Tahan, IJAMT 76:391–400 (2015; online 2014) | 10.1007/s00170-014-6248-y | https://doi.org/10.1007/s00170-014-6248-y | Deformed FE mesh to CAD (As-Is) | High |
| 8 | "Automatic extraction of surface structures in digital shape reconstruction", T. Várady, M. Facello, Z. Terék, 2007, CAD 39(5):379–388 | 10.1016/j.cad.2007.02.011 | https://doi.org/10.1016/j.cad.2007.02.011 | Morse-based structure extraction including blends | High |
| 9 | "Fillets, rounds, grooves and sharp edges segmentation from 3D scanned surfaces", L. Di Angelo, P. Di Stefano, A. E. Morabito, 2019, CAD 110:78–91 | 10.1016/j.cad.2019.01.003 | OA handle http://hdl.handle.net/11697/134157 | Blend and secondary-feature segmentation | High |
| 10 | "Surface mesh segmentation and smooth surface extraction through region growing", M. Vieira, K. Shimada, 2005, CAGD 22(8):771–792 | 10.1016/j.cagd.2005.03.006 | https://doi.org/10.1016/j.cagd.2005.03.006 | Journal version of the grow-and-fit scheme (DETC precursor read) | Medium |
| 11 | "Feature detection of triangular meshes based on tensor voting theory", H. S. Kim, H. K. Choi, K. H. Lee, 2009, CAD 41(1):47–58 | 10.1016/j.cad.2008.12.003 | https://doi.org/10.1016/j.cad.2008.12.003 | Robust feature classification plus segmentation | Medium |
| 12 | "Restricted Delaunay triangulations and normal cycle", D. Cohen-Steiner, J.-M. Morvan, 2003, SoCG | 10.1145/777792.777839 | https://dl.acm.org/doi/10.1145/777792.777839 | Edge-based curvature measure (works on strips), basis of trimesh's functions | Medium |
| 13 | "A Survey of Simple Geometric Primitives Detection Methods for Captured 3D Data", A. Kaiser, J. A. Ybanez Zepeda, T. Boubekeur, 2019, CGF 38(1):167–196 | 10.1111/cgf.13451 | Author draft: https://perso.telecom-paristech.fr/boubek/papers/GeoPrimFitSurvey/ | Comparative overview of RANSAC, Hough and region-growing methods | Medium |
| 14 | "A framework for 3D model reconstruction in reverse engineering", J. Wang et al., 2012, Computers & Industrial Engineering 63(4):1189–1200 | 10.1016/j.cie.2012.07.009 | https://doi.org/10.1016/j.cie.2012.07.009 | Segmentation feeding design-intent and feature recovery | Medium |
| 15 | "A hybrid approach to feature segmentation of triangle meshes", A. Razdan, M. Bae, 2003, CAD 35(9):783–789 | 10.1016/s0010-4485(02)00101-x | https://doi.org/10.1016/s0010-4485(02)00101-x | Dihedral feature loops plus watershed on CAD parts | Medium |
| 16 | "Optimal parametrizations for surface remeshing", E. Marchandise, J.-F. Remacle, C. Geuzaine, Engineering with Computers 30(3):383–402 | 10.1007/s00366-012-0309-3 | https://doi.org/10.1007/s00366-012-0309-3 | Method behind Gmsh's STL classification and reparametrisation | Medium |
| 17 | "Hybrid geometry / topology based mesh segmentation for reverse engineering", D. Mejia et al., 2018, C&G 73:47–58 | 10.1016/j.cag.2018.03.004 | Listed as OA; ScienceDirect blocked | Parameterisable large sub-meshes for mechanical parts | Medium |
| 18 | "Estimating curvature on triangular meshes", T. Gatzke, C. Grimm, 2006, IJSM 12(1):1–28 | 10.1142/s0218654306000810 | https://doi.org/10.1142/s0218654306000810 | Journal version of the comparison (tech report read) | Low |
| 19 | "A comparison of algorithms for vertex normal computation", S. Jin, R. R. Lewis, D. West, 2005, Visual Computer 21:71–82 | 10.1007/s00371-004-0271-1 | https://doi.org/10.1007/s00371-004-0271-1 | Vertex-normal choice for FEA meshes | Low |

---

## 6. Open questions and contradictions

1. **No tessellation-aware sharpness threshold in the read literature.** Thresholds differ: Yan2012 uses 30°, Xu2026 recommends 35° to 55°, and Lavoue2005 and Gmsh leave it to the user. My derivation (Section 2.4) shows that coarse exports of small radii exceed these values, while genuine shallow kinks fall below them. Di Angelo2010 may address this; it remains unread.
2. **Which curvature estimator is "most stable" depends on the source.** Lavoue2005 chose the normal-cycle tensor as the most stable on badly tessellated CAD meshes. Rusinkiewicz2004 shows tensor averaging has non-vanishing errors at some vertex arrangements and degrades most under irregular tessellation (Figs. 3 and 8), unless extended to a 2-ring. Gatzke2003 shows that the quality of the discrete operator depends on valence.
3. **Pointwise curvature has no guarantee.** Meyer2003 has no convergence proof for its mean-curvature operator. Hildebrandt2006 proves only distributional convergence and gives an L2 counterexample. Bauer2010 needs special nets. Yet many CAD segmentation methods (Lavoue2005, Gauthier2017, Vieira2004) threshold per-vertex curvature.
4. **Greedy versus variational.**
   - Yan2012 criticises region growing (it stops at high curvature and over-segments flat ellipsoids) and hierarchical clustering (it merges blends early).
   - Rabbani2006 deliberately accepts under-segmentation, and Mejia2018 argues that geometric criteria over-segment.
   - VSA-type methods need a region count or tolerance, random seeds and teleportation (CohenSteiner2004, WuKobbelt2005).
   - No quantitative head-to-head comparison on CAD tessellations with ground-truth faces was found. Attene2006 is qualitative and Chen2009 is semantic.
5. **Repair policy conflicts.** Campen2012 notes that removing needles can be impossible without breaking manifoldness on CAD-like geometry. General pipelines (Attene2010, aimed at digitized meshes) remove degenerate and intersecting elements automatically. For CAD input, aggressive automatic repair risks altering exact geometry.
6. **Normalisation assumptions.** Gauthier2017 normalises curvature by the mean edge length and assumes near-uniform edges. This is invalid for CAD tessellations, where edge lengths vary by orders of magnitude.
7. **Internal inconsistency in Xu2026** (secondary: WebFetch summary). The paper argues that discrete curvature is unreliable on CAD meshes but reports maximum discrete Gaussian curvature as its developability metric. The summary also notes inconsistent model sizes between the text and Table 1.
8. **Deformed FEA meshes.** I found no segmentation paper evaluated on deformed FE geometry. Louhichi2014 (TLDR only) is the closest. Whether segmentation should run on the reference or the deformed configuration is open; my recommendation is label transfer when connectivity matches.
9. **The Gelfand2004 page range differs** between Crossref (214–223) and the Eurographics listing (219–228).
