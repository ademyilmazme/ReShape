# L5 — Parametric feature and design-history reconstruction

Literature research for ReShape (topic L5). Written 2026-12-14. Everything below follows the honesty rules of the research brief. Access levels: FULL = full text read; PARTIAL = named sections read; ABSTRACT = abstract only; METADATA = bibliographic record only. Statements I did not read in the source are labelled "secondary: <source>" or "from memory, unverified". Statements marked **[own analysis]** are my reasoning, not a claim from a paper.

---

## 1. Scope and search log

**Scope.** Questions A to F of the assignment: classical feature recognition on B-rep; reverse-engineering (RE) feature recovery (extrude/revolve, 2D profiles, blends, holes/pockets/slots, templates); symmetry and pattern detection; construction-sequence inference (CSG, sketch-extrude, zone graphs, CAD code generation); non-uniqueness and evaluation; feature exchange (STEP parametric parts, native APIs of Siemens NX and CATIA). Papers 1 to 14 of the local collection are treated as known and are referenced only as context (for example [Willis2021-local] = Fusion 360 Gallery, [Benko2002-local] = constrained fitting).

**Tools and sources reached**
- Crossref REST API (`query.bibliographic`, batches of 5 to 25 queries). Used to confirm every DOI below. Repeated HTTP 429 (rate limit); retried with 2 to 4 s spacing until all records resolved.
- OpenAlex (`/works/https://doi.org/<DOI>`) for abstracts and open-access locations. Worked; many Elsevier abstracts are absent there.
- Semantic Scholar graph API for abstracts. Worked but returned no abstracts for most Elsevier papers.
- arXiv API (`export.arxiv.org`) for ML papers. Worked, with intermittent HTTP 429.
- WebFetch on arXiv HTML full texts (zone graphs, rounded voxels, DeepCAD, Point2Cyl, CAD-Recode, cadrille): worked.
- WebFetch on PDFs fails for binary or >10 MB files. Workaround: PDF saved by the fetch tool or downloaded with curl into a temporary working folder and converted with `pdftotext`. Used for Szalinski, InverseCSG, Li 2010, Thompson 1999, Shi 2020, NISTIR 7433, Mitra 2006, Pauly 2008, Gelfand 2004, Hofer 2005, Fayolle 2016.
- WebSearch (standard and extended) for discovery and for open-access copies.

**Blocked or failed**
- ScienceDirect article and abstract pages: HTTP 403 (no Elsevier abstracts for Ke 2006, Zhu 2002, Tate 2003, Kim 2008, etc.).
- Cardiff ORCA PDFs (Kós 2000, Langbein 2004, Li 2010 accepted version): HTTP 403 or bot page. Li 2010 was read from a Princeton course copy instead.
- University of Florence repository (Buonamici 2018 survey): HTTP 403.
- UEA repository (Hase et al. blend recognition on CAD meshes): bot-protection page.
- iso.org: HTTP 403. UPCommons (Hoffmann and Joan-Arinyo report): returned HTML instead of the PDF.
- OCCT documentation moved from dev.opencascade.org to occt3d.com (301); the Defeaturing section was read from the Modeling Algorithms user guide.

**Main queries (abridged)**: the seed titles; "InverseCSG automatic conversion..."; "Detecting design intent in approximate CAD models using symmetry pdf"; "Reverse engineering of mechanical parts template-based approach open access"; "Standardized data exchange of CAD models with design intent"; "CAx-IF recommended practices construction history parametric ISO 10303-108 111 55 AP242"; "construction history STEP AP242 ... Siemens NX CATIA"; "AP203 edition 2 construction history"; "2025 point cloud to CAD code generation ... cadrille, CAD-Coder, MeshCoder"; "cadrille multi-modal CAD reconstruction"; "Mitra Guibas Pauly partial approximate symmetry pdf"; "fillet blend recognition triangular mesh rolling ball"; "hybrid mesh segmentation blend recognition CAD triangle mesh"; "Line geometry for 3D shape understanding pdf"; "Gelfand Guibas local slippage pdf"; "NX Open Python ExtrudeBuilder"; "CATIA V5 Automation ShapeFactory AddNewPad".

**Seed corrections found during verification**
- Ke et al. "Constrained fitting for 2D profile-based reverse modeling": Crossref lists authors Ke, Zhu, Liu, Shi (not "Ke, Zhu, Liu, Tao, Fan").
- Cao et al. "2020 (MFCAD)" is the ASME IDETC/CIE 2020 paper "Graph Representation of 3D CAD Models for Machining Feature Recognition With Deep Learning" (DOI 10.1115/detc2020-22355).
- Buonamici template paper: Crossref "issued" 2017 (online), JCDE vol. 5 (2018). Buonamici survey: issued 2017, CAD&A vol. 15 (2018).
- Kim, Pratt, Iyer, Sriram: Computer-Aided Design 40 (2008), 760–777. NIST's own catalog lists 2007 and a wrong journal name.
- Woo, "Fast cell-based decomposition": Crossref vol. 35, 2003; OpenAlex year 2002 (online date).
- Hoffmann and Joan-Arinyo "A Brief on Constraint Solving": CAD&A 2 (2005); the UPC repository holds a 2004 technical-report version.
- cadrille (Kolodiazhnyi et al.): arXiv 2505.22914; title changed between versions; listed as ICLR 2026 oral (secondary: iclr.cc listing in search results).

---

## 2. Topic synthesis

### 2.1 The problem in ReShape terms

Feature-tree recovery is the last and least mature stage of mesh-to-CAD. It needs a valid B-rep with analytic faces as input (ReShape's earlier stages), and it adds: (i) suppression of secondary features (fillets, chamfers) to recover the "pre-blend" body; (ii) a set of primary features (extrusions, revolutions, holes, pockets, slots) with 2D sketches carrying constraints; (iii) an ordering with Boolean signs; (iv) regularities (symmetry planes, linear and circular patterns); and (v) a representation that can be rebuilt in Siemens NX or CATIA. Every source below that addresses the inverse problem states, in some form, that the answer is not unique [Thompson1999, Xu2021, Wu2021, Shi2020, Uy2022]. Algorithm choice is therefore as much about the scoring of candidate histories as about the search.

### 2.2 Classical feature recognition on exact B-reps (question A)

Three families dominate [Han2000 (ABSTRACT), Shi2020 (PARTIAL)]:

- **Graph-based.** Joshi and Chang's attributed adjacency graph (AAG) labels face-adjacency arcs convex or concave and removes faces that meet all neighbours convexly, then matches the remaining subgraphs against feature templates [Joshi1988 (METADATA); described in Shi2020 §4.2]. Subgraph isomorphism is NP-hard in general; later work decomposes the graph at cut nodes, concave-only subgraphs, or "minimal condition subgraphs" [Gao1998, via Shi2020 §4.2]. Shi2020 calls the inability to handle arbitrary feature interactions "the most significant drawback" of graph methods: interactions delete faces and arcs that the templates expect. Fillets and chamfers must be removed before the graph is built.
- **Hint-based.** A "hint" is a minimal trace of a feature that survives interactions (for example a pair of opposing parallel faces for a slot). Hints are generated by rules and then completed and tested as feature volumes [Vandenbrande1993 (METADATA); Shi2020 §4.1]. Shi2020 says the hard part is designing the hint-extraction strategy so that it stays consistent under interactions.
- **Volume decomposition.** Either convex-hull alternating sum of volumes (ASV), which can fail to converge and handles curved faces poorly, or cell decomposition: extend faces, split the delta volume into minimal cells, recombine them into maximal volumes. Recombination yields multiple interpretations, and the number grows exponentially with the number of cells [Shi2020 §4.3; Woo2003 (METADATA) as cited there].
- **Learned recognisers** on voxels [Zhang2018 FeatureNet], B-rep graphs [Cao2020; Colligan2022] or coedge-level B-rep convolutions [Lambourne2021 BRepNet] (all ABSTRACT). They report better handling of intersecting features on synthetic datasets. They need large labelled corpora and an ML runtime, which the ReShape stack excludes.

**Weaknesses that matter for ReShape.** Shi2020 §2.5 states that interacting features can be decomposed in several ways and that the resulting ambiguity "has not been perfectly resolved". Thompson1999 §III gives the canonical RE example: one opening can be two interacting holes or one profile pocket. Choosing between them needs dimensions, tolerances and manufacturing cost, which geometry alone does not supply.

**What carries over to a B-rep reconstructed from a mesh [own analysis, supported where cited].** Graph and hint methods use exact topological attributes (convex or concave, tangent, coaxial, coplanar). On a reconstructed B-rep these attributes must be computed with tolerances, and three things break them: (a) faces split or merged differently than in the original model; (b) missing small faces, such as small blends lost in coarse tessellation; (c) near-tangent edges whose convexity sign is numerically unstable. Li2010 (§1, §6) handles approximate B-reps explicitly. It clusters faces that share an underlying surface within tolerance and computes validity intervals for tolerances, so that a recognised relation is unambiguous over a stated tolerance range. That tolerance machinery is the main transferable idea. Zone-graph inference [Xu2021] uses only face extension and space partition, not topological templates, so it is less sensitive to face splitting. But 14 to 16 % of its failures on exact Fusion 360 models already come from numerical robustness of the general fuse algorithm (Xu2021, Tables 7 to 9). Approximate geometry would likely raise that share [own analysis].

### 2.3 RE-specific feature recovery (question B)

**Features as fitting primitives, not as recognition after fitting.** Thompson1999 (FULL) fits manufacturing features (stock, simple holes, profile pockets, profile islands, profile sides) directly to scan points. The user indicates the feature type and a rough outline, segmentation is top-down from the current feature estimate, and the 2.5-D structure reduces each feature to a 2D problem after projection along the feature axis (§IV). Planes are fitted by least median of squares, then trimmed least squares (eigenvector method). Holes are circle fits to projected points. Profile sides are split into line segments, and the remaining segments are fitted with one, two or three constant-radius arcs of alternating curvature, else a Bézier curve. Fillets, chamfers and taps were out of scope. The paper reports accuracy often exceeding the sensor precision (§VI). Ke et al. 2006 (two CAD 38 papers, METADATA only) and Durupt2008 (ABSTRACT, a knowledge-based approach that builds the "tree structure of the product") continue this line. Their full texts could not be read; see Acquisition.

**Template fitting.** Buonamici2018b (PARTIAL) fixes a user-built NX feature tree, flags its driving parameters (plus rigid motion) and fits them to a segmented scan by particle swarm optimisation. The objective is the mean or maximum mesh-to-CAD distance per segment, Eqs. (1) to (3), with max-distance first to escape local minima, then mean-distance refinement. It drives Siemens NX 10 through its API from MATLAB, with up to 10 NX instances in parallel. On four synthetic parts (11 to 16 parameters) the global mean absolute parameter error was 0.0846 mm, against 0.1267 and 0.1971 mm for two conventional RE reconstructions (Table 4). Run times were 159 to about 1,285 minutes for the synthetic parts and about 4,194 minutes for a 27-parameter scanned part, which still showed visible errors (§3.4). Design intent is preserved because the CAD system enforces the template's constraints. The cost is the need for a template and long run times.

**Extrusion and revolution detection.** Three deterministic, closed-form tools recur:
1. *Slippage analysis* [Gelfand2004, PARTIAL]. For points p_i with normals n_i, minimise Σ((r × p_i + t)·n_i)² (Eq. 5). The minimiser is the null space of the 6×6 matrix C = Σ [p_i×n_i; n_i][p_i×n_i; n_i]^T (Eq. 6). Small eigenvalues (λ_6/λ_k > g, with g = 100 to 300) count the "slippable" motions: 3 for planes and spheres, 2 for cylinders, 1 for linear extrusions, surfaces of revolution and helical surfaces (Fig. 1). The eigenvectors give the extrusion direction or the rotation axis directly. Patches are centred and scaled to unit average radius before the eigen-analysis (§3.1).
2. *Line and line-element geometry* [Hofer2005, FULL; Pottmann1998 METADATA]. Normal lines are written in Plücker coordinates (n, x×n), extended by λ = x·n to line elements. A linear complex c·l + c̄·l̄ + γλ = 0 (Eq. 4) contains all normal elements of an equiform kinematic surface (Theorem 1). Fitting is the eigenvector of the smallest eigenvalue of the 7×7 matrix M = Σ(l_i, l̄_i, λ_i)^T(l_i, l̄_i, λ_i) under unit norm (Eqs. 6 and 7). The number of small eigenvalues classifies the surface (cylinder or cone of revolution: 2; general cylinder (extrusion), rotational, helical surface: 1), and the axis and pitch follow from Eq. 2. RANSAC with 7 normal elements per sample and about 100 rounds gives robustness (§4). The generator curve (profile) is recovered by moving points along the detected motion into a plane through the axis (§4, §5).
3. *Learned closed form* [Uy2022 Point2Cyl, FULL]. The extrusion axis is the smallest-eigenvalue eigenvector of H = N_barrel^T N_barrel − N_base^T N_base (Theorem 1, Eq. 2), weighted by predicted base/barrel probabilities (Theorem 2, Eq. 3). Point2Cyl learns the segmentation; the geometry step is classical.

**[own analysis]** On clean CAD tessellations these normal-based formulas behave better than on scans. A planar facet of a tessellated cylinder or surface of revolution has a normal that is exactly perpendicular to the axis (or exactly coplanar with it), so facet normals and facet centroids give exact axis directions even when the chordal error is large. The radius must still be corrected for the chordal sag.

**Blends and chamfers.** Venkataraman2002 (ABSTRACT) deletes face-face, face-edge and vertex blends, including blend networks interacting with other features. It predicts the final topology from the blend structure instead of generic face deletion, and sometimes creates new faces. It frames blend deletion as the first step of feature recognition. Zhu2002 (METADATA) addresses the same "fillet/round suppressing" for recognition. Kós2000 (METADATA; open-access copy exists but was blocked) compares methods for recovering the radius of constant-radius rolling-ball blends from RE data; a search snippet notes that curvature estimates from fitted quadrics are noise-sensitive (secondary: WebSearch summary). In the learned line, Lambourne2022 (FULL) does not model fillets at all. It trains on rounded inputs (inward or outward SDF offsets of 2.5 to 12.5 % of the bounding cube) and predicts the sharp prismatic body. For the kernel side, the OCCT Defeaturing documentation (FULL) states that `BRepAlgoAPI_Defeaturing` removes user-given faces such as holes, protrusions, gaps, chamfers and fillets. It does so by extending the adjacent faces, trimming them, and rebuilding the solid, with Modified/Generated/IsDeleted history. It performs **no feature detection**: the caller must supply the faces. It fails when the adjacent faces do not intersect (are tangent) or when the extended faces do not cover the feature. Blend recognition directly on CAD triangle meshes exists [Hase2019, METADATA; authors claim >95 % coverage on prismatic benchmarks without curvature estimation, secondary: search summary], as does recent GNN-based fillet recognition [Gao2025 FilletRec, ABSTRACT].

### 2.4 Symmetry and patterns (question C)

- **Transformation-space voting** [Mitra2006, PARTIAL]. Local curvature signatures pair points. Each pair votes for a similarity transform in a 7-D space (scale, Euler angles, translation; reflections handled separately), mean-shift finds modes, and region growing verifies spatial consistency (§2 to §4). Points with |κ1/κ2| ≥ 0.75 (near-umbilic) are discarded because their frames are not unique (§2). **[own analysis]** Planes are umbilic, so this signature-based method has little to work with on plane-dominated mechanical parts, which is ReShape's main input. Pauly2008 (PARTIAL) extends the idea to regular structures. Pairwise transforms of repeated elements form a lattice in a suitable transformation space (translations, rotations, scaling). A grid is fitted by Gauss-Newton with correspondence weights that tolerate missing elements and outliers (§3, §4).
- **B-rep-native approximate symmetry** [Mills2001 (ABSTRACT); Li2008 (METADATA); Li2010 (PARTIAL)]. These methods use characteristic points (vertices plus points defining arcs and curved faces) and face types, so a mapping must also be consistent in geometric type (Li2010 §3.2). Li2010 decomposes the model into a regularity feature tree, then finds congruences, incomplete symmetries (all seven 3-D isometry types) and symmetric arrangements of sub-parts. It defines approximate symmetry through a bijection that preserves all inter-point distances within tolerance ε, together with a **validity interval** [E_min, E_max) of tolerances over which the matching stays one-to-one (§3.1). Consistent hierarchical clustering runs in O(n² log n) (§5). It assumes planar, spherical, cylindrical, conical and toroidal faces and **blends already suppressed** (§1). The user picks one decomposition tolerance level. Mills2001 reports global symmetries of B-reps with up to about 200 vertices in reasonable time, with worst case O(n^3.5 log^4 n) (abstract).
- **Patterns as loops in programs** [Nandi2020 Szalinski, PARTIAL]. Szalinski takes flat CSG and applies e-graph equality saturation with CAD rewrites. It separates affine parameters into lists and fits first- or second-degree polynomials in Cartesian or spherical coordinates to those lists (§3.2). That yields `Tabulate` loops, which are linear and circular patterns. "Inverse transformations" (sort/unsort, partition/unpartition) let solvers reorder lists despite the AC-matching problem (§5). Extraction minimises program size, which the authors use as an explicit proxy for editability (§4.3). Floating-point inputs require accepting closed forms within ε (§3.2).
- **Simple metaparameterisation** [Du2018 InverseCSG §7.2]. Primitive pairs with equal radii, heights or box extents are tied to one parameter. The paper warns of threshold misses and of "occluded" asymmetry: a primitive partly hidden inside other material can have a different extent from its visual mirror, which yields false negatives (§8.5.2).

For design intent, the B-rep-native, tolerance-interval approach of Li2010 fits ReShape better than mesh-signature voting **[own analysis]**. For deformed FEA geometry, the validity-interval concept gives a principled way to say whether a regularity survives the deformation at a stated tolerance.

### 2.5 Construction-sequence inference (question D)

| Approach | Input | Operations | Output exactness | Training | Reported result (as read) | Failure modes |
|---|---|---|---|---|---|---|
| Boundary-to-CSG (Shapiro–Vossler; Buchele–Crawford) | exact B-rep / implicit halfspaces | Boolean of halfspaces | exact | none | not read | separating halfspaces may be needed (Shapiro1993 abstract) |
| InverseCSG [Du2018] | manifold mesh | CSG of planes, spheres, cylinders, cuboids | exact primitives, approximate if not describable | none (Sketch synthesizer) | 50 benchmark meshes, all < 7 % relative error (§8); handles >100 primitives | segmentation quality drives compactness; size limit k = 32 nodes per synthesis call; no loops |
| Evolutionary CSG [Fayolle2016] | point cloud with normals | FRep set operations on fitted primitives | approximate | none | minutes to hours (§6.4) | parameter sensitivity, bloat, small blend primitives skipped (§6.5) |
| Szalinski [Nandi2020] | flat CSG (from a mesh decompiler) | adds map/fold/tabulate | exact (program equivalence) | none | 86 % average cost reduction on 10 models, Hausdorff < 0.001 (§7.1); 2,127 Thingiverse programs | unsound rewrites needed for InverseCSG outputs (§7.4) |
| Zone graph [Xu2021] | B-rep (planar, cylindrical, spherical faces extended) | sketch + extrude, union and subtract | exact | optional GNN; heuristic variant needs none | 80 % of 8,625 Fusion 360 models reconstructable; on 33 InverseCSG shapes median error 0.50 % (heuristic), 0.72 % (network), 0.88 % (InverseCSG) (Table 1) | GFA numerics 14–16 %; revolve/taper unsupported; ~12 % "overshadowed" operations unrecoverable |
| Rounded voxels [Lambourne2022] | 64³ SDF voxels | 18 fixed extrusion/Boolean recipes; retrieved constrained sketches | approximate | supervised + voxel loss | IoU 79 ± 15 % DeepCAD, 74 ± 13 % ABC; validity 84 % / 81 % (Table 1) | fixed recipes and sketch library; misaligned profiles |
| Point2Cyl [Uy2022] | point cloud | ≤ 8 extrusion cylinders, signs post-hoc | approximate; implicit sketches | supervised | axis error 8.1° / 7.9° (Table 1) | no Boolean order; sketch not CAD curves |
| DeepCAD [Wu2021] | point cloud (encoder) | line/arc/circle sketches + extrude | quantised (8-bit) | supervised (178,238 Onshape models) | point cloud → CAD: ACC_cmd 85.95 %, invalid 12.08 % (Table 6) | no topology guarantee; long sequences fail |
| CAD-Recode [Rukhovich2025] | point cloud (256 pts) | CadQuery: line/arc/circle, box/cylinder, extrude, union/cut | approximate, quantised | 1M (or 11M, see §6) procedural programs; Qwen2-1.5B | DeepCAD IoU 92.0 %, Fusion360 87.8 %, CC3D scans 74.2 % (Tables 1, 2) | no revolve, fillet, B-spline; small features lost to quantisation |
| cadrille [Kolodiazhnyi2026] | point cloud / images / text | as CAD-Recode | approximate | SFT + online RL (reward 10·IoU, −10 invalid) | IoU 90.2 / 85.0 / 67.9 % (DeepCAD / Fusion360 / CC3D), invalid ≤ 0.2 % (Table 3) | misses detail on complex surfaces; sim-to-real gap |
| StepCAD [Nehme2026] | mesh | "diverse operations" (not listed in abstract) | approximate | 1.5M programs; policy + IoU tree search | up to 87.2 % relative IoU gain over strongest baseline (abstract) | not read |

Other verified members of the space, not read: CSGNet [Sharma2018], UCSG-Net [Kania2020], CAPRI-Net [Yu2022], ExtrudeNet [Ren2022], SECAD-Net [Li2023], CAD-SIGNet [Khan2024], Draw Step by Step [Ma2024], TransCAD [Dupont2024], Write-Execute-Assess [Ellis2019], Reincarnate [Nandi2018], CSG from raw point clouds with minimum-description-length binary optimisation [Wu2018 (ABSTRACT)].

**Key observations.**
1. The only methods that output exact geometry consistent with an input B-rep are the search and synthesis methods: zone graphs, InverseCSG, boundary-to-CSG. All learned sequence generators output quantised or approximate parameters and are scored by IoU or Chamfer distance [Wu2021, Rukhovich2025, Kolodiazhnyi2026].
2. In Xu2021 the hand-designed heuristic matched or beat the trained network on geometric error and time on the InverseCSG benchmark (Table 1). The network mainly improved the ranking of human-like steps (Fig. 6), and users did not uniformly prefer it (Table 2, §6). For a deterministic stack this is the strongest evidence that ML is not required to obtain valid sketch-extrude histories from a clean B-rep.
3. All learned methods are limited to sketch + extrude (+ Booleans). Revolve, fillet and chamfer are explicitly unsupported in DeepCAD (§5), CAD-Recode (§5.1, App. D) and the zone graph (§3). The real-scan test set (CC3D) contains revolutions, chamfers and fillets [Kolodiazhnyi2026], which partly explains the lower scores there.
4. Real mechanical parts: CAD-Recode falls from 92 % IoU (DeepCAD) to 74 % (CC3D scans); cadrille from 90 % to 68 %. No method reports tests on FEA-exported or deformed meshes.

### 2.6 Non-uniqueness and what a "good" history is (question E)

- **Sources of ambiguity**: interacting features [Shi2020 §2.5; Thompson1999 Fig. 3]; different command sequences giving the same B-rep [Wu2021 §3.1]; unordered primitives and add/subtract sign ambiguity [Uy2022]; operations that leave no trace in the final B-rep, about 12 % in Fusion 360 data [Xu2021].
- **Scoring criteria used**: minimal CSG complexity (InverseCSG Def. 4.1); fit term minus α·size (Fayolle2016 Eq. 7, α ≈ log N); minimum description length (Wu2018 abstract); program size as an editability proxy (Szalinski §4.3); human plausibility through a 16-user pairwise study plus ground-truth step ranking (Xu2021 §6, Table 2). Xu2021 also notes that shorter sequences are not always preferred. NISTIR 7433 (§2) adds that an exchanged history should be the direct procedure to the final model, not every designer step.
- **Metrics in use**: IoU, Chamfer distance (mean and median), invalidity ratio [Rukhovich2025, Kolodiazhnyi2026]; command and parameter accuracy at a quantisation tolerance [Wu2021]; B-rep validity by `BRepCheck_Analyzer`, IoU and FID [Lambourne2022]; reconstruction success and error versus time [Xu2021]; per-surface RMS and worst-case distance to the original CAD [Thompson1999]; parameter error against known ground truth [Buonamici2018b]. **No standard editability metric was found.** Editability is shown through case studies [Nandi2020 §7.3; Lambourne2022; Rukhovich2025 §5.2] or user preference [Xu2021].

### 2.7 Representations and exchange (question F)

ISO 10303 has the parts needed in principle. Part 55 covers procedural and hybrid representation (construction history). Part 108 covers parameterisation and constraints for explicit geometric models. Part 111 covers procedural solid "design features" as idealised shapes. Part 112 covers procedural 2D sketches [Kim2007NIST §1]. NIST/LMR/TACOM built proof-of-concept translators that read and write through CAD system APIs; Pro/ENGINEER and SolidWorks are named in the case studies. Sketches with constraints, implicit dimensions, feature patterns with equations, and part-family edits transferred correctly (§6). The report also lists persistent problems (§1, §5, §7):
- semantic mismatch of constraints and dimensions between systems;
- implicitly created parameters;
- missing design rationale;
- differences in operation granularity;
- numerical tolerance differences;
- insufficient API access;
- identification of user-picked elements (related to persistent naming [Kripac1997, METADATA]).

The authors expected years of maturation, as had happened for B-rep exchange (§7). StepTools notes that interim schema names from CAx-IF construction-history (SMCH) testing "made it into" some versions of Pro/ENGINEER and I-DEAS. I found no current CAx-IF recommended practice or test round for construction history; in a 2024 MBx-IF overview, "Parametric" appears only in the user group's capability list (slide 17). **I found no evidence that NX or CATIA currently import STEP construction history**; this absence is a finding of my search, not a confirmed fact.

The practical alternative in the literature is the macro-parametric approach: a neutral set of standard modelling commands replayed through each system's API [Mun2003, METADATA]. That is what Buonamici2018b does with NX. The NX Open Python reference documents `NXOpen.Features.ExtrudeBuilder` and also a facet-body `NXOpen.Facet.ExtrudeProfileBuilder`. The CATIA V5 Automation `ShapeFactory` interface (AddNewPad, AddNewHole, ...) is documented through pycatia mirrors (both secondary: search result listings).

**Implication for ReShape [own analysis]**: export the exact B-rep as STEP AP242 (geometry is reliable) and, separately, a neutral feature script that native drivers replay. Each replay is checked against the ReShape B-rep (volume, Hausdorff). Do not rely on STEP construction-history import.

### 2.8 Clean coarse CAD and FEA meshes; deformed geometry

**Clean coarse CAD and FEA meshes.** These are the best case for the deterministic methods above. Facet normals are exact for planar faces and give exact axes for faceted cylinders and revolutions [own analysis]. Small fillets may be represented by one or two facet rows. Blend radius estimation is then poorly conditioned, and Lambourne2022 and Fayolle2016 (§6.5) both note that small rounded features tend to be dropped or skipped. Zone-graph and InverseCSG-type methods need only the face set and an exact point-membership test, both available after ReShape's B-rep stage.

**Deformed (As-Is) geometry.** No source reconstructs feature histories of deformed parts. Deformation breaks the exact coplanarity, coaxiality and parallelism that zone-graph extension, slippage rank tests and symmetry validity intervals rely on. Recommended reading of the literature [own analysis]:
- As-Is mode: keep a freeform/analytic B-rep without a feature tree.
- Design Intent mode: fit an idealised feature tree with explicit tolerance intervals (Li2010), then report the residual between the deformed mesh and the nominal tree. Template or parameter fitting [Buonamici2018b] is the closest published method for fitting a parametric tree to measured geometry.

---

## 3. Publication records

Ordering: most important first within each question. "Priority" is the review priority for ReShape.

### 3.1 Read at FULL or PARTIAL level

**Xu2021** — Xu X., Peng W., Cheng C.-Y., Willis K.D.D., Ritchie D. "Inferring CAD Modeling Sequences Using Zone Graphs." CVPR 2021, pp. 6058–6066.
- DOI 10.1109/cvpr46437.2021.00600 (confirmed, Crossref). arXiv 2104.03900 (HTML v2 read).
- Access: FULL (arXiv HTML).
- Contribution: zones are the solid cells formed by extending all B-rep faces and clipping them to the bounding box. They are computed with OpenCascade's general fuse algorithm through FreeCAD (§4). "Face loops" are extended only along their extrusion direction to limit the zone count. An extrusion is a start/end plane pair plus a start sketch (faces on the start plane); its volume is a set of zones. A volume inside the canvas implies subtraction, outside implies union, otherwise both are proposed (§5). Best-first search over the top-k proposals (k = 5; 15 for InverseCSG comparison) with backtracking stops when the canvas equals the target or the time is up (highest IoU returned). Scoring is either a GNN (PointNet-encoded zones, 3 message-passing rounds, focal loss) or a hand heuristic that penalises mismatched zones with IoU tie-break.
- Results (as read): Fusion 360 Gallery 8,625 models, 6,900 (~80 %) reconstructable, 5,175 reproducible with the ground-truth sequence (Tables 7–9). InverseCSG benchmark, 33 shapes (Table 1): median error 0.72 % network, 0.50 % heuristic, 0.88 % InverseCSG; 13/33 exact versus 1/33. User study, 16 CAD users (Table 2): network chosen over InverseCSG in 84.7 % of comparisons, over ground truth 34.1 %, over heuristic 41.0 % (values as extracted by the fetch tool).
- Limitations: B-rep input only; no revolve or tapered extrude; free-form faces not extended; GFA numerical failures 14–16 %; overshadowed operations ~12 %.
- Code: not verified.
- Relevance: **Critical**. The most directly reusable exact method; the heuristic variant needs no ML. OCCT `BOPAlgo_Builder` / `BOPAlgo_CellsBuilder` are available in the stack.

**Du2018** — Du T., Inala J.P., Pu Y., Spielberg A., Schulz A., Rus D., Solar-Lezama A., Matusik W. "InverseCSG: Automatic Conversion of 3D Models to CSG Trees." ACM TOG 37(6), Art. 213, 2018.
- DOI 10.1145/3272127.3275006 (confirmed). OA copies: courses.cs.washington.edu/courses/cse599j1/22sp/papers/inverse_csg.pdf; project inversecsg.csail.mit.edu.
- Access: PARTIAL (§3–§5, §7, §8.4–§9; §6 and §8.2–8.3 skimmed).
- Contribution: removes continuous parameters by detecting surface primitives first (efficient RANSAC at several scales plus graph-cut selection, §4.1). It then uses the Shapiro–Vossler describability theorem: a mesh is describable by a primitive set iff each canonical intersection term (an intersection of halfspaces, one per primitive) is entirely inside or outside (Theorem 4.4). One sample point per term gives the finite constraint sets P+ and P− (§4.2). Imperfect input is labelled by majority. Problem: minimise Complexity(CSG) subject to the point constraints (Def. 4.5). Solved with the Sketch synthesizer and CEGIS on trees of at most k = 32 nodes (Alg. 2, Theorem 5.1), and scaled by divide and conquer over segments (§6). Post-processing simplifies (16 % fewer nodes on average, §8.5.1) and ties equal parameters (§7.2).
- Results: 50-mesh benchmark (brackets, gears and similar, up to >100 primitives), all within < 7 % relative error (§8). Tolerates 1–2 % noise and remeshing (Figs. 16, 17).
- Limitations: depends on segmentation; no loops or patterns; symmetry metaparameterisation misses due to thresholds and occlusion (§8.5.2).
- Code: project page says it links code (secondary: search result); license not verified.
- Relevance: **High**. The canonical-intersection-term formulation is exact and deterministic. The synthesizer is not in the stack, but small instances can be solved by enumeration or set cover.

**Nandi2020** — Nandi C., Willsey M., Anderson A., Wilcox J.R., Darulova E., Grossman D., Tatlock Z. "Synthesizing Structured CAD Models with Equality Saturation and Inverse Transformations." PLDI 2020, pp. 31–44.
- DOI 10.1145/3385412.3386012 (confirmed). Artifact DOI 10.1145/3395645 (confirmed). arXiv 1909.12252.
- Access: PARTIAL (§3, §4.3–4.4, §5, §7.1, §7.2, §7.4).
- Algorithm: Caddy language with Fold/Map2/Repeat/Tabulate. Rewrites in Fig. 5: binop-fold, structure finding (List of aff → Map2), repeat detection, list solving. Affine identities and combination rules are in Fig. 6. Arithmetic solvers fit first- and second-degree polynomials per component in Cartesian or spherical coordinates (§3.2), within ε for floating-point input. E-graph equality saturation applies the rewrites without ordering problems (§4). Inverse transformations Sort/Unsort, Part/Unpart, Spherical/Unspherical let local solvers propose reorderings that are later eliminated in order-insensitive contexts such as Fold Union (§5, Figs. 10–12). Extraction takes the smallest program (§4.3).
- Results: 86 % average cost reduction on 10 Reincarnate-decompiled models, recompiled meshes within Hausdorff < 0.001 (§7.1); 2,127 Thingiverse OpenSCAD programs (Fig. 15).
- Limitations: needs flat CSG as input; outputs of InverseCSG required unsound rewrites (§7.4); the cost function is only program size.
- Relevance: **High** for pattern detection (linear and circular patterns as fitted progressions over feature parameters).

**Lambourne2022** — Lambourne J.G., Willis K.D.D., Jayaraman P.K., Zhang L., Sanghi A., Malekshan K.R. "Reconstructing editable prismatic CAD from rounded voxel models." SIGGRAPH Asia 2022 Conference Papers, pp. 1–9.
- DOI 10.1145/3550469.3555424 (confirmed). arXiv 2209.01161 (CC BY-SA 4.0).
- Access: FULL (main text and most appendices; last ~18k characters of the HTML not read).
- Algorithm: 64³ SDF input. Per-extrusion 128×128 profile images and 1D start/end envelopes are recombined differentiably: profile extruded along its axis, max with envelope, then min/max/negation for union/intersection/complement (§4.1). Loss: BCE terms, Eqs. 1–6. At inference the best of several decoder modules and three orientations is kept (§4.3). Profiles are matched to 1,690 parametric variations of 49 constrained SketchGraphs sketches by autoencoder embedding, then fitted (translation, scale) with constraints kept (§4.4). Rounding exists only as training augmentation; the sharp model is predicted.
- Results (Table 1): validity 83.84 % / 81.46 %, IoU 79 ± 15 % / 74 ± 13 % (DeepCAD / ABC), versus DeepCAD baselines at 47–51 % IoU.
- Limitations: 18 fixed recipes; fixed sketch library; per-loop independence causes misalignment.
- Code: not stated in the text read.
- Relevance: **Medium**. Important as evidence that fillet-insensitive prismatic recovery works by predicting the pre-blend body; parametric sketches by retrieval.

**Uy2022** — Uy M.A., Chang Y.-Y., Sung M., Goel P., Lambourne J., Birdal T., Guibas L. "Point2Cyl: Reverse Engineering 3D Objects from Point Clouds to Extrusion Cylinders." CVPR 2022, pp. 11840–11850.
- DOI 10.1109/cvpr52688.2022.01155 (confirmed). arXiv 2112.09329.
- Access: FULL (main text; appendix after A.7.1 not read).
- Equations: axis = smallest-eigenvalue eigenvector of H = N_barrel^T N_barrel − N_base^T N_base (Thm. 1, Eq. 2), probability-weighted (Thm. 2, Eq. 3). Centre = mean of barrel points. Scale and extent from projections (Eq. 4). The sketch is an implicit (IGR-type) field decoded by marching squares.
- Results (Table 1): segmentation 0.736 / 0.833, extrusion-axis error 8.14° / 7.92° (Fusion / DeepCAD).
- Limitations: K ≤ 8; no Boolean order; sign ambiguity; sketches are not CAD curves; ambiguous primitives (for example box-like shapes).
- Relevance: **Medium**. The closed-form axis formula is reusable without the network.

**Wu2021** — Wu R., Xiao C., Zheng C. "DeepCAD: A Deep Generative Network for Computer-Aided Design Models." ICCV 2021, pp. 6752–6762.
- DOI 10.1109/iccv48922.2021.00670 (confirmed). arXiv 2105.09492. Code: github.com/ChrisWu1997/DeepCAD (stated in the paper; license not verified).
- Access: FULL.
- Representation (§3.1, Table 1): commands ⟨SOL⟩, L, A, R, E, ⟨EOS⟩. Extrude parameters: plane orientation (θ, φ, γ), origin, profile scale, extents e1 and e2, Boolean type (new, join, cut, intersect), extent type. 16 parameters per command, 60 commands maximum, 8-bit quantisation. Dataset: 178,238 Onshape models (§3.3). Metrics: ACC_cmd, ACC_param (tolerance η = 3 levels), median CD, invalid ratio (§4.1).
- Results: autoencoding ACC_cmd 99.50 %, invalid 2.72 % (Table 2); point cloud → CAD ACC_cmd 85.95 %, ACC_param 74.22 %, median CD 10.30×10⁻³, invalid 12.08 % (Table 6).
- Limitations: no fillet (needs B-rep references), no revolve; no topological validity guarantee; different sequences can give the same B-rep (§3.1).
- Relevance: **Medium** (representation and metrics reference).

**Rukhovich2025** — Rukhovich D., Dupont E., Mallis D., Cherenkova K., Kacem A., Aouada D. "CAD-Recode: Reverse Engineering CAD Code from Point Clouds." ICCV 2025, pp. 9801–9811.
- DOI 10.1109/iccv51701.2025.00914 (confirmed). arXiv 2412.14042.
- Access: FULL (main text; appendix partly).
- Contribution: Qwen2-1.5B decoder with a point-cloud projector (256 FPS points, Fourier encoding). Outputs CadQuery code. Trained on procedurally generated programs validated by `BRepCheck_Analyzer`. Ten samples at test time; the lowest Chamfer distance is kept.
- Results: DeepCAD IoU 92.0 %, invalid 0.4 %; Fusion360 IoU 87.8 %; CC3D scans IoU 74.2 % (Tables 1, 2). CAD-QA 76.5 % with GPT-4o (§5.2).
- Limitations: no revolution, fillet or B-spline; quantisation removes thin features; no human-designed training data.
- Relevance: **Low** now (needs an ML runtime); a possible future proposal generator.

**Kolodiazhnyi2026** — Kolodiazhnyi M., Tarasov D., Zhemchuzhnikov D., et al., Rukhovich D. "cadrille: Multi-modal CAD Reconstruction with (Online) Reinforcement Learning." arXiv 2505.22914 (v3 2026); ICLR 2026 (secondary: iclr.cc listing).
- DOI: not confirmed. Code: github.com/col14m/cadrille (secondary: search result; license not verified).
- Access: FULL (main text; final ~7k characters not read).
- Contribution: Qwen2-VL-2B; SFT on CAD-Recode procedural data, then online RL (Dr. CPPO) with reward 10·IoU and −10 for invalid code.
- Results (Table 3, point clouds): IoU 90.2 / 85.0 / 67.9 % and invalid ratio 0.0 / 0.2 / 0.2 % on DeepCAD / Fusion360 / CC3D.
- Limitations: details lost on complex surfaces; sim-to-real gap.
- Relevance: **Low** (state-of-the-art reference for ML).

**Thompson1999** — Thompson W.B., Owen J.C., de St. Germain H.J., Stark S.R., Henderson T.C. "Feature-based reverse engineering of mechanical parts." IEEE Trans. Robotics and Automation 15(1), 57–66, 1999.
- DOI 10.1109/70.744602 (confirmed). OA: users.cs.utah.edu/~thompson/publications/Thompson:1999:FBR.pdf.
- Access: FULL.
- Content: the REFAB system, summarised in §2.3. Feature types: stock, simple hole, profile pocket, profile island, profile side. Fitting minimises the sum of squared point-to-feature distances with a simplex optimiser. Profile sides are fitted as lines plus 1–3 alternating constant-radius arcs, else Bézier. The "two holes or one pocket" ambiguity is in Fig. 3. Evaluation uses per-surface RMS and worst-case distance to the original CAD (Tables I, II; numeric values not extracted).
- Limitations: interactive; no fillets, chamfers or threads.
- Relevance: **High** (the feature-as-primitive principle and 2.5-D profile fitting).

**Buonamici2018b** — Buonamici F., Carfagni M., Furferi R., Governi L., Lapini A., Volpe Y. "Reverse engineering of mechanical parts: A template-based approach." J. Computational Design and Engineering 5(2), 145–159, 2018.
- DOI 10.1016/j.jcde.2017.11.009 (confirmed). OA: academic.oup.com/jcde/article/5/2/145/5729000 (CC BY-NC-ND).
- Access: PARTIAL (§1–§3.4; §4 not read).
- Content: summarised in §2.3. NX 10 API driven from MATLAB PSO; objective Eqs. (1)–(3); results in Tables 2, 4, 5.
- Limitations: manual template, segment matching and parameter flagging; long run times; local minima.
- Relevance: **High** (shows a working NX API loop for parametric fitting; directly relevant to F).

**Li2010** — Li M., Langbein F.C., Martin R.R. "Detecting design intent in approximate CAD models using symmetry." Computer-Aided Design 42(3), 183–201, 2010.
- DOI 10.1016/j.cad.2009.10.001 (confirmed). OA preprint: cs.princeton.edu/courses/archive/spring11/cos598A/pdfs/Li10.pdf (read); orca.cardiff.ac.uk/13250 (blocked).
- Access: PARTIAL (§1, §3–§7 start, §12 summary, §13).
- Algorithm 1 (§4): RFT construction, congruences, B-rep symmetries per congruence set, incomplete cycles of centroids, Type I and II arrangements, merging of compatible cycles. Approximate symmetry is defined by the DEC condition (all inter-point distances preserved within ε, with "=" an equivalence relation on distances) and validity intervals (§3.1). Incomplete cycle conditions C1–C3 and symmetry conditions I1–I3 (§3.1). Consistent clustering, Algorithm 2, O(n² log n) (§5).
- Limitations: analytic faces only; blends must already be removed; user chooses the tolerance level; choosing among mutually inconsistent regularities is not solved (§4).
- Relevance: **Critical** for symmetry and pattern design intent on reconstructed B-reps.

**Mitra2006** — Mitra N.J., Guibas L.J., Pauly M. "Partial and approximate symmetry detection for 3D geometry." ACM TOG 25(3), 560–568, 2006.
- DOI 10.1145/1141911.1141924 (confirmed). OA copy: people.engr.tamu.edu/schaefer/teaching/689_Fall2006/Symmetry.pdf.
- Access: PARTIAL (§1–§4).
- Content: summarised in §2.4. Signatures are principal curvatures from the normal-cycle curvature tensor; signature spaces are κ1/κ2 for similarity and (κ1, κ2) for rigid motions; pairing by kd-tree; mean-shift clustering; region-growing verification; sampling bounds in an appendix (not read).
- Limitations: umbilic points discarded (|κ1/κ2| threshold 0.75), which excludes planes **[own analysis of consequence]**.
- Relevance: **Medium** (mesh-level fallback; As-Is analysis).

**Pauly2008** — Pauly M., Mitra N.J., Wallner J., Pottmann H., Guibas L.J. "Discovering structural regularity in 3D geometry." ACM TOG 27(3), 1–11, 2008.
- DOI 10.1145/1360612.1360642 (confirmed). OA: infoscience.epfl.ch (bitstream 11fa80c9-...).
- Access: PARTIAL (§2–§4).
- Content: regular structure = patches plus a discrete transformation group; 1- and 2-parameter commutative groups. Transforms are mapped so that group orbits form uniform grids through the origin. Grid fitting energies (fit to cluster centres, plus coverage of centres) with correspondence weights for holes and outliers are solved by Gauss-Newton (§4).
- Relevance: **Medium** (linear and circular pattern detection with missing members).

**Gelfand2004** — Gelfand N., Guibas L.J. "Shape segmentation using local slippage analysis." Proc. Eurographics/ACM SGP 2004, 214–223 (Crossref pages; EG digital library lists 219–228).
- DOI 10.1145/1057432.1057461 (confirmed; EG DOI 10.2312/SGP/SGP04/219-228 seen in search results, not confirmed). OA: geometry.stanford.edu/lgl_2024/papers/gg-ssulsa-04/gg-ssulsa-04.pdf.
- Access: PARTIAL (§1–§3).
- Equations: Eq. 3 v⊥ = (r×x + t)·n; Eq. 5 least squares; Eq. 6 6×6 C; small-eigenvalue rule λ6/λk > g, g = 100–300; Eq. 7 slippage count; classification table in Fig. 1. Segmentation by priority-queue merging of compatible slippage signatures (§3).
- Limitations: neighbourhood size; small patches look planar (§3, §6).
- Relevance: **High** (extrusion direction and revolution axis detection; exact on facet normals).

**Hofer2005** — Hofer M., Odehnal B., Pottmann H., Steiner T., Wallner J. "3D shape recognition and reconstruction based on line element geometry." ICCV 2005, Vol. 2, 1532–1538.
- DOI 10.1109/iccv.2005.2 (confirmed). OA: geometrie.tuwien.ac.at (hopsw_line_05).
- Access: FULL.
- Equations: Eq. 4 linear line-element complex; Eqs. 6–7 eigen-fit of the 7×7 M; Eq. 2 axis, pitch and spiral centre; classification table (5); robust reweighting (8). Segmentation passes: planes and spheres by RANSAC, then cylinders and cones of revolution (k = 2), then simply invariant surfaces (k = 1) with morphological opening (§4).
- Relevance: **High** (revolution and extrusion recognition with profile extraction).

**Fayolle2016** — Fayolle P.-A., Pasko A. "An evolutionary approach to the extraction of object construction trees from 3D point clouds." Computer-Aided Design 74, 1–17, 2016.
- DOI 10.1016/j.cad.2016.01.001 (confirmed). OA: eprints.bournemouth.ac.uk/23373/1/tree_recovery.pdf.
- Access: PARTIAL (abstract, §1–§2, §5.3, §6.4–§6.5, §7).
- Equation 7: E(c, S) = Σ_i [exp(−d_i(c)²) + exp(−θ_i(c)²)] − α·size(c), with d_i the normalised function value and θ_i the normal deviation; α ≈ log N (§6.5). Population 150. Run time from dozens of minutes to hours, single-threaded (§6.4).
- Limitations: parameters; segmentation errors; small blend primitives skipped; bloat; no optimality guarantee (§6.5).
- Relevance: **Medium** (alternative CSG search).

**Shi2020** — Shi Y., Zhang Y., Xia K., Harik R. "A Critical Review of Feature Recognition Techniques." Computer-Aided Design and Applications 17(5), 861–899, 2020.
- DOI 10.14733/cadaps.2020.861-899 (confirmed). OA: cad-journal.net PDF.
- Access: PARTIAL (§2.5, §4.1–§4.3).
- Content: summarised in §2.2.
- Relevance: **High** (current classical review; the interacting-features problem).

**Kim2007NIST** — Kim J., Pratt M.J., Iyer R.G., Sriram R.D. "Data Exchange of Parametric CAD Models Using ISO 10303-108." NISTIR 7433, NIST, July 2007.
- DOI: not confirmed (none). URL: nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir7433.pdf.
- Access: PARTIAL (§1, §5.3–§5.4, §6, §7).
- Content: summarised in §2.7. Guidelines include preferring features and logical constraints over numeric values; extending open cut-sketches beyond the body; creating all sketch elements before constraints; transferring unbounded datum geometry (§5.4, §6).
- Relevance: **High** for F.

**OCCT-Defeaturing** — Open CASCADE Technology, "Modeling Algorithms" user guide, section "3D Model Defeaturing" (`BRepAlgoAPI_Defeaturing`, `BOPAlgo_RemoveFeatures`). occt3d.com/dev/doc/overview/html/occt_user_guides__modeling_algos.html. Accessed 2026-12-14.
- Technical documentation, not a paper; DOI: none.
- Access: FULL (section).
- Content: summarised in §2.3. Steps: find adjacent faces, extend them, trim, rebuild; features removed one at a time with warnings; errors BOPAlgo_AlertUnableToRemoveTheFeature and others.
- Limitations: no detection; adjacent faces must intersect, not be tangent; extended faces must cover the feature; INTERNAL parts dropped.
- Relevance: **Critical** (the stack's blend-suppression engine; the capability report confirms it removes a box fillet).

**StepTools-AP203 / MBxIF2024** — StepTools "AP203 notes" web page (steptools.com/docs/stp_aim/notes_ap203.html; FULL page) and CAx-IF/MBx-IF "MBx-IF Overview — STEP AP242 Day, 13 November 2024" (prostep.org slides; PARTIAL, slide 17).
- Content: SMCH interim schemas; "Parametric" listed as a user-group capability.
- Relevance: Medium (state of practice for F).

### 3.2 Read at ABSTRACT level

| Key | Citation | DOI (confirmed unless noted) | Content as read | Relevance |
|---|---|---|---|---|
| Han2000 | Han J., Pratt M., Regli W.C. "Manufacturing feature recognition from solid models: a status report." IEEE Trans. Robotics and Automation 16(6), 782–796, 2000 | 10.1109/70.897789 | Overview of graph-based, volumetric decomposition and hint-based recognition with assessments and open issues | High (acquire) |
| Venkataraman2002 | Venkataraman S., Sohoni M., Rajadhyaksha R. "Removal of blends from boundary representation models." Proc. 7th ACM SMA, 83–94, 2002 | 10.1145/566282.566297 | Deletes face-face, face-edge and vertex blends and blend networks; predicts final topology from blend structure; may create new faces. Related patents US6760038 (recognition) and US7236168 (removal) (secondary: search results) | Critical (acquire) |
| Durupt2008 | Durupt A., Remy S., Ducellier G., Eynard B. "From a 3D point cloud to an engineering CAD model: a knowledge-product-based approach for reverse engineering." Virtual and Physical Prototyping 3(2), 51–59, 2008 | 10.1080/17452750802047917 | Knowledge-based RE: product knowledge guides construction of the tree structure, producing non-frozen CAD | Medium |
| Buonamici2018a | Buonamici F., et al. "Reverse engineering modeling methods and tools: a survey." CAD&A 15(3), 443–464, 2018 | 10.1080/16864360.2017.1397894 | Categorises RE modelling techniques and commercial RE software including add-ons to CAD systems | High (acquire; OA blocked to bot) |
| Mills2001 | Mills B.I., Langbein F.C., Marshall A.D., Martin R.R. "Approximate symmetry detection for reverse engineering." Proc. 6th ACM SMA, 241–248, 2001 | 10.1145/376957.376985 | Global approximate symmetries of B-reps from planes, spheres, cylinders, cones, tori; ~200 vertices; O(n^3.5 log^4 n) worst case | Medium |
| Colligan2022 | Colligan A.R., Robinson T.T., Nolan D.C., Hua Y., Cao W. "Hierarchical CADNet." CAD 147, 103226, 2022 | 10.1016/j.cad.2022.103226 | Hierarchical B-rep graph (surface geometry + face topology) with graph convolution; better on intersecting machining features | Low |
| Cao2020 | Cao W., Robinson T., Hua Y., Boussuge F., Colligan A.R., Pan W. "Graph Representation of 3D CAD Models for Machining Feature Recognition With Deep Learning." ASME IDETC/CIE 2020 | 10.1115/detc2020-22355 | Synthetic labelled dataset generation; graph better than voxels; recognises interacting features | Low |
| Zhang2018 | Zhang Z., Jaiswal P., Rai R. "FeatureNet." CAD 101, 12–22, 2018 | 10.1016/j.cad.2018.03.006 | 3D CNN on voxels; synthetic labelled dataset; planar intersecting features | Low |
| Lambourne2021 | Lambourne J.G., et al. "BRepNet." CVPR 2021, 12768–12777 | 10.1109/cvpr46437.2021.01258 | Coedge-based convolution on B-rep; Fusion 360 segmentation dataset (>35,000 models labelled by modelling operation) | Low–Medium |
| Wu2018 | Wu Q., Xu K., Wang J. "Constructing 3D CSG Models from 3D Raw Point Clouds." CGF 37(5), 221–232, 2018 | 10.1111/cgf.13504 | Bounded primitive candidates, pruning, binary optimisation trading error against complexity (MDL) | Medium |
| Shapiro1993 | Shapiro V., Vossler D.L. "Separation for boundary to CSG conversion." ACM TOG 12(1), 35–55, 1993 | 10.1145/169728.169723 | Separating halfspaces; linear separators suffice for planar-edged and quadric-bounded solids | Medium |
| Mitra2013 | Mitra N.J., Pauly M., Wand M., Ceylan D. "Symmetry in 3D Geometry: Extraction and Applications." CGF 32(6), 1–23, 2013 | 10.1111/cgf.12010 | Survey of symmetry detection methods and applications | Medium |
| Bouma1995 | Bouma W., Fudos I., Hoffmann C., Cai J., Paige R. "Geometric constraint solver." CAD 27(6), 487–501, 1995 | 10.1016/0010-4485(94)00013-4 | Graph-reduction-directed algebraic 2D solver at interactive speed; choosing the intended root among exponentially many | Medium |
| Hoffmann2005 | Hoffmann C.M., Joan-Arinyo R. "A Brief on Constraint Solving." CAD&A 2(5), 655–663, 2005 | 10.1080/16864360.2005.10738330 | Survey of 2D and 3D geometric constraint solving | Medium |
| Seff2020 | Seff A., Ovadia Y., Zhou W., Adams R.P. "SketchGraphs." arXiv 2007.08506, 2020 | DOI not confirmed | 15M sketches as constraint graphs; tasks include predicting likely constraints for unconstrained geometry | Medium |
| Seff2022 | Seff A., Zhou W., Richardson N., Adams R.P. "Vitruvion: A Generative Model of Parametric CAD Sketches." ICLR 2022; arXiv 2109.14124 | DOI not confirmed | Generates primitives and constraints referencing them; conditioning on hand-drawn images | Low |
| Nehme2026 | Nehme G., Ahmed F. "StepCAD: Mesh-to-CAD Code Generation via LLM Policy and Geometry-Guided Search." arXiv 2610.03799, Oct 2026 | DOI not confirmed | Mesh input; state-conditioned policy plus IoU tree search with local edits; ARCADE-1.5M dataset | Low–Medium (watch) |
| Gao2025 | Gao J., Liu T., Ye H., Chen J. "FilletRec." arXiv 2511.05561, 2025 | DOI not confirmed | Lightweight GNN with intrinsic features for fillet recognition plus simplification; benchmark dataset | Low–Medium |

### 3.3 Verified at METADATA level (existence and DOI confirmed through Crossref or arXiv; content not read)

| Key | Citation | DOI | Why listed |
|---|---|---|---|
| Joshi1988 | Joshi S., Chang T.C. "Graph-based heuristics for recognition of machined features from a 3D solid model." CAD 20(2), 58–66, 1988 | 10.1016/0010-4485(88)90050-4 | AAG origin |
| Babic2008 | Babic B., Nesic N., Miljkovic Z. "A review of automated feature recognition with rule-based pattern recognition." Computers in Industry 59, 321–337, 2008 | 10.1016/j.compind.2007.09.001 | review |
| Verma2010 | Verma A.K., Rajotia S. "A review of machining feature recognition methodologies." IJCIM 23, 353–368, 2010 | 10.1080/09511921003642121 | review |
| Gao1998 | Gao S., Shah J.J. "Automatic recognition of interacting machining features based on minimal condition subgraph." CAD 30, 727–739, 1998 | 10.1016/s0010-4485(98)00033-5 | interacting features |
| Vandenbrande1993 | Vandenbrande J.H., Requicha A.A.G. "Spatial reasoning for the automatic recognition of machinable features in solid models." IEEE TPAMI 15, 1269–1285, 1993 | 10.1109/34.250845 | hint-based origin |
| Woo2003 | Woo Y. "Fast cell-based decomposition and applications to solid modeling." CAD 35, 969–977, 2003 | 10.1016/s0010-4485(02)00144-6 | cell decomposition |
| Ke2006a | Ke Y., Zhu W., Liu F., Shi X. "Constrained fitting for 2D profile-based reverse modeling." CAD 38, 101–114, 2006 | 10.1016/j.cad.2005.07.004 | 2D profile constrained fitting |
| Ke2006b | Ke Y., Fan S., Zhu W., Li A., Liu F., Shi X. "Feature-based reverse modeling strategies." CAD 38, 485–506, 2006 | 10.1016/j.cad.2005.12.002 | feature-based RE |
| Kos2000 | Kós G., Martin R.R., Várady T. "Methods to recover constant radius rolling ball blends in reverse engineering." CAGD 17, 127–160, 2000 | 10.1016/s0167-8396(99)00043-6 | blend radius |
| Zhu2002 | Zhu H., Menq C.H. "B-Rep model simplification by automatic fillet/round suppressing for efficient automatic feature recognition." CAD 34, 109–123, 2002 | 10.1016/s0010-4485(01)00056-2 | fillet suppression |
| Hase2019 | Hase V.J., Bhalerao Y.J., Verma S., Vikhe G.J. "Blend recognition from CAD mesh models using pattern matching." AIP Conf. Proc. 2148, 030029, 2019 | 10.1063/1.5123951 | blends on CAD meshes |
| Tate2003 | Tate S.J., Jared G.E.M. "Recognising symmetry in solid models." CAD 35, 673–692, 2003 | 10.1016/s0010-4485(02)00093-3 | B-rep symmetry |
| Li2008 | Li M., Langbein F.C., Martin R.R. "Detecting approximate symmetries of discrete point subsets." CAD 40, 76–93, 2008 | 10.1016/j.cad.2007.06.007 | incomplete symmetry details |
| Langbein2004 | Langbein F.C., Marshall A.D., Martin R.R. "Choosing consistent constraints for beautification of reverse engineered geometric models." CAD 36, 261–278, 2004 | 10.1016/s0010-4485(03)00108-8 | constraint selection |
| Werghi1999 | Werghi N., Fisher R., Robertson C., Ashbrook A. "Object reconstruction by incorporating geometric constraints in reverse engineering." CAD 31, 363–399, 1999 | 10.1016/s0010-4485(99)00038-x | constrained fitting |
| Pottmann1998 | Pottmann H., Randrup T. "Rotational and helical surface approximation for reverse engineering." Computing 60, 307–322, 1998 | 10.1007/bf02684378 | revolution axis by line geometry |
| Pottmann2004 | Pottmann H., Hofer M., Odehnal B., Wallner J. "Line geometry for 3D shape understanding and reconstruction." ECCV 2004, LNCS 3021, 297–309 | 10.1007/978-3-540-24670-1_23 | precursor of Hofer2005 |
| Buchele2004 | Buchele S.F., Crawford R.H. "Three-dimensional halfspace CSG tree construction from implicit boundary representations." CAD 36, 1063–1073, 2004 | 10.1016/j.cad.2004.01.006 | B-rep→CSG |
| Sharma2018 | Sharma G., Goyal R., Liu D., Kalogerakis E., Maji S. "CSGNet." CVPR 2018, 5515–5523 | 10.1109/cvpr.2018.00578 | learned CSG |
| Kania2020 | Kania K., Zięba M., Kajdanowicz T. "UCSG-Net." NeurIPS 2020; arXiv 2006.09102 | not confirmed | unsupervised CSG |
| Yu2022 | Yu F., Chen Z., Li M., Sanghi A., Shayani H., Mahdavi-Amiri A., Zhang H. "CAPRI-Net." CVPR 2022, 11758–11768 | 10.1109/cvpr52688.2022.01147 | compact CAD primitives |
| Ren2022 | Ren D., Zheng J., Cai J., Li J., Zhang J. "ExtrudeNet." ECCV 2022, LNCS, 482–498 | 10.1007/978-3-031-20086-1_28 | unsupervised sketch-extrude |
| Li2023 | Li P., Guo J., Zhang X., Yan D.-M. "SECAD-Net." CVPR 2023, 16816–16826 | 10.1109/cvpr52729.2023.01613 | self-supervised sketch-extrude |
| Khan2024 | Khan M.S., Dupont E., Ali S.A., Cherenkova K., Kacem A., Aouada D. "CAD-SIGNet." CVPR 2024, 4713–4722 | 10.1109/cvpr52733.2024.00451 | point cloud → CAD language |
| Ma2024 | Ma W., Chen S., Lou Y., Li X., Zhou X. "Draw Step by Step." CVPR 2024, 27144–27153 | 10.1109/cvpr52733.2024.02564 | multimodal diffusion |
| Dupont2024 | Dupont E., Cherenkova K., Mallis D., Gusev G., Kacem A., Aouada D. "TransCAD." ECCV 2024, LNCS, 19–36 | 10.1007/978-3-031-73030-6_2 | hierarchical transformer |
| Ellis2019 | Ellis K., Nye M., Pu Y., Sosa F., Tenenbaum J., Solar-Lezama A. "Write, Execute, Assess." NeurIPS 2019; arXiv 1906.04604 | not confirmed | REPL-guided synthesis |
| Nandi2018 | Nandi C., Wilcox J.R., Panchekha P., Blau T., Grossman D., Tatlock Z. "Functional programming for compiling and decompiling computer-aided design." PACMPL 2 (ICFP), 1–31, 2018 | 10.1145/3236794 | Reincarnate |
| Para2021 | Para W.R., Bhat S.F., Guerrero P., Kelly T., Mitra N.J. "SketchGen." NeurIPS 2021; arXiv 2106.02711 | not confirmed | constrained sketch generation |
| Willis2021b | Willis K.D.D., Jayaraman P.K., Lambourne J.G., Chu H., Pu Y. "Engineering Sketch Generation for CAD." CVPRW 2021, 2105–2114 | 10.1109/cvprw53098.2021.00239 | sketch generation |
| Ganin2021 | Ganin Y., Bartunov S., Li Y., Keller E., Saliceti S. "Computer-Aided Design as Language." NeurIPS 2021; arXiv 2105.02769 | not confirmed | sketch language |
| Jermann2006 | Jermann C., Trombettoni G., Neveu B., Mathis P. "Decomposition of geometric constraint systems: a survey." IJCGA 16, 379–414, 2006 | 10.1142/s0218195906002105 | constraint decomposition |
| Kripac1997 | Kripac J. "A mechanism for persistently naming topological entities in history-based parametric solid models." CAD 29, 113–122, 1997 | 10.1016/s0010-4485(96)00040-1 | persistent naming |
| Kim2008 | Kim J., Pratt M.J., Iyer R.G., Sriram R.D. "Standardized data exchange of CAD models with design intent." CAD 40, 760–777, 2008 | 10.1016/j.cad.2007.06.014 | STEP parametric exchange |
| Pratt2005 | Pratt M.J., Anderson B.D., Ranger T. "Towards the standardized exchange of parameterized feature-based CAD models." CAD 37, 1251–1265, 2005 | 10.1016/j.cad.2004.12.005 | STEP parametric exchange |
| Pratt2006 | Pratt M.J., Kim J. "Experience in the exchange of procedural shape models using ISO 10303 (STEP)." Proc. ACM SPM 2006, 229–238 | 10.1145/1128888.1128920 | translator experience |
| Mun2003 | Mun D., Han S., Kim J., Oh Y. "A set of standard modeling commands for the history-based parametric approach." CAD 35, 1171–1179, 2003 | 10.1016/s0010-4485(03)00022-8 | macro-parametric exchange |

Total: 73 verified publications (8 FULL, 10 PARTIAL, 18 ABSTRACT, 37 METADATA) plus 3 technical or web documents (OCCT guide section FULL, StepTools page FULL, MBx-IF slides PARTIAL). FULL: Xu2021, Lambourne2022, Uy2022, Wu2021, Rukhovich2025, Kolodiazhnyi2026, Thompson1999, Hofer2005. PARTIAL: Du2018, Nandi2020, Buonamici2018b, Li2010, Mitra2006, Pauly2008, Gelfand2004, Fayolle2016, Shi2020, Kim2007NIST. The 14 local-collection papers are not counted.

---

## 4. Candidate algorithms for ReShape (my recommendation)

The stack has no ML and no CGAL. The input is mostly clean CAD and FEA meshes. The pipeline below uses only methods read in full or in part, and OCCT classes listed as available in `stack_capability_report.md`.

### 4.1 Recommended initial implementation (Design Intent mode, after the analytic B-rep stage)

1. **Secondary-feature identification on the B-rep (rule-based).**
   - Fillet candidates: cylindrical, toroidal or spherical faces whose boundary edges are G1 (tangent) to both neighbours. Check by normal deviation sampled along shared edges with `BRep_Tool` and `GeomLProp`. The radius must be small relative to local part size, and tangent faces are chained into blend chains.
   - Chamfer candidates: narrow planar faces meeting both neighbours at equal, non-tangent angles.
   - Record type, radius or distance, and the supporting edges.
   - Basis: Venkataraman2002 (blend structure first), Shi2020 (blends removed before recognition), Lambourne2022 (pre-blend body as target).
2. **Suppression.** Remove one chain at a time with `BRepAlgoAPI_Defeaturing`, then validate with `BRepAlgoAPI_Check`/`BRepCheck_Analyzer` and a volume check. If the kernel reports `UnableToRemoveTheFeature` (for example tangent neighbours or vertex blends; OCCT-Defeaturing limitations), keep the faces and mark them as "imported geometry". Re-apply recognised blends at the end of the tree with `BRepFilletAPI_MakeFillet`/`MakeChamfer` and compare with the input.
3. **Direction and axis candidates.** Cluster plane normals and cylinder, cone and torus axes using consistent clustering with validity intervals (Li2010 §5). For faces that are B-splines after fitting, use slippage (Gelfand2004 Eq. 6) or line-element fitting (Hofer2005 Eqs. 6, 7) on facet centroids and normals to test for extrusion or revolution.
4. **Sketch-extrude proposals (zone-graph style, heuristic scoring).**
   - Build zones by extending the planar and cylindrical faces of the defeatured solid, clipped to its bounding box, with `BOPAlgo_Builder`/`BOPAlgo_CellsBuilder`. Classify each zone in or out by a point-membership test.
   - Generate extrusion proposals as in Xu2021 §5 (start/end plane pairs along each candidate direction, start-sketch face sets).
   - Search best-first with the hand heuristic (zone mismatch, IoU tie-break). Xu2021 Table 1 shows it is competitive with the learned scorer.
   - Add a preference for "stock + subtractive features" orderings (Thompson1999's manufacturing view) as a secondary score.
5. **Profiles and constraints.**
   - For each accepted extrusion, take the exact profile by sectioning the B-rep with a plane normal to the direction (`BRepAlgoAPI_Section`). This gives lines and circular arcs directly (capability probe: plane × cylinder → circle).
   - Infer sketch constraints within tolerance: coincidence, horizontal/vertical relative to the datum frame, parallel, perpendicular, tangent, concentric, equal radius or length, symmetric about the sketch axis.
   - Keep a consistent, non-redundant subset. Langbein2004 is the target method; acquire it. Until then, use a greedy selection with a DOF count, solved by `scipy.optimize.least_squares` (Benkő2002-local).
6. **Revolutions.** A revolve proposal is accepted when a coaxial face group (cylinders, cones, tori, spheres and planes perpendicular to the axis) closes into a solid of revolution. Profile = section by a plane containing the axis (Hofer2005 §4, generator by projection).
7. **Semantic labelling.** Label subtract extrusions with circular profiles as holes (stacked coaxial ones as counterbore or countersink). Label rectangle-plus-two-semicircle profiles as slots, and closed profiles with a planar floor as pockets. This follows the Thompson1999 feature vocabulary.
8. **Patterns and symmetry.**
   - Group congruent features (equal profile parameters within a validity interval, Li2010). For each group, sort by position or angle and fit first-degree progressions in Cartesian (linear pattern) or cylindrical/spherical coordinates (circular pattern), as in Szalinski §3.2. Accept with ≥ 3 members and a residual below the tolerance interval.
   - Find mirror features and global symmetry planes by testing candidate planes (from datum clusters and principal axes) on characteristic-point sets (Mills2001/Li2010 §3.2). Do not use curvature-signature voting as the primary method on plane-dominated parts (Mitra2006 umbilic exclusion).
9. **Output.**
   - (a) Exact B-rep to STEP AP242 (`STEPCAFControl_Writer`).
   - (b) A neutral feature script in a small command set modelled on Mun2003 (datum, sketch with constraints, extrude, revolve, hole, pattern, mirror, fillet, chamfer, Boolean).
   - (c) Replay drivers for NX Open (`NXOpen.Features.ExtrudeBuilder` and similar) and CATIA Automation (`ShapeFactory`). Each replayed solid is compared with (a).
   - Reasons: the STEP construction-history route is not shown to be supported by NX/CATIA (§2.7); Buonamici2018b demonstrates NX API automation.

### 4.2 Alternatives

- **CSG output instead of sketch-extrude:** canonical intersection terms plus a minimal-size search (InverseCSG §4.2; Shapiro1993). For small parts, exhaustive or set-cover search replaces the Sketch synthesizer. Gives exact CSG; weaker editability.
- **Evolutionary CSG** (Fayolle2016 Eq. 7) as a fallback for parts the zone search cannot close. Slow; approximate.
- **Template fitting** (Buonamici2018b) for part families where a user supplies an NX/CATIA template. Least-squares through the native API, or PSO through SciPy's differential evolution as a stand-in.

### 4.3 Future improvements

- A learned proposal scorer (zone-graph GNN) or LLM code generator (CAD-Recode, cadrille, StepCAD) used only to propose candidates that the deterministic verifier accepts or rejects. Requires an ML runtime outside the current stack; evidence shows a large real-scan drop (74 % and 68 % IoU on CC3D).
- E-graph-based structure extraction (Szalinski) over the whole feature script, to discover nested patterns.
- Tolerance-interval reporting of every inferred constraint and regularity (Li2010), exposed in the GUI so users choose between interpretations (Li2010 §1; Thompson1999 §III).
- **As-Is mode (FEA deformed):** fit the Design Intent tree to the deformed mesh and store the deviation field. This is an open research gap (see §6).

---

## 5. Acquisition requests

| # | Title / authors / year / venue | DOI | Publisher link | OA link | Why it matters (problem) | Priority |
|---|---|---|---|---|---|---|
| 1 | "Removal of blends from boundary representation models" — Venkataraman, Sohoni, Rajadhyaksha, 2002, ACM SMA'02 | 10.1145/566282.566297 | https://doi.org/10.1145/566282.566297 | none found (patents US6760038, US7236168 describe the method) | Blend-chain deletion with topology prediction, vertex blends, blend networks (blend suppression) | Critical |
| 2 | "Constrained fitting for 2D profile-based reverse modeling" — Ke, Zhu, Liu, Shi, 2006, CAD 38 | 10.1016/j.cad.2005.07.004 | https://doi.org/10.1016/j.cad.2005.07.004 | none found | Line/arc profile fitting under constraints (sketch reconstruction) | Critical |
| 3 | "Choosing consistent constraints for beautification of reverse engineered geometric models" — Langbein, Marshall, Martin, 2004, CAD 36 | 10.1016/s0010-4485(03)00108-8 | https://doi.org/10.1016/s0010-4485(03)00108-8 | https://orca.cardiff.ac.uk/id/eprint/1849/1/choosing_constraints.pdf (blocked to automated fetch) | Selecting a consistent constraint subset (sketch constraints, design intent) | Critical |
| 4 | "Feature-based reverse modeling strategies" — Ke, Fan, Zhu, Li, Liu, Shi, 2006, CAD 38 | 10.1016/j.cad.2005.12.002 | https://doi.org/10.1016/j.cad.2005.12.002 | none found | Feature-based RE workflow (extrude/revolve/sweep from meshes) | High |
| 5 | "Methods to recover constant radius rolling ball blends in reverse engineering" — Kós, Martin, Várady, 2000, CAGD 17 | 10.1016/s0167-8396(99)00043-6 | https://doi.org/10.1016/s0167-8396(99)00043-6 | https://orca.cardiff.ac.uk/id/eprint/13565/1/blend%20radius.pdf (blocked) | Blend radius estimation (fillet parameters) | High |
| 6 | "B-Rep model simplification by automatic fillet/round suppressing for efficient automatic feature recognition" — Zhu, Menq, 2002, CAD 34 | 10.1016/s0010-4485(01)00056-2 | https://doi.org/10.1016/s0010-4485(01)00056-2 | none found | Automatic fillet recognition and suppression rules | High |
| 7 | "Standardized data exchange of CAD models with design intent" — Kim, Pratt, Iyer, Sriram, 2008, CAD 40 | 10.1016/j.cad.2007.06.014 | https://doi.org/10.1016/j.cad.2007.06.014 | NISTIR 7433 is a related OA report (read in part) | STEP Parts 55/108/111/112 exchange (feature exchange) | High |
| 8 | "A set of standard modeling commands for the history-based parametric approach" — Mun, Han, Kim, Oh, 2003, CAD 35 | 10.1016/s0010-4485(03)00022-8 | https://doi.org/10.1016/s0010-4485(03)00022-8 | none found | Neutral command set for replay through native APIs (NX/CATIA rebuild) | High |
| 9 | "Reverse engineering modeling methods and tools: a survey" — Buonamici et al., 2018, CAD&A 15 | 10.1080/16864360.2017.1397894 | https://doi.org/10.1080/16864360.2017.1397894 | https://flore.unifi.it/bitstream/2158/1097549/2/CAD_15%283%29_2018_443-464.pdf (blocked to bot) | Commercial feature-based RE tools (Design X, NX, CATIA) and gaps | High |
| 10 | "Manufacturing feature recognition from solid models: a status report" — Han, Pratt, Regli, 2000, IEEE TRA 16 | 10.1109/70.897789 | https://doi.org/10.1109/70.897789 | none found | Algorithms and assessment of graph/volume/hint recognition | Medium |
| 11 | "Detecting approximate symmetries of discrete point subsets" — Li, Langbein, Martin, 2008, CAD 40 | 10.1016/j.cad.2007.06.007 | https://doi.org/10.1016/j.cad.2007.06.007 | none found | Incomplete-cycle detection details used by Li2010 (patterns) | Medium |
| 12 | "Recognising symmetry in solid models" — Tate, Jared, 2003, CAD 35 | 10.1016/s0010-4485(02)00093-3 | https://doi.org/10.1016/s0010-4485(02)00093-3 | none found | Exact B-rep symmetry recognition (symmetry planes) | Medium |
| 13 | ISO 10303-55, -108, -111, -112 texts; CAx-IF construction-history (SMCH) test reports; any current MBx-IF "Parametric" capability documents | — | iso.org; mbx-if.org | none | Actual vendor support for construction-history import in NX and CATIA (feature exchange) | High |
| 14 | "Experience in the exchange of procedural shape models using ISO 10303 (STEP)" — Pratt, Kim, 2006, ACM SPM | 10.1145/1128888.1128920 | https://doi.org/10.1145/1128888.1128920 | none found | Translator lessons | Medium |
| 15 | "Three-dimensional halfspace CSG tree construction from implicit boundary representations" — Buchele, Crawford, 2004, CAD 36 | 10.1016/j.cad.2004.01.006 | https://doi.org/10.1016/j.cad.2004.01.006 | none found | Deterministic B-rep → CSG (sequence inference) | Medium |
| 16 | "Separation for boundary to CSG conversion" — Shapiro, Vossler, 1993, ACM TOG 12 | 10.1145/169728.169723 | https://doi.org/10.1145/169728.169723 | https://dl.acm.org/doi/pdf/10.1145/169728.169723 (OA per OpenAlex) | Separating halfspaces for quadric solids (CSG completeness) | Medium |
| 17 | "Constructing 3D CSG Models from 3D Raw Point Clouds" — Wu, Xu, Wang, 2018, CGF 37 | 10.1111/cgf.13504 | https://doi.org/10.1111/cgf.13504 | none found | MDL-based CSG selection by binary optimisation | Medium |
| 18 | "Blend recognition from CAD mesh models using pattern matching" — Hase, Bhalerao, Verma, Vikhe, 2019, AIP Conf. Proc. 2148 | 10.1063/1.5123951 | https://doi.org/10.1063/1.5123951 | https://ueaeprints.uea.ac.uk/id/eprint/73650/ (bot-protected) | Blend detection directly on CAD tessellations | Medium |
| 19 | "Rotational and helical surface approximation for reverse engineering" — Pottmann, Randrup, 1998, Computing 60 | 10.1007/bf02684378 | https://doi.org/10.1007/bf02684378 | none found | Axis recovery by linear complexes (revolution) | Medium |
| 20 | "A mechanism for persistently naming topological entities in history-based parametric solid models" — Kripac, 1997, CAD 29 | 10.1016/s0010-4485(96)00040-1 | https://doi.org/10.1016/s0010-4485(96)00040-1 | none found | Stable references for fillets and holes in replayed trees | Medium |
| 21 | "A Brief on Constraint Solving" — Hoffmann, Joan-Arinyo, 2005, CAD&A 2 | 10.1080/16864360.2005.10738330 | https://doi.org/10.1080/16864360.2005.10738330 | https://upcommons.upc.edu/handle/2117/83305 (download failed) | Constraint-solver choice for sketches | Medium |
| 22 | Hierarchical CADNet (Colligan et al. 2022), FeatureNet (Zhang et al. 2018) | see §3 | — | Colligan OA on ScienceDirect (403 to bot) | Learned recognition baselines | Low |

---

## 6. Open questions and contradictions

1. **CAD-Recode figures differ between sources.** CAD-Recode's own Table 1 gives DeepCAD IoU 92.0 % and invalid 0.4 % (11M-sample model). cadrille's Table 3 lists CAD-Recode at IoU 87.1 % and invalid 3.1 % on DeepCAD, and 60.5 % (not 74.2 %) on CC3D. CAD-Recode's text also gives the training set as one million in the abstract and Appendix B but 11M in Table 1 and the ablations. The evaluation protocols (number of samples, data version) must be checked before quoting any single number.
2. **Heuristic versus learned scoring in zone-graph search.** The heuristic had lower median error and time than the network on the InverseCSG benchmark (Xu2021 Table 1). The network ranked ground-truth steps about twice as well (Fig. 6). In the user study the network was chosen over the heuristic in only 41.0 % of comparisons (Table 2, as extracted by the fetch tool; should be re-checked in the PDF). What makes a history "plausible" remains unsettled.
3. **Shorter is better?** InverseCSG, Fayolle2016, Wu2018 and Szalinski all minimise size. Xu2021 reports that shorter sequences are not always preferred by users, and NISTIR 7433 asks for the "direct procedure" rather than the minimal one. No paper defines an editability metric that has been validated against user editing tasks.
4. **Blend handling is inconsistent across methods.** Graph and symmetry methods require blends removed first (Shi2020; Li2010). Venkataraman2002 handles blend networks. Lambourne2022 learns to ignore rounding. Fayolle2016 and Szalinski/Reincarnate fail or skip on rounded edges. OCCT defeaturing needs the faces to be identified externally and fails for tangent neighbours. There is no published comparison of blend suppression methods on reconstructed (approximate) B-reps.
5. **Tolerance choice.** Li2010 needs a user-chosen tolerance level. InverseCSG notes that thresholds miss near-symmetries and that hidden primitive extents create false symmetry results. Szalinski accepts closed forms within ε. No method infers a tolerance that separates intent from deformation. This matters for ReShape's FEA input.
6. **Deformed geometry is unaddressed.** No source recovers feature histories from deformed parts or separates nominal design intent from a deformation field. All learned methods are trained on undeformed CAD.
7. **STEP construction history in practice.** Standards (Parts 55/108/111/112) and proof-of-concept translators exist (2005–2008). Interim schemas reached some Pro/ENGINEER and I-DEAS versions (StepTools). I found no evidence of current NX or CATIA import support, and no current CAx-IF recommended practice. This needs confirmation from CAx-IF documents or the vendors (Acquisition #13).
8. **Point2Cyl's "reverse engineering" output** is an implicit 2D field converted to curves for Fusion 360, not constrained CAD sketches. Lambourne2022 obtains constrained sketches only by retrieval from 1,690 variations. Constraint inference on arbitrary reconstructed profiles is therefore not solved by the learned methods.
9. **Bibliographic inconsistencies** (see §1): years for Buonamici (2017/2018), Woo (2002/2003), Langbein (2003/2004), Kim et al. (2007/2008, with NIST's wrong journal name), Hoffmann (2004/2005), Gelfand (pages 214–223 per Crossref versus 219–228 per Eurographics).
10. **Numerical robustness of face extension.** Xu2021 attributes 14–16 % of failures to GFA numerics on exact models. Whether OCCT 8.0.1's `BOPAlgo_CellsBuilder` with fuzzy tolerance handles approximately coplanar or coaxial reconstructed faces is untested. ReShape should snap planes and axes to clustered datums (step 3 of §4.1) before building zones **[own analysis]**.
