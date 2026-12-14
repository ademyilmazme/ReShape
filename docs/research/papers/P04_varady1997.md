# P04 — Reverse engineering of geometric models—an introduction

| Field | Value |
|---|---|
| Citation key | Varady1997 |
| Authors | Tamás Várady (Computer and Automation Research Institute, Hungarian Academy of Sciences, Budapest), Ralph R Martin (University of Wales, Cardiff), Jordan Cox (Brigham Young University, Provo) (p. 1) |
| Title | Reverse engineering of geometric models—an introduction |
| Venue | Computer-Aided Design, Vol. 29, No. 4, pp. 255–268 (printed in the page header, p. 1) |
| Year | 1997 (p. 1); paper received 15 October 1995, revised 15 May 1996 (p. 1) |
| DOI | Not printed in this PDF. The page prints a PII, legible as `S50010-4485(96)00054-1` (p. 1). The Crossref DOI supplied with the assignment is 10.1016/S0010-4485(96)00054-1. |
| Local file | `references/Papers/04 — Reverse Engineering of Geometric Models — An Introduction.pdf` (local only, not in Git) |
| Version read | Publisher's typeset version (Elsevier), scanned (Ghostscript-produced PDF of page images) |
| Page mapping | PDF p. N = journal p. 254 + N (PDF p. 1 = journal p. 255, PDF p. 14 = journal p. 268) |
| Pages read | 1–14 of 14 (body, acknowledgements, references 1–66, author biographies) |
| Review status | Fully reviewed |

Reading note: the Read tool refused the PDF as password-protected, so every page was rendered to PNG at 200 dpi and read as an image. The PII header (p. 1) and the second reference page (p. 14) were re-rendered at 300–400 dpi. All text, figures and references are legible. The paper has no numbered sections and no equations. Locators below give the section heading as printed (in title case) and the PDF page.

---

## 1. Problem addressed

The paper is a survey and position paper on reverse engineering (RE) of *shape* (Abstract and Introduction, p. 1):

- It describes the main elements of an RE system and the strategies available for each.
- It identifies the problems that still need research before RE of shape becomes a practical, widely available engineering tool.
- It deliberately narrows the scope to **accurate and consistent boundary representation (B-rep) models built from standard surfaces** acceptable to commercial CAD/CAM systems. Approximate models adequate for vision, animation or collision checking are excluded (Introduction, p. 2).
- Within that scope the authors list identifying sharp edges, adding blends, providing correct continuity where connections are smooth, tidying up the model and enforcing constraints (Introduction, p. 2).

Context and definitions (Introduction, pp. 1–2):

- **Applications:**
  - copying a part when no drawings exist;
  - re-engineering a part for analysis and modification;
  - digitising stylists' wood or clay models (e.g. automotive);
  - custom fits to human surfaces such as helmets, space suits and prostheses.
- **3D copier vs 3D scanner.** A 3D copier reproduces a physical shape; a 3D scanner also *interprets* the data and builds a computer model, which allows variations, analysis and derived quantities such as volume or surface area. The ultimate goal is an intelligent 3D scanner.
- **Broader scope mentioned but not pursued:** RE can also be read as recovering design intent and mechanisms; the paper treats shape only (p. 1).
- **Status:** a fully automatic solution that builds a complete and consistent CAD model is still a goal (p. 2).

## 2. Proposed methodology

There is no single algorithm. The paper's main contribution is a set of **classifications**, collected below for reference.

### 2.1 Phases of reverse engineering (Fig. 1, p. 2)

| Phase | Content (as described in the paper) |
|---|---|
| 1. Data capture | Measurement of the object; see the acquisition taxonomy (Sec. 2.2 below) |
| 2. Preprocessing | Noise filtering, restoration of missing data, registration and merging of views (Practical problems of data acquisition, p. 4; Multiple view combination, pp. 10–11) |
| 3. Segmentation and surface fitting | Grouping points into sets that a single surface can fit, classifying the type, fitting (pp. 6–10) |
| 4. CAD model creation | Building a consistent B-rep: edges, vertices, blends, beautification (pp. 11–12) |

The authors stress that the sequence is "fairly notional" (p. 2): the phases overlap and several iterations are usually needed. In their view segmentation and surface fitting are the most critical parts and must be carefully matched to each other (p. 2).

### 2.2 Taxonomy of data acquisition (Fig. 2, p. 2; Data acquisition, pp. 2–4)

- **Non-contact methods**
  - **Optical:**
    - *triangulation:* a laser projected at a known angle, sensed by a camera; very fast; accuracy depends on sensor resolution and stand-off distance;
    - *ranging:* time of flight;
    - *interferometry:* very accurate;
    - *structured lighting:* shadow Moiré, projected grids or stripes;
    - *image analysis:* stereo pairs, a passive method. Image correlation and landmarks are big difficulties, which is why active methods are preferred.
  - **Acoustic:** sonar, ultrasound.
  - **Magnetic:** magnetic touch probes, MRI.
- **Tactile methods**
  - **Robotic arms.**
  - **CMMs:** probably the most popular method; very accurate, nearly noise-free data. Tactile methods are the most robust (less noise, more accurate, more repeatable) but the slowest, and a touch probe on a 3-axis mill is not very effective for concave surfaces (p. 3).

All methods interact with the surface through some phenomenon (light, sound, magnetism or contact). That phenomenon and the sensor determine speed, the amount of analysis needed and accuracy (p. 4). Technical parameters of commercial digitisers are tabulated in Reference 64 (p. 4).

### 2.3 Practical problems of data acquisition (p. 4)

The nine listed problems are: calibration, accuracy, accessibility, occlusion, fixturing, multiple views, noise and incomplete data, statistical distributions of parts, and surface finish.

- **Calibration:** systematic sensing errors (lens distortion, non-linear camera electronics) must be modelled; every method needs accurate calibration.
- **Accessibility:** for example through holes.
- **Occlusion:** self-occlusion and fixtures. Fixture data is hard to eliminate and often needs multiple views.
- **Multiple views:** introduce registration errors.
- **Noise filtering:** often unavoidable, but it destroys the sharpness of the data, so sharp edges turn into smooth blends, which may seriously hamper feature identification.
- **Incomplete data:** data near sharp edges is fairly unreliable; parts may be missing or obscured, yet the whole surface must be reconstructed.
- **Statistical distribution of parts:** a scanned part is one sample of a toleranced population. Averaging several scanned parts is often impractical because frequently only one part is available.
- **Surface finish:** rough surfaces give more noise; reflective coatings affect optical methods.

The paper also describes an *ideal scanner*: the object floats in 3D and is accessible from all directions, the data is captured in one coordinate system with high accuracy and no need for filtering or registration, and sampling is adaptive (denser at high curvature). No such device exists (p. 4).

### 2.4 Global characterization of shape (pp. 4–6)

The aim of RE is to convert a **discrete** data set into a **piecewise smooth, continuous** model (p. 4). The classifications used:

1. **Organisation of the data** (pp. 4–5):
   - *scattered* data, from random or manual pointwise sampling;
   - *regular* data, either scanlines (contours or slicing planes) or a 2D grid (range finders).
2. **Neighbourhood information** (p. 5): a regular grid implicitly gives connectivity except at step discontinuities; scattered data has none unless a triangulation is attached. Triangulated models (mesh optimisation, multiresolution, α-shapes) are noted as important in graphics.
3. **Model type by intended use** (p. 5):
   - a loose *collection of faces* without enforced connectivity or continuity (e.g. superquadrics, $z=f(x,y)$ surfaces), adequate for vision and medical uses;
   - *connected B-reps* for CAD/CAM. Here surface type matters for manufacturing: a plane or a cylindrical hole must not be approximated by facets because it may be a functional face made by grinding or drilling. Gaps larger than tolerance leave superfluous material, and aesthetic parts need at least second-order continuity.
4. **B-rep assumptions** (p. 5): faces bounded by one or more edge loops, each edge separating two faces, edges meeting in vertices. Non-manifold structures are ignored because the objects are physically realisable.
   - *Partial* models (e.g. the visible part of a panel) and *complete* models (all boundary elements, usually needing merged views) are distinguished [56].
5. **A priori information** (pp. 5–6): at the current state of the art the authors consider prior knowledge essential. That means a *global characterization*, i.e. which surface types may occur (e.g. whether the object has planar faces or is smooth everywhere), plus threshold values.
   - Example: if the system is told cylinders may occur and tolerances are set correctly, a cylinder will be fitted before more general types are tried. Otherwise the cylinder is likely to end up as a free-form element.
   - A sophisticated system might adjust tolerances adaptively (p. 6).

### 2.5 Hierarchy of surfaces (Fig. 3, p. 5; text pp. 5–6)

```
BOUNDING SURFACES
├── PRIMARY GEOMETRY
│   ├── SIMPLE SURFACES: planes, natural quadrics, tori
│   ├── REGULAR SWEPT SURFACES: translational sweeps, rotational sweeps
│   └── GENERAL FREE-FORM SURFACES: rectangular topology, irregular topology
└── SECONDARY GEOMETRY
    ├── EDGE BLENDS
    └── VERTEX BLENDS
```

Accompanying statements:

- **Ordering principle.** Surface types are ordered by geometric complexity. Simple types can be extracted more reliably than complex ones (finding a plane is quite likely correct), and that also gives a sensible order in which to look for them (p. 5).
- **Primary vs secondary.** Objects are bounded by relatively large *primary* (functional) surfaces. These meet along *sharp* edges or through *secondary* (blending) surfaces that give smooth transitions [60] (p. 5).
- **Sharp edges** are an abstraction. Edges whose radius of curvature is below a very small value, presumably smaller than the measurement resolution, should be modelled as sharp. Alternatively the user may require small blends always to be fitted between neighbouring faces, because data along discontinuities is particularly unreliable (p. 6).
- **Simple surfaces** (planes, natural quadrics, tori) have simple implicit *and* parametric forms with few geometrically meaningful parameters. The authors prefer the **natural quadrics (spheres, cylinders, cones)**: general quadrics rarely occur in mechanical engineering and their algebraic coefficients lack direct geometric meaning, which makes them harder to segment (p. 6).
- **Swept surfaces** are characterised by a profile curve plus a sweep direction or rotation axis. The class could be extended to more general sweeps (p. 6).
- **Composite surface elements** are the most general class: no geometric or topological regularity is recognisable. They are collections of possibly trimmed patches with internal smoothness (p. 6).
- **Blends:**
  - *edge blends* run along edges between surfaces;
  - *vertex blends* are transition surfaces where several edge blends meet.
  - Besides their function, blends help stitch or heal gaps between neighbouring elements (p. 6).
- **Link to machining.** Planar cuts (milling) and rotational cuts (lathe) are made with high accuracy; mostly free-form remainders are machined on 3- and 5-axis mills with less accuracy (p. 6).

## 3. Mathematical foundation

The paper contains no equations. Its only quantitative statements are qualitative fitting facts (Segmentation and simple surface fitting, p. 8):

- least-squares plane fitting is stable and fairly reliable;
- a general quadric has many free parameters, the fit can be numerically ill-conditioned, and on noisy real data it can give poor results, especially inside segmentation;
- restricting to natural quadrics, with fewer and geometrically significant parameters, gives better results.

For free-form surfaces it names the standard tools without formulas (pp. 8, 10):
- least-squares fitting of a parametric surface to points with assigned parameter values [28];
- iterative re-parametrisation and refitting;
- subdivision or local (quadtree-like) refinement;
- fairing through minimisation of a surface energy with higher-order derivatives, which generally leads to an expensive nonlinear system.

## 4. Inputs and outputs

- **Input assumed for segmentation:** a dense set of points sampled from the object surface. Data digitised only along key curves would need rather different methods; a fully automatic method is likely to produce dense data (Segmentation and simple surface fitting, p. 6).
- **Target output:** a consistent and contiguous model of vertices, edges and faces in which both adjacency relationships and the equations of the underlying curves and surfaces are stored explicitly [24, 35] (B-rep model creation, p. 11). The model may be partial or complete (p. 5).

## 5. Algorithm steps

This is a survey, so there are no algorithm steps. The processing logic the authors describe for each stage is summarised in Section 8 as structured findings.

## 6. Computational complexity

No complexity analysis is given. The qualitative cost remarks are:

- the top-down approach must recompute surface parameters *ab initio* after each split, whereas bottom-up growth updates estimates incrementally at much lower cost (p. 8);
- surface fairing with energy terms is computationally very expensive (p. 10);
- calibrating several simultaneous sensors leads to large, probably nonlinear, time-consuming and numerically unstable systems (p. 11);
- tactile methods are the slowest acquisition methods (p. 3).

## 7. Accuracy and robustness (as reported)

No experiments and no accuracy figures are reported. The robustness statements:

- edge-based segmentation is sensitive to spurious points and unreliable for smooth edges (p. 7);
- data near sharp edges is unreliable (pp. 4, 6, 7);
- simple surfaces are detected more reliably than complex ones (p. 5);
- vertices where smooth edges meet, or where more than three edges meet, are numerically unstable (Higashi et al. [23]; p. 11).

## 8. Experimental methodology and results

There are no experiments. In their place, this section gives the structured account of the survey's classifications and arguments requested in the assignment.

### 8.1 Segmentation tasks (pp. 6–7)

The three tasks are:
- **segmentation:** divide the points into subsets, one per natural surface;
- **classification:** decide each subset's surface type;
- **fitting:** find the best surface of that type.

These cannot be done sequentially in practice: deciding membership requires a surface model. Some simultaneous approach with backtracking, iteration or probabilistic methods is needed. Leonardis et al. [33] consider several possibilities in parallel and pick the final answer by solving an optimisation problem (p. 7).

### 8.2 Edge-based versus face-based segmentation (p. 7)

| Aspect | Edge-based | Face-based |
|---|---|---|
| Principle | Find boundaries first: sudden normal changes (sharp edges) or curvature and higher-derivative discontinuities (smooth edges); surfaces inferred from the implicit segmentation | Group connected points with similar properties (e.g. same normal = same plane); edges derived afterwards by intersection or other computation |
| Examples cited | Smith and Kanade [54]; Milroy et al. [37] (user-specified seed loops inflated into face edge loops) | Besl and Jain [3] |
| Data used | Only points near edges, so much of the data is unused | In principle all available data |
| Sensitivity | High sensitivity to occasional spurious points; laser data unreliable near sharp edges (specular reflection) | Larger point sets |
| Smooth edges | Very unreliable: derivatives from noisy data are error-prone; smoothing distorts them, replaces sharp edges by small blends and can move features | Not stated as a specific weakness |
| Point-to-surface assignment | Unclear even after edges are found, since 3D edges do not enclose a region of space | A natural by-product, as is the best-fit surface |

**Authors' stated preference: face-based** (p. 7). Further details are deferred to Marshall [36].

### 8.3 Bottom-up versus top-down (pp. 7–8)

Segmentation and fitting form a chicken-and-egg problem: knowing the surface gives the points, and knowing the points gives the surface. It must be resolved by interactive help or by iterative methods, which are bottom-up or top-down (p. 7).

**Bottom-up** (region growing, face-based assumed; p. 7):
1. Choose seed points and build small initial neighbourhoods that consistently belong to one surface.
2. Add points classified as belonging to the same surface, using local differential-geometric or other tests.
3. Stop when no consistent points remain nearby.
4. Grow several regions in parallel, then merge regions that touch and represent the same surface.
5. Update the surface hypothesis during growth, in type as well as parameters (e.g. a plane becomes a large-radius cylinder).

Examples cited: Leonardis et al. [33], Sapidis and Besl [50], and Fitzgibbon et al. [18], who also recover adjacency into a special B-rep structure.

**Top-down** (p. 7): assume all points belong to one surface and test the hypothesis. If it fails, split into two or more sets and recurse until every subset satisfies the hypothesis. Most surface segmentation work is bottom-up; top-down is used mainly in image segmentation (e.g. Pietikäinen et al. [44]) (pp. 7–8).

Stated problems (p. 8):

| Bottom-up | Top-down |
|---|---|
| Choosing good seeds (a seed on an edge is unsuitable; uniform vs smarter distribution) | Where and how to subdivide; splits along straight lines rather than natural boundaries need merging and give jagged edges |
| Choosing and changing the surface type as the region grows | With slowly blending surfaces, splits may lie far from the real boundary, which wastes work |
| Bad points wrongly added distort the estimates; growth should not stop prematurely at an occasional bad point | Parameters must be re-estimated from scratch after each split (costly); bottom-up can update incrementally |
| Add/reject decisions rest on local geometry, which is noise-sensitive | — |
| **Both:** unless carefully controlled, both may represent a complex free-form surface as many small planar or quadric pieces | |

### 8.4 Free-form segmentation and fitting: four approaches (pp. 8–10)

The setting is a *composite free-form face*: smooth internally, bounded by edge loops that may be patch boundaries or trimming curves. Bézier and NURBS patches map a rectangular domain and have four boundary curves, so complex shapes need several patches with controlled continuity. The key problem is finding the internal boundaries (p. 8).

| # | Approach | How it works | Advantages | Disadvantages |
|---|---|---|---|---|
| 1 | **Global approximating surface** (Fig. 5) | One large, roughly approximating four-sided surface whose movable boundary encloses all the data. Point correspondences are found and distances minimised by least squares [28]. If the error is too large, re-parametrise and refit; if still bad, add freedom by subdivision or local (quadtree-like) refinement. The outside behaves arbitrarily, but trimming curves around the data cut away the useful area (pp. 8–9). | Relatively simple; practically no user interaction (p. 9) | Building a good initial surface is not straightforward. No interpretation of structure: ribs or pockets may be split across patches depending on orientation and subdivision (p. 9). |
| 2 | **Curve network based surface** (Fig. 6) | Characteristic curves (sharp boundary edges, lines of extremal curvature, symmetry lines) divide the surface. Usually the user picks vertices and edge curves interactively, the network is filled with four-sided patches, and no internal trimming is needed. Literature exists on splitting n-sided regions, T-nodes and smooth joins [12, 28], with compatible cross-derivatives and G¹/G² overall (p. 9). | The patch structure reflects the user's concept; guaranteed G¹ or G² continuity (p. 9) | Network construction is tricky and unreliable (local data, noisy differential properties), so automatic patching is rarely done. Artificial boundaries separate parts that belong together, a problem for global fairing. Small geometry changes can greatly change the network. Trimming curves are hard to incorporate (p. 9). |
| 3 | **Arbitrary topology surface** (Fig. 7) | Automatic. The triangulation is simplified to give a patch structure and parametrisation; a general-topology curve network is interpolated by piecewise polynomial patches with special constructions for cross-boundary continuity. Representatives: Eck and Hoppe [9], Guo [21] (p. 9). | Smoothly connected, untrimmed patches generated automatically; reflects the topological structure (p. 9) | Cannot reflect the functional structure, because the triangulation carries no information on a sensible subdivision (p. 9) |
| 4 | **Functionally decomposed surface** (Fig. 8) | Discover the design intent: the original functional surfaces and the modelling operations. Refit those surfaces and redo the operations. Example: a translational-like surface intersected with a rotational surface and smoothed by a third, blending surface (pp. 9–10). | Seems ideal from an engineering view; gives an appropriate engineering decomposition (p. 10) | Hard to find general functional elements without interaction unless the CAD history is known a priori. A complete surface must be fitted when only part of it is measured (portions vanished in intersection and blending). Needs much interaction or detailed a priori knowledge. Elements join along internal trimming curves, so exact continuity is hard and only numerical continuity within tolerances is achieved (p. 10). |

The authors add that a really good system might combine all four approaches in different regions of one surface (p. 10).

Further practical free-form issues (p. 10):
- parameter values for measured points: Hoschek and Lasser [28], Ma and Kruth [34];
- distance-only fitting versus fairing that minimises a surface energy, which is nonlinear and very expensive [7, 13, 19, 28, 39];
- missing regions or very uneven data: Dietz [8], Hermann et al. [22].

### 8.5 Multiple view combination (pp. 10–11)

- **View planning.** Low-resolution whole-object scans can be combined with high-resolution scans of detailed areas. More scans take longer on an expensive scanner, while face-on views are more accurate, so a compromise is needed. Every surface part must be visible in at least one view, which is hard with many concavities. A model built from an initial scan may be needed to decide where to scan next (p. 10).
- **Registration** (finding the rotation and translation between views) is the major problem (p. 10):
  - a high-accuracy turntable leaves the bottom invisible, so the object has to be turned over;
  - robot compliance errors are too large to infer registration from commanded motion, so registration must come from the views themselves, at which point the object may as well be repositioned by hand (pp. 10–11);
  - views need sufficient overlap. Matching can use higher-level information (partial models per view, if enough simple surfaces are visible) [26] or raw points [4, 15, 17] (p. 11);
  - clamping reference objects such as three spheres to the part [1] is pragmatic but hides part of the object (p. 11);
  - multiple simultaneous sensors [52] cost extra equipment, give a large and probably nonlinear, unstable calibration system, register the sensors rather than the part, and can never guarantee full coverage (the cog-wheel example) (p. 11).
- **Merge level** (p. 11):
  - merging **points** first gives a large but consistent data set, and each face seen in several views is estimated from its complete point subset;
  - merging **partial models** is computationally attractive, but features from different views can be inconsistent: differing parameters, a feature absent in one view, or one feature segmented as several. Discarding the low-level data after building partial faces leads to less reliable parameter estimates (Fisher [16]).

### 8.6 B-rep model creation (pp. 11–12)

- Inputs differ in format and completeness, so there is no uniform procedure (p. 11).
- **Untidy elements** are the usual starting point. Region growing leaves gaps (unassigned points) or overlaps; surfaces may be inconsistent (two almost adjacent parallel planes segmented with a step between them) or lack the expected continuity; edge detection may yield crossing curve segments that do not form a smooth network. Boundary tracking: Fitzgibbon et al. [18]; polyhedral B-reps: Hoover et al. [26] (p. 11).
- **Edges.** Without explicit edges, extend the regions: if surfaces can be extended beyond their segments, surface–surface intersections give the edge curves, bounded by two end vertices. Intersection is not always possible or appropriate; then blends are inserted, or surface parameters adjusted, so the surfaces meet smoothly (e.g. a plane meeting a semicylinder along a smooth edge) (p. 11).
- **Vertices.** Three surfaces meeting sharply give a unique point. Smooth edges meeting, or more than three edges, are numerically unstable [23] (p. 11).
  - In the **pyramid example** (Fig. 9, p. 12), data along the edges is disordered, so the four extended side planes do not meet in one vertex and a small artificial edge or even small facets appear (Fig. 9b).
  - Fix 1: choose one vertex and adjust the planes slightly to pass through it (Fig. 9c). Other constraints may prevent this.
  - Fix 2: insert narrow blending strips (Fig. 9d), so the side faces need no adjustment (p. 12).
- **Blends** (p. 12) should be generated from the primary surfaces. They may exist on the object or be added artificially to bridge gaps caused by imperfect data near edges.
  - Spines come from the intersection curve of the two surfaces (range-based blends) or from the intersection of offset surfaces (rolling-ball centre).
  - Variable blends can use the data points in the blending region to estimate the varying radius. Details: References 60 and 28.
- **Vertex blends** (p. 12):
  - *n-sided patches* where n edge blends meet, with corners at the intersections of neighbouring trimlines on the same face;
  - *setback vertex blends* [58]: 2n-sided patches bounded by short curve pieces across the primary faces that connect adjacent trimlines.
  - Both appear in Fig. 4.
- **Smooth segmenting curves inside large free-form regions** can be produced interactively or automatically. Generating projected curves, geodesics or curvature lines is not trivial without an explicit surface (only points), and known curve-fairing techniques [12, 28] need extending to give fair curves (p. 12).
- **Beautification** (p. 12) enforces engineering properties such as symmetry, parallelism, orthogonality and concentricity [20, 25] when they likely hold, but only after careful consideration.
  - Counter-example: two planes measured at almost 90° might be set orthogonal, yet in mould making small draft angles on *quasi-vertical* faces are intentional.
  - Deciding where and how to improve the model needs higher-level information; user interaction or AI techniques may help.

## 9. Limitations

### 9.1 Stated by the authors

- The paper is an overview and does not describe individual topics in detail (Introduction, p. 2).
- Methods developed only on simulated data deserve reservation, because real measurements show problems absent from artificial data (p. 2).
- The adopted classification of surfaces and the primary/secondary abstraction reflect the authors' own view, though they say it is similar to that of many other researchers (p. 5).
- Every segmentation and free-form approach discussed has the limitations tabulated in Sections 8.2–8.4.

### 9.2 Observed by the reviewer (interpretation)

- Written in 1995/96, the survey predates dense-mesh pipelines, robust statistics in segmentation (RANSAC-style primitive detection) and feature-tree recovery. Its taxonomy is still sound, but the state-of-the-art statements are dated.
- No quantitative comparison of the surveyed methods is given, so the edge-based versus face-based verdict is argued rather than measured.
- Deformed or as-built geometry (non-ideal analytic surfaces) is not considered explicitly. The closest notions are the statistical distribution of parts (tolerance populations) and the fallback to free-form or composite surfaces.

## 10. Relevance to ReShape (reviewer interpretation)

- **Pipeline framing.** ReShape's input is an STL mesh, so phase 1 (data capture) and most of phase 2 (registration, merging) do not apply. The relevant remainders are connectivity (already present in a mesh), noise and faceting handling, and gap or hole handling. Phases 3 and 4 are the core of ReShape. The four-phase flowchart, with its warning that phases overlap and iterate, is a good top-level architecture reference.
- **Surface hierarchy.** Fig. 3 maps almost one-to-one onto a ReShape surface-type ladder: plane → natural quadrics (sphere, cylinder, cone) → torus → extrusion/revolution → free-form, with blends as secondary geometry. The ordering principle (try simpler types first, because a detected plane is more trustworthy) is the same rule P03 implements.
- **Face-based segmentation** is the paper's recommendation, and it suits STL input. Edge-based detection is weakest exactly where FE-exported meshes are weakest: coarse faceting near small radii.
- **Design Intent mode** corresponds to the *functionally decomposed surface* approach (pp. 9–10): recover the functional surfaces and the operations (intersect, blend), i.e. a feature tree.
  - The paper's warnings carry over: a complete surface must be fitted to partial data, and joins along trimming curves are only numerically continuous.
  - The beautification caveat (draft angles versus orthogonality, p. 12) is directly relevant to constraint snapping. Snapping must be optional or confidence-gated and should prefer user confirmation.
- **As-Is mode (FEA-deformed):**
  - Deformed analytic faces no longer satisfy the simple-surface hypotheses. In the paper's taxonomy they move from primary simple surfaces to *general free-form* or *composite surface elements*.
  - The *global approximating surface* approach (trimmed, practically no interaction) and the *arbitrary topology* approach (automatic, untrimmed, topology-faithful) are the two candidate As-Is representations. The trade-off the paper states, functional structure versus automation, is exactly the trade-off between the two ReShape modes.
  - A hybrid suggests itself: keep the design-intent face partition and topology, and fit each face as a trimmed B-spline (approach 1 per face). This follows the authors' remark that a good system may combine approaches regionally (p. 10).
- **A priori information** (pp. 5–6). ReShape should let the user (or the FEA context) declare the expected surface classes and tolerances. For As-Is, tolerances must reflect the FE mesh's chordal error and the deformation magnitude.
- **B-rep assembly issues** ReShape must expect:
  - untidy elements (gaps, overlaps, near-parallel steps);
  - unstable multi-edge vertices (the pyramid case);
  - smooth-edge intersection failures.
  The remedies listed (vertex snapping with plane adjustment, narrow blend strips, surface parameter adjustment to meet smoothly) form a useful toolkit catalogue.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

The survey prescribes no specific algorithm, so this section maps its categories to the stack.

- **NumPy/SciPy:**
  - least-squares plane and natural-quadric fitting (`scipy.optimize.least_squares`, `scipy.linalg.eigh`, verified);
  - region growing on mesh adjacency (`scipy.sparse.csgraph.connected_components`, verified);
  - free-form least-squares fitting with parameter correction (`scipy.interpolate.LSQBivariateSpline`, `make_lsq_spline`, verified) for the global-approximating-surface approach;
  - constraint enforcement during beautification (`scipy.optimize.minimize` with `NonlinearConstraint`, verified).
- **trimesh:**
  - mesh loading, face adjacency, connected components and coplanar facets (`graph.face_adjacency`, `graph.connected_components`, `graph.facets`, verified);
  - hole filling (`repair.fill_holes`, verified) for small gaps.
  - Registration (`registration.icp`) fails in this environment for lack of `rtree` (capability report). Multi-view registration is out of scope for STL input anyway.
- **OpenCascade (verified as available):**
  - analytic surfaces (`gp_*`, `Geom_*`) and sweeps (`Geom_SurfaceOfLinearExtrusion`, `Geom_SurfaceOfRevolution`);
  - free-form fitting (`GeomPlate_BuildPlateSurface` for scattered points, `GeomAPI_PointsToBSplineSurface` for gridded points);
  - edge computation (`GeomAPI_IntSS`, `IntAna_QuadQuadGeo`), which is ill-conditioned near tangency according to the capability report, matching the paper's warning;
  - B-rep assembly (`BRepBuilderAPI_MakeFace`, `BRepBuilderAPI_Sewing`, `BOPAlgo_MakerVolume`);
  - edge blends (`BRepFilletAPI_MakeFillet`);
  - validation (`BRepCheck_Analyzer`);
  - small-feature cleanup (`ShapeFix_FixSmallFace`, `ShapeUpgrade_UnifySameDomain`).
  - The setback and n-sided vertex blend constructions described on p. 12 are candidate OCCT behaviours (to be verified) and may need custom patches, e.g. `GeomFill_ConstrainedFilling` or `BRepOffsetAPI_MakeFilling` for n-sided holes.
- **Custom development:**
  - the segmentation control logic (hypothesis selection, growth and merging);
  - design-intent recovery (functional decomposition);
  - curve-network and arbitrary-topology free-form reconstruction (approaches 2 and 3);
  - vertex-consistency repair (the pyramid case);
  - confidence-gated constraint beautification.

## 12. Key cited references worth following

As printed in the reference list (pp. 13–14):

- 2 Besl, P J and Jain, R C 'Three dimensional object recognition' *ACM Computing Surveys* 17(1), 1985, 75–145. — the segmentation overview the paper recommends.
- 3 Besl, P J and Jain, R C 'Segmentation through variable-order surface fitting' *IEEE PAMI* 10(2), 1988, 167–192. — the classical face-based, bottom-up segmentation.
- 9 Eck, M and Hoppe, H 'Automatic reconstruction of B-spline surfaces of arbitrary topological type' *Computer Graphics (SIGGRAPH '96 Proceedings)* 30, 1996, 325–334. — representative arbitrary-topology free-form method.
- 18 Fitzgibbon, A W, Eggert D and Fisher, R B 'High-level CAD model acquisition from range images' *Computer-Aided Design* 29, 1997, 321–330. — segmentation plus adjacency recovery into a B-rep.
- 21 Guo, B 'Surface reconstruction: from points to splines' *Computer-Aided Design* 29, 1997, 269–277. — α-shape polyhedra then arbitrary-topology splines.
- 23 Higashi, M, Torihara, F, Takeuchi, N, Sata, T, Saitoh, T and Hosaka, M 'Face-based data structure and its application to robust geometric modeling' *Proc. 3rd Symposium on Solid Modeling and Applications* ed. C. Hoffmann and J. Rossignac, ACM Press, 1995, pp 235–246. — robustness of vertices where smooth or many edges meet.
- 25 Hoffmann, C M and Juan, R 'Erep, an editable, high-level representation for geometric design and analysis' *Geometric and Product Modelling* ed. P Wilson, M Wozny and M J Pratt, North Holland, 1993, pp 129–164. — editable high-level (design-intent) representation, cited for constraints.
- 26 Hoover, A, Goldgof, D and Bowyer, K W 'Extracting a valid boundary representation from a segmented range image' *IEEE PAMI*, 17(9), 1995, 920–924. — building valid B-reps from segmentations.
- 28 Hoschek, J and Lasser, D *Fundamentals of Computer Aided Geometric Design* A.K. Peters, 1993. — parametrisation, least-squares fitting, fairing and blending background.
- 33 Leonardis, A, Gupta, A and Bajcsy, R 'Segmentation of range images as the search for geometric parametric models' *International Journal of Computer Vision* 14, 1995, 253–277. — parallel hypotheses with optimisation-based selection.
- 34 Ma, W and Kruth, J P 'Parametrization of randomly measured points for least squares fitting of B-spline curves and surfaces' *Computer-Aided Design* 27(9), 1995, 663–675. — parametrising scattered points for B-spline fitting.
- 50 Sapidis, N S and Besl, P J 'Direct construction of polynomial surfaces from dense range images through region growing' *ACM Trans. on Graphics* 14(2), 1995, 171–200. — region growing state of the art.
- 58 Várady, T and Rockwood, A P 'Vertex blending based on the setback split' *Mathematical Methods for Curves and Surfaces* ed. M Daehlen, T Lyche and L L Schumaker, Vanderbilt University Press, 1995, pp 527–542. — setback vertex blends.
- 60 Vida, J, Martin, R R and Várady, T 'A survey of blending methods that use parametric surfaces' *Computer-Aided Design* 26(5), 1994, 341–365. — blend taxonomy for the secondary-geometry layer.

## 13. Open questions and items needing verification

The open problems the authors state are collected below with locators, since they are the paper's main deliverable for ReShape.

**Open problems stated by the authors**

| # | Problem | Locator |
|---|---|---|
| 1 | A fully automatic method to build a complete, consistent CAD model is still a goal; the intelligent 3D scanner is a long way off | pp. 1–2 |
| 2 | Methods validated only on simulated data are suspect | p. 2 |
| 3 | Nine practical acquisition problems (calibration, accuracy, accessibility, occlusion, fixturing, multiple views, noise and incomplete data, statistical distribution of parts, surface finish); the ideal scanner does not exist | p. 4 |
| 4 | Whether, and when, to filter noise, given that filtering destroys sharp edges | p. 4 |
| 5 | Restoring missing data and reconstructing whole surfaces from visible parts | p. 4 |
| 6 | Dependence on a priori global characterization and thresholds; adaptive tolerance adjustment as a desirable capability | pp. 5–6 |
| 7 | Segmentation and fitting as a chicken-and-egg problem; the specific bottom-up and top-down problems (Sec. 8.3) | pp. 7–8 |
| 8 | Avoiding the representation of a complex free-form surface as many small planar or quadric pieces | p. 8 |
| 9 | Free-form segmentation: finding internal boundaries that are representable by single patches | p. 8 |
| 10 | Discovering functional elements (design intent) without user interaction or CAD history; fitting complete surfaces to partial data; continuity along trimming curves | p. 10 |
| 11 | Parametrisation of measured points; distance-only fitting versus energy-based fairing (expensive); missing or uneven data | p. 10 |
| 12 | View planning, registration, coverage of concave parts, and the choice of merge level | pp. 10–11 |
| 13 | Building consistent B-reps from untidy elements; edges where intersection is impossible or inappropriate; unstable vertices (smooth or more than three edges) | p. 11 |
| 14 | Generating fair smooth segmenting curves inside free-form regions; curve fairing techniques need extension | p. 12 |
| 15 | Where and how to beautify (constraints versus intentional draft angles); needs higher-level information, user interaction or AI | p. 12 |
| 16 | Conclusion list of key research areas: data capture and calibration, coping with noise, merging views, coping with gaps, reliable segmentation, fair surface fitting, recognising natural or human-intended structure, ensuring consistent models | p. 12 |

The paper also characterises the state of the art (p. 12). Active stereo laser scanners had recently become commercially available, and the authors compare the field to the early days of computer graphics displays: hardware exists, software lags. Commercial systems offered simple point processing and interactively assisted single-surface fitting, and complete B-reps were possible only for very simple objects or polyhedral approximations (Skifstad [53]).

**Items needing verification (reviewer)**

1. The PII on p. 1 is printed with an apparent extra character (`S50010` instead of `S0010`). The DOI 10.1016/S0010-4485(96)00054-1 comes from Crossref via the assignment, not from this PDF.
2. The text says several cited papers appear in the same special issue ([18], [21], [37], [47], [59]; pp. 3, 5, 7). The special issue itself is not identified in the PDF beyond CAD 29(4).
3. Reference 61 prints both a conference year (1987) and a journal-style volume 60(6), 1987, 669–680, which matches Reference 63's volume and pages. It may be a typesetting error in the original; transcribed as printed if used.
