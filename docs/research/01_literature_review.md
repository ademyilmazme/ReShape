# 01 — Literature review

This document reports what was reviewed, how, and what the literature as a whole
says. The per-paper detail is in [papers/](papers/) (one review per local paper) and
in [literature_notes/](literature_notes/) (one note per research topic for the
additional literature). The mathematics is collected in
[02_mathematical_foundations.md](02_mathematical_foundations.md).

## 1. Method

### 1.1 Local collection

The project's `references/Papers/` folder holds 14 papers (`references/` is
local only and never committed). Each paper was read in full by a reviewer working
from the rendered PDF pages. Equations and tables were re-rendered at 300–600 dpi,
because the PDF text layer garbles mathematics. Each review follows one template:
bibliographic record, problem, method, mathematics with the paper's equation
numbers, inputs and outputs, algorithm, complexity, reported accuracy, experiments,
limitations (stated by the authors, then observed by the reviewer), relevance to
ReShape, feasibility with the ReShape stack, references to follow, and open
questions.

Rules applied in every review:

- every statement about a paper carries a locator (section, equation, figure, table,
  page);
- the paper's statements are kept apart from the reviewer's interpretation, which is
  labelled;
- derivations not printed in a paper are labelled "reviewer derivation" and were
  checked numerically;
- no numbers, citations or DOIs were taken from memory.

### 1.2 Verification of the reviews

1. **Bibliographic records** of all 14 papers were confirmed against Crossref
   (volume, issue, pages, DOI); see [16_bibliography.md](16_bibliography.md).
2. **Independent second reading.** Every paper was read twice, by two different
   reviewers working independently. The second set of reviews is the one in
   [papers/](papers/); the first was used only for comparison. An automated
   comparison listed every number in a review that appears neither in the PDF text
   layer nor in the other reading. Each flagged number was traced by hand: all were
   labelled reviewer arithmetic, chart readings marked "≈", section numbers, or table
   values that exist in the PDF.
3. **Spot checks against the PDF text** of headline numbers and of every
   inconsistency the reviewers reported (Section 5).
4. **Numerical verification** of the fitting formulas of P07
   (`support/check_fitting_formulas.py`, all checks pass, including the lemon torus
   sheet and the torus-to-cone limit).

### 1.3 Additional literature

Eight research tasks searched the wider literature by topic (preprocessing and
segmentation; recognition, fitting and constraints; freeform reconstruction; B-Rep
topology; parametric features; deformed geometry; machine learning, benchmarks and
metrics; industrial tools, open source and dissertations). They used Crossref,
OpenAlex, Semantic Scholar, arXiv and publisher and author pages, followed citation
chains from the local papers, recorded the access level actually achieved for every
publication (full text, partial, abstract, metadata only), and listed papers that
could not be read in full as acquisition requests
([15_additional_papers_required.md](15_additional_papers_required.md)). Their notes
are in [literature_notes/](literature_notes/); Section 6 summarises them.

## 2. Coverage matrix

### 2.1 Local papers

| ID | Citation key | Paper | Pages read | Status | Review |
|---|---|---|---|---|---|
| P01 | Beniere2013 | Bénière et al., A comprehensive process of reverse engineering from 3D meshes to CAD models, CAD 45(11), 2013 | 12/12 | fully reviewed | [P01](papers/P01_beniere2013.md) |
| P02 | Zhao2024 | Zhao, A novel computational paradigm for reconstructing solid CAD features from a segmented manifold triangular mesh, Appl. Sci. 14, 2024 | 22/22 | fully reviewed | [P02](papers/P02_zhao2024.md) |
| P03 | Benko2001 | Benkő, Martin, Várady, Algorithms for reverse engineering boundary representation models, CAD 33(11), 2001 | 21/21 | fully reviewed | [P03](papers/P03_benko2001.md) |
| P04 | Varady1997 | Várady, Martin, Cox, Reverse engineering of geometric models — an introduction, CAD 29(4), 1997 | 14/14 | fully reviewed | [P04](papers/P04_varady1997.md) |
| P05 | Schnabel2007 | Schnabel, Wahl, Klein, Efficient RANSAC for point-cloud shape detection, CGF 26(2), 2007 | 12/12 | fully reviewed (preprint version) | [P05](papers/P05_schnabel2007.md) |
| P06 | Attene2006 | Attene, Falcidieno, Spagnuolo, Hierarchical mesh segmentation based on fitting primitives, Vis. Comput. 22(3), 2006 | 13/13 | fully reviewed | [P06](papers/P06_attene2006.md) |
| P07 | Lukacs1998 | Lukács, Martin, Marshall, Faithful least-squares fitting of spheres, cylinders, cones and tori for reliable segmentation, ECCV'98, LNCS 1406 | 17/17 | fully reviewed | [P07](papers/P07_lukacs1998.md) |
| P08 | Li2011 | Li et al., GlobFit: consistently fitting primitives by discovering global relations, ACM TOG 30(4), 2011 | 12/12 | fully reviewed | [P08](papers/P08_li2011_globfit.md) |
| P09 | Benko2002 | Benkő, Kós, Várady, Andor, Martin, Constrained fitting in reverse engineering, CAGD 19(3), 2002 | 32/32 | fully reviewed | [P09](papers/P09_benko2002.md) |
| P10 | Eck1996 | Eck, Hoppe, Automatic reconstruction of B-spline surfaces of arbitrary topological type, SIGGRAPH '96 | 10/10 | fully reviewed | [P10](papers/P10_eck1996.md) |
| P11 | Liu2024 | Liu, Obukhov, Wegner, Schindler, Point2CAD: reverse engineering CAD models from 3D point clouds, CVPR 2024 | 10/10 | fully reviewed (supplement not available locally) | [P11](papers/P11_liu2024_point2cad.md) |
| P12 | Lin2025 | Lin et al., A survey on deep learning in 3D CAD reconstruction, Appl. Sci. 15, 2025 | 25/25 | fully reviewed | [P12](papers/P12_lin2025_survey.md) |
| P13 | Koch2019 | Koch et al., ABC: a big CAD model dataset for geometric deep learning, CVPR 2019 | 11/11 | fully reviewed (supplement not available locally) | [P13](papers/P13_koch2019_abc.md) |
| P14 | Willis2021 | Willis et al., Fusion 360 Gallery, ACM TOG 40(4), 2021 | 24/24 | fully reviewed (arXiv v2) | [P14](papers/P14_willis2021_fusion360.md) |

All 14 local papers: 235 pages, all fully read. None was inaccessible. Two papers
defer material to supplements that are not in the local PDFs (P11, P13); those items
are listed as acquisition requests.

### 2.1b Supplementary papers (Phase 1B, `references/Papers2/`)

Acquired after Phase 1 from the Critical list of [15](15_additional_papers_required.md);
identities checked against title, authors, year and DOI. Reviews follow the same template
plus a section 14 on their impact on the Phase 1 findings.

| ID | Citation key | Paper | Pages read | Status | Review |
|---|---|---|---|---|---|
| P15 | DiAngelo2010 | Di Angelo, Di Stefano, C1 continuities detection in triangular meshes, CAD 42(9), 2010 | 12/12 | fully reviewed | [P15](papers/P15_diangelo2010.md) |
| P16 | Langbein2004 | Langbein, Marshall, Martin, Choosing consistent constraints for beautification of reverse engineered geometric models, CAD 36(3), 2004 | 34/34 | fully reviewed (author manuscript) | [P16](papers/P16_langbein2004.md) |
| P17 | Kovacs2015 | Kovács, Várady, Salvi, Applying geometric constraints for perfecting CAD models in reverse engineering, Graph. Models 82, 2015 | 14/14 | fully reviewed | [P17](papers/P17_kovacs2015.md) |
| P18 | Varady2007 | Várady, Facello, Terék, Automatic extraction of surface structures in digital shape reconstruction, CAD 39(5), 2007 | 10/10 | fully reviewed | [P18](papers/P18_varady2007.md) |
| P19 | Kos2000 | Kós, Martin, Várady, Methods to recover constant radius rolling ball blends in reverse engineering, CAGD 17(2), 2000 | 34/34 | fully reviewed | [P19](papers/P19_kos2000.md) |
| P20 | Marshall2001 | Marshall, Lukács, Martin, Robust segmentation of primitives from range data in the presence of geometric degeneracy, IEEE TPAMI 23(3), 2001 | 11/11 | fully reviewed | [P20](papers/P20_marshall2001.md) |
| P21 | BenkoVarady2004 | Benkő, Várady, Segmentation methods for smooth point regions of conventional engineering objects, CAD 36(6), 2004 | 13/13 | fully reviewed | [P21](papers/P21_benkovarady2004.md) |
| P22 | Shen2025Mesh2Brep | Shen, Zhao, Yan, Wang, Mesh2Brep: B-Rep reconstruction via robust primitive fitting and intersection-aware constraints, IEEE TVCG 31(10), 2025 | 16/16 | fully reviewed (supplement not available) | [P22](papers/P22_shen2025_mesh2brep.md) |
| P23 | LeDuan2017 | Le, Duan, A primitive-based 3D segmentation algorithm for mechanical CAD models, CAGD 52–53, 2017 | 17/17 | fully reviewed (accepted manuscript) | [P23](papers/P23_leduan2017.md) |
| P24 | Baumgartner2020 | Baumgärtner, On the grid-based shape optimization of structures with internal flow and the feedback of shape changes into a CAD model, PhD thesis, TU München, 2020 | relevant chapters (1, 4, 5, App. A.2) in full; Ch. 2–3 scanned | partially reviewed (irrelevant chapters scanned) | [P24](papers/P24_baumgartner2020.md) |
| P25 | Gaun2014 | Gaun, Bestle, Huppertz, Hot-to-cold CAD geometry transformation of aero engine parts based on B-spline morphing, ASME Turbo Expo 2014, GT2014-26683 | 12/12 | fully reviewed | [P25](papers/P25_gaun2014.md) |

### 2.2 Additional publications

Summarised in Section 6; the per-publication records with access levels are in the
literature notes and in [16_bibliography.md](16_bibliography.md).

## 3. Summary of the local papers

Each summary gives the contribution, the evidence and its weight, and the use for
ReShape. Details, equations and locators are in the review.

### P04 — Várady, Martin, Cox 1997: the reference framework

A survey that defines the reverse-engineering process as four overlapping, iterative
phases: data capture, preprocessing, segmentation and surface fitting, and CAD model
creation. It classifies surfaces into a hierarchy of *primary* surfaces (planes;
natural quadrics; tori; extrusions and revolutions; freeform) and *connecting*
surfaces (edge and vertex blends), recommends testing simpler types first, and
prefers region-based (face-based) segmentation over edge-based segmentation. It
contrasts four ways of handling freeform areas, from recovering the original design
surfaces to fitting one large surface or deriving patches from the mesh, and it warns
that "beautification" can be wrong: an angle near 90° may be a deliberate draft. It
lists 16 open problems; most remain open (review Sec. 13).

**Use for ReShape:** the vocabulary and the stage structure of the methodology; the
explicit warning against unconditional regularisation.

### P03 — Benkő, Martin, Várady 2001: an analytic B-Rep pipeline

The most complete published blueprint for turning measured data of conventional
engineering parts into a solid B-Rep with analytic faces, swept faces and blends.
Key elements: direct segmentation (remove triangles near sharp edges and small
blends, so that the object falls apart into regions); hypothesis tests in a fixed
order (plane or sphere, then extrusion with cylinder or line-arc or freeform profile,
then cone, then revolution with torus or line-arc or freeform profile, then splitting
of mixed regions); sweep directions and axes from normals (eigenproblem, Plücker
line geometry); profiles as tangent line-arc chains fitted simultaneously under
tangency constraints; "fattening" to reassign removed triangles and read edges and
vertices off region boundaries; **sharp edges by surface intersection, smooth edges
from constrained fitting or profile vertices**; blends added last by the solid modeller
with an estimated radius.

**Evidence:** one synthetic object (100 × 50 × 40, noise σ = 0.05): axis error about
0.17°, translational direction about 1.4°, profile arc radii off by up to 7.8 %.
One real part shown qualitatively. **No threshold values, acceptance tests or run
times are published**; they are in cited technical reports.

**Use for ReShape:** the backbone of the analytic pipeline and of the swept-feature
recovery.

### P01 — Bénière et al. 2013: a mesh-to-B-Rep pipeline with OpenCascade

Starts from a triangle mesh, exactly ReShape's input, and produces a B-Rep with
OpenCascade. A dihedral-angle pre-segmentation (essential on sparse CAD meshes),
curvature-based classification into plane, sphere, cylinder and cone, region growing
with distance-based extension, an adjacency graph from shared vertices, surface
intersections computed with OpenCascade and validated against the mesh, junctions
where three pairwise-adjacent primitives meet, and greedy closed-wire assembly.

**Evidence:** four sparse CAD meshes (up to 78 primitives; maximum deviation
0.275 mm, attributed to discretisation), run times 1 s to 1 min 32 s. **Tori,
fillets and freeform surfaces are not handled, and no threshold values are
printed**, so the method is not reproducible as published.

**Use for ReShape:** confirms that the analytic route works on real CAD
tessellations with the same kernel; its wire assembly from validated intersections
is a candidate for topology construction.

### P07 — Lukács, Martin, Marshall 1998: faithful fitting

The mathematical core for fitting spheres, cylinders, cones and tori: a residual
with the same zero set and first derivatives as the Euclidean distance, in a
curvature-based, origin-relative parametrisation in which flatter surfaces are
interior limits, so fits degrade gracefully to simpler types. **Evidence is thin:**
the only quantitative statement is that five-digit synthetic data are fitted to four
digits; there is no noise study, no small-patch study and no torus experiment.
Derivatives and proofs are in an unpublished technical report (acquisition request).
The reviewer showed that Pratt's sphere fit is exactly the faithful sphere fit, and
the project verified all formulas numerically.

**Use for ReShape:** the residual functions of the analytic fitter.

### P09 — Benkő et al. 2002: constrained fitting

Simultaneous fitting of several objects under a prioritised, possibly redundant or
contradictory list of constraints (parallel, perpendicular, coaxial, concentric,
tangent, equal radius, and more). Constraints are linearised and eliminated row by
row in priority order; redundant rows are skipped, contradictory rows dropped and
reported. Separable residuals $S(\mathbf x)^TP(p)$ make the cost per iteration
independent of the number of points. Auxiliary objects (vertices, edge planes,
points with orientation) express constraints and yield smooth edges directly.
**A constraint is accepted without any check of how much it worsens the fit**, and
fit residuals are not reported; some printed formulas appear to be wrong (review
Sec. 13).

**Use for ReShape:** the constrained refit under Design Intent and the source of
smooth edges.

### P08 — Li et al. 2011 (GlobFit): discovering and enforcing global relations

After RANSAC primitive detection, relations (parallel, orthogonal, equal angle,
coaxial, coplanar, equal radius and length) are detected with thresholds, conflicts
are resolved on relation graphs, and each stage solves a constrained nonlinear
problem (interior point). **The paper shows the price of regularisation itself:** on
a scanned part a real 0.1 mm difference was erased, and some entries converged to
equal but wrong lengths. It suggests representing shapes as deviations from regular
configurations.

**Use for ReShape:** relation detection and conflict resolution for Design Intent;
detection without enforcement as a diagnostic under the As-Is intent.

### P05 — Schnabel, Wahl, Klein 2007: Efficient RANSAC

Closed-form primitive candidates from points with normals for plane, sphere,
cylinder, cone and torus; localised sampling in an octree cell reduces the number of
candidates from proportional to $(N/n)^k$ to proportional to $N/n$; score = largest
connected component within a distance band and normal-deviation band; lazy score
evaluation; refit. Robust to heavy noise and outliers, but leaves freeform regions and
blends unexplained, uses only point count for model selection, and on meshes labels
triangles by barycentre, which gives jagged boundaries. The reviewer found two
internal inconsistencies (a point count and a timing).

**Use for ReShape:** the reference for robust primitive detection and its scoring;
the minimal-set constructions are useful initialisers. On clean meshes, connectivity
replaces random localisation.

### P06 — Attene, Falcidieno, Spagnuolo 2006: hierarchical fitting-based segmentation

Bottom-up clustering of mesh faces: repeatedly merge the adjacent pair whose union is
best fitted by a plane, sphere or cylinder (area-weighted $L^2$ error), building a
binary tree from which a segmentation at any level is extracted. Cylinder axes come
from an edge-based normal-variation tensor that is robust in small clusters.
About 8 s for 100,000 faces. The user must choose the level; only three primitive
types are implemented; the sphere fit is algebraic.

**Use for ReShape:** the most direct mesh-native segmentation-by-fitting scheme, and
the dual-graph merge framework that the recommended segmentation builds on.

### P10 — Eck, Hoppe 1996: freeform patch networks

Automatic $G^1$ B-spline patch networks over a mesh of arbitrary topology:
harmonic-map parametrisation over a base complex, triangle-pair matching into
quadrilaterals, Peters' $G^1$ construction so that fitting is a sparse linear
least-squares problem, thin-plate fairness with a small constant weight, four rounds of
fit and parameter correction, and tolerance-driven local refinement. Final maximum
errors 0.27–1.44 % of the object diameter. **Creases are not handled**, the patch
layout has no design meaning, and the appendix formulas are ambiguous as printed.

**Use for ReShape:** the fitting loop and the refinement strategy for freeform and
deformed regions, applied per smooth region after segmentation.

### P02 — Zhao 2024: swept features from a segmented mesh

Treats extrusion, revolution, sweep and loft as a sketch moved along a path; recovers
paths from section centroids, refines section orientation from the Gaussian image of
section normals, fits sketches with lines, arcs and B-splines, solves sketch
constraints with GeoSolver, and builds solids with pythonocc 7.7.0. **The
segmentation it depends on is not described**, there are no Boolean combinations,
feature ordering, timings or per-feature accuracy, and several printed equations look
wrong.

**Use for ReShape:** the sketch-plus-path feature representation and the section
orientation refinement; not usable as a complete method.

### P11 — Liu et al. 2024 (Point2CAD): learned segmentation, classical geometry

Only segmentation is learned (pretrained ParSeNet or HPNet). Per segment, plane,
sphere, cylinder, cone and an implicit neural freeform surface are all fitted and the
simplest with the lowest error is kept; surfaces are extended, intersected as meshes,
and clipped to form the topology. **Segmentation dominates the outcome**: with
ground-truth segmentation the surface F-score is 0.947 and the edge F-score 0.816
(loosest thresholds); with learned segmentation they fall to 0.78–0.79 and about 0.61.
Edges are polylines from mesh–mesh intersection, not an exact B-Rep, and the neural
freeform surface is not exchangeable as CAD. One table entry is internally
inconsistent.

**Use for ReShape:** independent support for the "fit all types, keep the simplest
adequate one" rule and for an extend-and-intersect topology stage, which ReShape would
perform exactly with OpenCascade.

### P12 — Lin et al. 2025: survey of deep learning for CAD reconstruction

Surveys learned CAD reconstruction by input and output representation. **No surveyed
method takes a triangle mesh as input**, none addresses deformed geometry or
engineering tolerances, all need large labelled datasets and GPU training, and the
field prefers sketch-extrude sequences because generating valid B-Reps is hard (in its
Table 7 only 62.9 % of BrepGen and 46.1 % of DeepCAD outputs are closed solids). Some
equations and attributions in the survey are wrong.

**Use for ReShape:** evidence for the classical choice; a catalogue of metrics.

### P13 — Koch et al. 2019: the ABC dataset

One million Onshape models with STEP B-Reps, Gmsh-generated triangle meshes, and
per-patch and per-curve labels (surface and curve types, triangle-to-patch maps, sharp
features), plus a normal-estimation benchmark in which normals from mesh connectivity
were near-exact and beat every learned method. The paper does not state the mesh file
format, meshing parameters, units or watertightness, and defers the label schema and
filtering criteria to a supplement.

**Use for ReShape:** ground truth for segmentation, primitive type recognition and
fitting accuracy, once the actual file contents are checked (benchmark phase).

### P14 — Willis et al. 2021: Fusion 360 Gallery

8,625 human sketch-and-extrude programs with constraints and dimensions, plus B-Rep
(.smt, .step) and per-face-triangulated .obj meshes (not manifold). Because several
valid programs produce the same shape, evaluation is geometric (IoU = 1) plus
conciseness, not sequence matching. The best method recovers 67.5 % of designs
exactly, **using the exact B-Rep as input, not a mesh**. Fillets and chamfers were
suppressed; revolves, freeform surfaces and deformation are absent.

**Use for ReShape:** ground truth for sketch-extrude reconstruction and for sketch
constraint inference; it cannot validate other features or As-Is intent.

## 4. Cross-cutting findings from the local papers

**F1. The analytic pipeline is well established, but no published system is
complete or reproducible.** P04, P03 and P01 agree on the structure: segment, test
surface types from simple to complex, fit, build adjacency, compute edges and
vertices, assemble the B-Rep. But P01 omits tori, fillets and freeform faces; P03
proposes but does not implement freeform faces; and neither publishes thresholds.
ReShape must derive its own thresholds (Section 9 of
[02](02_mathematical_foundations.md)).

**F2. Segmentation is the bottleneck.** P11's ablation with ground-truth versus
learned segmentation is the clearest quantitative evidence (surface F-score 0.947
versus 0.78–0.79). P03 shapes its whole segmentation around later edge computation,
and P01 cannot find primitives on sparse meshes without pre-segmentation.

**F3. Fitting mathematics is mature; its validation is not.** P07 and P09 give
complete formulations, but neither reports a noise study or a small-patch study, and
P07 reports no torus experiment. Fillet strips with small angular extent are the
hardest and the least tested case.

**F4. Tangent edges cannot be computed by intersecting surfaces.** Stated by P03,
built into P09's auxiliary objects, and reproduced in OpenCascade by the project's
capability probe (a 1 µm change of a tangent plane gives 0, 1 or 2 intersection
curves).

**F5. Regularisation and As-Is reconstruction conflict.** P08 erased a real 0.1 mm
difference; P09 accepts constraints without bounding the residual increase; P04 warns
that near-regular values may be deliberate. None of the local papers addresses
deformed geometry at all.

**F6. Learned methods do not yet fit ReShape's requirements.** No learned method in
the survey takes meshes; validity rates of generated B-Reps are low (P12); Point2CAD
learns only the segmentation and still depends on it heavily (P11). ABC's own
benchmark found classical normals from mesh connectivity better than learned
estimators (P13).

**F7. Benchmarks exist for nominal geometry only.** ABC supports segmentation and
fitting validation; Fusion 360 Gallery supports sketch-extrude reconstruction. Neither
contains fillets as features (Fusion 360) or deformed geometry (both).

## 5. Inconsistencies found in the papers

| Paper | Inconsistency | Status |
|---|---|---|
| P05 | point count 341,587 (Fig. 2) vs 341,547 (text); the printed candidate counts match 341,587 | confirmed in the PDF text; reviewer arithmetic supports 341,587 |
| P05 | oil pump detection time 12.3 s (Fig. 4) vs 30.9 s (Table 1) | confirmed in the PDF text |
| P07 | claim that Pratt's sphere fit has terms that diverge as $k\to0$ | contradicted by reviewer derivation R2 under Pratt's normalisation |
| P09 | 18 vs 8 iteration steps for one example (text vs caption); possibly wrong cone and torus $S$ vectors and table entries | flagged by the reviewer; to be re-derived before use |
| P10 | squared norm in the definition of $d(\mathbf p,S)$; index ambiguities in the appendix | flagged; requires Peters 1994 |
| P11 | corner F-score 0.661 at θ = 0.02 with P = 0.704, R = 0.662 (harmonic mean 0.682); other rows consistent | confirmed in the PDF text; probably a typo |
| P12 | typos in Eqs. 1–7, misattributed references | flagged by the reviewer |
| P13 | printed pages 9601–9611 (CVF copy) vs 9593–9603 (Crossref) | Crossref pagination used in the bibliography |
| P14 | Fig. 26 caption swaps its two charts | flagged by the reviewer |
| P04 | identifier printed as S50010… instead of S0010… | Crossref DOI used |

## 6. Additional literature

### 6.1 Coverage

| Note | Topic | Verified records | FULL | PARTIAL | ABSTRACT | METADATA | Also read |
|---|---|---|---|---|---|---|---|
| [L1](literature_notes/L1_preprocessing_segmentation.md) | preprocessing, discrete differential geometry, segmentation | 69 | 7 | 13 | 5 | 44 | Gmsh, OpenCascade mesh, CGAL and trimesh documentation |
| [L2](literature_notes/L2_recognition_fitting_constraints.md) | recognition, fitting, robust estimation, constraints | 64 | 7 | 15 | 11 | 31 | |
| [L3](literature_notes/L3_freeform_reconstruction.md) | B-spline / NURBS reconstruction | 61 | 3 | 11 | 15 | 32 | OpenCascade 8.0.2 approximation documentation |
| [L4](literature_notes/L4_brep_topology.md) | B-Rep topology | 53 | 6 | 5 | 20 | 22 | OpenCascade guides and class references, CGAL manual pages |
| [L5](literature_notes/L5_parametric_features.md) | parametric features and design history | 73 | 8 | 10 | 18 | 37 | OpenCascade defeaturing guide, STEP and MBx-IF material |
| [L6](literature_notes/L6_deformed_geometry.md) | deformed geometry | 66 | 7 | 5 | 12 | 42 | 11 vendor documentation pages |
| [L7](literature_notes/L7_ml_benchmarks_metrics.md) | machine learning, benchmarks, metrics | 48 | 15 | 6 | 18 | 9 | standards catalogue pages, CAx-IF practice v4.2 |
| [L8](literature_notes/L8_industry_opensource.md) | industry, open source, dissertations, exchange | 30 | 0 | 11 | 4 | 15 | 13 documentation sources, licence files of ~30 projects |
| **total** | | **464** (with overlap between notes) | **53** | **76** | **103** | **232** | |

Counts are as tallied by each note (the L2 split by access level is approximate).
FULL means the full text was read (for arXiv papers via HTML extraction); PARTIAL means
named sections were read; ABSTRACT and METADATA records are cited only for what those levels
support, and are marked so where used. Publications that could not be read in full and
matter for a decision are listed in [15](15_additional_papers_required.md): 12 Critical
and 28 High. Publisher sites (ScienceDirect, ACM DL, IEEE Xplore, Springer) and several
institutional repositories refused automated access; no paywall or bot protection was
circumvented.

### 6.2 What the wider literature adds

**Preprocessing and segmentation (L1).** The curvature literature targets dense isotropic
meshes; on CAD tessellations pointwise curvature has no convergence guarantee
[Hildebrandt2006] and per-vertex estimators fail on strips and needles, while facet normals,
dihedral angles and region-level fits remain exact. Published dihedral thresholds (30–55°)
cannot separate coarse-smooth from shallow-sharp edges; repair operations other than
welding, adjacency, orientation and flagging destroy information on CAD input
[Campen2012]. The CAD-specific methods converge on sharp-edge partition, fit-driven
segmentation and merging by fit error [Lavoue2005; WuKobbelt2005; Yan2012]. No benchmark of
CAD-face segmentation on tessellations exists.

**Recognition, fitting, constraints (L2).** Second-order bias analysis ranks circle fits
(geometric $\sigma^2/2R$, Taubin $\sigma^2/R$, Pratt $2\sigma^2/R$, Hyper 0)
[AlSharadqahChernov2009]; general quadric fits lose the surface type, so type-specific fits
are required [AndrewsSequin2014]; line-element analysis classifies surface types and
separates cones from cylinders [Hofer2005]; lowest-residual type selection is biased for
nested families and information criteria exist but are untested on meshes [Kanatani2004];
beautification recovers major regularities robustly and minor ones unreliably
[Langbein2004SMI]; no study measures how constraint enforcement distorts deformed parts.

**Freeform (L3).** OpenCascade has no scattered-data least-squares surface fitter with
parameter correction; squared-distance fitting converges faster than point-distance
correction [Wang2006]; THB-spline fitting saves about 70 % of the degrees of freedom at equal
tolerance but must be converted to tensor-product patches for OpenCascade and STEP
[Giannelli2023]; no smoothing-weight rule exists for noise-free faceted data.

**B-Rep topology (L4).** Every working pipeline takes topology from the region adjacency
graph and uses intersection only for sharp edges, choosing the branch with the mesh
[Varady2008; Beniere2013; Benko2001]; cell-complex methods are valid by construction but
planar-only or dependent on every surface; ComplexGen's consistency identities can be
reused without learning [Guo2022]; no learned method reports a kernel-validity rate.

**Parametric features (L5).** Zone-graph search recovers exact sketch-extrude histories from a
B-Rep, with a hand-written heuristic as good as the trained network [Xu2021]; OpenCascade's
defeaturing removes blends but detects nothing; B-Rep-native symmetry with validity
intervals suits plane-dominated parts [Li2010]; learned sequence generators drop to 68–74 %
IoU on real scans and support no revolve or fillet; STEP construction history is not
exchanged in practice, so feature trees are delivered by replay through native APIs.

**Deformed geometry (L6).** The dedicated literature is small; with nominal CAD available the
task is shape modification under fixed topology [Hube2023; Louhichi2015]; four method
families exist, none compared on common data; moving control points with a non-affine
field does not move the surface and opens gaps; no automatic analytic-versus-freeform rule,
no S1 accuracy and no edge-gap statistics are published; FEA vendors export faceted or
mesh-based deformed bodies.

**Machine learning, benchmarks, metrics (L7).** Classical baselines in learned-method papers
were untuned, structurally limited or copied between papers; in SHREC 2022 learned type
classification was strongest but least-squares fitting remained more accurate than
regression [Romanengo2022SHREC]; no learned method is evaluated on CAD tessellations, FEA
meshes or deformed geometry; Chamfer distances are reported incompatibly across papers;
engineering thresholds come from CAx-IF validation practice; SimJEB offers FE meshes with
displacement fields and STEP ground truth [Whalen2021SimJEB].

**Industry and open source (L8).** Commercial tools split reconstruction into automatic
surfacing and user-guided feature modelling, with no claim of automatic constrained
feature trees; Louhichi's thesis is the most relevant prior work on deformed FE geometry;
several licences are contradictory or restrictive (Point2CAD, SolveSpace binding, Schnabel's
code); `rtree` and `planegcs` are low-risk candidate dependencies.

### 6.3 Consolidated conclusions

1. A classical, deterministic pipeline built on the stack is supported by the evidence for
   ReShape's main inputs; machine learning is deferred ([10 §1](10_algorithm_comparison.md)).
2. Segmentation is the decisive stage, and the least benchmarked for CAD tessellations.
3. Tangent edges, narrow fillets and near-degenerate surface types are the hardest
   geometric cases in every source.
4. Deformed-geometry reconstruction is under-researched; ReShape's S1–S3 approach combines
   the published families with its own tolerance analysis and needs its own benchmark.
5. Feature trees are delivered as verified, replayable scripts, not through STEP.
