# 15 — Additional papers required

Prioritised acquisition list. The DOIs of all **Critical** entries were confirmed against
Crossref on 2026-12-14. Other entries were confirmed by the literature research tasks
unless marked "not confirmed". The literature notes hold full records and further
lower-priority items; this list merges them (duplicates across topics are listed once).

Priorities:

- **Critical**: a provisional algorithmic decision depends on it; the decision is not
  final until the paper is read.
- **High**: fills a documented gap in a recommended method.
- **Medium / Low**: background, alternatives, or confirmation of secondary claims.

Placing a PDF in `references/Papers/` (or `references/Papers2/`) is enough; it will be
reviewed with the same template as the existing papers.

## 0. Status after Phase 1B (2026-12-15)

Eleven of the twelve Critical items were obtained (`references/Papers2/`, identities
checked against title, authors, year and DOI) and reviewed. Findings are integrated in
[17](17_supplementary_review_and_scientific_audit.md).

| # | Item | Status | Review |
|---|---|---|---|
| C1 | Di Angelo & Di Stefano 2010 | obtained, fully reviewed | [P15](papers/P15_diangelo2010.md) |
| C2 | Langbein, Marshall, Martin 2004 | obtained (author manuscript), fully reviewed | [P16](papers/P16_langbein2004.md) |
| C3 | Kovács, Várady, Salvi 2015 | obtained, fully reviewed | [P17](papers/P17_kovacs2015.md) |
| C4 | Várady, Facello, Terék 2007 | obtained, fully reviewed | [P18](papers/P18_varady2007.md) |
| C5 | Kós, Martin, Várady 2000 | obtained, fully reviewed | [P19](papers/P19_kos2000.md) |
| C6 | Marshall, Lukács, Martin 2001 | obtained, fully reviewed | [P20](papers/P20_marshall2001.md) |
| C7 | Benkő & Várady 2004 | obtained, fully reviewed | [P21](papers/P21_benkovarady2004.md) |
| C8 | Shen et al. 2025 (Mesh2Brep) | obtained, fully reviewed (supplement not available) | [P22](papers/P22_shen2025_mesh2brep.md) |
| C9 | Le & Duan 2017 | obtained (accepted manuscript), fully reviewed | [P23](papers/P23_leduan2017.md) |
| C10 | Gaun, Bestle, Huppertz 2014 | obtained, fully reviewed | [P25](papers/P25_gaun2014.md) |
| C11 | Baumgärtner 2020 (thesis) | obtained; relevant chapters read in full (Ch. 1, 4, 5, App. A.2), Ch. 2–3 scanned | [P24](papers/P24_baumgartner2020.md) |
| C12 | ISO 10360-6:2001 | **still missing** (purchase from ISO) | — |

New requests from Phase 1B (none is Critical):

| Priority | Item | DOI | Why |
|---|---|---|---|
| High | Jiao, X.; Bayyana, N. R. "Identification of C1 and C2 discontinuities for surface meshes in CAD". *Computer-Aided Design* 40(2):160–175, 2008 | 10.1016/j.cad.2007.10.005 (Crossref-confirmed by the P15 reviewer) | designed for CAD meshes: labels edges and vertices with angle defect, turning angles and dihedral angle; the closest published relative of ReShape's tessellation-aware edge classifier (Q1); not in the Phase 1 notes |
| Medium | Yi, B.; Liu, Z.; Tan, J.; Cheng, F.; Duan, G.; Liu, L. "Shape recognition of CAD models via iterative slippage analysis". *Computer-Aided Design* 55:13–25, 2014 | 10.1016/j.cad.2014.04.008 (Crossref-confirmed by the P23 reviewer) | slippage analysis on CAD models, cited by Le & Duan; candidate baseline for Q5 |
| High | Supplementary material of Mesh2Brep [Shen2025Mesh2Brep] | — (IEEE TVCG supplement) | primitive parametrisations and SVD fitting formulas are deferred to it; needed to reproduce the method as a baseline |
| Medium | Brujic, D.; Ristic, M.; Ainsworth, I. "Measurement-based modification of NURBS surfaces". *Computer-Aided Design* 34(3):173–183, 2002 | 10.1016/s0010-4485(01)00060-4 (Crossref-confirmed by the P24 reviewer) | origin of the control-point and distance regularisation terms used by Baumgärtner for the S3 refit; bears on Q15 |
| Low | Yang, H.; Wang, W.; Sun, J. "Control point adjustment for B-spline curve approximation". *Computer-Aided Design* 36(7):639–652, 2004 | 10.1016/s0010-4485(03)00140-4 (Crossref-confirmed by the P25 reviewer) | source of the derivative simplification in Gaun 2014 Eq. (72), which the reviewer checked independently; optional |
| Low | Edelsbrunner, Letscher, Zomorodian 2002 and Edelsbrunner et al. 2003 (persistence, Morse–Smale complexes), as cited by Várady 2007 | not confirmed | only if the persistence-based fallback segmentation for As-Is meshes (P18) is pursued |

The literature search was not repeated. Pottmann & Randrup 1998, requested again by the
P20/P21 reviewer for axis estimation, is already H9 below. The new reviews revealed no gap
that requires a further Critical publication; the remaining Critical gaps are experimental (see
[17 §6](17_supplementary_review_and_scientific_audit.md)).

## 1. Critical

| # | Paper | DOI and links | Why it matters | Problem | Decision affected |
|---|---|---|---|---|---|
| C1 | Di Angelo, L.; Di Stefano, P. "C1 continuities detection in triangular meshes". *Computer-Aided Design* 42(9):828–839, 2010 | [10.1016/j.cad.2010.05.005](https://doi.org/10.1016/j.cad.2010.05.005) | the only paper found that targets separating tangent ($C^1$) from sharp ($C^0$) transitions on triangle meshes | sharp-edge detection on coarse tessellations | tessellation-aware edge classifier ([03 §7](03_mesh_preprocessing.md)) |
| C2 | Langbein, F. C.; Marshall, A. D.; Martin, R. R. "Choosing consistent constraints for beautification of reverse engineered geometric models". *Computer-Aided Design* 36(3):261–278, 2004 | [10.1016/s0010-4485(03)00108-8](https://doi.org/10.1016/s0010-4485(03)00108-8); author version on Cardiff ORCA: https://orca.cardiff.ac.uk/id/eprint/1849/ (blocked to automated fetch; a browser download should work) | priority function and solvability test for automatic constraint selection | constraint detection and selection | constraint policy ([05 §5](05_surface_fitting.md)) |
| C3 | Kovács, I.; Várady, T.; Salvi, P. "Applying geometric constraints for perfecting CAD models in reverse engineering". *Graphical Models* 82:44–57, 2015 | [10.1016/j.gmod.2015.06.002](https://doi.org/10.1016/j.gmod.2015.06.002); no open copy found | the most recent integrated constraint detection and enforcement system for mesh-based reverse engineering | constraints | constraint policy |
| C4 | Várady, T.; Facello, M. A.; Terék, Z. "Automatic extraction of surface structures in digital shape reconstruction". *Computer-Aided Design* 39(5):379–388, 2007 | [10.1016/j.cad.2007.02.011](https://doi.org/10.1016/j.cad.2007.02.011); no open copy found | separators, feature skeleton, contour classification, vertex blends: the most mature topology-first pipeline (requested by four research topics) | topology, blends, freeform structure | topology route ([07](07_brep_reconstruction.md)) |
| C5 | Kós, G.; Martin, R. R.; Várady, T. "Methods to recover constant radius rolling ball blends in reverse engineering". *Computer Aided Geometric Design* 17(2):127–160, 2000 | [10.1016/s0167-8396(99)00043-6](https://doi.org/10.1016/s0167-8396(99)00043-6); author version on Cardiff ORCA: https://orca.cardiff.ac.uk/id/eprint/13565/ (blocked to automated fetch) | fillet radius estimation (iterative spine, maximum ball) and blend contact curves | fillets, smooth edges | smooth-edge construction, blend features ([07](07_brep_reconstruction.md), [08](08_parametric_feature_reconstruction.md)) |
| C6 | Marshall, D.; Lukács, G.; Martin, R. "Robust segmentation of primitives from range data in the presence of geometric degeneracy". *IEEE TPAMI* 23(3):304–314, 2001 | [10.1109/34.910883](https://doi.org/10.1109/34.910883) | journal version of the faithful fitting method (P07) with degeneracy handling | analytic fitting near degeneracy | faithful parametrisation ([05](05_surface_fitting.md)) |
| C7 | Benkő, P.; Várady, T. "Segmentation methods for smooth point regions of conventional engineering objects". *Computer-Aided Design* 36(6):511–523, 2004 | [10.1016/s0010-4485(03)00159-3](https://doi.org/10.1016/s0010-4485(03)00159-3) | tests for extrusion and revolution regions and hypothesis ordering in smooth regions (requested by five research topics) | segmentation of smooth multiple regions | segmentation ([04](04_segmentation_and_recognition.md)) |
| C8 | Shen, Z.; Zhao, M.; Yan, D.-M.; Wang, W. "Mesh2Brep: B-Rep reconstruction via robust primitive fitting and intersection-aware constraints". *IEEE TVCG* 31(10):6661–6676, 2025 | [10.1109/TVCG.2025.3525844](https://doi.org/10.1109/TVCG.2025.3525844); no open copy found | recent mesh-input B-Rep reconstruction, the closest published system to ReShape's functionality (Phase 1B: its inputs are reconstructed or remeshed meshes, not CAD tessellations, P22) | whole pipeline | benchmark comparison and methodology check ([11](11_proposed_reconstruction_methodology.md)) |
| C9 | Le, T.; Duan, Y. "A primitive-based 3D segmentation algorithm for mechanical CAD models". *Computer Aided Geometric Design* 52–53:231–246, 2017 | [10.1016/j.cagd.2017.02.009](https://doi.org/10.1016/j.cagd.2017.02.009) | primitive segmentation of mechanical CAD meshes, reportedly compared with RANSAC and GlobFit (unverified) | segmentation | segmentation |
| C10 | Gaun, L.; Bestle, D.; Huppertz, A. "Hot-to-cold CAD geometry transformation of aero engine parts based on B-spline morphing". ASME Turbo Expo 2014, GT2014-26683 | [10.1115/gt2014-26683](https://doi.org/10.1115/gt2014-26683) | per-face least squares on control-point displacements with edge treatment; the basis of the recommended S3 method | deformed geometry (S3) | material-coordinate refit ([09](09_deformed_geometry_reconstruction.md)) |
| C11 | Baumgärtner, D. "On the grid-based shape optimization of structures with internal flow and the feedback of shape changes into a CAD model". PhD thesis, TU München, 2020 | DOI not confirmed; mediaTUM (bot-protected) | full treatment of isogeometric B-Rep mapping of FE shape changes to CAD | deformed geometry (S3) | S3 edge coupling ([09](09_deformed_geometry_reconstruction.md)) |
| C12 | ISO 10360-6:2001 (+ Cor 1:2007). "Geometrical product specifications — Acceptance and reverification tests for coordinate measuring machines — Part 6: Estimation of errors in computing Gaussian associated features" | https://www.iso.org/standard/28095.html (purchase) | reference data and accuracy criteria for testing least-squares fitting software | validation of fitting | validation protocol ([12](12_benchmark_and_validation_strategy.md)) |

## 2. High

| # | Paper | DOI | Why |
|---|---|---|---|
| H1 | Lukács, G.; Marshall, A. D.; Martin, R. R. "Geometric least-squares fitting of spheres, cylinders, cones and tori". RECCAD Deliverable Documents 2 and 3, GML 1997/5, Computer and Automation Research Institute, Budapest, 1997 | not confirmed | proofs, torus derivation, analytic Jacobians and the axis estimation that P07 omits |
| H2 | Várady, T.; Benkő, P.; Kós, G. "Reverse engineering regular objects: simple segmentation and surface fitting procedures". *Int. J. Shape Modeling* 4(3–4):127–141, 1998 | [10.1142/s0218654398000106](https://doi.org/10.1142/s0218654398000106) (confirmed 2026-12-14) | the thresholds and acceptance tests that P03 does not print |
| H3 | Ke, Y.; Zhu, W.; Liu, F.; Shi, X. "Constrained fitting for 2D profile-based reverse modeling". *Computer-Aided Design* 38(2):101–114, 2006 | [10.1016/j.cad.2005.07.004](https://doi.org/10.1016/j.cad.2005.07.004) (confirmed) | constrained sketch profiles for extrude and revolve features |
| H4 | Venkataraman, S.; Sohoni, M.; Rajadhyaksha, R. "Removal of blends from boundary representation models". ACM SMA 2002, pp. 83–94 | [10.1145/566282.566297](https://doi.org/10.1145/566282.566297) (confirmed) | blend networks, the first step of feature recognition |
| H5 | Weiss, V.; Andor, L.; Renner, G.; Várady, T. "Advanced surface fitting techniques". *CAGD* 19(1):19–42, 2002 | 10.1016/S0167-8396(01)00086-3 | industrial freeform fitting with constraints |
| H6 | Kiss, G.; Giannelli, C.; Zore, U.; Jüttler, B.; Großmann, D.; Barner, J. "Adaptive CAD model (re-)construction with THB-splines". *Graphical Models* 76(5):273–288, 2014 | 10.1016/j.gmod.2014.03.017 | adaptive local refinement for freeform and deformed faces |
| H7 | Bo, P.; Ling, R.; Wang, W. "A revisit to fitting parametric surfaces to point clouds". *Computers & Graphics* 36(5):534–540, 2012 | 10.1016/j.cag.2012.03.036 | PD/TD/SD comparison for surfaces (curve evidence only so far) |
| H8 | Ahn, S. J. *Least Squares Orthogonal Distance Fitting of Curves and Surfaces in Space*. LNCS 3151, Springer, 2004; and Ahn, Rauh, Cho, Warnecke, *IEEE TPAMI* 24(5):620–638, 2002 | 10.1007/b104017; 10.1109/34.1000237 | general orthogonal distance fitting and parameter grouping |
| H9 | Pottmann, H.; Randrup, T. "Rotational and helical surface approximation for reverse engineering". *Computing* 60(4):307–322, 1998 | 10.1007/bf02684378 | original line-geometry axis estimation and profile computation |
| H10 | Louhichi, B.; Abenhaim, G. N.; Tahan, A. S. "CAD/CAE integration: updating the CAD model after a FEM analysis". *Int. J. Adv. Manuf. Technol.* 76:391–400, 2015 | 10.1007/s00170-014-6248-y | lattice refit method and its accuracy (read partly in L6) |
| H11 | Ben Makhlouf, A.; Louhichi, B.; Mahjoub, M. A.; Deneux, D. "Reconstruction of a CAD model from the deformed mesh using B-spline surfaces". *Int. J. Computer Integrated Manufacturing*, 2019 | 10.1080/0951192X.2019.1599442 | the only published S1-type reconstruction method found |
| H12 | Liu, Shen, Zhang, Holland, Li, Krishnamurthy. "Topology preserving fitting of trimmed NURBS CAD model to deformed solids". SSRN preprint 2024; IISE Annual Conference 2025 | 10.2139/ssrn.4993462 | consistent trims under deformation |
| H13 | Huang, J.; Menq, C.-H. "Automatic CAD model reconstruction from multiple point clouds for reverse engineering". *JCISE* 2(3):160–170, 2002 | 10.1115/1.1529210 | automated manifold-topology extraction |
| H14 | Marinov, M. et al. "Generative design conversion to editable and watertight boundary representation". *Computer-Aided Design* 115:194–205, 2019 | 10.1016/j.cad.2019.05.016 | joining fitted freeform faces watertightly to existing faces |
| H15 | Patrikalakis, N. M.; Maekawa, T. *Shape Interrogation for Computer Aided Design and Manufacturing*, ch. 5–6. Springer, 2002 | 10.1007/978-3-642-04074-0 | surface intersection, tangential intersections |
| H16 | Jackson, D. J. "Boundary representation modelling with local tolerances". ACM SMA 1995, pp. 247–254 | 10.1145/218013.218067 | tolerant B-Rep theory |
| H17 | Attene, M.; Campen, M.; Kobbelt, L. "Polygon mesh repairing: an application perspective". *ACM Computing Surveys* 45(2), 2013 | 10.1145/2431211.2431214 | repair policy (only the tutorial version was read) |
| H18 | Petitjean, S. "A survey of methods for recovering quadrics in triangle meshes". *ACM Computing Surveys* 34(2):211–262, 2002 | 10.1145/508352.508354 | mesh-specific quadric recovery |
| H19 | Karniel, A.; Belsky, Y.; Reich, Y. "Decomposing the problem of constrained surface fitting in reverse engineering". *Computer-Aided Design* 37(4):399–417, 2005 | 10.1016/j.cad.2004.06.015 | scaling constrained fitting to large models |
| H20 | Kim, J.; Pratt, M. J.; Iyer, R. G.; Sriram, R. D. "Standardized data exchange of CAD models with design intent". *Computer-Aided Design* 40, 2008 | 10.1016/j.cad.2007.06.014 | feature exchange |
| H21 | CAx-IF "Recommended Practices for Geometric and Assembly Validation Properties", release 4.6 (2023) | — (the v4.6 link returned 404; v4.2 was read) | whether the validation thresholds changed |
| H22 | ISO 10303-55, -108, -111, -112 texts; CAx-IF construction-history (SMCH) test reports | — | confirm the state of construction-history exchange |
| H23 | NX Open Programmer's Guide and Python reference; CATIA V5 Automation reference | vendor login | adapter design (later phases) |
| H24 | Supplementary material of ABC [Koch2019] (label schema, filtering criteria) | — | benchmark phase |
| H25 | Cignoni, P.; Rocchini, C.; Scopigno, R. "Metro: measuring error on simplified surfaces". *CGF* 17(2):167–174, 1998 | 10.1111/1467-8659.00236 | sampled Hausdorff and mean error definitions |
| H26 | Zhu, H.; Menq, C.-H. "B-Rep model simplification by automatic fillet/round suppressing for efficient automatic feature recognition". *Computer-Aided Design* 34:109–123, 2002 | 10.1016/s0010-4485(01)00056-2 | fillet suppression |
| H27 | Di Angelo, L.; Di Stefano, P.; Morabito, A. E. "Fillets, rounds, grooves and sharp edges segmentation from 3D scanned surfaces". *Computer-Aided Design* 110:78–91, 2019 | 10.1016/j.cad.2019.01.003; open handle http://hdl.handle.net/11697/134157 | blend segmentation |
| H28 | Mu, A.; Liu, Z.; Duan, G.; Tan, J. "Part-to-surface mesh segmentation for mechanical models based on multi-stage clustering". *Computer-Aided Design* 162:103545, 2023 | 10.1016/j.cad.2023.103545 | most recent CAD-mesh segmentation found |

## 3. Medium and low

Listed with their reasons in the acquisition sections of the literature notes:
[L1 §5](literature_notes/L1_preprocessing_segmentation.md),
[L2 §5](literature_notes/L2_recognition_fitting_constraints.md),
[L3 §5](literature_notes/L3_freeform_reconstruction.md),
[L4 §5](literature_notes/L4_brep_topology.md),
[L5 §5](literature_notes/L5_parametric_features.md),
[L6 §5](literature_notes/L6_deformed_geometry.md),
[L7 §5](literature_notes/L7_ml_benchmarks_metrics.md),
[L8 §6](literature_notes/L8_industry_opensource.md). Items cited by the local reviews:

| Paper | DOI | Why |
|---|---|---|
| Peters, J. "Constructing C1 surfaces of arbitrary topology using biquadratic and bicubic splines". In *Designing Fair Curves and Surfaces*, SIAM, 1994, pp. 277–293 | not confirmed | resolves the ambiguous appendix formulas of P10 (needed only for the deferred G1 patch network) |
| Eck, M.; DeRose, T.; Duchamp, T.; Hoppe, H.; Lounsbery, M.; Stuetzle, W. "Multiresolution analysis of arbitrary meshes". SIGGRAPH '95, pp. 173–182 | 10.1145/218380.218440 (confirmed) | harmonic-map weights and base-complex construction used by P10 |
| Supplementary material of Point2CAD [Liu2024] | — | fitting formulas and topology algorithm deferred to the supplement |

## 4. Access notes

- Several open author versions exist but block automated download (Cardiff ORCA for C2 and
  C5; HAL; mediaTUM). A browser download is expected to work.
- No paywall was circumvented in this phase.
