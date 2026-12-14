# L7: Machine-learning CAD reconstruction versus classical methods: benchmarks, datasets and validation metrics

Prepared 2026-12-14 for the ReShape literature review. All statements are tied to sources. Labels used:
"secondary: <source>" = taken from another document; "from memory, unverified" = not checked in this session;
"own derivation" = elementary mathematics written by the reviewer, not taken from a cited source.

---

## 1. Scope and search log

**Scope.** Learned primitive segmentation and fitting; learned B-rep reconstruction; learned CAD-sequence / CAD-code
inference; neural implicit reconstruction aimed at CAD; head-to-head comparisons with classical baselines; generalisation,
validity and reproducibility evidence; datasets and their licences; reconstruction metrics and their limitations;
engineering tolerances (tessellation, coordinate metrology, STEP validation properties). Point2CAD (Liu 2024), the Lin 2025
survey, ABC and Fusion 360 Gallery are in the local collection and were not re-reviewed; they are cited only by name.

**Tools and sources that worked.**
- arXiv API (`export.arxiv.org/api/query`, HTTPS only; plain HTTP returned nothing). Intermittent HTTP 429 rate limiting.
- Crossref (`api.crossref.org/works`), with retry on HTTP 429. Used to confirm every DOI marked "confirmed".
- Semantic Scholar Graph API (single and batch endpoints) for abstracts and open-access links; intermittent 429.
- WebFetch on arXiv HTML (`arxiv.org/html/...`) and ar5iv (`ar5iv.labs.arxiv.org/html/...`) for full text.
  **Caveat:** WebFetch returns an extraction produced by a helper model, not the raw page. Key numbers for SPFN, ParSeNet,
  HPNet, CPFN and SHREC 2022 were spot-checked against the raw ar5iv HTML with `curl` + text search; all matched.
- `pdftotext` (poppler, in Git Bash) on PDFs that WebFetch saved but could not parse (CAx-IF GVP v4.2, NIST ATS paper).
- Raw GitHub files (`raw.githubusercontent.com`) for LICENSE and README files.
- ISO committee pages (`committee.iso.org/standard/...`), AFNOR boutique, ASME catalogue, OCCT documentation (`occt3d.com`).

**Tools and sources that failed.**
- GitHub REST API: rate-limited (shared IP); replaced by raw LICENSE files.
- `www.iso.org` (HTTP 403), `dl.acm.org` PDF (403), `openaccess.thecvf.com` (403), ScienceDirect (403), Springer (login
  redirect), `vcg.isti.cnr.it` Metro PDF (404), NITRC copy of the MESH paper (bot-check page; not bypassed),
  `mbx-if.org` v4.6 GVP PDF (404; v4.2 was read instead).

**Main queries** (arXiv title/abstract fields, Crossref bibliographic, Semantic Scholar, web search):
SHREC 2022 primitives; "Supervised Fitting of Geometric Primitives"; ParSeNet; HPNet; PrimitiveNet; CPFN; SED-Net / "Surface
and edge detection for primitive fitting"; BPNet Bézier; localized voting Hough primitives (Raffo); "Recognising geometric
primitives ... mechanical CAD objects"; Fit4CAD; ComplexGen; Split-and-Fit; NeurCADRecon; DeepCAD; SkexGen; Hierarchical
Neural Coding; BrepGen; SolidGen; Text2CAD; CAD-Recode; cadrille; CAD-MLLM; Point2Cyl; MiCADangelo; HoLa; Mesh2Brep;
"triangle mesh to B-rep deep learning 2025"; learned segmentation of CAD meshes; CC3D / Pvdeconv; CADOps-Net; mechanical
components benchmark; Thingi10K; SketchGraphs; MFCAD / Hierarchical CADNet; CADParser; Neural Edge Fields; SimJEB;
DeepJEB; Metro; MESH; Tanks and Temples; Tatarchenko F-score; NIST Algorithm Testing System; CAx-IF geometric validation
properties; ISO 10360-6; ISO 1101; ISO 2768; ASME Y14.5; OCCT BRepMesh deflection; STL chord error.

---

## 2. Topic synthesis

### 2.1 What the learned families are and what they consume

**Learned primitive segmentation and fitting (point clouds).** SPFN [Li2019SPFN] set the template: a PointNet++ network
predicts a soft membership matrix Ŵ (N×K), unoriented normals and per-point type probabilities; primitive parameters are
then obtained by *differentiable closed-form least squares* (plane by weighted SVD, sphere by algebraic fit, cylinder axis
as the vector minimising ‖diag(w)^½ N̂ a‖², cone apex as the least-squares intersection of tangent planes). Matching to
ground truth uses the relaxed IoU, RIoU(w, ŵ) = wᵀŵ / (‖w‖₁ + ‖ŵ‖₁ − wᵀŵ) (SPFN Eq. 1), with Hungarian assignment. ParSeNet
[Sharma2020ParSeNet] replaces the direct membership head with a 128-D point embedding clustered by differentiable mean-shift
(von Mises–Fisher kernel exp(zᵀy/β²)) and adds B-spline patches through a separate SplineNet. HPNet
[Yan2021HPNet] combines learned descriptors with two hand-built spectral cues (a geometric-consistency matrix and a normal
smoothness matrix, k = 50) weighted by inverse entropy. CPFN [Le2021CPFN] cascades a global SPFN with patch-level SPFNs to
recover small primitives at 128k points. PrimitiveNet [Huang2021PrimitiveNet] learns a local embedding with an adversarial
"same primitive?" discriminator and finishes with region growing (abstract only). SED-Net [Li2023SEDNet] adds explicit edge
detection (abstract only). BPNet [Fu2023BPNet] segments into Bézier patches obtained by Bézier decomposition of ABC NURBS,
removing the fixed type list. All of these take **point clouds** (8k to 128k points), optionally with normals; none was
evaluated on triangle meshes as such.

**Learned B-rep reconstruction.** ComplexGen [Guo2022ComplexGen] detects corners, curves and patches with a sparse-CNN
encoder and a three-branch transformer decoder, then enforces the chain-complex conditions (each edge bounded by two faces,
consistent loops; the boundary-of-boundary condition ∂₁∘∂₂ = 0) with an integer linear program solved by Gurobi, followed by
topology-regularised geometric refinement. Split-and-Fit / NVDNet [Liu2024SplitFit] predicts, on a 256³ grid, which voxels lie
on the boundary of a "Voronoi" partition into surface patches (input features: unsigned distance and its gradient), extracts
cells by region growing, fits plane / sphere / cylinder / cone / torus per cell by least squares (ε₁ = 0.001) with RANSAC as
fallback, and builds curves and vertices from surface–surface and curve–curve intersections. It is the only verified learned
B-rep method that states it accepts **a mesh** (converted to a distance field) as well as a point cloud. HoLa
[Liu2025HoLa] (abstract) learns a latent on surfaces only and derives curves through a neural intersection network.

**Neural implicit reconstruction for CAD.** NeurCADRecon [Dong2024NeurCADRecon] fits a SIREN signed distance function per
shape to an unoriented point cloud, with Eikonal and Dirichlet terms plus a penalty on the Gaussian curvature of the level
set, computed from a bordered Hessian determinant divided by ‖∇f‖⁴ (its Eq. 6), passed through a "double-trough" function and
annealed to zero over training so that non-developable regions can form. The output is a marching-cubes mesh, not a B-rep.

**Learned CAD sequence / code inference.** DeepCAD [Wu2021DeepCAD] encodes sketch-and-extrude models as sequences of at most
60 commands, each with 16 parameters quantised to 256 levels. CAD-Recode [Rukhovich2025CADRecode] fine-tunes a 1.5B-parameter
LLM (Qwen2-1.5B) with a point-cloud projector (256 furthest-point samples, no normals) to emit CadQuery Python; training data
are procedurally generated programs. cadrille [Kolodiazhnyi2026cadrille] extends this to images and text on a
vision-language model (Qwen2-VL-2B) and adds reinforcement-learning fine-tuning with reward 10·IoU and a −10 penalty for
invalid code. CAD-MLLM [Xu2024CADMLLM] is a multimodal command-sequence generator. These methods are limited to the operations
in their training programs: line/arc/circle sketches, extrude, union/cut; revolve, fillet and B-splines are not supported
[Rukhovich2025CADRecode, Wu2021DeepCAD].

**Classical comparators in this literature.** The classical baselines that appear in learned papers are almost exclusively
Efficient RANSAC (CGAL implementation). The only sustained classical line that benchmarks against learned methods is the
Hough-transform work of Raffo, Romanengo, Biasotti and Falcidieno [Raffo2022, Romanengo2023, Romanengo2022Fit4CAD,
Romanengo2022SHREC]. Its core idea: move each pre-segmented cloud into a *standard position* (centroid at origin, estimated
axis on z) using voting-based initial estimates, which reduces the Hough parameter space to 1 to 3 dimensions; accumulate
votes over a discretised, *localised* parameter range; take the maximum (ties broken by lowest mean fitting error, MFE); try
every primitive family and keep the lowest MFE; reject all if MFE exceeds ε = 5% of the bounding-box diagonal [Raffo2022,
Sec. 3.3]. Cost is O(M·S) for M accumulator cells and S points. A metrology reference for the fitting step itself is the NIST
Algorithm Testing System [Shakarji1998]: orthogonal-distance least squares for lines, planes, circles, spheres, cylinders,
cones and tori, with Levenberg–Marquardt iterations p* = −(F₀ᵀF₀ + λDᵀD)⁻¹F₀ᵀd(p₀) and restarts for cylinders and cones.

### 2.2 Head-to-head evidence, classical versus learned

**How the classical baseline was configured.** This is the decisive caveat for every learned-vs-classical table.
- SPFN: CGAL Efficient RANSAC with *default adaptive parameters*, normals estimated by jet fitting, run 3 times and best run by
  input coverage kept [Li2019SPFN, Sec. 4.3; verified in raw text]. No parameter tuning reported.
- ParSeNet: Efficient RANSAC given *ground-truth normals*, 3 runs, best coverage; it supports only plane, sphere, cylinder,
  cone, torus while every ABCParts shape contains at least one B-spline patch [Sharma2020ParSeNet, Sec. 5]. The baseline is
  structurally unable to represent part of every test shape.
- HPNet: its ANSI "RANSAC" row (Seg 70.10, Type 93.13, Res 0.029, P-cov 78.79) coincides number-for-number in three of four
  columns with SPFN's *hybrid* rows in which RANSAC was given SPFN's predicted segmentation (row 4: residual 0.029, P-cov 78.79;
  row 6: type 93.13); its ABCParts row equals ParSeNet's. The paper gives no RANSAC configuration [Yan2021HPNet, Table 1]. This
  strongly suggests the baseline was not re-run (reviewer's inference).
- CPFN: CGAL Efficient RANSAC at 128k points [Le2021CPFN, Table 1]; configuration as in SPFN (not restated).
- ComplexGen: "E-RANSAC" residual 0.022 and P-coverage 83.4 coincide with ParSeNet's RANSAC row; new columns (recall 68.3,
  patch-to-patch topology error 0.514) were added; no parameters given [Guo2022ComplexGen, Table 3].
- Romanengo et al. (CAD 2023) ran ParSeNet and HPNet with weights trained on noise-free ABC, because no scanned-CAD training
  set exists; normal configuration not stated [Romanengo2023, Sec. on Fit4CAD comparison].

**Results on the learned methods' own data (synthetic CAD, uniform noise of ±0.01 along normals, unit-cube scale).**

| Source, data | Classical | Best learned | Metric |
|---|---|---|---|
| SPFN Table 1, ANSI/TraceParts 8k | Eff. RANSAC+J: 43.68 / 52.92 / 0.072 | SPFN: 77.14 / 96.93 / 0.011 | seg mIoU % / type % / residual |
| SPFN Table 1, same | RANSAC with SPFN segmentation (row 4): 69.91 / 60.56 / 0.029 | | shows RANSAC's weakness is mainly segmentation |
| ParSeNet Table 1, ABCParts 10k | RANSAC (GT normals): 67.21 / – / 0.0220 / 83.40 | ParSeNet e2e+opt: 82.14 / 88.60 / 0.0111 / 92.97 | seg / label / residual / P-cov |
| CPFN Table 1, TraceParts 128k | RANSAC: 55.01 / 59.14 / 0.073 | CPFN η = 5%: 79.64 / 96.45 / 0.030 (SPFN 0.020) | seg / type / residual |
| CPFN Table 2, primitives ≈1% of points | RANSAC 34.68 | CPFN 65.74 | seg mIoU |
| HPNet Table 1, ABCParts | (copied) 67.21 | HPNet p+n: 85.24 / 91.04 / 0.009 / 94.31 | seg / type / res / P-cov |
| ComplexGen Table 3, ABC | E-RANSAC: res 0.022, recall 68.3, P-cov 83.4, P-to-P 0.514 | ComplexGen: 0.019 / 87.9 / 95.6 / 0.191; HPNet residual 0.009 | |

On their training distribution, learned segmentation beats untuned Efficient RANSAC by 15 to 35 mIoU points, mainly because
RANSAC over- and under-segments; once RANSAC is given a good segmentation its fits are close (SPFN rows 4 to 6). Residuals of
all methods sit near the injected noise level (0.01 on a unit cube), so these tables say little about accuracy at engineering
tolerances.

**Results on data the classical side chose.** SHREC 2022 [Romanengo2022SHREC] tests *single pre-segmented* primitives
(46,000 training and 925 test clouds; plane, cylinder, sphere, cone, torus; ten perturbation classes including uniform and
Gaussian noise, undersampling, missing parts and local Gaussian-bump deformations). Six participants: M1 accelerated Hough
transform; M2 histogram descriptors with k-NN plus RANSAC/least squares; M3 PointNet classifier plus PointNet regressors;
M4 sparse voxel network plus least-squares refinement; M5 PointNet plus least squares; M6 image CNN plus least squares.
Macro accuracy (Table 1): M4 0.9935, M3 0.9831, M1 0.9676, M5 0.9663, M6 0.9542, M2 0.9494. Fitting (Table 2, mean MFE
normalised by bounding-box diagonal): M4 5.82e-3, M1 9.19e-3, M3 6.57e-2 (pure regression is an order of magnitude worse);
M2, M5 and M6 show catastrophic outliers (means of 1.39e10, 2.62 and 2.56e5). The organisers conclude that data-driven
classification is mature for simple primitives, that direct methods remain competitive for fitting, and that cones and tori
and small segments are hardest. Two lessons for ReShape: (1) learned *type classification* of a given segment is the
strongest learned component; (2) *parameter estimation* should remain a least-squares refinement, because pure regression
(M3) is far less accurate and hybrid pipelines without safeguards (M2, M5, M6) produce unbounded failures.

On Fit4CAD [Romanengo2022Fit4CAD; 225 clouds from Onshape/ABC STEP models, 35 test] the Hough pipeline was compared with
primitive growing, ParSeNet and HPNet using point-level PPV, TPR, NPV, TNR, accuracy and Dice; results are box plots only
[Romanengo2023, Fig. 15]: the Hough method is reported better on TPR and Dice, the learned methods have some clouds with NPV
below 0.2 and are unreliable along sharp edges, which the authors attribute to normal estimation. Run time: Hough 50.7 s per
model on a CPU, primitive growing 286.0 s, HPNet 257.1 s on a Colab GPU. No numeric table, different hardware, and no
statement of the learned baselines' input normals: this is useful but weak evidence.

**Out-of-distribution, noise, real scans.** Quantitative OOD evidence is thin:
- ParSeNet on TraceParts: its nearest-neighbour retrieval baseline already reaches 81.92 seg mIoU, which the authors attribute
  to near-duplicates across splits [Sharma2020ParSeNet, Tables 6–7]. Random splits of CAD repositories inflate scores.
- CPFN reports degraded generalisation from TraceParts to ABC (qualitative) [Le2021CPFN].
- ComplexGen noise stress test (normals removed, Table 4): at σ = 0.05 ComplexGen keeps recall 77.4 and P-cov 69.9, while
  ParSeNet falls to 54.0 and 44.8. Real AIM@SHAPE scans: qualitative only; a scanned doorknob fragments.
- Split-and-Fit at 1% diagonal noise: Chamfer 0.0539 vs 0.1044–0.1191 for baselines, topology F1 not best (Table 5); OOD only
  as a plot against similarity to training shapes; real scans qualitative.
- CAD-Recode on CC3D real scans: median CD 0.31 (×10³), IoU 74.2%, invalid 0.3% vs CAD-SIGNet 2.90 / 42.6% / 2.5% (Table 2).
  cadrille with RL: CC3D IoU 67.9%, invalid 0.2% (Table 3). These are sketch-extrude shapes only.
- SPFN: real 3D-printed scans qualitative only; 10% outliers costs about 5 mIoU (Suppl. Table S1).
- No learned paper found evaluates on FEA meshes, coarse tessellations, or deformed CAD geometry. SHREC 2022's A9 class
  (local Gaussian bumps on single primitives) is the only published deformed-geometry test found; classification remained
  0.95–1.00 for all methods (Table 12).

### 2.3 Validity, determinism, reproducibility

Generated B-rep validity remains far from 100%: BrepGen (unconditional) 62.9%, SolidGen 60.3%, DeepCAD 46.1% on DeepCAD data,
BrepGen 48.2% on ABC [Xu2024BrepGen, Table 1]; HoLa reports 82% versus about 50% [Liu2025HoLa, abstract]. Reconstruction
models report "invalidity ratio": DeepCAD point-cloud-to-CAD 12.08% (13.82% with noise) [Wu2021DeepCAD, Table 6];
CAD-Recode 0.4–0.5%; cadrille 0.0–0.2% after RL. CAD-MLLM's topology metrics (Table III on Omni-CAD) expose the trade-off
directly: NVDNet has the best Chamfer (0.82, reported scaled ×100) but segment-count error 37.22 and self-intersection 2.60%; ComplexGen has
22.57% self-intersecting faces; sequence-based outputs are closed by construction (flux enclosure error 0.044 to 0.347).
Determinism: CAD-Recode samples 10 candidate programs and keeps the one with lowest Chamfer to the input (about 10× inference
cost); ComplexGen depends on a 20-minute time-limited commercial ILP solve averaging 545 s; Split-and-Fit falls back on RANSAC;
Efficient RANSAC baselines are stochastic and reported as best-of-3. None of the learned papers report run-to-run variance.
Reproducibility is further limited by licences (Section 3) and by baseline rows copied between papers.

### 2.4 Metrics: definitions and inconsistencies

Point-to-surface distance d(x, S) = min_{y∈S} ‖x − y‖. One-sided distance E(A,B) = max_{a∈A} d(a,B); symmetric Hausdorff
d_H = max(E(A,B), E(B,A)); mean and RMS variants integrate d over A divided by area. Metro [Cignoni1998Metro] and MESH
[Aspert2002MESH] approximate these by surface sampling (metadata only this session; definitions here are standard, from
memory, unverified). SHREC/Fit4CAD use MFE = (1/|P|) Σ d(x, S_P)/l with l the bounding-box diagonal and a *directed*
Hausdorff from points to fitted surface [Romanengo2022SHREC, Sec. 4]; directed distances miss surface the fit adds beyond the
data. SPFN defines S_k residual, S_k coverage (fraction of surface samples within ε) and P coverage (fraction of input points
within ε of any primitive), ε = 0.01 and 0.02 on a [−1,1] shape [Li2019SPFN, Sec. 4.2]; ParSeNet uses ε = 0.01 on a unit cube.
Segmentation mIoU uses Hungarian matching on one-hot memberships; ParSeNet's "label mIoU" is in fact type accuracy.
F-score at threshold d: P(d) = share of reconstructed points within d of ground truth, R(d) the converse, F = 2PR/(P+R)
[Tatarchenko2019, Eq. 5], who recommend d ≤ 1% of object size and show that IoU and Chamfer rank methods differently.

Chamfer distance is reported incompatibly: DeepCAD samples 2,000 points and reports mean/trimmed/median ×10³; CAD-Recode and
cadrille use 8,192 points, median ×10³ on [−0.5,0.5]³, squared or not unstated; NeurCADRecon uses an L1-based CD ×10³;
ParSeNet reports ×10⁻⁴ with 10k samples; CAD-MLLM ×10²; Split-and-Fit unscaled. The same method (NVDNet) appears as 0.0327 in
its own paper and 0.82 (scaled ×100) in CAD-MLLM. Mean CD is dominated by rare failures (DeepCAD mean 7.16 vs median 0.787). F-score
and detection thresholds also vary: NeurCADRecon 5×10⁻³ on a unit cube (0.5%), Split-and-Fit 0.005–0.1, ComplexGen δ = 0.1
(10% of the cube). Sequence metrics: command accuracy and parameter accuracy within η = 3 of 256 quantisation levels
[Wu2021DeepCAD]. IoU of solids, invalidity ratio, and CAD-MLLM's SegE, DangEL, SIR, FluxEE complete the picture.

### 2.5 Engineering tolerances

The literature thresholds above are normalised to a unit cube and are 1 to 2 orders of magnitude looser than engineering
practice. Usable engineering references found:
- **CAx-IF geometric validation properties** [CAxIF2014GVP, Sec. 4.11]: volume, area and curve length "green" below 1%
  deviation (yellow 1–10%, red above 10%); centroid green below 1 mm absolute, or below 0.1% of the bounding-box space diagonal
  (yellow up to 1%); for parts with diagonal below 20 mm use the absolute check, since a 0.02 mm model accuracy makes the
  relative test meaningless. COPS (cloud of points) checks separate smooth and sharp points; a 1.0° normal-angle limit is
  suggested to classify an edge as sharp (Sec. 6.2).
- **Tessellation**: OCCT's BRepMesh controls linear deflection (curve-to-polyline distance, an absolute value; shape
  tolerance is the floor) and angular deflection (angle between successive segments; 12–20° suggested as default)
  [OCCTMeshGuide]. Own derivation: a chord subtending angle θ on a circle of radius r has sag s = r(1 − cos(θ/2)) ≈ rθ²/8
  ≈ c²/(8r) for chord length c. On a tessellated CAD model the vertices lie on the true surface (up to coordinate rounding)
  while facet interiors deviate by up to s, so the input "noise" is deterministic, one-sided and curvature-dependent, not
  isotropic. STL stores coordinates in 32-bit floats (from memory, unverified), a relative precision near 10⁻⁷.
- **Metrology software testing**: ISO 10360-6:2001 (confirmed 2022) specifies a test method for software that computes
  Gaussian (least-squares) associated features [ISO10360-6 catalogue; AFNOR summary]; its contents list reference data sets
  and numerical uncertainty (secondary: web-search summary of the AFNOR listing). The NIST ATS reference algorithms [Shakarji1998] are a published, standards-oriented implementation of that
  idea; the paper reports that cylinders or cones sampled over a small patch are the hardest cases.
- **Form and general tolerances**: ISO 1101:2017 defines the symbol language of form, orientation, location and run-out
  tolerances; ASME Y14.5-2018 (reaffirmed 2024) is its US counterpart; ISO 2768-1:1989 set general tolerances in four classes
  and is shown as withdrawn on 2026-11-09, superseded by ISO 2768:2026 (ISO page read 2026-12-14). Clause contents were not
  read. From memory, unverified: ISO form tolerances are defined by minimum-zone (Chebyshev) evaluation, not least squares,
  so a least-squares residual is not a form-tolerance verdict.

### 2.6 Implications for clean, coarse CAD and FEA meshes, and for deformed geometry

1. No verified learned method is trained or evaluated on coarse tessellated or FEA meshes. All convert the input to a point
   cloud or a voxel distance field, discarding exact vertex positions, mesh connectivity and dihedral angles, which are the
   most reliable signals in clean CAD meshes. STEP-Parts [Fan2026STEPParts] reports that same-primitive dihedral angles on ABC
   are strongly bimodal, which supports deterministic edge classification on clean tessellations.
2. Learned accuracy (residuals 0.008–0.03 of a unit cube, i.e. about 1% of part size) is an order of magnitude above the
   CAx-IF centroid tolerance (0.1% of diagonal) and far above typical tessellation sag. Learned outputs would need classical
   least-squares refinement in any case (SHREC M4, SPFN differentiable LSQ, Split-and-Fit's fitting stage).
3. Learned methods do have a demonstrated advantage in segmentation of noisy, unsegmented point clouds and in type
   classification. For ReShape's secondary scan use-case this is the place where ML could later pay off.
4. For deformed FEA geometry the two reconstruction goals need different metrics: As-Is needs two-sided distance between the
   deformed mesh and the result; Design-Intent needs parameter error against the undeformed primitive plus a bound on the
   residual explained by the deformation. SHREC's A9 class is the only published test of the second kind, and only for single
   primitives. No dataset with deformed geometry and CAD ground truth was found; SimJEB [Whalen2021SimJEB] supplies cleaned STEP
   models, FE meshes and per-node linear-static displacement fields for four load cases, from which deformed variants with
   exact undeformed CAD could be generated (reviewer's inference; the paper does not offer this).
5. Dependencies stated in the papers read: GPU training (Titan Xp to 8×V100 or 8×H100), a commercial ILP solver (Gurobi,
   ComplexGen), billion-parameter LLM/VLM bases (Qwen2-1.5B, Qwen2-VL-2B). The deep-learning framework of each repository was
   not checked file by file (from memory, unverified: PyTorch for most). Together with the licences (GPL-3.0, CC BY-NC 4.0,
   non-commercial terms; Section 3) this is incompatible with ReShape's fixed stack today.

---

## 3. Publication records

Access levels: FULL = body text read through arXiv/ar5iv HTML extraction (see caveat in Section 1), PARTIAL = part read,
ABSTRACT, METADATA. DOI "confirmed" = resolved in Crossref this session.

### A. Benchmarks with classical baselines

**[Romanengo2022SHREC]** Romanengo C., Raffo A., Biasotti S., Falcidieno B., Fotis V., Romanelis I., Psatha E., Moustakas K.,
Sipiran I., Nguyen Q., et al. SHREC 2022: Fitting and recognition of simple geometric primitives on point clouds.
Computers & Graphics 107 (2022) 32–49.
- DOI 10.1016/j.cag.2022.07.004 (confirmed). arXiv 2206.07636 (https://arxiv.org/abs/2206.07636).
- Access: FULL (main text and Tables 1–13; appendix Tables 14–22 only partly visible). Key numbers spot-checked in raw HTML.
- Contribution: benchmark of 46,925 single-primitive clouds (46,000 train / 925 test), five types, ten artefact classes
  (A0 clean; A1 uniform noise U(−1/n, 1/n), 3 ≤ n ≤ 20; A2 Gaussian noise; A3 undersampling; A4 missing parts; A5–A8
  combinations; A9 local deformations by bivariate Gaussians). Six methods, one pure Hough (M1), one classical-descriptor
  hybrid (M2), four neural or neural-plus-LSQ.
- Equations: MFE(P, S_P) = (1/|P|) Σ_x d(x, S_P)/l, l = bounding-box diagonal; directed Hausdorff max_x min_y d(x, y);
  parameter error ‖v_G − v_P‖₂ (Sec. 4). Classification: confusion matrix, TPR, TNR, PPV, NPV, accuracy, macro averages.
- Results: see Section 2.2. Text says macro accuracy always above 95%, but Table 1 gives M2 0.9494.
- Limitations: segments are given, so segmentation is not tested; synthetic; normals not stated.
- Code: participants' code not verified.
- Relevance: the most direct classical-vs-learned evidence for type recognition and fitting. Priority: Critical.

**[Raffo2022]** Raffo A., Romanengo C., Falcidieno B., Biasotti S. Fitting and recognition of geometric primitives in segmented
3D point clouds using a localized voting procedure. Computer Aided Geometric Design 97 (2022) 102123.
- DOI 10.1016/j.cagd.2022.102123 (confirmed). arXiv 2205.15426.
- Access: FULL.
- Contribution: Hough transform for plane, sphere, cylinder, cone, torus on pre-segmented clouds, with voting-based initial
  estimates that move each segment to standard position and localise the accumulator; geometric descriptors and
  complete-linkage clustering to detect relations (parallel, coaxial, equal radii, same torus).
- Algorithm: normals by per-neighbourhood plane Hough; sphere via circle Hough on planar sections; cylinder axis from cross
  products of normal pairs, then circle Hough in the projected plane; cone vertex by voting over tangent planes; torus from
  small and large circles (Sec. 3.2.2). Reduced parameter count: 1 for sphere/cylinder/cone, 2 for torus, 3 for plane/circle.
  MFE Eq. (1); acceptance ε = 5% of model bounding-box diagonal; cost O(M·S).
- Results: ABC models mean MFE 0.0019–0.0042; Gaussian noise σ = 0.5 causes cylinders to be labelled cones; Fit4CAD relation
  queries accuracy above 90% (Table 2). CPU MATLAB times 17–49 s per synthetic primitive. No comparison with RANSAC or learned
  fitting; accumulator resolution not given.
- Limitations: depends on pre-segmentation; small or large-radius segments misclassified; tori with a large radius become
  cylinders.
- Code: not verified.
- Relevance: deterministic, explainable fitting and type selection compatible with NumPy/SciPy. Priority: High.

**[Romanengo2023]** Romanengo C., Raffo A., Biasotti S., Falcidieno B. Recognising geometric primitives in 3D point clouds of
mechanical CAD objects. Computer-Aided Design 157 (2023) 103479.
- DOI 10.1016/j.cad.2023.103479 (confirmed; publisher copy CC BY per Semantic Scholar). arXiv 2301.04371.
- Access: FULL (main text; final 14% of the HTML, mostly references, not read).
- Contribution: full pipeline on unsegmented clouds (mostly mesh vertices): Hough recognition with persistence-filtered
  maxima (above 10% of accumulator maximum), MFE scoring with kNN density check, removal of inliers within 1–3% of diagonal,
  DBSCAN splitting, RANSAC over-segmentation as fallback, and aggregation into compound primitives; extends to general
  cylinders/cones, surfaces of revolution and helical surfaces via standard forms with at most 3 free parameters.
- Results: noise robustness of parameters (Table 4: torus radii 1.49/0.72 to 1.56/0.74 at σ = 0.20); Fit4CAD box plots vs
  primitive growing, ParSeNet, HPNet (no numeric table); timings in Section 2.2.
- Limitations: no spline surfaces; run time grows quickly with parameter count; learned baselines not retrained.
- Relevance: classical reference pipeline and the only CAD-specific comparison where learned methods were run out of
  distribution. Priority: High.

**[Romanengo2022Fit4CAD]** Romanengo C., Raffo A., Qie Y., Anwer N., Falcidieno B. Fit4CAD: A point cloud benchmark for fitting
simple geometric primitives in CAD objects. Computers & Graphics 102 (2022) 133–143.
- DOI 10.1016/j.cag.2021.09.013 (confirmed). arXiv 2105.06858. Data: https://github.com/chiararomanengo/Fit4CAD (no LICENSE
  file found at repo root, checked LICENSE/.md/.txt on main and master).
- Access: FULL.
- Contribution: 225 clouds (190 train / 35 test) from Onshape-created and manually corrected ABC models, B-rep processed with
  GMSH, varied sampling density, some manual missing-data edits; ground truth per primitive: point indices, parametric and
  implicit forms. Metrics: point-level TPR/TNR/PPV/NPV/accuracy/Dice; MFE and directed Hausdorff normalised by diagonal; L1
  distance between normalised implicit coefficients.
- Results: primitive growing vs Hough; Hough MFE about 0.1–1.0% and normalised Hausdorff 0.2–1.9% of diagonal (Table 3);
  both under-segment more than over-segment; worst model has 104 primitives, 40–43 found.
- Limitations: small; no learned methods in the original paper.
- Relevance: small, well-annotated CAD benchmark with explicit parametric ground truth; usable as a ReShape test set after
  re-tessellation. Priority: High.

**[Romanengo2025Hough]** Romanengo C., Falcidieno B., Biasotti S. Discretisation of the Hough parameter space for fitting and
recognising geometric primitives in 3D point clouds. Mathematics and Computers in Simulation 228 (2025) 73–86.
- DOI 10.1016/j.matcom.2024.08.033 (confirmed); open access (CC BY-NC-ND per Semantic Scholar).
- Access: METADATA. Relevance: addresses the accumulator resolution that [Raffo2022] leaves unspecified. Priority: Medium.

### B. Learned primitive segmentation and fitting

**[Li2019SPFN]** Li L., Sung M., Dubrovina A., Yi L., Guibas L. Supervised fitting of geometric primitives to 3D point clouds.
CVPR 2019, pp. 2647–2655.
- DOI 10.1109/CVPR.2019.00276 (confirmed). arXiv 1811.08988. Code https://github.com/lingxiaoli94/SPFN (MIT).
- Access: FULL; Table 1 and RANSAC configuration verified in raw HTML.
- Input/output: 8,192 points, no normals; memberships (K_max = 24), normals, types (plane, sphere, cylinder, cone),
  parameters. Data: TraceParts ANSI mechanical models, 13,831 train / 3,366 test, split by category; noise along normal in
  [−0.01, 0.01]; ~50 h training on one Titan Xp; PointNet++ backbone (framework not checked).
- Equations: RIoU (Eq. 1); plane (Eqs. 2–4), sphere (5–7), cylinder (8–9), cone (10–12) closed-form estimators; losses
  (13)–(17), (19); safeguards: condition number above 10⁵ blocks gradients (Suppl. S.1).
- Results: Table 1 (Section 2.2). 64k test input 77.29 mIoU; 10% outliers 72.38.
- Limitations: four types; degenerate segments make SVD/Cholesky unstable; real scans qualitative only.
- Relevance: its closed-form estimators are directly reusable classically; its metric definitions are the de facto standard.
  Priority: High.

**[Sharma2020ParSeNet]** Sharma G., Liu D., Maji S., Kalogerakis E., Chaudhuri S., Měch R. ParSeNet: A parametric surface
fitting network for 3D point clouds. ECCV 2020, LNCS, pp. 261–276.
- DOI 10.1007/978-3-030-58571-6_16 (confirmed). arXiv 2003.12181. Code https://github.com/Hippogriff/parsenet-codebase (no
  LICENSE file found at root).
- Access: FULL; Table 1 and RANSAC configuration verified in raw HTML.
- Data: ABCParts, 32k shapes (24k/4k/4k), each with at least one B-spline and at most 50 patches; 10k points; uniform ±0.01
  noise along normals. Output adds open/closed B-spline patches (20×20 control grid).
- Results: Table 1 and Table 5 (reconstruction Chamfer ×10⁻⁴: RANSAC 12.90, ParSeNet full 6.51). No runtime reported.
- Limitations: small parts merged; sparse high-curvature regions over-segmented; seamless boundaries hard. Internal
  inconsistencies in layer sizes and neighbourhood k.
- Relevance: defines ABCParts and P-coverage as used by later papers. Priority: High.

**[Yan2021HPNet]** Yan S., Yang Z., Ma C., Huang H., Vouga E., Huang Q. HPNet: Deep primitive segmentation using hybrid
representations. ICCV 2021, pp. 2733–2742.
- DOI 10.1109/ICCV48922.2021.00275 (confirmed). arXiv 2105.10620. Code https://github.com/SimingYan/HPNet (no LICENSE file
  found at root).
- Access: FULL.
- Method: learned descriptors plus spectral embeddings of a geometric-consistency matrix and a normal-smoothness k-NN graph
  (weights exp(−‖nᵢ − nⱼ‖²/2σ²)), combined with weights proportional to inverse entropy, then mean-shift.
- Results: ANSI p+n 94.15 seg / 98.90 type / 0.008 residual; ABCParts 85.24 / 91.04 / 0.009 (Table 1). Baseline rows appear
  copied (Section 2.2). BPNet reports HPNet inference of 1,120 min for its whole test set [Fu2023BPNet].
- Limitations: no symmetry relations; weaker on B-splines. Priority: Medium.

**[Le2021CPFN]** Lê E.-T., Sung M., Ceylan D., Měch R., Boubekeur T., Mitra N. J. CPFN: Cascaded primitive fitting networks for
high-resolution point clouds. ICCV 2021, pp. 7438–7446.
- DOI 10.1109/ICCV48922.2021.00736 (confirmed). arXiv 2109.00113. Code https://github.com/erictuanle/CPFN (no LICENSE file
  found at root).
- Access: FULL.
- Results: Table 1 (128k): RANSAC 55.01 mIoU, SPFN 66.29, CPFN 79.64; residual CPFN 0.030 vs SPFN 0.020. Per-scale Table 2
  (Section 2.2). Merging heuristic 0.43 s vs Gurobi 10-min limit reaching only 50.54% mIoU. Test time about 0.9 s per scan.
- Limitations: patch selection precision 57%; degrades on ABC; four types. Priority: Medium (evidence that small features
  are the weak point of learned segmentation at low resolution).

**[Huang2021PrimitiveNet]** Huang J., Zhang Y., Sun M. PrimitiveNet: Primitive instance segmentation with local primitive
embedding under adversarial metric. ICCV 2021, pp. 15323–15333.
- DOI 10.1109/ICCV48922.2021.01506 (confirmed). Access: ABSTRACT (CVF PDF returned 403).
- Abstract: local embedding plus adversarial discriminator, region growing at inference, evaluated by mean average precision.
  Priority: Low.

**[Li2023SEDNet]** Li Y., Liu S., Yang X., Guo J., Guo J., Guo Y. Surface and edge detection for primitive fitting of point
clouds (SED-Net). SIGGRAPH 2023 Conference Proceedings, pp. 1–10.
- DOI 10.1145/3588432.3591522 (confirmed). Access: ABSTRACT (ACM PDF 403). Seed said "SIGGRAPH"; confirmed as SIGGRAPH
  Conference Proceedings.
- Abstract: joint learning of surface types (incl. B-splines) and edges, two-branch feature fusion. Used as a baseline with
  Point2CAD fitting in [Liu2024SplitFit] (CD 0.0832). Priority: Medium.

**[Fu2023BPNet]** Fu R., Wen C., Li Q., Xiao X., Alliez P. BPNet: Bézier primitive segmentation on 3D point clouds. IJCAI 2023,
pp. 754–762.
- DOI 10.24963/ijcai.2023/84 (confirmed). arXiv 2307.04013. Code https://github.com/bizerfr/BPNet (licence not checked).
- Access: FULL (arXiv HTML).
- Contribution: type-free segmentation into Bézier patches; labels from Bézier decomposition of ABC STEP files using CGAL and
  OpenCascade; 5,200 / 1,300 models, 8,192 points.
- Results (with normals): accuracy 96.83 vs HPNet 94.09, ParSeNet 94.98, SPFN 83.20; whole-test-set time 4.25 min vs HPNet
  1,120 min. Gaussian noise 0.01–0.05: accuracy 96.83 to 96.07. No classical baseline; no mIoU.
- Limitations: Bézier decomposition can over-segment; rational patches make fitting nonlinear. Priority: Low–Medium.

### C. Learned B-rep reconstruction and implicit methods

**[Guo2022ComplexGen]** Guo H., Liu S., Pan H., Liu Y., Tong X., Guo B. ComplexGen: CAD reconstruction by B-rep chain complex
generation. ACM TOG 41 (SIGGRAPH 2022), 1–18.
- DOI 10.1145/3528223.3530078 (confirmed). arXiv 2205.14573. Code https://github.com/guohaoxiang/ComplexGen (MIT); ILP uses
  Gurobi (commercial solver).
- Access: FULL (two passes).
- Input: point cloud (with normals in main tests). Data: ABC, 20k train / 3k test (ParSeNet split). Training ~3 days on 8 V100.
- Method: capacity 100 corners, 150 curves, 100 patches; ILP with validity threshold 0.3, objective weights 0.5; constraints
  derived from ∂₁∘∂₂ = 0; geometric refinement weights 1 / 5 / 0.1.
- Metrics: detection F-score at δ = 0.1; type accuracy; topology error; topology inconsistency; residual; P-coverage;
  patch-to-patch error.
- Results: Table 3 and Table 4 (Section 2.2). Timing: network 89 ms, ILP ~545 s average, refinement ~8 s.
- Limitations: misses small features; ILP bottleneck; validity violations possible after refinement. Priority: High (shows
  what topology inference costs).

**[Liu2024SplitFit]** Liu Y., Chen J., Pan S., Cohen-Or D., Zhang H., Huang H. Split-and-Fit: Learning B-reps via
structure-aware Voronoi partitioning. ACM TOG 43 (SIGGRAPH 2024), 1–13.
- DOI 10.1145/3658155 (confirmed). arXiv 2406.05261. Code https://github.com/yilinliu77/NVDNet (GPL-3.0).
- Access: FULL.
- Input: 10k-point clouds with or without normals, meshes, or distance fields; output B-rep with analytic surfaces only.
- Method: 256³ UDF grid with gradient, 32³ patches stride 16, focal loss (α = 0.75), region growing, LSQ primitive fitting
  thresholds ε₁ = 0.001, ε₂ = 0.02, ε₃ = 0.05, RANSAC fallback, intersection-based curves and vertices.
- Results: CD 0.0327 vs ComplexGen 0.0901, HPNet+Point2CAD 0.0782; topology F1 FE/EV 0.778/0.753 (Tables 1–2). B-spline
  models excluded from evaluation.
- Limitations: voxel quantisation loses thin parts; holes in predicted boundaries merge cells; meshing/trimming unstable.
- Relevance: the only verified learned B-rep method that accepts meshes; shows a learned partition followed by classical
  fitting and intersection. Priority: High.

**[Dong2024NeurCADRecon]** Dong Q., Xu R., Wang P., Chen S., Xin S., Jia X., Wang W., Tu C. NeurCADRecon: Neural representation
for reconstructing CAD surfaces by enforcing zero Gaussian curvature. ACM TOG 43 (SIGGRAPH 2024), 1–17.
- DOI 10.1145/3658171 (confirmed). arXiv 2404.13420. Code https://github.com/QiujieDong/NeurCADRecon (MIT).
- Access: PARTIAL (first ~89% of HTML; references and end of appendix not read).
- Method: SIREN 4×256; losses Eikonal (Eq. 1), Dirichlet (2–3), Gaussian curvature via bordered Hessian (Eq. 6) with
  double-trough function (8–9), annealed (Eq. 11); 10k iterations, 39.58 ms per iteration on RTX 3090 (Table 8).
- Results (ABC 10k, NC / CD×10³ L1 / F1 at 5×10⁻³): 97.57 / 3.12 / 89.03 vs NSH 97.42 / 3.27 / 88.62.
- Limitations: output is a mesh; large missing regions; λ may need tuning. Relevance: low for B-rep output, useful as a
  smoothness prior idea. Priority: Low.

**[Liu2025HoLa]** Liu Y., Xu D., Yu X., Xu X., Cohen-Or D., Zhang H., Huang H. HoLa: B-rep generation using a holistic latent
representation. ACM TOG 44(4) (2025), 1–25. DOI 10.1145/3730842 (confirmed). arXiv 2504.14257. Access: ABSTRACT.
- Reports validity 82% vs about 50% for prior work; conditional on point clouds, images, sketches, text. Priority: Medium.

**[Shen2025Mesh2Brep]** Shen Z., Zhao M., Yan D., Wang W. Mesh2Brep: B-rep reconstruction via robust primitive fitting and
intersection-aware constraints. IEEE TVCG 31 (2025) 6661–6676.
- DOI 10.1109/TVCG.2025.3525844 (confirmed). Access: METADATA (no open copy found); abstract content secondary: IEEE Xplore
  snippet via web search (mesh input; smoothly blended regions; tangency/collinearity constraints; claims to beat classical
  and learned baselines). Priority: Critical (mesh input, directly on ReShape's problem).

**[Fan2026STEPParts]** Fan S., Kida M., Musialski P. STEP-Parts: Geometric partitioning of boundary representations for
large-scale CAD processing. arXiv 2604.14927 (2026). DOI: not confirmed (arXiv only). Access: ABSTRACT.
- Deterministic STEP-to-label toolchain; merges faces of the same analytic type under a near-tangent criterion; dihedral angles
  bimodal on ABC; labels stable under re-tessellation; ~180k DeepCAD models in under 6 h on a CPU. Priority: High (ground-truth
  generation method for ReShape tests).

**[Fan2025JointSDF]** Fan S., Musialski P. Joint neural SDF reconstruction and semantic segmentation for CAD models. arXiv
2510.03837 (ISVC 2025 per Semantic Scholar). DOI: not confirmed. Access: ABSTRACT. Accepts meshes; reports CD-L1/L2, F1, NC,
mIoU. Priority: Low.

**[Zhang2025BRDF]** Zhang F., Jayaraman P. K., Xu X., Furukawa Y. B-Rep Distance Functions (BR-DF). arXiv 2511.14870. DOI: not
confirmed. Access: ABSTRACT. Faceted B-rep via extended marching cubes that "never fails"; generative. Priority: Low.

### D. Learned CAD sequence / code inference

**[Wu2021DeepCAD]** Wu R., Xiao C., Zheng C. DeepCAD: A deep generative network for computer-aided design models. ICCV 2021,
pp. 6752–6762.
- DOI 10.1109/ICCV48922.2021.00670 (confirmed). arXiv 2105.09492. Code https://github.com/ChrisWu1997/DeepCAD (MIT).
- Access: FULL.
- Dataset: 178,238 sketch-extrude models from ABC/Onshape via FeatureScript, 90/5/5 split, near-duplicates removed from test.
- Metrics: ACC_cmd; ACC_param with η = 3 of 256 levels; CD on 2,000 points (mean, trimmed, median ×10³); invalid ratio;
  COV/MMD/JSD.
- Results: autoencoding ACC_cmd 99.50, ACC_param 97.98, median CD 0.752, invalid 2.72%; point cloud to CAD 85.95 / 74.22 /
  10.30 / 12.08%.
- Limitations: line/arc/circle/extrude only; validity not guaranteed; 8-bit quantisation. Priority: Medium.

**[Rukhovich2025CADRecode]** Rukhovich D., Dupont E., Mallis D., Cherenkova K., Kacem A., Aouada D. CAD-Recode: Reverse
engineering CAD code from point clouds. ICCV 2025, pp. 9801–9811.
- DOI 10.1109/ICCV51701.2025.00914 (confirmed). arXiv 2412.14042. Code https://github.com/filapro/cad-recode (CC BY-NC 4.0).
- Access: PARTIAL (first ~69% of HTML).
- Training: procedurally generated CadQuery programs (text says one million, tables say 11M); one H100, ~12 h.
- Results (Table 1, median CD ×10³ / IoU % / IR %): DeepCAD test 0.16 / 92.0 / 0.4; Fusion 360 0.15 / 87.8 / 0.5; CC3D
  0.31 / 74.2 / 0.3 (Table 2). Command/parameter accuracy 83.9 / 92.1 when trained on DeepCAD (Table 7).
- Limitations: extrude-only; features thinner than quantisation fail; best-of-10 sampling. Priority: Medium.

**[Kolodiazhnyi2026cadrille]** Kolodiazhnyi M., Tarasov D., Zhemchuzhnikov D., Nikulin A., Zisman I., Vorontsova A., Konushin A.,
Kurenkov V. cadrille: Multi-modal CAD reconstruction with reinforcement learning. ICLR 2026 (per arXiv comment). arXiv
2505.22914. DOI: not confirmed. Code https://github.com/col14m/cadrille (Apache-2.0; base-model weight licence not checked).
- Access: PARTIAL (first ~93%).
- Results (Table 3): Dr. CPPO variant CD 0.17 / 0.17 / 0.47, IoU 90.2 / 85.0 / 67.9, IR 0.0 / 0.2 / 0.2 on DeepCAD /
  Fusion 360 / CC3D. RL needs only meshes (IoU reward), not sequences. SFT on 1 H100, RL on 8 H100.
- Priority: Medium.

**[Xu2024CADMLLM]** Xu J., Wang C., Zhao Z., Liu W., Ma Y., Gao S. CAD-MLLM: Unifying multimodality-conditioned CAD generation with
MLLM. arXiv 2411.04954 (2024). DOI: not confirmed. Access: PARTIAL.
- Omni-CAD: 275,717 ABC-derived models (453,220 sequences after augmentation), text, 8 views, point clouds with normals;
  licence not stated. New metrics SegE, DangEL, SIR, FluxEE (definitions in Section 2.3/2.4). Table III numbers in Section 2.3.
  Text and table disagree on Chamfer ranking. Priority: High for metrics.

**[Xu2024BrepGen]** Xu X., Lambourne J. G., Jayaraman P. K., Wang Z., Willis K. D. D., Furukawa Y. BrepGen: A B-rep generative
diffusion model with structured latent geometry. ACM TOG 43 (2024), 1–14.
- DOI 10.1145/3658129 (confirmed). arXiv 2401.15563. Code https://github.com/samxuxiang/BrepGen (non-commercial; GPL-3.0 for
  research).
- Access: FULL. Validity defined as watertight solid without broken topology (checker not named). Table 1 values in Section 2.3.
  Priority: Medium (validity baseline numbers).

**[Jayaraman2023SolidGen]** Jayaraman P. K., Lambourne J. G., Desai N., Willis K. D. D., Sanghi A., Morris N. J. W. SolidGen: An
autoregressive model for direct B-rep synthesis. TMLR (Feb 2023). arXiv 2203.13944. DOI: not confirmed. Access: METADATA.
Validity 60.3% as reported by [Xu2024BrepGen]. Priority: Low.

**[Xu2022SkexGen]** Xu X., Willis K. D. D., Lambourne J. G., Cheng C.-Y., Jayaraman P. K., Furukawa Y. SkexGen. ICML 2022. arXiv
2207.04632. DOI: not confirmed. Code licence MIT (repo). Access: METADATA. Priority: Low.

**[Xu2023HNC]** Xu X., Jayaraman P. K., Lambourne J. G., Willis K. D. D., Furukawa Y. Hierarchical neural coding for controllable
CAD model generation. ICML 2023. arXiv 2307.00149. DOI: not confirmed. Code licence: non-commercial (repo). Access: METADATA.
Priority: Low.

**[Khan2024Text2CAD]** Khan M. S., Sinha S., Sheikh T. U., Stricker D., Ali S. A., Afzal M. Z. Text2CAD: Generating sequential CAD
designs from beginner-to-expert level text prompts. NeurIPS 37 (2024), 7552–7579. DOI 10.52202/079017-0242 (confirmed). arXiv
2409.17106. Access: ABSTRACT. Dataset ~170k DeepCAD models with ~660k text annotations; repo licence "Text2CAD Community License
Agreement" (terms not read). Priority: Low.

**[Uy2022Point2Cyl]** Uy M. A., Chang Y.-Y., Sung M., Goel P., Lambourne J., Birdal T., Guibas L. Point2Cyl: Reverse engineering 3D
objects from point clouds to extrusion cylinders. CVPR 2022, pp. 11840–11850. DOI 10.1109/CVPR52688.2022.01155 (confirmed).
Code MIT. Access: ABSTRACT. As baseline in [Rukhovich2025CADRecode]: DeepCAD median CD 4.27, IoU 73.8, IR 3.9. Priority: Low.

**[Karadeniz2025MiCADangelo]** Karadeniz A. S., Mallis D., Rukhovich D., Cherenkova K., Kacem A., Aouada D. MiCADangelo:
Fine-grained reconstruction of constrained CAD models from 3D scans. NeurIPS 38 (2025), 92309–92327. DOI
10.52202/085713-2775 (Crossref record found by search). arXiv 2510.23429. Access: ABSTRACT. Multi-plane cross-sections, sketch
constraints recovered. Priority: Medium (constraint recovery is relevant to Design Intent).

### E. Datasets

**[Cherenkova2020CC3D]** Cherenkova K., Aouada D., Gusev G. PVDeConv: Point-voxel deconvolution for autoencoding CAD construction
in 3D. ICIP 2020, pp. 2741–2745. DOI 10.1109/ICIP40778.2020.9191095 (confirmed). arXiv 2101.04493. Access: ABSTRACT.
- CC3D: 50k+ pairs of CAD models and corresponding 3D scan meshes with protrusions, missing parts, smoothed edges. Licence
  and access terms not verified. Priority: Medium (only real-scan/CAD pairs at scale).

**[Dupont2022CADOpsNet]** Dupont E., Cherenkova K., Kacem A., Ali S. A., Arzhannikov I., Gusev G., Aouada D. CADOps-Net. 3DV 2022,
pp. 114–123. DOI 10.1109/3DV57658.2022.00024 (confirmed). arXiv 2208.10555. Access: ABSTRACT. CC3D-Ops: 37k+ B-reps with
operation-type and step labels per face. Licence not verified. Priority: Low.

**[Kim2020MCB]** Kim S., Chi H.-g., Hu X., Huang Q., Ramani K. A large-scale annotated mechanical components benchmark for
classification and retrieval tasks with deep neural networks. ECCV 2020, LNCS, pp. 175–191. DOI
10.1007/978-3-030-58523-5_11 (confirmed). Access: METADATA + README. Models gathered from TraceParts, 3D Warehouse, GrabCAD;
classes follow ISO ICS "Mechanical systems and components"; code MIT; model terms of source sites apply (inference). Size
not verified (from memory, unverified: about 58k models, 68 classes). Priority: Low (classification, no reconstruction GT).

**[Zhou2016Thingi10K]** Zhou Q., Jacobson A. Thingi10K: A dataset of 10,000 3D-printing models. arXiv 1605.04797. DOI: not
confirmed (arXiv only). Access: ABSTRACT + README. 10,000 printing meshes (99.6% STL) with real-world defects
(self-intersections, non-manifoldness); each "thing" has its own licence (10 open licences); tooling Apache-2.0. No CAD
ground truth. Priority: Medium (robustness test inputs).

**[Seff2020SketchGraphs]** Seff A., Ovadia Y., Zhou W., Adams R. P. SketchGraphs: A large-scale dataset for modeling relational
geometry in CAD. arXiv 2007.08506. DOI: not confirmed. Access: ABSTRACT + README. 15 million sketches with constraint graphs
from Onshape; code MIT; README states sketch creators hold copyright under Onshape Terms of Use 1.g.ii. Priority: Medium
(constraint statistics for Design Intent).

**[Cao2020MFCAD]** Cao W., Robinson T., Hua Y., Boussuge F., Colligan A. R., Pan W. Graph representation of 3D CAD models for
machining feature recognition with deep learning. ASME IDETC 2020 (DETC2020-22355). DOI 10.1115/DETC2020-22355 (confirmed).
Access: ABSTRACT + README (STEP files, pythonocc scripts; repository MIT). Size not verified. Priority: Low.

**[Colligan2022HierCADNet]** Colligan A. R., Robinson T. T., Nolan D. C., Hua Y., Cao W. Hierarchical CADNet: Learning from B-reps
for machining feature recognition. Computer-Aided Design 147 (2022) 103226. DOI 10.1016/j.cad.2022.103226 (confirmed).
Access: ABSTRACT (MFCAD++ details not read). Priority: Low.

**[Zhou2023CADParser]** Zhou S., Tang T., Zhou B. CADParser: A learning approach of sequence modeling for B-rep CAD. IJCAI 2023,
pp. 1804–1812. DOI 10.24963/ijcai.2023/200 (confirmed). Access: ABSTRACT (dataset size and licence not read). Priority: Low.

**[Ye2023NEF]** Ye Y., Yi R., Gao Z., Zhu C., Cai Z., Xu K. NEF: Neural edge fields for 3D parametric curve reconstruction from
multi-view images. CVPR 2023, pp. 8486–8495. DOI 10.1109/CVPR52729.2023.00820 (confirmed). Access: ABSTRACT. ABC-NEF is its
benchmark; composition and licence not verified. Priority: Low.

**[Whalen2021SimJEB]** Whalen E., Beyene A., Mueller C. SimJEB: Simulated jet engine bracket dataset. Computer Graphics Forum
40 (2021) 9–17. DOI 10.1111/cgf.14353 (confirmed). arXiv 2105.03534. Access: PARTIAL (dataset sections).
- 381 simulated brackets from the GrabCAD GE challenge; per design cleaned STEP, FE model, tetrahedral VTK, OBJ surface mesh,
  CSV results; four linear-static load cases with per-node X/Y/Z displacement, magnitude and von Mises stress. Licence ODC-By;
  original CAD files licensed by GrabCAD for non-commercial use.
- Relevance: closest public source for FEA meshes with CAD ground truth and displacement fields. Priority: High.

**[Hong2024DeepJEB]** Hong S., Kwon Y., Shin D., Park J., Kang N. DeepJEB: 3D deep learning-based synthetic jet engine bracket
dataset. Journal of Mechanical Design 147 (Crossref issue year 2024). DOI 10.1115/1.4067089 (confirmed). Access: METADATA. Priority: Low–Medium.

### F. Metrics and tolerances

**[Tatarchenko2019]** Tatarchenko M., Richter S. R., Ranftl R., Li Z., Koltun V., Brox T. What do single-view 3D reconstruction
networks learn? CVPR 2019, pp. 3400–3409. DOI 10.1109/CVPR.2019.00352 (confirmed). arXiv 1905.03678. Access: PARTIAL (Sec. 5.2,
App. A.3). F-score Eq. (5); thresholds of 1% and below; Chamfer perturbed by outlier layout (Fig. 9). Priority: High.

**[Knapitsch2017]** Knapitsch A., Park J., Zhou Q.-Y., Koltun V. Tanks and Temples: Benchmarking large-scale scene reconstruction.
ACM TOG 36 (2017) 1–13. DOI 10.1145/3072959.3073599 (confirmed). Access: ABSTRACT. Origin of the precision/recall F-score
(secondary: [Tatarchenko2019]). Priority: Low.

**[Cignoni1998Metro]** Cignoni P., Rocchini C., Scopigno R. Metro: Measuring error on simplified surfaces. Computer Graphics Forum
17(2) (1998) 167–174. DOI 10.1111/1467-8659.00236 (confirmed). Access: METADATA. Priority: High (acquire).

**[Aspert2002MESH]** Aspert N., Santa-Cruz D., Ebrahimi T. MESH: Measuring errors between surfaces using the Hausdorff distance.
Proc. IEEE ICME 2002, pp. 705–708. DOI 10.1109/ICME.2002.1035879 (confirmed). Access: METADATA. Priority: Medium (acquire).

**[Shakarji1998]** Shakarji C. M. Least-squares fitting algorithms of the NIST algorithm testing system. J. Res. NIST 103(6)
(1998) 633 ff. (9 pages). DOI 10.6028/jres.103.043 (confirmed). Open access (nvlpubs.nist.gov).
- Access: FULL (text extracted with pdftotext).
- Content: orthogonal-distance regression for planes and lines (centroid lies on the LSQ plane; normal from an eigenvector /
  SVD problem, Sec. 2), and LM-based fits for sphere, 2D/3D circle (3D circle initialised by plane fit, rotation, 2D fit; Sec.
  3.5), cylinder, cone, torus (distance √(g² + (f − r)²) − R, Sec. 3.8), with analytic derivatives (App. B) and an LM
  derivation (App. A). Reported: broad convergence, failures only for pathological data such as circles on collinear points;
  hardest: cylinders/cones on small patches; restart strategy for these. Used by the ASME B89.4.10 working group.
- Relevance: deterministic, standards-grade fitting reference implementable with SciPy. Priority: Critical.

**[CAxIF2014GVP]** Boy J. (PROSTEP AG; contacts Rosché P., Cheney D.), CAx Implementor Forum. Recommended Practices for Geometric and Assembly
Validation Properties, Release 4.2, 9 October 2014. https://www.mbx-if.org/home/wp-content/uploads/2024/05/rec_prac_gvp_v42.pdf.
DOI: none. Access: FULL (pdftotext). Thresholds in Section 2.5 (Sec. 4.11, 6.2). Newer release 4.6 (April 2023) exists
(secondary: web search) and was not read. Priority: Critical.

**[ISO10360-6]** ISO 10360-6:2001 GPS — Acceptance and reverification tests for CMM — Part 6: Estimation of errors in computing
Gaussian associated features. Published 2001-12-20; confirmed 2022; Cor 1:2007 (secondary: web search). Access: catalogue page
and AFNOR summary. Priority: High (standard not read).

**[ISO1101]** ISO 1101:2017 GPS — Geometrical tolerancing — Tolerances of form, orientation, location and run-out. Catalogue
page read. **[ISO2768-1]** ISO 2768-1:1989 General tolerances Part 1; withdrawn 2026-11-09, superseded by ISO 2768:2026
(catalogue page). **[ASMEY14.5]** ASME Y14.5-2018 (R2024) Dimensioning and Tolerancing; catalogue page read.

**[OCCTMeshGuide]** Open CASCADE Technology, Mesh user guide (occt3d.com/dev/doc/overview/html/occt_user_guides__mesh.html), read
2026-12-14: linear/angular deflection, DeflectionInterior, AngleInterior, relative mode.

---

## 4. Candidate algorithms for ReShape (reviewer's recommendation)

**Recommended initial implementation (no ML).**
1. *Fitting core*: NIST-ATS-style orthogonal-distance least squares for plane, sphere, cylinder, cone and torus
   [Shakarji1998], with SPFN-style closed-form estimators [Li2019SPFN] as initial values (cylinder axis from the
   null-space of segment normals; cone apex from tangent-plane intersection) and `scipy.optimize.least_squares` (method "lm"
   or "trf"). Deterministic, explainable, testable against ISO 10360-6-style reference data.
2. *Type selection*: fit all families per segment and choose by residual with a model-complexity penalty and an
   absolute-tolerance acceptance test; use the localised Hough vote of [Raffo2022] as a robust initialiser or tie-breaker on
   small and noisy segments, where both SHREC and NIST report the hardest cases.
3. *Evaluation harness* (the main recommendation of this topic):
   - Ground truth: STEP models (Fit4CAD, ABC, Fusion 360 Gallery under their licences) tessellated with
     `BRepMesh_IncrementalMesh` at several linear/angular deflections; per-triangle face labels via face correspondence, as in
     STEP-Parts [Fan2026STEPParts].
   - Metrics, both absolute (mm) and relative to bounding-box diagonal: two-sided sampled Hausdorff, RMS and mean distance
     (Metro-style, `scipy.spatial.cKDTree` for mesh→samples, `BRepExtrema_DistShapeShape` or analytic distances for
     samples→B-rep, since trimesh proximity needs the absent `rtree`); vertex residuals and facet residuals reported separately
     (vertices should be near zero, facets bounded by sag); segmentation IoU with Hungarian matching
     (`scipy.optimize.linear_sum_assignment`); type accuracy; parameter errors; `BRepCheck_Analyzer` validity; volume, area and
     centroid (`brepgprop`) against mesh mass properties with CAx-IF thresholds (1%, 0.1% of diagonal; absolute check below 20 mm
     diagonal); Chamfer and F-score only for comparison with the ML literature, with the definition stated explicitly.
   - Acceptance tolerance per model: τ = max(c·s_max, τ_abs), with s_max the estimated chord sag of the input mesh and τ_abs
     from the user's drawing tolerance (ISO 2768 class or explicit). This is a design proposal, not a published rule.
4. *Deformed geometry tests*: generate As-Is / Design-Intent pairs by applying SimJEB displacement fields or smooth synthetic
   fields to tessellated CAD; report As-Is with two-sided distance to the deformed mesh, Design-Intent with parameter error
   against the undeformed CAD and with the residual distribution.

**Alternatives.** Efficient RANSAC as a segmentation fallback only, run with fixed seeds and tuned ε tied to τ (no published
learned-vs-RANSAC comparison tuned RANSAC). Primitive growing on mesh adjacency (as in Fit4CAD's PG) for clean meshes.

**Future (ML, only where evidence supports it).** (a) A learned type classifier for ambiguous segments (SHREC M4: 0.9935
accuracy) behind a plug-in interface, always followed by least-squares refinement; (b) a learned partition for noisy scans in
the style of Split-and-Fit, whose output is then fitted classically; (c) sequence models (CAD-Recode, cadrille) only as an
optional "suggested feature tree" for extrude-dominated parts, given extrude-only coverage, non-commercial licences, and no
mesh/FEA evaluation. None can run in the current stack without adding an ML runtime.

---

## 5. Acquisition requests

| Priority | Item | Why |
|---|---|---|
| Critical | Shen Z., Zhao M., Yan D., Wang W. "Mesh2Brep: B-Rep Reconstruction via Robust Primitive Fitting and Intersection-Aware Constraints", IEEE TVCG 31 (2025) 6661–6676, DOI 10.1109/TVCG.2025.3525844, https://ieeexplore.ieee.org/document/10824954; no open copy found | Mesh-input B-rep reconstruction with explicit classical vs learned comparison; segmentation, fitting, intersection |
| Critical | ISO 10360-6:2001 (+ Cor 1:2007) "GPS — Acceptance and reverification tests for CMM — Part 6: Estimation of errors in computing Gaussian associated features", ISO/TC 213, https://www.iso.org/standard/28095.html | Reference data and accuracy criteria for testing fitting software |
| High | CAx-IF "Recommended Practices for Geometric and Assembly Validation Properties" Release 4.6 (April 2023), https://www.mbx-if.org/documents/rec_prac_gvp_v46.pdf (404 on fetch) | Check whether thresholds changed since v4.2 |
| High | Cignoni P., Rocchini C., Scopigno R. "Metro: Measuring Error on Simplified Surfaces", CGF 17(2) 1998 167–174, DOI 10.1111/1467-8659.00236; open copy possibly in IRIS CNR | Sampling-based Hausdorff/mean error definitions and accuracy |
| High | Li Y. et al. "Surface and Edge Detection for Primitive Fitting of Point Clouds" (SED-Net), SIGGRAPH 2023 Conf. Proc., DOI 10.1145/3588432.3591522, https://dl.acm.org/doi/10.1145/3588432.3591522 (403) | Edge-aware learned segmentation; baseline numbers |
| High | Romanengo C., Falcidieno B., Biasotti S. "Discretisation of the Hough parameter space ...", Math. Comput. Simul. 228 (2025) 73–86, DOI 10.1016/j.matcom.2024.08.033 (open access per Semantic Scholar) | Accumulator resolution for the Hough fitting option |
| Medium | Aspert N., Santa-Cruz D., Ebrahimi T. "MESH", ICME 2002, DOI 10.1109/ICME.2002.1035879 | Hausdorff approximation and symmetric vs one-sided error |
| Medium | ISO 1101:2017 and ISO 2768:2026 (ISO/TC 213) | Form-tolerance zone definitions; new general-tolerance classes |
| Medium | Huang J., Zhang Y., Sun M. "PrimitiveNet", ICCV 2021, DOI 10.1109/ICCV48922.2021.01506 (CVF open access returned 403) | Region-growing hybrid; high-resolution segmentation |
| Medium | Cherenkova et al. CC3D access terms; Colligan et al. 2022 (MFCAD++) full text, DOI 10.1016/j.cad.2022.103226 (open access per abstract) | Dataset licences and sizes |
| Low | Kim S. et al. MCB, ECCV 2020, DOI 10.1007/978-3-030-58523-5_11 | Dataset size and terms |

---

## 6. Open questions and contradictions

1. **Copied baselines.** HPNet's RANSAC rows and ComplexGen's E-RANSAC residual/P-coverage coincide with numbers from SPFN
   (hybrid rows using SPFN segmentation) and ParSeNet. The comparative evidence against RANSAC therefore rests on two runs
   (SPFN: default parameters, jet normals; ParSeNet: ground-truth normals, no B-spline support), both untuned.
2. **Internal inconsistencies.** SHREC 2022 text claims macro accuracy above 95% for all methods, but M2 = 0.9494. CAD-Recode
   text says one million training programs, tables 11M. CAD-MLLM text and Table III disagree on Chamfer ranking. ParSeNet
   reports both 3×256 and 64/64/128 EdgeConv widths and k = 80 and 100.
3. **Metric incompatibility.** Chamfer distances are not comparable across papers (point counts, L1/L2, mean/median, scale
   ×10² to ×10⁻⁴, normalisation cube [−1,1] vs [−0.5,0.5]); detection thresholds range from 0.5% to 10% of object size.
4. **Accuracy scale gap.** Learned residuals of ~1% of object size versus engineering checks at 0.1% (centroid) and
   tessellation sag far smaller: no learned paper reports accuracy at engineering tolerance, or on tessellated or FEA meshes.
5. **Direct vs learned verdict depends on the test.** SHREC (given segments): learned classifier best, Hough competitive in
   fitting. Fit4CAD/CAD 2023 (full pipeline, OOD): Hough reported better on Dice/TPR, but only as box plots on different
   hardware. Learned-paper tables (in-distribution): learned far better at segmentation. No independent, tuned, same-hardware
   comparison exists.
6. **Validity vs geometric accuracy.** Methods with the best Chamfer (NVDNet) have the worst topology metrics; sequence models
   are closed by construction but limited to extrusions. No method reports both engineering-level accuracy and 100% validity.
7. **Deformed geometry.** No dataset pairs deformed meshes with CAD ground truth; SHREC A9 is single-primitive only; SimJEB's
   displacement fields are the nearest resource. How to score Design-Intent reconstruction of a deformed part (parameter error
   vs residual) is not addressed in the literature found.
8. **Standards status.** ISO 2768-1:1989 is listed as withdrawn on 2026-11-09 and replaced by ISO 2768:2026; ReShape tolerance
   presets should reference the current edition once its content is checked.
9. **Licences.** ParSeNet, HPNet, CPFN and Fit4CAD repositories have no root licence file; NVDNet is GPL-3.0; CAD-Recode is
   CC BY-NC 4.0; BrepGen and HNC-CAD are non-commercial; Fusion 360 Gallery is non-commercial research only. Reuse of code or
   weights in an engineering product needs legal review.
