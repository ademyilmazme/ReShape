# P15 — C1 continuities detection in triangular meshes

| Field | Value |
|---|---|
| Citation key | DiAngelo2010 |
| Authors | Luca Di Angelo, Paolo Di Stefano (Università degli Studi dell'Aquila, Italy) |
| Title | C1 continuities detection in triangular meshes |
| Venue | Computer-Aided Design 42(9):828–839 |
| Year | 2010 |
| DOI | 10.1016/j.cad.2010.05.005 (Crossref-confirmed) |
| Local file | `references/Papers2/4. Di Angelo & Di Stefano (2010).pdf` (local only, not in Git) |
| Version read | Publisher PDF (Elsevier layout), 12 PDF pages |
| Page mapping | PDF page N = journal page 827+N (PDF p. 1 = p. 828; PDF p. 12 = p. 839). Locators below use journal pages. |
| Pages read | All 12 (pp. 828–839): text layer for prose; pp. 829, 830, 831, 832, 833, 834, 836, 837, 838 rendered and viewed for equations, merit function and every TPRR value. Fig. 6 (p. 835) and all other figures (Figs. 1–11) were rendered and inspected. |
| Review status | Fully reviewed |

**Reading note.** Equations were taken from rendered page images (pp. 829, 830, 831, 833). TPRR values and threshold values were read from the figure panels (small print; the Wang threshold in Fig. 5 is hard to read and is reported with that caveat). The reviewer checks in Sec. 9.2 and 14 are small NumPy scripts kept outside the repository, not part of the paper.

## 1. Problem addressed

Detect C1 discontinuities ("ridge", "sharp" points) in a triangle mesh (p. 828). The authors argue that existing indicators depend on point typology, mesh resolution, uniformity of triangle shape and error in point location, and that some cannot tell a sharp point from points inside a band around it (abstract, p. 828; Sec. 2, pp. 829–830). The proposed method replaces "detect the discontinuity" by "test whether the h-ring neighbourhood is consistent with a smooth surface" (Sec. 4, p. 830). Four published indicators are re-implemented and compared (Benkő–Várady, Jiao–Alexander, Vieira–Shimada, Wang; Sec. 2, p. 830).

The paper concerns **non-tangent** surface junctions (ridges, corners, "band points" on scanned chamfers). It says a ridge is a place "where two different non-tangent surfaces meet" (Sec. 1, p. 828). It does not treat tangent (G1) edges as a separate class, and it does not mention fillets as something to detect (fillets and chamfers appear only as the physical reason why real scanned ridges are bands, Sec. 6.2, p. 835).

## 2. Proposed methodology

1. Estimate the vertex normal n with the medial-quadric method, chosen because it is independent of triangle shape and size (Sec. 3, p. 830).
2. Fit a 3-coefficient paraboloid ζ = aξ² + bξψ + cψ² (Eq. 5) in the local frame (origin at p, ζ along n) by least squares to p and its h-ring neighbours (Sec. 4, p. 830).
3. For each triangle T_i of the h-ring, compare the measured dot product ν_i·n with the value expected if the surface were the paraboloid (Eq. 4). The result is the sharpness indicator SHI_i.
4. Average over the n_t triangles of the h-ring: the Smoothness Indicator SmI(p) = mean SHI_i. A point is smooth if SmI is below a threshold (Sec. 4, p. 830).
5. h: 1-ring for synthetic meshes whose points lie exactly on ridges; 2-ring for scanned meshes (Sec. 4, p. 830; Sec. 6.2, p. 836); 3-ring for the noisier meshes of Fig. 11 (p. 838).
6. Threshold: not fixed. For the synthetic comparison it is chosen per method by maximising a merit function F (Eq. 6) built from counts of ridge, end-ridge, corner and band points. No ground-truth labels are used in F (Sec. 5, pp. 831–832).

## 3. Mathematical foundation

### 3.1 Notation

| Symbol | Meaning | Where |
|---|---|---|
| p | mesh vertex under test | throughout |
| T_i, ν_i | triangle of the h-ring and its unit normal | Eq. 4 |
| b_i | barycentre of T_i | Eq. 4, Fig. 1 |
| n | estimated unit normal at p (medial quadric) | Sec. 3, p. 830 |
| Γ_i | paraboloid approximating the h-ring of p | Eq. 5 |
| k_i | curvature of Γ_i at p in the normal section containing b_i | Eq. 4 |
| h | order of the neighbourhood (rings) | Sec. 4 |
| τ, λ, W, μ_mesh | Wang's smoothness indicator, window radius, window function, mean edge length | Eq. 1 |
| A, λ1≥λ2≥λ3, Ψ, α, β | Jiao–Alexander matrix, its eigenvalues, angle threshold, derived reference values | Eq. 2 |
| k_1 | largest principal curvature (Vieira–Shimada) | Eq. 3 |

### 3.2 Equations printed in the paper

- Eq. 1 (Wang's indicator, cited): τ(p) = (1/λ) max_{i,j} W(p,T_i) W(p,T_j) (1 − ν_i·ν_j), with λ = μ_mesh for regular and 1.5 μ_mesh for irregular meshes; W = 1 if d(p,T_i) ≤ λ, else 0 (p. 829).
- Eq. 2 (Jiao–Alexander, cited): A = Σ_i w_i ν_i ν_i^T over the 1-ring; corner if λ3 ≥ β·max(λ1−λ2, λ2−λ3) or full rank; ridge if λ2 ≥ α·λ1 or rank two; smooth otherwise; β = cot Ψ, α = tan²(Ψ/2) (p. 829).
- Eq. 3 (Vieira–Shimada, cited): μ_mesh,p · |k_1| > threshold; they use 0.1 (p. 829).
- Eq. 4 (proposed): SHI_i(p,T_i,h) = | 1 − (ν_i·n) / sqrt(1 − ‖p − b_i‖² · k_i²) | (p. 830).
- Eq. 5: ζ = aξ² + bξψ + cψ², coefficients by least squares over p and its neighbours (p. 830).
- SmI(p) = (1/n_t) Σ_{i=1..n_t} SHI_i(p,T_i,h) (unnumbered, p. 830).
- Eq. 6 (merit function): F = w_ec n_ec + w_ch n_ch + w_co n_co + w_bp n_bp with w_ec = 0.25 (end-ridge), w_ch = 1.0 (ridge), w_co = 0.25 (corner), w_bp = −0.5 (band points). A band point has more than three non-smooth points in its 1-ring. A ridge point has exactly two non-smooth 1-ring neighbours on the same ridge (pp. 831–832).
- Eq. 7: TPRR = (N_v − N_fp − N_fn)/N_v (%) (p. 833).

### 3.3 Reviewer derivations (checked numerically)

**R1. Meaning of Eq. 4 (reviewer derivation).** If p lies on a smooth surface, n and k_i are exact, and the triangle is such that the surface through p, q, r has the normal-section circle of curvature radius 1/k_i, then the facet tilt satisfies ν·n = sqrt(1 − d²k²) with d the chord half-length. For a circle sampled at vertices this holds exactly (chord half-length d = R sin(α/2), tilt α/2). Eq. 4 is therefore the relative error between the observed facet tilt and the tilt a discretised circle of curvature k_i would produce, using the distance to the barycentre as the half-chord. This is the same physical relation as ReShape's θ = 2 arccos(1 − s/R) (facet angle from chord sag and radius), expressed through |p − b_i| k_i instead of s/R.

**R2. SHI is not zero on exact smooth data for non-equilateral triangles (reviewer derivation, numerical check).** For a sphere of radius R with vertex p, the plane of a triangle (p, q, r) on the sphere has ν·n = h/R, where h is the distance from the sphere centre to the plane. Then sqrt(1 − |p − b|²/R²) equals h/R only if |p − b| equals the circumradius of the triangle. That holds for the centroid only when the triangle is equilateral. Numerical check with exact n and exact k_i (reviewer script `shi_aniso.py`, not kept in the repository):

| Exact surface, vertex p, single triangle | SHI_i (reviewer computation) |
|---|---|
| Sphere, equilateral triangle | 2×10⁻¹⁵ |
| Sphere, vertex angle 30°, edge angles 20° and 20° | 0.0094 |
| Sphere, vertex angle 30°, edge angles 40° and 7° | 0.121 |
| Sphere, vertex angle 10°, edge angles 60° and 5° | 0.669 |
| Cylinder, facet angle 13.9°, long triangle (length/R = 20) | 0.0073 |
| Cylinder, facet angle 27.8°, long triangle | 0.029 |
| Cylinder, facet angle 60°, long triangle | 0.134 |

The cylinder rows use a long thin triangle with one edge along the axis. The expected tilt then uses a near-zero normal-section curvature along p→b, while the real facet is tilted by half the angular step. These values are per triangle with exact n and k_i; the paper averages over the ring and fits a quadric, so the real SmI on such meshes will differ. They show that Eq. 4 is shape-sensitive for thin triangles and does not vanish on exact smooth data. The paper does not test long thin triangles (Sec. 6).

## 4. Inputs and outputs

- Input: triangle mesh (or point cloud with connectivity). Synthetic meshes with points exactly on ridges and real scanned meshes (Sec. 6).
- Needs: vertex normal, a neighbourhood of order h.
- Output: per-vertex SmI value and a binary smooth / non-smooth label. Non-smooth points are further labelled ridge / end-ridge / corner / band only for scoring through F (Fig. 2, p. 831). There is no edge (not vertex) output, no sharp/tangent distinction, no feature curves.

## 5. Algorithm steps

No pseudocode. Steps as in Sec. 2 above. Software: original C++ code built on an in-house library of the University of L'Aquila (Sec. 6, p. 832). No code release is stated.

## 6. Computational complexity

Not discussed. No timings are reported. The quadric fit is local to the h-ring, so cost is linear in the vertex count (reviewer interpretation).

## 7. Accuracy and robustness (as reported)

- Claimed advantage: SmI is less sensitive to dispersion of triangle size than the four other methods, on synthetic meshes where thresholds are set by F (Conclusion, p. 838).
- Fandisk: "there is not a single threshold value which has an absolute validity"; the threshold is a window inside which false positives and true C1 continuities are recognised together (Sec. 6.1, p. 835). The ridge circled yellow in Fig. 5 is not completely recognised at the F-optimal threshold.
- Neighbourhood order: for noisy meshes h > 1 is required, but accuracy of discontinuity localisation decreases as h grows; 2-ring is "the best compromise" for the two real test cases (Sec. 6.2, p. 836).
- On scanned meshes the F criterion does not apply, because real ridges are bands of points; thresholds were then chosen by eye (Sec. 6.2, pp. 835–836). The authors list an automatic threshold for scanned meshes as future work (Sec. 7, p. 838).
- Noise: with Gaussian noise σ = μ_mesh/20 and μ_mesh/10 added to the real mesh of Fig. 7, "only the Wang method reaches a level of performance comparable with" SmI (p. 837, Fig. 11). The other three show many false detections in the figure.
- Mesh-resolution dependence is stated qualitatively only: the indicators vary with mesh dimension and dispersion on curved surfaces (Sec. 5, p. 831). No sweep over resolution is reported.

### Thresholds used (T.v. = threshold value of the method)

| Test (figure) | Ours | Benkő–Várady | Jiao–Alexander (Ψ) | Vieira–Shimada | Wang (λ, κ) |
|---|---|---|---|---|---|
| Two cylinders (Fig. 3) | 0.03 | 0.0145 | 8° | 0.07 | λ = μ_mesh, κ = 0.08 |
| Mechanical part (Fig. 4) | 0.02 | 1.15 | 16° | 0.67 | λ = 1.5 μ_mesh, κ = 9×10⁻³ |
| Fan disk (Fig. 5) | 0.0285 | 1.4 | 22.5° | 0.4619 | λ = μ_mesh, κ = 4.45×10⁻³ (small print) |
| Scanned part (Fig. 8) | 0.04 | 0.05 | 12° | 0.33 | λ = μ_mesh, κ = 0.05 |
| Turbine blade (Fig. 10) | 0.04 | 0.009 | 14° | 0.25 | λ = μ_mesh, κ = 0.3 |
| Oil pump (Fig. 6) | 0.09 | 0.4 | 24° | 1.0 | λ = 1.5 μ_mesh, κ = 1×10⁻⁴ |
| Noisy scan σ = μ/20 (Fig. 11) | 0.2 (h = 3) | 0.06 | 22° | 0.5 | λ = 1.5 μ_mesh, κ = 0.035 |
| Noisy scan σ = μ/10 (Fig. 11) | 0.25 (h = 3) | 0.1 | 28° | 0.67 | λ = 1.5 μ_mesh, κ = 0.0475 |

The paper's own threshold for SmI varies by a factor of 10 between meshes (0.02 to 0.25). No rule is given to predict it.

## 8. Experimental methodology and results

TPRR = (N_v − N_fp − N_fn)/N_v. Because the ridge points are a small fraction of N_v, TPRR near 99 % can be obtained with few errors; differences of 0.05 % between methods in Figs. 4–5 are small (reviewer interpretation). Thresholds were optimised per method by F, which uses no ground truth but needs the 1-ring ridge structure.

| Test | Data | What is shown | Reported result |
|---|---|---|---|
| Fig. 3 | Two perpendicular cylinders, synthetic [7], regular mesh, ridge points exact | TPRR per method | Ours 100 %; Benkő–Várady 99.86 %; Jiao–Alexander 99.98 %; Vieira–Shimada 100 %; Wang 89.52 % |
| Fig. 4 | "Mechanical part" (Hoppe), coarse mesh, strongly varying triangle size | TPRR | Ours 100 %; Benkő–Várady 98.63 %; Jiao–Alexander 99.47 %; Vieira–Shimada 98.74 %; Wang 51.21 % |
| Fig. 5 | Fan disk (Hoppe), uniform mesh | TPRR; false positives (yellow rings) and false ridges (blue rings) | Ours 99.24 %; Benkő–Várady 99.20 %; Jiao–Alexander 99.21 %; Vieira–Shimada 99.10 %; Wang 89.71 %. All methods show false positives and two false ridges |
| Fig. 6 | Oil pump (Hoppe) | Qualitative; no TPRR ("difficult to identify an objective reference", p. 835) | Not quantified. Figure inspection: ours, Jiao–Alexander and Vieira–Shimada mark similar ridge chains; Benkő–Várady adds dense clusters on one curved face; Wang marks very large areas of the part (false positives) |
| Figs. 7–8 | Optical scan of a part with five surface types; deviation from ideality max 0.651, mean 0.044, STD 0.047 mm; mesh size not stated | Indicator maps and detections, h = 2 | Ours, Jiao–Alexander, Wang "discriminate well"; Benkő–Várady and Vieira–Shimada visibly worse (p. 836) |
| Figs. 9–10 | Turbine-blade leading edge, 0.25 mm resolution, 251,506 triangles; deviation max 0.442, mean 0.030, STD 0.078 mm | Detections | All methods "show a similar performance"; ours has two flagged zones (a ridge ending in a smooth region; defects detected as C1) |
| Fig. 11 | Real mesh of Fig. 7 plus Gaussian noise σ = μ_mesh/20 (max dev. 0.472, mean 0.124, STD 0.155 mm) and μ_mesh/10 (1.11, 0.221, 0.279 mm) | Detections | Only Wang comparable with ours; the other three give scattered false positives |

No test uses a CAD tessellation (STL from a CAD kernel), long thin triangles, a fillet, or a tangent edge with a known ground truth.

## 9. Limitations

### 9.1 Stated by the authors
- No single threshold has absolute validity; it is the critical factor in every method (Sec. 6.1, p. 835).
- The F criterion fits only meshes whose ridges are perfect point chains (synthetic). On scans, an automatic threshold is open (pp. 835, 838).
- Larger h is needed under noise and reduces localisation (p. 836).
- Wang's and Jiao–Alexander's behaviour in their re-implementation may differ from the originals because normals and curvatures are estimated differently (Sec. 3, p. 830).
- C2 discontinuities are future work (p. 838).

### 9.2 Observed by the reviewer
- **No tangent (G1) class.** The method answers "smooth or not". A G1 junction between a plane and a cylinder is smooth by definition; the paper never tests whether SmI separates it from sharp edges. The paper says real ridges are chamfers or edge fillets (Sec. 6.2, p. 835) but treats the resulting band only as a set of "non-smooth" points; it does not test whether the smooth blend itself is classified as smooth.
- **Smooth-surface baseline is not exact (R2).** Eq. 4 is zero on exact data only for equilateral triangles; CAD tessellations contain long thin triangles on cylinders and cones, and the paper never tests them.
- **Test meshes are isotropic or moderately dispersed.** The "Mechanical part" has dispersion in triangle size, but no mesh with strongly anisotropic triangles and no mesh with 1–3 facets across a curved face is evaluated against ground truth. The fan disk and oil pump are standard graphics benchmarks, not CAD kernel output.
- **Threshold chosen by an oracle-like criterion.** F maximises ridge length with a penalty for bands; it needs well-formed ridge chains and rewards connectivity. The reported thresholds therefore overstate what a fixed threshold would achieve.
- **TPRR is dominated by true negatives**, so 99 % values hide the number of missed ridge points. Precision and recall are not given.
- **No mesh-resolution experiment**, although resolution dependence is the paper's stated motivation. One resolution per model.
- **No numerical results for the "less sensitive to mesh dimension dispersion" claim** beyond TPRR in Fig. 4 (one mesh).
- Typesetting: the Fig. 2 panel (d) is labelled "(a)" in print (p. 831); no effect on content.

## 10. Relevance to ReShape (reviewer interpretation)

The paper is the requested evidence for the edge classifier, and it **does not validate** the proposed tessellation-aware classifier. What it does supply:
- A published argument, with real numbers on 6 meshes, that fixed dihedral/curvature thresholds are unreliable and that a smoothness test must compare the observed facet tilt with a tilt predicted from a local smooth model. This is the same idea as ReShape's θ/2 signature (facet angle from sag and radius), so it supports the principle.
- A concrete alternative formulation (Eq. 4) that predicts the tilt from a fitted quadric rather than from a hypothesised cylinder or circle. It handles any curvature, but it needs a good vertex normal and a quadric fit. On CAD tessellations with 1–3 facets across a fillet the h-ring contains few vertices, and the fit is underdetermined (reviewer interpretation).
- A merit function F that gives an unsupervised threshold on synthetic ridges; it needs ridge chains and is not usable for tangent edges.

For ReShape the critical gap is the tangent-edge case. See Sec. 14.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

- NumPy/SciPy: yes. Per vertex: build the h-ring, medial-quadric normal (generalised eigenproblem on 9 or 3 unknowns), 3-parameter LSQ, Eq. 4 per triangle. Vectorised batch solves are possible with `numpy.linalg.lstsq` on padded rings; a Python loop over 10^5 vertices is slow but workable.
- trimesh: `vertex_neighbors`, `faces`, `face_normals`, `triangles_center` give all ingredients. No rtree needed for ring queries (adjacency from `mesh.vertex_neighbors` / `mesh.face_adjacency`).
- OpenCascade: not needed.
- Custom work: medial-quadric normal (about 20 lines), h-ring by BFS, merit function F (optional). Eq. 4 would have to be adapted to the edge level for ReShape (see 14.3).

## 12. Key cited references worth following

| Reference (as cited) | Why | DOI status |
|---|---|---|
| Vieira M, Shimada K. Surface mesh segmentation and smooth surface extraction through region growing. CAGD 22(8):771–792, 2005 | Source of the μ_mesh·\|k_1\| > 0.1 indicator and region growing that ReShape's merge test cites as Vieira2004/2005 | 10.1016/j.cagd.2005.03.006 (Crossref-confirmed) |
| Jiao X, Bayyana NR. Identification of C1 and C2 discontinuities for surface meshes in CAD. CAD 40(2):160–175, 2008 | Edge/vertex labelling by four indicators with eight thresholds, designed for CAD meshes; discussed in Sec. 2, p. 829 | 10.1016/j.cad.2007.10.005 (Crossref-confirmed) |
| Benkő P, Várády T. Segmentation methods for smooth point regions of conventional engineering objects. CAD 36(6):511–523, 2004 | Planarity indicator, statistical thresholds (P21) | 10.1016/s0010-4485(03)00159-3 (Crossref-confirmed) |
| Wang CCL. Incremental reconstruction of sharp edges on mesh surfaces. CAD 38(6):689–702, 2006 | Wang indicator, the only competitor comparable under noise | DOI not confirmed |

## 13. Open questions and items needing verification

1. Does SmI (or any local smoothness test) separate a G1 edge from a C0 edge on CAD tessellations with long thin triangles and 1–3 facets across the fillet? Not answered here.
2. How is the medial-quadric normal computed for h = 1 when a vertex has only 5–6 neighbours (the quadric has 9 unknowns in Benkő–Várady's form; the paper says "3 coefficient quadric" for curvature, Sec. 3)? Not specified.
3. How is k_i obtained in Eq. 4 when the barycentre direction is not a principal direction? "Normal section which contains b_i" is stated; the formula (Euler) is not given.
4. Mesh sizes of the synthetic benchmarks (vertex counts) are not stated.
5. Source or availability of the "mechanical part", "fan disk", "oil pump" meshes: Hoppe's collection [31]; the URL in the reference list is an old Caltech address and was not checked.
6. The Wang threshold in Fig. 5 is printed small; the value 4.45×10⁻³ is the reviewer's reading.

## 14. Impact on the ReShape Phase 1 findings

### 14.1 Open questions addressed

| Q | Answer level | Evidence |
|---|---|---|
| Q1 (does a tessellation-aware classifier separate sharp from smooth on real CAD exports?) | **Only bears on it.** No CAD-kernel tessellation, no tangent class, no anisotropic mesh. | Sec. 6 test list (Figs. 3–11, pp. 832–838). Supports the principle (predict facet tilt from local curvature, Eq. 4) but not the claim. |
| Q8 (fillets 1–3 facets wide) | **Not addressed.** Fillets appear only as the physical cause of band points on scans (Sec. 6.2, p. 835). | — |
| Q19 (angle at which a fitted-surface intersection is safe) | **Only bears on it.** | Detection thresholds depend on h and mesh; the SmI threshold varies 0.02–0.25 (table in Sec. 7). No angle in degrees is given for SmI. Jiao–Alexander's Ψ = 8°–28° is the nearest angular figure (Figs. 3–11), and it varies by a factor of 3.5 between meshes. |

### 14.2 Confirms or contradicts

- **Confirms** that single thresholds fail across meshes: "there is not an only value for the threshold index which may yield good results in every case" (Sec. 5, p. 831); "there is not a single threshold value which has an absolute validity" (p. 835). The Jiao–Alexander angle needed 8°, 16°, 22.5°, 12°, 14° on five meshes (Figs. 3, 4, 5, 8, 10). Consistent with ReShape's finding that smooth-face facet angles up to 13.9° overlap a 10° sharp edge.
- **Confirms the principle**, not the implementation, of the tessellation-aware classifier: comparing observed tilt with a tilt predicted from curvature is the paper's winning idea (Eq. 4, R1).
- **Does not validate** the θ/2 signature on real CAD exports. The paper's proposed classifier outperformed others by a few tenths of a percent TPRR on two of three benchmarks (Fig. 5: 99.24 % vs 99.20/99.21/99.10 %), and fully on Fig. 4 (100 % vs 98.63–99.47 %, Wang 51.21 %).
- **Reviewer proxy experiment (2D analogue, script `shi2d.py`, not the paper's medial-quadric 3D method).** Polyline vertices, one-parameter parabola fitted by least squares through p, h = 2, normal from length-weighted edge normals. Mean SHI at the vertex:

  | Case | h = 1 | h = 2 |
  |---|---|---|
  | Circle, facet angle 13.9° | 0.0002 | 0.0060 |
  | Circle, facet angle 27.8° | 0.0039 | 0.3045 (fit artefact) |
  | Sharp turn 10° | 0.0001 | 0.0044 |
  | Sharp turn 20° | 0.0010 | 0.0190 |
  | Sharp turn 45° | 0.0336 | 0.1824 |
  | Tangent plane to arc, three 30° facets, junction vertex / next arc vertex | 0.0003 / 0.0054 | 0.0383 / 0.2085 |
  | Tangent plane to arc, six 15° facets, junction / next | 0 / 0.0003 | 0.0088 / 0.0097 |

  Reading (reviewer interpretation, indicative only): with h = 1 a 10° sharp edge is invisible; with h = 2 a 10° sharp edge (0.0044) scores below a smooth 13.9° circle (0.0060); at a coarse tangent junction (three 30° facets) the arc-side vertex scores 0.2085, higher than a 45° sharp edge (0.1824). A smoothness test of this type will not by itself separate tangent coarse fillets from sharp edges. This supports the need for ReShape's run-based, edge-level logic. It does not show that ReShape's classifier works; that needs its own experiment.

### 14.3 Recommendation change

No change of the edge-classification recommendation. Keep the tessellation-aware classifier and **keep it labelled UNVALIDATED**. Concrete additions:
- Use Eq. 4 as one possible predicted-tilt feature, evaluated per edge: replace the facet-angle prediction θ = 2 arccos(1 − s/R) by the exact smooth-surface tilt of the fitted local quadric when R is not known from a circle fit. Accept only if the R2 anisotropy bias is checked first; on long thin triangles use the Gauss-map circle on facet normals (R-free) instead of |p − b|-based predictions.
- The paper's merit function F is a useful, ground-truth-free way to set a threshold on meshes with exact ridge chains (CAD tessellations are such meshes). Candidate for a threshold-calibration step; it fails for tangent edges, which need the θ/2 test.
- Do not adopt SmI as the primary classifier: it is vertex-based (ReShape needs edge runs), has no tangent class, and its smooth baseline is not zero on thin triangles (R2).

### 14.4 Implementable with the current stack?

Yes (NumPy/SciPy, trimesh adjacency). Missing: nothing external. Custom code only.

### 14.5 Still needs experimental verification

1. On the ReShape CAD-tessellation test set with ground-truth edge labels from the B-Rep (sharp / tangent / none): per-edge precision and recall of (a) ReShape θ/2 run classifier, (b) SmI h = 1, 2, 3, (c) a single dihedral threshold, versus facets across fillet (1, 2, 3, 5), chord tolerance and triangle aspect ratio.
2. SmI on exact CAD tessellations of cylinders with aspect ratios 1, 5, 20 (R2 predicts SHI up to 0.03 at 27.8° and 0.13 at 60° facet angle).
3. Tangent-edge cases: plane–cylinder, cylinder–cylinder, plane–cone junctions at coarse deflection.
4. F as a threshold selector on CAD tessellations: does it pick a threshold that separates the three classes?

## Reviewer scripts (working scripts, not kept in the repository)

`shi2d.py` (2D proxy), `shi_aniso.py` (R2) (reviewer working scripts, not kept in the repository).
