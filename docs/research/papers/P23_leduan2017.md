# P23 — A primitive-based 3D segmentation algorithm for mechanical CAD models

| Field | Value |
|---|---|
| Citation key | LeDuan2017 |
| Authors | Truc Le, Ye Duan (Department of Computer Science, University of Missouri–Columbia, USA) |
| Title | A primitive-based 3D segmentation algorithm for mechanical CAD models |
| Venue | Computer Aided Geometric Design 52–53:231–246 (published version); the file read is the "Accepted Manuscript", PII S0167-8396(17)30025-0, "To appear in" CAGD, preprint dated 22 February 2017 |
| Year | 2017 |
| DOI | 10.1016/j.cagd.2017.02.009 (Crossref-confirmed: vol. 52–53, pp. 231–246) |
| Local file | `references/Papers2/6. Le & Duan (2017).pdf` (local only, not in Git) |
| Version read | **Accepted manuscript** (unedited, before copyediting and typesetting; the publisher states that errors may be corrected in the final version). 17 PDF pages: cover sheet, 14 pages of text and figures, 2 pages of references |
| Page mapping | PDF p. 1 = Elsevier cover sheet; PDF page N (N ≥ 2) = manuscript page N−1 (printed number at the foot of the page). Journal pages 231–246 cannot be mapped. Locators below use manuscript pages. |
| Pages read | All 17. Text layer for all pages (equations (1a)–(1c) are simple and were read from the text). Pages 7, 10 (symbols of the parameters), 12 and 14 (Tables 1 and 3, Figs. 10, 12, 13) rendered and viewed; Table 2 read from the text layer (row sums checked). All figures (Figs. 1–14) were rendered and inspected. |
| Review status | Fully reviewed |

**Reading note.** The numerical comparison in Tables 1–3 was read from rendered images. The summary statistics in Sec. 8 (wins, means) are the reviewer's own computation from Table 1 (reviewer script `t1.py`, not kept in the repository).

## 1. Problem addressed

Segment a mechanical CAD model, given as a mesh or a point cloud, into regions each belonging to a plane, cylinder, cone, sphere or torus (extendable to surfaces of revolution), robustly and without the local-optimum failures of RANSAC-based detection (abstract, p. 1; Sec. 1, pp. 1–3). Compared methods: Efficient RANSAC (Schnabel et al. [1], P05) and GlobFit (Li et al. [2], P08).

## 2. Proposed methodology

Three ideas (Sec. 1, p. 3):
1. **Major orientations first.** A mechanical model has a limited number (usually 1 to 3) of dominant axes to which all primitives are parallel or orthogonal. They are found from the Gaussian image of the normals as poles (planes) and rings (cylinders, cones, tori), early in the pipeline (Sec. 3.2, pp. 6–7).
2. **Dimension reduction.** Slice the model orthogonally to each major axis; detect 2D circles in each slice image; group co-axial circles; read cylinders, cones, spheres and tori off the **profile curve** (radius versus axial position): lines for cylinder and cone, circular arcs for sphere (centre on the axis) and torus (centre off the axis) (Sec. 3.4, pp. 7–8).
3. **Set cover.** Generate an over-complete set of planar and circular primitives and choose a minimal subset that covers all planar patches (Sec. 3.5, pp. 8–9).

The authors' argument for item 2 (Sec. 1, p. 3): to find a cylinder (5 DOF) among 100 points with 20 % outliers by minimal samples, the probability that a random 5-tuple is all inliers is C(80,5)/C(100,5) = 24,040,016/75,287,520 = 31.93 %; for a 2D circle (3 points) it is C(80,3)/C(100,3) = 82,160/161,700 = 50.81 %. (Reviewer: both numbers reproduce. The comparison assumes the minimal sample for a cylinder is 5 unoriented points; Efficient RANSAC uses two points with normals for a cylinder and a sphere (P05 review, Sec. 5 table), so the advantage claimed is overstated for the compared method (reviewer interpretation).)

## 3. Mathematical foundation

Few equations. Notation of the optimisation:

| Symbol | Meaning | Where |
|---|---|---|
| P | set of planar patches (the elements to cover) | Sec. 3.5, p. 8 |
| H | set of hypothetical primitives (planar patches and circular primitives) | p. 8 |
| x_i ∈ {0,1} | primitive i selected | Eq. (1b) |
| ε, α, τ | distance tolerance, normal tolerance, slice thickness | pp. 6, 10 |

- **Eq. (1a):** minimise Σ_{i=1..|H|} x_i. **(1b):** x_i ∈ {0,1}. **(1c):** Σ_{i : p ∈ H_i} x_i ≥ 1 for every patch p ∈ P (p. 8). This is the unweighted minimum set cover; the authors justify it by minimum description length.
- A patch belongs to a hypothetical primitive if a majority (e.g. 80 %) of its points satisfy the distance (ε) and normal (α) tolerances (p. 8).
- Solution: LP relaxation followed by randomised rounding [57] (pp. 8–9).
- Poles: mean-shift clustering on the Gaussian sphere, histogram initialisation on an equal-area partition into 1,600 regions (Leopardi [43]), stability check by about 20 random perturbations (p. 6). Rings: choose three normals at random (about a million triples), compute the plane through them, and map each plane's orientation to a point on a second Gaussian sphere; the rings become poles there and the same mean-shift is applied (pp. 6–7). Each candidate orientation is verified by projecting the points on the plane perpendicular to it and asserting a circle in the projection image (p. 7).
- Axis location and refinement: line fit through the circle centres of a connected component (p. 8).
- Profile curve: radius of each circle versus the z-value of its centre; the average angle between the 3D normals of the associated points and the major orientation serves as the gradient (p. 8). Arcs are extracted first (circle detector [53]); lines by region growing on radius, centre displacement and average angle (p. 8).
- Final fitting of each circular primitive by the method of **Lukács, Martin, Marshall [55] (ECCV'98, P07)**, "known to be better than traditional least-squares fitting due to its robustness to noise and degeneration" (p. 8).
- Surfaces of revolution: normal variation of the profile curve (angle between lines fitted to the left and right neighbours, normalised to [0,1]); critical points are local maxima above 0.4; pieces fitted by lines, arcs or cubic splines (p. 14).

No reviewer derivations were needed; the combinatorial probabilities above were recomputed by hand.

## 4. Inputs and outputs

- Input: point cloud (mesh vertices) with normals. 18 models downloaded from AIM@SHAPE and Archive3D, 212,365 to 1,900,511 points (Table 2). The models are described as scanned or noisy ("real scanned models", "a significant amount of noise on both the points' positions and the normals", p. 10); whether any is a CAD tessellation is not stated.
- Output: segmentation of the points into primitives with type and parameters (axis location and direction), unlabelled points possible (gold in the figures).

## 5. Algorithm steps (Algorithm 1, p. 4; Sec. 3)

1. **Over-segmentation** into planar patches by variational shape approximation [13] with region growing from random seeds; a neighbour joins a patch if its normal deviates by at most α from the seed normal; crest lines [42] block growth across primitives (Sec. 3.1, p. 6).
2. **Major orientation estimation** (poles, rings) as in Sec. 3 above (Sec. 3.2).
3. **Plane detection:** patches orthogonal to a major orientation are grouped; the z-values of patches along the orientation are clustered to give planes (Sec. 3.3, p. 7).
4. **Over-complete circular primitives** (Sec. 3.4): slice along each major axis (thickness τ = ε, at most 200 slices per orientation); remove points whose normals are parallel to the axis (already in planes); project each slice's points to an image; detect circles with the authors' detector [53] (claimed more robust than Hough or RANSAC); group adjacent circles with nearby centres into connected components; fit a line to the centres (axis); construct the profile curve; extract arcs, then lines; compute parameters of each circular primitive and fit with [55]; a 3D check of distance and normal errors removes spurious primitives.
5. **Set cover optimisation** (Sec. 3.5).
6. (Optional) **Boundary refinement:** grow the final primitives into unlabelled regions with distortion-minimising flooding [13, 16] under the ε and α constraints, then smooth boundaries between neighbouring primitives by graph cut [58] (Sec. 3.6, p. 9).

## 6. Computational complexity

No asymptotic analysis. Measured times (Table 2, p. 12): PC with Intel Core i5 3.2 GHz and 8 GB RAM; "unoptimized" MATLAB, sequential. Total time 88.72 s (cover-rear, 990,663 points) to 595.50 s (mechanical part, 529,006 points); "less than 10 minutes to completely segment a 1M-point model" (p. 10). The most expensive stage is circle detection (stage IV, 20.27 s to 277.55 s); next orientation estimation (stage II, 9.63 s to 270.39 s), profile-curve analysis (up to 138.36 s) and boundary refinement (up to 112.82 s). The authors state that the time depends on model complexity rather than size and that orientation estimation and circle detection can be parallelised (p. 10). No timings are reported for RANSAC or GlobFit, so "much faster than GlobFit" (p. 3) is not supported by a table (reviewer observation).

## 7. Accuracy and robustness (as reported)

### 7.1 Parameters

| Parameter | Value | Where |
|---|---|---|
| ε (distance tolerance) | 0.5 % of the diagonal of the bounding box, all models | pp. 6, 10 |
| α (normal tolerance) | 20°, all models | p. 10 |
| τ (slice thickness) | ε (the text also states τ = ε = 0.5 % of the diagonal), giving at most 200 slices per orientation | pp. 7, 10 |
| Patch membership | majority, e.g. 80 % of points | p. 8 |
| Pole/ring sampling | about 10⁶ random triples, 1,600 equal-area bins, 20 perturbations | p. 6–7 |
| Critical-point threshold (revolution) | 0.4 on normalised normal variation | p. 14 |
| Other methods | default parameters | p. 10 |

For a model with a 200 mm bounding-box diagonal ε is 1 mm (reviewer arithmetic). Features closer than this to the fitted primitive are not resolved by the tolerance test.

### 7.2 Results and robustness

- On Table 1: "coverage over at least 90 percent of the model, distance error less than 0.5 percent of the diagonal and normal error less than 10°" (p. 10). The reviewer's reading of Table 1 supports the first and third (minimum coverage 93.77 %, maximum normal error 9.11°) and the second if "×10⁻³" is a fraction of the diagonal (maximum 3.60×10⁻³; the unit of the distance error is not stated).
- Noise on the "joint" model, σ = 0 to 0.2 (Table 3, Fig. 11): ours stays at 12 primitives up to σ = 0.02 where RANSAC finds 13 and 14; at σ = 0.2 ours finds 40 primitives and RANSAC 112; coverage 67.54 % versus 60.14 % at σ = 0.2. The unit and definition of σ are not stated in the text ("noise level σ", p. 10).
- Orientation estimation survives heavy noise: "even when heavily corrupted (σ = 0.2), our model's major orientations are still correctly estimated" (p. 10).

## 8. Experimental methodology and results

Metrics (p. 10): number of primitives, coverage (percentage of points assigned within ε and α), distance error (×10⁻³), normal error (degrees). No ground-truth segmentation, no precision/recall, no type-confusion count. All tolerance-based metrics use the authors' ε and α; RANSAC and GlobFit were run with default parameters (reviewer interpretation: the comparison is not like-for-like in tolerance).

**Table 1 (p. 11), (I) ours, (II) RANSAC [1], (III) GlobFit [2]:**

| Model | # primitives I / II / III | Coverage % I / II / III | Distance error ×10⁻³ I / II / III | Normal error ° I / II / III |
|---|---|---|---|---|
| block | 14 / 14 / 14 | 99.98 / 99.98 / 99.98 | 0.08 / 0.37 / 0.69 | 1.24 / 1.33 / 1.43 |
| casting | 61 / 41 / 40 | 98.80 / 97.93 / 84.90 | 0.33 / 0.53 / 1.97 | 2.28 / 3.53 / 5.03 |
| coupling-down | 44 / 74 / 67 | 99.99 / 76.54 / 80.83 | 0.27 / 0.07 / 0.34 | 1.07 / 3.84 / 1.83 |
| cover-rear | 45 / 28 / 28 | 100.00 / 87.79 / 87.79 | 0.04 / 0.11 / 0.15 | 0.51 / 1.38 / 3.11 |
| crank | 169 / 84 / 83 | 99.34 / 87.73 / 80.83 | 0.83 / 0.14 / 0.15 | 1.68 / 1.75 / 1.89 |
| grayloc | 112 / 60 / 60 | 93.77 / 92.60 / 92.60 | 1.69 / 4.22 / 10.64 | 6.14 / 10.72 / 15.14 |
| lamp | 34 / 29 / 29 | 100 / 96.31 / 96.31 | 0.75 / 1.23 / 1.02 | 4.32 / 8.82 / 12.04 |
| master-cylinder | 78 / 32 / 32 | 97.19 / 93.81 / 93.81 | 1.66 / 2.98 / 10.61 | 8.21 / 10.51 / 12.80 |
| mech. part | 179 / 59 / 59 | 94.05 / 76.17 / 76.17 | 1.17 / 7.68 / 7.54 | 7.23 / 8.81 / 11.32 |
| mug | 5 / 6 / n/a | 99.99 / 99.98 / n/a | 0.28 / 0.34 / n/a | 2.47 / 2.50 / n/a |
| oil pump | 155 / 108 / 108 | 96.00 / 86.31 / 86.31 | 1.85 / 1.15 / 1.14 | 8.08 / 8.21 / 8.20 |
| pulley | 49 / 49 / 49 | 96.76 / 95.25 / 95.25 | 3.60 / 4.23 / 4.49 | 9.11 / 12.00 / 12.02 |
| pump-carter | 63 / 57 / 57 | 98.61 / 92.87 / 92.87 | 0.30 / 0.16 / 2.30 | 2.63 / 1.84 / 7.07 |
| rolling-stage | 42 / 18 / 18 | 99.94 / 91.36 / 91.36 | 0.32 / 1.16 / 3.75 | 3.43 / 3.79 / 6.87 |
| shaft | 12 / 12 / 39 | 99.80 / 84.31 / 70.71 | 0.59 / 1.83 / 1.81 | 4.17 / 4.77 / 3.17 |
| stator | 12 / 12 / n/a | 100.00 / 99.99 / n/a | 0.47 / 0.80 / n/a | 2.87 / 3.12 / n/a |
| stub-axle | 165 / 91 / 91 | 98.49 / 90.05 / 90.05 | 0.68 / 1.19 / 5.02 | 4.17 / 4.77 / 7.00 |
| wheel | 58 / 12 / 12 | 97.44 / 98.02 / 98.02 | 0.21 / 0.59 / 0.42 | 3.57 / 6.52 / 4.59 |

Reviewer summary of Table 1 (18 models):
- Coverage: ours is higher than both others on 16 models, tied on 1 (block), lower on 1 (wheel). Mean over 18 models: ours 98.34 %, RANSAC 91.50 %. Over the 16 models where GlobFit has a result: ours 98.14 %, RANSAC 90.44 %, GlobFit 88.61 %.
- Distance error: ours smallest on 14 of 18; RANSAC smallest on coupling-down, crank, pump-carter; GlobFit smallest on oil pump (by 0.01). Means: ours 0.84, RANSAC 1.60 (18 models); on the 16 with GlobFit: 0.90, 1.73, 3.25.
- Normal error: ours smallest on 16 of 18 (not on pump-carter, shaft). Means: ours 4.07°, RANSAC 5.46° (18 models); 4.24°, 5.79°, 7.09° on the 16.
- Number of primitives: ours finds more primitives than RANSAC on 12 models, fewer on 2 (coupling-down 44 vs 74, mug 5 vs 6), equal on 4. Examples: crank 169 vs 84, mech. part 179 vs 59, stub-axle 165 vs 91, wheel 58 vs 12. Without ground truth these differences cannot be scored as over- or under-segmentation. A minimal set cover is not a minimal count of true faces when the tolerance is loose or boundary fragments are fitted separately (reviewer interpretation).
- GlobFit has a larger distance error than RANSAC on 11 of 16 models (for example grayloc 10.64 vs 4.22, master-cylinder 10.61 vs 2.98, pump-carter 2.30 vs 0.16). Consistent with the caption of Fig. 1 that GlobFit "can align the parallel primitives but increase the fitting error and fail to recover the correct segmentation" (p. 2).

| Other tests | Data | Result |
|---|---|---|
| Type recognition (Fig. 10, p. 11) | 18 models, side-by-side with RANSAC | Qualitative: RANSAC gives wrong types and unsegmented parts on grayloc, mechanical part, master-cylinder, stub-axle (many blends and noise) and over-segments shaft and coupling-down |
| Failure cases of RANSAC and GlobFit (Fig. 1, p. 2) | One point cloud | Qualitative |
| Noise study (Fig. 11, Table 3, pp. 12–13) | "joint" model, σ = 0, 0.01, 0.02, 0.05, 0.1, 0.2 | See Table 3 below |
| Surfaces of revolution (Figs. 12–13, p. 13) | Chess pieces, lamp, goblet, bulb | Qualitative; the crown details of the rook/queen and the filament of the bulb look unsegmented or noisy (reviewer reading of Fig. 13) |
| Slice thickness (Fig. 14, p. 14) | One model (wheel-like part with bolt circle), seven values of τ | Too fine: projection image too sparse, circles missing (leftmost); too coarse: small circles lost (rightmost); a middle band of values finds all circles |

**Table 3 (p. 13): joint model, (I) ours, (II) RANSAC:**

| σ | # primitives I / II | Coverage % I / II | Distance error ×10⁻³ I / II | Normal error ° I / II |
|---|---|---|---|---|
| 0 | 12 / 12 | 100 / 100 | 0.17 / 0.32 | 1.07 / 1.28 |
| 0.01 | 12 / 13 | 99.70 / 99.52 | 0.84 / 0.92 | 1.13 / 1.15 |
| 0.02 | 12 / 14 | 99.66 / 98.61 | 1.61 / 1.86 | 1.16 / 1.19 |
| 0.05 | 24 / 41 | 96.08 / 95.87 | 2.26 / 3.60 | 1.42 / 2.04 |
| 0.1 | 27 / 83 | 91.19 / 88.39 | 2.46 / 5.90 | 1.95 / 4.09 |
| 0.2 | 40 / 112 | 67.54 / 60.14 | 2.76 / 8.18 | 4.31 / 7.72 |

At σ = 0.05 ours has already doubled the number of primitives (12 to 24).

Figure inspection (Fig. 11, p. 12): the "joint" model is a clean prismatic part (half-cylinder with a bore, a boss, a pocket) with noise added, so it is the only near-CAD input of the paper. Our projection row is clean up to σ = 0.02, shows mislabelled patches at σ = 0.05–0.1 and mostly scattered random colours with a broken cylinder at σ = 0.2; the RANSAC row degrades earlier. The noise is visible on the point positions and in the rendering; unit of σ still unstated. Fig. 1 (p. 2): on the crank, grayloc and master-cylinder inputs, the GlobFit column keeps the RANSAC segmentation errors and adds speckle; the "ours" column has fewer, larger patches but the dark colours on the last row (the knuckle part) make unsegmented regions hard to judge at this resolution. Fig. 8 (p. 9): profile curves of the mug and of the pawn-like model are clean polylines and arcs because the circle detections are exact on these smooth models; Fig. 6 (p. 7): ring structures on the Gaussian sphere are thin and dense, and the second Gaussian sphere (Fig. 6D–E) shows a handful of poles, consistent with 1–5 major directions per model (Fig. 7 shows up to five axes).

## 9. Limitations

### 9.1 Stated by the authors (Sec. 4.1, p. 14)
- Uniform slicing is not adaptive to sampling rate or level of detail: too coarse misses small detail, too fine makes the projection too sparse for circle detection (Fig. 14). Suggested remedy: generate hypotheses at several thicknesses and let the set cover choose; adaptive slicing as future work.
- The ε and α thresholds could likewise be varied.
- Only straight axes and circular cross-sections; generalised cylinders (curvilinear axes) and ellipse or superellipse sections are future work.
- Surfaces of revolution are ambiguous against stacks of cylinders, cones, spheres and tori (p. 14).
- The paper assumes a limited number of dominant orientations "that primitives are either parallel or orthogonal to" (abstract, p. 1).

### 9.2 Observed by the reviewer
- **Input type.** All 18 models come from AIM@SHAPE and Archive3D and are used as noisy scans or point clouds. No exact CAD tessellation is tested, no B-Rep ground truth is used, and the face labels of the models (if any) are not used.
- **Tolerances are large relative to CAD accuracy.** ε = 0.5 % of the diagonal and α = 20° would merge a real 0.1 % feature on a CAD part and cannot separate nearby coaxial cylinders whose radii differ by less than ε.
- **No segmentation-accuracy metric.** Coverage, distance and normal error measure how well the chosen primitives explain points, not whether faces are correctly separated; coverage is evaluated with the authors' own ε and α, while RANSAC and GlobFit used defaults.
- **Minimum-cardinality set cover** has no weight for fit quality or simplicity of type; Sec. 3.5 does not say how ties are broken.
- Table 3 gives σ without unit; Table 1's distance-error unit is not stated.
- The rate comparison "much faster" than GlobFit has no timing for GlobFit.
- Code availability: not stated for the proposed method (the acknowledgement thanks the authors of the RANSAC and GlobFit code for making theirs public). The implementation is unoptimised MATLAB with the authors' own circle detector [53] (ICIP 2016).
- Accepted manuscript only: figures and some numbers may differ in the published version.

## 10. Relevance to ReShape (reviewer interpretation)

- The **pole-and-ring detection on the Gauss map** is the same object as ReShape's Gauss-map circles; the paper's contribution is to search globally for ring orientations by random triples of normals and a second mean-shift, rather than per region. For CAD tessellations the facet normals are exact, so the triple-plane votes are clean. This could replace per-region circle fits as a way to propose axes for candidate cylinders, cones and tori.
- The **profile-curve** idea (radius versus axial position of cross-section circles) is a direct recogniser of surfaces of revolution, and matches ReShape's "revolves from coaxial groups". On a tessellated cylinder, slices are polygons, not circles; the circle detector must tolerate sparse polygonal points (reviewer interpretation).
- The **set-cover selection** is a global alternative to greedy selection, but minimum cardinality with large tolerances is a poor fit for exact CAD where the correct count of faces is known to matter.
- It uses [55] (Lukács–Martin–Marshall) for the final fit, an independent endorsement of the faithful parametrisation for noisy data.
- It is **not** an edge-classification or tangent-edge method: tangent junctions between primitives are handled through the profile curve of each co-axial group only.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

- Gauss-map poles: `scipy.cluster` / mean shift is not in SciPy; a simple implementation with `scipy.spatial.cKDTree` and a fixed-radius shift is short. The equal-area sphere partition [43] is not in the stack; a HEALPix-like or Fibonacci-lattice binning is a few lines.
- Ring detection: random triples, plane through three normals: pure NumPy; 10⁶ triples vectorise fine.
- Slicing and 2D circle detection: circle detector [53] is not available. Substitute: algebraic circle fit (Hyper-type) inside slice clusters, or RANSAC on 2D points.
- Set cover: `scipy.optimize.milp` (HiGHS) or `linprog` plus rounding; both exist in SciPy 1.18.
- Graph-cut boundary refinement [58]: not in SciPy. Not needed for ReShape, which keeps triangle-level fit-while-grow.
- trimesh: neighbour structures, face normals, slicing (`slice_plane`, `section`) available; `slice_plane` / `section` need to be checked for rtree independence in trimesh 5.2.5 (not tested here).
- Custom work: slicing pipeline, circle clustering, profile-curve segmentation (about 600–1,000 lines).

## 12. Key cited references worth following

| Reference (as cited) | Why | DOI status |
|---|---|---|
| Yan D-M, Wang W, Liu Y, Yang Z. Variational mesh segmentation via quadric surface fitting. CAD 44(11):1072–1082, 2012 [16] | Already in the ReShape segmentation recommendation (Yan2012) | Not re-checked here |
| Yi B, Liu Z, Tan J, Cheng F, Duan G, Liu L. Shape recognition of CAD models via iterative slippage analysis. CAD 55:13–25, 2014 [35] | Slippage-based recognition on CAD models; related to the recommended line-element/slippage analysis; cited for noisy-normal robustness | 10.1016/j.cad.2014.04.008 (Crossref-confirmed) |
| Vieira M, Shimada K. Surface mesh segmentation and smooth surface extraction through region growing. CAGD 22(8):771–792, 2005 [27] | Region growing on meshes of CAD parts | 10.1016/j.cagd.2005.03.006 (Crossref-confirmed) |
| Le T, Duan Y. Circle detection on images by line segment and circle completeness. IEEE ICIP 2016, pp. 3648–3652 [53] | Circle detector used in the slices | DOI not confirmed |
| Leopardi P. A partition of the unit sphere into regions of equal area and small diameter. Electronic Transactions on Numerical Analysis 25 [43] | Equal-area binning of the Gauss sphere | DOI not confirmed |

## 13. Open questions and items needing verification

1. Does the published version change the numbers of Tables 1–3 or add timings for RANSAC and GlobFit?
2. Unit of the distance error in Table 1 and of σ in Table 3.
3. Whether any of the 18 models are exact CAD tessellations or all are scans.
4. Whether code or a binary exists for the method (not stated in the manuscript).
5. How RANSAC and GlobFit default tolerances compare with ε = 0.5 % diagonal and α = 20°.

## 14. Impact on the ReShape Phase 1 findings

### 14.1 Open questions addressed

| Q | Answer level | Evidence |
|---|---|---|
| Q5 (pipeline versus alternatives on CAD tessellations with ground-truth faces) | **Partly, with caveats.** It is the only paper in this set with a numeric comparison with Efficient RANSAC and GlobFit on mechanical models (Table 1, p. 11; Table 3, p. 13). It does not use ground-truth faces, exact CAD tessellations, or Yan2012, Vieira, Attene or Benkő-type baselines. | Tables 1 and 3 |
| Q6 (model selection with systematic residuals) | **Only bears on it.** Selection is minimum-cardinality set cover (MDL argument) with fixed tolerances ε and α, evaluated by majority membership (80 %). No statistical treatment of chord error or deformation; slice thickness and tolerances are single fixed values. | Sec. 3.5, p. 8; Sec. 4.1, p. 14 |
| Q9 / Q7 / Q8 / Q19 | Not addressed. | — |

### 14.2 Confirms or contradicts

- **Confirms** the ReShape finding that GlobFit is not safe as a post-process: GlobFit's distance error is larger than RANSAC's on 11 of 16 models (Table 1) and the authors describe it as increasing fitting error (Fig. 1 caption, p. 2). Not the same experiment as the ReShape 0.1 mm erasure, but the same direction.
- **Confirms** that Efficient RANSAC local estimation is sensitive to noise on positions and normals on blend-rich parts and that primitive types can come out wrong (Fig. 10, pp. 9–11); but on clean simple models (block, cover-rear, crank, pump-carter, stator) "RANSAC-based results are acceptable" (p. 9). Consistent with leaving RANSAC out of ReShape's stack for other reasons.
- **Does not test** ReShape's sharp-edge partition plus fit-while-grow pipeline.
- Consistent with the use of Lukács [55] as the final fit in a noisy pipeline.

### 14.3 Recommendation change

No change to the current segmentation recommendation. Two candidate additions, both to be evaluated before adoption:
1. **Global axis proposal from the Gauss map** (poles and rings by random-triple votes) as a candidate generator for cylinder, cone, torus and revolution axes. It can feed the line-element/slippage recogniser with seeds and is independent of region boundaries. Exact facet normals should make it cleaner than on scans.
2. **Set cover (MILP) as a global selection step** after candidate primitives are generated, with a weighted objective (fit quality, type simplicity, tolerance-based membership) instead of pure minimum cardinality. This addresses order dependence of greedy selection (Q13 on constraints is a different problem) but needs the tolerance model of Q6.

Do not adopt the paper's tolerances (ε = 0.5 % diagonal, α = 20°) or its slicing-based circle detection for exact CAD tessellations without experiments.

### 14.4 Implementable with the current stack?

Partly. Poles and rings, slicing (trimesh), set cover (`scipy.optimize.milp`) are available or short. Missing: the authors' circle detector [53] (substitute needed), mean-shift on the sphere, graph-cut smoothing; no code for the method is stated.

### 14.5 Still needs experimental verification

1. Pole-and-ring detection on facet normals of CAD tessellations with known B-Rep axes: axis angular error versus deflection tolerance; the number of random triples needed.
2. Slicing/profile-curve recognition of cylinders, cones, spheres, tori and revolutions on exact tessellations: accuracy of type recognition versus slice thickness and facets per circle.
3. Set cover versus greedy selection on ReShape candidate pools, scored against B-Rep face labels (Q5).
4. Behaviour of the method when two coaxial cylinders differ in radius by less than the tolerance (design-intent resolution).

## Reviewer scripts (working scripts, not kept in the repository)

`t1.py` (Table 1 summary statistics) (reviewer working scripts, not kept in the repository).
