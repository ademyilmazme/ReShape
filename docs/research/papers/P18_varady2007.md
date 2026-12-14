# P18 — Automatic extraction of surface structures in digital shape reconstruction

| Field | Value |
|---|---|
| Citation key | Varady2007 |
| Authors | Tamás Várady, Michael A. Facello, Zsolt Terék |
| Title | Automatic extraction of surface structures in digital shape reconstruction |
| Venue | Computer-Aided Design 39(5):379–388 |
| Year | 2007 (received 31 Aug 2006; accepted 16 Feb 2007) |
| DOI | 10.1016/j.cad.2007.02.011 (Crossref-confirmed) |
| Local file | `references/Papers2/7. Várady, Facello & Terék (2007).pdf` (local only, not in Git) |
| Version read | Published journal PDF, 10 pp. |
| Page mapping | PDF page n = journal page 378 + n (PDF p1 = 379 ... p10 = 388) |
| Pages read | 1–10, all. Text via pdftotext; Eqs (1)–(2) and all figures (Figs 1–13) inspected in rendered images; Figs 1, 2 and 13 re-rendered at 300 dpi. |
| Review status | Fully reviewed. The paper defers the Morse-complex algorithm to [20, 23, 24] (not read), so the combinatorial details are second-hand. |

Reading note: the paper is an overview of an industrial system (Geomagic Studio). Few formulas, no accuracy numbers, one worked example.

## 1. Problem addressed

- Convert a triangle mesh from measured data into a CAD-like surface structure: large primary surfaces, connecting features (edge blends, freeform steps) and vertex blends at junctions, with a consistent topology and little user help (Abstract; Sec. 1, p. 379).
- Stated goals (Sec. 1, p. 380): separate primary and highly curved transition regions; complete and consistent region structure without topological limitations; avoid threshold setting but offer alternative segmentations; automatic; efficient and robust for large scanned data.
- Argument against existing segmentation: region growing and watershed methods collect matching data but struggle to give a consistent topology and smooth transitions; a single global curvature threshold fails when very small and very large fillets coexist (Sec. 1, pp. 379–380).

## 2. Proposed methodology

Five phases (Sec. 2, pp. 380–381):
1. Hierarchical Morse complex segmentation: indicator function on mesh vertices, combinatorial Morse complex, persistence-based simplification; boundaries thickened into triangle strips ("separator sets").
2. Feature skeleton: curve network running in the middle of the separator sets, traced with a translational vector field and a similarity indicator. Each curve is classified in advance as (i) smooth connecting feature (fillet-like), (ii) sharp feature, or (iii) smooth subdividing curve.
3. Region boundaries: each feature edge is replaced by two longitudinal boundary curves; each skeleton vertex is replaced by a loop of a setback vertex blend (alternating profile and spring curves).
4. Surface structure: loops of primary regions, with removal of self-intersections; may change topology of the thickened skeleton (Sec. 5, Fig. 11).
(Fig. 1(a) labels sharp edges, feature edges, smooth subdividing edge and primary regions on the red separator strips; Fig. 1(b) labels connecting features (fillets), a 3-sided vertex blend, a T-node 4-sided vertex blend and a convex/concave 4-sided vertex blend.)
5. Surface fitting: quadrangular tiles (fast) or trimmed surfaces plus special features (better, slower). Not detailed ("our only interest is the extraction of surface structures").

## 3. Mathematical foundation

Notation: f = indicator function (piecewise linear on the triangulation K); P = mesh vertex; P_i = its n neighbours; N_i = estimated normals; s(P) = similarity; sb_i = setback; r_{i-1}, r_{i+1} = range constraints from the widths of the neighbouring blended edges; s_i = correction term.

- Morse theory (Sec. 3, p. 381): critical points of a smooth f on a 2-manifold are minima, saddles, maxima. A function is Morse if all critical points are non-degenerate and have pairwise different heights. Integral lines join critical points; descending manifolds D(x): point for a minimum, two integral lines for a saddle, open disk for a maximum. The Morse complex is the set of these disjoint manifolds. The curve network of arcs connecting saddles and minima separates the monotonic regions, "each assigned to a maximum". At a saddle four arcs meet (two minima, two maxima).
- Piecewise linear case: f defined at vertices and interpolated linearly. The algorithm classifies vertices as regular or critical from the star of triangles, processes vertices in order of f from the maxima, and merges triangles into descending 2-manifolds (open disks). "It can be proven that the topology of the regions is the same as for the smooth case" (p. 381, no proof; details in [20, 23, 24]).
- Simplification by persistence [20]: pairs of critical points (extremum + saddle) with persistence = absolute difference of f values; cancelling a saddle-maximum pair erases two curves; cancelling a saddle-minimum pair contracts curves with degree-1 endpoints. This keeps regions simple and gives a hierarchy of coarser segmentations; "less sensitive segmentations can always be embedded into more sensitive ones" (Sec. 3, p. 382; Fig. 4).
- Eq. (1), similarity filter (rendered, p. 383): s(P) = 1/(n |f(P)|) sum_i |f(P) - f(P_i)|. Small when the neighbours have indicator values like the centre; text: "If the indicator values are similar ... s(P) will be very close to zero".
- Translational vector (p. 382–383): map the normals N_i around P to the Gauss sphere, fit a plane through the origin to the end points N_i; the plane normal is the translation direction and the least-squares error is the strength. Strong on connecting features, weak on primary regions and vertex blends.
- Eq. (2), setback (rendered, p. 385): sb_i = s_i + max(r_{i-1}, r_{i+1}). Approximate setbacks from the drop of translational strength during skeleton tracing; exact values after tracing the feature boundary curves.

Reviewer observations (interpretation):
- Eq. (1) is a dissimilarity (zero for identical values) although it is called similarity, and the text says "the strongest similarity value will indicate the most likely location of the mid-curve" (p. 384). The sign convention is not made explicit.
- Eq. (1) divides by |f(P)|. With a curvature indicator, flat vertices have f near 0 and s(P) becomes unbounded or unstable. Fig. 2(a) uses a curvature radius (large on flat parts), and the paper says mean curvature was used for the examples; the mapping that makes flat regions the maxima is not stated.
- The Morse conditions (distinct critical values, non-degenerate) are not guaranteed for estimated, tied or planar-plateau data; the paper does not say how ties and multi-saddles are resolved (probably in [23]; not read).

## 4. Inputs and outputs

- Input: a triangle mesh already created from measured points (Sec. 2). No assumption on noise level or sampling; indicator estimated with a point neighbourhood [16, 17, 25].
- Indicator options (p. 381): planarity (error of local best-fit plane, "simplest"), mean or Gaussian curvature, curvature radius, dimensionality, slippage. "Our experience is that the choice of indicator function is not so crucial". Mean curvature from low-degree local implicit functions was used for the examples.
- Output: region labels (primary regions and separator sets), a feature skeleton (smoothed curve network), thickened boundary curves, vertex-blend loops with profile and spring curves; a CAD-like surface structure ready for fitting. No B-Rep, no surface types, no radii.

## 5. Algorithm steps

1. Compute f at vertices. Build the Morse complex from maxima downwards; simplify by persistence to the sensitivity chosen by the user (Fig. 3: 2, 3, 4 or 6 visible primary regions for one object; Fig. 4: three sensitivities for a joystick).
2. Separator sets: using "a local threshold" on the indicator, mark triangles that belong to connecting features, thicken the ragged region boundaries into triangle strips; primary regions shrink (red triangles in Figs 1, 3, 4).
3. Skeleton by curve tracing (Sec. 4, pp. 383–384), three modes:
   - Feature tracing: strong translational field; start at the middle of a separator-set polyline (by arc length); cross-section position by the extreme of the similarity indicator; trace the vector field by Runge–Kutta-like integration; stop on leaving the separator set, closing, or reaching the mesh boundary, and at the estimated setback where the field weakens.
   - Guided tracing: weak or ill-defined field (smooth subdividing curves, vertex areas); step-wise extension with a smoothing term and constraints from a guiding polyline and given end tangents.
   - Balanced tracing: affine combination of the translational and the guide direction, for vanishing features (Fig. 8, segments AB strong, BC none).
4. Classify skeleton vertices, e.g. T-nodes (degree 3 with one collinear edge pair) (p. 381).
5. Vertex blends with setback (Sec. 5): number of sides = number of profile curves + spring curves, maximum 2n. Spring curves are compulsory at T-nodes and where convex and concave blends meet; otherwise corners are found by intersecting the two feature boundaries on the mesh. Zero-length curves give degenerate blends (Fig. 9g, h: a sharp edge gives a zero-length profile curve).
6. Resolve interfering boundaries: boundaries can shrink a primary region; an artificial spring curve s_PQ is inserted when a thickened boundary vanishes and two vertex blends merge (Fig. 11).
7. Sharp edges are "precisely extracted from the polygon model" and later computed by surface-surface intersection (Sec. 2 and Sec. 6, p. 386).

## 6. Computational complexity

No complexity statement. One timing (Sec. 6, p. 387): 253,030 triangles, Pentium 2 GHz, Geomagic Studio: creating the polygonal mesh 12 s, computing separator sets 7 s, generating the feature skeleton 3 s, computing the thickened surface structure 3 s. Surface fitting not timed. Hardware is of 2006.

## 7. Accuracy and robustness (as reported)

- No numerical accuracy, no error measure, no comparison with another method.
- Thresholds: none are printed. The segmentation "sensitivity" is user-selected (Figs 3, 4); the separator-set threshold is "a local threshold"; setback termination is "a certain level" of translational strength; the correction term s_i is not valued.
- Robustness claim: combinatorial correctness of the monotonic-region structure (Sec. 3) and "no need for user intervention" for the shown part; for complex or noisy data "the user may want to enhance the results" (p. 387).

## 8. Experimental methodology and results

| Test | Data | What is shown | Reported result |
|---|---|---|---|
| Sensitivity hierarchy | simple pocket part, Fig. 3 | 2, 3, 4, 6 regions at different sensitivity | qualitative; first example "artificial", the others "valid alternatives" |
| Sensitivity, joystick | Fig. 4 | three nested segmentations | qualitative |
| Skeleton and tracing | Figs 5–8 | separator sets, skeleton, thickened skeleton, T-node and vanishing feature | qualitative |
| Fig. 2 (p. 382) | scan portion | curvature-radius map (a); Morse complex with critical points m, s, M after simplification, regions are quadrilaterals bounded by m-s arcs (b); feature-based segmentation (c) | qualitative; the indicator map in (a) is noisy (isolated green patches in flat areas), which the persistence simplification absorbs |
| Industrial example | measured data, 253,030 triangles, Fig. 13 | separator sets, skeleton, thickened skeleton aligned with the curvature map, primary regions; "no connecting feature" between top face and cylinder because that edge was classified sharp | times above; no error numbers; no user intervention. Fig. 13(a) shows ragged separator-set borders, 13(c) a curvature-coloured map with the thickened skeleton, 13(d) primaries in red and features in grey |

## 9. Limitations

### 9.1 Stated by the authors
- Further steps are needed for a complete CAD model; open issues: exact feature boundary relocation, stitching, surface fairing with dependencies, enforcement of engineering constraints (Sec. 7, p. 387).
- Surface fitting issues differ for quadrilateral and trimmed models (Sec. 7).
- Complex parts or noisy data may need manual help (Sec. 6).
- Thickened boundaries may self-intersect and change the topology (Sec. 2 Phase 4; Sec. 5).

### 9.2 Observed by the reviewer
- Single example, no ground truth, no accuracy and no baseline; the claims of robustness and automation are not quantified.
- The edge classification (smooth feature, sharp, smooth subdividing) is said to be done "in advance" (p. 381) but the criteria are not given.
- Designed for scans (noisy, dense: 253k triangles) with a curvature indicator estimated from neighbourhoods. On coarse CAD tessellations a vertex-based curvature indicator is not meaningful (facet angles); the paper does not consider that case.
- Proprietary system; no code, no parameter table.
- Surface types, radii, constraints and the final B-Rep are outside the paper.

## 10. Relevance to ReShape (reviewer interpretation)

- Same philosophy as ReShape's B-Rep plan: get a consistent region structure and topology first, then fit surfaces. Várady separates primary regions from transition regions and builds the loop structure including vertex blends; ReShape builds a region adjacency graph from a sharp-edge partition and constructs smooth edges.
- Differences: Várady's boundaries of smooth transitions are two curves per blend (profile boundaries of a connecting feature); ReShape's smooth (tangent) edges are single curves constructed between fitted surfaces. Várady handles blends as faces of their own with 2n-sided vertex blends; ReShape's fillet plan (identify, then defeature or suppress) needs the same topological vocabulary (profile curve, spring curve, T-node, setback).
- Morse persistence gives a threshold-free hierarchy with guaranteed disk regions. It is a candidate for scan-like or FE input (As-Is mode) where the sharp-edge classifier is not reliable; for exact CAD tessellations the sharp-edge partition is simpler and exact.

## 11. Implementation feasibility with the ReShape stack

- Indicator and similarity (Eq. 1): NumPy/SciPy (`cKDTree`, one-ring neighbours from trimesh adjacency): easy.
- PL Morse complex with persistence: the 0-dimensional persistence (extremum-saddle pairing) is a union-find on vertices sorted by f and is easy in NumPy/Python. The full descending-manifold construction, saddle handling and arc cancellation of [23] is custom work of moderate size; no library (CGAL absent). The paper omits the details, so the exact algorithm must come from [20, 23] (not read).
- Translational vector: per-vertex plane fit on the Gauss sphere, easy.
- Curve tracing on the mesh and setback vertex blends: custom work, large; not needed for ReShape's analytic pipeline unless blends are modelled as faces.
- OpenCascade has no vertex-blend (setback) construction in the accessible API for this purpose; `BRepFilletAPI_MakeFillet` does fillets with its own vertex treatment (reviewer interpretation; not checked here).

## 12. Key cited references worth following

- Edelsbrunner, Letscher, Zomorodian 2002, Topological persistence and simplification, Discrete Comput. Geom. 28:511–533 [20].
- Edelsbrunner, Harer, Zomorodian 2003, Hierarchical Morse–Smale complexes for piecewise linear 2-manifolds, Discrete Comput. Geom. 30:87–107 [23]. Both DOIs not confirmed.
- Benkő and Várady 2004, Segmentation methods for smooth point regions of conventional engineering objects, Computer-Aided Design 36(6):511–523, DOI 10.1016/s0010-4485(03)00159-3 (Crossref-confirmed) [17]: source of the similarity filter and smooth-region segmentation.
- Várady and Hoffmann 1998, Vertex blending: problems and solutions [22]; Braid 1997, Non-local blending of boundary models, CAD 29(2):89–100 [21]: setback concept. DOIs not confirmed.
- Gelfand and Guibas 2004, Shape segmentation using local slippage analysis [25]: DOI not confirmed.

## 13. Open questions and items needing verification

- How ties, plateaus and multi-saddles are handled in the PL Morse complex (in [23], not read).
- Exact threshold rules for separator sets and for edge classification (sharp, smooth, subdividing).
- Indicator sign: whether maxima are taken on flat parts by inverting curvature.
- Quantitative accuracy of boundary placement (none in the paper).

## 14. Impact on the ReShape Phase 1 findings

### 14.1 Open questions addressed
- Q1 (tessellation-aware edge classifier): only bears on it. The paper classifies skeleton curves as smooth, sharp or subdividing in advance (p. 381) but gives no criteria and does not treat coarse tessellation. It argues against a single global threshold (Sec. 1, p. 380), which is consistent with ReShape's finding on dihedral thresholds.
- Q5 (segmentation vs alternatives with ground truth): does not answer; no ground truth, no baseline, one example (Sec. 6).
- Q8 (fillets 1–3 facets wide, radius): does not answer. Fillets are detected as strips (separator sets) and bounded by two curves; no radius estimation; the worked example is a dense scan (253,030 triangles).
- Q19 (dihedral angle for safe intersection): does not answer. Sharp edges are computed by surface-surface intersection (p. 386) without an angle criterion.
- Q20 (vertices with four or more edges): only bears on it. Setback vertex blends with 2n sides and spring curves (Sec. 5) are a topological device for junctions; T-nodes need a spring curve. It does not discuss the three options of Q20 for an approximate B-Rep without blends.
- Q26 (blend suppression on approximate B-Reps; vertex blend networks): partly answers the topological vocabulary: profile/spring curves, zero-length degeneration, T-nodes, merging of vertex blends (Fig. 11), sharp edge gives zero-length profile curve (Fig. 9h). No suppression procedure.

### 14.2 Confirms or contradicts
- Confirms: single global thresholds fail for mixed fillet sizes (Sec. 1); consistent topology must be created before surface fitting; sharp edges are better intersected than blended (Sec. 6).
- Confirms by example: a segmentation that is a hierarchy (nested, user sensitivity) is useful. ReShape has no such hierarchy yet.
- No contradiction found. Nothing in the paper tests ReShape's claims on exact CAD tessellation.

### 14.3 Recommendation change
- Segmentation / edge classification: no change. Optional alternative for As-Is or scan-like meshes: persistence-based simplification of a Morse complex (threshold-free hierarchy). For ReShape's exact tessellations the added complexity is not justified by evidence in this paper.
- B-Rep topology: confirm topology-first with the region adjacency graph. Improve the plan with Várady's vocabulary for blend networks: a smooth edge between two primaries may be a blend region with two boundary curves; junctions need profile/spring curves or an explicit vertex region; T-nodes and merging loops (Fig. 11) are the cases where the loop of a face changes.
- Fillets: no new estimation method; keep the rule-based plan.
- No licensing impact (proprietary system, no code).

### 14.4 Implementable with the current stack?
Partly. Indicator, similarity, persistence pairing: yes (NumPy, SciPy). Full Morse–Smale complex with cancellation, curve tracing on meshes, setback vertex blends: custom work (large); details of the Morse part require [20, 23].

### 14.5 Still needs experimental verification
- A persistence-based partition of a facet-angle or normal-variation indicator on ReShape's CAD tessellations at coarse and fine settings, compared with the tessellation-aware classifier (Q1) and with ground-truth faces (Q5).
- Behaviour of persistence segmentation on a 1–3 facet-wide fillet (does the strip survive the simplification, Q8).
- Whether vertex-region (setback) topology is needed for ReShape's blends or if constructing smooth edges suffices.
