# 08 — Parametric feature reconstruction

Scope: recovering an editable, engineering-meaningful feature description (sketches,
extrusions, revolutions, holes, pockets, slots, fillets, chamfers, patterns, symmetry,
Boolean order, constraints) from the reconstructed B-Rep, and delivering it to Siemens NX
and CATIA. This is Design Intent work; As-Is reconstruction stops at the B-Rep
(Section 9).

Sources: [L5](literature_notes/L5_parametric_features.md) (73 verified publications),
[L8](literature_notes/L8_industry_opensource.md) (vendor documentation, exchange
standards), local papers P02, P03, P09, P14; ReShape probe.

## 1. Principles

1. **Feature recovery runs on the exact B-Rep, not on the mesh.** Every method that
   outputs geometry consistent with its input works on an exact B-Rep or exact half-spaces
   (zone graphs, InverseCSG, boundary-to-CSG); learned sequence generators output
   quantised parameters scored by IoU or Chamfer distance [L5 §2.5, observation 1].
2. **The answer is not unique.** One opening can be two interacting holes or one profile
   pocket [Thompson1999]; different command sequences give the same B-Rep [Wu2021]; about
   12 % of Fusion 360 operations leave no trace in the final B-Rep [Xu2021]; Fusion 360
   Gallery evaluates geometry and conciseness rather than sequence identity for this reason
   [Willis2021, P14]. ReShape therefore produces **a plausible, editable, verified
   history**, never a claim to have recovered *the* original one.
3. **Every proposed history is verified** by rebuilding it and comparing the result with
   the reconstructed B-Rep (volume, Hausdorff distance, validity).

## 2. What industry does

All commercial tools that L8 could document split reconstruction into an automatic NURBS
patch network ("exact" or automatic surfacing) and user-guided feature modelling
(regions, fitted primitives, sketches, feature tree). Geomagic Design X's LiveTransfer
rebuilds a feature tree through each target CAD system's API, but most fitted surfaces
arrive there as non-parametric features; **no vendor material read claims automatic
recovery of a constrained feature tree** [L8 §2]. Automatic feature-tree recovery is
therefore beyond the documented state of practice, and the user must be able to accept,
reject or edit proposals.

## 3. Secondary features: fillets and chamfers

Graph and symmetry methods require blends to be removed first [Shi2020; Li2010, via L5],
and the pre-blend sharp body is the natural target of primary-feature recognition
[Lambourne2022; Venkataraman2002]. Blends are added back last, as in Benkő et al.'s
pipeline, where the solid modeller creates them from an estimated radius [Benko2001, P03].

| Step | Method | Notes |
|---|---|---|
| fillet candidates | cylindrical, toroidal or spherical faces tangent (G1) to both neighbours, small relative to local size, chained along tangent edges | rule-based [L5 §4.1] |
| chamfer candidates | narrow planar faces meeting both neighbours at equal, non-tangent angles | rule-based |
| radius estimation | per-vertex maximum ball against the fitted primaries [Kos2000, P19]; the spread of per-vertex radii as a quality indicator; Mesh2Brep Eq. 6 as a cheap cross-check [P22] | Phase 1B: with exact vertices and exact primaries the maximum ball is exact; an $n$-facet fillet has $n-1$ interior vertices, so a 1-facet fillet gives no radius from its own vertices (reviewer derivation, P19); in practice accuracy is limited by the fitted primaries; to measure in Phase 2 (E5) |
| suppression | `BRepAlgoAPI_Defeaturing` removes the given faces by extending and re-trimming neighbours, with history | **performs no detection**; fails when adjacent faces are tangent or the extension does not cover the feature [OCCT Defeaturing guide, via L5]. ReShape probe: removing a fillet restored the sharp box volume exactly |
| re-application | `BRepFilletAPI_MakeFillet`, `MakeChamfer` at the end of the tree; compare with the input | |

If suppression fails (tangent neighbours, vertex blend networks), the blend faces stay as
imported geometry and are reported. Venkataraman et al. handle blend networks by
predicting the final topology from the blend structure [Venkataraman2002, abstract]; there
is no published comparison of blend suppression on approximate B-Reps [L5 §6, item 4].

## 4. Primary features

### 4.1 Directions and axes

Cluster plane normals and cylinder, cone and torus axes into datums with consistent
tolerance intervals [Li2010, via L5]. For B-spline faces, slippage or line-element analysis
tests for extrusion or revolution ([04 §3.1](04_segmentation_and_recognition.md)). Snapping
planes and axes to the clustered datums before building zones is needed for numerical
robustness of the face-extension step [L5 §6, item 10, own analysis].

### 4.2 Sketch-extrude histories by zone-graph search

Xu et al. extend the planar, cylindrical and spherical faces of a B-Rep, partition space
into zones, classify each zone as inside or outside, and search over extrusion proposals
(start and end plane pairs along candidate directions, start-sketch face sets) best-first.
Results [Xu2021, via L5, Table 1]:

- about 80 % of the 8,625 Fusion 360 models are reconstructable;
- on 33 InverseCSG shapes the median error is 0.50 % with a **hand-written heuristic**,
  0.72 % with the trained network, and 0.88 % for InverseCSG;
- 14–16 % of failures come from numerical robustness of the general fuse on exact models;
  revolve and taper are unsupported; about 12 % of operations are unrecoverable because
  later operations overshadow them.

The heuristic's equal or better accuracy is the strongest evidence that **machine learning
is not needed to obtain valid sketch-extrude histories from a clean B-Rep** [L5 §2.5,
observation 2]. The face-splitting machinery it needs (`BOPAlgo_Builder`,
`BOPAlgo_CellsBuilder`) is present in the stack [probe]. Whether OpenCascade 8.0.1 handles
approximately coplanar or coaxial reconstructed faces robustly is untested.

### 4.3 Profiles and sketch constraints

For each accepted extrusion, section the B-Rep with a plane normal to the direction
(`BRepAlgoAPI_Section`); plane–quadric sections are exact lines, circles and ellipses
[probe]. Infer sketch constraints within tolerance (coincident, horizontal, vertical,
parallel, perpendicular, tangent, concentric, equal, symmetric) and keep a consistent,
non-redundant subset by greedy selection with a degrees-of-freedom check [Langbein2004,
P16; Benko2002, P09], preceded by ReShape's statistical acceptance test (Langbein's method
has none, P16). For profiles reconstructed from the mesh before the
B-Rep exists (swept regions in [05 §4](05_surface_fitting.md)), the tangent-constrained
line-arc fit of Benkő et al. gives the sketch directly [Benko2001, P03]. Zhao's
sketch-plus-path representation of extrusion, revolution, sweep and loft is the target data
structure; its section-orientation refinement from the Gaussian image of section normals is
reusable [Zhao2024, P02].

### 4.4 Revolutions

Accept a revolve when a coaxial face group (cylinders, cones, tori, spheres, and planes
perpendicular to the axis) closes into a solid of revolution; the profile is the section by
a plane containing the axis [Hofer2005, via L5; Benko2001].

### 4.5 Semantic labels

Subtractive extrusions with circular profiles are holes (stacked coaxial ones counterbores
or countersinks); rectangle-plus-semicircles profiles are slots; closed profiles with a
planar floor are pockets [Thompson1999 vocabulary, via L5]. A "stock plus subtractive
features" ordering is a secondary preference, reflecting the manufacturing view
[Thompson1999].

## 5. Symmetry and patterns

| Method | Input | Suitability for ReShape | Source |
|---|---|---|---|
| transformation-space voting on curvature signatures | dense points | poor on plane-dominated parts: near-umbilic points (planes) are discarded | [Mitra2006; Pauly2008, via L5] |
| B-Rep-native approximate symmetry with **validity intervals** $[E_{\min},E_{\max})$ over which a matching stays one-to-one | B-Rep with analytic faces, blends suppressed | primary choice; the interval states how robust a symmetry is | [Li2010; Mills2001; Li2008, via L5] |
| progressions in parameter lists (linear and circular patterns) | feature lists | turns repeated features into patterns; program size as editability proxy | [Nandi2020 (Szalinski), via L5] |

Patterns: group congruent features (equal profile parameters within a validity interval),
sort by position or angle, fit first-degree progressions in Cartesian (linear pattern) or
cylindrical coordinates (circular pattern), accept with at least three members and a
residual within tolerance [L5 §4.1].

## 6. What makes a history "good"

Scoring criteria in the literature: minimal CSG complexity [Du2018]; fit minus a size
penalty [Fayolle2016]; minimum description length [Wu2018]; program size as editability
proxy [Nandi2020]; human plausibility by user study [Xu2021]. Xu et al. note that shorter
sequences are not always preferred, and NISTIR 7433 asks for the direct procedure to the
final model rather than every designer step [Kim2007NIST, via L5]. **No validated
editability metric exists** [L5 §2.6]. ReShape scores candidate histories by (in order):
verified geometric agreement with the B-Rep, number of features, regularity (patterns,
symmetry, datum reuse), and the stock-plus-subtractive preference, and reports alternatives
where scores are close.

## 7. Learned sequence and code generation

| Method | Input | Result as read | Limitation |
|---|---|---|---|
| DeepCAD | point cloud | command accuracy 85.95 %, 12.08 % invalid (point cloud → CAD) | quantised; no topology guarantee |
| Point2Cyl | point cloud | axis error 8.1° / 7.9° | implicit sketches, no Boolean order |
| rounded voxels → prismatic CAD | 64³ SDF voxels | IoU 79 % (DeepCAD), 74 % (ABC); validity 84 % / 81 % | fixed recipes, retrieved sketches |
| CAD-Recode | 256-point cloud | IoU 92.0 % DeepCAD, 87.8 % Fusion 360, 74.2 % CC3D scans | no revolve, fillet, B-spline; **figures differ between papers** (cadrille reports 87.1 % and 60.5 % for it) |
| cadrille | point cloud, images, text | IoU 90.2 / 85.0 / 67.9 % (DeepCAD / Fusion 360 / CC3D) | detail lost on complex surfaces |

All via L5 §2.5. All are limited to sketch and extrude (plus Booleans), output approximate
parameters, drop 15–25 IoU points from synthetic data to real scans, need large training
sets and an ML runtime, and none has been tested on FEA or deformed meshes. They are
deferred; at most they could later *propose* candidates for the deterministic verifier
[L5 §4.3].

## 8. Delivery to NX and CATIA

- **STEP construction history is not a practical route.** ISO 10303 parts 55, 108, 111 and
  112 cover procedural and parametric representations, and NIST proof-of-concept
  translators worked through CAD APIs (2005–2008), with persistent problems (constraint
  semantics, implicit parameters, granularity, tolerances, persistent naming)
  [Kim2007NIST, via L5]. No current CAx-IF recommended practice covers construction history,
  and no evidence was found that NX or CATIA import it [L5 §2.7; L8 §2]. This is a finding of
  the search, not a vendor confirmation (acquisition request).
- **Macro-parametric approach** [Mun2003; Choi2002, via L5 and L8]: a neutral set of standard
  modelling commands replayed through each system's API. Buonamici et al. drove Siemens NX
  through its API from MATLAB to fit feature templates [Buonamici2018b, via L5].
- **APIs:** NX Open (`NXOpen.Features.ExtrudeBuilder` and related builders; secondary
  source: documentation listings) and CATIA V5 Automation (`ShapeFactory`; pycatia, MIT
  licence) [L5 §2.7; L8]. Both official references require a vendor login.

**ReShape output design (provisional):**

1. Exact B-Rep as STEP AP242 (`STEPCAFControl_Writer`): always delivered, mode independent.
2. A neutral feature script: datums, constrained sketches, extrude, revolve, hole, pattern,
   mirror, fillet, chamfer, Boolean, with the tolerance interval of every inferred relation.
3. Native replay adapters for NX and CATIA (later phases), each replay verified against
   (1).

## 9. Deformed geometry

No source recovers feature histories from deformed parts or separates nominal design intent
from a deformation field [L5 §6, item 6]. Deformation breaks the exact coplanarity,
coaxiality and parallelism that zone-graph extension, slippage rank tests and symmetry
validity intervals rely on. ReShape's policy:

- **As-Is:** deliver the B-Rep (analytic and freeform faces) without a feature tree. When the
  nominal CAD and its tree exist (scenarios S2 and S3), the deformed B-Rep keeps the nominal
  face identities ([09](09_deformed_geometry_reconstruction.md)), so the tree can be carried
  as a reference, not regenerated.
- **Design Intent:** fit an idealised feature tree with explicit tolerance intervals, and
  report the deviation between the deformed mesh and the nominal tree per face. Template
  fitting of a parametric tree to measured geometry [Buonamici2018b] is the closest
  published method.

## 10. Recommendations

### 10.1 Initial implementation (after a valid analytic B-Rep exists)

1. Rule-based blend and chamfer identification; radius estimation; suppression with
   `BRepAlgoAPI_Defeaturing`, validated; failures kept and reported.
2. Datum clustering with validity intervals; snapping before zone construction.
3. Zone-graph sketch-extrude search with the heuristic scorer; revolves from coaxial face
   groups.
4. Exact profiles by sectioning; constraint inference with consistent selection.
5. Semantic labels (hole, counterbore, slot, pocket); patterns and symmetry.
6. Re-application of fillets and chamfers; verification against the B-Rep.
7. Output: STEP AP242 plus a neutral feature script.

### 10.2 Alternatives

- Minimal CSG output [Du2018; Shapiro1993] for small parts (exact, less editable).
- Template fitting through the native API for part families [Buonamici2018b].
- Evolutionary CSG as a fallback for parts the zone search cannot close [Fayolle2016].

### 10.3 Future improvements

- Learned proposal generators, used only behind the deterministic verifier.
- E-graph structure extraction over the feature script [Nandi2020].
- User-facing presentation of alternative interpretations with tolerance intervals.

## 11. Open questions

1. Robustness of OpenCascade face extension and cell building on approximately coplanar,
   reconstructed faces.
2. A validated editability metric.
3. Blend suppression on approximate B-Reps; blend radius from one or two facet rows.
4. Separating nominal design intent from deformation in feature recovery.
5. Current NX and CATIA support for STEP construction history (to be confirmed with CAx-IF or
   the vendors).
6. Inconsistent published figures for CAD-Recode [L5 §6, item 1].
