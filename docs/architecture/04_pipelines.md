# 04 — End-to-end pipelines

Deliverable 4. The three modes share the front of the pipeline (input characterisation and
tolerance context) and its tail (B-Rep construction or update, strict validation, export,
report). Only the middle differs. Stage names in this document are the module names of
[02 §2.1](02_package_structure.md).

```mermaid
flowchart LR
    subgraph shared_front [shared front]
      IO[import + unit conversion] --> CH[characterise input<br/>floor, tolerance context]
    end
    CH --> M1[Mode 1 middle<br/>edges, segmentation, fitting, topology]
    CH --> M2[Mode 2 middle<br/>registration, observability]
    CH --> M3[Mode 3 middle<br/>nodal validation, association, transfer, face plans]
    M2 --> M3
    M1 --> B1[shared-topology B-Rep build]
    M3 --> B2[topology-preserving B-Rep update]
    subgraph shared_tail [shared tail]
      B1 --> V[strict validation<br/>validity + accuracy + floor]
      B2 --> V
      V --> X[export STEP / BREP / IR] --> R[run report]
    end
```

## 1. Shared front and tail

| Step | Content | Failure → classification ([08](08_errors_and_diagnostics.md)) |
|---|---|---|
| import | STL (binary/ASCII), OBJ (SimJEB), STEP, BREP; unit factor from the file (STEP) or from the job (STL has no units); SHA-256 of every input | unreadable or empty → `INPUT` fatal |
| characterise | `InputCharacteristics`: coordinate magnitude and precision, diagonal, declared uncertainty, estimated tessellation deflection (Mode 1/2) | — |
| tolerance context | resolve the target, compute the floor, derive stage tolerances and the error budget ([07](07_tolerance_strategy.md)); if the target is below the floor the run continues but its verdict can only be `NOT_RESOLVABLE` | — (status at the end) |
| B-Rep build / update | Mode 1: shared-topology builder; Modes 2/3: topology-preserving updater ([06](06_brep_reconstruction_strategy.md)) | `BREP` errors per entity |
| strict validation | the solid predicate, accuracy against the mode's reference, floor ([09](09_validation_and_measurement.md)) | `VALIDATION` |
| export | STEP AP242 (`STEPCAFControl_Writer`, mm), optional BREP, IR JSON; partial artefacts only with the `partial_` prefix | `IO` |
| report | JSON run report (schema-versioned) and Markdown summary | — |

## 2. Mode 1 — Mesh Reconstruction

```mermaid
flowchart TD
    A[mesh.preprocess<br/>weld, topology, orientation, flags, statistics] --> B[recon.edges<br/>sharp partition: dihedral threshold from angular resolution + run rules]
    B --> C[recon.segment<br/>per smooth group: seed fits, fit-while-grow,<br/>facet-consistency acceptance]
    C --> D[recon.tangent<br/>tangent boundaries from competing fits]
    D --> E[recon.recognise<br/>type decision with evidence, ambiguity handling]
    E -->|split / merge| C
    E --> F{intent}
    F -->|Design Intent| G[fitting.constraints<br/>enforce accepted relations]
    F -->|As-Is| H[report relations only]
    G --> I[recon.topology<br/>regions → topology graph; identity checks]
    H --> I
    I -->|inconsistent| C
    I --> J[recon.edgegeom<br/>sharp: exact intersection, branch by chain<br/>tangent: constructed; vertices: Newton]
    J --> K[kernel.build<br/>shared-topology B-Rep]
    K -->|invalid entity| J
    K --> L[validation.strict]
    L --> M{R3 requested?}
    M -->|yes| N[features → FeatureGraph, verified by replay]
    M -->|no| O[export + report]
    N --> O
```

**As built (report [36](36_global_segmentation.md)).** The diagram shows the Phase 3 design. The production
path differs in four points:

1. The exact analytic faces of the mesh are found on the whole mesh, before any grouping. Smooth groups
   are formed of what is left.
2. The assembly returns every region whose face cannot be built, with the reason and whether an
   incompatibility is proven. Such a region is dissolved into its neighbours, given a B-spline, or
   left faceted, and the assembly runs again.
3. If no complete solid results, a second network of regions is selected from the same groups by
   description length and assembled as well. The more complete solid is kept.
4. A solid is accepted only if it is valid, closed, within the bound of the mesh and holds its volume.

### 2.1 Changes from the Phase 1 methodology (Phase 2 evidence)

| Stage | Phase 1 plan ([11](../research/11_proposed_reconstruction_methodology.md)) | Architecture | Evidence |
|---|---|---|---|
| edges | sharp / smooth / tangent labels from local signatures (θ/2) | **only sharp edges are classified locally.** Dihedral threshold from the tessellation's angular resolution plus run rules for shallow kinks; everything else is "smooth or undecided" | E2: threshold F1 0.997; θ/2 tangent signature F1 0.09 |
| segmentation | region growing with vertex fits | fit-while-grow inside each smooth group; acceptance needs **both** vertex residuals and triangle-level evidence | E3: facet-consistency check essential (0.70 → 0.46 without it) |
| recognition | vertex-based type tests | type decision on vertices **and** facets; ordered plane < cylinder < cone < sphere < torus with tolerance acceptance | E4: kernel cylinder vertices fit a sphere exactly; E3: ordering 0.749 vs 0.704 |
| fitting | faithful fits | always in a centred and scaled `Frame`; condition number recorded | E4: 1e-14 mm after centring and scaling |
| torus / cone | model selection | torus only if $s>16\tau/L^2$; cone vs cylinder is a tolerance decision, no half-angle threshold | E4 |
| fillets | radius from facets | 2+ facets: exact; 1 facet: tangent-contact estimator $R=d/(1-\cos t)$ | E5 |
| constraints | sequential prioritised elimination | each constraint accepted by the statistical test | E6 (provisional) |

### 2.2 Tangent-boundary recovery by fitting (requirement 5.3)

The local classifier cannot see tangent boundaries, because a tangent transition has no
dihedral signature beyond tessellation noise. The boundary is therefore found where two
surface hypotheses compete:

1. **Smooth groups.** Components of the triangle graph over non-sharp edges. A group is
   either one face or several faces joined tangentially.
2. **Hypotheses.** Seeds are triangles whose neighbourhoods have low normal variation. For each
   seed, fit the type sequence (plane, cylinder, cone, sphere, torus, extrusion, revolution) in
   the seed's `Frame`; keep hypotheses that pass acceptance (step 3). Seeds are processed in a
   deterministic order (by triangle index within decreasing patch quality).
3. **Acceptance with triangle-level evidence.** A triangle belongs to a hypothesis when its
   three vertices are within the vertex tolerance *and* the facet is consistent with the
   surface: the facet's maximum deviation (sagitta at the centroid and edge midpoints) must
   match the chord error the surface predicts for that triangle, and the facet normal must lie
   within the angular resolution of the surface normal. Vertex-only fitting is never used
   alone for a type decision (E4: sphere/cylinder aliasing).
4. **Growth.** Each accepted hypothesis grows over its group by breadth-first addition of
   triangles that pass acceptance, refitting at geometric intervals (after the region doubles).
   Two growing regions claim a band of triangles that both accept near the tangent line.
5. **Boundary placement.** Inside the contested band, each triangle goes to the hypothesis with
   the smaller facet residual. Ties are resolved by a deterministic rule, the lower region id.
   The boundary chain is the set of mesh edges between differently assigned triangles. It
   only *selects* the topology; the edge geometry is not taken from it.
6. **Edge geometry.** A joint fit of the two surfaces with a tangency constraint
   (`fitting.constraints`) gives surfaces that touch exactly. The tangent edge is then
   *constructed* from the pair, never intersected ([13 §3](../research/13_technology_compatibility.md)):
   - plane–cylinder: the contact line;
   - cylinder–cylinder or fillet: the rolling-ball contact curves;
   - general pairs: the curve on surface A where the normals of A and B agree, traced from the
     chain.
7. **Bimodal residuals.** A region whose residual is bimodal along a line is split there
   (feedback loop to step 4). Adjacent regions whose joint fit passes are merged.
8. **Unresolved bands.** If no hypothesis accepts a band, it becomes a freeform region bounded
   by its neighbours' constructed edges, e.g. a blend, an N-sided fill or a narrow fillet
   handled by the E5 estimators. Such a region is reported as `RECOGNITION.FREEFORM_FALLBACK`.

### 2.3 Ambiguity, degeneracy and insufficient resolution

| Situation | Detection | Handling |
|---|---|---|
| two types pass (cone ≈ cylinder, torus ≈ cylinder, large sphere ≈ plane) | more than one candidate within tolerance | Design Intent: simplest type; As-Is: simplest type whose free fit meets the target, the others kept in `TypeDecision.candidates`; `status="ambiguous"` reported with the parameter that separates them (half-angle, $s$, curvature) |
| ill-conditioned fit (narrow patch, short arc) | condition number above the limit after centring and scaling | fix the poorly determined parameters from relations (tangency to neighbours, coaxiality) or fall back to the simpler type; report |
| degenerate configurations (cone apex inside the region, torus with $r\ge R$, collapsed edges) | parameter checks | lemon/spindle tori and apex regions handled as special types or split at the singular point |
| target below the floor | `ToleranceContext.resolvable` is false | type decisions that depend on sub-floor differences get `status="not_resolvable"`; the run's verdict is `NOT_RESOLVABLE` |
| too few triangles for a type (1–2 facet fillets, tiny faces) | support below the minimum for the hypothesis | special estimators (E5), otherwise merge into the neighbour or freeform band, flagged |

## 3. Mode 2 — Reference-Assisted Reconstruction

Mode 2 is registration followed by a Mode 3 morph whose displacement field is *estimated* from
the deformed mesh rather than given. Its fundamental limit is observability. A mesh shows
where the surface is, not which material point went where. Motion tangent to the surface
leaves no trace in the mesh (E8: registration recovers the normal displacement, not the
tangential one).

```mermaid
flowchart TD
    A[import reference STEP + deformed STL] --> B[reference.rigid<br/>robust ICP to exact B-Rep projections]
    B --> C[reference.observability<br/>registration Hessian; per-face slippage]
    C --> D[reference.nonrigid<br/>face-wise regularised registration]
    D --> E[reference.estimate<br/>normal displacement observed; tangential set by regulariser, labelled assumed]
    E --> F[morph: association, face plans, joint solve<br/>with per-sample observability weights]
    F --> G[kernel: topology-preserving update]
    G --> H[validation: shape vs STL two-sided; displacement only in observable components]
```

**Diagnostics (requirement 5.5):**

| Diagnostic | Computation | Reported as |
|---|---|---|
| registration ambiguity | eigenvalues of the Gauss–Newton Hessian of the rigid registration; ratio of smallest to largest | `REFERENCE.REGISTRATION_ILL_CONDITIONED` with the poorly constrained rigid motions (e.g. rotation about the axis of a turned part) |
| unobservable tangential motion | per-face slippage analysis (Gelfand 2004 [Gelfand2004]): the rigid motions under which the face slides along itself; plus, for all faces, the tangent plane at every sample | per face: the list of slippable motions; the tangential displacement is marked `assumed (regulariser)` in the report and excluded from displacement-preservation verdicts |
| correspondence uncertainty | for each STL vertex: distance to the nearest and the second-nearest reference faces, normal agreement, and whether the closest-point assignment is unique within the target | per-face share of uncertain samples; samples near edges down-weighted |
| topology change | reference faces with no STL support, or STL regions with no reference face (contact, removed material) | `REFERENCE.TOPOLOGY_MISMATCH`, fatal for the solid workflow |

What Mode 2 claims: the output solid matches the STL within the target (observable), with the
reference topology and face identities. What it does not claim: material correspondence or
tangential displacement, unless the user supplies constraints that make them observable
(fixed points, symmetry). When nodal data exist, Mode 3 is used instead.

## 4. Mode 3 — CAD Morphing

The method follows Gaun et al. 2014 [Gaun2014] with the Phase 2 extensions from E8 and E10:
fixed $(u,v)$ least squares for control-point displacements, joint edge coupling, control-net
smoothing, knot refinement, morphing once from the original reference, and the new analytic
preservation rule (requirement 5.2).

```mermaid
flowchart TD
    A[kernel.io: reference STEP → ShapeHandle] --> B[morph.nodal_io: read CSV/TXT<br/>Node ID, X, Y, Z, UX, UY, UZ]
    B --> C[morph.validate: units, coordinate system,<br/>correspondence, consistency]
    C -->|fatal mismatch| Z[FAILED with diagnosis]
    C --> D[morph.associate: exact projection → face, u, v<br/>edge and vertex nodes shared]
    D --> E[morph.transfer: displacement at nodes,<br/>interpolated samples flagged, hold-out set]
    E --> F[morph.plan per face:<br/>affine_exact / keep_analytic / morph_bspline]
    F --> G[morph.edges, morph.faces: prediction<br/>vertices, edge curves, faces]
    G --> H[morph.network: the surface network<br/>skeleton, analytic faces, corrections]
    H --> I[kernel.update: the solved geometry put into<br/>OpenCascade as it is, read back, edges proven]
    I --> J[validation.strict + accuracy vs field + held-out nodes]
    J --> K[export STEP + report with semantics and direction]
```

| Step | Design | Evidence |
|---|---|---|
| nodal input | Node ID, X, Y, Z, UX, UY, UZ in CSV or whitespace TXT, header mapping, delimiter detection; units declared or inferred only as a check, never silently applied | rsbench `nodal_io` (Phase 2), PD-7 |
| validation | before any geometry work. Checks: ids unique and finite values; declared units vs CAD scale; coordinate system (principal-axes angle, translation estimate); node-to-CAD distance distribution; face coverage; displacement magnitude vs part size; outliers; consistency of nodes on shared edges | rsbench `validate` caught the metre-scaled file in all three checks (Phase 2) |
| association | exact projection to faces (`kernel` exact queries), tolerance from the validation report; nodes on edges and vertices belong to all incident faces | E8 |
| affine test | least-squares affine fit of the whole field; if the residual is within the budget, the exact path transforms the shape (`BRepBuilderAPI_Transform` for rigid and uniform scale, which keeps analytic types; `GTransform` otherwise) | E8: exact affine transforms; analytic types preserved |
| face plan | *keep_analytic* if a free analytic refit to the displaced face (dense samples of the transferred field, not only nodes) has max error ≤ its budget share, and its boundary is compatible with the neighbours' new edges; else *morph_bspline*. As-Is: never constrained to nominal parameters | requirement 5.2; 02 §9.5; E8 (refit wrong for bending/torsion: Hausdorff 0.28 vs 0.009 mm, so the test must reject it) |
| solve | fixed $(u,v)$ least squares; QR + truncated SVD (small) or sparse regularised normal equations (large); second-difference smoothing 0.01–0.1; knot refinement to about 4 nodes per pole | E8: smoothing required (TSVD alone diverged to 515 mm) |
| surface network | since report 39, in place of the joint penalty of E8: shared vertices and edge curves are fixed first, analytic faces that meet are changed together, B-spline faces are corrected only where they miss an edge by more than its budget ([39](39_surface_network.md), section 4) | report 39 |
| update | topology-preserving geometry replacement ([06 §3](06_brep_reconstruction_strategy.md)) | Phase 3 probe |
| hold-out | 10–20 % of nodes withheld from the solve; error at held-out nodes reported as transfer accuracy | E8: SimJEB 0.1–0.3 % of the displacement |

**Hot-to-cold and cold-to-hot (PD-5, PD-6).** There is one algorithm. The direction and the
`FieldSemantics` are labels recorded in the report; they do not select code paths. A field
labelled `REVERSED_APPROXIMATION` triggers a warning that the result is a first-order
approximation (E10: such fields err 1.2–30× more in RMS than the exact inverse).

**Morph once (E10, Q39).** A run whose reference CAD carries a ReShape morph provenance in its
report gets the warning `MORPH.CHAINED_REFERENCE`, because chaining morphs accumulates
error (up to 23× in E10). The pipeline provides an explicit, validated utility that composes
nodal fields on the same node set ($\mathbf u_{\text{total}}=\mathbf u_1+\mathbf u_2$, with
$\mathbf u_2$ computed on the deformed nodes $\mathbf X+\mathbf u_1$, ids matched). The total
field is then applied once to the original reference. The utility performs no physics; it
refuses fields whose node sets or coordinates do not match.

## 5. Checkpoints

Each stage writes its output to the job's artefact store when checkpoints are enabled
(ADR-023 in [11](11_architecture_decisions.md); resume rules in [08 §5](08_errors_and_diagnostics.md)). Artefact formats: NumPy `.npz` for arrays, JSON
for decisions and reports, BREP for shapes. A failed or cancelled run can be inspected stage by
stage, and a run can be resumed from the last valid checkpoint if the inputs' checksums and the
configuration hash are unchanged.
