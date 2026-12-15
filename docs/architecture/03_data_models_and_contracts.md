# 03 — Core data models and interface contracts

Deliverable 3. The sketches below are contracts, not final code: field names may change during
implementation, the responsibilities and invariants may not without an ADR.

## 1. Conventions

| Topic | Rule |
|---|---|
| length unit | **millimetres internally.** Units are converted once, at the I/O boundary, and the factor is recorded in the run report. |
| floating point | float64 for all geometry and fitting; float32 only as stored by input files (binary STL), with its quantisation recorded in `InputCharacteristics` |
| arrays | NumPy arrays in stage outputs are read-only (`flags.writeable = False`); shapes and dtypes are documented per field |
| dataclasses | `@dataclass(frozen=True, slots=True)`; derived data is computed by functions, not cached on the object, except for `IndexedMesh`'s lazy topology (§3) |
| identifiers | `EntityId` strings with a provenance prefix: `ref:F12` (face 12 of the reference CAD in `TopExp.MapShapes` order), `reg:57` (region 57 of a segmentation), `node:1042` (FE node ID as given). Ids are stable for a given input and configuration. |
| ordering | every collection that reaches a report or a kernel call is ordered deterministically (by id or by `MapShapes` index), never by hash or set iteration |

## 2. Core (`reshape.core`)

```python
@dataclass(frozen=True)
class ToleranceSpec:  # the user's accuracy target (PD-3)
    absolute_mm: float | None = None  # e.g. 0.010
    relative: float | None = None  # fraction of the bounding-box diagonal
    combine: Literal["stricter", "looser"] = "stricter"


@dataclass(frozen=True)
class InputCharacteristics:  # what limits the resolvable accuracy
    max_abs_coordinate_mm: float
    coordinate_epsilon: float  # 2**-24 (float32 STL) or 2**-53
    diagonal_mm: float
    input_uncertainty_mm: float = 0.0  # stated noise / FE result precision / printed digits
    tessellation_deflection_mm: float | None = None


@dataclass(frozen=True)
class ToleranceContext:  # derived once per run, passed to every stage
    target_mm: float  # resolved from ToleranceSpec and the diagonal
    floor_mm: float  # achievability floor (07 §2)
    resolvable: bool  # target_mm >= floor_mm
    vertex_tol_mm: float  # tau_v
    angular_resolution_rad: float | None  # theta-hat (Mode 1)
    budget: ErrorBudget  # split of target_mm over stages (07 §3)
    kernel_confusion_mm: float = 1e-7  # Precision::Confusion


class Verdict(Enum):  # 07 §2
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    NOT_RESOLVABLE = "not_resolvable"


@dataclass(frozen=True)
class Measurement:  # every reported error value
    lower_mm: float
    upper_mm: float  # [LB, UB] bracket; equal for exact values
    basis: Literal["exact", "bounded", "estimated"]
    method: str  # e.g. "brep_projection", "param_gauss_newton"
    n_samples: int
```

`ToleranceSpec`, `InputCharacteristics`, the floor formula and `Verdict` are promoted from
`rsbench.tolerances` ([12](12_prototype_reuse.md)); `rsbench` keeps its own copy so that the
benchmark stays independent.

```python
@dataclass(frozen=True)
class RunContext:
    config: RunConfig  # validated, frozen configuration (mode, intent, options)
    tolerances: ToleranceContext
    cancel: CancelToken  # cooperative; checked at stage and loop boundaries
    progress: ProgressSink  # report(stage, fraction, message); never raises
    diagnostics: DiagnosticsSink  # collects Issue records
    log: logging.Logger  # "reshape.<stage>"
    seed: int  # for any randomised step (RANSAC seeds, sampling)
```

## 3. Mesh (`reshape.mesh`)

```python
@dataclass(frozen=True)
class IndexedMesh:
    vertices: NDArray[float64]            # (n, 3), mm, welded
    triangles: NDArray[int32 | int64]     # (m, 3), counter-clockwise outward when oriented
    source: MeshSource                    # path, format, float precision, unit factor, sha256
    def topology(self) -> MeshTopology    # computed on first use, then cached (read-only)

@dataclass(frozen=True)
class MeshTopology:
    edges: NDArray[int64]                 # (k, 2) unique undirected edges, sorted vertex pairs
    edge_faces: NDArray[int64]            # (k, 2), -1 for boundary; non-manifold edges listed apart
    face_adjacency: scipy.sparse.csr_matrix
    boundary_loops: tuple[NDArray[int64], ...]
    components: NDArray[int32]            # (m,) component label per triangle
    flags: MeshFlags                      # non-manifold, open, inconsistent orientation, degenerate

@dataclass(frozen=True)
class MeshAttributes:
    normals: NDArray[float64]             # (m, 3) facet normals
    areas: NDArray[float64]               # (m,)
    dihedral: NDArray[float64]            # (k,) signed dihedral angle per edge, NaN on boundary
```

`int32` indices are used while `m < 2**31`; the choice is made once at load time.

## 4. Geometry and fitting (`reshape.geometry`, `reshape.fitting`)

```python
@dataclass(frozen=True)
class Frame:                              # centring and scaling for conditioning (E4)
    origin: NDArray[float64]              # (3,)
    scale: float                          # characteristic length
    def to_local(self, p) -> NDArray; def to_world(self, q) -> NDArray

SurfaceModel = PlaneModel | CylinderModel | ConeModel | SphereModel | TorusModel \
             | ExtrusionModel | RevolutionModel | BSplineSurfaceModel

@dataclass(frozen=True)
class BSplineSurfaceModel:
    degree_u: int; degree_v: int
    knots_u: NDArray; knots_v: NDArray    # full knot vectors
    poles: NDArray[float64]               # (nu, nv, 3)
    weights: NDArray[float64] | None      # (nu, nv) or None for non-rational
    periodic_u: bool = False; periodic_v: bool = False

@dataclass(frozen=True)
class FitReport:
    model: SurfaceModel
    n_samples: int
    rms_mm: float; max_mm: float          # orthogonal (or faithful) distances, world units
    facet_max_mm: float | None            # triangle-level evidence (facet consistency, 05 §2)
    condition_number: float
    converged: bool
    frame: Frame

@dataclass(frozen=True)
class TypeDecision:                       # explainable model selection
    chosen: FitReport | None
    candidates: tuple[FitReport, ...]     # every hypothesis tried, with its evidence
    status: Literal["unique", "ambiguous", "none_within_tolerance", "not_resolvable"]
    reason: str                           # e.g. "torus rejected: s=2e-6 < 16 tau / L^2"
```

## 5. Segmentation and topology (`reshape.recon`, `reshape.ir`)

```python
@dataclass(frozen=True)
class Segmentation:
    labels: NDArray[int32]  # (m,) region per triangle
    regions: tuple[Region, ...]  # id, triangle count, TypeDecision, flags
    adjacency: tuple[RegionBoundary, ...]  # pair of regions, boundary chain (mesh edges), kind:
    # sharp | tangent | undecided, with the evidence
```

The intermediate representation is CAD-independent and contains no OCC or NumPy objects
(it must load inside NX's Python, PD-9 and [02 §2](02_package_structure.md)):

```python
@dataclass
class TopologyGraph:  # reshape.ir: B-Rep structure with persistent ids
    vertices: dict[EntityId, VertexRec]  # point, tolerance
    edges: dict[EntityId, EdgeRec]  # vertices, curve ref, tolerance, flags (seam, degenerate)
    faces: dict[EntityId, FaceRec]  # surface ref, loops (ordered coedges), orientation
    shells: dict[EntityId, ShellRec]
    solids: dict[EntityId, SolidRec]
    geometry: dict[GeomRef, GeomRec]  # plain lists: type tag + parameters or B-spline data
    provenance: dict[EntityId, str]  # "ref:F12", "reg:57", "split of ref:F3", ...
```

`TopologyGraph` is an exchange and reporting format. Inside the pipeline the B-Rep lives as a
`ShapeHandle` (§7); `kernel` converts between the two.

## 6. Feature graph (`reshape.ir`)

```python
@dataclass
class FeatureGraph:
    datums: list[Datum]  # planes, axes, points, coordinate systems
    sketches: list[Sketch]  # on a datum; 2D lines/arcs/splines + constraints
    features: list[Feature]  # ordered; each lists its inputs (ids) and outputs
    relations: list[Relation]  # parallel, coaxial, equal-radius, symmetric, pattern...
    level: Literal["R2", "R3"]  # recovery level reached (01 §3)


@dataclass
class Feature:
    id: str
    kind: Literal[
        "extrude",
        "revolve",
        "hole",
        "pocket",
        "slot",
        "fillet",
        "chamfer",
        "pattern_linear",
        "pattern_circular",
        "mirror",
        "boolean",
        "imported_geometry",
    ]
    parameters: dict[str, Param]  # value, unit, tolerance interval, how it was inferred
    inputs: list[str]  # sketch/datum/feature ids
    produces_faces: list[EntityId]  # faces of the reconstructed B-Rep it explains
    verified: bool  # replay matched the B-Rep within the target
    confidence: float  # scoring of the search, for ranking only
```

Design rules:

- Only kernel-neutral modelling operations, the macro-parametric set of
  [08 §8](../research/08_parametric_feature_reconstruction.md). No NX or CATIA concepts, no
  persistent-naming scheme of a particular CAD system.
- Every inferred relation carries its tolerance interval (the range of values compatible
  with the data), so an adapter or a user can see what is evidence and what is choice.
- Unrecognised faces become `imported_geometry` features that reference B-Rep faces in the
  STEP file, so a replay always reproduces the whole part.
- `verified` is set only by replaying the graph with `kernel` builders and comparing with the
  R1 solid; unverified features are delivered as suggestions, not as a model.
- Serialised as versioned JSON (`schema_version`), next to the STEP file it references.

## 7. Kernel handles (`reshape.kernel`)

```python
class ShapeHandle:                        # owns one TopoDS_Shape; see 05 for ownership rules
    shape: TopoDS_Shape                   # never mutated after construction
    index: TopologyIndex                  # stable ids <-> sub-shapes (MapShapes order)
    origin: str                           # "step:<sha256>", "morph:<job>", ...
    def copy_for_update(self) -> "ShapeEditor"   # deep copy; the only route to modification

class TopologyIndex:
    faces / edges / vertices: tuple[EntityId, ...]
    def face(self, eid) -> TopoDS_Face; def id_of(self, sub_shape) -> EntityId
    def adjacency(self) -> EdgeFaceMap    # edge -> (face, orientation, pcurve present, seam?)
```

## 8. Mode 3 and Mode 2 data (`reshape.morph`, `reshape.reference`)

```python
class FieldSemantics(Enum):  # recorded label, never inferred (PD-6, Q38)
    FORWARD = "forward"  # computed on the reference geometry
    CONVERGED_INVERSE = "converged_inverse"
    REVERSED_APPROXIMATION = "reversed_approximation"  # flagged: first-order only
    UNKNOWN = "unknown"  # allowed, reported as a warning


@dataclass(frozen=True)
class NodalField:
    node_ids: NDArray[int64]  # as given (Node ID column)
    X: NDArray[float64]  # (n, 3) reference coordinates, mm after conversion
    U: NDArray[float64]  # (n, 3) displacements, applied as given
    unit_factor: float
    coordinate_system: str
    semantics: FieldSemantics
    direction: Literal["hot_to_cold", "cold_to_hot", "unspecified"]
    source: FileSource  # path, sha256, delimiter, header map
    validation: NodalValidationReport  # units, coordinate system, correspondence, consistency


@dataclass(frozen=True)
class Correspondence:  # node -> reference B-Rep
    face: NDArray[int32]  # face index per node, -1 unassociated
    uv: NDArray[float64]  # (n, 2) parameters on that face
    distance_mm: NDArray[float64]  # exact projection distance
    on_edge: NDArray[int32]
    on_vertex: NDArray[int32]  # -1 if interior


@dataclass(frozen=True)
class FacePlan:  # per reference face
    face: EntityId
    action: Literal["affine_exact", "keep_analytic", "morph_bspline"]
    evidence: FitReport | None  # free analytic refit and its max error on dense samples
    reason: str


@dataclass(frozen=True)
class ObservabilityReport:  # Mode 2 (04 §3)
    per_face_unobservable: dict[EntityId, tuple[str, ...]]  # e.g. ("translation along axis",
    #  "rotation about axis")
    registration_condition: float  # Hessian eigenvalue ratio of the registration
    normal_rms_mm: float
    tangential_bound: str  # "unobservable" unless constrained
```

## 9. Diagnostics and results (`reshape.core`)

```python
@dataclass(frozen=True)
class Issue:
    code: str  # e.g. "BREP.ENTITY_TOL_EXCEEDED", see 08 §2
    severity: Literal["info", "warning", "error", "fatal"]
    stage: str
    entities: tuple[EntityId, ...]
    measured: float | None
    limit: float | None
    unit: str | None
    message: str
    hint: str | None


class Status(Enum):
    SUCCESS = "success"  # valid closed solid within the target (or shell, if
    #  the job asked for a surface model)
    NOT_RESOLVABLE = "not_resolvable"  # valid solid, but the target is below the floor or
    #  the accuracy verdict stayed INCONCLUSIVE
    FAILED = "failed"  # anything else; partial artefacts may exist
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class RunResult:
    status: Status
    outputs: dict[str, Path]  # "step", "brep", "ir", "report"; partial ones marked
    validation: ValidationSummary  # predicate details, deviations, verdicts per tier
    issues: tuple[Issue, ...]
    report: RunReport  # inputs + checksums, config, environment, stage
    #  timings, peak memory, decisions
```

`FAILED` results may carry partial artefacts (for example an open shell for inspection); they
are written with a `partial_` prefix and are never listed under the normal output names.

## 10. Stage contract

Every stage is a function

```python
def stage_name(inputs: <frozen dataclass>, ctx: RunContext) -> <frozen dataclass>
```

with these obligations:

1. **Pure apart from the context:** no global state, no file I/O (only `kernel.io` and
   `pipeline` read and write files), no printing.
2. **Checks `ctx.cancel`** at least once per bounded unit of work (per face, per region, per
   iteration) and raises `Cancelled` cleanly.
3. **Reports progress** as a fraction of its own work; the pipeline maps it to the job.
4. **Records issues** for every fallback, rejected hypothesis or threshold decision, with the
   measured quantity.
5. **Raises** a `ReShapeError` subclass ([08](08_errors_and_diagnostics.md)) for failures it
   cannot handle; never returns a half-valid object silently.
6. **Measures** its own output against the input of the run (not only against the previous
   stage), as required by methodology rule 1 of
   [11 §6](../research/11_proposed_reconstruction_methodology.md).

## 11. Public API (`reshape.api`)

```python
def reconstruct_mesh(mesh: Path | IndexedMesh, *, intent: Intent, tolerance: ToleranceSpec,
                     options: Mode1Options = ..., context: Execution = ...) -> RunResult
def reconstruct_with_reference(reference: Path, deformed_mesh: Path, *, tolerance: ToleranceSpec,
                               options: Mode2Options = ..., context: Execution = ...) -> RunResult
def morph_cad(reference: Path, nodal_file: Path, *, tolerance: ToleranceSpec,
              semantics: FieldSemantics, direction: str = "unspecified",
              options: Mode3Options = ..., context: Execution = ...) -> RunResult
def validate_model(model: Path, *, against: Path | None = None,
                   tolerance: ToleranceSpec | None = None) -> ValidationSummary
```

`Execution` selects in-process or worker-process execution, the output directory, a progress
callback and a cancellation token ([10](10_execution_performance_memory.md)). The GUI, the CLI
and the benchmark harness all use these four functions; none of them has its own pipeline.
