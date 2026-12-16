"""All OpenCascade use. The only production package that imports ``OCC``.

Other packages see ``ShapeHandle``s, entity ids and NumPy data, never raw OCC objects
(architecture 05 section 2 rule 3).
"""

from .checks import (
    AnalyzerReport,
    ClosureReport,
    SolidReport,
    ToleranceReport,
    TopologySignature,
    analyzer_report,
    closure_report,
    entity_tolerances,
    solid_report,
    tolerance_report,
    topology_signature,
    vertex_positions,
)
from .guard import check_done, check_status, inject_fault, occ_guard
from .io import (
    StepImport,
    StepWriteInfo,
    bodies,
    export_bodies,
    flatten_locations,
    read_brep,
    read_step,
    shape_from_bytes,
    shape_to_bytes,
    write_brep,
    write_step,
)
from .queries import (
    BoundingBox,
    BRepDistance,
    DistanceResult,
    MassProperty,
    area,
    area_precision,
    bounding_box,
    edge_length,
    faces_compound,
    mass_memo,
    max_entity_tolerance,
    reference_distance,
    volume,
    volume_precision,
)
from .selfint import SelfInterferenceResult, check_self_interference
from .shapes import ShapeHandle
from .tessellate import FaceMesh, tessellate
from .topology import EdgeFaceFlags, TopologyIndex
from .transform import TransformResult, similarity_transform
from .version import occt_version, versions

__all__ = [
    "AnalyzerReport",
    "ClosureReport",
    "SelfInterferenceResult",
    "SolidReport",
    "ToleranceReport",
    "TopologySignature",
    "TransformResult",
    "analyzer_report",
    "check_self_interference",
    "closure_report",
    "similarity_transform",
    "solid_report",
    "entity_tolerances",
    "tolerance_report",
    "topology_signature",
    "vertex_positions",
    "BRepDistance",
    "BoundingBox",
    "DistanceResult",
    "MassProperty",
    "EdgeFaceFlags",
    "FaceMesh",
    "ShapeHandle",
    "StepImport",
    "StepWriteInfo",
    "TopologyIndex",
    "area",
    "area_precision",
    "bounding_box",
    "check_done",
    "check_status",
    "edge_length",
    "faces_compound",
    "flatten_locations",
    "inject_fault",
    "mass_memo",
    "max_entity_tolerance",
    "occ_guard",
    "occt_version",
    "bodies",
    "export_bodies",
    "read_brep",
    "read_step",
    "reference_distance",
    "shape_from_bytes",
    "shape_to_bytes",
    "tessellate",
    "versions",
    "volume",
    "volume_precision",
    "write_brep",
    "write_step",
]
