"""All OpenCascade use. The only production package that imports ``OCC``.

Other packages see ``ShapeHandle``s, entity ids and NumPy data, never raw OCC objects
(architecture 05 section 2 rule 3).
"""

from .guard import check_done, check_status, inject_fault, occ_guard
from .io import (
    StepImport,
    StepWriteInfo,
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
    area,
    bounding_box,
    faces_compound,
    max_entity_tolerance,
    reference_distance,
    volume,
)
from .shapes import ShapeHandle
from .tessellate import FaceMesh, tessellate
from .topology import EdgeFaceFlags, TopologyIndex
from .version import occt_version, versions

__all__ = [
    "BRepDistance",
    "BoundingBox",
    "DistanceResult",
    "EdgeFaceFlags",
    "FaceMesh",
    "ShapeHandle",
    "StepImport",
    "StepWriteInfo",
    "TopologyIndex",
    "area",
    "bounding_box",
    "check_done",
    "check_status",
    "faces_compound",
    "flatten_locations",
    "inject_fault",
    "max_entity_tolerance",
    "occ_guard",
    "occt_version",
    "read_brep",
    "read_step",
    "reference_distance",
    "shape_from_bytes",
    "shape_to_bytes",
    "tessellate",
    "versions",
    "volume",
    "write_brep",
    "write_step",
]
