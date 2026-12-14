# ruff: noqa: F401
"""Mathematical deformation fields, nodal data I/O, validation and benchmark input generation.

Deformation fields are analytic (no FEM, thermal or structural analysis). Direction labels
(cold_to_hot, hot_to_cold, unspecified) are metadata only; fields are never reversed here
except as explicitly labelled benchmark test data (``make_inverse``).
"""

from .fields import (
    DIRECTIONS,
    AffineField,
    AxialElongation,
    BendingArc,
    BendingParabolic,
    CompositeField,
    DeformationField,
    FixedPointInverse,
    LocalBump,
    Ovalisation,
    RadialNonUniform,
    RigidMotion,
    Torsion,
    UniformExpansion,
    field_from_spec,
    make_inverse,
    sum_fields,
)
from .inputs import (
    GroundTruthSamples,
    Mode2Input,
    Mode3Input,
    exact_deformed_shape,
    ground_truth_samples,
    make_mode2_input,
    make_mode3_input,
    make_roundtrip_data,
    place_far,
    write_case,
)
from .nodal_io import NodalData, NodalFormatError, read_nodal_file, write_nodal_file
from .validate import Thresholds, ValidationReport, validate_nodal, validate_nodal_file

__all__ = [name for name in dir() if not name.startswith("_")]
