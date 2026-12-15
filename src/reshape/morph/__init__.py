"""Mode 3: nodal input, validation and (in later increments) transfer, plans and solve.

VS0 holds the input side only: ``nodal_io`` and ``validate``.
"""

from ..core.config import FieldSemantics
from .affine import AffineAssessment, AffineFit, assess_affine, split_holdout
from .nodal_io import FileSource, NodalField, parse_nodal_text, read_nodal_file
from .nodal_report import Check, NodalValidationReport
from .validate import validate_nodal

__all__ = [
    "AffineAssessment",
    "AffineFit",
    "assess_affine",
    "split_holdout",
    "Check",
    "FieldSemantics",
    "FileSource",
    "NodalField",
    "NodalValidationReport",
    "parse_nodal_text",
    "read_nodal_file",
    "validate_nodal",
]
