"""Deterministic synthetic CAD benchmark generator (OpenCascade).

Public API: ``FAMILIES``, ``generate_part``, ``write_part``,
``generate_catalogue``, ``DEFAULT_VARIANTS``, ``naca`` helpers.
"""

from .families import FAMILIES, Built
from .generate import (
    DEFAULT_VARIANTS,
    FAR_OFFSET_MM,
    GENERATOR_VERSION,
    Part,
    generate_catalogue,
    generate_part,
    part_id_of,
    part_seed,
    write_part,
)

__all__ = [
    "DEFAULT_VARIANTS",
    "FAMILIES",
    "FAR_OFFSET_MM",
    "GENERATOR_VERSION",
    "Built",
    "Part",
    "generate_catalogue",
    "generate_part",
    "part_id_of",
    "part_seed",
    "write_part",
]
