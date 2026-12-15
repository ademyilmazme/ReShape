"""Triangle-mesh services (no OpenCascade): nearest-triangle queries and STL input."""

from .spatial import METHODS, NearestResult, TriangleIndex, closest_points_on_triangles
from .stl import StlMesh, read_stl

__all__ = [
    "METHODS",
    "NearestResult",
    "StlMesh",
    "TriangleIndex",
    "closest_points_on_triangles",
    "read_stl",
]
