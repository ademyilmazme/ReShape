"""Triangle-mesh services (no OpenCascade). VS0 holds only what nodal validation needs."""

from .spatial import METHODS, NearestResult, TriangleIndex, closest_points_on_triangles

__all__ = ["METHODS", "NearestResult", "TriangleIndex", "closest_points_on_triangles"]
