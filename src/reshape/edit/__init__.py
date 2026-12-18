"""The CAD repair workspace (report 31): editing a reconstructed or morphed solid after a run
(merging faces, removing extra edges and small faces, deleting faces, stitching, splitting) and
checking it again. Operations work on a solid and a selection of its faces or edges (0-based,
``TopologyIndex`` order) and return the edited solid with what changed; front ends use them
through ``reshape.api``."""

from .operations import (
    EditOutcome,
    delete_faces,
    merge_faces,
    remove_extra_edges,
    remove_small_faces,
    split_face,
    stitch,
)
from .select import SHARP_DEG, edge_chains, small_faces, smooth_edges, tangent_faces

__all__ = [
    "SHARP_DEG",
    "EditOutcome",
    "delete_faces",
    "edge_chains",
    "merge_faces",
    "remove_extra_edges",
    "remove_small_faces",
    "small_faces",
    "smooth_edges",
    "split_face",
    "stitch",
    "tangent_faces",
]
