"""The CAD repair workspace (report 31): editing a reconstructed or morphed solid after a run
(merging faces, removing extra edges, small faces and short edges, deleting and filling faces,
simplifying freeform faces, fixing inexact edges, stitching, splitting) and
checking it again; fillets are recognised for selection (``kernel.edit_blends``). Operations
work on a solid and a selection of its faces or edges (0-based, ``TopologyIndex`` order) and
return the edited solid with what changed; front ends use them through ``reshape.api``."""

from .heal import fair, fill, fix_inexact_edges, remove_short_edges, simplify, untrim
from .operations import (
    EditOutcome,
    merge_faces,
    remove_extra_edges,
    remove_small_faces,
    split_face,
    stitch,
)
from .removal import delete_faces
from .select import (
    SHARP_DEG,
    edge_chains,
    fillet_faces,
    similar_edges,
    similar_faces,
    small_faces,
    smooth_edges,
    tangent_faces,
)

__all__ = [
    "SHARP_DEG",
    "EditOutcome",
    "delete_faces",
    "edge_chains",
    "fair",
    "fill",
    "fillet_faces",
    "fix_inexact_edges",
    "merge_faces",
    "remove_extra_edges",
    "remove_short_edges",
    "remove_small_faces",
    "similar_edges",
    "similar_faces",
    "simplify",
    "small_faces",
    "smooth_edges",
    "split_face",
    "stitch",
    "tangent_faces",
    "untrim",
]
