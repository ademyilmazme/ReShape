"""Delete Face & Heal of the CAD repair workspace (report 31): faces removed and the gap closed
by extending their neighbours (``BRepAlgoAPI_Defeaturing``, ``kernel.feature_geom.defeature``),
else by new faces over the holes (``kernel.edit_heal.fill_loops``), under the removal guards of
report 33 (confined volume change in the direction the rim implies, no re-blend of a fillet)."""

from __future__ import annotations

from ..kernel.edit_graph import FaceGraph, face_graph
from ..kernel.feature_geom import confined_change, defeature
from ..kernel.shapes import ShapeHandle
from .operations import EditOutcome, _outcome


def _rim_sign(g: FaceGraph, faces) -> int:
    """+1 when every edge between the faces and the rest is convex (a depression: removing it
    adds material), -1 when every one is concave (a protrusion), else 0."""
    sel = set(faces)
    signs = {int(g.edge_convex[j]) for j, fs in enumerate(g.edge_faces)
             if len(fs) == 2 and (fs[0] in sel) != (fs[1] in sel)}  # fmt: skip
    return 1 if signs == {1} else (-1 if signs == {-1} else 0)


def delete_faces(h: ShapeHandle, faces, tol_mm: float = 0.1
                 ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Faces removed and the gap closed by extending their neighbours
    (``BRepAlgoAPI_Defeaturing``); where they cannot be extended, by a new face over each hole
    (a plane or a patch tangent to the faces round it: ``edit_heal.fill_loops``). The change is
    intended: measured and reported, not held to the tolerance; but a result whose volume
    changes more than the region of the faces can hold is refused (``confined_change``)."""
    from ..kernel.edit_heal import fill_loops

    gb = face_graph(h)
    faces = sorted({int(k) for k in faces})
    if not faces:
        return _outcome("delete_faces", h, gb, None, "select faces to delete", faces, tol_mm)
    sign = _rim_sign(gb, faces)
    out, why = defeature(h, faces, sign)
    how, info = "neighbours extended (Defeaturing)", {}
    if out is None:
        from ..kernel.edit_blends import blend_faces
        from .heal import smooth_midpoints

        if set(faces) <= {b.face for b in blend_faces(h, gb, float("inf"))}:
            # a patch over the hole a fillet leaves only rounds the edge again
            return _outcome("delete_faces", h, gb, None, f"{why}; the faces are fillets and "
                            "their neighbours could not be extended to the sharp edge",
                            faces, tol_mm)  # fmt: skip
        out, why2, info = fill_loops(h, faces, tol_mm, smooth_midpoints(gb, faces))
        if out is not None:  # the patches, too, may change only the region of the faces
            ok, why2 = confined_change(h, faces, out, sign)
            out = out if ok else None
        how = f"filled: {info.get('planes', 0)} planes, {info.get('patches', 0)} patches"
        why = f"{why}; fill: {why2}" if out is None else ""
    return _outcome("delete_faces", h, gb, out, why, faces, tol_mm, how, removed=True,
                    intended=True, **info)  # fmt: skip


__all__ = ["delete_faces"]
