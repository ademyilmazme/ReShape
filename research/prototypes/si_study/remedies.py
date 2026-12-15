"""Remedies for the kernel self-interference flags. No OCC tolerance is ever raised.

* ``periodize``  re-impose periodicity on closed B-spline faces (``SetUPeriodic`` /
  ``SetVPeriodic``) when the seam poles coincide. The surface object of the face is modified in
  place, so every TShape, pcurve and identity stays; the geometry change is measured.
* ``split_closed``  explicit split of closed faces at their seams with
  ``ShapeUpgrade_ShapeDivideClosed`` (a reported topology change, provenance ``split of
  ref:Fn``).
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed

from .common import brep_valid, counts, faces_of, max_tolerances


def _bspline(face):
    s = BRep_Tool.Surface(face)
    try:
        return Geom_BSplineSurface.DownCast(s)
    except Exception:  # noqa: BLE001
        return None


def _seam_gap(bs, direction: str) -> float:
    nu, nv = bs.NbUPoles(), bs.NbVPoles()
    if direction == "u":
        return max(bs.Pole(1, j).Distance(bs.Pole(nu, j)) for j in range(1, nv + 1))
    return max(bs.Pole(i, 1).Distance(bs.Pole(i, nv)) for i in range(1, nu + 1))


def _deviation(bs, params, before) -> float:
    return max(before[k].Distance(bs.Value(u, v)) for k, (u, v) in enumerate(params))


def periodize(shape, max_gap: float = 1e-9) -> tuple[object, dict]:
    """Copy of ``shape`` (geometry copied) with closed B-spline faces made periodic."""
    new = BRepBuilderAPI_Copy(shape, True, False).Shape()
    rep = {"faces_made_periodic": [], "skipped_gap": [], "max_deviation": 0.0, "max_seam_gap": 0.0}
    for k, f in enumerate(faces_of(new), start=1):
        bs = _bspline(f)
        if bs is None:
            continue
        for d, closed, periodic, setter in (
            ("u", bs.IsUClosed(), bs.IsUPeriodic(), "SetUPeriodic"),
            ("v", bs.IsVClosed(), bs.IsVPeriodic(), "SetVPeriodic"),
        ):
            if not closed or periodic:
                continue
            gap = _seam_gap(bs, d)
            rep["max_seam_gap"] = max(rep["max_seam_gap"], gap)
            if gap > max_gap:
                rep["skipped_gap"].append(k)
                continue
            u0, u1, v0, v1 = bs.Bounds()
            params = [(u, v) for u in np.linspace(u0, u1, 41) for v in np.linspace(v0, v1, 9)]
            before = [bs.Value(u, v) for u, v in params]
            getattr(bs, setter)()
            rep["max_deviation"] = max(rep["max_deviation"], _deviation(bs, params, before))
            rep["faces_made_periodic"].append(k)
    rep["counts_equal"] = counts(new) == counts(shape)
    rep["valid_after"] = brep_valid(new)
    rep["tol_max_before"] = max_tolerances(shape)
    rep["tol_max_after"] = max_tolerances(new)
    return new, rep


def split_closed(shape, nb_split_points: int = 1) -> tuple[object, dict]:
    """``ShapeUpgrade_ShapeDivideClosed``; reports topology and tolerance changes and the face
    provenance (each reference face index -> number of resulting faces)."""
    src = BRepBuilderAPI_Copy(shape, True, False).Shape()
    div = ShapeUpgrade_ShapeDivideClosed(src)
    div.SetNbSplitPoints(nb_split_points)
    div.Perform()
    out = div.Result()
    ctx = div.GetContext()
    prov = {}
    for k, f in enumerate(faces_of(src), start=1):
        r = ctx.Apply(f)
        prov[k] = len(faces_of(r)) if not r.IsNull() else 0
    rep = {
        "counts_before": counts(shape),
        "counts_after": counts(out),
        "provenance": {f"split of ref:F{k}": n for k, n in prov.items() if n > 1},
        "faces_split": sum(1 for n in prov.values() if n > 1),
        "tol_max_before": max_tolerances(shape),
        "tol_max_after": max_tolerances(out),
        "valid_after": brep_valid(out),
    }
    return out, rep
