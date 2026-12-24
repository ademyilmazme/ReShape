"""Which of two reconstructions of one mesh is delivered (``reconstruct``: the network of the
segmentation and the one of least description length made from it)."""

from __future__ import annotations

from typing import Any

COMPLETE = 2.0  # how complete a solid is whose every face is a fitted surface


def rank(info: dict[str, Any], target_mm: float) -> tuple[bool, float, float]:
    """The order of reconstructions, the best one last, as inside ``checked_solid``. First, whether
    no edge is proven farther than the target from one of its faces: a solid with such an edge is
    refused in the end (criterion S6), so any on fitted surfaces without one comes before it. Then
    how complete it is: ``COMPLETE``, else the fitted share of the area of a mixed solid (below 1),
    else 0 (faceted). Then the smaller gap (negative). A part that stays faceted is the last: it
    has no gap, but it is only the mesh again, and does not replace a CAD solid that has one."""
    share = 0.0
    if info["level"] in ("analytic", "analytic_freeform"):
        share = COMPLETE
    elif info["level"] == "mixed":
        share = float(info.get("fitted_area_share", 0.0))
    gap = float(info["analytic_build"].get("edge_gap_mm", 0.0)) if share else 0.0
    return share > 0.0 and gap <= target_mm, share, -gap


__all__ = ["COMPLETE", "rank"]
