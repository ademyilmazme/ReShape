"""Is the shape read from a STEP file the one that was written, face by face and edge by edge
(report 39)?

Every face and every edge is compared with its partner (``counterparts``). The surfaces and the
edge curves have to agree within ``LIMIT_MM``. For the surfaces a bound has to say so
(``surface_deviation`` at equal parameters, ``surface_distance`` without them): points that agree
say nothing of the places between them, and a face of which only those are known is ``unproven``.
The ends of an edge and the trimming curves are reported: the reader moves both within the
tolerances that the shape states, which are judged with the edges themselves (S1, S6,
``shared_boundary``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.errors import KernelError
from ..kernel import ShapeHandle, bounding_box
from ..kernel.curvegeom import edge_change
from ..kernel.facegeom import surface_deviation, surface_distance, trim_change
from .counterparts import Counterparts, counterparts

LIMIT_MM = 1e-6
SHOWN = 20  # faces or edges that a section names


@dataclass(frozen=True, slots=True, eq=False)
class SameShape:
    """What the comparison found; per face or edge in the order of the shape that was written."""

    partners: Counterparts
    deviation: list[tuple[float, str]]  # ``surface_deviation`` of the pairs of faces
    trims: tuple[np.ndarray, np.ndarray] | None  # ``trim_change``, if every curve could be read
    surfaces: dict[str, Any]
    curves: dict[str, Any]
    reasons: tuple[str, ...]  # why it is another shape

    @property
    def unproven(self) -> bool:
        return bool(self.surfaces["unproven"])

    def in_order(self, back: ShapeHandle) -> bool:
        """Has the reader kept the order of the faces?"""
        return self.partners.faces == tuple(range(len(back.index.faces)))


def same_shape(result: ShapeHandle, back: ShapeHandle) -> SameShape:
    """``result`` as it was written against ``back`` as it was read."""
    of = counterparts(result, back)
    moved = surface_deviation(result, back, match=of.faces)
    surfaces, off = _surfaces(result, back, of, moved)
    try:
        trims = trim_change(result, back, of.edges, of.faces)
    except KernelError, RuntimeError:  # a curve is missing or of an unknown kind
        trims = None
    curves, bent = _curves(result, back, of, moved, trims)
    return SameShape(of, moved, trims, surfaces, curves, (*off, *bent))


def _missing(what: str, partner: tuple[int, ...], n: int, left_out=frozenset()) -> list[str]:
    """That ``what`` of one shape have no partner in the other one (``n`` of them)."""
    here = [k + 1 for k, m in enumerate(partner) if m < 0 and k not in left_out]
    there = sorted(set(range(1, n + 1)) - {m + 1 for m in partner})
    said = [(here, "written shape has no counterpart in the file")]
    if what == "face":  # (edges without a geometry may be added by the reader)
        said.append((there, "re-imported shape has none in the written one"))
    return [f"{len(ks)} {what}(s): {what} {', '.join(map(str, ks[:SHOWN]))} of the {text}"
            for ks, text in said if ks]  # fmt: skip


def _surfaces(result: ShapeHandle, back: ShapeHandle, of: Counterparts, moved
              ) -> tuple[dict[str, Any], list[str]]:  # fmt: skip
    """The section ``surfaces`` and what fails: a face without a partner, or farther than
    ``LIMIT_MM`` from it. ``moved``: ``surface_deviation``, which compares equal parameters; where
    that is no proof of less, the surfaces are compared once more without them."""
    pairs = [k for k, m in enumerate(of.faces) if m >= 0]
    found = {k: moved[k] for k in pairs}
    if again := [k for k in pairs if moved[k][1] != "exact" or moved[k][0] > LIMIT_MM]:
        defl = 1e-3 * bounding_box(result).diagonal
        for k in again:
            d, basis = surface_distance(result, k, back, of.faces[k], defl)
            if basis == "exact" or np.isfinite(d):  # (infinite: no distance was found)
                found[k] = d, basis
    off = np.array([found[k][0] for k in pairs])
    far = int(np.argmax(off)) if len(off) else 0
    bad = off > LIMIT_MM
    open_ = [k + 1 for k, no in zip(pairs, bad, strict=True) if not no and found[k][1] != "exact"]
    out = {"compared": len(pairs), "max_mm": float(off.max(initial=0.0)),
           "face": pairs[far] + 1 if pairs else 0, "limit_mm": LIMIT_MM,
           "exact": sum(basis == "exact" for _, basis in found.values()),
           "unproven": open_, "other_edges": [k + 1 for k in of.alike]}  # fmt: skip
    why = _missing("face", of.faces, len(back.index.faces))
    if bad.any():
        why.append(f"{bad.sum()} face(s) of the re-imported shape lie off the written ones, face "
                   f"{out['face']} by up to {off[far]:.3g} mm > {LIMIT_MM:g} mm")  # fmt: skip
    return out, why


def _curves(result: ShapeHandle, back: ShapeHandle, of: Counterparts, moved, trims
            ) -> tuple[dict[str, Any], list[str]]:  # fmt: skip
    """The section ``edge_curves`` and what fails: an edge whose curve runs farther than
    ``LIMIT_MM`` beside that of its partner. A line that ends beside its vertices comes back drawn
    through them, and the seam of a whole closed surface, which the file does not hold, drawn on
    the surface: these may lie there (``redrawn``). The trimming curves are compared where the
    surface came back in the same parameters."""
    change = edge_change(result, back, of.edges, LIMIT_MM)
    points = {e for e, c in enumerate(change) if c.basis == "none" and c.sideways_mm == 0.0}
    drawn = {e: c.sideways_mm for e, c in enumerate(change)
             if c.sideways_mm > LIMIT_MM >= c.anew_mm}  # fmt: skip
    pairs = [e for e, m in enumerate(of.edges) if m >= 0 and e not in points]
    ends = np.array([change[e].ends_mm for e in pairs])
    off = np.array([0.0 if e in drawn else change[e].sideways_mm for e in pairs])
    far = int(np.argmax(off)) if pairs else 0
    out: dict[str, Any] = {
        "compared": len(pairs), "max_mm": float(off.max(initial=0.0)),
        "edge": pairs[far] + 1 if pairs else 0, "limit_mm": LIMIT_MM,
        "exact": sum(change[e].basis == "exact" for e in pairs),
        "ends_max_mm": float(ends.max(initial=0.0)),
        "redrawn": {"edges": [e + 1 for e in drawn][:SHOWN],
                    "max_mm": max(drawn.values(), default=0.0)},
    }  # fmt: skip
    if trims is not None:
        same = [k for k, (d, _) in enumerate(moved)
                if d <= LIMIT_MM and np.isfinite(trims[0][k])]  # fmt: skip
        aside = trims[0][same]
        out["trimming_curves"] = {
            "faces": len(same), "sideways_max_mm": float(aside.max(initial=0.0)),
            "face": same[int(np.argmax(aside))] + 1 if same else 0, "basis": "points",
        }  # fmt: skip
    why = _missing("edge", of.edges, len(back.index.edges), points)
    if (bad := off > LIMIT_MM).any():
        why.append(f"{bad.sum()} edge(s) of the re-imported shape run beside the written ones, "
                   f"edge {out['edge']} by up to {off[far]:.3g} mm > {LIMIT_MM:g} mm")  # fmt: skip
    return out, why


__all__ = ["LIMIT_MM", "SameShape", "same_shape"]
