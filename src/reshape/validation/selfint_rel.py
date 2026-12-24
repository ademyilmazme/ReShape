"""S4 relative to the reference (P5.1, decision D2).

S4 := the morph introduces no self-interference relative to a BRepCheck-valid reference. The
reference's own self-contacts are reported, not required to be clear. The faces of the result are
images, in the same order, of those of the *base*: the B-spline copy of the reference for a morph,
the in-memory result for its STEP round trip.

- **Similarity** (affine exact path): a rigid or similarity map with positive determinant is
  injective, so it adds no self-interference (exact, nothing measured).
- **Morph**: ``exact.exact_check`` of every face and of every pair of faces whose boxes are closer
  than the clear margin or that share an edge or a vertex, on the result itself. A near-contact
  that the base has at the same cells is a **reference contact**: excluded from the verdict,
  listed, and warned. Until report 39 samples of the base and bounds of the motion (``delta``,
  Lipschitz constants) decided most components before the exact stages saw them.
- **STEP round trip**: what was shown of faces that came back unchanged holds (``kept``); the
  others and their pairs are examined again.

What is known of the base (adjacency, patches, contacts) is cached in the context and used again
after the round trip.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.errors import KernelError
from ..geometry.primitives import AnalyticFace
from ..kernel import ShapeHandle, analyzer_report
from ..kernel.facegeom import face_boxes
from ..kernel.selfint import SIGeometry
from .exact import exact_check
from .hullstage import box_pairs
from .selfint import CLEAR, INCONCLUSIVE, INTERSECTING, SIParams

SEMANTICS = ("relative (D2): the morph introduces no self-interference relative to a "
             "BRepCheck-valid reference; reference contacts are reported, not judged")  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class RelativeS4:
    """What S4 needs to judge a result relative to its base (built by the Mode 3 paths)."""

    kind: str  # "similarity" or "morph"
    base: ShapeHandle  # same face order as the result
    reference: ShapeHandle  # the input reference (premise: BRepCheck-valid)
    similarity: Any = None  # 3x3 linear part of the similarity (affine path)
    seek_s: float = 150.0  # time for the sampled search for a contact in what is left open
    cache: dict = field(default_factory=dict)
    again: bool = False  # the result has been written and read again: its S4 is not kept
    carried: dict | None = None  # 1.1: S4 of an identical shape (STEP round trip), reused
    # base edge -> edge of the judged shape, when their numbering differs (the STEP reader added
    # degenerate edges at surface poles, report 35); faces and vertices keep the base order
    edge_map: tuple[int, ...] | None = None
    # faces of a re-imported shape whose points are not shown to be the base's at the same (u, v)
    # (another surface type or parametrisation): no contact of theirs is the reference's
    loose: frozenset[int] = frozenset()
    # faces of a re-imported shape that came back unchanged, trimming curves included: what S4
    # showed of them and of their pairs on the shape that was written holds for them as well
    kept: frozenset[int] = frozenset()
    # faces that stay analytic: the reference's surface (``nominal``) and the result's
    # (``refit``), where one point has the same (u, v) on both
    refits: Mapping[int, AnalyticFace] = field(default_factory=dict)

    def read_again(self, edge_map: tuple[int, ...] | None = None,
                   loose: frozenset[int] = frozenset(),
                   kept: frozenset[int] = frozenset()) -> RelativeS4:  # fmt: skip
        """The context for the result as a STEP reader returns it: same base and cache."""
        return dataclasses.replace(self, again=True, edge_map=edge_map, loose=loose, kept=kept,
                                   seek_s=AGAIN_S)  # fmt: skip


AGAIN_S = 60.0  # ``seek_s`` after the round trip


def rebased(base: ShapeHandle, edge_map: tuple[int, ...] | None = None,
            loose: frozenset[int] = frozenset()) -> RelativeS4:  # fmt: skip
    """Context for a shape that is ``base`` read again (round trip of a similarity result)."""
    return RelativeS4("morph", base, base).read_again(edge_map, loose)


def _base(rel: RelativeS4) -> dict[str, Any]:
    """What is known of the base (cached)."""
    c = rel.cache
    if "geo" not in c:
        t0 = time.perf_counter()
        c["valid"] = analyzer_report(rel.reference).valid
        c["geo"] = geo = SIGeometry(rel.base)
        c["adj"] = geo.adjacency()
        c["seconds"] = time.perf_counter() - t0
    return c


def relative_check(
    result: ShapeHandle,
    rel: RelativeS4,
    params: SIParams | None = None,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    """Relative S4 of ``result``; ``None`` if a premise fails (the caller then runs the
    absolute check): reference not BRepCheck-valid, or a face count different from the base."""
    p = params or SIParams()
    cancel = cancel_check or (lambda: None)
    t0 = time.perf_counter()
    if rel.carried is not None:
        return {**rel.carried, "carried_over": rel.cache.get("carry_note", ""),
                "seconds": time.perf_counter() - t0}  # fmt: skip
    out: dict[str, Any] = {"semantics": SEMANTICS, "witnesses": [], "reasons": [],
                           "params": p.to_dict()}  # fmt: skip
    if rel.kind == "similarity":
        det = float(np.linalg.det(np.asarray(rel.similarity, float)))
        if not (det > 0.0 and analyzer_report(rel.reference).valid):
            return None
        out.update(verdict=CLEAR, margin_mm=None, basis_counts={"exact": 1},
                   reference={"brepcheck_valid": True}, similarity_determinant=det,
                   how="similarity with positive determinant: injective, adds no "
                       "contact")  # fmt: skip
    else:
        try:
            got = _morph_check(result, rel, p, cancel)
        except KernelError as exc:
            got = {"verdict": INCONCLUSIVE,
                   "reasons": [{"how": f"kernel failure: {exc.issue.message}"}]}  # fmt: skip
        if got is None:
            return None
        out.update(got)
    out["seconds"] = time.perf_counter() - t0
    if not rel.again:
        rel.cache["s4_out"] = out  # reused after an identical STEP round trip (report 35)
    return out


def _already_shown(rel: RelativeS4, pairs, faces) -> set[tuple]:
    """Those of ``pairs`` and ``faces`` of a re-imported shape that need no second look: the faces
    came back unchanged (``rel.kept``) and the check of the shape that was written left the
    component clear. Not a pair that opens from a corner by less than the change allowed
    (``sharedband.opening``) or meets where the reference does: it has to be clear by itself."""
    left = rel.cache.get("s4_left")
    if left is None:
        return set()
    kept = [("face", k) for k in faces if k in rel.kept]
    kept += [("pair", *ij) for ij in pairs if rel.kept.issuperset(ij)]
    return set(kept) - left


def _morph_check(result: ShapeHandle, rel: RelativeS4, p: SIParams, cancel) -> dict | None:
    base, n = _base(rel), len(result.index.faces)
    if not base["valid"] or n != len(rel.base.index.faces):
        return None
    t0, adjacent = time.perf_counter(), {ij for shared in base["adj"] for ij in shared}
    close = adjacent | set(box_pairs(face_boxes(result), range(n), p.clear_margin))
    shown = _already_shown(rel, close, range(n))
    pairs = sorted(ij for ij in close if ("pair", *ij) not in shown)
    faces = [k for k in range(n) if ("face", k) not in shown]
    t1 = time.perf_counter()
    out = exact_check(result, rel, faces, pairs, p, cancel, rel.seek_s, base_geo=base["geo"])
    contacts, again = out.pop("reference_contacts"), out.pop("again")
    del out["left"]
    if not rel.again:  # (of a shape that fails nothing is carried on, nor of one checked before)
        rel.cache["s4_left"] = None if out["verdict"] == INTERSECTING else again
    asked, all_pairs = len(adjacent.intersection(pairs)), n * (n - 1) // 2
    out["basis_counts"] = {
        "exact": all_pairs - len(close),  # the boxes of the two faces
        **out["basis_counts"],
        # after the STEP round trip, on the evidence the written shape's check gives
        "shown_before": len(shown),
    }
    out["seconds_split"] = {"reference_setup": base["seconds"], "boxes": t1 - t0,
                            **out["seconds_split"]}  # fmt: skip
    return {
        **out,
        "non_adjacent_pairs": {
            "total": all_pairs - len(adjacent),
            "box_result": all_pairs - len(close),
            "shown_before": len(close - adjacent) - (len(pairs) - asked),
        },
        "adjacent_pairs": {"total": len(adjacent), "shown_before": len(adjacent) - asked},
        "reference": {"brepcheck_valid": True, "contacts": contacts[:50],
                      "n_contacts": len({tuple(c["faces"]) for c in contacts})},
    }  # fmt: skip


__all__ = ["SEMANTICS", "RelativeS4", "rebased", "relative_check"]
