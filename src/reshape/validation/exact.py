"""The exact stages of the relative S4 after its sampled fallback (``selfint_rel``): faces
(``facesep``, 1.2) and face pairs (``hullsep``, 1.1), and their report sections."""

from __future__ import annotations

from .facesep import face_stage
from .hullsep import BAND_MIN_MM, CLEAR, hull_stage

INCONCLUSIVE = "inconclusive"


def hull_after_fallback(
    result,
    rel,
    S,
    fb: dict,
    adjacent,
    p,
    cancel,
    res_tol,
    d,
    contacts: list,
    adj_info: dict,
    fallback_pairs=(),
    fallback_faces=(),
) -> tuple[str, dict]:
    """The exact stages after the sampled fallback (``fallback_faces`` and ``fallback_pairs``:
    what it was given).

    - Its open faces (all it was given when its time cap stopped it) go to the within-face test
      (``facesep``, 1.2), its open pairs to ``hull_stage`` (1.1).
    - 1.2: **every adjacent pair** it was given goes to ``hull_stage`` as well, also when the
      fallback cleared it: its sampled rule attributes contacts near a shared edge to the edge
      and can miss a fold that crosses the other face there (constructed case
      ``top_fold_over_edge``).

    The verdict is ``clear`` when every one of them is decided (cleared, or reference contacts:
    added to ``contacts``), else ``inconclusive``. An ``intersecting`` fallback verdict (a
    witness) is never touched."""
    hull = {"non_adjacent_cleared": [], "adjacent_cleared": [], "open": [], "faces": None,
            "reference_contacts": [], "budget_skipped": 0, "seconds": 0.0}  # fmt: skip
    verdict = fb["verdict"]
    if verdict not in (CLEAR, INCONCLUSIVE):
        return verdict, hull
    comps = fb.get("components") or []
    complete = comps and len(comps) == fb.get("n_faces_checked", 0) + fb.get("n_pairs_checked", 0)
    if verdict == CLEAR:
        open_faces, open_pairs = [], []
    elif complete:
        open_faces = [int(c[0][1]) for c in comps if c[0][0] == "face" and c[1] != CLEAR]
        open_pairs = [
            (int(c[0][1]), int(c[0][2])) for c in comps if c[0][0] == "pair" and c[1] != CLEAR
        ]
    elif fallback_pairs or fallback_faces:  # capped: every component it was given
        open_faces, open_pairs = list(fallback_faces), list(fallback_pairs)
    else:
        return verdict, hull
    open_pairs = sorted(set(open_pairs) | {ij for ij in fallback_pairs if ij in adjacent})
    if not open_faces and not open_pairs:
        return verdict, hull
    if open_faces:
        faces = hull["faces"] = face_stage(result, rel.base, open_faces, p.clear_margin, d, cancel)
        hull["seconds"] = faces["seconds"]
        contacts += faces["reference_contacts"]
        if faces["open"]:
            return INCONCLUSIVE, hull
    if not open_pairs:
        return CLEAR, hull
    adj = [ij for ij in open_pairs if ij in adjacent]
    non = [ij for ij in open_pairs if ij not in adjacent]
    pairs = hull_stage(result, rel, S, non, adj, p, cancel, res_tol, d)
    pairs["seconds"] += hull["seconds"]
    hull.update(pairs)
    done = set(hull["non_adjacent_cleared"]) | set(hull["adjacent_cleared"])
    ref = {tuple(int(x) - 1 for x in c["faces"]) for c in hull["reference_contacts"]}
    contacts += hull["reference_contacts"]
    adj_info["reference_contacts"] = adj_info.get("reference_contacts", 0) + len(ref)
    return (CLEAR if all(ij in done or ij in ref for ij in open_pairs) else INCONCLUSIVE), hull


def hull_basis(hull: dict) -> dict:
    """Basis counts: non-adjacent pairs, adjacent pairs and faces decided by the exact stages."""
    faces = hull.get("faces") or {}
    return {"exact_hull": len(hull["non_adjacent_cleared"]),
            "hull_band": len(hull["adjacent_cleared"]),
            "exact_cones": len(faces.get("cleared", []))}  # fmt: skip


def hull_summary(hull: dict) -> dict:
    """The report section of the stage."""
    return {
        "how": "Bezier patches of the result, convex hulls separated by clear_margin (boxes or "
        "the centroid axis); adjacent pairs: patches within the band of the shared boundary are "
        f"attributed to it (band = (eps + clear_margin) / sin(wedge / 2), at least {BAND_MIN_MM} "
        "mm, at most the near band)",
        "non_adjacent_cleared": len(hull["non_adjacent_cleared"]),
        "adjacent_cleared": len(hull["adjacent_cleared"]),
        "reference_contacts": len(hull["reference_contacts"]),
        "budget_skipped": hull["budget_skipped"],
        "work": hull.get("work", 0),
        "work_budget": hull.get("work_budget"),
        "backstop_reached": hull.get("backstop_reached", False),
        "open": hull["open"],
        "seconds": hull["seconds"],
        "faces": _faces_summary(hull.get("faces")),
    }


def _faces_summary(faces: dict | None) -> dict | None:
    if faces is None:
        return None
    return {"how": "within-face: tangent cones of the Bezier hodographs (local injectivity) and "
                   "hull separation of non-touching cells (1.2)",
            "cleared": [k + 1 for k in faces["cleared"]], "open": faces["open"],
            "reference_contacts": len(faces["reference_contacts"]),
            "budget_skipped": faces["budget_skipped"], "seconds": faces["seconds"]}  # fmt: skip


__all__ = ["hull_after_fallback", "hull_basis", "hull_summary"]
