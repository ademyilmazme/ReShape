"""The exact stages of the relative S4 (``selfint_rel``): faces (``facesep``, 1.2) and face
pairs (``hullsep``, 1.1), and their report sections.

1.5 (``exact_stages``): they run *before* the sampled frozen-rule fallback, on everything the
earlier stages left undecided, followed by the witness search (``witness``) on the pairs they
leave open; the fallback only sees what is still open.

``settle`` runs the same stages without a reference (Mode 1, report 37)."""

from __future__ import annotations

import time
from types import SimpleNamespace

from ..kernel import entity_tolerances
from ..kernel.selfint import SIGeometry
from .facesep import face_stage
from .hullsep import CLEAR, HullSeparation, hull_stage, judged_pair_edges
from .selfint import restricted_check
from .sharedband import TIGHT_MM, TOUCH_MM
from .witness import pair_witnesses

INCONCLUSIVE = "inconclusive"
INTERSECTING = "intersecting"


def exact_stages(result, rel, S, adjacent, p, cancel, res_tol, contacts: list, adj_info: dict,
                 und_pairs, und_adj, und_faces, fallback_time_s: float, hs=None,
                 geo=None, base_geo=None,
                 touching=lambda faces, pairs: frozenset()) -> tuple[str, dict]:  # fmt: skip
    """The exact stages first (1.5): ``facesep`` for the undecided faces, ``hull_stage`` for
    the undecided pairs (both with the reference attribution of D2: ``contacts``), the witness
    search on the pairs left open, then the sampled frozen rule (``restricted_check``) on what
    is still open: its witnesses count, its ``clear`` counts for non-adjacent pairs and faces
    (estimated) but never for adjacent pairs (it attributes contacts near a shared edge to the
    edge: 1.2) nor for pairs with a certified near-contact. ``touching(faces, pairs)``: those of
    the open components (``("face", k)``, ``("pair", i, j)``) with a contact on the reference,
    which are not given to the fallback: its witness could not be told from that contact
    (``base_geo``: the base's geometry, ``witness.reference_gap``). Until report 37 that was
    asked of every component the sampled tests had left undecided, before the exact stages: up
    to half of the check's time, for components that turned out clear. Verdict:
    ``intersecting`` with a witness, ``clear`` when nothing is open, else ``inconclusive``."""
    t0 = time.perf_counter()
    cm = p.clear_margin
    hull = {"non_adjacent_cleared": [], "adjacent_cleared": [], "open": [], "faces": None,
            "reference_contacts": [], "budget_skipped": 0, "seconds": 0.0, "work": 0}  # fmt: skip
    open_faces = list(und_faces)
    if open_faces:
        loose = getattr(rel, "loose", frozenset())
        faces = hull["faces"] = face_stage(result, rel.base, open_faces, cm, cancel, loose)
        hull["seconds"] = faces["seconds"]
        contacts += faces["reference_contacts"]
        gone = set(faces["cleared"]) | {c["faces"][0] - 1 for c in faces["reference_contacts"]}
        open_faces = [k for k in open_faces if k not in gone]
    t1 = time.perf_counter()
    non, adj = sorted(und_pairs), sorted(und_adj)
    seeds, bands = {}, {}
    open_pairs: list[tuple[int, int]] = []
    if non or adj:
        pairs = hull_stage(result, rel, S, non, adj, p, cancel, res_tol, hs)
        seeds, bands = pairs.pop("seeds", {}), pairs.pop("bands", {})
        hull.update({k: v for k, v in pairs.items() if k != "seconds"})
        hull["seconds"] += pairs["seconds"]
        ref = {tuple(int(x) - 1 for x in c["faces"]) for c in pairs["reference_contacts"]}
        contacts += pairs["reference_contacts"]
        adj_info["reference_contacts"] = adj_info.get("reference_contacts", 0) + len(ref & set(adj))
        done = set(hull["non_adjacent_cleared"]) | set(hull["adjacent_cleared"]) | ref
        open_pairs = [ij for ij in non + adj if ij not in done]
    t2 = time.perf_counter()
    wit = pair_witnesses(result, geo, open_pairs, seeds, bands,
                         (judged_pair_edges(rel), rel.cache["adj"][1]), p, res_tol,
                         cancel, base_geo,
                         patches=hs.patches if hs is not None else None,
                         loose=getattr(rel, "loose", frozenset()))  # fmt: skip
    witnesses = list(wit["witnesses"])
    certified = {tuple(int(x) - 1 for x in w["pair"]) for w in witnesses} | set(wit["near"])
    t3 = time.perf_counter()
    certified |= {tuple(int(x) - 1 for x in w["pair"]) for w in wit["inherited"]}
    ref_touching = frozenset() if witnesses else touching(
        open_faces, [ij for ij in open_pairs if ij in adjacent])
    fb_faces = [] if witnesses else [k for k in open_faces if ("face", k) not in ref_touching]
    fb_pairs = [] if witnesses else [ij for ij in open_pairs if ij not in certified
                                     and ("pair", *ij) not in ref_touching]  # fmt: skip
    fb: dict = {"verdict": CLEAR, "witnesses": [], "reasons": [], "n_faces_checked": 0,
                "n_pairs_checked": 0, "skipped": bool(witnesses)}  # fmt: skip
    if fb_faces or fb_pairs:
        fb = restricted_check(result, fb_faces, fb_pairs, p, cancel_check=cancel,
                              time_cap_s=fallback_time_s)  # fmt: skip
    witnesses += fb.get("witnesses", [])
    comps = fb.get("components") or []
    complete = comps and len(comps) == fb.get("n_faces_checked", 0) + fb.get("n_pairs_checked", 0)
    if fb["verdict"] == CLEAR:
        fb_clear = {("face", k) for k in fb_faces} | {("pair", *ij) for ij in fb_pairs}
    elif complete:
        fb_clear = {tuple(c[0]) for c in comps if c[1] == CLEAR}
    else:
        fb_clear = set()
    fb_clear = {c for c in fb_clear if c[0] == "face" or tuple(c[1:]) not in adjacent}
    open_f = [k for k in open_faces if ("face", k) not in fb_clear]
    open_p = [ij for ij in open_pairs if ("pair", *ij) not in fb_clear]
    t4 = time.perf_counter()
    if witnesses:
        verdict = INTERSECTING
    else:
        verdict = CLEAR if not open_f and not open_p else INCONCLUSIVE
    near = [{"how": "certified near-contact: points inside both faces, beyond the band of "
             "their shared boundary, closer than the clear margin (not clear; no crossing "
             "found)", **r} for r in wit["near"].values()]  # fmt: skip
    reasons = [{"pair": r["pair"], "how": r["how"], "margin": r["distance_mm"]} for r in near]
    at_edge = wit["at_edges"]
    reasons += [{"pair": r["pair"], "margin": r["distance_mm"],
                 "how": f"common point within the tolerance ({r['edge_tolerance_mm']:.2g} mm) of "
                        f"edge {r['edge']} of face {r['face']}: a wedge between the two faces "
                        "thinner than the result's accuracy"}
                for ij, r in at_edge.items() if ij in open_p]  # fmt: skip
    reasons += [{"pair": o["faces"], "how": f"hull: {o.get('why', 'open')}"} for o in hull["open"]
                if tuple(x - 1 for x in o["faces"]) in set(open_p) - certified - set(at_edge)
                ]  # fmt: skip
    if hull["faces"]:
        reasons += [{"face": o["face"], "how": f"cones: {o.get('why', 'open')}"}
                    for o in hull["faces"]["open"] if o["face"] - 1 in open_f]  # fmt: skip
    reasons += [r for r in fb.get("reasons", [])][:8]
    return verdict, {
        "hull": hull, "fallback": fb, "witnesses": witnesses[:5], "reasons": reasons[:20],
        "near_contacts": near[:20], "fallback_cleared": len(fb_clear),
        "open": len(open_f) + len(open_p),
        "witness": {**{k: v for k, v in wit.items() if k not in ("witnesses", "near")},
                    "at_edges": list(wit["at_edges"].values())},
        "seconds": {"exact_faces": t1 - t0, "exact_pairs": t2 - t1, "witness_search": t3 - t2,
                    "fallback": t4 - t3},
    }  # fmt: skip


NEAR_MM = 1.0  # at most: the part beside a shared boundary where faces need only be apart


def settle(shape, faces, pairs, p, cancel) -> dict:
    """The exact stages on ``faces`` and face ``pairs`` (0-based) of a shape that has no
    reference: nothing is inherited, every near-contact counts. Verdict: ``intersecting`` with
    a witness, ``clear`` when every component is shown to be clear, else ``inconclusive``.
    ``undecided``: the pairs left open. ``left``: the open components the sampled rule may still be
    asked about, that is no pair with a shared boundary and none with a certified near-contact."""
    t0 = time.perf_counter()
    cm, geo, res_tol = p.clear_margin, SIGeometry(shape), entity_tolerances(shape)
    adj = geo.adjacency()
    nothing = frozenset(range(geo.n_faces))  # no face has a counterpart elsewhere
    face = face_stage(shape, shape, faces, cm, cancel, nothing)
    beside = {ij for ij in pairs if ij in adj[0] or ij in adj[1]}
    near = SimpleNamespace(h_cov=min(p.h_rel * geo.diag, NEAR_MM / p.rho_h))
    rel = SimpleNamespace(base=shape, cache={"adj": adj}, loose=nothing)
    hs = HullSeparation(shape)
    hull = hull_stage(shape, rel, dict.fromkeys(nothing, near), sorted(set(pairs) - beside),
                      sorted(beside), p, cancel, res_tol, hs, lone=True)  # fmt: skip
    seeds, bands = hull.pop("seeds"), hull.pop("bands")
    done = set(hull["non_adjacent_cleared"]) | set(hull["adjacent_cleared"])
    open_pairs = [ij for ij in sorted(pairs) if ij not in done]
    wit = pair_witnesses(shape, geo, open_pairs, seeds, bands, adj, p, res_tol, cancel,
                         patches=hs.patches)  # fmt: skip
    why = {tuple(x - 1 for x in o["faces"]): o.get("why", "open") for o in hull["open"]}
    why |= {ij: f"common point within the tolerance ({w['edge_tolerance_mm']:.2g} mm) of "
                f"edge {w['edge']} of face {w['face']}" for ij, w in wit["at_edges"].items()}
    why |= {ij: "points inside both faces closer than the clear margin" for ij in wit["near"]}
    reasons = [{"pair": [i + 1, j + 1], "how": why.get((i, j), "work budget spent")}
               for i, j in open_pairs]  # fmt: skip
    reasons += [{"face": o["face"], "how": f"cones: {o.get('why', 'open')}"} for o in face["open"]]
    verdict = (INTERSECTING if wit["witnesses"]
               else CLEAR if not open_pairs and len(face["cleared"]) == len(faces)
               else INCONCLUSIVE)  # fmt: skip
    known = beside | set(wit["near"]) | set(wit["at_edges"])
    left = [("face", o["face"] - 1) for o in face["open"]]
    left += [("pair", *ij) for ij in open_pairs if ij not in known]
    return {"verdict": verdict, "witnesses": wit["witnesses"][:5], "reasons": reasons[:20],
            "faces": len(faces), "pairs": len(pairs), "open": len(reasons), "left": left,
            "undecided": open_pairs, "work": hull["work"] + face["work"],
            "seconds": time.perf_counter() - t0}  # fmt: skip


def hull_basis(hull: dict) -> dict:
    """Basis counts: non-adjacent pairs, adjacent pairs and faces decided by the exact stages."""
    faces = hull.get("faces") or {}
    return {"exact_hull": len(hull["non_adjacent_cleared"]),
            "hull_band": len(hull["adjacent_cleared"]),
            # the widest part beside a shared edge left to the edge's tolerance (report 37)
            "hull_band_max_mm": hull.get("band_max_mm", 0.0),
            "exact_cones": len(faces.get("cleared", []))}  # fmt: skip


def hull_summary(hull: dict) -> dict:
    """The report section of the stage."""
    return {
        "how": "Bezier patches of the result, convex hulls separated by clear_margin (boxes or "
        "the centroid axis); adjacent pairs: up to the tolerance of what they share (band = "
        f"(twice that tolerance + {TOUCH_MM:g}) / sin(wedge / 2), at least {TIGHT_MM:g} mm)",
        "non_adjacent_cleared": len(hull["non_adjacent_cleared"]),
        "adjacent_cleared": len(hull["adjacent_cleared"]),
        "reference_contacts": len(hull["reference_contacts"]),
        "apart_below_margin": [[i + 1, j + 1] for i, j in hull.get("apart_below_margin", [])],
        # cleared, but closer than TOUCH_MM somewhere beside a corner (``sharedband.opening``)
        "opened": [[i + 1, j + 1] for i, j in hull.get("opened", [])],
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
    return {"how": "within-face: parts that are one-to-one by the tangent cones of the Bezier "
                   "hodographs, and hull separation of the others (report 37)",
            "cleared": [k + 1 for k in faces["cleared"]], "open": faces["open"],
            "reference_contacts": len(faces["reference_contacts"]),
            "budget_skipped": faces["budget_skipped"], "seconds": faces["seconds"]}  # fmt: skip


__all__ = ["exact_stages", "hull_basis", "hull_summary", "settle"]
