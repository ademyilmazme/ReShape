"""S4: the exact check of a shape (report 39), with a reference (Modes 2 and 3, ``selfint_rel``) or
without one (Mode 1, ``settle``).

Every face and every pair of faces has to be *shown* to be free of contact on the shape itself:

- a face: embedded by its type (a plane; a cylinder, cone, sphere or torus of at most one turn),
  or one-to-one by the tangent cones and hulls of its Bezier patches (``facesep``);
- two faces: their boxes are the clear margin apart (``hullstage.box_pairs``: such pairs are not
  handed over), or the hulls of their pieces are, but for what they share (``hullstage``).

A near-contact that the reference has at the same cells is its own (D2, ``inherited``), unless the
faces have passed through each other since (``passed``). Where something is left open a contact is
looked for: from the open cells by projections or Newton's method (``witness``), in the faces that
may cover a place twice (``turns``), then by the sampled rule of the S4 study
(``selfint.restricted_check``). One that is found makes the verdict ``intersecting``; that none is
found shows nothing.

Until report 39 samples of the faces, distances of the kernel and bounds of the motion decided most
pairs first, and what the exact stages had left open could still be cleared by the sampled rule.
The kernel's distance can be the one of a local minimum, and samples miss a dent narrower than they
are: a wall with a dent through its neighbour was ``clear``."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..kernel import ShapeHandle, entity_tolerances
from ..kernel.selfint import SIGeometry
from .facesep import face_stage
from .hullsep import HullSeparation
from .hullstage import hull_stage
from .passed import passed_through
from .selfint import (
    CLEAR,
    INCONCLUSIVE,
    INTERSECTING,
    SIParams,
    component_check,
    restricted_check,
)
from .sharedband import TIGHT_MM, TOUCH_MM
from .turns import covered_twice
from .witness import Edges, face_crossing, pair_witnesses

NEAR_MM = 1.0  # at most: the part beside a shared boundary where faces need only be apart
LISTED = 40  # of what is left open, in the report
STAGES = ("exact_faces", "exact_pairs", "witness_search", "sampled_search")


def exact_check(shape: ShapeHandle, rel, faces, pairs, p: SIParams, cancel, seek_s: float, *,
                geo: SIGeometry | None = None, base_geo: SIGeometry | None = None,
                hs: HullSeparation | None = None) -> dict[str, Any]:  # fmt: skip
    """The verdict on ``faces`` and ``pairs`` of faces (0-based, ``i < j``) of ``shape`` (module
    doc). ``rel``: the shape they are compared with (``base``), the faces that share an edge or a
    vertex there (``cache["adj"]``), and what ``RelativeS4`` says besides; ``base_geo``: the
    geometry of that shape (``None``: there is no reference, and nothing is inherited).
    ``seek_s``: seconds for the sampled search. In the result ``left`` are the components still
    open (``("face", k)``, ``("pair", i, j)``), ``again`` these, those that part from a corner
    by less than ``TOUCH_MM`` and the contacts of the reference."""
    clock, cm, tol = [time.perf_counter()], p.clear_margin, entity_tolerances(shape)
    geo, hs = geo or SIGeometry(shape), hs or HullSeparation(shape)
    loose, refits = getattr(rel, "loose", frozenset()), getattr(rel, "refits", None)
    alone = base_geo is None
    plain = [k for k in faces if geo.analytic_embedded(k)]
    bent = face_stage(shape, rel.base, sorted(set(faces) - set(plain)), cm, cancel, loose)
    clock.append(time.perf_counter())

    beside = {ij for ij in pairs if any(ij in shared for shared in rel.cache["adj"])}
    near = min(p.rho_h * p.h_rel * geo.diag, NEAR_MM)
    hull = hull_stage(shape, rel, near, sorted(set(pairs) - beside), sorted(beside), p, cancel, tol,
                      hs, lone=alone)  # fmt: skip
    seeds, bands = hull.pop("seeds"), hull.pop("bands")
    witnesses, same = [], []
    for c in hull["reference_contacts"]:  # as close there, but on the same side?
        i, j = (x - 1 for x in c["faces"])
        new = passed_through(geo, base_geo, i, j, c.pop("at"), cm, refits)
        (same if new is None else witnesses).append(c if new is None else new)
    hull["reference_contacts"] = same
    through = [passed_through(geo, base_geo, *ij, at, cm, refits)
               for ij, at in hull["as_close"].items()]  # fmt: skip
    witnesses += [w for w in through if w is not None]
    clock.append(time.perf_counter())

    open_faces = [o["face"] - 1 for o in bent["open"]]
    open_pairs = [tuple(x - 1 for x in o["faces"]) for o in hull["open"]]
    wit = pair_witnesses(shape, geo, open_pairs, seeds, bands, p, tol, cancel, base_geo,
                         patches=hs.patches, loose=frozenset() if alone else loose,
                         refits=refits, ref_patches=rel.cache["hull_base"].patches
                         )  # fmt: skip
    witnesses += wit["witnesses"]
    own: list[dict] = []
    if open_faces:
        there = None if alone else (rel, base_geo, loose)
        new, own = _within(shape, tol, geo, hs.patches, bent["open"], there, cm)
        witnesses += new
    clock.append(time.perf_counter())

    contacts = [*bent["reference_contacts"], *same]
    told = {tuple(x - 1 for x in w["pair"]) for w in wit["inherited"]}
    told |= set(wit["near"]) | set(wit["at_edges"])  # the sampled rule ends a face at its edge
    looked: dict[str, Any] = {"n_faces_checked": 0, "n_pairs_checked": 0}
    if not witnesses:
        ks = [k for k in open_faces if k + 1 not in {w["face"] for w in own}]
        ijs = [ij for ij in open_pairs if ij not in told]
        there = [] if alone else _on_reference(rel, ks, ijs, p, cancel)
        contacts += there
        known = {_component(c["faces"]) for c in there}
        ks = [k for k in ks if ("face", k) not in known]
        ijs = [ij for ij in ijs if ("pair", *ij) not in known]
        if (ks or ijs) and seek_s > 0.0:
            looked = restricted_check(shape, ks, ijs, p, cancel_check=cancel, time_cap_s=seek_s)
            witnesses += looked["witnesses"]
    clock.append(time.perf_counter())

    left = [("face", k) for k in open_faces] + [("pair", *ij) for ij in open_pairs]
    again = {*left, *(("pair", *ij) for ij in hull["opened"])}
    again |= {_component(c["faces"]) for c in contacts}
    crossed = {tuple(sorted(w["pair"])) for w in witnesses if "pair" in w}
    contacts = [c for c in contacts if tuple(sorted(c["faces"])) not in crossed]
    reasons = _reasons(bent, hull, wit, own)
    verdict = INTERSECTING if witnesses else INCONCLUSIVE if left else CLEAR
    return {
        "verdict": verdict,
        "margin_mm": cm if verdict == CLEAR else None,  # apart at least, but for what they share
        "witnesses": witnesses[:5],
        "reasons": reasons[:20],
        "near_contacts": list(wit["near"].values())[:20],
        "reference_contacts": contacts,
        "basis_counts": {
            "exact_faces": len(plain),
            "exact_cones": len(bent["cleared"]),
            "exact_hull": len(hull["non_adjacent_cleared"]),
            "hull_band": len(hull["adjacent_cleared"]),
            # the widest part beside a shared edge left to the edge's tolerance (report 37)
            "hull_band_max_mm": hull["band_max_mm"],
            "excluded_reference_contacts": len({tuple(c["faces"]) for c in contacts}),
            "open": len(left),
        },
        "left": left,
        "again": again,
        "hull": _hull_summary(hull),
        "faces": _faces_summary(bent, len(faces), len(plain)),
        "witness_search": {k: v for k, v in wit.items() if k not in ("witnesses", "near")}
        | {"at_edges": list(wit["at_edges"].values())},
        "sampled_search": {
            "how": "a contact looked for in what is left open; that none is found shows nothing",
            **{k: v for k, v in looked.items() if k not in ("witnesses", "components")},
        },
        "work": {"faces": bent["work"], "pairs": hull["work"], "together": hull["together_work"]},
        "seconds": clock[-1] - clock[0],
        "seconds_split": dict(zip(STAGES, np.diff(clock).tolist(), strict=True)),
    }


def _within(shape: ShapeHandle, tol: dict, geo: SIGeometry, patches, left, there,
            cm: float) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """Contacts of faces with themselves, from where the face test stopped (``left``): places at
    which one crosses itself or that it covers twice, and those of them that the reference has as
    well (``there``: this, its geometry and the faces whose places on it are not known; ``None``:
    there is none)."""
    out, same, edges = [], [], Edges(shape, tol)
    rel, base_geo, loose = there or (None, None, frozenset())
    base = None if rel is None else Edges(rel.base, entity_tolerances(rel.base))
    for o in left:
        k = o["face"] - 1
        if "at" in o and k not in loose:
            was = None if rel is None else rel.cache["hull_base"].patches(k)
            if (rel is None or was is not None) and (
                    new := face_crossing(edges, k, o["at"], patches(k), was, cm)):  # fmt: skip
                (same if new[0] else out).append(new[1])
        twice = covered_twice(geo, edges, k)
        if twice is not None and (base is None or covered_twice(base_geo, base, k) is None):
            out.append(twice)
    return out, same


def settle(shape: ShapeHandle, faces, pairs, p: SIParams, cancel,
           seek_s: float = 0.0) -> dict[str, Any]:  # fmt: skip
    """``exact_check`` of a shape that has no reference: every near-contact counts."""
    geo = SIGeometry(shape)
    rel = SimpleNamespace(base=shape, cache={"adj": geo.adjacency()},
                          loose=frozenset(range(geo.n_faces)))  # fmt: skip
    return exact_check(shape, rel, faces, pairs, p, cancel, seek_s, geo=geo)


def _component(faces) -> tuple:
    """Of 1-based faces."""
    a, b = faces[0] - 1, faces[-1] - 1
    return ("face", a) if a == b else ("pair", min(a, b), max(a, b))


def _on_reference(rel, faces, pairs, p: SIParams, cancel) -> list[dict]:
    """Those of the open ``faces`` and ``pairs`` that touch on the reference already, as the sampled
    rule finds there (kept in the context: the file is asked about the same ones). They stay open; a
    witness of that rule on the shape could not be told from this contact."""
    known, out, ids = rel.cache.setdefault("ref_components", {}), [], rel.base.index.faces
    new = [k for k in faces if ("face", k) not in known]
    new_pairs = [ij for ij in pairs if ("pair", *ij) not in known]
    if new or new_pairs:
        known.update(component_check(rel.base, new, new_pairs, p, cancel_check=cancel))
    for c in [("face", k) for k in faces] + [("pair", *ij) for ij in pairs]:
        status, margin, how = known[c]
        if status == INTERSECTING:
            i, j = c[1], c[-1]
            out.append({"pair": [ids[i], ids[j]], "faces": [i + 1, j + 1],
                        "d_ref_mm": float(margin or 0.0), "how": how})  # fmt: skip
    return out


def _reasons(bent: dict, hull: dict, wit: dict, own: list[dict]) -> list[dict]:
    """Why the components left open are open, those with points as evidence first. ``own``: faces
    that cross themselves, on the reference too."""
    out = [{"pair": w["pair"], "how": w["how"], "margin": w["distance_mm"]}
           for w in (*wit["inherited"], *wit["near"].values())]  # fmt: skip
    out += [{"pair": w["pair"], "margin": w["distance_mm"],
             "how": f"common point within the tolerance ({w['edge_tolerance_mm']:.2g} mm) of edge "
                    f"{w['edge']} of face {w['face']}: a wedge between the two faces thinner than "
                    "the result's accuracy"} for w in wit["at_edges"].values()]  # fmt: skip
    told = {tuple(r["pair"]) for r in out}
    out += [{"pair": o["faces"], "how": f"hull: {o['why']}"} for o in hull["open"]
            if tuple(o["faces"]) not in told]  # fmt: skip
    out += [{"face": w["face"], "how": w["how"], "margin": w["margin"]} for w in own]
    told_faces = {w["face"] for w in own}
    return out + [{"face": o["face"], "how": f"cones: {o['why']}"} for o in bent["open"]
                  if o["face"] not in told_faces]  # fmt: skip


def _hull_summary(hull: dict) -> dict:
    """The report section of the pairs."""
    return {
        "how": "Bezier patches of the result, convex hulls separated by clear_margin (boxes or "
        "the centroid axis); adjacent pairs: up to the tolerance of what they share (band = "
        f"(twice that tolerance + {TOUCH_MM:g}) / sin(wedge / 2), at least {TIGHT_MM:g} mm)",
        "non_adjacent_cleared": len(hull["non_adjacent_cleared"]),
        "adjacent_cleared": len(hull["adjacent_cleared"]),
        "together": hull["together"],  # ... of these, all subdivided at once
        "reference_contacts": len(hull["reference_contacts"]),
        "apart_below_margin": [[i + 1, j + 1] for i, j in hull["apart_below_margin"]],
        # cleared, but closer than TOUCH_MM somewhere beside a corner (``sharedband.opening``)
        "opened": [[i + 1, j + 1] for i, j in hull["opened"]],
        "needles": hull["needles"][:LISTED],  # cleared but for the tip of a third face (``needle``)
        "n_needles": len(hull["needles"]),
        "budget_skipped": hull["budget_skipped"],
        "work_budget": hull["work_budget"],
        "backstop_reached": hull["backstop_reached"],
        "open": hull["open"][:LISTED],
        "n_open": len(hull["open"]),
        "seconds": hull["seconds"],
    }


def _faces_summary(bent: dict, total: int, plain: int) -> dict:
    """The report section of the faces."""
    return {
        "how": "embedded by type, or parts that are one-to-one by the tangent cones of the Bezier "
        "hodographs and hull separation of the others (report 37)",
        "total": total,
        "exact_type": plain,
        "exact_cones": len(bent["cleared"]),
        "reference_contacts": len(bent["reference_contacts"]),
        "budget_skipped": bent["budget_skipped"],
        "open": bent["open"][:LISTED],
        "n_open": len(bent["open"]),
        "seconds": bent["seconds"],
    }


__all__ = ["NEAR_MM", "exact_check", "settle"]
