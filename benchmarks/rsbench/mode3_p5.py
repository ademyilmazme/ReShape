"""Phase 5 (P5.0): the SimJEB dev-split case builder and the fixed P5 dev subset.

The P5 dev subset is 12 models of the SimJEB **dev** split with a valid STEP (OpenCascade
BRepCheck), one load case each:

* 10 "tight" models: reference maximum entity tolerance < 0.05 mm. The 19 such models are sorted
  by (face count, model id) and 10 evenly spaced entries are taken (indices
  ``round(linspace(0, 18, 10))``; the largest model, 394, is the last one).
* 2 "loose" models (473, 9): reference tolerance >= 0.05 mm, to measure the tolerance-floor
  problem later (473: 0.12 mm, 9: 0.0501 mm).

The load case of a model is the one (``ver``, ``hor``, ``dia``, ``tor``) with the largest
``max |U|`` over the surface nodes (deterministic; ties would go to the first in that order).

Face counts and reference tolerances were measured once (OpenCascade 8.0 on the STEP files); they
are frozen below so that the subset needs no geometry kernel to be built.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from .mode3_simjeb import LOAD_COLUMNS, ROOT, SJCase, load_nodes

#: STEP files of the dev split that OpenCascade (BRepCheck) reports as invalid
INVALID_STEP_DEV = ("21", "259", "316", "332", "580")
#: measured: model -> (face count, reference maximum entity tolerance in mm); valid dev STEP only
DEV_REFERENCE = {
    "148": (481, 0.020), "166": (252, 0.0196), "169": (183, 0.166), "192": (339, 0.0193),
    "205": (124, 0.0101), "22": (681, 0.0187), "220": (1093, 0.0039), "248": (56, 0.197),
    "268": (145, 0.123), "270": (650, 0.020), "275": (381, 0.0201), "337": (414, 0.013),
    "345": (419, 0.0106), "348": (95, 0.183), "394": (2808, 0.0126), "417": (138, 0.0099),
    "446": (330, 0.0111), "459": (118, 0.0187), "466": (283, 0.202), "473": (106, 0.12),
    "479": (249, 0.0127), "515": (353, 0.0123), "55": (219, 0.0124), "560": (830, 0.0197),
    "576": (219, 0.0126), "630": (176, 0.197), "9": (371, 0.0501),
}  # fmt: skip
TIGHT_MAX_TOL_MM = 0.05
N_TIGHT = 10
LOOSE_MODELS = ("473", "9")


def select_tight_models() -> list[str]:
    """10 evenly spaced (by sorted face count) of the valid dev models with reference tolerance
    < 0.05 mm; the largest model is included."""
    tight = sorted((f, m) for m, (f, tol) in DEV_REFERENCE.items() if tol < TIGHT_MAX_TOL_MM)
    idx = np.unique(np.round(np.linspace(0, len(tight) - 1, N_TIGHT)).astype(int))
    return [tight[i][1] for i in idx]


def best_load_case(model: str) -> str:
    """The load case with the largest max |U| (first in ``ver, hor, dia, tor`` on a tie)."""
    best, best_u = "", -1.0
    for lc in LOAD_COLUMNS:
        _, _, U = load_nodes(model, lc)
        u = float(np.linalg.norm(U, axis=1).max())
        if u > best_u:
            best, best_u = lc, u
    return best


#: the P5 dev subset: (model, load case); load cases were derived with ``best_load_case``
P5_DEV_SUBSET: tuple[tuple[str, str], ...] = (
    ("459", "ver"), ("417", "ver"), ("576", "ver"), ("166", "ver"), ("192", "ver"),
    ("275", "ver"), ("345", "ver"), ("270", "ver"), ("560", "ver"), ("394", "ver"),
    ("473", "ver"), ("9", "ver"),
)  # fmt: skip


def build_p5_dev_cases() -> tuple[list[SJCase], list[dict[str, str]]]:
    """The 12 P5 dev cases and the other dev models with the reason they are not in the subset."""
    from .manifest import split_of

    items = json.loads((ROOT / "benchmarks" / "manifests" / "subset_simjeb.json")
                       .read_text(encoding="utf-8"))["items"]  # fmt: skip
    dev = sorted((it["id"] for it in items if it["split"] == "dev"), key=int)
    chosen = dict(P5_DEV_SUBSET)
    cases: list[SJCase] = []
    excluded: list[dict[str, str]] = []
    for model in dev:
        if model in INVALID_STEP_DEV:
            excluded.append({"model": model, "reason": "STEP invalid (OpenCascade BRepCheck)"})
        elif model not in chosen:
            faces, tol = DEV_REFERENCE[model]
            why = (
                "reference tolerance >= 0.05 mm (not selected as loose reference)"
                if tol >= TIGHT_MAX_TOL_MM
                else "not selected (even spacing by face count)"
            )
            excluded.append({"model": model, "reason": why})
    for model, lc in P5_DEV_SUBSET:
        sp = split_of(f"simjeb:{model}")
        if sp != "dev":
            raise ValueError(f"simjeb {model} is in the {sp} split: dev models only")
        cases.append(SJCase(f"simjeb_{model}__{lc}", model, lc, "dev"))
    return cases, excluded


def build_p5_final_cases(split: str) -> list[SJCase]:
    """P5.5 final runs, one case per model: every valid STEP of the dev split (load case
    ``ver``, as for all 12 subset models), the five val models (the first load case of
    ``VAL_CASES``) and the valid test models (``ver``)."""
    from .mode3_simjeb import VAL_CASES, build_simjeb_test_cases

    if split == "dev":
        return [SJCase(f"simjeb_{m}__ver", m, "ver", "dev") for m in sorted(DEV_REFERENCE, key=int)]
    if split == "val":
        return [SJCase(f"simjeb_{m}__{lcs[0]}", m, lcs[0], "val") for m, lcs in VAL_CASES]
    if split == "test":
        return build_simjeb_test_cases("ver")[0]
    raise ValueError(f"unknown split {split!r}")


def subset_description() -> list[dict[str, Any]]:
    return [{"model": m, "load_case": lc, "faces": DEV_REFERENCE[m][0],
             "reference_max_tolerance_mm": DEV_REFERENCE[m][1]}
            for m, lc in P5_DEV_SUBSET]  # fmt: skip
