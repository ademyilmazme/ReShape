"""Aggregates of redesign benchmark rows, per case group (dataset and mesh setting)."""

from __future__ import annotations

import statistics as st


def group_of(row: dict) -> str:
    case = row["case"]
    kind = case.split(":")[0]
    if kind == "synth":
        return f"synth_{case.rsplit(':', 1)[1]}"
    if kind == "step":
        return f"{case.split(':')[1]}_{case.rsplit(':', 1)[1]}"
    if kind == "fe":
        return "simjeb_fe"
    return f"nasa_{case.rsplit(':', 1)[1]}"


def _med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return st.fmean(xs) if xs else None


def _seg(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("status_run") == "ok" and "accuracy" in r]
    return {
        "cases": len(rows), "ok": len(ok),
        "timeouts": sum(r.get("status_run") == "timeout" for r in rows),
        "errors": sum(r.get("status_run") == "error" for r in rows),
        "accuracy_mean": _mean(r["accuracy"] for r in ok),
        "mean_iou_mean": _mean(r["mean_iou"] for r in ok),
        "gt_faces": sum(r["n_gt_faces"] for r in ok),
        "regions": sum(r["n_regions"] for r in ok),
        "extra_segments": sum(r["extra_segments"] for r in ok),
        "merged_faces": sum(r["merged_faces"] for r in ok),
        "boundary_precision_mean": _mean(r.get("boundary_precision") for r in ok),
        "boundary_recall_mean": _mean(r.get("boundary_recall") for r in ok),
        "boundary_precision_1ring_mean": _mean(r.get("boundary_precision_1ring") for r in ok),
        "boundary_recall_1ring_mean": _mean(r.get("boundary_recall_1ring") for r in ok),
        "type_accuracy_area_mean": _mean(r.get("type_accuracy_area") for r in ok),
        "seconds_median": _med(r.get("seconds") for r in ok),
        "seconds_max": max((r.get("seconds") or 0 for r in ok), default=None),
        "seconds_total": sum(r.get("seconds") or 0 for r in ok),
        "peak_mb_max": max((r.get("peak_working_set_mb") or 0 for r in ok), default=None),
    }  # fmt: skip


COMPLETE = ("analytic", "analytic_freeform")


def _mode1(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("status_run") == "ok"]
    res = [r for r in ok if r.get("result")]
    levels: dict[str, int] = {}
    for r in ok:
        levels[str(r.get("level"))] = levels.get(str(r.get("level")), 0) + 1
    status: dict[str, int] = {}
    for r in ok:
        status[r["status"]] = status.get(r["status"], 0) + 1
    exact = [r for r in res if r.get("level") in COMPLETE]

    def ratio(r, k):
        o = (r.get("original") or {}).get(k)
        return r["result"][k] / o if o else None

    return {
        "cases": len(rows), "ok": len(ok),
        "timeouts": sum(r.get("status_run") == "timeout" for r in rows),
        "errors": sum(r.get("status_run") == "error" for r in rows),
        "levels": levels, "status": status,
        "complete_cad": len(exact),
        "valid_results": sum(bool(r.get("result_valid")) for r in res),
        "true_error_max_median_complete": _med(r.get("true_error_max_mm") for r in exact),
        "true_error_rms_median_complete": _med(r.get("true_error_rms_mm") for r in exact),
        "face_ratio_median_complete": _med(ratio(r, "faces") for r in exact),
        "edge_ratio_median_complete": _med(ratio(r, "edges") for r in exact),
        "wall_median": _med(r.get("wall_s") for r in ok),
        "wall_max": max((r.get("wall_s") or 0 for r in ok), default=None),
        "peak_mb_max": max((r.get("peak_working_set_mb") or 0 for r in ok), default=None),
    }  # fmt: skip


def summarise(rows: list[dict], job: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(group_of(r), []).append(r)
    f = _seg if job == "seg" else _mode1
    return {"job": job, "groups": {g: f(rs) for g, rs in sorted(groups.items())},
            "all": f(rows)}  # fmt: skip
