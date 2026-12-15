"""Study runner. Phases:

* ``kernel``  the three kernel checkers on the raw shape and, for each remedy (periodic
  representation, seam split), on the remedied shape; label verification by the mesh oracle.
* ``si``      the independent check (three-valued) with the frozen/candidate rule.

Cases run in persistent worker processes; the parent enforces a hard per-case timeout (a timed
out case is recorded as status ``timeout`` and is not retried). Rows are appended to JSONL, so
finished cases are never recomputed.

    python research/prototypes/si_study/run_study.py --phase kernel --corpus A --workers 2
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "benchmarks", ROOT / "research" / "prototypes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from si_study.common import DATA  # noqa: E402

TIMEOUT_S = 300
_MEMO: dict = {}


# ----------------------------------------------------------------------------- specs
def _family_specs() -> list[dict]:
    from brep_update.run_probe import list_parts

    seen: dict = {}
    out = []
    for p in list_parts():
        if p["split"] == "test":
            continue
        root = "exp" if "experiments" in p["path"].replace("\\", "/") else "syn"
        key = (p["family"], root)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            continue
        for form in ("exact", "nurbs"):
            out.append(
                {
                    "kind": "family",
                    "id": f"{p['id']}_{form}",
                    "part": p["id"],
                    "path": p["path"],
                    "form": form,
                    "group": "family_" + form,
                    "label": "valid",
                }
            )
    return out


def _geo_specs(seeds, prefix="") -> list[dict]:
    from si_study import corpus

    out = []
    for s in seeds:
        for c in corpus.generate_geometric([s]):
            out.append(
                {
                    "kind": "geo",
                    "seed": s,
                    "id": prefix + c.id + f"_s{s}",
                    "cid": c.id,
                    "group": c.group,
                    "label": c.label,
                }
            )
    return out


def _analytic_specs(seeds) -> list[dict]:
    from si_study import corpus

    out = []
    for s in seeds:
        for c in corpus.analytic_cases(s):
            out.append(
                {
                    "kind": "analytic",
                    "seed": s,
                    "id": c.id,
                    "cid": c.id,
                    "group": c.group,
                    "label": "valid",
                }
            )
    return out


def _real_specs(test: bool = False) -> list[dict]:
    from si_study import realcases

    out = []
    for split in ("test",) if test else ("dev", "val"):
        for r in realcases.rows(split):
            if r["group"] == "dev_fields" and test:
                continue
            flagged0 = (r.get("si_settle") or {}).get("flagged_initial", 0) or 0
            strict = (r.get("strict") or {}).get("self_intersection_reports")
            if "strict" not in r:
                continue
            if test and (r["strict"].get("strict_success") or (strict or 0) == 0):
                continue  # test: only the failing self-interference cases
            out.append(
                {
                    "kind": "real",
                    "id": realcases.case_id(r),
                    "row": r,
                    "group": "real_" + split,
                    "label": "valid?",
                    "flagged_default": flagged0,
                    "reports_final": strict,
                }
            )
    # drop duplicates by id
    seen, uniq = set(), []
    for s in out:
        if s["id"] not in seen:
            seen.add(s["id"])
            uniq.append(s)
    return uniq


def enumerate_specs(corpus_name: str) -> list[dict]:
    if corpus_name == "A":
        return _analytic_specs([0]) + _geo_specs([0, 1]) + _family_specs()
    if corpus_name == "B":
        return _analytic_specs([100]) + _geo_specs([100, 101])
    if corpus_name == "real":
        sp = _real_specs()
        fl = [s for s in sp if (s["reports_final"] or s["flagged_default"])]
        ok = [s for s in sp if not (s["reports_final"] or s["flagged_default"])]
        return fl + ok[: max(8, len(fl) // 2)]
    if corpus_name == "test":
        return _real_specs(test=True)
    raise ValueError(corpus_name)


# ----------------------------------------------------------------------------- builders
def build(spec: dict):
    """Returns (shape, reference_or_None, extra_meta)."""
    from si_study import corpus, realcases
    from si_study.common import load_shape

    k = spec["kind"]
    if k in ("analytic", "geo"):
        key = (k, spec["seed"])
        if key not in _MEMO:
            cs = (
                corpus.analytic_cases(spec["seed"])
                if k == "analytic"
                else corpus.generate_geometric([spec["seed"]])
            )
            _MEMO[key] = {c.id: c for c in cs}
        c = _MEMO[key][spec["cid"]]
        return c.shape, None, c.meta | {"kind": c.kind}
    if k == "family":
        from rsbench.occ_utils import read_step

        shp = read_step(spec["path"])
        if spec["form"] == "nurbs":
            shp = corpus.to_nurbs(shp)
        return shp, None, {"kind": "solid"}
    if k == "real":
        meta = realcases.rebuild(spec["row"])
        ref = load_shape(realcases.CASES / f"{meta['id']}_ref.brep")
        new = load_shape(realcases.CASES / f"{meta['id']}_new.brep")
        return (
            new,
            ref,
            {
                "kind": "solid",
                **{kk: meta[kk] for kk in ("lipschitz", "max_displacement", "hausdorff_max")},
            },
        )
    raise ValueError(k)


# ------------------------------------------------------------------------------ phases
def phase_kernel(spec: dict) -> dict:
    from si_study import kernel, oracle, remedies
    from si_study.common import bbox_diag

    shape, _ref, meta = build(spec)
    row = {"id": spec["id"], "group": spec["group"], "label": spec["label"], "kind": spec["kind"]}
    row["meta"] = {k: v for k, v in meta.items() if k != "rule"}
    if spec["kind"] == "geo" and spec["group"] != "looped_face":
        d = bbox_diag(shape)
        o = oracle.mesh_intersections(shape, 0.008 * d, max_edge=0.05 * d)
        row["oracle_pairs"] = o["n_pairs"]
        n = o["n_pairs"]
        if spec["label"] == "intersecting" and n < 10:
            row["label"] = "excluded"
        if spec["label"] == "valid" and n > 4:
            row["label"] = "excluded"
    elif spec["group"] == "looped_face":
        d = bbox_diag(shape)
        o = oracle.mesh_intersections(shape, 0.008 * d, max_edge=0.05 * d)
        row["oracle_pairs"] = o["n_pairs"]
        if (spec["label"] == "intersecting") != (o["n_pairs"] >= 10):
            row["label"] = "excluded"
    row["raw"] = kernel.run_all(shape)
    for name, fn in (("periodic", remedies.periodize), ("split", remedies.split_closed)):
        try:
            out, rep = fn(shape)
        except Exception as exc:  # noqa: BLE001
            row[name] = {"error": f"{type(exc).__name__}: {str(exc)[:150]}"}
            continue
        changed = bool(rep.get("faces_made_periodic") or rep.get("faces_split"))
        res = {"report": rep, "changed": changed}
        if not changed:
            res["checks"] = row["raw"]
        else:
            res["checks"] = {
                "analyzer": kernel.analyzer(out),
                "checker_si": kernel.checker_si(out),
            }
        row[name] = res
    return row


def phase_si(spec: dict, params_json: dict) -> dict:
    from si_study import sicheck

    shape, ref, meta = build(spec)
    p = sicheck.Params(**params_json)
    p.use_reference = ref is not None
    r = sicheck.check_shape(shape, p, ref)
    comp = r.pop("components", {})
    row = {
        "id": spec["id"],
        "group": spec["group"],
        "label": spec["label"],
        "verdict": r["verdict"],
        "margin_mm": r.get("margin_mm"),
        "level": r.get("level"),
        "seconds": r["seconds"],
        "n_points": r.get("n_points"),
        "witnesses": r.get("witnesses"),
        "reasons": r.get("reasons"),
        "max_normal_step_deg": r.get("max_normal_step_deg"),
        "ref_normal_dev_deg": r.get("ref_normal_dev_deg"),
        "meta": {k: v for k, v in meta.items() if k != "rule"},
    }
    nonadj = [c["margin"] for c in comp.get("nonadjacent", []) if c.get("margin") is not None]
    row["min_nonadjacent_margin"] = min(nonadj) if nonadj else None
    return row


def run_one(phase: str, spec: dict, params_json: dict) -> dict:
    t0 = time.perf_counter()
    try:
        row = phase_kernel(spec) if phase == "kernel" else phase_si(spec, params_json)
        row["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        row = {
            "id": spec["id"],
            "group": spec["group"],
            "label": spec["label"],
            "status": "error",
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            "trace": traceback.format_exc()[-600:],
        }
    row["wall_s"] = time.perf_counter() - t0
    return row


def _worker(phase, params_json, q_in, q_out):
    while True:
        spec = q_in.get()
        if spec is None:
            return
        q_out.put(("start", spec["id"], time.time()))
        q_out.put(("done", spec["id"], run_one(phase, spec, params_json)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("kernel", "si"), required=True)
    ap.add_argument("--corpus", required=True, choices=("A", "B", "real", "test"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--budget-min", type=float, default=25.0)
    a = ap.parse_args()
    params_json = json.loads(a.params)
    out = DATA / "results" / f"{a.phase}_{a.corpus}{a.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(ln)["id"] for ln in out.read_text().splitlines() if ln.strip()}
    specs = [s for s in enumerate_specs(a.corpus) if s["id"] not in done]
    if a.limit:
        specs = specs[: a.limit]
    print(f"{len(specs)} cases to run -> {out}", flush=True)
    ctx = mp.get_context("spawn")
    t_start = time.time()
    pending = list(specs)
    workers = {}  # wid -> dict(proc, q_in, q_out, current, t0)

    def spawn(wid):
        qi, qo = ctx.Queue(), ctx.Queue()
        pr = ctx.Process(target=_worker, args=(a.phase, params_json, qi, qo), daemon=True)
        pr.start()
        workers[wid] = {"proc": pr, "qi": qi, "qo": qo, "cur": None, "t0": 0.0}

    def feed(wid):
        w = workers[wid]
        if pending:
            spec = pending.pop(0)
            w["cur"], w["t0"] = spec, time.time()
            w["qi"].put(spec)
        else:
            w["cur"] = None

    for wid in range(a.workers):
        spawn(wid)
        feed(wid)
    n_done = 0
    with out.open("a") as fh:
        while any(w["cur"] is not None for w in workers.values()):
            time.sleep(0.5)
            if time.time() - t_start > a.budget_min * 60:
                print("batch budget reached; stopping", flush=True)
                for w in workers.values():
                    if w["proc"].is_alive():
                        w["proc"].terminate()
                break
            for wid, w in list(workers.items()):
                if w["cur"] is None:
                    continue
                try:
                    while True:
                        kind, cid, payload = w["qo"].get_nowait()
                        if kind == "start":
                            w["t0"] = payload
                        elif kind == "done":
                            fh.write(json.dumps(payload, default=float) + "\n")
                            fh.flush()
                            n_done += 1
                            feed(wid)
                            break
                except queue.Empty:
                    pass
                if w["cur"] is not None and time.time() - w["t0"] > TIMEOUT_S:
                    spec = w["cur"]
                    fh.write(
                        json.dumps(
                            {
                                "id": spec["id"],
                                "group": spec["group"],
                                "label": spec["label"],
                                "status": "timeout",
                                "wall_s": TIMEOUT_S,
                            }
                        )
                        + "\n"
                    )
                    fh.flush()
                    w["proc"].terminate()
                    w["proc"].join(5)
                    spawn(wid)
                    feed(wid)
                    n_done += 1
            if n_done and n_done % 10 == 0:
                print(f"{n_done}/{len(specs)} {time.time() - t_start:.0f}s", flush=True)
    for w in workers.values():
        if w["proc"].is_alive():
            w["qi"].put(None)
    print("done", n_done, time.time() - t_start, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
