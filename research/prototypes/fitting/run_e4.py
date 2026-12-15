"""E4: analytic fitting near degeneracy (Q7 cone/cylinder, Q10 torus -> cylinder / sphere).

Run from the repository root (activated env):  python research/prototypes/fitting/run_e4.py
Writes benchmarks/manifests/e4_fitting_results.json and
data/benchmarks/experiments/fitting/e4_fits.json
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "benchmarks", REPO / "research" / "prototypes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
from rsbench.manifest import (  # noqa: E402
    DATA_ROOT,
    MANIFEST_ROOT,
    split_of,
    stable_fraction,
    write_manifest,
)
from rsbench.tolerances import (  # noqa: E402
    FLOAT32_RELATIVE,
    FLOAT64_RELATIVE,
    TIERS_MM,
    InputCharacteristics,
    tier_report,
)

from fitting import fit as F  # noqa: E402
from fitting import geom as G  # noqa: E402

FAR_SHIFT = np.array([3000.0, -4000.0, 2500.0])
MAX_POINTS = 500
GROUPS = ("cyl_patch", "cone_small", "torus_to_cyl", "torus_to_sph", "sphere_cap")
SAMPLINGS = ["occ", "grid"]
BASE_VARIANTS = ["near64", "near32", "far32", "far64_raw"]
VARIANTS = [f"{s}:{v}" for s in SAMPLINGS for v in BASE_VARIANTS]
CANDIDATES = ["plane", "sphere", "cylinder", "cone", "torus"]
METHODS = ["faithful", "odf"]


def build_cases() -> list[dict]:
    cases = []

    def add(group, true_kind, p, name):
        cases.append({"base_id": f"{group}:{name}", "group": group, "true": true_kind, "p": p})

    for R in (5, 20):
        for sw in (5, 10, 20, 45, 90):
            add("cyl_patch", "cylinder", dict(R=R, sweep=sw, length=20), f"R{R}_sw{sw}")
    for be in (0.5, 1, 2, 3, 5, 10):
        for sw in (30, 90):
            add(
                "cone_small",
                "cone",
                dict(R0=10, half_angle=be, sweep=sw, length=20),
                f"b{be}_sw{sw}",
            )
    for R in (20, 50, 100, 300, 1000, 3000, 10000, 30000, 100000, 1000000):
        for sv in (60, 180):
            sm = math.degrees(20.0 / R)
            add(
                "torus_to_cyl",
                "torus",
                dict(R=R, r=10, sweep_major=sm, sweep_minor=sv),
                f"R{R}_sv{sv}",
            )
    for R in (0.1, 0.5, 1, 2, 5):
        add("torus_to_sph", "torus", dict(R=R, r=10, sweep_major=40, sweep_minor=40), f"R{R}")
    for R in (10, 50):
        for cap in (5, 10, 20, 40, 90):
            add("sphere_cap", "sphere", dict(R=R, cap=cap), f"R{R}_cap{cap}")
    for c in cases:
        c["split"] = split_of(c["base_id"])
    return cases


def case_instances(cases):
    for c in cases:
        for v in VARIANTS:
            yield {**c, "variant": v, "id": f"{c['base_id']}|{v}"}


def patch_stats(kind, geom, dense):
    d = np.abs(G.dist(kind, geom, dense))
    return float(d.max()), float(np.sqrt(np.mean(d**2)))


def param_errors(kind, gt, g, pts):
    """Parameter errors of the fitted true-type geometry against exact ground truth."""
    if g is None:
        return {}
    out = {}
    c = pts.mean(axis=0)
    if kind == "cylinder":
        out["radius_err"] = abs(g["R"] - gt["R"])
        out["axis_err_deg"] = G.axis_angle_deg(g["a"], gt["a"])
        pc = gt["p0"] + ((c - gt["p0"]) @ gt["a"]) * gt["a"]
        out["axis_pos_err"] = G.line_point_distance(g["p0"], g["a"], pc)
    elif kind == "cone":
        out["half_angle_err_deg"] = abs(math.degrees(g["beta"] - gt["beta"]))
        out["axis_err_deg"] = G.axis_angle_deg(g["a"], gt["a"])
        h = (c - gt["apex"]) @ gt["a"]
        hf = (c - g["apex"]) @ g["a"]
        out["radius_at_centre_err"] = abs(hf * math.tan(g["beta"]) - h * math.tan(gt["beta"]))
    elif kind == "sphere":
        out["radius_err"] = abs(g["R"] - gt["R"])
        out["centre_err"] = float(np.linalg.norm(g["c"] - gt["c"]))
    elif kind == "torus":
        out["minor_radius_err"] = abs(g["r"] - gt["r"])
        out["major_curv_err"] = abs(1.0 / max(g["R"], 1e-12) - 1.0 / gt["R"])
        out["axis_err_deg"] = G.axis_angle_deg(g["a"], gt["a"])
    return out


def evaluate(args):
    inst, tols, *rest = args
    true_only = bool(rest and rest[0])
    rng = np.random.default_rng(int(stable_fraction(inst["id"], "e4") * 2**31))
    lin, ang = (0.005, 0.05) if inst["group"] in ("cyl_patch", "cone_small") else (0.02, 0.1)
    patch = G.make_patch(inst["true"], inst["p"], lin, ang)
    rot = G.random_rotation(rng)
    sampling, vname = inst["variant"].split(":")
    far = vname.startswith("far")
    patch = G.transform_patch(patch, rot, FAR_SHIFT if far else np.zeros(3))
    v = patch["vertices"].copy()
    f32 = vname.endswith("32")
    if f32:
        v = v.astype(np.float32).astype(np.float64)
    normals = G.vertex_normals(patch["vertices"], patch["triangles"])
    if sampling == "grid":  # FE-node-like uniform parametric grid of exact points
        gv, gn = G.grid_patch(inst["true"], inst["p"])
        v = gv @ rot.T + (FAR_SHIFT if far else 0.0)
        normals = gn @ rot.T
        patch["vertices"] = v.copy()
        if f32:
            v = v.astype(np.float32).astype(np.float64)
    if len(v) > MAX_POINTS:  # seeded random thinning keeps exact vertices, bounds runtime
        keep = np.sort(rng.choice(len(v), MAX_POINTS, replace=False))
        v, normals = v[keep], normals[keep]
    raw = vname.endswith("raw")
    maxc = float(np.abs(v).max())
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    rel = FLOAT32_RELATIVE if f32 else FLOAT64_RELATIVE
    ok_thr = 1e-6 + 8.0 * rel * maxc
    ch = InputCharacteristics(
        max_abs_coordinate_mm=maxc,
        diagonal_mm=diag,
        coordinate_precision="float32" if f32 else "float64",
    )
    prep = F.prepare(v, raw)
    seeds = F.make_seeds(prep.fwd(v), normals)
    out = {
        "id": inst["id"],
        "base_id": inst["base_id"],
        "group": inst["group"],
        "variant": inst["variant"],
        "true": inst["true"],
        "split": inst["split"],
        "params": inst["p"],
        "n_vertices": len(v),
        "mesh_settings": [lin, ang],
        "diag_mm": diag,
        "ok_threshold_mm": ok_thr,
        "gauss_sin_beta": seeds["gauss_sin_beta"],
        "gauss_cond": seeds["gauss_cond"],
        "methods": {},
    }
    for m in METHODS:
        fits = {}
        rec = {}
        for kind in [inst["true"]] if true_only else CANDIDATES:
            t0 = time.perf_counter()
            fit = F.fit_surface(kind, m, v, normals, tol=tols[m], raw=raw, seeds=seeds, prep=prep)
            dt = time.perf_counter() - t0
            if fit.geom is not None and fit.resid is not None:
                pmax, prms = patch_stats(kind, fit.geom, patch["dense"])
            else:
                pmax = prms = float("inf")
            fits[kind] = fit
            rec[kind] = {
                "max": fit.max_abs,
                "rms": fit.rms,
                "sse": fit.sse,
                "nfev": fit.nfev,
                "cond": fit.cond,
                "seed": fit.seed,
                "patch_max": pmax,
                "patch_rms": prms,
                "time_s": dt,
            }
        tk = inst["true"]
        tf = fits[tk]
        rec["true_fit"] = {
            "converged": bool(tf.resid is not None and tf.max_abs <= ok_thr),
            "tiers": tier_report(rec[tk]["patch_max"], ch)
            if np.isfinite(rec[tk]["patch_max"])
            else {},
            "param_err": param_errors(tk, patch["geometry"], tf.geom, v),
        }
        out["methods"][m] = rec
    return out


# ---------------------------------------------------------------------------- tuning ---------
def tune_tolerance(cases):
    """Pick the LM stopping tolerance per method on dev cases (true-type fit success, then nfev)."""
    dev = [c for c in cases if c["split"] == "dev"]
    insts = [
        {**c, "variant": v, "id": f"{c['base_id']}|{v}"}
        for c in dev
        for v in ("occ:near64", "grid:far32")
    ]
    grid = [1e-6, 1e-8, 1e-10, 1e-12]
    table = {}
    with mp.get_context("spawn").Pool(min(10, mp.cpu_count())) as pool:
        for tol in grid:
            res = pool.map(
                evaluate,
                [(i, {"faithful": tol, "odf": tol}, True) for i in insts],
                chunksize=2,
            )
            for m in METHODS:
                conv = [r["methods"][m]["true_fit"]["converged"] for r in res]
                nf = [r["methods"][m][r["true"]]["nfev"] for r in res]
                table[(m, tol)] = (float(np.mean(conv)), float(np.median(nf)))
    best = {}
    for m in METHODS:
        best[m] = max(grid, key=lambda t: (round(table[(m, t)][0], 6), -table[(m, t)][1]))
    log = [
        {
            "method": m,
            "tol": t,
            "dev_success_rate": table[(m, t)][0],
            "dev_median_nfev": table[(m, t)][1],
        }
        for (m, t) in table
    ]
    return best, log


# ------------------------------------------------------------------------- selection ---------
def select_for(rec_methods, rule, hp, scale):
    fits = {}
    for k, r in rec_methods.items():
        if k in CANDIDATES and np.isfinite(r["sse"]):
            fits[k] = type("X", (), {})()
            fits[k].resid = np.zeros(1)
            fits[k].sse, fits[k].max_abs, fits[k].n = r["sse"], r["max"], r["_n"]
    return fits


def choose(rec, rule, hp, scale, n, groups_candidates):
    """Type chosen by a rule from stored candidate summaries. rec: kind -> summary dict."""
    cand = [k for k in groups_candidates if k in rec and np.isfinite(rec[k]["sse"])]
    if not cand:
        return None
    if rule == "simplest":
        ok = [k for k in cand if rec[k]["max"] <= hp]
        if ok:
            return min(ok, key=lambda k: (G.PARAM_COUNT[k], rec[k]["sse"]))
        return min(cand, key=lambda k: rec[k]["sse"])
    if rule in ("gaic", "gmdl"):
        eps = hp

        def val(k):
            m = G.PARAM_COUNT[k]
            if rule == "gaic":
                return F.g_aic(rec[k]["sse"], n, m, eps)
            return F.g_mdl(rec[k]["sse"], n, m, eps, scale)

        return min(cand, key=val)
    raise ValueError(rule)


HP_GRID = {
    "simplest": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1],
    "gaic": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
    "gmdl": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
}
TIER_FIXED = {"simplest": ("engineering", 0.010), "gaic": ("engineering", 0.010 / 3.0)}


def eval_rule(results, method, rule, hp, split=None, group=None, variants=None):
    n_ok = n_acc = n = 0
    for r in results:
        if split and r["split"] != split:
            continue
        if group and r["group"] != group:
            continue
        if variants and r["variant"] not in variants:
            continue
        rec = r["methods"][method]
        pick = choose(rec, rule, hp, r["diag_mm"], r["n_vertices"], CANDIDATES)
        n += 1
        if pick == r["true"]:
            n_ok += 1
        if pick is not None and rec[pick]["patch_max"] <= TIERS_MM["engineering"]:
            n_acc += 1
    return (n_ok / n if n else float("nan"), n_acc / n if n else float("nan"), n)


def sel_variants(sampling):
    return [f"{sampling}:{v}" for v in BASE_VARIANTS if v != "far64_raw"]


def tune_rules(results):
    best = {}
    for sampling in SAMPLINGS:
        for m in METHODS:
            for rule in ("simplest", "gaic", "gmdl"):
                scores = []
                for hp in HP_GRID[rule]:
                    acc, accept, n = eval_rule(
                        results, m, rule, hp, split="dev", variants=sel_variants(sampling)
                    )
                    scores.append((acc, accept, hp))
                # best dev accuracy; ties -> larger hp (simpler model)
                top = max(scores, key=lambda s: (round(s[0], 9), s[2]))
                best[(m, rule, sampling)] = {"hp": top[2], "dev_accuracy": top[0], "grid": scores}
    return best


# ---------------------------------------------------------------------------- aggregate -------
def med(x):
    x = [v for v in x if np.isfinite(v)]
    return float(np.median(x)) if x else float("nan")


def summarise(results, tuned):
    out = {}
    # fit quality for the true type
    rows = []
    for split in ("dev", "val", "test", "all"):
        for grp in ("cyl_patch", "cone_small", "torus_to_cyl", "torus_to_sph", "sphere_cap"):
            for var in VARIANTS:
                for m in METHODS:
                    sel = [
                        r
                        for r in results
                        if r["group"] == grp
                        and r["variant"] == var
                        and (split == "all" or r["split"] == split)
                    ]
                    if not sel:
                        continue
                    tf = [r["methods"][m][r["true"]] for r in sel]
                    conv = [r["methods"][m]["true_fit"]["converged"] for r in sel]
                    pe = [x["patch_max"] for x in tf]
                    rows.append(
                        {
                            "split": split,
                            "group": grp,
                            "variant": var,
                            "method": m,
                            "n": len(sel),
                            "converged_rate": float(np.mean(conv)),
                            "median_patch_err_mm": med(pe),
                            "max_patch_err_mm": float(np.nanmax(pe))
                            if np.isfinite(pe).any()
                            else None,
                            "median_vertex_max_resid_mm": med([x["max"] for x in tf]),
                            "median_nfev": med([x["nfev"] for x in tf]),
                            "median_log10_cond": med(
                                [math.log10(x["cond"]) for x in tf if x["cond"] and x["cond"] > 0]
                            ),
                            "tier_pass_rate": {
                                t: float(
                                    np.mean(
                                        [
                                            r["methods"][m]["true_fit"]["tiers"].get(t) == "pass"
                                            for r in sel
                                        ]
                                    )
                                )
                                for t in TIERS_MM
                            },
                            "tier_not_resolvable_rate": {
                                t: float(
                                    np.mean(
                                        [
                                            r["methods"][m]["true_fit"]["tiers"].get(t)
                                            == "not_resolvable"
                                            for r in sel
                                        ]
                                    )
                                )
                                for t in TIERS_MM
                            },
                        }
                    )
    out["fit_quality"] = rows
    # selection accuracy (raw-placement variant excluded: fits do not converge there)
    sel_rows = []
    grows = []
    for sampling in SAMPLINGS:
        vs = sel_variants(sampling)
        for m in METHODS:
            for rule in ("simplest", "gaic", "gmdl"):
                hp = tuned[(m, rule, sampling)]["hp"]
                settings = [("tuned_on_dev", hp)]
                if rule in TIER_FIXED:
                    settings.append((f"fixed_{TIER_FIXED[rule][0]}", TIER_FIXED[rule][1]))
                for label, h in settings:
                    for split in ("dev", "val", "test"):
                        acc, accept, n = eval_rule(results, m, rule, h, split=split, variants=vs)
                        sel_rows.append(
                            {
                                "sampling": sampling,
                                "method": m,
                                "rule": rule,
                                "setting": label,
                                "hp": h,
                                "split": split,
                                "type_accuracy": acc,
                                "acceptable_rate_engineering": accept,
                                "n": n,
                            }
                        )
                for grp in GROUPS:
                    for split in ("test", "all"):
                        acc, accept, n = eval_rule(
                            results,
                            m,
                            rule,
                            hp,
                            split=None if split == "all" else split,
                            group=grp,
                            variants=vs,
                        )
                        grows.append(
                            {
                                "sampling": sampling,
                                "method": m,
                                "rule": rule,
                                "group": grp,
                                "split": split,
                                "type_accuracy": acc,
                                "acceptable_rate_engineering": accept,
                                "n": n,
                            }
                        )
    out["selection"] = sel_rows
    out["selection_by_group"] = grows
    return out


def param_error_summary(results):
    rows = []
    for var in VARIANTS:
        for grp in GROUPS:
            for m in METHODS:
                sel = [r for r in results if r["group"] == grp and r["variant"] == var]
                keys = sorted({k for r in sel for k in r["methods"][m]["true_fit"]["param_err"]})
                row = {"variant": var, "group": grp, "method": m, "n": len(sel)}
                for k in keys:
                    vals = [
                        r["methods"][m]["true_fit"]["param_err"][k]
                        for r in sel
                        if k in r["methods"][m]["true_fit"]["param_err"]
                    ]
                    row[f"median_{k}"] = med(vals)
                    row[f"max_{k}"] = float(np.nanmax(vals)) if vals else None
                rows.append(row)
    return rows


def gauss_rule_rows(results):
    """Q7 third remedy: sin(half angle) from the Gauss-map plane distance (Benko-Varady style)."""
    rows = []
    thr_grid = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    for sampling in SAMPLINGS:
        base = [
            r
            for r in results
            if r["group"] in ("cone_small", "cyl_patch") and r["variant"] == f"{sampling}:near64"
        ]
        for thr in thr_grid:
            for split in ("dev", "test"):
                sel = [r for r in base if r["split"] == split]
                right = 0
                for r in sel:
                    sb = r["gauss_sin_beta"]
                    pick = "cylinder" if (not np.isfinite(sb) or sb < thr) else "cone"
                    right += pick == r["true"]
                rows.append(
                    {
                        "sampling": sampling,
                        "threshold_sin_beta": thr,
                        "split": split,
                        "accuracy": right / max(1, len(sel)),
                        "n": len(sel),
                    }
                )
    return rows


def main():
    t0 = time.time()
    cases = build_cases()
    tols, tune_log = tune_tolerance(cases)
    print("tuned LM tolerances (dev):", tols, f"{time.time() - t0:.0f}s", flush=True)
    insts = list(case_instances(cases))
    with mp.get_context("spawn").Pool(min(10, mp.cpu_count())) as pool:
        results = pool.map(evaluate, [(i, tols, False) for i in insts], chunksize=2)
    print(f"evaluated {len(results)} instances in {time.time() - t0:.0f}s", flush=True)
    # n vertices needed by IC rules
    for r in results:
        for m in METHODS:
            r["methods"][m]["_n"] = r["n_vertices"]
    tuned = tune_rules(results)
    summ = summarise(results, tuned)
    summ["gauss_rule"] = gauss_rule_rows(results)
    summ["tuned_hyperparameters"] = {
        f"{m}/{rule}/{sampling}": {"hp": v["hp"], "dev_accuracy": v["dev_accuracy"]}
        for (m, rule, sampling), v in tuned.items()
    }
    DATA = DATA_ROOT / "experiments" / "fitting"
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "e4_fits.json").write_text(json.dumps(results, default=float))
    compact = []
    for r in results:
        row = {k: r[k] for k in ("id", "group", "variant", "true", "split", "n_vertices")}
        for m in METHODS:
            tf = r["methods"][m][r["true"]]
            row[m] = {
                "converged": r["methods"][m]["true_fit"]["converged"],
                "patch_max": tf["patch_max"],
                "vmax": tf["max"],
                "nfev": tf["nfev"],
                "param_err": r["methods"][m]["true_fit"]["param_err"],
            }
        compact.append(row)
    (DATA / "e4_per_case_true_type.json").write_text(json.dumps(compact, default=float))
    summ["param_error_summary"] = param_error_summary(results)
    write_manifest(
        MANIFEST_ROOT / "e4_fitting_results.json",
        {
            "experiment": "E4",
            "questions": ["Q7", "Q10"],
            "description": "Analytic fitting near degeneracy on exact CAD tessellation vertices",
            "seeds": "per-case seed = stable_fraction(case id, 'e4')",
            "variants": VARIANTS,
            "far_shift_mm": FAR_SHIFT.tolist(),
            "lm_tolerance_tuned_on_dev": tols,
            "lm_tolerance_tuning_log": tune_log,
            "n_instances": len(results),
            "summary": summ,
            "runtime_s": time.time() - t0,
        },
    )
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
