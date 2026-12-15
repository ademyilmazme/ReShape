"""E5: fillet radius estimation on 1-4 facet fillets (Q8).

Run from the repository root:  python research/prototypes/fitting/run_e5.py
Writes benchmarks/manifests/e5_fillet_results.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "benchmarks", REPO / "research" / "prototypes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
from rsbench.manifest import MANIFEST_ROOT, split_of, stable_fraction, write_manifest  # noqa: E402
from rsbench.tolerances import InputCharacteristics, tier_report  # noqa: E402

from fitting import fillet as FL  # noqa: E402

PHI = (60, 90, 120, 150, 170, 210, 270)
RADII = (0.5, 1.0, 2.0, 3.0, 5.0)
VARIANTS = {
    "exact": dict(sigma=0.0, f32=False),
    "float32": dict(sigma=0.0, f32=True),
    "noise0.002": dict(sigma=0.002, f32=False),
    "noise0.010": dict(sigma=0.010, f32=False),
}
SEEDS = (0, 1)
ESTIMATORS = [
    "maxball_fit",
    "maxball_exact",
    "maxball_unfiltered_fit",
    "maxball_unfiltered_exact",
    "tangent_line_fit",
    "tangent_line_exact",
    "eq6_fit",
    "circle_axis_fit",
    "cylinder_free",
    "meridian_fit",
]


def raw_cases():
    cases = []
    for phi in PHI:
        for r in RADII:
            for n in (1, 2, 3, 4):
                cases.append(
                    {
                        "id": f"pp:phi{phi}_R{r}_n{n}",
                        "kind": "plane_plane",
                        "src": "exact_sample",
                        "phi": phi,
                        "R": r,
                        "n": n,
                        "ang": None,
                    }
                )
    for phi in (90, 150, 270):
        for r in (0.5, 2.0, 5.0):
            for ang in (1.6, 0.8, 0.4):
                cases.append(
                    {
                        "id": f"ppocc:phi{phi}_R{r}_ang{ang}",
                        "kind": "plane_plane",
                        "src": "occ_native",
                        "phi": phi,
                        "R": r,
                        "n": None,
                        "ang": ang,
                    }
                )
    for r in RADII:
        for n in (1, 2, 3, 4):
            cases.append(
                {
                    "id": f"boss:R{r}_n{n}",
                    "kind": "boss",
                    "src": "exact_sample",
                    "phi": None,
                    "R": r,
                    "n": n,
                    "ang": None,
                }
            )
    for c in cases:
        c["split"] = split_of(c["id"])
    return cases


def run_estimators(case_raw, spec, hp, light=False):
    est_in = FL.prepare_estimation(case_raw)
    out = {}
    if case_raw["kind"] == "plane_plane":
        for fitted, tag in ((True, "fit"), (False, "exact")):
            o = FL.estimate_plane_plane(est_in, fitted, hp["ratio"], hp["tangent_tol"])
            out[f"maxball_{tag}"] = o["maxball"]
            out[f"maxball_unfiltered_{tag}"] = o["maxball_unfiltered"]
            out[f"tangent_line_{tag}"] = o["tangent_line"]
            if fitted:
                out["eq6_fit"] = o["eq6"]
                out["circle_axis_fit"] = o["circle_axis"]
                out["turn_deg_fit"] = o["turn_deg"]
                out["convex_detected"] = o["convex_detected"]
                out["n_admissible"] = o["maxball_n_admissible"]
        if not light:
            out["cylinder_free"] = FL.estimate_free_cylinder(est_in)
    else:
        for fitted, tag in ((True, "fit"), (False, "exact")):
            o = FL.estimate_boss(est_in, fitted, hp["ratio"])
            out[f"maxball_{tag}"] = o["maxball"]
            if fitted:
                out["meridian_fit"] = o["meridian"]
                out["n_admissible"] = o["maxball_n_admissible"]
    return out


def run_all(hp, splits=None, variants=None, kinds=None, light=False):
    rows = []
    for c in raw_cases():
        if splits and c["split"] not in splits:
            continue
        if kinds and c["kind"] not in kinds:
            continue
        if c["kind"] == "plane_plane":
            raw = FL.make_case_plane_plane(c["phi"], c["R"], c["n"], c["ang"])
        else:
            raw = FL.make_case_boss(c["R"], c["n"])
        for vname, spec in VARIANTS.items():
            if variants and vname not in variants:
                continue
            seeds = SEEDS if spec["sigma"] > 0 else (0,)
            for sd in seeds:
                rng = np.random.default_rng(
                    int(stable_fraction(f"{c['id']}|{vname}|{sd}", "e5") * 2**31)
                )
                pert = (
                    FL.perturb(raw, rng, spec["sigma"], spec["f32"])
                    if (spec["sigma"] or spec["f32"])
                    else raw
                )
                est = run_estimators(pert, spec, hp, light)
                rows.append(
                    {
                        "id": c["id"],
                        "kind": c["kind"],
                        "src": c["src"],
                        "split": c["split"],
                        "phi": c["phi"],
                        "R": c["R"],
                        "n_across": raw["n_across"],
                        "variant": vname,
                        "seed": sd,
                        "sigma": spec["sigma"],
                        "est": est,
                    }
                )
    return rows


def err(rows, key):
    out = []
    for r in rows:
        v = r["est"].get(key)
        out.append(None if v is None or not np.isfinite(v) else v - r["R"])
    return out


def tune(rows_by_hp):
    """Pick the filter ratio and tangent tolerance on dev noisy variants (median abs error)."""
    best = None
    log = []
    for hp, rows in rows_by_hp:
        sel = [
            r for r in rows if r["split"] == "dev" and r["sigma"] > 0 and r["kind"] == "plane_plane"
        ]
        score = []
        for key in ("maxball_fit", "tangent_line_fit"):
            e = [x for x in err(sel, key) if x is not None]
            miss = 1.0 - len(e) / max(1, len(sel))
            score.append((float(np.median(np.abs(e))) if e else float("inf"), miss))
        log.append(
            {
                "ratio": hp["ratio"],
                "tangent_tol": hp["tangent_tol"],
                "dev_median_abs_err_maxball": score[0][0],
                "dev_missing_maxball": score[0][1],
                "dev_median_abs_err_tangent": score[1][0],
                "dev_missing_tangent": score[1][1],
            }
        )
        # combined: sum of medians (missing counted as 2 * R scale)
        val = score[0][0] + score[1][0] + 0.05 * (score[0][1] + score[1][1])
        if best is None or val < best[0]:
            best = (val, hp)
    return best[1], log


def summarise(rows):
    tbl = []
    groups = {}
    for r in rows:
        nb = min(r["n_across"], 5)
        sg = r["variant"] if r["sigma"] > 0 else r["variant"]
        for split in ("test", "all"):
            if split == "test" and r["split"] != "test":
                continue
            for key in ESTIMATORS:
                if key not in r["est"] and not (key == "meridian_fit" and r["kind"] == "boss"):
                    continue
                groups.setdefault((r["kind"], split, sg, nb, key), []).append(r)
    for (kind, split, var, nb, key), rs in sorted(groups.items()):
        e = err(rs, key)
        ok = [x for x in e if x is not None]
        rel = [abs(x) / r["R"] for x, r in zip(e, rs, strict=True) if x is not None]
        row = {
            "kind": kind,
            "split": split,
            "variant": var,
            "n_across": nb,
            "estimator": key,
            "n": len(rs),
            "available_rate": len(ok) / len(rs),
        }
        if ok:
            ae = np.abs(ok)
            ch = InputCharacteristics(
                max_abs_coordinate_mm=20.0,
                diagonal_mm=30.0,
                coordinate_precision="float32" if var == "float32" else "float64",
                input_uncertainty_mm=float(rs[0]["sigma"]),
            )
            tr = [tier_report(float(a), ch) for a in ae]
            row.update(
                {
                    "median_abs_err_mm": float(np.median(ae)),
                    "p90_abs_err_mm": float(np.percentile(ae, 90)),
                    "max_abs_err_mm": float(ae.max()),
                    "median_rel_err": float(np.median(rel)),
                    "median_signed_rel_err": float(
                        np.median([x / r["R"] for x, r in zip(e, rs, strict=True) if x is not None])
                    ),
                    "tier_pass_rate_of_all_cases": {
                        t: float(sum(1 for q in tr if q[t] == "pass") / len(rs))
                        for t in ("high_precision", "engineering", "standard", "coarse")
                    },
                }
            )
        tbl.append(row)
    return tbl


def by_angle(rows):
    out = []
    for key in ("tangent_line_fit", "eq6_fit", "maxball_fit", "circle_axis_fit"):
        for n in (1, 2):
            for phi in PHI:
                sel = [
                    r
                    for r in rows
                    if r["kind"] == "plane_plane"
                    and r["src"] == "exact_sample"
                    and r["n_across"] == n
                    and r["phi"] == phi
                    and r["variant"] == "noise0.010"
                ]
                e = [x for x in err(sel, key) if x is not None]
                if sel:
                    out.append(
                        {
                            "estimator": key,
                            "n_across": n,
                            "phi_deg": phi,
                            "turn_deg": 180 - phi if phi < 180 else phi - 180,
                            "noise_sigma_mm": 0.01,
                            "n": len(sel),
                            "available_rate": len(e) / len(sel),
                            "median_abs_err_mm": float(np.median(np.abs(e))) if e else None,
                        }
                    )
    return out


def main():
    t0 = time.time()
    grid = [
        {"ratio": r, "tangent_tol": t}
        for r in (3.0, 10.0, 30.0, 100.0)
        for t in (1e-6, 2e-3, 8e-3, 3e-2)
    ]
    rows_by_hp = []
    for hp in grid:
        rows_by_hp.append(
            (
                hp,
                run_all(
                    hp,
                    splits={"dev"},
                    variants={"noise0.002", "noise0.010"},
                    kinds={"plane_plane"},
                    light=True,
                ),
            )
        )
    best, log = tune(rows_by_hp)
    print("tuned", best, f"{time.time() - t0:.0f}s", flush=True)
    rows = run_all(best)
    print("rows", len(rows), f"{time.time() - t0:.0f}s", flush=True)
    summ = summarise(rows)
    write_manifest(
        MANIFEST_ROOT / "e5_fillet_results.json",
        {
            "experiment": "E5",
            "question": "Q8",
            "description": "Constant-radius fillet radius estimation, 1-4 facets across",
            "geometry": "plane-plane prism fillets (phi 60-270 deg) and boss/plate torus fillets",
            "kernel_note": (
                "OCC tessellate gave >= 3 facets across in every setting tried; 1-4 facet "
                "fillets use exact surface evaluation at uniform parameters (vertices on the "
                "exact surface). 'occ_native' cases use occ_utils.tessellate."
            ),
            "tuned_on_dev": best,
            "tuning_log": log,
            "variants": VARIANTS,
            "noise_seeds": list(SEEDS),
            "summary": summ,
            "by_dihedral": by_angle(rows),
            "n_rows": len(rows),
            "runtime_s": time.time() - t0,
        },
    )
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
