"""E6: constraint acceptance (Q12). Fixed thresholds vs a statistical residual-increase test.

Run from the repository root:  python research/prototypes/fitting/run_e6.py
Writes benchmarks/manifests/e6_constraint_results.json
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "benchmarks", REPO / "research" / "prototypes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
from rsbench.manifest import DATA_ROOT, MANIFEST_ROOT, split_of, stable_fraction, write_manifest  # noqa: E402
from rsbench.tolerances import InputCharacteristics, floor  # noqa: E402

from fitting import constraints as C  # noqa: E402

KINDS = {
    "perp": dict(
        sizes=(10.0, 20.0, 30.0, 50.0, 80.0), planted=(0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
    ),
    "coaxial": dict(
        sizes=(5.0, 8.0, 10.0, 20.0, 30.0), planted=(0.0, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5)
    ),
    "equal_radius": dict(
        sizes=(5.0, 8.0, 10.0, 20.0, 30.0), planted=(0.0, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5)
    ),
}
NOISE = (0.0, 0.002, 0.01)
SEEDS = (0, 1, 2, 3, 4, 5)
T_GRID = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 3.0]
ALPHA_GRID = [0.5, 0.2, 0.05, 0.01, 1e-3, 1e-4, 1e-6, 1e-10]
FLOOR_SIGMA = floor(InputCharacteristics(100.0, 50.0, "float32")).total_mm


def geometries():
    for kind, spec in KINDS.items():
        for size in spec["sizes"]:
            for planted in spec["planted"]:
                yield kind, size, planted


def work(geo):
    kind, size, planted = geo
    key = f"{kind}|{size}|{planted}"
    rng = np.random.default_rng(int(stable_fraction(key, "e6geom") * 2**31))
    m1, m2 = C.build_pair(kind, size, planted, rng)
    rows = []
    harm_true = None
    for sigma in NOISE:
        for seed in SEEDS if sigma > 0 else (0,):
            nrng = np.random.default_rng(
                int(stable_fraction(f"{key}|{sigma}|{seed}", "e6noise") * 2**31)
            )
            a = (m1[0] + nrng.standard_normal(m1[0].shape) * sigma, m1[1])
            b = (m2[0] + nrng.standard_normal(m2[0].shape) * sigma, m2[1])
            ev = C.evaluate_constraint(kind, a, b, FLOOR_SIGMA)
            if sigma == 0:
                harm_true = ev["max_shift"]
            cid = f"{key}|{sigma}|{seed}"
            rows.append(
                {
                    "id": cid,
                    "kind": kind,
                    "size": size,
                    "planted": planted,
                    "sigma": sigma,
                    "seed": seed,
                    "split": split_of(cid),
                    "ev": ev,
                }
            )
    for r in rows:
        r["harm_true_mm"] = harm_true
    return rows


def decisions(r):
    """Accept/reject of every rule at every operating point for one row."""
    out = {}
    for t in T_GRID:
        out[f"fixed@{t}"] = C.fixed_accept(r["kind"], r["ev"], t)
        out[f"S2@{t}"] = C.stat_accept(r["ev"], t, "S2")
        out[f"S3@{t}"] = C.stat_accept(r["ev"], t, "S3")
    for a in ALPHA_GRID:
        out[f"S1@{a}"] = C.stat_accept(r["ev"], 0.0, "S1", alpha=a)
    return out


def metrics(rows, rule, label_fn):
    """TPR (should-accept accepted), FPR (should-reject accepted), erased shift of false accepts."""
    pos = [r for r in rows if label_fn(r)]
    neg = [r for r in rows if not label_fn(r)]
    tpr = float(np.mean([r["dec"][rule] for r in pos])) if pos else float("nan")
    fpr = float(np.mean([r["dec"][rule] for r in neg])) if neg else float("nan")
    fa = [r["harm_true_mm"] for r in neg if r["dec"][rule]]
    return {
        "tpr": tpr,
        "fpr": fpr,
        "n_pos": len(pos),
        "n_neg": len(neg),
        "mean_erased_mm_of_false_accepts": float(np.mean(fa)) if fa else 0.0,
        "max_erased_mm_of_false_accepts": float(np.max(fa)) if fa else 0.0,
    }


def label_design(r):
    return r["planted"] == 0.0


def label_material(tau_ref):
    return lambda r: r["planted"] == 0.0 or r["harm_true_mm"] <= tau_ref


RULES = (
    [f"fixed@{t}" for t in T_GRID]
    + [f"S1@{a}" for a in ALPHA_GRID]
    + [f"S2@{t}" for t in T_GRID]
    + [f"S3@{t}" for t in T_GRID]
)


def family(rule):
    return rule.split("@")[0]


def round4(x):
    return float(f"{x:.4g}") if isinstance(x, float) and np.isfinite(x) else x


def main():
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(10, mp.cpu_count())) as pool:
        groups = pool.map(work, list(geometries()), chunksize=1)
    rows = [r for g in groups for r in g]
    for r in rows:
        r["dec"] = decisions(r)
    print(f"{len(rows)} cases evaluated {time.time() - t0:.0f}s", flush=True)

    labels = {
        "design": label_design,
        "material_0.010": label_material(0.010),
        "material_0.050": label_material(0.050),
    }
    roc = []
    for lname, lf in labels.items():
        if lname == "material_0.050":
            continue
        for kind in ("all", *KINDS):
            for ng in ("noise_free", "noisy"):
                for split in ("dev", "test"):
                    if kind != "all" and split == "dev":
                        continue
                    sel = [
                        r
                        for r in rows
                        if (kind == "all" or r["kind"] == kind)
                        and ((r["sigma"] == 0) == (ng == "noise_free"))
                        and r["split"] == split
                    ]
                    for rule in RULES:
                        if kind != "all" and family(rule) not in ("fixed", "S3"):
                            continue
                        m = metrics(sel, rule, lf)
                        roc.append(
                            {
                                "label": lname,
                                "kind": kind,
                                "noise": ng,
                                "split": split,
                                "rule": rule,
                                **{k: round4(v) for k, v in m.items()},
                            }
                        )
    # operating points chosen on dev (maximise Youden J pooled over all kinds and noise levels)
    ops = {}
    for lname, lf in labels.items():
        dev = [r for r in rows if r["split"] == "dev"]
        for fam in ("fixed", "S1", "S2", "S3"):
            best = None
            for rule in [x for x in RULES if family(x) == fam]:
                m = metrics(dev, rule, lf)
                j = m["tpr"] - m["fpr"]
                if best is None or j > best[0]:
                    best = (j, rule, m)
            ops[(lname, fam)] = best
    op_rows = []
    for (lname, fam), (j, rule, _m) in ops.items():
        for split in ("dev", "val", "test"):
            for ng in ("noise_free", "noisy", "pooled"):
                sel = [
                    r
                    for r in rows
                    if r["split"] == split
                    and (ng == "pooled" or (r["sigma"] == 0) == (ng == "noise_free"))
                ]
                mm = metrics(sel, rule, labels[lname])
                op_rows.append(
                    {
                        "label": lname,
                        "family": fam,
                        "rule": rule,
                        "dev_youden": round4(j),
                        "split": split,
                        "noise": ng,
                        **{k: round4(v) for k, v in mm.items()},
                    }
                )
    # acceptance matrices at the dev-chosen design-label operating points, noise-free, all splits
    mats = []
    for fam in ("fixed", "S3"):
        rule = ops[("design", fam)][1]
        for kind in KINDS:
            for size in KINDS[kind]["sizes"]:
                for planted in KINDS[kind]["planted"]:
                    sel = [
                        r
                        for r in rows
                        if r["kind"] == kind
                        and r["size"] == size
                        and r["planted"] == planted
                        and r["sigma"] == 0
                    ]
                    noisy = [
                        r
                        for r in rows
                        if r["kind"] == kind
                        and r["size"] == size
                        and r["planted"] == planted
                        and r["sigma"] == 0.01
                    ]
                    mats.append(
                        {
                            "rule": rule,
                            "kind": kind,
                            "size": size,
                            "planted": planted,
                            "harm_true_mm": round4(sel[0]["harm_true_mm"]),
                            "accept_noise_free": bool(sel[0]["dec"][rule]),
                            "accept_rate_sigma0.010": round4(
                                float(np.mean([r["dec"][rule] for r in noisy]))
                            ),
                        }
                    )
    per_case = [
        {
            "id": r["id"],
            "split": r["split"],
            "kind": r["kind"],
            "size": r["size"],
            "planted": r["planted"],
            "sigma": r["sigma"],
            "harm_true_mm": round4(r["harm_true_mm"]),
            "dJ": round4(r["ev"]["dJ"]),
            "sigma_hat": round4(r["ev"]["sigma_hat"]),
            "max_shift": round4(r["ev"]["max_shift"]),
        }
        for r in rows
    ]
    import json

    out_dir = DATA_ROOT / "experiments" / "fitting"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e6_per_case.json").write_text(json.dumps(per_case))
    write_manifest(
        MANIFEST_ROOT / "e6_constraint_results.json",
        {
            "experiment": "E6",
            "question": "Q12",
            "description": "Constraint acceptance, planted near-regularities and true ones",
            "tests": {
                "fixed": "accept iff deviation <= t (deg or mm; coaxial needs both)",
                "S1": "dJ/sigma_hat^2 <= chi2_q(1-alpha)",
                "S2": "max per-vertex shift <= tau",
                "S3": "dJ/(sigma_hat^2+(tau/3)^2) <= chi2_q(0.95) and max shift <= tau",
            },
            "sigma_hat": "sqrt(J_free/(n - n_free_params)), floored at the float32 floor",
            "floor_sigma_mm": FLOOR_SIGMA,
            "noise_sigma_mm": list(NOISE),
            "noise_seeds": list(SEEDS),
            "n_cases": len(rows),
            "operating_points_chosen_on_dev": op_rows,
            "acceptance_matrix": mats,
            "roc": roc,
            "runtime_s": time.time() - t0,
        },
    )
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
