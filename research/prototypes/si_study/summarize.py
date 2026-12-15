"""Aggregate the study rows into FP/FN tables (``--write-manifest`` writes the committed JSON).

Positive = "reports a self-intersection". FP = labelled valid and reported; FN = labelled
intersecting and not reported. The independent check reports ``intersecting`` / ``clear`` /
``inconclusive``; its FP counts ``intersecting`` on valid shapes, its FN counts ``clear`` on
intersecting shapes (the dangerous direction), and ``inconclusive`` is reported separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "benchmarks", ROOT / "research" / "prototypes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from si_study.common import DATA, MANIFEST  # noqa: E402

RES = DATA / "results"


def load(name: str) -> dict[str, dict]:
    p = RES / f"{name}.jsonl"
    if not p.exists():
        return {}
    return {r["id"]: r for r in (json.loads(ln) for ln in p.read_text().splitlines() if ln.strip())}


def real_label(kr: dict | None, sr: dict | None) -> str:
    """Real cases: valid by construction (see realcases) or unlabelled."""
    row = sr or kr
    if not row or row.get("status") != "ok":
        return "unlabelled"
    m = row.get("meta", {})
    lip, hd = m.get("lipschitz"), m.get("hausdorff_max")
    sep = (sr or {}).get("min_nonadjacent_margin")
    if lip is None or hd is None:
        return "unlabelled"
    if lip < 0.25 and (sep is None or 4.0 * hd < sep):
        return "valid"
    return "unlabelled"


def label_of(kr, sr) -> str:
    row = sr or kr
    if row is None:
        return "unlabelled"
    if row["group"].startswith("real"):
        return real_label(kr, sr)
    return row["label"]


def rates(items: list[tuple[str, bool | None, float]]) -> dict:
    """items: (label, reported, seconds); reported None = error/timeout (counted separately)."""
    ok = [i for i in items if i[1] is not None]
    v = [i for i in ok if i[0] == "valid"]
    x = [i for i in ok if i[0] == "intersecting"]
    fp = sum(1 for i in v if i[1])
    fn = sum(1 for i in x if not i[1])
    secs = [i[2] for i in ok if i[2]]
    return {
        "n_valid": len(v),
        "FP": fp,
        "FP_rate": (fp / len(v)) if v else None,
        "n_intersecting": len(x),
        "FN": fn,
        "FN_rate": (fn / len(x)) if x else None,
        "n_missing": len(items) - len(ok),
        "mean_s": (sum(secs) / len(secs)) if secs else None,
    }


def kernel_variants(kr: dict):
    def f(chk, part=None):
        d = kr.get(part, {}).get("checks", {}) if part else kr.get("raw", {})
        v = d.get(chk, {})
        return v.get("flagged"), v.get("s", 0.0)

    yield "kernel: BOPAlgo_ArgumentAnalyzer (SI mode)", f("analyzer")
    yield "kernel: BRepAlgoAPI_Check", f("api_check")
    yield "kernel: BOPAlgo_CheckerSI.HasErrors", f("checker_si")
    yield "remedy 1: periodic + ArgumentAnalyzer", f("analyzer", "periodic")
    yield "remedy 1: periodic + CheckerSI", f("checker_si", "periodic")
    yield "remedy 3: seam split + ArgumentAnalyzer", f("analyzer", "split")
    yield "remedy 3: seam split + CheckerSI", f("checker_si", "split")


def tables(corpora: list[str], si_tag: str) -> dict:
    kern, si = {}, {}
    for c in corpora:
        kern.update(load(f"kernel_{c}"))
        si.update(load(f"si_{c}{si_tag}"))
    ids = sorted(set(kern) | set(si))
    groups = {"all": ids}
    for i in ids:
        g = (si.get(i) or kern.get(i))["group"]
        g = (
            "real"
            if g.startswith("real")
            else "family"
            if g.startswith("family")
            else ("analytic" if g.startswith("analytic") else "constructed_defects")
        )
        groups.setdefault(g, []).append(i)
    out: dict = {}
    for gname, gids in groups.items():
        tab: dict = {}
        labels = {i: label_of(kern.get(i), si.get(i)) for i in gids}
        names: dict[str, list] = {}
        for i in gids:
            lab = labels[i]
            if lab not in ("valid", "intersecting"):
                continue
            kr = kern.get(i)
            if kr and kr.get("status") == "ok":
                for name, (flag, s) in kernel_variants(kr):
                    names.setdefault(name, []).append((lab, flag, s))
            elif kr:
                for name in [n for n, _ in kernel_variants({})]:
                    names.setdefault(name, []).append((lab, None, 0.0))
            sr = si.get(i)
            if sr is not None:
                if sr.get("status") == "ok":
                    names.setdefault("independent check", []).append(
                        (lab, sr["verdict"] == "intersecting", sr["seconds"])
                    )
                else:
                    names.setdefault("independent check", []).append((lab, None, 0.0))
        for name, items in names.items():
            tab[name] = rates(items)
        ind = [
            (labels[i], si[i])
            for i in gids
            if i in si and si[i].get("status") == "ok" and labels[i] in ("valid", "intersecting")
        ]
        if ind:
            tab["independent check"].update(
                {
                    "valid_clear": sum(
                        1 for lab, r in ind if lab == "valid" and r["verdict"] == "clear"
                    ),
                    "valid_inconclusive": sum(
                        1 for lab, r in ind if lab == "valid" and r["verdict"] == "inconclusive"
                    ),
                    "intersecting_inconclusive": sum(
                        1
                        for lab, r in ind
                        if lab == "intersecting" and r["verdict"] == "inconclusive"
                    ),
                    "intersecting_clear": sum(
                        1 for lab, r in ind if lab == "intersecting" and r["verdict"] == "clear"
                    ),
                }
            )
        n_status = {}
        for i in gids:
            for src in (kern.get(i), si.get(i)):
                if src and src.get("status") != "ok":
                    n_status[src["status"]] = n_status.get(src["status"], 0) + 1
        out[gname] = {
            "table": tab,
            "n_cases": len(gids),
            "non_ok_rows": n_status,
            "label_counts": {
                lab: sum(1 for v in labels.values() if v == lab) for lab in set(labels.values())
            },
        }
    return out


def flagged_subset(corpora: list[str], si_tag: str) -> dict:
    """Valid-by-construction cases that the ArgumentAnalyzer flags: what each remedy and the
    independent check say about them (the practically important subset)."""
    kern, si = {}, {}
    for c in corpora:
        kern.update(load(f"kernel_{c}"))
        si.update(load(f"si_{c}{si_tag}"))
    out = {
        "n": 0,
        "periodic_still_flagged": 0,
        "split_still_flagged": 0,
        "split_any_flag_on_unflagged": 0,
        "independent": {},
        "split_faces_added_median": None,
    }
    added = []
    for i, k in kern.items():
        if k.get("status") != "ok" or label_of(k, si.get(i)) != "valid":
            continue
        raw = k["raw"]["analyzer"]["flagged"]
        pe = k["periodic"].get("checks", {}).get("analyzer", {}).get("flagged")
        sp = k["split"].get("checks", {}).get("analyzer", {}).get("flagged")
        if raw:
            out["n"] += 1
            out["periodic_still_flagged"] += int(bool(pe))
            out["split_still_flagged"] += int(bool(sp))
            r = si.get(i)
            if r and r.get("status") == "ok":
                out["independent"][r["verdict"]] = out["independent"].get(r["verdict"], 0) + 1
            rep = k["split"].get("report", {})
            if rep.get("counts_after"):
                added.append(rep["counts_after"]["faces"] - rep["counts_before"]["faces"])
        elif sp:
            out["split_any_flag_on_unflagged"] += 1
    if added:
        added.sort()
        out["split_faces_added_median"] = added[len(added) // 2]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="A,real")
    ap.add_argument("--si-tag", default="")
    ap.add_argument("--write-manifest", action="store_true")
    a = ap.parse_args()
    res = tables(a.corpora.split(","), a.si_tag)
    for g, d in res.items():
        print(
            f"\n## {g}  (cases {d['n_cases']}, labels {d['label_counts']}, "
            f"non-ok {d['non_ok_rows']})"
        )
        print(
            "| variant | valid n | FP | FP rate | intersecting n | FN | FN rate "
            "| missing | mean s |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for name, r in d["table"].items():
            fr = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
            print(
                f"| {name} | {r['n_valid']} | {r['FP']} | {fr(r['FP_rate'])} | "
                f"{r['n_intersecting']} | "
                f"{r['FN']} | {fr(r['FN_rate'])} | {r['n_missing']} | {fr(r['mean_s'])} |"
            )
            if "valid_clear" in r:
                print(
                    f"|  ... valid: clear {r['valid_clear']}, "
                    f"inconclusive {r['valid_inconclusive']}; "
                    f"intersecting: clear {r['intersecting_clear']}, inconclusive "
                    f"{r['intersecting_inconclusive']} | | | | | | | | |"
                )
    print("\nflagged-valid subset:", flagged_subset(a.corpora.split(","), a.si_tag))
    if a.write_manifest:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
        key = f"{a.corpora.replace(',', '_')}{a.si_tag}"
        old[f"tables_{key}"] = res
        old[f"flagged_valid_subset_{key}"] = flagged_subset(a.corpora.split(","), a.si_tag)
        MANIFEST.write_text(json.dumps(old, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
