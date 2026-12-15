"""Print the markdown tables of the README from the E2 / E3 manifests.

Run:  python research/prototypes/edges_segmentation/report_tables.py [e2|e3]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MAN = REPO / "benchmarks" / "manifests"
ORDER = [
    "dihedral_threshold",
    "tessellation_aware",
    "smi_h1",
    "smi_h2",
    "smi_h3",
    "smi_h1_merit",
    "smi_h2_merit",
    "smi_h3_merit",
]


def f(x, nd=3):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def e2() -> None:
    m = json.loads((MAN / "e2_edge_results.json").read_text())
    res = m["results"]
    print("### selected configurations\n")
    print(
        table(
            ["classifier", "config", "dev F1", "val F1"],
            [
                [k, f"`{m['selected'][k]}`", f(_score(m, k, "dev")), f(_score(m, k, "val"))]
                for k in ORDER
            ],
        )
    )
    print("\n### test, pooled over all settings (per-class precision / recall / F1)\n")
    rows = []
    for k in ORDER:
        p = res[k]["test_pooled"]
        row = [k]
        for c in ("sharp", "tangent", "interior"):
            q = p["per_class"][c]
            row.append(f"{f(q['precision'])} / {f(q['recall'])} / {f(q['f1'])}")
        s = p["sharp_vs_smooth"]
        row.append(f"{f(s['precision'])} / {f(s['recall'])} / {f(s['f1'])}")
        rows.append(row)
    print(
        table(
            [
                "classifier",
                "sharp P/R/F1",
                "tangent P/R/F1",
                "interior P/R/F1",
                "sharp vs smooth P/R/F1",
            ],
            rows,
        )
    )
    print("\n### confusion matrices, test, pooled (rows GT interior/sharp/tangent)\n")
    for k in ("dihedral_threshold", "tessellation_aware", "smi_h2", "smi_h2_merit"):
        print(f"`{k}`: {res[k]['test_pooled']['confusion']}\n")
    print("\n### sharp F1 by tessellation setting (test)\n")
    sets = list(m["settings"])
    rows = []
    for s in sets:
        meta = m["settings"][s]
        row = [s, f(meta["interior_facet_angle_p99_median_over_parts_deg"], 1)]
        for k in ORDER[:5]:
            e = res[k]["by_setting_test"].get(s)
            row.append(f(e["sharp_vs_smooth"]["f1"]) if e else "n/a")
        rows.append(row)
    print(table(["setting", "p99 smooth facet angle (deg)"] + ORDER[:5], rows))
    print("\n### TA tangent class by setting (test): precision / recall\n")
    rows = []
    for s in sets:
        e = res["tessellation_aware"]["by_setting_test"].get(s)
        if e:
            q = e["per_class"]["tangent"]
            rows.append([s, f(q["precision"]), f(q["recall"]), int(q["support"])])
    print(table(["setting", "tangent P", "tangent R", "tangent edges"], rows))
    for key, title in (("facets", "facets across fillet"), ("aspect", "triangle aspect ratio")):
        print(f"\n### by {title} (test, pooled over settings): tangent+interior edges\n")
        rows = []
        bins = list(res["tessellation_aware"][f"by_{key}_test"])
        for b in bins:
            row = [b]
            for k in ("dihedral_threshold", "tessellation_aware", "smi_h2"):
                e = res[k][f"by_{key}_test"][b]
                c = e["confusion"]
                n_s = sum(c[0]) + sum(c[2])
                fp = c[0][1] + c[2][1]
                row.append(f"FP {fp}/{n_s}")
            e = res["tessellation_aware"][f"by_{key}_test"][b]["per_class"]["tangent"]
            row.append(f"{f(e['recall'])} ({int(e['support'])})")
            rows.append(row)
        print(
            table(
                [title, "thr: sharp FP", "TA: sharp FP", "SmI h2: sharp FP", "TA tangent R (n)"],
                rows,
            )
        )
    print("\n### sharp recall by true dihedral (dev+val+test pooled over settings)\n")
    rows = []
    for b in res["tessellation_aware"]["by_dihedral_dev+val"]:
        row = [b]
        for k in ("dihedral_threshold", "tessellation_aware", "smi_h2"):
            tot = 0
            for sp in ("dev+val", "test"):
                c = res[k][f"by_dihedral_{sp}"][b]["confusion"]
                tot += 0
            c1 = res[k]["by_dihedral_dev+val"][b]["confusion"][1]
            c2 = res[k]["by_dihedral_test"][b]["confusion"][1]
            n = sum(c1) + sum(c2)
            row.append(f"{f((c1[1] + c2[1]) / n if n else None)} ({n})")
        rows.append(row)
    print(table(["true dihedral (deg)", "thr", "TA", "SmI h2"], rows))
    print("\n### shallow-angle parts: smallest reliable kink (recall >= 0.95 from there up)\n")
    for k in ("dihedral_threshold", "tessellation_aware", "smi_h2"):
        r = res[k]["smallest_reliable_kink_deg"]
        rows = []
        for s in sets:
            rows.append(
                [s] + [str(r[kind].get(s, {}).get("smallest_phi_deg")) for kind in ("plane", "arc")]
            )
        print(f"`{k}`\n")
        print(table(["setting", "plane-plane kink", "kink next to a tangent arc"], rows))
        print()
    print("\n### test by family (sharp vs smooth F1; tangent R)\n")
    fams = sorted(res["tessellation_aware"]["by_family_test"])
    rows = []
    for fam in fams:
        row = [fam]
        for k in ("dihedral_threshold", "tessellation_aware", "smi_h2"):
            e = res[k]["by_family_test"].get(fam)
            row.append(f(e["sharp_vs_smooth"]["f1"]) if e else "n/a")
        e = res["tessellation_aware"]["by_family_test"].get(fam)
        row.append(f(e["per_class"]["tangent"]["recall"]) if e else "n/a")
        rows.append(row)
    print(table(["family", "thr F1", "TA F1", "SmI h2 F1", "TA tangent R"], rows))


def _score(m, k, split):
    sc = m["tuning_scores"]
    sel = m["selected"][k]
    if k == "dihedral_threshold":
        return sc["dihedral_threshold"][sel][split]
    if k == "tessellation_aware":
        return sc["tessellation_aware"][sel][split]
    if k.endswith("merit"):
        return sc["smi_merit"][sel][split]
    return sc["smi"][k[-1]][sel][split]


def e3() -> None:
    m = json.loads((MAN / "e3_segmentation_results.json").read_text())
    for split in ("test", "dev", "val"):
        print(f"\n### primary, {split}, pooled over settings\n")
        rows = []
        for name, a in m["primary"][split]["pooled"].items():
            rows.append(
                [
                    name,
                    a["n_meshes"],
                    a["n_gt_faces"],
                    f(a["accuracy_mean"]),
                    f(a["mean_iou_mean"]),
                    a["extra_segments"],
                    a["merged_faces"],
                    f(a["boundary_length_precision_mean"]),
                    f(a["boundary_length_recall_mean"]),
                    f(a["type_accuracy_face_weighted"]),
                    a["timeouts"],
                ]
            )
        print(
            table(
                [
                    "partition",
                    "meshes",
                    "GT faces",
                    "accuracy",
                    "IoU",
                    "extra segs",
                    "merged faces",
                    "bnd P",
                    "bnd R",
                    "type acc",
                    "timeouts",
                ],
                rows,
            )
        )
    print("\n### primary, test, by setting\n")
    rows = []
    for s, d in m["primary"]["test"]["by_setting"].items():
        for name, a in d.items():
            rows.append(
                [
                    s,
                    name,
                    f(a["accuracy_mean"]),
                    a["extra_segments"],
                    a["merged_faces"],
                    f(a["type_accuracy_face_weighted"]),
                ]
            )
    print(table(["setting", "partition", "accuracy", "extra", "merged", "type acc"], rows))
    print("\n### primary, test, by family (oracle partition vs best classifier)\n")
    rows = []
    for fam, d in m["primary"]["test"]["by_family"].items():
        o = d.get("oracle")
        names = [n for n in d if n.startswith("best")]
        b = d.get(names[0]) if names else None
        if o and b:
            rows.append(
                [
                    fam,
                    f(o["accuracy_mean"]),
                    o["extra_segments"],
                    f(o["type_accuracy_face_weighted"]),
                    f(b["accuracy_mean"]),
                    b["extra_segments"],
                    b["merged_faces"],
                    f(b["type_accuracy_face_weighted"]),
                ]
            )
    print(
        table(
            [
                "family",
                "oracle acc",
                "oracle extra",
                "oracle type acc",
                "best acc",
                "best extra",
                "best merged",
                "best type acc",
            ],
            rows,
        )
    )
    print("\n### ablations (val+test pooled, subset of settings)\n")
    rows = []
    for name, d in m["ablations"].items():
        for split in ("val", "test"):
            for pn, a in d[split].items():
                rows.append(
                    [
                        name,
                        split,
                        pn,
                        f(a["accuracy_mean"]),
                        a["extra_segments"],
                        a["merged_faces"],
                        f(a["type_accuracy_face_weighted"]),
                    ]
                )
    print(table(["variant", "split", "partition", "accuracy", "extra", "merged", "type acc"], rows))
    print("\n### type confusion, test, oracle partition, pooled\n")
    print(m["primary"]["test"]["pooled"]["oracle"]["type_confusion"])


if __name__ == "__main__":
    {"e2": e2, "e3": e3}[sys.argv[1] if len(sys.argv) > 1 else "e2"]()
