"""Select the redesign benchmark cases (deterministic) -> benchmarks/manifests/redesign_cases.json.

ABC and Fusion 360: dev-split parts, in manifest (stable-hash) order, whose STEP holds one
valid solid with 6..120 faces; ABC only from the strata below 50k STL triangles. SimJEB: the
dev parts of the Mode 3 subset (FE surface meshes). Synthetic: every family, 1 part each, at
fine / coarse / noisy. NASA EEE: the four published geometries at coarse and medium.

    python benchmarks/scripts/select_redesign_cases.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "src")]

N_ABC, N_FUSION, N_SIMJEB = 16, 16, 6
NASA = ["combustor", "hpt_vane1", "hpt_vane2", "lpt_vane5"]


def _faces(path: Path) -> int | None:
    from rsbench import occ_utils as ou
    from rsbench.redesign.cases import load_step_solid

    try:
        s = load_step_solid(path)
    except Exception:  # noqa: BLE001 - unreadable files are skipped
        return None
    return None if s is None else ou.face_map(s).Size()


def _pick(dataset: str, n: int, strata: tuple[str, ...] | None) -> list[dict]:
    from rsbench.redesign.cases import step_path

    man = json.loads((ROOT / "benchmarks" / "manifests" / f"subset_{dataset}.json").read_text())
    tag = "abc" if dataset == "abc" else "fusion"
    out = []
    for it in man["items"]:
        if it["split"] != "dev" or (strata and it["stratum"] not in strata):
            continue
        try:
            path = step_path(tag, it["id"])
        except StopIteration:
            continue
        nf = _faces(path)
        if nf is not None and 6 <= nf <= 120:
            out.append({"id": it["id"], "faces": nf, "stratum": it["stratum"]})
            print(tag, it["id"], nf, flush=True)
        if len(out) == n:
            break
    return out


def main() -> int:
    from rsbench.synth.families import FAMILIES

    sj = json.loads((ROOT / "benchmarks" / "manifests" / "subset_simjeb.json").read_text())
    fe = [it["id"] for it in sj["items"] if it["split"] == "dev"][:N_SIMJEB]
    abc = _pick("abc", N_ABC, ("t0_lt2k", "t1_2k_10k", "t2_10k_50k"))
    fus = _pick("fusion_seg", N_FUSION, None)
    cases = (
        [f"synth:{f}:0:{s}" for f in sorted(FAMILIES) for s in ("fine", "coarse", "noisy")]
        + [f"step:abc:{p['id']}:{s}" for p in abc for s in ("fine", "coarse")]
        + [f"step:fusion:{p['id']}:{s}" for p in fus for s in ("fine", "coarse")]
        + [f"fe:simjeb:{m}" for m in fe]
        + [f"nasa:{m}:{r}" for m in NASA for r in ("coarse", "medium")]
    )
    out = {"rule": __doc__.split("\n\n")[1], "abc": abc, "fusion": fus, "simjeb_fe": fe,
           "cases": cases}  # fmt: skip
    path = ROOT / "benchmarks" / "manifests" / "redesign_cases.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(len(cases), "cases ->", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
