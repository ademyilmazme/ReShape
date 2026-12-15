"""Real cases: the morph + topology-preserving update results of the Phase 3 probe.

``rebuild(row)`` regenerates the reference and the updated shape of one probe row
(``brep_update.driver.prepare`` + ``update_topology``, no face-tolerance step) and caches both as
BREP files. The label ``valid`` is by construction: the exact displacement field is
``x -> x + u(x)`` with the sampled Lipschitz constant ``L = max ||du/dx||_2`` of ``u`` well below
1 (so the exact map is injective on all of space) and the measured Hausdorff error of the
B-Rep to the exact deformed shape (probe row ``geom``) is far below the smallest separation of
the reference faces (checked in ``run_study``); otherwise the case is ``unlabelled`` and only
reported.
"""

from __future__ import annotations

import json
import time

import numpy as np

from .common import DATA, ROOT, counts, load_shape, save_shape

RES = ROOT / "data" / "benchmarks" / "experiments" / "brep_update" / "results"
CASES = DATA / "cases"


def rows(split: str) -> list[dict]:
    return [json.loads(ln) for ln in (RES / f"p3_{split}.jsonl").read_text().splitlines()]


def case_id(row: dict) -> str:
    return f"{row['part']}_{row['field']}_{row['amplitude']}_{row['edge']}_{row['policy']}"


def rebuild(row: dict) -> dict:
    """Regenerate and cache one probe row. Returns metadata (cached on disk)."""
    from brep_update.driver import prepare
    from brep_update.update import UpdateOptions, update_topology

    cid = case_id(row)
    meta_p = CASES / f"{cid}.json"
    if meta_p.exists():
        return json.loads(meta_p.read_text())
    t0 = time.perf_counter()
    shape, fld, X, U, tr, _ho, res, _tm = prepare(row)
    new, rep = update_topology(
        shape, res, X[tr], U[tr], UpdateOptions(tau=0.01, keep_analytic=row["policy"] == "refit")
    )
    J = fld.jacobian(X[tr])
    lip = float(np.linalg.norm(J, ord=2, axis=(1, 2)).max())
    meta = {
        "id": cid,
        "part": row["part"],
        "split": row["split"],
        "field": row["field"],
        "amplitude": row["amplitude"],
        "edge": row["edge"],
        "policy": row["policy"],
        "lipschitz": lip,
        "max_displacement": float(np.linalg.norm(U[tr], axis=1).max()),
        "hausdorff_max": (row.get("geom") or {}).get("hausdorff_mm"),
        "geom": row.get("geom"),
        "counts_ref": counts(shape),
        "counts_new": counts(new),
        "build_s": time.perf_counter() - t0,
    }
    save_shape(shape, CASES / f"{cid}_ref.brep")
    save_shape(new, CASES / f"{cid}_new.brep")
    meta_p.write_text(json.dumps(meta, default=float))
    return meta


def load(cid: str):
    return load_shape(CASES / f"{cid}_ref.brep"), load_shape(CASES / f"{cid}_new.brep")
