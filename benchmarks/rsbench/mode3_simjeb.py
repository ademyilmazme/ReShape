"""Mode 3 benchmark, stage 9 (VS4): real SimJEB finite-element displacement fields, val split only.

Data (``data/benchmarks/subsets/simjeb``): the CAD is ``step/<id>.stp``; the nodal file is built
the way ``research/prototypes/morphing/run_e8_simjeb.py`` does: the CSV rows with ``surf > 0``
(they are the OBJ vertices, vertex i = CSV row i; the CSV ``id`` column is *not* used as an index),
coordinates ``x y z`` and the displacement columns of the load case (``ver``, ``hor``, ``dia``,
``tor``: first column 5, 10, 15, 20). The file is written in the production nodal format with the
CSV ``id`` as node id.

Units: **mm** for coordinates and displacements. Evidence: the CSV coordinates coincide with the
STEP geometry read in mm (the production validator measures node-to-CAD distance and the
displacement ratio without a unit factor and passes: recorded per case as ``check_nodes``), and
the FE deck (``fem/<id>.fem``) is an mm-N-tonne-MPa model (MAT1 E = 113800 MPa, rho = 4.43e-9
t/mm3, loads in N). No factor is applied; none is inferred.

A case runs the product through its command line with ``--worker`` (budgets: 600 s wall time,
a memory budget), then reads the report of the job directory. Independent measure: the exact
distance of (a sample of) the target points ``X + U`` to ``result.brep`` (a sampled lower bound
of the maximum, basis ``estimated``); the held-out node error is the product's exact nodal misfit
at the held-out nodes (fixed (u, v)), also given relative to the largest displacement.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .deform import write_nodal_file
from .manifest import split_of

ROOT = Path(__file__).resolve().parents[2]
#: the ReShape sources under test (a frozen copy while the working tree is being changed)
SRC = Path(os.environ.get("RESHAPE_BENCH_SRC", str(ROOT / "src")))
SJ = (
    Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data")))
    / "benchmarks"
    / "subsets"
    / "simjeb"
)
LOAD_COLUMNS = {"ver": 5, "hor": 10, "dia": 15, "tor": 20}
TIMEOUT_S = 600.0  # reconstruction budget of the product (import to geometry)
VALIDATION_TIMEOUT_S = float(os.environ.get("RESHAPE_BENCH_VALIDATION_S", "600"))  # report 29
MEMORY_BUDGET_MB = 8000.0
BACKSTOP_MARGIN_S = 60.0  # backstop = product budget + measured preparation + margin
#: model, load cases: the five val models of the subset (all valid in OpenCascade), one or two
#: load cases each (the two with the largest displacement for models 121 and 518)
VAL_CASES = (("121", ("ver", "hor")), ("183", ("ver",)), ("280", ("hor",)),
             ("290", ("ver",)), ("518", ("ver", "dia")))  # fmt: skip


@dataclass(frozen=True)
class SJCase:
    case_id: str
    model: str
    load_case: str
    split: str
    group: str = "simjeb"
    preserve: bool = False  # VS5: --preserve-parametrisation

    @property
    def stage(self) -> str:
        return self.group


def build_simjeb_cases() -> list[SJCase]:
    cases = []
    for model, lcs in VAL_CASES:
        sp = split_of(f"simjeb:{model}")
        if sp != "val":
            raise ValueError(f"simjeb {model} is in the {sp} split: val models only")
        cases += [SJCase(f"simjeb_{model}__{lc}", model, lc, sp) for lc in lcs]
    return cases


def build_simjeb_test_cases(load_case: str = "ver") -> tuple[list[SJCase], list[dict[str, str]]]:
    """VS5: the SimJEB models of the test split whose STEP is valid in OpenCascade, one load case
    each; the excluded models are returned with the reason."""
    import json

    items = json.loads((ROOT / "benchmarks" / "manifests" / "subset_simjeb.json")
                       .read_text(encoding="utf-8"))["items"]  # fmt: skip
    cases, excluded = [], []
    for it in items:
        if it["split"] != "test":
            continue
        if not step_is_valid(it["id"]):
            excluded.append({"model": it["id"], "reason": "STEP invalid (OpenCascade BRepCheck)"})
            continue
        cases.append(SJCase(f"simjeb_{it['id']}__{load_case}", it["id"], load_case, "test"))
    return cases, excluded


def step_is_valid(model: str) -> bool:
    """BRepCheck validity of the STEP (rsbench's reader, independent of the product)."""
    from . import occ_utils as ou

    return bool(ou.is_valid(ou.read_step(str(SJ / "step" / f"{model}.stp"))))


def load_nodes(model: str, load_case: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Node ids, coordinates and displacements of the surface nodes (CSV rows with surf > 0)."""
    d = np.genfromtxt(SJ / "csv" / f"{model}field.csv", delimiter=",", skip_header=1)
    d = d[d[:, 1] > 0]
    c = LOAD_COLUMNS[load_case]
    return d[:, 0].astype(np.int64), d[:, 2:5].copy(), d[:, c : c + 3].copy()


def prepare(c: SJCase, work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    (work / "job" / "report.json").unlink(missing_ok=True)  # of an earlier run of the case
    (work / "reference.step").write_bytes((SJ / "step" / f"{c.model}.stp").read_bytes())
    ids, X, U = load_nodes(c.model, c.load_case)
    meta = {"units": "mm", "source": f"SimJEB {c.model} load case {c.load_case} (FE, OptiStruct)"}
    write_nodal_file(work / "nodes.csv", ids, X, U, meta, digits=9)
    mag = np.linalg.norm(U, axis=1)
    return {
        "n_nodes": int(len(X)),
        "u_max_mm": float(mag.max()),
        "u_rms_mm": float(np.sqrt(np.mean(mag**2))),
        "u_median_mm": float(np.median(mag)),
    }


def kill_tree(pid: int) -> None:
    """Kill a process and all its descendants (``taskkill /T /F`` on Windows)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    else:  # pragma: no cover - the benchmarks run on Windows
        import signal

        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass


def run_tree(cmd: list[str], timeout: float, env: dict[str, str]) -> subprocess.CompletedProcess:
    """``subprocess.run`` whose timeout kills the whole process tree (the plain version kills
    only the child and leaves grandchildren, i.e. a product worker, running). Raises
    ``subprocess.TimeoutExpired`` after the kill."""
    kw: dict[str, Any] = {} if os.name == "nt" else {"start_new_session": True}
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, **kw)  # fmt: skip
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(p.pid)
        try:
            p.communicate(timeout=30.0)
        except subprocess.TimeoutExpired:
            p.kill()
        raise
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def _cli(args: list[str], timeout: float) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    return run_tree([sys.executable, "-m", "reshape", *args], timeout, env)


def independent_distance(
    work: Path, c: SJCase, max_nodes: int = 3000, target_mm: float | None = None
) -> dict[str, Any] | None:
    """Exact distance of target nodes ``X + U`` (an even sample) to the result B-Rep; with
    ``target_mm`` also P95, P99 and the share of the sample above it (report 35)."""
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepTools import breptools
    from OCC.Core.TopoDS import TopoDS_Shape

    from .metrics.exact import BRepDistance

    out = work / "job" / "outputs"
    pre = next((x for x in ("", "partial_", "unverified_") if (out / f"{x}result.brep").is_file()),
               None)  # fmt: skip
    if pre is None:
        return None
    path = out / f"{pre}result.brep"
    res = TopoDS_Shape()
    breptools.Read(res, str(path), BRep_Builder())
    _, X, U = load_nodes(c.model, c.load_case)
    pts = X + U
    sel = np.unique(np.linspace(0, len(pts) - 1, min(max_nodes, len(pts))).astype(int))
    d = BRepDistance(res).distance(pts[sel]).distance
    extra: dict[str, Any] = {}
    if target_mm is not None:
        from .metrics.dstats import distance_summary

        st = distance_summary(d, target_mm) or {}
        extra = {k: st.get(k) for k in ("p95_mm", "p99_mm", "share_above_target", "target_mm")}
    return {**extra, "max_mm": float(d.max()), "rms_mm": float(np.sqrt(np.mean(d**2))),
            "upper_mm": None,
            "basis": "estimated", "n_samples": int(len(sel)), "outputs": f"{pre}result.brep",
            "method": "exact distance of target nodes X+U (even sample, all nodes in the "
                      "sample, training and held-out) to the result B-Rep; sampled lower bound "
                      "of the maximum"}  # fmt: skip


def run_case(c: SJCase, root: Path, tier: str = "engineering", timeout_s: float = TIMEOUT_S):
    work = root / "cases_simjeb" / c.case_id
    row: dict[str, Any] = {"case_id": c.case_id, **asdict(c), "stage": c.stage, "tier": tier,
                           "units": "mm", "timeout_s": timeout_s}  # fmt: skip
    t0 = time.perf_counter()
    try:
        info = prepare(c, work)
        row.update(info)
        chk = _cli(["check-nodes", "--reference", str(work / "reference.step"), "--nodes",
                    str(work / "nodes.csv")], 300)  # fmt: skip
        row["check_nodes"] = {"exit_code": chk.returncode,
                              "passed": "result: passed" in chk.stdout,
                              "output": chk.stdout[-1500:]}  # fmt: skip
        t1 = time.perf_counter()
        row["prepare_s"] = t1 - t0  # case files and check-nodes, before the product budget
        try:
            p = _cli(["morph", "--reference", str(work / "reference.step"), "--nodes",
                      str(work / "nodes.csv"), "--tier", tier, "--semantics", "forward",
                      "--direction", "unspecified", "--out", str(work / "job"), "--worker",
                      *(["--preserve-parametrisation"] if c.preserve else []),
                      "--timeout-s", str(timeout_s), "--memory-budget-mb", str(MEMORY_BUDGET_MB),
                      "--validation-timeout-s", str(VALIDATION_TIMEOUT_S)],
                     timeout_s + VALIDATION_TIMEOUT_S + row["prepare_s"]
                     + BACKSTOP_MARGIN_S)  # fmt: skip
            row["cli_exit_code"] = p.returncode
        except subprocess.TimeoutExpired:
            row.update(status="timeout", cli_wall_s=time.perf_counter() - t1)
            return row
        row["cli_wall_s"] = time.perf_counter() - t1
        rep = json.loads((work / "job" / "report.json").read_text(encoding="utf-8"))
        sec = rep["sections"]
        row["run_status"] = rep["status"]
        row["verdicts"] = rep["verdicts"]
        row["all_issue_codes"] = sorted({i["code"] for i in rep["issues"]})
        row["tolerance"] = {k: rep["tolerance"].get(k) for k in ("target_mm", "floor_mm")}
        s6 = next(
            (x for x in sec.get("strict_validation", {}).get("criteria", []) if x["id"] == "S6"),
            None,
        )
        if s6:
            row["s6"] = {k: s6["details"].get(k) for k in
                         ("excess_max_mm", "edge_max_mm", "limit_mm",
                          "reference_max_mm")}  # fmt: skip
        row["issue_codes"] = sorted({i["code"] for i in rep["issues"]
                                     if i["severity"] in ("error", "fatal")})  # fmt: skip
        row["resource_exceeded"] = [
            i["code"] for i in rep["issues"] if i["code"].startswith(("RESOURCE.", "KERNEL.CRASH"))
        ]
        row["peak_working_set_mb"] = rep["peak_working_set_bytes"] / 2**20
        row["stage_seconds"] = {s["name"]: s["seconds"] for s in rep["stages"]}
        dev = sec.get("deviation", {})
        ho = dev.get("eq21_heldout") or dev.get("nodal_misfit_heldout") or {}
        tr = dev.get("eq21_training") or dev.get("nodal_misfit_training") or {}
        row["accuracy_metric"] = "gaun_eq21" if "eq21_training" in dev else "nodal_misfit"
        row["fe_node_distance_mm"] = (dev.get("fe_node_to_result_distance") or {}).get("lower_mm")
        row["fixed_parameter_residual_mm"] = dev.get("fixed_parameter_residual_mm")
        row["node_to_cad_offset_max_mm"] = dev.get("node_to_cad_offset_max_mm")
        row["runtime"] = sec.get("runtime")
        row["verification"] = sec.get("verification", {"completed": True})
        row["heldout_misfit_mm"] = ho.get("upper_mm")
        row["heldout_n"] = ho.get("n_samples")
        row["train_misfit_mm"] = tr.get("upper_mm")
        row["heldout_basis"] = ho.get("basis")
        umax = info["u_max_mm"]
        for key, m in (("heldout_rel_to_umax", ho), ("train_rel_to_umax", tr)):
            row[key] = m["upper_mm"] / umax if m.get("upper_mm") is not None and umax else None
        row["combined_max_error_mm"] = (dev.get("combined_max_error") or {}).get("upper_mm")
        row["eq21_share_above_target"] = dev.get("share_of_nodes_above_target")
        row["tier_verdicts"] = dev.get("tier_verdicts")
        cons = dev.get("consistency", {})
        row["edge_curve_dev_max_mm"] = cons.get("edge_curve_to_face_distance", {}).get("max_mm")
        mo = sec.get("morph", {})
        row["analytic_plan"] = mo.get("analytic_faces")
        row["analytic_revert_rounds"] = mo.get("analytic_revert_rounds")
        tri = mo.get("transfer", {})
        row["transfer"] = {k: tri.get(k) for k in ("faces_refined", "eq21_training_max_mm",
                                                   "boundary_residual_max_mm", "vertices",
                                                   "edges", "g1", "n_artificial_samples")}
        row["surface_types_result"] = mo.get("surface_types_result")
        row["nodal_validation"] = {k["name"]: k["status"] for k in
                                   sec.get("nodal_validation", {}).get("checks", [])}  # fmt: skip
        row["status"] = "ok"
        try:
            row["independent_distance"] = independent_distance(
                work, c, target_mm=rep["tolerance"].get("target_mm"))  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - the independent measure is optional
            row["independent_distance_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - a case failure is a row, not a crash
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["case_wall_s"] = time.perf_counter() - t0
    return row


if __name__ == "__main__":  # worker: python -m rsbench.mode3_simjeb <case json> <root> <tier>
    spec = SJCase(**json.loads(sys.argv[1]))
    print("ROW:" + json.dumps(run_case(spec, Path(sys.argv[2]), sys.argv[3])))
