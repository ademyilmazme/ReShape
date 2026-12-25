"""Siemens NX: the feature history of a ReShape solid as native, editable features (report 40).

``reshape.api.parametric_history`` recognises the history: a list of features that knows no CAD
system and whose replay is the solid within the tolerance. ``plan`` makes the steps of the NX job of
it, and ``nx_journal.tree`` builds them one by one: sketches with named dimensions and Extrude or
Revolve, the Hole feature, Edge Blend, Pattern Feature. Where no base is recognised, the features go
onto the imported body without them. NX's body is measured after every step, at the end against
the solid of the history, and NX's points on it against the solid that was exported. Then every
named number is changed both ways to see what can be edited.

``NxExport.native`` says whether the part has the features. If none were recognised, or NX could not
build one, the part holds the solid without features, as ``export_to_nx`` makes it, and ``message``
says why. Where NX itself crashed or hung on the features, a second job makes that part. Beside the
part, in ``<name>_nx``: the history with its STEP files (it can be used for other CAD systems) and
NX's account."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .nx import (
    NOT_FOUND,
    NX_RADIUS_MM,
    Ask,
    NxExport,
    Tell,
    check_back,
    export_to_nx,
    failed,
    find_run_journal,
    forms_of,
    prepare,
    publish,
    run_nx,
    where,
)
from .nx_batch import NxJob, NxJobError, check_step, check_target, replace_file

NX_MIN_MM = 0.01  # NX's modelling distance tolerance: shorter sketch curves cannot be built
SAME_MM = 1e-4  # holes that differ by less are made by one feature
TIMEOUT_S = 600.0
#: what a second job without the features would only meet again
LASTING = ("cancelled", "nx_licence", "nx_start", "disk_full", "target_folder")
#: what the features are called in the part, by their kind or by what they do to the body
NAMES = {"new": "Base", "add": "Boss", "cut": "Cut", "pocket": "Pocket", "hole": "Hole",
         "imported_body": "Body", "pattern_circular": "Pattern", "fillet": "Blend",
         "replace_face": "Freeform"}  # fmt: skip


def size_problem(history: Mapping[str, Any]) -> str:
    """Why NX cannot build the history at its size ("" when it can): a sketch curve or a
    feature dimension below ``NX_MIN_MM`` (NX then fails with "Missing section string")."""
    smallest: tuple[float, str] | None = None

    def see(value: float, what: str) -> None:
        nonlocal smallest
        if smallest is None or value < smallest[0]:
            smallest = (float(value), what)

    for f in history.get("features", []):
        for loop in (f.get("sketch") or {}).get("loops", []):
            for seg in loop:
                a, b = seg.get("start"), seg.get("end")
                if a is not None and b is not None and seg.get("kind") != "circle":
                    see(math.dist(a, b), f"a {seg.get('kind')} of the {f['kind']} sketch")
                if seg.get("radius") is not None:
                    see(seg["radius"], f"a radius of the {f['kind']} sketch")
        for key in ("distance", "diameter", "depth", "radius"):
            value = f.get("params", {}).get(key)
            if isinstance(value, int | float) and value > 0:
                see(value, f"the {f['kind']} {key}")
    if smallest is None or smallest[0] >= NX_MIN_MM:
        return ""
    return (f"{smallest[1]} is {smallest[0]:.3g} mm, below NX's modelling tolerance of "
            f"{NX_MIN_MM} mm: NX cannot build it (is the model in other units, e.g. an STL in "
            "metres? declare the unit factor)")  # fmt: skip


# -- from the history to the steps of the job -------------------------------------------------
def _step(f: Mapping[str, Any], forms: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One feature as the journal reads it: everything it may ask for is there."""
    p, sketch = dict(f["params"]), f.get("sketch") or {}
    step = {"margin": 0.0, "beyond": p.get("margin", 0.0), "through": False, "through_all": False,
            **p, **sketch, "kind": f["kind"]}  # fmt: skip
    if f["kind"] in ("extrude", "revolve"):
        step.setdefault("operation", "new")
    elif f["kind"] == "pocket":  # its sketch is on the floor: the cut opens ``depth`` above it
        plane, depth = sketch["plane"], p["depth"]
        top = [o + depth * n for o, n in zip(plane["origin"], plane["normal"], strict=True)]
        step.update(kind="extrude", operation="cut", distance=depth, plane={**plane, "origin": top},
                    direction=[-n for n in plane["normal"]])  # fmt: skip
    elif f["kind"] == "hole":
        step["entries"] = [step.pop("entry")]
    elif f["kind"] == "imported_body":
        step = {"kind": f["kind"], "forms": list(forms)}
    elif f["kind"] == "replace_face":
        step["file"] = f"history/{p['file']}"
    return step


def _alike(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Two holes that one Hole feature can make: equal, and beginning on one plane."""
    if a["kind"] != "hole" or b["kind"] != "hole":
        return False
    between = [q - p for p, q in zip(a["entries"][0], b["entries"][0], strict=True)]
    level = sum(d * n for d, n in zip(between, a["direction"], strict=True))
    return (all(a[k] == b[k] for k in ("through", "through_all"))
            and all(abs(a[k] - b[k]) <= SAME_MM for k in ("diameter", "depth", "margin", "beyond"))
            and math.dist(a["direction"], b["direction"]) <= 1e-9
            and abs(level) <= SAME_MM)  # fmt: skip


def plan(history: Mapping[str, Any], forms: Sequence[Mapping[str, Any]] = ()
         ) -> list[dict[str, Any]]:  # fmt: skip
    """The steps of the job: the features with names for people (``Hole_1``), the ``ids`` they have
    in the history and the volume of the body after them. Equal holes that follow each other are one
    step; ``forms`` are the files of the imported body."""
    volumes = history["verification"].get("volumes_mm3") or {}
    seeds = {f["params"]["seed"] for f in history["features"] if f["kind"] == "pattern_circular"}
    steps: list[dict[str, Any]] = []
    called: dict[str, str] = {}
    count: Counter[str] = Counter()
    for f in history["features"]:
        step, own = _step(f, forms), f["id"]
        last = steps[-1] if steps else None
        if last and own not in seeds and seeds.isdisjoint(last["ids"]) and _alike(last, step):
            last["entries"] += step["entries"]
            last["ids"].append(own)
            last["volume_mm3"], called[own] = volumes.get(own), last["name"]
            continue
        word = NAMES.get(f["kind"]) or NAMES[step["operation"]]
        count[word] += 1
        name = word if word in ("Base", "Body") else f"{word}_{count[word]}"
        if f["kind"] == "pattern_circular":
            step["seed"] = called[step["seed"]]
        steps.append({**step, "name": name, "ids": [own], "volume_mm3": volumes.get(own)})
        called[own] = name
    return steps


# -- the export -------------------------------------------------------------------------------
def _recognise(job: NxJob, source: Path, **asked: Any) -> tuple[dict[str, Any], str]:
    """The history of the solid, written into the job's folder, and why it cannot be built in NX
    ("" when it can). Whatever goes wrong here, there is still the solid to export."""
    from reshape.api import parametric_history

    try:
        found = parametric_history(source, output_dir=job.folder / "history", **asked)
    except Exception as exc:  # noqa: BLE001 - see above
        issue = getattr(exc, "issue", None)
        return {}, f"the features could not be recognised: {issue.message if issue else exc}"
    history = found.to_dict()
    if not (found.verified and found.parametric):
        return history, "no features were recognised in it"
    return history, size_problem(history)


def _native(job: NxJob, history: Mapping[str, Any]) -> dict[str, Any]:
    """What the request needs beyond that of the solid, whose files stay for the case that NX cannot
    build a feature: the steps, and the solid of the history to measure the result by."""
    from reshape.api import hand_over

    def inside(name: str, sub: str) -> Any:
        (job.folder / sub).mkdir()
        return hand_over(job.folder / "history" / name, job.folder / sub,
                         max_radius_mm=NX_RADIUS_MM)  # fmt: skip

    files, forms = history["files"], []
    body = next((files.get(f["id"]) for f in history["features"]
                 if f["kind"] == "imported_body"), None)  # fmt: skip
    if body is not None:
        forms = [{**form, "file": f"body/{form['file']}"}
                 for form in forms_of(inside(body, "body").files)]  # fmt: skip
    own = dict(inside(files["solid"], "own").reference)
    own.update({k: f"own/{own[k]}" for k in ("points", "edge_points")})
    tolerance = float(history["verification"]["tolerance_mm"])
    return {"job": "features", "steps": plan(history, forms), "history": own,
            "edge_tolerance_mm": max(1e-3, 2.0 * tolerance)}  # fmt: skip


def _said(record: Mapping[str, Any], found: str, why: str) -> str:
    """The message about the part: its features and what can be edited, or why it has none."""
    if why:
        return f"the part holds the solid without features, because {why}; {found}"
    rows, edits = record["features"], record.get("edits", {})
    said = f"{len(rows)} feature{'s' * (len(rows) != 1)}: {', '.join(r['name'] for r in rows)}"
    if edits.get("numbers"):
        n, tried, refused = (edits["numbers"], edits["tried"], len(edits["refused"]))
        said += f"; {n} named dimensions, {tried} of them changed as a test"
        said += f", NX refused {refused} of these changes" if refused else ""
        if idle := edits.get("idle"):
            which = ", ".join(idle) if len(idle) <= 3 else f"{len(idle)} of them"
            said += f"; {which}: no effect now (a side of a profile in the open or in the body)"
    elif edits.get("error"):
        said += f"; the test of editing them did not finish ({edits['error']})"
    return f"{said}; {found}"


def _put_beside(job: NxJob, target: Path, record: Mapping[str, Any]) -> list[str]:
    """The history and NX's account as files in ``<name>_nx``, in the place of earlier ones; what
    there is to say about them. There is only the account if nothing was recognised."""
    folder, new = target.with_name(f"{target.stem}_nx"), job.folder / "history"
    new.mkdir(exist_ok=True)
    (new / "nx_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    folder.mkdir(exist_ok=True)
    for old in folder.glob("feature_history*"):
        if not (new / old.name).exists():
            old.unlink()
    put = {path.name: replace_file(path, folder / path.name) for path in new.iterdir()}
    return [f"{folder / name} is in use: the new file is {there.name}"
            for name, there in put.items() if there.name != name]  # fmt: skip


def build_nx_features(
    step: str | os.PathLike[str],
    prt: str | os.PathLike[str],
    *,
    feature_graph: str | os.PathLike[str] | None = None,
    tolerance: str = "coarse",  # reshape.api.DEFAULT_TIER
    run_journal: Path | None = None,
    timeout_s: float = TIMEOUT_S,
    on_stage: Tell = lambda text: None,
    cancelled: Ask = lambda: False,
    isolated: bool = False,
) -> NxExport:
    """The solid of ``step`` as the NX part ``prt`` with native features (see the module text).
    ``tolerance``: how far the recognised features may be from the solid; ``feature_graph``: of the
    same Mode 1 run, recorded as provenance. ``on_stage`` is told what is being done;
    ``cancelled`` is asked several times a second while NX runs, and before. ``isolated``: the
    features are recognised in a process of its own, as the command line and the GUI do: a fillet
    can end it (``reshape.api.parametric_history``)."""
    exe = run_journal or find_run_journal()
    if exe is None:
        return NOT_FOUND
    record: dict[str, Any] = {}
    history: dict[str, Any] = {}
    job: NxJob | None = None
    target: Path | None = None
    try:
        source, target = Path(os.path.abspath(step)), check_target(prt)
        check_step(source)
        with NxJob(target.stem) as job:
            hand, request = prepare(job, source, on_stage, cancelled)
            on_stage("recognising the features")
            history, why = _recognise(job, source, tolerance=tolerance, cancelled=cancelled,
                                      feature_graph=feature_graph, isolated=isolated)  # fmt: skip
            if not why:
                request |= _native(job, history)
            if cancelled():
                raise NxJobError("cancelled", "the export was cancelled before NX was started")
            try:
                result = run_nx(job, exe, request, timeout_s, on_stage, cancelled)
                record = result.record
                ready = record.get("ready") and result.code != "cancelled"  # only tests are open
                if not result.ok and not ready:
                    raise NxJobError(result.code, result.message)
                if not result.ok:
                    record["edits"] = {"error": result.message}
                why = why or record.get("fallback", "")
                verified, found, checks = check_back(job, hand, result, on_stage)
                put = publish(job, record["part"], target)
            except NxJobError as exc:
                if why or exc.code in LASTING:
                    raise
                job.keep()
                why = f"NX failed while it built them: {exc}"
                plain = export_to_nx(source, target, run_journal=exe, on_stage=on_stage,
                                     cancelled=cancelled)  # fmt: skip
                if plain.prt is None:
                    raise NxJobError(plain.code, plain.message, plain.hint) from exc
                record, verified, checks = plain.record, plain.verified, plain.checks
                found = plain.message
                put = {k: getattr(plain, k) for k in ("prt", "code", "hint", "earlier_part")}
            try:
                checks["remarks"] += _put_beside(job, put["prt"], record)
            except (OSError, NxJobError) as exc:
                checks["remarks"].append(f"the feature history could not be saved: {exc}")
    except (NxJobError, OSError) as exc:
        return failed(exc, record, job, target, history=history)
    checks |= {"tolerance_mm": history.get("verification", {}).get("tolerance_mm"),
               "edits": record.get("edits", {}), "without_features": why}  # fmt: skip
    return NxExport(
        True, record=record, verified=verified, checks=checks, history=history, native=not why,
        message=where(put) + _said(record, found, why), log_folder=job.log_folder, **put,
    )  # fmt: skip


__all__ = ["NAMES", "NX_MIN_MM", "build_nx_features", "plan", "size_problem"]
