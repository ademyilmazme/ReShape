"""Siemens NX adapter: the ReShape result (STEP) as a native NX part, verified (report 40).

One NX session in batch (``run_journal.exe``, ``nx_batch``) imports the solid, measures its own body
against numbers and points of ReShape's solid, saves the part, opens the file again and measures
once more; points it draws on NX's faces are measured against ReShape's solid here. Where NX takes
the STEP file wrongly, other forms of the same solid are tried in the same session. The part takes
its place at the target last, in one step: a failed or cancelled export leaves an earlier part as it
was. The part holds the B-Rep with its faces, not a parametric model; ``nx_features`` builds the
feature history as native NX features instead, with the same steps around it (``prepare``,
``run_nx``, ``check_back``, ``failed``).

``NxExport.verified``: ``True``, the part is the solid; ``None``, nothing speaks against it but
not everything could be decided (the part is written, ``message`` says what is open); ``False``,
there is no part (``code``, ``message``, ``hint``, and the job's records in ``log_folder``). A part
with the ``code`` ``target_locked`` is not at its target but beside it: another program holds the
earlier one.
"""

from __future__ import annotations

import glob
import os
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .nx_batch import HINTS, NxJob, NxJobError, NxResult, check_step, check_target, trouble
from .nx_script import script

NX_BOX_MM = 500_000.0  # a part must lie within this of the origin along every axis
NX_RADIUS_MM = 9e6  # NX refuses circles above 1e7 mm; the face that needs one is lost
SMALL_MM = 1.0  # a smaller part is more likely to have the wrong unit
POINT_MM = 0.01  # NX's modelling tolerance: closer than this is the same
ACCEPT_MM = 0.10  # the accuracy ReShape works to: further off than this is another solid
LEAST_BACK = 50  # points of NX's own faces without which the way back has decided nothing
TIMEOUT_S = 420.0
WRONG_UNIT = ("Check the unit of the input file: it is chosen when the file is opened, and the "
              "result then has to be made again.")  # fmt: skip
#: what a stage of the job is called for people
STAGES = {
    "prepare": "preparing the solid", "start": "starting NX",
    "import": "importing the solid", "features": "building the features",
    "measure": "measuring NX's body", "save": "saving the part",
    "reopen": "opening the saved part again", "sample": "drawing points on NX's body",
    "edit": "testing that the features can be edited", "done": "closing NX",
    "back": "measuring NX's points",
}  # fmt: skip
START_TAKES = "half a minute to 1.5 minutes"


@dataclass(frozen=True, slots=True)
class NxExport:
    """What an export did (see the module text)."""

    available: bool
    prt: Path | None
    record: dict[str, Any] = field(default_factory=dict)  # NX's own account
    verified: bool | None = None
    checks: dict[str, Any] = field(default_factory=dict)
    code: str = ""  # why there is no part, or not where it was to be, for programs
    message: str = ""  # what was found, for people
    hint: str = ""  # what can be done about it
    log_folder: Path | None = None  # the records of a job that failed
    earlier_part: Path | None = None  # what was at the target and was left as it was
    history: dict[str, Any] = field(default_factory=dict)  # the feature history, if asked for
    native: bool = False  # the part is made of features, not of an imported solid


def find_run_journal() -> Path | None:
    """``run_journal.exe`` of the newest NX installation (``UGII_BASE_DIR`` first)."""
    base = os.environ.get("UGII_BASE_DIR")
    cands = [Path(base) / "NXBIN" / "run_journal.exe"] if base else []
    for root in (r"C:\Program Files\Siemens", r"C:\Program Files (x86)\Siemens"):
        cands += [
            Path(p)
            for p in sorted(
                glob.glob(os.path.join(root, "NX*", "NXBIN", "run_journal.exe")), reverse=True
            )
        ]
    return next((c for c in cands if c.is_file()), None)


NOT_FOUND = NxExport(
    False, None, code="nx_not_found", message="Siemens NX was not found on this computer",
    hint="Install NX, or set UGII_BASE_DIR to the folder of its installation.",
)  # fmt: skip


def size_problem(reference: Mapping[str, Any]) -> str:
    """Why NX cannot hold a part of this size where it lies ("" when it can)."""
    low, high = reference["low"], reference["high"]
    far, size = max(map(abs, (*low, *high))), max(b - a for a, b in zip(low, high, strict=True))
    if far > NX_BOX_MM:
        return (f"the solid is {size / 1000.0:.4g} m large and reaches {far / 1000.0:.4g} m from "
                f"the origin; NX holds nothing beyond {NX_BOX_MM / 1000.0:.0f} m")  # fmt: skip
    return ""


def forms_of(files) -> list[dict[str, Any]]:
    """What NX tries, in order: the solid as it is, the same with its tori turned (if there are
    any), the last of these with NX's own simplification of surfaces, then the halved one."""
    forms = [{"form": form, "file": name} for form, name in files]
    whole = [f for f in forms if f["form"] != "halved"]
    simple = {**whole[-1], "form": f"{whole[-1]['form']}, simplified by NX", "optimize": True}
    return [*whole, simple, *forms[len(whole):]]


def judge(measure: Mapping[str, Any], back: Mapping[str, Any], reference: Mapping[str, Any]
          ) -> tuple[bool | None, str, dict[str, Any]]:  # fmt: skip
    """The verdict on the part NX saved: ``measure``, what NX found with ReShape's points and
    numbers; ``back``, NX's points measured by ReShape, and ``bare``, the number of NX's faces
    without a point inside. (verified, message, the numbers)."""
    mass = measure.get("mass", {})
    far = [measure.get(k, {}).get("max_mm") for k in ("points", "edge_points")]
    far = [d for d in (*far, back.get("max_mm")) if d is not None]
    n = sum(measure.get(k, {}).get("measured", 0) for k in ("points", "edge_points"))
    checks = {
        "n_solid_bodies": measure.get("solids"), "faces_nx": measure.get("faces"),
        "faces_step": reference["faces"], "volume_rel_diff": mass.get("volume_rel_diff"),
        "area_rel_diff": mass.get("area_rel_diff"), "distance_mm": max(far, default=None),
        "points": n, "points_back": back.get("n", 0),
        "limits": {"point_mm": POINT_MM, "accept_mm": ACCEPT_MM},
        "remarks": [*measure.get("near", []), *measure.get("remarks", [])],
    }  # fmt: skip
    if back.get("bare"):
        checks["remarks"].append(f"{back['bare']} of NX's faces are too thin for a point on them: "
                                 "they were checked along their edges")  # fmt: skip
    if back.get("max_mm", 0.0) > ACCEPT_MM:
        why = f"NX's body reaches {back['max_mm']:.4g} mm off the solid at {back['at']}"
        return False, why, {**checks, "reason": why}
    solids = measure.get("solids", 0)
    found = (f"{solids} solid{'s' * (solids != 1)}, {measure.get('faces')} faces, at most "
             f"{max(far, default=0.0):.2g} mm from ReShape's solid ({n + back.get('n', 0)} points)")
    open_ = list(measure.get("undecided", []))
    if back.get("n", 0) < LEAST_BACK:
        open_.append(f"only {back.get('n', 0)} points of NX's own body could be measured")
    if open_:
        why = "not everything could be checked: " + "; ".join(open_)
        return None, f"{found}; {why}", {**checks, "reason": why}
    return True, found, checks


def read_rows(path: Path) -> list[list[float]]:
    """The points that NX wrote (face, x, y, z)."""
    with open(path, encoding="ascii") as f:
        return [[float(c) for c in line.split()[1:4]] for line in f if line.strip()]


def attributes(step: Path) -> dict[str, str]:
    """What the part says about where it came from."""
    from reshape import __version__

    return {"RESHAPE_VERSION": __version__, "RESHAPE_SOURCE": step.name}


# -- the steps of an export --------------------------------------------------------------------
Tell = Callable[[str], None]
Ask = Callable[[], bool]


def prepare(job: NxJob, source: Path, on_stage: Tell, cancelled: Ask):
    """The solid handed over in the job's folder, and the request that imports it."""
    from reshape.api import hand_over

    on_stage(STAGES["prepare"])
    try:
        hand = hand_over(source, job.folder, max_radius_mm=NX_RADIUS_MM)
    except ValueError as exc:
        raise NxJobError("step_unusable", str(exc)) from exc
    if why := size_problem(hand.reference):
        raise NxJobError("too_large", why, WRONG_UNIT)
    if cancelled():
        raise NxJobError("cancelled", "the export was cancelled before NX was started")
    return hand, {
        "job": "solid", "forms": forms_of(hand.files), "reference": hand.reference,
        "limits": {"point_mm": POINT_MM, "accept_mm": ACCEPT_MM},
        "attributes": attributes(source), "body_name": "RESHAPE_SOLID",
    }  # fmt: skip


def run_nx(job: NxJob, exe: Path, request: Mapping[str, Any], timeout_s: float, on_stage: Tell,
           cancelled: Ask) -> NxResult:  # fmt: skip
    on_stage(f"{STAGES['start']} ({START_TAKES})")
    request = {**request, "until": time.time() + timeout_s}  # NX has the same clock
    return job.run(exe, script(), request, timeout_s=timeout_s, cancelled=cancelled,
                   stages=STAGES, on_stage=lambda stage, _: on_stage(stage))  # fmt: skip


def check_back(job: NxJob, hand, result: NxResult, on_stage: Tell):
    """(verified, message, the numbers) of the part NX saved, with NX's own points measured
    against the solid that was handed over."""
    on_stage(STAGES["back"])
    record = result.record
    back = hand.off(read_rows(job.folder / record["nx_points"]), POINT_MM)
    back["bare"] = record.get("nx_faces_bare", 0)
    verified, message, checks = judge(record["measure"], back, hand.reference)
    if verified is False:
        job.keep()
        raise NxJobError("geometry_differs", message)
    size = max(b - a for a, b in zip(hand.reference["low"], hand.reference["high"], strict=True))
    if size < SMALL_MM:
        checks["remarks"].append(f"the part is only {size:.3g} mm large. {WRONG_UNIT}")
    return verified, message, {**checks, "seconds": result.seconds, "back": back}


def publish(job: NxJob, name: str, target: Path) -> dict[str, Any]:
    """Put the job's part in its place: what the result says about where it is."""
    placed = job.publish(name, target)
    if placed == target:
        return {"prt": target}
    return {"prt": placed, "earlier_part": target, "code": "target_locked",
            "hint": HINTS["target_locked"]}  # fmt: skip


def where(put: Mapping[str, Any]) -> str:
    """What is said about a part that could not take the place of the earlier one."""
    if not put.get("code"):
        return ""
    return f"{put['earlier_part']} is in use by another program: the new part is {put['prt']}; "


def forget_history(part: Path) -> list[str]:
    """Remove the feature history of an earlier export beside ``part``: it is not this part's."""
    folder = part.with_name(f"{part.stem}_nx")
    old = [*folder.glob("feature_history*"), *folder.glob("nx_record.json")]
    try:
        for path in old:
            path.unlink()
    except OSError as exc:
        return [f"{folder} holds the feature history of an earlier part: {exc.strerror or exc}"]
    with suppress(OSError):  # not there, or it holds something else
        folder.rmdir()
    return [f"the feature history of the earlier part was removed from {folder}"] if old else []


def failed(exc: NxJobError | OSError, record: Mapping[str, Any], job: NxJob | None,
           target: Path | None, **more: Any) -> NxExport:  # fmt: skip
    """There is no part."""
    if isinstance(exc, OSError):  # everything but the target is in the folder of the job
        at = f" ({exc.filename})" if exc.filename else ""
        exc = trouble(exc, f"the files for NX could not be written{at}", "job_folder")
    return NxExport(
        True, None, dict(record), False, {"reason": str(exc)}, exc.code, str(exc), exc.hint,
        job.log_folder if job else None, target if target and target.is_file() else None, **more,
    )  # fmt: skip


def export_to_nx(
    step: str | os.PathLike[str],
    prt: str | os.PathLike[str],
    *,
    run_journal: Path | None = None,
    timeout_s: float = TIMEOUT_S,
    on_stage: Tell = lambda text: None,
    cancelled: Ask = lambda: False,
) -> NxExport:
    """The solid of ``step`` as the NX part ``prt`` (see the module text). ``on_stage`` is told
    what is being done; ``cancelled`` is asked several times a second."""
    exe = run_journal or find_run_journal()
    if exe is None:
        return NOT_FOUND
    record: dict[str, Any] = {}
    job: NxJob | None = None
    target: Path | None = None
    try:
        source, target = Path(os.path.abspath(step)), check_target(prt)
        check_step(source)
        with NxJob(target.stem) as job:
            hand, request = prepare(job, source, on_stage, cancelled)
            result = run_nx(job, exe, request, timeout_s, on_stage, cancelled)
            record = result.record
            if not result.ok:
                raise NxJobError(result.code, result.message)
            verified, message, checks = check_back(job, hand, result, on_stage)
            put = publish(job, record["part"], target)
    except (NxJobError, OSError) as exc:
        return failed(exc, record, job, target)
    checks["remarks"] += forget_history(put["prt"])
    checks["form"] = record["form"]
    return NxExport(True, record=record, verified=verified, checks=checks,
                    message=where(put) + message, **put)  # fmt: skip


__all__ = [
    "ACCEPT_MM",
    "HINTS",
    "NOT_FOUND",
    "NxExport",
    "STAGES",
    "export_to_nx",
    "find_run_journal",
    "judge",
    "size_problem",
]
