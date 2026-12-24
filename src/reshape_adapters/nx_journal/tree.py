"""The feature history as features of an NX part: built step by step, measured, and tried out.

After every step the body must have the volume that the history says it then has: NX calls a feature
successful that cut nothing. When a step cannot be built, or the finished body is not the solid, the
solid itself is imported in the same session: the part is then right but has no features, and the
account says why. The saved part is opened again, and the numbers that have a name are changed both
ways (``try_out``): what people can change is what was changed here."""

import time
from itertools import zip_longest

import NXOpen

from .define import rename
from .features import attempt, ways_of
from .measure import LIMITS, mass, measure, mesh_mass, read_points
from .session import (
    close,
    new_part,
    reason,
    sheet_bodies,
    solid_bodies,
    surfaces,
    the_session,
    uf,
)
from .solid import deliver, solid_job

STEP_REL = 2e-4  # the volume after a step may differ by this share of itself
CHANGE_REL = 0.05  # and what the step adds or takes away by this share of that
WILD = 10.0  # times the area times the change of a number: more than moving faces can do
STEEP = 1e-9  # a relative change of the body that is smaller than this is none
REMADE = 2e-6  # ... of a height that ends at a freeform face: NX makes the face anew (up to 7e-7)
UNDONE = 670024  # NX's number of "Update undo happened"


# ---- building ------------------------------------------------------------------------------
class Check:
    """The body after each step against the history. ``volume``, ``error``: what NX found after the
    last accepted step; ``want``: the volume of the history then."""

    def __init__(self, part):
        self.part = part
        self.volume = self.error = self.want = 0.0
        self.now = None

    def wrong(self, want):
        """Why the body is not the one of the history ("" when it is). NX's integral can be wrong
        about a right body; its triangles then decide."""
        solids, sheets = solid_bodies(self.part), sheet_bodies(self.part)
        if len(solids) != 1 or sheets:
            return f"{len(solids)} solid and {len(sheets)} open bodies instead of one solid"
        first = ""
        for ask in (lambda: mass(solids, budget_s=1.0),
                    lambda: mesh_mass(solids, LIMITS["point_mm"], 10.0)):
            try:
                m = ask()
                volume, error = m["volume"], m["volume_error"]
            except Exception as exc:
                first = first or f"NX finds no volume: {reason(exc)}"
                continue
            self.now = volume, error, volume if want is None else want
            if want is None:
                return ""
            off = abs(volume - want) - error
            step = abs((volume - self.volume) - (want - self.want)) - error - self.error
            noise = 1e-6 * want
            if off <= STEP_REL * want and step <= CHANGE_REL * abs(want - self.want) + noise:
                return ""
            first = first or (f"the volume is then {volume:.8g} mm3 instead of {want:.8g} (before "
                              f"{self.volume:.8g} and {self.want:.8g})")
        return first

    def accept(self):
        self.volume, self.error, self.want = self.now


def build(job, part):
    """All steps in ``part``, each with a row in the account; why the tree is not complete, or ""
    when it is."""
    q, rows, check = job.q, [], Check(part)
    steps, budget = q["steps"], q.get("feature_seconds", 240.0)
    job.r["features"] = rows
    for k, step in enumerate(steps, 1):
        job.stage("features", f"{k} of {len(steps)}")
        if job.working() > budget:
            return (f"NX needs too long: {k - 1} of {len(steps)} features were built in "
                    f"{job.working():.0f} s")
        t = time.time()
        row = {"name": step["name"], "kind": step["kind"], "ids": step["ids"], "built": False}
        rows.append(row)
        ways = ways_of(part, step, row, q["edge_tolerance_mm"])
        way, made, tried = attempt(step["name"], ways, lambda s=step: check.wrong(s["volume_mm3"]))
        row.update(seconds=round(time.time() - t, 2), tried=tried)
        if made is None:
            reasons = dict.fromkeys(t.partition(": ")[2] for t in tried)
            return f"NX could not build {step['name']} ({'; '.join(reasons)})"
        check.accept()
        feature, numbers = made
        named = {rename(part, e, f"{step['name']}_{label}"): e.Value
                 for label, e in numbers.items()}
        row.update(built=True, way=way, nx_type=feature.FeatureType, numbers=named,
                   nx_name=feature.GetFeatureName(), volume_mm3=check.volume)
    return ""


# ---- trying it out -------------------------------------------------------------------------
def body_now(part):
    """(number of solids, their mass properties), quickly: only changes of them count."""
    bodies = solid_bodies(part)
    return len(bodies), uf().Modeling.AskMassProps3d(
        [b.Tag for b in bodies], len(bodies), 1, 3, 1.0, 1, [0.99] + [0.0] * 10)[0]


def differ(p, q, least=STEEP):
    """Two mass properties are of different bodies: area, volume, centre or moments of inertia, each
    against the largest of its kind. A bolt circle that grows shows only in the last."""
    size = abs(p[1]) ** (1.0 / 3.0)
    kinds = ((p[0:1], q[0:1]), (p[1:2], q[1:2]), ([*p[3:6], size], [*q[3:6], size]),
             (p[9:12], q[9:12]))
    return any(abs(a - b) > least * max(map(abs, x))
               for x, y in kinds for a, b in zip(x, y, strict=True))


def troubled(part):
    """Messages of features that are in error or suppressed."""
    out = []
    for f in part.Features:
        out += [f"{f.JournalIdentifier}: {m}" for m in f.GetFeatureErrorMessages()]
        if f.Suppressed:
            out.append(f"{f.JournalIdentifier} is suppressed")
    return out


def update_errors():
    """What the last update stumbled over. Mostly NX says no more than that it took the change back
    ("Update undo happened"), but it names the feature that it could not build."""
    errors, said = the_session().UpdateManager.ErrorList, []
    for k in range(errors.Length):
        info = errors.GetErrorInfo(k)
        at = str(info.ErrorObjectDescription or "").split("(")[0].strip()
        if info.ErrorCode != UNDONE:
            said.append(f"{at}: {info.Description}" if at else str(info.Description))
        elif at:
            said.append(f"{at} can then not be built")
    return list(dict.fromkeys(said))


def changes_for(name, value):
    if name.endswith("_Count"):
        return [-1.0] if value > 2 else [1.0]
    change = min(max(0.01 * abs(value), 0.02), 0.4 * abs(value))
    return [-change] if name.endswith("_Angle") and value + change > 360.0 else [change, -change]


def try_one(part, name, value, change, before):
    """(why the change does not work, whether the body took notice of it); the change is undone."""
    s = the_session()
    mark = s.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "ReShape edit")
    try:
        s.UpdateManager.ClearErrorList()
        part.Expressions.FindObject(name).RightHandSide = f"{value + change:.12g}"
        errors = s.UpdateManager.DoUpdate(mark)
        bad = troubled(part)
        if errors or bad:
            return "; ".join(bad[:2] or update_errors()[:2]) or f"{errors} errors", True
        solids, now = body_now(part)
        if solids != before[0]:
            return f"{solids} solid bodies", True
        moved = 1e3 * abs(now[1] - before[1][1])  # cm3
        if not name.endswith(("_Count", "_Pitch", "_Angle")) and (
                moved > WILD * 1e2 * before[1][0] * abs(change)):
            return f"the volume jumps by {moved:.4g} mm3", True
        least = REMADE if name.endswith("_Height") and surfaces(part) else STEEP
        return "", differ(before[1], now, least)
    except Exception as exc:
        return "; ".join(update_errors()[:2]) or reason(exc), True
    finally:
        s.UndoToMark(mark, "ReShape edit")
        s.DeleteUndoMark(mark, "ReShape edit")


def try_out(job, part, rows, budget_s):
    """Every named number is changed by 1 % both ways and changed back, as far as the time goes:
    those of the features first, then the dimensions of all sketches in turn. Nothing is saved.
    ``refused``: why which change does not work; ``idle``: numbers that change nothing."""
    t0, before = time.time(), body_now(part)
    names = [n for row in rows for n in row["numbers"]]
    sketches = [row.get("sketch", {}).get("dimensions", {}) for row in rows]
    names += [n for turn in zip_longest(*sketches) for n in turn if n]
    out = {"numbers": len(names), "tried": 0, "refused": {}, "idle": [], "restored": True}
    for k, name in enumerate(names):
        if time.time() - t0 > budget_s:
            break
        if k % 5 == 0:
            job.stage("edit", f"{k} of {len(names)}")
        value, noticed = part.Expressions.FindObject(name).Value, False
        for change in changes_for(name, value):
            why, felt = try_one(part, name, value, change, before)
            noticed = noticed or felt
            if why:
                out["refused"][f"{name} {change:+.4g}"] = why
        out["tried"] += 1
        if not noticed:
            out["idle"].append(name)
    solids, now = body_now(part)
    out["restored"] = solids == before[0] and not differ(before[1], now)
    out["seconds"] = round(time.time() - t0, 2)
    return out


# ---- the job -------------------------------------------------------------------------------
def features_job(job):
    """The tree, or the solid without one; ``native`` says which, ``fallback`` why. ``ready``: the
    part is complete and was measured; what follows is only the trying out."""
    q, r = job.q, job.r
    own, name = q["history"], "tree.prt"
    part = new_part(name)
    why = build(job, part)
    if not why:
        job.stage("measure")
        points, edge_points = (read_points(own[k]) for k in ("points", "edge_points"))
        m = r["measure"] = measure(part, own, points, edge_points, q.get("limits"),
                                   q.get("measure_seconds", 20.0))
        if m["verdict"] == "wrong":
            why = "the body of the features is not the solid: " + "; ".join(m["reasons"])
    if why:
        r.update(native=False, fallback=why)
        close(part)
        solid_job(job)
        return
    the_session().DisplayManager.BlankObjects([*part.Sketches, *surfaces(part)])
    part = deliver(job, part, name, m, own)
    r.update(native=True, verdict=m["verdict"], ready=True)
    job.stage("edit")
    try:
        r["edits"] = try_out(job, part, r["features"], q.get("edit_seconds", 30.0))
    except Exception as exc:
        r["edits"] = {"error": reason(exc)}
    close(part)
