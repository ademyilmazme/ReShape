"""The job inside NX: its request, its stages, its result; parts are created, filled from STEP,
saved, closed and opened again.

NX rarely raises when something fails: a part that could not be saved, a STEP file that could not
be read and a part that could not be opened are all reported by a return value, a missing body or
a line in a log file. Every function here looks for that and raises ``Fail`` instead."""

import json
import math
import os
import time

import NXOpen
import NXOpen.UF

SURFACE = "RESHAPE_SURFACE"  # what the open body is called that has the shape of a freeform face


class Fail(Exception):
    """Something that ends the job: ``code`` for programs, ``nx_code`` NX's error number."""

    def __init__(self, message, code=None, nx_code=None):
        super().__init__(message)
        self.code = code
        self.nx_code = nx_code


class Job:
    """The request (``q``) and the result (``r``). ``result.json`` is replaced at every stage: a
    session that is stopped leaves a readable account of how far it came. ASCII, because NX's
    strings may hold half a letter."""

    def __init__(self, path):
        with open(path, encoding="utf-8") as fh:
            self.q = json.load(fh)
        self.t0 = self.t1 = time.time()
        self.r = {"ok": False, "stage": "start", "times": {}, "nx": "", "errors": []}
        self.put()

    def seconds(self):
        return time.time() - self.t0

    def begin(self):
        """The session is there: with its licence that took from no time to a minute and a half."""
        self.t1 = time.time()

    def working(self):
        """Seconds since then."""
        return time.time() - self.t1

    def left(self):
        """Seconds until the session is stopped from outside."""
        return self.q.get("until", math.inf) - time.time()

    def stage(self, name, detail=""):
        """What is being done, with how far it is (``detail``); ``times``: when it first began."""
        self.r.update(stage=name, detail=detail)
        self.r["times"].setdefault(name, round(self.seconds(), 2))
        self.put()

    def put(self):
        with open("result.json.tmp", "w", encoding="ascii") as fh:
            json.dump(self.r, fh, indent=1, default=str)
        for wait in (0.05, 0.1, 0.2, 0.5, None):  # someone may be reading the last one
            try:
                os.replace("result.json.tmp", "result.json")
                return
            except PermissionError:
                if wait is None:
                    raise
                time.sleep(wait)


def the_session():
    return NXOpen.Session.GetSession()


def uf():
    return NXOpen.UF.UFSession.GetUFSession()


def fail_text(code):
    try:
        return uf().Uf.GetFailMessage(code)
    except Exception:
        return f"NX error {code}"


def reason(exc):
    """An error in words; the kind of the error where the words are not ours or NX's."""
    ours = isinstance(exc, Fail | NXOpen.NXException)
    return str(exc) if ours and str(exc) else f"{type(exc).__name__}: {exc}"


# ---- parts ---------------------------------------------------------------------------------
def new_part(name):
    """An empty millimetre part without a template: one body on layer 1 and nothing else."""
    return the_session().Parts.NewDisplay(os.path.abspath(name), NXOpen.Part.Units.Millimeters)


def solid_bodies(part):
    return [b for b in part.Bodies if b.IsSolidBody]


def sheet_bodies(part):
    """The open bodies, without the surfaces that a feature of the part uses."""
    return [b for b in part.Bodies if not b.IsSolidBody and b.Name.upper() != SURFACE]


def surfaces(part):
    return [b for b in part.Bodies if b.Name.upper() == SURFACE]


def import_step(part, path, optimize=False):
    """The STEP file ``path`` in the work part ``part``: (new solid bodies, new sheet bodies,
    errors). The importer's errors stand only in the log it writes beside the file. ``optimize``:
    NX makes simple surfaces of others and joins faces; it then takes some files rightly that it
    otherwise does not."""
    before = {b.Tag for b in part.Bodies}
    imp = the_session().DexManager.CreateStep242Importer()
    try:
        imp.InputFile = os.path.abspath(path)
        imp.ObjectTypes.Solids = True
        imp.ObjectTypes.Surfaces = True
        imp.ImportTo = NXOpen.Step242Importer.ImportToOption.WorkPart
        imp.FileOpenFlag = False
        imp.ProcessHoldFlag = True
        imp.FlattenAssembly = True  # several solids: not as components with files of their own
        imp.Optimize = optimize
        imp.Commit()
    finally:
        imp.Destroy()
    log, errors = os.path.splitext(path)[0] + ".log", []
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="replace") as fh:
            errors = [line.strip() for line in fh if line.startswith("ERROR")][:20]
    new = [b for b in part.Bodies if b.Tag not in before]
    return [b for b in new if b.IsSolidBody], [b for b in new if not b.IsSolidBody], errors


def dress(part, attributes, body_name="", solid=None):
    """What the part says about itself, and a view that shows the whole of it."""
    for title, value in attributes.items():
        part.SetUserAttribute(title, -1, value, NXOpen.Update.Option.Now)
    if solid is not None and body_name:
        solid.SetName(body_name)
    view = part.ModelingViews.WorkView
    view.Orient(NXOpen.View.Canned.Trimetric, NXOpen.View.ScaleAdjustment.Fit)
    view.RenderingStyle = NXOpen.View.RenderingStyleType.ShadedWithEdges
    view.Fit()


def save(part):
    """Save the part; ``Save`` itself says nothing when it could not."""
    status = part.Save(
        NXOpen.BasePart.SaveComponents.TrueValue, NXOpen.BasePart.CloseAfterSave.FalseValue
    )
    if status.NumberUnsavedParts:
        code = status.GetStatus(0)
        raise Fail(f"NX could not save the part: {fail_text(code)}", "nx_save_failed", code)


def show(part):
    """Make an open part the displayed and the work part."""
    keep = NXOpen.PartDisplayPartWorkPartOption.UseLast
    the_session().Parts.SetActiveDisplay(part, NXOpen.DisplayPartOption.AllowAdditional, keep)


def close(part):
    """Close without saving."""
    part.Close(
        NXOpen.BasePart.CloseWholeTree.TrueValue,
        NXOpen.BasePart.CloseModified.CloseModified,
        None,
    )


def open_part(name):
    """The part as it is on disk."""
    part, status = the_session().Parts.OpenActiveDisplay(
        os.path.abspath(name), NXOpen.DisplayPartOption.AllowAdditional
    )
    if part is None or status.NumberUnloadedParts:
        code = status.GetStatus(0)
        text = status.GetStatusDescription(0)
        raise Fail(f"the saved part does not open: {text}", "part_damaged", code)
    return part
