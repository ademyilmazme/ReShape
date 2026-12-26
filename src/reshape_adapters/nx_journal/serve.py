"""A session that stays open and answers one question after the other (report 43).

The other side writes ``ask_<n>.json`` and reads ``say_<n>.json``; long rows of numbers lie beside
them as files of doubles. A question names what is wanted (``ANSWERS``). The session ends on
``quit``, or when nothing was asked for ``idle_s``. The part it works on is a private copy: it is
only written when asked to, under a new name, and what was only tried is taken back before."""

import json
import math
import os
import time
from array import array

import NXOpen

from .change import batch, same_state, state_of
from .history import asked, children_of, key_of, snapshot
from .measure import Probe, box_gap, examine, face_areas, mass, sample_faces
from .session import (
    Fail,
    close,
    fail_text,
    open_part,
    reason,
    sheet_bodies,
    solid_bodies,
    the_session,
    uf,
)
from .tree import troubled

PAUSE_S = 0.004  # between two looks for the next question
IDLE_S = 900.0
SIDEWAYS_MM = 0.02  # a face that looks at right angles to a point's normal counts as this far
NOWHERE = [math.nan] * 6
OTHER_FILE_MISSING = 641044  # a component or a linked part was not found


def patiently(call):
    """Windows may refuse a file for a moment after it got its name: ask again for some seconds."""
    for _ in range(100):
        try:
            return call()
        except PermissionError:
            time.sleep(0.05)
    return call()


def read_doubles(name, width):
    data = array("d")
    with open(name, "rb") as fh:
        data.frombytes(fh.read())
    flat = data.tolist()
    return [flat[k : k + width] for k in range(0, len(flat), width)]


def write_doubles(name, data):
    with open(name, "wb") as fh:
        array("d", data).tofile(fh)
    return name


def put_answer(name, answer):
    with open(name + ".tmp", "w", encoding="ascii") as fh:
        json.dump(answer, fh, default=str)
    patiently(lambda: os.replace(name + ".tmp", name))


class Service:
    """What an open part is asked. ``anchors``: points, each with the tags of the faces it may lie
    on; their feet on these faces and the outward normals there are what a change is judged by."""

    def __init__(self, job):
        self.job, self.part, self.n = job, None, 0
        self.anchors, self.state, self.names = [], None, []

    # -- the part --
    def open(self, q):
        # what is known of a part before belongs to objects that are gone: to ask NX about one of
        # them damaged the new part so that it could not be saved
        self.anchors, self.names = [], []
        try:
            self.part = part = open_part(q["file"])
        except Fail as exc:
            if exc.nx_code != OTHER_FILE_MISSING:
                raise
            raise Fail("the part refers to other part files (an assembly, or links between parts); "
                       "only a part that stands alone can be edited", "assembly",
                       exc.nx_code) from exc
        t, before = time.time(), state_of(part)
        uf().Modeling.UpdateAllFeatures()
        self.state = state_of(part)
        return {"drift": same_state(before, self.state), "errors": troubled(part),
                "update_all_s": round(time.time() - t, 3), "components": children_of(part),
                "solids": len(solid_bodies(part)), "sheets": len(sheet_bodies(part)),
                "mass": mass(solid_bodies(part), 0.99) if solid_bodies(part) else {}}

    def history(self, q):
        out = snapshot(self.part)
        self.state = state_of(self.part)
        return {"history": out}

    def faces_now(self):
        return [f for b in solid_bodies(self.part) for f in b.GetFaces()]

    def faces(self, q):
        """The faces of the solids: their keys, the features that made and changed them, their
        sizes."""
        faces, tree = self.faces_now(), self.part.Features
        return {"faces": [
            {"key": key_of(f), "feature": key_of(asked(lambda f=f: tree.GetParentFeatureOfFace(f))),
             "features": [key_of(x) for x in
                          asked(lambda f=f: tree.GetAssociatedFeaturesOfFace(f), []) or []],
             "kind": str(f.SolidFaceType), "area": area}
            for f, (area, _) in zip(faces, face_areas(faces), strict=True)]}

    # -- points on faces --
    def bind(self, q):
        """For every row (point, outward normal) the face it lies on, the distance and how the
        normals agree."""
        faces, ask, box = self.faces_now(), uf().Modeling, uf().ModlGeneral.AskBoundingBox
        its = [(f.Tag, box(f.Tag)) for f in faces]
        out = []
        for x, y, z, *n in read_doubles(q["points"], 6):
            p, best = [x, y, z], (math.inf, -1, math.inf, 0.0)
            gaps = sorted((box_gap(p, b), k) for k, (_, b) in enumerate(its))
            for gap, k in gaps:
                if gap >= best[0]:
                    break
                try:
                    d = abs(ask.AskMinimumDist3(2, 0, its[k][0], 0, p, 1, p)[0])
                    m = ask.AskFaceProps(its[k][0], ask.AskFaceParm(its[k][0], p)[0])[5]
                except NXOpen.NXException:
                    continue
                same = sum(a * b for a, b in zip(m, n, strict=True))
                best = min(best, (d + SIDEWAYS_MM * (1.0 - same), k, d, same))
            out += best[1:]
        return {"keys": [key_of(f) for f in faces],
                "rows": write_doubles(f"bind_{self.n}.bin", out)}

    def set_anchors(self, q):
        """The points whose feet are asked for from now on. ``groups``: lists of face keys; ``of``:
        the group of every point."""
        tags = {key_of(f): f.Tag for f in self.faces_now()}
        groups = [[tags[k] for k in keys if k in tags] for keys in q["groups"]]
        points = read_doubles(q["points"], 3)
        self.anchors = [(p, groups[k]) for p, k in zip(points, q["of"], strict=True)]
        self.names = list(q.get("values", []))
        return {"n": len(self.anchors), "without_face": sum(not g for g in groups),
                "rows": write_doubles(f"feet_{self.n}.bin", self.feet()), **self.values()}

    def feet(self):
        ask, out = uf().Modeling, []
        for p, tags in self.anchors:
            try:
                tag = tags[0] if len(tags) == 1 else min(
                    tags, key=lambda t, p=p: abs(ask.AskMinimumDist3(2, 0, t, 0, p, 1, p)[0]))
                uv, foot = ask.AskFaceParm(tag, p)
                out += [*foot, *ask.AskFaceProps(tag, uv)[5]]
            except (NXOpen.NXException, ValueError):  # the face is gone, or there never was one
                out += NOWHERE
        return out

    def values(self):
        find = self.part.Expressions.FindObject
        return {"values": {n: asked(lambda n=n: float(find(n).Value)) for n in self.names}}

    def look(self):
        """What is to be known after a batch."""
        solids = solid_bodies(self.part)
        now, was = {f.Tag for b in solids for f in b.GetFaces()}, set(self.state["faces"])
        return {"solids": len(solids), "sheets": len(sheet_bodies(self.part)), "faces": len(now),
                "edges": sum(len(b.GetEdges()) for b in solids),
                "same_faces": now == was, "faces_new": len(now - was), "faces_gone": len(was - now),
                "rows": write_doubles(f"feet_{self.n}.bin", self.feet()), **self.values()}

    def trial(self, q):
        """Apply the edits as one batch, look, and take it back unless it is to be kept."""
        out = batch(self.part, q["edits"], self.look, q.get("keep", False), self.state)
        if out["kept"]:
            self.state = state_of(self.part)
        return out

    def sample(self, q):
        """Points on the faces of the solids: rows (face, x, y, z)."""
        rows, bare = sample_faces(solid_bodies(self.part), q["n"], q["least"], q["n"],
                                  q.get("budget_s", 60.0), 1009 * q["seed"])
        return {"keys": [key_of(f) for f in self.faces_now()], "bare": len(bare),
                "rows": write_doubles(f"sample_{self.n}.bin", [c for row in rows for c in row])}

    def distances(self, q):
        """How far points are from the faces of the solids."""
        probe = Probe(solid_bodies(self.part))
        out = [probe.distance(p)[0] for p in read_doubles(q["points"], 3)]
        return {"rows": write_doubles(f"far_{self.n}.bin", out)}

    # -- the end --
    def check(self, q):
        """NX's own checks of the solids and their volume and area."""
        solids = solid_bodies(self.part)
        return {"solids": len(solids), "sheets": len(sheet_bodies(self.part)),
                "errors": troubled(self.part), "mass": mass(solids) if solids else {},
                "examine": examine(self.part, solids) if solids else {}}

    def save_as(self, q):
        status = self.part.SaveAs(os.path.abspath(q["file"]))
        if status.NumberUnsavedParts:
            code = status.GetStatus(0)
            raise Fail(f"NX could not save the part: {fail_text(code)}", "nx_save_failed", code)
        return {"file": q["file"]}

    def write_step(self, q):
        """The solids of a saved part as STEP (AP214)."""
        c = the_session().DexManager.CreateStepCreator()
        try:
            c.ExportAs = NXOpen.StepCreator.ExportAsOption.Ap214
            c.ObjectTypes.Solids = True
            c.LayerMask, c.BsplineTol = "1-256", 1e-4
            c.FileSaveFlag, c.ProcessHoldFlag = False, True
            c.InputFile, c.OutputFile = os.path.abspath(q["part"]), os.path.abspath(q["file"])
            c.Commit()
        finally:
            c.Destroy()
        if not os.path.exists(q["file"]):
            raise Fail("NX wrote no STEP file", "no_step")
        return {"file": q["file"]}

    def close(self, q):
        if self.part is not None:
            close(self.part)
            self.part = None
        return {}


ANSWERS = {"open": Service.open, "history": Service.history, "faces": Service.faces,
           "bind": Service.bind, "anchors": Service.set_anchors, "trial": Service.trial,
           "sample": Service.sample, "distances": Service.distances, "check": Service.check,
           "save_as": Service.save_as, "write_step": Service.write_step, "close": Service.close}


def answer(service, q):
    """The answer to one question; a failure is an answer too."""
    t = time.time()
    try:
        out = {"done": True, **ANSWERS[q["ask"]](service, q)}
    except Exception as exc:
        out = {"done": False, "error": reason(exc),
               "code": getattr(exc, "code", None) or "nx_error",
               "nx_code": getattr(exc, "nx_code", None) or getattr(exc, "ErrorCode", None)}
    out["took_s"] = round(time.time() - t, 4)
    return out


def question_in(name):
    with open(name, encoding="utf-8") as fh:
        return json.load(fh)


def serve_job(job):
    service, last = Service(job), time.time()
    job.stage("ready")
    while time.time() - last < job.q.get("idle_s", IDLE_S):
        name = f"ask_{service.n}.json"
        if not os.path.exists(name):
            time.sleep(PAUSE_S)
            continue
        q = patiently(lambda name=name: question_in(name))
        if q["ask"] == "quit":
            break
        put_answer(f"say_{service.n}.json", answer(service, q))
        service.n, last = service.n + 1, time.time()
    if service.part is not None:
        close(service.part)
