"""Edits of an open part in place, one batch at a time (report 43).

An edit changes an object that is there: the formula of a free number, the curves of a sketch, the
plane it lies on, the direction, axis or taper of a feature. Only ``patch`` adds something, a
replaced face. An object that is not found under its key ends the batch: nothing is ever made in
its place.

After a batch the part is updated. It is then kept, or taken back; NX itself takes a change back
when a feature cannot be built. Whoever did it, the part is compared with its ``state`` before."""

import time

import NXOpen
import NXOpen.Features
import NXOpen.GeometricUtilities

from .features import axis, direction, finish
from .history import key_of
from .measure import box_gap
from .session import SURFACE, Fail, import_step, reason, solid_bodies, the_session, uf
from .sketch import WITHIN, in_space, leave, point3d, vector3d
from .tree import troubled, update_errors

BATCH = "ReShape batch"
AS_ASKED = 1e-6  # mm: a sketch point may be this far from where an edit puts it
SAME_BODY = 1e-9  # relative: area and volume of a body that was put back


# ---- finding things ------------------------------------------------------------------------
def found(things, key, what):
    for one in things:
        if key_of(one) == key:
            return one
    raise Fail(f"the {what} {key} is not in the part any more", "object_lost")


def number_named(part, name, key):
    try:
        e = part.Expressions.FindObject(name)
    except NXOpen.NXException as exc:
        raise Fail(f"there is no number {name}: {exc}", "object_lost") from exc
    if key and key_of(e) != key:
        raise Fail(f"the number {name} is another one now", "object_lost")
    return e


# ---- the edits -----------------------------------------------------------------------------
def set_value(part, edit):
    """A new value for a number that is given as a number; a formula stays a formula."""
    e = number_named(part, edit["name"], edit.get("key"))
    try:
        float(e.RightHandSide)
    except ValueError as exc:
        raise Fail(f"{e.Name} is given by the formula {e.RightHandSide}", "not_free") from exc
    count = len(list(part.Expressions))
    e.RightHandSide = edit["text"]
    if len(list(part.Expressions)) != count:
        raise Fail(f"changing {e.Name} made a new expression", "not_free")


def redraw(sketch, curve, shape, frame):
    """Move a curve of the active sketch to ``shape`` (sketch coordinates)."""
    kind = type(curve).__name__
    if kind == "Line":
        curve.SetEndpoints(point3d(in_space(frame, shape["start"])),
                           point3d(in_space(frame, shape["end"])))
    elif kind == "Arc":
        curve.SetParameters(float(shape["radius"]), point3d(in_space(frame, shape["center"])),
                            float(shape["first"]), float(shape["last"]))
    elif kind == "Spline":
        sketch.EditSplinePoles(curve, [c for q in shape["poles"]
                                       for c in (*in_space(frame, q), 1.0)])
        if shape.get("points"):  # that it runs through; of themselves they do not move the curve
            sketch.EditSplineDefiningPoints(curve, [c for q in shape["points"]
                                                    for c in in_space(frame, q)])
    elif kind == "Point":
        curve.SetCoordinates(point3d(in_space(frame, shape["start"])))
    else:
        raise Fail(f"a curve of the kind {kind} cannot be moved", "unsupported")


def edit_sketch(part, edit):
    """New places of curves of a sketch. NX 2506 does not solve the relations of a sketch after
    such a change: the places have to fulfil them already, and curves that meet move together."""
    sketch = found(part.Sketches, edit["key"], "sketch")
    every = {key_of(c): c for c in sketch.GetAllGeometry()}
    lost = [c["key"] for c in edit["curves"] if c["key"] not in every]
    if lost:
        raise Fail(f"the sketch {sketch.Name} has no curve {lost[0]}", "object_lost")
    sketch.Activate(NXOpen.Sketch.ViewReorient.FalseValue)
    try:
        for c in edit["curves"]:
            redraw(sketch, every[c["key"]], c["shape"], edit["frame"])
        sketch.Update()
    finally:
        leave(sketch)


def move_plane(part, edit):
    """The plane that a sketch lies on, when it stands free in space; the curves go with it."""
    sketch = found(part.Sketches, edit["key"], "sketch")
    b = part.Sketches.CreateSketchInPlaceBuilder2(sketch)
    try:
        origin = point3d(edit["origin"])
        b.PlaneReference = part.Planes.CreatePlane(origin, vector3d(edit["normal"]), WITHIN)
        b.SketchOrigin = part.Points.CreatePoint(origin)
        b.AxisReference = part.Directions.CreateDirection(origin, vector3d(edit["x_dir"]), WITHIN)
        got = b.Commit()
    finally:
        b.Destroy()
    if got is None or key_of(got) != edit["key"]:
        raise Fail("NX made another sketch instead of moving this one", "not_in_place")


def with_builder(part, make, key, change):
    """Edit a feature through its own builder; it has to be the same feature afterwards."""
    feature = found(part.Features, key, "feature")
    b = make(feature)
    try:
        change(b)
        got = b.CommitFeature()
    finally:
        b.Destroy()
    if got is None or key_of(got) != key:
        raise Fail("NX made another feature instead of changing this one", "not_in_place")


def turn_extrusion(part, edit):
    def change(b):
        b.Direction = direction(part, edit["point"], edit["direction"])

    with_builder(part, part.Features.CreateExtrudeBuilder, edit["key"], change)


def taper_extrusion(part, edit):
    """A draft angle for an extrusion that had none, measured at its profile."""
    def change(b):
        kinds = NXOpen.GeometricUtilities.SimpleDraft.SimpleDraftType
        b.Draft.DraftOption = kinds.SimpleFromProfile
        b.Draft.FrontDraftAngle.RightHandSide = edit["text"]

    with_builder(part, part.Features.CreateExtrudeBuilder, edit["key"], change)


def move_axis(part, edit):
    def change(b):
        b.Axis = axis(part, edit["point"], edit["axis"])

    with_builder(part, part.Features.CreateRevolveBuilder, edit["key"], change)


# ---- a face with another surface -----------------------------------------------------------
def face_near(part, point, normal):
    """The face of the solids nearest to ``point`` that looks the same way there."""
    ask, best = uf().Modeling, None
    for b in solid_bodies(part):
        for f in b.GetFaces():
            if box_gap(point, uf().ModlGeneral.AskBoundingBox(f.Tag)) > 1.0:
                continue
            uv, _ = ask.AskFaceParm(f.Tag, [float(c) for c in point])
            n = ask.AskFaceProps(f.Tag, uv)[5]
            gap = abs(ask.AskMinimumDist3(2, 0, f.Tag, 0, point, 1, point)[0])
            cost = gap + 0.5 * (1.0 - sum(p * q for p, q in zip(n, normal, strict=True)))
            if best is None or cost < best[0]:
                best = cost, f
    if best is None or best[0] > 0.5:
        raise Fail("no face of the body lies there", "object_lost")
    return best[1]


def steps_of(part):
    return [f for f in part.Features if not f.IsInternal]


def surface_from(part, edit):
    """The surface of ``edit`` as an open body behind the feature ``after``, which is then the last
    one that is there. NX adds what it imports at the end of the tree; from there a face further up
    could take its shape once, but never be built again."""
    solids, sheets, _ = import_step(part, edit["file"])
    if solids or len(sheets) != 1:
        raise Fail(f"{len(solids)} solid and {len(sheets)} open bodies in {edit['file']}")
    sheets[0].SetName(SURFACE)
    sheets[0].Blank()
    if edit.get("after"):
        own, base = steps_of(part)[-1], found(part.Features, edit["after"], "feature")
        order = NXOpen.Features.FeatureCollection.ReorderType.After
        part.Features.ReorderFeature([own], base, order)
        own.MakeCurrentFeature()
    return sheets[0]


def replace_once(part, edit, faces, sheet, reverse):
    b = part.Features.CreateReplaceFaceBuilder(NXOpen.Features.Feature.Null)
    b.OffsetDistance.RightHandSide = "0"
    for collector, its in ((b.FaceToReplace, faces), (b.ReplacementFaces, sheet.GetFaces())):
        collector.ReplaceRules([part.ScRuleFactory.CreateRuleFaceDumb(list(its))], False)
    b.ReverseDirection = reverse
    return finish(b, edit["name"])


def patch(part, edit):
    """Faces of the body take the shape of a surface that reaches beyond them (Replace Face): at the
    end of the tree, or behind the feature ``after``, so that all later features are built on it."""
    s, why, sheet = the_session(), "", surface_from(part, edit)
    faces = list({f.Tag: f for f in (face_near(part, at["point"], at["normal"])
                                     for at in edit["at"])}.values())
    for reverse in (False, True):
        mark = s.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "ReShape face")
        try:
            replace_once(part, edit, faces, sheet, reverse)
            break
        except NXOpen.NXException as exc:
            why = why or reason(exc)
            s.UndoToMark(mark, "ReShape face")
    else:
        raise Fail(f"NX cannot replace the face: {why}", "patch_refused")
    if edit.get("after"):
        steps_of(part)[-1].MakeCurrentFeature()


EDITS = {"value": set_value, "sketch": edit_sketch, "plane": move_plane, "axis": move_axis,
         "direction": turn_extrusion, "taper": taper_extrusion, "patch": patch}


# ---- a batch as a transaction --------------------------------------------------------------
def state_of(part):
    """What must be the same again after a batch was taken back."""
    solids = solid_bodies(part)
    size = uf().Modeling.AskMassProps3d([b.Tag for b in solids], len(solids), 1, 3, 1.0, 1,
                                        [0.99] + [0.0] * 10)[0][:2] if solids else [0.0, 0.0]
    return {"formulas": {e.Name: e.RightHandSide for e in part.Expressions},
            "features": [(key_of(f), bool(f.Suppressed)) for f in part.Features],
            "faces": sorted(f.Tag for b in solids for f in b.GetFaces()), "size": list(size)}


def same_state(a, b):
    """What of the state ``a`` is not so in ``b`` ("" when they are the same)."""
    for key in ("formulas", "features", "faces"):
        if a[key] != b[key]:
            return key
    near = all(abs(p - q) <= SAME_BODY * max(abs(p), 1e-12)
               for p, q in zip(a["size"], b["size"], strict=True))
    return "" if near else "size of the body"


def batch(part, edits, look, keep=False, before=None):
    """Apply ``edits`` together, update, and let ``look`` say what is to be known of the result.
    With ``keep`` a batch without a fault stays; otherwise everything is taken back, and
    ``restored`` says whether the part is as it was (``before``)."""
    s, t = the_session(), time.time()
    before = before or state_of(part)
    out = {"ok": False, "errors": [], "kept": False, "restored": True}
    mark = s.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, BATCH)
    try:
        s.UpdateManager.ClearErrorList()
        for edit in edits:
            EDITS[edit["kind"]](part, edit)
        count = s.UpdateManager.DoUpdate(mark)
        out["errors"] = troubled(part) or update_errors() or (["an error"] if count else [])
        out["update_s"] = round(time.time() - t, 4)
        if not out["errors"]:
            out.update(look())
            out["ok"] = True
    except Exception as exc:
        out["errors"] = update_errors() or [reason(exc)]
        out["code"] = getattr(exc, "code", None) or "nx_error"
    if keep and out["ok"]:
        s.DeleteUndoMark(mark, BATCH)
        out["kept"] = True
    else:
        s.UndoToMark(mark, BATCH)
        s.DeleteUndoMark(mark, BATCH)
        if other := same_state(before, state_of(part)):
            out.update(restored=False, ok=False)
            out["errors"].append(f"the part is not as it was: other {other}")
    out["seconds"] = round(time.time() - t, 4)
    return out
