"""The feature history of an open part, read as records (report 43): features, numbers, sketches
with their relations and dimensions, the definitions that can be edited in place, the selection
rules and the bodies. Nothing is changed; where NX has no answer, the record has none either.

A ``key`` is the lasting part of NX's handle: it stays the same when the part is updated, saved
under another name and opened again. Tags are good for one session only, and a journal identifier
changes with the place in the tree."""

import NXOpen
import NXOpen.Features

from .session import solid_bodies, the_session, uf
from .sketch import coordinates, frame_of, in_plane, shape_of

EXTRUDED, REVOLVED = ("EXTRUDE",), ("SWP104", "REVOLVED")
NOT_SMART = 1105043  # NX's error number for an object that has its own numbers


def asked(question, otherwise=None):
    """What NX answers, or ``otherwise`` where it refuses to."""
    try:
        return question()
    except Exception:
        return otherwise


def key_of(thing):
    """The lasting name of an object within its part; "" where NX has none."""
    if thing is None:
        return ""
    return asked(lambda: uf().Tag.AskHandleOfTag(thing.Tag).split()[-1][:9], "")


def names_of(enumeration):
    """The names of an NX enumeration by their numbers."""
    found = {}
    for name in dir(enumeration):
        if name[0] != "_" and name != "ValueOf":
            found[str(getattr(enumeration, name))] = name
    return found


# ---- features and numbers ------------------------------------------------------------------
def rules_in(collector, names):
    return [names.get(str(rule.Type), str(rule.Type)) for rule in collector.GetRules()]


def rules_of(part, f):
    """How a feature selects its curves and edges: one list of rule names for each selection."""
    names = names_of(NXOpen.SelectionIntentRule.RuleType)
    out = [rules_in(data, names) for section in asked(f.GetSections, []) or []
           for data in asked(section.GetSectionData, []) or []]
    make = {"BLEND": part.Features.CreateEdgeBlendBuilder,
            "CHAMFER": part.Features.CreateChamferBuilder}.get(f.FeatureType)
    if make is None:
        return out
    b = asked(lambda: make(f))
    if b is None:
        return out
    try:
        if f.FeatureType == "CHAMFER":
            out.append(asked(lambda: rules_in(b.SmartCollector, names), []))
        else:
            out += [asked(lambda k=k: rules_in(b.GetChainsetAndStatus(k)[0], names), [])
                    for k in range(asked(b.GetNumberOfValidChainsets, 0))]
    finally:
        b.Destroy()
    return out


def is_free(smart):
    """Whether a direction or a point is a plain number that follows no other object."""
    try:
        return not uf().So.AskParents(smart.Tag, 0)[1]
    except NXOpen.NXException as exc:
        return exc.ErrorCode == NOT_SMART


def definition_of(part, f):
    """The directions and axes that an extrusion or a revolved feature stands on, and its taper."""
    if f.FeatureType in EXTRUDED:
        b = asked(lambda: part.Features.CreateExtrudeBuilder(f))
        if b is None:
            return {}
        try:
            return {"direction": coordinates(b.Direction.Vector), "free": is_free(b.Direction),
                    "tapered": str(b.Draft.DraftOption) != "0"}
        except Exception:
            return {}
        finally:
            b.Destroy()
    if f.FeatureType in REVOLVED:
        b = asked(lambda: part.Features.CreateRevolveBuilder(f))
        if b is None:
            return {}
        try:
            return {"axis": coordinates(b.Axis.DirectionVector),
                    "point": coordinates(b.Axis.Origin),
                    "free": is_free(b.Axis.Direction) and is_free(b.Axis.Point)}
        except Exception:
            return {}
        finally:
            b.Destroy()
    return {}


def feature_record(part, f):
    faces = asked(f.GetFaces, []) or []
    return {
        "key": key_of(f), "id": f.JournalIdentifier, "kind": f.FeatureType, "name": f.Name,
        "label": f.GetFeatureName(), "at": f.Timestamp, "internal": bool(f.IsInternal),
        "suppressed": bool(f.Suppressed), "parents": [key_of(p) for p in f.GetParents()],
        "children": [key_of(c) for c in f.GetAllChildren()],
        "expressions": [key_of(e) for e in f.GetExpressions()], "faces": len(faces),
        "rules": [] if f.IsInternal else rules_of(part, f),
        "definition": {} if f.IsInternal else definition_of(part, f),
        "errors": list(asked(f.GetFeatureErrorMessages, []) or []),
        "warnings": list(asked(f.GetFeatureWarningMessages, []) or []),
    }


def expression_records(part):
    """Every number and text of the part, and for each the numbers in its formula."""
    every, inputs, out = list(part.Expressions), {}, []
    for e in every:
        for user in asked(e.GetReferencingExpressions, []) or []:
            inputs.setdefault(user.Tag, []).append(key_of(e))
    for e in every:
        value = asked(lambda e=e: float(e.Value)) if str(e.Type) == "Number" else None
        out.append({
            "key": key_of(e), "name": e.Name, "formula": e.RightHandSide, "value": value,
            "unit": asked(lambda e=e: e.Units.Name, "") or "", "kind": str(e.Type),
            "owner": key_of(asked(e.GetOwningFeature)),
            "used_by": [key_of(f) for f in asked(e.GetUsingFeatures, []) or []],
            "inputs": sorted(inputs.get(e.Tag, [])),
            "locked": bool(asked(e.GetPersistentlyLocked, False) or asked(lambda e=e: e.IsNoEdit)
                           or asked(lambda e=e: e.IsUserLocked)
                           or asked(lambda e=e: e.IsRightHandSideLockedFromEdit)),
            "linked": bool(asked(lambda e=e: e.IsInterpartExpression)),
            "measured": bool(asked(lambda e=e: e.IsMeasurementExpression)),
            "by_user": bool(asked(lambda e=e: e.IsUserSpecified)),
            "hidden": not asked(lambda e=e: e.IsVisible, True),
            "about": asked(lambda e=e: e.Description, "") or "",
        })
    return out


# ---- sketches ------------------------------------------------------------------------------
def every_relation(sketch):
    return sketch.GetAllConstraintsOfType(NXOpen.Sketch.ConstraintClass.Any,
                                          NXOpen.Sketch.ConstraintType.NoCon)


def sketch_freedom(sketch):
    """(status, free curves) of a sketch: NX knows them only while it is active."""
    s = the_session()
    mark = s.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "ReShape look")
    try:
        sketch.Activate(NXOpen.Sketch.ViewReorient.FalseValue)
        sketch.CalculateStatus()
        status, free = sketch.GetStatus()
        return int(str(status)), free
    except Exception:
        return 0, -1
    finally:
        s.UndoToMark(mark, "ReShape look")
        s.DeleteUndoMark(mark, "ReShape look")


def standing_on(part, sketch):
    """What the plane of a sketch follows: "" when it stands free in space, else the feature."""
    plane = asked(lambda: sketch.AttachPlane)
    if plane is None:
        return "?"
    own = asked(lambda: part.Features.GetAssociatedFeature(plane))
    if own is None:
        return "?"
    parents = asked(own.GetParents, None)
    if parents is None or not own.IsInternal:
        return own.JournalIdentifier
    return ", ".join(p.JournalIdentifier for p in parents)


def curve_record(curve, frame):
    """A curve with all that an edit of it needs: an arc also has its own angles and the
    directions that they are counted from, a spline its kind, its knots and, when it runs through
    points, those (``points``)."""
    kind = type(curve).__name__
    if kind not in ("Line", "Arc", "Spline", "Point"):
        return {"key": key_of(curve), "kind": kind.lower(), "shape": None}
    shape = asked(lambda: shape_of(curve, frame))
    if kind == "Arc" and shape is not None:
        m, o = curve.Matrix.Element, frame["origin"]
        shape.update(first=curve.StartAngle, last=curve.EndAngle, **{
            key: in_plane(frame, [p + q for p, q in zip(o, way, strict=True)])
            for key, way in (("x_axis", [m.Xx, m.Xy, m.Xz]), ("y_axis", [m.Yx, m.Yy, m.Yz]))})
    if kind == "Spline" and shape is not None:
        through = [p for p in asked(curve.GetDefiningPoints, []) or [] if p is not None]
        shape.update(degree=curve.Order - 1, rational=bool(curve.Rational),
                     periodic=bool(curve.Periodic), knots=list(asked(curve.GetKnots, []) or []))
        if through:
            shape["points"] = [in_plane(frame, coordinates(p)) for p in through]
    return {"key": key_of(curve), "kind": kind.lower(), "shape": shape}


def sketch_record(part, sketch):
    kinds = names_of(NXOpen.Sketch.ConstraintType)
    states = names_of(NXOpen.SketchDimensionalConstraint.DimensionStateType)
    points = names_of(NXOpen.Sketch.ConstraintPointType)
    ends = names_of(NXOpen.Sketch.AssocType)
    frame, relations, dimensions = frame_of(sketch), [], []
    curves = [curve_record(c, frame) for c in sketch.GetAllGeometry()]
    for r in every_relation(sketch):
        kind = kinds.get(str(r.ConstraintType), str(r.ConstraintType))
        e = asked(lambda r=r: r.AssociatedExpression)
        if e is None:
            of = asked(lambda r=r: [[key_of(g.Geometry), points.get(str(g.PointType), ""),
                                     g.SplineDefiningPointIndex] for g in r.GetGeometry()], [])
            relations.append({"kind": kind, "of": of,
                              "inferred": bool(asked(lambda r=r: r.IsInferred))})
        else:
            of = asked(lambda r=r: [[key_of(g.Geometry), ends.get(str(g.AssocType), ""),
                                     g.AssocValue] for g in r.GetDimensionGeometry()], [])
            state = states.get(asked(lambda r=r: str(r.DimensionState), ""), "")
            dimensions.append({"kind": kind, "expression": key_of(e), "state": state, "of": of})
    status, free = sketch_freedom(sketch)
    return {"key": key_of(sketch), "name": sketch.Name, "frame": frame,
            "feature": key_of(asked(lambda: sketch.Feature)), "curves": curves,
            "relations": relations, "dimensions": dimensions, "status": status, "free": free,
            "follows": standing_on(part, sketch),
            "axes": {key_of(asked(lambda: sketch.HorizontalAxis)): "u",
                     key_of(asked(lambda: sketch.VerticalAxis)): "v"}}


# ---- all of it -----------------------------------------------------------------------------
def children_of(part):
    root = asked(lambda: part.ComponentAssembly.RootComponent)
    return [] if root is None else [c.DisplayName for c in root.GetChildren()]


def snapshot(part):
    """The history of ``part`` as one record (``reshape.native_history``, version 1).

    A look at a feature through its builder can change numbers of it that rest (the second offset of
    a chamfer went from 1 to 45), so the numbers are read first and the look is taken back."""
    s, numbers = the_session(), expression_records(part)
    mark = s.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "ReShape history")
    try:
        return dict(looked_at(part), expressions=numbers)
    finally:
        s.UndoToMark(mark, "ReShape history")
        s.DeleteUndoMark(mark, "ReShape history")


def looked_at(part):
    """Everything of the history but its numbers."""
    s, solids = the_session(), solid_bodies(part)
    version = s.GetEnvironmentVariableValue("UGII_VERSION") or "NX"
    return {
        "schema": "reshape.native_history", "version": 1,
        "system": f"{version} {s.FullReleaseNumber}".strip(),
        "units": "mm" if part.PartUnits == NXOpen.BasePart.Units.Millimeters else "inch",
        "components": children_of(part),
        "features": [feature_record(part, f) for f in part.Features],
        "sketches": [sketch_record(part, k) for k in part.Sketches],
        "bodies": [{"key": key_of(b), "faces": len(b.GetFaces()), "edges": len(b.GetEdges()),
                    "solid": b in solids} for b in part.Bodies],
    }
