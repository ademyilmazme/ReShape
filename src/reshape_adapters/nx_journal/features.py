"""Native NX features, one function each, and the attempt that leaves nothing behind.

NX reports success for an extrusion without a body, a union that misses, a blend that ruins the part
and a pattern that drops copies. So every feature runs behind an undo mark (``attempt``) and is
kept only when a check of the body agrees; else the next way of making it is tried. A maker returns
the feature and the numbers that drive it, by what they are called (``Diameter``).

- A sketch that begins on a flat face of the body is placed on that face (``face_in``): a boss or a
  pocket then follows when the plate gets thicker; on a fixed plane it stays where it was.
- A cut that is to go through everything says so to NX: with a depth and a margin it closes, without
  a word, as soon as the plate is thicker than that.
- After a failed attempt every body, face, edge and curve has to be asked for again."""

import math

import NXOpen
import NXOpen.Features
import NXOpen.GeometricUtilities

from .define import make_sketch
from .measure import box_gap
from .session import SURFACE, Fail, import_step, reason, solid_bodies, the_session, uf
from .sketch import (
    WITHIN,
    coordinates,
    cross,
    curves_of,
    dot,
    in_plane,
    in_space,
    numeral,
    point3d,
    vector3d,
)

NOTHING = NXOpen.NXObject.Null
BOOLEAN = {"new": "Create", "add": "Unite", "cut": "Subtract"}
FLAT_ON = 1e-4  # mm: a sketch lies on a face when it is no further from it
SAME_WAY = 1e-6  # rad
EDGE_MM = 0.02  # an edge of the history on an NX body that is like the body of the history
STALE = set()  # texts of failed attempts: NX repeats them on the next, sound feature


# ---- attempts ------------------------------------------------------------------------------
def complaints(feature):
    return [m for m in feature.GetFeatureErrorMessages() if m not in STALE]


def attempt(label, ways, check):
    """The first of ``ways`` (name, maker) that works and passes ``check``, which returns why the
    body is not what it should be: (name, what the maker returned, why the others failed). Each
    begins at the same state; ``None`` instead of the result when none works."""
    s, why = the_session(), []
    for name, make in ways:
        mark = s.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, label)
        try:
            made = make()
            wrong = complaints(made[0]) or [w for w in [check()] if w]
            if not wrong:
                s.DeleteUndoMark(mark, label)
                return name, made, why
            why.append(f"{name}: {'; '.join(wrong)}")
        except Exception as exc:
            why.append(f"{name}: {reason(exc)}")
            STALE.add(str(exc))
        s.UndoToMark(mark, label)
        s.DeleteUndoMark(mark, label)
    return "", None, why


# ---- directions, faces, edges --------------------------------------------------------------
def direction(part, p, d):
    return part.Directions.CreateDirection(point3d(p), vector3d(d), WITHIN)


def axis(part, p, d):
    return part.Axes.CreateAxis(part.Points.CreatePoint(point3d(p)), direction(part, p, d), WITHIN)


def the_body(part):
    return next(iter(solid_bodies(part)), None)


def face_in(body, plane, points):
    """The flat face of ``body`` in ``plane`` that holds one of ``points``, or ``None``."""
    ask = uf().Modeling
    for face in body.GetFaces() if body is not None else ():
        if face.SolidFaceType != NXOpen.Face.FaceType.Planar:
            continue
        _, at, normal, *_ = ask.AskFaceData(face.Tag)
        off = [at[i] - plane["origin"][i] for i in range(3)]
        across = cross(normal, plane["normal"])
        if abs(dot(off, plane["normal"])) > FLAT_ON or math.hypot(*across) > SAME_WAY:
            continue
        if any(ask.AskPointContainment([float(c) for c in p], face.Tag) in (1, 3) for p in points):
            return face
    return None


def find_edges(body, wanted, tolerance_mm):
    """The edges of ``body`` that run along the edges of the history. NX may have divided one: every
    edge that has an inner point of it is taken, and together they must hold all its points."""
    ask, zero = uf().Modeling.AskMinimumDist3, [0.0, 0.0, 0.0]
    boxes = [(e, uf().ModlGeneral.AskBoundingBox(e.Tag)) for e in body.GetEdges()]
    found = {}
    for want in wanted:
        points = [want["start"], *want.get("points", []), want["mid"], want["end"]]
        points = [[float(c) for c in p] for p in points]
        held, row = [False] * len(points), []
        for edge, box in boxes:
            near = [k for k, p in enumerate(points) if box_gap(p, box) <= tolerance_mm
                    and abs(ask(2, edge.Tag, 0, 0, zero, 1, p)[0]) <= tolerance_mm]
            if not near:
                continue
            ends = [coordinates(v) for v in edge.GetVertices()]
            closed = len(ends) < 2 or math.dist(*ends) <= tolerance_mm
            if closed or any(min(math.dist(points[k], q) for q in ends) > tolerance_mm
                             for k in near):  # it does not merely touch it with an end
                row.append(edge)
                for k in near:
                    held[k] = True
        if not all(held):
            at = [round(c, 3) for c in want["mid"]]
            raise Fail(f"the edge near {at} is not on the body")
        found.update((e.Tag, e) for e in row)
    return list(found.values())


# ---- the first body, extrude and revolve ---------------------------------------------------
def imported(part, step, form):
    """The body that has no features of its own, from its STEP file."""
    solids, sheets, _ = import_step(part, form["file"], form.get("optimize", False))
    if len(solids) != 1 or sheets:
        raise Fail(f"{len(solids)} solid and {len(sheets)} open bodies in {form['file']}")
    feature = solids[0].GetFeatures()[0]
    feature.SetName(step["name"])
    return feature, {}


def profile(part, step, account, on_face):
    """The sketch of a step, on the flat face where it lies if there is one."""
    plane, loops = step["plane"], step["loops"]
    points = [in_space(plane, s[k]) for s in loops[0] for k in ("start", "center") if s.get(k)]
    face = face_in(the_body(part), plane, points) if on_face else None
    sketch, account["sketch"] = make_sketch(part, plane, loops, step["name"], face)
    account["on_face"] = face is not None
    return sketch


def section_of(part, sketch):
    section = part.Sections.CreateSection(0.0095, 0.01, 0.5)
    section.SetAllowedEntityTypes(NXOpen.Section.AllowTypes.OnlyCurves)
    section.AddToSection([part.ScRuleFactory.CreateRuleCurveFeature([sketch.Feature])], NOTHING,
                         NOTHING, NOTHING, point3d([0, 0, 0]), NXOpen.Section.Mode.Create, False)
    return section


def combine(part, builder, operation):
    """What becomes of the body: it is the first one, or it is joined or cut."""
    kinds = NXOpen.GeometricUtilities.BooleanOperation.BooleanType
    builder.BooleanOperation.Type = getattr(kinds, BOOLEAN[operation])
    if operation != "new":
        builder.BooleanOperation.SetTargetBodies([the_body(part)])


def finish(builder, name):
    """Commit and name the feature."""
    try:
        feature = builder.CommitFeature()
    finally:
        builder.Destroy()
    feature.SetName(name)
    return feature


def extrude(part, step, account, on_face=True):
    """A cut goes through everything when it may (``through_all``); one that is open at its end but
    must not, ends ``beyond`` behind it, and its length is no dimension of the part. Where no flat
    face says that it opens at its sketch, it begins ``margin`` before that."""
    sketch, cut = profile(part, step, account, on_face), step["operation"] == "cut"
    b = part.Features.CreateExtrudeBuilder(NXOpen.Features.Feature.Null)
    b.Section = section_of(part, sketch)
    b.Direction = direction(part, step["plane"]["origin"], step["direction"])
    before = step["margin"] if cut and not account["on_face"] else 0.0
    b.Limits.StartExtend.Value.RightHandSide = numeral(-before)
    names, end = {}, b.Limits.EndExtend
    if cut and step["through_all"]:
        end.TrimType = NXOpen.GeometricUtilities.Extend.ExtendType.ThroughAll
    else:
        end.Value.RightHandSide = numeral(step["distance"] + step["beyond"] * step["through"])
        if not step["through"]:
            names["Depth" if cut else "Height"] = end.Value
    combine(part, b, step["operation"])
    return finish(b, step["name"]), names


def revolve(part, step, account, on_face=False):
    sketch = profile(part, step, account, on_face)
    b = part.Features.CreateRevolveBuilder(NXOpen.Features.Feature.Null)
    b.Tolerance = 0.01  # it is 0 in batch, and NX then never opens the feature for editing again
    b.Section = section_of(part, sketch)
    b.Axis = axis(part, step["axis_point"], step["axis_direction"])
    b.Limits.StartExtend.Value.RightHandSide = "0"
    b.Limits.EndExtend.Value.RightHandSide = numeral(step["angle_deg"])
    names = {"Angle": b.Limits.EndExtend.Value}
    combine(part, b, step["operation"])
    return finish(b, step["name"]), names


# ---- holes, blends, patterns ---------------------------------------------------------------
def entry_plane(step):
    """The sketch plane where holes begin, its origin the foot of the part's origin: the dimensions
    of their places are then coordinates of the part."""
    normal = [-c for c in step["direction"]]
    k = min(range(3), key=lambda i: abs(normal[i]))
    x = [float(i == k) - normal[k] * normal[i] for i in range(3)]
    size, high = math.hypot(*x), dot(step["entries"][0], normal)
    return {"origin": [high * c for c in normal], "normal": normal, "x_dir": [c / size for c in x]}


def begun_outside(part, step):
    """A hole that goes through and enters a round wall begins ``margin`` before that: a shaft
    that gets thicker would keep a cap on it. On a flat face it begins there and follows it."""
    if not step["through"] or not step["margin"]:
        return step
    if face_in(the_body(part), entry_plane(step), step["entries"]) is not None:
        return step
    back = [step["margin"] * c for c in step["direction"]]
    return {**step, "depth": step["depth"] + step["margin"],
            "entries": [[p - b for p, b in zip(e, back, strict=True)] for e in step["entries"]]}


def holes(part, step, account):
    """The Hole feature: one diameter for all ``entries``, whose places have dimensions."""
    step = begun_outside(part, step)
    plane = entry_plane(step)
    loops = [[{"kind": "point", "start": in_plane(plane, p)}] for p in step["entries"]]
    sketch = profile(part, {**step, "plane": plane, "loops": loops}, account, True)
    kinds = NXOpen.Features.HolePackageBuilder
    b = part.Features.CreateHolePackageBuilder(NXOpen.Features.HolePackage.Null)
    b.Tolerance = 0.01  # it is 0 in batch, and NX then refuses the feature
    b.TypeOfHole, b.SizeOfHole = kinds.TypesOfHole.Simple, kinds.SizesOfHole.Custom
    names = {"Diameter": b.GeneralSimpleHoleDiameter}
    names["Diameter"].RightHandSide = numeral(step["diameter"])
    if step["through_all"]:
        b.HoleDepthLimitOption = kinds.HoleDepthLimitOptions.ThroughBody
    else:
        b.HoleDepthLimitOption = kinds.HoleDepthLimitOptions.Value
        depth = b.GeneralSimpleHoleDepth
        depth.RightHandSide = numeral(step["depth"] + step["beyond"] * step["through"])
        b.GeneralTipAngle.RightHandSide = "0"
        if not step["through"]:
            names["Depth"] = depth
    b.HolePosition.SetAllowedEntityTypes(NXOpen.Section.AllowTypes.OnlyPoints)
    points = [p for row in curves_of(sketch, loops) for p in row]
    b.HolePosition.AddToSection([part.ScRuleFactory.CreateRuleCurveDumbFromPoints(points)],
                                NOTHING, NOTHING, NOTHING, point3d([0, 0, 0]),
                                NXOpen.Section.Mode.Create, False)
    way = b.ProjectionDirection
    way.ProjectDirectionMethod = NXOpen.GeometricUtilities.ProjectionOptions.DirectionType.Vector
    way.ProjectVector = direction(part, step["entries"][0], step["direction"])
    combine(part, b, "cut")
    return finish(b, step["name"]), names


def drilled(part, step, account):
    """The same holes as circles that are cut out."""
    plane = entry_plane(step)
    loops = [[{"kind": "circle", "center": in_plane(plane, p), "radius": 0.5 * step["diameter"]}]
             for p in step["entries"]]
    return extrude(part, {**step, "operation": "cut", "distance": step["depth"], "plane": plane,
                          "loops": loops}, account)


def blend(part, step, tolerance_mm):
    edges = find_edges(the_body(part), step["edges"], tolerance_mm)
    b = part.Features.CreateEdgeBlendBuilder(NXOpen.Features.Feature.Null)
    chain = part.ScCollectors.CreateCollector()
    chain.ReplaceRules([part.ScRuleFactory.CreateRuleEdgeDumb(edges)], False)
    b.AddChainset(chain, numeral(step["radius"]))
    feature = finish(b, step["name"])
    radius = [e for e in feature.GetExpressions() if "Radius" in (e.Description or "")]
    return feature, {"Radius": radius[0]} if radius else {}


def circular_pattern(part, step):
    """Copies of the feature called ``seed`` around an axis."""
    seed = next(f for f in part.Features if f.Name.upper() == step["seed"].upper())
    b = part.Features.CreatePatternFeatureBuilder(NXOpen.Features.Feature.Null)
    b.FeatureList.Add([seed])
    service = b.PatternService
    service.PatternType = NXOpen.GeometricUtilities.PatternDefinition.PatternEnum.Circular
    around = service.CircularDefinition
    around.RotationAxis = axis(part, step["axis_point"], step["axis_direction"])
    spacing = around.AngularSpacing
    spacing.SpaceType = NXOpen.GeometricUtilities.PatternSpacing.SpacingType.Offset
    spacing.NCopies.RightHandSide = str(int(step["count"]))
    spacing.PitchAngle.RightHandSide = numeral(step["angle_step_deg"])
    names = {"Count": spacing.NCopies, "Pitch": spacing.PitchAngle}
    return finish(b, step["name"]), names


# ---- a freeform face -----------------------------------------------------------------------
def replaced(part, step, reverse):
    """A flat face of the body takes the shape of a freeform surface that reaches beyond it. The
    surface stays in the part as an open body: the faces around follow when they are changed.
    NX has to be told on which side of the surface the body is, and refuses the wrong one."""
    solids, sheets, _ = import_step(part, step["file"])
    if solids or len(sheets) != 1:
        raise Fail(f"{len(solids)} solid and {len(sheets)} open bodies in {step['file']}")
    sheets[0].SetName(SURFACE)
    face = face_in(the_body(part), {"origin": step["point"], "normal": step["normal"]},
                   [step["point"]])
    if face is None:
        at = [round(c, 3) for c in step["point"]]
        raise Fail(f"the body has no flat face at {at}")
    b = part.Features.CreateReplaceFaceBuilder(NXOpen.Features.Feature.Null)
    b.OffsetDistance.RightHandSide = "0"
    for collector, faces in ((b.FaceToReplace, [face]), (b.ReplacementFaces, sheets[0].GetFaces())):
        collector.ReplaceRules([part.ScRuleFactory.CreateRuleFaceDumb(list(faces))], False)
    b.ReverseDirection = reverse
    return finish(b, step["name"]), {}


def ways_of(part, step, account, edge_tolerance_mm):
    """What is tried for a step, in order: makers, and what people read in the account."""
    kind = step["kind"]
    if kind == "imported_body":
        return [(f"imported body ({form['form']})", lambda form=form: imported(part, step, form))
                for form in step["forms"]]
    if kind == "hole":
        return [("Hole", lambda: holes(part, step, account)),
                ("Extrude of circles", lambda: drilled(part, step, account))]
    if kind == "fillet":
        loose = f"Edge Blend (edges found within {edge_tolerance_mm:.3g} mm)"
        return [("Edge Blend", lambda: blend(part, step, EDGE_MM)),
                (loose, lambda: blend(part, step, edge_tolerance_mm))]
    if kind == "pattern_circular":
        return [("Pattern Feature", lambda: circular_pattern(part, step))]
    if kind == "replace_face":
        return [("Replace Face", lambda: replaced(part, step, False)),
                ("Replace Face (from the other side)", lambda: replaced(part, step, True))]
    make = {"extrude": extrude, "revolve": revolve}[kind]
    ways = [(kind.capitalize(), lambda: make(part, step, account))]
    if step["operation"] != "new":
        ways.append((f"{kind.capitalize()} (on a fixed plane)",
                     lambda: make(part, step, account, False)))
    return ways
