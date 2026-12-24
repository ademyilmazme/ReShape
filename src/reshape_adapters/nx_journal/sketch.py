"""Sketches in NX: the profiles of a feature history drawn as curves, and read back.

A curve is described by a segment of the history in sketch coordinates (``line``, ``arc``,
``circle``, ``spline``) or as a ``point``; ``frame`` is the sketch's own origin, normal and x axis:
on a face NX chooses the x axis itself. What drives the curves is made in ``define``."""

import math

import NXOpen

from .session import uf

WITHIN = NXOpen.SmartObject.UpdateOption.WithinModeling


# ---- numbers and vectors -------------------------------------------------------------------
def point3d(p):
    return NXOpen.Point3d(*(float(c) for c in p))


def vector3d(v):
    return NXOpen.Vector3d(*(float(c) for c in v))


def coordinates(p):
    return [p.X, p.Y, p.Z]


def numeral(x):
    """The text of an expression: noise of the input goes (5.00000012), a real value stays."""
    x = float(x)
    short = round(x, 5)
    return f"{short if abs(x - short) <= 1e-6 else x:.12g}"


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def in_space(frame, q):
    """The point of sketch coordinates ``q``."""
    x, y = frame["x_dir"], cross(frame["normal"], frame["x_dir"])
    return [frame["origin"][i] + q[0] * x[i] + q[1] * y[i] for i in range(3)]


def in_plane(frame, p):
    """The sketch coordinates of the point ``p``."""
    away = [p[i] - frame["origin"][i] for i in range(3)]
    return [dot(away, frame["x_dir"]), dot(away, cross(frame["normal"], frame["x_dir"]))]


def seen_from(loops, plane, frame):
    """The segments of ``loops`` in the coordinates of ``frame``, another frame of their plane;
    arcs with the centre and the radius that their three points give."""
    def turned(s):
        s = dict(s)
        for key in ("start", "end", "mid", "center"):
            if s.get(key) is not None:
                s[key] = in_plane(frame, in_space(plane, s[key]))
        if s["kind"] == "spline":
            s["poles"] = [in_plane(frame, in_space(plane, q)) for q in s["poles"]]
        if s["kind"] == "arc":
            s["center"], s["radius"] = circle_through(s["start"], s["mid"], s["end"])
        return s

    return [[turned(s) for s in loop] for loop in loops]


def circle_through(a, b, c):
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    p, q, r = (dot(x, x) for x in (a, b, c))
    centre = [(p * (b[1] - c[1]) + q * (c[1] - a[1]) + r * (a[1] - b[1])) / d,
              (p * (c[0] - b[0]) + q * (a[0] - c[0]) + r * (b[0] - a[0])) / d]
    return centre, math.dist(centre, a)


# ---- the sketch and its curves -------------------------------------------------------------
def new_sketch(part, plane, name, face=None):
    """An empty, active sketch on ``plane``. On ``face``, which lies in that plane, it follows the
    face when an earlier feature changes; NX then chooses the x axis itself (``frame_of``)."""
    origin = point3d(plane["origin"])
    b = part.Sketches.CreateSketchInPlaceBuilder2(NXOpen.Sketch.Null)
    try:
        if face is not None:
            b.PlaneOrFace.Value = face
        else:
            b.PlaneReference = part.Planes.CreatePlane(origin, vector3d(plane["normal"]), WITHIN)
        b.SketchOrigin = part.Points.CreatePoint(origin)
        b.AxisReference = part.Directions.CreateDirection(origin, vector3d(plane["x_dir"]), WITHIN)
        sketch = b.Commit()
    finally:
        b.Destroy()
    sketch.SetName(name)
    sketch.Activate(NXOpen.Sketch.ViewReorient.FalseValue)
    return sketch


def leave(sketch):
    sketch.Deactivate(NXOpen.Sketch.ViewReorient.FalseValue, NXOpen.Sketch.UpdateLevel.Model)


def frame_of(sketch):
    e = sketch.Orientation.Element
    return {"origin": coordinates(sketch.Origin), "normal": [e.Zx, e.Zy, e.Zz],
            "x_dir": [e.Xx, e.Xy, e.Xz]}


def spline_length(degree, knots, poles, parts=12):
    """The length of a spline (``knots`` in full), computed without NX."""
    points, spans = [], sorted(set(knots))
    for low, high in zip(spans[:-1], spans[1:], strict=True):
        i = max(j for j in range(degree, len(poles)) if knots[j] <= low < knots[j + 1])
        for k in range(parts + 1):
            t = low + (high - low) * k / parts
            d = [list(poles[j]) for j in range(i - degree, i + 1)]
            for r in range(1, degree + 1):
                for j in range(degree, r - 1, -1):
                    first = knots[i - degree + j]
                    f = (t - first) / (knots[i + 1 + j - r] - first)
                    d[j] = [(1.0 - f) * a + f * b for a, b in zip(d[j - 1], d[j], strict=True)]
            points.append(d[degree])
    return sum(math.dist(a, b) for a, b in zip(points[:-1], points[1:], strict=True))


def spline_curve(frame, s):
    """The spline of the history, pole by pole. NX wants its knots clamped on exactly 0..1 and
    says nothing when they are not: on another range the profile cannot be extruded, and knots
    outside it left a stub of 0.09 mm of a wing's 2051 mm. So the length is compared."""
    p, low, width = s["degree"], s["knots"][0], s["knots"][-1] - s["knots"][0]
    knots = [(k - low) / width for k, m in zip(s["knots"], s["multiplicities"], strict=True)
             for _ in range(m)]
    knots[: p + 1], knots[-p - 1 :] = [0.0] * (p + 1), [1.0] * (p + 1)
    poles = [c for q in s["poles"] for c in (*in_space(frame, q), 1.0)]
    tag = uf().ModlGeneral.CreateSpline(len(s["poles"]), p + 1, knots, poles)[0]
    curve = NXOpen.TaggedObjectManager.GetTaggedObject(tag)
    want, got = spline_length(p, knots, s["poles"]), curve.GetLength()
    if abs(got - want) > 1e-3 * want:
        raise RuntimeError(f"NX built a spline {got:.6g} mm long instead of {want:.6g} mm")
    return curve


def draw(part, sketch, frame, loops):
    """The curves of ``loops`` in the active sketch, joined where they meet."""
    option = NXOpen.Sketch.InferConstraintsOption
    x, y = vector3d(frame["x_dir"]), vector3d(cross(frame["normal"], frame["x_dir"]))
    for loop in loops:
        for s in loop:
            at = {k: point3d(in_space(frame, s[k])) for k in ("start", "end", "mid", "center")
                  if s.get(k) is not None}
            infer = option.InferCoincidentConstraints
            if s["kind"] == "line":
                curve = part.Curves.CreateLine(at["start"], at["end"])
            elif s["kind"] == "arc":
                curve = part.Curves.CreateArc(at["start"], at["mid"], at["end"], False)[0]
            elif s["kind"] == "circle":
                curve = part.Curves.CreateArc(at["center"], x, y, float(s["radius"]), 0.0,
                                              2.0 * math.pi)
            elif s["kind"] == "spline":
                curve = spline_curve(frame, s)
            else:
                curve, infer = part.Points.CreatePoint(at["start"]), option.InferNoConstraints
            sketch.AddGeometry(curve, infer)


def curves_of(sketch, loops):
    """The curves of the sketch in the order of ``loops``; asked again after every undo, which
    leaves the earlier ones dead."""
    flat = [c for c in sketch.GetAllGeometry()
            if type(c).__name__ in ("Line", "Arc", "Spline", "Point")]
    if len(flat) != sum(map(len, loops)):
        raise RuntimeError(f"the sketch has {len(flat)} curves instead of {sum(map(len, loops))}")
    rest = iter(flat)
    return [[next(rest) for _ in loop] for loop in loops]


def shape_of(curve, frame):
    """What a sketch curve is now, in sketch coordinates. ``start`` and ``end`` are NX's own: an
    arc that runs clockwise has them the other way round than the history."""
    def at(p):
        return in_plane(frame, coordinates(p))

    kind = type(curve).__name__
    if kind == "Line":
        return {"start": at(curve.StartPoint), "end": at(curve.EndPoint)}
    if kind == "Arc":
        m, c, r = curve.Matrix.Element, curve.CenterPoint, curve.Radius
        out = {"center": at(c), "radius": r}
        first, last = curve.StartAngle, curve.EndAngle
        for key, t in (("start", first), ("middle", 0.5 * (first + last)), ("end", last)):
            u, v = r * math.cos(t), r * math.sin(t)
            out[key] = in_plane(frame, [c.X + u * m.Xx + v * m.Yx, c.Y + u * m.Xy + v * m.Yy,
                                        c.Z + u * m.Xz + v * m.Yz])
        return out
    if kind == "Spline":
        poles = [at(q) for q in curve.Get3DPoles()]
        return {"start": poles[0], "end": poles[-1], "poles": poles}
    return {"start": at(curve.Coordinates)}


def shapes_of(sketch, frame, loops):
    return [[shape_of(c, frame) for c in curves] for curves in curves_of(sketch, loops)]


def moved(a, b):
    """The furthest that a point of the sketch moved between two states."""
    far = 0.0
    for x, y in zip((s for loop in a for s in loop), (s for loop in b for s in loop), strict=True):
        for key in ("start", "middle", "end"):
            if key in x:
                far = max(far, math.dist(x[key], y[key]))
        far = max([far, *(math.dist(p, q) for p, q in zip(x.get("poles", ()), y.get("poles", ()),
                                                          strict=True))])
    return far
