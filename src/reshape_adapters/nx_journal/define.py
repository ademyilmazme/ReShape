"""Relations and dimensions for a drawn sketch: such as hold, are independent, and really drive it.

NX accepts a relation that the curves do not have, leaves them where they are and calls the sketch
fully defined. The first edit then tears it apart or is ignored, without a message (2 of 33
histories ended like that). So:

- only relations that the curves have within ``RELATED`` are made;
- every relation and dimension is an equation between the numbers of the curves, and what the others
  already say is not made (``Freedom``). NX knows that too, but takes 0.2 s for each question;
- the dimensions are changed, all at once and both ways, and read back from the curves
  (``follows``): each must have its new value, and nothing may have jumped. Of a group that fails
  the halves are tried, first whole loops, down to the dimension at fault, which is left out;
- radii and centres are what people expect, but arcs that almost touch where they meet lose their
  corner when one of them changes a little. A loop with arcs that fails is given by its corners.

A sketch in which none holds stays without: right, and changed by hand. So does a profile with a
spline: its poles can be moved in NX, but a dimension would bend only its end."""

import math
import time

import NXOpen

from .session import reason, the_session
from .sketch import (
    curves_of,
    draw,
    frame_of,
    in_space,
    leave,
    moved,
    new_sketch,
    point3d,
    seen_from,
    shapes_of,
)

RELATED = 1e-6  # mm and rad: what the curves must have before a relation is made of it
EQUAL = 1e-5  # mm: radii and centres that are the same but for the rounding of an STL file
STILL = 3e-5  # mm: relations and dimensions must not move the sketch by more
LEAST = 0.02  # of an equation that the others leave open: with less, small changes move much
JUMP = 50.0  # times the change of a dimension: a curve that moves further has jumped
MOST = 150  # dimensions of one sketch; NX takes 15 ms more for every update with each
ENDS = {"start": "StartPoint", "end": "EndPoint", "center": "ArcCenter"}  # what NX calls them


# ---- what the curves have in common --------------------------------------------------------
def runs_along(s):
    """0 for a horizontal line, 1 for a vertical one, else ``None``."""
    if s["kind"] != "line":
        return None
    du, dv = (abs(s["end"][i] - s["start"][i]) for i in (0, 1))
    return 0 if dv <= RELATED * du else 1 if du <= RELATED * dv else None


def heading(s, q):
    """The unit direction of a line or an arc at its point ``q``."""
    d = [s["end"][i] - s["start"][i] for i in (0, 1)]
    if s["kind"] != "line":
        d = [-(q[1] - s["center"][1]), q[0] - s["center"][0]]
    size = math.hypot(*d)
    return [d[0] / size, d[1] / size]


def joints(loop):
    """(i, j, corner, tangent) for every segment ``i`` and the one after it."""
    for i, s in enumerate(loop):
        j = (i + 1) % len(loop)
        if len(loop) > 1:
            a, b = heading(s, s["end"]), heading(loop[j], s["end"])
            yield i, j, s["end"], abs(a[0] * b[1] - a[1] * b[0]) <= RELATED


def plain(loops):
    """The loops that can have relations and dimensions, with their numbers."""
    return [(k, loop) for k, loop in enumerate(loops) if all(s["kind"] != "spline" for s in loop)]


class Freedom:
    """The equations of a sketch. An unknown is (loop, curve, "start", 0): u of its start; an
    equation is its change by each unknown. ``left``: how many unknowns are still free."""

    def __init__(self, loops):
        self.rows, self.left = [], 0
        for k, loop in plain(loops):
            for i, s in enumerate(loop):
                self.left += {"line": 4, "arc": 7, "circle": 3, "point": 2}[s["kind"]]
                for p in ("start", "end") if s["kind"] == "arc" else ():  # it lies on its circle
                    u = [(s[p][a] - s["center"][a]) / s["radius"] for a in (0, 1)]
                    self.takes({(k, i, "radius", 0): -1.0,
                                **{(k, i, p, a): u[a] for a in (0, 1)},
                                **{(k, i, "center", a): -u[a] for a in (0, 1)}})
            for i, j, _, _ in joints(loop):  # NX joins the ends itself
                for a in (0, 1):
                    self.takes({(k, i, "end", a): 1.0, (k, j, "start", a): -1.0})

    def takes(self, row):
        """Add an equation if the ones before leave it open; whether they did."""
        rest = dict(row)
        for pivot, known in self.rows:
            share = rest.pop(pivot, 0.0)
            if share:
                for key, c in known.items():
                    rest[key] = rest.get(key, 0.0) - share * c
        pivot = max(rest, key=lambda key: abs(rest[key]), default=None)
        if pivot is None or abs(rest[pivot]) <= LEAST * max(map(abs, row.values())):
            return False
        size = rest.pop(pivot)
        self.rows.append((pivot, {key: c / size for key, c in rest.items() if c}))
        self.left -= 1
        return True


def touching(k, i, j, a, b, q):
    """The equation of a line or an arc ``a`` that runs on tangentially in ``b``: their joint and
    the centres, or the line, at right angles or in one line."""
    if "line" in (a["kind"], b["kind"]):
        line, arc, n, m, p = (a, b, i, j, "start") if a["kind"] == "line" else (b, a, j, i, "end")
        d, size = heading(line, q), math.dist(line["start"], line["end"])
        w = [(q[x] - arc["center"][x]) / size for x in (0, 1)]
        return {(k, m, p, 0): d[0], (k, m, p, 1): d[1], (k, m, "center", 0): -d[0],
                (k, m, "center", 1): -d[1], (k, n, "end", 0): w[0], (k, n, "end", 1): w[1],
                (k, n, "start", 0): -w[0], (k, n, "start", 1): -w[1]}
    size = max(a["radius"], b["radius"])
    u, v = ([(q[x] - s["center"][x]) / size for x in (0, 1)] for s in (a, b))
    return {(k, i, "center", 0): -v[1], (k, i, "center", 1): v[0],
            (k, j, "center", 0): u[1], (k, j, "center", 1): -u[0],
            (k, i, "end", 0): v[1] - u[1], (k, i, "end", 1): u[0] - v[0]}


# ---- relations -----------------------------------------------------------------------------
def as_relation(curve, point="NotSet"):
    g = NXOpen.Sketch.ConstraintGeometry()
    g.Geometry = curve
    g.PointType = getattr(NXOpen.Sketch.ConstraintPointType, point)
    g.SplineDefiningPointIndex = 0
    return g


def near_point(frame, q):
    """Where NX is to look for a tangency or a point on a line."""
    h = NXOpen.Sketch.ConstraintGeometryHelp()
    h.Type = NXOpen.Sketch.ConstraintGeometryHelpType.Point
    h.Point = point3d(in_space(frame, q))
    h.Parameter = 0.0
    return h


class Relations:
    """The relations that the curves of a sketch have. ``rounds``: one circle or arc of each radius,
    ``centres``: one of each centre, first those that no tangency gives; (loop, index) each."""

    def __init__(self, sketch, frame, loops, curves, freedom):
        self.sketch, self.freedom, self.made, self.refused = sketch, freedom, 0, []
        self.rounds, self.centres, held = [], [], set()
        for k, loop in plain(loops):
            row = curves[k]
            for i, s in enumerate(loop):
                if (along := runs_along(s)) is not None:
                    make = (sketch.CreateHorizontalConstraint, sketch.CreateVerticalConstraint)
                    self.add([{(k, i, "start", 1 - along): 1.0, (k, i, "end", 1 - along): -1.0}],
                             make[along], as_relation(row[i]))
            for i, j, corner, tangent in joints(loop):
                if tangent and {loop[i]["kind"], loop[j]["kind"]} != {"line"}:
                    held |= {(k, i), (k, j)}
                    here = near_point(frame, corner)
                    self.add([touching(k, i, j, loop[i], loop[j], corner)],
                             sketch.CreateTangentConstraint, as_relation(row[i]), here,
                             as_relation(row[j]), here)
        self.alike(loops, curves)
        self.centres.sort(key=lambda where: where in held)

    def add(self, equations, make, *geometry):
        """Make a relation unless the others say it already."""
        if not all([self.freedom.takes(row) for row in equations]):
            return
        try:
            make(*geometry)
            self.made += 1
        except NXOpen.NXException as exc:
            self.refused.append(f"a relation: {exc}")

    def alike(self, loops, curves):
        """Equal radii and common centres."""
        for k, loop in plain(loops):
            for i, s in enumerate(loop):
                if s["kind"] not in ("arc", "circle"):
                    continue
                own = as_relation(curves[k][i])
                like = next(((a, b) for a, b in self.rounds if loops[a][b]["kind"] == s["kind"]
                             and abs(loops[a][b]["radius"] - s["radius"]) <= EQUAL), None)
                if like is None:
                    self.rounds.append((k, i))
                else:
                    self.add([{(*like, "radius", 0): 1.0, (k, i, "radius", 0): -1.0}],
                             self.sketch.CreateEqualRadiusConstraint,
                             as_relation(curves[like[0]][like[1]]), own)
                like = next(((a, b) for a, b in self.centres if
                             math.dist(loops[a][b]["center"], s["center"]) <= EQUAL), None)
                if like is None:
                    self.centres.append((k, i))
                else:
                    self.add([{(*like, "center", x): 1.0, (k, i, "center", x): -1.0}
                              for x in (0, 1)], self.sketch.CreateConcentricConstraint,
                             as_relation(curves[like[0]][like[1]]), own)


# ---- dimensions ----------------------------------------------------------------------------
def rename(part, expression, name):
    """Give an expression a name that people can read; the name it got."""
    for k in range(1, 100):
        try:
            part.Expressions.Rename(expression, name if k == 1 else f"{name}_{k}")
            return expression.Name
        except NXOpen.NXException:  # it is taken
            pass
    return expression.Name


def sketch_state(sketch):
    """(2 under, 3 well, 4 over, 5 inconsistently defined; the number of free curves)."""
    sketch.CalculateStatus()
    status, free = sketch.GetStatus()
    return int(str(status)), free


class Dimensions:
    """The driving dimensions of a sketch: the radii, the places of vertical and horizontal lines
    (``Width`` and ``Length`` between the outermost ones), of centres and of the corners that are
    still free. ``made``: per name its value and how it is read from the curves (``shapes_of``).
    ``strict``: NX is asked after each whether it defines the sketch twice; ``skip``: names left
    out."""

    def __init__(self, part, sketch, frame, loops, curves, freedom, prefix, strict, skip):
        self.part, self.sketch, self.frame, self.freedom = part, sketch, frame, freedom
        self.loops, self.curves = loops, curves
        self.prefix, self.strict, self.skip = prefix, strict, skip
        self.made, self.refused, self.loop_of = {}, [], {}
        self.shapes = shapes_of(sketch, frame, loops)
        every = [s[p] for row in self.shapes for s in row for p in ("start", "middle", "end")
                 if p in s]
        low, high = ([f(p[i] for p in every) for i in (0, 1)] for f in (min, max))
        self.aside = 0.08 * max(high[0] - low[0], high[1] - low[1], 1.0)

    def of(self, where, point="NotSet"):
        g = NXOpen.Sketch.DimensionGeometry()
        g.Geometry = self.curves[where[0]][where[1]] if isinstance(where, tuple) else where
        g.AssocType = getattr(NXOpen.Sketch.AssocType, point)
        g.AssocValue = 0
        return g

    def add(self, name, loop, equation, make, read):
        name = f"{self.prefix}_{name}"
        if name in self.skip or len(self.made) >= MOST or not self.freedom.takes(equation):
            return
        try:
            d = make()
            if self.strict and sketch_state(self.sketch)[0] in (4, 5):
                self.sketch.DeleteObjects([d.AssociatedDimension])
                return
            e = d.AssociatedExpression
            name = rename(self.part, e, name)
            self.made[name], self.loop_of[name] = (e.Value, read), loop
        except NXOpen.NXException as exc:
            self.refused.append(f"{name}: {exc}")

    def across(self, name, axis, where, point, base=None):
        """The distance of a point of a curve from the sketch axis across ``axis`` (0: u), or from
        the line ``base``. A point on the axis is tied to it instead."""
        k, i = where
        key = self.key_of(where, point)
        origin = 0.0 if base is None else self.shapes[base[0]][base[1]]["start"][axis]
        q = self.shapes[k][i][point]
        line = self.sketch.VerticalAxis if axis == 0 else self.sketch.HorizontalAxis
        equation = {(k, i, key, axis): 1.0}
        if base is not None:
            equation[(*base, "start", axis)] = -1.0
        if abs(q[axis] - origin) <= RELATED:
            tie = {"start": "StartVertex", "end": "EndVertex", "center": "ArcCenter"}[point]
            if self.loops[k][i]["kind"] == "point":  # it has no ends
                tie = "NotSet"
            if not self.freedom.takes(equation):
                return
            try:
                self.sketch.CreatePointOnCurveConstraint(
                    as_relation(self.curves[k][i], tie), as_relation(line),
                    near_point(self.frame, q))
            except NXOpen.NXException as exc:
                self.refused.append(f"{name} on the axis: {exc}")
            return
        text = [q[0] + self.aside, q[1] + self.aside]
        self.add(name, k, equation, lambda: self.sketch.CreateDimension(
            NXOpen.Sketch.ConstraintType.PerpendicularDim, self.of(line if base is None else base),
            self.of(where, ENDS[point]), point3d(in_space(self.frame, text)),
            NXOpen.Expression.Null),
            lambda now: abs(now[k][i][point][axis] - (0.0 if base is None else
                                                      now[base[0]][base[1]]["start"][axis])))

    def key_of(self, where, point):
        """What the history calls NX's start or end of a curve."""
        k, i = where
        s, q = self.loops[k][i], self.shapes[k][i][point]
        return point if point == "center" or s["kind"] in ("point", "circle") else min(
            ("start", "end"), key=lambda p: math.dist(s[p], q))

    def radii(self, rounds):
        numbers = {"D": 0, "R": 0}
        for k, i in rounds:
            full = self.loops[k][i]["kind"] == "circle"
            letter, s = "D" if full else "R", self.shapes[k][i]
            numbers[letter] += 1
            off = 0.7 * s["radius"]
            text = point3d(in_space(self.frame, [s["center"][0] + off, s["center"][1] + off]))
            make = (self.sketch.CreateDiameterDimension if full else
                    self.sketch.CreateRadialDimension)
            self.add(f"{letter}{numbers[letter]}", k, {(k, i, "radius", 0): 1.0},
                     lambda make=make, k=k, i=i, text=text: make(self.of((k, i)), text,
                                                                 NXOpen.Expression.Null),
                     lambda now, k=k, i=i, n=2.0 if full else 1.0: n * now[k][i]["radius"])

    def lines(self):
        """The places of the vertical, then of the horizontal lines."""
        for axis, label in ((0, "Width"), (1, "Length")):
            places = []
            for k, loop in plain(self.loops):
                for i, s in enumerate(loop):
                    if runs_along(s) != 1 - axis:
                        continue
                    x = s["start"][axis]
                    same = next((p for p in places if abs(p[0] - x) <= RELATED), None)
                    if same is None:
                        places.append((x, (k, i)))
                    elif self.freedom.takes({(*same[1], "start", axis): 1.0,
                                             (k, i, "start", axis): -1.0}):
                        try:
                            self.sketch.CreateCollinearConstraint(
                                as_relation(self.curves[same[1][0]][same[1][1]]),
                                as_relation(self.curves[k][i]))
                        except NXOpen.NXException as exc:
                            self.refused.append(f"on one line: {exc}")
            places.sort()
            for n, (_, where) in enumerate(places):
                if n == 0:
                    self.across("XY"[axis] + "0", axis, where, "start")
                else:
                    name = label if n == len(places) - 1 else "XY"[axis] + str(n)
                    self.across(name, axis, where, "start", places[0][1])

    def centres(self, centres, only=None):
        for n, where in enumerate(centres, 1):
            for axis in (0, 1) if only is None or where[0] in only else ():
                self.across(f"C{n}_{'XY'[axis]}", axis, where, "center")

    def points(self):
        """The places of holes; the number of the hole is left out when there is only one."""
        places = [(k, i) for k, loop in enumerate(self.loops) for i, s in enumerate(loop)
                  if s["kind"] == "point"]
        for n, where in enumerate(places, 1):
            for axis in (0, 1):
                name = "XY"[axis] if len(places) == 1 else f"{n}_{'XY'[axis]}"
                self.across(name, axis, where, "start")

    def corners(self, only=None):
        """What the corners leave open: those of slanted lines, of arcs that meet a line at an
        angle. First along the axis on which the corner can slide. ``only``: of these loops."""
        n = 0
        for k, loop in plain(self.loops):
            for i, j, corner, _ in joints(loop):
                if self.freedom.left == 0:
                    return
                n, now = n + 1, self.shapes[k][i]
                if only is not None and k not in only:
                    continue
                point = min(("start", "end"), key=lambda p, now=now: math.dist(now[p], corner))
                round_ = next((s for s in (loop[i], loop[j]) if s["kind"] == "arc"), None)
                along = [1.0, 0.0] if round_ is None else heading(round_, corner)
                for axis in (0, 1) if abs(along[0]) >= abs(along[1]) else (1, 0):
                    self.across(f"P{n}_{'XY'[axis]}", axis, (k, i), point)


# ---- does it follow? -----------------------------------------------------------------------
def probe(part, sketch, frame, loops, made, names, before, short):
    """Why the sketch does not follow when the dimensions ``names`` are changed together, one up,
    the next down, and the other way round ("" when it does). Each by 1 %, but by no more than a
    fifth of the shortest curve ``short``."""
    s = the_session()
    for sign in (1.0, -1.0):
        steps = {}
        for n, name in enumerate(names):
            size = abs(made[name][0])
            steps[name] = sign * (-1.0) ** n * min(max(0.01 * size, 0.002), 0.2 * short, 0.4 * size)
        mark = s.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "ReShape probe")
        try:
            for name, step in steps.items():
                part.Expressions.FindObject(name).RightHandSide = f"{made[name][0] + step:.12g}"
            if s.UpdateManager.DoUpdate(mark):
                return "NX refuses the change"
            now, most = shapes_of(sketch, frame, loops), max(map(abs, steps.values()))
            for name, (value, read) in made.items():
                off = abs(read(now) - value - steps.get(name, 0.0))
                if off > max(5.0 * STILL, 0.02 * most):
                    return f"{name} is then off by {off:.3g}"
            if (far := moved(before, now)) > JUMP * most:
                return f"a change of {most:.3g} moves the sketch by {far:.3g} mm"
        except Exception as exc:
            return reason(exc)
        finally:
            s.UndoToMark(mark, "ReShape probe")
            s.DeleteUndoMark(mark, "ReShape probe")
    return ""


def parts_of(names, loop_of):
    """Two parts of a group of dimensions, between two loops where it has several."""
    ways = [n for n in range(1, len(names)) if loop_of.get(names[n]) != loop_of.get(names[n - 1])]
    at = min(ways, key=lambda n: abs(2 * n - len(names)), default=len(names) // 2)
    return [names[:at], names[at:]]


def follows(part, sketch, frame, loops, made, budget_s, loop_of=None, whole=()):
    """The dimensions that do not drive the sketch as they should, and why. ``loop_of``: the number
    of the loop of each; of the loops ``whole``, which can have others, all are at fault or none."""
    t0, before, bad = time.time(), shapes_of(sketch, frame, loops), {}
    loop_of = loop_of or {}
    lengths = [math.dist(q["start"], q["end"]) for row in before for q in row if "end" in q]
    lengths += [q["radius"] for row in before for q in row if "radius" in q]
    short = min((x for x in lengths if x > RELATED), default=1e3)
    groups = [sorted(made, key=lambda name: loop_of.get(name, 0))] if made else []
    while groups:
        names = groups.pop()
        if time.time() - t0 > budget_s:
            bad.update(dict.fromkeys(names, "there was no time to find out whether it is at fault"))
            continue
        why = probe(part, sketch, frame, loops, made, names, before, short)
        its = {loop_of.get(name) for name in names}
        if why and (len(names) == 1 or (len(its) == 1 and its <= set(whole))):
            bad.update(dict.fromkeys(names, why))
        elif why:
            groups += parts_of(names, loop_of)
    return bad


def define(part, sketch, loops, prefix, budget_s=20.0):
    """Relations and dimensions of a drawn sketch, those that hold (see the module text): the sketch
    and an account of it. ``loops`` in the coordinates of ``frame_of(sketch)``."""
    s, t0, name = the_session(), time.time(), sketch.Name
    out = {"dimensions": {}, "relations": 0, "left_out": {}, "refused": [], "passes": 0}
    frame = frame_of(sketch)
    before, strict = shapes_of(sketch, frame, loops), False
    arcs = {k for k, loop in plain(loops) if any(s["kind"] == "arc" for s in loop)}
    by_corners = set()  # the loops whose dimensions begin with their corners
    for _ in range(5):
        out["passes"] += 1
        mark, why = s.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "ReShape sketch"), ""
        try:
            sketch.Activate(NXOpen.Sketch.ViewReorient.FalseValue)
            curves, freedom = curves_of(sketch, loops), Freedom(loops)
            relations = Relations(sketch, frame, loops, curves, freedom)
            sizes = Dimensions(part, sketch, frame, loops, curves, freedom, prefix, strict,
                               out["left_out"])
            sizes.corners(by_corners)
            sizes.centres(relations.centres, by_corners)
            sizes.radii(relations.rounds)
            sizes.lines()
            sizes.centres(relations.centres)
            sizes.points()
            sizes.corners()
            sketch.Update()
            state, free = sketch_state(sketch)
            leave(sketch)
            far = moved(before, shapes_of(sketch, frame, loops))
            if state in (4, 5):
                why = "the sketch is defined twice"
            elif far > STILL:
                why = f"the relations move the sketch by {far:.3g} mm"
            else:
                bad = follows(part, sketch, frame, loops, sizes.made,
                              max(budget_s - (time.time() - t0), 0.25 * budget_s),
                              sizes.loop_of, arcs - by_corners)
                if not bad:
                    s.DeleteUndoMark(mark, "ReShape sketch")
                    out.update(dimensions={k: v for k, (v, _) in sizes.made.items()},
                               relations=relations.made, free=freedom.left, free_curves=free,
                               refused=relations.refused + sizes.refused)
                    break
                other = {sizes.loop_of.get(name) for name in bad} & (arcs - by_corners)
                by_corners |= other
                out["left_out"].update(
                    {n: why for n, why in bad.items() if sizes.loop_of.get(n) not in other})
        except Exception as exc:
            why = reason(exc)
        s.UndoToMark(mark, "ReShape sketch")
        s.DeleteUndoMark(mark, "ReShape sketch")
        sketch = next(k for k in part.Sketches if k.Name.upper() == name.upper())
        if why:
            out["refused"] = [why]
            if strict:
                break
            strict = True
    out["seconds"] = round(time.time() - t0, 2)
    return sketch, out


def make_sketch(part, plane, loops, name, face=None):
    """The profile as a sketch called ``<name>_Sketch``: (sketch, account). The curves come first;
    what ``define`` adds must leave them where they are."""
    sketch = new_sketch(part, plane, f"{name}_Sketch", face)
    frame = frame_of(sketch)
    loops = seen_from(loops, plane, frame)
    draw(part, sketch, frame, loops)
    sketch.Update()
    leave(sketch)
    return define(part, sketch, loops, name)
