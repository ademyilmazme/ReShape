"""The finished part measured inside NX against what ReShape says the solid is.

NX accepts bodies that are wrong: a wing whose wall has no area, a fillet that arrived as the rest
of its torus. ``ValidateBody`` called both valid. So the body is compared with numbers and points of
ReShape's own solid. Nothing is written into the part. Measured in NX 2506 and relied on:

- ``AskMinimumDist3`` from a point to a solid body is signed: negative means that the point lies in
  the material. Its amount is the distance; a negative value is no error code.
- For the body as a whole the answer can be a local minimum, too large by up to 0.04 mm on right
  parts with spline faces (3 mm and more on wrong ones). Asked face by face it is right. No
  distance is ever too small. So a point is asked again, face by face, where the body says more
  than ``REFINE``.
- ``AskPointContainment`` of a face: 1 inside, 2 outside, 3 on its boundary within the edge's
  tolerance: such a point may lie off the face, only 1 counts.
- ``GetResults`` of Examine Geometry: n > 0 findings, -1 ran and found nothing, -2 nothing of that
  kind was selected, -3 skipped.
- ``AskMassProps3d`` can be wrong about a body that is right, with an error estimate of 3e-6: a
  groove of 246 mm2 on a bent shaft counted 0.05 mm2. NX's own triangulation of the body
  (``PutSolidInStlFile``) had the right volume, so it is asked where the integral disagrees.
"""

import math
import os
import struct
import time

import NXOpen
import NXOpen.GeometricAnalysis
import NXOpen.UF

from .session import reason, sheet_bodies, solid_bodies, the_session, uf

ZERO = [0.0, 0.0, 0.0]
REFINE = 1e-4  # mm
CHECKS = ("ObjectTiny", "ObjectMisaligned", "BodyDataStructures", "BodyConsistency",
          "BodyFaceIntersections", "BodySheetBoundaries", "FaceSmoothness", "FaceSelfIntersection",
          "FaceSpikesCuts", "EdgeSmoothness", "EdgeTolerances")
#: a finding is a fault of the body; the others are remarks ("EdgeSmoothness" counts sharp edges)
FAULTS = ("BodyDataStructures", "BodyConsistency", "BodyFaceIntersections", "BodySheetBoundaries",
          "FaceSelfIntersection")
REMARKS = ("ObjectTiny", "ObjectMisaligned", "FaceSmoothness", "FaceSpikesCuts", "EdgeTolerances")
RESOLVED = 5e-3  # an integral less certain than this, relatively, decides nothing
LIMITS = {
    "point_mm": 0.01,  # NX's modelling tolerance: closer than this is the same
    "accept_mm": 0.10,  # the accuracy ReShape works to: further off is wrong
    "volume_rel": 2e-4,  # and what NX and ReShape say their integrals are uncertain by
    "area_rel": 2e-4,
    "resolved_rel": RESOLVED,
    "zero_area": 1e-9,  # of a face, as a share of its perimeter squared
}
#: from worst to best
VERDICTS = ("wrong", "open", "near", "same")


# ---- distances -----------------------------------------------------------------------------
def box_gap(p, box):
    return math.sqrt(sum(max(box[i] - p[i], 0.0, p[i] - box[i + 3]) ** 2 for i in range(3)))


class Probe:
    """Distances of points to bodies (see the module text)."""

    def __init__(self, bodies):
        self.ask = uf().Modeling.AskMinimumDist3
        self.bodies = [b.Tag for b in bodies]
        box = uf().ModlGeneral.AskBoundingBox
        self.faces = [(f.Tag, box(f.Tag)) for b in bodies for f in b.GetFaces()]
        self.asked_again = 0

    def distance(self, p):
        """(distance, what NX said for the whole body)."""
        whole = min((self.ask(2, 0, b, 0, p, 0, ZERO)[0] for b in self.bodies), key=abs)
        best = abs(whole)
        if best <= REFINE:
            return best, whole
        self.asked_again += 1
        for gap, tag in sorted((box_gap(p, box), tag) for tag, box in self.faces):
            if gap >= best or best <= 1e-9:
                break
            best = min(best, abs(self.ask(2, 0, tag, 0, p, 1, p)[0]))
        return best, whole


def points_to_body(bodies, points, limit_mm, budget_s):
    """Distances of ``points`` to the bodies. Their order matters: the first ones are measured
    first, and when ``budget_s`` is spent the rest is left out (``measured`` of ``n``)."""
    t, probe = time.time(), Probe(bodies)
    worst, at, over, done, total, apart = 0.0, None, 0, 0, 0.0, 0.0
    for p in points:
        d, whole = probe.distance(p)
        done += 1
        total += d
        over += d > limit_mm
        apart = max(apart, abs(whole) - d)
        if d > worst:
            worst, at = d, [round(c, 4) for c in p]
        if done % 64 == 0 and time.time() - t > budget_s:
            break
    return {"n": len(points), "measured": done, "max_mm": worst,
            "mean_mm": total / max(done, 1), "over_limit": over, "limit_mm": limit_mm, "at": at,
            "asked_again": probe.asked_again, "body_and_faces_apart_mm": apart,
            "seconds": round(time.time() - t, 2)}


def read_points(path):
    """A text file with one point per line."""
    with open(path) as fh:
        return [[float(v) for v in line.split()] for line in fh if line.strip()]


def write_points(path, rows):
    with open(path, "w") as fh:
        fh.writelines(f"{k} {x:.9f} {y:.9f} {z:.9f}\n" for k, x, y, z in rows)


def along_edges(face, parts=(0.25, 0.5, 0.75)):
    """Points on the edges of a face."""
    ask, out = uf().Modeling, []
    for e in face.GetEdges():
        for t in parts:
            try:
                out.append(ask.AskCurveProps(e.Tag, t)[0])
            except NXOpen.NXException:
                pass
    return out


def sample_faces(bodies, total=1500, least=2, most=200, budget_s=20.0):
    """Points strictly inside the faces of NX's own bodies, more on larger faces: rows (face, x,
    y, z), and the faces on which none was found: of those, points on the edges."""
    t, ask = time.time(), uf().Modeling
    faces = [f for b in bodies for f in b.GetFaces()]
    areas = [a for a, _ in face_areas(faces)]
    whole, rows, bare = sum(areas) or 1.0, [], []
    for k, f in enumerate(faces):
        want, got = min(most, max(least, round(total * areas[k] / whole))), 0
        try:
            u0, u1, v0, v1 = ask.AskFaceUvMinmax(f.Tag)
            for i in range(1, 40 * want):  # a sequence that covers a square evenly
                x, y = (0.5 + i * 0.7548776662) % 1.0, (0.5 + i * 0.5698402910) % 1.0
                q = ask.AskFaceProps(f.Tag, [u0 + x * (u1 - u0), v0 + y * (v1 - v0)])[0]
                if ask.AskPointContainment(q, f.Tag) == 1:
                    rows.append([k, q[0], q[1], q[2]])
                    got += 1
                    if got == want:
                        break
        except NXOpen.NXException:
            pass
        if not got:
            bare.append(k)
            rows += [[k, *q] for q in along_edges(f)]
        if time.time() - t > budget_s:
            break
    return rows, bare


# ---- numbers of the body -------------------------------------------------------------------
def mass(bodies, accuracy=None, budget_s=6.0):
    """Volume (mm3) and area (mm2) with NX's own estimates of their errors, at more and more
    accuracy until little is left open or the time is spent. A step costs up to ten times the one
    before it: a small turbine blade took 0.3, 4, 15 and 53 s for 2.6, 0.2, 0.03 and 0.002 %. Eight
    times ``budget_s`` where it is still too vague to decide anything (``RESOLVED``).
    ``accuracy``: this one only."""
    tags, out, t = [b.Tag for b in bodies], {}, time.time()
    for one in (accuracy,) if accuracy else (0.99, 0.999, 0.9999, 0.99999):
        begun = time.time()
        try:
            p, e = uf().Modeling.AskMassProps3d(tags, len(tags), 1, 3, 1.0, 1, [one] + [0.0] * 10)
        except NXOpen.NXException as exc:  # "Bodies have zero total mass"
            return out or {"error": reason(exc)}
        out = {"volume": 1e3 * p[1], "area": 1e2 * p[0], "volume_error": abs(1e3 * e[1]),
               "area_error": abs(1e2 * e[0]), "accuracy": one}
        left = max(out[k + "_error"] / max(abs(out[k]), 1e-12) for k in ("volume", "area"))
        now = time.time()
        limit = budget_s if left <= 0.8 * RESOLVED else 8.0 * budget_s
        if left <= 2e-5 or now - t + 10.0 * (now - begun) > limit:
            break
    return out


def triangulated(body, tolerance_mm):
    """(volume, area) of NX's own triangulation of ``body``."""
    u, name = uf(), os.path.abspath("nx_mesh.stl")
    handle = u.Std.OpenBinaryStlFile(name, False, "body")
    try:
        u.Std.PutSolidInStlFile(handle, 0, body.Tag, 0.0, 0.0, tolerance_mm)
    finally:
        u.Std.CloseStlFile(handle)
    with open(name, "rb") as fh:
        data = fh.read()[84:]
    os.remove(name)
    volume = area = sx = sy = sz = 0.0
    ox, oy, oz = struct.unpack_from("<3f", data, 12)
    for ax, ay, az, bx, by, bz, cx, cy, cz in struct.iter_unpack("<12x9f2x", data):
        ux, uy, uz, vx, vy, vz = bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az
        x, y, z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        area += math.sqrt(x * x + y * y + z * z)
        volume += (ax - ox) * x + (ay - oy) * y + (az - oz) * z
        sx, sy, sz = sx + x, sy + y, sz + z
    if math.sqrt(sx * sx + sy * sy + sz * sz) > 1e-3 * area:
        raise ValueError("NX's triangulation of the body is not closed")
    return volume / 6.0, area / 2.0


def mesh_mass(bodies, tolerance_mm, budget_s=30.0):
    """Volume and area from NX's own triangulation, at two tolerances: the triangles miss in
    proportion to them, so the two say where it goes, and how much is open."""
    t, got = time.time(), []
    for one in (4.0 * tolerance_mm, tolerance_mm):
        parts = [triangulated(b, one) for b in bodies]
        got.append((one, sum(p[0] for p in parts), sum(p[1] for p in parts)))
        if 5.0 * (time.time() - t) > budget_s:
            break
    (coarse, *a), (fine, *b) = got[0], got[-1]
    if coarse == fine:
        return {"volume": b[0], "area": b[1], "volume_error": fine * b[1],
                "area_error": 0.01 * b[1]}
    third = [(y - x) / 3.0 for x, y in zip(a, b, strict=True)]
    return {"volume": b[0] + third[0], "area": b[1] + third[1], "volume_error": abs(third[0]),
            "area_error": abs(third[1])}


def face_areas(faces, accuracy=0.99):
    """(area, perimeter) of every face; creates nothing in the part."""
    radius, out = NXOpen.Measurement.AlternateFace.Radius, []
    for f in faces:
        try:
            q = the_session().Measurement.GetFaceProperties([f], accuracy, radius, True)
            out.append((q[0], q[1]))
        except NXOpen.NXException:
            out.append((0.0, 0.0))
    return out


def edge_tolerance(bodies):
    """The largest tolerance of an edge."""
    ask = uf().Modeling.AskEdgeTolerance
    return max((ask(e.Tag) for b in bodies for e in b.GetEdges()), default=0.0)


def examine(part, bodies, distance_mm=0.01, angle_deg=0.5, most_faces=3000):
    """NX's own checks: Examine Geometry on bodies, faces and edges, and ``ValidateBody``. The
    criteria are set here: without that every edge of a ring was called tolerant."""
    check = NXOpen.GeometricAnalysis.ExamineGeometry.Check
    faces = [f for b in bodies for f in b.GetFaces()]
    eg = part.AnalysisManager.CreateExamineGeometryObject()
    try:
        eg.SetAllChecks()
        eg.CheckCriteriaDistance, eg.CheckCriteriaAngle = distance_mm, angle_deg
        eg.ObjectsToExamine.Add(list(bodies))
        if len(faces) <= most_faces:
            eg.ObjectsToExamine.Add(faces)
            eg.ObjectsToExamine.Add([e for b in bodies for e in b.GetEdges()])
        eg.Examine()
        codes = dict(zip(CHECKS, eg.GetResults(), strict=False))
        found = {c: len(eg.GetFailedObjects(getattr(check, c))) for c in CHECKS if codes[c] > 0}
    finally:
        eg.Destroy()
    return {"faults": {c: n for c, n in found.items() if c in FAULTS},
            "remarks": {c: n for c, n in found.items() if c in REMARKS},
            "not_run": [c for c in CHECKS if codes[c] in (0, -2, -3)],
            "invalid_bodies": sum(uf().Modeling.ValidateBody(1, [b.Tag]) != 1 for b in bodies)}


# ---- the verdict ---------------------------------------------------------------------------
def measure(part, reference, points, edge_points, limits=None, budget_s=20.0):
    """Every measure of ``part`` and the ``verdict``:

    - ``wrong``: it is not the solid, or NX finds a fault in it (``reasons``);
    - ``open``: nothing speaks against it, but something could not be decided (``undecided``);
    - ``near``: the solid within ``accept_mm``, but not everywhere within ``point_mm``;
    - ``same``: the solid within ``point_mm``.

    ``reference``: the numbers of ReShape's solid (``solids``, ``volume``, ``area``, each integral
    with the error its two accuracies leave open; ``tolerance_mm``, how far its edges may lie from
    its faces, and ``edge_length``), or the numbers of an NX body, which then hold the ``accuracy``
    they were computed at; ``points``: on its faces; ``edge_points``: along its edges."""
    lim, t0 = dict(LIMITS, **(limits or {})), time.time()
    bodies, sheets, why, undecided, near = solid_bodies(part), sheet_bodies(part), [], [], []
    faces = [f for b in bodies for f in b.GetFaces()]
    r = {"verdict": "wrong", "reasons": why, "undecided": undecided, "near": near, "remarks": [],
         "solids": len(bodies), "sheets": len(sheets), "faces": len(faces), "limits": lim}
    if len(bodies) != reference["solids"]:
        why.append(f"{len(bodies)} solid bodies instead of {reference['solids']}")
    if sheets:
        why.append(f"{len(sheets)} open (sheet) bodies")
    if not bodies:
        return r

    def step(key, work, *args):
        t = time.time()
        try:
            r[key] = work(*args)
        except Exception as exc:  # one measure that fails must not hide the others
            r[key] = {"error": reason(exc)}
            undecided.append("{}: {}".format(key.replace("_", " "), reason(exc)))
        r[key]["seconds"] = round(time.time() - t, 2)
        return r[key]

    empty = [i for i, (a, p) in enumerate(face_areas(faces))
             if a <= lim["zero_area"] * max(p * p, 1e-12)]
    r["faces_without_area"] = len(empty)
    if empty:
        why.append(f"{len(empty)} faces without area")
    own = min(reference.get("tolerance_mm", 0.0), lim["accept_mm"])  # its edges off its faces
    r["edge_tolerance_mm"] = edge_tolerance(bodies)
    m = step("mass", mass, bodies, reference.get("accuracy"))
    if "volume" not in m and "error" in m:
        why.append("NX finds no volume: {}".format(m["error"]))
    # a skin of NX's tolerance over all faces, and a strip along all edges as wide as they are vague
    vague = {"volume": lim["point_mm"] * m.get("area", 0.0), "area": reference.get("edge_length",
             0.0) * (lim["point_mm"] + own + min(r["edge_tolerance_mm"], lim["accept_mm"]))}
    def triangles_agree(key, want, allowed):
        """NX's triangulation of this body has the value that its integral does not have."""
        if "accuracy" in reference:  # NX's own number is what is looked for
            return False
        if "mesh" not in r:
            try:
                r["mesh"] = mesh_mass(bodies, lim["point_mm"])
            except Exception as exc:  # it needs a licence of its own; the finding then stands
                r["mesh"] = {"error": reason(exc)}
        mesh = r["mesh"]
        return (key in mesh and mesh[key + "_error"] <= lim["resolved_rel"] * abs(want)
                and abs(mesh[key] - want) <= allowed + mesh[key + "_error"])

    for key, unit in (("volume", "mm3"), ("area", "mm2")):
        want = reference.get(key)
        if want is None or key not in m:
            continue
        unsure = m[key + "_error"] + abs(reference.get(key + "_error", 0.0))
        if "accuracy" in reference:  # the same computation again
            unsure = 0.0
        off = abs(m[key] - want)
        m[key + "_rel_diff"], m[key + "_unsure_rel"] = off / abs(want), unsure / abs(want)
        what = f"the {key} is {m[key]:.7g} {unit} instead of {want:.7g}"
        allowed = max(lim[key + "_rel"] * abs(want), vague[key]) + unsure
        if off > allowed:
            if triangles_agree(key, want, allowed):
                near.append(f"NX computes the {key} of this body wrongly, {m[key]:.7g} {unit}: "
                            f"its own triangles have {r['mesh'][key]:.7g}, the solid {want:.7g}")
            else:
                why.append(what)
        elif off > lim[key + "_rel"] * abs(want) + unsure:
            near.append(what)
        elif unsure > lim["resolved_rel"] * abs(want):
            undecided.append(f"the {key} is known only to {100.0 * unsure / abs(want):.2g} %")
    x = step("nx_checks", examine, part, bodies)
    if x.get("faults"):
        why.append("NX finds " + ", ".join(f"{c} ({n})" for c, n in x["faults"].items()))
    if x.get("invalid_bodies"):
        why.append("NX calls the body invalid")
    r["remarks"] += [f"{c} ({n})" for c, n in x.get("remarks", {}).items()]
    for key, pts, same in (("points", points, lim["point_mm"]),
                           ("edge_points", edge_points, lim["point_mm"] + own)):
        what = key.replace("_", " ")
        d = step(key, points_to_body, bodies, pts, same, budget_s)
        far, apart = d.get("max_mm", 0.0), d.get("body_and_faces_apart_mm", 0.0)
        if far > max(same, lim["accept_mm"]):
            why.append(f"{what} of the solid are off the NX body by up to {far:.4g} mm")
        elif far > same:
            near.append(f"{d['over_limit']} of {d['measured']} {what} of the solid are off the NX "
                        f"body by up to {far:.3g} mm (at {d['at']})")
        if apart > lim["accept_mm"]:
            why.append(f"NX's distances to the body and to its faces differ by {apart:.4g} mm: the "
                       "faces do not bound the body as they should")
        if d.get("measured", 0) < min(d.get("n", 0), 200):
            undecided.append(f"only {d.get('measured', 0)} of {d.get('n', 0)} {what} measured")
    r["verdict"] = "wrong" if why else "open" if undecided else "near" if near else "same"
    r["seconds"] = round(time.time() - t0, 2)
    return r


def better(a, b):
    """The measured body ``a`` is a better result than ``b``."""
    def rank(m):
        far = [m.get(k, {}).get("max_mm", 1e9) for k in ("points", "edge_points")]
        return VERDICTS.index(m["verdict"]), -max(far)
    return rank(a) > rank(b)


# ---- features and their expressions --------------------------------------------------------
def feature_errors(part):
    """Messages of features that are in error or suppressed."""
    out = []
    for f in part.Features:
        try:
            out += [f"{f.JournalIdentifier}: {m}" for m in f.GetFeatureErrorMessages()]
            if f.Suppressed:
                out.append(f"{f.JournalIdentifier} is suppressed")
        except NXOpen.NXException as exc:
            out.append(f"{f.JournalIdentifier}: {reason(exc)}")
    return out


def driving_expressions(part):
    """The numbers of the features that carry a value of their own (no formula, not measured,
    not one of a pattern's copies, which cannot be edited)."""
    out, seen = [], set()
    for f in part.Features:
        for e in f.GetExpressions():
            if e.Tag in seen or e.Type != "Number" or e.IsMeasurementExpression or not e.IsVisible:
                continue
            seen.add(e.Tag)
            try:
                float(e.RightHandSide)
            except ValueError:
                continue
            out.append((f, e))
    return out


def edit_test(part, budget_s=40.0):
    """Is the part really editable? Every driving number is changed by 1 % (at least 0.02), the part
    updated, and the change undone. ``ok``: the updates went through and the part is what it was
    before. The caller closes the part without saving."""
    s, t0 = the_session(), time.time()

    def state():
        b = solid_bodies(part)
        return (len(list(part.Features)), len(b), sum(len(x.GetFaces()) for x in b),
                mass(b).get("volume", 0.0))

    before, rows = state(), []
    todo = driving_expressions(part)
    for f, e in todo:
        name, value, rhs = e.Name, e.Value, e.RightHandSide
        unit = e.Units.Name if e.Units is not None else ""
        delta = max(0.02, 0.01 * abs(value))
        if not unit and value == round(value):  # a number of copies
            delta = -1.0 if value > 2 else 1.0
        elif "egree" in unit and value + delta > 360.0:
            delta = -delta
        row = {"expression": name, "feature": f.JournalIdentifier, "value": value, "change": delta}
        mark = s.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "ReShape edit test")
        try:
            s.UpdateManager.ClearErrorList()
            e.RightHandSide = f"{value + delta:.12g}"
            n = s.UpdateManager.DoUpdate(mark)
            bad = feature_errors(part)
            after = state()
            row["volume_change"] = after[3] - before[3]
            if n or bad or after[1] != before[1]:
                row["error"] = "; ".join(bad) or f"{n} update errors, {after[1]} bodies"
        except NXOpen.NXException as exc:
            row["error"] = reason(exc)
        finally:
            s.UndoToMark(mark, "ReShape edit test")
            s.DeleteUndoMark(mark, "ReShape edit test")
        back = [x for x in part.Expressions if x.Name == name]
        if not back or back[0].RightHandSide != rhs:
            row["error"] = "the change could not be undone"
        rows.append(row)
        if time.time() - t0 > budget_s:
            break
    after = state()
    same = after[:3] == before[:3] and abs(after[3] - before[3]) <= 1e-9 * abs(before[3])
    failed = [q for q in rows if "error" in q]
    moved = sum(abs(q.get("volume_change", 0.0)) > 1e-9 * abs(before[3]) for q in rows)
    return {"ok": bool(rows) and same and not failed and moved > 0, "restored": same,
            "expressions": len(todo), "edited": len(rows), "changed_the_volume": moved,
            "failed": failed[:10], "edits": rows, "seconds": round(time.time() - t0, 2)}
