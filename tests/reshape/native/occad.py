"""A second CAD system for tests, made of OpenCascade: a plate with a hole and a slot, driven by
formulas, with a file format of its own (JSON). It answers every question of
``reshape.native.workpart.Session``, so that the whole service runs without NX, and it can be told
to misbehave. ``cold_job`` writes what a finished Mode 3 job leaves behind."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface, GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TopAbs import TopAbs_COMPOUND, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shell, TopoDS_Solid
from toycad import Refused, cylinder, plane

from reshape.kernel import BRepDistance, ShapeHandle, read_step, write_brep, write_step
from reshape.kernel.facepoints import solid_points

FORMULAS = {"L": "60", "W": "40", "H": "20", "Dh": "10", "X": "L/3", "Y": "20", "n": "1"}
KEYS = {name: f"E{k}" for k, name in enumerate(FORMULAS)}
FEATURES = [("F0", "PROFILE", "SKETCH", (), ("L", "W")), ("F1", "BODY", "EXTRUDE", ("F0",), ("H",)),
            ("F2", "HOLE", "SIMPLE HOLE", ("F1",), ("Dh", "X", "Y"))]  # fmt: skip
NEW = {"formulas": FORMULAS, "lean": [0.0, 0.0, 1.0], "patches": [], "units": "mm",
       "components": [], "at": [0.0, 0.0, 0.0]}  # fmt: skip
CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))


def values(formulas):
    out = {}
    for _ in formulas:
        for name, text in formulas.items():
            try:
                out[name] = float(eval(str(text), {"__builtins__": {}}, out))  # noqa: S307
            except NameError:
                continue
    return out


def whole(shape):
    """The shape as the kernel layer holds it; of a compound the only solid in it."""
    found = TopExp_Explorer(shape, TopAbs_SOLID)
    if shape.ShapeType() == TopAbs_COMPOUND and found.More():
        shape = found.Current()
    return ShapeHandle.from_shape(shape, "test")


def on_surface(surface, outward):
    """The foot on a free surface; ``outward``: a direction that its normal agrees with."""
    search = GeomAPI_ProjectPointOnSurf()
    search.Init(surface, *surface.Bounds(), 1e-9)

    def foot(p):
        search.Perform(gp_Pnt(*map(float, p)))
        q, (u, v) = search.NearestPoint(), search.LowerDistanceParameters()
        a, b, on = gp_Vec(), gp_Vec(), gp_Pnt()
        surface.D1(u, v, on, a, b)
        n = np.cross([a.X(), a.Y(), a.Z()], [b.X(), b.Y(), b.Z()])
        n /= np.linalg.norm(n) * math.copysign(1.0, float(n @ outward))
        return np.array([q.X(), q.Y(), q.Z()]), n

    return foot


def model(part):
    """(the solid, for each face its feature and foot) in the order of the solid's faces."""
    v, d = values(part["formulas"]), np.array(part["lean"], float)
    d, at = d / np.linalg.norm(d), np.array(part["at"], float)
    if min(v["L"], v["W"], v["H"], v["Dh"]) <= 0.0 or not 0.5 * v["Dh"] < v["X"] < v["L"]:
        raise Refused("BODY can then not be built")
    wire = BRepBuilderAPI_MakePolygon()
    for x, y in CORNERS:
        wire.Add(gp_Pnt(*(at + [x * v["L"], y * v["W"], 0.0]).tolist()))
    wire.Close()
    top = next((p for p in part["patches"]), None)
    up = (v["H"] + (10.0 if top else 0.0)) * d
    body = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(), gp_Vec(*up.tolist()))
    shape = body.Shape()
    if top:
        sheet = read_step(Path(part["folder"]) / top["file"]).handle
        above = BRepPrimAPI_MakePrism(sheet.shape, gp_Vec(0.0, 0.0, 60.0)).Shape()
        shape = BRepAlgoAPI_Cut(shape, above).Shape()
    c = at + [v["X"], v["Y"], 0.0]
    drill = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*(c - [0, 0, 50.0]).tolist()), gp_Dir(0, 0, 1)),
                                     0.5 * v["Dh"], 200.0).Shape()  # fmt: skip
    solid = whole(BRepAlgoAPI_Cut(shape, drill).Shape())
    y, x = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    feet = {
        "x0": ("F1", plane(at, -np.cross(y, d))), "y0": ("F1", plane(at, -np.cross(d, x))),
        "x1": ("F1", plane(at + [v["L"], 0, 0], np.cross(y, d))),
        "y1": ("F1", plane(at + [0, v["W"], 0], np.cross(d, x))),
        "bottom": ("F1", plane(at, [0, 0, -1.0])),
        "top": ("F1", plane(at + v["H"] * d, [0, 0, 1.0])),
        "hole": ("F2", cylinder(c, [0, 0, 1.0], 0.5 * v["Dh"], -1.0)),
    }  # fmt: skip
    if top:
        surface = BRep_Tool.Surface(sheet.index.face(sheet.index.faces[0]))
        feet["top"] = (top["name"], on_surface(surface, np.array([0.0, 0.0, 1.0])))
    got, order = solid_points(solid, 20, least=4), []
    for k in range(len(solid.index.faces)):  # which face is which: its points say so
        some = got.points[got.faces == k][:4]
        order.append(min(feet, key=lambda n, some=some: max(
            float(np.linalg.norm(feet[n][1](p)[0] - p)) for p in some)))  # fmt: skip
    if sorted(order) != sorted(feet):
        raise Refused("the plate can then not be built")
    return solid, {name: feet[name] for name in order}


class Plate:
    """The session on a private copy of a part file. ``faults``: a function (question, session)
    that is called before every question and may raise, end the session or change the part."""

    def __init__(self, source, folder, faults=None):
        self.source, self.folder = Path(source), Path(folder)
        self.faults, self.alive, self.asked = faults or (lambda what, session: None), False, []
        self.part, self.fail_undo = None, False
        self.deaf = ""  # a number whose changes do nothing

    def __enter__(self):
        self.restart()
        return self

    def __exit__(self, *_):
        self.alive = False

    def _ask(self, what):
        self.asked.append(what)
        self.faults(what, self)
        if not self.alive:
            raise RuntimeError("the CAD system is gone")

    def restart(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.alive, self.part = True, None

    # -- the part --
    def open(self):
        self.part = {**json.loads(self.source.read_text()), "folder": str(self.folder)}
        for p in self.part["patches"]:  # they travel in the file
            (self.folder / p["file"]).write_text(p["step"])
        self.points, self.of, self.groups, self.watch = np.zeros((0, 3)), [], [], []
        self._ask("open")
        self.solid, self.feet_on = model(self.part)
        return {"drift": self.part.get("drift", ""), "errors": self.part.get("errors", []),
                "components": self.part["components"], "solids": 1, "sheets": 0}  # fmt: skip

    def close(self):
        self._ask("close")
        self.part = None

    def history(self):
        self._ask("history")
        f, v = self.part["formulas"], values(self.part["formulas"])
        users = {k: [r[0] for r in FEATURES if k in r[4]] for k in f}
        locked = self.part.get("locked", [])
        numbers = [{"key": KEYS[k], "name": k, "formula": str(t), "value": v[k], "kind": "Number",
                    "unit": "" if k == "n" else "MilliMeter", "owner": "", "used_by": users[k],
                    "locked": k in locked,
                    "inputs": [KEYS[o] for o in f if o != k and o in str(t)]}
                   for k, t in f.items()]  # fmt: skip
        rows = [*FEATURES]
        for p in self.part["patches"]:
            rows += [(p["name"] + "_I", "sheet", "STEP", (), ()),
                     (p["name"], p["name"], "REPLACE_FACE", ("F1",), ())]  # fmt: skip
        body = {"direction": self.part["lean"], "free": True, "tapered": True}
        features = [{"key": key, "id": f"{kind}({at})", "kind": kind, "name": name, "at": at,
                     "parents": list(parents), "children": [r[0] for r in rows if key in r[3]],
                     "expressions": [KEYS[k] for k in own],
                     "definition": body if key == "F1" else {}}
                    for at, (key, name, kind, parents, own) in enumerate(rows)]  # fmt: skip
        if self.part.get("no_history"):
            features, numbers = features[1:2], []
            features[0].update(kind="BODY", parents=[], definition={}, expressions=[])
        return {"schema": "reshape.native_history", "version": 1, "system": "plate",
                "units": self.part["units"], "features": features, "expressions": numbers,
                "sketches": [], "bodies": []}  # fmt: skip

    def faces(self):
        return [{"key": k, "feature": f, "features": [f]} for k, (f, _) in self.feet_on.items()]

    # -- places --
    def bind(self, rows):
        self._ask("bind")
        out, keys = [], list(self.feet_on)
        for row in np.frombuffer(rows, float).reshape(-1, 6):
            p, n = row[:3], row[3:]
            got = [(foot(p), k) for k, (_, foot) in enumerate(self.feet_on.values())]
            far = [float(np.linalg.norm(q - p)) + 0.02 * (1.0 - float(m @ n)) for (q, m), _ in got]
            (q, m), k = got[int(np.argmin(far))]
            out.append([k, float(np.linalg.norm(q - p)), float(m @ n)])
        return {"keys": keys, "rows": np.array(out, float).tobytes()}

    def anchors(self, points, of, groups, values=()):
        self._ask("anchors")
        self.points = np.frombuffer(points, float).reshape(-1, 3)
        self.of, self.groups, self.watch = list(of), [list(g) for g in groups], list(values)
        return {"rows": self._feet(self.feet_on), "values": self._watched(self.part)}

    def _watched(self, part):
        v = values(part["formulas"])
        return {k: v[k] for k in self.watch}

    def _feet(self, faces):
        out = np.full((len(self.points), 6), np.nan)
        for k, (p, g) in enumerate(zip(self.points, self.of, strict=True)):
            near = [faces[key][1](p) for key in self.groups[g] if key in faces]
            if near:
                foot, n = min(near, key=lambda fn, p=p: np.linalg.norm(fn[0] - p))
                out[k] = [*foot, *n]
        return out.tobytes()

    def trial(self, edits, keep=False):
        self._ask("trial")
        part = json.loads(json.dumps(self.part))
        try:
            for e in edits:
                if e["kind"] == "value" and e["name"] == self.deaf:
                    continue
                if e["kind"] == "value":
                    float(part["formulas"][e["name"]])  # only a plain number may be changed
                    part["formulas"][e["name"]] = e["text"]
                elif e["kind"] == "direction":
                    part["lean"] = list(e["direction"])
                elif e["kind"] == "patch":
                    if e["at"][0]["normal"][2] < 0.9:
                        raise Refused("only the top can be replaced")
                    text = (self.folder / e["file"]).read_text()
                    part["patches"].append({"name": e["name"], "file": e["file"], "step": text})
                else:
                    raise Refused(f"there is no {e['kind']}")
            solid, faces = model(part)
        except (Refused, ValueError) as exc:
            return {"ok": False, "errors": [str(exc)], "kept": False, "restored": True}
        same = list(faces) == list(self.feet_on)
        out = {"ok": True, "errors": [], "kept": keep, "restored": not self.fail_undo or keep,
               "rows": self._feet(faces), "values": self._watched(part), "same_faces": same,
               "solids": 1, "sheets": 0}  # fmt: skip
        if keep or self.fail_undo:
            self.part, self.solid, self.feet_on = part, solid, faces
        return out

    def sample(self, n, least=2, seed=0):
        self._ask("sample")
        got = solid_points(self.solid, n, least=least, seed=1000 + seed)
        return {"keys": list(self.feet_on), "bare": 0,
                "rows": np.column_stack([got.faces, got.points]).astype(float).tobytes()}

    def distances(self, points):
        self._ask("distances")
        p = np.frombuffer(points, float).reshape(-1, 3)
        return BRepDistance(self.solid).distance(p).distance.astype(float).tobytes()

    # -- the end --
    def check(self):
        return {"solids": 1, "sheets": 0, "errors": [], "mass": {}, "faults": [], "remarks": [],
                "not_checked": []}  # fmt: skip

    def hand(self, path):
        (self.folder / Path(path).name).write_bytes(Path(path).read_bytes())
        return Path(path).name

    def save_as(self, name):
        self._ask("save_as")
        (out := self.folder / f"{name}.plate").write_text(json.dumps(self.part))
        return out

    def write_step(self, name):
        write_step(self.solid, out := self.folder / name)
        return out


# ---- the files of a finished Mode 3 job ----------------------------------------------------
def warped_top(height, by):
    """A sheet over the plate at ``height`` that rises by ``by`` in the middle."""
    n, grid = 13, None
    grid = TColgp_Array2OfPnt(1, n, 1, n)
    for i, x in enumerate(np.linspace(-15.0, 75.0, n), 1):
        for j, y in enumerate(np.linspace(-15.0, 55.0, n), 1):
            z = height + by * math.sin(math.pi * x / 60.0) * math.sin(math.pi * y / 40.0)
            grid.SetValue(i, j, gp_Pnt(float(x), float(y), float(z)))
    s = Geom_BSplineSurface.DownCast(GeomAPI_PointsToBSplineSurface(grid, 3, 8).Surface())
    return whole(BRepBuilderAPI_MakeFace(s, 1e-7).Face())


def in_order(solid, order):
    build, shell, out = BRep_Builder(), TopoDS_Shell(), TopoDS_Solid()
    build.MakeShell(shell)
    for k in order:
        build.Add(shell, solid.index.face(solid.index.faces[k]))
    shell.Closed(True)
    build.MakeSolid(out)
    build.Add(out, shell)
    return whole(out)


def part_file(path, **changes):
    path.write_text(json.dumps({**json.loads(json.dumps(NEW)), **changes}))
    return path


def cold_job(folder, formulas=None, lean=None, warp=0.0):
    """(the job folder, the hot STEP, the node file) of a plate whose cold shape has other numbers,
    another direction or a warped top."""
    folder.mkdir(parents=True, exist_ok=True)
    cold = {**json.loads(json.dumps(NEW)), "folder": str(folder)}
    cold["formulas"].update(formulas or {})
    cold["lean"] = lean or cold["lean"]
    if warp:
        height = values(cold["formulas"])["H"]
        write_step(warped_top(height, warp), folder / "top.step")
        cold["patches"] = [{"name": "TOP", "file": "top.step"}]
    hot, hot_feet = model({**NEW, "folder": str(folder)})
    solid, feet = model(cold)
    if list(feet) != list(hot_feet):  # Mode 3 keeps the order of the faces
        solid = in_order(solid, [list(feet).index(name) for name in hot_feet])
        feet = {name: feet[name] for name in hot_feet}
    (out := folder / "job" / "outputs").mkdir(parents=True, exist_ok=True)
    write_step(hot, step := folder / "hot.step")
    write_step(solid, out / "result.step")
    write_brep(solid, out / "result.brep")
    on = solid_points(hot, 600, least=30, seed=5)
    names = list(feet)
    with open(nodes := folder / "nodes.csv", "w", newline="") as fh:
        fh.write("# units: mm\n# direction: hot_to_cold\n")
        rows = csv.writer(fh)
        rows.writerow(["node", "x", "y", "z", "ux", "uy", "uz"])
        for k, (p, f) in enumerate(zip(on.points, on.faces, strict=True)):
            u = feet[names[f]][1](p)[0] - p
            rows.writerow([k + 1, *(f"{c:.9f}" for c in p), *(f"{c:.9f}" for c in u)])

    def about(path):
        return {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size}  # fmt: skip

    report = {"mode": "mode3", "status": "success", "inputs": [about(step), about(nodes)],
              "configuration": {"values": {"semantics": "unknown", "direction": "hot_to_cold"}},
              "sections": {"roundtrip": {"sha256": about(out / "result.step")["sha256"]}},
              "issues": []}  # fmt: skip
    (folder / "job" / "report.json").write_text(json.dumps(report))
    return folder / "job", step, nodes
