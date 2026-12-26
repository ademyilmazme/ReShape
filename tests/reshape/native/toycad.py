"""A tiny parametric CAD system for tests: a six-hole flange whose faces are planes, cylinders and
a rounded rim, driven by formulas (report 43, section 28). It answers the questions of
``reshape.native.bench.Session`` without any CAD kernel; feet are computed exactly."""

import math

import numpy as np

AXIS = np.array([0.0, 0.0, 1.0])


def plane(origin, normal):
    o, n = np.asarray(origin, float), np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    return lambda p: (p - np.dot(p - o, n) * n, n)


def cylinder(center, axis, radius, outward=1.0):
    c, e = np.asarray(center, float), np.asarray(axis, float)
    e = e / np.linalg.norm(e)

    def foot(p):
        on = c + np.dot(p - c, e) * e
        d = p - on
        n = d / np.linalg.norm(d)
        return on + radius * n, outward * n

    return foot


class Refused(Exception):
    pass


FORMULAS = {"Ro": "60", "e": "14", "Rb": "Ro-e", "T": "12", "H": "25", "Dhub": "60",
            "Dbore": "40", "Dh": "9", "n": "6", "Phase": "0"}  # fmt: skip
UNITS = {"n": "", "Phase": "Degrees"}
KEYS = {name: f"E{k}" for k, name in enumerate(FORMULAS)}
FEATURES = [("F0", "PROFILE", "SKETCH", (), ("Ro", "T", "H", "Dhub", "Dbore")),
            ("F1", "BLANK", "REVOLVE", ("F0",), ()),
            ("F2", "BOLT", "SKETCH", ("F1",), ("Rb",)),
            ("F3", "HOLES", "HOLE", ("F1", "F2"), ("Dh", "n", "Phase"))]  # fmt: skip


class Flange:
    """The session. ``extra``: a function (name, foot, normal) -> foot, to disturb faces."""

    def __init__(self, formulas=None):
        self.formulas = dict(FORMULAS, **(formulas or {}))
        self.kept, self.asked, self.log = [], 0, []
        self.points, self.of, self.groups, self.watch = np.zeros((0, 3)), [], [], []

    # -- the model --
    def values(self, formulas):
        out, names = {}, dict(formulas)
        for _ in range(len(names)):
            for name, text in names.items():
                try:
                    out[name] = float(eval(text, {"__builtins__": {}}, out))  # noqa: S307
                except NameError:
                    continue
        return out

    def faces(self, v):
        ro, rb, t, h, hub, bore = (v[k] for k in ("Ro", "Rb", "T", "H", "Dhub", "Dbore"))
        if not 0 < bore < hub < 2 * ro or not 0 < t < h or v["Dh"] <= 0:
            raise Refused("BLANK can then not be built")
        if rb - 0.5 * v["Dh"] <= 0.5 * hub or rb + 0.5 * v["Dh"] >= ro:
            raise Refused("HOLES can then not be built")
        out = {"R0": ("F1", plane([0, 0, 0], -AXIS)), "R1": ("F1", cylinder([0, 0, 0], AXIS, ro)),
               "R2": ("F1", plane([0, 0, t], AXIS)),
               "R3": ("F1", cylinder([0, 0, 0], AXIS, 0.5 * hub)),
               "R4": ("F1", plane([0, 0, h], AXIS)),
               "R5": ("F1", cylinder([0, 0, 0], AXIS, 0.5 * bore, -1.0))}  # fmt: skip
        n = round(v["n"])
        for k in range(n):
            a = 2 * math.pi * k / n + math.radians(v["Phase"])
            out[f"H{n}{k}"] = ("F3", cylinder([rb * math.cos(a), rb * math.sin(a), 0], AXIS,
                                              0.5 * v["Dh"], -1.0))  # fmt: skip
        return out

    def history(self):
        v = self.values(self.formulas)
        users = {k: [f[0] for f in FEATURES if k in f[4]] for k in self.formulas}
        numbers = [{"key": KEYS[k], "name": k, "formula": text, "value": v[k], "kind": "Number",
                    "unit": UNITS.get(k, "MilliMeter"), "owner": "", "used_by": users[k],
                    "inputs": [KEYS[o] for o in FORMULAS if o != k and o in text]}
                   for k, text in self.formulas.items()]  # fmt: skip
        features = [{"key": key, "id": f"{kind}({at})", "kind": kind, "name": name, "at": at,
                     "parents": list(parents),
                     "children": [f[0] for f in FEATURES if key in f[3]],
                     "expressions": [KEYS[k] for k in own]}
                    for at, (key, name, kind, parents, own) in enumerate(FEATURES)]  # fmt: skip
        return {"schema": "reshape.native_history", "version": 1, "system": "toy", "units": "mm",
                "features": features, "expressions": numbers, "sketches": [], "bodies": []}

    def face_list(self):
        return [{"key": k, "feature": f} for k, (f, _) in
                self.faces(self.values(self.formulas)).items()]  # fmt: skip

    # -- the session --
    def anchors(self, points, of, groups, values=()):
        self.points = np.frombuffer(points, float).reshape(-1, 3)
        self.of, self.groups, self.watch = list(of), [list(g) for g in groups], list(values)
        faces = self.faces(self.values(self.formulas))
        return {"rows": self.feet(faces), "values": self.watched(self.formulas)}

    def watched(self, formulas):
        v = self.values(formulas)
        return {k: v[k] for k in self.watch}

    def feet(self, faces):
        out = np.full((len(self.points), 6), np.nan)
        for k, (p, g) in enumerate(zip(self.points, self.of, strict=True)):
            near = [faces[key][1](p) for key in self.groups[g] if key in faces]
            if near:
                foot, n = min(near, key=lambda fn, p=p: np.linalg.norm(fn[0] - p))
                out[k] = [*foot, *n]
        return out.tobytes()

    def trial(self, edits, keep=False):
        self.asked += 1
        self.log.append([dict(e) for e in edits])
        formulas = dict(self.formulas)
        try:
            for e in edits:
                float(formulas[e["name"]])  # only a plain number may be changed
                formulas[e["name"]] = e["text"]
            was, faces = self.faces(self.values(self.formulas)), self.faces(self.values(formulas))
        except (Refused, ValueError) as exc:
            return {"ok": False, "errors": [str(exc)], "kept": False, "restored": True}
        if keep:
            self.formulas = formulas
            self.kept.append(list(edits))
        return {"ok": True, "errors": [], "kept": keep, "restored": True, "rows": self.feet(faces),
                "values": self.watched(formulas), "same_faces": sorted(was) == sorted(faces),
                "solids": 1, "sheets": 0}  # fmt: skip


def on_faces(flange, per_face=24, seed=0):
    """(points, normals, number of the face) on the faces of a flange, away from their rims."""
    v = flange.values(flange.formulas)
    rng, rows = np.random.default_rng(seed), []
    for k, (key, (_, foot)) in enumerate(flange.faces(v).items()):
        for a, z, s in rng.random((per_face, 3)):
            t, r = 2 * math.pi * a, 0.5 * v["Dbore"] + 1 + s * 8
            p = np.array([r * math.cos(t), r * math.sin(t), z * v["T"]])
            if key == "R2":
                p = np.array([(v["Ro"] - 2 * s) * math.cos(t), (v["Ro"] - 2 * s) * math.sin(t), 0])
            if key.startswith("H"):
                c = flange.faces(v)[key][1](np.array([0.0, 0.0, 0.0]))[0]
                p = c * (1 + 0.5 * v["Dh"] / np.linalg.norm(c)) + [math.cos(t), math.sin(t), z * 9]
            foot_p, n = foot(p)
            rows.append([*foot_p, *n, k])
    out = np.array(rows)
    return out[:, :3], out[:, 3:6], out[:, 6].astype(int)
