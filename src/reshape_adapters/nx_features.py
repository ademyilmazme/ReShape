"""Siemens NX: a ReShape feature history as native, editable NX features, verified.

``reshape.api.parametric_history`` turns the ReShape solid (STEP) into an ordered history
(``feature_history.json``): a base (extrude or revolve of a sketch, or an imported body), then
fillets, holes and circular patterns. ``build_nx_features`` writes an NX Open Python journal
with the history embedded and runs it in batch (``run_journal.exe``):

- **sketch** (``SketchInPlaceBuilder`` on a plane through the history's sketch frame; lines,
  three-point arcs and circles, coincident constraints inferred) + **Extrude** or **Revolve**;
- **imported body**: the defeatured solid imported from STEP, the features added to it;
- **Edge Blend** per fillet radius, its edges found on the NX body by geometry (the edge whose
  end points and closest point to the recorded mid point lie within the tolerance);
- **hole**: a circle sketch on a plane across the hole axis + **Extrude** with boolean
  subtract (the Hole feature would need a placement face; the extrude keeps diameter and
  depth as editable expressions);
- **Pattern Feature** (circular) of the seed hole's extrude about the pattern axis.

The journal saves the ``.prt``, exports the final body to STEP and writes a JSON record
(features with NX names and types, bodies, volume, area). ``verified`` only when the NX body,
read back from its STEP, is one solid within the tolerance of the ReShape history solid and of
the input solid (two-sided sampled distance) and its volume within ``VOLUME_REL_LIMIT`` of
the history solid's.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .nx import find_run_journal
from .process import run_tree

VOLUME_REL_LIMIT = 1e-4
NX_MIN_MM = 0.01  # NX's modelling distance tolerance: shorter sketch curves cannot be built


def size_problem(history: dict[str, Any]) -> str:
    """Why NX cannot build the history at its size ("" when it can): a sketch curve or a
    feature dimension below ``NX_MIN_MM`` (NX then fails with "Missing section string")."""
    smallest: tuple[float, str] | None = None

    def see(value: float, what: str) -> None:
        nonlocal smallest
        if smallest is None or value < smallest[0]:
            smallest = (float(value), what)

    for f in history.get("features", []):
        for loop in (f.get("sketch") or {}).get("loops", []):
            for seg in loop:
                a, b = seg.get("start"), seg.get("end")
                if a is not None and b is not None and seg.get("kind") != "circle":
                    see(math.dist(a, b), f"a {seg.get('kind')} of the {f['kind']} sketch")
                if seg.get("radius") is not None:
                    see(seg["radius"], f"a radius of the {f['kind']} sketch")
        for key in ("distance", "diameter", "depth", "radius"):
            value = f.get("params", {}).get(key)
            if isinstance(value, int | float) and value > 0:
                see(value, f"the {f['kind']} {key}")
    if smallest is None or smallest[0] >= NX_MIN_MM:
        return ""
    return (f"{smallest[1]} is {smallest[0]:.3g} mm, below NX's modelling tolerance of "
            f"{NX_MIN_MM} mm: NX cannot build it (is the model in other units, e.g. an STL in "
            "metres? declare the unit factor)")  # fmt: skip


JOURNAL = r"""
# ReShape: feature history -> native NX features (NX Open Python journal, generated)
import json
import math
import sys
import traceback

import NXOpen
import NXOpen.Features
import NXOpen.GeometricUtilities
import NXOpen.UF

HISTORY = json.loads(__HISTORY__)
UPD = NXOpen.SmartObject.UpdateOption.WithinModeling
CREATE = NXOpen.GeometricUtilities.BooleanOperation.BooleanType.Create
SUBTRACT = NXOpen.GeometricUtilities.BooleanOperation.BooleanType.Subtract


def P(p):
    return NXOpen.Point3d(float(p[0]), float(p[1]), float(p[2]))


def V(v):
    return NXOpen.Vector3d(float(v[0]), float(v[1]), float(v[2]))


def num(x):
    # an expression value: float noise of the input (a float32 STL) removed, 4.99999988 -> 5
    x = float(x)
    r = round(x, 5)
    return "%.12g" % (r if abs(x - r) <= 1e-6 else x)


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def perp(a):
    k = min(range(3), key=lambda i: abs(a[i]))
    e = [0.0, 0.0, 0.0]
    e[k] = 1.0
    d = sum(e[i] * a[i] for i in range(3))
    x = [e[i] - d * a[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in x))
    return [c / n for c in x]


def to3(pl, uv):
    o, x = pl["origin"], pl["x_dir"]
    y = cross(pl["normal"], x)
    return [o[i] + uv[0] * x[i] + uv[1] * y[i] for i in range(3)]


def new_part(s, prt):
    try:
        return s.Parts.NewDisplay(prt, NXOpen.Part.Units.Millimeters)
    except Exception:
        fn = s.Parts.FileNew()
        fn.TemplateFileName = "model-plain-1-mm-template.prt"
        fn.UseBlankTemplate = False
        fn.ApplicationName = "ModelTemplate"
        fn.Units = NXOpen.Part.Units.Millimeters
        fn.NewFileName = prt
        fn.MasterFileName = ""
        fn.MakeDisplayedPart = True
        fn.Commit()
        fn.Destroy()
        return s.Parts.Work


def make_sketch(part, sk, name):
    pl = sk["plane"]
    o, x = pl["origin"], pl["x_dir"]
    y = cross(pl["normal"], x)
    plane = part.Planes.CreatePlane(P(o), V(pl["normal"]), UPD)
    b = part.Sketches.CreateSketchInPlaceBuilder2(NXOpen.Sketch.Null)
    b.PlaneReference = plane
    b.SketchOrigin = part.Points.CreatePoint(P(o))
    b.AxisReference = part.Directions.CreateDirection(P(o), V(x), UPD)
    sketch = b.Commit()
    b.Destroy()
    sketch.SetName(name)
    sketch.Activate(NXOpen.Sketch.ViewReorient.FalseValue)
    infer = NXOpen.Sketch.InferConstraintsOption.InferCoincidentConstraints
    for loop in sk["loops"]:
        for s in loop:
            if s["kind"] == "line":
                c = part.Curves.CreateLine(P(to3(pl, s["start"])), P(to3(pl, s["end"])))
            elif s["kind"] == "arc":
                c = part.Curves.CreateArc(P(to3(pl, s["start"])), P(to3(pl, s["mid"])),
                                          P(to3(pl, s["end"])), False)[0]
            else:
                c = part.Curves.CreateArc(P(to3(pl, s["center"])), V(x), V(y),
                                          float(s["radius"]), 0.0, 2.0 * math.pi)
            sketch.AddGeometry(c, infer)
    sketch.Update()
    sketch.Deactivate(NXOpen.Sketch.ViewReorient.FalseValue, NXOpen.Sketch.UpdateLevel.Model)
    return sketch


def section_of(part, sketch):
    sec = part.Sections.CreateSection(0.0095, 0.01, 0.5)
    sec.SetAllowedEntityTypes(NXOpen.Section.AllowTypes.OnlyCurves)
    rule = part.ScRuleFactory.CreateRuleCurveFeature([sketch.Feature])
    sec.AddToSection([rule], NXOpen.NXObject.Null, NXOpen.NXObject.Null, NXOpen.NXObject.Null,
                     NXOpen.Point3d(0.0, 0.0, 0.0), NXOpen.Section.Mode.Create, False)
    return sec


def extrude(part, sketch, origin, direction, start, end, boolean, target):
    b = part.Features.CreateExtrudeBuilder(NXOpen.Features.Feature.Null)
    b.Section = section_of(part, sketch)
    b.Direction = part.Directions.CreateDirection(P(origin), V(direction), UPD)
    b.Limits.StartExtend.Value.RightHandSide = num(start)
    b.Limits.EndExtend.Value.RightHandSide = num(end)
    b.BooleanOperation.Type = boolean
    if target is not None:
        b.BooleanOperation.SetTargetBodies([target])
    feat = b.CommitFeature()
    b.Destroy()
    return feat


def axis(part, point, direction):
    pt = part.Points.CreatePoint(P(point))
    return part.Axes.CreateAxis(pt, part.Directions.CreateDirection(P(point), V(direction), UPD),
                                UPD)


def revolve(part, sketch, p):
    b = part.Features.CreateRevolveBuilder(NXOpen.Features.Feature.Null)
    b.Section = section_of(part, sketch)
    b.Axis = axis(part, p["axis_point"], p["axis_direction"])
    b.Limits.StartExtend.Value.RightHandSide = "0"
    b.Limits.EndExtend.Value.RightHandSide = num(p["angle_deg"])
    b.BooleanOperation.Type = CREATE
    feat = b.CommitFeature()
    b.Destroy()
    return feat


def import_step(s, part, path):
    before = set(b.Tag for b in part.Bodies)
    try:
        imp = s.DexManager.CreateStep242Importer()
        imp.ImportTo = NXOpen.Step242Importer.ImportToOption.WorkPart
    except Exception:
        imp = s.DexManager.CreateStep214Importer()
    imp.InputFile = path
    imp.ObjectTypes.Solids = True
    imp.FileOpenFlag = False
    imp.ProcessHoldFlag = True
    imp.Commit()
    imp.Destroy()
    new = [b for b in part.Bodies if b.Tag not in before and b.IsSolidBody]
    if len(new) != 1:
        raise RuntimeError("STEP import gave %d solid bodies" % len(new))
    return new[0]


def find_edges(body, edges, tol):
    uf = NXOpen.UF.UFSession.GetUFSession()
    found = []
    for e in edges:
        best = None
        for edge in body.GetEdges():
            v1, v2 = edge.GetVertices()
            a = [v1.X, v1.Y, v1.Z]
            b = [v2.X, v2.Y, v2.Z]
            if e.get("closed"):  # a full circle: its seam vertex may lie anywhere
                ends = 0.0 if dist(a, b) <= tol else 1e300
            else:
                d1 = max(dist(a, e["start"]), dist(b, e["end"]))
                d2 = max(dist(a, e["end"]), dist(b, e["start"]))
                ends = min(d1, d2)
            if ends > tol:
                continue
            d = max(dist(closest(uf, edge, q), q) for q in [e["mid"]] + e.get("points", []))
            if d <= tol and (best is None or d + ends < best[0]):
                best = (d + ends, edge)
        if best is None:
            raise RuntimeError("edge through %s not found" % [round(c, 3) for c in e["mid"]])
        found.append(best[1])
    return found


def closest(uf, edge, p):
    # the point of the edge closest to p (UF curve evaluator)
    ev = uf.Eval.Initialize2(edge.Tag)
    try:
        res = uf.Eval.EvaluateClosestPoint(ev, [float(c) for c in p])
    finally:
        free = getattr(uf.Eval, "Free", None)
        if free is not None:
            free(ev)
    if isinstance(res, tuple) and len(res) == 2 and not isinstance(res[0], float):
        res = res[1]
    elif isinstance(res, tuple) and len(res) == 2:
        res = res[1]
    q = list(res)
    if len(q) != 3:
        raise RuntimeError("unexpected EvaluateClosestPoint result %r" % (res,))
    return q


def dist(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def blend(part, body, p, tol):
    edges = find_edges(body, p["edges"], tol)
    b = part.Features.CreateEdgeBlendBuilder(NXOpen.Features.Feature.Null)
    sc = part.ScCollectors.CreateCollector()
    sc.ReplaceRules([part.ScRuleFactory.CreateRuleEdgeDumb(edges)], False)
    b.AddChainset(sc, num(p["radius"]))
    feat = b.CommitFeature()
    b.Destroy()
    return feat


def hole(part, body, p, name):
    d = p["direction"]
    m = float(p["margin"])
    start = [p["entry"][i] - m * d[i] for i in range(3)]
    length = float(p["depth"]) + m + (m if p["through"] else 0.0)
    x = perp(d)
    sk = {"plane": {"origin": start, "normal": d, "x_dir": x},
          "loops": [[{"kind": "circle", "center": [0.0, 0.0], "radius": 0.5 * p["diameter"]}]]}
    sketch = make_sketch(part, sk, name)
    return extrude(part, sketch, start, d, 0.0, length, SUBTRACT, body)


def pattern(part, seed, p):
    b = part.Features.CreatePatternFeatureBuilder(NXOpen.Features.Feature.Null)
    b.FeatureList.Add([seed])
    svc = b.PatternService
    svc.PatternType = NXOpen.GeometricUtilities.PatternDefinition.PatternEnum.Circular
    cd = svc.CircularDefinition
    cd.RotationAxis = axis(part, p["axis_point"], p["axis_direction"])
    sp = cd.AngularSpacing
    sp.SpaceType = NXOpen.GeometricUtilities.PatternSpacing.SpacingType.Offset
    sp.NCopies.RightHandSide = str(int(p["count"]))
    sp.PitchAngle.RightHandSide = num(p["angle_step_deg"])
    feat = b.CommitFeature()
    b.Destroy()
    return feat


def describe(feat):
    out = {"nx_type": None, "nx_name": None}
    try:
        out["nx_type"] = feat.FeatureType
    except Exception:
        pass
    try:
        out["nx_name"] = feat.GetFeatureName()
    except Exception:
        out["nx_name"] = feat.JournalIdentifier
    return out


def solid_bodies(part):
    return [b for b in part.Bodies if b.IsSolidBody]


def export_step(s, prt, path):
    sc = s.DexManager.CreateStepCreator()
    sc.ExportAs = NXOpen.StepCreator.ExportAsOption.Ap214
    sc.ExportFrom = NXOpen.StepCreator.ExportFromOption.ExistingPart
    sc.InputFile = prt
    sc.ObjectTypes.Solids = True
    sc.OutputFile = path
    sc.FileSaveFlag = False
    sc.LayerMask = "1-256"
    sc.ProcessHoldFlag = True
    sc.Commit()
    sc.Destroy()


def main(prt, out, step_out, base_dir):
    s = NXOpen.Session.GetSession()
    rec = {"prt": prt, "features": [], "errors": []}
    tol = float(HISTORY.get("edge_tolerance_mm", 0.01))
    try:
        part = new_part(s, prt)
        body = None
        made = {}
        for f in HISTORY["features"]:
            k, p, name = f["kind"], f["params"], "RESHAPE_" + f["id"]
            try:
                if k == "extrude":
                    sketch = make_sketch(part, f["sketch"], name + "_SKETCH")
                    feat = extrude(part, sketch, f["sketch"]["plane"]["origin"], p["direction"],
                                   0.0, p["distance"], CREATE, None)
                    body = feat.GetBodies()[0]
                elif k == "revolve":
                    sketch = make_sketch(part, f["sketch"], name + "_SKETCH")
                    feat = revolve(part, sketch, p)
                    body = feat.GetBodies()[0]
                elif k == "imported_body":
                    import os
                    body = import_step(s, part, os.path.join(base_dir, p["file"]))
                    feat = None
                elif k == "fillet":
                    feat = blend(part, body, p, tol)
                elif k == "pocket":
                    sketch = make_sketch(part, f["sketch"], name + "_SKETCH")
                    pl = f["sketch"]["plane"]
                    feat = extrude(part, sketch, pl["origin"], pl["normal"], 0.0,
                                   float(p["depth"]) + float(p["margin"]), SUBTRACT, body)
                elif k == "hole":
                    feat = hole(part, body, p, name + "_SKETCH")
                elif k == "pattern_circular":
                    feat = pattern(part, made[p["seed"]], p)
                else:
                    raise RuntimeError("unknown feature kind %s" % k)
                if feat is not None:
                    feat.SetName(name)
                    made[f["id"]] = feat
                rec["features"].append(dict(id=f["id"], kind=k, built=True,
                                            **(describe(feat) if feat is not None else
                                               {"nx_type": "IMPORTED_BODY", "nx_name": None})))
            except Exception as exc:
                rec["features"].append({"id": f["id"], "kind": k, "built": False})
                rec["errors"].append("%s %s: %s: %s" % (f["id"], k, type(exc).__name__, exc))
                rec["traceback"] = traceback.format_exc()[-2000:]
                break
        bodies = solid_bodies(part)
        rec["n_solid_bodies"] = len(bodies)
        units = [part.UnitCollection.FindObject(n) for n in
                 ("SquareMilliMeter", "CubicMilliMeter", "Kilogram", "MilliMeter", "Newton")]
        if bodies:
            mp = part.MeasureManager.NewMassProperties(units, 0.999, bodies)
            rec["volume_mm3"] = mp.Volume
            rec["area_mm2"] = mp.Area
            rec["n_faces"] = sum(len(b.GetFaces()) for b in bodies)
        rec["n_features_in_tree"] = len(list(part.Features))
        part.Save(NXOpen.BasePart.SaveComponents.TrueValue,
                  NXOpen.BasePart.CloseAfterSave.FalseValue)
        rec["saved"] = True
        try:
            export_step(s, prt, step_out)
            rec["step"] = step_out
        except Exception as exc:
            rec["errors"].append("STEP export: %s: %s" % (type(exc).__name__, exc))
    except Exception as exc:
        rec["errors"].append("%s: %s" % (type(exc).__name__, exc))
        rec["traceback"] = traceback.format_exc()[-2000:]
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:5])
"""


def journal_text(history: dict[str, Any], edge_tol_mm: float) -> str:
    """The NX journal with ``history`` embedded (a self-contained script)."""
    h = dict(history)
    h["edge_tolerance_mm"] = edge_tol_mm
    return JOURNAL.replace("__HISTORY__", repr(json.dumps(h)))


@dataclass(frozen=True, slots=True)
class NxFeatureExport:
    available: bool
    prt: Path | None
    history: dict[str, Any] = field(default_factory=dict)
    record: dict[str, Any] = field(default_factory=dict)
    verified: bool | None = None  # None: not checked (NX missing or nothing built)
    checks: dict[str, Any] = field(default_factory=dict)
    journal: Path | None = None


def build_nx_features(
    step: str | os.PathLike[str],
    prt: str | os.PathLike[str],
    *,
    feature_graph: str | os.PathLike[str] | None = None,
    tolerance: str = "coarse",  # reshape.api.DEFAULT_TIER
    run_journal: Path | None = None,
    timeout_s: float = 300.0,
) -> NxFeatureExport:
    """History of the ReShape solid ``step`` built as native NX features in ``prt``, verified.

    Next to ``prt`` are written: ``<stem>_feature_history.json`` (and the STEP files it
    refers to), the journal ``<stem>_features.py`` (re-runnable in NX), the NX body as
    ``<stem>_nx.step`` and the record ``<stem>_nx_record.json``."""
    from reshape.api import compare_step_solids, parametric_history

    step, prt = Path(step).resolve(), Path(prt).resolve()
    prt.parent.mkdir(parents=True, exist_ok=True)
    work = prt.parent / f"{prt.stem}_history"
    hist = parametric_history(
        step, feature_graph=feature_graph, tolerance=tolerance, output_dir=work
    )
    hd = hist.to_dict()
    tol = float(hd["verification"]["tolerance_mm"])
    journal = prt.with_name(f"{prt.stem}_features.py")
    journal.write_text(journal_text(hd, max(1e-3, 2 * tol)), encoding="utf-8")
    exe = run_journal or find_run_journal()
    if exe is None:
        return NxFeatureExport(
            False, None, hd, {"error": "NX run_journal.exe not found"}, journal=journal
        )
    if why := size_problem(hd):
        return NxFeatureExport(True, None, hd, {"error": why}, journal=journal)
    if prt.exists():
        prt.unlink()
    nx_step = prt.with_name(f"{prt.stem}_nx.step")
    if nx_step.exists():
        nx_step.unlink()
    with tempfile.TemporaryDirectory(prefix="reshape_nxf_") as tmp:
        out = Path(tmp) / "record.json"
        cmd = [str(exe), str(journal), "-args", str(prt), str(out), str(nx_step), str(work)]
        try:
            p = run_tree(cmd, timeout_s)
        except subprocess.TimeoutExpired:
            return NxFeatureExport(
                True,
                None,
                hd,
                {"error": f"NX did not finish within {timeout_s:.0f} s"},
                journal=journal,
            )
        if not out.is_file():
            return NxFeatureExport(
                True,
                None,
                hd,
                {
                    "error": "the journal wrote no result",
                    "stdout": p.stdout[-1500:],
                    "returncode": p.returncode,
                },
                journal=journal,
            )
        record = json.loads(out.read_text(encoding="utf-8"))
        shutil.copyfile(out, prt.with_name(f"{prt.stem}_nx_record.json"))
    ok, checks = verify_features(
        record, hd, nx_step, step, work / hd["files"]["solid"], tol, compare_step_solids
    )
    return NxFeatureExport(True, prt if prt.is_file() else None, hd, record, ok, checks, journal)


def verify_features(
    record, history, nx_step: Path, input_step: Path, history_step: Path, tol: float, compare
) -> tuple[bool | None, dict[str, Any]]:
    """Every feature built; one NX solid; its STEP within ``tol`` of the history solid and of the
    input solid (two-sided); volume within ``VOLUME_REL_LIMIT`` of the history solid."""
    built = [f for f in record.get("features", []) if f.get("built")]
    checks: dict[str, Any] = {
        "features_built": len(built),
        "features_in_history": len(history["features"]),
        "errors": record.get("errors", []),
    }
    if not built or not nx_step.is_file():
        checks["reason"] = "nothing built" if not built else "no STEP exported from NX"
        return (None if not built else False), checks
    vs_hist = compare(nx_step, history_step)
    vs_input = compare(nx_step, input_step)
    checks.update(
        n_solid_bodies=record.get("n_solid_bodies"),
        vs_history=vs_hist,
        vs_input=vs_input,
        tolerance_mm=tol,
        volume_rel_limit=VOLUME_REL_LIMIT,
    )
    ok = (
        len(built) == len(history["features"])
        and not record.get("errors")
        and record.get("n_solid_bodies") == 1
        and vs_hist.get("n_solids") == 1
        and vs_hist["distance_mm"] <= tol
        and vs_input["distance_mm"] <= tol
        and vs_hist["volume_rel_diff"] <= VOLUME_REL_LIMIT
    )
    if not ok:
        checks["reason"] = "the NX body does not match the ReShape solid within the limits"
    return ok, checks


__all__ = [
    "JOURNAL",
    "NX_MIN_MM",
    "NxFeatureExport",
    "VOLUME_REL_LIMIT",
    "build_nx_features",
    "journal_text",
    "size_problem",
    "verify_features",
]
