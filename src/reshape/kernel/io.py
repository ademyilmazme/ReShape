"""STEP, BREP and BinTools input/output (architecture 05 section 2 rules 7 and 8).

- STEP is read into **millimetres** (``xstep.cascade.unit = MM``); the unit the file was
  written in is recorded. STEP is written in mm as **AP242** (``write.step.schema =
  AP242DIS``, the AP242 managed-model-based 3D engineering schema) and falls back to
  AP214 (``AP214IS``) if the writer rejects AP242; the schema actually used is returned.
  What the kernel's writer would write wrongly is brought into a form it writes rightly first
  (``stepfile.writable``: the same geometry).
- Missing, empty, garbage and shape-less files raise ``InputError`` with an ``INPUT.*`` code;
  no function returns an empty shape silently.
- Shapes cross process boundaries as BinTools bytes without triangulation.
- Located sub-shapes (assemblies) are flattened so faces carry identity locations.

OpenCascade keeps unit and schema in process-wide statics; they are set on every call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from OCC.Core.BinTools import BinTools_FormatVersion_CURRENT, bintools
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepTools import breptools
from OCC.Core.IFSelect import (
    IFSelect_RetDone,
    IFSelect_RetError,
    IFSelect_RetFail,
    IFSelect_RetStop,
    IFSelect_RetVoid,
)
from OCC.Core.Interface import Interface_Static
from OCC.Core.Resource import Resource_DataMapOfAsciiStringAsciiString
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCC.Core.TCollection import TCollection_AsciiString
from OCC.Core.TColStd import TColStd_SequenceOfAsciiString
from OCC.Core.TopAbs import TopAbs_COMPOUND, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Iterator, TopoDS_Shape
from OCC.Core.TopTools import TopTools_FormatVersion_CURRENT

from ..core.errors import InputError, KernelError
from ..core.files import FileRecord, file_record, sha256_file
from ..core.issues import Issue, Severity
from .guard import check_done, check_status, occ_guard, quiet_occ
from .shapes import ShapeHandle
from .stepfile import writable

__all__ = [
    "bodies",
    "export_bodies",
    "StepImport",
    "StepWriteInfo",
    "flatten_locations",
    "read_brep",
    "read_step",
    "shape_from_bytes",
    "shape_to_bytes",
    "sha256_file",
    "write_brep",
    "write_step",
]

_STATUS_NAMES = {
    IFSelect_RetVoid: "RetVoid (nothing to do or unrecognised content)",
    IFSelect_RetDone: "RetDone",
    IFSelect_RetError: "RetError",
    IFSelect_RetFail: "RetFail",
    IFSelect_RetStop: "RetStop",
}

#: Length units named by the STEP reader, in millimetres.
_UNIT_TO_MM = {
    "micrometre": 1e-3,
    "millimetre": 1.0,
    "centimetre": 10.0,
    "metre": 1000.0,
    "kilometre": 1e6,
    "inch": 25.4,
    "foot": 304.8,
    "mile": 1_609_344.0,
}


@dataclass(frozen=True, slots=True)
class StepImport:
    """Result of ``read_step``."""

    handle: ShapeHandle
    source: FileRecord
    source_unit: str  # length unit written in the file ("millimetre", "inch", ...; "unknown")
    source_unit_to_mm: float | None  # the factor OCC applied; None if the unit is unknown
    n_roots: int
    flattened_locations: bool
    issues: tuple[Issue, ...]


@dataclass(frozen=True, slots=True)
class StepWriteInfo:
    name: str
    schema: str  # "AP242DIS" or the AP214 fallback "AP214IS"
    sha256: str
    size_bytes: int


def _has_located_faces(shape: TopoDS_Shape) -> bool:
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        if not ex.Current().Location().IsIdentity():
            return True
        ex.Next()
    return False


def _flatten(shape: TopoDS_Shape) -> TopoDS_Shape:
    """Bake the location of ``shape`` and of its compound children into the geometry."""
    if shape.ShapeType() == TopAbs_COMPOUND:
        comp, builder = TopoDS_Compound(), BRep_Builder()
        builder.MakeCompound(comp)
        it = TopoDS_Iterator(shape.Located(TopLoc_Location()))
        children = []
        while it.More():
            children.append(it.Value())
            it.Next()
        for child in children:
            builder.Add(comp, _flatten(child))
        inner: TopoDS_Shape = comp
    else:
        inner = shape.Located(TopLoc_Location())
    location = shape.Location()
    if location.IsIdentity():
        return inner
    moved = BRepBuilderAPI_Transform(inner, location.Transformation(), True)
    check_done(moved, "flatten_locations")
    return moved.Shape()


def flatten_locations(shape: TopoDS_Shape) -> tuple[TopoDS_Shape, bool]:
    """Return ``(shape, changed)`` with all face locations baked into geometry (05 rule 7).

    The shape is returned unchanged (and ``changed`` is ``False``) when no face is located.
    """
    with occ_guard("flatten_locations"):
        if not _has_located_faces(shape):
            return shape, False
        return _flatten(shape), True


def _source_unit(reader: STEPControl_Reader) -> tuple[str, float | None]:
    lengths = TColStd_SequenceOfAsciiString()
    angles = TColStd_SequenceOfAsciiString()
    solid_angles = TColStd_SequenceOfAsciiString()
    reader.FileUnits(lengths, angles, solid_angles)
    if lengths.Length() < 1:
        return "unknown", None
    name = lengths.Value(1).ToCString().strip().lower()
    return name, _UNIT_TO_MM.get(name)


def read_step(path: str | Path, *, stage: str = "import", repair_solids: bool = True) -> StepImport:
    """Read a STEP file into millimetres and wrap it in a ``ShapeHandle``.

    The kernel's repair takes a shell that is not closed out of its solid and makes solids of the
    other shells of it, the walls of its cavities too. Without ``repair_solids`` every solid has
    the shells that the file gives it; faces, edges and tolerances are the same.

    Raises ``InputError`` (``INPUT.FILE_NOT_FOUND``, ``INPUT.EMPTY_FILE``,
    ``INPUT.STEP_READ_FAILED``, ``INPUT.NO_SHAPE``) and never returns an empty shape.
    """
    p = Path(path)
    record = file_record(p, stage=stage)
    try:
        with occ_guard("step_read", stage=stage), quiet_occ():
            reader = STEPControl_Reader()
            Interface_Static.SetCVal("xstep.cascade.unit", "MM")
            status = reader.ReadFile(str(p))
            check_status(status, (IFSelect_RetDone,), "step_read", names=_STATUS_NAMES, stage=stage)
            unit, unit_mm = _source_unit(reader)
            if not repair_solids:
                asked = Resource_DataMapOfAsciiStringAsciiString()
                asked.Bind(TCollection_AsciiString("FixShape.FixShellOrientationMode"),
                           TCollection_AsciiString("0"))  # fmt: skip
                reader.SetShapeFixParameters(asked)
            n_roots = int(reader.TransferRoots())
            shape = reader.OneShape() if reader.NbShapes() > 0 else TopoDS_Shape()
    except KernelError as exc:
        raise InputError.create(
            "INPUT.STEP_READ_FAILED",
            f"cannot read STEP file {p.name!r}: {exc.issue.message}",
            stage=stage,
        ) from exc
    if shape.IsNull():
        raise InputError.create(
            "INPUT.NO_SHAPE", f"STEP file {p.name!r} contains no transferable shape", stage=stage
        )
    shape, flattened = flatten_locations(shape)
    handle = ShapeHandle.from_shape(shape, f"step:{record.sha256}")
    if not handle.index.faces:
        raise InputError.create(
            "INPUT.NO_SHAPE", f"STEP file {p.name!r} contains no faces", stage=stage
        )
    issues: tuple[Issue, ...] = ()
    if unit != "unknown" and unit_mm != 1.0:
        issues = (
            Issue(
                code="INPUT.STEP_UNIT_CONVERTED",
                severity=Severity.INFO,
                stage=stage,
                message=f"STEP file is in {unit}; lengths were converted to mm",
                measured=unit_mm,
            ),
        )
    return StepImport(handle, record, unit, unit_mm, n_roots, flattened, issues)


def write_step(shape: ShapeHandle | TopoDS_Shape, path: str | Path) -> StepWriteInfo:
    """Write ``shape`` as STEP in mm: AP242 if the writer supports it, else AP214."""
    p = Path(path)
    raw = shape.shape if isinstance(shape, ShapeHandle) else shape
    p.parent.mkdir(parents=True, exist_ok=True)
    with occ_guard("step_write"), quiet_occ():
        writer = STEPControl_Writer()  # initialises the interface statics
        schema = "AP242DIS" if Interface_Static.SetCVal("write.step.schema", "AP242DIS") else ""
        if not schema:
            Interface_Static.SetCVal("write.step.schema", "AP214IS")
            schema = "AP214IS"
        Interface_Static.SetCVal("write.step.unit", "MM")
        # declared precision = the greatest entity tolerance of the shape, not the average (the
        # default): with the average the reader (ShapeFix) adds zero-length edges next to short
        # edges of closed B-spline faces (VS3 gap b); the file then covers every tolerance
        Interface_Static.SetIVal("write.precision.mode", 1)
        check_status(
            writer.Transfer(writable(raw), STEPControl_AsIs),
            (IFSelect_RetDone,),
            "step_write",
            names=_STATUS_NAMES,
        )
        check_status(writer.Write(str(p)), (IFSelect_RetDone,), "step_write", names=_STATUS_NAMES)
    if not p.is_file() or p.stat().st_size == 0:
        raise InputError.create("INPUT.WRITE_FAILED", f"STEP file {p.name!r} was not written")
    return StepWriteInfo(p.name, schema, sha256_file(p), p.stat().st_size)


def read_brep(path: str | Path, *, stage: str = "import") -> ShapeHandle:
    """Read an OpenCascade BREP text file."""
    p = Path(path)
    record = file_record(p, stage=stage)
    shape = TopoDS_Shape()
    try:
        with occ_guard("brep_read", stage=stage), quiet_occ():
            ok = breptools.Read(shape, str(p), BRep_Builder())
    except KernelError as exc:
        raise InputError.create(
            "INPUT.BREP_READ_FAILED",
            f"cannot read BREP {p.name!r}: {exc.issue.message}",
            stage=stage,
        ) from exc
    if not ok or shape.IsNull():
        raise InputError.create(
            "INPUT.BREP_READ_FAILED", f"BREP file {p.name!r} could not be parsed", stage=stage
        )
    return ShapeHandle.from_shape(shape, f"brep:{record.sha256}")


def write_brep(
    shape: ShapeHandle | TopoDS_Shape, path: str | Path, *, with_triangles: bool = False
) -> FileRecord:
    """Write BREP text (triangulation excluded unless asked for)."""
    p = Path(path)
    raw = shape.shape if isinstance(shape, ShapeHandle) else shape
    p.parent.mkdir(parents=True, exist_ok=True)
    with occ_guard("brep_write"), quiet_occ():
        ok = breptools.Write(raw, str(p), with_triangles, False, TopTools_FormatVersion_CURRENT)
    if not ok or not p.is_file() or p.stat().st_size == 0:
        raise InputError.create("INPUT.WRITE_FAILED", f"BREP file {p.name!r} was not written")
    return file_record(p)


def shape_to_bytes(shape: ShapeHandle | TopoDS_Shape) -> bytes:
    """BinTools serialisation without triangulation (process transfer, 05 section 4)."""
    raw = shape.shape if isinstance(shape, ShapeHandle) else shape
    with occ_guard("bintools_write"), quiet_occ():
        return bytes(bintools.Write(raw, False, False, BinTools_FormatVersion_CURRENT))


def shape_from_bytes(data: bytes, origin: str = "bintools") -> ShapeHandle:
    """Inverse of ``shape_to_bytes``; corrupt data raises ``InputError``."""
    shape = TopoDS_Shape()
    try:
        with occ_guard("bintools_read"), quiet_occ():
            bintools.Read(shape, bytes(data))
    except KernelError as exc:
        raise InputError.create(
            "INPUT.BREP_READ_FAILED", f"BinTools data rejected: {exc.issue.message}"
        ) from exc
    if shape.IsNull():
        raise InputError.create("INPUT.BREP_READ_FAILED", "BinTools data contained no shape")
    return ShapeHandle.from_shape(shape, origin)


def bodies(shape: ShapeHandle | TopoDS_Shape) -> list[TopoDS_Shape]:
    """The bodies of a shape, as front ends number them (1-based): its solids, else its shells,
    else the shape itself."""
    raw = shape.shape if isinstance(shape, ShapeHandle) else shape
    for kind in (TopAbs_SOLID, TopAbs_SHELL):
        found, exp = [], TopExp_Explorer(raw, kind)
        while exp.More():
            found.append(exp.Current())
            exp.Next()
        if found:
            return found
    return [raw]


def export_bodies(source: str | Path, out: str | Path, numbers=None) -> dict:
    """Write bodies of a STEP or BREP file (``numbers``: 1-based, ``bodies`` order; all when
    ``None``) to ``out`` as STEP (``.step``/``.stp``) or BREP (``.brep``)."""
    src, dst = Path(source), Path(out)
    suffix = dst.suffix.lower()
    if suffix not in (".step", ".stp", ".brep"):
        raise InputError.create("INPUT.WRITE_FAILED", f"unsupported export format {dst.suffix!r}")
    handle = read_brep(src) if src.suffix.lower() == ".brep" else read_step(src).handle
    found = bodies(handle)
    picked = list(range(1, len(found) + 1)) if numbers is None else [int(n) for n in numbers]
    if not picked or any(not 1 <= n <= len(found) for n in picked):
        raise InputError.create(
            "INPUT.WRITE_FAILED", f"body numbers {picked} not in 1..{len(found)} of {src.name}"
        )
    if len(picked) == len(found):
        shape = handle.shape
    elif len(picked) == 1:
        shape = found[picked[0] - 1]
    else:
        shape = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(shape)
        for n in picked:
            builder.Add(shape, found[n - 1])
    if suffix == ".brep":
        write_brep(shape, dst)
        fmt = "BREP"
    else:
        fmt = write_step(shape, dst).schema
    return {"path": str(dst), "format": fmt, "bodies": picked, "of": len(found),
            "size_bytes": dst.stat().st_size}  # fmt: skip
