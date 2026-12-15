"""Mode 3 nodal data files: Node ID, X, Y, Z, UX, UY, UZ (CSV/TXT) -> ``NodalField``.

Promoted from ``benchmarks/rsbench/deform/nodal_io.py`` (Phase 2, experiment E8 inputs),
changes:

- malformed input raises typed ``InputError``s with ``INPUT.*``/``NODAL.*`` codes (missing
  columns, bad header, ragged rows, non-numeric, NaN/inf, non-integer or duplicate IDs, empty
  or comment-only file) instead of a generic ``ValueError``; nothing is repaired;
- the result is a frozen ``NodalField`` (03 section 8) with read-only arrays, the file's
  SHA-256, the header map and the declared labels (semantics, direction);
- a unit factor is applied **only** when the caller declares one; units are never inferred.
  Comment metadata such as ``# units: m`` is recorded and checked by the validator, never used
  to rescale;
- the delimiter is chosen by the highest column count on the first data line (a ``;`` file
  with decimal commas is no longer taken for a comma file); extra columns with unknown names
  are ignored and recorded; the ``//`` comment prefix is accepted; the writer stays in rsbench;
- U is never reversed or modified (PD-6); the direction is a label.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config import FieldSemantics, parse_direction
from ..core.errors import InputError
from ..core.files import file_record
from .nodal_report import NodalValidationReport

CANONICAL_HEADER = ("Node ID", "X", "Y", "Z", "UX", "UY", "UZ")
_CANONICAL_ORDER = ("id", "x", "y", "z", "ux", "uy", "uz")
_ALIASES = {
    "id": {"nodeid", "node", "id", "nodeno", "nodenumber", "nodenum", "nid", "label", "nodelabel"},
    "x": {"x", "xcoord", "xcoordinate", "coordx", "posx", "x0"},
    "y": {"y", "ycoord", "ycoordinate", "coordy", "posy", "y0"},
    "z": {"z", "zcoord", "zcoordinate", "coordz", "posz", "z0"},
    "ux": {"ux", "u1", "dx", "dispx", "displacementx", "deltax"},
    "uy": {"uy", "u2", "dy", "dispy", "displacementy", "deltay"},
    "uz": {"uz", "u3", "dz", "dispz", "displacementz", "deltaz"},
}
_ALIAS_LOOKUP = {name: canon for canon, names in _ALIASES.items() for name in names}

#: Declared length units (``# units: ...``) and their factor to millimetres.
UNIT_FACTORS_MM = {
    "mm": 1.0,
    "millimetre": 1.0,
    "millimeter": 1.0,
    "millimetres": 1.0,
    "millimeters": 1.0,
    "cm": 10.0,
    "centimetre": 10.0,
    "centimeter": 10.0,
    "m": 1000.0,
    "metre": 1000.0,
    "meter": 1000.0,
    "metres": 1000.0,
    "meters": 1000.0,
    "um": 1e-3,
    "micrometre": 1e-3,
    "micrometer": 1e-3,
    "in": 25.4,
    "inch": 25.4,
    "inches": 25.4,
    "ft": 304.8,
    "foot": 304.8,
    "feet": 304.8,
}

_STAGE = "read_nodes"


def declared_unit(metadata: dict[str, str]) -> tuple[str | None, float | None]:
    """The unit named in the file header comments and its factor to mm (``None`` if absent or
    not recognised)."""
    label = metadata.get("units")
    if label is None:
        return None, None
    return label, UNIT_FACTORS_MM.get(label.strip().lower())


@dataclass(frozen=True, slots=True)
class FileSource:
    """Where a nodal field came from: file name (no directory), checksum and format facts."""

    name: str
    sha256: str
    size_bytes: int
    delimiter: str  # "comma", "semicolon", "tab" or "whitespace"
    has_header: bool
    n_columns: int  # columns found in the file
    header_map: tuple[str, ...]  # canonical column name for each file column ("" if ignored)
    ignored_columns: tuple[str, ...]
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "delimiter": self.delimiter,
            "has_header": self.has_header,
            "n_columns": self.n_columns,
            "header_map": list(self.header_map),
            "ignored_columns": list(self.ignored_columns),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True, eq=False)
class NodalField:
    """The externally supplied displacement field, applied as given (PD-6)."""

    node_ids: np.ndarray  # (n,) int64, as given
    X: np.ndarray  # (n, 3) float64, reference coordinates, mm after the declared factor
    U: np.ndarray  # (n, 3) float64, displacements, mm after the declared factor
    unit_factor: float  # file units -> mm; 1.0 unless the caller declared one
    coordinate_system: str
    semantics: FieldSemantics
    direction: str  # hot_to_cold | cold_to_hot | unspecified (label only)
    source: FileSource
    validation: NodalValidationReport | None = None

    @property
    def n(self) -> int:
        return len(self.node_ids)

    def with_validation(self, report: NodalValidationReport) -> NodalField:
        return replace(self, validation=report)

    def summary(self) -> dict[str, Any]:
        return {
            "n_nodes": self.n,
            "unit_factor": self.unit_factor,
            "coordinate_system": self.coordinate_system,
            "semantics": self.semantics.value,
            "direction": self.direction,
            "source": self.source.to_dict(),
        }


def _norm_name(token: str) -> str:
    token = re.sub(r"[\(\[].*?[\)\]]", "", token)  # drop unit suffixes such as X(mm)
    return re.sub(r"[\s_\-.]", "", token.strip().strip("\"'").lower())


def _is_float(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


_DELIMITERS = ((",", "comma"), (";", "semicolon"), ("\t", "tab"))


def _detect_delimiter(line: str) -> tuple[str | None, str]:
    best, name, count = None, "whitespace", 0
    for char, label in _DELIMITERS:
        n = line.count(char)
        if n > count:
            best, name, count = char, label, n
    return best, name


def _split(line: str, delimiter: str | None) -> list[str]:
    if delimiter is None:
        return line.split()
    return [t.strip() for t in line.strip().split(delimiter)]


def _fail(code: str, message: str) -> InputError:
    return InputError.create(code, message, stage=_STAGE)


def _scan_lines(text: str) -> tuple[list[tuple[int, str]], dict[str, str]]:
    """Data lines with their 1-based file line numbers, and ``# key: value`` metadata."""
    metadata: dict[str, str] = {}
    rows: list[tuple[int, str]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        s = raw.strip().lstrip("﻿")
        if not s:
            continue
        if s.startswith("//"):
            continue
        if s.startswith("#"):
            m = re.match(r"([A-Za-z_][\w \-]*?)\s*[:=]\s*(.*)$", s.lstrip("#").strip())
            if m:
                metadata[m.group(1).strip().lower().replace(" ", "_")] = m.group(2).strip()
            continue
        rows.append((number, s))
    return rows, metadata


def parse_nodal_text(
    text: str,
    *,
    name: str = "<text>",
    sha256: str = "",
    size_bytes: int | None = None,
    semantics: FieldSemantics | str = FieldSemantics.UNKNOWN,
    direction: str = "unspecified",
    unit_factor: float | None = None,
) -> NodalField:
    """Parse nodal text into a ``NodalField``.

    ``unit_factor`` multiplies coordinates and displacements into mm; ``None`` means 1. It
    is applied only because the caller declared it.
    """
    sem = FieldSemantics.parse(semantics)
    dirn = parse_direction(direction)
    factor = 1.0 if unit_factor is None else unit_factor
    if isinstance(factor, bool) or not np.isfinite(factor) or factor <= 0:
        raise _fail("INPUT.BAD_UNIT_FACTOR", f"unit factor must be positive and finite: {factor!r}")

    lines, metadata = _scan_lines(text)
    if not lines:
        raise _fail("INPUT.EMPTY_FILE", f"{name}: no data lines (empty or comment-only file)")
    first = lines[0][1]
    delim, delim_name = _detect_delimiter(first)
    if delim is None:
        first = re.sub(r"(?i)\bnode\s+id\b", "NodeID", first)
    tokens = _split(first, delim)
    has_header = not all(_is_float(t) for t in tokens)

    ignored: list[str] = []
    if has_header:
        header_map: list[str] = []
        for tok in tokens:
            canon = _ALIAS_LOOKUP.get(_norm_name(tok), "")
            header_map.append(canon)
            if not canon:
                ignored.append(tok)
        used = [c for c in header_map if c]
        dupes = sorted({c for c in used if used.count(c) > 1})
        if dupes:
            raise _fail("INPUT.BAD_HEADER", f"{name}: header names map twice to column(s) {dupes}")
        missing = [c for c in _CANONICAL_ORDER if c not in used]
        if missing:
            raise _fail(
                "INPUT.MISSING_COLUMNS",
                f"{name}: header lacks column(s) {missing}; found {tokens}",
            )
        data = lines[1:]
        n_cols = len(tokens)
    else:
        n_cols = len(tokens)
        if n_cols != 7:
            raise _fail(
                "INPUT.MISSING_COLUMNS",
                f"{name}: no header and {n_cols} columns; expected 7 "
                "(Node ID, X, Y, Z, UX, UY, UZ)",
            )
        header_map = list(_CANONICAL_ORDER)
        data = lines
    if not data:
        raise _fail("INPUT.EMPTY_FILE", f"{name}: header without data lines")

    table: list[list[str]] = []
    for number, line in data:
        toks = _split(line, delim)
        if len(toks) != n_cols:
            raise _fail(
                "INPUT.RAGGED_ROWS",
                f"{name}: line {number} has {len(toks)} columns, expected {n_cols}",
            )
        table.append(toks)
    try:
        arr = np.asarray(table, dtype=np.float64)
    except ValueError:
        for (number, _), toks in zip(data, table, strict=True):
            for col, tok in enumerate(toks):
                if not _is_float(tok):
                    raise _fail(
                        "INPUT.NON_NUMERIC",
                        f"{name}: line {number}, column {col + 1}: {tok!r} is not a number",
                    ) from None
        raise  # pragma: no cover - unreachable: every token was checked above
    columns = {canon: arr[:, i] for i, canon in enumerate(header_map) if canon}

    finite = np.isfinite(arr[:, [i for i, c in enumerate(header_map) if c]])
    if not finite.all():
        bad_rows = np.nonzero(~finite.all(axis=1))[0]
        raise _fail(
            "INPUT.NON_FINITE",
            f"{name}: {int((~finite).sum())} NaN/inf value(s) in {len(bad_rows)} row(s); "
            f"first at line {data[int(bad_rows[0])][0]}",
        )
    ids_f = columns["id"]
    if np.any(ids_f != np.round(ids_f)):
        raise _fail("INPUT.NON_INTEGER_ID", f"{name}: node IDs must be integers")
    ids = ids_f.astype(np.int64)
    uniq, counts = np.unique(ids, return_counts=True)
    dup = uniq[counts > 1]
    if len(dup):
        raise InputError.create(
            "NODAL.DUPLICATE_IDS",
            f"{name}: {len(dup)} node ID(s) occur more than once, e.g. {dup[:5].tolist()}",
            stage=_STAGE,
            measured=float(len(dup)),
        )

    X = np.column_stack([columns["x"], columns["y"], columns["z"]]) * factor
    U = np.column_stack([columns["ux"], columns["uy"], columns["uz"]]) * factor
    for a in (ids, X, U):
        a.flags.writeable = False
    source = FileSource(
        name=name,
        sha256=sha256,
        size_bytes=len(text.encode("utf-8")) if size_bytes is None else size_bytes,
        delimiter=delim_name,
        has_header=has_header,
        n_columns=n_cols,
        header_map=tuple(header_map),
        ignored_columns=tuple(ignored),
        metadata=metadata,
    )
    return NodalField(
        node_ids=ids,
        X=X,
        U=U,
        unit_factor=float(factor),
        coordinate_system=metadata.get("coordinate_system", "unspecified"),
        semantics=sem,
        direction=dirn,
        source=source,
    )


def read_nodal_file(
    path: str | Path,
    *,
    semantics: FieldSemantics | str = FieldSemantics.UNKNOWN,
    direction: str = "unspecified",
    unit_factor: float | None = None,
) -> NodalField:
    """Read a Mode 3 nodal file. Raises ``InputError`` for every malformed input."""
    p = Path(path)
    record = file_record(p, stage=_STAGE)
    try:
        text = p.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise _fail("INPUT.UNREADABLE", f"{p.name}: not a UTF-8 text file ({exc.reason})") from exc
    return parse_nodal_text(
        text,
        name=p.name,
        sha256=record.sha256,
        size_bytes=record.size_bytes,
        semantics=semantics,
        direction=direction,
        unit_factor=unit_factor,
    )
