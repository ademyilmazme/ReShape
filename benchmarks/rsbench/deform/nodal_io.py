"""Mode 3 nodal data files: Node ID, X, Y, Z, UX, UY, UZ (CSV/TXT).

Reading is tolerant of delimiter (comma, semicolon, tab, whitespace), header presence and
spelling, and ``#`` comment lines. Comment lines of the form ``# key: value`` (or
``# key = value``) become metadata (units, direction, source, coordinate_system, ...).
Nothing is converted or repaired: values are returned as stored; the validator reports problems.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CANONICAL_HEADER = ("Node ID", "X", "Y", "Z", "UX", "UY", "UZ")

_ALIASES = {
    "id": {"nodeid", "node", "id", "nodeno", "nodenumber", "nodenum", "nid", "label", "nodelabel"},
    "x": {"x", "xcoord", "xcoordinate", "coordx", "posx", "x0"},
    "y": {"y", "ycoord", "ycoordinate", "coordy", "posy", "y0"},
    "z": {"z", "zcoord", "zcoordinate", "coordz", "posz", "z0"},
    "ux": {"ux", "u1", "dx", "dispx", "displacementx", "deltax", "u_x"},
    "uy": {"uy", "u2", "dy", "dispy", "displacementy", "deltay", "u_y"},
    "uz": {"uz", "u3", "dz", "dispz", "displacementz", "deltaz", "u_z"},
}
_CANONICAL_ORDER = ["id", "x", "y", "z", "ux", "uy", "uz"]


class NodalFormatError(ValueError):
    """The file cannot be parsed into the seven required columns."""


@dataclass
class NodalData:
    ids: np.ndarray  # (n,) int64
    X: np.ndarray  # (n, 3) float64, nominal node coordinates
    U: np.ndarray  # (n, 3) float64, displacement vectors
    metadata: dict[str, str] = field(default_factory=dict)
    n_columns: int = 7  # columns found in the file
    has_header: bool = True
    delimiter: str = ","
    path: str | None = None

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def deformed(self) -> np.ndarray:
        """X + U as stored. The direction label is metadata; vectors are never reversed."""
        return self.X + self.U


def _norm_name(tok: str) -> str:
    tok = re.sub(r"[\(\[].*?[\)\]]", "", tok)  # drop unit suffixes such as X(mm)
    return re.sub(r"[\s_\-.]", "", tok.strip().strip('"').strip("'").lower())


def _map_header(tokens: list[str]) -> list[str] | None:
    names = [_norm_name(t) for t in tokens]
    out: list[str] = []
    for nm in names:
        hit = next((k for k, al in _ALIASES.items() if nm in al or nm.replace("_", "") in al), None)
        if hit is None:
            return None
        out.append(hit)
    return out if set(out) >= set(_CANONICAL_ORDER) and len(set(out)) == len(out) else None


def _split(line: str, delimiter: str | None) -> list[str]:
    if delimiter is None:
        return line.split()
    return [t.strip() for t in line.strip().split(delimiter)]


def _detect_delimiter(line: str) -> str | None:
    for d in (",", ";", "\t"):
        if d in line:
            return d
    return None  # whitespace


def _is_float(tok: str) -> bool:
    try:
        float(tok)
    except ValueError:
        return False
    return True


def parse_nodal_text(text: str, path: str | None = None) -> NodalData:
    metadata: dict[str, str] = {}
    rows: list[str] = []
    for raw in text.splitlines():
        s = raw.strip().lstrip("﻿")
        if not s:
            continue
        if s.startswith("#"):
            body = s.lstrip("#").strip()
            m = re.match(r"([A-Za-z_][\w \-]*?)\s*[:=]\s*(.*)$", body)
            if m:
                metadata[m.group(1).strip().lower().replace(" ", "_")] = m.group(2).strip()
            continue
        rows.append(s)
    if not rows:
        raise NodalFormatError("no data lines")
    rows[0] = re.sub(r"(?i)\bnode\s+id\b", "NodeID", rows[0])
    delim = _detect_delimiter(rows[0])
    first = _split(rows[0], delim)
    has_header = not all(_is_float(t) for t in first)
    order = _CANONICAL_ORDER
    if has_header:
        mapped = _map_header(first)
        if mapped is None:
            raise NodalFormatError(f"unrecognised header: {first}")
        order = mapped
        rows = rows[1:]
    if not rows:
        raise NodalFormatError("header without data lines")
    table: list[list[float]] = []
    for ln, r in enumerate(rows, start=2 if has_header else 1):
        toks = _split(r, delim)
        if len(toks) != len(order):
            raise NodalFormatError(f"line {ln}: {len(toks)} columns, expected {len(order)}")
        try:
            table.append([float(t) for t in toks])
        except ValueError as exc:
            raise NodalFormatError(f"line {ln}: {exc}") from exc
    arr = np.asarray(table, dtype=np.float64)
    col = {name: arr[:, i] for i, name in enumerate(order)}
    ids_f = col["id"]
    finite = np.isfinite(ids_f)
    if not finite.all() or np.any(ids_f[finite] != np.round(ids_f[finite])):
        raise NodalFormatError("node IDs must be integers")
    ids = ids_f.astype(np.int64)
    X = np.column_stack([col["x"], col["y"], col["z"]])
    U = np.column_stack([col["ux"], col["uy"], col["uz"]])
    return NodalData(
        ids=ids,
        X=X,
        U=U,
        metadata=metadata,
        n_columns=len(order),
        has_header=has_header,
        delimiter=delim if delim is not None else "whitespace",
        path=path,
    )


def read_nodal_file(path: str | Path) -> NodalData:
    """Read a Mode 3 nodal file. Raises ``NodalFormatError`` on a malformed table."""
    p = Path(path)
    return parse_nodal_text(p.read_text(encoding="utf-8-sig"), str(p))


_DELIM_CHAR = {"comma": ",", "semicolon": ";", "tab": "\t", "space": " ", ",": ",", ";": ";"}


def write_nodal_file(
    path: str | Path,
    ids,
    X,
    U,
    metadata: dict[str, object] | None = None,
    *,
    delimiter: str = "comma",
    header: bool = True,
    digits: int | None = None,
) -> Path:
    """Write the seven-column file. ``digits`` rounds coordinates/displacements to that many
    decimals (emulating a CSV export); default writes 17 significant digits (lossless)."""
    ids = np.asarray(ids, dtype=np.int64)
    X = np.asarray(X, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    if not (len(ids) == len(X) == len(U)):
        raise ValueError("ids, X and U must have the same length")
    d = _DELIM_CHAR.get(delimiter, delimiter)
    fmt = (lambda v: f"{v:.17g}") if digits is None else (lambda v: f"{v:.{digits}f}")
    lines: list[str] = []
    for k, v in (metadata or {}).items():
        lines.append(f"# {k}: {v}")
    if header:
        lines.append(d.join(CANONICAL_HEADER))
    for i in range(len(ids)):
        lines.append(d.join([str(int(ids[i])), *(fmt(v) for v in X[i]), *(fmt(v) for v in U[i])]))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p
