"""Benchmark result records: schema, JSON writer, Markdown table.

``BenchmarkRecord`` is the one row of a benchmark run. The JSON Schema describing it
is ``benchmark_record.schema.json`` next to this file (``SCHEMA_PATH``);
``validate_record`` checks a record dict against the subset of JSON Schema that this
schema uses (type, required, enum, properties, items), since no schema library is
installed. Provenance is git independent: it holds input checksums, generator seed
and parameters, and tool versions, never a repository state.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..manifest import environment_record

SCHEMA_VERSION = "1.0"
SCHEMA_PATH = Path(__file__).with_name("benchmark_record.schema.json")
MODES = ("mode1", "mode2", "mode3", "component")
INTENTS = ("design_intent", "as_is", "both", "not_applicable")
SPLITS = ("dev", "val", "test", "none")


@dataclass
class BenchmarkRecord:
    case_id: str
    mode: str  # mode1 | mode2 | mode3 | component
    intent: str  # design_intent | as_is | both | not_applicable
    dataset: str
    split: str  # dev | val | test | none
    tolerance_target: dict[str, Any]  # e.g. {"name": "engineering", "absolute_mm": 0.01}
    metrics: dict[str, Any] = field(default_factory=dict)
    verdicts: dict[str, Any] = field(default_factory=dict)
    runtime_s: float | None = None
    memory: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=environment_record)
    provenance: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), default=_default))


def _default(obj: Any) -> Any:
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def write_records_json(path: str | Path, records: list[BenchmarkRecord]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema_version": SCHEMA_VERSION, "records": [r.to_dict() for r in records]}
    path.write_text(json.dumps(doc, indent=1, default=_default) + "\n", encoding="utf-8")
    return path


_TYPES = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "object": dict,
    "array": list,
    "boolean": bool,
    "null": type(None),
}


def _check(value: Any, schema: dict, where: str, errors: list[str]) -> None:
    t = schema.get("type")
    if t is not None:
        names = t if isinstance(t, list) else [t]
        if not any(
            isinstance(value, _TYPES[n]) and not (n != "boolean" and isinstance(value, bool))
            for n in names
        ):
            errors.append(f"{where}: expected {names}, got {type(value).__name__}")
            return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: {value!r} not in {schema['enum']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{where}: missing '{key}'")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                _check(value[key], sub, f"{where}.{key}", errors)
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            _check(v, schema["items"], f"{where}[{i}]", errors)


def validate_record(record: dict[str, Any]) -> list[str]:
    """Return a list of schema violations (empty if the record is valid)."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []
    _check(record, schema, "record", errors)
    return errors


def _fmt(v: Any) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def render_markdown(records: list[BenchmarkRecord], metric_keys: list[str] | None = None) -> str:
    """Markdown table; ``metric_keys`` selects (dotted) metric columns, default: scalar metrics."""
    rows = [r.to_dict() for r in records]

    def get(d: dict, dotted: str) -> Any:
        for part in dotted.split("."):
            if not isinstance(d, dict) or part not in d:
                return None
            d = d[part]
        return d

    if metric_keys is None:
        keys: list[str] = []
        for r in rows:
            for k, v in r["metrics"].items():
                if not isinstance(v, (dict, list)) and k not in keys:
                    keys.append(k)
        metric_keys = keys
    head = ["case", "mode", "intent", "split", "target", *metric_keys, "verdict", "runtime_s"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        verdict = r["verdicts"].get("overall") or ", ".join(
            f"{k}={v}" for k, v in r["verdicts"].items() if isinstance(v, str)
        )
        cells = [
            r["case_id"],
            r["mode"],
            r["intent"],
            r["split"],
            str(r["tolerance_target"].get("name", "")),
            *[_fmt(get(r["metrics"], k)) for k in metric_keys],
            verdict,
            _fmt(r["runtime_s"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
