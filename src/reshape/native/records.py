"""What a CAD session reports about the feature history of an open part (report 43).

``NativeHistory`` (``reshape.native_history``, version 1) is an observation of somebody's part. The
recipe that ReShape itself writes and replays is another thing (``reshape.ir.history``): it knows
no identities, formulas, relations or internal features. Every object has a ``key`` that the CAD
system keeps when the part is updated, saved under another name and opened again. Lengths are in
the ``units`` of the part, angles in degrees, sketch curves in the coordinates of their sketch."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from ..core.errors import InputError

SCHEMA = "reshape.native_history"
VERSION = 1


def number_in(formula: str) -> float | None:
    """The number that a formula is, or ``None`` when it is a real formula."""
    try:
        return float(formula)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class Number:
    """A number of the part (NX: an expression) with its formula as it stands there."""

    key: str
    name: str
    formula: str
    value: float | None = None
    unit: str = ""
    kind: str = "Number"
    owner: str = ""  # the feature that made it
    used_by: tuple[str, ...] = ()  # features
    inputs: tuple[str, ...] = ()  # the numbers in its formula
    locked: bool = False
    linked: bool = False  # to another part
    measured: bool = False
    by_user: bool = False
    hidden: bool = False  # kept by the system for itself; it may make it anew at every update
    about: str = ""

    @property
    def literal(self) -> float | None:
        return number_in(self.formula) if self.kind == "Number" else None


@dataclass(frozen=True, slots=True)
class Curve:
    key: str
    kind: str  # line, arc, spline, point; anything else is left alone
    shape: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Relation:
    """A geometric relation; ``of``: (curve, point of it, index) in the order of the CAD system."""

    kind: str
    of: tuple[tuple[str, str, int], ...] = ()
    inferred: bool = False


@dataclass(frozen=True, slots=True)
class Dimension:
    kind: str
    number: str  # the key of its number
    state: str = ""
    of: tuple[tuple[str, str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class Sketch:
    key: str
    name: str
    feature: str
    frame: Mapping[str, Any]
    curves: tuple[Curve, ...] = ()
    relations: tuple[Relation, ...] = ()
    dimensions: tuple[Dimension, ...] = ()
    status: int = 0
    free: int = -1
    follows: str = ""  # what its plane is fixed to; "" when it stands free in space
    axes: Mapping[str, str] = field(default_factory=dict)  # its own axes: key -> "u" or "v"


@dataclass(frozen=True, slots=True)
class Feature:
    key: str
    id: str
    kind: str
    name: str = ""
    label: str = ""
    at: int = 0  # its place in the tree; internal features share that of the one they belong to
    internal: bool = False
    suppressed: bool = False
    parents: tuple[str, ...] = ()
    children: tuple[str, ...] = ()
    numbers: tuple[str, ...] = ()
    faces: int = 0
    rules: tuple[tuple[str, ...], ...] = ()  # how it selects its curves or edges
    definition: Mapping[str, Any] = field(default_factory=dict)
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def title(self) -> str:
        return self.name or self.label or self.id


def _made(kind: type, row: Mapping[str, Any], **changed: Any):
    known = {k: v for k, v in row.items() if k in kind.__dataclass_fields__}
    return kind(**{**known, **changed})


def _rows(rows: Iterable[Any]) -> tuple[tuple[Any, ...], ...]:
    return tuple(tuple(r) for r in rows)


def _sketch(row: Mapping[str, Any]) -> Sketch:
    return _made(
        Sketch, row,
        curves=tuple(_made(Curve, c) for c in row.get("curves", ())),
        relations=tuple(_made(Relation, r, of=_rows(r.get("of", ()))) for r in
                        row.get("relations", ())),
        dimensions=tuple(_made(Dimension, d, of=_rows(d.get("of", ())),
                               number=d.get("number", d.get("expression", "")))
                         for d in row.get("dimensions", ())),
    )  # fmt: skip


def _feature(row: Mapping[str, Any]) -> Feature:
    lists = {k: tuple(row.get(k, ())) for k in ("parents", "children", "errors", "warnings")}
    numbers = tuple(row.get("numbers", row.get("expressions", ())))
    return _made(Feature, row, rules=_rows(row.get("rules", ())), numbers=numbers, **lists)


def _number(row: Mapping[str, Any]) -> Number:
    return _made(Number, row, used_by=tuple(row.get("used_by", ())),
                 inputs=tuple(row.get("inputs", ())))  # fmt: skip


def _once(make: Callable[[Any], Any]) -> property:
    """A property that is worked out at its first use: the record itself never changes."""

    def read(self: NativeHistory) -> Any:
        if make.__name__ not in self.known:
            self.known[make.__name__] = make(self)
        return self.known[make.__name__]

    return property(read, doc=make.__doc__)


@dataclass(frozen=True, slots=True)
class NativeHistory:
    """The feature history of one part. ``known``: what was looked up in it already."""

    system: str
    units: str
    features: tuple[Feature, ...] = ()
    numbers: tuple[Number, ...] = ()
    sketches: tuple[Sketch, ...] = ()
    bodies: tuple[Mapping[str, Any], ...] = ()
    components: tuple[str, ...] = ()
    known: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> NativeHistory:
        if row.get("schema") != SCHEMA or row.get("version") != VERSION:
            raise InputError.create(
                "INPUT.NATIVE_HISTORY_FORMAT",
                f"expected {SCHEMA} version {VERSION}, got {row.get('schema')} "
                f"{row.get('version')}", stage="native_history")  # fmt: skip
        return cls(
            system=row.get("system", ""), units=row.get("units", "mm"),
            features=tuple(map(_feature, row.get("features", ()))),
            numbers=tuple(map(_number, row.get("numbers", row.get("expressions", ())))),
            sketches=tuple(map(_sketch, row.get("sketches", ()))),
            bodies=tuple(row.get("bodies", ())), components=tuple(row.get("components", ())),
        )  # fmt: skip

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "version": VERSION, "system": self.system, "units": self.units,
                "components": list(self.components),
                "features": [asdict(f) for f in self.features],
                "numbers": [asdict(n) for n in self.numbers],
                "sketches": [asdict(s) for s in self.sketches],
                "bodies": [dict(b) for b in self.bodies]}  # fmt: skip

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, ensure_ascii=True)

    # -- looking things up --
    @_once
    def number(self) -> dict[str, Number]:
        return {n.key: n for n in self.numbers}

    @_once
    def feature(self) -> dict[str, Feature]:
        return {f.key: f for f in self.features}

    @_once
    def steps(self) -> tuple[Feature, ...]:
        """The features that a person sees in the tree."""
        return tuple(f for f in self.features if not f.internal)

    @_once
    def step_at(self) -> dict[int, Feature]:
        return {f.at: f for f in self.steps}

    @_once
    def _later(self) -> dict[int, set[int]]:
        """The places in the tree of everything that stands on each place, however far on.

        Internal features (the instances of a pattern) hang on what they repeat; they share their
        place with the feature they belong to, so the places are what is followed."""
        at = {f.key: f.at for f in self.features}
        near: dict[int, set[int]] = {}
        for f in self.features:
            its = near.setdefault(f.at, set())
            its |= {at[c] for c in f.children if c in at}
            for p in f.parents:
                if p in at:
                    near.setdefault(at[p], set()).add(f.at)
        out = {}
        for start in near:
            seen, todo = {start}, [start]
            while todo:
                for k in near.get(todo.pop(), ()):
                    if k not in seen:
                        seen.add(k)
                        todo.append(k)
            out[start] = seen
        return out

    def followers(self, keys: Iterable[str]) -> set[int]:
        """The places of the features ``keys`` and of all that stands on them."""
        out: set[int] = set()
        for key in keys:
            if f := self.feature.get(key):
                out |= self._later.get(f.at, {f.at})
        return out

    @_once
    def _uses(self) -> dict[str, set[str]]:
        """The numbers whose formula holds each number."""
        out: dict[str, set[str]] = {}
        for n in self.numbers:
            for k in n.inputs:
                out.setdefault(k, set()).add(n.key)
        return out

    def users_of(self, number: str) -> set[str]:
        """The features that a number reaches, by itself or through formulas."""
        seen, todo, out = {number}, [number], set()
        while todo:
            key = todo.pop()
            out |= set(self.number[key].used_by) | ({self.number[key].owner} - {""})
            for k in self._uses.get(key, ()):
                if k not in seen:
                    seen.add(k)
                    todo.append(k)
        return out

    def relations(self) -> set[tuple[str, ...]]:
        """Every dependency as (kind, from, to): what must still be there after an edit. Those of
        hidden numbers are the system's own."""
        shown = [n for n in self.numbers if not n.hidden]
        out = {("feature", p, f.key) for f in self.features for p in f.parents}
        out |= {("feature", f.key, c) for f in self.features for c in f.children}
        out |= {("formula", k, n.key) for n in shown for k in n.inputs}
        out |= {("number", n.key, f) for n in shown for f in n.used_by}
        out |= {("dimension", d.number, s.key) for s in self.sketches for d in s.dimensions}
        return out


__all__ = ["SCHEMA", "VERSION", "Curve", "Dimension", "Feature", "NativeHistory", "Number",
           "Relation", "Sketch", "number_in"]  # fmt: skip
