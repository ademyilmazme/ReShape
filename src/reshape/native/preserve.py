"""What is still there of a feature history after it was edited (report 43, section 24).

The original part fixes what is counted. For every kind of object the answer is how many there were,
how many are proven to be the same, and which cannot be told; no number makes up for another one.
``failures`` are the changes that nobody asked for: with one of them the part is not handed out."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .controls import Policy, protected_keys
from .records import Feature, NativeHistory, Number, Sketch

NAMED = 20  # lost objects are listed up to this number
LINKS = ("dependency", "selection rule", "sketch relation", "sketch dimension")  # none may be lost
SAME_VALUE = 1e-9
SAME_PLACE_MM = 1e-6


@dataclass(frozen=True, slots=True)
class Kept:
    """``of`` objects of one kind, ``kept`` of them proven the same, ``unknown`` undecided."""

    kind: str
    of: int
    kept: int
    unknown: int = 0
    lost: tuple[str, ...] = ()

    @property
    def share(self) -> tuple[float, float] | None:
        """The least and the greatest share that is kept; ``None`` where there was nothing."""
        return (self.kept / self.of, (self.kept + self.unknown) / self.of) if self.of else None

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "of": self.of, "kept": self.kept, "unknown": self.unknown,
                "share": list(self.share) if self.share else None,
                "lost": list(self.lost[:NAMED]), "n_lost": len(self.lost)}  # fmt: skip


def _count(kind: str, was: Mapping[Any, str], same: Iterable[Any],
           unknown: Collection[Any] = ()) -> Kept:  # fmt: skip
    kept = set(same) & set(was)
    open_ = set(unknown) & set(was) - kept
    return Kept(kind, len(was), len(kept), len(open_),
                tuple(was[k] for k in was if k not in kept and k not in open_))  # fmt: skip


def _same_feature(a: Feature, b: Feature | None) -> bool:
    return b is not None and (a.kind, a.name, a.suppressed) == (b.kind, b.name, b.suppressed)


def _relations_of(s: Sketch) -> Counter:
    return Counter((r.kind, r.of) for r in s.relations)


def _dimensions_of(s: Sketch) -> Counter:
    return Counter((d.kind, d.number, d.state, d.of) for d in s.dimensions)


def _still(was: Counter, now: Counter, names: Mapping[str, str]) -> tuple[int, list[str]]:
    lost = was - now
    told = [f"{' '.join(names.get(w, w) for w in what if w)} of "
            + ", ".join(" ".join(map(str, one)) for one in of) for *what, of in lost]  # fmt: skip
    return sum(was.values()) - sum(lost.values()), told


def _sketch_counts(before: NativeHistory, after: NativeHistory) -> list[Kept]:
    now = {s.key: s for s in after.sketches}
    names = {n.key: n.name for n in before.numbers}
    rows = {"sketch relation": [0, 0, []], "sketch dimension": [0, 0, []]}
    solved = {}
    for s in before.sketches:
        t = now.get(s.key)
        for kind, read in (("sketch relation", _relations_of), ("sketch dimension",
                                                                _dimensions_of)):
            was = read(s)
            kept, lost = _still(was, read(t) if t else Counter(), names)
            rows[kind][0] += sum(was.values())
            rows[kind][1] += kept
            rows[kind][2] += [f"{s.name}: {text}" for text in lost]
        solved[s.key] = t is not None and (s.status, s.free) == (t.status, t.free)
    out = [Kept(kind, of, kept, 0, tuple(lost)) for kind, (of, kept, lost) in rows.items()]
    return [*out, _count("sketch freedom", {s.key: s.name for s in before.sketches},
                         [k for k, ok in solved.items() if ok])]  # fmt: skip


def count_kept(before: NativeHistory, after: NativeHistory) -> list[Kept]:
    """One line for every kind of object of the original part."""
    now, numbers = after.feature, after.number
    steps = {f.key: f"{f.id} {f.name}".strip() for f in before.steps}
    inner = {f.key: f"{f.id} {f.name}".strip() for f in before.features if f.internal}
    ruled = {f.key: f.title for f in before.features if f.rules}
    shown = [n for n in before.numbers if not _own(before, n)]
    hidden = {n.key: n.name for n in before.numbers if _own(before, n)}
    formulas = {n.key: f"{n.name}={n.formula}" for n in shown if n.literal is None}
    was, is_ = before.relations(), after.relations()
    names = {f.key: f.title for f in before.features} | {n.key: n.name for n in before.numbers}
    names |= {s.key: s.name for s in before.sketches}
    linked = {r: f"{r[0]}: {names.get(r[1], r[1])} -> {names.get(r[2], r[2])}"
              for r in sorted(was)}  # fmt: skip
    return [
        _count("feature", steps, [k for k in steps if _same_feature(before.feature[k],
                                                                    now.get(k))]),
        _count("internal feature", inner,
               [k for k in inner if _same_feature(before.feature[k], now.get(k))]),
        _count("dependency", linked, is_),
        _count("selection rule", ruled,
               [k for k in ruled if k in now and now[k].rules == before.feature[k].rules]),
        _count("number", {n.key: n.name for n in shown},
               [n.key for n in shown if n.key in numbers and numbers[n.key].name == n.name]),
        _count("hidden number", hidden, set(hidden) & set(numbers), hidden),
        _count("formula", formulas,
               [k for k in formulas if k in numbers
                and numbers[k].formula == before.number[k].formula]),
        *_sketch_counts(before, after),
    ]  # fmt: skip


# ---- changes nobody asked for --------------------------------------------------------------
def _moved(a: Sketch, b: Sketch) -> bool:
    """Whether a curve of a sketch is another one than before."""
    def flat(shape: Any) -> list[float]:
        if isinstance(shape, Mapping):
            return [x for k in sorted(shape) for x in flat(shape[k])]
        if isinstance(shape, list | tuple):
            return [x for v in shape for x in flat(v)]
        return [float(shape)] if isinstance(shape, int | float) else []

    was, now = ({c.key: flat(c.shape) for c in s.curves} for s in (a, b))
    if was.keys() != now.keys():
        return True
    return any(len(was[k]) != len(now[k])
               or any(abs(p - q) > SAME_PLACE_MM for p, q in zip(was[k], now[k], strict=True))
               for k in was)  # fmt: skip


def _reached(history: NativeHistory, numbers: Iterable[str]) -> set[str]:
    """The numbers ``numbers`` and all whose formulas hold them."""
    uses: dict[str, set[str]] = {}
    for n in history.numbers:
        for k in n.inputs:
            uses.setdefault(k, set()).add(n.key)
    seen, todo = set(), list(numbers)
    while todo:
        if (key := todo.pop()) not in seen:
            seen.add(key)
            todo += uses.get(key, ())
    return seen


def failures(before: NativeHistory, after: NativeHistory,
             log: Sequence[Sequence[Mapping[str, Any]]], policy: Policy) -> list[str]:  # fmt: skip
    """What was changed without being asked for, or must not have been."""
    edits = [e for batch in log for e in batch]
    asked = {e["name"] for e in edits if e["kind"] == "value"}
    drawn = {e["key"] for e in edits if e["kind"] == "sketch"}
    patches = [e["name"] for e in edits if e["kind"] == "patch"]
    now, out = after.number, []
    changed = {n.key for n in before.numbers
               if n.key in now and n.literal is not None and now[n.key].formula != n.formula
               and now[n.key].literal != n.literal}  # fmt: skip
    out += [f"the number {before.number[k].name} was changed from {before.number[k].formula} to "
            f"{now[k].formula} without an edit"
            for k in changed if before.number[k].name not in asked]  # fmt: skip
    out += [f"the formula of {n.name} is not what it was" for n in before.numbers
            if n.literal is None and n.key in now and now[n.key].formula != n.formula]  # fmt: skip
    out += [f"the number {n.name} is gone" for n in before.numbers
            if n.key not in now and not _own(before, n)]  # fmt: skip
    out += [f"the feature {f.title} is gone or another one" for f in before.steps
            if not _same_feature(f, after.feature.get(f.key))]  # fmt: skip
    new = [f for f in after.steps if f.key not in before.feature]
    if len(new) != 2 * len(patches):
        out.append(f"{len(new)} features were added, {2 * len(patches)} belong to the edits: "
                   + ", ".join(f.title for f in new))  # fmt: skip
    out += [f"{f.title}: {f.errors[0]}" for f in after.steps if f.errors]
    for k in (k for k in count_kept(before, after) if k.kind in LINKS and k.lost):
        more = f" and {len(k.lost) - 3} more" if len(k.lost) > 3 else ""
        out.append(f"lost, {k.kind}: {'; '.join(k.lost[:3])}{more}")
    reached = _reached(before, changed)
    then = {s.key: s for s in after.sketches}
    for s in before.sketches:
        if s.key in then and s.key not in drawn and _moved(s, then[s.key]) and \
                not reached & {d.number for d in s.dimensions}:  # fmt: skip
            out.append(f"the curves of {s.name} moved without an edit")
    numbers, features = protected_keys(before, policy.protected)
    for k in numbers:
        a, b = before.number[k].value, now[k].value if k in now else None
        if a is not None and (b is None or abs(a - b) > SAME_VALUE * max(1.0, abs(a))):
            out.append(f"the protected number {before.number[k].name} is {b}, it was {a}")
    touched = {e["key"] for e in edits if "key" in e}
    for k in sorted(features):
        own = {k} | {s.key for s in before.sketches if s.feature == k}
        if touched & (own | {n.key for n in before.numbers if n.owner == k}):
            out.append(f"the protected feature {before.feature[k].title} was edited")
    return out


def _own(history: NativeHistory, n: Number) -> bool:
    """Whether the system keeps a number for itself. Those of the instances of a pattern are made
    anew at every update: they are counted by themselves, and a missing one is no loss."""
    f = history.feature.get(n.owner)
    return n.hidden or (f is not None and f.internal and f.kind == "Instance Feature")


def changes(before: NativeHistory, after: NativeHistory) -> list[dict[str, Any]]:
    """The numbers that differ: name, unit, before, after; those with a formula come last."""
    out = []
    for n in before.numbers:
        m = after.number.get(n.key)
        if m is None or n.value is None or m.value is None or n.value == m.value:
            continue
        out.append({"name": n.name, "unit": n.unit, "before": n.value, "after": m.value,
                    "edited": n.formula != m.formula,
                    "formula": None if n.literal is not None else n.formula})  # fmt: skip
    return sorted(out, key=lambda row: (not row["edited"], row["name"]))


__all__ = ["Kept", "changes", "count_kept", "failures"]
