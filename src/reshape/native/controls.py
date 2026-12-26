"""Which numbers of a native part may be changed, and how a change is written (report 43, 7 and 12).

A control is one amount that can move the shape: at level 1 a number that is given as a number, at
level 2 a freedom of a definition (``blocks``). Formulas, locked and measured numbers, links to
other parts, counts and everything the user protects stay as they are; ``frozen`` says why, for
every number that is not used."""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from .records import NativeHistory, Number

LENGTHS = ("MilliMeter",)
ANGLES = ("Degrees",)
FIRST_STEP_MM = (0.01, 0.1)  # the first probe of a length: a thousandth of it, within these
TURN_MM = 0.05  # and of an angle: what moves the farthest point of the part by so much
MOST_DEG = 10.0  # an angle is changed by no more than this
SHARE = 0.5  # a length stays between this share of itself and as much more
OPEN_MM = 5.0  # a length that is zero may become this long, either way
LEAST_MM = 5e-4  # the shortest number is written that moves no face by more than this


@dataclass(frozen=True, slots=True)
class Control:
    """``reach``: the places in the tree that it can change; ``of``: the key of the number, sketch
    or feature it belongs to; ``value``: as the part is now; ``block``: controls of one definition
    are added together."""

    key: str
    level: int
    kind: str  # value, curve, plane, direction, axis, taper
    of: str
    label: str
    value: float
    unit: str  # mm, deg
    step: float
    low: float = -math.inf
    high: float = math.inf
    reach: frozenset[int] = frozenset()
    block: str = ""


@dataclass(frozen=True, slots=True)
class Policy:
    """What the user allows and wants (report 43, section 7).

    ``protected``: names of numbers and features. A protected number keeps its value, also when a
    formula gives it; the numbers of a protected feature are not changed and its faces not
    replaced. ``ranges``: limits for single numbers. ``edits``: ``accurate`` leaves out every change
    that improves nothing, ``fewest`` changes as little as the limits allow."""

    levels: tuple[int, ...] = (1, 2, 3)
    protected: tuple[str, ...] = ()
    ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    edits: str = "accurate"
    target_mm: float = 0.10
    working_mm: float = 0.08  # what the search aims at: its points are fewer than those of a check
    most_trials: int = 4000
    limit_s: float = 3600.0
    seed: int = 0


def first_step(value: float, unit: str, size_mm: float) -> float:
    if unit == "deg":
        return math.degrees(TURN_MM / max(size_mm, 1.0))
    return min(max(1e-3 * abs(value), FIRST_STEP_MM[0]), FIRST_STEP_MM[1])


def limits_of(value: float, unit: str) -> tuple[float, float]:
    if unit == "deg":
        return value - MOST_DEG, value + MOST_DEG
    if value == 0.0:
        return -OPEN_MM, OPEN_MM
    a, b = SHARE * value, (2.0 - SHARE) * value
    return min(a, b), max(a, b)


def unit_of(number: Number) -> str:
    return "mm" if number.unit in LENGTHS else "deg" if number.unit in ANGLES else ""


def protected_keys(history: NativeHistory, names: Collection[str]) -> tuple[set[str], set[str]]:
    """(numbers, features) that ``names`` mean; a name that is neither is an error of the caller,
    found by ``unknown_names``."""
    numbers = {n.key for n in history.numbers if n.name in names or n.key in names}
    features = {f.key for f in history.features
                if {f.key, f.id, f.name, f.label} & set(names)}  # fmt: skip
    return numbers, features


def unknown_names(history: NativeHistory, names: Iterable[str]) -> list[str]:
    known = {n.name for n in history.numbers} | {n.key for n in history.numbers}
    for f in history.features:
        known |= {f.key, f.id, f.name, f.label}
    return [n for n in names if n not in known]


def why_not(history: NativeHistory, n: Number, numbers: set[str], features: set[str]) -> str:
    """Why a number is left alone; "" when it may be changed."""
    owner = history.feature.get(n.owner)
    if n.kind != "Number":
        return "not a number"
    if n.hidden or (owner is not None and owner.internal and owner.kind == "Instance Feature"):
        return "kept by the system for itself"
    if n.literal is None:
        return "given by a formula"
    if n.linked:
        return "linked to another part"
    if n.measured:
        return "a measurement"
    if n.locked:
        return "locked"
    if n.key in numbers or n.owner in features:
        return "protected"
    if not unit_of(n):
        return "a count or a ratio"
    active = [f for f in map(history.feature.get, history.users_of(n.key)) if f is not None]
    if not active:
        return "used by no feature"
    if all(f.suppressed for f in active):
        return "used by suppressed features only"
    return ""


def free_numbers(
    history: NativeHistory, policy: Policy, size_mm: float
) -> tuple[list[Control], dict[str, str]]:
    """The controls of level 1, and why every other number is left alone (by its key)."""
    numbers, features = protected_keys(history, policy.protected)
    out, frozen = [], {}
    for n in history.numbers:
        if why := why_not(history, n, numbers, features):
            frozen[n.key] = why
            continue
        unit, value = unit_of(n), n.literal
        low, high = limits_of(value, unit)
        if n.name in policy.ranges:
            low, high = policy.ranges[n.name]
        reach = frozenset(history.followers(history.users_of(n.key)))
        out.append(Control(f"value:{n.key}", 1, "value", n.key, n.name, value, unit,
                           first_step(value, unit, size_mm), low, high, reach, "numbers"))
    return out, frozen


def protected_values(history: NativeHistory, policy: Policy) -> dict[str, float]:
    """The numbers with a formula whose value has to stay: name -> value."""
    numbers, _ = protected_keys(history, policy.protected)
    return {n.name: n.value for n in history.numbers
            if n.key in numbers and n.literal is None and n.value is not None}  # fmt: skip


def reaching(controls: Iterable[Control], history: NativeHistory,
             held: Iterable[str]) -> list[Control]:  # fmt: skip
    """The controls, with the places -1, -2, ... of the protected values that each can change."""
    names, out = {n.name: n for n in history.numbers}, []
    needs = []
    for name in held:
        seen, todo = set(), [names[name].key]
        while todo:
            seen.add(key := todo.pop())
            todo += [k for k in history.number[key].inputs if k in history.number and k not in seen]
        needs.append(seen)
    for c in controls:
        own = {-1 - k for k, seen in enumerate(needs) if c.of in seen}
        out.append(replace(c, reach=c.reach | own) if own else c)
    return out


# ---- how a change is written ---------------------------------------------------------------
def text_of(value: float, digits: int) -> str:
    """``value`` with ``digits`` decimals, without idle zeros."""
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def digits_for(per_unit_mm: float, least_mm: float = LEAST_MM) -> int:
    """The decimals after which a number that moves the shape by ``per_unit_mm`` for each unit says
    no more than ``least_mm``."""
    if per_unit_mm <= 0.0:
        return 3
    return min(9, max(0, math.ceil(-math.log10(2.0 * least_mm / per_unit_mm) - 1e-3)))


def value_edit(number: Number, text: str) -> dict[str, Any]:
    return {"kind": "value", "name": number.name, "key": number.key, "text": text}


__all__ = ["Control", "Policy", "digits_for", "first_step", "free_numbers", "protected_keys",
           "protected_values", "reaching", "text_of", "unit_of", "unknown_names",
           "value_edit"]  # fmt: skip
