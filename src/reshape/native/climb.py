"""What is tried in which order: the lowest level that brings the part to the cold shape wins
(report 43, section 20).

A face that no plane or cylinder can follow is known before the first trial. Without leave to
replace it there is nothing to search for; with it, it is replaced first, so that the numbers are
not bent towards what they cannot do. Every attempt starts from the untouched part: numbers, then
numbers and definitions. When that fails, the linear model says which faces stand against the
others; they are replaced, and the attempt is made again."""

from __future__ import annotations

from typing import Any

from .gates import Closeness
from .levels import NAMES, Levels
from .singles import replace, ways

ROUNDS = 3  # of a level, each with the places where the measurement found the part too far off
ATTEMPTS = 4  # with more and more faces replaced

Rows = list[dict[str, Any]]


def _enough(levels: Levels) -> bool:
    """Whether a part within the limit is left as it is. The most accurate one is asked for unless
    the fewest edits are: its numbers are then brought to their best values all the same."""
    return levels.policy.edits == "fewest" or 1 not in levels.policy.levels


def _rounds(levels: Levels, level: int, rows: Rows) -> Closeness:
    """One level until its part holds at fresh places, or nothing more comes of it."""
    step = levels.numbers if level == 1 else levels.definitions
    for _ in range(ROUNDS):
        row = step()
        near = levels.measure()
        rows.append({**row, "distance": near.to_dict()})
        if near.ok or not row["kept"] or levels.bound_mm > near.limit_mm or not levels.add(near):
            break
    return near


def _attempt(levels: Levels, wanted: set[int], rows: Rows, start: Closeness,
             ) -> tuple[Closeness | None, set[int]]:  # fmt: skip
    """Bring the part to the cold shape with the faces ``wanted`` replaced: the distance at the end
    (``None``: they cannot be replaced), and the faces that stand against the others. ``start``:
    the distance of the untouched part."""
    levels.restore(levels.start)
    routes: list[Any] = [None]
    if wanted:
        routes, row = ways(levels, wanted)
        rows.append(row)
    near, against = None, set()
    for route in routes:
        if route is not None:
            levels.restore(levels.start)
            if replace(levels, route.made, route.upstream, route.reach):
                continue
        base = levels.now
        near = start if route is None else levels.measure()
        if route is not None:
            rows.append({"level": 3, "name": NAMES[3], "kept": True, "after": levels.near(),
                         "edits": list(base.patches), "why": "the faces were replaced",
                         "distance": near.to_dict(), "cut_off": list(route.cut_off)})  # fmt: skip
        for level in (1, 2):
            if near.ok and (level > 1 or _enough(levels)):
                return near, set()
            if level in levels.policy.levels:
                levels.restore(base)
                near = _rounds(levels, level, rows)
                against = set(levels.short) or set(levels.open_faces())
        if near.ok:
            return near, set()
    return near, against


def climb(levels: Levels, rows: Rows, start: Closeness) -> Closeness:
    """The nearest that the allowed levels come; the part is left there. ``start``: the distance
    of the untouched part."""
    near, wanted = start, levels.excluded()
    may = 3 in levels.policy.levels
    if (near.ok and _enough(levels)) or (wanted and not may):
        return near
    for _ in range(ATTEMPTS):
        got, against = _attempt(levels, wanted, rows, start)
        if got is None:
            break
        near, levels.left = got, (levels.misses(), levels.short)
        if got.ok or not may or against <= wanted:
            break
        wanted = wanted | against
    return near


def used(rows: Rows, levels: Levels) -> int:
    """The highest level of what the part was given in the end."""
    if levels.now.patches:
        return 3
    kinds = {e["kind"] for batch in levels.work.log for e in batch}
    return 0 if not kinds else 1 if kinds == {"value"} else 2


__all__ = ["climb", "used"]
