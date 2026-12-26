"""Level 3: single faces are replaced by the cold ones (report 43, section 21).

There are two places in the tree for a new face: right behind the feature that made the old one, so
that all later features are built on it, or at the end, where nothing is built again but every
number that shaped the old face is cut off. Both are tried on the part, with two sizes of the
surface; what counts is how many numbers lose their effect, then how much is built again."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..kernel.facepoints import solid_points
from . import patches
from .bench import places_of
from .controls import protected_keys
from .levels import NAMES, Levels, bound

NO_EFFECT = 0.1  # of its former effect: a number that moves no face more than that is cut off


def left_of(was: np.ndarray, now: np.ndarray | None) -> str:
    """What is left of the effect of a number, face by face: ``all``, ``part`` or ``none``."""
    if (most := was.max(initial=0.0)) <= 0.0:
        return "all"  # it had none
    if now is None or now.max(initial=0.0) < NO_EFFECT * most:
        return "none"
    own = was > NO_EFFECT * most
    return "part" if np.any(now[own] < NO_EFFECT * was[own]) else "all"


@dataclass(frozen=True, slots=True)
class Way:
    """How a set of faces can be replaced, and what follows from it."""

    made: tuple[patches.Patch, ...]
    upstream: bool
    reach: float
    cut_off: tuple[str, ...]  # numbers without effect afterwards
    rebuilt: int  # features that are built on the new faces
    largest_mm: float  # how far the part is off then

    def to_dict(self) -> dict[str, Any]:
        return {"place": patches.PLACES[not self.upstream], "reach": self.reach,
                "faces": [p.face for p in self.made], "cut_off": list(self.cut_off),
                "rebuilt": self.rebuilt, "largest_mm": self.largest_mm}  # fmt: skip


def _feet(levels: Levels, faces: Collection[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """A place on the part for each face: the foot nearest to the middle of its feet."""
    out, of, feet = {}, levels.bench.anchors.face, levels.bench.feet
    for f in faces:
        own = feet[(of == f) & np.isfinite(feet[:, 0])]
        if len(own):
            k = np.argmin(np.linalg.norm(own[:, :3] - own[:, :3].mean(axis=0), axis=1))
            out[f] = own[k, :3], own[k, 3:]
    return out


def replace(levels: Levels, made: Sequence[patches.Patch], upstream: bool, reach: float) -> str:
    """Replace the faces and see which ones the part has then; "" or why it does not go."""
    got = levels.work.trial([p.edit(upstream, reach) for p in made], True)
    if not got.get("kept"):
        return "; ".join(got.get("errors", ())) or "it does not go"
    history, faces = levels.work.history(), levels.work.faces()
    on = solid_points(levels.target.shape, 1500, least=8, seed=levels.policy.seed + 3)
    groups, _, _ = bound(levels.work, on.points, on.normals, on.faces, levels.target.n_faces)
    levels.keep(history, groups, {f["key"]: f for f in faces},
                [p.to_dict(patches.PLACES[not upstream], reach) for p in made])  # fmt: skip
    levels.bench.rebind(groups, places_of(history, faces), levels.anchors)
    return ""


def ways(levels: Levels, wanted: Collection[int]) -> tuple[list[Way], dict[str, Any]]:
    """The ways to replace the faces ``wanted`` in the untouched part, the best first, and what the
    report says of them. The part is untouched afterwards."""
    levels.say("replacing single faces")
    levels.restore(start := levels.start)
    row: dict[str, Any] = {"level": 3, "name": NAMES[3], "kept": False, "edits": [], "tried": [],
                           "before": levels.near(), "faces": sorted(wanted)}  # fmt: skip
    protected = protected_keys(start.history, levels.policy.protected)[1]
    made, refused = patches.plan(levels.target, wanted, start.groups, start.faces,
                                 _feet(levels, wanted), start.history, protected,
                                 levels.folder)  # fmt: skip
    share = sum(p.share for p in made)
    if refused or share > patches.MOST_SHARE:
        why = [f"face {f}: {text}" for f, text in refused.items()] or \
            [f"{share:.0%} of the surface would have to be replaced"]  # fmt: skip
        return [], {**row, "why": "; ".join(why)}
    was, out, lost = levels.effects(), [], ""
    guarded = protected_keys(start.history, levels.policy.protected)[0]
    for upstream, reach in patches.ways(made, start.history):
        if any(w.upstream == upstream for w in out):
            continue  # one size of the surfaces is enough
        if why := replace(levels, made, upstream, reach):
            row["tried"].append({"place": patches.PLACES[not upstream], "reach": reach,
                                 "why": why})  # fmt: skip
            continue
        now, names = levels.effects(), {n.key: n.name for n in start.history.numbers}
        rest = {k: left_of(size, now.get(k)) for k, size in was.items()}
        if gone := sorted(names[k] for k in guarded if rest.get(k, "all") != "all"):
            lost = f"what is protected would lose its effect: {', '.join(gone)}"
            row["tried"].append({"place": patches.PLACES[not upstream], "reach": reach,
                                 "why": lost})  # fmt: skip
            levels.restore(start)
            continue
        cut = sorted(names[k] for k, what in rest.items() if what == "none")
        first = min(p.owner.at for p in made)
        later = sum(f.at > first for f in start.history.steps) if upstream else 0
        out.append(Way(tuple(made), upstream, reach, tuple(cut), later,
                       levels.near()["largest_mm"]))  # fmt: skip
        row["tried"].append(out[-1].to_dict())
        levels.restore(start)
    if not out:
        row["why"] = lost or "the CAD system cannot replace these faces"
    return sorted(out, key=lambda w: (len(w.cut_off), w.rebuilt)), row


__all__ = ["Way", "replace", "ways"]
