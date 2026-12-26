"""Single faces that take the surface of the cold shape (level 3; report 43, sections 16 and 17).

A face that no number and no definition can bring near enough is replaced by the surface that
Mode 3 gave it, led on beyond its rim so that the CAD system can trim it with the faces around. The
surface is fixed in space: whatever drove the face before has no effect on it any more. Each such
face is named in the report with its share of the part and the drivers that it cuts off.

There are two places for it. At the end of the tree no later feature is disturbed, but none is
built on the new face either. Behind the feature that made the face, all later features are built on
it, and may fail. Both are tried."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..kernel import write_step
from ..kernel.facearea import face_areas
from ..kernel.wider import wider_face
from .records import Feature, NativeHistory
from .targets import Target

REACHES = (0.1, 0.35)  # how far a sheet goes beyond its face, as a share of it: the first that fits
MOST_SHARE = 0.5  # of the surface of the part
PLACES = ("behind its feature", "at the end")


@dataclass(frozen=True, slots=True)
class Patch:
    """``face``: of the reference; ``key``: the part's face; ``owner``: the feature that made it;
    ``share``: of the surface of the part; ``point``, ``normal``: a place on the part's face."""

    face: int
    key: str
    owner: Feature
    share: float
    point: tuple[float, ...]
    normal: tuple[float, ...]
    sheets: Mapping[float, Path] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"COLD_FACE_{self.face + 1}"

    def edit(self, upstream: bool, reach: float) -> dict[str, Any]:
        return {"kind": "patch", "name": self.name, "path": str(self.sheets[reach]),
                "after": self.owner.key if upstream else "",
                "at": [{"point": list(self.point), "normal": list(self.normal)}]}  # fmt: skip

    def to_dict(self, place: str, reach: float) -> dict[str, Any]:
        return {"face": self.face, "made_by": self.owner.title, "place": place,
                "share_of_surface": self.share, "goes_beyond_by": reach,
                "surface": f"face {self.face + 1} of the Mode 3 result",
                "feature": self.name}  # fmt: skip


def shares(target: Target) -> np.ndarray:
    """The share of every face in the surface of the cold shape."""
    size = face_areas(target.shape)
    return size / max(size.sum(), 1e-300)


def step_of(history: NativeHistory, key: str) -> Feature | None:
    """The feature in the tree that a feature is or belongs to."""
    f = history.feature.get(key)
    return None if f is None else history.step_at.get(f.at, f)


def plan(target: Target, wanted: Collection[int], groups: Sequence[Sequence[str]],
         faces: Mapping[str, Mapping[str, Any]], feet: Mapping[int, tuple[Any, Any]],
         history: NativeHistory, protected: Collection[str], folder: Path,
         ) -> tuple[list[Patch], dict[int, str]]:  # fmt: skip
    """The patches for the faces ``wanted`` of the reference, in the order of the tree, and why
    some cannot be made. ``feet``: a place on the part's face for each, with the normal there."""
    out, refused, size = [], {}, shares(target)
    shared = {k for f, g in enumerate(groups) for k in g if any(k in h for h in
                                                                groups[f + 1 :])}  # fmt: skip
    for f in sorted(wanted):
        if len(groups[f]) != 1 or groups[f][0] in shared or f not in feet:
            refused[f] = "it is not one whole face of the part"
            continue
        key = groups[f][0]
        owner = step_of(history, faces[key]["feature"])
        if owner is None:
            refused[f] = "the feature that made it is not known"
            continue
        if owner.key in protected:
            refused[f] = f"it belongs to the protected feature {owner.title}"
            continue
        sheets = {}
        for reach in REACHES:
            if (sheet := wider_face(target.shape, f, reach)) is not None:
                write_step(sheet, path := folder / f"cold_face_{f + 1}_{round(100 * reach)}.step")
                sheets[reach] = path
        if not sheets:
            refused[f] = "its cold surface cannot be led on beyond its rim"
            continue
        point, normal = feet[f]
        out.append(Patch(f, key, owner, float(size[f]), tuple(map(float, point)),
                         tuple(map(float, normal)), sheets))  # fmt: skip
    return sorted(out, key=lambda p: (p.owner.at, p.face)), refused


def ways(patches: Sequence[Patch], history: NativeHistory) -> list[tuple[bool, float]]:
    """(behind its feature, reach) in the order to be tried; the end of the tree alone where the
    faces were made by its last feature."""
    last = max((f.at for f in history.steps), default=0)
    places = [True, False] if any(p.owner.at < last for p in patches) else [False]
    reaches = [r for r in REACHES if all(r in p.sheets for p in patches)]
    return [(up, r) for up in places for r in reaches]


__all__ = ["MOST_SHARE", "PLACES", "Patch", "plan", "shares", "step_of", "ways"]
