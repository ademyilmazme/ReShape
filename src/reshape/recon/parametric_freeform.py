"""A solid that a freeform face closes, as a feature history: the prism below that face and, as the
last feature, the surface that takes the place of its flat end (``kernel.freeform_cap``, report 40).

Freeform faces of any other kind stay what they are, faces of an imported body.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from ..ir.history import FeatureHistory, HistoryFeature
from ..kernel import ShapeHandle, bounding_box
from ..kernel.freeform_cap import Levelled, freeform_faces, levelled
from ..kernel.history_build import flat_face_at, replay
from .parametric_check import edge_tolerance, judge

if TYPE_CHECKING:
    from .parametric import ParametricResult

MOST = 6  # freeform faces: a part with more of them is no prism with a lid


def _closed(found: ParametricResult, cut: Levelled, S: ShapeHandle, tol: float
            ) -> ParametricResult | None:  # fmt: skip
    """``found``, the history of the prism, with the surface after it, if that gives ``S``."""
    at = flat_face_at(found.solid, cut.point, cut.normal, tol)
    if at is None:
        return None
    old = found.history
    name = f"F{len(old.features) + 1}"
    file = f"feature_history_{name}.step"
    last = HistoryFeature(
        name,
        "replace_face",
        {"file": file, "point": at[0].tolist(), "normal": at[1].tolist()},
        depends_on=(old.features[0].id,),
    )
    features = (*old.features, last)
    bodies = {**found.bodies, name: cut.surface}
    volumes: dict[str, float] = {}
    solid = replay(
        FeatureHistory(features, old.base, {}),
        bodies,
        edge_tol_mm=edge_tolerance(tol),
        volumes=volumes,
    )
    ok, c = judge(solid, S, tol)
    if not ok:
        return None
    measured = ("distance_mm", "volume_rel_diff", "volume_abs_diff_mm3", "volume_limit_mm3")
    history = replace(
        old,
        features=features,
        verification={
            **old.verification,
            **{k: c[k] for k in measured},
            "volumes_mm3": volumes,
        },
        source={
            **old.source,
            "faces": len(S.index.faces),
            "edges": len(S.index.edges),
            "diagonal_mm": bounding_box(S).diagonal,
        },
        files={**old.files, name: file},
    )
    return replace(found, history=history, solid=solid, bodies=bodies)


def closed_by_surface(
    S: ShapeHandle, tol: float, build: Callable[[ShapeHandle], ParametricResult],
    over: Callable[[], bool],
) -> ParametricResult | None:  # fmt: skip
    """The history of ``S`` with a freeform face as its last feature, or ``None``. ``build`` gives
    the history of what is left without that face; only one with a native base is worth it. No
    face is tried once the time is ``over``."""
    caps = freeform_faces(S)
    if len(caps) > MOST:
        return None
    for cap in caps:
        if over():
            break
        cut = levelled(S, cap, tol)
        if cut is None:
            continue
        found = build(cut.solid)
        if found.history.base != "imported":
            closed = _closed(found, cut, S, tol)
            if closed is not None:
                return closed
    return None


__all__ = ["closed_by_surface"]
