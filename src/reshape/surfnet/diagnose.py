"""Where a surface network first becomes inconsistent, and what kind of problem it is (report 39).

A result that fails its validation shows the last symptom, not the cause: a wire that does not
close in the morphed shape may have been open since the conversion of the reference. Every stage of
a run therefore leaves a ``Stage``: what was measured there and its ``Finding`` list. A finding is
*resolved* when a later step of the network took care of it (a predicted face that missed its edges
and was corrected). ``origin`` names the earliest stage with an unresolved finding, for the whole
network or for the entities a validation failure names.

Four kinds are told apart, because they need different remedies: the **topology** (open or
over-used edges, orientation: no geometry can repair it), the **trimming** (loops that are not
closed or cross in the parameter plane), the **fitting** (a surface that cannot follow its shared
edges and vertices within their budgets) and the **realization** (curves, points and parameter
curves stored in the kernel that disagree by more than the tolerance stated there)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

MAX_LISTED = 40  # findings written to a report per stage


class Kind(StrEnum):
    TOPOLOGY = "topology"
    TRIMMING = "trimming"
    FITTING = "fitting"
    REALIZATION = "realization"


@dataclass(frozen=True, slots=True)
class Finding:
    kind: Kind
    entity: str  # "F12", "E3", "V7", "W4", ...
    detail: str
    measured_mm: float | None = None
    limit_mm: float | None = None
    resolved: bool = False
    faces: tuple[str, ...] = ()  # faces concerned, when the entity is not a face itself

    def concerns(self, entities: set[str]) -> bool:
        return self.entity in entities or bool(entities & set(self.faces))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": str(self.kind), "entity": self.entity,
                               "detail": self.detail, "resolved": self.resolved}  # fmt: skip
        for key in ("measured_mm", "limit_mm"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if self.faces:
            out["faces"] = list(self.faces)
        return out


@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    measured: Mapping[str, float] = field(default_factory=dict)  # name -> largest value (mm)
    findings: tuple[Finding, ...] = ()

    def open(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if not f.resolved)

    def to_dict(self) -> dict[str, Any]:
        rest = self.open()
        shown = sorted(self.findings, key=lambda f: f.resolved)[:MAX_LISTED]
        return {"stage": self.name, "measured": dict(self.measured),
                "findings": len(self.findings), "unresolved": len(rest),
                "listed": [f.to_dict() for f in shown]}  # fmt: skip


def origin(stages: Sequence[Stage], entities: Iterable[str] = ()) -> dict[str, Any] | None:
    """The earliest stage with an unresolved finding (of one of ``entities``, if given), its kind
    and the first findings; ``None`` when the network is consistent throughout."""
    wanted = set(entities)
    for s in stages:
        hits = [f for f in s.open() if not wanted or f.concerns(wanted)]
        if hits:
            kinds = sorted({str(f.kind) for f in hits})
            return {"stage": s.name, "kinds": kinds, "entities": [f.entity for f in hits[:20]],
                    "detail": hits[0].detail, "count": len(hits)}  # fmt: skip
    return None


FAILED = ("net_limit", "not_converged", "data_conflict", "fold")
WHY = {
    "net_limit": "no poles of the allowed net bring the surface within the budgets of its edges",
    "not_converged": "the correction stopped above the budgets of its edges",
    "data_conflict": "following its edges would leave the data beyond their tolerance",
    "fold": "following its edges would fold the surface over",
}


def fitting_stages(network: Mapping[str, Any]) -> list[Stage]:
    """The stages of ``morph.network`` from its report: the shared entities (what the analytic
    faces had to give up), the prediction and the correction of the free faces."""
    reverts = [Finding(Kind.FITTING, f"F{k}", why, resolved=True)
               for r in network.get("analytic_reverts", ()) for k, why in r["faces"].items()]
    shared = Stage("shared entities", {
        "vertex_move_mm": network.get("vertex_move_max_mm", 0.0),
        "edge_move_mm": network.get("edge_move_max_mm", 0.0),
        "analytic_gap_mm": network.get("analytic_gap_max_mm", 0.0)}, tuple(reverts))  # fmt: skip
    faces = network.get("faces", {})
    predicted, corrected = [], []
    for k, x in faces.items():
        predicted.append(Finding(Kind.FITTING, f"F{k}", "the predicted surface misses its shared "
                                 f"edges by {x['violation_before']:.3g} times their budget",
                                 x["gap_before_mm"], resolved=True))  # fmt: skip
        if x["status"] in FAILED:
            left = x.get("gap_after_mm", x["gap_before_mm"])
            corrected.append(Finding(Kind.FITTING, f"F{k}", WHY[x["status"]], left))
    gap = max((x["gap_before_mm"] for x in faces.values()), default=0.0)
    rest = max((x.get("gap_after_mm", 0.0) for x in faces.values()), default=0.0)
    return [shared, Stage("prediction", {"face_gap_mm": gap}, tuple(predicted)),
            Stage("correction", {"face_gap_mm": rest}, tuple(corrected))]  # fmt: skip


__all__ = ["Finding", "Kind", "Stage", "fitting_stages", "origin"]
