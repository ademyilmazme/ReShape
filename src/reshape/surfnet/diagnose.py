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
curves stored in the kernel that disagree by more than the tolerance stated there).

The stages of a morph are those of its network (``fitting_stages``), those of a part built from a
mesh, in Mode 1 or by hand in the Retopology workspace, the steps of its assembly
(``assembly_stages``); there the findings are about the regions of the mesh (``R12``)."""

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
    "net_limit": "not even the largest net tried can meet the budgets of its edges",
    "not_converged": "the correction stopped above the budgets of its edges",
    "data_conflict": "following its edges would leave the data beyond their tolerance",
    "fold": "following its edges would fold the surface over",
}
NODES = "the surface misses its nodes by more than the target"


def fitting_stages(network: Mapping[str, Any]) -> list[Stage]:
    """The stages of ``morph.network`` from its report: the shared entities (what the analytic
    faces had to give up), the prediction and the correction of the free faces."""
    reverts = [
        Finding(Kind.FITTING, f"F{k}", why, resolved=True)
        for r in network.get("analytic_reverts", ())
        for k, why in r["faces"].items()
    ]
    shared = Stage("shared entities", {
        "vertex_move_mm": network.get("vertex_move_max_mm", 0.0),
        "edge_move_mm": network.get("edge_move_max_mm", 0.0),
        "analytic_gap_mm": network.get("analytic_gap_max_mm", 0.0)}, tuple(reverts))  # fmt: skip
    faces = network.get("faces", {})
    target = network.get("target_mm", float("inf"))
    predicted, corrected = [], []
    for k, x in faces.items():
        name, off = f"F{k}", x.get("data_miss_before_mm", 0.0)
        if x["violation_before"] > 1.0:
            predicted.append(Finding(Kind.FITTING, name, "the predicted surface misses its shared "
                                     f"edges by {x['violation_before']:.3g} times their budget",
                                     x["gap_before_mm"], resolved=True))  # fmt: skip
        if off > target:  # no correction towards the edges takes care of that
            predicted.append(Finding(Kind.FITTING, name, NODES, off, target))
        if x["status"] in FAILED:
            most = f" (farthest off at E{x['worst_edge']})" if "worst_edge" in x else ""
            corrected.append(Finding(Kind.FITTING, name, WHY[x["status"]] + most,
                                     x["gap_after_mm"]))  # fmt: skip
        if x.get("data_miss_mm", 0.0) > target >= off:
            corrected.append(Finding(Kind.FITTING, name, NODES, x["data_miss_mm"], target))
        for e, gap in x.get("inherited_gap_mm", {}).items():
            corrected.append(Finding(Kind.FITTING, f"E{e}", "the reference surface misses this "
                                     "edge, and closing the gap is not possible within the data",
                                     gap, faces=(name,)))  # fmt: skip
    gap = max((x["gap_before_mm"] for x in faces.values()), default=0.0)
    rest = max((x["gap_after_mm"] for x in faces.values()), default=0.0)
    return [shared, Stage("prediction", {"face_gap_mm": gap}, tuple(predicted)),
            Stage("correction", {"face_gap_mm": rest}, tuple(corrected))]  # fmt: skip


CAUSE = {  # of ``recon.blame.failure_class`` and of a surface that leaves its facets
    **{str(k): k for k in Kind},
    "incompatible": Kind.FITTING,
    "mesh_chord": Kind.FITTING,
    "off_edges": Kind.FITTING,
    "off_mesh": Kind.FITTING,
    "numerical": Kind.REALIZATION,
    "unresolved": Kind.TRIMMING,
}


def assembly_stages(build: Mapping[str, Any], off_mm: Mapping[str, float] | None = None,
                    target_mm: float = float("inf"), *,
                    without: Mapping[int, str] | None = None,
                    instead: str | None = None) -> list[Stage]:  # fmt: skip
    """The stages of a solid assembled from the regions of a mesh, from its report
    (``recon.reconstruct.checked_solid``): the surfaces (``off_mm``: how far the vertices are from
    those of each kind), the corners they share, the faces, the solid, and the correction of its
    freeform faces to their edges. ``without``: the regions that had no surface to begin with, and
    why; ``instead``: why another solid is delivered in the end.

    The findings are about the solid that is delivered. There is one per region, its last state in
    the attempts up to that solid; what later ones ended with only says why no better one came of
    them. A region is resolved when another surface or other neighbours took care of it, not when
    it was left faceted or as it was. A quantity that was not measured is left out."""
    faceted, built = set(build.get("demoted_regions") or ()), "failed" not in build
    gap, last = float(build.get("edge_gap_mm") or 0.0), build.get("attempt")
    within = gap <= target_mm
    fits = {r: Finding(Kind.FITTING, f"R{r}", why) for r, why in (without or {}).items()}
    faces: dict[int, Finding] = {}
    solid = []
    for note in build.get("assembly_feedback") or ():
        at = note.get("attempt")
        found_in = last is None or at is None or at >= last  # in the solid delivered (or none is)
        if last is not None and at is not None and at > last:
            continue
        if "region" not in note:  # a whole solid that was refused
            why = note["solid"]
            if last is not None and found_in and build.get("ended_with"):
                why += f"; the attempts to change that ended with: {build['ended_with']}"
            solid.append(Finding(Kind(note.get("kind", Kind.FITTING)), "solid", why,
                                 resolved=built and (within or not found_in),
                                 faces=tuple(f"R{q}" for q in note["suspects"])))  # fmt: skip
            continue
        r = note["region"]
        settled = note.get("action") != "kept" if last is None else not found_in
        found = Finding(CAUSE.get(note.get("failure", ""), Kind.TRIMMING), f"R{r}",
                        f"{note['kind']}: {note['reason']}",
                        resolved=settled and r not in faceted,
                        faces=tuple(f"R{q}" for q in note.get("incompatible_with") or ())
                        )  # fmt: skip
        here, other = (fits, faces) if note.get("failure") == "mesh_chord" else (faces, fits)
        here[r] = found
        other.pop(r, None)
    if not built:  # what ended the last attempt
        failed, ended = str(build["failed"]), build.get("failed_regions") or {}
        for r, why in ended.items():
            if int(r) not in faces or faces[int(r)].resolved:
                faces[int(r)] = Finding(Kind.TRIMMING, f"R{r}", str(why))
        if not ended and all(f.detail != failed for f in solid):
            nothing = bool(without) and not build.get("assembly_feedback")  # to build a face on
            solid.append(Finding(Kind.FITTING if nothing else Kind.REALIZATION, "solid", failed))
    if instead:
        solid.append(Finding(Kind.FITTING, "solid", instead))
    after = build.get("followed") or {}
    refused = []
    if why := after.get("refused"):
        refused.append(Finding(Kind.FITTING, "solid", "the freeform faces were not corrected to "
                               f"their edges: {why}", after.get("edge_gap_before_mm"),
                               resolved=built and within))  # fmt: skip
    before = after.get("edge_gap_before_mm", build.get("edge_gap_mm"))
    return [
        Stage("fits", _known(vertex_off_mm=max(off_mm.values()) if off_mm else None),
              tuple(fits.values())),
        Stage("shared entities", _known(corner_move_mm=build.get("corner_move_max_mm"))),
        Stage("faces", {}, tuple(faces.values())),
        Stage("solid", _known(edge_gap_mm=before), tuple(solid)),
        Stage("correction", _known(edge_gap_mm=build.get("edge_gap_mm")), tuple(refused)),
    ]  # fmt: skip


def _known(**measured: float | None) -> dict[str, float]:
    return {k: v for k, v in measured.items() if v is not None}


def consistency(stages: Sequence[Stage]) -> dict[str, Any]:
    """The report section on what was measured at each stage."""
    return {
        "note": "what was measured at each stage of the surface network; a finding is resolved "
                "when a later step took care of it",
        "stages": [s.to_dict() for s in stages],
        "first_unresolved": origin(stages),
    }  # fmt: skip


__all__ = ["Finding", "Kind", "Stage", "assembly_stages", "consistency", "fitting_stages",
           "origin"]  # fmt: skip
