"""The strict solid predicate S1-S6, each criterion reported separately (architecture 06 s1).

S7 (accuracy) is decided in ``validation.deviation``. Nothing here changes the shape; limits
come from the ``ToleranceContext`` (S6: the target, warning above ``edge_budget_mm`` =
0.25 tau; report 29) and a failed check is
never repaired or relaxed.

S4 (VS2) is an independent three-valued check (``validation.planar_si.absolute_s4``): ``clear``
passes, ``intersecting`` fails with the witness, ``inconclusive`` leaves S4 ``inconclusive`` (never
upgraded). The kernel analysis (``BOPAlgo_ArgumentAnalyzer``) is reported alongside; a kernel
flag with an independent ``clear`` is logged as ``VALIDATION.KERNEL_SI_FALSE_POSITIVE`` (info).
P5.1 (D2): given a ``RelativeS4`` context, S4 judges what the morph *adds* relative to the
reference (``validation.selfint_rel``); reference contacts are warned
(``VALIDATION.REFERENCE_SELF_CONTACT``) and excluded; the kernel analysis is not run there.
Either way only exact tests on the shape itself make a ``clear`` (``validation.exact``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceContext
from ..kernel import (
    ShapeHandle,
    analyzer_report,
    check_self_interference,
    closure_report,
    entity_tolerances,
    solid_report,
    tolerance_report,
    topology_signature,
)
from ..kernel.pinch import pinched_ids
from ..kernel.shells import sheets
from .planar_si import absolute_s4
from .selfint import CLEAR, INTERSECTING, SIParams
from .selfint_rel import RelativeS4, relative_check

ALL_CRITERIA = ("S1", "S2", "S3", "S4", "S5", "S6")
_STAGE = "strict_validation"


@dataclass(frozen=True, slots=True)
class CriterionResult:
    id: str
    name: str
    passed: bool
    status: str  # "pass", "fail", "error" or "inconclusive" (S4: not decided either way)
    details: dict[str, Any] = field(default_factory=dict)
    issues: tuple[Issue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "passed": self.passed,
            "details": self.details,
        }


@dataclass(frozen=True, slots=True)
class StrictReport:
    criteria: tuple[CriterionResult, ...]

    @property
    def passed(self) -> bool:
        return bool(self.criteria) and all(c.passed for c in self.criteria)

    def criterion(self, cid: str) -> CriterionResult:
        for c in self.criteria:
            if c.id == cid:
                return c
        raise KeyError(cid)

    @property
    def issues(self) -> tuple[Issue, ...]:
        return tuple(i for c in self.criteria for i in c.issues)

    def failed(self) -> tuple[str, ...]:
        """Criteria that fail (status ``fail`` or ``error``); ``inconclusive`` is not a fail."""
        return tuple(c.id for c in self.criteria if c.status in ("fail", "error"))

    def inconclusive(self) -> tuple[str, ...]:
        return tuple(c.id for c in self.criteria if c.status == "inconclusive")

    @property
    def outcome(self) -> str:
        """``pass``, ``fail`` (any criterion fails) or ``inconclusive`` (none fails, some
        undecided)."""
        if self.failed():
            return "fail"
        return "inconclusive" if self.inconclusive() else "pass"

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "outcome": self.outcome,
                "criteria": [c.to_dict() for c in self.criteria]}  # fmt: skip


def _res(cid, name, ok, details, code=None, message="", entities=(), measured=None, limit=None,
         status=None, severity=Severity.ERROR, unit=None):  # fmt: skip
    issues = ()
    if not ok and code:
        issues = (
            Issue(code, severity, _STAGE, f"{cid}: {message}", tuple(entities)[:20], measured,
                  limit, unit),
        )  # fmt: skip
    return CriterionResult(cid, name, ok, status or ("pass" if ok else "fail"), details, issues)


def _s1(h: ShapeHandle) -> CriterionResult:
    rep = analyzer_report(h)
    return _res("S1", "BRepCheck_Analyzer", rep.valid,
                {"valid": rep.valid,
                 "entity_statuses": {k: list(v) for k, v in rep.statuses.items()}},
                "VALIDATION.INVALID_SHAPE", "BRepCheck_Analyzer reports the shape invalid",
                list(rep.statuses))  # fmt: skip


def _s2(h: ShapeHandle, ref: ShapeHandle | None = None, ordered: bool = True) -> CriterionResult:
    """Closed, and a 2-manifold at its edges and vertices. Vertices where separate corners touch
    are a property of the topology: those the reference has as well are inherited (a warning).
    Without the reference's order of the vertices (``ordered``) only their number is compared."""
    c = closure_report(h)
    pinched = pinched_ids(h)
    known = {v.split(":", 1)[1] for v in (pinched_ids(ref) if ref and pinched else ())}
    inherited = len(known)
    if ordered and ref and len(h.index.vertices) == len(ref.index.vertices):
        added = tuple(v for v in pinched if v.split(":", 1)[1] not in known)
    else:
        added = pinched if len(pinched) > inherited else ()
    ok = (not c.free_edges and not c.non_manifold_edges and c.free_bounds_edge_count == 0
          and not added)  # fmt: skip
    res = _res("S2", "closure (free edges, edge-face incidence, vertex links)", ok,
               {"free_edges": list(c.free_edges), "non_manifold_edges": list(c.non_manifold_edges),
                "free_bounds_edge_count": c.free_bounds_edge_count,
                "pinched_vertices": list(pinched), "pinched_in_reference": inherited,
                "incidence_histogram": {str(k): v for k, v in c.incidence_histogram.items()}},
               "VALIDATION.NOT_CLOSED",
               f"{len(c.free_edges)} free edge(s), {len(c.non_manifold_edges)} non-manifold, "
               f"{c.free_bounds_edge_count} in free wires, {len(pinched)} vertices where separate "
               f"corners touch ({inherited} in the reference)",
               c.free_edges + c.non_manifold_edges + added)  # fmt: skip
    if pinched and not added:
        warn = Issue("REFERENCE.PINCHED_VERTEX", Severity.WARNING, _STAGE,
                     f"S2: separate corners of the reference touch at {len(pinched)} "
                     "vertex/vertices; the result keeps them", tuple(pinched)[:20])  # fmt: skip
        res = CriterionResult(res.id, res.name, res.passed, res.status, res.details,
                              (*res.issues, warn))  # fmt: skip
    return res


def _s3(h: ShapeHandle, expected_solids: int, ref: ShapeHandle | None = None) -> CriterionResult:
    """Solids with closed shells, material inside. A shell in no solid, or a face in no shell, is a
    surface and no body: only those that the reference has as well are kept (a warning)."""
    s = solid_report(h)
    known = sheets(ref.shape) if ref and s.n_sheets else 0
    ok = (
        s.n_solids == expected_solids
        and bool(s.shells_closed)
        and all(s.shells_closed)
        and s.volume_mm3 > 0
        and s.far_point_outside
        and s.n_sheets <= known
    )
    res = _res("S3", "solid structure (count, closed shells, volume, orientation)", ok,
               {"n_solids": s.n_solids, "expected_solids": expected_solids,
                "n_shells": s.n_shells, "shells_closed": list(s.shells_closed),
                "shells_in_no_solid": s.n_sheets, "shells_in_no_solid_in_reference": known,
                "volume_mm3": s.volume_mm3, "far_point": list(s.far_point),
                "far_point_classified_outside": s.far_point_outside},
               "VALIDATION.SOLID_STRUCTURE",
               f"{s.n_solids} solid(s) (expected {expected_solids}), shells closed "
               f"{list(s.shells_closed)}, {s.n_sheets} in no solid ({known} in the reference), "
               f"volume {s.volume_mm3:.6g}, far point outside: {s.far_point_outside}")  # fmt: skip
    if ok and known:
        warn = Issue("REFERENCE.SHEET_BODIES", Severity.WARNING, _STAGE,
                     f"S3: {known} closed shell(s) of the reference are in no solid; the result "
                     "keeps them as surfaces", measured=float(known))  # fmt: skip
        res = CriterionResult(res.id, res.name, res.passed, res.status, res.details,
                              (*res.issues, warn))  # fmt: skip
    return res


def _s4_relative(h: ShapeHandle, rel: RelativeS4, si_params, cancel_check):
    """S4 relative to the reference (P5.1, D2); ``None`` if a premise fails."""
    r = relative_check(h, rel, si_params, cancel_check=cancel_check)
    if r is None:
        return None
    details = {
        "semantics": "relative",
        "verdict": r["verdict"],
        "relative": r,
        "kernel": {"state": "not run", "detail": "dropped in the relative check (cost)"},
    }
    name = "no self-interference introduced by the morph (relative to the reference)"
    issues: list[Issue] = []
    contacts = r.get("reference", {}).get("contacts", [])
    if contacts:
        n = r["reference"]["n_contacts"]
        d_ref = float(contacts[0].get("d_ref_mm", SIParams().clear_margin))
        issues.append(Issue(
            "VALIDATION.REFERENCE_SELF_CONTACT", Severity.WARNING, _STAGE,
            f"S4: {n} face(s) or pair(s) of faces are as close on the reference, at the same "
            f"place, as no result may be without it, e.g. {contacts[0]['pair']} within "
            f"{d_ref:.3g} mm; excluded from the morph verdict",
            tuple(x for c in contacts[:10] for x in c["pair"]),
            measured=d_ref, unit="mm"))  # fmt: skip
    if r["verdict"] == CLEAR:
        return CriterionResult("S4", name, True, "pass", details, tuple(issues))
    if r["verdict"] == INTERSECTING:
        w = r["witnesses"][0] if r["witnesses"] else {}
        issues.append(
            Issue(
                "VALIDATION.SELF_INTERFERENCE_FLAGGED",
                Severity.ERROR,
                _STAGE,
                f"S4: verified self-intersection witness ({w.get('how')}) at "
                f"{w.get('witness')} (pair/face {w.get('pair') or w.get('face')})",
            )
        )
        return CriterionResult("S4", name, False, "fail", details, tuple(issues))
    why = "; ".join(str(x.get("how") or x.get("notes")) for x in r.get("reasons", [])[:3])
    issues.append(
        Issue(
            "VALIDATION.SELF_INTERFERENCE_INCONCLUSIVE",
            Severity.WARNING,
            _STAGE,
            f"S4: the relative check is inconclusive ({why})",
        )
    )
    return CriterionResult("S4", name, False, "inconclusive", details, tuple(issues))


def _s4(
    h: ShapeHandle, si_params: SIParams | None, cancel_check, relative: RelativeS4 | None = None
) -> CriterionResult:
    if relative is not None:
        out = _s4_relative(h, relative, si_params, cancel_check)
        if out is not None:
            return out
    k = check_self_interference(h)
    ind = absolute_s4(h, params=si_params, cancel_check=cancel_check)
    details = {"independent": ind, "verdict": ind["verdict"],
               "kernel": {"state": k.state, "n_reports": k.n_reports, "method": k.method,
                          "flagged_faces": list(k.flagged_faces), "detail": k.detail}}  # fmt: skip
    name = "no self-interference (independent three-valued check)"
    if ind["verdict"] == CLEAR:
        issues: tuple[Issue, ...] = ()
        if k.state == "flagged":
            issues = (Issue("VALIDATION.KERNEL_SI_FALSE_POSITIVE", Severity.INFO, _STAGE,
                            f"S4: the kernel analyzer reports {k.n_reports} self-interference(s) "
                            f"but the independent check is clear (margin "
                            f"{ind.get('margin_mm')} mm)", k.flagged_faces[:20]),)  # fmt: skip
        return CriterionResult("S4", name, True, "pass", details, issues)
    if ind["verdict"] == INTERSECTING:
        w = ind["witnesses"][0] if ind["witnesses"] else {}
        return _res("S4", name, False, details, "VALIDATION.SELF_INTERFERENCE_FLAGGED",
                    f"verified self-intersection witness ({w.get('how')}) at {w.get('witness')}",
                    k.flagged_faces)  # fmt: skip
    why = "; ".join(str(r.get("how") or r.get("notes")) for r in ind.get("reasons", [])[:3])
    issue = Issue(
        "VALIDATION.SELF_INTERFERENCE_INCONCLUSIVE",
        Severity.WARNING,
        _STAGE,
        f"S4: the independent check is inconclusive ({why}); kernel: {k.state}",
    )
    return CriterionResult("S4", name, False, "inconclusive", details, (issue,))


def degenerate_edges(sig) -> int:
    """Edges that are degenerate on every face they bound (a surface's pole: no geometry)."""
    return sum(1 for fl in sig.edge_flags if fl and all(deg for _, _, deg in fl))


def _canonical(sig, types) -> dict[str, Any]:
    """Order-independent topology invariants (used after an exchange format reordered ids).

    Degenerate edges are left out: an exchange format may add one where a surface collapses to
    a pole (the STEP reader closes a B-spline face's parameter gap there, SimJEB 166: 9 of them);
    it carries no geometry, so the solid is the same. Every edge with geometry, every face and
    wire and every vertex is compared as before."""
    keep = [k for k, fl in enumerate(sig.edge_flags) if not (fl and all(d for _, _, d in fl))]
    valence: dict[int, int] = {}
    for k in keep:
        for v in sig.edge_vertices[k]:
            valence[v] = valence.get(v, 0) + 1
    counts = dict(sig.counts)
    counts["edges"] = counts.get("edges", 0) - degenerate_edges(sig)
    return {
        "counts": counts,
        "face_types_wires": sorted(zip(types, sig.face_wires, strict=True)),
        "edge_incidence": sorted(
            (tuple(sorted((seam, deg) for _, seam, deg in sig.edge_flags[k])),
             len(sig.edge_flags[k])) for k in keep
        ),  # fmt: skip
        "vertex_valence": sorted(valence.values()),
    }


def _s5(h: ShapeHandle, ref: ShapeHandle, ordered: bool,
        types: tuple[str, ...] | None = None) -> CriterionResult:  # fmt: skip
    a, b = topology_signature(h), topology_signature(ref)
    diffs = [
        name
        for name in ("counts", "faces", "edges", "vertices", "edge_faces", "edge_flags",
                     "edge_vertices", "face_wires")
        if getattr(a, name) != getattr(b, name)
    ]  # fmt: skip
    details: dict[str, Any] = {"counts": a.counts, "reference_counts": b.counts,
                               "ordered_comparison": ordered, "differs_in": diffs}  # fmt: skip
    if not ordered:
        ca = _canonical(a, types if types is not None else h.index.surface_types)
        cb = _canonical(b, ref.index.surface_types)
        diffs = [k for k in ca if ca[k] != cb[k]]
        details["ids_in_same_order"] = not [
            name for name in ("edge_faces", "edge_vertices") if getattr(a, name) != getattr(b, name)
        ]
        details["differs_in"] = diffs
        details["degenerate_edges"] = [degenerate_edges(a), degenerate_edges(b)]
    return _res("S5", "topology equal to the reference", not diffs, details,
                "VALIDATION.TOPOLOGY_CHANGED", f"topology differs in {diffs}; counts "
                f"{a.counts} vs {b.counts}")  # fmt: skip


def _s6(h: ShapeHandle, tc: ToleranceContext, ref: ShapeHandle | None = None) -> CriterionResult:
    """Entity tolerances within the edge/vertex budget share.

    With a reference (VS5 deviation, 18 VS5 #1): what the morph *adds* is judged. For every
    entity id, ``max(result tolerance - reference tolerance, 0) <= tau`` (report 29; above
    ``0.25 tau``, a warning); the reference's own entity tolerances are inherited and cannot be
    removed by a morph. The absolute maxima are reported as well. Without a reference (Mode 1)
    the absolute maximum is compared.
    """
    t = tolerance_report(h)
    # policy of report 29: an entity tolerance is judged against the target itself (the final
    # accuracy); above its share of the budget (``edge_budget_mm``) it is a warning only
    limit = tc.target_mm
    share = tc.edge_budget_mm
    worst = {"vertex": t.vertex_arg, "edge": t.edge_arg, "face": t.face_arg}
    details: dict[str, Any] = {"vertex_max_mm": t.vertex_max, "edge_max_mm": t.edge_max,
                               "face_max_mm": t.face_max, "limit_mm": limit,
                               "worst_entities": worst}  # fmt: skip
    if ref is None:
        ok, measured, culprit = t.max_mm <= limit, t.max_mm, [e for e in worst.values() if e]
        message = f"max entity tolerance {t.max_mm:.3g} mm exceeds {limit:.3g} mm"
    else:
        res_t = {k.split(":", 1)[1]: v for k, v in entity_tolerances(h).items()}
        ref_t = {k.split(":", 1)[1]: v for k, v in entity_tolerances(ref).items()}
        excess = {k: max(v - ref_t.get(k, 0.0), 0.0) for k, v in res_t.items()}
        arg = max(excess, key=lambda k: excess[k], default="")
        measured = excess[arg] if arg else 0.0
        ok = measured <= limit
        culprit = [f"{h.index.prefix}:{arg}"] if arg and not ok else []
        details.update({
            "criterion": "increase over the reference tolerance of the same entity",
            "excess_max_mm": measured,
            "excess_worst_entity": f"{h.index.prefix}:{arg}" if arg else "",
            "reference_max_mm": max(ref_t.values(), default=0.0),
            "reference_tolerance_of_worst_mm": ref_t.get(arg, 0.0) if arg else 0.0,
            "result_tolerance_of_worst_mm": res_t.get(arg, 0.0) if arg else 0.0,
        })  # fmt: skip
        message = (
            f"entity tolerance increase over the reference {measured:.3g} mm exceeds "
            f"{limit:.3g} mm (absolute maximum {t.max_mm:.3g} mm)"
        )
    details["edge_share_mm"] = share
    res = _res("S6", "entity tolerances within the target", ok, details,
               "VALIDATION.ENTITY_TOLERANCE_EXCEEDED", message, culprit, measured, limit,
               unit="mm")  # fmt: skip
    if ok and measured > share:
        what = "largest entity tolerance" if ref is None else "entity tolerance increase"
        warn = Issue("VALIDATION.ENTITY_TOLERANCE_ABOVE_SHARE", Severity.WARNING, _STAGE,
                     f"S6: {what} {measured:.3g} mm is above its share "
                     f"{share:.3g} mm of the target (within the target {limit:.3g} mm)",
                     tuple(culprit or [details.get("excess_worst_entity", "")])[:1], measured,
                     share, "mm")  # fmt: skip
        res = CriterionResult(res.id, res.name, res.passed, res.status, res.details,
                              (*res.issues, warn))  # fmt: skip
    return res


def evaluate_strict(
    handle: ShapeHandle,
    reference: ShapeHandle,
    tolerance: ToleranceContext | None = None,
    *,
    criteria: Sequence[str] = ALL_CRITERIA,
    expected_solids: int | None = None,
    ordered_topology: bool = True,
    si_params: SIParams | None = None,
    cancel_check: Callable[[], None] | None = None,
    s4_relative: RelativeS4 | None = None,
    surface_types: tuple[str, ...] | None = None,
    s4_shape: ShapeHandle | None = None,
) -> StrictReport:
    """Evaluate the requested criteria of S1-S6 (each reported separately).

    ``expected_solids`` defaults to the number of solids of ``reference`` (one per input body).
    S6 needs ``tolerance``. ``ordered_topology=False`` compares order-independent invariants
    (counts, face types and wire counts, edge incidences, vertex valences) instead of ids by
    ``MapShapes`` index; it is for shapes re-read from an exchange format, which may renumber
    entities. The default compares ids and adjacency by index. ``s4_relative`` switches S4 to
    the check relative to the reference (P5.1, ``validation.selfint_rel``); if one of its
    premises fails, the absolute check runs. ``surface_types`` replaces
    ``handle``'s face types in the order-independent S5 (the STEP round trip: a representation
    the exchange changed, verified there). ``s4_shape``: the same shape with other tolerances, on
    which S4 is judged (the STEP round trip: proven ones instead of the reader's).
    """
    exp = len(reference.index.solids) if expected_solids is None else expected_solids
    out = []
    for cid in criteria:
        if cid == "S1":
            out.append(_s1(handle))
        elif cid == "S2":
            out.append(_s2(handle, reference, ordered_topology))
        elif cid == "S3":
            out.append(_s3(handle, exp, reference))
        elif cid == "S4":
            out.append(_s4(s4_shape or handle, si_params, cancel_check, s4_relative))
        elif cid == "S5":
            out.append(_s5(handle, reference, ordered_topology, surface_types))
        elif cid == "S6":
            if tolerance is None:
                raise ValueError("S6 needs a ToleranceContext")
            out.append(_s6(handle, tolerance, reference))
        else:
            raise ValueError(f"unknown criterion {cid!r}")
    return StrictReport(tuple(out))
