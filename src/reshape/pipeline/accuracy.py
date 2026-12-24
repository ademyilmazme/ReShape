"""What a Mode 1 run knows about the accuracy of its result, each quantity by itself (report 38).

- **Reconstruction to mesh**: the distance between the result and the triangles. Measured (or
  zero by construction for a faceted solid). It says how well the *mesh* was reproduced.
- **Mesh discretisation uncertainty**: how far the original surface may lie from the triangles
  between their vertices (``recon.meshlimit``). Always an estimate.
- **Reconstruction to the original CAD**: what a user wants to know. Mode 1 has no original, so
  it is never measured here, only estimated from the first two.
- **Certified accuracy**: what is proven. Against the original nothing can be: a chamfer and a
  fillet of one strip of facets are the same mesh.
- **Estimated accuracy**: the same question answered with the estimate, marked as such.

A solid that follows the facets has distance zero to the mesh and is as far from the original as
the mesh is: distance to the mesh alone never makes an accuracy verdict pass (``assess``). The
estimate only withholds a verdict; it never grants one.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..core.issues import Issue, Severity
from ..core.tolerance import LOCAL_FRACTION, TIERS_MM, ToleranceContext, Verdict
from ..recon.accept import EXPLAINED
from ..reference.estimate import ShapeDeviation

_ASSUMES = [
    "the mesh vertices lie on the original surface (within the coordinate quantisation)",
    "a confirmed crease of the mesh is a crease of the original",
    "the original has no detail smaller than the facets",
]
NAMED = 3  # rows of strips that a message names
_NOT_CERTIFIED = (
    "the mesh holds the original only at its vertices; different parts share one mesh, so no "
    "bound on the distance to the original follows from it"
)


def assess(dev: ShapeDeviation, limit: dict[str, Any] | None, tc: ToleranceContext, *,
           level: str, quantisation_mm: float
           ) -> tuple[ShapeDeviation, dict[str, Any]]:  # fmt: skip
    """``dev`` (the result against the mesh) with its verdicts as claims about the part, and the
    report's ``accuracy`` section. ``limit``: ``reconstruct``'s ``mesh_limit``.

    A pass is withheld (``NOT_RESOLVABLE``) where the estimated chord error of the facets the
    result was not fitted over (all of a faceted solid's; regions kept as facets or fitted by a
    surface the vertices do not vouch for) exceeds the target. A failure of a complete CAD model
    becomes ``NOT_RESOLVABLE`` where every vertex holds the target and the deviation is no larger
    than the chord error of the facets: the mesh cannot tell, in either direction. A partial one
    replaces the mesh itself, so there the chord error has to explain the deviation place by place
    (``recon.accept.beyond_chords``), but for the share a deviation may always have. Below the floor
    the mesh confirms nothing, but it still refutes: a deviation above the floor and the chord
    error, on more than that share of the points and of the mesh, is a failure. No estimate is
    below what the facets leave of the measured deviation.

    Neighbouring flat strips that turn the same way may be the mesh of a round face: how far that
    would be from them is stated (``if_strips_are_round_mm``) and part of the upper estimate."""
    target = tc.target_mm
    if not limit:
        return dev, {}
    whole = limit["mesh"]
    open_ = whole if level == "faceted" else limit["unsupported"]
    kept = whole if level == "faceted" else limit["kept_facets"]
    vertices = dev.mesh_to_result.upper_mm
    chord = whole["max_mm"]

    known = level in ("analytic", "analytic_freeform") or (
        level == "mixed" and limit.get("beyond_chords_share", 1.0) <= LOCAL_FRACTION)  # fmt: skip

    def explained(mm: float) -> bool:
        return known and vertices <= mm < chord and dev.combined.lower_mm <= EXPLAINED * chord

    failed = dev.verdict is Verdict.FAIL and (dev.over_fraction or 0.0) > LOCAL_FRACTION
    by_mesh = failed and explained(target)

    def refuted(mm: float) -> bool:
        share = min(dev.over_fraction or 0.0, limit.get("beyond_chords_share", 0.0))
        return share > LOCAL_FRACTION and dev.combined.lower_mm > max(
            mm, tc.floor_for(mm), EXPLAINED * chord)  # fmt: skip

    def claim(v: Verdict, mm: float) -> Verdict:
        if v is Verdict.NOT_RESOLVABLE and refuted(mm):
            return Verdict.FAIL
        if v is Verdict.PASS and open_["max_mm"] > mm:
            return Verdict.NOT_RESOLVABLE
        if v is Verdict.FAIL and by_mesh and explained(mm):
            return Verdict.NOT_RESOLVABLE
        return v

    verdict = claim(dev.verdict, target)
    judged = replace(dev, verdict=verdict,
                     tier_verdicts={k: claim(v, TIERS_MM[k]) for k, v in
                                    dev.tier_verdicts.items()})  # fmt: skip
    cause = None
    if verdict is Verdict.NOT_RESOLVABLE:
        cause = "chord_error_of_the_mesh" if by_mesh else "result_follows_a_coarse_mesh"
        if dev.verdict is Verdict.NOT_RESOLVABLE:
            cause = "floor"
    # The original is about as far from facets as the surface their angles suggest, also where a
    # face was fitted that their vertices do not vouch for: 16 flat faces on a round pin. Such a
    # face can be as far from the original as both distances together.
    estimate = apart = max(vertices, open_["max_mm"], dev.combined.upper_mm - chord)
    assumes = "the fitted surfaces are the part's own"
    if open_["facets"] > kept["facets"]:
        apart = max(apart, dev.result_to_mesh.upper_mm + open_["max_mm"])
        assumes += " where the mesh vertices vouch for them"
    rows = whole.get("strips_that_may_be_round", [])
    as_round = max((r["max_mm"] for r in rows), default=0.0)
    apart = max(apart, as_round)
    faceted = level == "faceted"
    section = {
        "statement": "The distance to the mesh is no accuracy of the part: a solid built from "
                     "the facets is at distance zero from them. The original CAD is not an "
                     "input of Mode 1; every number against it is an estimate.",
        "reconstruction_to_mesh": {
            "max_mm": dev.combined.upper_mm, "vertices_max_mm": vertices,
            "basis": "exact" if faceted else dev.combined.basis,
            "verdict_at_target": dev.verdict.value, "method": dev.combined.method},
        "mesh_discretisation": {
            "max_mm": chord, "area_share_above_target": whole["area_share_above_target"],
            "quantisation_mm": quantisation_mm, "basis": "estimated",
            "facets_the_result_follows": open_,
            "strips_taken_as_chamfers": limit.get("strips_as_chamfers", 0),
            "strips_that_may_be_round": rows,
            "method": "regions on an analytic surface that their vertices vouch for: its "
                      "distance from the facets; elsewhere the least curved surface that "
                      "explains the angles between the facets",
            "assumes": _ASSUMES},
        "reconstruction_to_original": {
            "measured_mm": None, "estimated_mm": estimate + quantisation_mm,
            "estimated_upper_mm": apart + quantisation_mm, "basis": "estimated",
            "if_strips_are_round_mm": as_round,
            "assumes": None if faceted else assumes,
            "verdict_at_target": verdict.value, "not_resolvable_because": cause},
        "certified": {
            "against_mesh_mm": 0.0 if faceted else None,
            "against_original_mm": None, "why_not": _NOT_CERTIFIED},
    }  # fmt: skip
    return judged, section


def _named(rows: list[dict[str, Any]]) -> str:
    """The rows of strips that may be round, the farthest off first: how many strips, where, their
    regions and the distance."""
    rows = sorted(rows, key=lambda r: -r["max_mm"])
    text = "; ".join(
        f"{len(r['regions'])} near ({', '.join(f'{x:.4g}' for x in r['at'])}), regions "
        f"{', '.join(map(str, r['regions']))}: about {r['max_mm']:.2g} mm" for r in rows[:NAMED]
    )  # fmt: skip
    return text + (f"; and {len(rows) - NAMED} more" if len(rows) > NAMED else "")


def unresolved_issue(section: dict[str, Any], tc: ToleranceContext) -> Issue | None:
    """The warning of a result whose accuracy the mesh cannot verify: what is known, what is not,
    and what would help. The geometry is delivered with it. Where the verdict stands, the warning
    of the flat strips that may be a round face farther from them than the target."""
    if not section:
        return None
    if section["reconstruction_to_original"]["verdict_at_target"] != Verdict.NOT_RESOLVABLE.value:
        far = [r for r in section["mesh_discretisation"]["strips_that_may_be_round"]
               if r["max_mm"] > tc.target_mm]  # fmt: skip
        if not far:
            return None
        return Issue("VALIDATION.STRIPS_MAY_BE_ROUND", Severity.WARNING, "deviation",
                     "neighbouring flat strips that turn the same way are built as chamfers. A "
                     "round face meshed with as many strips has the same mesh and would be "
                     f"farther from them than the target {tc.target_mm:.3g} mm (estimated): "
                     f"{_named(far)}. Compare these faces with the part, or use a finer mesh",
                     measured=max(r["max_mm"] for r in far), limit=tc.target_mm,
                     unit="mm")  # fmt: skip
    mesh, part = section["reconstruction_to_mesh"], section["mesh_discretisation"]
    cause = section["reconstruction_to_original"]["not_resolvable_because"]
    t = f"{tc.target_mm:.3g} mm"
    if cause == "floor":
        x = tc.floor_mm
        why = (f"the target {t} is below the floor {x:.3g} mm of this mesh (its faceting error "
               "from the angles of all facets, which also counts shallow creases); region by "
               f"region the estimate is {part['max_mm']:.3g} mm, which grants no pass")  # fmt: skip
    elif cause == "chord_error_of_the_mesh":
        x = part["max_mm"]
        why = (f"the result holds every mesh vertex within {mesh['vertices_max_mm']:.3g} mm, "
               f"but the facets themselves lie up to about {x:.3g} mm from the surface through "
               f"them (estimated): the mesh cannot confirm {t}")  # fmt: skip
    else:
        followed = part["facets_the_result_follows"]
        x = followed["max_mm"]
        why = (f"the result follows facets that may lie up to about {x:.3g} mm from the "
               f"original surface (estimated; {100 * followed['area_share_above_target']:.2g} % "
               f"of the area above {t}); its distance to the mesh, {mesh['max_mm']:.3g} mm, "
               "does not show that")  # fmt: skip
    return Issue("VALIDATION.ACCURACY_NOT_RESOLVABLE", Severity.WARNING, "deviation",
                 f"accuracy against the original part not verified: {why}. The solid is "
                 "delivered; use a finer mesh to verify it, or a target the mesh resolves",
                 measured=x, limit=tc.target_mm, unit="mm")  # fmt: skip


def accuracy_lines(section: dict[str, Any]) -> list[str]:
    """The section in words, one quantity per line (CLI, ``report.md`` and GUI)."""
    if not section:
        return []
    mesh, part = section["reconstruction_to_mesh"], section["mesh_discretisation"]
    orig, cert = section["reconstruction_to_original"], section["certified"]
    how = "exact, by construction" if mesh["basis"] == "exact" else "measured at samples"
    verdict = {"pass": "within the target",
               "fail": "not claimed: the distance to the mesh is above the target",
               "not_resolvable": "not verifiable from this mesh"}.get(
                   orig["verdict_at_target"], orig["verdict_at_target"])  # fmt: skip
    if orig["not_resolvable_because"] == "floor":
        verdict = "not verified: the target is below the mesh's floor"
    given = f" if {orig['assumes']}" if orig["assumes"] else ""
    most = ("" if orig["estimated_upper_mm"] <= orig["estimated_mm"] else
            f"; {orig['estimated_upper_mm']:.3g} mm if every deviation adds up")  # fmt: skip
    proven = ("none against the original CAD" if cert["against_mesh_mm"] is None else
              "identical to the mesh; none against the original CAD")  # fmt: skip
    strips = part.get("strips_taken_as_chamfers", 0)
    narrow = [f"narrow strips taken as chamfers: {strips} (a rounded edge meshed with one strip "
              "looks the same)"] if strips else []  # fmt: skip
    rows = part.get("strips_that_may_be_round", [])
    if rows:
        narrow.append("distance if neighbouring flat strips are the mesh of a round face: "
                      f"{_named(rows)}")  # fmt: skip
    return [
        f"distance to the mesh: {mesh['max_mm']:.3g} mm ({how})",
        f"mesh discretisation uncertainty: about {part['max_mm']:.3g} mm (estimated; "
        f"{100 * part['area_share_above_target']:.2g} % of the area above the target)",
        f"distance to the original CAD: about {orig['estimated_mm']:.3g} mm{given} "
        f"(estimated{most}; {verdict})",
        f"certified accuracy: {proven}",
        *narrow,
    ]


__all__ = ["accuracy_lines", "assess", "unresolved_issue"]
