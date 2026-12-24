"""STEP export and re-import check (criterion 4.10, architecture 14 section 2).

The result is written as STEP (mm), read back, and compared with the in-memory result:

- the strict predicate S1-S5 on the re-imported shape (S5 order-independent, against the
  in-memory result: STEP may renumber entities);
- equal topology counts;
- relative volume and area difference (stated integrator precision);
- the maximum vertex position difference, vertices matched by ``MapShapes`` order. The match is
  verified: if the order does not reproduce positions within the limit, vertices are matched by
  nearest neighbour instead and the method is recorded;
- how far the surface of every face lies from that of the same face in memory (report 39,
  ``surfaces``). Where the order of the entities is not reproduced, the faces are told by the
  middles of their edges.

Passing needs vertex and surface deviations <= ``LIMIT_MM`` (1e-6 mm) and no failing criterion; an
``inconclusive`` S4 on the re-imported shape is reported (``inconclusive``), not a failure.
Volume and area must agree within ``max(1e-6 relative, A t)`` and ``max(1e-6 relative, L t)``
with ``t`` the largest entity tolerance of the in-memory result, ``A`` its area and ``L`` its
total edge length (VS2: the STEP reader re-derives edge geometry within the entity
tolerances; a morphed aerofoil changed its volume by 6e-6 relative, a mean shift of 1e-5 mm).
The vertex comparison is exact at the vertices; it is not a distance between the surfaces
between vertices (no sampling is claimed).

P5.1: with a relative S4 context the re-imported shape is judged relative to the same base,
reusing the reference-side work. A similarity result becomes the base of its own round trip. If
the entity order is not reproduced (vertex positions in order, incidences, wires), the absolute
check runs instead (``s4_mode`` says which).

Report 35: the STEP reader may add degenerate edges where a B-spline face collapses to a pole
(no geometry; S5 already leaves them out). They no longer force the absolute check: the other
edges must keep their order, faces, flags and vertices, and the relative check reads the
re-imported shape through the edge map (``RelativeS4.edge_map``). The S4 verdict of an
identical shape is reused for a similarity result as for a morph (``_carry_rule``). A face
type the exchange changed for the same surface (a self-intersecting torus written as a surface
of revolution) counts as unchanged in S5 when the re-imported surface is within ``LIMIT_MM``
(``_representation``, listed in the report).

Report 39: every edge of the re-imported shape is bounded against its faces over its whole
length (``kernel.certify``, section ``shared_boundary``); the edge tolerances a STEP reader
assigns come from a few points and are often smaller than the distance between them. S4 therefore
reads the re-imported shape with the proven distances as its tolerances (``kernel.stated``, no
geometry changes; ``s4_tolerances``): with the reader's it asked more beside some edges than of
the shape that was written. The reader also fits many trimming curves anew, within the precision
the file declares: mostly only their parameter, but a few run up to a hundredth of a millimetre
beside the written ones or stop short of the corner. The faces it left as they were (``_unchanged``,
64 to 98 % of them on 16 SimJEB results) keep what S4 showed of them; the others and their pairs
are examined again.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..core.errors import KernelError
from ..core.issues import Issue, Severity
from ..kernel import (
    MASS_EPS,
    MASS_FINE_EPS,
    ShapeHandle,
    StepWriteInfo,
    area_precision,
    bounding_box,
    edge_length,
    entity_tolerances,
    mass_memo,
    read_step,
    tolerance_report,
    topology_signature,
    vertex_positions,
    volume_precision,
    write_step,
)
from ..kernel.certify import boundary_spans, span_summary
from ..kernel.facegeom import (
    edge_points,
    face_pair_deviation,
    surface_deviation,
    surface_distance,
    trim_change,
)
from ..kernel.stated import stated
from .exact import settle
from .hullsep import CLEAR
from .selfint import SIParams
from .selfint_rel import RelativeS4, rebased
from .sharedband import TOUCH_MM
from .strict import StrictReport, degenerate_edges, evaluate_strict

LIMIT_MM = 1e-6
MASS_REL_LIMIT = 1e-6


@dataclass(frozen=True, slots=True)
class RoundtripReport:
    passed: bool
    write: StepWriteInfo
    strict: StrictReport
    counts_equal: bool
    counts: dict[str, int]
    counts_reimported: dict[str, int]
    vertex_deviation_mm: float
    vertex_match: str  # "mapshapes_order" or "nearest_neighbour"
    volume_rel_diff: float
    area_rel_diff: float
    reasons: tuple[str, ...]
    issues: tuple[Issue, ...]
    reimported: ShapeHandle | None = None
    inconclusive: tuple[str, ...] = ()
    mass_limits: tuple[float, float] = (MASS_REL_LIMIT, MASS_REL_LIMIT)
    s4_mode: str = "absolute"  # "relative" (P5.1) or why the absolute check ran
    representation: tuple = ()  # report 35: face types the exchange changed, surface verified
    boundary: dict[str, Any] | None = None  # report 39: every edge of the re-imported shape
    s4_tolerances: dict[str, Any] | None = None  # report 39: the reader's -> the proven ones
    mass_eps: float = MASS_EPS  # the relative precision of the integrals of volume and area
    surfaces: dict[str, Any] | None = None  # report 39: every surface against the one in memory

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "file": self.write.name,
            "schema": self.write.schema,
            "sha256": self.write.sha256,
            "size_bytes": self.write.size_bytes,
            "strict_S1_S5": self.strict.to_dict(),
            "counts_equal": self.counts_equal,
            "counts": self.counts,
            "counts_reimported": self.counts_reimported,
            "vertex_deviation_mm": self.vertex_deviation_mm,
            "vertex_deviation_limit_mm": LIMIT_MM,
            "vertex_match": self.vertex_match,
            "volume_rel_diff": self.volume_rel_diff,
            "area_rel_diff": self.area_rel_diff,
            "mass_rel_limit_volume_area": list(self.mass_limits),
            "integrator_eps_relative": self.mass_eps,
            "reasons": list(self.reasons),
            "inconclusive_criteria": list(self.inconclusive),
            "s4_mode": self.s4_mode,
            "representation_changed": list(self.representation),
            "shared_boundary": self.boundary,
            "s4_tolerances": self.s4_tolerances,
            "surfaces": self.surfaces,
        }


def _vertex_deviation(a: np.ndarray, b: np.ndarray) -> tuple[float, str]:
    if len(a) == len(b) and len(a):
        d = float(np.linalg.norm(a - b, axis=1).max())
        if d <= LIMIT_MM:
            return d, "mapshapes_order"
    if not len(a) or not len(b):
        return float("inf"), "nearest_neighbour"
    d1 = cKDTree(b).query(a)[0].max()
    d2 = cKDTree(a).query(b)[0].max()
    return float(max(d1, d2)), "nearest_neighbour"


CARRY_MM = 1e-7  # surface agreement (exact bound) for reusing S4 after the round trip
TRIM_CARRY_MM = 0.25 * TOUCH_MM  # ... and of the trimming curves, sideways (sampled)
END_CARRY_MM = 1e-3  # ... and of their ends: a chord that long is within 2.5e-6 mm of its arc
TOL_GROWTH_MM = 2.5e-4  # edge tolerance growth allowed then (a quarter of the 1 um clear margin)


def _is_degenerate(fl) -> bool:
    return bool(fl) and all(deg for _, _, deg in fl)


def edge_map_without_degenerate(a, b) -> tuple[tuple[int, ...] | None, tuple[int, ...], str]:
    """Edges of ``a`` (in-memory) -> edges of ``b`` (re-imported) when ``b`` differs only by
    degenerate edges the STEP reader added at surface poles (report 35: 2-13 per SimJEB result;
    no geometry, ``strict._canonical``) and keeps every other edge in order with the same faces,
    seam/degenerate flags and vertices. Returns ``(map, added, "")``, or ``(None, (), why)``."""
    keys = ("faces", "vertices", "shells", "solids")
    if any(a.counts.get(k) != b.counts.get(k) for k in keys) or a.face_wires != b.face_wires:
        return None, (), "counts or wires per face differ"

    def sig(s, e):
        return s.edge_faces[e], s.edge_flags[e], s.edge_vertices[e]

    m: dict[int, int] = {}
    ka = [e for e, fl in enumerate(a.edge_flags) if not _is_degenerate(fl)]
    kb = [e for e, fl in enumerate(b.edge_flags) if not _is_degenerate(fl)]
    if len(ka) != len(kb):
        return None, (), "edges with geometry added or removed"
    for x, y in zip(ka, kb, strict=True):
        if sig(a, x) != sig(b, y):
            return None, (), "edges with geometry differ in order, faces, flags or vertices"
        m[x] = y
    deg_b = [e for e, fl in enumerate(b.edge_flags) if _is_degenerate(fl)]
    for x, fl in enumerate(a.edge_flags):  # the in-memory result's own degenerate edges
        if _is_degenerate(fl):
            used = set(m.values())
            y = next((y for y in deg_b if y not in used and sig(b, y) == sig(a, x)), None)
            if y is None:
                return None, (), "an in-memory degenerate edge is missing after re-import"
            m[x] = y
    used = set(m.values())
    added = tuple(y for y in deg_b if y not in used)
    return tuple(m[x] for x in range(len(a.edge_flags))), added, ""


def _unchanged(result: ShapeHandle, back: ShapeHandle, dev,
               emap: tuple[int, ...] | None) -> frozenset[int]:  # fmt: skip
    """Faces of ``back`` that are those of ``result``: the surface within ``CARRY_MM`` (exact
    bound), the trimming curves within ``TRIM_CARRY_MM`` sideways, their ends within
    ``END_CARRY_MM`` (both compared at points)."""
    try:
        aside, ends = trim_change(result, back, emap)
    except KernelError:
        return frozenset()
    return frozenset(k for k, (d, basis) in enumerate(dev)
                     if basis == "exact" and d <= CARRY_MM
                     and aside[k] <= TRIM_CARRY_MM and ends[k] <= END_CARRY_MM)  # fmt: skip


def _carry_rule(result: ShapeHandle, back: ShapeHandle, rel: RelativeS4, tol: dict,
                kept: frozenset[int], emap: tuple[int, ...] | None,
                added: tuple[int, ...]) -> bool:  # fmt: skip
    """Is ``back`` the same shape as ``result`` (every face ``_unchanged``) with no
    tolerance looser by more than ``TOL_GROWTH_MM``? Then S4 of ``result`` holds for ``back``:
    every pair it certified is ``clear_margin`` (4 x ``TOL_GROWTH_MM``) apart; a similarity's
    pairs closer than that are images of reference contacts (D2), so its scale must keep a
    ``clear_margin`` gap above the allowed change. The trimming curves have to be the same as
    well (``TRIM_CARRY_MM``, beside a shared edge the faces are only shown to be ``TOUCH_MM``
    apart): the reader computes most of them anew, up to an edge's tolerance away (report 37).
    Pairs that open from a corner by less than that (``sharedband.opening``) are not covered by
    this: they have to be clear on ``back`` by themselves (``exact.settle``)."""
    if rel.kind == "similarity":
        scale = abs(float(np.linalg.det(np.asarray(rel.similarity, float)))) ** (1.0 / 3.0)
        if not scale * SIParams().clear_margin > 2.0 * (CARRY_MM + TOL_GROWTH_MM):
            return False
    if len(kept) != len(result.index.faces):
        return False
    res_tol = entity_tolerances(result)
    rid, bid = result.index.edges, back.index.edges
    m = emap if emap is not None else tuple(range(len(rid)))
    if not all(tol[bid[m[e]]] <= res_tol[rid[e]] + TOL_GROWTH_MM for e in range(len(rid))):
        return False
    if added:  # the added edges sit on vertices: none of those looser
        rv, bv = result.index.vertices, back.index.vertices
        sig = topology_signature(back)
        if not all(tol[bv[v]] <= res_tol[rv[v]] + TOL_GROWTH_MM for v in range(len(rv))):
            return False
        if not all(tol[bid[y]] <= res_tol[rv[v]] + TOL_GROWTH_MM
                   for y in added for v in sig.edge_vertices[y]):  # fmt: skip
            return False
    try:
        opened = (rel.cache["s4_out"].get("hull") or {}).get("opened", [])
        return not opened or settle(back, [], [(i - 1, j - 1) for i, j in opened], SIParams(),
                                    lambda: None)["verdict"] == CLEAR  # fmt: skip
    except KernelError:
        return False


def _relative_after_roundtrip(result: ShapeHandle, back: ShapeHandle, rel: RelativeS4,
                              how: str, dev) -> tuple[RelativeS4 | None, str]:  # fmt: skip
    """Context for ``back`` and ``"relative"``, or ``None`` and why the entity order is not
    shown to be reproduced (vertex positions in order, same incidences, wires, flags).
    Degenerate edges added by the STEP reader are left out of the comparison and the other
    edges mapped (``RelativeS4.edge_map``; report 35). ``dev``: ``surface_deviation``."""
    if dev is None:
        return None, f"absolute: vertex match {how}"
    a, b = topology_signature(result), topology_signature(back)
    emap: tuple[int, ...] | None = None
    added: tuple[int, ...] = ()
    if back.index.counts == result.index.counts:
        diff = [n for n in ("edge_faces", "edge_flags", "edge_vertices", "face_wires")
                if getattr(a, n) != getattr(b, n)]  # fmt: skip
        if diff:
            return None, f"absolute: re-imported entity order differs in {diff}"
    else:
        emap, added, why = edge_map_without_degenerate(a, b)
        if emap is None:
            return None, f"absolute: re-imported topology differs ({why})"
    mode = "relative" if emap is None else (
        f"relative: {len(added)} degenerate edge(s) added by the STEP reader left out, the "
        "other edges mapped")  # fmt: skip
    tol = entity_tolerances(back)
    kept = _unchanged(result, back, dev, emap)
    prev = rel.cache.get("s4_out") if rel.kind in ("morph", "similarity") else None
    if prev is not None and _carry_rule(result, back, rel, tol, kept, emap, added):
        rel.cache["carry_note"] = (
            f"STEP round trip: every re-imported surface lies within {CARRY_MM:g} mm of the "
            "in-memory one (exact bound: pole and knot rounding of the same B-spline, or frame "
            f"and radii of the same analytic type), its trimming curves within "
            f"{TRIM_CARRY_MM:.2g} mm (sideways, at points) and no edge tolerance grew by more than "
            f"{TOL_GROWTH_MM:g} mm (a quarter of the clear margin), so its S4 verdict is reused"
            + (f"; {len(added)} degenerate edge(s) added by the reader (no geometry), their "
               "vertex tolerances not looser" if added else "")
        )  # fmt: skip
        return dataclasses.replace(rel, carried=prev), mode
    # another surface type or parametrisation: (u, v) does not name the same material point
    loose = frozenset(k for k, (d, _) in enumerate(dev) if not d <= TOL_GROWTH_MM)
    if rel.kind == "similarity":
        return rebased(result, emap, loose), mode
    return rel.read_again(emap, loose, kept), mode


EXCHANGED_TYPES = {("torus", "revolution")}  # in memory -> re-imported, same surface


def _representation(result: ShapeHandle, back: ShapeHandle):
    """Face types of ``back`` for S5, with a representation the STEP exchange changed put back
    (report 35, SimJEB 446: a self-intersecting torus, minor radius above the major one, is
    written as a surface of revolution), only for a face whose re-imported face lies within
    ``LIMIT_MM`` of the in-memory one both ways (exact distances at the nodes of each face's
    tessellation: the two parametrise the surface differently). ``(None, [])`` otherwise."""
    ta, tb = result.index.surface_types, back.index.surface_types
    if len(ta) != len(tb):
        return None, []
    swap = [k for k in range(len(ta)) if (ta[k], tb[k]) in EXCHANGED_TYPES]
    if not swap:
        return None, []
    defl = 1e-3 * bounding_box(result).diagonal
    dev = {k: face_pair_deviation(result, k, back, k, defl) for k in swap}
    ok = [k for k in swap if dev[k] <= LIMIT_MM]
    if not ok:
        return None, []
    types = list(tb)
    for k in ok:
        types[k] = ta[k]
    return tuple(types), [{"face": k + 1, "in_memory": ta[k], "reimported": tb[k],
                           "face_deviation_mm": dev[k],
                           "basis": "exact at the tessellation nodes of both faces"}
                          for k in ok]  # fmt: skip


@mass_memo()
def check_step_roundtrip(
    result: ShapeHandle, path: str | Path, *, cancel_check=None,
    s4_relative: RelativeS4 | None = None,
    criteria: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5"),
) -> RoundtripReport:  # fmt: skip
    """Write ``result`` to ``path`` as STEP, re-import it and run the comparison (``criteria``
    of the strict predicate on the re-imported shape; Mode 1 checks S4 itself)."""
    info = write_step(result, path)
    back = read_step(path, stage="roundtrip").handle
    dev, how = _vertex_deviation(vertex_positions(result), vertex_positions(back))
    in_order = how == "mapshapes_order" and len(result.index.faces) == len(back.index.faces)
    moved = surface_deviation(result, back) if in_order else None
    spans = _spans(back)
    judged, proven = _proven(back, spans) if "S4" in criteria else (back, None)
    rel, s4_mode = None, "absolute"
    if s4_relative is not None:
        rel, s4_mode = _relative_after_roundtrip(result, judged, s4_relative, how, moved)
    types, changed = _representation(result, back)
    strict = evaluate_strict(
        back, result, criteria=criteria, ordered_topology=False,
        cancel_check=cancel_check, s4_relative=rel, surface_types=types, s4_shape=judged,
    )  # fmt: skip
    # degenerate edges (a surface's pole, no geometry) may be added by the STEP reader: the counts
    # compared are those of the entities with geometry (``strict._canonical``)
    def _counts(h: ShapeHandle) -> dict[str, int]:
        c = dict(h.index.counts)
        c["edges"] -= degenerate_edges(topology_signature(h))
        return c

    equal = _counts(back) == _counts(result)
    (dv, da), (lim_v, lim_a), eps = _mass_change(result, back)
    reasons = []
    if strict.failed():
        reasons.append(f"strict predicate failed on the re-imported shape: {strict.failed()}")
    if not equal:
        reasons.append(f"topology counts differ: {result.index.counts} vs {back.index.counts}")
    if not dev <= LIMIT_MM:
        reasons.append(f"vertex deviation {dev:.3g} mm > {LIMIT_MM:g} mm")
    surfaces, off = _surfaces(result, back, moved)
    reasons += off
    if dv > lim_v or da > lim_a:
        reasons.append(f"volume/area relative difference {dv:.3g}/{da:.3g} > {lim_v:.3g}/"
                       f"{lim_a:.3g}")  # fmt: skip
    passed = not reasons
    issues = ()
    if not passed:
        issues = (
            Issue(
                "IO.STEP_ROUNDTRIP_MISMATCH", Severity.ERROR, "roundtrip", "; ".join(reasons),
                measured=dev, limit=LIMIT_MM, unit="mm",
            ),
        )  # fmt: skip
    return RoundtripReport(
        passed, info, strict, equal, result.index.counts, back.index.counts, dev, how, dv, da,
        tuple(reasons), issues, back, strict.inconclusive(), (lim_v, lim_a), s4_mode,
        tuple(changed), None if spans is None else span_summary(*spans), proven, eps, surfaces,
    )  # fmt: skip


def _same_faces(a: ShapeHandle, b: ShapeHandle) -> list[int] | None:
    """The face of ``b`` that each face of ``a`` came back as, whatever the order: the one whose
    edges have the same middles. ``None`` when these do not tell."""
    mids, outlines = [], []
    for h in (a, b):
        sig, of = topology_signature(h), [[] for _ in h.index.faces]
        for e, (faces, flags) in enumerate(zip(sig.edge_faces, sig.edge_flags, strict=True)):
            if not _is_degenerate(flags):
                for f in set(faces):
                    of[f].append(len(mids))
                mids.append(edge_points(h, e, 3)[1][1])
        outlines.append(of)
    n, near = len(mids), cKDTree(mids).query_pairs(LIMIT_MM, output_type="ndarray")
    same = coo_matrix((np.ones(len(near)), (near[:, 0], near[:, 1])), (n, n))
    name = connected_components(same, directed=False)[1]
    here, there = ([tuple(sorted(name[of])) for of in x] for x in outlines)
    found = {key: k for k, key in enumerate(there)}
    match = [found.get(key, -1) for key in here]
    return match if sorted(match) == list(range(len(there))) else None


def _surfaces(result: ShapeHandle, back: ShapeHandle, moved) -> tuple[dict[str, Any], list[str]]:
    """The section ``surfaces`` and what fails: a face farther than ``LIMIT_MM`` from the one that
    was written. ``moved``: ``surface_deviation``, which compares equal parameters; what is
    farther there is compared once more without them (``surface_distance``)."""
    match = range(len(back.index.faces))
    if moved is None:
        match = _same_faces(result, back)
        if match is None:
            why = "another order, and the edges do not tell which face is which"
            return {"compared": 0, "why": why}, []
        moved = surface_deviation(result, back, match=match)
    defl = 1e-3 * bounding_box(result).diagonal
    moved = [x if x[0] <= LIMIT_MM else surface_distance(result, k, back, match[k], defl)
             for k, x in enumerate(moved)]  # fmt: skip
    off = np.array([d for d, _basis in moved])
    k = int(np.argmax(off)) if len(off) else 0
    out = {"compared": len(off), "max_mm": float(off.max(initial=0.0)), "face": k + 1,
           "limit_mm": LIMIT_MM, "exact": sum(basis == "exact" for _, basis in moved)}  # fmt: skip
    bad = np.flatnonzero(~(off <= LIMIT_MM))
    why = [f"{len(bad)} face(s) of the re-imported shape lie off the written ones, face {k + 1} "
           f"by up to {off[k]:.3g} mm > {LIMIT_MM:g} mm"] if len(bad) else []  # fmt: skip
    return out, why


def _mass_change(result: ShapeHandle, back: ShapeHandle):
    """Relative differences of volume and area, what the stated tolerances allow for them, and the
    precision of the integrals: the fine one where less than 100 times ``MASS_EPS`` is allowed."""

    def mass(h: ShapeHandle, eps: float) -> tuple[float, float]:
        return volume_precision(h, eps).value, area_precision(h, eps).value

    eps, (v, a) = MASS_EPS, mass(result, MASS_EPS)
    t = tolerance_report(result).max_mm
    limits = (max(MASS_REL_LIMIT, a * t / abs(v)),
              max(MASS_REL_LIMIT, edge_length(result) * t / abs(a)))  # fmt: skip
    if min(limits) < 100.0 * eps:
        eps = MASS_FINE_EPS
        v, a = mass(result, eps)
    w, b = mass(back, eps)
    return (abs(w - v) / abs(v), abs(b - a) / abs(a)), limits, eps


def _spans(back: ShapeHandle):
    """Every edge of the re-imported shape against its faces (``kernel.certify``); ``None`` when
    the kernel cannot read one of its curves (the other criteria stand on their own)."""
    try:
        return boundary_spans(back)
    except KernelError:
        return None


def _proven(back: ShapeHandle, spans) -> tuple[ShapeHandle, dict[str, Any] | None]:
    """``back`` with the proven distances as its tolerances, and what they changed."""
    if spans is None:
        return back, None
    try:
        return stated(back, spans=spans)
    except KernelError:
        return back, None
