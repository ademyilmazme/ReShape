"""The morph's surface network: one skeleton for all faces, free faces made to follow it.

The morph predicts vertices, edge curves and faces (Gaun et al. 2014). ``MorphNetwork`` makes one
network of them (report 39):

- ``adjust``: the refits of the analytic faces that meet are changed together, by the least
  amount, until they share their edges and vertices, and their tangent planes there where the
  reference's do (``surfnet.joint``);
- ``skeleton``: the shared vertices and edges on the refits of the analytic faces they bound
  (``surfnet.skeleton``), before any face is solved. An analytic refit that its own edges leave by
  more than the edge share cannot stay in one network with its neighbours; it reverts here
  instead of after a kernel update. So does the worst-fitting analytic face at a cusp whose faces
  stay farther from the edges than the cusp is wide: a free face can follow them;
- ``follow``: a free face that leaves its edges by more than their budget is corrected to follow
  them (``surfnet.conform``). Where the reference face itself misses its edge by more than the
  constant budget, closing that gap is tried first; what the data do not let be closed is inherited
  and reported. Every face that meets its budgets, corrected or not, is then asked to keep clear of
  the other faces at its corners (``Skeleton.corner_budget``), as far as its net can, and at last
  put exactly through them where that does no harm (``surfnet.corners``). That changes most faces,
  few by more than 0.01 mm: these are listed. The report has the numbers of the delivered faces."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import partial
from itertools import combinations
from typing import Any

import numpy as np

from ..geometry.bcurve import Curve
from ..geometry.bspline import Patch
from ..geometry.primitives import AnalyticFace, primitive_distance, primitive_normal
from ..kernel import vertex_positions
from ..kernel.convert import EdgeCurve, NurbsModel, pcurve_uv
from ..surfnet import (
    Clearance,
    Conformed,
    Contact,
    Data,
    EdgeInput,
    Skeleton,
    Status,
    Trace,
    build_skeleton,
    conform,
    joint_primitives,
)
from ..surfnet.clearance import AT_CORNER_MM, graded
from ..surfnet.corners import ROUNDING, harmless, onto_corners, through
from ..surfnet.correction import DATA_SLACK, less_folded, measured, normal_angles
from ..surfnet.inside import cell_centres
from ..surfnet.joint import MIN_SIGMA_MM, turned
from ..surfnet.skeleton import FEATURE_SHARE
from ..surfnet.tips import keep_tips
from .associate import Association
from .edges import EdgeMorph
from .faces import moved_by_field
from .plan import (
    EDGE_SHARE,
    KEEP,
    KEEP_FRACTION,
    FacePlan,
    adjusted,
    canonical_refit,
    kept,
    revert,
    unadjusted,
)

N_TRACE = 65  # uniform parameters of an edge on a face (closer ones are added at the ends) ...
TRACE_STEP_MM = 1.0  # ... or as many as keep them this close
MAX_TRACE = 257
N_DEGENERATE = 17
N_CONTACT = 17  # samples per edge where two analytic faces meet, and more towards its ends
CONTACT_SHARE = 0.1  # of the budget of an edge: the accuracy asked from analytic faces that meet
CONTACT_RAD = 2e-3  # accuracy asked of a common tangent plane ...
TOUCH_RAD = 3e-3  # ... where they have one in the reference (0.17 degrees; 1167 of 1171 smooth
# edges of six SimJEB parts are smooth to 0.01 degrees, and none lies between 0.2 and 2)
CROSS = 0.1  # sine of the angle between two faces that surely cross
ROOM = 3.0  # standard deviations of a change that takes a refit to its limit at the nodes; and how
STIFFER = 3  # much stiffer a refit gets that leaves it, as many times at most
CUSP_SLACK = 2.0  # budgets an analytic face may miss an edge by next to a cusp (0.4 of the gap)
POINT_BUDGET_MM = 1e-3  # a collapsed side against its vertex, put on it exactly in the end
GIVEN_UP = 6  # corners of a face, one after the other, before all of them are
CORNER_TURN_DEG = 1.0  # a corner is not worth a larger kink at a smooth edge
VISIBLE_MM = 0.01  # faces that the steps at corners and tips move farther are listed
DONE = (Status.WITHIN, Status.CORRECTED)


def _supports(keep: Mapping[int, AnalyticFace]) -> dict[int, tuple[str, dict]]:
    return {k: (af.kind, af.kernel_frame()) for k, af in keep.items()}


class MorphNetwork:
    """The predicted vertices and edges of a morph and what is solved from them."""

    def __init__(
        self,
        model: NurbsModel,
        curves: Mapping[int, EdgeCurve],
        edges: Mapping[int, EdgeMorph],
        d_v: np.ndarray,
        assoc: Association,
        U: np.ndarray,
        target_mm: float,
        ambient: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.model, self.curves, self.assoc, self.U = model, curves, assoc, U
        self.ambient = ambient
        self.target = target_mm
        self.share = EDGE_SHARE * target_mm
        self.cap = KEEP_FRACTION * target_mm  # of a move onto analytic faces: a predicted edge is
        # no closer than that to its nodes itself (SimJEB cases, a twisted cylinder)
        self.budget = 0.5 * self.share  # each of the two faces of an edge gets half
        self.fit_tol = 1e-3 * target_mm
        self.edge_faces = model.handle.index.edge_faces
        self.X0 = vertex_positions(model.handle)
        self.X = self.X0 + d_v
        self.inputs: dict[int, EdgeInput] = {}
        for e, em in edges.items():
            ec, c = curves[e], em.nominal
            moved = Curve(c.poles + em.disp, c.weights, c.knots, c.p)
            self.inputs[e] = EdgeInput(e, tuple(self.edge_faces[e]), ec.a, ec.b, ec.v0, ec.v1,
                                       ec.curve, moved)  # fmt: skip
        self.vertex_faces: dict[int, set[int]] = {}
        self.of_face: dict[int, list[int]] = {}
        for e, ec in curves.items():
            for v in (ec.v0, ec.v1):
                self.vertex_faces.setdefault(v, set()).update(self.edge_faces[e])
            for k in set(self.edge_faces[e]):
                self.of_face.setdefault(k, []).append(e)
        self.clear = Clearance(self.inputs, self.X0)
        self.length = self.clear.lengths()
        self.contacts, self.before = self._contacts()
        # of every contact, the faces that touch and those with a common line
        self.touching: list[tuple[tuple[tuple[int, ...], ...], ...]] | None = None
        self.frames: dict[int, dict] = {}  # of the last adjustment, to start the next one from
        self.groups: dict[tuple, tuple] = {}  # of analytic faces that are adjusted already
        self.solved: dict[tuple, tuple] = {}  # vertices and edges of the last skeleton

    def _contacts(self) -> tuple[list[Contact], list[np.ndarray]]:
        """Where analytic faces have to meet: samples of every edge and every vertex, with all
        their faces; and the same points on the reference."""
        out, before = [], []
        at_vertex, mobile = np.full((2, len(self.X)), self.budget)
        self.cusps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for e, x in self.inputs.items():
            t = graded(x.a, x.b, N_CONTACT, self.length[e])
            eps = self.clear.budget(e, t, self.budget)
            if (tight := eps < self.budget).any():
                self.cusps[e] = (t[tight], eps[tight])
            ends = self.clear.corner_budget(e, t[[0, -1]], self.budget)
            np.minimum.at(at_vertex, [x.v0, x.v1], np.minimum(eps[[0, -1]], ends))
            np.minimum.at(mobile, [x.v0, x.v1], 0.25 * FEATURE_SHARE * self.length[e])
            out.append(Contact(tuple(sorted(set(x.faces))), x.predicted.evaluate(t),
                               CONTACT_SHARE * eps, angle=CONTACT_RAD))  # fmt: skip
            before.append(x.reference.evaluate(t))
        for v, faces in self.vertex_faces.items():
            out.append(Contact(tuple(sorted(faces)), self.X[v][None],
                               CONTACT_SHARE * at_vertex[v][None], angle=CONTACT_RAD,
                               kappa=float(mobile[v])))  # fmt: skip
            before.append(self.X0[v][None])
        return out, before

    def _narrow(self) -> dict[int, list[tuple[int, int, int]]]:
        """Of every vertex, the faces between two edges that leave it in one direction, each with
        the faces on the other side of the two."""
        leaving: dict[int, list[tuple[np.ndarray, set[int]]]] = {}
        for x in self.inputs.values():
            d = x.reference.derivative(np.array([x.a, x.b])) * [[1.0], [-1.0]]
            size = np.linalg.norm(d, axis=1)
            for v, way, n in zip((x.v0, x.v1), d, size, strict=True):
                if n > 0.0:
                    leaving.setdefault(v, []).append((way / n, set(x.faces)))
        out: dict[int, list[tuple[int, int, int]]] = {}
        for v, ends in leaving.items():
            for (d, f), (e, g) in combinations(ends, 2):
                if np.linalg.norm(d - e) < TOUCH_RAD and len(f & g) == 1 and len(f | g) == 3:
                    out.setdefault(v, []).append((*(f & g), *(f - g), *(g - f)))
        return out

    def _touch(self, plans: tuple[FacePlan, ...]) -> list[tuple[tuple[tuple[int, ...], ...], ...]]:
        """For every contact the groups of its analytic faces that have a common tangent plane
        there in the reference, and at a vertex each three that cross in one line between two edges
        that leave along it."""
        keep, out, narrow = kept(plans), [], self._narrow()
        vertices = iter(self.vertex_faces)
        for c, X in zip(self.contacts, self.before, strict=True):
            groups: list[tuple[np.ndarray, list[int]]] = []
            for k in (k for k in c.faces if k in keep):
                n = primitive_normal(keep[k].kind, keep[k].nominal, X)
                for m, group in groups:
                    if np.linalg.norm(np.cross(m, n), axis=1).max() < TOUCH_RAD:
                        group.append(k)
                        break
                else:
                    groups.append((n, [k]))
            lines = []
            for three in narrow.get(next(vertices), ()) if len(X) == 1 else ():
                if keep.keys() >= set(three):
                    n = np.vstack([primitive_normal(keep[k].kind, keep[k].nominal, X)
                                   for k in three])  # fmt: skip
                    apart = np.linalg.norm(np.cross(n, n[[1, 2, 0]]), axis=1).min()
                    if apart > CROSS and abs(np.linalg.det(n)) < TOUCH_RAD:
                        lines.append(three)
            out.append((tuple(tuple(g) for _, g in groups), tuple(lines)))
        return out

    def adjust(self, plans: tuple[FacePlan, ...]) -> tuple[tuple[FacePlan, ...], dict[str, Any]]:
        """The plans with the analytic refits adjusted to each other. A face whose nodes the
        adjusted refit would leave by more than allowed is made stiffer until it stays within; one
        that never does keeps its own refit, and the others are adjusted to it. So does a face that
        meets no other analytic one, or none any more: what it was adjusted to has been given up."""
        own = {k: (af.kind, af.refit if af.free is None else af.free)
               for k, af in kept(plans).items()}  # fmt: skip
        if self.touching is None:
            self.touching = self._touch(plans)
        contacts = []
        for c, (touching, lines) in zip(self.contacts, self.touching, strict=True):
            smooth = (tuple(k for k in g if k in own) for g in touching)
            if len(faces := tuple(k for k in c.faces if k in own)) > 1:
                contacts.append(replace(
                    c, faces=faces, smooth=tuple(g for g in smooth if len(g) > 1),
                    lines=tuple(g for g in lines if own.keys() >= set(g))))  # fmt: skip
        data = {k: self._nodes(k) for k in own}
        sigma, stiffer = {}, dict.fromkeys(own, 0)
        for k, support in own.items():
            d = primitive_distance(*support, data[k])
            room = plans[k].evidence["keep_limit_mm"] - float(np.abs(d).max())
            sigma[k] = max(min(max(float(np.sqrt(np.mean(d**2))), MIN_SIGMA_MM), room / ROOM),
                           self.fit_tol)  # fmt: skip
        while True:
            fixed = {k for k, n in stiffer.items() if n > STIFFER}
            frames, info = joint_primitives(own, data, contacts, kappa_mm=self.budget, fixed=fixed,
                                            initial=self.frames, sigma_mm=sigma,
                                            done=self.groups)  # fmt: skip
            new = {k: adjusted(plans[k], frame, data[k]) for k, frame in frames.items()}
            over = [k for k, p in new.items() if p is plans[k]]
            self.frames = frames
            if not over:
                info["held"] = sorted(k + 1 for k in fixed)
                info["stiffer"] = sorted(k + 1 for k, n in stiffer.items() if n and k not in fixed)
                new |= {k: unadjusted(plans[k], data[k]) for k in own.keys() - new.keys()}
                return self._aimed(tuple(new.get(p.face, p) for p in plans)), info
            for k in over:
                sigma[k] /= ROOM
                stiffer[k] += 1

    def _aimed(self, plans: tuple[FacePlan, ...]) -> tuple[FacePlan, ...]:
        """The plans with the poles of kept spheres at the predicted vertices there. The nodes say
        nothing about the axis of a sphere, and the field turns the material: with the reference's
        axis a corner at a pole moves by the turn times the radius."""
        axis: dict[int, np.ndarray] = {}
        for e, ec in self.curves.items():
            if ec.curve is not None:
                continue
            for k in self.edge_faces[e]:
                af = plans[k].analytic if plans[k].kind == KEEP else None
                if af is not None and af.kind == "sphere":
                    side = np.sign((self.X0[ec.v0] - af.nominal["O"]) @ af.nominal["z"])
                    d = side * (self.X[ec.v0] - af.refit["O"])
                    axis[k] = axis.get(k, 0.0) + d / np.linalg.norm(d)
        out = list(plans)
        for k, z in axis.items():
            af = plans[k].analytic
            frame = canonical_refit(af.kind, turned(af.kind, af.refit, af.refit, z))
            out[k] = replace(plans[k], analytic=replace(af, refit=frame))
        return tuple(out)

    def _nodes(self, k: int) -> np.ndarray:
        rows = self.assoc.rows_of(k, training=True)
        uv = self.assoc.uv[rows]
        return self.model.patches[k].evaluate(uv[:, 0], uv[:, 1]) + self.U[self.assoc.node[rows]]

    def _build(self, plans: tuple[FacePlan, ...], only: Iterable[int] | None = None) -> Skeleton:
        keep = _supports(kept(plans))
        poles = {ec.v0: k for e, ec in self.curves.items() if ec.curve is None
                 for k in self.edge_faces[e] if k in keep}  # fmt: skip
        return build_skeleton(self.inputs, self.X, self.vertex_faces, keep, self.clear,
                              budget_mm=self.budget, cap_mm=self.cap, fit_tol_mm=self.fit_tol,
                              poles=poles, only=only, known=self.solved)  # fmt: skip

    def skeleton(
        self, plans: tuple[FacePlan, ...]
    ) -> tuple[Skeleton, tuple[FacePlan, ...], list[dict[str, Any]]]:
        """The skeleton and the plans it is compatible with: an analytic face farther than the
        edge share from its solved edges or vertices, or too far for a cusp, reverts, and the rest
        is solved again."""
        rounds: list[dict[str, Any]] = []
        while True:
            plans, joint = self.adjust(plans)
            sk = self._build(plans, self.cusps)
            if not self._too_wide(sk, plans, set()):  # only then the other edges are solved
                sk = self._build(plans)
            bad = {k: f"its shared edges and vertices lie {g:.3g} mm from the refit "
                      f"(> {self.share:.3g} mm)"
                   for k, g in sk.discrepancy().items() if g > self.share}  # fmt: skip
            bad |= self._too_wide(sk, plans, set(bad))
            rounds.append({"round": len(rounds) + 1, "joint": joint,
                           "faces": {k + 1: why for k, why in sorted(bad.items())}})  # fmt: skip
            if not bad:
                sk, rounds[-1]["tips"] = keep_tips(sk, _supports(kept(plans)), self.ambient)
                return sk, plans, rounds
            plans = revert(plans, set(bad), bad)

    def _too_wide(
        self, sk: Skeleton, plans: tuple[FacePlan, ...], gone: set[int]
    ) -> dict[int, str]:
        """The analytic faces to give up where a cusp edge is missed by more than its budget: of
        each such edge the face that fits its own nodes worst. Only one of several edges that
        share a neighbourhood is decided at a time: the next adjustment may settle the others."""
        keep = kept(plans)
        miss = []
        for e, (t, eps) in self.cusps.items():
            X = sk.points(e, t)
            far = {k: float((np.abs(keep[k].distance(X)) / eps).max())
                   for k in set(self.inputs[e].faces) if k in keep}  # fmt: skip
            far = {k: r for k, r in far.items() if r > CUSP_SLACK}
            if far:
                miss.append((max(far.values()), e, far))
        out: dict[int, str] = {}
        settled = set(gone)
        for r, e, far in sorted(miss, key=lambda m: (-m[0], m[1])):
            x = self.inputs[e]
            around = self.vertex_faces[x.v0] | self.vertex_faces[x.v1]
            if not around & settled:
                settled |= around
                k = max(far, key=lambda q: (plans[q].evidence["fit_rms_mm"], q))
                out[k] = f"it misses edge {e + 1} by {r:.3g} times what a cusp there leaves"
        return out

    def _parameters(self, sk: Skeleton, e: int) -> np.ndarray:
        """Parameters of edge ``e`` a face is held at, with the points between them that are
        only looked at in every second place: uniform ones, the knots of the curve, where it may
        bend, and the points where another edge passes by, which no uniform sample meets."""
        ec, c = self.curves[e], sk.edges[e].curve
        n = int(np.clip(np.ceil(self.length[e] / TRACE_STEP_MM), N_TRACE, MAX_TRACE))
        knots = c.knots[(c.knots > ec.a) & (c.knots < ec.b)]
        near = self.clear.narrow(e, self.budget)
        t = np.unique(np.r_[graded(ec.a, ec.b, n, self.length[e]), knots, near])
        return np.sort(np.r_[t, 0.5 * (t[1:] + t[:-1])])

    def _traces(
        self, sk: Skeleton, k: int, at: dict[int, tuple]
    ) -> tuple[list[Trace], list[Trace], list[tuple[Trace, Trace]], dict[int, float]]:
        """The edge uses of face ``k``; ``at`` keeps what the two faces of an edge share. Where
        the reference face misses its own edge by more than the budget, that much stays allowed:
        up to the constant budget in the first list, all of it in the second. The third has the
        corner budgets (``_close``). Last, the edges where the first two lists differ, with the
        largest gap of the reference (mm)."""
        out, close, inherited, gaps = [], [], [], {}
        for e in self.of_face.get(k, ()):
            ec = self.curves[e]
            if ec.curve is None:
                t = np.linspace(ec.a, ec.b, N_DEGENERATE)
                target = np.repeat(sk.vertices[ec.v0][None], len(t), axis=0)
                eps, check = np.full(len(t), POINT_BUDGET_MM), np.zeros(len(t), bool)
                tips = [Trace(e, uv, target, eps, check) for uv in pcurve_uv(self.model, e, k, t)]
                out, close = out + tips, close + [(q, q) for q in tips]
                continue
            if e not in at:
                t = self._parameters(sk, e)
                at[e] = (t, sk.points(e, t), sk.budget(e, t), ec.curve.evaluate(t),
                         sk.corner_budget(e, t))  # fmt: skip
            t, target, eps, C0, at_corners = at[e]
            check = np.arange(len(t)) % 2 == 1  # the midpoints
            for uv in pcurve_uv(self.model, e, k, t):
                S0 = self.model.patches[k].evaluate(uv[:, 0], uv[:, 1])
                own = np.linalg.norm(S0 - C0, axis=1)
                out.append(Trace(e, uv, target, np.maximum(eps, np.minimum(own, self.budget)),
                                 check))  # fmt: skip
                close.append(self._close(out[-1], at_corners, S0, C0, own))
                if (worst := float(own.max())) > self.budget:
                    gaps[e] = max(gaps.get(e, 0.0), worst)
                    inherited.append((len(out) - 1, np.maximum(eps, own)))
        wide = list(out)
        for i, eps in inherited:
            wide[i] = replace(out[i], budget=eps)
        return out, wide, close, gaps

    def _close(self, use: Trace, eps_mm, S0, C0, own_mm) -> tuple[Trace, Trace]:
        """``use`` with the corner budgets ``eps_mm`` (none where the reference face misses its edge
        by more than the constant budget). In the second one what it misses the edge by beyond them
        is kept, on the side where it is, turned by the field, but not longer: with that and the
        corner budget the face would leave the budget of the edge (SimJEB 220, F264)."""
        eps, target = np.where(own_mm <= self.budget, eps_mm, np.inf), use.target
        off = (own_mm > eps) & (eps < use.budget)
        if off.any():
            b = S0[off] - C0[off]
            if self.ambient is not None:
                b = b + self.ambient(S0[off]) - self.ambient(C0[off])
            size, target = np.maximum(np.linalg.norm(b, axis=1), own_mm[off]), target.copy()
            target[off] += ((own_mm - eps)[off] / size)[:, None] * b
        return replace(use, budget=eps), replace(use, target=target, budget=eps)

    def _at_corners(
        self, k: int, c: Conformed, traces: list[Trace], close: list[tuple[Trace, Trace]],
        fit_lim_mm: float,
    ) -> tuple[Conformed, int | None, list[Trace]]:  # fmt: skip
        """``c``, which meets ``traces``, corrected to the corner budgets of ``close``, how many
        corners it had to give up for that (``None``: all), and what it meets. On the same net if
        that will do, else on a refined one, as long as that leaves no kink at a smooth edge and
        no bulge inside. Where neither does, one corner after the other is given up on the same
        net: the one that costs the correction most."""
        aims = [[], []]  # the edges themselves; with what the reference misses them by
        for q, both in zip(traces, close, strict=True):
            less = both[0].budget < q.budget
            for use, near in zip(aims, both, strict=True):
                use.append(replace(q, target=np.where(less[:, None], near.target, q.target),
                                   budget=np.where(less, near.budget, q.budget)))  # fmt: skip
        if all(a.target is b.target for a, b in close):
            aims = aims[:1]
        for use in aims:
            last = self._conform(k, c.nominal, c.solved, use, fit_lim_mm, grow=False)
            if last.status in DONE:
                return last, 0, use
        finer = self._conform(k, c.nominal, c.solved, use, fit_lim_mm)
        if finer.status in DONE and not self._kinked(c.solved, finer.solved, traces, fit_lim_mm):
            return finer, 0, use
        ends = np.concatenate([np.where(np.arange(len(q.uv)) * 2 < len(q.uv),
                                        self.curves[q.edge].v0, self.curves[q.edge].v1)
                               for q in traces])  # the corner next to every point  # fmt: skip
        first = np.cumsum([0, *(len(q.uv) for q in traces)])
        for given_up in range(1, GIVEN_UP):
            tight = np.concatenate([q.budget < b.budget for q, b in zip(use, traces, strict=True)])
            if last.pull is None or not tight.any():
                break
            v = np.argmax(np.bincount(ends[tight], last.pull[tight]))
            use = list(use)
            for j, (q, back) in enumerate(zip(use, traces, strict=True)):
                here = ends[first[j] : first[j + 1]] == v
                use[j] = replace(q, target=np.where(here[:, None], back.target, q.target),
                                 budget=np.where(here, back.budget, q.budget))  # fmt: skip
            last = self._conform(k, c.nominal, c.solved, use, fit_lim_mm, grow=False)
            if last.status in DONE:
                return last, given_up, use
        return c, None, traces

    def _kinked(self, before: Patch, after: Patch, traces: list[Trace], most_mm: float) -> bool:
        """Whether a correction turns the face by more than ``CORNER_TURN_DEG`` somewhere along an
        edge at which it goes over smoothly into its neighbour, or moves it by over ``most_mm``
        inside: a finer net can bulge between the nodes (SimJEB 345, F224: by 0.16 mm)."""
        smooth = [q.uv for q in traces if q.edge in self.model.g1_edges] or [np.zeros((0, 2))]
        turn = normal_angles(before, after, np.vstack(smooth))
        u, v = cell_centres(after, [q.uv for q in traces]).T
        far = np.linalg.norm(after.evaluate(u, v) - before.evaluate(u, v), axis=1)
        return bool(turn.max(initial=0.0) > CORNER_TURN_DEG or far.max(initial=0.0) > most_mm)

    def _conform(
        self, k: int, nominal: Patch, start: Patch, traces: list[Trace], fit_lim_mm: float,
        grow: bool = True, dense: bool = False,
    ) -> Conformed:  # fmt: skip
        data = self._data(k, nominal, start, fit_lim_mm)
        field = partial(moved_by_field, nominal, self.ambient)
        return conform(nominal, start, traces, data, field, grow=grow, dense=dense)

    def _data(self, k: int, nominal: Patch, start: Patch, fit_lim_mm: float) -> Data:
        """The training nodes of a face, and what ``start`` misses of their displacements."""
        rows = self.assoc.rows_of(k, training=True)
        uv = self.assoc.uv[rows]
        moved = start.evaluate(uv[:, 0], uv[:, 1]) - nominal.evaluate(uv[:, 0], uv[:, 1])
        return Data(uv, self.U[self.assoc.node[rows]] - moved, fit_lim_mm)

    def _onto_tips(self, sk: Skeleton, k: int, patch: Patch) -> Patch:
        """``patch`` with its collapsed sides exactly on their vertices. They are within
        ``POINT_BUDGET_MM`` already, but STEP stores no vertex for the pole of a complete sphere:
        the reader takes it from the surface, and the vertex would have moved."""
        P = None
        for e in self.of_face.get(k, ()):
            ec = self.curves[e]
            if ec.curve is not None:
                continue
            for uv in pcurve_uv(self.model, e, k, np.linspace(ec.a, ec.b, 3)):
                for c, (lo, hi) in enumerate((patch.u_range, patch.v_range)):
                    for end, x in ((0, lo), (-1, hi)):
                        if np.abs(uv[:, c] - x).max() > 1e-9 * (hi - lo):
                            continue
                        P = patch.poles.copy() if P is None else P
                        row = P[end] if c == 0 else P[:, end]  # a view
                        off = np.linalg.norm(row - sk.vertices[ec.v0], axis=1)
                        row[off <= 2.0 * POINT_BUDGET_MM] = sk.vertices[ec.v0]
        return patch if P is None else patch.with_poles(P)

    def _through_corners(
        self, sk: Skeleton, k: int, nominal: Patch, patch: Patch, traces: list[Trace]
    ) -> Patch:
        """``patch`` through its corners, exactly, as far as that does no harm
        (``surfnet.corners``), and at a tip between it and another face also in the direction of
        its edge, unless that does harm anywhere along its ``traces``."""
        uv, X, beside = [], [], []
        own = set(self.of_face.get(k, ()))
        for e in sorted(own):
            ec = self.curves[e]
            if ec.curve is None:
                continue
            tips = [end for end in (0, 1) if {f for f, *_ in sk.tips.get((e, end), ())} - own]
            near = self._beside_ends(e)[tips]
            points = sk.points(e, near) if tips else None
            for ends in pcurve_uv(self.model, e, k, np.r_[ec.a, ec.b, near]):
                for n, end in enumerate(tips):
                    beside.append((2 * len(uv) + end, ends[2 + n], points[n]))
                uv.append(ends[:2])
                X.append(sk.vertices[[ec.v0, ec.v1]])
        if not uv:
            return patch
        uv, X = np.vstack(uv), np.vstack(X)
        out = onto_corners(nominal, patch, uv, X, traces, self.model.g1_edges, self.budget)
        if beside:
            turned = through(nominal, out, uv, X, beside)
            if harmless(out, turned, traces, self.budget):
                return turned
        return out

    def _beside_ends(self, e: int) -> np.ndarray:
        """Parameters of an edge ``AT_CORNER_MM`` from its first and from its last vertex."""
        at, run = self.clear.along(e)
        s = min(AT_CORNER_MM, 0.1 * run[-1])
        return np.interp([s, run[-1] - s], run, at)

    def follow(
        self,
        sk: Skeleton,
        plans: tuple[FacePlan, ...],
        nominal: tuple[Patch, ...],
        morphed: tuple[Patch, ...],
        fit_lim_mm: float,
        cancel_check: Callable[[], None] | None = None,
    ) -> tuple[tuple[Patch, ...], tuple[Patch, ...], dict[str, Any]]:
        """The free faces corrected to follow the skeleton: ``(nominal, morphed, report)``, the
        first two on the same nets. The faces were fitted to their nodes within ``fit_lim_mm``."""
        keep = kept(plans)
        nom, mor = list(nominal), list(morphed)
        at: dict[int, tuple] = {}
        status: dict[str, int] = {}
        faces: dict[int, dict[str, Any]] = {}
        corners, moved = {"met": 0, "partly": 0, "not_met": 0}, {}
        for k in range(len(nom)):
            if k in keep:
                continue
            if cancel_check is not None:
                cancel_check()
            traces, inherited, close, gaps = self._traces(sk, k, at)
            c = self._followed(k, nom[k], mor[k], traces, fit_lim_mm)
            if gaps and c.status not in DONE:
                traces = inherited
                c = self._followed(k, nom[k], mor[k], traces, fit_lim_mm)
                c.info["inherited_gap_mm"] = {e + 1: g for e, g in sorted(gaps.items())}
            best, asked = c, traces
            if c.status in DONE and traces:
                best, given_up, traces = self._at_corners(k, c, traces, close, fit_lim_mm)
                corners["not_met" if given_up is None else "partly" if given_up else "met"] += 1
            nom[k], out = best.nominal, self._onto_tips(sk, k, best.solved)
            out = self._through_corners(sk, k, nom[k], out, traces)
            if traces:  # what is reported is the face that is delivered
                c = self._delivered(c, out, k, nominal[k], morphed[k], asked, fit_lim_mm)
            mor[k] = out
            status[str(c.status)] = status.get(str(c.status), 0) + 1
            if c.info.get("later_move_mm", 0.0) > VISIBLE_MM:
                moved[k + 1] = c.info["later_move_mm"]
            if (c.status != Status.WITHIN or "inherited_gap_mm" in c.info
                    or c.info.get("data_miss_mm", 0.0) > self.target):  # fmt: skip
                faces[k + 1] = {"status": str(c.status), **c.info}
        report = {"status": status, "faces": faces, "corners": corners, "target_mm": self.target,
                  "moved_at_corners_mm": moved}  # fmt: skip
        return tuple(nom), tuple(mor), report

    def _followed(
        self, k: int, nominal: Patch, predicted: Patch, traces: list[Trace], fit_lim_mm: float
    ) -> Conformed:
        """The prediction corrected or, where that folds, a correction of the field itself: the
        data and edges of a strip lie on its two sides and say nothing about the slope across it,
        which the fit then takes from their noise (SimJEB 220, face 474: 0.5 mm wide, poles moved
        by 118 mm in a field of 3 mm)."""
        c = self._conform(k, nominal, predicted, traces, fit_lim_mm, dense=True)
        if c.status != Status.FOLD and c.info.get("folded_after", 0.0) <= 0.0:
            return c
        start = moved_by_field(nominal, self.ambient)
        if start is None:
            return c
        field = self._conform(k, nominal, start, traces, fit_lim_mm, dense=True)
        return less_folded(c, field, DATA_SLACK * fit_lim_mm)

    def _delivered(
        self, c: Conformed, patch: Patch, k: int, nominal: Patch, predicted: Patch,
        traces: list[Trace], fit_lim_mm: float,
    ) -> Conformed:  # fmt: skip
        """The outcome ``c`` of the correction to these ``traces`` with the numbers of ``patch``,
        which the steps at the corners and tips have made of it."""
        data = self._data(k, nominal, predicted, fit_lim_mm)
        field = partial(moved_by_field, nominal, self.ambient)
        now = measured(c, patch, nominal, predicted, traces, data, field)
        missed = c.status in DONE and now["violation_after"] > 1.0 + ROUNDING
        return replace(c, solved=patch, status=Status.NOT_CONVERGED if missed else c.status,
                       info=c.info | now)  # fmt: skip


__all__ = ["MorphNetwork"]
