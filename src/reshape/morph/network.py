"""The morph's surface network: one skeleton for all faces, free faces made to follow it.

The morph predicts vertices, edge curves and faces (Gaun et al. 2014). ``MorphNetwork`` makes one
network of them (report 39):

- ``adjust``: the refits of the analytic faces that meet are changed together, by the least
  amount, until they share their edges and vertices (``surfnet.joint``);
- ``skeleton``: the shared vertices and edges on the refits of the analytic faces they bound
  (``surfnet.skeleton``), before any face is solved. An analytic refit that its own edges leave by
  more than the edge share cannot stay in one network with its neighbours; it reverts here
  instead of after a kernel update. So does the worst-fitting analytic face at a cusp whose faces
  stay farther from the edges than the cusp is wide: a free face can follow them;
- ``follow``: a free face that leaves its edges by more than their budget is corrected to follow
  them (``surfnet.conform``). A face that already meets its edges keeps its prediction unchanged."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from ..geometry.bcurve import Curve
from ..geometry.bspline import Patch
from ..geometry.primitives import AnalyticFace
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
from ..surfnet.skeleton import graded
from .associate import Association
from .edges import EdgeMorph
from .faces import moved_by_field
from .plan import EDGE_SHARE, FacePlan, adjusted, kept, revert

N_TRACE = 65  # uniform parameters of an edge on a face (closer ones are added at the ends)
N_DEGENERATE = 17
N_CONTACT = 17  # samples per edge where two analytic faces meet, and more towards its ends
CONTACT_SHARE = 0.1  # of the budget of an edge: the accuracy asked from analytic faces that meet
CUSP_SLACK = 2.0  # budgets an analytic face may miss an edge by next to a cusp (0.4 of the gap)
POINT_BUDGET_MM = 1e-3  # a collapsed side against its vertex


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
        self.share = EDGE_SHARE * target_mm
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
        self.contacts = self._contacts()
        self.frames: dict[int, dict] = {}  # of the last adjustment, to start the next one from

    def _contacts(self) -> list[Contact]:
        """Where analytic faces have to meet: samples of every edge and every vertex, with all
        their faces."""
        out, at_vertex = [], np.full(len(self.X), self.budget)
        self.cusps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for e, x in self.inputs.items():
            t = graded(x.a, x.b, N_CONTACT, self.length[e])
            eps = self.clear.budget(e, t, self.budget)
            if (tight := eps < self.budget).any():
                self.cusps[e] = (t[tight], eps[tight])
            np.minimum.at(at_vertex, [x.v0, x.v1], [eps[0], eps[-1]])
            out.append(Contact(tuple(sorted(set(x.faces))), x.predicted.evaluate(t),
                               CONTACT_SHARE * eps))  # fmt: skip
        for v, faces in self.vertex_faces.items():
            out.append(Contact(tuple(sorted(faces)), self.X[v][None],
                               CONTACT_SHARE * at_vertex[v][None]))  # fmt: skip
        return out

    def adjust(self, plans: tuple[FacePlan, ...]) -> tuple[tuple[FacePlan, ...], dict[str, Any]]:
        """The plans with the analytic refits adjusted to each other. A face whose nodes the
        adjusted refit would leave by more than allowed keeps its own refit, and the others are
        adjusted to it."""
        own = {k: (af.kind, af.refit if af.free is None else af.free)
               for k, af in kept(plans).items()}  # fmt: skip
        contacts = [replace(c, faces=faces) for c in self.contacts
                    if len(faces := tuple(k for k in c.faces if k in own)) > 1]  # fmt: skip
        data = {k: self._nodes(k) for k in own}
        fixed: set[int] = set()
        while True:
            frames, info = joint_primitives(own, data, contacts, kappa_mm=self.budget,
                                            fixed=fixed, initial=self.frames)  # fmt: skip
            new = {k: adjusted(plans[k], frame, data[k]) for k, frame in frames.items()}
            held = {k for k, p in new.items() if p is plans[k]}
            if not held:
                info["held"] = sorted(k + 1 for k in fixed)
                self.frames = frames
                return tuple(new.get(p.face, p) for p in plans), info
            fixed |= held

    def _nodes(self, k: int) -> np.ndarray:
        rows = self.assoc.rows_of(k, training=True)
        uv = self.assoc.uv[rows]
        return self.model.patches[k].evaluate(uv[:, 0], uv[:, 1]) + self.U[self.assoc.node[rows]]

    def _build(self, plans: tuple[FacePlan, ...], only: Iterable[int] | None = None) -> Skeleton:
        keep = _supports(kept(plans))
        poles = {ec.v0: k for e, ec in self.curves.items() if ec.curve is None
                 for k in self.edge_faces[e] if k in keep}  # fmt: skip
        return build_skeleton(self.inputs, self.X, self.vertex_faces, keep, self.clear,
                              budget_mm=self.budget, cap_mm=self.share, fit_tol_mm=self.fit_tol,
                              poles=poles, only=only)  # fmt: skip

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

    def _traces(self, sk: Skeleton, k: int, at: dict[int, tuple]) -> list[Trace]:
        """The edge uses of face ``k``; ``at`` keeps what the two faces of an edge share."""
        out = []
        for e in self.of_face.get(k, ()):
            ec = self.curves[e]
            if ec.curve is None:
                t = np.linspace(ec.a, ec.b, N_DEGENERATE)
                target = np.repeat(sk.vertices[ec.v0][None], len(t), axis=0)
                eps, check = np.full(len(t), POINT_BUDGET_MM), np.zeros(len(t), bool)
                out += [Trace(e, uv, target, eps, check)
                        for uv in pcurve_uv(self.model, e, k, t)]  # fmt: skip
                continue
            if e not in at:
                t = graded(ec.a, ec.b, N_TRACE, self.length[e])
                t = np.sort(np.r_[t, 0.5 * (t[1:] + t[:-1])])
                at[e] = t, sk.points(e, t), sk.budget(e, t), ec.curve.evaluate(t)
            t, target, eps, C0 = at[e]
            check = np.arange(len(t)) % 2 == 1  # the midpoints
            for uv in pcurve_uv(self.model, e, k, t):
                # the reference face may miss its own edge: that much stays allowed
                own = self.model.patches[k].evaluate(uv[:, 0], uv[:, 1]) - C0
                out.append(Trace(e, uv, target, np.maximum(eps, np.linalg.norm(own, axis=1)),
                                 check))  # fmt: skip
        return out

    def _conform(
        self, k: int, nominal: Patch, start: Patch, traces: list[Trace], fit_lim_mm: float
    ) -> Conformed:
        rows = self.assoc.rows_of(k, training=True)
        uv = self.assoc.uv[rows]
        moved = start.evaluate(uv[:, 0], uv[:, 1]) - nominal.evaluate(uv[:, 0], uv[:, 1])
        data = Data(uv, self.U[self.assoc.node[rows]] - moved, fit_lim_mm)
        return conform(nominal, start, traces, data)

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
        for k in range(len(nom)):
            if k in keep:
                continue
            if cancel_check is not None:
                cancel_check()
            traces = self._traces(sk, k, at)
            c = self._conform(k, nom[k], mor[k], traces, fit_lim_mm)
            if c.info.get("folded_after", c.info.get("folded_before", 0.0)) > 0.0:
                # the data and edges of a strip lie on its two sides and say nothing about the
                # slope across it, which the fit then takes from their noise (SimJEB 220, face
                # 474: 0.5 mm wide, poles moved by 118 mm in a field of 3 mm): start from the
                # field itself and correct that
                start = moved_by_field(nom[k], self.ambient)
                if start is not None:
                    c = _less_folded(c, self._conform(k, nom[k], start, traces, fit_lim_mm))
            nom[k], mor[k] = c.nominal, c.solved
            status[str(c.status)] = status.get(str(c.status), 0) + 1
            if c.status != Status.WITHIN:
                faces[k + 1] = {"status": str(c.status), **c.info}
        return tuple(nom), tuple(mor), {"status": status, "faces": faces}


def _less_folded(c: Conformed, field: Conformed) -> Conformed:
    """``field`` (a correction started from the displacement field) instead of ``c`` when it is
    accurate and less folded, or no more folded and closer to its edges."""
    if field.status not in (Status.CORRECTED, Status.WITHIN, Status.NOT_CONVERGED):
        return c
    fold = [x.info.get("folded_after", x.info.get("folded_before", 0.0)) for x in (c, field)]
    miss = [x.info["violation_after"] if x.status != Status.FOLD else x.info["violation_before"]
            for x in (c, field)]  # fmt: skip
    if fold[1] < fold[0] and miss[1] <= max(miss[0], 1.0):
        field.info["from_field"] = True
        return field
    return c


__all__ = ["MorphNetwork"]
