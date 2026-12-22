"""Joint adjustment of analytic surfaces that meet at shared edges and vertices (report 39).

Each analytic face is refitted to its own data, so four refits around a vertex do not pass through
one point, and a cylinder refitted next to a plane is no longer tangent to it. The misfits are
small (0.002 to 0.006 mm on SimJEB 55 and 280) but wider than the gap between two faces at a cusp.
``joint_primitives`` changes the parameters of all refits together, by the least amount:

    minimise  sum_f |change of the distances at the data of f|^2 / (n_f sigma_f^2)
            + sum_c (d_c + J_c p)^T W_c (d_c + J_c p),     W_c = (eps_c^2 I + kappa^2 N_c N_c^T)^-1

over the parameters ``p`` of the primitives. ``sigma_f`` is the misfit of the refit at its own
data: a cylinder that fits its nodes to 0.004 mm hardly moves for a plane that fits to 0.02 mm. A
contact ``c`` is a point of a shared edge or vertex
with the distances ``d_c`` to its surfaces and their normals ``N_c``. The point itself may move
with standard deviation ``kappa``; it is eliminated exactly (Schur complement), which gives
``W_c``. Transverse surfaces have a common point near any position, so ``W_c`` is weak for them.
Where the normals are nearly parallel, or more than three surfaces meet, ``N_c N_c^T`` is singular
and ``W_c`` demands agreement to ``eps_c``: sampled along an edge this is the tangency condition of
plane, cylinder and torus fillets, without a separate equation for each pair of kinds.

The parameters are a rigid motion of the surface and its sizes (radii, half angle), so a primitive
keeps its kind. A motion that maps the surface onto itself has no effect on any distance and is
held by a small ridge. The system is sparse, one block per surface and per pair that meets."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

from ..geometry.primitives import primitive_distance, primitive_normal
from .skeleton import Support

SIZES = {"plane": (), "cylinder": ("R",), "sphere": ("R",), "cone": ("alpha",),
         "torus": ("R", "r")}  # fmt: skip
DOF = 8  # rigid motion and up to two sizes; unused ones only see the ridge
RIDGE = 1e-3  # of the data term: motions along the surface itself, sizes the data barely fix
HOLD = 1e9  # of the data term: a surface that must stay
MAX_ITERS = 10
STOP_MM = 1e-5  # largest change of a distance at a data or contact point
MIN_SIGMA_MM = 1e-3
MIN_EPS_MM = 1e-7  # the accuracy the system can be solved to
MAX_STEP_MM = 0.1  # largest parameter step; the ridge grows until the step is within it


@dataclass(frozen=True, slots=True, eq=False)
class Contact:
    """Points that should lie on all of ``faces``: samples of a shared edge, or one vertex."""

    faces: tuple[int, ...]
    points: np.ndarray  # (n, 3)
    eps: np.ndarray  # (n,) accuracy asked for


class _Surface:
    """One surface while it is adjusted: ``start`` holds the distances of its data to the first
    frame, ``weight`` is ``1 / (n sigma^2)``; rotations turn about ``centre`` (mm at ``length``)."""

    __slots__ = ("centre", "data", "frame", "kind", "length", "start", "weight")

    def __init__(self, kind: str, frame: dict, data: np.ndarray, start: np.ndarray, weight: float,
                 centre: np.ndarray, length: float) -> None:  # fmt: skip
        self.kind, self.frame, self.data, self.start = kind, frame, data, start
        self.weight, self.centre, self.length = weight, centre, length

    def distance(self, X: np.ndarray) -> np.ndarray:
        return primitive_distance(self.kind, self.frame, X)

    def terms(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Signed distances ``d``, normals ``n`` and ``dd/dp`` (``(n, DOF)``) at ``X``: per mm of
        translation, of rotation about the centre (mm at ``length``) and of each size."""
        n = primitive_normal(self.kind, self.frame, X)
        J = np.zeros((len(X), DOF))
        J[:, :3] = -n
        r = X - self.centre
        J[:, 3] = r[:, 2] * n[:, 1] - r[:, 1] * n[:, 2]
        J[:, 4] = r[:, 0] * n[:, 2] - r[:, 2] * n[:, 0]
        J[:, 5] = r[:, 1] * n[:, 0] - r[:, 0] * n[:, 1]
        J[:, 3:6] /= self.length
        if self.kind in ("cylinder", "sphere"):
            J[:, 6] = -1.0
        elif self.kind in ("cone", "torus"):
            f = self.frame
            d = X - f["O"]
            z = d @ f["z"]
            rho = np.linalg.norm(d - z[:, None] * f["z"], axis=1) - f["R"]
            if self.kind == "cone":
                a = f["alpha"]
                J[:, 6] = -(rho * np.sin(a) + z * np.cos(a)) / self.length
            else:
                J[:, 6] = -rho / np.maximum(np.hypot(rho, z), 1e-300)
                J[:, 7] = -1.0
        return self.distance(X), n, J

    def move(self, p: np.ndarray) -> None:
        R = Rotation.from_rotvec(p[3:6] / self.length)
        f = dict(self.frame)
        f["O"] = self.centre + R.apply(f["O"] - self.centre) + p[:3]
        f["z"], f["x"] = R.apply(f["z"]), R.apply(f["x"])
        for key, s in zip(SIZES[self.kind], p[6:], strict=False):
            f[key] = f[key] + (s / self.length if key == "alpha" else s)
        self.frame = f


class _Contacts:
    """All contact points in one array, with up to ``m`` surfaces each (missing ones have a zero
    normal and a zero Jacobian and drop out of every sum)."""

    def __init__(self, contacts: Sequence[Contact], place: Mapping[int, int]) -> None:
        contacts = sorted(contacts, key=lambda c: -len(c.faces))
        self.start = np.vstack([c.points for c in contacts])
        self.points = self.start.copy()
        n = [len(c.points) for c in contacts]
        self.eps2 = np.maximum(np.concatenate([c.eps for c in contacts]), MIN_EPS_MM) ** 2
        self.first = np.concatenate([[0], np.cumsum(n)[:-1]])  # of every contact
        # an edge counts once, however many samples it has
        self.share = np.repeat(1.0 / np.array(n, float), n)
        self.m = len(contacts[0].faces)
        self.slots = np.full((len(contacts), self.m), -1)
        for i, c in enumerate(contacts):
            self.slots[i, : len(c.faces)] = [place[k] for k in c.faces]
        self.of_point = np.repeat(self.slots, n, axis=0)
        # contacts with more than s surfaces come first: their number, and that of their points
        self.count = [int(np.sum(self.slots[:, s] >= 0)) for s in range(self.m)]
        self.ends = [int(np.sum(self.of_point[:, s] >= 0)) for s in range(self.m)]
        self.where = [np.nonzero(self.of_point == q) for q in range(len(place))]

    def terms(self, surf: Sequence[_Surface]):
        N = len(self.points)
        d, n, J = np.zeros((N, self.m)), np.zeros((N, self.m, 3)), np.zeros((N, self.m, DOF))
        for s, at in zip(surf, self.where, strict=True):
            d[at], n[at], J[at] = s.terms(self.points[at[0]])
        return d, n, J

    def mismatch(self, surf: Sequence[_Surface]) -> float:
        """Largest distance of a contact point to one of its surfaces."""
        return max(float(np.abs(s.distance(self.points[at[0]])).max())
                   for s, at in zip(surf, self.where, strict=True))  # fmt: skip


def joint_primitives(
    supports: Mapping[int, Support],
    data: Mapping[int, np.ndarray],
    contacts: Sequence[Contact],
    *,
    kappa_mm: float,
    fixed: Collection[int] = (),
    initial: Mapping[int, dict] | None = None,
    sigma_mm: Mapping[int, float] | None = None,
) -> tuple[dict[int, dict], dict[str, Any]]:
    """New frames of the supports that take part in a contact (module docstring), and a report.
    ``data[k]``: the points surface ``k`` was fitted to; surfaces in ``fixed`` do not move.
    ``initial``: frames of an earlier adjustment to start from (the changes still count from
    ``supports``). ``sigma_mm``: the uncertainty of each surface's data where the caller knows it
    better than the misfit at a few points tells."""
    contacts = [c for c in contacts if len(c.faces) > 1 and len(c.points)]
    used = sorted({k for c in contacts for k in c.faces})
    if not used:
        return {}, {"surfaces": 0}
    surf, blocks, own = [], [], []
    for k in used:
        kind, frame = supports[k]
        Y = data[k]
        c0 = Y.mean(axis=0)
        e = primitive_distance(kind, frame, Y)
        var = (max(float(np.mean(e**2)), MIN_SIGMA_MM**2) if sigma_mm is None
               else float(sigma_mm[k]) ** 2)  # fmt: skip
        frame = initial.get(k, frame) if initial and k not in fixed else frame
        s = _Surface(kind, frame, Y, e, 1.0 / (len(e) * var), c0,
                     max(float(np.linalg.norm(Y - c0, axis=1).max()), 1e-9))  # fmt: skip
        J = s.terms(Y)[2]
        H = J.T @ J * s.weight
        # a surface changes by some 0.01 mm: the block of its data stays the same
        H[np.diag_indices(DOF)] += (HOLD if k in fixed else RIDGE) / var
        surf.append(s)
        own.append(J)
        blocks.append(H)
    n = DOF * len(used)
    scale = np.repeat([s.weight * len(s.start) for s in surf], DOF)
    con = _Contacts(contacts, {k: i for i, k in enumerate(used)})
    index = np.arange(DOF)
    step, iters = np.inf, 0
    first = con.mismatch(surf)
    while step > STOP_MM and iters < MAX_ITERS:
        g = np.zeros((len(used), DOF))
        coo = [(np.arange(len(used)), np.arange(len(used)), np.array(blocks))]
        for i, s in enumerate(surf):
            g[i] = own[i].T @ (s.distance(s.data) - s.start) * s.weight
        d, N, J = con.terms(surf)
        d = d + np.einsum("nij,nj->ni", N, con.start - con.points)  # linearised at the start
        W = np.linalg.inv(kappa_mm**2 * np.einsum("nij,nkj->nik", N, N)
                          + con.eps2[:, None, None] * np.eye(con.m))  # fmt: skip
        Wd = np.einsum("nij,nj->ni", W, d) * con.share[:, None]
        for i in range(con.m):
            c, e = con.count[i], con.ends[i]
            rows = con.slots[:c, i]
            np.add.at(g, rows, np.add.reduceat(J[:e, i] * Wd[:e, i, None], con.first[:c]))
            for j in range(i + 1):
                w = (W[:e, i, j] * con.share[:e])[:, None, None]
                B = np.add.reduceat(J[:e, i, :, None] * (w * J[:e, j, None, :]), con.first[:c])
                coo.append((rows, con.slots[:c, j], B))
                if i != j:
                    coo.append((con.slots[:c, j], rows, np.swapaxes(B, 1, 2)))
        r = np.concatenate([(DOF * a[:, None, None] + index[:, None] + 0 * index).ravel()
                            for a, _, _ in coo])  # fmt: skip
        c = np.concatenate([(DOF * b[:, None, None] + 0 * index[:, None] + index).ravel()
                            for _, b, _ in coo])  # fmt: skip
        H = sp.csc_array((np.concatenate([B.ravel() for _, _, B in coo]), (r, c)), shape=(n, n))
        extra = 0.0
        while True:
            p = -splu((H + sp.diags_array(extra * scale)).tocsc()).solve(g.ravel())
            if np.isfinite(p).all() and np.abs(p).max() <= MAX_STEP_MM:
                break
            extra = max(10.0 * extra, RIDGE)
        p = p.reshape(-1, DOF)
        moved = np.einsum("nij,nij->ni", J, p[con.of_point])
        con.points = con.start - kappa_mm**2 * np.einsum(
            "nij,ni->nj", N, np.einsum("nij,nj->ni", W, d + moved))  # fmt: skip
        step = max(float(np.abs(x).max())
                   for x in (moved, *(J @ q for J, q in zip(own, p, strict=True))))  # fmt: skip
        for s, q in zip(surf, p, strict=True):
            s.move(q)
        iters += 1
    change = [float(np.abs(s.distance(s.data) - s.start).max()) for s in surf]
    info = {"surfaces": len(used), "contacts": len(contacts), "iterations": iters,
            "last_step_mm": step, "mismatch_before_mm": first,
            "mismatch_after_mm": con.mismatch(surf),
            "data_change_max_mm": max(change)}  # fmt: skip
    return {k: s.frame for k, s in zip(used, surf, strict=True) if k not in fixed}, info


__all__ = ["Contact", "joint_primitives"]
