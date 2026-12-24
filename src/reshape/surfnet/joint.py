"""Joint adjustment of analytic surfaces that meet at shared edges and vertices (report 39).

Each analytic face is refitted to its own data, so four refits around a vertex do not pass through
one point, and a cylinder refitted next to a plane is no longer tangent to it. The misfits are
small (0.002 to 0.006 mm on SimJEB 55 and 280) but wider than the gap between two faces at a cusp.
``joint_primitives`` changes the parameters of all refits together, by the least amount:

    minimise  sum_f |change of the distances at the data of f|^2 / (n_f sigma_f^2)
            + sum_c min_x |x - x_c|^2 / kappa^2 + |distances of x to the surfaces of c|^2 / eps_c^2

over the parameters ``p`` of the primitives; the first sum is taken to first order, the surfaces
move by some 0.01 mm. ``sigma_f`` is the misfit of the refit at its own data: a cylinder that fits
its nodes to 0.004 mm hardly moves for a plane that fits to 0.02 mm. A
contact ``c`` is a point ``x_c`` of a shared edge or vertex; the common point ``x`` may lie beside
it, with standard deviation ``kappa``. To first order it is eliminated exactly (Schur complement):
what is left is ``d_c^T W_c d_c`` with the distances ``d_c`` at ``x_c``, the normals ``N_c`` there
and ``W_c = (eps_c^2 I + kappa^2 N_c N_c^T)^-1``. Transverse surfaces have a common point near any
position, so ``W_c`` is weak for them. Where more than three surfaces meet, ``N_c N_c^T`` is
singular and ``W_c`` demands agreement to ``eps_c``. ``kappa`` has to be what the point may move
later on (``Contact.kappa``): a corner of SimJEB 169 at the end of an edge of 0.47 mm may move by
0.002 mm, was taken for one that goes 0.0125 mm, and stayed 0.004 mm off its three planes.

Two surfaces that touch, as a fillet and the plane beside it, still have a common point close by
when they sink into each other, and a kink along it: 0.1 mm sideways on a radius of 3 mm are 0.0017
mm of depth and 1.9 degrees. Where they should be ``smooth`` the difference of their normals at the
common point joins the sum, over the angle asked for. Along an edge this is the condition of the
rolling ball for plane, cylinder, cone, sphere and torus, without a separate equation for each pair
of kinds, and the point goes to the line of contact by itself.

A narrow face may end where the two faces beside it meet: there all three contain one line, and its
two edges leave the corner along it and part with the square of the distance. After three refits of
their own the planes of SimJEB 55 F27, F28 and F40 miss a common line by 8.6e-4 rad. Then the two
edges cross once more, 0.012 mm from the corner, and between the two places the faces beside the
narrow one run through each other: no curve on such surfaces avoids that. So for each three such
faces (``Contact.lines``) the volume their normals span is a condition as well.

Two surfaces that are only nearly tangent meet along a curve that runs far when one of them
moves a little: how far tells their curvature, not their normals. So the steps are Newton's: the
force ``W_c d_c`` on a point times the second derivatives of its distances joins the system before
the point is eliminated. With the normals alone the steps shrank by 7 to 10 % each (SimJEB 275,
345). Every point is taken to where it costs least before the next step. Steps that do not lower
the sum above are followed by others: a step along a constraint that is curved leaves it in the
second order, and the next one leads back. After ``PATIENCE`` of them the adjustment returns to its
best state and goes on without the second derivatives, and with shorter and shorter steps.

The parameters are a rigid motion of the surface and its sizes (radii, half angle), so a primitive
keeps its kind. A motion that maps the surface onto itself has no effect on any distance, and one
that turns a narrow strip about its middle hardly any. A small ridge on the whole change keeps it
where it is (on the steps alone it only slows the motion down: a plane of SimJEB 55 went on by 0.035
mm per step for as many steps as it was given), and what is left of the first kind is taken back at
the end (``turned``): the pole of a fillet ball of 3 mm had gone 0.16 mm off, and the corner with
it.

Surfaces that no chain of contacts links know nothing of each other, so each group that hangs
together is adjusted on its own, with a sparse system of one block per surface and per pair that
meets. The 2413 analytic faces of SimJEB 394 are 364 groups of at most 143. In one system the steps
of all were as many as the slowest group needs, and one group that found no rest on SimJEB 220 kept
the others from theirs. A caller that adjusts again after it has given up some surfaces hands the
groups ``done`` back: those that are still the same are not looked at again."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

from .skeleton import Support

DOF = 8  # rigid motion and up to two sizes; unused ones only see the ridge
RIDGE = 1e-3  # of the data term, per change: motions along the surface itself, or nearly
HOLD = 1e9  # of the data term: a surface that must stay
MAX_ITERS = 40
SOFT = 0.1  # least stiffness of a contact point, of 1 / kappa^2: curved surfaces may pull it away
SETTLE = 16  # steps of the contact points on surfaces that have moved
PATIENCE = 2  # steps in a row that cost more than the best place so far
SETTLED_MM = 1e-9
STOP_MM = 1e-5  # largest change of a distance at a data or contact point
MIN_SIGMA_MM = 1e-3
MIN_EPS_MM = 1e-7  # the accuracy the system can be solved to
LINE_RAD = 1e-5  # accuracy asked of a line common to three tangent planes
REACH_MM = 0.3  # largest first parameter step; twice as much after every step that helps
TINY_MM = 1e-12


@dataclass(frozen=True, slots=True, eq=False)
class Contact:
    """Points that should lie on all of ``faces``: samples of a shared edge, or one vertex. Faces
    in one group of ``smooth`` should have a common tangent plane there, the tangent planes of each
    three of ``lines`` a common line."""

    faces: tuple[int, ...]
    points: np.ndarray  # (n, 3)
    eps: np.ndarray  # (n,) accuracy asked for
    smooth: tuple[tuple[int, ...], ...] = ()
    angle: float = 1e-3  # accuracy asked for of a common tangent plane, in rad
    kappa: float | None = None  # how far the points may move, where that is less than elsewhere
    lines: tuple[tuple[int, int, int], ...] = ()

    def pairs(self) -> tuple[tuple[int, int], ...]:
        """The places in ``faces`` of each two that touch."""
        return tuple((self.faces.index(g[0]), self.faces.index(k)) for g in self.smooth
                     for k in g[1:])  # fmt: skip

    def threes(self) -> tuple[tuple[int, ...], ...]:
        """The places in ``faces`` of each three with a common line."""
        return tuple(tuple(self.faces.index(k) for k in g) for g in self.lines)


def _cross(v: np.ndarray) -> np.ndarray:
    """``(n, 3, 3)``: the matrices that turn ``w`` into ``w x v``."""
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 1, 2], out[:, 2, 0] = v[:, 2], v[:, 0], v[:, 1]
    return out - np.swapaxes(out, 1, 2)


@dataclass(frozen=True, slots=True, eq=False)
class Surfaces:
    """All surfaces of an adjustment as arrays over them. With ``rho`` and ``h``, the distances from
    and along the axis, the profile of a surface is a line (plane, cylinder, cone) or a circle
    (sphere, torus): its distance is ``(rho - R) cos b - h sin b`` or ``hypot(rho - R, h) - b``.

    Parameters of a change: translation, rotation about ``centre`` (mm at ``length``), ``R`` and
    ``b`` (an angle in mm at ``length``)."""

    O: np.ndarray  # noqa: E741 - (S, 3) origins, named as in the frames
    x: np.ndarray  # (S, 3) reference directions
    z: np.ndarray  # (S, 3) axes
    R: np.ndarray  # (S,) radius of the profile at the origin
    b: np.ndarray  # (S,) half angle (cylinder 0, plane -90 degrees) or radius of the tube
    round: np.ndarray  # (S,) whether the profile is a circle
    free: np.ndarray  # (S, 2) whether R and b are sizes of the surface
    centre: np.ndarray  # (S, 3)
    length: np.ndarray  # (S,)

    @classmethod
    def of(cls, supports: Sequence[Support], centre: np.ndarray, length: np.ndarray) -> Surfaces:
        kinds, frames = [k for k, _ in supports], [f for _, f in supports]
        R = [f["R"] if k in ("cylinder", "cone", "torus") else 0.0
             for k, f in zip(kinds, frames, strict=True)]  # fmt: skip
        b = [f["R"] if k == "sphere" else f["r"] if k == "torus" else f["alpha"] if k == "cone"
             else 0.0 if k == "cylinder" else -0.5 * np.pi
             for k, f in zip(kinds, frames, strict=True)]  # fmt: skip
        free = [(k in ("cylinder", "torus"), k in ("sphere", "cone", "torus")) for k in kinds]
        return cls(*(np.array([f[key] for f in frames], float) for key in ("O", "x", "z")),
                   np.array(R, float), np.array(b, float),
                   np.array([k in ("sphere", "torus") for k in kinds]), np.array(free),
                   centre, length)  # fmt: skip

    def frame(self, i: int, support: Support) -> dict:
        """Of surface ``i``, in the terms of the frame it started from."""
        kind, f = support
        new = dict(f, O=self.O[i], x=self.x[i], z=self.z[i])
        if kind in ("cylinder", "torus"):
            new["R"] = float(self.R[i])
        if kind in ("sphere", "cone", "torus"):
            new[{"sphere": "R", "cone": "alpha", "torus": "r"}[kind]] = float(self.b[i])
        return new

    def _angle(self) -> np.ndarray:
        """``(S,)`` what a unit of the parameter of ``b`` changes it by."""
        return np.where(self.round, 1.0, 1.0 / self.length)

    def moved(self, p: np.ndarray) -> Surfaces:
        turn = Rotation.from_rotvec(p[:, 3:6] / self.length[:, None])
        return replace(self, O=self.centre + turn.apply(self.O - self.centre) + p[:, :3],
                       x=turn.apply(self.x), z=turn.apply(self.z),
                       R=self.R + self.free[:, 0] * p[:, 6],
                       b=self.b + self.free[:, 1] * p[:, 7] * self._angle())  # fmt: skip

    def change(self, start: Surfaces) -> np.ndarray:
        """The parameters ``(S, DOF)`` by which ``start.moved`` gives the present surfaces."""
        a, b = (np.stack([s.x, np.cross(s.z, s.x), s.z], axis=2) for s in (start, self))
        turn, p = Rotation.from_matrix(b @ np.swapaxes(a, 1, 2)), np.zeros((len(self.R), DOF))
        p[:, :3] = self.O - self.centre - turn.apply(start.O - self.centre)
        p[:, 3:6] = turn.as_rotvec() * self.length[:, None]
        p[:, 6], p[:, 7] = self.R - start.R, (self.b - start.b) / self._angle()
        return p

    def look(self, q: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple]:
        """Signed distances and normals of points ``X`` at their surfaces ``q``, and for the
        derivatives: direction ``e`` from the axis, ``rho``, ``rho - R``, ``h``, distance from the
        circle's centre, ``n . e`` and cosine and sine of ``b``."""
        z, b, arc = self.z[q], self.b[q], self.round[q]
        d = X - self.O[q]
        h = np.einsum("ni,ni->n", d, z)
        e = d - h[:, None] * z
        rho = np.maximum(np.sqrt(np.einsum("ni,ni->n", e, e)), TINY_MM)
        e /= rho[:, None]
        w = rho - self.R[q]
        far, c, s = np.maximum(np.hypot(w, h), TINY_MM), np.cos(b), np.sin(b)
        u, v = np.where(arc, w / far, c), np.where(arc, h / far, -s)
        n = u[:, None] * e + v[:, None] * z
        return np.where(arc, far - b, w * c - h * s), n, (e, rho, w, h, far, u, c, s)

    def first(self, q: np.ndarray, X: np.ndarray, n: np.ndarray, seen: tuple) -> np.ndarray:
        """``(n, DOF)``: how the distances change with the parameters of the surfaces."""
        _, _, w, h, _, u, c, s = seen
        J = np.empty((len(X), DOF))
        J[:, :3] = -n
        r = (X - self.centre[q]) / self.length[q][:, None]
        J[:, 3:6] = np.cross(n, r)
        J[:, 6] = -u
        J[:, 7] = np.where(self.round[q], -1.0, -(w * s + h * c) / self.length[q])
        J[:, 6:] *= self.free[q]
        return J

    def bend(self, q: np.ndarray, n: np.ndarray, seen: tuple) -> np.ndarray:
        """``(n, 3, 3)``: second derivatives of the distances by the points."""
        e, rho, _, _, far, u, _, _ = seen
        z, arc = self.z[q], np.where(self.round[q], 1.0 / far, 0.0)
        t = np.cross(z, e)
        H = (u / rho - arc)[:, None, None] * t[:, :, None] * t[:, None]
        return H + arc[:, None, None] * (np.eye(3) - n[:, :, None] * n[:, None])

    def turn(self, q: np.ndarray, X: np.ndarray, n: np.ndarray, seen: tuple, H: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Second derivatives of the distances by the points and the parameters ``(n, 3, DOF)``
        and by the parameters twice ``(n, DOF, DOF)``. The surface takes its curvature ``H`` along
        and turns its normal."""
        e, _, w, h, _, _, c, s = seen
        length = self.length[q][:, None]
        r = (X - self.centre[q]) / length
        D, E = np.zeros((len(X), 3, DOF)), np.zeros((len(X), 3, DOF))  # its motion, the turn
        D[:, :, :3] = np.eye(3)
        D[:, :, 3:6] = _cross(r)
        D[:, :, 6] = self.free[q, 0][:, None] * e
        E[:, :, 3:6] = _cross(n / length)
        cone = self.free[q, 1] & ~self.round[q]
        E[:, :, 7] = -(s[:, None] * e + c[:, None] * self.z[q]) * cone[:, None] / length
        HD = H @ D
        P = np.swapaxes(D, 1, 2) @ HD
        P[:, :3, 3:6] -= E[:, :, 3:6]
        P[:, 3:6, :3] -= np.swapaxes(E[:, :, 3:6], 1, 2)
        half = np.einsum("nij,ni->nj", D, E[:, :, 7])  # the motion along the turn of a half angle
        P[:, 7] -= half
        P[:, :, 7] -= half
        P[:, 7, 7] -= cone * (w * c - h * s) / length[:, 0] ** 2
        nr = n[:, :, None] * (r / length)[:, None]
        P[:, 3:6, 3:6] += 0.5 * (nr + np.swapaxes(nr, 1, 2))
        P[:, 3:6, 3:6] -= np.einsum("nii->n", nr)[:, None, None] * np.eye(3)
        return E - HD, P


def turned(kind: str, frame: dict, start: dict, z: np.ndarray | None = None) -> dict:
    """The same surface with the axes and origin that differ least from ``start``. The axis of a
    sphere is free: that of ``start``, or ``z``."""
    f = dict(frame)
    if kind == "sphere":
        f["z"] = start["z"] if z is None else z / np.linalg.norm(z)
    w = np.cross(start["z"], f["z"])
    s, c = float(np.linalg.norm(w)), float(start["z"] @ f["z"])
    if s > 0.0:
        f["x"] = Rotation.from_rotvec(np.arctan2(s, c) / s * w).apply(start["x"])
    else:
        f["x"] = start["x"]
    if kind in ("cylinder", "plane"):
        along = float((start["O"] - f["O"]) @ f["z"]) * f["z"]
        f["O"] = f["O"] + along if kind == "cylinder" else start["O"] - along
    return f


class _Contacts:
    """The points of all contacts of one kind (number of surfaces, and which of them touch or have
    a line in common): ``points``, where they cost least on the surfaces they were settled on, and
    ``force``, what each surface pulls with after the last step of the surfaces. The rows of a point
    are its distances, for two that touch the difference of their normals, and for three with a
    common line the volume of theirs."""

    def __init__(self, contacts: Sequence[Contact], place: Mapping[int, int], kappa_mm: float
                 ) -> None:  # fmt: skip
        self.start = np.vstack([c.points for c in contacts])
        self.points = self.start
        n = np.array([len(c.points) for c in contacts])
        self.stiff = np.repeat([1.0 / (c.kappa or kappa_mm) ** 2 for c in contacts], n)
        self.first = np.concatenate([[0], np.cumsum(n)[:-1]])  # of every contact
        self.share = np.repeat(1.0 / n, n)  # an edge counts once, however many samples it has
        self.slots = np.array([[place[k] for k in c.faces] for c in contacts])
        self.of_point = np.repeat(self.slots, n, axis=0)
        self.pairs = np.array(contacts[0].pairs(), int).reshape(-1, 2).T
        self.threes = np.array(contacts[0].threes(), int).reshape(-1, 3)
        eps = np.concatenate([c.eps for c in contacts])
        angle = np.repeat([c.angle for c in contacts], n)
        self.eps2 = np.maximum(np.column_stack(
            [*[eps] * self.slots.shape[1], *[angle] * 3 * self.pairs.shape[1],
             *[np.full(len(eps), LINE_RAD)] * len(self.threes)]), MIN_EPS_MM) ** 2  # fmt: skip
        self.force = np.zeros(self.of_point.shape)

    def _look(self, surf: Surfaces, X: np.ndarray, rows: np.ndarray | slice = slice(None),
              bent: bool = True):  # fmt: skip
        """Values of the rows, their derivatives ``(n, r, 3)`` by the point (without ``bent`` only
        those of the distances), the bends of the surfaces, and what ``turn`` needs."""
        q = self.of_point[rows]
        n, m = q.shape
        flat, Y = q.ravel(), np.repeat(X, m, axis=0)
        d, normal, seen = surf.look(flat, Y)
        d, N, H = d.reshape(n, m), normal.reshape(n, m, 3), None
        if bent or self.pairs.size or self.threes.size:
            H = surf.bend(flat, normal, seen).reshape(n, m, 3, 3)
        A = N
        if self.pairs.size:
            i, j = self.pairs
            side = np.sign(np.einsum("npx,npx->np", N[:, i], N[:, j]))
            d = np.concatenate([d, (N[:, i] - side[:, :, None] * N[:, j]).reshape(n, -1)], axis=1)
            A = np.concatenate([A, (H[:, i] - side[:, :, None, None] * H[:, j]).reshape(n, -1, 3)],
                               axis=1)  # fmt: skip
        if self.threes.size:
            C = self._across(N)
            d = np.concatenate([d, np.einsum("nrx,nrx->nr", C[:, :, 0], N[:, self.threes[:, 0]])],
                               axis=1)  # fmt: skip
            A = np.concatenate([A, np.einsum("nrsx,nrsxy->nry", C, H[:, self.threes])], axis=1)
        return d, A, H, (flat, Y, normal, seen)

    def _across(self, N: np.ndarray) -> np.ndarray:
        """``(n, r, 3, 3)``: of each three normals, how the volume changes with each of them."""
        a, b, c = np.moveaxis(N[:, self.threes], 2, 0)
        return np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=2)

    def _cost(self, X: np.ndarray, d: np.ndarray, rows: np.ndarray | slice = slice(None)):
        off = X - self.start[rows]
        return self.stiff[rows] * (off**2).sum(axis=1) + (d**2 / self.eps2[rows]).sum(axis=1)

    def _follow(self, X: np.ndarray, d: np.ndarray, A: np.ndarray, H: np.ndarray,
                force: np.ndarray, rows: np.ndarray | slice = slice(None)):  # fmt: skip
        """The points eliminated: inverse of their stiffness with the bends ``H`` of their surfaces
        under ``force``, ``W``, ``A`` times the inverse, the pull towards their start, and the
        forces that bring the rows ``d`` down."""
        stiff = self.stiff[rows][:, None]
        L = np.einsum("nk,nkxy->nxy", force, H)
        w, Q = np.linalg.eigh(stiff[:, None] * np.eye(3) + L)
        inv = (Q / np.maximum(w, SOFT * stiff)[:, None]) @ np.swapaxes(Q, 1, 2)
        AM = A @ inv
        eps2 = self.eps2[rows][:, None] * np.eye(d.shape[1])
        W = np.linalg.inv(AM @ np.swapaxes(A, 1, 2) + eps2)
        g0 = stiff * (X - self.start[rows])
        return inv, W, AM, g0, np.einsum("nij,nj->ni", W, d - np.einsum("nix,nx->ni", AM, g0))

    def mismatch(self, surf: Surfaces) -> tuple[float, float, float]:
        """Largest distance of a point to one of its surfaces, and the largest angles (degrees)
        between two that touch, and between the third and the line of the others of three."""
        m = self.slots.shape[1]
        d, turn, line = np.split(np.abs(self._look(surf, self.points, bent=False)[0]),
                                 [m, m + 3 * self.pairs.shape[1]], axis=1)  # fmt: skip
        turn = np.linalg.norm(turn.reshape(len(d), -1, 3), axis=2)
        return float(d.max()), *(float(np.degrees(x.max(initial=0.0))) for x in (turn, line))

    def settle(self, surf: Surfaces, *tried: np.ndarray) -> float:
        """Take each point, from the best of the places ``tried``, to where it costs least on the
        surfaces as they are; what the points cost there. The floor of a valley between tangent
        surfaces is narrow and curved: a Newton step along it ends beside it, and the next one leads
        back. So a point goes on for ``PATIENCE`` steps that cost more before it returns to its best
        place for a shorter one."""
        n, m = self.of_point.shape
        costs = [self._cost(X, self._look(surf, X, bent=False)[0]) for X in tried]
        X = np.array(tried)[np.argmin(costs, axis=0), np.arange(n)]
        self.points, force, held = X.copy(), self.force.copy(), self.force.copy()
        best, long, bad = np.full(n, np.inf), np.ones(n), np.zeros(n, int)
        step, rows = np.zeros((n, 3)), np.arange(n)
        for _ in range(SETTLE):
            d, A, H, _ = self._look(surf, X, rows)
            cost = self._cost(X, d, rows)
            inv, _, _, g0, f = self._follow(X, d, A, H, force[rows], rows)
            s = -np.einsum("nxy,ny->nx", inv, g0 + np.einsum("nix,ni->nx", A, f))
            f = f[:, :m]
            good = cost < best[rows]
            at = rows[good]
            best[at], self.points[at], held[at], step[at] = cost[good], X[good], f[good], s[good]
            long[at] = 1.0
            force[rows] = f
            bad[rows] = np.where(good, 0, bad[rows] + 1)
            back = bad[rows] > PATIENCE
            at = rows[back]
            bad[at], long[at], force[at] = 0, 0.25 * long[at], held[at]
            X = np.where(back[:, None], self.points[rows] + long[rows, None] * step[rows], X + s)
            go = np.abs(np.where(back[:, None], long[rows, None] * step[rows], s)).max(axis=1)
            rows, X = rows[go > SETTLED_MM], X[go > SETTLED_MM]
            if not len(rows):
                break
        return float(best @ self.share)

    def system(self, surf: Surfaces, newton: bool):
        """What the contacts add to the matrix and right side of a step of the surfaces, with their
        points eliminated: parameters ``(c, k)``, ``(c, k, k)`` and ``(c, k)``; and the function
        that gives the places of the points after a step, the forces on them and how far it changes
        their distances."""
        n, m = self.of_point.shape
        d, A, H, (q, X, normal, seen) = self._look(surf, self.points)
        J = surf.first(q, X, normal, seen)
        C, P = surf.turn(q, X, normal, seen, H.reshape(-1, 3, 3))
        C, k, i = C.reshape(n, m, 3, DOF), m * DOF, np.arange(m)
        f = self.force if newton else np.zeros_like(self.force)
        T = np.moveaxis(f[:, :, None, None] * C, 1, 2).reshape(n, 3, k)
        inv, W, AM, g0, Wd = self._follow(self.points, d, A, H, f)
        K, B = np.zeros((n, d.shape[1], m, DOF)), np.zeros((n, m, DOF, m, DOF))
        K[:, i, i] = J.reshape(n, m, DOF)
        for r, (a, b) in enumerate(self.pairs.T):
            at = slice(m + 3 * r, m + 3 * r + 3)
            side = np.sign(np.einsum("nx,nx->n", A[:, a], A[:, b]))
            K[:, at, a], K[:, at, b] = C[:, a], -side[:, None, None] * C[:, b]
        if self.threes.size:
            across, last = self._across(A[:, :m]), K.shape[1] - len(self.threes)
            for r, at in enumerate(self.threes):
                K[:, last + r, at] = np.einsum("nsx,nsxq->nsq", across[:, r], C[:, at])
        B[:, i, :, i] = np.moveaxis(f[:, :, None, None] * P.reshape(n, m, DOF, DOF), 0, 1)
        K = K.reshape(n, -1, k) - AM @ T
        WK, pulled = W @ K, inv @ T
        B = B.reshape(n, k, k) + np.swapaxes(K, 1, 2) @ WK - np.swapaxes(T, 1, 2) @ pulled
        g = np.einsum("niq,ni->nq", K, Wd) - np.einsum("nxq,nx->nq", pulled, g0)
        g, B = (np.add.reduceat(self.share.reshape(-1, *[1] * (a.ndim - 1)) * a, self.first)
                for a in (g, B))  # fmt: skip

        def back(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
            s = p[self.of_point].reshape(n, k)
            force = Wd + np.einsum("niq,nq->ni", WK, s)
            pull = g0 + np.einsum("nix,ni->nx", A, force) + np.einsum("nxq,nq->nx", T, s)
            return (self.points - np.einsum("nxy,ny->nx", inv, pull), force[:, :m],
                    float(np.abs(np.einsum("nq,nq->n", J, p[q])).max()))  # fmt: skip

        return (DOF * self.slots[:, :, None] + np.arange(DOF)).reshape(-1, k), B, g, back


Adjusted = tuple[dict[int, dict], dict[str, Any]]  # new frames, and a report


def joint_primitives(
    supports: Mapping[int, Support],
    data: Mapping[int, np.ndarray],
    contacts: Sequence[Contact],
    *,
    kappa_mm: float,
    fixed: Collection[int] = (),
    initial: Mapping[int, dict] | None = None,
    sigma_mm: Mapping[int, float] | None = None,
    done: dict[tuple, Adjusted] | None = None,
) -> Adjusted:
    """New frames of the supports that take part in a contact (module docstring), and a report.
    ``data[k]``: the points surface ``k`` was fitted to; surfaces in ``fixed`` do not move.
    ``initial``: frames of an earlier adjustment to start from (the changes still count from
    ``supports``). ``sigma_mm``: the uncertainty of each surface's data where the caller knows it
    better than the misfit at a few points tells. ``done``: the groups adjusted by earlier calls
    with the same supports, data and contacts between the surfaces that are left; new ones are
    added."""
    frames: dict[int, dict] = {}
    reports, done = [], {} if done is None else done
    for group in _groups([c for c in contacts if len(c.faces) > 1 and len(c.points)]):
        used = sorted({k for c in group for k in c.faces})
        key = tuple((k, k in fixed, sigma_mm[k] if sigma_mm else None) for k in used)
        if key not in done:
            done[key] = _adjust_group(
                used, supports, data, group, kappa_mm, fixed, initial, sigma_mm
            )
        frames |= done[key][0]
        reports.append(done[key][1])
    if not reports:
        return {}, {"surfaces": 0}
    total = {key: sum(r[key] for r in reports)
             for key in ("surfaces", "contacts", "smooth", "lines")}  # fmt: skip
    worst = {key: max(r[key] for r in reports) for key in reports[0]
             if key not in (*total, "converged")}  # fmt: skip
    unsettled = sum(not r["converged"] for r in reports)
    return frames, {**total, "groups": len(reports), "converged": not unsettled,
                    "groups_not_converged": unsettled, **worst}  # fmt: skip


def _groups(contacts: Sequence[Contact]) -> list[list[Contact]]:
    """The contacts in groups that have no surface in common."""
    place = {k: i for i, k in enumerate(sorted({k for c in contacts for k in c.faces}))}
    links = [(place[c.faces[0]], place[k]) for c in contacts for k in c.faces]
    if not links:
        return []
    i, j = np.array(links).T
    graph = sp.coo_array((np.ones(len(i)), (i, j)), shape=(len(place), len(place)))
    label = connected_components(graph, directed=False)[1].tolist()
    out: dict[int, list[Contact]] = {}
    for c in contacts:
        out.setdefault(label[place[c.faces[0]]], []).append(c)
    return list(out.values())


def _adjust_group(
    used: list[int],
    supports: Mapping[int, Support],
    data: Mapping[int, np.ndarray],
    contacts: list[Contact],
    kappa_mm: float,
    fixed: Collection[int],
    initial: Mapping[int, dict] | None,
    sigma_mm: Mapping[int, float] | None,
) -> Adjusted:
    """The surfaces ``used`` of one group, adjusted to each other."""
    own, S = [supports[k] for k in used], len(used)
    n = np.array([len(data[k]) for k in used])
    centre = np.array([data[k].mean(axis=0) for k in used])
    Y, of = np.vstack([data[k] for k in used]), np.repeat(np.arange(S), n)
    first = np.concatenate([[0], np.cumsum(n)[:-1]])
    reach = np.maximum.reduceat(np.linalg.norm(Y - centre[of], axis=1), first)
    start = Surfaces.of(own, centre, np.maximum(reach, 1e-9))
    d0, normal, seen = start.look(of, Y)
    var = np.maximum(np.add.reduceat(d0**2, first) / n, MIN_SIGMA_MM**2)
    if sigma_mm is not None:
        var = np.array([float(sigma_mm[k]) ** 2 for k in used])
    J = start.first(of, Y, normal, seen)
    fit = np.stack([j.T @ j for j in np.split(J, first[1:])]) / (n * var)[:, None, None]
    ridge = np.array([HOLD if k in fixed else RIDGE for k in used]) / var
    fit += ridge[:, None, None] * np.eye(DOF)
    surf, total = start, np.zeros((S, DOF))
    if initial:
        surf = Surfaces.of([(kind, f if k in fixed else initial.get(k, f))
                            for k, (kind, f) in zip(used, own, strict=True)],
                           centre, start.length)  # fmt: skip
        total = surf.change(start)
    place = {k: i for i, k in enumerate(used)}
    kinds: dict[tuple, list[Contact]] = {}
    for c in contacts:
        kinds.setdefault((len(c.faces), c.pairs(), c.threes()), []).append(c)
    groups = [_Contacts(kinds[key], place, kappa_mm) for key in sorted(kinds)]

    def mismatch() -> tuple[float, ...]:
        return tuple(max(x) for x in zip(*(con.mismatch(surf) for con in groups), strict=True))

    before = mismatch()

    def system(newton: bool) -> tuple[sp.csc_array, np.ndarray, list[Callable]]:
        """Matrix and right side of a step, and what tells the points of each group about it."""
        g = np.einsum("sij,sj->si", fit, total).ravel()
        k = np.arange(DOF * S).reshape(S, DOF)
        blocks, backs = [(k, fit)], []
        for con in groups:
            k, B, gi, back = con.system(surf, newton)
            np.add.at(g, k, gi)
            blocks.append((k, B))
            backs.append(back)
        rows = np.concatenate([np.repeat(k, k.shape[1], axis=1).ravel() for k, _ in blocks])
        cols = np.concatenate([np.tile(k, k.shape[1]).ravel() for k, _ in blocks])
        values = np.concatenate([B.ravel() for _, B in blocks])
        return sp.csc_array((values, (rows, cols)), shape=(DOF * S, DOF * S)), g, backs

    def cost(*places) -> float:
        """Of the present surfaces, with the points where they cost least from ``places``."""
        points = sum(con.settle(surf, *X) for con, *X in zip(groups, *places, strict=True))
        return float(np.einsum("si,sij,sj->", total, fit, total)) + points

    scale = sp.diags_array(np.repeat(1.0 / var, DOF))
    old = [con.points for con in groups]
    best = (cost(old), surf, total, [(con.points, con.force) for con in groups])
    step, iters, bad, newton, reach = np.inf, 0, 0, True, REACH_MM
    while step > STOP_MM and iters < MAX_ITERS:
        iters += 1
        A, g, backs = system(newton)
        extra = 0.0
        while True:
            p = -splu((A + extra * scale).tocsc()).solve(g)
            if np.isfinite(p).all() and np.abs(p).max() <= reach:
                break
            extra = max(4.0 * extra, RIDGE)
        p = p.reshape(S, DOF)
        old, new = [con.points for con in groups], []
        step = float(np.abs(np.einsum("nq,nq->n", J, p[of])).max())
        for con, back in zip(groups, backs, strict=True):
            X, con.force, moved = back(p)
            new.append(X)
            step = max(step, moved)
        surf, total = surf.moved(p), total + p
        now = cost(new, old)
        if now <= best[0] * (1.0 + 1e-9):
            best = (now, surf, total, [(con.points, con.force) for con in groups])
            bad, newton, reach = 0, True, 2.0 * reach
        elif bad < PATIENCE:
            bad += 1
        else:
            _, surf, total, at = best
            for con, (X, force) in zip(groups, at, strict=True):
                con.points, con.force = X, force
            reach = reach if newton else 0.1 * reach
            bad, newton, step = 0, False, np.inf
    after = mismatch()
    info = {"surfaces": S, "contacts": len(contacts), "iterations": iters,
            "last_step_mm": step, "converged": step <= STOP_MM, "mismatch_before_mm": before[0],
            "mismatch_after_mm": after[0], "smooth": sum(len(c.pairs()) for c in contacts),
            "angle_before_deg": before[1], "angle_after_deg": after[1],
            "lines": sum(len(c.lines) for c in contacts),
            "line_before_deg": before[2], "line_after_deg": after[2],
            "data_change_max_mm": float(np.abs(surf.look(of, Y)[0] - d0).max())}  # fmt: skip
    return {k: turned(own[i][0], surf.frame(i, own[i]), own[i][1])
            for i, k in enumerate(used) if k not in fixed}, info  # fmt: skip


__all__ = ["Contact", "Surfaces", "joint_primitives", "turned"]
