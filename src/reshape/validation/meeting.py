"""Common points of two faces: found by Newton's method, proved by Krawczyk's (report 37, S4-F).

**Finding.** ``common_points`` looks for ``S_A(u, v) = S_B(s, t)`` (three equations, four unknowns)
in pairs of Bezier cells by Gauss-Newton steps of least length. A pair of faces with such a point
beyond their shared boundary cannot be separated, however far it is subdivided: the subdivision
stops there. Nothing is cleared by it, so a wrong or missed point costs work, never a verdict.

**Proving.** A small distance between two computed points does not prove that the surfaces meet:
they may be a rounding error apart. ``proved_crossing`` fixes one of the four parameters and shows
that the other three have a solution in a box ``X`` of radius ``r`` about the computed one, ``x``.
With ``Y`` an approximate inverse of the Jacobian and ``J(X)`` an enclosure of it over the box,

    K = x - Y F(x) + (I - Y J(X)) (X - x)  inside  X   =>   exactly one solution in ``X``

(Krawczyk). ``J(X)`` comes from the Bernstein coefficients of the two patches restricted to the
box; every quantity is widened by a bound of its rounding error (``ROUND`` times its magnitude:
the chains here have fewer than 200 operations, each off by at most 1.2e-16 of its result). The
same condition shows the Jacobian regular over the box, hence the two normals not parallel: the
surfaces **cross**, they do not merely touch. A tangential contact cannot be proved this way, by
its nature (a change of 1e-16 mm opens it); it stays a numerical finding and is reported as one.

**Finding it again.** ``crossing_near`` looks for a common point near two given points of the faces,
from patch to patch: whether the reference has the crossing that was found on the result. It is
that one when the normals there are not much closer to each other (``LEAST_ANGLE``): two faces that
only touch on the reference, and have been pushed through each other since, are nearly parallel
where they do.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..geometry.bernstein import restricted
from ..kernel.bezier import FacePatches
from .facenet import _hodographs

STEPS = 10  # Newton steps
ACROSS = 20  # ... from patch to patch
FACING = 3  # ... of two small, nearly parallel cells
SAME_MM = 1e-9  # a common point found that way: close enough to tell a touch from a crossing
LEAST_ANGLE = 0.5  # of the angle at which the faces cross on the result
MEET_MM = 1e-7  # a computed common point: this close
ROUND = 1e-13  # bound of the relative rounding error of the evaluations below
RADII = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)  # boxes tried, in parameters of the Bezier patch


@lru_cache(maxsize=64)
def _binomials(n: int) -> np.ndarray:
    return np.array([math.comb(n, i) for i in range(n + 1)], float)


def _basis(d: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bernstein polynomials of degree ``d`` at ``t`` ``(M,)`` and their derivatives."""
    def b(n):
        i = np.arange(n + 1)
        return _binomials(n) * t[:, None] ** i * (1.0 - t)[:, None] ** (n - i)

    low = np.pad(b(d - 1), ((0, 0), (1, 1)))
    return b(d), d * (low[:, :-1] - low[:, 1:])


def frames(P: np.ndarray, s: np.ndarray, t: np.ndarray):
    """Points and derivatives of the patches ``P`` ``(M, p, q, 4)`` at ``(s, t)``, each its own."""
    (bs, ds), (bt, dt) = _basis(P.shape[1] - 1, s), _basis(P.shape[2] - 1, t)
    H, Hs, Ht = (np.einsum("mi,mj,mijk->mk", x, y, P) for x, y in ((bs, bt), (ds, bt), (bs, dt)))
    w = H[:, 3:]
    X = H[:, :3] / w
    return X, (Hs[:, :3] - X * Hs[:, 3:]) / w, (Ht[:, :3] - X * Ht[:, 3:]) / w


def common_points(PA: np.ndarray, PB: np.ndarray):
    """Per pair of patches: parameters ``(M, 4)`` in both unit squares after Newton's method from
    the middle, the points on A, and their distances from the points on B."""
    x = np.full((len(PA), 4), 0.5)
    for _ in range(STEPS):
        (a, au, av), (b, bu, bv) = frames(PA, x[:, 0], x[:, 1]), frames(PB, x[:, 2], x[:, 3])
        J, old = np.stack([au, av, -bu, -bv], 2), x
        x = np.clip(x - np.einsum("mij,mj->mi", np.linalg.pinv(J, rcond=1e-9), a - b), 0.0, 1.0)
        if np.abs(x - old).max() < 1e-15:
            break
    a, b = frames(PA, x[:, 0], x[:, 1])[0], frames(PB, x[:, 2], x[:, 3])[0]
    return x, a, np.linalg.norm(a - b, axis=1)


def least_distance(PA: np.ndarray, PB: np.ndarray) -> np.ndarray:
    """Per pair of small patches the distance of the closest two points found: a common one, or two
    that face each other, where the patches are nearly parallel (Newton's method for a common point
    of two that hardly miss each other runs off). Never less than the patches' distance."""
    best = common_points(PA, PB)[2]
    x = np.full((len(PA), 4), 0.5)
    for _ in range(FACING):
        (a, au, av), (b, bu, bv) = frames(PA, x[:, 0], x[:, 1]), frames(PB, x[:, 2], x[:, 3])
        best = np.minimum(best, np.linalg.norm(a - b, axis=1))
        m, n = np.cross(au, av), np.cross(bu, bv)
        n = m + np.where(np.einsum("mi,mi->m", m, n) < 0.0, -1.0, 1.0)[:, None] * n
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        flat = np.eye(3) - n[:, :, None] * n[:, None]  # what is left across the common normal
        J = flat @ np.stack([au, av, -bu, -bv], 2)
        F = np.einsum("mij,mj->mi", flat, a - b)
        x = np.clip(x - np.einsum("mij,mj->mi", np.linalg.pinv(J, rcond=1e-9), F), 0.0, 1.0)
    a, b = frames(PA, x[:, 0], x[:, 1])[0], frames(PB, x[:, 2], x[:, 3])[0]
    return np.minimum(best, np.linalg.norm(a - b, axis=1))


def _derivatives(P: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Middle and radius ``(3, 2)`` of the derivatives of one patch ``(1, p, q, 4)`` over a box
    ``(s0, s1, t0, t1)``: numerators ``X_u w - X w_u`` over the range of ``w^2``."""
    a, b = box[None, 0], box[None, 1]
    Q = restricted(restricted(P, 1, a, b), 2, box[None, 2], box[None, 3])
    w = Q[..., 3]
    q = np.array([1.0 / w.max() ** 2, 1.0 / w.min() ** 2])
    mid, rad = np.empty((3, 2)), np.empty((3, 2))
    for c, H in enumerate(_hodographs(Q)):
        d, h = P.shape[c + 1] - 1, box[2 * c + 1] - box[2 * c]
        H = H.reshape(-1, 3) * d
        ends = np.stack([H.min(0) * q[0], H.min(0) * q[1], H.max(0) * q[0], H.max(0) * q[1]])
        # differences of control points over a small box: the error is relative to the points
        err = ROUND * d * float(np.abs(Q[..., :3]).max() * w.max()) * q[1]
        lo, hi = (ends.min(0) - err) / h, (ends.max(0) + err) / h
        mid[:, c], rad[:, c] = 0.5 * (lo + hi), 0.5 * (hi - lo) * (1.0 + ROUND)
    return mid, rad


def proved_crossing(PA: np.ndarray, PB: np.ndarray, x: np.ndarray) -> dict | None:
    """Proof that the patches ``PA`` and ``PB`` ``(p, q, 4)`` cross near the parameters ``x``
    ``(4,)`` (module doc), or ``None``: the box and the angle of the normals there."""
    PA, PB = PA[None], PB[None]
    (a, au, av), (b, bu, bv) = frames(PA, x[:1], x[1:2]), frames(PB, x[2:3], x[3:4])
    F = (a - b)[0]
    J = np.stack([au[0], av[0], -bu[0], -bv[0]], 1)
    na, nb = np.cross(au[0], av[0]), np.cross(bu[0], bv[0])
    sin = np.linalg.norm(np.cross(na, nb)) / max(np.linalg.norm(na) * np.linalg.norm(nb), 1e-300)
    det = [abs(np.linalg.det(np.delete(J, k, 1))) for k in range(4)]
    k = int(np.argmax(det))
    if not det[k] > 0.0:
        return None
    use = [c for c in range(4) if c != k]
    err = ROUND * float(max(np.abs(P[..., :3] / P[..., 3:]).max() for P in (PA, PB)))
    Y = np.linalg.inv(J[:, use])
    for r in RADII:
        lo, hi = x - r, x + r
        if lo.min() < 0.0 or hi.max() > 1.0:
            continue
        box = np.stack([lo, hi], 1)
        (ma, ra), (mb, rb) = (_derivatives(P, box[c : c + 2].ravel())
                              for P, c in ((PA, 0), (PB, 2)))  # fmt: skip
        mid, rad = np.concatenate([ma, -mb], 1)[:, use], np.concatenate([ra, rb], 1)[:, use]
        aY = np.abs(Y)
        slope = np.abs(np.eye(3) - Y @ mid) + aY @ rad + ROUND * (aY @ np.abs(mid) + 1.0)
        move = np.abs(Y @ F) + aY @ (np.abs(F) * ROUND + err)
        if (move + slope.sum(1) * r < r * (1.0 - ROUND)).all():
            return {"point": a[0].tolist(), "box": float(r),
                    "normals_deg": math.degrees(math.asin(min(sin, 1.0)))}  # fmt: skip
    return None


def _bezier_parameter(x: float, ends: np.ndarray | None) -> float:
    """A face parameter in the scale of ``FacePatches.rect`` (the inverse of ``native``)."""
    if ends is None:
        return x
    k = int(np.clip(np.searchsorted(ends, x, side="right") - 1, 0, len(ends) - 2))
    w = ends[k + 1] - ends[k]
    T, h = math.tan(0.5 * (x - ends[k])), 0.5 * w
    return ends[k] + w * T / (math.sin(h) + T * (1.0 - math.cos(h)))


def _own_scale(fp: FacePatches, uv) -> tuple[float, float]:
    """The face's parameters ``uv`` in the scale of ``FacePatches.rect``."""
    u, v = (_bezier_parameter(float(x), e) for x, e in zip(uv, fp.arcs, strict=True))
    return u, v


def locate(fp: FacePatches, uv) -> tuple[int, np.ndarray] | None:
    """The Bezier patch that holds the face's parameters ``uv`` and the parameters in it."""
    return _holding(fp, *_own_scale(fp, uv))


def _holding(fp: FacePatches, u: float, v: float) -> tuple[int, np.ndarray] | None:
    q = fp.rect
    hit = np.flatnonzero((q[:, 0] <= u) & (u <= q[:, 1]) & (q[:, 2] <= v) & (v <= q[:, 3]))
    if not len(hit):
        return None
    k = int(hit[0])
    return k, np.array([(u - q[k, 0]) / (q[k, 1] - q[k, 0]), (v - q[k, 2]) / (q[k, 3] - q[k, 2])])


def value(fp: FacePatches, uv) -> np.ndarray | None:
    """The face's point at its own parameters ``uv`` (``None`` outside its patches)."""
    at = locate(fp, uv)
    return None if at is None else frames(fp.ctrl[at[0]][None], at[1][:1], at[1][1:])[0][0]


def crossing_at(fa: FacePatches, a, fb: FacePatches, b) -> dict | None:
    """``proved_crossing`` at the parameters ``a`` of one face and ``b`` of the other."""
    pa, pb = locate(fa, a), locate(fb, b)
    if pa is None or pb is None:
        return None
    return proved_crossing(fa.ctrl[pa[0]], fb.ctrl[pb[0]], np.concatenate([pa[1], pb[1]]))


def crossing_near(fa: FacePatches, a, fb: FacePatches, b, reach: float,
                  angle: float | None = None) -> dict | None:  # fmt: skip
    """A crossing within ``reach`` of the faces' points at the parameters ``a`` and ``b`` (module
    doc): a proved one, or, where the faces cross on another shape at ``angle`` degrees, a common
    point at which they cross here as well. ``None``: none is found. ``point``, ``normals_deg``,
    ``box`` (of the proof), ``points`` of both faces and ``at``, the patch of either with the
    point's place in the scale of ``FacePatches.rect``."""
    x = np.array([*_own_scale(fa, a), *_own_scale(fb, b)])
    ends = np.array([[f.rect[:, c].min(), f.rect[:, c + 1].max()]
                     for f in (fa, fb) for c in (0, 2)])  # fmt: skip
    begun = None
    for _ in range(ACROSS):
        x = np.clip(x, *ends.T)
        pa, pb = _holding(fa, *x[:2]), _holding(fb, *x[2:])
        if pa is None or pb is None:
            return None
        width = np.concatenate([np.diff(f.rect[p[0]].reshape(2, 2))[:, 0]
                                for f, p in ((fa, pa), (fb, pb))])  # fmt: skip
        (p, pu, pv), (q, qu, qv) = (frames(f.ctrl[k][None], t[:1], t[1:])
                                    for f, (k, t) in ((fa, pa), (fb, pb)))  # fmt: skip
        now, F = np.stack([p[0], q[0]]), (p - q)[0]
        begun = now if begun is None else begun
        if np.linalg.norm(now - begun, axis=1).max() > reach:
            return None
        if np.linalg.norm(F) <= SAME_MM:
            found = proved_crossing(fa.ctrl[pa[0]], fb.ctrl[pb[0]], np.concatenate([pa[1], pb[1]]))
            if found is None and angle is not None:
                m, n = np.cross(pu[0], pv[0]), np.cross(qu[0], qv[0])
                sin = np.linalg.norm(np.cross(m, n))
                between = math.degrees(math.atan2(sin, abs(float(m @ n))))
                found = {"point": now[0].tolist(), "normals_deg": between}
            if found is not None and found["normals_deg"] >= LEAST_ANGLE * (angle or 0.0):
                return {**found, "at": [(pa[0], x[:2]), (pb[0], x[2:])], "points": now}
        J = np.stack([pu[0], pv[0], -qu[0], -qv[0]], 1) / width
        long = np.maximum(np.linalg.norm(J, axis=0), 1e-300)  # the shortest way in mm
        x = x - np.linalg.pinv(J / long, rcond=1e-9) @ F / long
    return None


def in_cells(rect: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The parameters ``x`` ``(M, 2)`` in the unit squares of cells, as points of their faces'
    parameter rectangles ``(M, 4)`` of no size."""
    u = rect[:, 0] + x[:, 0] * (rect[:, 1] - rect[:, 0])
    v = rect[:, 2] + x[:, 1] * (rect[:, 3] - rect[:, 2])
    return np.stack([u, u, v, v], 1)


__all__ = ["MEET_MM", "common_points", "crossing_at", "crossing_near", "frames", "in_cells",
           "least_distance", "proved_crossing", "value"]  # fmt: skip
