"""Mathematical deformation fields u(X) for benchmark data.

A field maps nominal points X (n, 3, mm, float64) to displacements u(X) (n, 3, mm);
the deformed point is X + u(X). Fields are analytic. They are NOT results of a
physical (FEM, thermal, structural) analysis and they are never reversed by this
library. ``direction`` is a label only (``cold_to_hot``, ``hot_to_cold``,
``unspecified``) that travels with the data.

Affine fields (u = L X + b) additionally give an exact transform of CAD shapes
(``gp_Trsf`` for similarities, ``gp_GTrsf`` otherwise), so the ground-truth
deformed CAD is built without any fitting.

Jacobian convention: ``jacobian(X)[k, i, j] = d u_i / d X_j``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_GTransform, BRepBuilderAPI_Transform
from OCC.Core.gp import gp_GTrsf, gp_Mat, gp_Trsf, gp_XYZ
from OCC.Core.TopoDS import TopoDS_Shape

DIRECTIONS = ("cold_to_hot", "hot_to_cold", "unspecified")


def _unit(v: Sequence[float]) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-length direction vector")
    return v / n


def _frame(axis: Sequence[float], hint: Sequence[float] | None = None) -> np.ndarray:
    """Orthonormal frame E (3x3), columns (a, d, w): a = axis, d = transverse, w = a x d."""
    a = _unit(axis)
    if hint is None:
        trial = np.eye(3)[int(np.argmin(np.abs(a)))]
    else:
        trial = np.asarray(hint, dtype=np.float64)
    d = trial - (trial @ a) * a
    if np.linalg.norm(d) < 1e-12:
        raise ValueError("transverse direction is parallel to the axis")
    d /= np.linalg.norm(d)
    return np.column_stack([a, d, np.cross(a, d)])


def _rotation(axis: Sequence[float], angle: float) -> np.ndarray:
    a = _unit(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _as_points(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("points must have shape (n, 3)")
    return X


def _vec(v, default=None) -> np.ndarray:
    if v is None:
        v = default
    v = np.asarray(v, dtype=np.float64)
    if v.shape != (3,):
        raise ValueError("expected a 3-vector")
    return v


class DeformationField:
    """Base class. Subclasses implement ``_displacement`` and set ``kind``/``_params``."""

    kind = "field"
    is_affine = False

    def __init__(self, direction: str = "unspecified", name: str | None = None) -> None:
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        self.direction = direction
        self.name = name or self.kind
        self._params: dict[str, Any] = {}

    # -- evaluation -------------------------------------------------------------------
    def displacement(self, X) -> np.ndarray:
        """u(X), shape (n, 3), float64."""
        return self._displacement(_as_points(X))

    def _displacement(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def deform(self, X) -> np.ndarray:
        X = _as_points(X)
        return X + self._displacement(X)

    def jacobian(self, X, h: float = 1e-5) -> np.ndarray:
        """du/dX, shape (n, 3, 3). Analytic where a subclass overrides, else central differences."""
        X = _as_points(X)
        J = np.empty((len(X), 3, 3))
        for j in range(3):
            e = np.zeros(3)
            e[j] = h
            J[:, :, j] = (self._displacement(X + e) - self._displacement(X - e)) / (2 * h)
        return J

    @property
    def has_analytic_jacobian(self) -> bool:
        return type(self).jacobian is not DeformationField.jacobian

    # -- description ------------------------------------------------------------------
    @property
    def params(self) -> dict[str, Any]:
        return dict(self._params)

    def spec(self) -> dict[str, Any]:
        """JSON-serialisable description, accepted by ``field_from_spec``."""
        return {
            "kind": self.kind,
            "name": self.name,
            "direction": self.direction,
            "params": _jsonable(self._params),
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, direction={self.direction!r})"

    # -- composition ------------------------------------------------------------------
    def __add__(self, other: DeformationField) -> DeformationField:
        return sum_fields([self, other])

    def translated(self, offset: Sequence[float]) -> DeformationField:
        """The same physical deformation for a part moved by ``offset``: u'(X) = u(X - offset)."""
        return _TranslatedField(self, _vec(offset))


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


class _TranslatedField(DeformationField):
    kind = "translated"

    def __init__(self, base: DeformationField, offset: np.ndarray) -> None:
        super().__init__(base.direction, f"{base.name}@shift")
        self.base = base
        self.offset = offset
        self._params = {"offset": offset, "base": base.spec()}

    def _displacement(self, X):
        return self.base._displacement(X - self.offset)

    def jacobian(self, X, h: float = 1e-5):
        return self.base.jacobian(_as_points(X) - self.offset, h)


class AffineField(DeformationField):
    """u(X) = L X + b. Exact CAD transform available."""

    kind = "affine"
    is_affine = True

    def __init__(
        self,
        L,
        b,
        direction: str = "unspecified",
        name: str | None = None,
    ) -> None:
        super().__init__(direction, name)
        self.L = np.asarray(L, dtype=np.float64).reshape(3, 3)
        self.b = np.asarray(b, dtype=np.float64).reshape(3)
        self._params = {"L": self.L, "b": self.b}

    def _displacement(self, X):
        return X @ self.L.T + self.b

    def jacobian(self, X, h: float = 1e-5):
        return np.broadcast_to(self.L, (len(_as_points(X)), 3, 3)).copy()

    @property
    def matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """(A, t) with deformed point = A X + t, A = I + L, t = b."""
        return np.eye(3) + self.L, self.b.copy()

    @property
    def is_similarity(self) -> bool:
        A, _ = self.matrix
        s2 = np.trace(A.T @ A) / 3
        return bool(np.linalg.det(A) > 0 and np.allclose(A.T @ A, s2 * np.eye(3), atol=1e-13))

    def gtrsf(self) -> gp_GTrsf:
        A, t = self.matrix
        g = gp_GTrsf()
        g.SetVectorialPart(gp_Mat(*A.reshape(-1).tolist()))
        g.SetTranslationPart(gp_XYZ(*t.tolist()))
        return g

    def trsf(self) -> gp_Trsf:
        """gp_Trsf for rigid motions and uniform scaling (similarities) only."""
        if not self.is_similarity:
            raise ValueError("field is not a similarity; use gtrsf()")
        A, t = self.matrix
        tr = gp_Trsf()
        tr.SetValues(*np.column_stack([A, t]).reshape(-1).tolist())
        return tr

    def transform_shape(self, shape: TopoDS_Shape) -> TopoDS_Shape:
        """Exact deformed CAD: ``gp_Trsf`` for similarities, ``BRepBuilderAPI_GTransform`` else.

        GTransform converts faces to B-spline surfaces (exact for an affine map).
        """
        if self.is_similarity:
            op = BRepBuilderAPI_Transform(shape, self.trsf(), True)
        else:
            op = BRepBuilderAPI_GTransform(shape, self.gtrsf(), True)
        return op.Shape()

    def translated(self, offset: Sequence[float]) -> AffineField:
        o = _vec(offset)
        out = AffineField(self.L, self.b - self.L @ o, self.direction, f"{self.name}@shift")
        out._params["offset"] = o
        return out

    def inverse(self) -> AffineField:
        """Exact inverse affine map (benchmark test data only; label direction is swapped)."""
        A, t = self.matrix
        Ai = np.linalg.inv(A)
        flip = {"cold_to_hot": "hot_to_cold", "hot_to_cold": "cold_to_hot"}
        return AffineField(
            Ai - np.eye(3),
            -Ai @ t,
            flip.get(self.direction, "unspecified"),
            f"inverse({self.name})",
        )


class RigidMotion(AffineField):
    """Rotation by ``angle_rad`` about an axis through ``centre``, then ``translation`` (mm)."""

    kind = "rigid"

    def __init__(self, angle_rad=0.0, axis=(0, 0, 1), centre=(0, 0, 0), translation=(0, 0, 0), *,
                 direction="unspecified", name=None):  # fmt: skip
        R = _rotation(axis, angle_rad)
        c = _vec(centre)
        t = _vec(translation)
        L = R - np.eye(3)
        super().__init__(L, t - L @ c, direction, name or self.kind)
        self._params = {
            "angle_rad": float(angle_rad),
            "axis": _unit(axis),
            "centre": c,
            "translation": t,
        }


class UniformExpansion(AffineField):
    """u = e (X - centre); e = amplitude_mm / reference_length_mm (volume scales (1+e)^3)."""

    kind = "uniform_expansion"

    def __init__(self, amplitude_mm=0.1, reference_length_mm=10.0, centre=(0, 0, 0), *,
                 direction="unspecified", name=None):  # fmt: skip
        e = amplitude_mm / reference_length_mm
        c = _vec(centre)
        L = e * np.eye(3)
        super().__init__(L, -L @ c, direction, name or self.kind)
        self.strain = float(e)
        self._params = {
            "amplitude_mm": float(amplitude_mm),
            "reference_length_mm": float(reference_length_mm),
            "centre": c,
            "strain": float(e),
        }


class AxialElongation(AffineField):
    """Axial strain e = amplitude_mm / half_length_mm along ``axis``, lateral strain -poisson e.

    u = e (s a) - poisson e (p - s a), p = X - centre, s = p . a. Ends at s = +-half_length move
    by +-amplitude_mm.
    """

    kind = "axial_elongation"

    def __init__(self, amplitude_mm=0.1, half_length_mm=30.0, poisson=0.3, axis=(0, 0, 1),
                 centre=(0, 0, 0), *, direction="unspecified", name=None):  # fmt: skip
        a = _unit(axis)
        e = amplitude_mm / half_length_mm
        c = _vec(centre)
        P = np.outer(a, a)
        L = e * P - poisson * e * (np.eye(3) - P)
        super().__init__(L, -L @ c, direction, name or self.kind)
        self._params = {
            "amplitude_mm": float(amplitude_mm),
            "half_length_mm": float(half_length_mm),
            "poisson": float(poisson),
            "axis": a,
            "centre": c,
        }


class BendingParabolic(DeformationField):
    """Parabolic transverse deflection: u = A (s/h)^2 d, s = (X - centre) . axis.

    No shear or fibre-length correction (the cross-sections translate, not rotate).
    A (mm) is the deflection at s = +-h = half_length_mm.
    """

    kind = "bending_parabolic"

    def __init__(self, amplitude_mm=0.1, half_length_mm=30.0, axis=(0, 0, 1), bend_dir=None,
                 centre=(0, 0, 0), *, direction="unspecified", name=None):  # fmt: skip
        super().__init__(direction, name)
        self.E = _frame(axis, bend_dir)
        self.c = _vec(centre)
        self.A = float(amplitude_mm)
        self.h = float(half_length_mm)
        self._params = {
            "amplitude_mm": self.A,
            "half_length_mm": self.h,
            "axis": self.E[:, 0],
            "bend_dir": self.E[:, 1],
            "centre": self.c,
        }

    def _displacement(self, X):
        s = (X - self.c) @ self.E[:, 0]
        return (self.A * (s / self.h) ** 2)[:, None] * self.E[:, 1][None, :]

    def jacobian(self, X, h: float = 1e-5):
        X = _as_points(X)
        s = (X - self.c) @ self.E[:, 0]
        g = 2 * self.A * s / self.h**2
        return g[:, None, None] * np.outer(self.E[:, 1], self.E[:, 0])[None]


class BendingArc(DeformationField):
    """Circular-arc pure bending (plane sections stay plane, neutral axis is an arc).

    Frame (a, d, w): s = p.a, t = p.d, p = X - centre. Curvature kappa = 2 A / h^2 (so the
    neutral axis deflects by about A at s = h for small angles), R = 1/kappa, centre of
    curvature at +d. Exact mapping:
        s' = (R - t) sin(kappa s),   t' = R - (R - t) cos(kappa s),   w' = w.
    """

    kind = "bending_arc"

    def __init__(self, amplitude_mm=0.1, half_length_mm=30.0, axis=(0, 0, 1), bend_dir=None,
                 centre=(0, 0, 0), *, direction="unspecified", name=None):  # fmt: skip
        super().__init__(direction, name)
        self.E = _frame(axis, bend_dir)
        self.c = _vec(centre)
        self.A = float(amplitude_mm)
        self.h = float(half_length_mm)
        self.kappa = 2 * self.A / self.h**2
        self._params = {
            "amplitude_mm": self.A,
            "half_length_mm": self.h,
            "axis": self.E[:, 0],
            "bend_dir": self.E[:, 1],
            "centre": self.c,
            "curvature_per_mm": self.kappa,
        }

    def _displacement(self, X):
        q = (X - self.c) @ self.E  # local (s, t, w)
        k = self.kappa
        if k == 0:
            return np.zeros_like(X)
        R = 1.0 / k
        th = k * q[:, 0]
        s2 = (R - q[:, 1]) * np.sin(th)
        t2 = R - (R - q[:, 1]) * np.cos(th)
        loc = np.column_stack([s2 - q[:, 0], t2 - q[:, 1], np.zeros(len(q))])
        return loc @ self.E.T

    def jacobian(self, X, h: float = 1e-5):
        X = _as_points(X)
        q = (X - self.c) @ self.E
        k = self.kappa
        J = np.zeros((len(X), 3, 3))
        if k != 0:
            R = 1.0 / k
            th = k * q[:, 0]
            J[:, 0, 0] = (R - q[:, 1]) * k * np.cos(th) - 1
            J[:, 0, 1] = -np.sin(th)
            J[:, 1, 0] = (R - q[:, 1]) * k * np.sin(th)
            J[:, 1, 1] = np.cos(th) - 1
        return np.einsum("ik,nkl,jl->nij", self.E, J, self.E)


class Torsion(DeformationField):
    """Rotation about ``axis`` by phi(s) = end_twist (s/h), s = (X - centre) . axis.

    end_twist = amplitude_mm / reference_radius_mm (rad): amplitude_mm is the circumferential
    displacement at radius ``reference_radius_mm`` and s = h. Exact rotation of each section.
    """

    kind = "torsion"

    def __init__(
        self,
        amplitude_mm=0.1,
        reference_radius_mm=10.0,
        half_length_mm=30.0,
        axis=(0, 0, 1),
        centre=(0, 0, 0),
        *,
        direction="unspecified",
        name=None,
    ):
        super().__init__(direction, name)
        self.a = _unit(axis)
        self.c = _vec(centre)
        self.h = float(half_length_mm)
        self.end_twist = float(amplitude_mm) / float(reference_radius_mm)
        self._params = {
            "amplitude_mm": float(amplitude_mm),
            "reference_radius_mm": float(reference_radius_mm),
            "half_length_mm": self.h,
            "axis": self.a,
            "centre": self.c,
            "end_twist_rad": self.end_twist,
        }

    def twist_angle(self, s):
        return self.end_twist * np.asarray(s) / self.h

    def _displacement(self, X):
        p = X - self.c
        s = p @ self.a
        perp = p - s[:, None] * self.a
        phi = self.twist_angle(s)[:, None]
        rotated = perp * np.cos(phi) + np.cross(self.a, perp) * np.sin(phi)
        return rotated - perp


class RadialNonUniform(DeformationField):
    """Radial expansion about an axis that varies along it (thermal-gradient style).

    u_r = (A / R) r (1 + g s / h), purely radial; p = X - centre, s = p . a, r = |p - s a|.
    A (mm) is the radial growth at r = R = reference_radius_mm and s = 0; ``gradient`` g is the
    relative change of the growth between s = 0 and s = h.
    """

    kind = "radial_nonuniform"

    def __init__(self, amplitude_mm=0.1, reference_radius_mm=10.0, gradient=0.5,
                 half_length_mm=30.0, axis=(0, 0, 1), centre=(0, 0, 0), *,
                 direction="unspecified", name=None):  # fmt: skip
        super().__init__(direction, name)
        self.A = float(amplitude_mm)
        self.R = float(reference_radius_mm)
        self.g = float(gradient)
        self.h = float(half_length_mm)
        self.a = _unit(axis)
        self.c = _vec(centre)
        self._params = {
            "amplitude_mm": self.A,
            "reference_radius_mm": self.R,
            "gradient": self.g,
            "half_length_mm": self.h,
            "axis": self.a,
            "centre": self.c,
        }

    def _displacement(self, X):
        p = X - self.c
        s = p @ self.a
        perp = p - s[:, None] * self.a
        return (self.A / self.R) * (1 + self.g * s / self.h)[:, None] * perp


class Ovalisation(DeformationField):
    """Cross-section ovalisation: u_r = A cos(2 theta) in the plane normal to ``axis``.

    theta is measured from ``ref_dir``. Singular on the axis (u set to 0 there); intended for
    surfaces away from the axis.
    """

    kind = "ovalisation"

    def __init__(self, amplitude_mm=0.1, axis=(0, 0, 1), ref_dir=None, centre=(0, 0, 0), *,
                 direction="unspecified", name=None):  # fmt: skip
        super().__init__(direction, name)
        self.A = float(amplitude_mm)
        self.E = _frame(axis, ref_dir)
        self.c = _vec(centre)
        self._params = {
            "amplitude_mm": self.A,
            "axis": self.E[:, 0],
            "ref_dir": self.E[:, 1],
            "centre": self.c,
        }

    def _displacement(self, X):
        q = (X - self.c) @ self.E
        r = np.hypot(q[:, 1], q[:, 2])
        th = np.arctan2(q[:, 2], q[:, 1])
        ur = self.A * np.cos(2 * th)
        ur = np.where(r > 1e-12, ur, 0.0)
        loc = np.column_stack([np.zeros(len(q)), ur * np.cos(th), ur * np.sin(th)])
        return loc @ self.E.T


class LocalBump(DeformationField):
    """Smooth compactly supported bump: u = A w(|X - centre| / rho) n, w(q) = (1 - q^2)^3 (q < 1).

    C2 at the support boundary. ``direction_vec`` is a constant unit vector (mm per unit).
    """

    kind = "local_bump"

    def __init__(self, amplitude_mm=0.1, radius_mm=5.0, centre=(0, 0, 0), direction_vec=(0, 0, 1),
                 *, direction="unspecified", name=None):  # fmt: skip
        super().__init__(direction, name)
        self.A = float(amplitude_mm)
        self.rho = float(radius_mm)
        self.c = _vec(centre)
        self.n = _unit(direction_vec)
        self._params = {
            "amplitude_mm": self.A,
            "radius_mm": self.rho,
            "centre": self.c,
            "direction_vec": self.n,
        }

    def _w(self, X):
        q2 = np.sum((X - self.c) ** 2, axis=1) / self.rho**2
        return np.where(q2 < 1, (1 - np.minimum(q2, 1)) ** 3, 0.0), q2

    def _displacement(self, X):
        w, _ = self._w(X)
        return self.A * w[:, None] * self.n[None, :]

    def jacobian(self, X, h: float = 1e-5):
        X = _as_points(X)
        _, q2 = self._w(X)
        dw = np.where(q2 < 1, -6 * (1 - np.minimum(q2, 1)) ** 2 / self.rho**2, 0.0)[:, None] * (
            X - self.c
        )
        return self.A * dw[:, None, :] * self.n[None, :, None]


class CompositeField(DeformationField):
    """Sum of displacement fields (u = sum u_k, all evaluated at the nominal point)."""

    kind = "sum"

    def __init__(self, fields: Sequence[DeformationField], direction=None, name=None):
        dirs = {f.direction for f in fields}
        super().__init__(
            direction or (dirs.pop() if len(dirs) == 1 else "unspecified"),
            name or "+".join(f.name for f in fields),
        )
        self.fields = list(fields)
        self._params = {"components": [f.spec() for f in self.fields]}

    def _displacement(self, X):
        return sum(f._displacement(X) for f in self.fields)

    def jacobian(self, X, h: float = 1e-5):
        return sum(f.jacobian(X, h) for f in self.fields)


def sum_fields(fields: Sequence[DeformationField]) -> DeformationField:
    """Sum of fields; an ``AffineField`` if every component is affine, else ``CompositeField``."""
    fields = list(fields)
    if all(f.is_affine for f in fields):
        L = sum(f.L for f in fields)  # type: ignore[attr-defined]
        b = sum(f.b for f in fields)  # type: ignore[attr-defined]
        dirs = {f.direction for f in fields}
        out = AffineField(L, b, dirs.pop() if len(dirs) == 1 else "unspecified",
                          "+".join(f.name for f in fields))  # fmt: skip
        out._params["components"] = [f.spec() for f in fields]
        return out
    return CompositeField(fields)


class FixedPointInverse(DeformationField):
    """Benchmark test data: inverse of a forward field by fixed-point iteration.

    For a deformed point Y the nominal X solves X + u(X) = Y; iterate X <- Y - u(X). The result
    is v(Y) = X - Y. This is generated externally to any reconstruction and is NOT a ReShape
    capability. ``residual(Y)`` = |f(X) + ... - Y| of the final iterate is recorded by
    ``inversion_residual``. Converges when the Lipschitz constant of u is below 1.
    """

    kind = "fixed_point_inverse"

    def __init__(self, forward: DeformationField, max_iter: int = 200, tol_mm: float = 1e-13):
        flip = {"cold_to_hot": "hot_to_cold", "hot_to_cold": "cold_to_hot"}
        super().__init__(flip.get(forward.direction, "unspecified"), f"inverse({forward.name})")
        self.forward = forward
        self.max_iter = max_iter
        self.tol_mm = tol_mm
        self._params = {"forward": forward.spec(), "max_iter": max_iter, "tol_mm": tol_mm}

    def solve(self, Y: np.ndarray) -> tuple[np.ndarray, int]:
        X = Y.copy()
        it = 0
        for it in range(1, self.max_iter + 1):  # noqa: B007
            Xn = Y - self.forward._displacement(X)
            done = float(np.max(np.linalg.norm(Xn - X, axis=1), initial=0.0)) < self.tol_mm
            X = Xn
            if done:
                break
        return X, it

    def _displacement(self, Y):
        X, _ = self.solve(Y)
        return X - Y

    def inversion_residual(self, Y) -> np.ndarray:
        """|X + u(X) - Y| per point, with X the solved nominal point (mm)."""
        Y = _as_points(Y)
        X, _ = self.solve(Y)
        return np.linalg.norm(X + self.forward._displacement(X) - Y, axis=1)


def make_inverse(forward: DeformationField, sample=None) -> tuple[DeformationField, dict]:
    """Inverse field as benchmark data plus a record.

    Exact for affine fields; fixed-point inversion otherwise (residual measured on ``sample``
    points if given). Direction label is swapped. The record marks the data as generated.
    """
    record: dict[str, Any] = {
        "generated_test_data": True,
        "note": "externally computed inverse of an analytic field; not a ReShape capability",
    }
    if forward.is_affine:
        inv = forward.inverse()  # type: ignore[attr-defined]
        record.update(method="exact_affine_inverse")
        if sample is not None:
            Y = forward.deform(sample)
            record["residual_max_mm"] = float(
                np.max(np.linalg.norm(inv.deform(Y) - _as_points(sample), axis=1))
            )
        return inv, record
    inv = FixedPointInverse(forward)
    record.update(method="fixed_point_iteration", max_iter=inv.max_iter, tol_mm=inv.tol_mm)
    if sample is not None:
        Y = forward.deform(sample)
        res = inv.inversion_residual(Y)
        record["residual_max_mm"] = float(res.max())
        record["roundtrip_error_max_mm"] = float(
            np.max(np.linalg.norm(inv.deform(Y) - _as_points(sample), axis=1))
        )
    return inv, record


_KINDS: dict[str, type[DeformationField]] = {
    c.kind: c
    for c in (
        RigidMotion,
        UniformExpansion,
        AxialElongation,
        BendingParabolic,
        BendingArc,
        Torsion,
        RadialNonUniform,
        Ovalisation,
        LocalBump,
    )
}


def field_from_spec(spec: dict[str, Any]) -> DeformationField:
    """Rebuild a field from ``DeformationField.spec()``."""
    kind, params = spec["kind"], spec["params"]
    direction, name = spec.get("direction", "unspecified"), spec.get("name")
    if kind == "affine":
        f = AffineField(np.array(params["L"]), np.array(params["b"]), direction, name)
        f._params = {**f._params, **{k: v for k, v in params.items() if k == "components"}}
        return f
    if kind == "sum":
        return CompositeField([field_from_spec(s) for s in params["components"]], direction, name)
    if kind == "translated":
        return field_from_spec(params["base"]).translated(params["offset"])
    if kind not in _KINDS:
        raise ValueError(f"unknown field kind {kind!r}")
    cls = _KINDS[kind]
    allowed = cls.__init__.__code__.co_varnames[: cls.__init__.__code__.co_argcount]
    kwargs = {k: v for k, v in params.items() if k in allowed}
    return cls(**kwargs, direction=direction, name=name)
