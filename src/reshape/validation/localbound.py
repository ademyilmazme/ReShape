"""Exact local motion bounds used by the relative S4 check (1.5), cached per motion.

- ``LocalBounds.lipschitz(k)``: an exact Lipschitz bound of the displacement on face ``k`` in the
  3D metric of the base face: kept planes, cylinders and spheres in closed form
  (``motion.affine_lipschitz``), morphed B-spline faces from their Bezier cells
  (``cellmotion.FaceLipschitz``, poles included); ``inf`` where none is known (kept cones and
  tori, faces whose cells cannot be formed).
- ``LocalBounds.sample_delta``: for base sample pairs of two morphed faces, the exact bound of
  ``|D_i(x) - D_j(y)|`` from the cells holding them (``cellmotion.cell_delta``), plus both
  faces' refinement deviation and slack.
- ``LocalBounds.pair``: branch and bound over the cell pairs of two morphed faces on the result
  (``hullsep._refine`` on the cells' result nets): a cell pair is closed when the control hulls
  of the result are ``clear_margin`` apart (exact), or, given the base kernel distance
  ``d_ref``, when ``d_ref - delta_ab >= clear_margin`` with ``delta_ab`` the local displacement
  bound of the two cells (basis ``kernel_distance``). The untrimmed cells cover the faces, so a
  ``clear`` holds for the trimmed faces.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .cellmotion import FaceCells, FaceLipschitz, cell_delta, cell_of, dq_boxes, face_cells
from .hullcells import _Cells
from .hullsep import _refine
from .motion import EXACT, FaceMotion

PAIR_WORK = 20_000  # work units of one cell branch and bound


class _NoTrim:
    """A ``FacePatches`` stand-in without trimming boundary (every cell is examined)."""

    trim = np.zeros((0, 2, 2))
    tsag = np.zeros(0)

    @staticmethod
    def native(rect: np.ndarray) -> np.ndarray:
        return rect


class LocalBounds:
    """Exact local bounds of one motion (see the module doc); ``trim(k)`` gives the result
    face's ``FacePatches`` (or ``None``) for the Lipschitz bound's domain."""

    def __init__(self, motion: FaceMotion, trim=None) -> None:
        self.m = motion
        self.trim = trim
        n = len(motion.delta)
        self.refdev = np.zeros(n) if motion.refdev is None else np.asarray(motion.refdev)
        self.slack = np.zeros(n) if motion.slack is None else np.asarray(motion.slack)
        self._cells: dict[int, FaceCells | None] = {}
        self._lip: dict[int, tuple[float, dict]] = {}
        self._boxes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._hull: dict[int, _Cells | None] = {}
        self.seconds = 0.0

    def cells(self, k: int) -> FaceCells | None:
        if k not in self._cells:
            t0 = time.perf_counter()
            pats = self.m.patches[k] if self.m.patches is not None else None
            fc = None
            if pats is not None and self.m.basis[k] == EXACT:
                try:
                    fc = face_cells(*pats)
                except ValueError, FloatingPointError:
                    fc = None
            self._cells[k] = fc
            self.seconds += time.perf_counter() - t0
        return self._cells[k]

    def lipschitz(self, k: int) -> tuple[float, dict]:
        """``(L, info)``: an exact bound (``inf``: none known)."""
        if k not in self._lip:
            t0 = time.perf_counter()
            le = self.m.lip_exact
            if le is not None and np.isfinite(le[k]):
                self._lip[k] = (float(le[k]), {"how": "kept plane/cylinder/sphere: affine map"})
            else:
                fc = self.cells(k)
                if fc is None:
                    self._lip[k] = (math.inf, {"how": "no Bezier cells"})
                else:
                    fp = self.trim(k) if self.trim is not None else None
                    L, info = FaceLipschitz(fc, fp).bound()
                    self._lip[k] = (L, {"how": "Bezier cells", **info})
            self.seconds += time.perf_counter() - t0
        return self._lip[k]

    def _dq(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        if k not in self._boxes:
            self._boxes[k] = dq_boxes(self.cells(k).dQ)
        return self._boxes[k]

    def sample_delta(self, i: int, uv_i: np.ndarray, j: int, uv_j: np.ndarray) -> np.ndarray | None:
        """Exact bound of ``|D_i(x) - D_j(y)|`` per sample pair (base (u, v) of face i and of
        face j); ``None`` unless both faces have cells."""
        if self.cells(i) is None or self.cells(j) is None or self.m.uv_box is None:
            return None
        ci = cell_of(self.cells(i), self.m.uv_box(i, uv_i))
        cj = cell_of(self.cells(j), self.m.uv_box(j, uv_j))
        (lo_i, hi_i), (lo_j, hi_j) = self._dq(i), self._dq(j)
        pad = self.refdev[i] + self.slack[i] + self.refdev[j] + self.slack[j]
        return cell_delta(lo_i[ci], hi_i[ci], lo_j[cj], hi_j[cj]) + pad

    def _hcells(self, k: int) -> _Cells | None:
        if k not in self._hull:
            fc = self.cells(k)
            self._hull[k] = (None if fc is None
                             else _Cells.of(fc.P, fc.rect, np.zeros((len(fc.P), 2))))  # fmt: skip
        return self._hull[k]

    def pair(self, i: int, j: int, cm: float, d_ref: float | None = None,
             work_cap: float = PAIR_WORK) -> tuple[str, dict]:  # fmt: skip
        """``clear`` or ``undecided`` for non-adjacent morphed faces i, j (module doc); the
        basis is ``exact`` unless ``info["extra_closed"]`` (``kernel_distance``)."""
        A, B = self._hcells(i), self._hcells(j)
        if A is None or B is None:
            return "undecided", {"why": "no Bezier cells"}
        extra = None
        if d_ref is not None:
            pad = self.refdev[i] + self.slack[i] + self.refdev[j] + self.slack[j]

            def extra(A, B, ia, ib):
                Da = A.P[ia][..., 4:7] / A.P[ia][..., 3:4]
                Db = B.P[ib][..., 4:7] / B.P[ib][..., 3:4]
                Da, Db = Da.reshape(len(ia), -1, 3), Db.reshape(len(ib), -1, 3)
                dl = cell_delta(Da.min(1), Da.max(1), Db.min(1), Db.max(1))
                return d_ref - dl - pad >= cm

        t0 = time.perf_counter()
        try:
            status, info = _refine(A, B, _NoTrim(), _NoTrim(), cm, None, math.inf, work_cap, extra)
        except (ValueError, FloatingPointError) as exc:
            status, info = "undecided", {"why": f"subdivision failed: {exc}"}
        self.seconds += time.perf_counter() - t0
        info.pop("seeds", None)
        return status, info


__all__ = ["PAIR_WORK", "LocalBounds"]
