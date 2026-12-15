"""Numerical-floor and volume/area experiments (tasks 6 and 7)."""

from __future__ import annotations

import math
import time

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Trsf, gp_Vec
from OCC.Core.GProp import GProp_GProps

from .occ_distance import BRepDistance
from .param_surface import ParamFace

EPS = 1.0e-3


def _translate(shape, off):
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(*[float(x) for x in off]))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def floor_vs_offset(offsets=(0.0, 1e2, 1e3, 1e4, 1e5), n=300, seed=11) -> list[dict]:
    """Distance error for a 1e-3 mm offset pair, parts placed far from the origin.

    Query points lie exactly on cylinder R (computed in float64 about the offset); the B-Rep is
    cylinder R + 1e-3 translated by the same offset. ``err_total`` is |d - 1e-3|;
    ``err_eval`` compares the kernel with the closed form for the *same (rounded) points*, so it
    isolates the numerical error of the exact query from the input quantisation.
    """
    R, H = 10.0, 30.0
    rng = np.random.default_rng(seed)
    a, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(1.0, H - 1.0, n)
    base = np.c_[R * np.cos(a), R * np.sin(a), z]
    rows = []
    for off in offsets:
        o = np.array([off, -0.7 * off, 0.4 * off])
        shape = _translate(BRepPrimAPI_MakeCylinder(R + EPS, H).Shape(), o)
        bd = BRepDistance(shape)
        for dtype in ("float64", "float32"):
            P = (base + o).astype(dtype).astype(np.float64)
            d = bd.distance(P).distance
            rho = np.hypot(P[:, 0] - o[0], P[:, 1] - o[1])
            exact_same_pts = np.abs(rho - (R + EPS))  # closed form for the rounded points
            rows.append(
                {
                    "offset_mm": off,
                    "input": dtype,
                    "err_total_max": float(np.abs(d - EPS).max()),
                    "err_total_rms": float(np.sqrt(np.mean((d - EPS) ** 2))),
                    "err_eval_max": float(np.abs(d - exact_same_pts).max()),
                    "float32_quantisation_bound": float(2.0**-24 * (abs(off) * 1.0 + 40.0)),
                }
            )
    return rows


def param_floor_vs_offset(offsets=(0.0, 1e4), n=300, seed=12) -> list[dict]:
    """Same on the callable engine (numpy float64 evaluation, Gauss-Newton + Newton)."""
    R, H = 10.0, 30.0
    rng = np.random.default_rng(seed)
    a, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(1.0, H - 1.0, n)
    rows = []
    for off in offsets:
        o = np.array([off, -0.7 * off, 0.4 * off])

        def ev(uv, o=o):
            return np.c_[(R + EPS) * np.cos(uv[:, 0]), (R + EPS) * np.sin(uv[:, 0]), uv[:, 1]] + o

        def dv(uv, o=o):
            S = ev(uv)
            Su = np.c_[-(R + EPS) * np.sin(uv[:, 0]), (R + EPS) * np.cos(uv[:, 0]), 0 * uv[:, 0]]
            Sv = np.tile([0.0, 0.0, 1.0], (len(uv), 1))
            return S, Su, Sv

        face = ParamFace("c", np.zeros(2), np.array([2 * np.pi, H]), ev, dv, grid=(24, 12))
        for dtype in ("float64", "float32"):
            P = (np.c_[R * np.cos(a), R * np.sin(a), z] + o).astype(dtype).astype(np.float64)
            d, rho, _ = face.distance(P, with_boundary=False)
            exact_same = np.abs(np.hypot(P[:, 0] - o[0], P[:, 1] - o[1]) - (R + EPS))
            rows.append(
                {
                    "offset_mm": off,
                    "input": dtype,
                    "err_total_max": float(np.abs(d - EPS).max()),
                    "err_eval_max": float(np.abs(d - exact_same).max()),
                    "rho_max": float(rho.max()),
                }
            )
    return rows


def _props(shape, eps, kind):
    p = GProp_GProps()
    t = time.perf_counter()
    if kind == "vol":
        err = brepgprop.VolumeProperties(shape, p, eps, False, False)
    elif kind == "volGK":
        err = brepgprop.VolumePropertiesGK(shape, p, eps, False, False, False, False)
    else:
        err = brepgprop.SurfaceProperties(shape, p, eps, False)
    return p.Mass(), float(err), time.perf_counter() - t


def volume_area_accuracy(extra_shapes: dict | None = None) -> list[dict]:
    """``Eps`` variants of ``BRepGProp`` vs closed forms (cylinder, sphere, box) and, for
    B-spline solids, vs the exact scaling V' = det(A) V under an affine map (see run script)."""
    shapes = {
        "cylinder_R10_H30": (
            BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape(),
            math.pi * 100 * 30,
            2 * math.pi * 10 * 30 + 2 * math.pi * 100,
        ),
        "sphere_R25": (
            BRepPrimAPI_MakeSphere(25.0).Shape(),
            4 / 3 * math.pi * 25**3,
            4 * math.pi * 625,
        ),
        "box_20x30x40": (
            BRepPrimAPI_MakeBox(20.0, 30.0, 40.0).Shape(),
            24000.0,
            2 * (600 + 800 + 1200),
        ),
    }
    for k, v in (extra_shapes or {}).items():
        shapes[k] = v
    rows = []
    for name, (sh, vol, area) in shapes.items():
        for kind, ref in (("vol", vol), ("volGK", vol), ("area", area)):
            for eps in (1e-3, 1e-6, 1e-9, 1e-12):
                if ref is None:
                    continue
                m, err, dt = _props(sh, eps, kind)
                rows.append(
                    {
                        "shape": name,
                        "quantity": kind,
                        "eps": eps,
                        "rel_err": float(abs(m - ref) / ref),
                        "reported_rel_err": err,
                        "seconds": dt,
                    }
                )
    return rows
