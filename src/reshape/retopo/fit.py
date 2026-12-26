"""Per-region surface fits of the Retopology workspace (report 34 section 4.3): every region of a
patch network fitted on its own with Mode 1's fitters and Mode 1's acceptance, and cached so
that an unchanged region keeps its fit bit for bit.

- **Tolerances** (``tolerances``): the network's ``tol_mm`` is the target, as a Mode 1 run's;
  the fit tolerance (the largest accepted distance of a region's vertices, and with the facets'
  chordal allowance of its facet test) is the run's surface budget, the sewing tolerance the
  run's; the facet allowance's cap is Mode 1's, from the mesh's own sagitta
  (``mesh.stl.mesh_sagitta``, ``recon.reconstruct.chord_cap``).
- **Kinds** (``PatchSpec.kind``): ``auto`` is Mode 1's model selection for one region: the
  simplest analytic type within the tolerance (``segment._simplest``: plane, sphere, cylinder,
  cone, torus, a richer type when it fits ten times closer), else the region's B-spline
  (``groupspline.freeform_fit``, cut open at the sharp edges inside it as Mode 1 cuts a group),
  else a closed tube (``groupspline.tube_fit``). An analytic kind fits that type only; ``bspline``
  the open B-spline only; ``tube`` the closed one only. A fit that the tests refuse is reported
  with the reason (largest vertex distance, facets off the surface, no surface of that kind);
  the region then stays without a surface (faceted in the solid, a partial result).
- **Cache** (``fit_regions``): one file per fit in ``cache_dir``, named by the SHA-256 of the
  region's triangles, their coordinates, the mesh, the kind asked for and the tolerance. A
  region whose triangles and spec did not change is read back (arrays stored as binary
  float64: the same numbers, a B-spline surface included); an edited one has a new key and is
  fitted again. ``regions`` forces a refit of those regions (the others still come from the
  cache when it holds them).

A region wrapped round a crease (Mode 1 splits it into two twin regions on one surface) cannot
be split here: its B-spline is taken without the crease cut, or refused with that reason.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..core.tolerance import ErrorBudget
from ..mesh.stl import mesh_sagitta
from ..recon import fits as F
from ..recon.bsurface import FreeformSurface
from ..recon.creases import confirm_creases
from ..recon.edges import SHARP, classify_ta
from ..recon.groupspline import freeform_fit, tube_fit
from ..recon.meshgraph import EdgeTable, build_edge_table
from ..recon.network import Network
from ..recon.reconstruct import chord_cap
from ..recon.segment import BSPLINE, SegParams, _Ctx, _simplest, straightened

CACHE_VERSION = 3  # bump when a fitter changes: older cached fits are then not read
ANALYTIC = F.TYPE_ORDER
SEEDED = "mode1-seeded.done"  # the session's cache holds Mode 1's own fits


def tolerances_at(target_mm: float) -> tuple[float, float]:
    """``(fit, sew)`` in mm for a target, as ``pipeline.mode1`` derives them: the fit tolerance
    is the error budget's surface share of the target (``ToleranceContext.surface_budget_mm``),
    the sewing tolerance a tenth of the target."""
    target = float(target_mm)
    return ErrorBudget().surface_share * target, max(1e-4, 0.1 * target)


def tolerances(net: Network) -> tuple[float, float]:
    """``tolerances_at`` the network's target ``tol_mm``."""
    return tolerances_at(net.tol_mm)


class MeshContext:
    """What every fit of one mesh shares: the edge table, Mode 1's fitting context (``_Ctx``)
    with the mesh's facet cap, and the sharp edges (Mode 1's classifier, at the tolerance;
    computed when first asked and kept in ``cache_dir``)."""

    def __init__(self, net: Network, digest: str, cache_dir: Path | None) -> None:
        self.digest = digest
        self.tol = tolerances(net)[0]
        self.facet_cap = chord_cap(mesh_sagitta(net.vertices, net.triangles))
        self.table: EdgeTable = build_edge_table(net.vertices, net.triangles)
        self.ctx = _Ctx(self.table, self.facet_cap)
        self.params = SegParams(tau_mm=self.tol, facet_cap_mm=self.facet_cap)
        self._cache_dir = cache_dir
        self._labels: np.ndarray | None = None

    def edge_labels(self) -> np.ndarray:
        """Per edge of ``table``: ``INTERIOR``, ``SHARP`` or ``TANGENT`` (``recon.edges``), as
        ``recon.regions.find_regions`` classifies them."""
        if self._labels is None:
            path = None
            if self._cache_dir is not None:
                path = self._cache_dir / f"edges-{self.digest[:32]}-{self.tol!r}.npy"
                if path.exists():
                    self._labels = np.load(path, allow_pickle=False)
                    if len(self._labels) != self.table.n_edges:
                        self._labels = None
            if self._labels is None:
                self._labels = confirm_creases(self.table, np.asarray(classify_ta(self.table)),
                                               self.tol)  # fmt: skip
                if path is not None:  # a cache, not a result: a folder gone is no error
                    try:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        _atomic(path, lambda f: np.save(f, self._labels))
                    except OSError:
                        self._cache_dir = None
        return self._labels


_MEMO: list[tuple[tuple[str, float], MeshContext]] = []  # the last mesh's context (one)


def mesh_digest(net: Network) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(net.vertices, np.float64).tobytes())
    h.update(np.ascontiguousarray(net.triangles, np.int64).tobytes())
    return h.hexdigest()


def mesh_context(net: Network, cache_dir: str | os.PathLike[str] | None = None,
                 digest: str | None = None) -> MeshContext:  # fmt: skip
    """The ``MeshContext`` of ``net`` (the last one is kept in memory)."""
    digest = digest or mesh_digest(net)
    key = (digest, float(net.tol_mm))
    if _MEMO and _MEMO[0][0] == key:
        md = _MEMO[0][1]
        if md._cache_dir is None and cache_dir is not None:
            md._cache_dir = Path(cache_dir)
        return md
    md = MeshContext(net, digest, None if cache_dir is None else Path(cache_dir))
    _MEMO[:] = [(key, md)]
    return md


# -- fits -----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RegionFit:
    """The fit of one region: ``kind`` and ``params`` as Mode 1's ``fits`` values
    (``recon.fits`` conventions; a B-spline's ``params["surface"]`` a ``FreeformSurface``),
    ``None`` when refused; ``spec`` the kind asked for; the largest and RMS distance of its
    vertices (mm; of the closest refused fit when refused, NaN without one); ``ok`` and the
    ``reason`` of a refusal; ``seconds`` the fitting time;
    ``key`` the cache key; ``cached`` read from the cache."""

    region: int
    spec: str
    kind: str
    params: dict | None
    max_resid: float
    rms: float
    ok: bool
    reason: str
    seconds: float
    key: str = ""
    cached: bool = False

    @property
    def value(self) -> tuple[str, dict]:
        """Mode 1's ``fits`` value ``(kind, params)``."""
        if self.params is None:
            raise ValueError(f"region {self.region} has no surface: {self.reason}")
        return self.kind, self.params

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary: the fit's numbers and its surface (analytic parameters, or the
        B-spline's degrees, poles and closure)."""
        out: dict[str, Any] = {
            "region": int(self.region), "spec": self.spec, "kind": self.kind, "ok": bool(self.ok),
            "reason": self.reason, "max_resid_mm": _num(self.max_resid), "rms_mm": _num(self.rms),
            "seconds": float(self.seconds), "cached": bool(self.cached),
        }  # fmt: skip
        if self.params is not None:
            if self.kind == BSPLINE:
                out["surface"] = self.params["surface"].to_dict()
            else:
                out["parameters"] = {k: (np.asarray(v, float).tolist() if np.ndim(v) else
                                         float(v)) for k, v in self.params.items()}  # fmt: skip
        return out


def _num(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def accepted(md: MeshContext, tris: np.ndarray, kind: str, g: dict) -> tuple[bool, float, float,
                                                                             str]:  # fmt: skip
    """Mode 1's acceptance of a surface for the triangles ``tris`` (``regions._accepted``):
    every vertex within the tolerance, every facet within it plus its chordal allowance.
    Returns ``(ok, largest and RMS vertex distance, reason of a refusal)``."""
    P = md.ctx.V[np.unique(md.ctx.T[tris])]
    r = np.abs(F.residuals(kind, g, P))
    big, rms = float(r.max()), float(np.sqrt(np.mean(r * r)))
    if not big <= md.tol:
        return False, big, rms, (f"the {kind} is {big:.3g} mm from the region's vertices "
                                 f"(tolerance {md.tol:.3g} mm)")  # fmt: skip
    off = int((~md.ctx.facet_ok(kind, g, tris, md.tol)).sum())
    if off:
        return False, big, rms, (f"{off} of {len(tris)} facets lie off the {kind} beyond the "
                                 f"tolerance and their chordal allowance")  # fmt: skip
    return True, big, rms, ""


def _analytic(md: MeshContext, tris: np.ndarray, kind: str):
    """``(fit or None, reason, its largest and RMS vertex distance)``: the one type."""
    _, P, FN, TC, VN = md.ctx.region_data(tris)
    f = F.fit_type(kind, P, FN, TC, VN, md.ctx.weights(tris))
    if f is None:
        return None, f"no {kind} through the region's {len(P)} vertices", np.nan, np.nan
    ok, big, rms, why = accepted(md, tris, kind, f.params)
    plain = straightened(md.ctx, tris, f, lambda s: accepted(md, tris, s.kind, s.params)[0],
                         md.params.tau_mm)  # fmt: skip
    if ok and plain is not f:
        ok, why = False, (f"the region shows no torus: a {plain.kind} holds it as well as one "
                          f"{max(abs(f.params['R']), f.params['r']):.3g} mm large")  # fmt: skip
    return (F.Fit(kind, f.params, big, rms) if ok else None), why, big, rms


def _open_bspline(md: MeshContext, tris: np.ndarray):
    """The region's open B-spline as Mode 1 fits a group: cut open at its inner sharp edges,
    or not, whichever holds the facets closer (``freeform_fit``); a fit that wraps round a
    crease (Mode 1 splits it) is replaced by the uncut one."""
    table, m = md.table, md.ctx.m
    inside = np.zeros(m, bool)
    inside[tris] = True
    sharp = md.edge_labels() == SHARP
    ce = np.flatnonzero(sharp & inside[table.tri[:, 0]] & inside[table.tri[:, 1]])
    ff = freeform_fit(md.ctx, table, tris, ce, md.params)
    if ff is not None and ff[1].split_u is not None:
        ff = freeform_fit(md.ctx, table, tris, np.zeros(0, np.int64), md.params)
        if ff is None or ff[1].split_u is not None:
            return None, ("the region wraps round a crease: split it along the crease into "
                          "two regions")  # fmt: skip
    if ff is None:
        return None, (f"no open B-spline holds the region within {md.tol:.3g} mm (vertices and "
                      "facets), or it cannot be mapped one-to-one onto a plane")  # fmt: skip
    return ff[0], ""


def _tube(md: MeshContext, tris: np.ndarray):
    tb = tube_fit(md.ctx, md.table, tris, md.params, None)
    if tb is None:
        return None, (f"no closed tube surface holds the region within {md.tol:.3g} mm (a tube "
                      "has two boundary loops)")  # fmt: skip
    return tb[0], ""


def fit_region(md: MeshContext, net: Network, region: int, tris: np.ndarray) -> RegionFit:
    """The fit of one region (module notes) without the cache."""
    t0 = time.perf_counter()
    spec = net.spec(region).kind
    f, why, off = None, "", (np.nan, np.nan)  # off: the refused fit's vertex distances
    if spec == "auto":
        f, ok = _simplest(md.ctx, tris, md.params)
        if not ok:
            best = f
            if best is not None:
                off = (best.max_resid, best.rms)
            f, why = _open_bspline(md, tris)
            if f is None:
                f, _w = _tube(md, tris)
            if f is None:
                why = (f"no plane, sphere, cylinder, cone, torus, B-spline or closed tube holds "
                       f"the region within {md.tol:.3g} mm")  # fmt: skip
                if best is not None:
                    why += f" (the closest, a {best.kind}, is {best.max_resid:.3g} mm off)"
    elif spec in ANALYTIC:
        f, why, *off = _analytic(md, tris, spec)
    elif spec == "bspline":
        f, why = _open_bspline(md, tris)
    else:  # "tube"
        f, why = _tube(md, tris)
    dt = time.perf_counter() - t0
    if f is None:
        return RegionFit(int(region), spec, spec, None, float(off[0]), float(off[1]), False, why,
                         dt)  # fmt: skip
    return RegionFit(int(region), spec, f.kind, dict(f.params), float(f.max_resid),
                     float(f.rms), True, "", dt)  # fmt: skip


# -- cache ----------------------------------------------------------------------------------------


def region_key(net: Network, tris: np.ndarray, spec: str, digest: str = "") -> str:
    """Cache key of a region's fit: the spec, the tolerance, the region's triangles and their
    coordinates (not the rest of the mesh: a mesh refined elsewhere along a drawn curve keeps
    every untouched region's fit; ``digest`` is accepted and not used)."""
    h = hashlib.sha256()
    h.update(f"retopo-fit {CACHE_VERSION} {spec} {float(net.tol_mm)!r}".encode())
    t = np.ascontiguousarray(np.sort(tris), np.int64)
    h.update(t.tobytes())
    h.update(np.ascontiguousarray(net.vertices[net.triangles[t]], np.float64).tobytes())
    return h.hexdigest()


def _atomic(path: Path, write) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        write(fh)
    os.replace(tmp, path)


SURFACE_ARRAYS = ("poles", "uknots", "vknots", "seed_xyz", "seed_uv")


def save_fit(path: Path, fit: RegionFit) -> None:
    """``fit`` as one ``.npz``: the parameters as float64 arrays (a dict parameter, the split
    line of a wrapped region, as JSON), the rest as JSON."""
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"region": fit.region, "spec": fit.spec, "kind": fit.kind,
                            "max_resid": _num(fit.max_resid), "rms": _num(fit.rms), "ok": fit.ok,
                            "reason": fit.reason, "seconds": fit.seconds, "scalars": [],
                            "dicts": {}, "surface": None}  # fmt: skip
    for name, val in (fit.params or {}).items():
        if isinstance(val, FreeformSurface):
            arrays.update({f"s_{a}": getattr(val, a) for a in SURFACE_ARRAYS})
            meta["surface"] = {"name": name, "method": val.method, "closure": val.closure,
                               "edf": val.edf}  # fmt: skip
        elif isinstance(val, dict):
            meta["dicts"][name] = val
        else:
            arrays[f"p_{name}"] = np.asarray(val, float)
            if np.ndim(val) == 0:
                meta["scalars"].append(name)
    arrays["meta"] = np.array(json.dumps(meta))
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic(path, lambda fh: np.savez(fh, **arrays))


def load_fit(path: Path, key: str) -> RegionFit:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        params: dict[str, Any] | None = dict(meta["dicts"])
        for name in z.files:
            if name.startswith("p_"):
                v = z[name]
                params[name[2:]] = float(v) if name[2:] in meta["scalars"] else np.array(v)
        if meta["surface"] is not None:
            s = meta["surface"]
            params[s["name"]] = FreeformSurface(*(np.array(z[f"s_{a}"]) for a in SURFACE_ARRAYS),
                                                s["method"], closure=s["closure"],
                                                edf=s["edf"])  # fmt: skip
    if not meta["ok"]:
        params = None
    nan = float("nan")
    return RegionFit(meta["region"], meta["spec"], meta["kind"], params,
                     nan if meta["max_resid"] is None else meta["max_resid"],
                     nan if meta["rms"] is None else meta["rms"], meta["ok"], meta["reason"],
                     meta["seconds"], key, True)  # fmt: skip


def _on_one_surface(fits: dict[int, RegionFit]) -> dict[int, RegionFit]:
    """``fits`` with one object for every surface that several of them have to the last bit (the
    pieces of one region of Mode 1, the halves of a wrapped one). The assembly takes two regions
    for faces of the same surface only then (``kernel.tangency.Moved``, ``recon.follow``)."""
    known: dict[tuple, Any] = {}

    def raw(v: Any) -> Any:
        if isinstance(v, FreeformSurface):
            return tuple(getattr(v, a).tobytes() for a in SURFACE_ARRAYS)
        return json.dumps(v, sort_keys=True) if isinstance(v, dict) else np.asarray(v).tobytes()

    out = {}
    for r, f in fits.items():
        if f.params is not None:
            g = {k: known.setdefault((k, raw(v)), v) if isinstance(v, FreeformSurface) else v
                 for k, v in f.params.items()}  # fmt: skip
            key = (f.kind, *((k, raw(v)) for k, v in sorted(g.items())))
            f = replace(f, params=known.setdefault(key, g))
        out[r] = f
    return out


def tri_key(tris: np.ndarray) -> str:
    """A region's triangle set as a key (the twin of a wrapped region is found by it)."""
    return hashlib.sha256(np.ascontiguousarray(np.sort(tris), np.int64).tobytes()).hexdigest()


def seed_segmentation(
    net: Network,
    labels: np.ndarray,
    fits: dict,
    errors: dict,
    cache_dir: str | os.PathLike[str],
    digest: str | None = None,
) -> int:
    """Mode 1's own fits of its regions (``recon.regions.Regions``: ``labels``, ``fits``,
    ``errors``) stored as the ``auto`` fits of those regions: a region of the network that is
    one of them, unchanged, then gets Mode 1's fit itself (the twin of a wrapped region by its
    triangles). Returns the number stored."""
    digest = digest or mesh_digest(net)
    order = np.argsort(labels, kind="stable")
    ids, starts = np.unique(labels[order], return_index=True)
    members = {int(r): order[a:b] for r, a, b in zip(ids, starts, np.r_[starts[1:], len(order)],
                                                     strict=True)}  # fmt: skip
    for r, (kind, g) in fits.items():
        tris = members[int(r)]
        key = region_key(net, tris, "auto", digest)
        params = dict(g)
        if "split" in params:
            sp_ = params["split"]
            params["split"] = {"u": float(sp_["u"]), "side": int(sp_["side"]),
                               "twin": int(sp_["twin"]),
                               "twin_key": tri_key(members[int(sp_["twin"])])}  # fmt: skip
        err = errors.get(r, (np.nan, np.nan))
        save_fit(Path(cache_dir) / f"{key}.npz",
                 RegionFit(int(r), "auto", kind, params, float(err[0]), float(err[1]), True,
                           "", 0.0, key))  # fmt: skip
    mark = Path(cache_dir) / SEEDED
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text(json.dumps({"fits": len(fits)}), encoding="utf-8")
    return len(fits)


def _seed_mode1(net: Network, md: MeshContext, cache: Path, digest: str) -> None:
    """``seed_segmentation`` with Mode 1's segmentation of the network's mesh at its
    tolerance, once per mesh (a marker file in ``cache``)."""
    from .edit import mode1_regions

    mark = cache / f"mode1-{digest[:32]}-{md.tol!r}.done"
    if mark.exists() or (cache / SEEDED).exists():  # once per session: later meshes are the
        return  # same surface refined along drawn curves
    reg = mode1_regions(net.vertices, net.triangles, net.tol_mm, md.facet_cap)
    seed_segmentation(net, reg.labels, reg.fits, reg.errors, cache, digest)
    cache.mkdir(parents=True, exist_ok=True)
    mark.write_text(json.dumps({"regions": len(reg.types), "fits": len(reg.fits)}),
                    encoding="utf-8")  # fmt: skip


def fit_regions(
    net: Network,
    regions: list[int] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    only: bool = False,
) -> dict[int, RegionFit]:
    """Every region's ``RegionFit`` (module notes; ``only``: just those of ``regions``): from
    ``cache_dir`` when its key is there and it is not in ``regions``, else fitted (and stored).
    With a cache, an ``auto`` region
    that Mode 1's segmentation of the mesh has as one of its regions gets Mode 1's own fit
    (``seed_segmentation``; the segmentation is run once per mesh when no fit was seeded)."""
    cache = None if cache_dir is None else Path(cache_dir)
    digest = mesh_digest(net)
    force = set() if regions is None else {int(r) for r in regions}
    order = np.argsort(net.labels, kind="stable")
    ids, starts = np.unique(net.labels[order], return_index=True)
    bounds = np.r_[starts, len(order)]
    members = {int(r): order[bounds[i] : bounds[i + 1]] for i, r in enumerate(ids)}
    by_tris = {tri_key(t): r for r, t in members.items()}
    if only:
        members = {r: t for r, t in members.items() if r in force}
    keys = {r: region_key(net, t, net.spec(r).kind, digest) for r, t in members.items()}
    if cache is not None and any(net.spec(r).kind == "auto" and r not in force
                                 and not (cache / f"{k}.npz").exists()
                                 for r, k in keys.items()):  # fmt: skip
        _seed_mode1(net, mesh_context(net, cache, digest), cache, digest)
    out: dict[int, RegionFit] = {}
    md = None
    for r, tris in members.items():
        key = keys[r]
        path = None if cache is None else cache / f"{key}.npz"
        if path is not None and r not in force and path.exists():
            got = replace(load_fit(path, key), region=r)
            split = (got.params or {}).get("split")
            if split is None:
                out[r] = got
                continue
            twin = by_tris.get(split.get("twin_key", ""))
            if twin is not None and twin != r:  # the twin unchanged too: Mode 1's split fit
                out[r] = replace(got, params={**got.params, "split": {**split, "twin": twin}})
                continue
        md = md or mesh_context(net, cache, digest)
        fit = replace(fit_region(md, net, r, tris), key=key)
        if path is not None:
            save_fit(path, fit)
        out[r] = fit
    return _on_one_surface(out)


__all__ = ["CACHE_VERSION", "MeshContext", "RegionFit", "accepted", "fit_region", "fit_regions",
           "load_fit", "mesh_context", "mesh_digest", "region_key", "save_fit",
           "seed_segmentation", "tolerances", "tri_key"]  # fmt: skip
