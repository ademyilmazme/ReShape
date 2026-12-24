"""Analytic surfaces that meet are adjusted together (report 39, priority 4).

Every region's plane, cylinder, cone, sphere or torus is fitted to its own vertices. Two such fits
within the tolerance still miss each other where the part has one edge: a fillet stands 0.044 mm
off its face (ABC 2062), and four planes of one corner have four different corner points. The
assembly can only hide that in an edge or vertex tolerance. ``harmonize`` changes the parameters
of the surfaces that take part, all at once and by the least amount their data feels
(``surfnet.joint``), so that

- two surfaces whose boundary the mesh shows as tangent touch along a line
  (``surfnet.tangent``): the condition of a fillet's rolling ball, for every pair of kinds;
- four or more surfaces that share a mesh vertex pass through one point. Three surfaces that cross
  well always do and need nothing.

A surface keeps its kind, and nothing becomes a B-spline. The data has the last word. The noise
``sigma`` of the mesh is known from the misfits of all regions (``misfit``), and an adjusted
surface has to stay in the confidence region of its own fit,

    SS(adjusted) - SS(own fit) <= sigma_r^2 chi^2_p(1 - ALPHA),    p: its parameters,

so a surface its vertices lie on exactly stays exact, and one fitted to noisy points may move
within what the noise leaves open. A condition that would break this, or that the data keeps from
being met, is given up, the most strained first, and reported (``info["conflicts"]``): the mesh
says that these surfaces are not tangent. A
region whose misfit stands out from the noise is not the part's own surface, and no exact relation
is claimed for it. Surfaces without a condition are not touched, and every connected group of
conditions is solved on its own."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import chi2

from ..geometry.primitives import primitive_distance, primitive_normal
from ..surfnet.joint import Contact, joint_primitives
from ..surfnet.tangent import tangent_points
from . import fits as F
from .misfit import PARAMETERS, misfit
from .network import Network, curves, topology_vertices

ANALYTIC = F.TYPE_ORDER
TANGENT_DEG = 10.0  # normals this close along a boundary: the surfaces may be meant to touch
REACH_MM = 1.0  # the line of contact lies this close to the boundary of the regions
REACH_SHARE = 0.5  # and within this share of the smallest radius of curvature
SAMPLES = 24  # points of one boundary curve
FOUND = 0.8  # share of them with a line of contact in reach
GAP_TOLS = 4.0  # surfaces farther apart (in fit tolerances) are not meant to touch
ALPHA = 1e-3  # chance that noise alone makes a surface refuse a true condition
MIN_SIGMA_MM = 1e-5  # smallest uncertainty in the equations, well above the accuracy asked for
EPS_MM = 1e-6  # accuracy asked of a condition
DONE_MM = 1e-7  # conditions met to this need no change
MET_MM = 1e-5  # ... and one that still misses by more after the change is refused by the data
ROUNDS = 3  # the lines of contact are found again after a change
MAX_DROPS = 12  # conditions given up in one group


def frame_of(kind: str, g: dict) -> dict:
    """A fit's parameters (``recon.fits``) as the frame of ``geometry.primitives``."""
    if kind == "sphere":
        origin, z = np.asarray(g["c"], float), np.array([0.0, 0.0, 1.0])
    elif kind == "plane":
        z = np.asarray(g["n"], float)
        origin = z * float(g["d"])
    else:
        origin = np.asarray(g[{"cylinder": "p0", "cone": "apex", "torus": "c"}[kind]], float)
        z = np.asarray(g["a"], float)
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.eye(3)[np.abs(z).argmin()])
    f = {"O": origin, "z": z, "x": x / np.linalg.norm(x)}
    if kind == "cone":
        return {**f, "R": 0.0, "alpha": float(g["beta"])}
    return {**f, **{k: float(g[k]) for k in ("R", "r") if k in g}}


def fit_of(kind: str, f: dict, g: dict) -> dict:
    """``g`` with the parameters of frame ``f`` (the inverse of ``frame_of``)."""
    if kind == "plane":
        return {**g, "n": f["z"], "d": float(f["O"] @ f["z"])}
    if kind == "sphere":
        return {**g, "c": f["O"], "R": f["R"]}
    if kind == "cone":
        return {**g, "apex": f["O"], "a": f["z"], "beta": f["alpha"]}
    key = {"cylinder": "p0", "torus": "c"}[kind]
    return {**g, key: f["O"], "a": f["z"], **{k: f[k] for k in ("R", "r") if k in f}}


def _angle_deg(a, b, X: np.ndarray) -> float:
    c = np.abs(np.einsum("ij,ij->i", primitive_normal(*a, X), primitive_normal(*b, X)))
    return float(np.degrees(np.arccos(np.clip(np.median(c), 0.0, 1.0))))


class _Joint:
    """The surfaces, their data and the conditions between them."""

    def __init__(self, V, T, labels, fits, tau: float) -> None:
        self.tau = tau
        self.support = {r: (k, frame_of(k, g)) for r, (k, g) in fits.items() if k in ANALYTIC}
        m = self.misfit = misfit(V, T, labels, fits, tau)
        self.support = {r: s for r, s in self.support.items() if m.sound(r)}
        net = Network(V, T, np.asarray(labels, np.int64))
        stops = topology_vertices(net)
        self.lines: dict[tuple, tuple[tuple[int, int], np.ndarray]] = {}
        for c in curves(net, stops):
            a, b = c.regions
            if a not in self.support or b not in self.support:
                continue
            if self.support[a][0] == self.support[b][0] == "plane":
                continue  # planes do not touch along a line
            P = V[c.chain[:-1] if c.closed else c.chain]
            if len(P) > SAMPLES:
                P = P[np.unique(np.linspace(0, len(P) - 1, SAMPLES).astype(int))]
            if _angle_deg(self.support[a], self.support[b], P) <= TANGENT_DEG:
                self.lines[("line", *c.key)] = (c.regions, P)
        around: dict[int, set[int]] = defaultdict(set)
        at = np.isin(T, sorted(stops))
        for tri, r, on in zip(T[at.any(axis=1)], labels[at.any(axis=1)], at[at.any(axis=1)],
                              strict=True):  # fmt: skip
            for v in tri[on]:
                around[int(v)].add(int(r))
        self.corners = {("corner", v): (tuple(sorted(rs)), V[v]) for v, rs in sorted(
            around.items()) if len(rs) > 3}  # fmt: skip

    def contacts(self, frames: dict[int, tuple[str, dict]]) -> dict[tuple, Contact]:
        """The conditions with the surfaces as they are now."""
        out: dict[tuple, Contact] = {}
        touch: set[frozenset] = set()
        for key, ((a, b), P) in self.lines.items():
            radius = 1.0 / max(float(np.median(F.kappa_max(k, fit_of(k, f, {}), P)))
                               for k, f in (frames[a], frames[b]))  # fmt: skip
            line = tangent_points(frames[a], frames[b], P, min(REACH_MM, REACH_SHARE * radius))
            ok = line.found & (np.abs(line.gap) <= GAP_TOLS * self.tau)
            if ok.mean() >= FOUND and ok.sum() > 1:
                out[key] = Contact((a, b), line.points[ok], np.full(int(ok.sum()), EPS_MM),
                                   smooth=((a, b),), angle=EPS_MM)  # fmt: skip
                touch.add(frozenset((a, b)))
        for key, (rs, p) in self.corners.items():
            # of surfaces that touch each other there one is enough: the line holds the others
            kept: list[int] = []
            for r in rs:
                if r in frames and not any(frozenset((r, q)) in touch for q in kept):
                    kept.append(r)
            if len(kept) > 3:
                out[key] = Contact(tuple(kept), p[None], np.array([EPS_MM]))
        return out

    def broken(self, frames: dict[int, dict]) -> dict[int, float]:
        """The surfaces that left the confidence region of their own fit: how many times."""
        out = {}
        for r, f in frames.items():
            kind, m = self.support[r][0], self.misfit
            d = F.residuals(kind, fit_of(kind, f, {}), m.points[r])
            region = m.sigma[r] ** 2 * chi2.ppf(1.0 - ALPHA, PARAMETERS[kind])
            over = max(float(np.abs(d).max()) / max(self.tau, m.worst[r]),
                       (float(d @ d) - m.square[r]) / region)  # fmt: skip
            if not over <= 1.0:  # also when it is not a number
                out[r] = over
        return out


def _groups(contacts: dict[tuple, Contact]) -> list[list[tuple]]:
    """The conditions, split into groups that share no surface."""
    parent: dict[int, int] = {}

    def root(r: int) -> int:
        while parent.setdefault(r, r) != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    for c in contacts.values():
        for q in c.faces[1:]:
            parent[root(q)] = root(c.faces[0])
    groups: dict[int, list[tuple]] = defaultdict(list)
    for key, c in contacts.items():
        groups[root(c.faces[0])].append(key)
    return [groups[g] for g in sorted(groups)]


def _miss(c: Contact, frames: dict[int, tuple[str, dict]]) -> float:
    """How far the surfaces of a condition are apart: along a line of contact the distance of the
    two; at a corner the largest distance from the point nearest to all."""
    d = np.array([primitive_distance(*frames[r], c.points) for r in c.faces]).T
    n = np.array([primitive_normal(*frames[r], c.points) for r in c.faces]).transpose(1, 0, 2)
    x = np.array([np.linalg.lstsq(A, -y, rcond=1e-3)[0] for A, y in zip(n, d, strict=True)])
    return float(np.abs(d + np.einsum("nij,nj->ni", n, x)).max())


def harmonize(
    V: np.ndarray,
    T: np.ndarray,
    labels: np.ndarray,
    fits: dict[int, tuple[str, dict]],
    *,
    tau_mm: float,
) -> tuple[dict[int, tuple[str, dict]], dict[str, Any]]:
    """``fits`` with the surfaces that take part in a condition adjusted (module docstring), and
    what was done."""
    joint = _Joint(V, T, np.asarray(labels), fits, tau_mm)
    start = dict(joint.support)
    found = joint.contacts(start)
    info: dict[str, Any] = {"noise_mm": joint.misfit.noise,
                            "tangent_curves": sum(k[0] == "line" for k in found),
                            "corners": sum(k[0] == "corner" for k in found),
                            "surfaces": 0, "miss_before_mm": 0.0, "miss_after_mm": 0.0,
                            "change_max_mm": 0.0, "conflicts": []}  # fmt: skip
    if not found:
        return fits, info
    info["miss_before_mm"] = max(_miss(c, start) for c in found.values())
    out = dict(fits)
    for keys in _groups(found):
        kept = {k: found[k] for k in keys}
        for _ in range(MAX_DROPS + 1):
            if not kept or max(_miss(c, start) for c in kept.values()) <= DONE_MM:
                kept = {}
                break
            frames, now = _solve(joint, start, kept)
            bad = joint.broken(frames)
            left = {k: _miss(c, now) for k, c in kept.items()}
            if not bad and max(left.values()) <= MET_MM:
                break
            if bad:  # the condition that asks most of the surface that left its data most
                r = max(bad, key=lambda q: (bad[q], -q))
                of = [k for k, c in kept.items() if r in c.faces]
                worst = max(of, key=lambda k: (_miss(kept[k], start), k))
            else:
                worst = max(left, key=lambda k: (left[k], k))
            info["conflicts"].append({
                "kind": "tangency" if worst[0] == "line" else "corner",
                "regions": list(kept[worst].faces), "miss_mm": _miss(kept[worst], start),
                "left_mm": left[worst], "over_limit": bad})  # fmt: skip
            del kept[worst]
        else:
            kept = {}
        if not kept:
            continue
        for r, f in frames.items():
            kind = start[r][0]
            new = fit_of(kind, f, fits[r][1])
            P = joint.misfit.points[r]
            info["change_max_mm"] = max(info["change_max_mm"], float(np.abs(
                F.residuals(kind, new, P) - F.residuals(*fits[r], P)).max()))  # fmt: skip
            out[r] = (kind, new)
        info["surfaces"] += len(frames)
        info["miss_after_mm"] = max(info["miss_after_mm"], *(_miss(c, now) for c in kept.values()))
    return out, info


def _solve(joint: _Joint, start: dict, kept: dict[tuple, Contact]):
    """The adjusted frames of the surfaces in ``kept``; the lines of contact follow them."""
    now, frames, c = dict(start), {}, kept
    data = joint.misfit.points
    sigma = {r: max(s, MIN_SIGMA_MM) for r, s in joint.misfit.sigma.items()}
    for _ in range(ROUNDS):
        frames, _report = joint_primitives(start, data, list(c.values()),
                                           kappa_mm=joint.tau, initial=frames,
                                           sigma_mm=sigma)  # fmt: skip
        now.update({r: (start[r][0], f) for r, f in frames.items()})
        moved = joint.contacts(now)
        nxt = {k: moved.get(k, x) for k, x in c.items()}
        if max(float(np.abs(_miss(x, now))) for x in nxt.values()) <= DONE_MM:
            break
        c = nxt
    return frames, now


__all__ = ["fit_of", "frame_of", "harmonize"]
