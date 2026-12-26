"""Edge points between tangent (G1) surfaces: a fillet meeting the face it rolls on.

Where two surfaces cross at an angle, the edge points are well defined by the two signed
distances (``on_surfaces``, Gauss-Newton). Where they meet tangentially, the normals are
parallel and the intersection is ill-conditioned: fitted within the tolerance, the two
surfaces either miss each other by a hair or cross along two nearby curves (a plane 0.3 um
below the top of a fillet torus of radius 4 cuts it in two circles 0.1 mm apart), and the
Gauss-Newton points land on either, or between: the interpolated edge zigzags across that
band and the wires of the face intersect. The edge of a tangent junction is where the surfaces
are parallel: the extremum of the signed distance from one to the other along the first (the
contact curve when they touch, the middle of the lens when they cross, the closest approach
when they miss), which is well conditioned: across the contact. Along it the distance does not
change, and errors of 1e-7 mm have an extremum anywhere: the vertices between two pieces of a fillet
of 0.17 mm slid by up to 0.18 mm, and the outlines crossed. ``refine_tangent`` therefore fits a
quadratic to that distance within the first surface and moves only in the directions in which it
bends (``ALIKE``, ``VALLEY``); it returns the point midway between the surfaces (off each by half
their gap there, far below the sewing tolerance).

Errors of the fits turn the normals by some 1e-4 rad (``NORMAL_RAD``); where the curvatures differ
by ``k``, that moves the extremum by ``1e-4 / k``. Two surfaces that bend alike (two pieces of one
fillet round different arcs, at the highest line of the tube) have none: a point that is on both
(``ON_MM``) stays there. Elsewhere a point that is ``d`` off them may be ``sqrt(2 d / k)`` beside
the contact, and it stays when that is less than the extremum is uncertain. Nothing else may decide
it: of the points beside a sliver of the mesh, 0.005 mm from the contact, one stayed because it was
nearer to both surfaces than the contact itself (they were 3e-6 mm apart), the others moved, and
the edge through them swung out by 3 mm.

Along a line of contact the distance does not bend. Where it bends in both directions there is none:
a straight fillet and a fillet round a corner, of one radius, are parallel at the highest point of
their common edge and cross along it, at up to 1.8 degrees (ABC 302). The distance has a saddle
there, and the next point of the edge, 0.5 mm away and on both surfaces, was moved onto it. Such
surfaces cross, however flat (``Meeting.CROSS``): Gauss-Newton, unless the point is so close to
where they are parallel that ``off / sin(angle)`` is more than ``BESIDE_MM``.

A corner where a third surface crosses a tangent pair has the same defect: the three signed
distances vanish along a valley across the junction, and Gauss-Newton stops anywhere in it (a
corner 1.2 mm beside the contact of a fillet refitted tangent to its plane, measured: 8.9 deg
between the faces along the edge to it). ``tangent_corner`` puts it on the crossing surface
and the first of the pair, where the distance to the second is extremal along their
intersection (parabola fits as above, along the intersection curve).

Two surfaces that nearly coincide where the mesh changes from one to the other (pieces of one
freeform face, 1 degree apart) do cross, but anywhere: a fit error ``d`` moves the crossing by
``d / sin(angle)``, 5 to 15 mm on an ABC part whose surfaces lie 0.05 mm from the mesh, and a
third surface of the corner is left behind (0.37 mm on a Fusion part). The same holds where a
B-spline is tangent to its neighbour: how far apart the two are is the waves of its fit, and the
extremum of that is anywhere (the corners of a box between its fillets slid by 0.05 to 0.1 mm along
the contact, and the outlines there crossed themselves; those of a Fusion part by 0.5 mm, where
the B-spline, tangent on the part, met the contact of two others at 19 degrees). The vertices of
an exact mesh are the part's own points: where the surfaces move them by more than three times what
they are off them, a B-spline is left out (``Moved.placing``). ``least_move`` bounds the
gap instead of closing it (report 39): the point nearest to the mesh vertex that is within
``eps`` of every surface, with the smallest ``eps`` for which it is within ``REACH_MM``. The
mesh vertex itself is one within the fit tolerance, so there always is one, and the edge's
tolerance states what is left.

Analytic surfaces fitted to a coarse mesh can say as little. Two blends of SimJEB 205 that are
parallel to 0.2 degrees moved the vertices of their edge by up to 0.70 mm, and the edge was
0.0139 mm off them there, where the vertices themselves are 0.0130 mm off. By the same measure
those keep their places then (``Moved.placing``). Surfaces that hold the vertices to within
``ON_MM`` are the part's own, and where they touch is where its edge is.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum, auto
from itertools import combinations, product

import numpy as np

from .foot import project_point

TANGENT_DEG = 10.0  # normals within this angle (either sign): the surfaces meet tangentially
DRIFT = 3.0  # surfaces that cross at 20 degrees move their common points by this many times
#              what they are off them: more than that is a crossing that says nothing
SEARCH_MM = 0.75  # largest move across the contact curve
STEPS_MM = (0.2, 0.05, 0.01, 0.002)  # sample spacing of the successive parabola fits
TANGENT_GAP_MM = 1e-3  # the point found is used when it is this close to both surfaces
ON_MM = 1e-4  # a point this close to surfaces that are tangent and bend alike there stays
NORMAL_RAD = 1e-4  # error of the normals of fitted surfaces
BESIDE_MM = 0.01  # a point on two surfaces that cross goes no farther than this to their crossing
ALIKE = 0.01  # per mm: the curvatures of two surfaces that bend alike differ by no more
VALLEY = 0.3  # of the largest difference of the curvatures: a direction that has less runs along
#               the contact
TURN = 0.9  # cosine: a step over which a normal turns by more says nothing about the point
REACH_MM = 0.75  # a point moves at most this far from its mesh vertex to lie on its surfaces
GAPS_MM = (1e-3, 2e-3, 5e-3, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1)  # tried in turn
FOOT_GAP_MM = 1e-6
CORNER_MM, CORNER_SHARE = 0.02, 0.15  # points left out farther from the rest than this, and than
#                                       this share of two steps, tell of a corner of the edge
REVERSES = -0.5  # cosine of the turn from which a step goes back along the edge
MAX_CORNER = 6  # surfaces at a corner whose bounds are enumerated


class Meeting(Enum):
    """How two surfaces that are nearly tangent at a point tell where their edge is."""

    TOUCH = auto()  # along a line: where they are parallel
    CROSS = auto()  # where the point has no distance from either
    STAY = auto()  # not at all, or worse than the point itself, which is on both


def is_tangent(n1: np.ndarray, n2: np.ndarray) -> bool:
    return abs(float(n1 @ n2)) >= np.cos(np.radians(TANGENT_DEG))


def _distance(s1, s2, x: np.ndarray, h: float, project: Callable):
    """The signed distance of the first surface from the second about ``x`` on the first, by its
    values at steps of ``h``: two directions in the tangent plane, the gradient and the second
    derivatives in them. ``None`` where a surface turns too far within a step to tell."""
    n, n2 = project(s1, x)[1], project(s2, x)[1]
    e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    f = np.zeros((3, 3))
    for a, b in product((-1, 0, 1), repeat=2):
        q, m1 = project(s1, x + h * (a * e1 + b * e2))
        foot, m2 = project(s2, q)
        if min(abs(float(m1 @ n)), abs(float(m2 @ n2))) < TURN:
            return None
        f[a + 1, b + 1] = (q - foot) @ (m2 if m2 @ n2 >= 0 else -m2)  # one sign everywhere
    if not np.isfinite(f).all():
        return None
    g = np.array([f[2, 1] - f[0, 1], f[1, 2] - f[1, 0]]) / (2.0 * h)
    c = 0.25 * (f[2, 2] - f[2, 0] - f[0, 2] + f[0, 0])
    bend = np.array([[f[2, 1] - 2 * f[1, 1] + f[0, 1], c], [c, f[1, 2] - 2 * f[1, 1] + f[1, 0]]])
    return np.array([e1, e2]), g, bend / h**2


def refine_tangent(surfs, p: np.ndarray, project: Callable) -> np.ndarray:
    """The edge point of two tangent surfaces near ``p``: where their signed distance is
    extremal across the contact, midway between them (``p`` when no extremum is found within
    ``SEARCH_MM``, or none is there). ``project(surface, point) -> (foot, unit normal)``."""
    s1, s2 = surfs
    if all(s.DynamicType().Name() == "Geom_Plane" for s in surfs):
        return p  # planes do not meet tangentially: parallel, or one plane
    x, found = project(s1, p)[0], False
    for h in STEPS_MM:
        model = _distance(s1, s2, x, h, project)
        if model is None:
            continue
        frame, g, bend = model
        lam, axes = np.linalg.eigh(bend)
        across = _across(lam)
        if across.sum() != 1:
            continue
        step = -axes[:, across] @ ((axes[:, across].T @ g) / lam[across])
        step *= min(1.0, 4.0 * h / max(float(np.linalg.norm(step)), 1e-300))
        x, found = project(s1, x + step @ frame)[0], True
    if not found or not np.isfinite(x).all() or np.linalg.norm(x - p) > SEARCH_MM:
        return p
    return 0.5 * (x + project(s2, x)[0])


def _splines(surfs) -> int:
    return sum(s.DynamicType().Name() == "Geom_BSplineSurface" for s in surfs)


def _across(lam: np.ndarray) -> np.ndarray:
    """Which of the two directions of the curvatures ``lam`` of a distance run across a contact."""
    size = np.abs(lam)
    return size >= max(ALIKE, VALLEY * size.max())


def _meeting(s1, s2, p: np.ndarray, off: float) -> Meeting:
    """How the two surfaces, nearly tangent at ``p`` and at most ``off`` from it, meet there
    (module notes)."""
    model = _distance(s1, s2, project_point(s1, p)[0], STEPS_MM[1], project_point)
    if model is None:
        return Meeting.TOUCH
    _frame, slope, bend = model
    lam, on = np.linalg.eigvalsh(bend), off <= ON_MM
    if _across(lam).all():
        beside = off > BESIDE_MM * float(np.linalg.norm(slope))
        return Meeting.STAY if on and beside else Meeting.CROSS
    most = float(np.abs(lam).max())
    alike = most <= ALIKE or 2.0 * off * most <= NORMAL_RAD**2
    return Meeting.STAY if on and alike else Meeting.TOUCH


def tangent_corner(surfs, p: np.ndarray, project: Callable, settle: Callable
                   ) -> np.ndarray | None:  # fmt: skip
    """The corner near ``p`` of three surfaces of which exactly two meet tangentially there
    (module notes), or ``None`` (no such pair, or no extremum within ``SEARCH_MM`` that lies
    within ``TANGENT_GAP_MM`` of the second surface). ``project(surface, point) -> (foot, unit
    normal)``; ``settle(surfaces, point)``: the point moved onto all of them."""
    if len(surfs) != 3:
        return None
    normals = [project(s, p)[1] for s in surfs]
    pairs = [(i, j) for i in range(3) for j in range(i + 1, 3) if is_tangent(normals[i],
                                                                           normals[j])]  # fmt: skip
    if len(pairs) != 1:
        return None
    i, j = pairs[0]
    s1, s2, s3 = surfs[i], surfs[j], surfs[3 - i - j]
    if s1.DynamicType().Name() == s2.DynamicType().Name() == "Geom_Plane":
        return None
    x = settle([s1, s3], p)
    n2_ref = project(s2, x)[1]

    def gap(q: np.ndarray) -> float:
        foot, n = project(s2, q)
        return float((q - foot) @ (n if n @ n2_ref >= 0 else -n))

    for h in STEPS_MM:
        d = np.cross(project(s1, x)[1], project(s3, x)[1])  # along the intersection of s1, s3
        if np.linalg.norm(d) < 1e-9:
            return None
        d /= np.linalg.norm(d)
        gm, g0, gp = (gap(settle([s1, s3], x + s * h * d)) for s in (-1.0, 0.0, 1.0))
        curv = gp - 2.0 * g0 + gm
        if abs(curv) < ALIKE * h**2:
            continue
        s = float(np.clip(-0.5 * h * (gp - gm) / curv, -4.0 * h, 4.0 * h))
        x = settle([s1, s3], x + s * d)
    if not np.isfinite(x).all() or np.linalg.norm(x - p) > SEARCH_MM:
        return None
    # the distance itself, not its part along the normal: beside the end of a bounded surface
    # (a B-spline's domain) that part is zero at any distance
    off = max(float(np.linalg.norm(x - project(s, x)[0])) for s in surfs)
    return x if off <= TANGENT_GAP_MM else None


def on_surfaces(surfs, p0: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Point near ``p0`` on all ``surfs`` (2: on their intersection curve; 3+: the corner),
    by Gauss-Newton on the signed distances with minimal-norm steps; where two of them meet
    tangentially, where they are parallel (``tangency``)."""
    p = np.asarray(p0, float).copy()
    if len(surfs) in (2, 3):
        off, normals = _gap(surfs, p), [project_point(s, p)[1] for s in surfs]
        tangent = [(surfs[i], surfs[j]) for i, j in combinations(range(len(surfs)), 2)
                   if is_tangent(normals[i], normals[j])]  # fmt: skip
        how = [_meeting(*x, p, off) for x in tangent]
        touch = [x for x, m in zip(tangent, how, strict=True) if m is Meeting.TOUCH]
        if Meeting.STAY in how and not touch:
            return p  # nothing is won by a move along the contact, and nothing bounds it
        if len(surfs) == 2 or len(tangent) > 1:
            # a G1 edge, or a corner on it: the point where the surfaces are parallel, if it is on
            # all of them (of analytic ones first: a B-spline has waves)
            for pair in sorted(touch, key=_splines):
                q = refine_tangent(pair, p, project_point)
                if q is not p and _gap(surfs, q) <= TANGENT_GAP_MM:
                    return q
        elif touch:  # a corner where a third surface crosses a G1 edge
            q = tangent_corner(surfs, p, project_point, lambda ss, x: _settle(ss, x, iterations))
            if q is not None:
                return q
    x = _settle(surfs, p, iterations)
    if np.linalg.norm(x - p) <= REACH_MM and _gap(surfs, x) <= max(_gap(surfs, p), FOOT_GAP_MM):
        return x
    return least_move(surfs, p)


class Moved:
    """``on_surfaces``, the edge curves (``curve``) and their trimming curves (``trim``) kept
    over the attempts to build one network: an attempt changes a few regions, and the points and
    curves on the others' surfaces are the same (they were half of the assembly of SimJEB 205, the
    trimming curves two fifths of that of Fusion 116576). A surface is known by the parameters it
    was made from (``fits``: region -> (kind, parameters); the objects are held,
    so that no other gets their identity). ``plain``: regions whose edges keep the mesh vertices
    as their only points (``build.analytic_solid``). In a large network (``many``) whose vertices
    are the part's own (``sagitta_mm``) these stay at their places: a sliver 0.1 mm wide beside a
    wall whose surface is 0.03 mm off there had a third more than its area.

    ``corners`` and ``edges``: the skeleton of the last attempt, the place of every corner and the
    curve of every vertex chain between two fitted regions. After ``keep`` they are authoritative:
    the next attempts take them as they are, whatever their surfaces have become (report 39).

    ``held``: the corners that stay at their mesh vertices (``borders.held_corners``), and with
    them the edges that end there.

    ``built``: the faces that could be made (``face``). An attempt looks at the others first, and
    makes these again when all of them can be. ``feet``: the parameters of the rims of closed
    freeform surfaces (``rims.rim_starts``). ``seams``: by region the vertex where the seam of such
    a one starts (``rims.seam_vertices``). ``points``: of the vertex chains those that their curves
    go through (``edgecurve.through``). ``passed``: the vertices of borders that no edge goes to
    (``folds.folded``). ``lines``: the vertex chains whose edges are the mesh's own lines, for a
    region that could not be made with ``plain`` ones either (``ask``; ``kernel.lines``). ``stay``:
    corners that stay at their mesh vertices since two edges crossed beside them (``uncross``).

    ``sagitta_mm``: how far the chords leave the part, set where the vertices of the mesh lie on its
    own faces. There surfaces that move the vertices by more than three times what they are off them
    have no say in where a corner or an edge is: first the B-splines, which only approximate the
    part, then analytic ones that miss the vertices. With ``by_mesh`` no B-spline has a say at all:
    the skeleton is then that of the mesh and of the analytic surfaces (``placing``)."""

    def __init__(self) -> None:
        self.corners: dict[int, np.ndarray] = {}
        self.edges: dict[tuple[int, ...], object] = {}
        self.kept_corners: dict[int, np.ndarray] = {}
        self.kept_edges: dict[tuple[int, ...], object] = {}
        self.sagitta_mm: float | None = None
        self.by_mesh = False
        self.many = False
        self._free: set[int] = set()
        self._plain: set[int] = set()
        self._held: dict[int, object] = {}
        self._points: dict[tuple, np.ndarray] = {}
        self._name: dict[int, int] = {}
        self._curves: dict[tuple, object] = {}
        self._trims: dict[tuple[int, int], object] = {}
        self.held: set[int] = set()
        self.built: set[int] = set()
        self.feet: dict[tuple[int, bytes], np.ndarray] = {}
        self.seams: dict[int, int] = {}
        self.points: dict[tuple[int, ...], np.ndarray] = {}
        self.passed: set[int] = set()
        self.lines: set[tuple[int, ...]] = set()
        self._asked: set[tuple[int, ...]] = set()
        self.stay: set[int] = set()
        self._here: tuple[set[int], set[int]] = set(), set()

    def network(self, fits: dict[int, tuple[str, dict]]) -> None:
        """The regions' surfaces of the attempt that begins."""
        self.corners, self.edges, self.held = {}, {}, set()
        self._held.update((id(g), g) for _k, g in fits.values())
        self._name = {r: id(g) for r, (_k, g) in fits.items()}
        self._free = {r for r, (k, _g) in fits.items() if k == "bspline"}

    def keep(self, on: bool = True) -> None:
        """The skeleton of the last attempt is that of the next ones too (or no longer)."""
        self.kept_corners, self.kept_edges = (self.corners, self.edges) if on else ({}, {})

    def placing(self, surf: dict[int, object], regions, points: np.ndarray) -> list[int]:
        """The regions of ``regions`` whose surfaces say where their common corner or edge with
        the mesh vertices ``points`` is: all, the analytic ones, or none (then the vertices do)."""
        out = list(regions)
        if self.sagitta_mm is None:
            return out
        if self.many and self.plain(out):
            return []
        inner = points[1:-1] if len(points) > 2 else points

        def drift(told: list[int]) -> bool:
            for p in inner:
                off = max(float(np.linalg.norm(project_point(surf[r], p)[0] - p)) for r in told)
                if off <= ON_MM and not self._free.intersection(told):
                    continue
                if np.linalg.norm(self(surf, told, p) - p) > DRIFT * off + TANGENT_GAP_MM:
                    return True
            return False

        firm = [r for r in out if r not in self._free]
        for told in [firm] if self.by_mesh else [out, firm]:
            if told and not drift(told):
                return told
        return []

    def plain(self, regions) -> bool:
        return any(self._name[r] in self._plain for r in regions)

    def ask(self, r: int, chains: list[tuple[int, ...]]) -> bool:
        """Region ``r`` fails. Is there another way to make its edges: ``plain``, or lines for some
        of ``chains``? (They are then noted for ``make_plain``.)"""
        if not self.plain((r,)):
            return True
        new = set(chains) - self.lines
        self._asked |= new
        return bool(new)

    def uncross(self, r: int, pairs: list[list[tuple[int, ...]]], fixed) -> bool:
        """Two edges of region ``r`` cross (``pairs`` of their vertex chains, as far as they have
        any). Is there another way to make these alone? First their corner stays at its mesh vertex
        (not one of ``fixed``), then both become lines. (Noted for ``make_plain``.)"""
        corners: set[int] = set()
        chains: set[tuple[int, ...]] = set()
        for pair in pairs:
            ends = [{c[0], c[-1]} - set(fixed) for c in pair]
            beside = ends[0] & ends[1] if len(set(pair)) == 2 else set()
            if beside := beside - self.stay - self.held:
                corners |= beside
            else:
                chains |= {c for c in pair if not {c[0], c[-1]} & set(fixed)}
        chains -= self.lines
        self._asked |= chains
        if corners or chains:
            self._here[0].add(r)
            self._here[1].update(corners)
        return bool(corners or chains)

    def make_plain(self, regions) -> bool:
        """The next way to make the edges of ``regions``: from their vertices alone, then as lines
        those that were asked for; of one where two edges cross these alone (``uncross``).
        ``False``: there is none."""
        (here, corners), self._here = self._here, (set(), set())
        new = {self._name[r] for r in set(regions) - here} - self._plain
        lines, self._asked = self._asked - self.lines, set()
        self._plain |= new
        self.lines |= lines
        self.stay |= corners
        return bool(new or lines or corners)

    def face(self, r: int, loops: list, corner: dict[int, np.ndarray]) -> int:
        """What the face of region ``r`` is made from, as a number: its surface, and of its
        borders ``loops`` (``(chain, neighbour)`` segments) the chains, the surfaces beside them
        and the places of the corners (``corner``)."""
        def name(q: int):
            return self._name.get(q), self._name.get(q) in self._plain

        ends = [v for loop in loops for chain, _nb in loop for v in (chain[0], chain[-1])]
        return hash((name(r), b"".join(corner[v].tobytes() for v in ends), self.by_mesh,
                     tuple(v in self.held for v in ends),
                     tuple(tuple((c := tuple(chain), name(nb), min(c, c[::-1]) in self.lines)
                                 for chain, nb in loop) for loop in loops)))  # fmt: skip

    def curve(self, regions, pts: np.ndarray, how: tuple, make: Callable) -> object:
        """``make()``, the curve between two regions through ``pts``: computed once for the same
        surfaces, points and options (``how``)."""
        key = (tuple(self._name[r] for r in regions), self.plain(regions), how, pts.tobytes())
        if key not in self._curves:
            self._curves[key] = make()
        return self._curves[key]

    def trim(self, region: int, curve, make: Callable) -> object:
        """``make()``, the trimming curve of ``curve`` on the surface of ``region``: computed once
        for both."""
        key = self._name[region], id(curve)
        if key not in self._trims:
            self._held[id(curve)] = curve
            self._trims[key] = make()
        return self._trims[key]

    def __call__(self, surf: dict[int, object], regions, p: np.ndarray) -> np.ndarray:
        """``on_surfaces([surf[r] for r in regions], p)``."""
        key = (tuple(self._name[r] for r in regions), np.asarray(p, float).tobytes())
        if key not in self._points:
            self._points[key] = on_surfaces([surf[r] for r in regions], p)
        return self._points[key].copy()


def _gap(surfs, p: np.ndarray) -> float:
    """The largest distance of ``p`` from the surfaces."""
    return max(float(np.linalg.norm(p - project_point(s, p)[0])) for s in surfs)


def _nearest_within(N: np.ndarray, r: np.ndarray, eps: float) -> np.ndarray | None:
    """The shortest ``y`` with ``|N y - r| <= eps`` in every row, ``None`` when there is none:
    each row is free or at one of its two bounds (at most three at a bound), all tried."""
    best = None
    for side in product((0.0, -1.0, 1.0), repeat=len(r)):
        on = np.flatnonzero(side)
        if len(on) > 3:
            continue
        y = (np.linalg.lstsq(N[on], (r + eps * np.array(side))[on], rcond=1e-9)[0]
             if len(on) else np.zeros(3))  # fmt: skip
        if (np.abs(N @ y - r) <= eps * (1.0 + 1e-6) + 1e-12).all() and (
            best is None or y @ y < best @ best
        ):
            best = y
    return best


def least_move(surfs, p0: np.ndarray, iterations: int = 12) -> np.ndarray:
    """The point nearest to ``p0`` within ``eps`` of all ``surfs`` (module notes): ``p0`` itself
    when none of ``GAPS_MM`` brings it closer to them within ``REACH_MM``."""
    p0 = np.asarray(p0, float)
    start = _gap(surfs, p0)
    if len(surfs) > MAX_CORNER:
        return p0
    for eps in GAPS_MM:
        if eps >= start:
            break
        p = p0.copy()
        for _ in range(iterations):
            feet = [project_point(s, p) for s in surfs]
            N = np.array([n for _q, n in feet])
            r = np.array([n @ (q - p0) for q, n in feet])
            y = _nearest_within(N, r, eps)
            if y is None or np.linalg.norm(y) > REACH_MM:
                break
            step = float(np.linalg.norm(p0 + y - p))
            p = p0 + y
            if step < 1e-9:
                break
        else:
            y = None if _gap(surfs, p) > 1.05 * eps else p - p0
        if y is not None and np.linalg.norm(p - p0) <= REACH_MM and _gap(surfs, p) <= 1.05 * eps:
            return p
    return p0.copy()


def _settle(surfs, p0: np.ndarray, iterations: int) -> np.ndarray:
    """Gauss-Newton of ``on_surfaces``."""
    p = np.asarray(p0, float).copy()
    for _ in range(iterations):
        rows, r = [], []
        for s in surfs:
            q, n = project_point(s, p)
            rows.append(n)
            r.append(float(n @ (q - p)))
        N, r = np.asarray(rows), np.asarray(r)
        step = np.linalg.lstsq(N, r, rcond=None)[0]
        p += step
        if np.linalg.norm(step) < 1e-12:
            break
    return p


def ordered_points(pts: np.ndarray, closed: bool) -> np.ndarray:
    """The edge points without the ones that step back along the edge or nearly repeat the
    previous one (their ends kept). Moved onto a contact curve, the vertices of a mesh boundary
    that zigzags across a tangent junction keep their zigzag along the curve, and an exact
    interpolation through them makes loops. What steps back lies on the curve all the same: where
    the points left out do not, the edge has a corner, and its two sides are put in order by
    themselves.

    The ends are given, so what lies beyond them goes, however many points it is. A border that
    runs to a point 0.05 mm long and back, with one smooth wall on both sides, is no curve of two
    surfaces: theirs cuts it off, and the vertices went past the corner there and came back."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    tiny = 1e-3 * max(float(seg.sum()) / len(seg), 1e-9)
    keep, some = [0], range(1 + _past(pts), len(pts) - 1 - _past(pts[::-1]))
    for i in some:
        step = pts[i] - pts[keep[-1]]
        if np.linalg.norm(step) <= tiny:
            continue
        after = pts[i + 1] if i + 1 in some else pts[-1]
        ahead = after - pts[i]
        if len(keep) > 1 and _reverses(pts[keep[-1]] - pts[keep[-2]], step):
            continue
        if _reverses(step, ahead) and np.linalg.norm(after - pts[keep[-1]]) > tiny:
            continue  # this one sticks out: the next one is further along from the last kept
        keep.append(i)
    keep.append(len(pts) - 1)
    i = _corner(pts, keep)
    if i is not None:
        a, b = (ordered_points(q, False) for q in (pts[: i + 1], pts[i:]))
        return np.r_[a, b[1:]]
    if len(keep) < (4 if closed and np.array_equal(pts[0], pts[-1]) else 2):
        return pts
    return pts[keep]


def _past(pts: np.ndarray) -> int:
    """How many points of the chain ``pts`` lie beyond its first one: it goes out, comes back and
    passes where it began."""
    a, b = pts[1:-1] - pts[0], pts[2:] - pts[0]
    back = np.einsum("ij,ij->i", a, b) < (
        REVERSES * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))  # fmt: skip
    return int(np.flatnonzero(back)[-1]) + 1 if back.any() else 0


def _reverses(a: np.ndarray, b: np.ndarray) -> bool:
    """Does step ``b`` go back on step ``a``? (Back along a curve is nearly the opposite way; a turn
    of a right angle or a little more is a corner of the edge.)"""
    return bool(a @ b < REVERSES * np.linalg.norm(a) * np.linalg.norm(b))


def _corner(pts: np.ndarray, keep: list[int]) -> int | None:
    """The corner of the chain ``pts`` that ``keep`` cuts off or stops at: of the point left out
    that is farthest from the chain kept, more than the chain bends between points, and the
    kept ones on both sides of it, the one where the chain turns the most (not an end)."""
    left = np.setdiff1d(np.arange(len(pts)), keep)
    if not len(left):
        return None
    a, b = pts[keep[:-1]], pts[keep[1:]]
    ab, step = b - a, np.linalg.norm(np.diff(pts, axis=0), axis=1)
    long = np.linalg.norm(ab, axis=1)
    s = np.einsum("lkc,kc->lk", pts[left][:, None] - a, ab) / np.maximum(long, 1e-300) ** 2
    d = np.linalg.norm(pts[left][:, None] - a - np.clip(s, 0.0, 1.0)[..., None] * ab, axis=2)
    at = d.argmin(axis=1)
    k = np.searchsorted(keep, left) - 1  # the two points kept that each was left out between
    most = np.array([step[keep[i] : keep[i + 1]].max() for i in k.tolist()])
    over = d.min(axis=1) - np.maximum(CORNER_MM, CORNER_SHARE * np.minimum(long[at], 2.0 * most))
    i = int(over.argmax())
    if over[i] <= 0.0:
        return None
    near = [int(j) for j in (left[i], keep[k[i]], keep[k[i] + 1]) if 0 < j < len(pts) - 1]
    way = np.diff(pts, axis=0) / np.maximum(step, 1e-300)[:, None]
    return min(near, key=lambda j: float(way[j - 1] @ way[j]))


__all__ = [
    "TANGENT_DEG",
    "TANGENT_GAP_MM",
    "is_tangent",
    "on_surfaces",
    "ordered_points",
    "project_point",
    "refine_tangent",
    "tangent_corner",
]
