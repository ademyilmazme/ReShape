"""The Retopology workspace in the viewport (report 34). While it is active the network is drawn
by this class, not by the viewer's layers:

- the regions: one triangulated face per region in its own colour, all in one
  ``AIS_ColoredShape`` (selected regions in the selection colour, locked ones darker); an edit
  rebuilds only the faces of the regions whose triangles changed;
- the boundary curves: G1 curves blue, the others dark, the selected curve thick orange;
- the topology vertices as points (corners the user added larger);
- the curve being drawn, magenta.

Clicks do not select AIS objects: the viewer hands the session the view ray of each click
(``ViewerPanel.retopoClicked``) and the session picks on the mesh itself. The state is plain
Python apart from the drawing, so it is testable without an OpenGL context.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import scene
from .theme import VIEWPORT

SELECTED = VIEWPORT.selection
G1_COLOUR = "#2F7FD8"
CURVE_COLOUR = "#1E232B"
DRAFT_COLOUR = "#D02FB8"
VERTEX_COLOUR = "#1E232B"
CORNER_COLOUR = "#D9731A"
CURVE_WIDTH = 1.6
SELECTED_WIDTH = 4.0
DRAFT_WIDTH = 3.5


def _polyline_edge(points: np.ndarray, builder: Any) -> Any:
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.Poly import Poly_Polygon3D
    from OCC.Core.TopoDS import TopoDS_Edge

    poly = Poly_Polygon3D(len(points), False)
    nodes = poly.ChangeNodes()
    for i, (x, y, z) in enumerate(np.asarray(points, float).tolist(), start=1):
        nodes.SetValue(i, gp_Pnt(x, y, z))
    edge = TopoDS_Edge()
    builder.MakeEdge(edge, poly)
    return edge


def _lines(vertices: np.ndarray, chains: list) -> Any:
    from OCC.Core.BRep import BRep_Builder

    builder = BRep_Builder()
    comp = scene.compound_of([])
    for chain in chains:
        if len(chain) >= 2:
            builder.Add(comp, _polyline_edge(vertices[np.asarray(chain)], builder))
    return comp


def _points(points: np.ndarray) -> Any:
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.TopoDS import TopoDS_Vertex

    builder = BRep_Builder()
    comp = scene.compound_of([])
    for x, y, z in np.asarray(points, float).reshape(-1, 3).tolist():
        v = TopoDS_Vertex()
        builder.MakeVertex(v, gp_Pnt(x, y, z), 1e-7)
        builder.Add(comp, v)
    return comp


class RetopoView:
    """State and drawing of the Retopology workspace for one ``ViewerPanel``."""

    def __init__(self, viewer: Any) -> None:
        self.viewer = viewer
        self.active = False
        self.net: dict[str, Any] | None = None  # reshape.api.retopo.network_view
        self.faces: dict[int, Any] = {}  # region -> triangulated face
        self.selected: set[int] = set()
        self.curve: tuple | None = None  # key of the selected curve
        self.vertex: int | None = None
        self.draft: np.ndarray | None = None  # points of the curve being drawn
        self.show_regions = True
        self._ais: dict[str, Any] = {}

    # -- state ---------------------------------------------------------------------------------
    def start(self, net: dict[str, Any]) -> None:
        self.active = True
        self.faces = {}
        self.set_network(net)

    def stop(self) -> None:
        self._remove_all()
        self.active, self.net, self.faces = False, None, {}
        self.selected, self.curve, self.vertex, self.draft = set(), None, None, None
        self.viewer.render_now()

    def set_network(self, net: dict[str, Any]) -> None:
        """Show ``net``; faces are rebuilt only for regions whose triangles changed."""
        old = self.net
        self.net = net
        labels = np.asarray(net["labels"])
        regions = [int(r["region"]) for r in net["regions"]]
        if old is None:
            stale = set(regions)
            self.faces = {}
        else:  # a curve drawn on the mesh appends triangles (and vertices): compare the rest
            L0, T0 = np.asarray(old["labels"]), np.asarray(old["triangles"])
            T1 = np.asarray(net["triangles"])
            m = min(len(L0), len(labels))
            moved = (L0[:m] != labels[:m]) | (T0[:m] != T1[:m]).any(axis=1)
            stale = set(L0[:m][moved].tolist()) | set(labels[:m][moved].tolist())
            stale |= set(L0[m:].tolist()) | set(labels[m:].tolist())
            stale |= {r for r in regions if r not in self.faces}
        self.faces = {r: f for r, f in self.faces.items() if r in regions and r not in stale}
        if stale:
            V, T = np.asarray(net["vertices"]), np.asarray(net["triangles"])
            built = scene.region_faces(V, T, labels, sorted(r for r in stale if r in regions))
            self.faces.update(zip(sorted(r for r in stale if r in regions), built, strict=True))
        self.selected &= set(regions)
        keys = {tuple(c["key"]) for c in net["curves"]}
        if self.curve not in keys:
            self.curve = None
        if self.vertex not in set(net["topology_vertices"]):
            self.vertex = None
        self.refresh()

    def set_selection(self, regions=(), curve: tuple | None = None,
                      vertex: int | None = None) -> None:  # fmt: skip
        self.selected = {int(r) for r in regions}
        self.curve = None if curve is None else tuple(curve)
        self.vertex = vertex
        self.refresh()

    def set_draft(self, points: np.ndarray | None) -> None:
        self.draft = None if points is None or len(points) < 2 else np.asarray(points, float)
        self.refresh()

    def set_show_regions(self, on: bool) -> None:
        self.show_regions = bool(on)
        self.refresh()

    # -- drawing -------------------------------------------------------------------------------
    def _remove_all(self) -> None:
        if self.viewer.ready:
            ctx = self.viewer.context
            for ais in self._ais.values():
                ctx.Remove(ais, False)
        self._ais = {}

    def _show(self, key: str, shape: Any, colour: str, *, width: float = 0.0,
              coloured: bool = False, marker: float = 0.0) -> Any:  # fmt: skip
        from OCC.Core.AIS import AIS_ColoredShape, AIS_Shape

        ais = AIS_ColoredShape(shape) if coloured else AIS_Shape(shape)
        ais.SetColor(scene.colour(colour))
        if width:
            ais.SetWidth(width)
        if marker:
            from OCC.Core.Aspect import Aspect_TOM_BALL
            from OCC.Core.Prs3d import Prs3d_PointAspect

            aspect = Prs3d_PointAspect(Aspect_TOM_BALL, scene.colour(colour), marker)
            ais.Attributes().SetPointAspect(aspect)
        ctx = self.viewer.context
        ctx.Display(ais, 1 if coloured else 0, -1, False)
        ctx.Deactivate(ais)  # clicks are picked on the mesh, not on AIS objects
        self._ais[key] = ais
        return ais

    def refresh(self) -> None:
        """Redraw everything (cheap: the region faces are cached)."""
        if not self.active or not self.viewer.ready or self.net is None:
            return
        self._remove_all()
        net = self.net
        V = np.asarray(net["vertices"])
        if self.show_regions and self.faces:
            order = sorted(self.faces)
            ais = self._show("regions", scene.compound_of([self.faces[r] for r in order]),
                             VIEWPORT.result, coloured=True)  # fmt: skip
            locked = {int(r["region"]) for r in net["regions"] if r.get("locked")}
            for r in order:
                colour = (scene.colour(SELECTED) if r in self.selected
                          else scene.region_colour(r))  # fmt: skip
                ais.SetCustomColor(self.faces[r], colour)
                if r in locked:
                    ais.SetCustomTransparency(self.faces[r], 0.35)
            drawer = ais.Attributes()
            drawer.SetFaceBoundaryDraw(False)
            self.viewer.context.Redisplay(ais, False)
        g1 = [c["chain"] for c in net["curves"] if c.get("continuity") == "G1"]
        other = [c["chain"] for c in net["curves"] if c.get("continuity") != "G1"]
        if other:
            self._show("curves", _lines(V, other), CURVE_COLOUR, width=CURVE_WIDTH)
        if g1:
            self._show("g1", _lines(V, g1), G1_COLOUR, width=CURVE_WIDTH + 0.6)
        if self.curve is not None:
            chain = next((c["chain"] for c in net["curves"] if tuple(c["key"]) == self.curve), None)
            if chain is not None:
                self._show("curve", _lines(V, [chain]), SELECTED, width=SELECTED_WIDTH)
        tv = np.asarray(net["topology_vertices"], int)
        if len(tv):
            self._show("vertices", _points(V[tv]), VERTEX_COLOUR, marker=2.0)
        corners = np.asarray(net["corners"], int)
        if len(corners):
            self._show("corners", _points(V[corners]), CORNER_COLOUR, marker=3.0)
        if self.vertex is not None:
            self._show("vertex", _points(V[[self.vertex]]), SELECTED, marker=4.0)
        if self.draft is not None:
            from OCC.Core.BRep import BRep_Builder

            b = BRep_Builder()
            comp = scene.compound_of([_polyline_edge(self.draft, b)])
            self._show("draft", comp, DRAFT_COLOUR, width=DRAFT_WIDTH)
        self.viewer.context.UpdateCurrentViewer()


__all__ = ["RetopoView"]
