# ruff: noqa: E501
"""The CAD repair workspace in the viewport (report 31). While it is active the result is one
``AIS_ColoredShape`` whose faces carry the state of the edit: selected faces in the selection
colour, faces a preview changed in the preview colour, hidden faces not drawn; selected edges are
an overlay drawn over it. Face boundaries are always drawn and iso-lines never, so every line on
the screen is a real B-Rep edge.

Picking (``kind`` faces or edges): a click selects the face or edge under the cursor, Ctrl+click
adds or removes it, Shift+drag selects every one inside the box (Ctrl: added). Indices are 0-based
in ``TopExp`` map order of the shape shown, the numbering ``reshape.api.edit_cad`` uses for the
same file. The state is plain Python, so it works (and is testable) without an OpenGL context.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from . import scene
from .theme import VIEWPORT

SELECTED = VIEWPORT.selection
CHANGED = "#2F7FD8"  # faces a preview created or changed (blue: the result is green, a
# selection orange)
EDGE_WIDTH = 3.0


class EditView:
    """State and drawing of the repair workspace for one ``ViewerPanel``."""

    def __init__(self, viewer: Any) -> None:
        self.viewer = viewer
        self.active = False
        self.kind = "face"
        self.faces: set[int] = set()
        self.edges: set[int] = set()
        self.hidden: set[int] = set()
        self.changed: set[int] = set()
        self.shape: Any = None
        self.fmap: Any = None
        self.emap: Any = None
        self.ais: Any = None
        self.edge_ais: Any = None
        self.rays: list[tuple[int, tuple]] = []  # (face, view ray) of the last clicks on faces

    # -- state ---------------------------------------------------------------------------------
    def start(self, shape: Any) -> None:
        """Edit ``shape`` (the version shown): maps built, selection and hidden faces cleared."""
        self.active = True
        self.shape = shape
        self.fmap = scene.face_map(shape)
        self.emap = scene.edge_map(shape)
        self.faces, self.edges, self.hidden, self.changed = set(), set(), set(), set()
        self.rays = []

    def stop(self) -> None:
        self._remove_overlay()
        self.active = False
        self.shape = self.fmap = self.emap = self.ais = None
        self.faces, self.edges, self.hidden, self.changed = set(), set(), set(), set()
        self.rays = []

    @property
    def n_faces(self) -> int:
        return 0 if self.fmap is None else int(self.fmap.Size())

    @property
    def n_edges(self) -> int:
        return 0 if self.emap is None else int(self.emap.Size())

    def selection(self) -> tuple[str, list[int]]:
        return self.kind, sorted(self.faces if self.kind == "face" else self.edges)

    def set_kind(self, kind: str) -> None:
        self.kind = "edge" if kind == "edge" else "face"
        self._activate()
        self.refresh()

    def set_selection(self, kind: str, indices: Iterable[int], *, add: bool = False) -> None:
        ids = {int(i) for i in indices}
        if kind == "edge":
            self.edges = (self.edges | ids) if add else ids
        else:
            self.faces = (self.faces | ids) if add else ids
        self.refresh()

    def clear_selection(self) -> None:
        self.faces, self.edges = set(), set()
        self.refresh()

    def set_changed(self, indices: Iterable[int]) -> None:
        self.changed = {int(i) for i in indices}
        self.refresh()

    def hide_selected(self) -> None:
        self.hidden |= self.faces
        self.faces = set()
        self.refresh()

    def show_all(self) -> None:
        self.hidden = set()
        self.refresh()

    # -- picking -------------------------------------------------------------------------------
    def _index(self, sub: Any) -> tuple[str, int] | None:
        if sub is None or self.fmap is None:
            return None
        if sub.ShapeType() == scene.FACE:
            k = self.fmap.FindIndex(sub)
            return ("face", k - 1) if k > 0 else None
        if sub.ShapeType() == scene.EDGE:
            k = self.emap.FindIndex(sub)
            return ("edge", k - 1) if k > 0 else None
        return None

    def rays_on(self, face: int) -> list[tuple]:
        """The view rays of the last two clicks on face ``face`` (Split Face at a point, by two
        points; the library finds the points they picked on the face)."""
        return [r for f, r in self.rays if f == face][-2:]

    def take(self, shapes: Iterable[Any], mode: str = "replace", ray=None) -> None:
        """Apply picked sub-shapes: ``replace`` the selection, ``toggle`` each (Ctrl+click) or
        ``add`` them (Ctrl+box). ``ray``: the view's line through a click (a point and the
        viewing direction), kept with the face it picked."""
        hits = [h for h in (self._index(s) for s in shapes) if h is not None and h[0] == self.kind]
        if ray is not None and len(hits) == 1 and hits[0][0] == "face":
            self.rays = [*self.rays, (hits[0][1], tuple(ray))][-6:]
        target = self.faces if self.kind == "face" else self.edges
        if mode == "replace":
            target.clear()
        for _kind, k in hits:
            if mode == "toggle" and k in target:
                target.discard(k)
            else:
                target.add(k)
        self.refresh()

    # -- drawing -------------------------------------------------------------------------------
    def make_ais(self, shape: Any, deviation: tuple[float, float]) -> Any:
        """The ``AIS_ColoredShape`` of the edited result (the viewer displays it)."""
        from OCC.Core.AIS import AIS_ColoredShape

        ais = AIS_ColoredShape(shape)
        ais.SetColor(scene.colour(VIEWPORT.result))
        drawer = ais.Attributes()
        drawer.SetDeviationCoefficient(deviation[0])
        drawer.SetDeviationAngle(deviation[1])
        drawer.SetFaceBoundaryDraw(True)
        drawer.UIsoAspect().SetNumber(0)
        drawer.VIsoAspect().SetNumber(0)
        self.ais = ais
        self._paint()
        return ais

    def _paint(self) -> None:
        ais = self.ais
        if ais is None or self.fmap is None:
            return
        ais.ClearCustomAspects()
        for k in self.changed:
            if 0 <= k < self.fmap.Size():
                ais.SetCustomColor(self.fmap.FindKey(k + 1), scene.colour(CHANGED))
        for k in self.faces:
            if 0 <= k < self.fmap.Size():
                ais.SetCustomColor(self.fmap.FindKey(k + 1), scene.colour(SELECTED))
        for k in self.hidden:
            if 0 <= k < self.fmap.Size():
                ais.CustomAspects(self.fmap.FindKey(k + 1)).SetHidden(True)

    def _activate(self) -> None:
        if self.ais is None or not self.viewer.ready:
            return
        ctx = self.viewer.context
        ctx.Deactivate(self.ais)
        ctx.Activate(self.ais, 4 if self.kind == "face" else 2, False)

    def _remove_overlay(self) -> None:
        if self.edge_ais is not None and self.viewer.ready:
            self.viewer.context.Remove(self.edge_ais, False)
        self.edge_ais = None

    def refresh(self) -> None:
        """Redraw the face state and the edge overlay."""
        if not self.active:
            return
        self._paint()
        if not self.viewer.ready or self.ais is None:
            return
        ctx = self.viewer.context
        self.ais.SetToUpdate()
        ctx.Redisplay(self.ais, False)
        self._activate()
        self._remove_overlay()
        if self.edges and self.emap is not None:
            from OCC.Core.AIS import AIS_Shape

            comp = scene.compound(self.emap.FindKey(j + 1) for j in sorted(self.edges)
                                  if 0 <= j < self.emap.Size())  # fmt: skip
            ov = AIS_Shape(comp)
            ov.SetColor(scene.colour(SELECTED))
            ov.SetWidth(EDGE_WIDTH)
            ctx.Display(ov, False)
            ctx.Deactivate(ov)
            self.edge_ais = ov
        ctx.UpdateCurrentViewer()


__all__ = ["CHANGED", "SELECTED", "EditView"]
