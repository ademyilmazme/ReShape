"""The contour colour scale: its values (``ContourScale``, plain Python) and its drawing in the
3D view (``LegendOverlay``, OpenCascade's native ``AIS_ColorScale``).

The geometry and the legend share one scale: ``ContourScale.band_of`` decides the band of every
coloured triangle or point and ``band_rgb`` its colour, and the legend draws the same bands with
the same colours. The range is the displayed field's own minimum and maximum (tagged Min and Max
like a finite-element post-processor), the labels sit on the band boundaries with as many decimals
as the band width needs.

The overlay is an ``AIS_ColorScale`` in the top-left corner of the view (2D transform
persistence, top on-screen-display layer, not selectable). Its pixel size follows the view
height; the corner anchoring follows resizing by itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .scene import ramp_rgb

INTERVALS = 10  # equal bands of the contour (and of the legend)
MIN_RANGE_MM = 1e-4  # a range narrower than 0.1 micrometre is drawn as a constant field


@dataclass(frozen=True, slots=True)
class ContourScale:
    """``intervals`` equal bands over ``[low, high]``. ``constant`` when the field's range was
    narrower than ``MIN_RANGE_MM`` (the range is then widened around the value)."""

    low: float
    high: float
    title: str
    unit: str = "mm"
    intervals: int = INTERVALS
    constant: bool = False

    @classmethod
    def of(
        cls, values: Any, title: str, unit: str = "mm", intervals: int = INTERVALS
    ) -> ContourScale:
        v = np.asarray(values, float)
        v = v[np.isfinite(v)]
        if not len(v):
            return cls(0.0, 1.0, title, unit, intervals, constant=True)
        low, high = float(v.min()), float(v.max())
        if high - low < MIN_RANGE_MM:
            mid = 0.5 * (low + high)
            return cls(mid - MIN_RANGE_MM / 2, mid + MIN_RANGE_MM / 2, title, unit, intervals, True)
        return cls(low, high, title, unit, intervals)

    @property
    def step(self) -> float:
        return (self.high - self.low) / self.intervals

    def boundaries(self) -> list[float]:
        """The ``intervals + 1`` band boundaries, from ``low`` to ``high``."""
        return [self.low + k * self.step for k in range(self.intervals)] + [self.high]

    def band_of(self, values: Any) -> np.ndarray:
        """The band index (``0 .. intervals - 1``) of every value."""
        if self.constant:  # one value: one band, one colour (geometry and legend)
            return np.full(np.shape(values), self.intervals // 2, dtype=int)
        t = (np.asarray(values, float) - self.low) / (self.high - self.low)
        return np.clip((t * self.intervals).astype(int), 0, self.intervals - 1)

    def band_rgb(self, band: int) -> tuple[float, float, float]:
        if self.constant:
            band = self.intervals // 2
        return ramp_rgb((band + 0.5) / self.intervals)

    @property
    def decimals(self) -> int:
        """Enough decimals to tell neighbouring labels apart (two significant digits of a step)."""
        return int(min(6, max(0, 1 - math.floor(math.log10(self.step)))))

    def format(self, value: float) -> str:
        text = f"{value:.{self.decimals}f}"
        return "0" + text[2:] if text.startswith("-0") and float(text) == 0.0 else text

    def labels(self) -> list[str]:
        """Boundary labels from ``low`` to ``high``; the ends tagged Min and Max."""
        if self.constant:
            mid = f"{0.5 * (self.low + self.high):.3g}"  # the value, not the widened range
            return (
                [""] * (self.intervals // 2)
                + [f"{mid} (constant)"]
                + [""] * (self.intervals - self.intervals // 2)
            )
        out = [self.format(v) for v in self.boundaries()]
        out[0] += "  Min"
        out[-1] += "  Max"
        return out

    @property
    def heading(self) -> str:
        return f"{self.title} [{self.unit}]" if self.unit else self.title


class LegendOverlay:
    """``AIS_ColorScale`` of a ``ContourScale`` in the top-left corner of an OCC view."""

    MARGIN = 12  # px from the view's left and top edges
    BREADTH = 18  # bar width, px
    TEXT = 13  # label height, px
    BAND_MIN, BAND_MAX = 14, 22  # band height, px
    HEIGHT_FRACTION = 0.5  # the bar takes at most this share of the view height
    TEXT_COLOUR = "#1D2733"
    FONT = "Segoe UI"

    def __init__(self, context: Any, colour: Any) -> None:
        self._ctx = context
        self._colour = colour  # hex -> Quantity_Color
        self._ais: Any = None
        self.scale: ContourScale | None = None
        self.dpr = 1.0

    @property
    def shown(self) -> bool:
        return self._ais is not None and self.scale is not None

    def show(self, scale: ContourScale, view_height: int) -> None:
        from OCC.Core.AIS import AIS_ColorScale
        from OCC.Core.Aspect import (
            Aspect_SequenceOfColor,
            Aspect_TOCSD_USER,
            Aspect_TOCSP_LEFT,
            Aspect_TOCSP_RIGHT,
        )
        from OCC.Core.Graphic3d import Graphic3d_ZLayerId_TopOSD
        from OCC.Core.Prs3d import Prs3d_TextAspect
        from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB
        from OCC.Core.TCollection import TCollection_ExtendedString

        if self._ais is None:
            self._ais = AIS_ColorScale()
            self._ais.SetZLayer(Graphic3d_ZLayerId_TopOSD)
        ais = self._ais
        ais.SetRange(scale.low, scale.high)
        ais.SetNumberOfIntervals(scale.intervals)
        ais.SetColorType(Aspect_TOCSD_USER)
        colours = Aspect_SequenceOfColor()
        for band in range(scale.intervals):
            r, g, b = scale.band_rgb(band)
            colours.Append(Quantity_Color(r, g, b, Quantity_TOC_sRGB))
        ais.SetColors(colours)
        ais.SetLabelType(Aspect_TOCSD_USER)
        ais.SetLabelAtBorder(True)
        ais.SetLabelPosition(Aspect_TOCSP_RIGHT)
        ais.SetTitlePosition(Aspect_TOCSP_LEFT)
        ais.SetTitle(TCollection_ExtendedString(scale.heading, True))
        text = Prs3d_TextAspect()
        text.Aspect().SetFont(self.FONT)
        text.SetColor(self._colour(self.TEXT_COLOUR))
        ais.Attributes().SetTextAspect(text)
        ais.SetColor(self._colour(self.TEXT_COLOUR))  # the colour scale draws its text in this
        self.scale = scale
        self.layout(view_height, redisplay=False)
        self._ctx.Display(ais, False)
        self._ctx.Deactivate(ais)
        self._ctx.Redisplay(ais, False)

    def hide(self) -> None:
        if self._ais is not None:
            self._ctx.Erase(self._ais, False)
        self.scale = None

    def geometry(self, view_height: int) -> tuple[int, int, int, int]:
        """``(band, bar height, total height, text height)`` in px for a view this high."""
        d = self.dpr
        n = self.scale.intervals if self.scale is not None else 10
        text = round(self.TEXT * d)
        header = 2 * text + round(8 * d)
        room = max(view_height * self.HEIGHT_FRACTION - header, 1.0)
        band = round(min(max(room / n, self.BAND_MIN * d), self.BAND_MAX * d))
        bar = band * n
        return band, bar, bar + header, text

    def visible_labels(self, band: int, text: int) -> list[str]:
        """The scale's labels, every second (or third) one left blank when the bands are too
        short for a label each; the Min and Max ends always stay."""
        labels = self.scale.labels() if self.scale is not None else []
        step = 1 if band >= text + 3 else (2 if 2 * band >= text + 3 else 3)
        n = len(labels) - 1
        return [
            t if k in (0, n) or k % step == 0 and n - k >= step else ""
            for k, t in enumerate(labels)
        ]

    def layout(self, view_height: int, *, redisplay: bool = True) -> None:
        """Size for a view ``view_height`` pixels high (also after every resize)."""
        if self._ais is None or self.scale is None:
            return
        from OCC.Core.Aspect import Aspect_TOTP_LEFT_UPPER
        from OCC.Core.Graphic3d import Graphic3d_TMF_2d, Graphic3d_TransformPers, Graphic3d_Vec2i
        from OCC.Core.TCollection import TCollection_ExtendedString
        from OCC.Core.TColStd import TColStd_SequenceOfExtendedString

        d = self.dpr
        band, _bar, total, text = self.geometry(view_height)
        margin = round(self.MARGIN * d)
        labels = TColStd_SequenceOfExtendedString()
        for t in self.visible_labels(band, text):
            labels.Append(TCollection_ExtendedString(t, True))
        self._ais.SetLabels(labels)
        self._ais.SetTextHeight(text)
        self._ais.SetBreadth(round(self.BREADTH * d))
        self._ais.SetSize(round(260 * d), total)
        self._ais.SetTransformPersistence(
            Graphic3d_TransformPers(
                Graphic3d_TMF_2d, Aspect_TOTP_LEFT_UPPER, Graphic3d_Vec2i(margin, margin + total)
            )
        )
        if redisplay and self.shown:
            self._ctx.Redisplay(self._ais, False)


__all__ = ["INTERVALS", "MIN_RANGE_MM", "ContourScale", "LegendOverlay"]
