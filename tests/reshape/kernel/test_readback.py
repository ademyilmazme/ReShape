"""What a shape holds after storing is compared with what was asked for, not with itself."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.Geom import Geom_BSplineCurve, Geom_BSplineSurface
from OCC.Core.Geom2d import Geom2d_Curve
from OCC.Core.gp import gp_Pnt, gp_Vec2d

import reshape.kernel.realize as realize_module
from reshape.core.errors import KernelError
from reshape.geometry.bspline import clamp_and_elevate, refine_to_spans
from reshape.kernel import ShapeHandle, vertex_positions
from reshape.kernel.convert import edge_curves, nurbs_convert
from reshape.kernel.realize import curve_to_geom, realize, working_copy


def _network(shape) -> tuple:
    """The arguments of ``realize`` for a solid that stays as it is; its faces get poles and knots
    inside, as a morph gives them."""
    model = nurbs_convert(ShapeHandle.from_shape(shape, "solid"))
    patches = tuple(refine_to_spans(clamp_and_elevate(p, 3), 4, 4) for p in model.patches)
    curves = {e: curve_to_geom(c.curve) for e, c in edge_curves(model).items() if c.curve}
    work = working_copy(model, patches, lambda e, a, b: np.linspace(a, b, 33))
    return work, patches, {}, vertex_positions(model.handle), curves, 1e-5


def _surface_pole(surface) -> None:
    s = Geom_BSplineSurface.DownCast(surface)
    p = s.Pole(3, 3)  # neither a corner nor the middle one
    s.SetPole(3, 3, gp_Pnt(p.X() + 0.01, p.Y() + 0.01, p.Z() + 0.01))


def _surface_knot(surface) -> None:
    s = Geom_BSplineSurface.DownCast(surface)
    s.SetUKnot(3, 0.9 * s.UKnot(3) + 0.1 * s.UKnot(4))


def _curve_pole(curve) -> None:
    c = Geom_BSplineCurve.DownCast(curve)
    p = c.Pole(2)
    c.SetPole(2, gp_Pnt(p.X() + 0.01, p.Y() + 0.01, p.Z() + 0.01))


def _pcurve_place(curve) -> None:
    Geom2d_Curve.DownCast(curve).Translate(gp_Vec2d(0.01, 0.01))


def _builder(call: str, n_args: int, arg: int, alter):
    """A ``BRep_Builder`` whose first ``call`` with ``n_args`` arguments alters the one at ``arg``
    in place and stores it: the caller's own object changes with it."""
    done = []

    def method(self, *args):
        if len(args) == n_args and not done:
            done.append(call)
            alter(args[arg])
        getattr(BRep_Builder, call)(self, *args)

    return type("Altering", (BRep_Builder,), {call: method})


@pytest.mark.parametrize(
    ("call", "n_args", "alter", "name"),
    [
        pytest.param("UpdateFace", 4, _surface_pole, "ref:F1", id="surface pole"),
        pytest.param("UpdateFace", 4, _surface_knot, "ref:F1", id="surface knot"),
        pytest.param("UpdateEdge", 4, _curve_pole, "ref:E1", id="edge curve"),
        pytest.param("UpdateEdge", 5, _pcurve_place, "ref:E1/ref:F1", id="pcurve"),
    ],
)
def test_one_thing_altered_while_it_is_stored_is_named(monkeypatch, call, n_args, alter, name):
    """A pole or a pcurve 0.01 off, or a knot by a tenth of its span: nothing was noticed, because
    the stored object was compared with itself and the pcurves were not read."""
    args = _network(BRepPrimAPI_MakeBox(20.0, 16.0, 10.0).Shape())
    monkeypatch.setattr(realize_module, "BRep_Builder", _builder(call, n_args, 1, alter))
    with pytest.raises(KernelError, match=f"changed the geometry of 1 entities .*: {name}$"):
        realize(*args)


@pytest.mark.parametrize("side", [1, 2])
def test_both_pcurves_of_a_seam_are_read_back(monkeypatch, side):
    rod = BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape()
    assert realize(*_network(rod))[-1]["changed"] == 0
    args = _network(rod)
    monkeypatch.setattr(realize_module, "BRep_Builder", _builder("UpdateEdge", 6, side,
                                                                 _pcurve_place))  # fmt: skip
    with pytest.raises(KernelError, match="changed the geometry of 1 entities .*: ref:E2/ref:F1$"):
        realize(*args)
