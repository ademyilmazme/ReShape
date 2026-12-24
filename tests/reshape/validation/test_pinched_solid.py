"""S2 and a vertex where separate corners of a solid touch: inherited, or added by the morph."""

from __future__ import annotations

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt

from reshape.core.issues import Severity
from reshape.kernel import ShapeHandle, vertex_positions
from reshape.validation import evaluate_strict


def _box(lo, hi):
    return BRepPrimAPI_MakeBox(gp_Pnt(*lo), gp_Pnt(*hi)).Shape()


def _two_pockets(corner: float, end: float = 16.0) -> ShapeHandle:
    """A block with a pocket from above that ends in the corner (10, 10, 5) and one from below
    between the corners (``corner``, ``corner``, 5) and (``end``, ``end``, 5). Every edge has two
    faces."""
    upper = BRepAlgoAPI_Cut(_box((0, 0, 0), (20, 20, 10)), _box((4, 4, 5), (10, 10, 12)))
    both = BRepAlgoAPI_Cut(upper.Shape(), _box((corner, corner, -2), (end, end, 5)))
    return ShapeHandle.from_shape(both.Shape(), "pockets")


def _s2(result: ShapeHandle, reference: ShapeHandle, **kw):
    (criterion,) = evaluate_strict(result, reference, criteria=("S2",), **kw).criteria
    return criterion


@pytest.fixture(scope="module")
def touching() -> ShapeHandle:
    return _two_pockets(10.0)


def test_a_corner_that_touches_in_the_reference_too_is_a_warning(touching):
    """It passed without a word, though the delivered solid is no 2-manifold there."""
    s2 = _s2(touching, touching)
    assert s2.passed
    assert [(i.code, i.severity) for i in s2.issues] == [
        ("REFERENCE.PINCHED_VERTEX", Severity.WARNING)
    ]
    (name,) = s2.issues[0].entities
    at = vertex_positions(touching)[touching.index.vertices.index(name)]
    assert at == pytest.approx((10.0, 10.0, 5.0))


def test_a_corner_that_touches_in_the_result_only_fails(touching):
    """It passed as well. The same block with its pockets 1 mm apart has nothing to report."""
    apart = _two_pockets(11.0)
    assert _s2(apart, apart).issues == ()
    s2 = _s2(touching, apart)
    assert not s2.passed
    assert [(i.code, i.severity) for i in s2.issues] == [("VALIDATION.NOT_CLOSED", Severity.ERROR)]
    assert len(s2.issues[0].entities) == 1


def test_another_corner_that_touches_is_not_the_one_of_the_reference(touching):
    """As many as in the reference passed, whichever they were."""
    elsewhere = _two_pockets(1.0, 4.0)  # it touches the other end of the upper pocket
    assert len(elsewhere.index.vertices) == len(touching.index.vertices)
    ((here,), (there,)) = (_s2(h, h).issues[0].entities for h in (touching, elsewhere))
    assert here != there
    s2 = _s2(elsewhere, touching)
    assert not s2.passed
    assert s2.issues[0].entities == (there,)
    # a shape read again may be numbered anew: only their number can be compared then
    assert _s2(elsewhere, touching, ordered_topology=False).passed
