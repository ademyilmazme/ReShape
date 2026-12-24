"""What counts as a fold of a corrected face: a strip turned over, but no pole (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bspline import Patch
from reshape.surfnet import Data, Status, Trace, conform

T = np.linspace(0, 1, 65)
MIDPOINTS = np.arange(65) % 2 == 1  # only looked at, as between the samples of an edge
W2 = np.array([1.0, np.sqrt(0.5), 1.0])  # weights of a quarter circle
NO_DATA = Data(np.zeros((0, 2)), np.zeros((0, 3)), 0.05)
SEEDS = range(12)

# profiles (r, z) and their weights: the last point lies on the axis
SPHERE = [(5.0, 0.0), (5.0, 5.0), (0.0, 5.0)], W2
CONE = [(6.0, 0.0), (0.0, 10.0)], np.ones(2)
pointed = pytest.mark.parametrize("profile", [SPHERE, CONE], ids=["sphere", "cone"])


def _pointed(profile, lift: float, seed: int):
    """A quarter turn of ``profile`` about z somewhere in space, its prediction (moved as a rigid
    body by about 0.5 mm), the traces of its four sides with the circle lifted by up to ``lift``
    mm, and nodes that agree with the prediction."""
    rng = np.random.default_rng(seed)
    (r, z), w = np.array(profile[0]).T, profile[1]
    circle = np.array([(1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    P = np.stack([circle[:, :1] * r, circle[:, 1:] * r, np.tile(z, (3, 1))], axis=-1)
    q = len(r) - 1
    ref = Patch(P + rng.uniform(-200, 200, 3), np.outer(W2, w), np.repeat([0.0, 1.0], 3),
                np.repeat([0.0, 1.0], q + 1), 2, q)  # fmt: skip
    turn = np.cross(rng.normal(0, 0.002, 3), P - P.mean(axis=(0, 1)))
    predicted = ref.with_poles(ref.poles + rng.normal(0, 0.5, 3) + turn)
    sides = [np.c_[T, 0 * T], np.c_[0 * T, T], np.c_[0 * T + 1, T]]
    traces = [Trace(e, uv, predicted.evaluate(*uv.T), np.full(65, 0.0125), MIDPOINTS)
              for e, uv in enumerate(sides)]  # fmt: skip
    traces[0].target[:, 2] += lift * np.sin(np.pi * T)
    tip = np.c_[np.linspace(0, 1, 17), np.ones(17)]
    traces.append(Trace(3, tip, predicted.evaluate(*tip.T), np.full(17, 1e-3), np.zeros(17, bool)))
    g = np.linspace(0.1, 0.9, 7)
    uv = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    return ref, predicted, traces, Data(uv, np.zeros((49, 3)), 0.05)


@pointed
def test_a_collapsed_side_is_no_fold(profile):
    """An edge moved by 0.03 mm (2.4 budgets). On the collapsed side one derivative is rounding
    noise (3e-14 beside 7 mm), and normals made of it turned by 90 to 180 degrees: 5 of 12 spheres
    and 9 of 12 cones were refused as folded. No normal turns by more than 0.2 degrees."""
    done = [conform(*_pointed(profile, 0.03, seed)) for seed in SEEDS]
    assert [str(c.status) for c in done] == ["corrected"] * 12
    assert max(c.info["turn_after_deg"] for c in done) < 5.0


@pointed
def test_a_face_with_a_collapsed_side_that_meets_its_edges_stays_as_predicted(profile):
    """The same noise called all 24 predictions folded: faces with nothing to correct were solved
    again, and 2 of 12 spheres and 8 of 12 cones refused."""
    cases = [_pointed(profile, 0.0, seed) for seed in SEEDS]
    done = [conform(*case) for case in cases]
    assert [str(c.status) for c in done] == ["within"] * 12
    assert all(c.solved is case[1] for c, case in zip(done, cases, strict=True))


def _strip(width: float) -> Patch:
    """A flat strip of 20 mm x ``width`` with 4 x 4 poles."""
    x = np.linspace(0, 1, 4)
    P = np.stack([*np.meshgrid(20 * x, width * x, indexing="ij"), np.zeros((4, 4))], axis=-1)
    return Patch(P, np.ones((4, 4)), np.repeat([0.0, 1.0], 4), np.repeat([0.0, 1.0], 4), 3, 3)


def _squeezed(strip: Patch, by: float, eps: float) -> list[Trace]:
    """The two long sides of a strip, each asked to move by ``by`` mm towards the other."""
    out = []
    for e, (v, step) in enumerate(((0.0, by), (1.0, -by))):
        uv = np.c_[T, 0 * T + v]
        target = strip.evaluate(*uv.T) + [0.0, step, 0.0]
        out.append(Trace(e, uv, target, np.full(65, eps), MIDPOINTS))
    return out


@pytest.mark.parametrize(("width", "by"), [(0.004, 0.004), (0.02, 0.015), (0.05, 0.04)])
def test_a_strip_whose_sides_cross_is_refused(width, by):
    """Every edge is met with the whole strip turned over (0.02 mm wide, sides crossing by 0.01 mm:
    3.75 -> 0.80 budgets). Compared with their own median, normals that are all reversed have no
    turn at all: the strip was 'corrected' and delivered with 100 % of its normals reversed."""
    strip = _strip(width)
    c = conform(strip, strip, _squeezed(strip, by, 0.2 * width), NO_DATA)
    assert c.status == Status.FOLD
    assert c.solved is strip


def test_nodes_on_the_sides_of_a_strip_do_not_hide_that_it_is_turned_over():
    """Nodes on both sides, as a mesh has them, did not change that: 3.75 -> 0.79 budgets."""
    strip = _strip(0.02)
    uv = np.vstack([np.c_[T[::8], 0 * T[::8]], np.c_[T[::8], 0 * T[::8] + 1]])
    c = conform(strip, strip, _squeezed(strip, 0.015, 0.004), Data(uv, np.zeros((18, 3)), 0.05))
    assert c.status == Status.FOLD
    assert c.solved is strip


def test_a_strip_that_only_gets_narrower_is_corrected():
    """0.05 mm wide, 0.02 mm after the correction: nothing is turned over."""
    strip = _strip(0.05)
    c = conform(strip, strip, _squeezed(strip, 0.015, 1e-3), NO_DATA)
    assert c.status == Status.CORRECTED
    width = np.linalg.norm(c.solved.evaluate(T, 0 * T) - c.solved.evaluate(T, 0 * T + 1), axis=1)
    assert width.min() > 0.015
