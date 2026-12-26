"""Sketches for tests: a plate with one rounded corner and one freeform side."""

import math

from reshape.native.records import Curve, Dimension, Relation, Sketch

FRAME = {"origin": [0.0, 0.0, 5.0], "normal": [0.0, 0.0, 1.0], "x_dir": [1.0, 0.0, 0.0]}
S, E, ALL = "StartVertex", "EndVertex", "NotSet"


def line(key, a, b):
    return Curve(key, "line", {"start": list(map(float, a)), "end": list(map(float, b))})


def relation(kind, *of):
    return Relation(kind, tuple((a, b, 0) for a, b in of))


def dimension(kind, number, *of, state="Driving"):
    return Dimension(kind, number, state, tuple((a, b, 0.0) for a, b in of))


def plate(**changed):
    """40 x 20, its corner at the origin of the sketch, its width and the radius dimensioned."""
    curves = (
        line("a", (0, 0), (40, 0)), line("b", (40, 0), (40, 15)),
        Curve("c", "arc", {"center": [35.0, 15.0], "radius": 5.0, "first": 0.0,
                           "last": 0.5 * math.pi, "x_axis": [1.0, 0.0], "y_axis": [0.0, 1.0]}),
        line("d", (35, 20), (0, 20)),
        Curve("s", "spline", {"poles": [[0.0, 20.0], [-2.0, 14.0], [-3.0, 9.0], [-2.0, 4.0],
                                        [0.0, 0.0]], "degree": 3}),
    )  # fmt: skip
    chain = zip("abcds", "bcdsa", strict=True)
    relations = (
        *(relation("Coincident", (p, E), (q, S)) for p, q in chain),
        relation("Horizontal", ("a", ALL)), relation("Vertical", ("b", ALL)),
        relation("Horizontal", ("d", ALL)), relation("Tangent", ("b", ALL), ("c", ALL)),
        relation("Tangent", ("c", ALL), ("d", ALL)),
        relation("PointOnCurve", ("a", S), ("U", ALL)),
        relation("PointOnCurve", ("a", S), ("V", ALL)),
    )  # fmt: skip
    dimensions = (dimension("ParallelDim", "W", ("a", ALL)),
                  dimension("RadiusDim", "R", ("c", ALL)))  # fmt: skip
    row = {"key": "S1", "name": "PLATE", "feature": "F0", "frame": FRAME, "curves": curves,
           "relations": relations, "dimensions": dimensions, "axes": {"U": "u", "V": "v"}}
    return Sketch(**{**row, **changed})
