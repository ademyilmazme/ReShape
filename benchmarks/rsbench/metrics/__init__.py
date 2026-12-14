"""Reusable validation framework for ReShape benchmarks.

Inputs are OpenCascade shapes, ``MeshGT`` objects or ``(n, 3)`` arrays; outputs are
plain dataclasses with ``to_dict()`` and JSON-serialisable values. Units: millimetres.

Modules: ``sampling``, ``distance``, ``displacement``, ``brep``, ``continuity``,
``segmentation``, ``features``, ``perf``, ``report``. Import them as submodules.
"""

from . import (  # noqa: F401
    brep,
    continuity,
    displacement,
    distance,
    features,
    perf,
    report,
    sampling,
    segmentation,
)
