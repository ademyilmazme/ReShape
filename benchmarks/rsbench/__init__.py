"""ReShape benchmark and validation framework (Phase 2 research tooling).

Not production reconstruction code. Sub-packages:

- ``tolerances``: configurable tolerance targets and achievability floors
- ``types``: ground-truth data contracts
- ``occ_utils``: exact OpenCascade queries, tessellation with face labels, I/O
- ``manifest``: paths, checksums, deterministic splits, JSON manifests
- ``synth``: synthetic CAD benchmark generator
- ``deform``: mathematical deformation fields, Mode 2/3 inputs, nodal data I/O
- ``metrics``: validation metrics and benchmark reports
- ``datasets``: audits and deterministic subsets of public datasets
"""

__version__ = "0.1.0"
