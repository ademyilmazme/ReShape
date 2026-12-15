"""Readers and subset builders for the local benchmark datasets (read-only sources)."""

from __future__ import annotations

from rsbench.manifest import DATASETS_ROOT

ABC_DIR = DATASETS_ROOT / "ABC"
FUSION_DIR = DATASETS_ROOT / "Fusion360"
SIMJEB_DIR = DATASETS_ROOT / "SimJEB"
FIT4CAD_DIR = DATASETS_ROOT / "Fit4CAD" / "export_abe2693"
THINGI_DIR = DATASETS_ROOT / "Thingi10K"

__all__ = ["ABC_DIR", "FIT4CAD_DIR", "FUSION_DIR", "SIMJEB_DIR", "THINGI_DIR"]
