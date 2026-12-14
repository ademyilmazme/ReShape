"""Shared fixtures: programmatically generated reference geometry.

The reference part is a 40 x 30 x 20 box with a radius-5 through-hole along Z.
It has planar and cylindrical faces and genus 1, and its volume and surface
area have closed-form values, so every downstream check can be compared
against an exact answer instead of a stored file.
"""

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest


def pytest_configure(config):
    """Refuse to run in an un-activated Conda environment on Windows.

    Without activation, DLLs that native libraries load at runtime (MKL, TBB, ...)
    are searched on the system PATH, where another Conda installation's older
    copies can be found first and crash the interpreter with 0xc06d007f.
    """
    if sys.platform != "win32":
        return
    env_bin = os.path.normcase(os.path.abspath(Path(sys.prefix, "Library", "bin")))
    on_path = {
        os.path.normcase(os.path.abspath(p))
        for p in os.environ.get("PATH", "").split(os.pathsep)
        if p
    }
    if env_bin not in on_path:
        pytest.exit(
            f"Conda environment {sys.prefix} is not activated. "
            "Run 'conda activate ./.venv' first, or use 'conda run -p ./.venv python -m pytest'.",
            returncode=4,
        )


@dataclass(frozen=True)
class Reference:
    lx: float = 40.0
    ly: float = 30.0
    lz: float = 20.0
    hole_radius: float = 5.0

    @property
    def hole_center_xy(self) -> tuple[float, float]:
        return self.lx / 2, self.ly / 2

    @property
    def volume(self) -> float:
        return self.lx * self.ly * self.lz - math.pi * self.hole_radius**2 * self.lz

    @property
    def curved_area(self) -> float:
        """Area of the cylindrical hole wall (the only non-planar face)."""
        return 2 * math.pi * self.hole_radius * self.lz

    @property
    def area(self) -> float:
        box = 2 * (self.lx * self.ly + self.lx * self.lz + self.ly * self.lz)
        return box - 2 * math.pi * self.hole_radius**2 + self.curved_area


@pytest.fixture(scope="session")
def reference() -> Reference:
    return Reference()


@pytest.fixture(scope="session")
def make_part(reference):
    """Factory returning a fresh, untessellated box-with-hole solid per call."""
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

    def build():
        ref = reference
        box = BRepPrimAPI_MakeBox(ref.lx, ref.ly, ref.lz).Shape()
        # Tool cylinder overshoots both caps so the cut is a clean through-hole.
        cx, cy = ref.hole_center_xy
        axis = gp_Ax2(gp_Pnt(cx, cy, -1.0), gp_Dir(0.0, 0.0, 1.0))
        tool = BRepPrimAPI_MakeCylinder(axis, ref.hole_radius, ref.lz + 2.0).Shape()

        cut = BRepAlgoAPI_Cut(box, tool)
        assert cut.IsDone(), "boolean cut did not complete"
        assert not cut.HasErrors(), "boolean cut reported errors"
        return cut.Shape()

    return build
