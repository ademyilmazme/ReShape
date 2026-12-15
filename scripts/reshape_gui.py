"""Launcher: ``python scripts/reshape_gui.py`` without installing the package."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reshape_gui.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
