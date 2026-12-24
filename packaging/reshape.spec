# PyInstaller specification of the Windows build (packaging/build.ps1 runs it).
# Two executables in one folder: ReShape.exe (windowed GUI) and reshape-cli.exe (console: the
# command line, ``adapters``, ``gui``, ``--self-test``). The Conda environment provides
# Python, OpenCascade (pythonocc-core), NumPy, SciPy, trimesh, rtree and PySide6.
# ruff: noqa
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).parent
SRC = ROOT / "src"
BUILD = ROOT / "build"

hidden = (
    collect_submodules("reshape")
    + collect_submodules("reshape_gui")
    + collect_submodules("reshape_adapters")
    + collect_submodules("OCC.Display")
    + ["selftest", "rtree", "trimesh", "scipy.spatial", "scipy.sparse.linalg"]
)
datas = [(str(BUILD / "samples"), "samples")]
datas += collect_data_files("trimesh")
# read as text and handed to Siemens NX, which runs it in its own Python
datas += collect_data_files("reshape_adapters.nx_journal", include_py_files=True)
binaries = collect_dynamic_libs("rtree")

UNUSED_QT = ("QtWebEngineCore", "QtWebEngineWidgets", "QtWebEngineQuick", "QtWebChannel",
             "Qt3DCore", "Qt3DRender", "Qt3DExtras", "QtQuick", "QtQuick3D", "QtQml",
             "QtMultimedia", "QtCharts", "QtDataVisualization", "QtGraphs", "QtPdf",
             "QtSql", "QtTest", "QtBluetooth", "QtNfc", "QtPositioning", "QtLocation",
             "QtSensors", "QtSerialPort", "QtRemoteObjects", "QtScxml", "QtSpatialAudio",
             "QtTextToSpeech", "QtVirtualKeyboard", "QtDesigner", "QtHelp", "QtUiTools")
# MKL cluster and MPI libraries: not used by NumPy or SciPy on one machine
UNUSED_DLL = ("mkl_blacs", "mkl_scalapack", "mkl_cdft", "impi", "msmpi")


def _prune(binaries):
    return [b for b in binaries if not os.path.basename(b[0]).lower().startswith(UNUSED_DLL)]


common = dict(
    pathex=[str(SRC), str(ROOT / "packaging")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "PyQt5", "PyQt6", "wx",
              "setuptools", "pkg_resources", "_distutils_hack"]
    + [f"PySide6.{m}" for m in UNUSED_QT],
    noarchive=False,
)
gui = Analysis([str(ROOT / "packaging" / "gui_entry.py")], **common)
cli = Analysis([str(ROOT / "packaging" / "cli_entry.py")], **common)
gui.binaries, cli.binaries = _prune(gui.binaries), _prune(cli.binaries)

icon = str(BUILD / "reshape.ico") if (BUILD / "reshape.ico").exists() else None
gui_exe = EXE(PYZ(gui.pure), gui.scripts, [], exclude_binaries=True, name="ReShape",
              console=False, icon=icon, upx=False)
cli_exe = EXE(PYZ(cli.pure), cli.scripts, [], exclude_binaries=True, name="reshape-cli",
              console=True, icon=icon, upx=False)
coll = COLLECT(gui_exe, gui.binaries, gui.datas, cli_exe, cli.binaries, cli.datas,
               strip=False, upx=False, name="ReShape")
