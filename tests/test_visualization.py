"""PySide6 and native OpenCascade visualization (OpenGL V3d/AIS) smoke tests."""

import os
import sys

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

# A pixel counts as changed when any channel moves by more than this.
PIXEL_DELTA = 8
# With FitAll the part covers a large share of the frame.
MIN_CHANGED_FRACTION = 0.05


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app
    app.processEvents()


@pytest.fixture(scope="module")
def qt_display():
    """pythonocc's Qt viewer module bound to PySide6 (backend must load first)."""
    from OCC.Display import backend

    assert backend.load_backend("pyside6") == backend.PYSIDE6
    from OCC.Display import qtDisplay

    return qtDisplay


def capture(display, path) -> np.ndarray:
    """Dump the current OCCT view to an image file and read it back as RGB."""
    display.View.Redraw()
    assert display.View.Dump(str(path)), f"V3d_View::Dump failed for {path}"
    image = QtGui.QImage(str(path))
    assert not image.isNull(), f"Qt could not read {path}"
    image = image.convertToFormat(QtGui.QImage.Format.Format_RGB888)
    w, h, stride = image.width(), image.height(), image.bytesPerLine()
    raw = np.frombuffer(image.constBits(), dtype=np.uint8, count=stride * h)
    return raw.reshape(h, stride)[:, : 3 * w].reshape(h, w, 3).copy()


def changed_fraction(before: np.ndarray, after: np.ndarray) -> float:
    assert before.shape == after.shape
    diff = np.abs(before.astype(np.int16) - after.astype(np.int16)).max(axis=2)
    return float((diff > PIXEL_DELTA).mean())


def test_qapplication_init(qapp):
    import PySide6

    assert QtWidgets.QApplication.instance() is qapp
    assert qapp.platformName()
    major_minor = ".".join(PySide6.__version__.split(".")[:2])
    assert QtCore.qVersion().startswith(major_minor)

    widget = QtWidgets.QWidget()
    widget.resize(64, 64)
    assert widget.width() == 64
    widget.deleteLater()
    qapp.processEvents()


def test_pythonocc_display_modules(qt_display):
    from OCC.Display import OCCViewer, backend

    assert backend.get_loaded_backend() == backend.PYSIDE6
    qt_core, _, qt_widgets, _ = backend.get_qt_modules()
    assert qt_core.__name__.startswith("PySide6")
    assert issubclass(qt_display.qtViewer3d, qt_widgets.QWidget)
    assert issubclass(qt_display.qtViewer3d, QtWidgets.QWidget)
    assert hasattr(OCCViewer, "Viewer3d")
    assert hasattr(OCCViewer, "OffscreenRenderer")


def test_offscreen_native_rendering(make_part, tmp_path):
    """OCCT renders into its own offscreen OpenGL window, no Qt involved."""
    from OCC.Display.OCCViewer import OffscreenRenderer

    renderer = OffscreenRenderer(screen_size=(320, 240))
    assert renderer.IsOffscreen()
    assert renderer.View.Window().IsVirtual()
    empty = capture(renderer, tmp_path / "offscreen_empty.png")
    # On Windows the hidden window's frame is added to the requested size
    # (320x240 dumps as 336x279), so only a lower bound is portable.
    assert empty.shape[0] >= 240
    assert empty.shape[1] >= 320

    renderer.DisplayShape(
        make_part(),
        update=True,
        dump_image=True,
        dump_image_path=str(tmp_path),
        dump_image_filename="offscreen_part.png",
    )
    renderer.FitAll()
    rendered = capture(renderer, tmp_path / "offscreen_part_fit.png")
    assert (tmp_path / "offscreen_part.png").is_file()
    assert changed_fraction(empty, rendered) > MIN_CHANGED_FRACTION


@pytest.mark.gui
def test_native_viewer_in_pyside6_widget(qapp, qt_display, make_part, tmp_path):
    """OCCT's OpenGL view embedded in a native PySide6 window, rendered and captured."""
    if qapp.platformName() in {"offscreen", "minimal"}:
        pytest.skip(f"Qt platform '{qapp.platformName()}' has no native windows for OpenGL")
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        pytest.skip("no display server")

    from PySide6 import QtTest

    viewer = qt_display.qtViewer3d()
    try:
        viewer.resize(480, 360)
        viewer.show()
        assert QtTest.QTest.qWaitForWindowExposed(viewer, 5000)
        if not viewer._inited:  # paintEvent normally initialises the driver
            viewer.InitDriver()
        qapp.processEvents()

        display = viewer.display
        assert not display.IsOffscreen()
        # The V3d view must live in this widget's native window. Aspect_Window's
        # NativeHandle() is not wrapped by pythonocc, so check what is: the handle
        # pythonocc passed to OCCT, and the OCCT window's state and pixel size.
        assert display._window_handle == int(viewer.winId())
        window = display.View.Window()
        assert window.IsMapped()
        assert not window.IsVirtual()
        ratio = viewer.devicePixelRatio()
        size = window.Dimensions()  # Graphic3d_Vec2i
        assert (size.x(), size.y()) == (round(480 * ratio), round(360 * ratio))

        empty = capture(display, tmp_path / "qt_empty.png")
        display.DisplayShape(make_part(), update=True)
        display.FitAll()
        qapp.processEvents()
        rendered = capture(display, tmp_path / "qt_part.png")

        assert rendered.shape[:2] == empty.shape[:2]
        assert changed_fraction(empty, rendered) > MIN_CHANGED_FRACTION
    finally:
        viewer.close()
        viewer.deleteLater()
        qapp.processEvents()
