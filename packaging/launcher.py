"""Entry points of the Windows executables (``packaging/reshape.spec``).

- ``ReShape.exe`` (windowed): the desktop GUI.
- ``reshape-cli.exe`` (console): the command line, plus ``reshape-cli.exe adapters nx|catia ...``
  (``reshape_adapters``), ``reshape-cli.exe gui`` and ``reshape-cli.exe --self-test FOLDER``.

Both call ``multiprocessing.freeze_support()`` first: every ReShape job runs in a spawned worker
process, which is this executable started again; that process must run the worker and return.
A windowed program has no standard streams: they go to ``os.devnull``; warnings, errors and an
unhandled exception go to ``%LOCALAPPDATA%\\ReShape\\logs\\reshape.log``, a native crash to
``crash.log`` there.
"""

from __future__ import annotations

import multiprocessing
import os
import sys


def _user_folder() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), "AppData", "Local"
    )
    folder = os.path.join(base, "ReShape")
    os.makedirs(folder, exist_ok=True)
    return folder


def _quiet_streams() -> None:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - process lifetime
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115


def _logging() -> None:
    import faulthandler
    import logging
    from logging.handlers import RotatingFileHandler

    logs = os.path.join(_user_folder(), "logs")
    os.makedirs(logs, exist_ok=True)
    handler = RotatingFileHandler(
        os.path.join(logs, "reshape.log"), maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    logging.captureWarnings(True)
    crash = open(os.path.join(logs, "crash.log"), "a", encoding="utf-8")  # noqa: SIM115
    faulthandler.enable(crash)

    def hook(kind, value, tb) -> None:
        logging.getLogger("reshape").critical("unhandled exception", exc_info=(kind, value, tb))

    sys.excepthook = hook


def gui_main() -> int:
    multiprocessing.freeze_support()
    _quiet_streams()
    _logging()
    from reshape_gui.app import main

    return int(main(sys.argv) or 0)


def cli_main() -> int:
    multiprocessing.freeze_support()
    args = sys.argv[1:]
    if args[:1] == ["adapters"]:
        from reshape_adapters.__main__ import main as adapters

        return int(adapters(args[1:]) or 0)
    if args[:1] == ["gui"]:
        from reshape_gui.app import main as gui

        return int(gui([sys.argv[0], *args[1:]]) or 0)
    if args[:1] == ["--self-test"]:
        from selftest import run

        return run(args[1] if len(args) > 1 else os.path.join(_user_folder(), "selftest"))
    from reshape.cli import main

    return int(main(args) or 0)


if __name__ == "__main__":
    raise SystemExit(cli_main())
