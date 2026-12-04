"""Module entrypoint: launches the desktop GUI by default or runs the CLI."""

from __future__ import annotations

import sys
from pathlib import Path

from .cli import main
from .run_log import get_run_log
from .workfile import is_work_file


def _entrypoint() -> None:
    run_log = get_run_log()
    run_log.install_exception_hooks()

    if len(sys.argv) <= 1:
        from .gui.app import launch_gui

        launch_gui()
        return

    # Support opening a .work or .ork file directly (e.g. Windows double-click / drag-and-drop).
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        candidate = Path(sys.argv[1])
        if candidate.exists() and (is_work_file(candidate) or candidate.suffix.lower() == ".ork"):
            from .gui.app import launch_gui

            if is_work_file(candidate):
                launch_gui(initial_work=candidate)
            else:
                launch_gui(initial_ork=candidate)
            return

    main()


if __name__ == "__main__":
    _entrypoint()
