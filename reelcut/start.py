"""Where Reelcut starts (Reelcut.exe through Reelcut.py, or `python -m reelcut`).

First what must work even in a version that is broken: only one Reelcut at a time, and the update
step (an update being installed; going back to the version before when this one doesn't start). This
part needs nothing but Python itself. Only then is the rest loaded: when that fails, it counts as a
start that failed, and after the second one the version before is put back (see update.py).
"""
from __future__ import annotations

import logging
import os
import sys

from . import paths, update, win
from .version import VERSION

log = logging.getLogger(__name__)


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(paths.logs_dir() / "reelcut.log", encoding="utf-8")])

    def hook(kind, value, tb):
        log.error("unexpected problem", exc_info=(kind, value, tb))
        sys.__excepthook__(kind, value, tb)
    sys.excepthook = hook


def main() -> int:
    if sys.argv[1:2] == ["--self-check"]:
        from . import selfcheck                # Reelcut.exe --self-check REPORT [CLIP]: see selfcheck.py
        return selfcheck.main(sys.argv[2:])
    if sys.argv[1:2] == ["--can-start"]:
        return can_start()
    setup_logging()
    if sys.platform == "win32":
        # Its own taskbar button and icon, also when started from Python rather than Reelcut.exe.
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Reelcut")
    one = win.OnlyOne(paths.data_dir())
    first = one.first()
    if not first:
        log.info("another Reelcut is open: %s", "it shows its window" if first is False else "it does not answer")
        if first is None:
            win.say("Reelcut is already open, but its window doesn't answer. It may just be busy: wait a moment and "
                    "look for it on the taskbar.\n\nIf it stays stuck, end “Reelcut” in the Task Manager and "
                    "start it again.")
        return 0
    if _updates_first(one):
        return 0
    try:
        from . import app
        return app.main(one)
    except Exception as ex:                    # something in this version is broken or missing
        log.exception("Reelcut could not start")
        if not _go_back():
            again = ("\n\nTry once more. If it fails again, the version before is put back."
                     if update.can_go_back() else "")
            _give_way(one)
            win.say(f"Reelcut could not start:\n{type(ex).__name__}: {ex}{again}\n\nMore details are in the log file:\n"
                    f"{paths.logs_dir() / 'reelcut.log'}")
        return 1


def can_start() -> int:
    """`Reelcut.exe --can-start`: 0 when everything this version is made of can be loaded. No window, and
    nothing is changed. The update script asks this of a version it has just installed."""
    try:
        from . import app
        app.QApplication(sys.argv[:1])         # (Qt looks for its own parts only now)
        return 0
    except Exception:
        setup_logging()
        log.exception("this version can't be loaded")
        return 1


def _give_way(one) -> None:
    """While this Reelcut only shows a message, the next one started takes its place."""
    one.listen(lambda: os._exit(0))


def _updates_first(one) -> bool:
    """True when Reelcut should close again straight away, because an update is being installed (it opens by
    itself afterwards) or because this version failed to start twice and the version before is being put
    back. Only in a copy installed by the setup program."""
    if not update.wanted():
        return False
    try:
        being = update.installing()
        if being:
            update.open_afterwards()
            _give_way(one)
            win.say(f"Reelcut {being} is being installed.\n\nIt opens by itself when that is done, in a minute or two.")
            return True
        if _go_back():
            return True
        update.after_start()
        update.note_start()
    except Exception:
        log.exception("update step failed; carrying on")
    return False


def _go_back() -> bool:
    """Puts the version before back when this one failed to start twice in a row. True when that has begun:
    Reelcut then has to close."""
    try:
        old = update.should_go_back()
        if not old:
            return False
        # (first the message: the version before is put back once this one has ended)
        win.say(f"Reelcut {VERSION} did not start properly twice, so version {old} is put back.\n\n"
                f"It opens by itself in a minute or two.")
        return update.go_back(old)
    except Exception:
        log.exception("could not go back to the version before")
        return False
