"""Where Reelcut keeps its helper programs, AI models and caches."""
import os
import shutil
import sys
from pathlib import Path

APP_NAME = "Reelcut"
# Reelcut runs its own copy of Ollama on this port, so it never clashes with a separately
# installed Ollama (which uses 11434).
OLLAMA_PORT = 11477


def program_dir() -> Path:
    """The folder the program runs from (the source folder, or the folder of Reelcut.exe)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def runtime_dir() -> Path:
    """Helper programs that come with Reelcut: runtime\\ollama and runtime\\ffmpeg. REELCUT_RUNTIME
    overrides it (for testing a freshly built program with the helpers already on this PC)."""
    return Path(os.environ.get("REELCUT_RUNTIME") or program_dir() / "runtime")


_moved_old = False


def data_dir() -> Path:
    """Reelcut's own folder for the AI model, caches, settings and logs: ".reelcut" in the user's
    folder, like Ollama's ".ollama". Not in AppData: Windows gives programs that are started from
    inside a packaged app their own private copy of AppData, so the same Reelcut would see a
    different AI model and caches depending on how it was started. REELCUT_HOME overrides it."""
    global _moved_old
    d = Path(os.environ.get("REELCUT_HOME") or Path.home() / ".reelcut")
    d.mkdir(parents=True, exist_ok=True)
    if not _moved_old:
        _moved_old = True
        if not os.environ.get("REELCUT_HOME"):          # (a folder for a test isn't where one's data goes)
            _move_old_data(d)
    return d


def _another_reelcut_running() -> bool:
    import socket
    try:
        with socket.create_connection(("127.0.0.1", OLLAMA_PORT), timeout=0.3):
            return True
    except OSError:
        return False


def _move_old_data(new: Path) -> None:
    """Earlier versions kept everything in %LOCALAPPDATA%\\Reelcut: move it here, once. Files that
    are here already are kept and the old copies dropped. Not while another Reelcut is open."""
    base = os.environ.get("LOCALAPPDATA")
    old = Path(base) / APP_NAME if base else None
    if old is None or not old.is_dir() or old.resolve() == new.resolve() or _another_reelcut_running():
        return
    for root, _dirs, files in os.walk(old):
        for name in files:
            src = Path(root) / name
            dst = new / src.relative_to(old)
            if dst.exists() or "-partial" in name:   # half-finished model downloads are dropped
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(src, dst)
            except OSError:
                try:
                    shutil.copy2(src, dst)
                except OSError:
                    pass
    shutil.rmtree(old, ignore_errors=True)


def _sub(name: str) -> Path:
    d = data_dir() / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir() -> Path:
    return _sub("cache")


def luts_dir() -> Path:
    """Where colour tables and curves are written; ffmpeg runs in this folder and is given bare file
    names, so a Windows path never has to be squeezed into a filter description."""
    d = cache_dir() / "luts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def looks_dir() -> Path:
    """Copies of the user's own .cube colour files (see looks.py)."""
    return _sub("looks")


def models_dir() -> Path:
    return _sub("models")


def logs_dir() -> Path:
    return _sub("logs")


def ffmpeg_tool(name: str) -> Path:
    """ffmpeg.exe or ffprobe.exe: the bundled copy first, then one installed on the PC."""
    bundled = runtime_dir() / "ffmpeg" / "bin" / f"{name}.exe"
    if bundled.exists():
        return bundled
    found = shutil.which(name)
    if found:
        return Path(found)
    raise FileNotFoundError(f"The video tool {name} is missing from Reelcut's runtime folder.")


def ollama_exe() -> Path:
    exe = runtime_dir() / "ollama" / "ollama.exe"
    if not exe.exists():
        raise FileNotFoundError("The AI engine (Ollama) is missing from Reelcut's runtime folder.")
    return exe


class There:
    """Whether files are there. A network drive that isn't connected takes some 20 seconds to say so, every time it is
    asked: so each drive and each folder is asked only once. (Never in the window's own thread.)"""

    def __init__(self):
        self._places: dict[Path, bool] = {}

    def __call__(self, file: Path) -> bool:
        for place in (Path(file.anchor), file.parent):
            if place not in self._places:
                self._places[place] = place.is_dir()
            if not self._places[place]:
                return False
        return file.is_file()
