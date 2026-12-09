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
    """Helper programs that come with Reelcut: runtime\\ollama and runtime\\ffmpeg."""
    return program_dir() / "runtime"


def data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    d = Path(base) / APP_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sub(name: str) -> Path:
    d = data_dir() / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir() -> Path:
    return _sub("cache")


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
