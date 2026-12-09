"""Tests for moving Reelcut's data from the old AppData folder to .reelcut, with made-up files.

    python tools/test_paths.py
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import paths  # noqa: E402


def write(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_old_data_is_moved_once_and_new_files_win():
    with tempfile.TemporaryDirectory() as tmp:
        local, new = Path(tmp) / "Local", Path(tmp) / "home" / ".reelcut"
        old = local / "Reelcut"
        write(old / "cache" / "clipA" / "ai.json", "old answers")
        write(old / "cache" / "clipB" / "ai.json", "only in the old folder")
        write(old / "models" / "blobs" / "sha256-1", "model")
        write(old / "models" / "blobs" / "sha256-2-partial-0", "half a download")
        write(new / "cache" / "clipA" / "ai.json", "new answers")
        saved = os.environ.get("LOCALAPPDATA")
        os.environ["LOCALAPPDATA"] = str(local)
        paths._another_reelcut_running, running = (lambda: False), paths._another_reelcut_running
        try:
            paths._move_old_data(new)
        finally:
            paths._another_reelcut_running = running
            if saved is not None:
                os.environ["LOCALAPPDATA"] = saved
        assert (new / "cache" / "clipA" / "ai.json").read_text() == "new answers"
        assert (new / "cache" / "clipB" / "ai.json").read_text() == "only in the old folder"
        assert (new / "models" / "blobs" / "sha256-1").exists()
        assert not (new / "models" / "blobs" / "sha256-2-partial-0").exists()
        assert not old.exists()


def test_nothing_is_moved_while_another_reelcut_is_open():
    with tempfile.TemporaryDirectory() as tmp:
        local, new = Path(tmp) / "Local", Path(tmp) / ".reelcut"
        write(local / "Reelcut" / "cache" / "x.json", "x")
        saved = os.environ.get("LOCALAPPDATA")
        os.environ["LOCALAPPDATA"] = str(local)
        paths._another_reelcut_running, running = (lambda: True), paths._another_reelcut_running
        try:
            paths._move_old_data(new)
        finally:
            paths._another_reelcut_running = running
            if saved is not None:
                os.environ["LOCALAPPDATA"] = saved
        assert (local / "Reelcut" / "cache" / "x.json").exists() and not (new / "cache").exists()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
