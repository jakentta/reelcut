"""Tests for moving Reelcut's data from the old AppData folder to .reelcut, with made-up files.

    python tools/test_paths.py
"""
import ast
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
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


def test_a_folder_for_a_test_never_gets_the_old_data():
    with tempfile.TemporaryDirectory() as tmp:
        local, new = Path(tmp) / "Local", Path(tmp) / "for a test"
        write(local / "Reelcut" / "cache" / "x.json", "x")
        was = {k: os.environ.get(k) for k in ("LOCALAPPDATA", "REELCUT_HOME")}
        os.environ.update(LOCALAPPDATA=str(local), REELCUT_HOME=str(new))
        paths._another_reelcut_running, running = (lambda: False), paths._another_reelcut_running
        moved, paths._moved_old = paths._moved_old, False
        try:
            assert paths.data_dir() == new and new.is_dir()
        finally:
            paths._another_reelcut_running, paths._moved_old = running, moved
            os.environ.update({k: v for k, v in was.items() if v is not None})
        assert (local / "Reelcut" / "cache" / "x.json").exists() and not (new / "cache").exists()


def test_no_test_works_in_the_real_folder():
    """Every test file has a folder of its own before it loads anything of Reelcut's. (Not the window test: it goes on
    from the AI's answers about real clips.)"""
    for f in sorted(Path(__file__).parent.glob("test_*.py")):
        text = f.read_text(encoding="utf-8")
        loads = re.search(r"^(from|import) reelcut", text, re.M)
        own = re.search(r"^import (throwaway|test_open_edit)|^os\.environ\[.REELCUT_HOME.\] = ", text, re.M)
        assert f.name == "test_window.py" or loads is None or own and own.start() < loads.start(), f.name


def test_no_name_is_used_twice():
    """Of two functions with the same name in one class or file only the later one counts, and Python says nothing."""
    root = Path(__file__).resolve().parent.parent
    for f in sorted([*root.glob("reelcut/*.py"), *root.glob("tools/*.py")]):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for place in [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))]:
            names = [n.name for n in place.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                     and not any(isinstance(d, ast.Attribute) and d.attr == "setter" for d in n.decorator_list)]
            twice = {x for x in names if names.count(x) > 1}
            assert not twice, (f.name, twice)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
