"""Tests how Reelcut starts: one window at a time, and going back when a version can't be loaded. With real
programs started one after another, in throw-away folders. No clips and no AI needed.

    python tools/test_start.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(tempfile.mkdtemp(prefix="reelcut-start-"))
sys.path.insert(0, str(ROOT))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import version  # noqa: E402

# Reelcut as it starts for real, but unseen, with settings of its own, and noting what happens.
WINDOW = f"""
import os, sys, time
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
from PySide6.QtCore import QSettings, QTimer
from reelcut import app, start, win
home, name = Path(os.environ["REELCUT_HOME"]), os.environ["NAME"]
note = lambda text: open(home / "notes.txt", "a").write(name + " " + text + "\\n")
app.QSettings = lambda *a: QSettings(str(home / "s.ini"), QSettings.Format.IniFormat)
win.say = lambda text: note("says: " + text.replace("\\n", " "))
made, forward, closing = app.MainWindow.__init__, app.MainWindow._come_forward, app.MainWindow.closeEvent
def init(self):
    made(self)
    self.look = QTimer(self, interval=50, timeout=lambda: (home / "close").exists() and self.close())
    self.look.start()
    QTimer.singleShot(0, lambda: (self.showMinimized(), note("is open")))
def come(self):
    was = self.isMinimized()
    forward(self)
    note(f"comes forward, minimized {{was}} -> {{self.isMinimized()}}")
def close(self, ev):
    (home / "close").unlink()
    note("closes")
    time.sleep(float(os.environ.get("SLOW", "0")))
    closing(self, ev)
    time.sleep(float(os.environ.get("SLOW_END", "0")))
app.MainWindow.__init__, app.MainWindow._come_forward, app.MainWindow.closeEvent = init, come, close
code = start.main()
note(f"ends with {{code}}")
sys.exit(code)
"""


def open_one(name: str, home: Path, **env) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", WINDOW], env={
        **os.environ, "REELCUT_HOME": str(home), "NAME": name, "QT_QPA_PLATFORM": "offscreen",
        "QT_QPA_FONTDIR": r"C:\Windows\Fonts", **env}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def notes(home: Path) -> list[str]:
    f = home / "notes.txt"
    return f.read_text().splitlines() if f.exists() else []


def until(cond, what: str, seconds: float = 40):
    end = time.time() + seconds
    while not cond():
        assert time.time() < end, f"waiting for {what}"
        time.sleep(0.05)


def end(p: subprocess.Popen):
    """Kills one, with the Python it started."""
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    p.wait(20)


def test_one_window_at_a_time():
    home = WORK / "one"
    home.mkdir()
    one = open_one("one", home)
    until(lambda: "one is open" in notes(home), "the first window")
    two = open_one("two", home)
    assert two.wait(40) == 0
    assert notes(home) == ["one is open", "one comes forward, minimized True -> False", "two ends with 0"], notes(home)
    # Several at once (an impatient double double-click): every one of them closes again.
    more = [open_one(f"more{n}", home) for n in range(3)]
    assert [p.wait(40) for p in more] == [0, 0, 0] and one.poll() is None
    assert not any("open" in x for x in notes(home) if x.startswith("more")), notes(home)
    # Killed (or crashed): the next one opens straight away.
    end(one)
    four = open_one("four", home)
    until(lambda: "four is open" in notes(home), "a window after a crash")
    # One with another data folder is another Reelcut (this is how the tests run beside the user's own).
    other = WORK / "other"
    other.mkdir()
    five = open_one("five", other)
    until(lambda: "five is open" in notes(other), "one with a folder of its own")
    assert four.poll() is None
    (home / "close").touch(), (other / "close").touch()
    assert four.wait(40) == 0 and five.wait(40) == 0


def test_started_while_the_other_is_closing():
    """It waits for that, and opens. Also when it asks for the window a moment before the other begins to close, and the
    other reads that only afterwards: a window that has closed must not come back, nor say that it is shown."""
    homes = [WORK / "asked-before", WORK / "asked-after"]
    ones = []
    for home, slow in zip(homes, ({"SLOW": "5"}, {"SLOW_END": "5"})):
        home.mkdir()
        ones.append(open_one("one", home, **slow))
    for home in homes:
        until(lambda: "one is open" in notes(home), "the first window")
        (home / "close").touch()
    for home in homes:
        until(lambda: "one closes" in notes(home), "the first one closing")
    twos = [open_one("two", home) for home in homes]
    try:
        for home, one, two in zip(homes, ones, twos):
            until(lambda: "two is open" in notes(home), f"the next window ({home.name})")
            told = [x for x in notes(home) if x != "one comes forward, minimized True -> True"]     # (asked, but it stayed put)
            assert told == ["one is open", "one closes", "one ends with 0", "two is open"], (home.name, notes(home))
            assert one.wait(20) == 0
            (home / "close").touch()
            assert two.wait(40) == 0
    finally:
        for p in ones + twos:
            if p.poll() is None:
                end(p)


def test_one_that_does_not_answer():
    """The first one hangs: the second says so instead of doing nothing."""
    from reelcut import win
    home = WORK / "stuck"
    home.mkdir()
    code = f"""
import sys, time
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
from reelcut import win
print(win.OnlyOne(Path({str(home)!r})).first(), flush=True)
time.sleep(60)
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "True"
        t = time.time()
        one = win.OnlyOne(home)
        assert one.first(patience=2) is None and 1.5 < time.time() - t < 5
    finally:
        end(p)
    assert one.first(patience=5) is True                       # it has ended: now this is the only one
    assert win.OnlyOne(WORK / "nothing-else").first(patience=0) is True


BROKEN = f"""
import os, sys, time
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
from reelcut import start, update, win
said = Path(os.environ["REELCUT_HOME"]) / "said.txt"
def say(text):
    said.write_text(text, encoding="utf-8")
    time.sleep(float(os.environ.get("READS", "0")))            # how long the message stays open
win.say = say
if os.environ.get("INSTALLED"):
    update.install_dir = lambda: Path(os.environ["INSTALLED"])
if os.environ.get("BREAK"):
    sys.modules["reelcut.app"] = None                          # (importing it fails, as with a missing part)
sys.argv = ["Reelcut"] + sys.argv[1:]
sys.exit(start.main())
"""


def start_broken(home: Path, *args, **env) -> tuple[int, str]:
    (home / "said.txt").unlink(missing_ok=True)
    r = subprocess.run([sys.executable, "-c", BROKEN, *args], timeout=60, capture_output=True, env={
        **os.environ, "REELCUT_HOME": str(home), "BREAK": "1", **env})
    said = home / "said.txt"
    return r.returncode, said.read_text(encoding="utf-8") if said.exists() else ""


def test_a_version_that_cannot_be_loaded():
    # Run from its source: it says what is wrong, and there is nothing to go back to.
    home = WORK / "broken"
    home.mkdir()
    code, said = start_broken(home)
    assert code == 1 and said.startswith("Reelcut could not start:\nModuleNotFoundError") and "put back" not in said, said
    # Installed by an update: it is tried twice, then the version before comes back.
    program, backup = WORK / "program", home / "updates" / "backup"
    program.mkdir()
    (program / "Reelcut.exe").write_text("broken", encoding="utf-8")
    shutil.copytree(program, backup)
    (backup / "Reelcut.exe").write_text("the version before", encoding="utf-8")
    (backup / "backup-version.txt").write_text("0.1.0", encoding="utf-8")
    code, said = start_broken(home, INSTALLED=str(program))
    assert code == 1 and "Try once more. If it fails again, the version before is put back." in said, said
    assert (program / "Reelcut.exe").read_text(encoding="utf-8") == "broken"
    code, said = start_broken(home, INSTALLED=str(program))
    assert code == 1 and "did not start properly twice, so version 0.1.0 is put back" in said, said
    until(lambda: not (home / "updates" / "installing.txt").exists(), "the version before being put back")
    assert (program / "Reelcut.exe").read_text(encoding="utf-8") == "the version before"
    state = json.loads((home / "updates" / "state.json").read_text(encoding="utf-8"))
    assert version.VERSION in state["bad"], state


def test_a_message_gives_way():
    """A message left open doesn't keep the next start from opening (an update opens Reelcut by itself)."""
    home = WORK / "message"
    home.mkdir()
    env = {**os.environ, "REELCUT_HOME": str(home), "BREAK": "1"}
    first = subprocess.Popen([sys.executable, "-c", BROKEN], env={**env, "READS": "60"})
    until(lambda: (home / "said.txt").exists(), "the first message")
    t = time.time()
    code, said = start_broken(home)
    assert code == 1 and said.startswith("Reelcut could not start") and time.time() - t < 15
    assert first.wait(5) == 0
    # The same while an update is being installed: the second one says it too, and it opens afterwards.
    program = WORK / "program2"
    program.mkdir()
    updates = home / "updates"
    updates.mkdir(exist_ok=True)
    from reelcut import win
    (updates / "installing.txt").write_text(f"9.9.9\n{os.getpid()}\n{win.started_at(os.getpid())}", encoding="utf-8")
    first = subprocess.Popen([sys.executable, "-c", BROKEN], env={**env, "READS": "60", "INSTALLED": str(program)})
    (home / "said.txt").unlink()
    until(lambda: (home / "said.txt").exists(), "the message about the update")
    code, said = start_broken(home, INSTALLED=str(program))
    assert code == 0 and said.startswith("Reelcut 9.9.9 is being installed.") and first.wait(5) == 0, (code, said)
    assert (updates / "open-afterwards.txt").exists()


def test_can_it_start():
    home = WORK / "can"
    home.mkdir()
    assert start_broken(home, "--can-start", BREAK="") == (0, "")
    assert start_broken(home, "--can-start") == (1, "")
    assert "can't be loaded" in (home / "logs" / "reelcut.log").read_text(encoding="utf-8")
    # Also when not even its first part is there: Reelcut.py itself answers.
    lone = WORK / "lone"
    lone.mkdir()
    shutil.copy(ROOT / "Reelcut.py", lone / "Reelcut.py")
    r = subprocess.run([sys.executable, "-I", str(lone / "Reelcut.py"), "--can-start"], capture_output=True, timeout=60)
    assert r.returncode == 1 and not r.stderr, r.stderr


if __name__ == "__main__":
    try:
        for t in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
            t()
            print("ok ", t.__name__)
        print("All tests passed")
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
