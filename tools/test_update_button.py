"""Tests the window's "Check for updates" button and "Update now", against a web server on this PC,
in a throw-away folder, with a throw-away signing key. Nothing is installed and the AI is not used.

    python tools/test_update_button.py
"""
import http.server
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

WORK = Path(tempfile.mkdtemp(prefix="reelcut-button-"))
os.environ["REELCUT_HOME"] = str(WORK / "data")            # never the real ~/.reelcut
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import release  # noqa: E402
import release_key  # noqa: E402
from reelcut import ai, update, version  # noqa: E402
from reelcut import app as rapp  # noqa: E402

KEY = Ed25519PrivateKey.generate()
release_key.load = lambda: KEY
version.UPDATE_PUBLIC_KEY = release_key.public_hex(KEY)
FEED = WORK / "feed"
FEED.mkdir()


def no_ai(*a, **k):
    raise RuntimeError("the AI was asked for")


ai.OllamaServer.start = no_ai
INI = str(WORK / "settings.ini")
rapp.QSettings = lambda *a: QSettings(INI, QSettings.Format.IniFormat)   # never the real window settings


class Server(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(FEED), **k)

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ["REELCUT_UPDATE_URL"] = f"http://127.0.0.1:{srv.server_port}/"   # (this makes update.wanted() true)

SETUP = WORK / "fake-setup.exe"
SETUP.write_bytes(os.urandom(30_000_000))
v = version.parse(version.VERSION)
NEWER = ".".join(map(str, v[:-1] + (v[-1] + 1,)))
results = []


def case(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" -> {detail}" if detail else ""), flush=True)


def publish(ver):
    for f in FEED.iterdir():
        f.unlink()
    release.make_release(ver, SETUP, FEED, "test")


def settle(cond, seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        q.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def window(auto: bool):
    QSettings(INI, QSettings.Format.IniFormat).setValue("auto_update", auto)
    w = rapp.MainWindow()
    w.resize(1600, 1000)
    w.show()
    q.processEvents()
    return w


def text(w):
    return w.update_label.text() if w.update_label.isVisible() else ""


q = QApplication([])
rapp.dark(q)
applied, reopened = [], []
update.apply = lambda r: applied.append(r["version"]) or True     # (the real one is tested in test_update.py)
update.open_afterwards = lambda: reopened.append(True)

# 1. The button is there in a copy that updates; nothing new yet.
publish(version.VERSION)
w = window(auto=False)
case("the button shows in a copy that updates itself", w.check_btn.isVisible() and w.auto_update_box.isVisible())
w.check_btn.click()
case("while it looks, the button can't be pressed again", not w.check_btn.isEnabled(), text(w))
settle(lambda: w.check_btn.isEnabled())
case("no new version: it says this one is the newest",
     text(w) == f"Reelcut {version.VERSION} is the newest version." and not w.update_now_btn.isVisible(), text(w))

# 2. GitHub can't be reached.
srv_port = srv.server_port
os.environ["REELCUT_UPDATE_URL"] = "http://127.0.0.1:9/"           # (nothing listens there)
w.check_btn.click()
settle(lambda: w.check_btn.isEnabled())
case("offline: it says GitHub could not be reached", text(w).startswith("Could not reach GitHub"), text(w))
os.environ["REELCUT_UPDATE_URL"] = f"http://127.0.0.1:{srv_port}/"

# 3. A newer version: downloaded with progress, then ready with "Update now", even though updating
# automatically is off (it was asked for).
publish(NEWER)
seen = []
w.update_news.connect(seen.append)
w.check_btn.click()
settle(lambda: w.check_btn.isEnabled(), 60)
case("a newer version is downloaded, showing how far it is",
     any(s.startswith(f"Downloading Reelcut {NEWER}: ") for s in seen), f"{len(seen)} messages, last {seen[-1:]}")
case("...then it is ready to install when Reelcut closes",
     text(w) == f"Reelcut {NEWER} is ready: it installs when you close Reelcut", text(w))
case("...with an Update now button", w.update_now_btn.isVisible())
case("...and the download checks out", (update.pending() or {}).get("version") == NEWER)

# 4. Closing then installs it even though updating automatically is off, but doesn't reopen Reelcut.
w.close()
q.processEvents()
case("asked for, it installs on closing even if not automatic", applied == [NEWER] and not reopened,
     f"installed {applied}, reopened {len(reopened)}")

# 5. The next start: not updating automatically and not asked: it says it is downloaded, and closing
# doesn't install it.
applied.clear()
w = window(auto=False)
case("next start: says it is downloaded, with Update now",
     text(w) == f"Reelcut {NEWER} is downloaded" and w.update_now_btn.isVisible(), text(w))
w.close()
q.processEvents()
case("...and closing without asking doesn't install it", applied == [], f"installed {applied}")

# 6. "Update now": closes Reelcut, installs, and opens it again.
w = window(auto=False)
w.update_now_btn.click()
q.processEvents()
case("Update now closes Reelcut, installs and opens it again",
     not w.isVisible() and applied == [NEWER] and reopened == [True], f"installed {applied}, reopened {len(reopened)}")

# 7. Updating automatically: the ready text says so; ticking it off keeps the download on show.
applied.clear()
reopened.clear()
w = window(auto=True)
case("updating automatically: ready, installs on closing",
     text(w) == f"Reelcut {NEWER} is ready: it installs when you close Reelcut" and w.update_now_btn.isVisible(), text(w))
w.auto_update_box.setChecked(False)
case("...ticked off, the download is still shown", text(w) == f"Reelcut {NEWER} is downloaded", text(w))
w.auto_update_box.setChecked(True)
w.check_btn.click()          # the twice-a-day check starts 3 s after opening in a test: both at once
settle(lambda: w.check_btn.isEnabled() and time.time() > 0, 30)
settle(lambda: False, 4)
case("the button and the automatic check together still end ready",
     text(w) == f"Reelcut {NEWER} is ready: it installs when you close Reelcut" and w.update_now_btn.isVisible(), text(w))
w.close()
q.processEvents()
case("...and it installs on closing", applied == [NEWER] and not reopened, f"installed {applied}")

# 8. Windows shuts down while Reelcut is open: the update waits (it would only be cut off half-way).
applied.clear()
w = window(auto=True)
w._windows_ends()
w.close()
q.processEvents()
case("closing because Windows shuts down doesn't start an update", applied == [], f"installed {applied}")

# 9. No room on the drive for a copy of this version: it says so, instead of closing for nothing.
real, update.missing_room = update.missing_room, lambda: 1_240_000_000
w = window(auto=True)
short = f"Reelcut {NEWER} needs 1.2 GB more free space on drive {WORK.drive} to install"
case("no room for the update: it says how much is missing", text(w) == short and not w.update_now_btn.isVisible(), text(w))
update.missing_room = lambda: 0
w._show_pending()
update.missing_room = lambda: 1_240_000_000               # (it filled up after "Update now" was shown)
w.update_now_btn.click()
q.processEvents()
case("...and Update now leaves Reelcut open", w.isVisible() and applied == [] and text(w) == short, text(w))
update.missing_room = real
w._windows_ends()
w.close()

# 10. The last update went wrong: the window says what happened, once.
update.news = f"Reelcut {NEWER} could not be installed, so this is still {version.VERSION}; it is skipped"
w = window(auto=False)
case("an update that went wrong is mentioned", text(w) == update.news, text(w))
update.news = ""
w.close()

# 11. A copy run from its folder (not installed): no button.
os.environ.pop("REELCUT_UPDATE_URL")
w = window(auto=True)
case("a copy that doesn't update itself has no button", not w.check_btn.isVisible() and not w.auto_update_box.isVisible())
w.close()

srv.shutdown()
q.processEvents()
shutil.rmtree(WORK, ignore_errors=True)
print(f"All {len(results)} checks passed" if all(results) else f"{results.count(False)} checks FAILED")
sys.exit(0 if all(results) else 1)
