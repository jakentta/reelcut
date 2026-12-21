"""Tests automatic updates (reelcut/update.py) against a web server on this PC, without installing
anything, in a throw-away folder and with a throw-away signing key.

    python tools/test_update.py
"""
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

WORK = Path(tempfile.mkdtemp(prefix="reelcut-update-"))
os.environ["REELCUT_HOME"] = str(WORK / "data")            # never the real ~/.reelcut
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

import release  # noqa: E402
import release_key  # noqa: E402
from reelcut import update, version  # noqa: E402

KEY = Ed25519PrivateKey.generate()          # these tests never use (or need) the real key
release_key.load = lambda: KEY
version.UPDATE_PUBLIC_KEY = release_key.public_hex(KEY)
FEED = WORK / "feed"
FEED.mkdir()


class Server(http.server.SimpleHTTPRequestHandler):
    """Serves the feed folder, and parts of files ("Range"), as GitHub does."""
    ranges = True

    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(FEED), **k)

    def log_message(self, *a):
        pass

    def do_GET(self):
        want = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        if not (want and self.ranges and path.is_file()):
            return super().do_GET()
        start = int(want.split("=")[1].split("-")[0])
        data = path.read_bytes()[start:]
        self.send_response(206)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Range", f"bytes {start}-{start + len(data) - 1}/{path.stat().st_size}")
        self.end_headers()
        self.wfile.write(data)


class Quiet(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass                     # (a download stopped on purpose hangs up mid-file)


srv = Quiet(("127.0.0.1", 0), Server)
threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ["REELCUT_UPDATE_URL"] = f"http://127.0.0.1:{srv.server_port}/"

SETUP = WORK / "fake-setup.exe"
SETUP.write_bytes(os.urandom(5_000_000))
v = version.parse(version.VERSION)
NEWER = ".".join(map(str, v[:-1] + (v[-1] + 1,)))
results = []


def case(name, expect, fn):
    try:
        got = fn()
    except Exception as ex:
        got = f"error: {ex.__class__.__name__}: {ex}"
    ok = expect(got) if callable(expect) else got == expect
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name} -> {got}")


def clear():
    shutil.rmtree(update.updates_dir(), ignore_errors=True)


def publish(ver=NEWER):
    for f in FEED.iterdir():
        f.unlink()
    release.make_release(ver, SETUP, FEED, "test")


# 1. a newer version, signed with the right key: downloaded, checked, waiting to be installed
publish()
clear()
case("a signed newer version is downloaded and checked", NEWER, update.check_and_download)
case("...and waits to be installed", NEWER, lambda: (update.pending() or {}).get("version"))
case("...and isn't downloaded again", NEWER, update.check_and_download)
case("...and the Check for updates button hears so", (NEWER, f"Reelcut {NEWER} is downloaded."), update.check)

# 1b. the twice-a-day check and the button at the same moment: one download, both get the version
clear()
both = []
pair = [threading.Thread(target=lambda: both.append(update.check()[0])) for _ in range(2)]
for t in pair:
    t.start()
for t in pair:
    t.join()
case("two checks at once download it once, and both get it", True,
     lambda: both == [NEWER, NEWER] and (update.pending() or {}).get("version") == NEWER
     and not list(update.updates_dir().glob("*.part")))

# 2. the same version as this one: nothing to do
publish(version.VERSION)
clear()
case("the same version as this one is left alone", None, update.check_and_download)
case("...and the button hears it is the newest", (None, f"Reelcut {version.VERSION} is the newest version."),
     update.check)

# 3. a release from before automatic updates (no manifest): nothing, and no error
for f in FEED.iterdir():
    f.unlink()
case("a release without a manifest is left alone", None, update.check_and_download)

# 4. signed with another key: refused
publish()
(FEED / "manifest.json.sig").write_bytes(Ed25519PrivateKey.generate().sign((FEED / "manifest.json").read_bytes()))
clear()
case("a manifest signed with another key is refused", None, update.check_and_download)
case("...and the button hears why", lambda r: r[0] is None and "not signed" in r[1], update.check)

# 5. the manifest changed after signing: refused
publish()
(FEED / "manifest.json").write_bytes((FEED / "manifest.json").read_bytes().replace(b'"test"', b'"evil"'))
clear()
case("a manifest changed after signing is refused", None, update.check_and_download)

# 6. the installer swapped on the server: its fingerprint doesn't match, so it's thrown away
publish()
with open(FEED / f"Reelcut-Setup-{NEWER}.exe", "r+b") as f:
    f.seek(1000)
    f.write(b"tampered")
clear()
case("an installer changed on the server is thrown away", None, update.check_and_download)
case("...and nothing waits to be installed", None, update.pending)

# 7. a download cut off half-way carries on from where it stopped
publish()
clear()
seen = []


def stop_half_way():
    return bool(seen) and seen[-1] >= 2_000_000


case("a download stopped half-way stops", lambda g: "Cancelled" in str(g),
     lambda: update.check_and_download(progress=lambda ver, got, size: seen.append(got), cancel=stop_half_way))
part = update.updates_dir() / f"Reelcut-Setup-{NEWER}.exe.part"
case("...and keeps what it had", True, lambda: 2_000_000 <= part.stat().st_size < 5_000_000)
seen.clear()
case("...then carries on from there", NEWER,
     lambda: update.check_and_download(progress=lambda ver, got, size: seen.append(got)))
case("...fetching only the rest", True, lambda: seen[0] > 2_000_000)
case("...and the whole file checks out", NEWER, lambda: (update.pending() or {}).get("version"))

# 8. a server that can't send parts: the download starts again from the beginning
publish()
clear()
seen.clear()
try:
    update.check_and_download(progress=lambda ver, got, size: seen.append(got), cancel=stop_half_way)
except update.Cancelled:
    pass
Server.ranges = False
case("without parts from the server, it starts afresh and still checks out", NEWER, update.check_and_download)
Server.ranges = True

# 9. a version marked as not working is skipped
publish()
clear()
s = update.load_state()
s["bad"] = [NEWER]
update.save_state(s)
case("a version marked as not working is skipped", None, update.check_and_download)

# 10. a copy not installed by the setup program (like this one) never installs anything
publish()
clear()
update.check_and_download()
case("a copy not installed by Setup never installs", False, lambda: update.apply(update.pending()))

# 11. once the new version runs, its installer is tidied away; the backup goes once it starts
clear()
update.check_and_download()
version.VERSION, was = NEWER, version.VERSION
update.after_start()
case("the new version tidies away its installer", True,
     lambda: update.pending() is None and not (update.updates_dir() / f"Reelcut-Setup-{NEWER}.exe").exists())
backup = update.updates_dir() / "backup"
backup.mkdir()
(backup / "backup-version.txt").write_text(was, encoding="utf-8")
update.note_start()
update.note_ok()
case("...and the old version's backup once it has started", False, backup.exists)
version.VERSION = was


# 12-14. The hidden scripts themselves (Windows only), with a pretend program folder and a pretend
# installer: Reelcut's part runs in a separate Python, which then quits, as Reelcut does.
def wait_for(path, seconds=90):
    end = time.time() + seconds
    while time.time() < end:
        if path.exists():
            time.sleep(0.5)
            return True
        time.sleep(0.25)
    return False


def gone(path, seconds=90):
    end = time.time() + seconds
    while time.time() < end and path.exists():
        time.sleep(0.25)
    return not path.exists()


def as_reelcut(code):
    """Runs update.<code> as a Reelcut installed in PROGRAM would, then quits."""
    subprocess.run([sys.executable, "-c", f"""
import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r})
from pathlib import Path
from reelcut import update
update.install_dir = lambda: Path({str(PROGRAM)!r})
print(update.{code})
"""], check=True, capture_output=True)


if sys.platform == "win32":
    PROGRAM = WORK / "program"
    PROGRAM.mkdir()
    (PROGRAM / "Reelcut.exe").write_text("the version before", encoding="utf-8")
    (PROGRAM / "unins000.exe").write_text("", encoding="utf-8")
    clear()
    update.check_and_download()
    r = update.pending()
    # The pretend installer notes what it was asked to do in the program folder.
    fake = Path(r["path"]).with_suffix(".cmd")
    fake.write_text(f'@echo %* > "{PROGRAM / "installed.txt"}"\r\n@echo the new version> "{PROGRAM / "Reelcut.exe"}"\r\n',
                    encoding="utf-8")
    s = update.load_state()
    s["ready"]["sha256"] = release.sha256(fake)
    s["ready"]["file"] = fake.name
    st = fake.stat()
    s["ready"].update(size=st.st_size, mtime=st.st_mtime_ns)
    update.save_state(s)
    r = update.pending()
    as_reelcut(f"apply({json.dumps(r)})")
    case("once Reelcut has closed, the installer runs silently",
         lambda g: "/VERYSILENT" in g,
         lambda: wait_for(PROGRAM / "installed.txt") and (PROGRAM / "installed.txt").read_text())
    backup = update.updates_dir() / "backup"
    case("...after the version before was backed up", "the version before",
         lambda: (backup / "Reelcut.exe").read_text(encoding="utf-8"))
    case("...noting its version", version.VERSION,
         lambda: (backup / "backup-version.txt").read_text(encoding="utf-8-sig").strip())
    case("...and the mark that an update is being installed goes", True,
         lambda: gone(update.updates_dir() / "installing.txt"))

    # 13. the installer changed after it was checked: the script doesn't run it
    (PROGRAM / "installed.txt").unlink()
    fake.write_text(fake.read_text(encoding="utf-8") + "@rem changed\r\n", encoding="utf-8")
    as_reelcut(f"apply({json.dumps(r)})")
    case("an installer changed after it was checked is not run", False,
         lambda: gone(update.updates_dir() / "installing.txt") and (PROGRAM / "installed.txt").exists())

    # 14. the new version failed to start twice: the backup is put back
    (update.updates_dir() / "health.json").write_text(json.dumps({"version": version.VERSION, "failed_starts": 2}))
    (backup / "backup-version.txt").write_text("0.1.0", encoding="utf-8")
    (backup / "Reelcut.exe").write_text("the version before", encoding="utf-8")   # (13 backed up again)
    as_reelcut("maybe_roll_back()")
    case("a version that fails to start twice goes back to the one before", True,
         lambda: wait_for(PROGRAM / "never", 10) or
         (PROGRAM / "Reelcut.exe").read_text(encoding="utf-8").strip() == "the version before")
    case("...and is skipped from then on", True, lambda: version.VERSION in update.load_state().get("bad", []))

srv.shutdown()
shutil.rmtree(WORK, ignore_errors=True)
print(f"All {len(results)} checks passed" if all(results) else f"{results.count(False)} checks FAILED")
sys.exit(0 if all(results) else 1)
