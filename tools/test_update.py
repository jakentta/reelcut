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
        if start >= path.stat().st_size:
            return self.send_error(416)          # (nothing is left to send: GitHub calls that a mistake)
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


def gone(f: Path) -> None:
    """Deletes a file. (On a busy PC the web server above may still be closing it.)"""
    for _ in range(100):
        try:
            return f.unlink()
        except PermissionError:
            time.sleep(0.05)
    f.unlink()


def publish(ver=NEWER):
    for f in FEED.iterdir():
        gone(f)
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
    gone(f)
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

# ... or stopped after its very last byte, before it was checked
publish()
clear()
seen.clear()
case("a download stopped right at its end stops too", lambda g: "Cancelled" in str(g),
     lambda: update.check_and_download(progress=lambda ver, got, size: seen.append(got),
                                       cancel=lambda: bool(seen) and seen[-1] >= 5_000_000))
seen.clear()
case("...and is only checked, not fetched again", NEWER,
     lambda: part.stat().st_size == 5_000_000 and update.check_and_download(progress=lambda ver, got, size: seen.append(got)))
case("...nothing more came", [], lambda: list(seen))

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
update.drop_backup()
case("...and the old version's backup once it has started", False, backup.exists)
version.VERSION = was


# 12 on. The hidden scripts themselves (Windows only), with a pretend program and pretend installers.
# Reelcut's part runs in a separate Python, which then quits, as Reelcut does.
PROGRAM, STARTED, HERE = WORK / "program", WORK / "started.txt", Path(__file__).resolve().parent.parent
MARK, RESULT, BACKUP = (update.updates_dir() / x for x in ("installing.txt", "result.txt", "backup"))
CODE = """using System; using System.IO; using System.Linq;
class Pretend { static int Main(string[] a) {
  string d = AppDomain.CurrentDomain.BaseDirectory, code = Path.Combine(d, "code.txt");
  File.AppendAllText(@"%s", File.ReadAllText(Path.Combine(d, "which.txt")).Trim() + " " + string.Join(" ", a) + "\\n");
  int n = a.Contains("--can-start") && File.Exists(code) ? int.Parse(File.ReadAllText(code)) : 0;
  if (n < 0 || a.Contains("--stay")) System.Threading.Thread.Sleep(60000);
  return n; } }""" % STARTED


def is_gone(path, seconds=90):
    end = time.time() + seconds
    while time.time() < end and path.exists():
        time.sleep(0.05)
    return not path.exists()


def as_reelcut(code):
    """Runs update.<code> as a Reelcut installed in PROGRAM would, then quits."""
    subprocess.run([sys.executable, "-c", f"""
import sys; sys.path.insert(0, {str(HERE)!r})
from pathlib import Path
from reelcut import update
update.install_dir = lambda: Path({str(PROGRAM)!r})
update.CAN_START = 2
{code}
"""], check=True, capture_output=True)


def program(which="the version before"):
    """The pretend Reelcut: it notes that it was started, and returns what code.txt says to --can-start."""
    shutil.rmtree(PROGRAM, ignore_errors=True)
    PROGRAM.mkdir()
    shutil.copy(WORK / "pretend.exe", PROGRAM / "Reelcut.exe")
    (PROGRAM / "unins000.exe").write_text("", encoding="utf-8")
    (PROGRAM / "which.txt").write_text(which, encoding="utf-8")
    STARTED.unlink(missing_ok=True)


def ready(does):
    """A downloaded update whose installer runs these commands in the program folder."""
    fake = update.updates_dir() / "fake.cmd"
    fake.write_text(f'@cd /d "{PROGRAM}"\r\n' + "\r\n".join(f"@{x}" for x in does) + "\r\n", encoding="utf-8")
    st = fake.stat()
    s = update.load_state()
    s["ready"] = {"version": NEWER, "file": fake.name, "sha256": release.sha256(fake), "size": st.st_size,
                  "mtime": st.st_mtime_ns}
    update.save_state(s)
    return fake


INSTALL = ["echo %* > installed.txt", "echo the new version> which.txt"]


def install(reopen=False, change=None):
    """Closes the pretend Reelcut with the ready update, and waits until the script is done."""
    r = update.pending()
    if change:
        change()
    as_reelcut(f"assert update.apply({json.dumps(r)})" + ("; update.open_afterwards()" if reopen else ""))
    assert is_gone(MARK)
    time.sleep(0.5 if reopen else 0)
    return RESULT.read_text(encoding="utf-8-sig").strip()


def which():
    return (PROGRAM / "which.txt").read_text(encoding="utf-8").strip()


def started():
    return STARTED.read_text(encoding="utf-8").splitlines() if STARTED.exists() else []


if sys.platform == "win32":
    csc = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    (WORK / "pretend.cs").write_text(CODE, encoding="utf-8")
    subprocess.run([str(csc), "/nologo", "/target:winexe", f"/out:{WORK / 'pretend.exe'}", str(WORK / "pretend.cs")],
                   check=True, capture_output=True)
    update.install_dir = lambda: PROGRAM

    # 12. all goes well
    clear()
    program()
    ready(INSTALL + ["exit 0"])
    case("once Reelcut has closed, the update is installed", f"{NEWER} ok", lambda: install(reopen=True))
    case("...silently", True, lambda: "/VERYSILENT" in (PROGRAM / "installed.txt").read_text())
    case("...after the version before was backed up", "the version before",
         lambda: (BACKUP / "which.txt").read_text(encoding="utf-8"))
    case("...noting its version", version.VERSION,
         lambda: (BACKUP / "backup-version.txt").read_text(encoding="utf-8-sig").strip())
    case("...and the new version is asked if it can start, then opened", ["the new version --can-start", "the new version "],
         started)

    # 13. the installer changed after it was checked: it isn't run, and is downloaded anew
    program()
    fake = ready(INSTALL + ["exit 0"])
    case("an installer changed after it was checked is not run", (f"{NEWER} changed", "the version before"),
         lambda: (install(change=lambda: fake.write_text("@echo changed> which.txt", encoding="utf-8")), which()))
    update.after_start()
    case("...but thrown away, to be downloaded once more", (False, None, True),
         lambda: (fake.exists(), update.pending(), "downloaded once more" in update.news))

    # 14. the installer fails half-way: the version before comes back, and it is tried once more
    clear()
    program()
    fake = ready(["del Reelcut.exe", "echo half> which.txt", "exit 5"])
    case("an installer that fails half-way: the version before is put back", (f"{NEWER} setup 5", "the version before", True),
         lambda: (install(), which(), (PROGRAM / "Reelcut.exe").exists()))
    update.after_start()
    case("...and it is tried once more", (True, True), lambda: (update.pending() is not None, "once more" in update.news))
    install()
    update.after_start()
    case("...but not a third time", (None, True, False),
         lambda: (update.pending(), "skipped" in update.news, fake.exists()))
    update.after_start()
    case("...and that is said once", "", lambda: update.news)

    # 15. a new version that can't start on this PC (something it needs is missing), or isn't there at all
    for name, does, result in (("can't start", ["echo 1 > code.txt"], "start 1"), ("isn't there", ["del Reelcut.exe"], "start not started")):
        clear()
        program()
        fake = ready(INSTALL + does + ["exit 0"])
        case(f"a new version that {name}: the version before is put back at once", (f"{NEWER} {result}", "the version before"),
             lambda: (install(reopen=True), which()))
        case("...and opened", True, lambda: started()[-1] == "the version before ")
        update.after_start()
        case("...and the new one is skipped from then on", (None, True, False),
             lambda: (update.pending(), NEWER in update.load_state()["bad"], fake.exists()))

    # 15b. one that hangs (behind an error message nobody sees, say): put back too, and tried once more
    clear()
    program()
    fake = ready(INSTALL + ["echo -1 > code.txt", "exit 0"])
    case("a new version that hangs: the version before is put back", (f"{NEWER} start no answer", "the version before"),
         lambda: (install(), which()))
    update.after_start()
    case("...and it is tried once more", (True, True), lambda: (update.pending() is not None, "once more" in update.news))
    install()
    update.after_start()
    case("...but not a third time", (None, True), lambda: (update.pending(), "skipped" in update.news))

    # 15c. no room for a copy of the working version: nothing is installed, and the update waits
    clear()
    program()
    fake = ready(INSTALL + ["exit 0"])
    with open(PROGRAM / "large.bin", "wb") as f:
        f.truncate(50_000_000)
    real, usage = shutil.disk_usage, shutil.disk_usage(WORK)
    shutil.disk_usage = lambda path: usage._replace(free=250_000_000)
    case("without room for a copy of this version, it isn't installed", (800, False, False),
         lambda: (round(update.missing_room() / 1e6), update.apply(update.pending()), MARK.exists()))
    shutil.disk_usage = real
    case("...but waits for room", (0, True), lambda: (update.missing_room(), update.pending() is not None))

    # 16. the PC is shut down in the middle: Reelcut opens at once, and the update is tried again later
    clear()
    program()
    ready(["ping -n 60 127.0.0.1 > nul", "exit 0"])
    as_reelcut(f"update.apply({json.dumps(update.pending())})")
    case("while an update is being installed, Reelcut knows", NEWER, update.installing)
    pid = MARK.read_text(encoding="utf-8").split()[1]
    subprocess.run(["taskkill", "/F", "/T", "/PID", pid], capture_output=True)
    case("cut off half-way, it no longer keeps Reelcut from opening", (None, False),
         lambda: (update.installing(), MARK.exists()))
    update.after_start()
    case("...and is simply installed the next time", (True, "", {}),
         lambda: (update.pending() is not None, update.news, update.load_state().get("attempts", {})))
    MARK.write_text(f"{NEWER}\n{pid}\nNone", encoding="utf-8")
    case("...nor when its script never ran", None, update.installing)
    MARK.write_text(NEWER, encoding="utf-8")                                 # (as version 0.11.2 wrote it)
    case("a mark of an earlier version counts while it is new", NEWER, update.installing)
    MARK.write_text(version.VERSION, encoding="utf-8")
    case("...but not once that version runs", None, update.installing)

    # 17. the new version loads but fails to start twice: the backup is put back
    program("a version that fails")
    shutil.rmtree(BACKUP, ignore_errors=True)
    shutil.copytree(PROGRAM, BACKUP)
    (BACKUP / "which.txt").write_text("the version before", encoding="utf-8")
    (BACKUP / "backup-version.txt").write_text("0.1.0", encoding="utf-8")
    update.note_start()
    case("one failed start: nothing is put back yet", None, update.should_go_back)
    update.note_start()
    case("two failed starts in a row: the version before is put back", "0.1.0", update.should_go_back)
    late = subprocess.Popen([str(PROGRAM / "Reelcut.exe"), "--stay"])         # started meanwhile: it holds its files
    (BACKUP / "Reelcut.exe").write_bytes((WORK / "pretend.exe").read_bytes() + b"the one before")
    as_reelcut("assert update.go_back(update.should_go_back())")
    case("...and opened", (True, "the version before", "the version before "),
         lambda: (is_gone(MARK), which(), (time.sleep(0.7), started()[-1])[1]))
    case("...with all its files, also when one was in use", (True, True),
         lambda: ((PROGRAM / "Reelcut.exe").read_bytes().endswith(b"the one before"), late.poll() is not None))
    case("...and the failing one is skipped from then on", True, lambda: version.VERSION in update.load_state()["bad"])
    case("...once: there is nothing to go back from", None, update.should_go_back)

srv.shutdown()
shutil.rmtree(WORK, ignore_errors=True)
print(f"All {len(results)} checks passed" if all(results) else f"{results.count(False)} checks FAILED")
sys.exit(0 if all(results) else 1)
