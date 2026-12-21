"""Automatic updates, the way Panshow does them.

  1. A minute after an installed Reelcut starts (and then twice a day while it runs), it downloads
     `manifest.json` and its signature `manifest.json.sig` from the newest GitHub release. The
     signature must match the public key in version.py, or nothing happens.
  2. If the manifest names a newer version, the installer it names is downloaded in the background
     (it is about 1.7 GB, so a download that was cut off carries on where it stopped) and its SHA-256
     fingerprint compared with the signed manifest. Only then is it "ready".
  3. When Reelcut is closed, a ready update is installed silently: a small hidden PowerShell script
     waits for Reelcut to close, copies the program folder to a backup, checks the installer's
     fingerprint once more and runs it. (Started meanwhile, Reelcut says so, closes, and opens
     again by itself once the update is in.)
  4. If the new version then fails to start twice in a row, the backup is put back and that
     version is skipped. Once the new version has started properly, the backup (about 3 GB) goes.

The "Check for updates" button does steps 1 and 2 at once, and its "Update now" closes Reelcut, installs
the update and opens Reelcut again.

Only a copy installed by the setup program updates itself; one run from its source folder never
does. Nothing about the user, their clips or their videos is sent: just ordinary requests for the
files. Files live in %USERPROFILE%\\.reelcut\\updates (the uninstaller removes that folder).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import paths, version

log = logging.getLogger(__name__)

MANIFEST = "manifest.json"
MAX_SETUP_BYTES = 2_500_000_000          # (GitHub takes files up to 2 GB)
HIDDEN_CONSOLE = 0x08000000 | 0x00000200  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: PowerShell needs a console
FIRST_CHECK = 60.0                        # seconds after starting
EVERY = 12 * 3600.0                       # then this often
_one_at_a_time = threading.Lock()         # the twice-a-day check and the button never download at once


class Cancelled(Exception):
    pass


# ------------------------------------------------------------------ files and state
def updates_dir() -> Path:
    d = paths.data_dir() / "updates"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _state_path() -> Path:
    return updates_dir() / "state.json"


def load_state() -> dict:
    try:
        s = json.loads(_state_path().read_text(encoding="utf-8"))
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(s: dict) -> None:
    tmp = _state_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1), encoding="utf-8")
    os.replace(tmp, _state_path())


def _mark_bad(s: dict, ver: str, why: str) -> None:
    bad = s.setdefault("bad", [])
    if ver not in bad:
        bad.append(ver)
    log.warning("update %s will be skipped: %s", ver, why)


def _sha256(path: Path, start=None) -> str:
    h = start or hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ download side
def base_url() -> str:
    # REELCUT_UPDATE_URL is only for testing; the signature check applies to any address.
    return os.environ.get("REELCUT_UPDATE_URL") or \
        f"https://github.com/{version.UPDATE_REPO}/releases/latest/download/"


def wanted() -> bool:
    """Whether this copy looks for updates at all: only one installed by the setup program (or a
    test pointing it at its own address)."""
    return install_dir() is not None or bool(os.environ.get("REELCUT_UPDATE_URL"))


def _open(url: str, offset: int = 0):
    headers = {"User-Agent": f"{version.APP_NAME}/{version.VERSION}"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30)


def _fetch(url: str, limit: int) -> bytes:
    with _open(url) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"file too large: {url}")
    return data


def verify(data: bytes, signature: bytes) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(version.UPDATE_PUBLIC_KEY))
    try:
        key.verify(signature, data)
        return True
    except InvalidSignature:
        return False


def check_and_download(progress=None, cancel=None) -> str | None:
    """Looks for a newer version and downloads it. Returns the new version once it is ready, or None.
    progress(version, bytes so far, bytes in all) is called as it downloads; cancel() stops it
    (what was downloaded is kept, and the next try carries on from there)."""
    return check(progress, cancel)[0]


def check(progress=None, cancel=None) -> tuple[str | None, str]:
    """check_and_download(), also saying in plain words how it went (for the "Check for updates" button).
    Raises an error when GitHub can't be reached."""
    with _one_at_a_time:
        return _check(progress, cancel)


def _check(progress, cancel) -> tuple[str | None, str]:
    base = base_url()
    try:
        data = _fetch(base + MANIFEST, 64 * 1024)
    except urllib.error.HTTPError as ex:
        if ex.code == 404:              # a release from before automatic updates
            log.info("update check: the newest release has no manifest")
            return None, f"Reelcut {version.VERSION} is the newest version."
        raise
    sig = _fetch(base + MANIFEST + ".sig", 1024)
    if not verify(data, sig):
        log.warning("update check: the signature does NOT match, so this update is ignored")
        return None, "A new version was found, but it is not signed by Reelcut's maker, so it was left alone."
    m = json.loads(data.decode("utf-8"))
    new = str(m.get("version", ""))
    if m.get("app") != version.APP_NAME or version.parse(new) <= version.parse(version.VERSION):
        log.info("update check: up to date (%s, newest %s)", version.VERSION, new or "?")
        return None, f"Reelcut {version.VERSION} is the newest version."
    s = load_state()
    if new in s.get("bad", []):
        log.info("update check: %s is marked as not working, so it is skipped", new)
        return None, f"Reelcut {new} did not start properly on this PC before, so it is skipped."
    setup = os.path.basename(str(m["setup"]))
    size, sha = int(m["size"]), str(m["sha256"]).lower()
    if not setup.lower().endswith(".exe") or not 0 < size < MAX_SETUP_BYTES or len(sha) != 64:
        log.warning("update check: the manifest looks wrong, so it is ignored")
        return None, "A new version was found, but its details look wrong, so it was left alone."
    path = updates_dir() / setup
    ready = s.get("ready") or {}
    if ready.get("version") == new and ready.get("sha256") == sha and _unchanged(ready, path):
        return new, f"Reelcut {new} is downloaded."

    # Carry on with a download that was cut off, if it is of the same file.
    part = path.with_name(path.name + ".part")
    h = hashlib.sha256()
    got = 0
    if part.exists() and s.get("downloading") == {"file": setup, "size": size, "sha256": sha}:
        got = part.stat().st_size
        if got > size:
            got = 0
        else:
            _sha256(part, h)
    if not got:
        h = hashlib.sha256()
        part.unlink(missing_ok=True)
    s["downloading"] = {"file": setup, "size": size, "sha256": sha}
    save_state(s)
    log.info("update: downloading %s %s (%.0f MB%s)", version.APP_NAME, new, size / 1e6,
             f", from {got / 1e6:.0f} MB on" if got else "")
    with _open(base + setup, got) as r:
        if got and r.status != 206:              # the server sends it all again: start afresh
            got, h = 0, hashlib.sha256()
            part.unlink(missing_ok=True)
        with open(part, "ab") as f:
            while True:
                if cancel and cancel():
                    raise Cancelled
                block = r.read(1 << 18)
                if not block:
                    break
                got += len(block)
                if got > size:
                    raise ValueError("the download is larger than announced")
                h.update(block)
                f.write(block)
                if progress:
                    progress(new, got, size)
                time.sleep(0.0005)              # gentle with the PC while a video is being made
    if got != size or h.hexdigest() != sha:
        part.unlink(missing_ok=True)
        s = load_state()
        s.pop("downloading", None)
        save_state(s)
        log.warning("update: the download did not match its fingerprint, so it was thrown away")
        return None, "The download did not match its fingerprint, so it was thrown away. Try again later."
    os.replace(part, path)
    s = load_state()
    s.pop("downloading", None)
    old = (s.get("ready") or {}).get("file")
    if old and old != setup:
        (updates_dir() / os.path.basename(old)).unlink(missing_ok=True)
    st = path.stat()
    s["ready"] = {"version": new, "file": setup, "sha256": sha, "size": st.st_size, "mtime": st.st_mtime_ns,
                  "notes": str(m.get("notes", ""))[:2000]}
    save_state(s)
    log.info("update %s downloaded and checked; it installs when Reelcut is closed", new)
    return new, f"Reelcut {new} is downloaded."


# ------------------------------------------------------------------ install side
def install_dir() -> Path | None:
    """The installed program's folder, or None when this copy wasn't installed by the setup program."""
    if not getattr(sys, "frozen", False):
        return None
    d = Path(sys.executable).resolve().parent
    if (d / "unins000.exe").exists() and (d / f"{version.APP_NAME}.exe").exists():
        return d
    return None


def _unchanged(r: dict, path: Path) -> bool:
    """Whether the checked installer is still the file it was (its fingerprint is checked again
    just before it runs: reading 1.7 GB at every start would take seconds)."""
    try:
        st = path.stat()
    except OSError:
        return False
    return st.st_size == r.get("size") and st.st_mtime_ns == r.get("mtime")


def pending() -> dict | None:
    """The downloaded update waiting to be installed: None if there is none."""
    s = load_state()
    r = s.get("ready")
    if not r:
        return None
    path = updates_dir() / os.path.basename(r.get("file", ""))
    if version.parse(r.get("version")) <= version.parse(version.VERSION) or r.get("version") in s.get("bad", []):
        return None
    if not _unchanged(r, path):
        return None
    return dict(r, path=str(path))


def _marker() -> Path:
    return updates_dir() / "installing.txt"


def installing() -> str | None:
    """The version being installed right now (by the script apply() started), or None. When Reelcut
    is started meanwhile, it asks the script to open it again afterwards and closes."""
    try:
        m = _marker()
        if install_dir() is None or time.time() - m.stat().st_mtime > 20 * 60:     # a stale mark
            return None
        return m.read_text(encoding="utf-8").strip() or "?"
    except OSError:
        return None


def open_afterwards() -> None:
    (updates_dir() / "open-afterwards.txt").write_text("yes", encoding="utf-8")


def _ps(text: str) -> str:
    return "'" + str(text).replace("'", "''") + "'"


def apply(r: dict) -> bool:
    """Installs update `r` (from pending()) once Reelcut has closed: starts a hidden script that
    waits for this process to end, backs up the program folder and runs the silent installer.
    Returns True when it was started."""
    d = install_dir()
    if d is None:
        return False
    s = load_state()
    tries = s.setdefault("attempts", {})
    n = tries.get(r["version"], 0)
    if n >= 2:
        _mark_bad(s, r["version"], "installing it failed twice")
        save_state(s)
        return False
    tries[r["version"]] = n + 1
    save_state(s)
    backup = updates_dir() / "backup"
    script = updates_dir() / "install-update.ps1"
    again = updates_dir() / "open-afterwards.txt"
    args = ",".join(_ps(a) for a in ("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", "/CLOSEAPPLICATIONS"))
    script.write_text(
        f"Wait-Process -Id {os.getpid()} -Timeout 120 -ErrorAction SilentlyContinue\n"
        # The working version first, so that it can be put back if the new one doesn't start.
        f"Remove-Item -LiteralPath {_ps(backup / 'backup-version.txt')} -ErrorAction SilentlyContinue\n"
        f"robocopy {_ps(d)} {_ps(backup)} /MIR /R:2 /W:1 /NFL /NDL /NJH /NJS /NP | Out-Null\n"
        f"if ($LASTEXITCODE -lt 8) {{ Set-Content -LiteralPath {_ps(backup / 'backup-version.txt')} "
        f"-Value {_ps(version.VERSION)} }}\n"
        # The same file that was checked when it was downloaded, or nothing is installed.
        f"if ((Get-FileHash -Algorithm SHA256 -LiteralPath {_ps(r['path'])}).Hash -eq {_ps(r['sha256'])}) {{\n"
        f"  Start-Process -FilePath {_ps(r['path'])} -ArgumentList {args} -Wait\n"
        f"}}\n"
        f"Remove-Item -LiteralPath {_ps(_marker())} -ErrorAction SilentlyContinue\n"
        f"if (Test-Path -LiteralPath {_ps(again)}) {{\n"
        f"  Remove-Item -LiteralPath {_ps(again)}\n"
        f"  Start-Process -FilePath {_ps(d / (version.APP_NAME + '.exe'))}\n"
        f"}}\n", encoding="utf-8")
    again.unlink(missing_ok=True)
    _marker().write_text(r["version"], encoding="utf-8")
    log.info("installing update %s once Reelcut has closed", r["version"])
    subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
                      "-File", str(script)], cwd=str(updates_dir()), creationflags=HIDDEN_CONSOLE, close_fds=True)
    return True


def after_start() -> None:
    """Tidies up once a new version runs: its installer is no longer needed."""
    s = load_state()
    r = s.get("ready")
    if r and version.parse(r.get("version")) <= version.parse(version.VERSION):
        (updates_dir() / os.path.basename(r.get("file", ""))).unlink(missing_ok=True)
        s.pop("ready", None)
        s.get("attempts", {}).pop(r.get("version"), None)
        save_state(s)
        log.info("now running version %s", version.VERSION)


# ------------------------------------------------------------------ starting, and going back
def _health_path() -> Path:
    return updates_dir() / "health.json"


def note_start() -> None:
    """Called just before the window opens: counts a start that hasn't (yet) worked."""
    h = {}
    try:
        h = json.loads(_health_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if h.get("version") != version.VERSION:
        h = {"version": version.VERSION, "failed_starts": 0}
    h["failed_starts"] = int(h.get("failed_starts", 0)) + 1      # cleared again by note_ok()
    _health_path().write_text(json.dumps(h), encoding="utf-8")


def note_ok() -> None:
    """Called once the window is up: this version starts, so the backup of the one before can go."""
    _health_path().write_text(json.dumps({"version": version.VERSION, "failed_starts": 0}), encoding="utf-8")
    backup = updates_dir() / "backup"
    try:
        old = (backup / "backup-version.txt").read_text(encoding="utf-8").strip()
    except OSError:
        old = None
    if backup.is_dir() and (old is None or version.parse(old) < version.parse(version.VERSION)):
        shutil.rmtree(backup, ignore_errors=True)
        log.info("the backup of the previous version is no longer needed: removed")


def maybe_roll_back() -> bool:
    """If this version failed to start twice and a backup of an older one is there, puts it back.
    Returns True when that was started (the caller then quits)."""
    d = install_dir()
    if d is None:
        return False
    try:
        h = json.loads(_health_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if h.get("version") != version.VERSION or int(h.get("failed_starts", 0)) < 2:
        return False
    backup = updates_dir() / "backup"
    try:
        old = (backup / "backup-version.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return False
    if version.parse(old) >= version.parse(version.VERSION) or not (backup / f"{version.APP_NAME}.exe").exists():
        return False
    s = load_state()
    _mark_bad(s, version.VERSION, "it did not start twice in a row")
    save_state(s)
    _health_path().unlink(missing_ok=True)
    exe = d / f"{version.APP_NAME}.exe"
    script = updates_dir() / "roll-back.ps1"
    script.write_text(
        f"Wait-Process -Id {os.getpid()} -Timeout 60 -ErrorAction SilentlyContinue\n"
        f"robocopy {_ps(backup)} {_ps(d)} /MIR /XF backup-version.txt /R:3 /W:1 /NFL /NDL /NJH /NJS /NP | Out-Null\n"
        f"Start-Process -FilePath {_ps(exe)}\n", encoding="utf-8")
    log.warning("version %s did not start twice; going back to %s", version.VERSION, old)
    subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
                      "-File", str(script)], creationflags=HIDDEN_CONSOLE, close_fds=True)
    return True
