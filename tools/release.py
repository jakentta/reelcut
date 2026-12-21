"""Prepares (and, when asked, publishes) a Reelcut release with what automatic updates need.

    python tools/release.py                    signs dist\\manifest.json for the built installer
    python tools/release.py --publish --notes "What is new"
                                               ...and publishes it on GitHub (asks first)

Every release carries the installer, `manifest.json` (its version, size and SHA-256 fingerprint)
and `manifest.json.sig`, the manifest's signature made with the secret key from release_key.py.
Installed copies of Reelcut take an update only when that signature matches the public key built
into them (reelcut/version.py) and the downloaded installer matches the fingerprint.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reelcut import version  # noqa: E402
import release_key  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_release(ver: str, setup: Path, out_dir: Path, notes: str = "", key=None) -> list[Path]:
    """Writes manifest.json and manifest.json.sig into out_dir (with the installer, copied there if
    it isn't already). Returns the three files."""
    key = key or release_key.load()
    if release_key.public_hex(key) != version.UPDATE_PUBLIC_KEY:
        raise SystemExit("The signing key doesn't match the public key in reelcut/version.py: stopping.")
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{version.APP_NAME}-Setup-{ver}.exe"
    dest = out_dir / name
    if Path(setup).resolve() != dest.resolve():
        shutil.copy2(setup, dest)
    manifest = {"app": version.APP_NAME, "version": ver, "setup": name, "size": dest.stat().st_size,
                "sha256": sha256(dest), "notes": notes, "published": datetime.date.today().isoformat()}
    data = json.dumps(manifest, indent=1).encode("utf-8")
    (out_dir / "manifest.json").write_bytes(data)
    (out_dir / "manifest.json.sig").write_bytes(key.sign(data))
    return [dest, out_dir / "manifest.json", out_dir / "manifest.json.sig"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    ver = version.VERSION
    setup = ROOT / "dist" / f"{version.APP_NAME}-Setup-{ver}.exe"
    if not setup.exists():
        raise SystemExit(f"Not built yet: {setup}  (run build.ps1 first)")
    files = make_release(ver, setup, ROOT / "dist", a.notes)
    print("Ready to publish:")
    for f in files:
        print(f"   {f.name}  {f.stat().st_size:,} bytes")
    if not a.publish:
        return 0
    if input(f"Publish Reelcut {ver} publicly on GitHub ({version.UPDATE_REPO})? Type yes: ") != "yes":
        print("Not published.")
        return 0
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()             # (GitHub wants the full commit id)
    subprocess.run(["gh", "release", "create", f"v{ver}", "--repo", version.UPDATE_REPO, "--target", commit,
                    "--title", f"{version.APP_NAME} {ver}", "--notes", a.notes or f"Reelcut {ver}",
                    *map(str, files)], check=True)
    print(f"Published: https://github.com/{version.UPDATE_REPO}/releases/tag/v{ver}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
