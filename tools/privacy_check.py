"""Stops personal details from being saved to the public GitHub repository.

Checks every file that is about to be saved (git's staged files) for the words listed in
privacy-words.txt (one per line; a private file that is never uploaded) and for this Windows
user name. Run it before every commit:  python tools/privacy_check.py
"""
import getpass
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    words = {getpass.getuser()}
    words_file = ROOT / "privacy-words.txt"
    if words_file.exists():
        words |= {w.strip() for w in words_file.read_text(encoding="utf-8").splitlines() if w.strip()}
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    found = []
    for name in staged:
        data = subprocess.run(["git", "show", f":{name}"], cwd=ROOT, capture_output=True, check=True).stdout
        text = data.decode("latin-1").lower()
        found += [f"{name}: '{w}'" for w in words if w.lower() in text]
    if found:
        print("Personal details found in files about to be saved:")
        print("\n".join("  " + f for f in found))
        return 1
    print(f"Privacy check passed ({len(staged)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
