"""Makes git check every commit message for personal details (see privacy_check.py).

Run once in each copy of the repository:  python tools/install_hooks.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOOK = ROOT / ".git" / "hooks" / "commit-msg"

HOOK.write_text('#!/bin/sh\nexec ".venv/Scripts/python.exe" tools/privacy_check.py "$1"\n', encoding="utf-8", newline="\n")
print(f"Installed: {HOOK.relative_to(ROOT)}")
