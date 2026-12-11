"""Starts Reelcut. PyInstaller builds Reelcut.exe from this file (see build.ps1);
`python -m reelcut` does the same from the source code."""
import sys

from reelcut.app import main

if __name__ == "__main__":
    sys.exit(main())
