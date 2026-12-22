"""Starts Reelcut. PyInstaller builds Reelcut.exe from this file (see build.ps1);
`python -m reelcut` does the same from the source code."""
import sys

if __name__ == "__main__":
    try:
        from reelcut.start import main
    except Exception:
        if "--can-start" in sys.argv:          # the update script asks, and nobody is there to read a message
            sys.exit(1)
        raise
    sys.exit(main())
