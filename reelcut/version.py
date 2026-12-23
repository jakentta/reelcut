"""Reelcut's name, version and where its updates come from: shown in the window, the installer and
the program's file properties. Change VERSION for every release."""
APP_NAME = "Reelcut"
VERSION = "0.14.0"

# Releases are published on GitHub; an installed Reelcut looks for newer versions there (update.py).
UPDATE_REPO = "jakentta/reelcut"

# The public half of the key that signs every update. Reelcut refuses any update whose signature
# doesn't match, so nobody else can pass off a fake one. (The secret half never leaves the PC the
# releases are made on: see tools/release_key.py.)
UPDATE_PUBLIC_KEY = "070b19b3c72599ec04e9bae053a542c3f6732b295fce1dc74db91e8713453f3a"


def parse(v) -> tuple[int, ...]:
    """"0.10.2" -> (0, 10, 2), for comparing versions; (0,) for anything else."""
    try:
        return tuple(int(x) for x in str(v).strip().lstrip("v").split("."))
    except ValueError:
        return (0,)
