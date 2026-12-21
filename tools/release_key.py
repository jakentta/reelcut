"""Creates (once) the secret key that signs Reelcut's updates, and prints its public half.

    python tools/release_key.py

The secret key is kept OUTSIDE the project, in %USERPROFILE%\\.reelcut-release\\signing_key.pem.
Keep a copy somewhere safe (a USB stick): if it is lost, installed copies of Reelcut can no longer
be updated automatically (a new key means everyone installs the next version by hand once). Never
put it in the project folder, in a build, or on GitHub. To make releases on another PC, copy the
file to the same place there.
"""
import os
import sys

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

KEY_DIR = os.path.join(os.path.expanduser("~"), ".reelcut-release")
KEY_PATH = os.path.join(KEY_DIR, "signing_key.pem")


def load():
    with open(KEY_PATH, "rb") as f:
        return serialization.load_pem_private_key(f.read(), password=None)


def public_hex(key) -> str:
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def main() -> int:
    if os.path.exists(KEY_PATH):
        print("The key already exists (not changed):", KEY_PATH)
    else:
        os.makedirs(KEY_DIR, exist_ok=True)
        key = Ed25519PrivateKey.generate()
        pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())
        with open(KEY_PATH, "xb") as f:
            f.write(pem)
        print("New signing key made:", KEY_PATH)
    print("Public key (goes into reelcut/version.py):", public_hex(load()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
