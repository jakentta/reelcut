"""Downloads the helper programs Reelcut runs with into runtime\\ (never uploaded to GitHub):

- runtime\\ollama  - Ollama, the engine that runs the AI model on the graphics card (MIT licence)
- runtime\\ffmpeg  - FFmpeg, LGPL build with NVIDIA decoding and encoding (LGPL 2.1 or later)

    python tools/get_runtime.py
"""
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime"

OLLAMA_VERSION = "v0.40.21"
OLLAMA_URL = f"https://github.com/ollama/ollama/releases/download/{OLLAMA_VERSION}/ollama-windows-amd64.zip"
FFMPEG_URL = ("https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
              "ffmpeg-n8.1-latest-win64-lgpl-8.1.zip")


def download(url: str, dest: Path) -> None:
    print(f"Downloading {url.rsplit('/', 1)[-1]} ...")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:,.0f} of {total / 1e6:,.0f} MB", end="", flush=True)
    print()


def main() -> int:
    RUNTIME.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if not (RUNTIME / "ollama" / "ollama.exe").exists():
            z = tmp / "ollama.zip"
            download(OLLAMA_URL, z)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(RUNTIME / "ollama")
        if not (RUNTIME / "ffmpeg" / "bin" / "ffmpeg.exe").exists():
            z = tmp / "ffmpeg.zip"
            download(FFMPEG_URL, z)
            unpacked = tmp / "ffmpeg"
            with zipfile.ZipFile(z) as zf:
                zf.extractall(unpacked)
            inner = next(p for p in unpacked.iterdir() if p.is_dir())
            shutil.move(str(inner), str(RUNTIME / "ffmpeg"))
    print("Ready:", RUNTIME / "ollama" / "ollama.exe", "and", RUNTIME / "ffmpeg" / "bin" / "ffmpeg.exe")
    return 0


if __name__ == "__main__":
    sys.exit(main())
