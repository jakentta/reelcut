"""Writes THIRD-PARTY-NOTICES.txt: the licences of every open-source part shipped with Reelcut.
Usage: make_notices.py <output file> <program folder>

The program folder is the built one (dist\\Reelcut): the helpers' own licence files are read from
its runtime folder, and the FFmpeg version from the ffmpeg.exe in it."""
import importlib.metadata as md
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIC = ROOT / "licenses"
LINE = "=" * 78

# Python packages inside the program (build-only tools are not listed)
BUNDLED = ["numpy", "opencv-python-headless", "pillow", "PySide6_Essentials", "PySide6_Addons", "shiboken6",
           "onnxruntime", "flatbuffers", "protobuf", "pyinstaller"]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def dist_licenses(name: str):
    d = md.distribution(name)
    meta = d.metadata
    lic = meta.get("License-Expression") or meta.get("License") or ""
    if not lic or len(lic) > 80:
        lic = "; ".join(c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License"))
    files = sorted({Path(str(d.locate_file(f))) for f in d.files or []
                    if ".dist-info" in str(f) and any(k in Path(str(f)).name.upper()
                                                       for k in ("LICENSE", "LICENCE", "COPYING", "NOTICE"))})
    return d.version, lic, files


def main(out: str, program: str) -> None:
    prog = Path(program)
    parts = [
        "REELCUT - THIRD-PARTY NOTICES",
        "",
        "Reelcut is built with the open-source components listed below. Each is used under its own",
        "licence, reproduced here or included as a file in the program folder. Reelcut itself is free",
        "to use (MIT licence).",
        "",
    ]
    for name in BUNDLED:
        ver, lic, files = dist_licenses(name)
        parts += [LINE, f"{name} {ver}  -  licence: {lic or 'see below'}", LINE]
        if name == "pyinstaller":
            parts.append("Only the PyInstaller start-up program (bootloader) is included. Its GPL licence has an "
                         "exception that allows it to be used in programs under any licence.")
        if name.startswith(("PySide6", "shiboken6")):
            parts += ["Qt for Python, used under the GNU LGPL 3.0 (text at the end of this file), as separate,",
                      "replaceable libraries in the _internal folder. Source code: https://code.qt.io/cgit/pyside/",
                      f"pyside-setup.git/tag/?h=v{ver} and https://download.qt.io/official_releases/qt/", ""]
            files = []                    # (only a pointer to the commercial licence, which isn't used)
        if name == "onnxruntime":
            pkg = Path(md.distribution(name).locate_file("onnxruntime"))
            files = [f for f in (pkg / "LICENSE", pkg / "ThirdPartyNotices.txt") if f.exists()]
        if name == "opencv-python-headless":
            parts += ["(Its FFmpeg-based video library is left out of Reelcut; Reelcut uses its own FFmpeg.)", ""]
        for f in files:
            parts += [f"--- {f.name} ---", read(f), ""]

    py_lic = Path(sys.base_prefix) / "LICENSE.txt"
    parts += [LINE, f"Python {sys.version.split()[0]}  -  licence: PSF License (includes the licences of parts "
              "Python bundles, such as OpenSSL, zlib and libffi)", LINE, read(py_lic), ""]

    ollama = prog / "runtime" / "ollama" / "lib" / "ollama"
    parts += [LINE, "Ollama (runs the AI model on the graphics card, runtime\\ollama)  -  licence: MIT", LINE,
              "Source code: https://github.com/ollama/ollama", "", read(LIC / "ollama-LICENSE.txt"), "",
              "Ollama includes llama.cpp, cpp-httplib and Go, whose licences are in the same folder:",
              *[f"  runtime\\ollama\\lib\\ollama\\{f.name}" for f in sorted(ollama.glob("*LICENSE*"))], "",
              "It also includes NVIDIA's CUDA runtime and cuBLAS libraries (runtime\\ollama\\lib\\ollama\\cuda_v12",
              "and cuda_v13), redistributed under the NVIDIA CUDA Toolkit End User License Agreement:",
              "https://docs.nvidia.com/cuda/eula/", ""]

    ffmpeg = prog / "runtime" / "ffmpeg" / "bin" / "ffmpeg.exe"
    first = subprocess.run([str(ffmpeg), "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    parts += [LINE, "FFmpeg (reads and makes the videos, runtime\\ffmpeg)  -  licence: GNU LGPL 3.0", LINE,
              first, "Built by BtbN (https://github.com/BtbN/FFmpeg-Builds), the LGPL build: separate programs",
              "(ffmpeg.exe, ffprobe.exe) that Reelcut runs. Source code: https://github.com/FFmpeg/FFmpeg and",
              "the build recipe at https://github.com/BtbN/FFmpeg-Builds. Licence text: runtime\\ffmpeg\\LICENSE.txt",
              "and at the end of this file.", ""]

    parts += [LINE, "Downloaded when first needed (not included in the program)", LINE,
              "- The AI model, Qwen3-VL by the Qwen team (Alibaba Cloud): Apache 2.0 licence,",
              "  https://huggingface.co/Qwen. Downloaded through Ollama the first time Reelcut starts.",
              "- Silero VAD 6.3, which finds speech in the clips' sound: MIT licence,",
              "  https://github.com/snakers4/silero-vad",
              "- Parakeet TDT 0.6B v3 by NVIDIA, which writes down what is said (only if you turn that on):",
              "  licence CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
              "  https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3, converted to ONNX and to 8 bits by istupakov:",
              "  https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx",
              "- Music, when you choose it: each song's own licence is shown when you choose it and saved next",
              "  to the video.", ""]

    parts += [LINE, "GNU LESSER GENERAL PUBLIC LICENSE, version 3", LINE, read(LIC / "LGPL-3.0.txt"), ""]
    parts += [LINE, "GNU GENERAL PUBLIC LICENSE, version 3 (which the LGPL builds on)", LINE,
              read(LIC / "GPL-3.0.txt"), ""]
    Path(out).write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\r\n")
    print(f"wrote {out} ({Path(out).stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
