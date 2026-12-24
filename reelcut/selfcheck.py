"""Checks that this copy of Reelcut has everything it needs and works on this PC.

    Reelcut.exe --self-check REPORT [CLIP]
    python -m reelcut --self-check REPORT [CLIP]

Writes what it finds to the file REPORT, one line per check, and returns 0 when every check
passed. With a CLIP (any video), it also reads the clip, takes a still from it, plays it and makes
a short test video from it (in a temporary folder, deleted afterwards; the clip itself is only
read). Used to test a freshly built program before it is released (build.ps1), and useful when
something doesn't work on someone's PC: the report says which part is missing.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from . import paths
from .media import NO_WINDOW
from .version import VERSION

PORT = paths.OLLAMA_PORT + 2       # a separate AI engine, so it is the one in this program that is tested


def main(args: list[str]) -> int:
    if not args:
        return 2
    report = Path(args[0])
    clip_path = Path(args[1]) if len(args) > 1 else None
    lines: list[str] = [f"Reelcut {VERSION} self-check, {time.strftime('%Y-%m-%d %H:%M')}", ""]
    failed = 0

    def check(name: str, fn) -> object:
        nonlocal failed
        t = time.time()
        try:
            detail = fn()
            lines.append(f"ok      {name}: {detail}  ({time.time() - t:.1f} s)")
        except Exception as e:       # noqa: BLE001 - every problem goes in the report
            failed += 1
            detail = None
            where = traceback.extract_tb(e.__traceback__)[-1]
            lines.append(f"FAILED  {name}: {type(e).__name__}: {e}  [{Path(where.filename).name}:{where.lineno}]")
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return detail

    check("program", lambda: (f"{'built program' if getattr(sys, 'frozen', False) else 'source code'}, "
                              f"Python {sys.version.split()[0]}, helpers in {paths.runtime_dir()}"))
    check("video tools", _video_tools)
    check("music lists", _music_lists)
    check("speech finder", _speech_finder)
    check("AI engine", _ai_engine)
    check("updates", _updates)
    if clip_path is not None:
        clip = check("reading the clip", lambda: _probe(clip_path))
        if clip is not None:
            from . import media
            c = media.probe(clip_path)
            check("a still from the clip", lambda: _still(c))
            check("playing the clip", lambda: _play(clip_path))
            check("making a short video", lambda: _render(c))
            check("converting flat footage", lambda: _convert(c))
    lines += ["", "Everything works." if not failed else f"{failed} check(s) failed."]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if not failed else 1


def _updates() -> str:
    """The signature check that every update must pass works (its library is in the program)."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from . import update
    if update.verify(b"a manifest", Ed25519PrivateKey.generate().sign(b"a manifest")):
        raise RuntimeError("an update signed with another key was accepted")
    where = update.install_dir()
    return (f"signatures are checked; installed in {where}, so it updates itself" if where else
            "signatures are checked; not installed by Setup, so it never updates itself")


def _run(args: list[str], timeout: float = 60) -> str:
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout) else
                           f"exit code {r.returncode}")
    return r.stdout


def _video_tools() -> str:
    ffmpeg, ffprobe = paths.ffmpeg_tool("ffmpeg"), paths.ffmpeg_tool("ffprobe")
    version = _run([str(ffmpeg), "-version"]).split()[2]
    _run([str(ffprobe), "-version"])
    encoders = _run([str(ffmpeg), "-hide_banner", "-encoders"])
    nvenc = [e for e in ("hevc_nvenc", "h264_nvenc") if e in encoders]
    if not nvenc:
        raise RuntimeError("this ffmpeg has no NVIDIA encoders")
    return f"ffmpeg {version} with {', '.join(nvenc)}"


def _music_lists() -> str:
    from . import library
    counts = []
    for f in (library.FREEPD_LIST, library.CC0_LIST):
        counts.append(len(json.loads(f.read_text(encoding="utf-8"))["pieces"]))
    credited = len(json.loads(library.CREDITED_LIST.read_text(encoding="utf-8"))["pieces"])
    return f"{sum(counts)} songs that need no credit, {credited} that need one"


def _speech_finder() -> str:
    import onnxruntime
    from . import saidtab, sound, words                 # noqa: F401 - (that they are in the program)
    if not sound.model_path().exists():
        return f"onnxruntime {onnxruntime.__version__}; the speech finder itself is downloaded when first needed"
    sound.SpeechFinder()
    return f"onnxruntime {onnxruntime.__version__}, speech finder loaded"


def _ai_engine() -> str:
    from . import ai
    server = ai.OllamaServer(port=PORT)
    server.start()
    try:
        version = server._call("/api/version").get("version", "?")
        models = sorted(m for m in server.installed() if "instruct" in m) or sorted(server.installed())
        if not models:
            return f"Ollama {version} runs; no AI model yet (the window downloads it the first time)"
        model = models[0]
        answer = server._call("/api/generate", {"model": model, "prompt": "Reply with the word OK.", "stream": False,
                                                "think": False, "options": {"num_predict": 5, "temperature": 0}},
                              timeout=300).get("response", "").strip()
        share = server.gpu_share(model)
        server.unload(model)
        if not share:
            raise RuntimeError(f"{model} answered ({answer!r}), but on the processor, not the graphics card")
        return f"Ollama {version}, {model} answered {answer[:20]!r}, {share:.0%} of it on the graphics card"
    finally:
        server.stop()


def _probe(path: Path) -> str:
    from . import media
    return media.probe(path).describe()


def _still(clip) -> str:
    from . import stills
    got = stills.pull(clip)
    return f"{len(got.times)} stills"


def _play(path: Path) -> str:
    from PySide6.QtCore import QEventLoop, QTimer, QUrl
    from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])    # the player needs one
    player, sink = QMediaPlayer(), QVideoSink()
    frames = []
    sink.videoFrameChanged.connect(lambda f: frames.append(f.isValid()))
    player.setVideoSink(sink)
    player.setSource(QUrl.fromLocalFile(str(path)))
    player.play()
    loop, timer, start = QEventLoop(), QTimer(), time.time()
    timer.timeout.connect(lambda: (sum(frames) >= 30 or player.error() != QMediaPlayer.Error.NoError
                                   or time.time() - start > 30) and loop.quit())
    timer.start(100)
    loop.exec()
    player.stop()
    app.processEvents()
    if player.error() != QMediaPlayer.Error.NoError:
        raise RuntimeError(player.errorString())
    if sum(frames) < 30:
        raise RuntimeError(f"only {sum(frames)} pictures shown in {time.time() - start:.0f} s")
    return f"{sum(frames)} pictures shown"


def _convert(clip) -> str:
    """Treats the clip as flat (D-Log M) footage, with a conversion file that changes nothing, and adds
    two looks and film's halation, glow and grain: the colours mean nothing, but every step that real
    flat footage needs is done."""
    from dataclasses import replace
    from . import film, looks, media, render
    flat = replace(clip, log="D-Log M", transfer="bt709", primaries="bt709", matrix="bt709")
    kept = paths.looks_dir
    with tempfile.TemporaryDirectory(prefix="reelcut-check-") as tmp:
        cube = Path(tmp) / "nothing.cube"
        cube.write_text("LUT_3D_SIZE 2\n" + "\n".join(f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
        paths.looks_dir = lambda: Path(tmp)                  # not among the user's own files
        try:
            flat = looks.convert(flat, looks.add_cube(cube), cube.stem)
            t0 = min(1.0, clip.duration / 4)
            out = render.render([render.Shot(flat, t0, t0 + 1.5)], Path(tmp) / "check.mp4", render.RenderOptions(
                width=1280, height=720, transition=0, fade_in=0, fade_out=0,
                grade=looks.Grade.of("warm", ("cinematic", 0.5), **film.USUAL)))
            made = media.probe(out)
        finally:
            paths.looks_dir = kept
            if flat.conversion:
                for f in paths.luts_dir().glob(f"convert-*{flat.conversion}"):
                    f.unlink(missing_ok=True)
    if made.duration < 1.2 or made.transfer != "bt709":
        raise RuntimeError(f"the test video came out wrong: {made.describe()}, labelled {made.transfer or 'nothing'}")
    return f"{made.duration:.1f} s, {made.width}x{made.height} {made.codec}, with looks and grain"


def _render(clip) -> str:
    from . import looks, media, render
    t0 = min(1.0, clip.duration / 4)
    shots = [render.Shot(clip, t0, t0 + 1.5), render.Shot(clip, t0 + 2.0, t0 + 3.5)]
    opts = render.RenderOptions(width=1920, height=1080, transition=0.5, fade_in=0.3, fade_out=0.3,
                                hdr=render.can_be_hdr(shots), grade=looks.Grade.of("natural"))
    with tempfile.TemporaryDirectory(prefix="reelcut-check-") as tmp:
        out = render.render(shots, Path(tmp) / "check.mp4", opts)
        made = media.probe(out)
        if made.duration < 2.0:
            raise RuntimeError(f"the test video is only {made.duration:.2f} s long")
        return f"{made.duration:.1f} s, {made.width}x{made.height} {made.codec}{', HDR' if opts.hdr else ''}"
