"""Small low-resolution copies of every clip, only for previewing (brief section 6.7).

Made on the graphics card while the AI looks at the footage, cached, and used for playing a shot,
for the picture at a yellow bar while it is pulled, and for the Preview of the whole edit. The final
video always comes from the original clips. The copies are 960x540 at 30 frames per second, already
in normal colour, with a keyframe every half second so the player can jump anywhere instantly. HLG
footage is converted the same way as for a video in normal colour (colour.py, through
stills.colour_filter), so the Preview shows it as the video will.
"""
from __future__ import annotations

import logging
import re
import subprocess
import tempfile
import threading
from collections import defaultdict
from pathlib import Path

from . import paths
from .media import NO_WINDOW, Cancelled, Clip
from .stills import colour_filter

log = logging.getLogger(__name__)

WIDTH, HEIGHT = 960, 540
FPS = "30000/1001"
VERSION = 2           # 2: HLG converted by colour.py (highlights kept, not cut off)


def proxy_path(clip: Clip) -> Path:
    tall = "-tall" if clip.height > clip.width else ""       # (made 304 x 540 before, too small for a wide video)
    return paths.cache_dir() / clip.key / f"preview{tall}-v{VERSION}.mp4"


def ready(clip: Clip) -> bool:
    return proxy_path(clip).exists()


def _size(clip: Clip) -> tuple[int, int]:
    """At most 960 x 540, or 540 x 960 for footage filmed upright."""
    w, h = (WIDTH, HEIGHT) if clip.width >= clip.height else (HEIGHT, WIDTH)
    if clip.width * h >= clip.height * w:                   # wider than that shape (or exactly)
        return w, max(2, round(w * clip.height / clip.width / 2) * 2)
    return max(2, round(h * clip.width / clip.height / 2) * 2), h


def _command(clip: Clip, out: Path, gpu: bool) -> list[str]:
    w, h = _size(clip)
    sw = "p010le" if clip.bit_depth > 8 else "nv12"
    chain = [f"fps={FPS}"]
    if gpu:
        across, down = clip.as_stored(w, h)
        chain += [f"scale_cuda={across}:{down}", "hwdownload", f"format={sw}", *clip.upright]
    else:
        chain.append(f"scale={w}:{h}:flags=bicubic")
    if colour_filter(clip):
        chain.append(colour_filter(clip))
    chain.append("format=yuv420p")
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-progress", "pipe:1", "-nostats"]
    if gpu:
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    cmd += ["-i", str(clip.path), "-map", "0:v:0", "-map", "0:a:0?", "-vf", ",".join(chain),
            "-c:v", "h264_nvenc" if gpu else "libopenh264", "-b:v", "2500k",
            "-g", "15", "-bf", "0", "-c:a", "aac", "-b:a", "96k", "-ac", "2",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", str(out)]
    if gpu:
        i = cmd.index("-b:v")
        cmd[i:i] = ["-preset", "p1", "-rc", "vbr"]
    return cmd


_TIME = re.compile(r"out_time_us=(\d+)")
_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)


def make(clip: Clip, progress=None, cancel=None) -> Path:
    """The preview copy of one clip, from the cache when it was made before."""
    out = proxy_path(clip)
    if out.exists():
        return out
    with _locks[clip.key]:   # the preview may ask for a copy the background job is making
        if out.exists():
            return out
        return _make(clip, out, progress, cancel)


def _make(clip: Clip, out: Path, progress, cancel) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp4")
    for gpu in (True, False):
        # What ffmpeg has to say goes to a file: about a clip with damaged frames it says a lot, and in a
        # pipe that nobody reads it would get stuck for ever.
        with tempfile.TemporaryFile() as said:
            proc = subprocess.Popen(_command(clip, tmp, gpu), stdout=subprocess.PIPE, stderr=said,
                                    text=True, creationflags=NO_WINDOW, cwd=paths.luts_dir())
            for line in proc.stdout:
                m = _TIME.match(line.strip())
                if m and progress:
                    progress(min(1.0, int(m.group(1)) / 1e6 / max(clip.duration, 0.1)))
                if cancel and cancel():
                    proc.kill()
                    proc.wait()
                    tmp.unlink(missing_ok=True)
                    raise Cancelled
            proc.wait()
            if proc.returncode == 0 and tmp.exists():
                tmp.replace(out)
                return out
            said.seek(0)
            log.warning("the copy of %s on the %s: %s", clip.name, "graphics card" if gpu else "processor",
                        said.read(2000).decode("utf-8", "replace").strip() or f"code {proc.returncode}")
        tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Could not make the preview copy of {clip.name}.")
