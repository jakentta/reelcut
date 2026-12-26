"""Pulling small stills from each clip, fast, using the graphics card, and caching them.

Drone and action cameras store a complete picture (a "keyframe") every half second or so.
Decoding only those is many times faster than decoding every frame, and gives a still every
half second for free. Clips with keyframes further apart are decoded in full instead.
Where every frame is complete (some cameras and editing programs save them so) one in half a second is taken.
High-dynamic-range footage (HLG, PQ) is converted to normal colour so stills look natural; HLG the
same way as for the video (colour.py), so the shots' pictures in the window match the Preview.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import colour, looks, paths, space
from .media import KEYFRAMES, NO_WINDOW, Cancelled, Clip

STILL_WIDTH = 768
STEP = 0.5            # seconds between stills when keyframes are too far apart
VERSION = 2           # change when the way stills are made changes, so old caches are redone
                      # 2: HLG converted by colour.py (highlights kept, not cut off)

_PTS = re.compile(r"Parsed_showinfo.*?\bn:\s*(\d+).*?\bpts_time:\s*([-\d.]+)")


class NoRoom(Exception):
    """The disk Reelcut keeps its own files on is full: it wouldn't go better with another clip."""


@dataclass
class Stills:
    times: list[float]
    files: list[Path]

    def nearest(self, t: float) -> int:
        return min(range(len(self.times)), key=lambda i: abs(self.times[i] - t))


def _size(clip: Clip) -> tuple[int, int]:
    w = STILL_WIDTH if clip.width >= clip.height else round(STILL_WIDTH * clip.width / clip.height / 2) * 2
    h = round(w * clip.height / clip.width / 2) * 2
    return w, h


def colour_filter(clip: Clip) -> str:
    """The ffmpeg steps that turn HDR or flat footage into normal colour ("" for footage already in it),
    for the stills and the preview copies. ffmpeg must run in paths.luts_dir()."""
    if clip.conversion:
        return ",".join(looks.conversion_filter(clip))
    if clip.colour == "hlg":
        return ",".join(colour.hlg_filter(paths.luts_dir()))
    if clip.colour == "pq":
        return ("zscale=tin=smpte2084:pin=bt2020:min=bt2020nc:t=linear:npl=203,format=gbrpf32le,"
                "zscale=p=bt709,tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=tv")
    return ""


def _command(clip: Clip, out_dir: Path, gpu: bool, every_frame: bool) -> list[str]:
    w, h = _size(clip)
    sw = "p010le" if clip.bit_depth > 8 else "nv12"
    colour = colour_filter(clip)
    chain = []
    chain.append(f"fps={1 / STEP:g}" if every_frame else KEYFRAMES)
    if gpu:
        across, down = clip.as_stored(w, h)
        chain += [f"scale_cuda={across}:{down}", "hwdownload", f"format={sw}", *clip.upright]
    else:
        chain.append(f"scale={w}:{h}:flags=bicubic")
    if colour:
        chain.append(colour)
    chain += ["format=yuvj420p", "showinfo"]
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-y", "-v", "info"]
    if gpu:
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    if not every_frame:
        cmd += ["-skip_frame", "nokey"]
    cmd += ["-i", str(clip.path), "-map", "0:v:0", "-an", "-vf", ",".join(chain),
            "-fps_mode", "passthrough", "-q:v", "3", str(out_dir / "%05d.jpg")]
    return cmd


def _run(cmd: list[str], clip: Clip, progress, cancel) -> list[float] | None:
    """Runs ffmpeg, returns the time of every still written, or None if it failed."""
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
                            encoding="utf-8", errors="replace", creationflags=NO_WINDOW, cwd=paths.luts_dir())
    times = []
    for line in proc.stderr:
        m = _PTS.search(line)
        if m:
            times.append(float(m.group(2)))
            if progress:
                progress(min(1.0, times[-1] / max(clip.duration, 0.1)))
        if cancel and cancel():
            proc.kill()
            proc.wait()
            raise Cancelled
    proc.wait()
    return times if proc.returncode == 0 and times else None


def _kept(folder: Path, index: Path) -> Stills | None:
    """The stills made before; None when there are none, or a power cut left some of them, or their list, damaged."""
    try:
        data = json.loads(index.read_text())
        if data.get("version") != VERSION or not data["times"] or len(data["times"]) != len(data["files"]):
            return None
        there = {e.name for e in os.scandir(folder) if e.stat().st_size}
        if not there.issuperset(data["files"]):
            return None
        return Stills(data["times"], [folder / f for f in data["files"]])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def pull(clip: Clip, progress=None, cancel=None) -> Stills:
    """Stills for one clip, from the cache when this clip was done before."""
    folder = paths.cache_dir() / clip.key / "stills"
    index = folder / "index.json"
    space.mark_used(clip.key)
    kept = _kept(folder, index)
    if kept is not None:
        return kept
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)

    times, method = None, ""
    for gpu in (True, False):
        times = _run(_command(clip, folder, gpu, every_frame=False), clip, progress, cancel)
        if times:
            method = "keyframes, graphics card" if gpu else "keyframes, processor"
            break
        for f in folder.glob("*.jpg"):
            f.unlink()
    # Keyframes too far apart (or none found): decode every frame and take one every STEP seconds.
    if not times or len(times) < clip.duration / 1.6:
        for f in folder.glob("*.jpg"):
            f.unlink()
        for gpu in (True, False):
            times = _run(_command(clip, folder, gpu, every_frame=True), clip, progress, cancel)
            if times:
                method = "every frame, graphics card" if gpu else "every frame, processor"
                break
    if not times:
        if shutil.disk_usage(folder).free < 50e6:
            raise NoRoom(f"There is no room left on the disk {folder.drive or folder}, where Reelcut keeps the stills and the "
                         f"small copies of the clips. Make some room and try again.")
        raise RuntimeError(f"Could not pull stills from {clip.name}.")
    files = sorted(folder.glob("*.jpg"))
    n = min(len(files), len(times))
    data = {"version": VERSION, "method": method, "times": times[:n], "files": [f.name for f in files[:n]]}
    tmp = index.with_suffix(".part")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, index)                  # (never half a list)
    return Stills(times[:n], files[:n])
