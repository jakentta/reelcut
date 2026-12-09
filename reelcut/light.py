"""Evening out the exposure: how bright each moment of a clip is, and how much to correct a shot.

Measuring: twice a second (every keyframe of a DJI clip) a tiny picture is read from the original
file and its light is measured. HLG footage is measured in scene light using the HLG standard's
own maths (ITU-R BT.2100), so one stop here is one stop on the camera. Values are relative to
diffuse white: 1.0 is the 75 % HLG level (100 % for footage in normal colour), mid grey is 0.18.
The results are cached per clip, so a clip is measured only once (about 4 s per 80 s of 4K).

Correcting: each shot is brought part of the way towards the middle brightness of the edit,
measured over the stretch of the clip it uses (the light changes within a clip as the drone
turns). Only part of the way, because some scenes really are brighter or darker than others, and
never by more than MOST stops. Brightening stops before the brightest highlights would run out of
room, so nothing new is clipped. A gentle black point clears a little haze from shots that have
no dark areas at all.

A full "auto levels" stretch to the top of the range is deliberately not done: in HLG the top
quarter of the range is headroom for highlights brighter than white, and filling it would make
ordinary scenes glare on an HDR screen.

The correction is the same curve on each colour channel in scene light: a change of exposure, so
colours stay right. In the video it is applied to the original HLG footage (see render.py); in the
Preview, which is made from copies already converted to normal colour, the matching curve is
worked out through that same conversion (see preview_curve).
"""
from __future__ import annotations

import functools
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths
from .media import NO_WINDOW, Cancelled, Clip

VERSION = 1
W, H = 192, 108

# HLG (ITU-R BT.2100)
_A, _B, _C = 0.17883277, 0.28466892, 0.55991073
HLG_WHITE = ((np.exp((0.75 - _C) / _A) + _B) / 12)   # scene light at the 75 % level (diffuse white)

STRENGTH = 0.7      # how far towards the middle a shot is brought (1 = all the way)
MOST = 1.5          # never more than this many stops either way
HEADROOM = 3.0      # brightening stops before the brightest highlights pass this (x diffuse white);
                    # HLG's top is 3.78, normal colour's 1.0 (see _room)
BLACK_AIM = 0.01    # a shot's darkest 1 % may be lowered towards this...
BLACK_MOST = 0.03   # ...by at most this much (a gentle haze cut, not a contrast boost)


# --- the curves ------------------------------------------------------------------------------------
def to_scene(signal, colour: str):
    """Signal (0-1) to scene light, 1.0 = diffuse white."""
    e = np.clip(np.asarray(signal, dtype=np.float64), 0, 1)
    if colour == "hlg":
        return np.where(e <= 0.5, e * e / 3, (np.exp((e - _C) / _A) + _B) / 12) / HLG_WHITE
    return np.where(e < 0.081, e / 4.5, ((e + 0.099) / 1.099) ** (1 / 0.45))       # BT.709


def from_scene(x, colour: str):
    x = np.maximum(np.asarray(x, dtype=np.float64), 0)
    if colour == "hlg":
        x = x * HLG_WHITE
        out = np.where(x <= 1 / 12, np.sqrt(3 * x), _A * np.log(np.maximum(12 * x - _B, 1e-12)) + _C)
    else:
        out = np.where(x < 0.018, 4.5 * x, 1.099 * x ** 0.45 - 0.099)
    return np.clip(out, 0, 1)


def adjust_scene(x, stops: float, black: float):
    """The correction in scene light: a black point, then a change of exposure."""
    x = np.asarray(x, dtype=np.float64)
    return 2.0 ** stops * np.maximum(x - black, 0) / (1 - black)


def curve(signal, colour: str, stops: float, black: float):
    """The correction for footage in this colour ("hlg" or "normal"), signal in, signal out."""
    return from_scene(adjust_scene(to_scene(signal, colour), stops, black), colour)


@functools.lru_cache(maxsize=1)
def _hlg_to_normal() -> tuple[np.ndarray, np.ndarray]:
    """How the conversion of HLG footage to normal colour (stills.colour_filter, used for the
    preview copies) maps grey: HLG signal -> normal signal, measured by running it on a grey ramp."""
    codes = np.arange(64, 941, dtype=np.uint16)                      # 10-bit grey, video range
    n = len(codes)
    planes = np.stack([codes, np.full(n, 512, np.uint16), np.full(n, 512, np.uint16)])
    from .stills import colour_filter
    probe = Clip(path=Path("ramp"), duration=1, width=n, height=1, fps=1, codec="", pix_fmt="", bit_depth=10,
                 transfer="arib-std-b67", primaries="bt2020", matrix="bt2020nc", camera="", recorded=None,
                 size=0, mtime_ns=0)
    out = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-f", "rawvideo", "-pix_fmt",
                          "yuv444p10le", "-s", f"{n}x1", "-i", "-", "-vf", f"{colour_filter(probe)},format=yuv444p16le",
                          "-f", "rawvideo", "-"], input=planes.tobytes(), capture_output=True,
                         creationflags=NO_WINDOW).stdout
    y = np.frombuffer(out, np.uint16)[:n].astype(np.float64) / 256          # 16-bit -> 8-bit scale
    return (codes - 64) / 876, np.clip((y - 16) / 219, 0, 1)


def preview_curve(signal, colour: str, stops: float, black: float):
    """The same correction for a preview copy (already in normal colour). For HLG footage it
    goes back through the conversion: normal -> HLG, correct, -> normal. Highlights the copy has
    already clipped stay clipped there; the real video keeps them."""
    s = np.asarray(signal, dtype=np.float64)
    if colour != "hlg":
        return curve(s, "normal", stops, black)
    hlg, normal = _hlg_to_normal()
    top = int(np.argmax(normal >= normal.max() - 1e-6))           # where the conversion clips
    back = np.interp(s, normal[:top + 1], hlg[:top + 1])
    return np.interp(curve(back, "hlg", stops, black), hlg, normal)


def lut_expression(fn, tol: float = 0.5, most: int = 64) -> str:
    """The curve as an ffmpeg expression for 8-bit values (`val`, 0-255), for the lutrgb filter:
    straight pieces, with a corner added wherever the curve bends most, until it is within half
    a step everywhere. Much faster for the small Preview than a 16-bit curve on every pixel."""
    x = np.arange(256.0)
    y = np.clip(fn(x / 255), 0, 1) * 255
    nodes = [0, 255]
    while len(nodes) < most:
        err = np.abs(np.interp(x, nodes, y[nodes]) - y)
        i = int(err.argmax())
        if err[i] < tol:
            break
        nodes = sorted(set(nodes + [i]))
    terms = [f"{y[0] + 0.5:.3f}"]                 # + 0.5: ffmpeg rounds the result down
    for a, b in zip(nodes, nodes[1:]):
        slope = (y[b] - y[a]) / (b - a)
        if abs(slope) > 1e-7:
            terms.append(f"{slope:.6f}*clip(val-{a},0,{b - a})")
    return "+".join(terms)


def write_lut(path: Path, fn, size: int = 1024) -> Path:
    """A 1D .cube file for ffmpeg's lut1d filter: the same curve on each channel."""
    x = np.linspace(0, 1, size)
    y = np.clip(fn(x), 0, 1)
    lines = [f"LUT_1D_SIZE {size}"] + [f"{v:.6f} {v:.6f} {v:.6f}" for v in y]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


# --- measuring --------------------------------------------------------------------------------------
@dataclass
class Light:
    times: np.ndarray
    key: np.ndarray       # average brightness the way eyes see it (geometric mean of luminance)
    black: np.ndarray     # the darkest 1 %
    white: np.ndarray     # the brightest 0.5 %

    def span(self, start: float, end: float) -> tuple[float, float, float] | None:
        """Key, black and white over a stretch of the clip."""
        inside = (self.times >= start - 0.25) & (self.times <= end + 0.25)
        if not inside.any():
            if not len(self.times):
                return None
            inside = np.abs(self.times - (start + end) / 2) == np.abs(self.times - (start + end) / 2).min()
        return (float(np.exp(np.log(self.key[inside]).mean())), float(np.median(self.black[inside])),
                float(self.white[inside].max()))


def _file(clip: Clip) -> Path:
    return paths.cache_dir() / clip.key / f"light-v{VERSION}.json"


def cached(clip: Clip) -> Light | None:
    f = _file(clip)
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return Light(*(np.array(d[k], dtype=np.float64) for k in ("times", "key", "black", "white")))


def measurable(clip: Clip) -> bool:
    return clip.colour in ("hlg", "normal")


_PTS = re.compile(r"pts_time:\s*([\d.]+)")


def measure(clip: Clip, cancel=None) -> Light | None:
    """The clip's light, from the cache when it was measured before."""
    if not measurable(clip):
        return None
    got = cached(clip)
    if got is not None:
        return got
    matrix = "bt2020" if clip.colour == "hlg" else "bt709"
    vf = (f"showinfo,scale={W}:{H}:in_color_matrix={matrix}:in_range=tv:out_range=pc:flags=area,"
          "format=gbrp16le")
    raw, times = None, []
    for hw in (["-hwaccel", "cuda"], []):
        cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-loglevel", "info", *hw,
               "-skip_frame", "nokey", "-i", str(clip.path), "-map", "0:v:0", "-vf", vf,
               "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
        try:
            out, err = proc.communicate()
        finally:
            if cancel and cancel():
                raise Cancelled
        times = [float(t) for t in _PTS.findall(err.decode(errors="replace"))]
        if proc.returncode == 0 and out and times:
            raw = out
            break
    if raw is None:
        return None
    frames = np.frombuffer(raw, np.uint16).reshape(-1, 3, H, W)
    n = min(len(frames), len(times))
    keys, blacks, whites = [], [], []
    for f in frames[:n]:
        rgb = to_scene(f[[2, 0, 1]].astype(np.float64) / 65535, clip.colour)      # planes are G, B, R
        y = (0.2627 * rgb[0] + 0.6780 * rgb[1] + 0.0593 * rgb[2]) if clip.colour == "hlg" else \
            (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
        keys.append(float(np.exp(np.log(y + 1e-4).mean())))
        blacks.append(float(np.percentile(y, 1)))
        whites.append(float(np.percentile(y, 99.5)))
    light = Light(np.array(times[:n]), np.array(keys), np.array(blacks), np.array(whites))
    f = _file(clip)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"times": [round(t, 3) for t in times[:n]], "key": keys, "black": blacks,
                             "white": whites}))
    return light


# --- the correction for a shot --------------------------------------------------------------------
def _room(colour: str) -> float:
    return HEADROOM if colour == "hlg" else 1.0


def correction(stats: tuple[float, float, float], colour: str, target: float,
               strength: float = STRENGTH) -> tuple[float, float]:
    """(stops, black) to bring a shot with these (key, black, white) towards `target`."""
    key, low, high = stats
    black = float(np.clip((low - BLACK_AIM) * 0.6, 0, BLACK_MOST))
    k = max((key - black) / (1 - black), 1e-4)
    stops = float(np.clip(strength * np.log2(target / k), -MOST, MOST))
    if stops > 0:
        top = max((high - black) / (1 - black), 1e-4)
        room = _room(colour)
        stops = min(stops, max(0.0, float(np.log2(max(room, top) / top))))
    return round(stops, 2), round(black, 4)


def target(stats: list[tuple[float, float, float]]) -> float | None:
    """The middle brightness of a set of shots (their median key)."""
    keys = [s[0] for s in stats if s]
    return float(np.median(keys)) if keys else None
