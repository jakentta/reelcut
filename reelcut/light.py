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
room, so nothing new is clipped. And a shot that holds bright parts already isn't short of light:
dark water or forest under a bright sky is dark by itself, and brightened it looked grey and
overexposed, so there it is done less or not at all (see BRIGHT). A gentle black point clears a
little haze from shots that have no dark areas at all.

Holding the exposure steady within a shot: a camera's automatic exposure turns the brightness
down when something very bright comes into view (the sun, a sky) and up again after, and the land
in the picture darkens and brightens with it: 2.2 stops in two seconds in one test clip when the
sun came into view. DJI drones record the exposure of every frame (see camera.py), so such changes
can be undone frame by frame, as if the exposure had been locked for the shot (which is how
drone pilots avoid it). The picture does not always follow the recorded exposure stop for stop
(0.3-0.8 in test clips, and it varies within a clip), so each shot's changes are undone only as
far as the picture followed them there: between neighbouring measured frames (twice a second),
how much the same spots of the picture got brighter or darker (the middle of their changes, in
mid-tones), against the camera's exposure. On 289 test shots of 6 and 10 s this evened out the
same spots' swings from 0.38 to 0.21 stops (6 s) and 0.50 to 0.28 (10 s), judged on a separate
full-size measure, and made none worse; undoing the recorded changes fully made 60 worse. A
brightness figure for the whole picture (or the land in it) cannot decide this: as the camera
tilts up, the scene itself changes (bright crops and sky come in), so it moves on its own.
The changes are undone around the shot's own average, so the shot as a whole stays as bright as
it was. Brightening frames that hold bright highlights would cut them off, so their highlights
are eased into the top of the range instead (see shoulder), and they are not pushed more than
SHOULDER_MOST past the top.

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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import paths
from .media import KEYFRAMES, NO_WINDOW, Cancelled, Clip

VERSION = 3           # 3: also how much brighter the same spots got (for holding the exposure)
W, H = 192, 108

# HLG (ITU-R BT.2100)
_A, _B, _C = 0.17883277, 0.28466892, 0.55991073
HLG_WHITE = ((np.exp((0.75 - _C) / _A) + _B) / 12)   # scene light at the 75 % level (diffuse white)

STRENGTH = 0.7      # how far towards the middle a shot is brought (1 = all the way)
MOST = 1.5          # never more than this many stops either way
BRIGHT = 0.75       # a shot whose brightest parts reach this (x diffuse white) is brightened less, and one stop further
                    # up not at all: it isn't short of light, what is in it is dark (water, forest)
HEADROOM = 3.0      # brightening stops before the brightest highlights pass this (x diffuse white);
                    # HLG's top is 3.78, normal colour's 1.0 (see _room)
BLACK_AIM = 0.01    # a shot's darkest 1 % may be lowered towards this...
BLACK_MOST = 0.03   # ...by at most this much (a gentle haze cut, not a contrast boost)
BLACKS_MOST = 0.18  # "Blacks" all the way down takes this much light from black itself...
BLACKS_REACH = 0.12 # ...and the less the brighter a part is (a third of it is left here)
WITHIN = 1.0        # how much of the camera's exposure changes that the picture followed are undone
WITHIN_FOLLOW = 0.1 # the picture must follow the camera's changes at least this much to undo any
WITHIN_MOST = 2.0   # never more than this many stops either way
WITHIN_LEAST = 0.25 # the camera's exposure has to move at least this much in a shot to be held
WITHIN_SHOWS = 0.15 # ...and the hold has to change by at least this much within the shot (less doesn't show)
SHOULDER_MOST = 2.0 # highlights are not pushed more than this many times past the top (then eased in)
SHOULDER_KNEE = {"hlg": 1.5, "normal": 0.6}   # where a held shot's shoulder may start (x diffuse white)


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


def draw_blacks(x, amount: float):
    """The darkest parts drawn down towards black (`amount` below 0, to -1) or lifted (above 0, to 1), in scene light.
    What it takes away fades out towards the middle tones, so those keep their brightness (mid grey loses an eighth of a stop
    at -0.5), and the way down to black is rounded: what is different there stays so, and nothing is cut off flat."""
    x = np.asarray(x, dtype=np.float64)
    b = BLACKS_MOST * min(1.0, abs(amount)) ** 1.5            # (gentle at first: small changes are the usual ones)
    if b < 1e-7:
        return x
    if amount > 0:
        return x + 0.3 * b * np.exp(-x / BLACKS_REACH)
    down, toe = x - b * np.exp(-x / BLACKS_REACH), 0.15 * b
    return np.where(down < toe, toe * np.exp(np.minimum(down / toe - 1, 0)), down)


def _top(colour: str) -> float:
    return float(to_scene(1.0, colour))


@functools.lru_cache(maxsize=512)
def _bend(slope: float) -> float:
    """a such that a / (1 - e^-a) = slope (>= 1): the bend of the shoulder."""
    lo, hi = 1e-9, slope + 2
    for _ in range(80):
        a = (lo + hi) / 2
        if a / -np.expm1(-a) < slope:
            lo = a
        else:
            hi = a
    return (lo + hi) / 2


def shoulder(x, stops: float, colour: str):
    """Brightening by `stops` with a shoulder, the way film handles light: straight up to the knee
    (SHOULDER_KNEE), then the rest of the picture's range eased into what is left above it, so the
    top stays the top and highlights keep their detail (with the knee at the top of the range
    instead, a stop of brightening squeezed the brightest tenth into one or two levels). It is the
    plain change of exposure at 0 stops and grows smoothly with `stops`, so a held shot's frames
    match as they brighten. Darkening needs no shoulder."""
    x = np.asarray(x, dtype=np.float64)
    m = 2.0 ** stops
    top = _top(colour)
    knee = SHOULDER_KNEE["hlg" if colour == "hlg" else "normal"]
    lo = knee / m                                       # where the straight part reaches the knee
    if stops <= 0 or lo >= top:
        return m * x
    a = _bend(round(m * (top - lo) / (top - knee), 6))
    u = np.clip((x - lo) / (top - lo), 0, 1)
    return np.where(x <= lo, m * x, knee + (top - knee) * -np.expm1(-a * u) / -np.expm1(-a))


def curve(signal, colour: str, stops: float, black: float, eased: bool = False):
    """The correction for footage in this colour ("hlg" or "normal"), signal in, signal out.
    `eased`: brightening eases highlights in with a shoulder (shots whose exposure is held)."""
    if eased:
        x = adjust_scene(to_scene(signal, colour), 0.0, black)
        return from_scene(shoulder(x, stops, colour), colour)
    return from_scene(adjust_scene(to_scene(signal, colour), stops, black), colour)


@functools.lru_cache(maxsize=1)
def _hlg_to_normal() -> tuple[np.ndarray, np.ndarray]:
    """How the conversion of HLG footage to normal colour (colour.py, used for the preview copies
    and the video) maps grey: HLG signal -> normal signal."""
    from .colour import grey
    hlg = np.linspace(0, 1, 1025)
    return hlg, grey(hlg)


def preview_curve(signal, colour: str, stops: float, black: float, eased: bool = False):
    """The same correction for a preview copy (already in normal colour). For HLG footage it
    goes back through the conversion: normal -> HLG, correct, -> normal. Highlights the copy has
    already clipped stay clipped there; the real video keeps them."""
    s = np.asarray(signal, dtype=np.float64)
    if colour != "hlg":
        return curve(s, "normal", stops, black, eased)
    hlg, normal = _hlg_to_normal()
    top = int(np.argmax(normal >= normal.max() - 1e-6))           # where the conversion stops rising
    back = np.interp(s, normal[:top + 1], hlg[:top + 1])
    return np.interp(curve(back, "hlg", stops, black, eased), hlg, normal)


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
    same: np.ndarray = field(default_factory=lambda: np.zeros(0))
                          # how much brighter the same spots got since the first frame, in stops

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
    try:
        d = json.loads(f.read_text())
        return Light(*(np.array(d[k], dtype=np.float64) for k in ("times", "key", "black", "white", "same")))
    except (OSError, ValueError, KeyError, TypeError):
        return None                                   # (measured again)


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
    vf = (f"{KEYFRAMES},showinfo,scale={W}:{H}:in_color_matrix={matrix}:in_range=tv:out_range=pc:flags=area,"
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
    keys, blacks, whites, same, last = [], [], [], [0.0], None
    hi = 0.66 * _top(clip.colour)                    # mid-tones: well clear of the top
    flat = None
    if clip.conversion:
        from . import looks                          # (looks.py itself uses this module)
        flat = looks.conversion(clip)
    for f in frames[:n]:
        rgb = f[[2, 0, 1]].astype(np.float64) / 65535                            # planes are G, B, R
        if flat is not None:                                                     # flat footage: converted first
            rgb = np.moveaxis(flat(np.moveaxis(rgb, 0, -1)), -1, 0)
        rgb = to_scene(np.clip(rgb, 0, 1), clip.colour)
        y = (0.2627 * rgb[0] + 0.6780 * rgb[1] + 0.0593 * rgb[2]) if clip.colour == "hlg" else \
            (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
        keys.append(float(np.exp(np.log(y + 1e-4).mean())))
        blacks.append(float(np.percentile(y, 1)))
        whites.append(float(np.percentile(y, 99.5)))
        if last is not None:
            ok = (last > 0.03) & (last < hi) & (y > 0.03) & (y < hi)
            step = float(np.median(np.log2(y[ok] / last[ok]))) if ok.sum() > 300 else 0.0
            same.append(same[-1] + step)
        last = y
    same = [round(v, 4) for v in same[:n]]
    light = Light(np.array(times[:n]), np.array(keys), np.array(blacks), np.array(whites), np.array(same))
    f = _file(clip)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"times": [round(t, 3) for t in times[:n]], "key": keys, "black": blacks,
                             "white": whites, "same": same}))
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
        stops *= float(np.clip(1 - np.log2(top / BRIGHT), 0, 1))
        stops = min(stops, max(0.0, float(np.log2(max(room, top) / top))))
    return round(stops, 2), round(black, 4)


# --- holding the exposure steady within a shot --------------------------------------------------------
@dataclass
class Hold:
    """Extra stops, frame by frame, that undo the camera's own exposure changes within a shot."""
    times: np.ndarray        # seconds from the start of the shot
    stops: np.ndarray
    swing: float             # how far the camera's exposure moved in the shot, in stops

    def at(self, t) -> np.ndarray:
        return np.interp(t, self.times, self.stops)

    @property
    def range(self) -> float:
        """How far apart the held frames' corrections are, in stops."""
        return float(self.stops.max() - self.stops.min())


def _smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(a) < 3:
        return a
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(a, r, mode="edge"), k, "valid")


def follows(cam, lit: "Light", start: float, end: float) -> float:
    """How far the picture (the same spots in it) went up and down with the camera's exposure
    during this stretch: 0 (not at all, or the other way) to 1 (stop for stop)."""
    if lit is None or len(lit.same) != len(lit.times):
        return 0.0
    inside = (lit.times >= start - 0.25) & (lit.times <= end + 0.25)
    if inside.sum() < 4:
        return 0.0
    same = lit.same[inside] - lit.same[inside].mean()
    e = np.interp(lit.times[inside], cam.times, cam.ev)
    e = e - e.mean()
    if float(np.sum(e * e)) < 1e-6:
        return 0.0
    return float(np.clip(np.sum(same * e) / np.sum(e * e), 0.0, 1.0))


def hold(cam, lit: "Light | None", start: float, end: float, colour: str, stops: float,
         strength: float = WITHIN) -> Hold | None:
    """How to hold a shot's exposure steady, from the camera's record of each frame (camera.py).
    `lit`: the clip's measured light (how the land and the highlights went); `stops`: the shot's
    own correction, which the hold comes on top of. None when the camera hardly changed its
    exposure, or when the picture didn't follow its changes."""
    if cam is None or lit is None:
        return None
    inside = (cam.times >= start - 0.02) & (cam.times <= end + 0.02)
    if inside.sum() < 3:
        return None
    t = cam.times[inside]
    ev = _smooth(cam.ev[inside], 2.0)                 # a frame's step or two is noise, not a change
    swing = float(np.ptp(ev))
    if swing < WITHIN_LEAST:
        return None
    follow = follows(cam, lit, start, end)
    if follow < WITHIN_FOLLOW:
        return None
    extra = np.clip(strength * follow * (ev.mean() - ev), -WITHIN_MOST, WITHIN_MOST)
    if len(lit.times):
        # Not past SHOULDER_MOST times the top: frames that hold the sun stay mostly as filmed.
        white = np.interp(t, lit.times, lit.white)
        white = np.maximum(_smooth(white, 30.0), white)
        most = np.log2(SHOULDER_MOST * _top(colour) / np.maximum(white, 1e-4)) - stops
        extra = np.minimum(extra, np.maximum(most, 0.0))
        extra = _smooth(extra, 6.0)
    if float(np.ptp(extra)) < WITHIN_SHOWS:
        return None
    return Hold(t - start, extra, round(swing, 2))


def target(stats: list[tuple[float, float, float]]) -> float | None:
    """The middle brightness of a set of shots (their median key)."""
    keys = [s[0] for s in stats if s]
    return float(np.median(keys)) if keys else None
