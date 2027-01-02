"""Making the video: cuts the picked moments from the original clips and joins them.

One ffmpeg run does it all, so the footage is compressed only once:
  - each moment is read straight from its original file (decoded on the graphics card),
  - a shot that shakes is steadied (see steady.py): a slightly smaller window follows the shake,
  - flat footage (D-Log M) is converted to normal colour with the user's own file (see looks.py),
  - each shot's exposure correction is applied (see light.py), in the footage's own colour,
  - HLG footage is converted to normal colour with its highlights eased in (see colour.py),
  - the video's colour looks and sliders are applied, and a shot's own cooler/warmer setting (see
    looks.py); in an HDR video the HLG picture gets the same change,
  - a shot plays at its own speed (see speed.py): slow motion shows each of the clip's frames for
    longer, a faster shot shows every 2nd or 3rd frame,
  - everything is brought to the same size and frame rate; for a tall or square video, a window of
    that shape is cut from each shot (see shape.py), where the user placed it,
  - neighbouring shots are joined with a hard cut or a transition (a dissolve, wipe, zoom and so
    on, see styles.py), the video fades in from black and out to black,
  - film's halation, glow and grain, if chosen, go over the joined picture (see film.py),
  - the title and the end text, if any, fade in and out over the picture (see titles.py),
  - the subtitles, if they are to be in the picture, go over that (see subtitles.py),
  - the music is laid underneath, faded in and out, and cut to the video's length; or, when the
    clips' own sound is kept, the finished soundtrack from sound.py is used instead,
  - the result is compressed on the graphics card (NVENC).
The original clips are only read, never changed; the video goes to a new file.

When every shot comes from HLG (HDR) footage the video can stay HDR: 10-bit H.265 in HLG with
BT.2020 colours, labelled in the file the way YouTube needs to recognise it as HDR. Otherwise all
footage is converted to normal colour (BT.709).

The Preview is made the same way from the small preview copies (see proxies.py), at 960x540,
so it shows exactly the edit the 4K video will have, in a fraction of the time.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from math import ceil
from pathlib import Path

import numpy as np

from . import film, light, looks, paths, proxies, shape, steady, subtitles, titles
from .colour import hlg_filter
from .media import NO_WINDOW, Cancelled, Clip
from .music import MUSIC_EXTENSIONS
from .styles import Join


@dataclass
class Shot:
    clip: Clip
    start: float
    end: float
    stops: float = 0.0       # exposure correction (see light.py)
    black: float = 0.0       # black point, in scene light (1.0 = diffuse white)
    steady: "steady.Steady | None" = None   # how the shot is steadied; None or zoom 1.0 = as filmed
    hold: "light.Hold | None" = None        # the camera's exposure changes within the shot, undone
    warmth: float = 0.0      # this shot cooler (below 0) or warmer (above), on top of the video's look (looks.py)
    blacks: float = 0.0      # its darkest parts drawn down to black (below 0) or lifted, likewise
    at: float = 0.5          # for a video of another shape: where the window sits (0 = left/top, 1 = right/bottom)
    speed: float = 1.0       # how fast it plays (2 = twice as fast, 0.5 = slow motion), see speed.py
    own_speed: bool = False  # ... the user chose that speed: its own sound is heard at it (sound.of_a_shot)
    sound: str | None = None        # what the user wants to hear of it ("speech" or "all"); None: as the whole video
    volume: float | None = None     # ... and how loud (1 = as Reelcut makes it, 0 = silent)

    @property
    def length(self) -> float:
        """How long it is in the video."""
        return (self.end - self.start) / self.speed

    @property
    def source_length(self) -> float:
        """How much of its clip it shows."""
        return self.end - self.start


@dataclass
class RenderOptions:
    width: int = 3840
    height: int = 2160
    fps: Fraction | None = None      # None = the frame rate most of the shots have, 60 at most
    transition: float = 1.0          # dissolve length in seconds; 0 = hard cuts (when joins is None)
    joins: list[Join] | None = None  # how each shot is joined to the next; None = all like `transition`
    fade_in: float = 1.0
    fade_out: float = 2.0
    music: Path | None = None
    music_fade_in: float = 0.5
    music_fade_out: float = 3.0      # 0 = the song plays to its own end (the video matches it)
    soundtrack: Path | None = None   # a finished soundtrack from sound.py (replaces `music`)
    codec: str = "hevc"              # "hevc" (H.265) or "h264"
    quality: int = 19                # lower = better and bigger (NVENC constant quality)
    preview: bool = False            # made from the small preview copies
    hdr: bool = False                # keep HLG HDR (every shot must be HLG); always H.265 10-bit
    titles: "titles.Titles | None" = None   # text at the start and the end
    subtitles: list = field(default_factory=list)   # subtitles.Cue: drawn in the picture
    grade: looks.Grade = field(default_factory=looks.Grade)   # the colour looks and sliders (looks.py, film.py)


# What of these changes only what is heard, and not a single picture (see sound_anew)
SOUND_OF_A_SHOT = ("own_speed", "sound", "volume")
SOUND_OPTIONS = ("music", "music_fade_in", "music_fade_out", "soundtrack")


def can_be_hdr(shots: list[Shot]) -> bool:
    """True when every shot is HLG footage, so the video can stay HDR."""
    return bool(shots) and all(s.clip.colour == "hlg" for s in shots)


SOUND_RATE = 48000                   # the soundtrack from sound.py: stereo 32-bit float samples
HDR_TAGS = "color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc:range=tv"


def preview_options(video_shape: str = "wide", **kw) -> RenderOptions:
    w, h = shape.preview_size(video_shape, proxies.WIDTH, proxies.HEIGHT)
    return RenderOptions(width=w, height=h, fps=Fraction(30000, 1001),
                         codec="h264", quality=27, preview=True, **kw)


def output_path(folder: Path, name: str = "Reelcut", end: str = ".mp4") -> Path:
    """A new file in an Output folder next to the clips; never overwrites anything."""
    out = folder / "Output"
    out.mkdir(exist_ok=True)
    stem = f"{name} {datetime.now():%Y-%m-%d %H-%M}"
    p = out / f"{stem}{end}"
    n = 2
    while p.exists():
        p = out / f"{stem} ({n}){end}"
        n += 1
    return p


TOP_RATE = 60         # frames a second: more than this YouTube and most screens don't show


def _video_rate(fps: float) -> Fraction:
    """The rate a clip asks of the video: its own, or for a faster one an even part of it (120 -> 60)."""
    rate = Fraction(fps).limit_denominator(1001)
    return rate / max(1, ceil(rate / TOP_RATE))


def _frame_rate(shots: list[Shot], opts: RenderOptions) -> Fraction:
    if opts.fps:
        return opts.fps
    # The frame rate covering most of the video's time; ties go to the higher one.
    weight = Counter()
    for s in shots:
        weight[_video_rate(s.clip.fps)] += s.length
    return max(weight, key=lambda f: (weight[f], f))


def _most_data(opts: RenderOptions, fps: Fraction) -> list[str]:
    """How much data a second the finished video may take, where the graphics card's own limit is too low.

    With no limit given, H.265 stops at one of the card's own: about 31 Mbit/s for 4K at 60 frames a second and
    20 at 30, whatever the picture needs. Fields and trees lost detail to it, and half of the film grain. These
    are what YouTube asks for in 4K. HDR gets no more: 75 instead of 60 could hardly be measured. 1080p and
    square videos already get as much for each point of the picture, and H.264's own limit is far higher."""
    if opts.preview or (opts.codec == "h264" and not opts.hdr) or opts.width * opts.height < 3840 * 2160:
        return []
    rate = "60M" if fps > 31 else "40M"
    return ["-maxrate", rate, "-bufsize", rate]


def _joins(shots: list[Shot], opts: RenderOptions) -> list[Join]:
    n = max(0, len(shots) - 1)
    if opts.joins is not None:
        if len(opts.joins) != n:
            raise ValueError(f"{len(shots)} shots need {n} joins, not {len(opts.joins)}.")
        return list(opts.joins)
    return [Join("fade", opts.transition) if opts.transition > 0 else Join(None, 0.0)] * n


def video_length(shots: list[Shot], opts: RenderOptions) -> float:
    return sum(s.length for s in shots) - sum(j.duration for j in _joins(shots, opts))


def _source(s: Shot, opts: RenderOptions) -> Path:
    return proxies.proxy_path(s.clip) if opts.preview else s.clip.path


def luts_dir() -> Path:
    """Where the correction curves are written; ffmpeg runs in this folder and is given bare file
    names, so a Windows path never has to be squeezed into the filter description."""
    return paths.luts_dir()


HOLD_STEP = 0.02     # stops: the held exposure changes in steps this small (1.4 %, too little to see)


def _subtitle_dir(out: Path) -> Path:
    """Where the pictures of this video's subtitles are while it is made."""
    return luts_dir() / f"said-{hashlib.sha1(str(out).encode()).hexdigest()[:10]}"


def _rate(s: Shot, opts: RenderOptions) -> float:
    return float(Fraction(30000, 1001) if opts.preview else Fraction(s.clip.fps).limit_denominator(1001)) or 30.0


def _stops(s: Shot, opts: RenderOptions) -> float:
    """The shot's own correction plus the whole video's brightness slider."""
    return s.stops + opts.grade.exposure


def _held_filter(i: int, s: Shot, opts: RenderOptions) -> list[str]:
    """A shot whose exposure is held steady: its curve changes from frame to frame, by switching
    between curve files at the right frames (a list of commands, like the steadying's)."""
    c = s.clip
    rate = _rate(s, opts)
    n = max(1, int(np.ceil(s.source_length * rate - 1e-6)))       # in the clip's own time
    t = np.arange(n) / rate
    steps = np.round((_stops(s, opts) + s.hold.at(t)) / HOLD_STEP).astype(int)
    kind = f"{c.colour}-preview" if opts.preview else c.colour

    def lut(k: int) -> str:
        stops = k * HOLD_STEP
        name = f"{kind}-{hashlib.sha1(f'{kind}|{stops:.3f}|{s.black:.5f}|eased'.encode()).hexdigest()[:12]}.cube"
        if not (luts_dir() / name).exists():
            if opts.preview:
                light.write_lut(luts_dir() / name, lambda x: light.preview_curve(x, c.colour, stops, s.black, True))
            else:
                light.write_lut(luts_dir() / name, lambda x: light.curve(x, c.colour, stops, s.black, True))
        return name

    label = f"hold{i}"
    lines, last = [], steps[0]
    for k in range(1, n):
        if steps[k] != last:
            lines.append(f"{max(0.0, (k - 0.5) / rate):.4f} lut1d@{label} file {lut(int(steps[k]))};")
            last = steps[k]
    text = "\n".join(lines) + "\n"
    cmds = f"hold-{hashlib.sha1(text.encode()).hexdigest()[:12]}.txt"
    if not (luts_dir() / cmds).exists():
        luts_dir().mkdir(parents=True, exist_ok=True)
        (luts_dir() / cmds).write_text(text, encoding="utf-8")
    first = lut(int(steps[0]))
    if opts.preview:
        return ["scale=in_color_matrix=bt709:in_range=tv:out_range=pc", "format=gbrp", f"sendcmd=f={cmds}",
                f"lut1d@{label}=file={first}", "scale=out_color_matrix=bt709:in_range=pc:out_range=tv", "format=yuv420p"]
    matrix = "bt2020" if c.colour == "hlg" else "bt709"
    return [f"scale=in_color_matrix={matrix}:in_range=tv:out_range=pc:threads=0", "format=gbrp16le",
            f"sendcmd=f={cmds}", f"lut1d@{label}=file={first}",
            f"scale=out_color_matrix={matrix}:in_range=pc:out_range=tv:threads=0", "format=yuv444p10le"]


def _light_filter(s: Shot, opts: RenderOptions, i: int = 0) -> list[str]:
    """The exposure correction for a shot: a curve on each colour channel, in the footage's own
    colour (HLG straight from the original; normal colour for the preview copies)."""
    c = s.clip
    if not light.measurable(c):
        return []
    if s.hold is not None:
        return _held_filter(i, s, opts)
    stops = _stops(s, opts)
    if abs(stops) < 0.01 and s.black < 1e-4:
        return []
    # Brightening the whole video eases the highlights in, as film does, rather than cutting them off.
    eased = opts.grade.exposure > 0.01
    if opts.preview:
        # 8 bits are all the Preview has: a look-up table, worked out once, is quickest.
        e = light.lut_expression(lambda x: light.preview_curve(x, c.colour, stops, s.black, eased))
        return ["scale=in_color_matrix=bt709:in_range=tv:out_range=pc", "format=gbrp",
                f"lutrgb=r='{e}':g='{e}':b='{e}'", "scale=out_color_matrix=bt709:in_range=pc:out_range=tv",
                "format=yuv420p"]
    kind, fn = c.colour, lambda x: light.curve(x, c.colour, stops, s.black, eased)
    matrix = "bt2020" if c.colour == "hlg" else "bt709"
    made = f"{kind}|{stops:.3f}|{s.black:.5f}" + ("|eased" if eased else "")
    name = f"{kind}-{hashlib.sha1(made.encode()).hexdigest()[:12]}.cube"
    if not (luts_dir() / name).exists():
        light.write_lut(luts_dir() / name, fn)
    return [f"scale=in_color_matrix={matrix}:in_range=tv:out_range=pc:threads=0", "format=gbrp16le", f"lut1d=file={name}",
            f"scale=out_color_matrix={matrix}:in_range=pc:out_range=tv:threads=0", "format=yuv444p10le"]


def _rgb(matrix: str, preview: bool = False) -> tuple[list[str], list[str]]:
    """The steps from video colours (YUV) to RGB, where colours are changed, and back. The Preview
    changes them in 16 bits too: in 8 bits every step rounded down, 2 levels darker in all."""
    t, flat = ("", "yuv420p") if preview else (":threads=0", "yuv444p10le")
    return ([f"scale=in_color_matrix={matrix}:in_range=tv:out_range=pc{t}", "format=gbrp16le"],
            [f"scale=out_color_matrix={matrix}:in_range=pc:out_range=tv{t}", f"format={flat}"])


def _then(chain: list[str], more: list[str]) -> list[str]:
    """`more` after `chain`, leaving out a step back to YUV that the next step would undo."""
    label = chain[-1:] if chain and chain[-1].startswith("setparams=") else []
    before = chain[:len(chain) - len(label)]
    for matrix in ("bt2020", "bt709"):
        for preview in (False, True):
            there, back = _rgb(matrix, preview)
            if before[-2:] == back and more[:2] == there:
                now = next((f for f in reversed(before[:-2]) if f.startswith("format=")), "")
                return before[:-2] + more[2 if now == more[1] else 1:] + label
    return chain + more


def _look_filter(s: Shot, opts: RenderOptions) -> list[str]:
    """The video's looks and sliders and the shot's own warmth and blacks, as one 3D table (see looks.py)."""
    name = looks.lut_file(luts_dir(), opts.grade, s.warmth, opts.hdr,
                          looks.PREVIEW_SIZE if opts.preview else looks.SIZE, blacks=s.blacks)
    if name is None:
        return []
    there, back = _rgb("bt2020" if opts.hdr else "bt709", opts.preview)
    return there + [f"lut3d=file={name}:interp=tetrahedral"] + back


def _shot_filter(i: int, s: Shot, opts: RenderOptions, fps: Fraction, frames: int | None = None) -> str:
    W, H = opts.width, opts.height
    c = s.clip
    size = proxies._size(c) if opts.preview else (c.width, c.height)
    chain = _light_filter(s, opts, i)
    if c.conversion and not opts.preview:           # (the Preview's copies are converted already)
        chain = _then(looks.conversion_filter(c), chain)
    if opts.hdr:
        if c.colour != "hlg":
            raise ValueError(f"{c.name} is not HLG footage, so the video cannot be HDR.")
        # Stays HLG. 10-bit 4:4:4 is what the dissolve works in at 10 bits, so convert once here.
        chain = _then(chain, _look_filter(s, opts)) + ["format=yuv444p10le"]
    elif opts.preview:
        pass   # the preview copies are already in normal colour
    elif c.colour == "hlg":
        # Highlights eased in rather than cut off (colour.py). Straight on from the exposure
        # correction's 16-bit colour if there is one, without a trip to YUV and back between.
        chain = _then(chain, hlg_filter(luts_dir()))
    elif c.colour == "pq":
        chain.append("zscale=tin=smpte2084:pin=bt2020:min=bt2020nc:t=linear:npl=203,format=gbrpf32le,"
                     "zscale=p=bt709,tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=tv:dither=error_diffusion")
    if not opts.hdr:
        chain = _then(chain, _look_filter(s, opts)) + ["format=yuv420p"]
    if s.steady is not None and s.steady.steadied:
        # After the colour conversion: zscale given a cropped frame kept putting out the same picture.
        rate = _rate(s, opts)
        first, when = steady.pictures(c, s.start, copy=opts.preview)
        step, size = steady.crop_filter(s.steady, f"st{i}", size, rate, s.source_length, luts_dir(),
                                        first=first, when=when, colours=1 if opts.hdr else 2)
        chain.append(step)
    # Fill the frame: a window of the video's shape, where the user put it (the middle unless
    # moved), cut first and then scaled, so only the pixels kept are scaled.
    cw, ch, x, y = shape.window(size[0], size[1], W, H, s.at)
    if (cw, ch) != tuple(size):
        chain.append(f"crop={cw}:{ch}:{x}:{y}")
    if (cw, ch) != (W, H):
        chain.append(f"scale={W}:{H}:flags=lanczos")
    if abs(s.speed - 1) > 1e-6:
        # The clip's own time until here (the steadying and the held exposure follow it); from here
        # on the video's. The frame rate then shows each frame longer, or leaves some out.
        chain.append(f"setpts=(PTS-STARTPTS)/{s.speed:.6f}")
    # Each frame of the video shows the clip's last frame up to its moment. (Rounded to the nearest
    # instead, a 3x shot would show every frame a third of a frame late: the frame-rate step keeps
    # the last of the clip's frames that round to the same video frame.)
    rounding = ":round=up" if s.speed > 1 + 1e-6 else ""
    chain += [f"fps={fps.numerator}/{fps.denominator}{rounding}", "setsar=1", "settb=AVTB", "setpts=PTS-STARTPTS"]
    if frames:
        # Exactly the frames this shot covers in the video: left to itself a shot comes out about
        # a frame long, and over many hard cuts the cuts drifted late (0.2 s after 30 cuts).
        chain += ["tpad=stop_mode=clone:stop=2", f"trim=end_frame={frames}"]
    return f"[{i}:v]{','.join(chain)}[v{i}]"


def _frame_counts(shots: list[Shot], joins: list[Join], fps: Fraction) -> list[int]:
    """How many frames each shot has, from where it starts and ends in the video, so every cut
    falls on the frame nearest its time."""
    out, t = [], 0.0
    for i, s in enumerate(shots):
        a, b = t, t + s.length
        out.append(max(1, round(b * fps) - round(a * fps)))
        t = b - (joins[i].duration if i < len(joins) else 0.0)
    return out


def _sound(opts: RenderOptions, n: int, length: float) -> tuple[list[str], list[str], list[str]]:
    """The video's sound, which is input number `n`: how ffmpeg reads it, the steps it goes through, and how it is
    written. (Nothing at all for a video without sound.)"""
    if opts.soundtrack:
        read = ["-f", "f32le", "-ar", str(SOUND_RATE), "-ac", "2", "-i", str(Path(opts.soundtrack).absolute())]
        steps, name = [], f"{n}:a"
    elif opts.music:
        read = ["-stream_loop", "-1", "-i", str(Path(opts.music).absolute())]
        chain, name = [f"atrim=0:{length:.3f}", "asetpts=PTS-STARTPTS"], "[aout]"
        if opts.music_fade_in:
            chain.append(f"afade=t=in:st=0:d={opts.music_fade_in:.3f}")
        if opts.music_fade_out:
            fo = min(opts.music_fade_out, length / 3)
            chain.append(f"afade=t=out:st={length - fo:.3f}:d={fo:.3f}")
        steps = [f"[{n}:a]{','.join(chain)}[aout]"]
    else:
        return [], [], []
    return read, steps, ["-map", name, "-c:a", "aac", "-b:a", "128k" if opts.preview else "256k"]


def build_command(shots: list[Shot], out: Path, opts: RenderOptions) -> tuple[list[str], float]:
    if not shots:
        raise ValueError("There are no shots to put in the video.")
    if opts.hdr and opts.preview:
        raise ValueError("The preview is always in normal colour.")
    joins = _joins(shots, opts)
    for i, j in enumerate(joins):
        if j.duration > 0 and min(shots[i].length, shots[i + 1].length) <= j.duration:
            raise ValueError("A shot is shorter than the transition next to it.")
    fps = _frame_rate(shots, opts)
    length = sum(s.length for s in shots) - sum(j.duration for j in joins)

    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-y", "-progress", "pipe:1",
           "-nostats", "-loglevel", "error"]
    for s in shots:
        if not opts.preview:
            cmd += ["-hwaccel", "cuda"]
        cmd += ["-ss", f"{s.start:.3f}", "-t", f"{s.source_length:.3f}", "-i", str(Path(_source(s, opts)).absolute())]
    inputs = len(shots)
    heard, mixed, put_out = _sound(opts, inputs, length)
    inputs += bool(heard)
    cmd += heard
    cards = titles.cards(opts.titles, opts.width, opts.height, length, opts.hdr, luts_dir())
    for c in cards:
        cmd += ["-loop", "1", "-framerate", f"{fps.numerator}/{fps.denominator}", "-t", f"{c.end - c.start:.3f}",
                "-i", str(c.path.absolute())]
    said = subtitles.stream(opts.subtitles, opts.width, opts.height, opts.hdr, _subtitle_dir(out))
    if said:
        cmd += ["-f", "concat", "-safe", "0", "-i", str(said.list.absolute())]

    counts = _frame_counts(shots, joins, fps)
    parts = [_shot_filter(i, s, opts, fps, counts[i]) for i, s in enumerate(shots)]
    last, acc = "v0", shots[0].length
    for i in range(1, len(shots)):
        label = f"x{i}"
        j = joins[i - 1]
        if j.xfade and j.duration > 0:
            T = j.duration
            parts.append(f"[{last}][v{i}]xfade=transition={j.xfade}:duration={T:.3f}:offset={acc - T:.3f}[{label}]")
            acc += shots[i].length - T
        else:
            parts.append(f"[{last}][v{i}]concat=n=2:v=1:a=0[{label}]")
            acc += shots[i].length
        last = label
    if film.used(opts.grade):
        parts += film.steps(last, "film", opts.width, opts.height, opts.grade, opts.hdr)
        last = "film"
    for k, c in enumerate(cards):
        # The text fades in and out, from its own time in the video (after it, the video goes on).
        n, d = inputs + k, c.end - c.start
        fade = min(titles.FADE, d / 3)
        out_fade = "" if c.end >= length - 1e-3 else f",fade=t=out:st={d - fade:.3f}:d={fade:.3f}:alpha=1"
        parts.append(f"[{n}:v]format=rgba,fade=t=in:st=0:d={fade:.3f}:alpha=1{out_fade},"
                     f"setpts=PTS-STARTPTS+{c.start:.3f}/TB[t{k}]")
        parts.append(f"[{last}][t{k}]overlay=x=(W-w)/2:y=(H-h)/2:eof_action=pass:repeatlast=0:format=auto[o{k}]")
        last = f"o{k}"
    if said:
        parts.append(f"[{inputs + len(cards)}:v]format=rgba[said]")
        parts.append(f"[{last}][said]overlay=x={said.x}:y={said.y}:eof_action=pass:repeatlast=0:format=auto[os]")
        last = "os"
    fades = []
    if opts.fade_in:
        fades.append(f"fade=t=in:st=0:d={opts.fade_in:.3f}")
    if opts.fade_out:
        fades.append(f"fade=t=out:st={length - opts.fade_out:.3f}:d={opts.fade_out:.3f}")
    final = [f"setparams={HDR_TAGS}", "format=p010le"] if opts.hdr else ["format=yuv420p"]
    parts.append(f"[{last}]{','.join(fades + final)}[vout]")
    parts += mixed
    cmd += ["-filter_complex", ";".join(parts), "-map", "[vout]", *put_out]
    if opts.hdr:
        # H.264 cannot be 10-bit on the graphics card, so HDR is always H.265 (YouTube takes it).
        cmd += ["-c:v", "hevc_nvenc", "-profile:v", "main10", "-tag:v", "hvc1"]
    elif opts.codec == "h264":
        cmd += ["-c:v", "h264_nvenc", "-profile:v", "high"]
    else:
        cmd += ["-c:v", "hevc_nvenc", "-profile:v", "main", "-tag:v", "hvc1"]
    if opts.preview:
        # Fast, with a keyframe every half second so the player can jump anywhere at once.
        cmd += ["-preset", "p1", "-rc", "vbr", "-cq", str(opts.quality), "-b:v", "0", "-g", "15", "-bf", "0"]
    else:
        cmd += ["-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(opts.quality), "-b:v", "0",
                *_most_data(opts, fps), "-spatial-aq", "1", "-temporal-aq", "1"]
    if opts.hdr:
        cmd += ["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc"]
    else:
        cmd += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    cmd += ["-color_range", "tv", "-r", f"{fps.numerator}/{fps.denominator}", "-t", f"{length:.3f}", "-movflags", "+faststart",
            str(Path(out).absolute())]   # full paths: ffmpeg runs in the curve folder (see render)
    return cmd, length


class Failed(RuntimeError):
    """The video could not be made: why, in plain words. `log` is the file with all that ffmpeg said."""

    def __init__(self, why: str, log: Path | None = None):
        super().__init__(why)
        self.log = log


KEEP_FAILED = 5          # the logs of the last few failed videos and Previews are kept

# One error makes everything after it in the chain stop too, so ffmpeg's last lines never tell what went
# wrong: these only follow from it. A decoder's own lines are about a damaged picture here and there, or
# about a clip that no longer fits on the graphics card beside the others (from about 17 shots in 4K on
# an 8 GB card): the processor reads that one instead. The video is made all the same.
_FOLLOWS = re.compile(r"Task finished with error|Terminating thread|Could not open encoder before EOF|"
                      r"Nothing was written into output|Error reinitializing filters|Conversion failed")
_FROM = re.compile(r"^(\[[^]]* @ [0-9a-f]+\] ?)+")          # "[Parsed_concat_21 @ 0000013d11396500] ..."
_DECODER = re.compile(r"^\[(h264|hevc|av1|vp9|mpeg4|mjpeg|prores|aac|opus|pcm_\w+)(_cuvid)? @")
_MEANS = (
    (r"out of memory|OUT_OF_MEMORY|Cannot allocate memory",
     "The graphics card ran out of memory. Close other programs that use it (games, video programs, many "
     "browser tabs) and try again. If that isn't enough, make the video in 1080p or with fewer shots."),
    (r"No space left on device|not enough space on the disk", "The disk is full. Free up some space on it and try again."),
    (r"required nvenc API version|minimum required Nvidia driver",
     "The graphics card's driver is too old for this. Get the newest one from nvidia.com/drivers and try again."),
)


def why_failed(said: str, code: int) -> str:
    """The reason a video failed, in plain words, from what ffmpeg `said` and its exit code."""
    lines = [x.strip() for x in said.splitlines() if x.strip()]
    first = next((x for x in lines if not _FOLLOWS.search(x) and not _DECODER.match(x)), None)
    for pattern, meaning in _MEANS:
        if any(re.search(pattern, x) for x in ([first] if first else lines)):
            return meaning
    for x in lines:
        m = re.match(r"Error opening input file (.+?)\.?$", x)
        if m:
            name = re.split(r"[\\/]", m[1])[-1]
            if any("No such file" in y for y in lines):
                gone = ("song was moved or deleted, choose another one" if Path(name).suffix.lower() in MUSIC_EXTENSIONS
                        else "clip was moved or deleted, untick the shots from it")
                return f"{name} can't be found. Is the disk it is on connected? If the {gone} and try again."
            return (f"{name} can't be read: the file is damaged, or its disk has a problem. Untick the shots from it "
                    f"and try again.")
    first = first or next((x for x in lines if _FOLLOWS.search(x)), None)
    if first:
        return f"ffmpeg, the program that makes it, said: “{_FROM.sub('', first)}”"
    code &= 0xFFFFFFFF
    if 0xC0000000 <= code < 0xD0000000:
        return f"ffmpeg, the program that makes it, crashed (code {code:X}). Try once more."
    return f"ffmpeg, the program that makes it, stopped without saying why (code {code if code < 2**31 else code - 2**32})."


def _keep_log(log: Path, preview: bool) -> Path:
    """Keeps a failed video's log as a file of its own: the next video would write over it."""
    kept = log.with_name(f"failed-{'preview' if preview else 'video'} {datetime.now():%Y-%m-%d %H-%M-%S}.log")
    try:
        shutil.copyfile(log, kept)
        for old in sorted(log.parent.glob("failed-*.log"), key=lambda f: f.stat().st_mtime)[:-KEEP_FAILED]:
            old.unlink()
    except OSError:
        return log
    return kept


_TIME = re.compile(r"out_time_us=(\d+)")


def render(shots: list[Shot], out: Path, opts: RenderOptions, progress=None, cancel=None) -> Path:
    """Makes the video. `progress(fraction)` is called as it goes; `cancel()` stops it."""
    try:
        return _render(shots, out, opts, progress, cancel)
    finally:
        if opts.subtitles:
            shutil.rmtree(_subtitle_dir(out), ignore_errors=True)


def sound_anew(pictures: Path, shots: list[Shot], out: Path, opts: RenderOptions, cancel=None) -> Path:
    """A video that is just like `pictures`, one made before, but for its sound: the pictures are taken over from there
    as they are. A matter of a second, where making them all again takes the longer the more shots there are."""
    length = video_length(shots, opts)
    heard, mixed, put_out = _sound(opts, 1, length)
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-y", "-progress", "pipe:1", "-nostats",
           "-loglevel", "error", "-i", str(Path(pictures).absolute()), *heard]
    if mixed:
        cmd += ["-filter_complex", ";".join(mixed)]
    cmd += ["-map", "0:v:0", "-c:v", "copy", *put_out, "-t", f"{length:.3f}", "-movflags", "+faststart", str(Path(out).absolute())]
    return _run(cmd, length, out, opts, None, cancel)


def _render(shots, out, opts, progress, cancel) -> Path:
    shots = steady.settled(shots, cancel)
    cmd, length = build_command(shots, out, opts)
    # The filter description goes in a file: with many shots it can pass Windows' limit on the
    # length of a command.
    i = cmd.index("-filter_complex")
    luts_dir().mkdir(parents=True, exist_ok=True)
    graph = luts_dir() / f"graph-{hashlib.sha1(str(out).encode()).hexdigest()[:10]}.txt"
    graph.write_text(cmd[i + 1], encoding="utf-8")
    cmd[i:i + 2] = ["-/filter_complex", graph.name]
    try:
        return _run(cmd, length, out, opts, progress, cancel)
    finally:
        graph.unlink(missing_ok=True)


def _run(cmd: list[str], length: float, out: Path, opts: RenderOptions, progress, cancel) -> Path:
    """Lets ffmpeg make `out`, and says why if it can't."""
    log = paths.logs_dir() / ("preview.log" if opts.preview else "render.log")
    with open(log, "w", encoding="utf-8") as errors:
        errors.write(subprocess.list2cmdline(cmd) + "\n\n")
        errors.flush()
        luts_dir().mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True,
                                creationflags=NO_WINDOW, cwd=luts_dir())
        for line in proc.stdout:
            m = _TIME.match(line.strip())
            if m and progress:
                progress(min(1.0, int(m.group(1)) / 1e6 / length))
            if cancel and cancel():
                proc.kill()
                proc.wait()
                out.unlink(missing_ok=True)
                raise Cancelled
        proc.wait()
    if proc.returncode != 0:
        out.unlink(missing_ok=True)
        said = log.read_text(encoding="utf-8", errors="replace").split("\n", 1)[-1]     # (after the command itself)
        raise Failed(why_failed(said, proc.returncode), _keep_log(log, opts.preview))
    return out
