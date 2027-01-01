"""The edit as a timeline for Adobe Premiere Pro, with the original clips on it.

Premiere opens the cut lists of the old Final Cut Pro 7 (an XML file, "xmeml"): File > Import. The timeline
then has every shot where the video has it, to the frame, from the original files: its part of the clip, its
speed, the transitions, the window of a tall or square video, the music with its fades, and the clips' own
sound. From there everything can be changed further. Premiere only refers to the clips, as Reelcut does:
nothing is copied, and the clips aren't changed.

What such a file can't say stays behind: the looks and the brightness, the steadying, the held exposure, film's
texture and the text (`left_out` names what an edit has of these).

How the format counts:
  - everything in frames of the timeline. A shot's `in` and `out` too, and as if its clip had been slowed down or
    sped up as a whole first: a shot at half speed that starts 10 s into its clip has its `in` at 20 s.
  - two shots with a transition between them overlap. The transition says where it starts and ends, the shots
    beside it have -1 there, and their `in` and `out` take in all of the overlap.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

import numpy as np

from . import film, render, shape, sound, styles
from .media import Clip

SUFFIX = ".xml"
# Reelcut's transitions (ffmpeg's names) and what Premiere makes of them: a name, and for a wipe the angle it goes
# in. These are all it knows from such a file (it writes no others itself); any other becomes a dissolve, as long
# and in the same place.
DISSOLVE = ("Cross Dissolve", None)
TRANSITIONS: dict[str, tuple[str, int | None]] = {
    "fade": DISSOLVE, "fadeblack": ("Dip to Color Dissolve", None),
    "wipeleft": ("Edge Wipe", 270), "wiperight": ("Edge Wipe", 90),        # (the side the next shot comes from)
    "smoothleft": ("Edge Wipe", 270), "smoothright": ("Edge Wipe", 90)}


def _el(parent, tag: str, text=None, **attributes) -> ET.Element:
    e = ET.SubElement(parent, tag, {k: str(v) for k, v in attributes.items()})
    if text is not None:
        e.text = {True: "TRUE", False: "FALSE"}.get(text, str(text)) if isinstance(text, bool) else str(text)
    return e


def _rate(parent, fps: Fraction) -> None:
    """25 is 25; 29.97 is written as 30, "ntsc" (a thousandth slower)."""
    base = round(fps)
    r = _el(parent, "rate")
    _el(r, "timebase", base)
    _el(r, "ntsc", abs(fps - Fraction(base * 1000, 1001)) < abs(fps - base))


def exact_rate(fps: float) -> Fraction:
    """The nearest frame rate the format can say: a whole number, or one a thousandth slower."""
    base = max(1, round(fps))
    slower = Fraction(base * 1000, 1001)
    return slower if abs(fps - slower) < abs(fps - base) else Fraction(base)


def _url(path: Path) -> str:
    p = os.path.abspath(path).replace("\\", "/")
    return "file://localhost/" + quote(p.lstrip("/") if not p.startswith("//") else p, safe="/")


class _Files:
    """Every file once in full; after that by its number."""

    def __init__(self):
        self.ids: dict[str, str] = {}

    def add(self, parent, path: Path, rate: Fraction, seconds: float, clip: Clip | None = None) -> None:
        known = str(path) in self.ids
        fid = self.ids.setdefault(str(path), f"file-{len(self.ids) + 1}")
        f = _el(parent, "file", id=fid)
        if known:
            return
        _el(f, "name", path.name)
        _el(f, "pathurl", _url(path))
        _rate(f, rate)
        _el(f, "duration", round(seconds * rate))
        media = _el(f, "media")
        if clip is not None:
            about = _el(_el(media, "video"), "samplecharacteristics")
            _rate(about, rate)
            width, height = clip.as_stored(clip.width, clip.height)
            _el(about, "width", width)
            _el(about, "height", height)
            _el(about, "pixelaspectratio", "square")
        if clip is None or clip.audio:
            audio = _el(media, "audio")
            about = _el(audio, "samplecharacteristics")
            _el(about, "depth", 16)
            _el(about, "samplerate", 48000)
            _el(audio, "channelcount", 2)


def _effect(parent, name: str, effectid: str, category: str, kind: str, media: str) -> ET.Element:
    e = _el(parent, "effect")
    for tag, text in (("name", name), ("effectid", effectid), ("effectcategory", category), ("effecttype", kind),
                      ("mediatype", media)):
        _el(e, tag, text)
    return e


def _parameter(effect, pid: str, name: str, value, low=None, high=None) -> ET.Element:
    p = _el(effect, "parameter", authoringApp="PremierePro")
    _el(p, "parameterid", pid)
    _el(p, "name", name)
    if low is not None:
        _el(p, "valuemin", low)
        _el(p, "valuemax", high)
    if value is not None:
        _el(p, "value", value)
    return p


def _number(v: float) -> str:
    return f"{v:.6f}".rstrip("0").rstrip(".")


def _speed(item, speed: float, media: str = "video") -> None:
    if abs(speed - 1) < 1e-6:
        return
    e = _effect(_el(item, "filter"), "Time Remap", "timeremap", "motion", "motion", media)
    _parameter(e, "variablespeed", "variablespeed", 0, 0, 1)
    _parameter(e, "speed", "speed", _number(speed * 100), -100000, 100000)
    _parameter(e, "reverse", "reverse", False)
    _parameter(e, "frameblending", "frameblending", False)


def _window(item, s: "render.Shot", W: int, H: int) -> None:
    """The size and place of the picture, where the clip hasn't the video's own size: the window of a tall or
    square video, or a clip of another size filling the picture."""
    c = s.clip
    cw, ch, x, y = shape.window(c.width, c.height, W, H, s.at)
    scale = max(W / cw, H / ch)
    # How far the clip's middle is from the middle of the video, in the video's pixels. (Premiere takes it as a
    # share of the clip's size, whatever the scale.)
    right, down = (c.width / 2 - (x + cw / 2)) * scale, (c.height / 2 - (y + ch / 2)) * scale
    if abs(scale - 1) < 1e-4 and abs(right) < 0.5 and abs(down) < 0.5 and not c.turned:
        return
    width, height = c.as_stored(c.width, c.height)
    e = _effect(_el(item, "filter"), "Basic Motion", "basic", "motion", "motion", "video")
    _parameter(e, "scale", "Scale", _number(scale * 100), 0, 1000)
    at = _el(_parameter(e, "center", "Center", None), "value")
    _el(at, "horiz", _number(right / width))
    _el(at, "vert", _number(down / height))
    if c.turned:                                        # filmed on its side: Premiere shows it lying down
        _parameter(e, "rotation", "Rotation", c.turned, -8640, 8640)


def _transition(track, start: int, end: int, fps: Fraction, xfade: str = "fade", alignment: str = "center") -> None:
    t = _el(track, "transitionitem")
    _el(t, "start", start)
    _el(t, "end", end)
    _el(t, "alignment", alignment)
    _rate(t, fps)
    name, angle = TRANSITIONS.get(xfade, DISSOLVE)
    e = _effect(t, name, name, "Dissolve" if angle is None else "Wipe", "transition", "video")
    _el(e, "wipecode", 0 if angle is None else 2)
    _el(e, "wipeaccuracy", 100)
    _el(e, "startratio", 0)
    _el(e, "endratio", 1)
    _el(e, "reverse", False)
    if angle is not None:
        _parameter(e, "directionofwipe", "Angle", angle, -360, 360)


MOST = 3.98109              # the loudest it can say (12 dB more than recorded)


def _levels(item, points: list[tuple[float, float]], fps: Fraction, first: int, length: int) -> None:
    """The loudness over time: `points` are (seconds into the item, 1 = as recorded). `first`: the item's `in`."""
    frames: dict[int, float] = {}
    for t, v in points:
        frames[min(max(0, round(t * fps)), length - 1)] = min(v, MOST)
    keys = sorted(frames.items())
    if all(abs(v - 1) < 1e-3 for _, v in keys):
        return
    e = _effect(_el(item, "filter"), "Audio Levels", "audiolevels", "audiolevels", "audiolevels", "audio")
    p = _parameter(e, "level", "Level", _number(keys[0][1]), 0, MOST)
    if len({v for _, v in keys}) == 1:
        return
    for frame, v in keys:
        k = _el(p, "keyframe")
        _el(k, "when", first + frame)
        _el(k, "value", _number(v))


def _line(points: list[tuple[float, float]], t: float) -> float:
    return float(np.interp(t, [p[0] for p in points], [p[1] for p in points]))


def _multiplied(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Two loudness lines, one on top of the other."""
    return [(t, _line(a, t) * _line(b, t)) for t in sorted({t for t, _ in a} | {t for t, _ in b})]


def _bumps(spans, heights, low, rise: float, fall: float, length: float) -> list[tuple[float, float]]:
    """A loudness line that goes from `low` to the height of each span and back; spans closer than that meet at
    whatever height they reach."""
    corners = {0.0, length}
    for (a, b) in spans:
        corners |= {t for t in (a - rise, a, b, b + fall) if 0 < t < length}

    def at(t):
        v = low
        for (a, b), h in zip(spans, heights):
            near = 1.0 if a <= t <= b else max(0.0, 1 - (a - t) / rise) if t < a else max(0.0, 1 - (t - b) / fall)
            if abs(low + (h - low) * near - low) > abs(v - low):
                v = low + (h - low) * near
        return v
    return [(t, at(t)) for t in sorted(corners)]


class _Pair:
    """Two tracks that Premiere shows as one, in stereo."""

    def __init__(self, audio, first: int):
        self.first = first                  # the number of its first track (from 1)
        self.until = 0                      # where the last sound on it ends
        self.count = 0
        self.tracks = [_el(audio, "track", currentExplodedTrackIndex=k, totalExplodedTrackCount=2,
                           premiereTrackType="Stereo") for k in range(2)]

    def add(self, parts: list[ET.Element], until: int, picture: tuple[ET.Element, int] | None = None) -> None:
        """A sound, left and right, just put on the tracks. `picture`: the shot it belongs to, and its number."""
        self.until = until
        self.count += 1
        for k, e in enumerate(parts):
            about = _el(e, "sourcetrack")
            _el(about, "mediatype", "audio")
            _el(about, "trackindex", k + 1)
        for e in ([picture[0]] if picture else []) + parts:
            if picture:
                self._link(e, picture[0], "video", 1, picture[1])
            for k, x in enumerate(parts):
                _el(self._link(e, x, "audio", self.first + k, self.count), "groupindex", 1)

    @staticmethod
    def _link(e, to: ET.Element, kind: str, track: int, number: int) -> ET.Element:
        link = _el(e, "link")
        for tag, v in (("linkclipref", to.get("id")), ("mediatype", kind), ("trackindex", track), ("clipindex", number)):
            _el(link, tag, v)
        return link


def timeline(shots: "list[render.Shot]", opts: "render.RenderOptions", name: str, mode: str = "off",
             song: float | None = None, speech_of=None) -> str:
    """The cut list, as text. `opts` are the video's own; `mode`: what is heard of the clips (sound.MODES);
    `song`: how long the music is, in seconds. `speech_of(clip)`: where someone speaks in it, or None when that
    isn't known (sound.known)."""
    speech_of = speech_of or sound.known
    joins = render._joins(shots, opts)
    fps = exact_rate(render._frame_rate(shots, opts))
    length = render.video_length(shots, opts)
    total = round(length * fps)
    pieces = sound.pieces(shots, joins, mode)
    files = _Files()

    root = ET.Element("xmeml", version="4")
    seq = _el(root, "sequence", id="sequence-1")
    _el(seq, "duration", total)
    _rate(seq, fps)
    _el(seq, "name", name)
    media = _el(seq, "media")
    video = _el(media, "video")
    about = _el(_el(video, "format"), "samplecharacteristics")
    _rate(about, fps)
    _el(about, "width", opts.width)
    _el(about, "height", opts.height)
    _el(about, "anamorphic", False)
    _el(about, "pixelaspectratio", "square")
    _el(about, "fielddominance", "none")
    track = _el(video, "track")

    # Where each shot starts and ends on the timeline, in whole frames, just as in the video (render._frame_counts)
    places = [(round(p.at * fps), round((p.at + p.length) * fps)) for p in pieces]
    # A shot shorter than its two transitions together: the first one ends where the second starts
    for i in range(len(places) - 2):
        places[i] = places[i][0], min(places[i][1], places[i + 2][0])
    items = []

    def item(parent, i: int, kind: str, k: int = 0) -> ET.Element:
        p = pieces[i]
        a, b = places[i]
        e = _el(parent, "clipitem", id=f"shot-{i + 1}" + (f"-sound-{k + 1}" if kind == "audio" else ""),
                **({"premiereChannelType": "stereo"} if kind == "audio" else {}))
        _el(e, "name", p.clip.name)
        _el(e, "enabled", True)
        _el(e, "duration", round(p.clip.duration / p.speed * fps))
        _rate(e, fps)
        first = round(p.start / p.speed * fps)
        joined = kind == "video"
        _el(e, "start", -1 if joined and p.fade_in else a)
        _el(e, "end", -1 if joined and p.fade_out else b)
        _el(e, "in", first)
        _el(e, "out", first + b - a)
        files.add(e, p.clip.path, exact_rate(p.clip.fps), p.clip.duration, p.clip)
        return e

    # The fades from and to black stay clear of the transitions: two can't share a frame here
    light = min(round(opts.fade_in * fps), places[1][0] if len(places) > 1 else places[0][1])
    dark = max(total - round(opts.fade_out * fps), places[-2][1] if len(places) > 1 else light)
    if light > 0:
        _transition(track, 0, light, fps, alignment="start-black")
    for i, s in enumerate(shots):
        e = item(track, i, "video")
        _speed(e, s.speed)
        _window(e, s, opts.width, opts.height)
        items.append(e)
        if pieces[i].fade_out:
            _transition(track, places[i + 1][0], places[i][1], fps, joins[i].xfade)
    if dark < places[-1][1]:
        _transition(track, dark, places[-1][1], fps, alignment="end-black")

    # The clips' own sound: shots that overlap take turns on two pairs of tracks
    audio = _el(media, "audio")
    _el(audio, "numOutputChannels", 2)
    about = _el(_el(audio, "format"), "samplecharacteristics")
    _el(about, "depth", 16)
    _el(about, "samplerate", 48000)
    pairs: list[_Pair] = []
    spoken = {}
    for i, p in enumerate(pieces):
        got = speech_of(p.clip) if p.heard else None
        spoken[i] = sound.spoken(p, got) if got is not None else None
    levels = sound.steadies(pieces, {i: words for i, words in spoken.items() if words is not None}, bool(opts.music))
    said = {}
    for i, p in enumerate(pieces):
        words = spoken[i]
        if _silent(p, words):
            continue
        said[i] = words
        a, b = places[i]
        pair = next((x for x in pairs if x.until <= a), None)
        if pair is None:
            pairs.append(pair := _Pair(audio, 2 * len(pairs) + 1))
        v = p.volume
        line = [(0.0, 0.0 if p.fade_in else v), (p.fade_in, v), (p.length - p.fade_out, v), (p.length, 0.0 if p.fade_out else v)]
        if words is not None and p.mode == "speech":
            line = _multiplied(line, _bumps(words, [1.0] * len(words), 0.0, sound.EARLY, sound.LATE, p.length))
        elif words is not None:
            line = [(t, v * levels[i][0]) for t, v in line]
        parts = [item(t, i, "audio", k) for k, t in enumerate(pair.tracks)]
        for e in parts:
            _speed(e, p.speed, "audio")
            _levels(e, line, fps, round(p.start / p.speed * fps), b - a)
        pair.add(parts, b, picture=(items[i], i + 1))

    if opts.music:
        from . import music
        _music(_Pair(audio, 2 * len(pairs) + 1), files, opts, fps, total, length,
               song or music.load(opts.music).duration, sound.ducking(pieces, said))
    ET.indent(root, " ")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n'
            + ET.tostring(root, encoding="unicode") + "\n")


def _music(pair: _Pair, files: _Files, opts, fps: Fraction, total: int, length: float, song: float, ducks) -> None:
    out = min(opts.music_fade_out, length / 3)
    line = [(0.0, 0.0 if opts.music_fade_in else 1.0), (opts.music_fade_in, 1.0), (length - out, 1.0),
            (length, 0.0 if out else 1.0)]
    if ducks:
        line = _multiplied(line, _bumps([d[:2] for d in ducks], [1 - (1 - sound.DUCK) * d[2] for d in ducks], 1.0,
                                        sound.DOWN, sound.UP, length))
    at, once = 0, max(1, round(song * fps))
    while at < total:                                   # (it starts again when it is shorter than the video)
        frames = min(once, total - at)
        a, b = float(at / fps), float((at + frames) / fps)
        mine = [(0.0, _line(line, a)), *((t - a, v) for t, v in line if a < t < b), (b - a, _line(line, b))]
        parts = []
        for k, t in enumerate(pair.tracks):
            e = _el(t, "clipitem", id=f"music-{pair.count + 1}-{k + 1}", premiereChannelType="stereo")
            _el(e, "name", Path(opts.music).name)
            _el(e, "enabled", True)
            _el(e, "duration", once)
            _rate(e, fps)
            _el(e, "start", at)
            _el(e, "end", at + frames)
            _el(e, "in", 0)
            _el(e, "out", frames)
            files.add(e, Path(opts.music), fps, song)
            _levels(e, mine, fps, 0, frames)
            parts.append(e)
        pair.add(parts, at + frames)
        at += frames


def left_out(shots, opts) -> list[str]:
    """What the video has and the timeline doesn't, in words."""
    g = opts.grade
    out = []
    if g.used or g.sliders or g.exposure:
        out.append("the looks and colours")
    if any(abs(s.stops) > 0.02 or s.black or s.warmth for s in shots):
        out.append("the brightness and colour of single shots")
    if any(s.clip.conversion for s in shots):
        out.append("the conversion of flat clips to normal colour")
    if any(s.steady is not None and s.steady.steadied for s in shots):
        out.append("the steadying")
    if any(s.hold is not None for s in shots):
        out.append("the held exposure")
    if film.used(g):
        out.append("the film texture")
    if opts.titles:
        out.append("the text")
    return out


def _silent(p: sound.Piece, words: list | None) -> bool:
    """Whether Reelcut leaves a shot's own sound out. `words`: the speech in it, or None when that isn't known."""
    return not p.heard or p.mode == "speech" and words == []


def off_pitch(shots, opts, mode: str, speech_of=None) -> bool:
    """Whether a shot is heard at another speed than it was filmed at: in Premiere Pro it sounds higher or lower."""
    def words(p):
        got = (speech_of or sound.known)(p.clip)
        return None if got is None else sound.spoken(p, got)
    return any(abs(p.speed - 1) > 0.01 and not _silent(p, words(p) if p.heard else None)
               for p in sound.pieces(shots, render._joins(shots, opts), mode))


def other_transitions(shots, opts) -> list[str]:
    """The transitions that become dissolves, by their names in the window ("pushes", "zooms")."""
    used = {j.xfade for j in render._joins(shots, opts) if j.xfade}
    return [plural for _, plural, names in styles.TRANSITIONS.values()
            if any(n in used and n not in TRANSITIONS for n in names)]


def write(path: Path, shots, opts, mode: str = "off", song: float | None = None) -> Path:
    """Saves it as a new file (never over another one)."""
    text = timeline(shots, opts, path.stem, mode, song)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path
