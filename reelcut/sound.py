"""The sound: speech found in the clips, and the soundtrack mixed from their sound and the music.

Drones record no sound, so with drone clips the music is all there is (render.py lays it under the
video by itself). Clips from a phone or an action camera have their own sound, and Reelcut can keep
it:
  - "speech": only where someone speaks; wind and engine noise in between are left out,
  - "all":    all of it, quietly under the music, and fully where someone speaks,
  - "off":    none of it.
Where someone is heard speaking, the music eases down and comes back up afterwards; a cough or a
single word leaves it as it is.

That is for the whole video. For a single shot the user can choose otherwise: what is heard of it, and how
loud (`of_a_shot`). At another speed a shot's sound keeps its pitch.

Speech is found by Silero VAD (MIT licence): a 2 MB model that runs on the processor with
onnxruntime. It is downloaded once, like the AI model, and what it finds is kept for each clip.

The soundtrack is mixed here, sample by sample, with the shots placed exactly where the video has
them (a dissolve overlaps two shots, so their sound crossfades over the same time), then handed to
render.py as one finished track.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import threading
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths, proxies
from . import speed as speedmod
from .media import NO_WINDOW, Cancelled, Clip
from .styles import Join

MODES = ("speech", "all", "off")
RATE = 48000                 # the soundtrack's samples per second (stereo, 32-bit float)

MODEL_URL = "https://github.com/snakers4/silero-vad/raw/v6.3/src/silero_vad/data/silero_vad.onnx"
MODEL_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
MODEL_FILE = "silero-vad-6.3.onnx"
VAD_RATE = 16000
CHUNK = 512                  # 32 ms at 16 kHz: what the model looks at in one go
CONTEXT = 64                 # the end of the previous chunk, which the model also wants
CACHE_VERSION = 1

# How speech is turned into times: likely above START, unlikely below END; pauses shorter than
# GAP keep a sentence together; anything shorter than SHORTEST is a cough or a bump, not speech.
START, END = 0.5, 0.35
GAP, SHORTEST = 0.35, 0.25

# Levels (1.0 = the loudest a sample can be).
SPEECH_LEVEL = 0.125         # speech brought to about -18 dB (average), whatever the camera did
AMBIENT_LEVEL = 0.05         # a shot without speech, about -26 dB
UNDER_MUSIC = 0.4            # the clip's own sound between speech, when there is music (-8 dB)
DUCK = 0.35                  # the music while someone speaks (-9 dB: still clearly there)
EARLY, LATE = 0.25, 0.5      # the clip sound opens this long before speech and stays after it
DOWN, UP = 1.0, 2.0          # the music eases down over DOWN seconds and back up over UP seconds
JOIN_SPEECH = 3.0            # speech this close together keeps the music down in between, not pumping
# A cough, a grunt or a single word doesn't lower the music: a stretch with less than BRIEF seconds
# of speech in it leaves the music as it is, one with FULL seconds or more lowers it all the way,
# and anything between lowers it part of the way.
BRIEF, FULL = 0.6, 2.0
CLICK = 0.02                 # tiny fades at hard cuts so the sound doesn't click
# How loud the user can have a single shot (1 = as Reelcut makes it): silent to four times as loud, on a slider with
# 1 in its middle.
LOUDEST = 4.0
BY_HAND = tuple(round(0.05 * i, 2) for i in range(21)) + (
    1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.25, 3.5, 3.75, LOUDEST)
TOP = 0.89                   # a shot made louder goes no higher than this (-1 dB): see _held_down


class SoundError(RuntimeError):
    pass


def model_path() -> Path:
    return paths.models_dir() / MODEL_FILE


def ensure_model() -> Path:
    """Downloads the speech model once (2 MB) and checks it is the right file."""
    p = model_path()
    if p.exists():
        return p
    part = p.with_suffix(".part")
    try:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Reelcut"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except OSError as e:
        raise SoundError(f"Could not download the speech finder (2 MB): {e}") from e
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise SoundError("The downloaded speech finder was not the expected file, so it wasn't used.")
    part.write_bytes(data)
    part.replace(p)
    return p


def decode(path: Path, start: float = 0.0, length: float | None = None, rate: int = RATE,
           channels: int = 2, tempo: float = 1.0) -> np.ndarray:
    """The sound of a file as float samples, shape (samples, channels); silence when it has none.
    With a `tempo` (1.1 = 10 % faster) it is played that much faster or slower at the same pitch, so
    `length` seconds of the file come out as length / tempo."""
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if length is not None:
        cmd += ["-t", f"{length:.3f}"]
    cmd += ["-i", str(Path(path).absolute()), "-vn", "-map", "0:a:0?", "-ac", str(channels), "-ar", str(rate)]
    if abs(tempo - 1) > 1e-6:
        cmd += ["-af", ",".join(f"atempo={v:.6f}" for v in _in_steps(tempo))]
    cmd += ["-f", "f32le", "-"]
    if length is not None:
        length = length / tempo
    r = subprocess.run(cmd, capture_output=True, creationflags=NO_WINDOW)
    if r.returncode != 0 and not _has_sound(path):
        n = int(round(length * rate)) if length is not None else 0
        return np.zeros((n, channels), np.float32)          # no sound in the file: silence
    if r.returncode != 0:
        msg = r.stderr.decode("utf-8", "replace").strip().splitlines()
        raise SoundError(f"Could not read the sound of {Path(path).name}" + (f": {msg[-1]}" if msg else "."))
    x = np.frombuffer(r.stdout, np.float32).reshape(-1, channels)
    if length is not None:
        want = int(round(length * rate))
        x = x[:want] if len(x) >= want else np.vstack([x, np.zeros((want - len(x), channels), np.float32)])
    return x


def _in_steps(tempo: float) -> list[float]:
    """ffmpeg slows sound down to half speed at most in one go, and beyond twice the speed it drops some of it: so
    a bigger change is made in steps."""
    out = []
    while tempo < 0.5 - 1e-9:
        out.append(0.5)
        tempo /= 0.5
    while tempo > 2 + 1e-9:
        out.append(2.0)
        tempo /= 2
    return out + [tempo]


def _has_sound(path: Path) -> bool:
    r = subprocess.run([str(paths.ffmpeg_tool("ffprobe")), "-v", "error", "-select_streams", "a",
                        "-show_entries", "stream=index", "-of", "csv=p=0", str(Path(path).absolute())],
                       capture_output=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    return bool(r.stdout.strip())


# --- finding speech --------------------------------------------------------------------------
class SpeechFinder:
    def __init__(self):
        import onnxruntime
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(ensure_model()), sess_options=opts,
                                                    providers=["CPUExecutionProvider"])

    def chances(self, samples: np.ndarray, cancel=None) -> np.ndarray:
        """How likely each 32 ms of 16 kHz mono sound is speech (0..1)."""
        n = len(samples) // CHUNK
        out = np.zeros(n, np.float32)
        state = np.zeros((2, 1, 128), np.float32)
        context = np.zeros((1, CONTEXT), np.float32)
        sr = np.array(VAD_RATE, dtype=np.int64)
        for i in range(n):
            if cancel and i % 500 == 0 and cancel():
                raise Cancelled
            x = np.concatenate([context, samples[i * CHUNK:(i + 1) * CHUNK][None, :]], axis=1)
            p, state = self.session.run(None, {"input": x, "state": state, "sr": sr})
            out[i] = p[0, 0]
            context = x[:, -CONTEXT:]
        return out


def segments(chances: np.ndarray, step: float = CHUNK / VAD_RATE) -> list[tuple[float, float]]:
    """Times (seconds) where someone speaks, from the chances per step."""
    found, on, start, quiet = [], False, 0.0, None
    for i, p in enumerate(chances):
        t = i * step
        if not on:
            if p >= START:
                on, start, quiet = True, t, None
        elif p < END:
            if quiet is None:
                quiet = t
            if t - quiet >= GAP:
                found.append((start, quiet))
                on, quiet = False, None
        else:
            quiet = None
    if on:
        found.append((start, quiet if quiet is not None else len(chances) * step))
    return [(round(a, 3), round(b, 3)) for a, b in found if b - a >= SHORTEST]


def _cache_file() -> Path:
    return paths.cache_dir() / f"speech-v{CACHE_VERSION}.json"


_saving = threading.Lock()      # the background job and a video being made may listen at the same time


def _load_cache() -> dict:
    try:
        return json.loads(_cache_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def known(clip: Clip) -> list[tuple[float, float]] | None:
    """The speech already found in this clip, or None if it hasn't been looked for yet."""
    if not clip.audio:
        return []
    hit = _load_cache().get(clip.key)
    return [tuple(s) for s in hit] if hit is not None else None


def quick_source(clip: Clip) -> Path:
    """The file to listen to: the small preview copy when there is one with the sound in it."""
    copy = proxies.proxy_path(clip)
    return copy if copy.exists() and _has_sound(copy) else clip.path


def speech(clip: Clip, finder: SpeechFinder | None = None, cancel=None) -> list[tuple[float, float]]:
    """Where someone speaks in the clip (seconds from its start). Kept, so asked again it's instant.
    Listens to the small preview copy when there is one: that takes a fifth of a second, where the
    original (gigabytes, perhaps on a slow disk) has to be read from end to end. On 21 clips of an action
    camera the two gave the same times for 97 % of the speech."""
    hit = known(clip)
    if hit is not None:
        return hit
    finder = finder or SpeechFinder()
    found = segments(finder.chances(decode(quick_source(clip), rate=VAD_RATE, channels=1)[:, 0], cancel))
    with _saving:
        cache = _load_cache()
        cache[clip.key] = found
        tmp = _cache_file().with_suffix(".part")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(_cache_file())
    return found


# --- mixing --------------------------------------------------------------------------------
@dataclass
class Piece:
    """One shot's part of the soundtrack."""
    clip: Clip
    start: float           # in the clip, seconds
    length: float          # in the video, seconds
    at: float              # where it starts in the video, seconds
    fade_in: float         # the join before it (0 = a hard cut)
    fade_out: float        # the join after it
    speed: float = 1.0     # how fast the shot plays (speed.py)
    mode: str = "all"      # what is heard of its own sound: one of MODES ...
    volume: float = 1.0    # ... and how loud (1 = as Reelcut makes it)
    chosen: bool = False   # the user wants to hear all of just this shot's sound

    @property
    def heard(self) -> bool:
        return self.mode != "off" and bool(self.clip.audio)

    def beside_music(self) -> float:
        """How loud what isn't speech is when there is music as well. Under it, as "All of it, under the music" says;
        but not in a shot whose sound the user chose to hear, and the louder it is made the less."""
        return 1.0 if self.chosen else UNDER_MUSIC ** (1 - min(1.0, math.log(max(self.volume, 1.0), LOUDEST)))


def of_a_shot(mode: str, sound: str | None = None, volume: float | None = None, speed: float = 1.0,
              own_speed: bool = False) -> tuple[str, float]:
    """What is heard of a shot's own sound (one of MODES), and how loud. `mode` is what the video has; `sound` and
    `volume` are what the user set for this shot, or None.

    At another speed the sound keeps its pitch. Reelcut's own slow motion is silent all the same, as slow motion mostly
    is, and so is a shot it speeds up; but one at a speed the user chose (`own_speed`), or with a sound they chose, is heard."""
    if volume == 0:
        return "off", 0.0
    if sound is None and volume is None and not own_speed and abs(speed - 1) > speedmod.SOUND_FOLLOWS + 1e-6:
        return "off", 0.0
    kind = sound or mode
    return (kind, 1.0 if volume is None else volume) if kind in ("speech", "all") else ("off", 0.0)


def pieces(shots, joins, mode: str = "all") -> list[Piece]:
    """Where each shot (render.Shot) sits in the video, the same way render.py places them, and what is heard of it
    in a video whose clips are heard as `mode` says."""
    out, at = [], 0.0
    for i, s in enumerate(shots):
        before = joins[i - 1].duration if i > 0 and joins[i - 1].xfade else 0.0
        after = joins[i].duration if i < len(shots) - 1 and joins[i].xfade else 0.0
        if i > 0:
            at -= before
        kind, volume = of_a_shot(mode, s.sound, s.volume, s.speed, s.own_speed)
        out.append(Piece(s.clip, s.start, (s.end - s.start) / s.speed, at, before, after, s.speed, kind, volume,
                         s.sound == "all"))
        at += (s.end - s.start) / s.speed
    return out


def wanted(shots, mode: str) -> bool:
    """True when something of the clips' own sound is to be heard: then this module makes the soundtrack."""
    return any(p.heard for p in pieces(shots, [Join(None, 0.0)] * len(shots), mode))


def spoken(p: Piece, speech_in_clip) -> list[tuple[float, float]]:
    """The speech in the shot, from the clip's time to the shot's own (seconds into it)."""
    return [(max(0.0, (a - p.start) / p.speed), min(p.length, (b - p.start) / p.speed))
            for a, b in speech_in_clip if b > p.start and a < p.start + p.length * p.speed]


def ducking(shots: list[Piece], said: dict[int, list | None]) -> list[tuple[float, float, float]]:
    """Where the music goes down: (from, to, how far: 0 = not at all, 1 = all the way), in the video's time.
    `said`: the speech in each shot that is heard (spoken), by its number."""
    heard = []
    for i, local in said.items():
        p = shots[i]
        # Speech the viewer actually hears: not what is faded away under a transition.
        for a, b in local or []:
            a2, b2 = max(a, p.fade_in * 0.5), min(b, p.length - p.fade_out * 0.5)
            if b2 - a2 > 0.1:
                heard.append((p.at + a2, p.at + b2, min(1.0, p.volume)))
    words = _merge([h[:2] for h in heard], 0.0)
    out = []
    for A, B in _merge([h[:2] for h in heard], JOIN_SPEECH):
        # By how much speech there is in the stretch, and less for speech the user made quieter
        amount = sum(min(b, B) - max(a, A) for a, b in words if b > A and a < B)
        here = [(b - a, loud) for a, b, loud in heard if b > A and a < B]
        loud = sum(d * v for d, v in here) / sum(d for d, _ in here)
        out.append((A, B, loud * min(1.0, max(0.0, (amount - BRIEF) / (FULL - BRIEF)))))
    return out


def _bump(n: int, rate: int, spans, rise: float, fall: float, heights=None) -> np.ndarray:
    """0 outside the spans and 1 inside (or each span's height), rising smoothly over `rise`
    seconds before each span and falling over `fall` seconds after it."""
    out = np.zeros(n, np.float32)
    for k, (a, b) in enumerate(spans):
        height = 1.0 if heights is None else float(heights[k])
        if height <= 0:
            continue
        # Only the stretch the span touches is worked out (a long video has millions of samples).
        i0 = max(0, int(np.floor((a - rise) * rate)))
        i1 = min(n, int(np.ceil((b + fall) * rate)) + 1)
        if i1 <= i0:
            continue
        t = np.arange(i0, i1, dtype=np.float64) / rate
        v = np.zeros(i1 - i0, np.float64)
        if rise > 0:
            m = (t >= a - rise) & (t < a)
            v[m] = 0.5 - 0.5 * np.cos(np.pi * (t[m] - (a - rise)) / rise)
        v[(t >= a) & (t <= b)] = 1.0
        if fall > 0:
            m = (t > b) & (t <= b + fall)
            v[m] = 0.5 + 0.5 * np.cos(np.pi * (t[m] - b) / fall)
        np.maximum(out[i0:i1], (v * height).astype(np.float32), out=out[i0:i1])
    return out


def _fade_ends(x: np.ndarray, rate: int, fade_in: float, fade_out: float, length: float) -> None:
    """Straight fades at the start and the end, in place (like ffmpeg's afade)."""
    n = len(x)
    if fade_in:
        k = min(n, int(round(fade_in * rate)))
        x[:k] *= (np.arange(k, dtype=np.float32) / (fade_in * rate))[:, None]
    if fade_out:
        k = min(n, int(round(fade_out * rate)))
        t = np.arange(n - k, n, dtype=np.float64) / rate
        x[n - k:] *= np.clip((length - t) / fade_out, 0, 1).astype(np.float32)[:, None]


def _merge(spans, gap: float) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _edge_fades(n: int, rate: int, fade_in: float, fade_out: float) -> np.ndarray:
    """Equal-power fades over the joins (the shots' sound crossfades like the picture does), tiny
    ones at hard cuts."""
    g = np.ones(n, np.float32)
    for d, first in ((fade_in, True), (fade_out, False)):
        k = min(n, max(1, int(round(max(d, CLICK) * rate))))
        x = np.linspace(0, 1, k, endpoint=False)
        ramp = (np.sin(0.5 * np.pi * x) if d else x).astype(np.float32)
        if first:
            g[:k] *= ramp
        else:
            g[n - k:] *= ramp[::-1]
    return g


def _level(x: np.ndarray, mask: np.ndarray | None = None) -> float:
    m = x.mean(axis=1)
    if mask is not None:
        m = m[mask]
    return float(np.sqrt(np.mean(m.astype(np.float64) ** 2))) if m.size else 0.0


def _held_down(x: np.ndarray, rate: int, span: float = 0.05) -> np.ndarray:
    """A shot made louder, with nothing in it above TOP: where a sound would go beyond that, all of it is turned down
    for that moment, easing in and out over `span` seconds (cut off, it would crackle)."""
    if not len(x) or np.abs(x).max() <= TOP:
        return x
    k = max(1, rate // 1000)                        # (looked at a thousandth of a second at a time)
    n = -(-len(x) // k)
    peak = np.zeros(n * k, np.float32)
    peak[:len(x)] = np.abs(x).max(axis=1)
    need = np.minimum(1.0, TOP / np.maximum(peak.reshape(n, k).max(axis=1), 1e-9))
    half = max(2, int(span * rate / k / 2))
    # The least of its surroundings, and then their mean: never more than any moment needs, and without a jump.
    around = np.lib.stride_tricks.sliding_window_view(np.pad(need, 2 * half + 1, mode="edge"), 2 * half + 3).min(axis=1)
    gain = np.convolve(around, np.ones(2 * half + 1) / (2 * half + 1), mode="valid")
    t = (np.arange(len(x)) + 0.5) / k - 0.5
    return x * np.interp(t, np.arange(n), gain).astype(np.float32)[:, None]


def _soft_limit(x: np.ndarray, knee: float = 0.9) -> np.ndarray:
    a = np.abs(x)
    over = a > knee
    if over.any():
        x = x.copy()
        x[over] = np.sign(x[over]) * (knee + (1 - knee) * np.tanh((a[over] - knee) / (1 - knee)))
    return x


@dataclass
class Mix:
    samples: np.ndarray                    # (n, 2) float32
    speech: list[tuple[float, float]]      # where someone is heard speaking, video time
    music_level: np.ndarray | None         # the music's volume over time (1 = as recorded)


def mix(shots, joins, length: float, mode: str, music: Path | None = None, music_fade_in: float = 0.5,
        music_fade_out: float = 3.0, fade_in: float = 1.0, fade_out: float = 2.0,
        speech_of=None, cancel=None, rate: int = RATE, small: bool = False) -> Mix:
    """The video's soundtrack: the clips' own sound (as `mode` says, or the user for a single shot) and the music, which
    is lowered while someone speaks. `speech_of(clip)` gives the speech in a clip (default: speech()). `small`: from the
    small copies of the clips, for the Preview (much faster to read, several at a time)."""
    speech_of = speech_of or speech
    n = int(round(length * rate))
    clip_bus = np.zeros((n, 2), np.float32)
    parts, said = pieces(shots, joins, mode), {}

    def read(p: Piece) -> np.ndarray:
        if cancel and cancel():
            raise Cancelled
        return decode(proxies.proxy_path(p.clip) if small else p.clip.path, p.start, p.length * p.speed, rate,
                      tempo=p.speed)
    own = [(i, p) for i, p in enumerate(parts) if p.heard]
    with ThreadPoolExecutor(4 if small else 1) as pool:
        for (i, p), x in zip(own, pool.map(read, [p for _, p in own])):
            m = len(x)
            local = said[i] = spoken(p, speech_of(p.clip))
            inside = _bump(m, rate, local, 0, 0) > 0.5
            if local and inside.any():
                gain = SPEECH_LEVEL / max(_level(x, inside), 1e-4)
                gain = min(max(gain, 0.5), 6.0)
            else:
                gain = min(max(AMBIENT_LEVEL / max(_level(x), 1e-4), 0.25), 4.0)
            opened = _bump(m, rate, local, EARLY, LATE)
            if p.mode == "speech":
                env = opened
            else:
                between = p.beside_music() if music else 1.0
                env = between + (1 - between) * opened
            env = env * _edge_fades(m, rate, p.fade_in, p.fade_out)
            mine = (x * (gain * p.volume * env)[:, None]).astype(np.float32)
            if p.volume > 1:
                mine = _held_down(mine, rate)
            i0 = int(round(p.at * rate))
            i1 = min(n, i0 + m)
            clip_bus[i0:i1] += mine[: i1 - i0]

    # The video fades in from black and out to black; the clips' sound does the same.
    _fade_ends(clip_bus, rate, fade_in, fade_out, length)

    ducks = ducking(parts, said)
    heard, depth = [d[:2] for d in ducks], [d[2] for d in ducks]
    out = clip_bus
    level = None
    if music:
        song = decode(Path(music))
        if len(song) == 0:
            raise SoundError(f"{Path(music).name} has no sound in it.")
        reps = -(-n // len(song))                       # the music repeats when it is shorter
        track = np.tile(song, (reps, 1))[:n] if reps > 1 else song[:n].copy()
        if len(track) < n:
            track = np.vstack([track, np.zeros((n - len(track), 2), np.float32)])
        _fade_ends(track, rate, music_fade_in, min(music_fade_out, length / 3), length)
        level = 1 - (1 - DUCK) * _bump(n, rate, heard, DOWN, UP, depth)
        out = clip_bus + track * level[:, None]
    return Mix(_soft_limit(out).astype(np.float32), heard, level)


def write(m: Mix, path: Path) -> Path:
    """Raw 48 kHz stereo 32-bit float samples, which render.py reads as the video's sound."""
    path.parent.mkdir(parents=True, exist_ok=True)
    m.samples.astype("<f4").tofile(path)
    return path


def sound_dir() -> Path:
    d = paths.cache_dir() / "sound"
    d.mkdir(parents=True, exist_ok=True)
    return d


def listen(shots, mode: str, progress=None, cancel=None) -> None:
    """Finds the speech in the clips whose own sound is heard, in those where it hasn't been looked for yet.
    progress(("speech", i, n)) says which clip it is at."""
    clips = {p.clip.key: p.clip for p in pieces(shots, [Join(None, 0.0)] * len(shots), mode) if p.heard}.values()
    todo = [c for c in clips if known(c) is None]
    finder = SpeechFinder() if todo else None
    for i, c in enumerate(todo):
        if progress:
            progress(("speech", i, len(todo)))
        speech(c, finder, cancel)


def soundtrack(shots, opts, mode: str, progress=None, cancel=None) -> Path | None:
    """When the clips' own sound is wanted: finds the speech in them (once per clip), mixes it with
    the music in `opts` and writes the soundtrack for render.py. None when only music is heard.
    progress(("speech", i, n)) and progress(("mix", 0, 1)) say what it is doing."""
    if not wanted(shots, mode):
        return None
    from . import render
    listen(shots, mode, progress, cancel)
    if progress:
        progress(("mix", 0, 1))
    joins = render._joins(shots, opts)
    length = render.video_length(shots, opts)
    m = mix(shots, joins, length, mode, opts.music, opts.music_fade_in, opts.music_fade_out,
            opts.fade_in, opts.fade_out, cancel=cancel, small=opts.preview)
    return write(m, sound_dir() / f"track-{uuid.uuid4().hex[:12]}.f32")
