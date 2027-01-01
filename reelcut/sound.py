"""The sound: speech found in the clips, and the soundtrack mixed from their sound and the music.

Drones record no sound, so with drone clips the music is all there is (render.py lays it under the
video by itself). Clips from a phone or an action camera have their own sound, and Reelcut can keep
it:
  - "speech": only where someone speaks; wind and engine noise in between are left out,
  - "all":    all of it: quietly under the music, and louder in a shot in which someone speaks,
  - "off":    none of it.
Where someone is heard speaking, the music eases down and comes back up afterwards, so slowly and seldom that nobody
notices (`ducking`); a cough or a single word leaves it as it is. Only the music moves: with "all", a shot's own sound is as loud at its end as at its
beginning (the water of a rapid that swelled with every word was worse than none).

That is for the whole video. For a single shot the user can choose otherwise: what is heard of it, and how
loud (`of_a_shot`). At another speed a shot's sound keeps its pitch.

Speech is found by Silero VAD (MIT licence): a 2 MB model that runs on the processor with
onnxruntime. It is downloaded once, like the AI model, and what it finds is kept for each clip.
Beside a rapid or in strong wind it hears nothing, though people can be heard calling there. Such voices are found by
their tones (`calls`), without any AI.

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
VOICES_VERSION = 1           # (the same with the voices in noise, see `calls`)

# How speech is turned into times: likely above START, unlikely below END; pauses shorter than
# GAP keep a sentence together; anything shorter than SHORTEST is a cough or a bump, not speech.
START, END = 0.5, 0.35
GAP, SHORTEST = 0.35, 0.25

# Voices in noise (`calls`), at 16 kHz: looked at 64 ms at a time, every 16 ms.
LOOK, HOP = 1024, 256
PITCHES = 130 * 2 ** (np.arange(75) / 24)       # 130 to 1100 Hz, a quarter tone apart: from a man's voice to a child's shout
OVERTONES = 6
FOLLOWED = 20                # a pitch is followed over this many looks (a third of a second)
SURE, STILL = 6.3, 5.6       # dB above the noise: a call is this clear somewhere, and goes on as long as it is this clear
                             # (the clearest "pitch" in two minutes of plain noise: 4.8)
STEADY, CLEARLY = 3.0, 2.0   # a tone that sounds for most of this many seconds, this many dB above the noise, isn't a voice
CALL_GAP, AROUND = 0.5, 0.15     # calls this close are one; only the vowels of a word stand out, so it is this much longer

# Levels (1.0 = the loudest a sample can be).
SPEECH_LEVEL = 0.125         # speech brought to about -18 dB (average), whatever the camera did
AMBIENT_LEVEL = 0.05         # a shot without speech, about -26 dB
UNDER_MUSIC = 0.4            # the clip's own sound between speech, when there is music (-8 dB)
DUCK = 0.35                  # the music while someone speaks (-9 dB: still clearly there)
EARLY, LATE = 0.25, 0.5      # the clip sound opens this long before speech and stays after it
# The viewer shouldn't notice the music moving: it does so slowly, and seldom.
DOWN, UP = 4.0, 6.0          # it eases down over DOWN seconds, before the first word, and back up over UP seconds
UNTIL_UP = 14.0              # it only comes back up when nobody speaks for this long (so it is up for some seconds, too)
LEAST_FAR = 0.2              # it stays where it is for what would lower it by less than this share (about 1 dB)
JOIN_SPEECH = 3.0            # speech this close together belongs together ...
JOIN_IN_SHOT = 8.0           # ... and in one and the same shot, this close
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


def _mean(x: np.ndarray, k: int) -> np.ndarray:
    """The mean of each value's k neighbours along the second axis (k odd)."""
    c = np.cumsum(np.pad(x, ((0, 0), (k // 2 + 1, k // 2)), mode="edge"), axis=1, dtype=np.float64)
    return ((c[:, k:] - c[:, :-k]) / k).astype(np.float32)


def _voiced(x: np.ndarray) -> np.ndarray:
    """How clearly a voice stands out of the noise at each look at a minute or so of sound, in dB.

    A voice is a stack of tones at even steps, whose pitch runs on without a jump for a while. Noise (water, wind) has no
    tones; a bird or a whistle mostly has only one; bubbles and gurgling have many, but they jump about; and a tone that
    stays as it is for seconds is an engine, music or the camera: what counts is what rises above those."""
    f = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, LOOK)[::HOP] * np.hanning(LOOK).astype(np.float32),
                           axis=1))[:, :300]
    d = 20 * np.log10(f + 1e-7).astype(np.float32)
    d -= _mean(d, 31)                                           # above what is beside it in pitch ...
    always, n, step = np.median(d[::max(1, len(d) // 600)], axis=0), int(STEADY * VAD_RATE / HOP), 32
    there = np.empty_like(d)                                    # ... and above what was there all the time around it
    for i in range(0, len(d), step):
        a = max(0, min(i + step // 2 - n // 2, len(d) - n))
        m = np.median(d[a: a + n: 2], axis=0)
        there[i: i + step] = np.where(m > CLEARLY, m, always)
    d = np.clip(d - there, -8, 20)
    near = np.maximum(d[:, :-1], d[:, 1:])                      # (a tone may lie between two steps)
    clear, many = np.zeros((len(d), len(PITCHES)), np.float32), np.zeros(len(PITCHES), np.float32)
    for k in range(1, OVERTONES + 1):                           # each pitch, by the mean of its overtones up to 4 kHz
        at = PITCHES * k * LOOK / VAD_RATE
        ok = at < 256
        clear[:, ok] += np.maximum(near[:, np.floor(at[ok]).astype(int)], d[:, np.round(at[ok]).astype(int)])
        many += ok
    clear /= many
    best = clear.copy()                                         # the best way to each pitch, a quarter tone a look at most
    for _ in range(FOLLOWED - 1):
        before = np.full_like(best, -99)
        before[1:] = best[:-1]
        way = before.copy()
        way[:, 1:] = np.maximum(way[:, 1:], before[:, :-1])
        way[:, :-1] = np.maximum(way[:, :-1], before[:, 1:])
        best = clear + way
    best = np.pad(best.max(axis=1) / FOLLOWED, (0, FOLLOWED - 1), constant_values=-99)
    return np.lib.stride_tricks.sliding_window_view(best, FOLLOWED).max(axis=1)         # (all of a way counts)


def calls(samples: np.ndarray, cancel=None) -> list[tuple[float, float]]:
    """Where a voice stands out of the noise in 16 kHz mono sound, in seconds.

    Made for what the speech finder misses: people calling to each other beside a rapid. Measured on 25 shots of a river
    against a large AI that takes voices out of a recording (Mel-Band RoFormer): four of five calls that can be heard
    through the water are found, and 3.6 seconds of 270 wrongly, in a hundredth of the AI's time and without its 464 MB.
    What the AI finds besides is so far below the water that nobody hears it in the video, where the clip's own sound is
    used. Until a pitch was followed, gurgling water was taken for voices for seconds on end."""
    minute, n, found = 60 * VAD_RATE, len(samples), []
    parts = max(1, round(n / minute))
    for i in range(parts):
        if cancel and cancel():
            raise Cancelled
        a, b = i * minute, n if i == parts - 1 else (i + 1) * minute
        first = max(0, a - VAD_RATE)                            # (with a second more at both ends)
        part = samples[first: b + VAD_RATE]
        if len(part) < LOOK + FOLLOWED * HOP:
            continue
        clear = np.concatenate([[-99], _voiced(part), [-99]])
        edges = np.flatnonzero(np.diff((clear > STILL).astype(int)))
        for p, q in zip(edges[::2], edges[1::2]):
            if clear[p + 1: q + 1].max() > SURE:
                t1, t2 = ((first + k * HOP + LOOK // 2) / VAD_RATE for k in (p, q - 1))
                if t2 >= a / VAD_RATE and t1 < b / VAD_RATE:
                    found.append((max(0.0, t1 - AROUND), min(n / VAD_RATE, t2 + AROUND)))
    return [(round(float(a), 3), round(float(b), 3)) for a, b in _merge(found, CALL_GAP)]


def _cache_file(kind: str = "speech") -> Path:
    return paths.cache_dir() / f"{kind}-v{CACHE_VERSION if kind == 'speech' else VOICES_VERSION}.json"


_saving = threading.Lock()      # the background job and a video being made may listen at the same time


def _load_cache(kind: str = "speech") -> dict:
    try:
        return json.loads(_cache_file(kind).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _keep(kind: str, clip: Clip, found: list[tuple[float, float]]) -> None:
    with _saving:
        cache = _load_cache(kind)
        cache[clip.key] = found
        tmp = _cache_file(kind).with_suffix(".part")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(_cache_file(kind))


def known(clip: Clip) -> list[tuple[float, float]] | None:
    """The speech already found in this clip (speech()), or None if it hasn't been looked for yet."""
    return _known("voices", clip)


def known_clear(clip: Clip) -> list[tuple[float, float]] | None:
    """The same for clear_speech()."""
    return _known("speech", clip)


def _known(kind: str, clip: Clip) -> list[tuple[float, float]] | None:
    if not clip.audio:
        return []
    hit = _load_cache(kind).get(clip.key)
    return [tuple(s) for s in hit] if hit is not None else None


def quick_source(clip: Clip) -> Path:
    """The file to listen to: the small preview copy when there is one with the sound in it."""
    copy = proxies.proxy_path(clip)
    return copy if copy.exists() and _has_sound(copy) else clip.path


def speech(clip: Clip, finder: SpeechFinder | None = None, cancel=None) -> list[tuple[float, float]]:
    """Where someone speaks in the clip (seconds from its start), also where noise nearly covers it. Kept, so asked
    again it's instant. This is what the video's sound and the speeds go by."""
    hit = known(clip)
    if hit is not None:
        return hit
    clear = known_clear(clip)
    x = _to_hear(clip)
    if clear is None:
        clear = clear_speech(clip, finder, cancel, x)
    found = [(round(a, 3), round(b, 3)) for a, b in _merge([*clear, *calls(x, cancel)], GAP)]
    _keep("voices", clip, found)
    return found


def clear_speech(clip: Clip, finder: SpeechFinder | None = None, cancel=None,
                 samples: np.ndarray | None = None) -> list[tuple[float, float]]:
    """Only what the speech finder hears: sentences, whose words can be made out. What is written down (words.py) and
    the moments in which someone talks to the camera (to_camera.py) go by it."""
    hit = known_clear(clip)
    if hit is not None:
        return hit
    finder = finder or SpeechFinder()
    found = segments(finder.chances(_to_hear(clip) if samples is None else samples, cancel))
    _keep("speech", clip, found)
    return found


def _to_hear(clip: Clip) -> np.ndarray:
    """A clip's sound for finding speech, from the small preview copy when there is one: that takes a fifth of a second,
    where the original (gigabytes, perhaps on a slow disk) has to be read from end to end. On 21 clips of an action
    camera the two gave the same times for 97 % of the speech."""
    return decode(quick_source(clip), rate=VAD_RATE, channels=1)[:, 0]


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


def steady(p: Piece, local: list[tuple[float, float]] | None, music: bool) -> float:
    """How loud all of a shot's own sound is, from its beginning to its end (1 = as loud as speech is made): under the
    music in a shot in which nobody speaks, and less so the more is said, up to BRIEF seconds."""
    between = p.beside_music() if music else 1.0
    return between + (1 - between) * min(1.0, sum(b - a for a, b in _merge(local or [], 0.0)) / BRIEF)


def steadies(shots: list[Piece], said: dict[int, list | None], music: bool) -> dict[int, tuple[float, int]]:
    """For each shot of which all is heard: how loud it is (steady()), and the number of the shot it is made as loud as.
    That is itself, mostly. But shots from one and the same clip, one after the other, are as loud as the one of them in which
    the most is said: it is the same water, and it would drop away at the cut and come back at the next."""
    out = {i: (steady(shots[i], local, music), i) for i, local in said.items() if shots[i].mode == "all"}
    first = 0
    while first < len(shots):
        end = first + 1
        while end < len(shots) and shots[end].clip.key == shots[first].clip.key:
            end += 1
        here = [i for i in range(first, end) if i in out]
        like = max((i for i in here if said[i]), key=lambda i: out[i][0], default=None)
        for i in here:
            if like is not None and not shots[i].chosen and out[i][0] < out[like][0]:
                out[i] = (out[like][0], like)
        first = end
    return out


def ducking(shots: list[Piece], said: dict[int, list | None]) -> list[tuple[float, float, float]]:
    """Where the music goes down: (from, to, how far: 0 = not at all, 1 = all the way), in the video's time.
    `said`: the speech in each shot that is heard (spoken), by its number.

    It stays down until nobody has spoken for UNTIL_UP seconds, however little is said in between. But what would hardly
    lower the music by itself (a cough) doesn't keep it down either. And if it would have to go down right after the video begins,
    it begins low."""
    heard, pauses = [], []
    for i, local in said.items():
        p = shots[i]
        # Speech the viewer actually hears: not what is faded away under a transition.
        last = None
        for a, b in local or []:
            a2, b2 = max(a, p.fade_in * 0.5), min(b, p.length - p.fade_out * 0.5)
            if b2 - a2 > 0.1:
                heard.append((p.at + a2, p.at + b2, min(1.0, p.volume)))
                if last is not None and JOIN_SPEECH < a2 - last <= JOIN_IN_SHOT:
                    pauses.append((p.at + last, p.at + a2))
                last = b2
    words = _merge([h[:2] for h in heard], 0.0)
    out = []
    for A, B in _merge([h[:2] for h in heard] + pauses, JOIN_SPEECH):
        # By how much speech there is in the stretch, and less for speech the user made quieter
        amount = sum(min(b, B) - max(a, A) for a, b in words if b > A and a < B)
        here = [(b - a, loud) for a, b, loud in heard if b > A and a < B]
        loud = sum(d * v for d, v in here) / sum(d for d, _ in here)
        far = loud * min(1.0, max(0.0, (amount - BRIEF) / (FULL - BRIEF)))
        if far < LEAST_FAR:
            continue
        if out and A - out[-1][1] < UNTIL_UP:
            out[-1] = (out[-1][0], B, max(out[-1][2], far))
        else:
            out.append((A if A > DOWN + 3 else 0.0, B, far))
    return out


def music_level(ducks: list[tuple[float, float, float]], n: int, rate: int) -> np.ndarray:
    """How loud the music is over time (1 = as recorded). It moves evenly for the ear: in dB, not in numbers, which would be
    fastest where it is quietest."""
    return DUCK ** _bump(n, rate, [d[:2] for d in ducks], DOWN, UP, [_in_db(d[2]) for d in ducks])


def _in_db(far: float) -> float:
    """How far the music is down, as a share of the way in dB."""
    return math.log(1 - (1 - DUCK) * far) / math.log(DUCK)


def music_points(ducks: list[tuple[float, float, float]], length: float) -> list[tuple[float, float]]:
    """The same as a line with few points, for other programs: (seconds, level)."""
    at = {0.0, length}
    for a, b, _ in ducks:
        at |= {t for k in (0, 0.25, 0.5, 0.75, 1) for t in (a - k * DOWN, b + k * UP) if 0 < t < length}
    at = sorted(at)
    level = music_level(ducks, int(length * 100) + 2, 100)
    return [(t, float(np.interp(t * 100, np.arange(len(level)), level))) for t in at]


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
    for i, p in own:
        if cancel and cancel():
            raise Cancelled
        said[i] = spoken(p, speech_of(p.clip))
    levels = steadies(parts, said, music is not None)
    gains: dict[int, float] = {}

    def gain_of(i: int, x: np.ndarray) -> float:
        """Brings speech to an even level, and a shot without any to a quiet one."""
        inside = _bump(len(x), rate, said[i], 0, 0) > 0.5
        if not said[i] or not inside.any():
            return min(max(AMBIENT_LEVEL / max(_level(x), 1e-4), 0.25), 4.0)
        loud = _level(x, inside)
        if parts[i].mode == "all":                      # (a faint call in a loud shot: the shot isn't louder than speech)
            loud = max(loud, _level(x))
        return min(max(SPEECH_LEVEL / max(loud, 1e-4), 0.5), 6.0)

    def lay(i: int, x: np.ndarray) -> None:
        p, m = parts[i], len(x)
        # Only the music moves: what is heard of the clip stays as loud as it is, or it isn't heard at all.
        if p.mode == "speech":
            gain, env = gains[i], _bump(m, rate, said[i], EARLY, LATE)
        else:
            env, like = levels[i]
            gain = gains[like] if like == i else min(gains[like], SPEECH_LEVEL / max(_level(x), 1e-4))
        env = env * _edge_fades(m, rate, p.fade_in, p.fade_out)
        mine = (x * (gain * p.volume * env)[:, None]).astype(np.float32)
        if p.volume > 1:
            mine = _held_down(mine, rate)
        i0 = int(round(p.at * rate))
        i1 = min(n, i0 + m)
        clip_bus[i0:i1] += mine[: i1 - i0]
    with ThreadPoolExecutor(4 if small else 1) as pool:
        waiting: dict[int, np.ndarray] = {}             # (shots before the one they are made as loud as)
        for (i, p), x in zip(own, pool.map(read, [p for _, p in own])):
            gains[i] = gain_of(i, x)
            waiting[i] = x
            for k in [k for k in waiting if k not in levels or levels[k][1] in gains]:
                lay(k, waiting.pop(k))

    # The video fades in from black and out to black; the clips' sound does the same.
    _fade_ends(clip_bus, rate, fade_in, fade_out, length)

    ducks = ducking(parts, said)
    heard = [d[:2] for d in ducks]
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
        level = music_level(ducks, n, rate)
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
