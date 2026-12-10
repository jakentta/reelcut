"""The song's beat: tempo, every beat, the first beat of each bar, and how loud it is over time.

Done with NumPy alone, the same way the music libraries do it:
  1. How much the sound changes from one moment to the next (spectral flux, in 40 bands from deep
     bass to the highest notes): it jumps wherever a note or a drum hits.
  2. The tempo: the spacings at which those hits repeat most (autocorrelation). The best of
     them is often off by half or double, so the three likeliest, and half and double each, are
     all tried.
  3. The beats themselves: for each of those tempos, the line of evenly spaced hits that matches
     the music best, allowed to drift a little where the musician speeds up or slows down
     (dynamic programming, as Dan Ellis described it in 2007 and the librosa library does). The
     tempo whose beats most often fall on a real hit wins, weighed by how natural it is to tap.
     Tested on 18 songs with a listed tempo: 13 right, 1 at double speed, 1 slow ballad 6 % off,
     and 3 swing or shuffle songs at 2/3 or 3/4 of it (many beats still fall on the song's own).
     On made-up drum tracks the tempo, the beats (within 17 ms) and the bars come out exact.
  4. The first beat of each bar (4 beats to a bar): the one where the bass hits hardest and the
     chords change most (the 12 notes over the bar after against the bar before). Both halves of
     a song agree on it in 19 of 22 songs tried.
  5. Loudness at each beat, and the song's big moment (where a chorus or drop comes in): the bar
     where the music gets much louder and stays loud.

The results are kept for each song, so a song is listened to only once (about a second).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths
from .media import NO_WINDOW

VERSION = 1
RATE = 22050
HOP = 512                   # one step every 23 ms
N_FFT = 2048
FPS = RATE / HOP
BANDS = 40
PER_BAR = 4
TIGHT = 100.0               # how strictly the beats keep time (librosa's default)
SLOWEST, FASTEST = 55.0, 190.0
RELATED = (1.0, 2.0, 0.5)
GRIDS = {"4bars": "every 4 bars", "2bars": "every 2 bars", "bar": "the first beat of each bar",
         "beat": "every beat"}       # from the farthest apart to the closest


@dataclass
class Beats:
    times: np.ndarray        # every beat, seconds from the song's start
    first: int               # which of the first beats starts a bar (0-3)
    tempo: float             # beats a minute
    energy: np.ndarray       # how loud the music is at each beat, 0 (quietest) to 1 (loudest)
    drop: float | None       # the big moment: the first beat of the loud part that comes in, if any
    duration: float

    @property
    def beat(self) -> float:
        """Seconds per beat."""
        return 60.0 / self.tempo

    def bars(self) -> np.ndarray:
        """When each bar starts."""
        return self.times[self.first::PER_BAR]

    def moved(self, offset: float = 0.0, bar_shift: int = 0) -> "Beats":
        """The same beats moved `offset` seconds later, with bars starting `bar_shift` beats later
        (the "move the beats" nudge, for when the first beat was found slightly off)."""
        if not offset and not bar_shift:
            return self
        t = self.times + offset
        return Beats(t, (self.first + bar_shift) % PER_BAR, self.tempo, self.energy,
                     None if self.drop is None else self.drop + offset, self.duration)

    def grid(self, every: str, length: float) -> np.ndarray:
        """Where cuts may go in a video `length` seconds long (the song starts with the video,
        and starts again when it ends): every beat, or the first beat of every bar, 2 bars or
        4 bars."""
        if every == "beat":
            one = self.times
        else:
            step = {"bar": 1, "2bars": 2, "4bars": 4}.get(every, 1)
            one = self.bars()[::step]
        one = one[(one > 0) & (one < self.duration)]
        out = [one + k * self.duration for k in range(int(length // self.duration) + 1)] if self.duration > 0 else [one]
        g = np.concatenate(out) if out else np.zeros(0)
        return g[(g > 0) & (g <= length + 1e-6)]

    def energy_at(self, t) -> np.ndarray:
        """How loud the music is at video time `t` (0..1), the song starting again when it ends."""
        if not len(self.times):
            return np.full(np.shape(t), 0.5)
        tt = np.mod(t, self.duration) if self.duration > 0 else t
        return np.interp(tt, self.times, self.energy)


# --- listening ---------------------------------------------------------------------------------
def _read(path: Path) -> np.ndarray:
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-v", "error", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, creationflags=NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        raise ValueError(f"Could not read the music file {path.name}.")
    return np.frombuffer(r.stdout, np.float32)


def _bands() -> tuple[np.ndarray, np.ndarray]:
    """Triangular filters, evenly spaced on a log scale from 30 Hz to 11 kHz, and their middles."""
    freqs = np.fft.rfftfreq(N_FFT, 1 / RATE)
    edges = np.geomspace(30.0, 11000.0, BANDS + 2)
    fb = np.zeros((BANDS, len(freqs)), np.float32)
    for i in range(BANDS):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        fb[i] = np.clip(np.minimum(up, down), 0, None)
        if not fb[i].any():                         # too narrow for the FFT: nearest bin
            fb[i, int(np.argmin(np.abs(freqs - mid)))] = 1.0
    fb /= fb.sum(1, keepdims=True)
    return fb, edges[1:-1]


def _notes() -> np.ndarray:
    """(12, bins): which of the 12 musical notes (C, C#, ... B, in any octave) each frequency
    between 150 Hz and 2.5 kHz belongs to: where chords show, above the kick drum."""
    freqs = np.fft.rfftfreq(N_FFT, 1 / RATE)
    out = np.zeros((12, len(freqs)), np.float32)
    ok = (freqs >= 150) & (freqs <= 2500)
    pc = np.round(12 * np.log2(np.where(ok, freqs, 440.0) / 440.0) + 69).astype(int) % 12
    out[pc[ok], np.flatnonzero(ok)] = 1.0
    return out


def _spectrum(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(frames, BANDS): loudness in each band, in steps of HOP samples, frame i centred at i*HOP;
    and (frames, 12): how strong each musical note is, each frame scaled to length 1."""
    y = np.concatenate([np.zeros(N_FFT // 2, np.float32), y, np.zeros(N_FFT // 2, np.float32)])
    n = 1 + (len(y) - N_FFT) // HOP
    if n < 2:
        return np.zeros((0, BANDS), np.float32), np.zeros((0, 12), np.float32)
    win = np.hanning(N_FFT).astype(np.float32)
    fb, _ = _bands()
    notes = _notes()
    out = np.empty((n, BANDS), np.float32)
    chroma = np.empty((n, 12), np.float32)
    for a in range(0, n, 1024):                     # in pieces, to keep the memory small
        b = min(n, a + 1024)
        idx = (np.arange(a, b) * HOP)[:, None] + np.arange(N_FFT)[None, :]
        power = np.abs(np.fft.rfft(y[idx] * win, axis=1)) ** 2
        out[a:b] = power @ fb.T
        chroma[a:b] = power @ notes.T
    chroma = np.log1p(1000.0 * chroma / max(float(chroma.max()), 1e-12))
    chroma /= np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), 1e-9)
    return np.log1p(1000.0 * out / max(float(out.max()), 1e-12)), chroma


def _smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.5 or len(a) < 2:
        return a.astype(np.float64)
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.concatenate([np.full(r, a[0]), a, np.full(r, a[-1])]).astype(np.float64)
    return np.convolve(p, k, mode="valid")


def _onsets(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much new sound starts in each frame: all bands, and the bass alone (under 150 Hz)."""
    flux = np.maximum(0.0, np.diff(S, axis=0, prepend=S[:1]))
    _, mids = _bands()
    allb = flux.mean(1)
    bass = flux[:, mids < 150].mean(1)
    out = []
    for o in (allb, bass):
        o = o - _smooth(o, FPS * 0.5)               # only the jumps, not the general loudness
        o = np.maximum(o, 0.0)
        sd = o.std()
        out.append(o / sd if sd > 0 else o)
    return out[0], out[1]


def _tempos(onset: np.ndarray, how_many: int = 3) -> list[float]:
    """Likely tempos (beats a minute), most likely first: the spacings at which the hits repeat
    most, near 120 when in doubt."""
    n = len(onset)
    f = np.fft.rfft(onset - onset.mean(), 2 * n)
    ac = np.fft.irfft(np.abs(f) ** 2)[:n]
    lags = np.arange(n, dtype=float)
    with np.errstate(divide="ignore"):
        bpm = 60.0 * FPS / lags
    ok = (bpm >= 40) & (bpm <= 220)
    prior = np.exp(-0.5 * (np.log2(np.where(ok, bpm, 120) / 120.0) / 1.0) ** 2)
    score = np.where(ok, np.maximum(ac, 0) * prior, 0.0)
    # A beat spacing also repeats at twice the spacing: count that too, so the true beat wins
    # over a half or double one that only happens to line up.
    two = np.zeros_like(score)
    two[: n // 2] = np.maximum(ac[::2][: n // 2], 0)
    score = np.where(ok, score + 0.5 * two * prior, 0.0)
    peaks = np.flatnonzero((score[1:-1] > score[:-2]) & (score[1:-1] >= score[2:])) + 1
    out: list[float] = []
    for k in peaks[np.argsort(-score[peaks])]:
        if score[k] <= 0:
            break
        a, b, c = score[k - 1], score[k], score[k + 1]   # between frames, by fitting a parabola
        d = a - 2 * b + c
        lag = k + 0.5 * (a - c) / d if d < 0 else float(k)
        t = float(60.0 * FPS / lag)
        if all(abs(t / o - 1) > 0.05 for o in out):
            out.append(t)
        if len(out) >= how_many:
            break
    return out or [120.0]


def _track(onset: np.ndarray, tempo: float) -> np.ndarray:
    """Frame numbers of the beats: evenly spaced hits that match the music best."""
    period = 60.0 * FPS / tempo
    local = _smooth(onset, period / 16)
    n = len(local)
    lags = np.arange(-int(round(2 * period)), -int(round(period / 2)) + 1)
    cost = -TIGHT * np.log(-lags / period) ** 2
    total = np.zeros(n)
    back = np.full(n, -1)
    for i in range(n):
        z = i + lags
        ok = z >= 0
        if not ok.any():
            total[i] = local[i]
            continue
        cand = total[z[ok]] + cost[ok]
        j = int(np.argmax(cand))
        if cand[j] > 0:
            total[i] = local[i] + cand[j]
            back[i] = z[ok][j]
        else:
            total[i] = local[i]
    # The last beat: the last strong peak of the running score.
    peaks = np.flatnonzero((total[1:-1] > total[:-2]) & (total[1:-1] >= total[2:])) + 1
    if not len(peaks):
        return np.zeros(0, int)
    good = peaks[total[peaks] >= 0.5 * np.median(total[peaks])]
    i = int(good[-1]) if len(good) else int(peaks[-1])
    beats = []
    while i >= 0:
        beats.append(i)
        i = int(back[i])
    return np.array(beats[::-1], int)


def _natural(bpm: float) -> float:
    """How naturally a listener would tap this tempo: most like about 120 a minute."""
    return float(np.exp(-0.5 * np.log2(bpm / 120.0) ** 2))


def _on_hits(onset: np.ndarray, frames: np.ndarray) -> float:
    """The share of beats that fall on a clear hit."""
    f = frames[(frames >= 1) & (frames < len(onset) - 1)]
    if len(f) < 8:
        return 0.0
    near = np.maximum(np.maximum(onset[f - 1], onset[f]), onset[f + 1])
    return float(np.mean(near > 1.0))


def _best_beats(onset: np.ndarray) -> tuple[np.ndarray, float]:
    """The beats (frame numbers) and tempo that fit the music best."""
    likely = _tempos(onset)
    tried, seen = [], []
    for found in likely:
        for r in RELATED:
            t = found * r
            if SLOWEST <= t <= FASTEST and all(abs(t / o - 1) > 0.03 for o in seen):
                seen.append(t)
                fr = _track(onset, t)
                tried.append((_on_hits(onset, fr), t, fr))
    if not tried:
        return _track(onset, likely[0]), likely[0]
    share, t, fr = max(tried, key=lambda x: x[0] * _natural(x[1]))
    return fr, t


def _fill(frames: np.ndarray, n: int, period: float) -> np.ndarray:
    """Beats carried on, at the same spacing, through a quiet start or end with nothing to hear."""
    if not len(frames):
        return np.arange(0, n, period)
    f = frames.astype(float)
    step = float(np.median(np.diff(f))) if len(f) > 1 else period
    before = np.arange(f[0] - step, -0.5, -step)[::-1]
    after = np.arange(f[-1] + step, n - 0.5, step)
    return np.concatenate([before, f, after])


def _first_of_bar(frames: np.ndarray, bass: np.ndarray, chroma: np.ndarray) -> int:
    """Which of the first four beats starts a bar: where the chords change most and the bass hits
    hardest, over the whole song."""
    if len(frames) < 2 * PER_BAR:
        return 0
    idx = np.clip(np.round(frames).astype(int), 0, len(bass) - 1)
    hit = np.array([bass[max(0, i - 2): i + 3].max() for i in idx])
    # Chord change: the notes over the bar after against the bar before.
    change = np.zeros(len(idx))
    for k in range(PER_BAR, len(idx) - PER_BAR):
        a, b, c = idx[k - PER_BAR], idx[k], idx[k + PER_BAR]
        if b - a < 2 or c - b < 2:
            continue
        before, after = chroma[a:b].mean(0), chroma[b:c].mean(0)
        den = np.linalg.norm(before) * np.linalg.norm(after)
        change[k] = 1 - float(before @ after / den) if den > 0 else 0.0

    def z(v):
        sd = v.std()
        return (v - v.mean()) / sd if sd > 0 else v * 0
    score = 0.5 * z(hit) + z(change)
    return int(np.argmax([score[p::PER_BAR].mean() for p in range(PER_BAR)]))


def _loudness(y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """How loud each beat is, smoothed over a few bars, 0 (quietest) to 1 (loudest)."""
    if not len(times):
        return np.zeros(0)
    edges = np.concatenate([[0.0], (times[1:] + times[:-1]) / 2, [len(y) / RATE]])
    db = np.empty(len(times))
    for k in range(len(times)):
        a, b = int(edges[k] * RATE), max(int(edges[k] * RATE) + 1, int(edges[k + 1] * RATE))
        seg = y[a:b]
        db[k] = 10 * np.log10(float(np.mean(seg.astype(np.float64) ** 2)) + 1e-10) if len(seg) else -100.0
    db = _smooth(db, 4.0)
    lo, hi = np.percentile(db, 5), np.percentile(db, 95)
    return np.clip((db - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(db), 0.5)


def _big_moment(times: np.ndarray, first: int, energy: np.ndarray, duration: float) -> float | None:
    """The first beat of the loud part that comes in (a chorus or a drop): the bar where the music
    gets much louder than the 4 bars before it and stays loud for the 4 bars after."""
    best, best_score = None, 0.0
    span = 4 * PER_BAR
    for k in range(first, len(times), PER_BAR):
        if k < span // 2 or k + span // 2 > len(times) or times[k] < 0.08 * duration or times[k] > 0.85 * duration:
            continue
        before = energy[max(0, k - span): k].mean()
        after = energy[k: k + span].mean()
        rise = after - before
        if after < 0.55 or rise < 0.15:
            continue
        score = rise + 0.5 * after
        if score > best_score:
            best, best_score = float(times[k]), score
    return best


def analyse(path: Path) -> Beats:
    y = _read(path)
    duration = len(y) / RATE
    S, chroma = _spectrum(y)
    if len(S) < FPS * 4:                                 # under 4 seconds: no beat to speak of
        return Beats(np.zeros(0), 0, 120.0, np.zeros(0), None, duration)
    onset, bass = _onsets(S)
    tracked, tempo = _best_beats(onset)
    frames = _fill(tracked, len(onset), 60.0 * FPS / tempo)
    times = frames * HOP / RATE
    keep = (times >= 0) & (times < duration)
    frames, times = frames[keep], times[keep]
    if len(times) > 1:
        tempo = float(60.0 / np.median(np.diff(times)))
    first = _first_of_bar(frames, bass, chroma)
    energy = _loudness(y, times)
    return Beats(times, first, tempo, energy, _big_moment(times, first, energy, duration), duration)


# --- remembered for each song --------------------------------------------------------------------
def _file(path: Path) -> Path:
    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    d = paths.cache_dir() / "music"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"beats-{key}-v{VERSION}.json"


def of(path: Path) -> Beats:
    """The song's beats, worked out once and then remembered."""
    f = _file(path)
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        return Beats(np.array(d["times"], float), int(d["first"]), float(d["tempo"]),
                     np.array(d["energy"], float), d["drop"], float(d["duration"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    b = analyse(path)
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps({"times": [round(float(t), 4) for t in b.times], "first": b.first,
                               "tempo": round(b.tempo, 3), "energy": [round(float(e), 3) for e in b.energy],
                               "drop": b.drop, "duration": b.duration}), encoding="utf-8")
    tmp.replace(f)
    return b
