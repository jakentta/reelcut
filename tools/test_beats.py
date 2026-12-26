"""Tests for finding the music's beat (reelcut/beats.py) and putting the cuts on it (edit.py).

    python tools/test_beats.py

Made-up drum tracks with chords (4 beats to a bar, a quiet start and a loud part) are written to
a temporary folder, so the right answers are known exactly: about 10 seconds.
"""
import shutil
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import beats, edit, paths, styles  # noqa: E402
from test_edit import made_up_beats, make  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="reelcut-beats-"))
paths.cache_dir = lambda: TMP / "cache"          # keep the test songs' beats out of the real cache
RATE = 22050


def drum_track(path: Path, bpm: float, start: float, pickup: int, bars: int = 40, loud_from_bar: int = 17):
    """Kick on beats 1 and 3, snare on 2 and 4, hi-hat on every half beat, a new chord on every
    bar; quiet until `loud_from_bar`, loud after. `pickup` beats come before the first bar.
    Returns the beat times, the bar starts and when the loud part starts."""
    rng = np.random.default_rng(1)
    beat = 60 / bpm
    n_beats = bars * 4 + pickup
    y = np.zeros(int((start + n_beats * beat + 2) * RATE))
    t = np.arange(int(0.25 * RATE)) / RATE
    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 30)) * t) * np.exp(-t * 12)
    snare = rng.normal(0, 1, len(t)) * np.exp(-t * 25) * 0.5
    th = np.arange(int(0.05 * RATE)) / RATE
    hat = rng.normal(0, 1, len(th)) * np.exp(-th * 90) * 0.15
    chords = [(220, 277, 330), (196, 247, 294), (175, 220, 262), (165, 208, 247)]
    times = start + np.arange(n_beats) * beat
    bar_starts = []
    for k, bt in enumerate(times):
        pos, bar = (k - pickup) % 4, (k - pickup) // 4
        loud = 1.0 if bar >= loud_from_bar - 1 else 0.3
        i = int(bt * RATE)
        if pos == 0 and k >= pickup:
            bar_starts.append(bt)
            y[i:i + len(kick)] += kick * loud
            n = int(4 * beat * RATE)
            tt = np.arange(n) / RATE
            y[i:i + n] += loud * 0.08 * sum(np.sin(2 * np.pi * f * tt) for f in chords[bar % 4]) * np.exp(-tt * 0.8)
        elif pos == 2:
            y[i:i + len(kick)] += kick * loud * 0.6
        if pos in (1, 3):
            y[i:i + len(snare)] += snare * loud
        for half in (0, 0.5):
            j = int((bt + half * beat) * RATE)
            y[j:j + len(hat)] += hat * loud
    y = (y / np.abs(y).max() * 0.8 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(y.tobytes())
    return times, np.array(bar_starts), start + ((loud_from_bar - 1) * 4 + pickup) * beat


def ends_in_video(e: edit.Edit) -> list[float]:
    return [st + s.length for st, s in zip(e.starts(), e.active())]


def on(grid: np.ndarray, t: float) -> bool:
    return float(np.min(np.abs(grid - t))) < 1e-6


# --- the song ------------------------------------------------------------------------------------
def test_tempo_beats_and_bars_of_drum_tracks():
    for bpm, start, pickup in ((100, 0.6, 1), (128, 0.25, 0), (84, 1.1, 3)):
        f = TMP / f"drums-{bpm}.wav"
        true_beats, true_bars, loud = drum_track(f, bpm, start, pickup)
        b = beats.analyse(f)
        assert abs(b.tempo / bpm - 1) < 0.02, (bpm, b.tempo)
        miss = np.array([np.min(np.abs(b.times - t)) for t in true_beats])
        assert np.percentile(miss, 95) < 0.025, (bpm, np.percentile(miss, 95))
        bar_miss = np.median([np.min(np.abs(b.bars() - t)) for t in true_bars])
        assert bar_miss < 0.05, (bpm, bar_miss)            # the bars start where the chords change
        assert b.drop is not None and abs(b.drop - loud) < 0.1, (bpm, b.drop, loud)


def test_a_song_is_listened_to_once():
    f = TMP / "drums-100.wav"
    if not f.exists():
        drum_track(f, 100, 0.6, 1)
    first = beats.of(f)
    t0 = time.time()
    again = beats.of(f)
    assert time.time() - t0 < 0.2
    assert np.allclose(first.times, again.times, atol=1e-3) and first.first == again.first
    assert len(list((TMP / "cache" / "music").glob("beats-*.json"))) >= 1


def test_too_short_to_have_a_beat():
    f = TMP / "short.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.zeros(2 * RATE, np.int16).tobytes())
    b = beats.analyse(f)
    assert len(b.times) == 0
    e = make(4)
    e.beats = b
    assert e.beat is None                        # the cuts are then placed as without music


def test_where_cuts_may_go():
    b = made_up_beats()                           # 120 a minute: a beat every 0.5 s, a bar every 2 s
    assert np.allclose(np.diff(b.grid("beat", 20)), 0.5)
    assert np.allclose(np.diff(b.grid("bar", 20)), 2.0) and abs(b.grid("bar", 20)[0] - 0.75) < 1e-9
    assert np.allclose(np.diff(b.grid("2bars", 40)), 4.0)
    assert np.allclose(np.diff(b.grid("4bars", 40)), 8.0)
    # Past the song's end it starts again (the music is played again from the start).
    g = b.grid("beat", 450)
    assert on(g, 200 + 0.25) and g[-1] <= 450
    # The nudge: later, and the bars a beat later.
    m = b.moved(0.04, 1)
    assert abs(m.times[0] - 0.29) < 1e-9 and m.first == 2 and abs(m.drop - 64.29) < 1e-9
    assert abs(m.grid("bar", 20)[0] - 1.29) < 1e-9


def test_transitions_last_whole_beats():
    calm, balanced, upbeat = (styles.PRESETS[k] for k in ("calm", "balanced", "upbeat"))
    assert calm.overlap(0.5) == 2.0               # 2 s wanted: 4 beats
    assert balanced.overlap(0.5) == 1.0           # 0.8 s: 2 beats is nearer than 1
    assert upbeat.overlap(0.5) == 0.5
    assert upbeat.overlap(1.5) == 0.4             # a beat is longer than half the shortest shot: as before
    assert styles.PRESETS["quick"].overlap(0.5) == 0.0
    assert calm.cut_on == "bar" and balanced.cut_on == "beat"


# --- the cuts ------------------------------------------------------------------------------------
def test_every_cut_lands_on_the_music():
    b = made_up_beats()
    for key, st in styles.PRESETS.items():
        grid = b.grid(st.cut_on, 400)
        for mode in ("picks", "target", "song"):
            e = make(14, st)
            e.beats = b
            e.length_mode, e.target, e.music_length = mode, 60.0, b.duration
            edit.fit(e)
            ends = ends_in_video(e)
            fixed = mode != "picks" and not e.shortfall
            for t in ends[:-1] if fixed else ends:
                assert on(grid, t), (key, mode, t)
            if fixed:
                assert abs(e.total() - e.wanted_length()) < 1e-6, (key, mode, e.total())
            for j in e.joins():                   # transitions are whole beats
                assert abs(j.duration - round(j.duration / b.beat) * b.beat) < 0.001, (key, j)
            lo, hi = st.lengths
            assert all(lo - 1e-6 <= s.length <= hi + 1e-6 for s in e.active()) or e.shortfall, \
                (key, mode, [round(s.length, 2) for s in e.active()])


def test_the_shown_length_is_the_video_length():
    e = make(10, styles.PRESETS["balanced"])
    e.beats = made_up_beats()
    shown = edit.picks_length(e)
    edit.fit(e)
    assert abs(shown - e.total()) < 1e-6, (shown, e.total())


def test_shots_set_by_hand_keep_their_length():
    e = make(10, styles.PRESETS["balanced"])
    e.beats = made_up_beats()
    e.length_mode, e.target = "target", 45.0
    edit.fit(e)
    s = e.active()[3]
    s.start, s.end, s.locked, s.user = s.pick_start + 0.123, s.pick_start + 5.456, True, True
    edit.fit(e)
    assert (s.start, s.end) == (s.pick_start + 0.123, s.pick_start + 5.456)
    assert abs(e.total() - 45.0) < 1e-6


def test_the_best_shot_comes_in_on_the_big_moment():
    b = made_up_beats()
    e = make(14, styles.PRESETS["balanced"])
    e.beats, e.order = b, "music"
    e.length_mode, e.music_length = "song", b.duration
    edit.fit(e)
    act = e.active()
    best = max(act, key=lambda s: s.score)
    k = act.index(best)
    assert k > 0 and abs(ends_in_video(e)[k - 1] - b.drop) < 1e-6   # its transition finishes on it
    others = [s for s in act if s is not best]
    assert others == sorted(others, key=lambda s: (s.clip.recorded, s.pick_start))   # the rest in time order


def test_bars_too_far_apart_use_closer_beats():
    st = styles.Style(1.0, 2.5, (("cut", 1),), 0.3, "4bars")      # 8 s between cuts can't fit 1-2.5 s shots
    e = make(10, st)
    e.beats = made_up_beats()
    edit.fit(e)
    grid = e.beats.grid("beat", 100)
    assert all(on(grid, t) for t in ends_in_video(e))


def test_off_without_music_or_when_unticked():
    a, b = make(10, styles.PRESETS["balanced"]), make(10, styles.PRESETS["balanced"])
    b.beats, b.on_beat = made_up_beats(), False
    edit.fit(a)
    edit.fit(b)
    assert [(s.start, s.end) for s in a.active()] == [(s.start, s.end) for s in b.active()]
    assert [j.duration for j in a.joins()] == [j.duration for j in b.joins()]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for t in tests:
            t()
            print("ok ", t.__name__)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
