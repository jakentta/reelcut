"""Tests for speed (reelcut/speed.py): which shots are slowed down or sped up, how the edit keeps its
lengths, and that the video shows the right moment of the clip in every frame.

    python tools/test_speed.py
"""
import atexit
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import edit, media, paths, render, sound, speed, steady, styles  # noqa: E402
from test_edit import DISSOLVES, clip, made_up_beats, make, shot  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="reelcut-speed-"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)


def motion(duration: float, across: float = 0.0, forward: float = 0.0, sure: float = 1.0) -> steady.Motion:
    """A made-up camera movement: the picture moving `across` (share of the width a second) and
    spreading as if flying forward at `forward`, followed reliably in a `sure` share of the frames."""
    fps = 30000 / 1001
    n = int(duration * fps)
    t = np.arange(n) / fps
    left = np.zeros((n, 2))
    right = np.zeros((n, 2))
    left[:, 0], right[:, 0] = -forward / fps, forward / fps
    ok = np.ones(n, bool)
    ok[: int(n * (1 - sure))] = False
    return steady.Motion(t, across * t, np.zeros(n), ok, left, right)


# --- how fast the picture moves --------------------------------------------------------------------
def test_pace_across_and_forward():
    m = motion(20, across=0.10)
    assert abs(speed.pace_of(m, 5, 15)[0] - 0.10) < 0.002
    m = motion(20, forward=0.04)
    assert abs(speed.pace_of(m, 5, 15)[0] - 0.04) < 0.002          # flying forward counts too
    # Shake doesn't: the picture jumping back and forth every frame, going nowhere.
    m = motion(20)
    m.x = 0.01 * (-1.0) ** np.arange(len(m.x))
    assert speed.pace_of(m, 5, 15)[0] < 0.002


def test_reelcuts_choice():
    c60, c30 = clip(1), replace(clip(2), fps=29.97)
    assert speed.choose(c60, motion(30, across=0.40), 5, 11, True, True) == (0.5, "fast")
    assert speed.choose(c30, motion(30, across=0.40), 5, 11, True, True) == (1.0, "")   # 30 fps: not smooth slowed
    assert speed.choose(c60, motion(30, across=0.40), 5, 11, False, True) == (1.0, "")  # slow motion off
    assert speed.choose(c60, motion(30, forward=0.02), 5, 11, True, True) == (3.0, "slow")
    assert speed.choose(c60, motion(30, across=0.03), 5, 11, True, True) == (1.0, "")   # not slow enough
    assert speed.choose(c60, motion(30, across=0.028), 5, 11, True, True) == (2.0, "slow")
    assert speed.choose(c60, motion(30, across=0.001), 5, 11, True, True) == (1.0, "")  # (nearly) still
    assert speed.choose(c60, motion(30, across=0.02, sure=0.5), 5, 11, True, True) == (1.0, "")   # not followed
    assert speed.choose(c60, motion(30, across=0.02), 5, 11, True, False) == (1.0, "")  # speeding up off
    assert speed.choose(c60, None, 5, 11, True, True) == (1.0, "")
    assert speed.badge(0.5) == "½×" and speed.badge(3) == "3×" and speed.badge(1) == ""
    assert speed.badge(1.35) == "1.35×" and speed.badge(1.5) == "1.5×" and speed.badge(0.8) == "0.8×"
    assert speed.describe(1.35) == "1.35× as fast" and speed.describe(0.8) == "0.8× speed"
    assert speed.as_set(1.2345) == 1.23 and speed.as_set(9) == 4 and speed.as_set(0) == 0.25
    assert list(speed.BY_HAND) == sorted(speed.BY_HAND) and set(speed.QUICK) <= set(speed.BY_HAND)
    assert speed.describe(2) == "2× as fast" and speed.describe(0.5) == "half speed" and speed.describe(1.06) == "6 % faster"


# --- the edit ----------------------------------------------------------------------------------------
def _check_room(e: edit.Edit):
    """No shot runs past its clip's ends or into another shot from the same clip."""
    act = e.active()
    for s in act:
        assert edit.MARGIN - 1e-6 <= s.start < s.end <= s.clip.duration - edit.MARGIN + 1e-6, (s.start, s.end)
        for o in act:
            if o is not s and o.clip is s.clip:
                assert o.end + edit.GAP - 1e-6 <= s.start or s.end + edit.GAP - 1e-6 <= o.start


def test_speeds_change_what_shots_show_not_their_lengths():
    for mode in ("picks", "target", "song"):
        plain, sped = make(), make()
        for e in (plain, sped):
            e.length_mode, e.target, e.music_length = mode, 40.0, 75.0
        plain.slow_motion = plain.speed_up = False
        sped.speed_up = True
        sped.motions = {s.clip.key: motion(90, across=0.4 if i % 3 == 0 else 0.0, forward=0.02 if i % 3 == 1 else 0.0)
                        for i, s in enumerate(x for x in sped.shots if x.kind == "pick")}
        edit.fit(plain)
        edit.fit(sped)
        a, b = plain.active(), sped.active()
        assert [s.pick_start for s in a] == [s.pick_start for s in b]
        assert np.allclose([s.length for s in a], [s.length for s in b], atol=1e-6), mode
        assert abs(plain.total() - sped.total()) < 1e-6
        slowed = [s for s in b if s.speed_why == "fast"]
        faster = [s for s in b if s.speed_why == "slow"]
        assert slowed and faster, mode
        for s in slowed:
            assert s.speed == 0.5 and abs(s.source_length - s.length / 2) < 1e-6
            assert s.pick_start - 1e-6 <= s.start and s.end <= s.pick_end + 1e-6      # from the AI's moment
        for s in faster:
            assert s.speed == 3.0 and abs(s.source_length - 3 * s.length) < 2e-3
        assert all(s.speed == 1 for s in b if not s.speed_why)
        _check_room(sped)


def test_no_footage_no_speeding_up():
    c = clip(1, duration=12.0)
    e = edit.Edit([shot(c, 3, 9, 7.0, good=(0, 12))], style=DISSOLVES, speed_up=True)
    e.motions = {c.key: motion(12, forward=0.02)}
    edit.fit(e)
    s = e.active()[0]
    assert s.speed == 1 and (s.start, s.end) == (3, 9)          # 12 s or 18 s of clip needed, 11.4 there
    # Set by hand, it plays at just that speed, so it is only as long as the clip has footage for, and says so.
    s.speed_set = 4.0
    edit.fit(e)
    assert s.speed_short and s.speed == 4 and abs(s.length - 11.4 / 4) < 1e-3 and s.unsped == 6, (s.speed, s.length)
    _check_room(e)


def test_a_moment_from_the_very_beginning_of_a_clip():
    """It starts a little later (MARGIN), and is as long as asked all the same."""
    for start in (0.0, 0.1, 5.0):
        s = shot(clip(1, duration=20.0), start, start + 4, 7, good=(0, 20))
        e = edit.Edit([s, shot(clip(2, duration=20.0), 3, 7, 7)], style=styles.PRESETS["upbeat"], length_mode="picks")
        e.views = edit.viewmod.Views({})
        edit.fit(e)
        for v in (1.35, 2.5):
            edit.by_hand(e, s, lambda: edit.set_speed_by_hand(e, s, v))
            assert not s.speed_short and abs(s.length - 4) < 2e-3 and s.start >= min(start, edit.MARGIN), (start, v, s.length)


def test_a_speed_set_by_hand_is_kept_to_exactly():
    """Whatever the length, the music and the footage: a shot plays at the speed that was set, and stays in the video."""
    rng = np.random.default_rng(5)
    short = 0
    for n in range(60):
        k, style = int(rng.integers(3, 13)), list(styles.PRESETS.values())[n % 4]
        e = make(k, style)
        if n % 4 != 3:                           # (short clips: little footage to spare)
            e = edit.Edit([shot(clip(i, duration=12.0), 3, 9, 6 + 0.2 * i, good=(0, 12)) for i in range(k)], style=style)
        e.length_mode, e.target, e.music_length = ("picks", "target", "song")[n % 3], 45.0, 75.0
        if n % 2:
            e.beats = made_up_beats()
        e.speed_up = n % 5 == 0
        e.motions = {s.clip.key: motion(90, across=0.4 if i % 3 == 0 else 0.0, forward=0.02 if i % 3 == 1 else 0.0)
                     for i, s in enumerate(e.shots)}
        edit.fit(e)
        s = e.active()[int(rng.integers(len(e.active())))]
        for v in (1.5, 2.35, 0.8, 4.0, 0.25):
            edit.set_speed_by_hand(e, s, v)
            edit.fit(e)                          # (as when the length is pinned: the others make up for it)
            assert s.enabled and s.speed == s.speed_set == v and s.speed_why == "hand", (n, v, s.speed)
            assert abs(s.source_length - v * s.length) < 2e-3
            wanted = e.wanted_length()
            assert wanted is None or abs(e.total() - wanted) < 0.06 or e.shortfall or e.unfit, (n, v, e.total())
            short += s.speed_short
            _check_room(e)
    assert short > 20, short                     # (many of these clips haven't the footage for it)


def test_trying_speeds_changes_nothing_for_good():
    """A slider moved through many speeds, by hand: the other shots stay, and the shot comes back as it was."""
    for beats in (None, made_up_beats()):
        e = make(8, styles.PRESETS["upbeat"])
        e.beats, e.length_mode, e.target = beats, "target", 40.0
        edit.fit(e)
        s = e.active()[3]
        was, others = (s.start, s.end), [(o.start, o.end) for o in e.active() if o is not s]
        for v in (1.05, 1.1, 1.5, 2.6, 4.0, 3.0, 0.3, 0.95):
            edit.by_hand(e, s, lambda: edit.set_speed_by_hand(e, s, v))
            assert s.speed == v and [(o.start, o.end) for o in e.active() if o is not s] == others
        edit.by_hand(e, s, lambda: edit.set_speed_by_hand(e, s, None))
        assert abs(s.start - was[0]) < 2e-3 and abs(s.end - was[1]) < 2e-3 and s.speed == 1 and s.speed_set is None
        assert not s.speed_short and s.unsped is None


def test_an_older_edit_gets_the_speed_that_was_set():
    """Until version 0.23 a shot played slower than it was set to when its clip hadn't the footage for its length."""
    e = make(8, styles.PRESETS["upbeat"])
    e.beats, e.length_mode, e.target = made_up_beats(), "target", 40.0
    edit.fit(e)
    s = e.active()[2]
    s.end = s.start + 1.3 * s.length
    s.speed_set, s.speed, s.speed_why = 1.5, 1.3, "hand"
    others = [(o.start, o.end) for o in e.active() if o is not s]
    e.held = True
    edit.keep(e)
    assert s.speed == 1.5 and [(o.start, o.end) for o in e.active() if o is not s] == others
    grid = e.beats.grid("beat", e.total() + 5)
    off = [float(np.abs(grid - (t + x.length)).min()) for t, x in zip(e.starts(), e.active())]
    assert max(off[:-1]) <= edit.ON_IT, off


def test_set_by_hand():
    e = make(4)
    e.motions = {s.clip.key: motion(90, across=0.4) for s in e.shots}        # all fast
    a = e.active()
    a[0].speed_set = 1.0                         # as filmed, by hand: no slow motion
    a[1].speed_set = 2.0
    a[2].start, a[2].end, a[2].locked, a[2].speed_set = 20.0, 32.0, True, 3.0   # trimmed by hand too
    edit.fit(e)
    assert a[0].speed == 1 and a[0].speed_why == "hand"
    assert a[1].speed == 2 and a[1].speed_why == "hand" and abs(a[1].source_length - 2 * a[1].length) < 2e-3
    assert (a[2].start, a[2].end) == (20, 32) and abs(a[2].length - 4) < 1e-9     # its length follows
    assert a[3].speed == 0.5 and a[3].speed_why == "fast"
    assert abs(e.total() - sum(s.length for s in a) + 3 * 1.0) < 1e-6
    # A clip whose own sound is heard: only the user's speed changes.
    e2 = make(2)
    e2.motions = {s.clip.key: motion(90, across=0.4) for s in e2.shots}
    for s in e2.shots:
        s.clip.audio = True
    e2.clip_sound = "all"
    edit.fit(e2)
    assert all(s.speed == 1 for s in e2.active())


def test_clips_filmed_at_100_or_120_fps_all_play_at_half_speed():
    def edit_with_fast_clips(on: bool) -> edit.Edit:
        e = make(4)
        for s in e.shots:
            s.clip.fps = {"DJI_0000.MP4": 119.88, "DJI_0002.MP4": 100.0}.get(s.clip.path.name, 59.94)
            s.clip.audio = True
        e.motions = {s.clip.key: motion(90, across=0.02) for s in e.shots}      # slow passes, not fast ones
        e.slow_high_rate, e.speed_up, e.clip_sound = on, True, "all"           # its own sound is heard too
        e.speech = {s.clip.key: [] for s in e.shots}                            # (but nobody speaks)
        return e

    plain, e = edit_with_fast_clips(False), edit_with_fast_clips(True)
    edit.fit(plain)
    edit.fit(e)
    assert all(s.speed == 1 for s in plain.active())          # (sound heard: no other speed changes)
    a = e.active()
    fast = [s for s in a if s.clip.fps >= 90]
    assert len(fast) == 2 and all(s.speed == 0.5 and s.speed_why == "rate" for s in fast)
    assert all(abs(s.source_length - s.length / 2) < 1e-6 for s in fast)
    assert all(s.pick_start - 1e-6 <= s.start and s.end <= s.pick_end + 1e-6 for s in fast)   # the AI's moment
    assert all(s.speed == 1 for s in a if s.clip.fps < 90)
    assert np.allclose([s.length for s in a], [s.length for s in plain.active()], atol=1e-6)  # lengths kept
    assert speed.high_rate(fast[0].clip) and not speed.high_rate(clip(5))
    # Set by hand, a shot keeps the user's speed.
    fast[0].speed_set = 1.0
    edit.fit(e)
    assert fast[0].speed == 1 and fast[0].speed_why == "hand" and fast[1].speed == 0.5
    _check_room(e)


def test_shots_in_which_someone_speaks_keep_their_speed():
    def fitted(speech, sound="speech", fps=119.88, across=0.02, **options) -> list:
        e = make(3)
        for s in e.shots:
            s.clip.fps, s.clip.audio = fps, True
        e.motions = {s.clip.key: motion(90, across=across) for s in e.shots}
        # What was found in each clip, given from the start of its picked moment; None = not listened to yet.
        e.speech = {}
        for s in e.shots if speech is not None else []:
            e.speech.setdefault(s.clip.key, []).extend((s.pick_start + a, s.pick_start + b) for a, b in speech)
        e.clip_sound = sound
        for k, v in options.items():
            setattr(e, k, v)
        edit.fit(e)
        _check_room(e)
        return [s.speed for s in e.active()]

    talk, word, before = [(1.0, 2.5)], [(1.0, 1.4)], [(-9.0, -2.0)]
    # Filmed at 120 fps: half speed, except where someone is heard speaking for more than a word or so.
    assert fitted([]) == fitted(word) == fitted(before) == [0.5] * 3
    assert fitted(talk) == fitted([(0.5, 0.9), (2.0, 2.4)]) == [1.0] * 3
    assert fitted(None) == [1.0] * 3                              # (not known yet: nobody is silenced)
    assert fitted(talk, "all") == [1.0] * 3 and fitted([], "all") == [0.5] * 3
    assert fitted(talk, "off") == fitted(None, "off") == [0.5] * 3        # (no clip sound in this video)
    assert fitted(talk, slow_speech=True) == fitted(None, slow_speech=True) == [0.5] * 3     # asked for
    # Reelcut's own slow motion and speeding up do the same, also in clips that have sound.
    fast = dict(fps=59.94, across=0.4)
    assert fitted([], **fast) == fitted(talk, "off", **fast) == [0.5] * 3
    assert fitted(talk, **fast) == fitted(None, **fast) == fitted(talk, slow_speech=True, **fast) == [1.0] * 3
    assert fitted([], "all", **fast) == [1.0] * 3                 # (all of its sound is heard)
    assert set(fitted([], fps=59.94, speed_up=True)) == {3.0} and fitted(talk, fps=59.94, speed_up=True) == [1.0] * 3


def test_a_little_faster_keeps_the_footage_on_the_beat():
    def fitted(on: bool) -> edit.Edit:
        e = make(8, styles_beat)
        b = made_up_beats(bpm=92)
        b.energy = np.full(len(b.times), 0.5)       # neither quiet nor loud: shots as near 6 s as the beats allow
        e.beats = b
        e.beat_speed = on
        e.slow_motion = e.speed_up = False
        edit.fit(e)
        return e
    from reelcut import styles
    styles_beat = styles.Style(4.0, 8.0, (("cut", 1),), 0.8, cut_on="beat")       # hard cuts on every beat
    trimmed, kept = fitted(False), fitted(True)
    assert np.allclose(trimmed.starts(), kept.starts()) and abs(trimmed.total() - kept.total()) < 1e-6
    faster = [s for s in kept.active() if s.speed_why == "beat"]
    assert faster, [round(s.length, 3) for s in kept.active()]
    for s in faster:
        assert 1 < s.speed <= 1 + speed.BEAT_FIT + 1e-6
        assert (s.start, s.end) == (s.pick_start, s.pick_end)        # all of the picked moment
    _check_room(kept)


# --- the video -----------------------------------------------------------------------------------------
W, H, FPS = 320, 180, 60


def level(t):
    """The test clip's brightness at second t: it counts the seconds."""
    return 20 + 45 * np.asarray(t)


def _test_clip() -> media.Clip:
    f = TMP / "count.mp4"
    n = 5 * FPS
    frames = np.repeat(np.round(level(np.arange(n) / FPS)).astype(np.uint8)[:, None, None], W * H, 1).reshape(n, H, W)
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
                    "-t", "5", "-vf", "format=yuv420p", "-c:v", "h264_nvenc", "-rc", "constqp", "-qp", "8", "-g", "15",
                    "-c:a", "aac", "-shortest", str(f)], input=frames.tobytes(), check=True)
    return media.probe(f)


def _levels(video: Path) -> np.ndarray:
    raw = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-i", str(video), "-vf", "format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)[:, 40:140, 60:260].mean(axis=(1, 2))


def test_the_video_shows_the_right_moment_at_each_speed():
    c = _test_clip()
    shots = [render.Shot(c, 0.5, 2.5, speed=2.0), render.Shot(c, 1.0, 2.0, speed=0.5), render.Shot(c, 3.0, 4.0)]
    assert [s.length for s in shots] == [1.0, 2.0, 1.0]
    opts = render.RenderOptions(width=W, height=H, transition=0, fade_in=0, fade_out=0, codec="h264", quality=12)
    out = render.render(shots, TMP / "speeds.mp4", opts)
    got = _levels(out)
    assert len(got) == 4 * FPS, len(got)
    t = np.arange(len(got)) / FPS
    src = np.where(t < 1, 0.5 + 2 * t, np.where(t < 3, 1.0 + 0.5 * (t - 1), 3.0 + (t - 3)))
    err = got - level(src)
    err = np.abs(err - np.median(err[t >= 3]))     # less the colour conversion's own shift, seen in the last shot (1x)
    print(f"    each frame within {err.max():.1f} brightness levels of the right moment (a frame is {45 / FPS:.2f}; "
          f"compression adds about 1.5)")
    assert err.max() < 1.0 * 45 / FPS + 1.5, err.max()          # a frame either way, and compression
    # A dissolve across a sped-up shot still lands where it should.
    opts = replace(opts, transition=0.5)
    out = render.render(shots, TMP / "speeds-dissolve.mp4", opts)
    assert abs(len(_levels(out)) - (4 - 2 * 0.5) * FPS) <= 1


def test_the_clip_sound_follows_small_speed_changes_and_those_set_by_hand():
    c = _test_clip()
    x = sound.decode(c.path, 1.0, 2.2, tempo=1.1)
    assert abs(len(x) / sound.RATE - 2.0) < 0.01                 # 2.2 s of the clip in 2 s
    shots = [render.Shot(c, 0.5, 1.55, speed=1.05), render.Shot(c, 2.0, 4.0, speed=2.0)]
    m = sound.mix(shots, [render.Join(None, 0.0)], 2.0, "all", fade_in=0, fade_out=0, speech_of=lambda clip: [])
    loud = np.abs(m.samples).mean(axis=1)
    first, second = loud[int(0.1 * sound.RATE): int(0.9 * sound.RATE)], loud[int(1.1 * sound.RATE): int(1.9 * sound.RATE)]
    assert first.mean() > 0.01 and second.max() < 1e-4, (first.mean(), second.max())
    # At a speed set by hand it is heard, as high as it was recorded
    shots = [render.Shot(c, 0.5, 4.5, speed=2.0, own_speed=True), render.Shot(c, 2.0, 3.0, speed=0.5, own_speed=True)]
    m = sound.mix(shots, [render.Join(None, 0.0)], 4.0, "all", fade_in=0, fade_out=0, speech_of=lambda clip: [])
    for a in (0.5, 2.5):
        x = m.samples[int(a * sound.RATE): int((a + 1) * sound.RATE)].mean(axis=1)
        assert abs(np.argmax(np.abs(np.fft.rfft(x * np.hanning(len(x))))) - 440) <= 1 and np.abs(x).max() > 0.05, a


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok ", name)
    print(f"All {len(tests)} tests passed")
