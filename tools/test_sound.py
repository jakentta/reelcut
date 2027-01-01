"""Tests for the clips' own sound: where the shots' sound goes, how the music is lowered while
someone speaks, that a shot's own sound stays as loud as it is meanwhile, that voices are found in the noise of
water, and (on Windows) that real speech is found and wind noise isn't.

    python tools/test_sound.py

Test sounds are made with the bundled ffmpeg (and the Windows voice) in a temporary folder.
"""
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import paths, render, sound  # noqa: E402
from reelcut.media import Clip  # noqa: E402
from reelcut.styles import Join  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="reelcut-sound-test-"))
FF = str(paths.ffmpeg_tool("ffmpeg"))
R = sound.RATE


def clip(path: Path, audio=True, duration=30.0) -> Clip:
    return Clip(path=path, duration=duration, width=1920, height=1080, fps=29.97, codec="h264", pix_fmt="yuv420p",
                bit_depth=8, transfer="bt709", primaries="bt709", matrix="bt709", camera="phone",
                recorded=datetime(2026, 9, 12, 14, 0), size=1, mtime_ns=1, audio=audio)


def tone(name: str, freq: float, amp: float, seconds: float = 30) -> Path:
    p = TMP / name
    subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency={freq}:sample_rate={R}:duration={seconds}", "-af", f"volume={amp}",
                    "-ac", "2", str(p)], check=True)
    return p


def level(x: np.ndarray, a: float, b: float) -> float:
    s = x[int(a * R):int(b * R)].mean(axis=1)
    return float(np.sqrt(np.mean(s.astype(np.float64) ** 2)))


def strength(x: np.ndarray, freq: float, a: float, b: float) -> float:
    """How strong one tone is in a stretch of sound."""
    seg = x[int(a * R):int(b * R)].mean(axis=1)
    return float(np.abs(np.fft.rfft(seg))[int(round(freq * len(seg) / R))])


def test_speech_times_from_chances():
    step = sound.CHUNK / sound.VAD_RATE
    p = np.zeros(400, np.float32)
    p[50:100] = 0.9        # 1.6 s to 3.2 s
    p[105:150] = 0.9       # a pause of 0.16 s: the same sentence
    p[200:204] = 0.9       # 0.13 s: a bump, not speech
    p[300:400] = 0.9       # runs to the end
    got = sound.segments(p, step)
    assert len(got) == 2, got
    assert abs(got[0][0] - 50 * step) < 1e-3 and abs(got[0][1] - 150 * step) < 1e-3
    assert abs(got[1][0] - 300 * step) < 1e-3 and abs(got[1][1] - 400 * step) < 1e-3


def test_pieces_sit_where_the_video_has_them():
    c = clip(Path("a.mp4"))
    shots = [render.Shot(c, 0, 8), render.Shot(c, 10, 20), render.Shot(c, 3, 9)]
    joins = [Join("fade", 1.0), Join(None, 0.0)]
    p = sound.pieces(shots, joins)
    assert [x.at for x in p] == [0.0, 7.0, 17.0]
    assert (p[0].fade_in, p[0].fade_out, p[1].fade_in, p[1].fade_out, p[2].fade_in) == (0, 1.0, 1.0, 0.0, 0.0)
    opts = render.RenderOptions(joins=joins)
    assert abs(render.video_length(shots, opts) - (p[-1].at + p[-1].length)) < 1e-9


def test_music_is_lowered_while_someone_speaks():
    voice = clip(tone("voice.wav", 440, 2.0))       # (ffmpeg's tones are at 1/8 to start with)
    drone = clip(Path("drone.mp4"), audio=False)
    music = tone("music.wav", 220, 1.0, 60)
    shots = [render.Shot(drone, 0, 8), render.Shot(voice, 2, 22), render.Shot(drone, 10, 16)]
    joins = [Join("fade", 1.0), Join(None, 0.0)]
    length = render.video_length(shots, render.RenderOptions(joins=joins))      # 8 + 20 - 1 + 6 = 33
    said = {voice.key: [(10.0, 14.0)]}           # the shot starts at 7 s in the video: 15 s to 19 s
    m = sound.mix(shots, joins, length, "speech", music, fade_in=0, fade_out=0, music_fade_in=0,
                  music_fade_out=0, speech_of=lambda c: said[c.key])
    assert m.samples.shape == (int(round(length * R)), 2)
    assert m.speech == [(15.0, 19.0)], m.speech
    lv = m.music_level
    assert abs(lv[int(5 * R)] - 1) < 1e-6 and abs(lv[int(17 * R)] - sound.DUCK) < 1e-6   # down while speaking
    assert abs(lv[int(25 * R)] - 1) < 1e-6                                    # back up afterwards
    assert 0.2 < lv[int((15 - sound.DOWN / 2) * R)] < 0.95                     # on its way down, smoothly
    # "speech": the clip is heard only around the speech, at the speech level, over the music.
    music_alone = level(m.samples, 2, 6)
    assert abs(level(m.samples, 8, 10.5) - music_alone) < 0.002                # only the music: clip is silent
    assert strength(m.samples, 440, 16, 18) > 3 * strength(m.samples, 220, 16, 18)
    assert abs(level(m.samples, 16, 18) - sound.SPEECH_LEVEL) < 0.01
    # "all": the clip's sound is under the music between the speech too.
    m2 = sound.mix(shots, joins, length, "all", music, fade_in=0, fade_out=0, music_fade_in=0,
                   music_fade_out=0, speech_of=lambda c: said[c.key])
    assert strength(m2.samples, 440, 9, 14) > 0.2 * strength(m2.samples, 220, 9, 14)
    # ... and as loud there as it is while someone speaks: only the music moves.
    own = [strength(m2.samples, 440, a, a + 1) for a in range(8, 26)]
    assert max(own) < 1.01 * min(own) and np.array_equal(m2.music_level, m.music_level), own
    assert strength(m.samples, 440, 9, 14) < 0.001 * strength(m.samples, 220, 9, 14)
    # "off" (or drone clips only): no soundtrack is made at all; render.py lays the music itself.
    assert not sound.wanted(shots, "off") and not sound.wanted([shots[0], shots[2]], "speech")


def test_the_music_moves_slowly_and_seldom():
    voice = clip(tone("voice2.wav", 440, 2.0, 120))
    music = tone("music.wav", 220, 1.0, 60)
    shots = [render.Shot(voice, 0, 120)]
    # A cough at 5 s, two quick words at 20 s, a sentence from 50 s to 54 s, a word at 64 s, a sentence at 75 s, and one at 100 s
    said = [(5.0, 5.4), (20.0, 20.6), (21.2, 21.9), (50.0, 54.0), (64.0, 64.9), (75.0, 77.0), (100.0, 102.0)]
    m = sound.mix(shots, [], 120.0, "speech", music, fade_in=0, fade_out=0, music_fade_in=0, music_fade_out=0,
                  speech_of=lambda c: said)
    lv = m.music_level
    assert np.abs(lv[:int(15.9 * R)] - 1).max() < 1e-6                        # the cough: no change
    words = lv[int(21 * R)]
    assert sound.DUCK + 0.1 < words < 0.95, words                            # a few words: part of the way
    assert np.abs(lv[int(50 * R):int(77 * R)] - sound.DUCK).max() < 1e-6     # sentences: all the way, and it stays there
    assert abs(lv[int(83.1 * R)] - 1) < 1e-6 and abs(lv[int(95.9 * R)] - 1) < 1e-6       # up again when it's quiet for long
    assert m.speech == [(20.0, 21.9), (50.0, 77.0), (100.0, 102.0)], m.speech
    # Nobody should notice: never faster than 4 dB in a second, and as fast at its quietest as at its loudest.
    steps = np.abs(np.diff(20 * np.log10(lv[:: R // 10]))) * 10
    assert 3 < steps.max() < 4, steps.max()
    half = lv[int((50 - sound.DOWN / 2) * R)]
    assert abs(half - sound.DUCK ** 0.5) < 1e-3, half
    # The same for other programs, with few points
    ducks = [(20.0, 21.9, 0.5), (50.0, 77.0, 1.0)]
    points, whole = sound.music_points(ducks, 120.0), sound.music_level(ducks, 12000, 100)
    line = np.interp(np.arange(12000) / 100, [t for t, _ in points], [v for _, v in points])
    assert len(points) < 25 and np.abs(20 * np.log10(line / whole)).max() < 0.6, np.abs(20 * np.log10(line / whole)).max()
    assert sound.music_points([], 30.0) == [(0.0, 1.0), (30.0, 1.0)]


def test_when_the_music_goes_down():
    a, b = clip(Path("a.mp4")), clip(Path("b.mp4"))
    p = sound.pieces([render.Shot(a, 0, 40), render.Shot(b, 0, 40)], [Join(None, 0.0)])

    def down(first, second=()):
        return sound.ducking(p, {0: list(first), 1: list(second)})
    # Until nobody has spoken for UNTIL_UP seconds, in one shot or in several
    assert down([(10, 12), (25, 27)]) == [(10, 27, 1.0)] and down([(10, 12), (26.5, 28)]) == [(10, 12, 1.0), (26.5, 28, (1.5 - 0.6) / 1.4)]
    assert down([(30, 32)], [(4, 6)]) == [(30, 46, 1.0)] and down([(20, 22)], [(4, 6)]) == [(20, 22, 1.0), (44, 46, 1.0)]
    # Calls far apart in one shot count together; a cough doesn't count at all, and doesn't keep the music down
    assert down([(10, 11), (17, 18)]) == [(10, 18, 1.0)] and down([(10, 10.5)]) == [] == down([(10, 10.8)])
    assert down([(10, 12), (22, 22.3), (34, 36)]) == [(10, 12, 1.0), (34, 36, 1.0)]
    # Right at the beginning: it begins low
    assert down([(5, 8)]) == [(0.0, 8, 1.0)] and down([(7.5, 10)]) == [(7.5, 10, 1.0)]


def test_how_loud_a_shot_is():
    p = sound.pieces([render.Shot(clip(Path("a.mp4")), 0, 20)], [])
    calls = [(2.0, 4.0), (10.0, 12.0)]
    # How loud the shot itself is: by how much is said in it, up to BRIEF seconds (the same twice counts once)
    under = sound.UNDER_MUSIC
    for said, want in (([], under), ([(1.0, 1.3)], under + (1 - under) / 2), ([(1.0, 1.3), (1.1, 1.3)], under + (1 - under) / 2),
                       ([(1.0, 1.6)], 1.0), (calls, 1.0)):
        assert abs(sound.steady(p[0], said, True) - want) < 1e-6 and sound.steady(p[0], said, False) == 1.0, (said, want)


def test_neighbours_from_one_clip_are_as_loud():
    rapid, other = clip(tone("rapid.wav", 400, 2.0)), clip(tone("other.wav", 600, 2.0))
    music = tone("music.wav", 220, 1.0, 60)
    # Someone speaks in the third shot; the second and fourth are from the same clip, the first and the last aren't
    shots = [render.Shot(other, 0, 4), render.Shot(rapid, 0, 4), render.Shot(rapid, 6, 10), render.Shot(rapid, 20, 24),
             render.Shot(other, 6, 10), render.Shot(rapid, 12, 16)]
    joins, said = [Join(None, 0.0)] * 5, {rapid.key: [(7.0, 9.0)], other.key: []}

    def loud(shots, mode="all"):
        m = sound.mix(shots, joins, 24.0, mode, music, fade_in=0, fade_out=0, music_fade_in=0, music_fade_out=0,
                      speech_of=lambda c: said[c.key])
        return [strength(m.samples, f, 4 * k + 1, 4 * k + 3) * 2 ** 0.5 / R / 2 for k, f in enumerate((600, 400, 400, 400, 600, 400))]
    full, under = sound.SPEECH_LEVEL, sound.AMBIENT_LEVEL * sound.UNDER_MUSIC
    assert np.allclose(loud(shots), [under, full, full, full, under, under], rtol=0.02), loud(shots)
    assert np.allclose(loud(shots, "speech"), [0, 0, full, 0, 0, 0], atol=1e-4), loud(shots, "speech")
    # What the user set for one of them stays what it is
    some = [*shots[:1], replace(shots[1], volume=0.5), shots[2], replace(shots[3], sound="all"), *shots[4:]]
    assert np.allclose(loud(some), [under, full / 2, full, sound.AMBIENT_LEVEL, under, under], rtol=0.02), loud(some)
    # A faint call in a loud shot: the shot as a whole is no louder than speech
    t = np.arange(10 * R) / R
    x = np.sin(2 * np.pi * 400 * t) * np.where((t > 4) & (t < 5), 0.02, 0.4)
    f = TMP / "faint.wav"
    subprocess.run([FF, "-v", "error", "-y", "-f", "f32le", "-ar", str(R), "-ac", "1", "-i", "-", "-ac", "2", str(f)], check=True,
                   input=x.astype("<f4").tobytes())
    m = sound.mix([render.Shot(clip(f), 0, 10)], [], 10.0, "all", None, fade_in=0, fade_out=0, speech_of=lambda c: [(4.1, 4.9)])
    assert abs(level(m.samples, 0.1, 9.9) / full - 1) < 0.02, level(m.samples, 0.1, 9.9)


def water(seconds: float, seed: int = 1) -> np.ndarray:
    """A rapid: noise with more of the low in it, at 16 kHz."""
    n = int(seconds * sound.VAD_RATE)
    f = np.fft.rfft(np.random.default_rng(seed).standard_normal(n)) / np.maximum(np.fft.rfftfreq(n, 1 / sound.VAD_RATE), 100) ** 0.5
    x = np.fft.irfft(f, n)
    return (0.1 * x / x.std()).astype(np.float32)


def sung(at: float, pitches, seconds: float, loud: float, n: int, tones: int = 5) -> np.ndarray:
    """A stack of tones on top of each other that goes through `pitches`, as a voice does."""
    x = np.zeros(n, np.float32)
    i, m = int(at * sound.VAD_RATE), int(seconds * sound.VAD_RATE)
    f = np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(pitches)), pitches)
    turn = 2 * np.pi * np.cumsum(f) / sound.VAD_RATE
    x[i:i + m] = loud * sum(np.sin(k * turn) / k ** 0.5 for k in range(1, tones + 1)) * np.hanning(m) ** 0.3
    return x


def test_voices_are_found_in_the_noise_of_water():
    noise = water(70)
    n = len(noise)
    # Calls: a child's and a man's, one over the minute where the work is divided, one at the very end
    calls = [(5.0, (420, 560, 380), 0.6), (20.0, (150, 190, 160), 0.8), (59.7, (350, 300, 400), 0.7), (69.3, (500, 430), 0.7)]
    x = noise + sum(sung(a, f, d, 0.06, n) for a, f, d in calls)
    assert 20 * np.log10((x - noise)[int(5.2 * 16000):int(5.4 * 16000)].std() / 0.1) < -3           # (below the water)
    got = sound.calls(x)
    assert len(got) == len(calls), got
    for (a, b), (t, _, d) in zip(got, calls):
        assert t - 0.4 < a < t + 0.1 and min(70.0, t + d) - 0.1 < b < t + d + 0.4, (a, b, t, d)
    # Not in the water alone, nor in silence, nor in next to nothing; nor a bird (one tone), nor an engine (a stack that stays)
    assert sound.calls(noise) == [] == sound.calls(np.zeros(80000, np.float32)) == sound.calls(x[:500]) == sound.calls(x[:0])
    bird = sum(sung(a, (2600, 3300, 2400), 0.4, 0.08, n, tones=1) for a in range(3, 60, 4))
    engine = sung(0.0, (180, 180), 70.0, 0.04, n)
    late = sung(25.0, (240, 240), 30.0, 0.04, n)
    assert sound.calls(noise + bird) == [] == sound.calls(noise + engine), (sound.calls(noise + bird), sound.calls(noise + engine))
    assert sound.calls(noise + late) == []
    # Nor gurgling: short tones at every pitch, all over the place
    rng = np.random.default_rng(5)
    gurgle = sum(sung(a, 2 ** rng.uniform(7.5, 11.5, 2), rng.uniform(0.05, 0.12), 0.06, n, tones=1) for a in rng.uniform(0, 69, 1500))
    assert sum(b - a for a, b in sound.calls(0.3 * noise + gurgle)) < 2, sound.calls(0.3 * noise + gurgle)
    # Someone calling over an engine is still found
    assert any(a < 5.3 < b for a, b in sound.calls(x + engine)), sound.calls(x + engine)


def test_what_is_found_is_kept():
    f = TMP / "rapid.wav"
    x = water(12, 3)
    x += sung(4.0, (400, 520, 360), 0.7, 0.05, len(x))
    subprocess.run([FF, "-v", "error", "-y", "-f", "f32le", "-ar", str(sound.VAD_RATE), "-ac", "1", "-i", "-", str(f)], check=True,
                   input=x.astype("<f4").tobytes())
    c, heard = clip(f, duration=12.0), []

    class Finder:                                   # it hears one sentence, and nothing of the call
        def chances(self, samples, cancel=None):
            heard.append(len(samples))
            p = np.zeros(len(samples) // sound.CHUNK, np.float32)
            p[250:300] = 0.9                        # 8 s to 9.6 s
            return p
    assert sound.known(c) is None and sound.known_clear(c) is None
    clear = sound.clear_speech(c, Finder())
    assert clear == [(8.0, 9.6)] == sound.known_clear(c) and sound.known(c) is None
    both = sound.speech(c, Finder())
    assert len(heard) == 1 and len(both) == 2 and both[1] == (8.0, 9.6) and 3.6 < both[0][0] < 4.1 and 4.6 < both[0][1] < 5.1, both
    keep = sound.calls
    sound.calls = None                              # (not looked for again)
    try:
        assert sound.speech(c) == both == sound.known(c) and sound.clear_speech(c) == clear
    finally:
        sound.calls = keep
    silent = clip(Path("drone.mp4"), audio=False)
    assert sound.known(silent) == [] == sound.known_clear(silent) == sound.speech(silent) == sound.clear_speech(silent)


def test_sound_crossfades_over_a_dissolve():
    a = clip(tone("a.wav", 300, 0.3))
    b = clip(tone("b.wav", 500, 0.3))
    shots = [render.Shot(a, 0, 5), render.Shot(b, 0, 5)]
    joins = [Join("fade", 2.0)]
    m = sound.mix(shots, joins, 8.0, "all", None, fade_in=0, fade_out=0, speech_of=lambda c: [])
    x = m.samples
    # Before the dissolve only a is heard, after it only b; in the middle both (equal power).
    assert strength(x, 500, 1, 2) < 0.01 * strength(x, 300, 1, 2)
    assert strength(x, 300, 6, 7) < 0.01 * strength(x, 500, 6, 7)
    mid_a, mid_b = strength(x, 300, 3.8, 4.2), strength(x, 500, 3.8, 4.2)
    assert 0.8 < mid_a / mid_b < 1.25


def test_sound_keeps_its_pitch_at_any_speed():
    hum = tone("hum.wav", 440, 1.0)
    clap = np.zeros(20 * R, np.float32)             # a clap (a short burst of noise) every 0.6 s, the first at 0.3 s
    burst = np.random.default_rng(1).standard_normal(int(0.01 * R)) * np.hanning(int(0.01 * R)) * 0.3
    for t in np.arange(0.3, 20, 0.6):
        i = int(t * R)
        clap[i:i + len(burst)] = burst[:len(clap) - i]
    claps = TMP / "claps.f32"
    np.repeat(clap[:, None], 2, 1).astype("<f4").tofile(claps)
    wav = TMP / "claps.wav"
    subprocess.run([FF, "-v", "error", "-y", "-f", "f32le", "-ar", str(R), "-ac", "2", "-i", str(claps), str(wav)], check=True)
    for speed in (0.25, 0.4, 0.5, 0.8, 1.5, 2.0, 3.0, 4.0):
        x = sound.decode(hum, 1.0, 3.0 * speed, tempo=speed)
        assert abs(len(x) / R - 3.0) < 0.001, (speed, len(x) / R)       # (always as long as the shot is in the video)
        seg = x[R // 2: R // 2 + 2 * R].mean(axis=1)
        top = np.argmax(np.abs(np.fft.rfft(seg * np.hanning(len(seg))))) / 2
        assert abs(top - 440) <= 1, (speed, top)
        loud = [level(x, 0.3 + 0.1 * k, 0.4 + 0.1 * k) for k in range(24)]
        assert min(loud) > 0.8 * max(loud), (speed, min(loud), max(loud))       # and nothing is missing in it
        x = np.abs(sound.decode(wav, 0.0, 3.0 * speed, tempo=speed)).max(axis=1)
        at = np.arange(0.3, 3.0 * speed - 0.1, 0.6) / speed             # when each clap is seen in the picture
        for t in at:
            near = x[max(0, int((t - 0.12) * R)): int((t + 0.12) * R)]
            assert near.max() > 0.05, (speed, t, "no clap")
            when = max(0, int((t - 0.12) * R)) / R + float((np.arange(len(near)) * near ** 2).sum() / (near ** 2).sum()) / R
            assert abs(when - t - 0.005 / speed) < 0.03 + 0.015 / speed, (speed, t, when)      # (about a picture off)


def test_what_is_heard_of_a_shot():
    of = sound.of_a_shot
    # As the whole video, unless the user chose something for just this shot
    assert of("speech") == ("speech", 1.0) and of("all") == ("all", 1.0) and of("off") == ("off", 0.0)
    assert of("off", "all") == ("all", 1.0) and of("speech", "all", 2.0) == ("all", 2.0) and of("all", None, 0.5) == ("all", 0.5)
    assert of("all", "all", 0.0) == ("off", 0.0) and of("off", None, 1.5) == ("off", 0.0)
    # At another speed: silent in Reelcut's own slow motion, but heard at a speed the user set, or when they want to hear it
    assert of("speech", speed=1.1) == ("speech", 1.0) and of("speech", speed=0.5) == ("off", 0.0) == of("all", speed=2.0)
    assert of("speech", speed=0.5, own_speed=True) == ("speech", 1.0) and of("off", speed=0.5, own_speed=True) == ("off", 0.0)
    assert of("speech", "all", speed=0.5) == ("all", 1.0) and of("speech", volume=0.7, speed=0.5) == ("speech", 0.7)
    a, b = clip(Path("a.mp4")), clip(Path("b.mp4"), audio=False)
    shots = [render.Shot(a, 0, 4), render.Shot(b, 0, 4, sound="all", volume=2.0), render.Shot(a, 5, 9)]
    joins = [Join(None, 0.0)] * 2
    assert [p.heard for p in sound.pieces(shots, joins, "off")] == [False] * 3 and not sound.wanted(shots, "off")
    shots[2] = replace(shots[2], sound="all")
    assert [p.heard for p in sound.pieces(shots, joins, "off")] == [False, False, True] and sound.wanted(shots, "off")
    # Only the clips of which something is heard are listened to
    asked, keep = [], (sound.SpeechFinder, sound.speech, sound.known)
    sound.SpeechFinder, sound.speech, sound.known = lambda: None, lambda c, *a: asked.append(c.name), lambda c: None
    try:
        c = clip(Path("c.mp4"))
        for mode, want in (("off", ["a.mp4"]), ("speech", ["a.mp4", "c.mp4"])):
            asked.clear()
            sound.listen([*shots, render.Shot(c, 0, 4)], mode)
            assert sorted(asked) == want, (mode, asked)
    finally:
        sound.SpeechFinder, sound.speech, sound.known = keep


def test_one_shot_louder_quieter_or_silent():
    voice = [clip(tone(f"voice-{f}.wav", f, 2.0)) for f in (300, 500, 700)]
    music = tone("music.wav", 220, 1.0, 60)
    shots = [render.Shot(c, 2, 12) for c in voice]
    joins, said = [Join(None, 0.0)] * 2, {c.key: [(5.0, 9.0)] for c in voice}

    def made(shots, mode="speech", music=music):
        return sound.mix(shots, joins, 30.0, mode, music, fade_in=0, fade_out=0, music_fade_in=0, music_fade_out=0,
                         speech_of=lambda c: said[c.key])
    plain = made(shots)
    as_loud = [strength(plain.samples, f, a, a + 2) for f, a in ((300, 4), (500, 14), (700, 24))]
    for v in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        m = made([shots[0], replace(shots[1], volume=v), shots[2]])
        got = [strength(m.samples, f, a, a + 2) for f, a in ((300, 4), (500, 14), (700, 24))]
        assert abs(got[0] / as_loud[0] - 1) < 0.01 and abs(got[2] / as_loud[2] - 1) < 0.01, (v, got, as_loud)
        assert abs(got[1] / as_loud[1] - v) < 0.02 * max(v, 0.5), (v, got[1] / as_loud[1])
        # The music makes room for what is heard: all the way for a voice as loud as the others, less for a quieter one
        # (here in a video without the others, which would keep it down)
        alone = made([replace(shots[0], volume=0.0), replace(shots[1], volume=v), replace(shots[2], volume=0.0)])
        low = alone.music_level[int(15 * R)]
        assert abs(low - (1 - (1 - sound.DUCK) * min(1.0, v))) < 0.01, (v, low)
        assert abs(m.music_level[int(5 * R)] - sound.DUCK) < 0.01
        assert np.array_equal(m.samples[:7 * R], plain.samples[:7 * R])         # nothing else is any different
    # A shot in which someone speaks is as loud between the words. One in which nobody does is under the music, as the whole
    # video has it, but not when the user wants to hear it
    beside, quiet = {}, {}
    for name, how in (("video", {}), ("chosen", {"sound": "all"}), ("louder", {"volume": 2.0}), ("most", {"volume": 4.0})):
        for got, spans in ((beside, [(5.0, 9.0)]), (quiet, [])):
            said[voice[1].key] = spans
            m = made([shots[0], replace(shots[1], **how), shots[2]], "speech" if "sound" in how else "all")
            got[name] = strength(m.samples, 500, 10.2, 12.2) / how.get("volume", 1.0)
    said[voice[1].key] = [(5.0, 9.0)]
    assert all(abs(v / as_loud[1] - 1) < 0.01 for v in beside.values()), (beside, as_loud)
    assert abs(quiet["video"] / quiet["chosen"] - sound.UNDER_MUSIC) < 0.01, quiet
    assert abs(quiet["louder"] / quiet["chosen"] - sound.UNDER_MUSIC ** 0.5) < 0.01 and abs(quiet["most"] / quiet["chosen"] - 1) < 0.01
    # Only that one of all of them: then the rest is just the music, as it is without any sound of the clips
    m = made([shots[0], replace(shots[1], sound="speech"), shots[2]], "off")
    song = sound.decode(music)
    assert np.allclose(m.samples[:9 * R], sound._soft_limit(song[:9 * R]), atol=1e-6)
    assert abs(strength(m.samples, 500, 14, 16) / as_loud[1] - 1) < 0.01


def test_louder_does_not_crackle():
    # Speech-like: a tone that swells and dies away, and a bang in it
    t = np.arange(8 * R) / R
    x = 0.12 * np.sin(2 * np.pi * 300 * t) * (0.55 + 0.45 * np.sin(2 * np.pi * 1.5 * t))
    x[4 * R: 4 * R + R // 50] += 0.7 * np.sin(2 * np.pi * 900 * t[:R // 50]) * np.hanning(R // 50)
    x = np.repeat(x[:, None], 2, 1).astype(np.float32)
    loud = 6.0 * x
    y = sound._held_down(loud, R)
    assert np.abs(y).max() <= sound.TOP + 1e-6 and np.abs(loud).max() > 1.5, np.abs(y).max()
    quiet = np.abs(loud).max(axis=1) > 1e-3
    gain = y[quiet, 0] / loud[quiet, 0]
    assert gain.max() <= 1 + 1e-6 and np.abs(np.diff(gain)).max() < 0.004, np.abs(np.diff(gain)).max()     # it eases in and out
    # What is left of the tone is still that tone: nearly nothing at its overtones, which are what crackling is.
    # (After the bang, where only the swelling is held down.)
    def overtones(z):
        s = np.abs(np.fft.rfft(z[5 * R: 7 * R, 0] * np.hanning(2 * R)))
        return max(s[2 * 300 * k - 20: 2 * 300 * k + 20].max() for k in (3, 5)) / s[600 - 20: 600 + 20].max()
    cut = np.clip(loud, -sound.TOP, sound.TOP)
    again = 14.0 * x
    assert overtones(sound._held_down(again, R)) < 0.003 < 0.02 < overtones(np.clip(again, -sound.TOP, sound.TOP)), (
        overtones(sound._held_down(again, R)), overtones(np.clip(again, -sound.TOP, sound.TOP)), cut.max())
    assert sound._held_down(x, R) is x and len(sound._held_down(x[:0], R)) == 0


def test_the_preview_is_mixed_from_the_small_copies():
    big, small = clip(tone("big.wav", 300, 0.5)), tone("small.wav", 800, 0.5)
    keep = sound.proxies.proxy_path
    sound.proxies.proxy_path = lambda c: small
    try:
        for from_copies, freq, other in ((False, 300, 800), (True, 800, 300)):
            shots = [render.Shot(big, 0, 3), render.Shot(big, 4, 7), render.Shot(big, 8, 11, speed=1.5, own_speed=True)]
            m = sound.mix(shots, [Join(None, 0.0)] * 2, 8.0, "all", speech_of=lambda c: [], small=from_copies)
            for a in (1.5, 4, 6.2):
                assert strength(m.samples, freq, a, a + 1) > 100 * strength(m.samples, other, a, a + 1), (from_copies, a)
    finally:
        sound.proxies.proxy_path = keep


def test_real_speech_is_found_and_wind_is_not():
    if sys.platform != "win32":
        print("    (skipped: needs the Windows voice)")
        return
    say = TMP / "say.wav"
    ps = (f"Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.SetOutputToWaveFile('{say}'); $s.Speak('Okay, I am taking it up higher now, over the trees.'); "
          f"$s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True)
    mixed = TMP / "windy.m4a"
    subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i", f"anoisesrc=color=brown:amplitude=0.1:duration=20:sample_rate={R}",
                    "-i", str(say), "-filter_complex", "[1:a]aresample=48000,adelay=6000|6000,volume=1.5[s];"
                    "[0:a][s]amix=inputs=2:normalize=0:duration=first", "-c:a", "aac", str(mixed)], check=True)
    c = replace(clip(mixed), size=mixed.stat().st_size)
    finder = sound.SpeechFinder()
    found = sound.segments(finder.chances(sound.decode(mixed, rate=sound.VAD_RATE, channels=1)[:, 0]))
    assert found, "no speech found"
    assert all(5.5 < a and b < 11.5 for a, b in found), found                  # only where it was said
    assert found[0][0] < 6.6 and found[-1][1] > 9.0, found                      # and most of it
    assert c.audio


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for t in tests:
            t()
            print("ok ", t.__name__)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
