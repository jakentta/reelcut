"""Tests for the clips' own sound: where the shots' sound goes, how the music is lowered while
someone speaks, and (on Windows) that real speech is found and wind noise isn't.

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
    assert abs(level(m.samples, 9, 14) - music_alone) < 0.002                  # only the music: clip is silent
    assert strength(m.samples, 440, 16, 18) > 3 * strength(m.samples, 220, 16, 18)
    assert abs(level(m.samples, 16, 18) - sound.SPEECH_LEVEL) < 0.01
    # "all": the clip's sound is under the music between the speech too.
    m2 = sound.mix(shots, joins, length, "all", music, fade_in=0, fade_out=0, music_fade_in=0,
                   music_fade_out=0, speech_of=lambda c: said[c.key])
    assert strength(m2.samples, 440, 9, 14) > 0.2 * strength(m2.samples, 220, 9, 14)
    assert strength(m.samples, 440, 9, 14) < 0.001 * strength(m.samples, 220, 9, 14)
    # "off" (or drone clips only): no soundtrack is made at all; render.py lays the music itself.
    assert not sound.wanted(shots, "off") and not sound.wanted([shots[0], shots[2]], "speech")


def test_a_cough_leaves_the_music_alone():
    voice = clip(tone("voice2.wav", 440, 2.0))
    music = tone("music.wav", 220, 1.0, 60)
    shots = [render.Shot(voice, 0, 40)]
    joins = []
    # A cough at 5 s, two quick words at 15 s and 16 s, and a sentence from 25 s to 29 s.
    said = {voice.key: [(5.0, 5.4), (15.0, 15.6), (16.2, 16.9), (25.0, 29.0)]}
    m = sound.mix(shots, joins, 40.0, "speech", music, fade_in=0, fade_out=0, music_fade_in=0,
                  music_fade_out=0, speech_of=lambda c: said[c.key])
    lv = m.music_level
    assert abs(lv[int(5.2 * R)] - 1) < 1e-6                                   # the cough: no change
    words = lv[int(16 * R)]
    assert sound.DUCK + 0.1 < words < 0.95, words                            # a few words: part of the way
    assert abs(lv[int(27 * R)] - sound.DUCK) < 1e-6                           # a sentence: all the way
    # Gentle: never more than a quarter of the way down in a tenth of a second.
    steps = np.abs(np.diff(lv[:: R // 10]))
    assert steps.max() < 0.25 * (1 - sound.DUCK), steps.max()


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
