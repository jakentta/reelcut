"""Tests that people talking aren't silenced: clips filmed at 120 fps play at half speed, but a shot in which
someone speaks keeps its own speed until the user ticks otherwise. With the real window, two made-up clips
and stand-ins for the AI and the speech finder, in a throw-away folder.

    python tools/test_talk.py
"""
import os
import shutil
import subprocess
import threading

import numpy as np

import test_open_edit as t                                  # (its window, clips folder and stand-in for the AI)
from reelcut import paths, sound

heard = threading.Event()


class Finder:
    """A stand-in for the speech finder: whatever is loud is speech. It waits until the test lets it listen."""
    def chances(self, samples, cancel=None):
        assert heard.wait(60)
        n = len(samples) // sound.CHUNK
        loud = np.abs(samples[:n * sound.CHUNK]).reshape(n, sound.CHUNK).max(axis=1) > 0.02
        return loud.astype(np.float32)


def make_clips() -> list:
    """Two clips of 8 seconds at 120 fps: in the first one a sound from 2 to 6 s, in the second one silence."""
    out, busy = [], []
    (t.HOME / "clips").mkdir()
    for n, volume in enumerate(("between(t,2,6)*0.5", "0")):
        f = t.HOME / "clips" / f"clip{n + 1}.mp4"
        busy.append(subprocess.Popen(
            [str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "lavfi", "-i",
             f"mandelbrot=s=1600x900:r=1:start_scale=0.0{n + 1}:end_scale=0.0{n + 1}:maxiter=300",
             "-f", "lavfi", "-i", "sine=f=300:d=8",
             "-vf", "loop=-1:1,fps=120,crop=1280:720:x='n/6':y='n/9',trim=duration=8,setpts=PTS-STARTPTS",
             "-af", f"volume='{volume}':eval=frame", "-frames:v", "960", "-pix_fmt", "yuv420p",
             "-c:v", "h264_nvenc", "-g", "60", "-c:a", "aac", str(f)]))
        out.append(f)
    assert not any(p.wait(60) for p in busy)
    for n, f in enumerate(out):                             # filmed one after the other, whichever was ready first
        os.utime(f, (1.7e9 + n * 60, 1.7e9 + n * 60))
    return out


def speeds(w) -> dict:
    return {s.clip.path.name: s.speed for s in w.edit.active()}


def main():
    sound.SpeechFinder = Finder
    clips = make_clips()
    w = t.window()
    w._add_paths(clips)
    t.wait(lambda: len(w.clips) == 2 and w.go_btn.isEnabled(), "the clips")
    w.start_analysis()
    # 1. Not listened to yet: nobody is silenced.
    t.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and not w.is_busy("analysis"), "the edit", 60)
    assert speeds(w) == {"clip1.mp4": 1.0, "clip2.mp4": 1.0}, speeds(w)
    assert "Listening for speech" in w.speed_note.text(), w.speed_note.text()
    print("ok   until the clips are listened to, they play at normal speed")

    # 2. Listened to, in the background: the shot without speech is slowed.
    heard.set()
    t.wait(lambda: not w._listening and t.quiet(w), "the speech being found", 60)
    assert speeds(w) == {"clip1.mp4": 1.0, "clip2.mp4": 0.5}, speeds(w)
    (start, end), = w.speeches[next(c.key for c in w.clips.values() if c.path.name == "clip1.mp4")]
    assert abs(start - 2) < 0.1 and abs(end - 6) < 0.1, (start, end)
    note = w.speed_note.text()
    assert "Shot 1 was filmed at 120 fps, but someone speaks in it, so it isn't slowed down." in note, note
    assert "Shot 2 was filmed at 120 fps, so it plays at half speed." in note, note
    assert not w.rate_box.isHidden() and not w.rate_talk_box.isHidden() and not w.rate_talk_box.isChecked()
    print("ok   then the shot without speech plays at half speed, and the one with speech doesn't")

    # A clip that can't be listened to (a damaged one) keeps its speed too, but nobody says that someone speaks in it.
    key = next(c.key for c in w.clips.values() if c.path.name == "clip1.mp4")
    known = w.speeches.pop(key)
    w.refit()
    note = w.speed_note.text()
    assert speeds(w) == {"clip1.mp4": 1.0, "clip2.mp4": 0.5}, speeds(w)
    assert "Shot 1 was filmed at 120 fps, but Reelcut could not listen to it, so it isn't slowed down. Tick" in note, note
    assert "someone speaks in it" not in note and not w.rate_talk_box.isHidden(), note
    w.speeches[key] = known
    w.refit()
    print("ok   a clip that can't be listened to is said to be so")

    # A few percent faster to end on a beat is not slowed either: it is still named.
    first = next(s for s in w.edit.active() if s.clip.path.name == "clip1.mp4")
    first.speed, first.speed_why = 1.06, "beat"
    w._speed_note()
    assert "Shot 1 was filmed at 120 fps, but someone speaks in it" in w.speed_note.text(), w.speed_note.text()
    w.refit()

    # 3. The user wants it slowed all the same; and with no clip sound there is nothing to choose.
    w.rate_talk_box.setChecked(True)
    t.wait(lambda: t.quiet(w), "the new speeds")
    assert speeds(w) == {"clip1.mp4": 0.5, "clip2.mp4": 0.5} and "own sound isn't heard" in w.speed_note.text()
    w.rate_talk_box.setChecked(False)
    w.sound_box.setCurrentIndex(w.sound_box.findData("off"))
    t.wait(lambda: t.quiet(w), "the new speeds")
    assert speeds(w) == {"clip1.mp4": 0.5, "clip2.mp4": 0.5} and w.rate_talk_box.isHidden()
    w.sound_box.setCurrentIndex(w.sound_box.findData("speech"))
    t.wait(lambda: t.quiet(w), "the new speeds")
    assert speeds(w) == {"clip1.mp4": 1.0, "clip2.mp4": 0.5}
    w.rate_talk_box.setChecked(True)
    print("ok   one tick slows it too")

    # 4. The choice stays with the edit, and is there the next time.
    t.wait(lambda: t.quiet(w) and w._kept == w._edit_now(), "the edit being saved", 10)
    assert w.close()
    w = t.window()
    assert w.rate_talk_box.isChecked()
    w.rate_talk_box.setChecked(False)              # (another edit's choice: this one brings its own back)
    w.last_btn.click()
    t.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and t.quiet(w), "the edit coming back")
    assert speeds(w) == {"clip1.mp4": 0.5, "clip2.mp4": 0.5} and w.rate_talk_box.isChecked() and w.edit.slow_speech
    assert w.close()
    print("ok   and the choice is saved with the edit")
    assert not t.problems and not t.boxes, (t.problems, t.boxes)


if __name__ == "__main__":
    try:
        main()
        print("All checks passed")
    finally:
        shutil.rmtree(t.HOME, ignore_errors=True)
