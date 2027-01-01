"""Tests for the subtitles: the rules first, then in a real (tiny) video, then in the window, with small made-up
clips and a stand-in for the speech AI, in a throw-away folder.

    python tools/test_subtitles.py
"""
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tempfile  # noqa: E402

os.environ["REELCUT_HOME"] = tempfile.mkdtemp(prefix="reelcut-subtitles-")   # never the user's own Reelcut folder
from reelcut import app as rapp  # noqa: E402

HOME = os.environ["REELCUT_HOME"]
PREVIEW = rapp.MainWindow.make_preview                  # (the shared part of the tests turns it off)
import test_words as tw  # noqa: E402
from test_words import base, spoken  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QInputDialog, QMessageBox  # noqa: E402

from reelcut import media, paths, project, render, sound, styles, subtitles, words  # noqa: E402
from reelcut.media import Clip  # noqa: E402

CUT, DISSOLVE = styles.Join(None, 0.0), styles.Join("fade", 1.0)
FFMPEG = str(paths.ffmpeg_tool("ffmpeg"))


def clip(name="a.mp4") -> Clip:
    from datetime import datetime
    return Clip(path=Path(name), duration=120, width=1920, height=1080, fps=30, codec="h264", pix_fmt="yuv420p", bit_depth=8,
                transfer="bt709", primaries="bt709", matrix="bt709", camera="", recorded=datetime(2026, 9, 12), size=1,
                mtime_ns=1, audio=True)


def made(shots, known, joins=None, mode="speech", size=(1920, 1080)):
    joins = joins or [CUT] * (len(shots) - 1)
    length = render.video_length(shots, render.RenderOptions(joins=joins))
    got = subtitles.cues(shots, joins, known, length, mode, *size)
    for a, b in zip(got, got[1:]):
        assert a.end <= b.start, (a, b)
    assert all(0 <= c.start < c.end <= length + 1e-3 and 1 <= len(c.lines) <= 2 for c in got), got
    return got


# ---------------------------------------------------------------------------------- the rules
def test_only_what_is_heard():
    c = clip()
    known = {c.key: words.lines(spoken("One two three four five six seven eight nine ten.", 10.0, 1.0))}
    got = made([render.Shot(c, 12.9, 16.9)], known)                    # (in the middle of the sentence)
    assert " ".join(x for g in got for x in g.lines) == "four five six seven", got
    assert abs(got[0].start - 0.1) < 1e-6 and got[-1].end <= 4.0
    assert not made([render.Shot(c, 12.9, 16.9)], known, mode="off")
    assert not made([render.Shot(c, 12.9, 16.9, speed=0.5)], known)    # its sound isn't used
    assert made([render.Shot(c, 12.9, 16.9, speed=1.05)], known)[0].start < 0.1
    assert not made([render.Shot(c, 40, 44)], known) and not made([render.Shot(c, 12, 16)], {})
    # A single shot is heard, or isn't, whatever the others are
    one = render.Shot(c, 12.9, 16.9)
    assert made([replace(one, sound="speech")], known, mode="off") == got == made([replace(one, sound="all")], known)
    assert not made([replace(one, volume=0.0)], known) and made([replace(one, volume=0.4)], known) == got
    # At a speed set by hand it is heard: the words then come when they are said there
    slow, fast = (made([render.Shot(c, 12.9, 16.9, speed=v, own_speed=True)], known) for v in (0.5, 2.0))
    assert abs(slow[0].start - 0.2) < 1e-6 and 7.0 < slow[-1].end <= 8.0, slow
    assert abs(fast[0].start - 0.05) < 1e-6 and fast[-1].end <= 2.0, fast


def test_long_sentences_are_divided():
    c = clip()
    text = "We came up here early in the morning, before anybody else was awake, and now the whole lake is ours alone."
    line = words.Line(tuple(spoken(text, 1.0, 0.3)))
    for size, most in (((1920, 1080), 42), ((1080, 1920), 30), ((1080, 1080), 30)):
        got = made([render.Shot(c, 0, 20)], {c.key: [line]}, size=size)
        assert " ".join(x for g in got for x in g.lines) == text
        assert len(got) > 1 and max(len(x) for g in got for x in g.lines) <= most, got
        assert all(g.end - g.start <= subtitles.LONGEST + 0.5 for g in got)
    # Slowly said: not one subtitle for half a minute.
    slow = words.Line(tuple(spoken("so this is what we found here today", 1.0, 1.1)))
    got = made([render.Shot(c, 0, 20)], {c.key: [slow]})
    assert len(got) == 2 and all(g.end - g.start <= 7.5 for g in got), got
    # One word longer than the line stays whole.
    odd = "x" * 60
    assert made([render.Shot(c, 0, 20)], {c.key: [words.Line(tuple(spoken(odd, 1.0)))]})[0].lines == (odd,)


def test_times():
    c = clip()
    known = {c.key: words.lines(spoken("Yes.", 1.0) + spoken("I know.", 1.5) + spoken("Look!", 5.0) + spoken("Bye.", 9.5))}
    got = made([render.Shot(c, 0, 5.4), render.Shot(c, 9, 12)], known)
    assert [g.lines for g in got] == [("Yes. I know.",), ("Look!",), ("Bye.",)], got
    assert got[1].start == 5.0 and got[1].end > 5.4                    # a second at least, though the shot ends
    assert got[2].start == 5.9 and abs(got[2].end - got[2].start - 1.0) < 1e-6
    # Two shots speaking during a dissolve: one after the other.
    got = made([render.Shot(c, 0, 5.4), render.Shot(c, 9.4, 12)], known, [DISSOLVE])
    assert len(got) == 3


def test_the_file():
    got = [subtitles.Cue(0.5, 2.0, ("Hyvää huomenta!",)), subtitles.Cue(3661.25, 3663.0, ("One", "two"))]
    f = subtitles.save(got, base.HOME / "Reelcut 2026.mp4")
    assert f.name == "Reelcut 2026.srt"
    assert f.read_bytes().decode("utf-8") == ("1\r\n00:00:00,500 --> 00:00:02,000\r\nHyvää huomenta!\r\n\r\n"
                                              "2\r\n01:01:01,250 --> 01:01:03,000\r\nOne\r\ntwo\r\n\r\n")
    try:
        subtitles.save(got, base.HOME / "Reelcut 2026.mp4")
        raise AssertionError("written over another file")
    except FileExistsError:
        pass


def bright(video: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The brightest point in the lower part of every picture, and in the rest."""
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    return x[:, h * 6 // 10:].max(axis=(1, 2)), x[:, :h * 6 // 10].max(axis=(1, 2))


def test_in_a_real_video():
    src = base.HOME / "grey.mp4"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=0x505050:s=1920x1080:r=60000/1001:d=8", "-c:v",
                    "h264_nvenc", str(src)], check=True)
    c = media.probe(src)
    found = [subtitles.Cue(1.0, 2.5, ("Good morning.",)), subtitles.Cue(2.58, 4.0, ("What a view, and", "nobody else here.")),
             subtitles.Cue(5.0, 6.2, ("Bye.",))]
    for w, h in ((1920, 1080), (1080, 1920)):
        out = base.HOME / f"said{w}.mp4"
        opts = render.RenderOptions(width=w, height=h, fade_in=0, fade_out=0, codec="h264", subtitles=found)
        render.render([render.Shot(c, 0, 7.5)], out, opts)
        low, rest = bright(out, w, h)
        assert abs(len(low) / (60000 / 1001) - 7.5) < 0.05 and rest.max() < 110, (len(low), rest.max())
        on = low > 200
        flips = [round(i * 1001 / 60000, 3) for i in np.flatnonzero(np.diff(on.astype(int))) + 1]
        assert np.allclose(flips, [1.0, 2.5, 2.58, 4.0, 5.0, 6.2], atol=0.02), flips
        assert not list(render.luts_dir().glob("said-*")), "the pictures are left behind"
        if os.environ.get("REELCUT_PICTURE"):
            subprocess.run([FFMPEG, "-v", "error", "-y", "-ss", "3.2", "-i", str(out), "-frames:v", "1",
                            os.environ["REELCUT_PICTURE"].replace(".png", f"-{w}.png")], check=True)
    # In HDR they are the white of paper, not the brightest there is.
    s = subtitles.stream(found, 3840, 2160, True, base.HOME / "hdr")
    x = np.asarray(Image.open(s.list.parent / "1.png"))
    assert x[..., :3].max() == 191 and x[..., 3].max() == 255 and s.y + x.shape[0] <= 2160 and x.shape[1] <= 3840


# ---------------------------------------------------------------------------------- the window
def test_the_window():
    clips = base.with_sound(base.make_clips())
    real = words.Writer, sound.SpeechFinder, words.ready, sound.speech, sound.clear_speech, QMessageBox.exec
    boxes = []
    words.Writer, sound.SpeechFinder, words.ready = tw.Stand, lambda: None, lambda: True
    sound.speech = sound.clear_speech = lambda clip, finder=None, cancel=None: tw.SAID if clip.audio else []
    QMessageBox.exec = lambda box: boxes.append(box.text()) or 0
    w = base.rapp.MainWindow()
    try:
        w.show()
        w._add_paths(clips)
        base.wait(lambda: len(w.clips) == 3, "the clips on the list")
        w.start_analysis()
        base.wait(lambda: w.pages.currentIndex() == 2 and w._copied and not w._running, "the review page")
        tab = w.said_tab
        w.sound_box.setCurrentIndex(w.sound_box.findData("speech"))
        assert not w._subtitles()
        tab.as_file.setChecked(True)
        assert not w._subtitles()                  # (not without the text)
        tab.on.setChecked(True)
        tab.in_picture.setChecked(True)
        assert w._subtitles() == ("file", "picture")
        steps = w.history.at
        w._undo()
        assert not tab.in_picture.isChecked() and "subtitles in the picture" in w.statusBar().currentMessage()
        w._redo()
        assert tab.in_picture.isChecked() and w.history.at == steps

        # The video is asked for at once: it waits for the words, and has them all.
        w.size_box.setCurrentIndex(1)
        w.make_video()
        base.wait(lambda: not w.is_busy("render") and boxes, "the video", 120)
        assert not base.problems and "The subtitles are in" in boxes[-1], (base.problems, boxes)
        video = max(w.analysis.folder.rglob("Reelcut*.mp4"), key=lambda f: f.stat().st_mtime)
        text = video.with_suffix(".srt").read_text(encoding="utf-8")
        cues = w._cues(w._video_shots(), render.RenderOptions(width=1920, height=1080, joins=w.edit.joins()), "speech")
        assert cues and text == subtitles.srt(cues) and re.match(r"1\n00:00:\d\d,\d{3} --> ", text), text
        saved = project.load(video)
        assert saved.subtitles == ("file", "picture")
        # A correction makes the Preview anew, with the new words.
        given = []
        render_ = render.render
        render.render = lambda shots, out, opts, **k: given.append(opts.subtitles) or render_(shots, out, opts, **k)
        try:
            rapp.MainWindow.make_preview = PREVIEW
            w.make_preview(autoplay=False)
            base.wait(lambda: given and not w.is_busy("preview"), "the Preview", 25)
            QInputDialog.getMultiLineText = staticmethod(lambda *a: ("Put right.", True))
            w.preview_wanted = True
            tab.in_video.setChecked(True)
            tab.correct.emit(tab.rows[0])
            base.wait(lambda: len(given) > 1 and not w.is_busy("preview"), "the new Preview", 25)
            assert not any("Put right." in c.lines for c in given[0]) and any("Put right." in " ".join(c.lines) for c in given[-1])
        finally:
            render.render = render_
            rapp.MainWindow.make_preview = lambda self, *a, **k: None
        # With the clips' sound off there is nothing to read, and it says why.
        w.sound_box.setCurrentIndex(w.sound_box.findData("off"))
        n = len(boxes)
        w.make_video()
        base.wait(lambda: not w.is_busy("render") and len(boxes) > n, "the silent video", 120)
        assert "sound is turned off" in boxes[-1], boxes[-1]
        # The timeline gets the file even if only the picture was ticked.
        w.sound_box.setCurrentIndex(w.sound_box.findData("speech"))
        tab.as_file.setChecked(False)
        n = len(boxes)
        w.make_timeline()
        base.wait(lambda: not w.is_busy("render") and len(boxes) > n, "the timeline", 60)
        assert ".srt" in boxes[-1] and list(w.analysis.folder.rglob("*(Premiere).srt")), boxes[-1]
        if os.environ.get("REELCUT_PICTURE"):
            w.resize(1600, 1000)
            w.option_tabs.setCurrentIndex([w.option_tabs.tabText(i) for i in range(w.option_tabs.count())].index("Speech"))
            base.qapp.processEvents()
            w.grab().save(os.environ["REELCUT_PICTURE"])
        # Reopened, it has its subtitles again.
        tab.in_picture.setChecked(False)
        w.open_edit(video)
        base.wait(lambda: w.reopened and w.edit is not None and w._subtitles(), "the reopened edit", 25)
        assert w._subtitles() == ("file", "picture")
    finally:
        w.close()
        words.Writer, sound.SpeechFinder, words.ready, sound.speech, sound.clear_speech, QMessageBox.exec = real


if __name__ == "__main__":
    try:
        for name, t in list(globals().items()):
            if name.startswith("test_") and callable(t) and (not sys.argv[1:] or name in sys.argv[1:]):
                t()
                print("ok ", name, flush=True)
        print("All tests passed")
    finally:
        shutil.rmtree(base.HOME, ignore_errors=True)
        shutil.rmtree(HOME, ignore_errors=True)
