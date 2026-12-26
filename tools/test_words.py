"""Tests for writing down what is said: the rules first, then the Speech tab in the real window, with small
made-up clips and a stand-in for the speech AI, in a throw-away folder. With the folder of the real speech AI
in REELCUT_SPEECH_AI, that one is also asked to write down what Windows' own voice says.

    python tools/test_words.py
"""
import hashlib
import http.server
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_open_edit as base  # noqa: E402 - (first: it sets the throw-away folder)
from PySide6.QtWidgets import QInputDialog  # noqa: E402

from reelcut import media, paths, proxies, sound, space, words  # noqa: E402
from reelcut.words import Line, Word  # noqa: E402

REAL = os.environ.get("REELCUT_SPEECH_AI")
SAID = [(1.0, 4.0), (9.0, 12.0)]            # where the made-up clips have speech


def spoken(text: str, start: float, each: float = 0.4) -> list[Word]:
    return [Word(round(start + i * each, 3), round(start + i * each + 0.3, 3), t) for i, t in enumerate(text.split())]


# ---------------------------------------------------------------------------------- the rules
def test_lines_end_where_a_sentence_or_a_pause_does():
    got = words.lines(spoken("Good morning. This is Mr. Smith on the 20. day!", 0) + spoken("And then", 10) + spoken("more", 20))
    assert [x.text for x in got] == ["Good morning.", "This is Mr. Smith on the 20. day!", "And then", "more"]
    long = words.lines(spoken(" ".join(["word"] * 60), 0))
    assert len(long) > 2 and all(len(x.text) <= words.LONG for x in long)
    assert sum(len(x.words) for x in long) == 60


def test_parts_become_whole_words():
    m = "\u2581"
    got = words._whole_words([(0, .1, m + "Hel"), (.1, .2, "lo"), (.2, .3, ","), (.5, .6, m), (.6, .7, "Bob"), (.7, .8, ".")])
    assert [(w.start, w.end, w.text) for w in got] == [(0, .3, "Hello,"), (.5, .8, "Bob.")]


def test_stretches():
    # Sentences close together go in one piece, never much more than ABOUT seconds; nothing is given twice.
    said = [(i * 4.0, i * 4.0 + 3.0) for i in range(30)] + [(200.0, 201.0), (204.5, 300.0)]
    noise = np.random.default_rng(1).normal(0, 0.1, 310 * words.RATE).astype(np.float32)
    noise[int(240 * words.RATE):int(240.4 * words.RATE)] = 0            # (a breath)
    got = words.stretches(said, 310.0, noise)
    assert all(b - a <= words.LONGEST + 2 * words.AIR for a, b in got)
    assert all(a[1] <= b[0] + 1e-6 for a, b in zip(got, got[1:]))
    for a, b in said:
        assert abs(sum(max(0, min(b, y) - max(a, x)) for x, y in got) - (b - a)) < 1e-6
    assert any(240 <= b <= 240.4 for _, b in got), got
    assert words.stretches([(0.1, 0.9)], 1.0) == [(0.0, 1.0)] and words.stretches([], 5.0) == []


def test_corrections():
    line = Line(tuple(spoken("I have a weiner here", 5)))
    same = words.corrected(line, "I have a winner  here")
    assert same.fixed and same.text == "I have a winner here" and [w.start for w in same.words] == [w.start for w in line.words]
    more = words.corrected(line, "I have not seen a winner here today")
    assert more.start == line.start and abs(more.end - line.end) < 0.01 and len(more.words) == 8
    assert all(a.end <= b.start + 1e-6 for a, b in zip(more.words, more.words[1:]))
    assert words.corrected(line, " I have a weiner here ") is line


def test_the_line_of_a_moment():
    got = words.lines(spoken("One two.", 1) + spoken("Three four.", 5))
    assert words.at(got, 0.5) is None and words.at(got, 1.2) is got[0] and words.at(got, 2.4) is got[0]
    assert words.at(got, 4.0) is None and words.at(got, 5.5) is got[1] and words.at(None, 1) is None


def test_the_download_goes_on_where_it_stopped():
    data = {"a.bin": os.urandom(3 << 20), "b.bin": os.urandom(1000)}
    asked = []

    class Site(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            whole = data[self.path[1:]]
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            asked.append((self.path[1:], start))
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(whole) - start))
            self.end_headers()
            try:
                self.wfile.write(whole[start:])
            except OSError:
                pass

        def log_message(self, *a):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    old = words.SOURCE, words.FILES, words.SIZE
    try:
        words.SOURCE = f"http://127.0.0.1:{server.server_port}/"
        words.FILES = {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in data.items()}
        words.SIZE = sum(map(len, data.values()))
        seen = []
        try:
            words.download(lambda n, _: seen.append(n), lambda: len(seen) >= 1)
            raise AssertionError("not stopped")
        except media.Cancelled:
            pass
        assert not words.ready() and seen
        words.download(lambda n, _: seen.append(n))
        assert words.ready() and seen[-1] == words.SIZE and asked[-2] == ("a.bin", seen[0]) and seen == sorted(seen)
        assert all((words.model_dir() / k).read_bytes() == v for k, v in data.items())
        n = len(asked)
        words.download()
        assert len(asked) == n                      # nothing twice
        assert space.usage(None).speech == words.SIZE
        # A file that isn't what it should be is not used, nor kept.
        words.remove_model()
        assert not words.model_dir().exists()
        data["b.bin"] = os.urandom(1000)
        try:
            words.download()
            raise AssertionError("a wrong file was taken")
        except words.WordsError as ex:
            assert "expected" in str(ex)
        assert not words.ready() and not list(words.model_dir().glob("b*"))
        words.remove_model()
    finally:
        words.SOURCE, words.FILES, words.SIZE = old
        server.shutdown()


# ---------------------------------------------------------------------------------- the window
class Stand:
    """In place of the speech AI: every stretch gets the same eight words."""
    loaded = 0

    def __init__(self):
        Stand.loaded += 1

    def words(self, samples):
        t = words.AIR if len(samples) > 3 * words.RATE else 0
        return spoken("Look at that. There is nobody else here.", t, 0.35)


def with_sound(clips: list[Path]) -> list[Path]:
    """The first two made-up clips get a tone for sound; the third stays silent, like a drone's."""
    for f in clips[:2]:
        tmp = f.with_name("new.mp4")
        subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-i", str(f), "-f", "lavfi", "-i",
                        "sine=f=300:d=20", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(tmp)], check=True)
        tmp.replace(f)
    return clips


def rows(w):
    return [(round(r.at, 1), r.text, r.n) for r in w.said_tab.rows]


def test_the_window():
    clips = with_sound(base.make_clips())
    real = words.Writer, sound.SpeechFinder, words.ready, words.download, sound.speech
    downloads = []

    def fetch(progress, cancel):
        downloads.append(1)
        progress(words.SIZE // 2, words.SIZE)
        words.ready = lambda: True

    def speech(clip, finder=None, cancel=None):
        return SAID if clip.audio else []
    words.Writer, sound.SpeechFinder = Stand, lambda: None
    words.ready, words.download, sound.speech = (lambda: False), fetch, speech
    w = base.rapp.MainWindow()
    try:
        w.show()
        w._add_paths(clips)
        base.wait(lambda: len(w.clips) == 3, "the clips on the list")
        w.start_analysis()
        base.wait(lambda: w.pages.currentIndex() == 2 and w._copied and not w._running, "the review page")
        tab, e = w.said_tab, w.edit
        # Off to begin with: nothing is downloaded or shown, and it says what it would download.
        assert not tab.on.isChecked() and not downloads and not tab.body.isVisibleTo(w) and not w.player.said.isVisibleTo(w)
        assert "660 MB" in tab.note.text(), tab.note.text()
        w.option_tabs.setCurrentIndex([w.option_tabs.tabText(i) for i in range(w.option_tabs.count())].index("Speech"))
        steps = len(w.history.states)
        tab.on.setChecked(True)
        base.wait(lambda: not w.is_busy("words") and len(w.words) == 2, "the words")
        assert downloads == [1] and Stand.loaded == 1 and tab.bar.isHidden() and not tab.note.text(), tab.note.text()
        assert w.settings.value("write_words", type=bool) and len(w.history.states) == steps      # (no step for Undo)

        # In the video: just what is in the shots, at the video's times.
        said = [r for r in tab.rows]
        assert said and all(r.shot in e.active() for r in said)
        for r in said:
            st = e.starts()[e.active().index(r.shot)]
            first = r.line.heard(r.shot.start, r.shot.end)[0]
            assert abs(r.at - (st + max(0, first.start - r.shot.start) / r.shot.speed)) < 1e-6
            assert st - 0.01 <= r.at <= st + r.shot.length
        # In the clip: all of it, four lines (two sentences, twice).
        shot = next(s for s in e.active() if s.clip.audio)
        w._select(shot)
        tab.in_clip.setChecked(True)
        assert [t for _, t, _ in rows(w)] == ["Look at that.", "There is nobody else here."] * 2, rows(w)
        assert tab.where.text().startswith("Clip clip")
        # A silent clip, and none chosen.
        w._select(next(s for s in e.shots if not s.clip.audio))
        assert not tab.rows and "nothing is said" in tab.where.text()

        # Clicking a line plays it from its own place, with the words under the picture.
        w._select(shot)
        base.wait(lambda: proxies.ready(shot.clip), "the copy")
        for r in (tab.rows[0], tab.rows[2]):
            tab.chosen.emit(r)
            a, b = w.player.window_
            assert a <= r.line.start <= b and abs(w.player._from - max(a, r.line.start - (0.2 if r.shot else 0.3))) < 0.35
            seen = []
            w.player.shot_position.connect(seen.append)
            base.wait(lambda: seen and seen[-1] > r.line.start + 0.1, "the line playing", 20)
            w.player.shot_position.disconnect(seen.append)
            assert seen[0] >= a - 0.1 and w.player.said.text(), (seen[:3], a)
            if not r.shot:
                assert w.player.said.text() == r.text
        w.player.media.pause()
        # The words follow the Preview, too. (As if there were one.)
        w.player.mode, w._shown = "preview", base.rapp.Made(Path("none.mp4"), e.starts(), list(w._spans), [], None, "speech")
        tab.in_video.setChecked(True)
        r = tab.rows[-1]
        w._video_says(r.at + 0.05)
        assert w.player.said.text() == r.text.replace("… ", "").replace(" …", "") and tab.list.currentRow() == len(tab.rows) - 1
        w._video_says(1e-3 + e.starts()[next(i for i, s in enumerate(e.active()) if not s.clip.audio)])
        assert w.player.said.text() == ""
        w.player.mode, w._shown = "shot", None
        if os.environ.get("REELCUT_PICTURE"):
            w.resize(1600, 1000)
            w.player.said.setText(r.text)
            base.qapp.processEvents()
            w.grab().save(os.environ["REELCUT_PICTURE"])

        # A correction is shown, kept in the file, and used in the video as well.
        asked = []
        QInputDialog.getMultiLineText = staticmethod(lambda *a: asked.append(a) or ("There is somebody else here.", True))
        r = next(x for x in tab.rows if x.line.text.startswith("There"))
        tab.correct.emit(r)
        clip = next(c for c in w._listed if c.key == r.key)
        assert asked[0][3] == "There is nobody else here."
        assert any(x.fixed and x.text == "There is somebody else here." for x in words.known(clip))
        assert any("somebody" in x.text for x in tab.rows)
        QInputDialog.getMultiLineText = staticmethod(lambda *a: ("", True))         # and one taken away
        n = len(words.known(clip))
        tab.correct.emit(next(x for x in tab.rows if "somebody" in x.text))
        assert len(words.known(clip)) == n - 1 and not any("somebody" in x.text for x in tab.rows)

        # Leaving a shot out takes its lines out of the video's list; Undo brings them back.
        before = rows(w)
        gone = tab.rows[0].shot
        w._toggle_shot(gone)
        assert not any(x.shot is gone for x in tab.rows)
        w._undo()
        assert rows(w) == before
        # With the clips' sound off it says that nobody hears it.
        w.sound_box.setCurrentIndex(w.sound_box.findData("off"))
        assert "turned off" in tab.where.text()
        w.sound_box.setCurrentIndex(w.sound_box.findData("speech"))

        # Off and on again: nothing is done twice.
        tab.on.setChecked(False)
        assert not tab.rows and not w.player.said.isVisibleTo(w)
        tab.on.setChecked(True)
        assert rows(w) == before and downloads == [1] and Stand.loaded == 1

        # What goes wrong is said on the tab, without a box in the way.
        kept = dict(w.words)
        for c in w._listed:
            (paths.cache_dir() / c.key / words.CACHE_FILE).unlink()
        w.words.clear()

        def broken(*a):
            raise words.WordsError("The speech AI could not be downloaded: no connection.")
        words.ready, words.download = (lambda: False), broken
        w._write_words()
        base.wait(lambda: not w.is_busy("words") and w._words_note, "the message")
        assert "no connection" in tab.note.text() and not base.problems
        w.words.update(kept)
    finally:
        w.close()
        words.Writer, sound.SpeechFinder, words.ready, words.download, sound.speech = real


def test_the_real_speech_ai():
    if not REAL:
        print("    (left out: REELCUT_SPEECH_AI isn't set)")
        return
    wav = base.HOME / "voice.wav"
    text = "Good morning. Today we are walking to the lake, and the weather is beautiful."
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.SetOutputToWaveFile('{wav}'); $s.Speak('{text}'); $s.Dispose()"], check=True)
    old = words.model_dir
    words.model_dir = lambda: Path(REAL)
    try:
        assert words.ready()
        x = sound.decode(wav, rate=words.RATE, channels=1)[:, 0]
        writer = words.Writer(set())
        t = time.time()
        got = words.lines(writer.words(np.concatenate([np.zeros(words.RATE, np.float32), x])))
        print(f"    {[(round(g.start, 1), round(g.end, 1), g.text) for g in got]}, {len(x) / words.RATE / (time.time() - t):.0f} x real time")

        def plain(s):
            return "".join(c for c in s.lower() if c.isalnum() or c == " ").split()
        right = sum(a == b for a, b in zip(plain(" ".join(g.text for g in got)), plain(text)))
        assert right >= 0.85 * len(plain(text))
        assert 0.7 <= got[0].start <= 1.5 and got[-1].end <= len(x) / words.RATE + 1.1      # (times are right)
    finally:
        words.model_dir = old


if __name__ == "__main__":
    try:
        for name, t in list(globals().items()):
            if name.startswith("test_") and callable(t):
                t()
                print("ok ", name, flush=True)
        print("All tests passed")
    finally:
        shutil.rmtree(base.HOME, ignore_errors=True)
