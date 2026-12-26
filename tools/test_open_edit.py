"""Tests that the edit that is open is never lost: closing Reelcut, an update or a crash, and the first
page offers to carry on with it. With the real window, small made-up clips and a stand-in for the AI,
in a throw-away folder.

    python tools/test_open_edit.py
"""
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="reelcut-open-edit-"))
os.environ["REELCUT_HOME"] = str(HOME / "data")            # never the user's own Reelcut folder
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QSettings, QTime  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from reelcut import ai, music, paths, pipeline, project, proxies  # noqa: E402
from reelcut import app as rapp  # noqa: E402

qapp = QApplication(sys.argv[:1])
rapp.dark(qapp)
rapp.QSettings = lambda *a: QSettings(str(HOME / "settings.ini"), QSettings.Format.IniFormat)


@atexit.register
def tidy_up():
    """Also for a file that only borrows from this one. The settings are written first: Qt does it when Python ends, and
    that would make the folder again."""
    QSettings(str(HOME / "settings.ini"), QSettings.Format.IniFormat).sync()
    shutil.rmtree(HOME, ignore_errors=True)


rapp.MainWindow.make_preview = lambda self, *a, **k: None       # (not needed here)
problems, boxes = [], []
rapp.MainWindow.problem = lambda self, msg, *a: problems.append(msg)
QMessageBox.information = staticmethod(lambda *a, **k: boxes.append(a[2]))


def answer(self, model, images, text, timeout=300, schema=None, system=None):
    """A stand-in for the AI: everything is good, and no two moments show the same thing."""
    if schema is ai.SAME_SCHEMA:
        return {"message": {"content": json.dumps({"first": "a", "second": "b", "same": False})}}
    return {"message": {"content": json.dumps({"interest": 8, "description": "a made-up picture", "problems": []})}}


ai.OllamaServer.start = ai.OllamaServer.stop = lambda self: None
ai.OllamaServer.chat = answer
ai.OllamaServer.installed = lambda self: ["qwen3-vl:4b-instruct"]
pipeline.ai.choose_model = lambda *a, **k: ai.ModelChoice("qwen3-vl:4b-instruct", 1.0)


def make_clips() -> list[Path]:
    """Three short clips with plenty in the picture, drifting slowly: calm shots, sharp all the way."""
    out, busy = [], []
    (HOME / "clips").mkdir()
    for n in range(3):
        f = HOME / "clips" / f"clip{n + 1}.mp4"
        busy.append(subprocess.Popen(
            [str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "lavfi", "-i",
             f"mandelbrot=s=1600x900:r=1:start_scale=0.0{n + 1}:end_scale=0.0{n + 1}:maxiter=300", "-an",
             "-vf", f"loop=-1:1,fps=30,crop=1280:720:x='n/6':y='n/9',trim=duration=20,setpts=PTS-STARTPTS",
             "-frames:v", "600", "-pix_fmt", "yuv420p", "-c:v", "h264_nvenc", "-g", "15", str(f)]))
        out.append(f)
    assert not any(p.wait(60) for p in busy)
    # Dated by hand, two of them alike, as if two cameras were started at once. (Windows counts the time in steps: by
    # themselves they were only alike now and then, and a test that couldn't do with that failed once in a while.)
    now = time.time()
    for f, later in zip(out, (0, 0, 0.3)):
        os.utime(f, (now + later,) * 2)
    return out


def with_sound(clips: list[Path]) -> list[Path]:
    """The first two made-up clips get a tone for sound; the third stays silent, like a drone's."""
    for f in clips[:2]:
        tmp = f.with_name("new.mp4")
        subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-i", str(f), "-f", "lavfi", "-i",
                        "sine=f=300:d=20", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(tmp)], check=True)
        tmp.replace(f)
    return clips


def wait(cond, what: str, seconds: float = 90):
    t = time.time()
    while not cond():
        qapp.processEvents()
        time.sleep(0.005)
        assert not problems, problems
        assert time.time() - t < seconds, f"waiting for {what}"
    for _ in range(10):
        qapp.processEvents()


def window() -> rapp.MainWindow:
    w = rapp.MainWindow()
    w.resize(1500, 950)
    w.show()
    assert w.keep_timer.isActive() and w.keep_timer.interval() <= 5000
    w.keep_timer.setInterval(300)              # (the test needn't wait as long)
    qapp.processEvents()                       # (the clips of last time are added right after the start)
    wait(lambda: w.go_btn.isEnabled(), "the clips on the list")
    return w


def quiet(w):
    return not any(w.is_busy(x) for x in ("analysis", "repick", "proxies", "light", "open-edit"))


def state(w) -> tuple:
    e = w.edit
    return ([(s.clip.path.name, round(s.start, 3), round(s.end, 3), s.enabled, s.locked, s.exposure, s.speed)
             for s in e.shots], round(e.total(), 2), w._target_seconds(), w.title_edit.text(), w.style, e.order)


def crash(w):
    """The window is gone without closing: nothing of closeEvent runs."""
    w.keep_timer.stop()
    for j in list(w._running):
        j.cancel()
        j.wait(20000)
    w.hide()


def main():
    clips = make_clips()
    file = project.open_edit_file()

    # 1. A fresh start: nothing to carry on with.
    w = window()
    assert not w.last_row.isVisible() and not file.exists()
    w._add_paths(clips)
    wait(lambda: len(w.clips) == 3 and w.go_btn.isEnabled(), "the clips")
    w.start_analysis()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w), "the first edit", 240)
    assert len(w.edit.active()) >= 3, [r.skipped for r in w.analysis.results]
    print("ok   a new edit:", len(w.edit.active()), "shots")

    # 2. It is saved by itself, soon after a change; not again and again when nothing changes.
    wait(file.exists, "the open edit being saved", 8)
    was = file.stat().st_mtime_ns
    s = w.edit.active()[1]
    w.selected = s
    w._trimmed(s.start + 0.5, s.end - 0.7)
    w.edit.active()[2].exposure = 0.4
    w.title_edit.setText("A title")
    w.target_box.setTime(QTime(0, 0, 14))
    w.len_target.setChecked(True)
    wait(lambda: w.target_box.settled and quiet(w), "the new length")
    wait(lambda: file.stat().st_mtime_ns != was, "the change being saved", 8)
    wait(lambda: w._kept == w._edit_now(), "everything being saved", 8)
    was = file.stat().st_mtime_ns
    t = time.time()
    wait(lambda: time.time() - t > 1.5, "a while")
    assert file.stat().st_mtime_ns == was, "saved again though nothing changed"
    print("ok   saved by itself after a change, and only then")

    # 3. Reelcut crashes. The next start offers the edit, and it comes back as it was.
    before = state(w)
    crash(w)
    w = window()
    n = sum(x[3] for x in before[0])
    text = w.last_label.text()
    assert w.last_row.isVisible() and f"{n} shots from 3 clips, 0:14 long" in text and "today at" in text, text
    w.grab().save(str(HOME / "first-page.png"))
    last_dir = w.settings.value("last_dir", "")
    w.last_btn.click()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w), "the edit coming back")
    assert state(w) == before, (state(w), before)
    assert "Your last edit" in w.folder_label.text() and not w.reopen_note, w.folder_label.text()
    assert w.settings.value("last_dir", "") == last_dir              # (not Reelcut's own folder)
    print("ok   after a crash the edit comes back as it was")

    # 4. A change just before closing is kept too.
    others = [(s.start, s.end) for s in w.edit.active()[1:]]
    w._toggle_shot(w.edit.active()[0])
    before = state(w)
    assert [(s.start, s.end) for s in w.edit.active()] == others       # (the others stay, and the length follows)
    assert before[1] < 13 and before[2] == round(w.edit.total()), before
    assert w.close()
    w = window()
    w.last_btn.click()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w), "the edit coming back")
    assert state(w) == before, (state(w), before)
    print("ok   closing right after a change keeps the change")

    # 5. "Change the clips" and back: the same edit, not a new one.
    e = w.edit
    w._back()
    assert w.pages.currentIndex() == 0 and w.last_row.isVisible() and w.last_btn.text() == "Back to it", w.last_label.text()
    w.last_btn.click()
    assert w.pages.currentIndex() == 2 and w.edit is e
    assert w.close()
    print("ok   from the first page back to the edit")

    # 6. A clip can't be found (its disk is off): what was saved stays whole until something is changed.
    whole = file.read_text(encoding="utf-8")
    away = clips[1].with_name("away.mp4")
    clips[1].rename(away)
    w = window()
    w.last_btn.click()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w), "the edit coming back")
    assert "clip2.mp4" in w.reopen_note, w.reopen_note
    assert {s.clip.path.name for s in w.edit.shots} == {"clip1.mp4", "clip3.mp4"}
    assert w.close()
    assert file.read_text(encoding="utf-8") == whole
    away.rename(clips[1])
    print("ok   with a clip missing, the saved edit stays whole")

    # 7. A broken file is not offered, and older days are told by their date.
    file.write_text("{", encoding="utf-8")
    w = window()
    assert not w.last_row.isVisible()
    assert w.close()
    now = datetime.now().replace(hour=9, minute=5)
    assert rapp._day(now) == "today at 9:05" and rapp._day(now - timedelta(days=1)) == "yesterday at 9:05"
    assert rapp._day(datetime(2024, 3, 7, 21, 44)) == "7 March 2024 at 21:44"
    print("ok   a broken file is not offered")
    assert not problems and not boxes, (problems, boxes)
    stopped(clips)
    earlier_ones(clips)
    a_drive_that_is_off(clips)
    songs(clips)


def new_edit(w, clips):
    w._add_paths(clips)
    wait(lambda: len(w.clips) == len(clips) and w.go_btn.isEnabled(), "the clips")
    w._ask = lambda *a: "afresh"                                     # (what to do about the edit of last time)
    w.start_analysis()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w), "the edit", 240)


def stopped(clips):
    """"Stop" goes back to the edit that is open, and what was still missing for its clips is done after all."""
    w = window()
    new_edit(w, clips)
    w._toggle_shot(w.edit.active()[0])
    e, last = w.edit, next(c for c in w.analysis.clips if c.path == clips[2])
    w._back()
    proxies.proxy_path(last).unlink()                                # (as if it hadn't been made yet)
    w._remove_clips([str(clips[2])])
    w.interests.setPlainText("boats")                                # (so the AI looks at the clips again)
    asked, go_on = threading.Event(), threading.Event()

    def slow(self, *a, **k):
        asked.set()
        go_on.wait(20)
        return answer(self, *a, **k)
    ai.OllamaServer.chat = slow
    w._ask = lambda *a: "keep"                                       # (see test_more_clips.py)
    try:
        w.start_analysis()
        wait(asked.is_set, "the AI being asked", 60)
        assert w.pages.currentIndex() == 1
        w.stop_analysis()
        assert w.pages.currentIndex() == 2 and w.edit is e
        go_on.set()
        wait(lambda: quiet(w) and proxies.ready(last), "the copy of the edit's own clip", 30)
        wait(lambda: not w._running, "the end of the work", 30)
    finally:
        ai.OllamaServer.chat = answer
    assert w.pages.currentIndex() == 2 and w.edit is e and not w.edit.shots[0].enabled
    assert w.light_progress is None and w.motion_progress is None
    print("ok   “Stop” goes back to the edit that is open")

    # A square video in 4K is one in 4K when it is opened again.
    w.shape_box.setCurrentIndex(w.shape_box.findData("square"))
    w.size_box.setCurrentIndex(0)
    assert w._video_size() == (2160, 2160)
    assert w.close()
    w = window()
    w.last_btn.click()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w), "the edit coming back")
    assert w._video_size() == (2160, 2160), w._video_size()
    assert w.close()
    print("ok   a square 4K video stays one")


def earlier_ones(clips):
    """Another video is begun: the edit one was in stays among the earlier ones, and one can go on with it."""
    file = project.open_edit_file()
    file.unlink()
    w = window()
    assert not w.last_row.isVisible()

    def begin(paths):
        w._back()
        w._remove_clips(list(w.clips))
        w._add_paths(paths)
        wait(lambda: len(w.clips) == len(paths) and w.go_btn.isEnabled(), "the clips")
        old = w.edit
        w.start_analysis()                                           # (with none of its clips, there is nothing to ask)
        wait(lambda: w.edit is not None and w.edit is not old and w.pages.currentIndex() == 2 and quiet(w), "the edit", 240)

    def saved():
        wait(lambda: w._kept == w._edit_now() and project.about(file)["work"] == w._work, "the edit being saved", 8)

    def ask(*a):
        raise AssertionError(a)
    w._ask = ask
    begin(clips[:2])
    assert not w.earlier_btn.isVisible()
    w._toggle_shot(w.edit.active()[0])
    w.title_edit.setText("The first one")
    w._set_grade(rapp.looks.Grade(contrast=0.2), show=True)
    first = state(w)
    begin(clips[2:])
    # Another video: the text and the colours of the one before aren't for it. (Undo brings all of it back.)
    assert not w.title_edit.text() and w.grade == rapp.looks.Grade() and w.edit.active()
    w._undo()
    assert state(w) == first and w.title_edit.text() == "The first one"
    assert w.grade == w.edit.grade == rapp.looks.Grade(contrast=0.2)
    saved()
    assert not project.earlier()
    w._redo()
    assert not w.title_edit.text() and len(w.analysis.clips) == 1
    saved()
    w._back()
    menu = w._earlier_edits()
    assert w.earlier_btn.isVisible() and w.last_row.isVisible() and "from 1 clip," in w.last_label.text(), w.last_label.text()
    n = sum(x[3] for x in first[0])
    text = [a.text() for a in menu.actions()]
    assert len(text) == 1 and text[0].startswith(f"clips  ·  “The first one”  ·  {n} shot") and "from 2 clips" in text[0] \
        and "today at" in text[0], text
    assert "Christmas" not in w.last_label.text()
    w.title_edit.setText("Christmas <2026>")
    w._show_last()
    assert "clips  ·  “Christmas &lt;2026&gt;”" in w.last_label.text() and "changed" not in w.last_label.text()
    w.title_edit.setText("")
    menu.actions()[0].trigger()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w) and state(w) == first, "the earlier edit", 60)
    assert "Your last edit" in w.folder_label.text() and {c.path for c in w.clips.values()} == set(clips[:2])
    assert not project.earlier() and project.about(file)["clips"] == 2     # (nothing was changed in the other one)
    # ... and there and back again, each as it was left.
    w._toggle_shot(w.edit.shots[0])
    first = state(w)
    begin(clips[2:])
    w._by_hand(w.edit.active()[0], lambda: setattr(w.edit.active()[0], "exposure", 0.5))
    second = state(w)
    for want in (first, second, first):
        w._back()
        acts = w._earlier_edits().actions()
        assert len(acts) == 1, [a.text() for a in acts]
        acts[0].trigger()
        wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w) and state(w) == want, "the other edit", 60)
    # The one that is open is the last one after a restart, though nothing was changed in it.
    assert w.close()
    w = window()
    assert "from 2 clips" in w.last_label.text() and "clips  ·  “The first one”  ·  changed today at" in w.last_label.text()
    assert w.earlier_btn.isVisible()
    w.last_btn.click()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w), "the edit coming back")
    assert state(w) == first
    # One of its clips can't be found (its disk is off): one goes on with the rest, and the whole edit stays as well.
    assert w.close()
    clips[1].rename(clips[1].with_name("away.mp4"))
    was = project.about(file)["work"]
    w = window()
    w.last_btn.click()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w), "the edit coming back")
    assert "clip2.mp4" in w.reopen_note and project.about(file)["work"] == was and len(project.earlier()) == 1
    # (As long as nothing is changed, the whole one is the last one still, and can be opened from the page.)
    w._back()
    text = [a.text() for a in w._earlier_edits().actions()]
    assert sorted("from 2 clips" in x for x in text) == [False, True] and "from 1 clip," in w.last_label.text(), text
    w.pages.setCurrentIndex(2)
    s = w.edit.active()[0]
    w._by_hand(s, lambda: setattr(s, "exposure", 0.3))
    saved()
    assert project.about(file)["clips"] == 1 and sorted(a["clips"] for a in project.earlier()) == [1, 2]
    clips[1].with_name("away.mp4").rename(clips[1])
    w._back()
    next(a for a in w._earlier_edits().actions() if "from 2 clips" in a.text()).trigger()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w) and state(w) == first, "the whole edit", 60)
    # All of its clips are gone: it says so, and it is still there afterwards.
    w._back()
    clips[2].rename(clips[2].with_name("away.mp4"))
    there = [[Path(x) for x in a["paths"]] for a in project.earlier()]
    assert sorted(there) == [[clips[0]], [clips[2]]], there
    w._earlier_edits().actions()[there.index([clips[2]])].trigger()
    wait(lambda: boxes, "the message")
    assert "None of the clips" in boxes.pop() and len(project.earlier()) == 2 and w.edit is not None and state(w) == first
    clips[2].with_name("away.mp4").rename(clips[2])
    # An edit that is saved next to a video is a new one: the one it was made from isn't replaced by it. That one is
    # among the earlier ones at once, though it is the last one until something is changed.
    video = clips[0].with_name("made.mp4")
    project.save({**w._snapshot(video, []), "work": w._work}, project.edit_file(video))
    was, n = w._work, len(project.earlier())
    w.open_edit(project.edit_file(video))
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w) and w.reopened.startswith("Reopened"), "it")
    assert w._work != was and project.about(file)["work"] == was
    w._back()
    acts = w._earlier_edits().actions()
    assert w.earlier_btn.isVisible() and len(acts) == n + 1 and len(project.earlier()) == n
    next(a for a in acts if "from 2 clips" in a.text()).trigger()
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w) and w._work == was, "the last one")
    w.open_edit(project.edit_file(video))
    wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w) and w._work != was, "the video's again")
    w._toggle_shot(w.edit.active()[0])
    saved()
    assert was in {a["work"] for a in project.earlier()} and len(project.earlier()) == n + 1
    assert w.close() and not boxes
    shutil.rmtree(project.earlier_dir())
    project.edit_file(video).unlink()
    print("ok   the edits one was in before are kept, and one can go on with them")


def a_drive_that_is_off(clips):
    """The clips and the song of last time were on a network drive that isn't connected now, which takes its time to say
    so: the window goes on meanwhile."""
    settings = rapp.QSettings()
    settings.setValue("clips", ["Z:/gone/a.mp4", "Z:/gone/b.mp4", "Z:/other/c.mp4", str(clips[0])])
    settings.setValue("music", "Z:/gone/song.mp3")
    settings.sync()
    real, asked = {n: getattr(Path, n) for n in ("exists", "is_dir", "is_file")}, []

    def slow(answer):
        def ask(self, *a, **k):
            if self.drive == "Z:":
                assert threading.current_thread() is not threading.main_thread(), f"the window itself asks for {self}"
                asked.append(str(self))
                time.sleep(0.7)
                return False
            return answer(self, *a, **k)
        return ask
    for n, answer in real.items():
        setattr(Path, n, slow(answer))
    try:
        w = window()
        wait(lambda: len(w.clips) == 1 and not w._adding, "the only clip that is there")
        assert asked == ["Z:\\"], asked                              # (the drive was asked, and only once)
        w._ask = lambda *a: "afresh"
        w.start_analysis()
        wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and quiet(w), "the edit", 60)
        wait(lambda: not w.is_busy("music"), "the song that isn't there")
        assert w.song is None and "Reading" not in w.music_label.text(), w.music_label.text()
        # (... and once more when the space of clips not used for long is tidied up, after 3 seconds.)
        wait(lambda: asked.count("Z:\\") == 2 and not w.is_busy("tidy"), "the tidying", 10)
        assert sorted(asked) == ["Z:\\", "Z:\\", "Z:\\gone\\song.mp3"], asked
        assert w.close()
    finally:
        for n, answer in real.items():
            setattr(Path, n, answer)
    settings.setValue("music", "")
    settings.sync()
    print("ok   clips and a song on a network drive that is off don't hold up the window")


def songs(clips):
    """Two songs chosen quickly one after the other: the second one is used, however long the first takes to read."""
    files = [HOME / f"song {n}.wav" for n in "ab"]
    for n, f in enumerate(files):
        subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"sine=f={300 + 100 * n}:d=20", str(f)], check=True)
    broken = HOME / "not a song.mp3"
    broken.write_text("nothing to hear", encoding="utf-8")
    # One clip on the list comes back from the settings as plain text; a Preview of last time that another program has
    # open can't be deleted. Neither keeps Reelcut from starting.
    settings = rapp.QSettings()
    settings.setValue("clips", str(clips[0]))
    settings.sync()
    left = paths.cache_dir() / "preview" / "preview-1.mp4"
    left.parent.mkdir(parents=True, exist_ok=True)
    with open(left, "wb"):
        w = window()
        wait(lambda: len(w.clips) == 1, "the only clip")
        assert left.exists()
    new_edit(w, clips[:1])
    real, go_on = music.load, threading.Event()

    def load(path, *a, **k):
        if path == files[0]:
            go_on.wait(20)
        return real(path, *a, **k)
    music.load = load
    try:
        w._load_song(files[0])
        w._load_song(files[1])
        wait(lambda: w.song is not None, "the second song", 20)
        go_on.set()
        wait(lambda: not w._running, "the first one, too late", 20)
    finally:
        music.load = real
    assert w.song.path == files[1] and "song b" in w.music_label.text(), w.music_label.text()
    # One that can't be read: the song there is stays, and is still named.
    w._load_song(broken)
    t = time.time()
    while not problems and time.time() - t < 20:
        qapp.processEvents()
        time.sleep(0.005)
    assert len(problems) == 1 and "not a song" in problems[0], problems
    assert w.song.path == files[1] and "song b" in w.music_label.text(), w.music_label.text()
    problems.clear()
    print("ok   the song chosen last is the one used")

    # A song that is longer than the footage: that is said, and the music fades out at the end of the video. So it is in
    # the edit opened again as well, also once an option was changed in it.
    long = HOME / "a long song.wav"
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-stream_loop", "4", "-i", str(files[1]), "-c", "copy",
                    str(long)], check=True)
    w._load_song(long)
    wait(lambda: w.song.path == long and quiet(w), "the long song", 20)
    w.len_song.setChecked(True)

    def short_of(song, pinned=""):
        told = w.length_info.text()
        assert "not enough good footage for 1:40" in told and f"will be {rapp.mmss(w.edit.total())}" in told, (song, pinned, told)
        assert w._music_options()["music_fade_out"] == 3.0 and w.end_fade.isEnabled() and w.end_cut.isEnabled()
    short_of("chosen")
    w.end_cut.click()                                   # (how it ends can be chosen here too)
    assert w._music_options()["music_fade_out"] == 0.15
    w.end_fade.click()
    s = w.edit.active()[0]
    w._by_hand(s, lambda: setattr(s, "exposure", 0.3))  # (something to come back to)
    for pinned in (False, True):
        if pinned:
            w.target_box.setTime(QTime(0, 1, 40))
            w.len_target.setChecked(True)
            wait(lambda: w.target_box.settled and quiet(w), "the length")
            w.pin_box.setChecked(True)
        assert w.close()
        w = window()
        w.last_btn.click()
        wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and w.song is not None and quiet(w), "the edit coming back")
        short_of("opened again", pinned)
        shots = [(s.start, s.end) for s in w.edit.active()]
        w.steady_box.click()
        w.slow_box.click()
        wait(lambda: quiet(w), "the options")
        assert w.edit.held and [(s.start, s.end) for s in w.edit.active()] == shots
        short_of("after a change", pinned)
        assert not pinned or w._target_seconds() == 100 and w.edit.pinned
    # One that the video can be just as long as: it plays to its own end.
    short = HOME / "a short song.wav"
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-i", str(files[1]), "-t", "5", "-c", "copy", str(short)],
                   check=True)
    w._load_song(short)
    wait(lambda: w.song.path == short and quiet(w), "the short song", 20)
    w.len_song.setChecked(True)
    assert abs(w.edit.total() - 5) < 0.05 and w._music_options()["music_fade_out"] == 0 and not w.end_fade.isEnabled(), w.edit.total()
    assert w.close()
    print("ok   a song longer than the footage is still told of when the edit is opened again")


if __name__ == "__main__":
    try:
        main()
        print("All checks passed")
        if len(sys.argv) > 1:
            shutil.copy(HOME / "first-page.png", sys.argv[1])
    finally:
        shutil.rmtree(HOME, ignore_errors=True)
