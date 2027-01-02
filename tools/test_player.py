"""Tests for the player, the row of shots, the yellow bars and the length box in the window: no clips or
AI needed (it makes a small clip).

    python tools/test_player.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(tempfile.mkdtemp(prefix="reelcut-player-test-"))
os.environ["REELCUT_HOME"] = str(HOME)                     # never the user's own Reelcut folder
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from PySide6.QtCore import QEvent, QPointF, QSettings, Qt, QTime  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtMultimedia import QMediaPlayer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from reelcut import app as rapp  # noqa: E402
from reelcut import paths, widgets  # noqa: E402
from test_edit import make  # noqa: E402  (a made-up edit)

qapp = QApplication(sys.argv[:1])
CLIP = HOME / "clip.mp4"
State = QMediaPlayer.PlaybackState


def make_clip():
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=6",
                    "-c:v", "mpeg4", "-y", str(CLIP)], check=True)


def wait(cond, seconds: float) -> bool:
    t = time.time()
    while time.time() - t < seconds:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    return False


def new_player():
    p = widgets.Player()
    p.show()
    p.places, p.pictures = [], []
    p.media.positionChanged.connect(lambda ms: p.places.append(ms / 1000))
    p.video.item.videoSink().videoFrameChanged.connect(
        lambda f: p.pictures.append(f.startTime() / 1e6 if f.isValid() else None))
    return p


def test_a_shot_plays_once_and_stops():
    p = new_player()
    # In the middle of the clip; at its very beginning; up to its very end, and past it.
    for a, b in ((2.0, 3.0), (0.0, 0.8), (5.0, 6.0), (4.8, 6.3)):
        p.places.clear(), p.pictures.clear()
        p.show_shot(CLIP, a, b, "a shot")
        assert wait(lambda: p._finished, 6), (a, b, p.places[-3:])
        wait(lambda: False, 0.8)                                       # would it start again?
        went_back = [y for x, y in zip(p.places, p.places[1:]) if y < x - 0.4 and x > a]
        assert p.media.playbackState() == State.PausedState and not went_back, (a, b, went_back)
        end = min(b, 6.0)
        assert p.pictures[-1] is not None and end - 0.3 < p.pictures[-1] < end + 0.12, (a, b, p.pictures[-3:])
        assert p.slider.value() == p.slider.maximum()
        # Play starts it again from its beginning, also only once.
        p.pictures.clear()
        p.toggle()
        assert wait(lambda: len(p.pictures) > 6, 4), (a, b)
        first = [x for x in p.pictures if x is not None and x < end - 0.35]
        assert first and min(first) < a + 0.25, (a, b, p.pictures[:5])
        assert wait(lambda: p._finished, 6) and wait(lambda: p.media.playbackState() == State.PausedState, 1), (a, b)
    p.media.stop()


def test_a_preview_with_sound_stops_at_its_end():
    """Qt's player hangs at the very end of a file with sound (6.12.1): if it does, this ends the test run."""
    import faulthandler
    whole = HOME / "with sound.mp4"
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-i", str(CLIP), "-f", "lavfi", "-i",
                    "sine=frequency=300:duration=6", "-c:v", "copy", "-c:a", "aac", "-y", str(whole)], check=True)
    faulthandler.dump_traceback_later(60, exit=True)
    p = new_player()
    p.audio.setVolume(0.0)
    p.show_preview(whole, [0.0, 3.0], at=4.0)
    assert wait(lambda: p._finished, 6), p.places[-3:]
    wait(lambda: False, 1.0)
    assert p.media.playbackState() == State.PausedState and p.slider.value() == p.slider.maximum()
    assert p.pictures[-1] is not None and p.pictures[-1] > 5.6, p.pictures[-3:]
    # Play: from the beginning. Back to the beginning from close to the end: it plays on.
    p.places.clear()
    p.toggle()
    assert wait(lambda: p.media.isPlaying() and p.places and 0.3 < p.places[-1] < 2, 4), p.places[-3:]
    p.seek(5.3)
    assert wait(lambda: p.places[-1] > 5.35, 3)
    p.seek(0.0)
    assert wait(lambda: 0.6 < p.places[-1] < 2, 3) and p.media.isPlaying() and not p._finished, p.places[-3:]
    # Should a report be missed at the end, it begins again by itself: that counts as the end as well.
    p.seek(3.0)
    wait(lambda: False, 1.2)
    p._was = 5900
    p._position(40)
    wait(lambda: False, 0.5)
    assert p._finished and p.media.playbackState() == State.PausedState and p.pictures[-1] > 5.6, p.pictures[-3:]
    p.release()
    faulthandler.cancel_dump_traceback_later()


def test_the_next_shot_plays_after_one_has_ended():
    p = new_player()
    p.show_shot(CLIP, 1.0, 1.6, "one")
    assert wait(lambda: p._finished, 6)
    p.show_shot(CLIP, 3.0, 5.5, "two")
    p.places.clear()
    assert wait(lambda: any(3.3 < x < 5 for x in p.places), 6) and not p._finished, p.places[-5:]
    p.media.stop()


def last(p) -> float:
    """The picture showing now: its time in the clip."""
    return next((x for x in reversed(p.pictures) if x is not None), -9.0)


def test_a_still_shows_one_picture_and_waits():
    p = new_player()
    frame = 1 / 30
    for a, b, at in ((2.0, 3.0, 2.0), (2.5, 3.0, 2.5), (2.5, 4.9, 4.88), (0.0, 4.9, 0.0), (4.0, 6.0, 5.98)):
        p.show_still(CLIP, a, b, at, "a still")
        at = min(at, 5.95)                                          # (the file's last picture, never black)
        assert wait(lambda: at - frame - 0.001 < last(p) <= at + 0.001, 3), (at, p.pictures[-3:])
        assert p.media.playbackState() != State.PlayingState and p.caption.text() == "a still"
    shown = len(p.pictures)
    wait(lambda: False, 0.6)
    assert len(p.pictures) == shown and p.media.playbackState() != State.PlayingState       # nothing plays by itself
    # Pulled faster than the player can follow: some are left out, and it ends on the last one and stays
    # there. (An older picture, still waiting its turn, once came after it, in one pull out of ten.)
    for pull in range(30):
        p.pictures.clear()
        for k in range(12 + pull % 5):
            at = 0.5 + pull * 0.1 + k * 0.1
            p.show_still(CLIP, at, 6.0, at, "pulled")
            wait(lambda: False, (0.001, 0.004, 0.008, 0.012)[pull % 4])
        wait(lambda: False, 0.15)
        assert at - frame - 0.001 < last(p) <= at + 0.001, (pull, at, p.pictures[-4:])
    # Play then goes from the shot's start to its end.
    p.show_still(CLIP, 1.0, 2.0, 1.98, "the end")
    assert wait(lambda: abs(last(p) - 1.98) < frame + 0.001, 1) and p.slider.value() == 980
    p.pictures.clear()
    p.toggle()
    assert wait(lambda: p._finished, 6), p.pictures[-3:]
    seen = [x for x in p.pictures if x is not None and x < 1.9]
    assert len(seen) > 15 and 1 - frame - 0.001 < min(seen) < 1.1, seen[:4]
    # And a shot played after a still plays as always.
    p.show_still(CLIP, 1.0, 2.0, 1.0, "again")
    p.show_shot(CLIP, 3.0, 3.6, "another")
    assert wait(lambda: p._finished, 6) and abs(last(p) - 3.6) < 0.12, last(p)
    p.media.stop()


def mouse(widget, kind, x: float, y: float = 30, held: bool = True):
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    at = QPointF(x, y)
    QApplication.sendEvent(widget, QMouseEvent(kind, at, widget.mapToGlobal(at), none if kind == QEvent.Type.MouseMove else left,
                                               left if held else none, Qt.KeyboardModifier.NoModifier))


def test_a_slider_goes_back_and_can_be_put_at_nothing():
    rapp.dark(qapp)
    Kind = QEvent.Type
    for wide in range(120, 262, 3):                          # (with more steps than points the mouse jumped over 0)
        for start in (-50, 37):
            s = widgets.Slider()
            s.setRange(-100, 100)
            s.setTickPosition(widgets.QSlider.TickPosition.TicksBelow)
            s.resize(wide, 24)
            s.setValue(start)
            told = []
            s.valueChanged.connect(told.append)
            x = s._x(start) + (s.width() - s._x(100)) / 2    # (the middle of its handle)
            mouse(s, Kind.MouseButtonPress, x, 10)
            assert s.isSliderDown(), (wide, start)
            for to in range(0, wide):
                mouse(s, Kind.MouseMove, to, 10)
            assert 0 in told and told[-1] == s.value() == 100 and told[0] == -100, (wide, start, told[:3], told[-3:])
            assert len(set(told)) > min(200, wide - 40) * 0.8, (wide, len(set(told)))      # (and everywhere else as before)
            mouse(s, Kind.MouseButtonRelease, x, 10, held=False)
    # A double click on it, or on its name, puts it back; one that is off stays as it is.
    name = widgets.QLabel("Blacks of this shot:")
    s.named(name)
    asked = []
    s.put_back.connect(lambda: asked.append(1))
    for where in (s, name):
        s.setValue(-35)
        QTest.mouseDClick(where, Qt.MouseButton.LeftButton)
        assert s.value() == 0, where
    s.setValue(-35)
    QTest.mouseDClick(name, Qt.MouseButton.RightButton)
    s.setEnabled(False)
    QTest.mouseDClick(name, Qt.MouseButton.LeftButton)
    assert s.value() == -35 and len(asked) == 2
    other = widgets.Slider(None)                             # (one that goes back to what only the window knows)
    other.put_back.connect(lambda: asked.append(2))
    other.setValue(40)
    QTest.mouseDClick(other, Qt.MouseButton.LeftButton)
    assert other.value() == 40 and asked == [1, 1, 2]


def test_a_steadied_shot_moves_as_in_the_video():
    p = new_player()
    p.resize(900, 700)
    v, asked = p.video, []

    def how(t):
        asked.append(t)
        return 1.25, 0.1 if t > 2.5 else -0.03, 0.05
    p.show_shot(CLIP, 2.0, 3.0, "a shot")
    assert wait(lambda: len(p.pictures) > 3, 6) and v.item.transform().isIdentity()
    v.set_steadied(how)
    asked.clear()
    places = set()

    def seen():
        box = v.picture()                                    # where the picture is, and what of it lies there
        part = v.item.transform().inverted()[0].mapRect(box.translated(-box.topLeft() + v.item.boundingRect().topLeft()))
        left, top = (part.left() - v.item.boundingRect().left()) / box.width(), (part.top() - v.item.boundingRect().top()) / box.height()
        assert abs(part.width() / box.width() - 0.8) < 1e-6 and abs(top - 0.15) < 1e-6, part
        places.add(round(left, 6))
        return p._finished
    assert wait(seen, 6)
    assert places == {0.07, 0.2}, places                     # (the middle 80 %, a little to the left, then to the right)
    assert len(asked) > 10 and asked == sorted(asked) and 2.0 <= asked[0] and asked[-1] < 3.1, asked
    # Another file, or no steadying any more: as it is again. While that file opens the picture stays as it was.
    v.keep_picture()
    w, h = v.kept.pixmap().width(), v.kept.pixmap().height()
    assert (w, h) == (256, 144), (w, h)
    v.let_picture_go()
    v.set_steadied(None)
    assert v.item.transform().isIdentity()
    v.set_steadied(how)
    p.release()
    assert v._steadied is None and v.item.transform().isIdentity()


def test_the_bar_under_the_picture():
    """A click on it goes straight there; dragged, it shows each picture, and plays on when let go if it was playing."""
    Kind = QEvent.Type
    p = new_player()
    p.resize(800, 400)
    bar, frame = p.slider, 1 / 30
    told = []
    p.position.connect(told.append)
    p.shot_position.connect(told.append)

    def x(share):                                                   # (the handle goes from edge to edge)
        return next(x for x in range(bar.width()) if bar.value_at(x) >= share * bar.maximum())

    def click(share):
        mouse(bar, Kind.MouseButtonPress, x(share), 8)
        mouse(bar, Kind.MouseButtonRelease, x(share), 8, held=False)

    # The Preview, standing still: it goes there and stays so. Then the play button goes on from there.
    p.show_preview(CLIP, [0.0], play=False)
    assert wait(lambda: p.pictures and p.media.duration() > 0, 4)
    click(0.5)
    assert wait(lambda: abs(last(p) - 3.0) < 0.06, 2) and not p.media.isPlaying(), last(p)
    assert abs(p.place - 3.0) < 0.05 and abs(told[-1] - 3.0) < 0.05 and p.time.text().startswith("0:03"), (p.place, told[-1:])
    p.pictures.clear()
    p.toggle()
    assert wait(lambda: p.media.isPlaying() and last(p) > 3.3, 3) and min(p.pictures) > 2.9, p.pictures[:3]
    # Playing: it goes there and plays on.
    p.pictures.clear()
    click(0.2)
    assert wait(lambda: p.media.isPlaying() and 1.4 < last(p) < 2.4, 3), p.pictures[-3:]
    # Dragged while it plays: it stands still under the mouse, and plays on when it is let go.
    mouse(bar, Kind.MouseButtonPress, x(0.3), 8)
    for k in range(12):
        mouse(bar, Kind.MouseMove, x(0.3 + 0.03 * k), 8)
        wait(lambda: False, 0.02)
        assert not p.media.isPlaying() and abs(bar.value() / bar.maximum() - 0.3 - 0.03 * k) < 0.01
    assert wait(lambda: abs(last(p) - p.place) < frame + 0.01, 1), (last(p), p.place)
    p.pictures.clear()
    mouse(bar, Kind.MouseButtonRelease, x(0.63), 8, held=False)
    assert wait(lambda: p.media.isPlaying() and last(p) > 4.1, 3) and min(p.pictures) > 3.7, p.pictures[:3]
    # To its very end: the last picture stays (never black), and the play button begins again.
    mouse(bar, Kind.MouseButtonPress, x(0.9), 8)
    mouse(bar, Kind.MouseMove, bar.width() + 50, 8)
    mouse(bar, Kind.MouseButtonRelease, bar.width() + 50, 8, held=False)
    assert wait(lambda: last(p) > 5.85, 2) and not p.media.isPlaying() and bar.value() == bar.maximum(), last(p)
    wait(lambda: False, 0.4)
    assert last(p) > 5.85 and not p.media.isPlaying()
    p.toggle()
    assert wait(lambda: p.media.isPlaying() and 0.1 < last(p) < 1.5, 3), last(p)
    # The same for a shot, within it.
    p.show_shot(CLIP, 2.0, 4.0, "a shot")
    assert wait(lambda: last(p) > 2.2 and p.media.isPlaying(), 3)
    click(0.5)
    assert wait(lambda: p.media.isPlaying() and 3.05 < last(p) < 3.9, 3), last(p)
    assert wait(lambda: p._finished, 3) and wait(lambda: not p.media.isPlaying(), 1)
    click(0.25)                                                     # (it had played to its end: it stays where it is put)
    assert wait(lambda: abs(last(p) - 2.5) < 0.06, 2) and not p.media.isPlaying(), last(p)
    p.pictures.clear()
    p.toggle()
    assert wait(lambda: p._finished, 4) and min(p.pictures) > 2.4, p.pictures[:3]
    p.pictures.clear()                                              # ... and from the end, all of it again
    wait(lambda: not p.media.isPlaying(), 1)
    p.toggle()
    assert wait(lambda: last(p) > 2.3, 3) and min(x for x in p.pictures if x is not None and x < 3.5) < 2.1, p.pictures[:3]
    # The other mouse buttons do nothing.
    p.media.pause()
    was = bar.value()
    QTest.mouseClick(bar, Qt.MouseButton.RightButton, pos=QPointF(x(0.9), 8).toPoint())
    assert bar.value() == was
    p.media.stop()


def test_play_pressed_while_a_clip_opens():
    p = new_player()
    p.show_still(CLIP, 1.0, 4.0, 2.5, "a still", on=True)
    p.toggle()                                                      # (at once: its file isn't open yet)
    assert wait(lambda: last(p) > 2.8 and p.media.isPlaying(), 4), p.pictures[-3:]
    assert min(x for x in p.pictures if x is not None and x > 1) > 2.4, p.pictures[:4]
    p.media.stop()


def test_pulling_a_yellow_bar_tells_where_it_is():
    Kind = QEvent.Type
    shot = make(1).shots[0]
    shot.start, shot.end = 10.0, 16.0
    bar = widgets.ClipBar()
    bar.resize(900, 64)
    bar.set_shot(shot, [], 1.0, shot.clip.duration)
    pulled, let_go = [], []
    bar.pulled.connect(lambda *x: pulled.append(x))
    bar.changed.connect(lambda *x: let_go.append(x))

    def pull(x0: float, x1: float, then=lambda: None):
        pulled.clear(), let_go.clear()
        mouse(bar, Kind.MouseMove, x0, held=False)
        mouse(bar, Kind.MouseButtonPress, x0)
        for k in range(1, 11):
            mouse(bar, Kind.MouseMove, x0 + (x1 - x0) * k / 10)
        then()
        assert not let_go                                           # nothing is changed until it is let go
        mouse(bar, Kind.MouseButtonRelease, x1, held=False)

    pull(bar._x(10), bar._x(12.5))
    assert pulled[0] == ("start", 10.0, 16.0) and pulled[-1] == ("start", 12.5, 16.0) and let_go == [(12.5, 16.0)], (pulled, let_go)
    assert [x[1] for x in pulled] == sorted(x[1] for x in pulled)
    pull(bar._x(16), bar._x(14))
    assert pulled[0][0] == "end" and pulled[-1] == ("end", 12.5, 14.0) and let_go == [(12.5, 14.0)], (pulled, let_go)
    pull(bar._x(13.25), bar._x(15.25))                              # by the middle: all of it moves
    assert pulled[-1] == ("move", 14.5, 16.0) and let_go == [(14.5, 16.0)], (pulled, let_go)
    # Something else is updated while a bar is held: it stays under the mouse.
    shot.start, shot.end = 10.0, 16.0
    bar.set_shot(shot, [], 1.0, shot.clip.duration)
    pull(bar._x(10), bar._x(11), then=lambda: bar.set_shot(shot, [], 1.0, shot.clip.duration))
    assert let_go == [(11.0, 16.0)], let_go
    # A press without a pull shows the picture there, and changes nothing.
    pulled.clear(), let_go.clear()
    mouse(bar, Kind.MouseButtonPress, bar._x(16))
    mouse(bar, Kind.MouseButtonRelease, bar._x(16), held=False)
    assert pulled == [("end", 11.0, 16.0)] and not let_go, (pulled, let_go)
    # Reelcut recuts the shot while a bar is held but not moved: let go, the bar shows the shot as it is now.
    mouse(bar, Kind.MouseButtonPress, bar._x(16))
    shot.end = 15.0
    bar.set_shot(shot, [], 1.0, shot.clip.duration)
    assert bar.b == 16.0
    mouse(bar, Kind.MouseButtonRelease, bar._x(16), held=False)
    assert (bar.a, bar.b) == (shot.start, shot.end) and not let_go, (bar.a, bar.b, let_go)
    # Another shot comes up under the mouse: it isn't pulled along.
    other = make(1).shots[0]
    other.start, other.end = 20.0, 25.0
    mouse(bar, Kind.MouseButtonPress, bar._x(15))
    bar.set_shot(other, [], 1.0, other.clip.duration)
    mouse(bar, Kind.MouseMove, bar._x(12))
    mouse(bar, Kind.MouseButtonRelease, bar._x(12), held=False)
    assert (bar.a, bar.b) == (20.0, 25.0) and not let_go, (bar.a, bar.b, let_go)


def test_only_a_click_plays_a_shot():
    e = make(5)
    strip = widgets.ShotStrip()
    strip.resize(1000, strip.height())
    strip.set_shots(e.shots, {id(s): i + 1 for i, s in enumerate(e.shots)}, {})
    strip.show()
    chosen = []
    strip.chosen.connect(chosen.append)
    view = strip.viewport()
    for i in (0, 1, 2, 1):
        at = strip.visualItemRect(strip.item(i)).center()
        mouse(view, QEvent.Type.MouseMove, at.x(), at.y() + 20, held=False)
        wait(lambda: False, 0.5)
    assert not chosen and not hasattr(strip, "hovered")             # the mouse resting on a shot does nothing
    at = strip.visualItemRect(strip.item(2)).center()
    at.setY(at.y() + 20)
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=at)
    assert chosen == [e.shots[2]], chosen


def test_the_video_is_recut_only_when_the_length_is_typed():
    rapp.QSettings = lambda *a: QSettings(str(HOME / "settings.ini"), QSettings.Format.IniFormat)
    recuts = []
    rapp.MainWindow._target_edited = lambda self: recuts.append(self.target_box.time().toString("m:ss"))
    w = rapp.MainWindow()
    w.auto_update_box.setChecked(False)
    w.pages.setCurrentIndex(1)
    w.show()
    w.activateWindow()
    box, line = w.target_box, w.target_box.lineEdit()
    wait(lambda: False, 0.6)
    assert not recuts, recuts                                         # opening the window chooses nothing
    box.setTime(QTime(0, 1, 0))
    wait(lambda: False, 0.6)
    recuts.clear()

    box.setFocus()
    assert wait(box.hasFocus, 2)
    box.setSelectedSection(box.Section.MinuteSection)
    QTest.keyClicks(line, "12")
    wait(lambda: False, 0.7)                                          # slow typing: still nothing
    box.setSelectedSection(box.Section.SecondSection)
    QTest.keyClicks(line, "4")
    wait(lambda: False, 0.7)
    QTest.keyClicks(line, "5")
    wait(lambda: False, 0.7)
    assert not recuts and "Press Enter" in w.length_info.text(), (recuts, w.length_info.text())
    QTest.keyClick(line, Qt.Key.Key_Return)
    assert recuts == ["12:45"], recuts                                # at once, and once
    wait(lambda: False, 0.7)
    assert recuts == ["12:45"], recuts

    # Leaving the box counts as done too (clicking "Make the video", for example).
    recuts.clear()
    box.setSelectedSection(box.Section.SecondSection)
    QTest.keyClicks(line, "30")
    other = next(b for b in w.findChildren(QPushButton) if b.isVisible() and b.isEnabled())
    other.setFocus()
    assert wait(lambda: recuts == ["12:30"], 0.3), recuts

    # The arrows: one recut when they stop, not one for each press.
    recuts.clear()
    box.setFocus()
    box.setSelectedSection(box.Section.SecondSection)
    for _ in range(5):
        QTest.keyClick(box, Qt.Key.Key_Up)
        wait(lambda: False, 0.05)
    assert not recuts, recuts
    assert wait(lambda: recuts, 1.5) and recuts == ["12:35"], recuts

    # Typed, but the same as before: the hint goes, and nothing is cut again.
    recuts.clear()
    box.setSelectedSection(box.Section.SecondSection)
    QTest.keyClicks(line, "35")
    QTest.keyClick(line, Qt.Key.Key_Return)
    wait(lambda: False, 0.6)
    assert not recuts, recuts
    w.close()


if __name__ == "__main__":
    try:
        make_clip()
        tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
        for t in tests:
            t()
            print("ok ", t.__name__)
        print(f"All {len(tests)} tests passed")
    finally:
        for x in qapp.topLevelWidgets():
            for player in [x] * isinstance(x, widgets.Player) + x.findChildren(widgets.Player):
                player.release()                          # (Windows can't delete a clip that a player still holds)
        # (the settings now, or Qt writes them when Python ends, which makes the folder again)
        QSettings(str(HOME / "settings.ini"), QSettings.Format.IniFormat).sync()
        shutil.rmtree(HOME, ignore_errors=True)
