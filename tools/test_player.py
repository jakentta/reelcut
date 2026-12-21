"""Tests for the player and the length box in the window: no clips or AI needed (it makes a small clip).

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
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QSettings, Qt, QTime  # noqa: E402
from PySide6.QtMultimedia import QMediaPlayer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from reelcut import app as rapp  # noqa: E402
from reelcut import paths, widgets  # noqa: E402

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


def test_the_next_shot_plays_after_one_has_ended():
    p = new_player()
    p.show_shot(CLIP, 1.0, 1.6, "one")
    assert wait(lambda: p._finished, 6)
    p.show_shot(CLIP, 3.0, 5.5, "two")
    p.places.clear()
    assert wait(lambda: any(3.3 < x < 5 for x in p.places), 6) and not p._finished, p.places[-5:]
    p.media.stop()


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
        shutil.rmtree(HOME, ignore_errors=True)
