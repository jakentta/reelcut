"""Tests of the bigger picture, the full screen, and a shot's speed chosen on its picture. With the real window,
small made-up clips (one of 120 frames a second) and a stand-in for the AI, in a throw-away folder.

    python tools/test_bigger.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# A screen of 3440x1440 at 150 %. (The one made up by default is 800x800: too small for the window, so no full screen.)
SCREEN = Path(tempfile.mkdtemp(prefix="reelcut-screen-"))
(SCREEN / "screen.json").write_text(json.dumps({"screens": [{
    "name": "one", "x": 0, "y": 0, "width": 2293, "height": 960, "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1}]}))
os.chdir(SCREEN)                                # (a path with a colon can't be given here)
os.environ["QT_QPA_PLATFORM"] = "offscreen:configfile=screen.json"

import test_open_edit as base  # noqa: E402 - (first: it sets the throw-away folder)
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QContextMenuEvent, QFont  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem  # noqa: E402

from reelcut import paths  # noqa: E402


def fast(f: Path):
    t = f.with_name("fast.mp4")
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-i", str(f), "-vf", "fps=120", "-c:v",
                    "h264_nvenc", "-g", "60", str(t)], check=True)
    t.replace(f)


def main():
    clips = base.make_clips()
    fast(clips[0])
    base.qapp.setFont(QFont("Segoe UI", 9))     # (Windows' own: how wide things are depends on it)
    w = base.rapp.MainWindow()
    w.show()
    w._add_paths(clips)
    base.wait(lambda: len(w.clips) == 3, "the clips on the list")
    w.start_analysis()
    base.wait(lambda: w.pages.currentIndex() == 2 and base.quiet(w), "the review page", 240)
    s = next(s for s in w.edit.active() if s.speed_why == "rate")
    assert s.speed == 0.5
    w._select(s)

    def events():
        for _ in range(5):
            base.qapp.processEvents()

    # 1. The picture gets bigger, and everything comes back. (As big as a window on a 3440x1440 screen at 150 %.)
    w.resize(2293, 912)
    events()
    p = w.player
    small, parts = p.stack.height(), (w.top_part, w.shots_part, w.timeline, w.shot_part, w.options_part, w.statusBar())
    assert all(x.isVisible() for x in parts)
    p.bigger_btn.click()
    events()
    assert p.stack.height() > small * 1.8 and w.timeline.isVisible() and w.options_part.isVisible(), (small, p.stack.height())
    big = p.stack.height()
    w._select(s, play=True)                         # (what is chosen on the timeline brings no sliders back)
    w.refresh()
    events()
    assert not w.shots_part.isVisible() and not w.speed_slider.isVisible() and p.stack.height() == big
    if os.environ.get("REELCUT_PICTURE"):
        w.grab().save(os.environ["REELCUT_PICTURE"].replace(".png", "-bigger.png"))
    p.bigger_btn.click()
    events()
    assert all(x.isVisible() for x in parts) and p.stack.height() == small and w.speed_slider.isVisible()
    print(f"ok   bigger: the picture is {small} high, then {big}, then {small} again")

    # Nothing in the options is cut off at the right, with every choice showing.
    tabs = w.option_tabs
    w._show_details(True)
    events()
    assert tabs.tabBar().sizeHint().width() <= tabs.width(), (tabs.tabBar().sizeHint().width(), tabs.width())
    for i in range(tabs.count()):
        tabs.setCurrentIndex(i)
        events()
        area = tabs.widget(i)
        assert area.widget().width() <= area.viewport().width(), (tabs.tabText(i), area.widget().width(), area.viewport().width())
    tabs.setCurrentIndex(0)
    events()
    print("ok   the options fit their column,", tabs.width(), "wide")

    # The line under the picture, pulled down and up with the mouse.
    split, area = w.picture_split, w.picture_split.area
    bar = area.verticalScrollBar()

    def pull(by: int):
        line = split.handle(1)
        at = line.rect().center()
        QTest.mousePress(line, Qt.MouseButton.LeftButton, pos=at)
        QTest.mouseMove(line, at + QPoint(0, by // 2))
        line = split.handle(1)
        QTest.mouseMove(line, at + QPoint(0, by - by // 2))
        QTest.mouseRelease(line, Qt.MouseButton.LeftButton, pos=at)
        events()
    assert not bar.maximum() and split.asked == 0
    pull(250)
    assert abs(p.stack.height() - small - 250) < 4 and bar.maximum() > 200, (small, p.stack.height(), bar.maximum())
    pulled = p.stack.height()
    if os.environ.get("REELCUT_PICTURE"):
        w.grab().save(os.environ["REELCUT_PICTURE"].replace(".png", "-pulled.png"))
    bar.setValue(bar.maximum())                 # (the last slider is reached by scrolling)
    events()
    last = w.warm.mapTo(area.viewport(), w.warm.rect().center()).y()
    assert 0 < last < area.viewport().height()
    bar.setValue(0)
    assert w.settings.value("under_height", 0, type=int) == area.height() == split.asked
    w._select(s, play=True)
    w.refresh()
    events()
    assert p.stack.height() == pulled           # (it stays where it was put ...
    p.bigger_btn.click()
    events()
    assert p.stack.height() == big and not bar.maximum()
    p.bigger_btn.click()
    p.full_btn.click()
    events()
    p.full_btn.click()
    events()
    assert p.stack.height() == pulled           # ... also after these,
    w.resize(2293, 812)
    events()
    assert p.stack.height() == pulled - 100
    w.resize(2293, 912)
    events()
    assert p.stack.height() == pulled
    again = base.rapp.PictureSplit(base.rapp.QWidget(), base.rapp.QWidget(), w.settings.value("under_height", 0, type=int))
    assert again.asked == split.asked           # and the next time)
    pull(2000)
    assert area.height() == 60 and p.stack.height() > pulled
    pull(-2000)
    assert p.stack.height() == small and split.asked == 0 and not bar.maximum()
    print(f"ok   the line under the picture: {small}, pulled down {pulled}, and back up")

    # 2. Full screen: with the button, F11, or a double click; back with any of them, or Esc.
    was = w.windowState()
    view = p.video.viewport()
    p.stack.setCurrentWidget(p.video)
    ways = {"the button": lambda: p.full_btn.click(), "F11": lambda: QTest.keyClick(w, Qt.Key.Key_F11),
            "a double click": lambda: QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=QPoint(30, 30)),
            "Esc": lambda: QTest.keyClick(w, Qt.Key.Key_Escape)}
    for i, o in (("the button", "Esc"), ("F11", "F11"), ("a double click", "a double click"), ("F11", "the button")):
        ways[i]()
        events()
        assert w.isFullScreen() and not any(x.isVisible() for x in parts), i
        assert p.play_btn.isVisible() and p.full_btn.isVisible() and p.stack.width() > w.width() * 0.95
        ways[o]()
        events()
        assert not w.isFullScreen() and w.windowState() == was and all(x.isVisible() for x in parts), o
    p.bigger_btn.click()
    ways["F11"]()
    ways["Esc"]()
    events()
    assert not w.shots_part.isVisible() and w.timeline.isVisible()      # (still bigger, as before it)
    ways["Esc"]()                                                       # (nothing to leave)
    assert p.bigger_btn.isChecked()
    p.bigger_btn.click()
    ways["F11"]()
    w._back()
    events()
    assert not w.isFullScreen() and w.pages.currentIndex() == 0
    w.pages.setCurrentIndex(2)
    events()
    print("ok   full screen, and back again, every way")

    # 3. The speed on the shot's picture opens the speeds to choose from.
    def tile(shot):
        i = w.strip.shots().index(shot)
        w.strip.scrollToItem(w.strip.item(i))
        return w.strip.visualItemRect(w.strip.item(i))

    def mark(shot) -> QPoint:
        o = QStyleOptionViewItem()
        w.strip.initViewItemOption(o)
        return w.strip.delegate.speed_rect(tile(shot).adjusted(3, 3, -3, -3), o.font, shot)[0].center().toPoint()

    def choose(name):
        base.wait(lambda: getattr(w, "speed_menu", None) is not None and w.speed_menu.isVisible(), "the speeds", 10)
        now = [a.text() for a in w.speed_menu.actions() if a.isChecked()]
        next(a for a in w.speed_menu.actions() if a.text() == name).trigger()
        w.speed_menu.close()
        w.speed_menu = None
        events()
        return now
    other = next(x for x in w.edit.active() if x is not s)
    w._select(other)
    QTest.mouseClick(w.strip.viewport(), Qt.MouseButton.LeftButton, pos=mark(s))
    assert choose("As filmed") == ["Half speed"]
    assert w.selected is s and s.speed == s.speed_set == 1.0 and "set by you" in w.speed_label.text()
    w._undo()
    s = next(x for x in w.edit.active() if x.clip.fps > 100)
    assert s.speed == 0.5 and s.speed_set is None
    w._redo()
    s = next(x for x in w.edit.active() if x.clip.fps > 100)
    at = tile(s).center()                           # the right button, anywhere on it
    QApplication.sendEvent(w.strip.viewport(), QContextMenuEvent(QContextMenuEvent.Reason.Mouse, at, w.strip.viewport().mapToGlobal(at)))
    assert choose("Let Reelcut choose") == ["As filmed"] and s.speed == 0.5 and s.speed_set is None
    # Also once its start and end were set by hand: it goes on showing the same part, in half the time.
    w._trimmed(s.start + 1, s.end - 1)
    part, long = (s.start, s.end), s.length
    QTest.mouseClick(w.strip.viewport(), Qt.MouseButton.LeftButton, pos=mark(s))
    choose("As filmed")
    assert (s.start, s.end) == part and s.speed == 1.0 and abs(s.length - long / 2) < 1e-6
    # A click elsewhere on the picture only chooses the shot.
    r = tile(s)
    QTest.mouseClick(w.strip.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(r.x() + 100, r.y() + 60))
    events()
    assert getattr(w, "speed_menu", None) is None
    if os.environ.get("REELCUT_PICTURE"):
        w.grab().save(os.environ["REELCUT_PICTURE"])
    print("ok   a shot's speed, chosen on its picture")
    w.close()


if __name__ == "__main__":
    try:
        main()
        print("All checks passed")
    finally:
        os.chdir(Path(__file__).parent)
        for d in (base.HOME, SCREEN):
            shutil.rmtree(d, ignore_errors=True)
