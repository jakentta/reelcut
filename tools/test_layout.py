"""Tests that everything in the window can be seen, from a small laptop's screen to a wide one: on every page, every
tab of the options and in the boxes it opens, nothing lies on top of anything else, sticks out or is cut off, and
nothing stands about where it doesn't belong. And that the window opens the way it was left. With the real window,
small made-up clips and a stand-in for the AI, in a throw-away folder.

    python tools/test_layout.py [a folder for pictures]
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
PICTURES = Path(sys.argv.pop()).resolve() if len(sys.argv) > 1 else None

# A screen of 3440x1440 at 150 %, as in test_bigger.
SCREEN = Path(tempfile.mkdtemp(prefix="reelcut-screen-"))
WIDE, HIGH = 2293, 960
(SCREEN / "screen.json").write_text(json.dumps({"screens": [{
    "name": "one", "x": 0, "y": 0, "width": WIDE, "height": HIGH, "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1}]}))
os.chdir(SCREEN)                                # (a path with a colon can't be given here)
os.environ["QT_QPA_PLATFORM"] = "offscreen:configfile=screen.json"

import test_open_edit as base  # noqa: E402 - (first: it sets the throw-away folder)
from PySide6.QtCore import QPoint, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QFont, QFontMetricsF, QPainter, QPalette  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QComboBox, QLabel, QLineEdit, QScrollArea,  # noqa: E402
                               QStackedLayout, QStatusBar, QTabBar, QWidget)
from test_undo import make_song  # noqa: E402

from reelcut import askbox, finder, library, sound, space, spacebox, steady  # noqa: E402

# A wide screen at 150 %, full HD, a laptop with full HD at 150 %, and less than any screen has (each less the taskbar).
SIZES = (WIDE, 912), (1920, 1010), (1280, 641), (1024, 480)


# --- what can be wrong ------------------------------------------------------------------------------------------
def name(x) -> str:
    text = x.text() if hasattr(x, "text") else x.currentText() if isinstance(x, QComboBox) else x.objectName()
    return f"{type(x).__name__} “{text[:60]}”"


def placed(lay):
    """What a layout puts in its place, also through the layouts inside it."""
    for i in range(lay.count()):
        it = lay.itemAt(i)
        if it.widget() is not None:
            if it.widget().isVisible():
                yield it.widget()
        elif it.layout() is not None:
            yield from placed(it.layout())


def bright(c) -> float:
    """How bright a colour is on the screen, as the rules for readable pages count it (WCAG)."""
    r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c.getRgbF()[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def stands_out(p: QPalette) -> float:
    """How well the hint in an empty text field can be read (1 = not at all; the rules ask for 4.5)."""
    ink, paper = p.color(QPalette.ColorRole.PlaceholderText), p.color(QPalette.ColorRole.Base)
    a = ink.alphaF()
    ink.setRgbF(*(x * a + y * (1 - a) for x, y in zip(ink.getRgbF()[:3], paper.getRgbF()[:3])))
    light, dark = sorted((bright(ink), bright(paper)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def faults(top: QWidget) -> list[str]:
    """Parts that lie on each other, stick out of their place, have less room than their words need, or so much that the words
    float far from what they belong to; and hints in text fields that can't be read."""
    out = []
    for w in [top, *top.findChildren(QWidget)]:
        if not w.isVisible():
            continue
        if w.layout() is not None and not isinstance(w.layout(), QStackedLayout):
            parts = list(placed(w.layout()))
            for i, a in enumerate(parts):
                for b in parts[i + 1:]:
                    c = a.geometry() & b.geometry()
                    if c.width() > 1 and c.height() > 1:
                        out.append(f"{name(a)} and {name(b)} lie on each other")
                if not w.rect().adjusted(-1, -1, 1, 1).contains(a.geometry()):
                    out.append(f"{name(a)} sticks out: {a.geometry()} in {w.rect()}")
        if isinstance(w, QScrollArea) and w.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
            if w.widget().width() > w.viewport().width() + 1:
                out.append(f"{w.widget().width() - w.viewport().width()} points at the right can't be reached")
        if isinstance(w, QLineEdit) and w.placeholderText() and stands_out(w.palette()) < 4.5:
            out.append(f"the hint “{w.placeholderText()}” can hardly be read ({stands_out(w.palette()):.1f})")
        need = 0
        if isinstance(w, QLabel) and w.text() and w.pixmap().isNull():
            high = w.heightForWidth(w.width()) if w.wordWrap() else w.sizeHint().height()
            if (w.alignment() & Qt.AlignmentFlag.AlignVCenter and not w.alignment() & Qt.AlignmentFlag.AlignHCenter
                    and w.height() > high + 40):
                out.append(f"{name(w)} floats in the middle of {w.height()} points, and needs {high}")
            if w.wordWrap():
                if w.heightForWidth(w.width()) > w.height() + 1:
                    out.append(f"{name(w)} is {w.height()} high, and needs {w.heightForWidth(w.width())}")
            else:
                need = w.sizeHint().width()
        elif isinstance(w, (QAbstractButton, QTabBar)) and not isinstance(w.parentWidget(), QLineEdit):
            need = w.sizeHint().width()         # (the cross in a text field is Qt's own)
        elif isinstance(w, QComboBox):
            need = w.fontMetrics().horizontalAdvance(w.currentText()) + 26
        elif isinstance(w, QAbstractSpinBox):
            need = w.fontMetrics().horizontalAdvance(w.text()) + 22
        if need > w.width() + 1:
            out.append(f"{name(w)} is {w.width()} wide, and needs {need}")
    return out


cut_off = []                                    # the words Reelcut draws itself, where they don't fit in their box
draws = QPainter.drawText


def measured(p, *a):
    if len(a) == 3 and isinstance(a[2], str) and a[2].strip() and "\n" not in a[2]:
        box, how, fm = QRectF(a[0]), a[1].value if hasattr(a[1], "value") else int(a[1]), QFontMetricsF(p.font())
        ink = fm.tightBoundingRect(a[2])
        base_line = (box.top() if how & Qt.AlignmentFlag.AlignTop.value else box.center().y() - fm.height() / 2) + fm.ascent()
        much = max(box.top() - base_line - ink.top(), base_line + ink.bottom() - box.bottom(),
                   fm.horizontalAdvance(a[2]) - box.width())
        if much > 0.6 and not how & (Qt.TextFlag.TextDontClip.value | Qt.TextFlag.TextWordWrap.value):
            cut_off.append(f"“{a[2]}”: {much:.1f} points of it")
    return draws(p, *a)


QPainter.drawText = measured


def events(n: int = 10):
    for _ in range(n):
        base.qapp.processEvents()


def look(w, what: str, sizes=SIZES):
    """The window at every size, with every tab of the options in turn."""
    tabs, was = w.option_tabs, w.option_tabs.currentIndex()
    for size in sizes:
        w.resize(*size)
        events()
        assert (w.width(), w.height()) == size, (what, size, "can't be made that small", w.minimumSizeHint())
        if w.selected is not None:              # (as when the shots are chosen anew: what can be changed in this one goes
            s = w.selected                      # and comes back at once)
            w._select(None)
            w._select(s)
            events()
        under = w.picture_split.area
        over = under.widget().width() - under.viewport().width() if under.isVisible() else 0
        assert over <= 0 or size == SIZES[-1], (what, size, f"{over} points of what is under the picture are out of sight")
        for i in range(tabs.count()) if tabs.isVisible() else (was,):
            tabs.setCurrentIndex(i)
            events(4)
            wrong = faults(w)
            if PICTURES and (i == was or wrong):
                w.grab().save(str(PICTURES / f"{what}-{size[0]}{'-' + tabs.tabText(i) if wrong else ''}.png"))
            assert not wrong, (what, size, tabs.tabText(i) if tabs.isVisible() else "", wrong)
        assert not w.fit_timer.isActive(), (what, size, "the options never come to rest")
        w.grab()                                # (what is drawn is only drawn when it is shown)
        assert not cut_off, (what, size, sorted(set(cut_off)))
        tabs.setCurrentIndex(was)


# --- the pages --------------------------------------------------------------------------------------------------
def where(*ws) -> list:
    return [(x.mapTo(x.window(), QPoint(0, 0)), x.size()) for x in ws]


def what_is_said(w):
    """What was undone, how far the copies are and the news about an update: each where there is room for it. The pages have
    the whole window, and no button moves away from under the mouse."""
    buttons = w.preview_btn, w.make_btn, w.undo_btn
    for size in SIZES:
        w.resize(*size)
        events()
        assert w.pages.size() == w.size() and not w.findChildren(QStatusBar), (size, w.pages.size(), w.size())
        assert w.told.isHidden() and w.news.isHidden(), (w.told.text(), w.update_label.text())
        was, picture = where(*buttons), w.player.stack.height()
        w._say("Undone: the brightness of shot 12, and a few words more than there usually are to say about it")
        w._show_ready("9.9.9")
        events()
        assert w.told.isVisible() and w.news.isVisible() and w.update_now_btn.isVisible()
        assert where(*buttons) == was and w.player.stack.height() == picture, (size, was, where(*buttons))
        assert w.told.mapTo(w, QPoint(0, w.told.height())).y() <= was[0][0].y(), (size, "over the buttons")
        wrong = faults(w)
        assert not wrong, (size, wrong)
        if PICTURES:
            w.grab().save(str(PICTURES / f"what is said-{size[0]}.png"))
        w._say("", 0)
        w._update_news("")
        base.wait(lambda: w.told.isHidden() and w.news.isHidden(), "nothing left to say")
    # The copies: nothing is said of what is done at once, and it gives way to what was undone.
    w._keep_telling("Making preview copies of the clips: 1 of 3")
    w._keep_telling("")
    assert w.told.isHidden()
    base.wait(lambda: not w.told_timer.isActive(), "a moment")
    assert w.told.isHidden(), w.told.text()
    w._keep_telling("Making preview copies of the clips: 1 of 3")
    base.wait(lambda: w.told.isVisible() and "1 of 3" in w.told.text(), "how far the copies are")
    w._say("Undone: the style", 0.3)
    w._keep_telling("Making preview copies of the clips: 2 of 3")
    assert "Undone" in w.told.text()
    base.wait(lambda: "2 of 3" in w.told.text(), "the copies again")
    w._keep_telling("")
    assert w.told.isHidden()
    # The news goes along to the first page, and nothing there moves for it.
    w._show_ready("9.9.9")
    w.pages.setCurrentIndex(0)
    events()
    assert w.news.isVisible() and w.about.isVisible() and "Reelcut" in w.about.text()
    was = where(w.go_btn, w.check_btn, w.clip_list)
    w._update_news("")
    events()
    assert w.news.isHidden() and where(w.go_btn, w.check_btn, w.clip_list) == was, (was, where(w.go_btn, w.check_btn, w.clip_list))
    w.pages.setCurrentIndex(2)
    w._show_ready("9.9.9")
    events()
    assert w.news.isVisible() and w.options_part.isAncestorOf(w.news)
    w._update_news("")
    print("ok   what is said has no bar of its own, and nothing moves for it")


def first_page(w, clips):
    look(w, "nothing yet")
    w._add_paths(clips)
    base.wait(lambda: len(w.clips) == 3 and w.go_btn.isEnabled(), "the clips on the list")
    look(w, "clips")
    # As much as can stand on it at once: an edit to go on with, clips to add to it, flat clips, and long words.
    for c in w.clips.values():
        c.log = "D-Log M"
    w.skipped_notes = ["a rather long name of something that is no video.docx (not a video)", "another one.txt (not a video)"]
    w._show_clips()
    w.last_label.setText("<b>Your last edit</b>: 38 shots from 21 clips, 3:07 long<br>"
                         "<span style='color:#9aa0a8'>2026-09-12 · “A day in the hills” · changed yesterday at 17:03</span>")
    w.add_btn.setText("Add the 12 new clips to it")
    for x in (w.last_row, w.last_label, w.earlier_btn, w.last_btn, w.add_btn):
        x.show()
    w.clip_summary.setText("<b>33 clips</b>, 34 minutes of footage. The AI has seen 21 of them before and won't look at those "
                           "again. For the other 12 it needs about 12 minutes on this graphics card." + w.clip_summary.text())
    w._update_news("Could not reach GitHub to look for a new version. Check the internet connection and try again.")
    look(w, "a full first page")
    w._show_ready("9.9.9")
    look(w, "an update is ready")
    w._update_news("")
    for c in w.clips.values():
        c.log = ""
    w.skipped_notes = []
    w._show_last()
    w._show_clips()
    print("ok   the first page")


def the_histogram(w, s):
    """It lies in a corner of the picture, tells of it as it will be in the video, and goes away again."""
    p, h = w.player, w.player.histogram
    assert h.isHidden() and not w.levels_timer.isActive()
    p.levels_btn.click()
    events()
    assert p.shown() is not None or h.isHidden()            # (without a picture there is nothing to tell)
    w._select(s, play=True)
    base.wait(lambda: p.over and not h.isHidden(), "the histogram of a shot by itself")
    was = h.levels
    w.blacks.setValue(-100)
    base.wait(lambda: h.levels is not was and h.levels.dark < was.dark, "what the blacks do")
    assert p.mode == "shot" and not p.comparing             # (the shot itself shows it)
    w.grade_sliders["exposure"][0].setValue(10)
    now = h.levels
    base.wait(lambda: h.levels is not now and h.levels.bright > now.bright, "what the brightness does")
    w.grade_reset.click()
    now = h.levels
    base.wait(lambda: h.levels is not now and h.levels.bright < now.bright, "that it was put back")
    p.compare_btn.click()
    base.wait(lambda: p.stack.currentWidget() is p.sides, "before and after")
    look(w, "before and after")
    p.compare_btn.click()
    now = h.levels
    w._select(s, play=True)
    base.wait(lambda: p.media.isPlaying() and h.levels is not now, "the shot while it plays")
    assert h.levels.dark < was.dark, "what is set for it isn't seen while it plays"
    base.wait(lambda: p.over, "its end")
    was = w.size()
    for size in SIZES:                          # beside the picture where there is room, else in a corner of it
        w.resize(*size)
        events()
        place, at = p.video.picture().toRect(), h.geometry()
        beside = p.stack.width() - place.right() > 330
        assert p.stack.rect().contains(at) and (at.left() > place.right() if beside else place.contains(at)), (size, place, at)
        h.grab()
        assert not cut_off, (size, cut_off)
        assert sum(h.fontMetrics().horizontalAdvance(t) for t in h.words()) < h.width() - 20, (size, h.words())
    assert beside or place.width() > 60, place
    w.resize(was)
    events()
    w.blacks_reset.click()
    assert s.blacks == 0 and "as filmed" in w.blacks_label.text()
    now = h.levels
    base.wait(lambda: h.levels is not now and h.levels.dark > now.dark, "what that does")
    print("ok   the histogram of a shot, with its blacks down and the video brighter")


def steadied_by_hand(w, s):
    """The tick and the slider beside a shot's yellow bars: they stand in view, do what they say, and only for this shot."""
    v, tick, slider = w.player.video, w.steady_tick, w.steady_zoom
    w._select(s, play=True)
    for size in SIZES[:2]:
        w.resize(*size)
        events()
        for x in (tick, slider, w.steady_label):
            at = x.mapTo(w, x.rect().center())
            assert x.isVisible() and w.childAt(at) in (x, w.steady_part), (size, name(x), at)
        assert abs(tick.mapTo(w, QPoint()).y() - w.clipbar.mapTo(w, QPoint()).y()) < 20, size       # (beside the bars)
    w.resize(*SIZES[0])
    others = [(x.start, x.end, x.steadied, x.user) for x in w.edit.shots if x is not s]
    assert not tick.isChecked() and w.steady_label.text() == "" and v.item.transform().isIdentity()
    tick.click()
    assert s.steadied == 0.05 and tick.isChecked() and slider.value() == 5 and w.steady_label.text() == "up to 5 %"
    assert w._video_steady(s).pending and "Following" in w.trim_label.text() and v.item.transform().isIdentity()
    base.wait(lambda: s.clip.key in w.middles and not w.is_busy("follow"), "following the picture")
    st = w._video_steady(s)
    assert 1.0 < st.zoom <= 1.05 and not st.pending and w._video_steady(s) is st, st
    assert w.strip.badges[id(s)] == ("Steadied", True) and "as you set it" in w.trim_label.text(), w.trim_label.text()
    assert f"{w.edit.active().index(s) + 1} you set it yourself" in w.steady_note.text(), w.steady_note.text()
    base.wait(lambda: abs(v.item.transform().m11() - st.zoom) < 1e-6, "the picture held still")
    assert w._video_shots()[w.edit.active().index(s)].steady is st
    slider.setValue(14)
    events()
    assert s.steadied == 0.14 and tick.isChecked() and w.steady_label.text() == "up to 14 %" and w._video_steady(s).asked == 0.14
    QTest.mouseDClick(slider, Qt.MouseButton.LeftButton)
    assert s.steadied == 0.05 and slider.value() == 5, s.steadied
    tick.click()
    assert s.steadied is None and not tick.isChecked() and w._video_steady(s) is None and v.item.transform().isIdentity()
    assert id(s) not in w.strip.badges and [(x.start, x.end, x.steadied, x.user) for x in w.edit.shots if x is not s] == others
    slider.setValue(7)                          # (pulled while it isn't ticked: that ticks it)
    assert s.steadied == 0.07 and tick.isChecked()
    tick.click()
    # A shot that Reelcut steadies by itself: ticked, and what the tick takes off and puts on again is that.
    known, shaky = w.steady_of, steady.Steady(6.0, 5.0, 1.02, st.times, st.dx * 0, st.dy * 0)
    w.steady_of = lambda x: shaky if x is s else known(x)
    w.refresh()
    assert tick.isChecked() and w.steady_label.text() == "2 %" and slider.value() == 2 and w._video_steady(s) is shaky
    tick.click()
    assert s.steadied == 0.0 and not tick.isChecked() and w._video_steady(s) is None and w.strip.badges[id(s)] == ("Shakes", False)
    assert "set by you" in w.trim_label.text()
    tick.click()
    assert s.steadied is None and tick.isChecked() and w._video_steady(s) is shaky
    w.steady_box.click()                        # with "Steady the shots that shake" off it shakes, and can still be ticked
    assert not tick.isChecked() and w.strip.badges[id(s)] == ("Shakes", False) and "Steady this shot" in w.trim_label.text()
    tick.click()
    assert s.steadied == 0.05 and w._video_steady(s).asked == 0.05 and w.strip.badges[id(s)] == ("Steadied", True)
    base.wait(lambda: not w.settle_timer.isActive(), "the slider at rest")     # (it shows everything anew a little later)
    look(w, "a shot steadied by hand")
    w.option_tabs.setCurrentIndex(w.option_tabs.indexOf(next(a for a in map(w.option_tabs.widget, range(w.option_tabs.count()))
                                                             if a.isAncestorOf(w.steady_note))))
    events()
    fitted = []
    w.fit_timer.timeout.connect(lambda: fitted.append(1))
    w.refresh()                                 # (nothing is different: then nothing is laid out anew either)
    events(30)
    assert not fitted and w.steady_note.isVisible() and "you set it yourself" in w.steady_note.text(), w.steady_note.text()
    w.option_tabs.setCurrentIndex(0)
    w.middles[s.clip.key] = None                # (nothing in the picture to follow)
    w.refresh()
    assert w._video_steady(s) is None and "too little in the picture" in w.trim_label.text()
    del w.steady_of, w.middles[s.clip.key]
    tick.setChecked(False)
    s.steadied = None
    w.steady_box.click()
    base.wait(lambda: base.quiet(w) and not w.is_busy("follow"), "calm")
    assert w.steady_box.isChecked() and not tick.isChecked()
    w._select(None)
    assert not w.steady_part.isVisible()
    w._select(s)
    print("ok   one shot steadied by hand: the tick, how far it is zoomed in, and back")


def edit_page(w):
    assert w.selected is None
    around = {w.trim_label, w.clipbar, w.untrim}
    look(w, "no shot chosen")
    left = [name(x) for x in w.shot_part.findChildren(QWidget) if x.isVisible() and x not in around
            and x.parentWidget() is w.shot_part]
    assert not left, left                       # (sliders and numbers are about a shot: without one there are none)
    s = w.edit.active()[1]
    w._select(s)
    w._set_speed(s, 0.35, play=False)           # (it says that it won't be smooth: the longest words there are)
    w._choose_sound(s, None, volume=2.4)
    the_histogram(w, s)
    steadied_by_hand(w, s)
    look(w, "a shot chosen")
    w._select(next(x for x in w.edit.active() if not x.clip.audio))
    look(w, "a silent clip")
    w._select(s)
    w._show_details(True)
    w._load_song(make_song("drums.wav", 120, 40))
    base.wait(lambda: w.edit.beat is not None and base.quiet(w), "the beat")
    w.shape_box.setCurrentIndex(1)
    base.wait(lambda: base.quiet(w), "the tall video")
    w.said_tab.on.setChecked(True)
    w.title_edit.setText("A rather long title for a video about a day in the hills")
    events()
    assert w.place.isVisible() and not w.nudge.isHidden() and w.player.said.isVisible()
    look(w, "with everything on")
    for b in (w.player.bigger_btn, w.player.full_btn):
        b.click()
        events()
        assert not faults(w), (b.text(), faults(w))
        b.click()
        events()
    w.said_tab.on.setChecked(False)
    w.player.levels_btn.click()
    assert w.player.histogram.isHidden() and not w.levels_timer.isActive()
    w.shape_box.setCurrentIndex(0)
    base.wait(lambda: base.quiet(w), "the wide video")
    print("ok   the edit, without a shot chosen, with one, and with everything on")


def a_low_window(w):
    """The picture keeps enough room to see something in it, and what is under it can be reached by scrolling. Pulled
    up over the picture, it stays there."""
    p, split = w.player, w.picture_split
    area, bar = split.area, split.area.verticalScrollBar()
    for said in (True, False):                  # (the lines with what is said take some of the room as well)
        w.said_tab.on.setChecked(said)
        for size in SIZES:
            w.resize(*size)
            events()
            full = area.height() >= split.full() and not bar.maximum()
            least = 150 if size[1] < 600 else split.LOWEST if full else split.PICTURE       # (in 480 there isn't room for both)
            assert p.stack.height() >= least and split.asked == 0, (said, size, p.stack.height())
            assert full == (size[1] > 900), (said, size, area.height(), split.full())
    # A window a little too low for all of it: the picture gives way, down to its lowest, before anything scrolls.
    w.resize(WIDE, 1010)
    events()
    spare = p.stack.height() - split.LOWEST
    assert spare > 40
    for less, all_of_it in ((spare - 2, True), (spare + 2, False)):
        w.resize(WIDE, 1010 - less)
        events()
        assert (area.height() >= split.full()) == all_of_it, (less, area.height(), split.full(), p.stack.height())
        assert abs(p.stack.height() - (split.LOWEST + 2 if all_of_it else split.PICTURE)) <= 1, (less, p.stack.height())
    w.resize(1280, 641)
    events()
    line = split.handle(1)
    at = line.rect().center()
    QTest.mousePress(line, Qt.MouseButton.LeftButton, pos=at)
    QTest.mouseMove(line, at - QPoint(0, 60))
    QTest.mouseMove(split.handle(1), at - QPoint(0, 60))
    QTest.mouseRelease(split.handle(1), Qt.MouseButton.LeftButton, pos=at)
    events()
    pulled = area.height()
    assert split.asked == pulled and p.stack.height() < 200, (split.asked, pulled, p.stack.height())
    w.refresh()
    events()
    w.resize(1290, 641)
    events()
    assert area.height() == pulled
    split.asked = 0
    split.fit()
    events()
    print("ok   a low window: the picture has its room, and the rest scrolls")


def the_boxes(w):
    """The boxes it opens, as they come and as small as they can be made, with the longest texts there are."""
    def check(box, what):
        for size in {(box.width(), box.height()), (box.minimumSizeHint().expandedTo(box.minimumSize())).toTuple()}:
            box.resize(*size)
            events()
            if PICTURES:
                box.grab().save(str(PICTURES / f"{what}-{size[0]}.png"))
            box.grab()
            assert box.height() <= 641 and not faults(box) and not cut_off, (what, size, faults(box), cut_off)
    note = "The shots you have stay just as they are. The best moments of the new clips come in between them, marked “New”."
    box = askbox.AskBox(w, "Keep the changes you made?", "Reelcut looks for something else in the clips now. " * 3,
                        [("keep", "Keep my changes and add the new clips", note), ("afresh", "Start afresh", note)])
    box.show()
    check(box, "the question")
    box.close()
    used = space.Usage(folder=Path("C:/A folder with a rather long name/.reelcut"), speech=660_000_000, music=900_000_000,
                       clips=[space.ClipCache(Path(f"clip{i}"), 0.0, 90_000_000, 3_000_000) for i in range(30)],
                       models=[space.Model("qwen3-vl:4b-instruct", 3_300_000_000, True),
                               space.Model("qwen3-vl:8b-instruct", 6_100_000_000, False)])
    box = spacebox.SpaceBox(w, used, set(), lambda name: None, lambda: None)
    box.show()
    check(box, "free up space")
    box.close()
    songs = library.free_catalogue() + library.credited_catalogue()
    box = finder.MusicFinder(w, songs, library.Wanted(["Bright"], "balanced", 200), ["Bright", "Uplifting", "Epic"],
                             "Wide green fields and a long road through them under a bright sky, which feels open and free.")
    box.audio.setMuted(True)
    box.show()
    for source in (library.FREE, library.CREDITED):
        box.source_buttons[source].setChecked(True)
        most = sorted((t for t in songs if t.source == source), key=lambda t: len(t.description + t.genre + t.advice))[-3:]
        for t in most:
            box.search.setText(t.title)
            events()
            box.list.setCurrentItem(box.list.topLevelItem(next(i for i, x in enumerate(box.shown) if x is t)))
            check(box, f"music {source} {len(t.title)}")
            box.resize(860, 620)
    box.close()
    events()
    print("ok   the boxes it opens")


def as_it_was_left():
    """The size and place of the window, from one time to the next."""
    def another(settings=None):
        w = base.rapp.MainWindow()
        if settings is not None:
            w.settings.setValue("window", settings)
        w.as_it_was()
        w.show()
        events()
        return w

    def fills(w):                               # (all but its frame)
        return w.isMaximized() and w.width() > WIDE - 20 and w.height() > HIGH - 60

    # The first time: it was made for 1500x950 and its title bar. This screen is lower than that, so it fills it.
    settings = base.rapp.QSettings()
    settings.remove("window")
    w = another()
    assert fills(w), (w.windowState(), w.size())
    w.showNormal()
    events()
    assert w.width() <= WIDE * 0.9 and w.height() <= HIGH * 0.9, w.size()       # (made smaller, it fits on the screen)
    w.setGeometry(120, 40, 1700, 800)
    events()
    assert w.close()
    # With a size and place of its own.
    w = another()
    g = w.geometry()
    assert not w.isMaximized() and (g.x(), g.y(), g.width(), g.height()) == (120, 40, 1700, 800), g
    w.showMaximized()
    events()
    assert w.close()
    # Filling the screen: and made smaller again, it is as large as before that.
    w = another()
    assert fills(w), w.size()
    w.showNormal()
    events()
    assert (w.width(), w.height()) == (1700, 800), w.size()
    # Closed while the picture is on the whole screen, or while it is put away: it opens as it was before that.
    w.pages.setCurrentIndex(2)
    w.player.full_btn.click()
    events()
    assert w.isFullScreen() and w.close()
    w = another()
    assert not w.isFullScreen() and (w.width(), w.height()) == (1700, 800) and not w.options_part.isHidden(), w.size()
    w.showMinimized()
    events()
    assert w.close()
    w = another()
    assert not w.isMinimized() and (w.width(), w.height()) == (1700, 800), w.size()
    assert w.close()
    # What was kept can't be read: as the first time.
    w = another("nonsense")
    assert fills(w) and w.close()
    print("ok   the window opens as it was left")


if __name__ == "__main__":
    try:
        base.qapp.setFont(QFont("Segoe UI", 9))             # (Windows' own: how wide things are depends on it)
        w = base.rapp.MainWindow()
        w.show()
        events()
        clips = base.with_sound(base.make_clips())
        sound.SpeechFinder = lambda: None                   # (a stand-in: someone speaks in every clip with sound)
        sound.speech = lambda clip, finder=None, cancel=None: [(2.0, 6.0)] if clip.audio else []
        first_page(w, clips)
        w.start_analysis()
        look(w, "at work", [(WIDE, 912), (1024, 480)])
        base.wait(lambda: w.pages.currentIndex() == 2 and base.quiet(w), "the review page", 240)
        edit_page(w)
        what_is_said(w)
        a_low_window(w)
        the_boxes(w)
        assert w.close()
        as_it_was_left()
        assert not base.problems and not base.boxes, (base.problems, base.boxes)
        print("All checks passed")
    finally:
        os.chdir(Path(__file__).parent)
        for d in (SCREEN, base.HOME):
            shutil.rmtree(d, ignore_errors=True)
