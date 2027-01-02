"""Tests that one stays where one is: when a shot is left out or taken in, the row of shots, the line on the
timeline and the Preview stay at the same place (or go on with the shot after it); and that a shot plays at just
the speed it was set to. With the real window, small made-up clips and a stand-in for the AI, in a throw-away
folder.

    python tools/test_place.py
"""
import atexit
import os
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="reelcut-place-"))
atexit.register(shutil.rmtree, HOME, ignore_errors=True)   # (also for a file that only borrows from this one)
os.environ["REELCUT_HOME"] = str(HOME)                     # never the user's own Reelcut folder
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

from reelcut.app import MainWindow  # noqa: E402

make_preview = MainWindow.make_preview                      # (the next one puts something else in its place)

import test_open_edit as base  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtMultimedia import QMediaPlayer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QDialog  # noqa: E402

from reelcut import edit as edits, media, project, proxies, render, standout, steady, styles  # noqa: E402

MainWindow.make_preview = make_preview
steady.measure = standout.measure = lambda *a, **k: None    # (what shakes, and what stands out where, takes long to find)
Playing, Paused = QMediaPlayer.PlaybackState.PlayingState, QMediaPlayer.PlaybackState.PausedState


def start(copies: int = 3) -> MainWindow:
    """The review page, with more shots than fit in the row."""
    clips = base.make_clips()
    for k in range(1, copies + 1):
        for c in clips[:3]:
            t = c.with_name(f"{c.stem}-{k}.mp4")
            with open(t, "wb") as f:
                f.write(c.read_bytes() + b"\x00\x00\x00\x08free")       # (another file, to Reelcut)
            os.utime(t, (c.stat().st_mtime + 1000 * k,) * 2)
            clips.append(t)
    w = MainWindow()
    w.resize(1500, 950)
    w.show()
    w._add_paths(clips)
    w._set_style(replace(styles.PRESETS["upbeat"], longest=6.0))
    base.wait(lambda: len(w.clips) == len(clips), "the clips on the list")
    w.start_analysis()
    base.wait(lambda: w.pages.currentIndex() == 2 and base.quiet(w), "the review page", 240)
    return w


def events(n: int = 8):
    for _ in range(n):
        base.qapp.processEvents()
        time.sleep(0.01)


def tile(w, shot):
    return w.strip.visualItemRect(w.strip.item(w.strip.shots().index(shot)))


def tick(w, shot):
    """A click on a shot's tick box, with the mouse."""
    at = w.strip.delegate.check_rect(tile(w, shot).adjusted(3, 3, -3, -3)).center().toPoint()
    assert w.strip.viewport().rect().contains(at)
    QTest.mouseClick(w.strip.viewport(), Qt.MouseButton.LeftButton, pos=at)


def number(w, shot) -> int:
    return w.edit.active().index(shot) + 1


def line(w) -> tuple:
    """The shot the line on the timeline is in, and the moment of its clip there."""
    x = edits.span_at(w.timeline.playhead, w._spans)
    return x.shot, x.clip_from + (w.timeline.playhead - x.start) * x.speed


def there_is_a_picture(w) -> bool:
    return w.player.video.item.videoSink().videoFrame().isValid() and not w.player.video.kept.isVisible()


def the_row_of_shots(w):
    bar, p = w.strip.horizontalScrollBar(), w.player
    act = w.edit.active()
    assert len(act) > 9 and bar.maximum() > 800, (len(act), bar.maximum())

    # The chosen shot is left out: the one after it is chosen, its first picture stands still, and nothing scrolls.
    s, after = act[7], act[8]
    w._select(s, play=True)
    events()
    where, x = bar.value(), tile(w, s).x()
    assert where > 100
    tick(w, s)
    assert bar.value() == where and tile(w, s).x() == x, (bar.value(), where)       # (at once, and it stays so)
    events()
    assert not s.enabled and w.selected is after and bar.value() == where and tile(w, s).x() == x
    base.wait(lambda: there_is_a_picture(w), "the next shot's picture", 10)
    assert p.mode == "shot" and p.window_ == (after.start, after.end) and p.media.playbackState() != Playing
    assert w.strip.currentItem().data(Qt.ItemDataRole.UserRole) is after and "in the video" in p.caption.text()
    assert line(w)[0] is after and abs(line(w)[1] - after.start) < 0.05
    # Taken in again: nothing else changes.
    tick(w, s)
    events()
    assert s.enabled and w.selected is after and bar.value() == where and line(w)[0] is after
    # Another one than the chosen: that one stays chosen, and goes on playing.
    w._select(after, play=True)
    where = bar.value()                                       # (chosen, it is brought into view)
    base.wait(lambda: p.media.playbackState() == Playing and p.place > after.start + 0.4, "playing", 10)
    tick(w, act[6])
    events()
    assert w.selected is after and bar.value() == where, (bar.value(), where)
    assert p.media.playbackState() == Playing and p.place > after.start + 0.3, (p.media.playbackState(), p.place, after.start)
    assert line(w)[0] is after
    tick(w, act[6])
    # The last one: the one before it is chosen.
    w._select(act[-1])
    events()
    where = bar.value()
    tick(w, act[-1])
    assert w.selected is act[-2] and bar.value() == where, (number(w, w.selected), len(act), bar.value(), where)
    tick(w, act[-1])
    assert act[-1].enabled and bar.value() == where
    # The Delete key does the same as the tick.
    w._select(s)
    w.strip.setFocus()
    QTest.keyClick(w.strip, Qt.Key.Key_Delete)
    assert not s.enabled and w.selected is after
    QTest.keyClick(w.strip, Qt.Key.Key_Left)                  # (and the arrow keys go to the shot before: that one)
    assert w.selected is s
    w._undo()
    assert s.enabled and w.selected is s
    # Quickly twice (Windows says: a double click): out, and in again.
    at = w.strip.delegate.check_rect(tile(w, s).adjusted(3, 3, -3, -3)).center().toPoint()
    QTest.mouseClick(w.strip.viewport(), Qt.MouseButton.LeftButton, pos=at)
    assert not s.enabled
    QTest.mouseDClick(w.strip.viewport(), Qt.MouseButton.LeftButton, pos=at)        # (the second press only)
    QTest.mouseRelease(w.strip.viewport(), Qt.MouseButton.LeftButton, pos=at)
    assert s.enabled and w.strip.shots() == w.edit.visible()
    # With the best shot last, those left out go to the end of the row: the others stay in their places all the same.
    w.order_box.setCurrentIndex(w.order_box.findData("buildup"))
    events()
    act = w.edit.active()
    s, after = act[6], act[7]
    w._select(s)                                              # (both are in view)
    w._select(after)
    events()
    x = tile(w, after).x()
    tick(w, s)
    events()
    assert not s.enabled and w.strip.shots()[-1] is s and tile(w, after).x() == x, (tile(w, after).x(), x)
    w.order_box.setCurrentIndex(w.order_box.findData("time"))
    s.user = None
    w.recut()
    events()
    print("ok   the row of shots stays where it is, and the next shot is chosen")


def the_preview(w):
    p, bar = w.player, w.strip.horizontalScrollBar()
    told = []
    p.position.connect(told.append)
    w._select(w.edit.active()[0])
    p.release()
    w._line = (None, [])
    w.preview_btn.click()
    base.wait(lambda: p.mode == "preview" and p.media.playbackState() == Playing and p.place > 0.2, "the Preview", 120)
    assert w.timeline.playhead < 3
    ready = lambda n: base.wait(lambda: w.preview_n > n and not w.is_busy("preview") and w._shown is w.preview_ready  # noqa: E731
                                and there_is_a_picture(w), "the new Preview", 120)

    # Standing still in shot 6, an earlier shot is left out: it goes on standing still, at the same picture.
    p.media.pause()
    act = w.edit.active()
    p.seek(w._spans[5].start + 1.5)
    base.wait(lambda: abs(p.media.position() / 1000 - w._spans[5].start - 1.5) < 0.05, "shot 6", 5)
    was, n = line(w), w.preview_n
    assert was[0] is act[5]
    told.clear()
    w.strip.select(act[2])
    events()
    where = bar.value()
    tick(w, act[2])
    assert line(w)[0] is act[5] and abs(line(w)[1] - was[1]) < 0.02 and bar.value() == where      # (at once)
    ready(n)
    events(20)
    assert p.media.playbackState() == Paused and line(w)[0] is act[5] and abs(line(w)[1] - was[1]) < 0.05
    assert abs(p.media.position() / 1000 - w.timeline.playhead) < 0.05 and not [t for t in told if t < 5], told
    assert p.slider.value() > 5000 and not p.time.text().startswith("0:00")

    # Playing, the shot it is in is left out: it goes on with the one after it, and never from the beginning.
    p.toggle()
    base.wait(lambda: p.media.playbackState() == Playing, "playing", 5)
    s, after, n = act[5], act[6], w.preview_n
    w.strip.select(s)
    events()
    told.clear()
    tick(w, s)
    events()
    assert line(w)[0] is after and line(w)[1] - after.start < 1, (number(w, line(w)[0]), line(w)[1] - after.start)
    ready(n)
    seen = p.place
    base.wait(lambda: p.place > seen + 0.3, "playing on", 10)
    assert p.media.playbackState() == Playing and line(w)[0] in (after, act[7])
    assert not [t for t in told if t < w._spans[4].start], told
    print("ok   the Preview goes on where it was, playing or standing still")

    # Pressed again, nothing is made anew when nothing has changed.
    p.media.pause()
    n, at = w.preview_n, p.place
    w.preview_btn.click()
    base.wait(lambda: p.media.playbackState() == Playing, "playing on", 5)
    assert w.preview_n == n and abs(p.place - at) < 0.5
    w.refresh()
    base.wait(lambda: not w.preview_timer.isActive(), "the timer", 5)
    assert w.preview_n == n and not w.is_busy("preview")
    # After looking at one shot, it begins at that shot.
    s = w.edit.active()[7]
    w._select(s, play=True)
    base.wait(lambda: p.mode == "shot" and p.place > s.start + 0.2, "the shot", 10)
    assert line(w)[0] is s
    w.preview_btn.click()
    base.wait(lambda: p.mode == "preview" and p.media.isPlaying() and there_is_a_picture(w), "the Preview", 10)
    assert w.preview_n == n and line(w)[0] is s and line(w)[1] < s.start + 1.5
    # A click on the timeline goes there, in the Preview...
    x = w._spans[3]
    at = QPointF(w.timeline._x(x.start + 1.2), 30).toPoint()
    QTest.mouseClick(w.timeline, Qt.MouseButton.LeftButton, pos=at)
    assert w.selected is x.shot and p.mode == "preview" and line(w)[0] is x.shot and abs(w.timeline.playhead - x.start - 1.2) < 0.2
    # ... and played alone, a shot begins at the moment that was clicked.
    p.release()
    QTest.mouseClick(w.timeline, Qt.MouseButton.LeftButton, pos=at)
    base.wait(lambda: p.media.isPlaying() and there_is_a_picture(w), "the shot", 10)
    assert p.mode == "shot" and p.place > x.clip_from + 1.0 and abs(w.timeline.playhead - x.start - 1.2) < 0.8
    # Played to its end, the Preview stays there after a change, and then begins again.
    w.preview_btn.click()
    base.wait(lambda: p.mode == "preview" and p.media.isPlaying(), "the Preview", 10)
    p.seek(w.edit.total() - 0.8)
    base.wait(lambda: p.over and not p.media.isPlaying(), "the end", 10)
    n = w.preview_n
    w._toggle_shot(w.edit.active()[1])
    ready(n)
    assert p.over and not p.media.isPlaying() and w.timeline.playhead > w.edit.total() - 0.3
    told.clear()
    p.toggle()
    base.wait(lambda: p.media.isPlaying() and told, "from the beginning", 10)
    assert p.place < 2
    print("ok   the Preview is made only when something changed, and begins at the shot being looked at")


def asked_for(w):
    """Once the button is pressed, the Preview comes and plays as soon as there is one of the video as it then is, whatever
    is changed until then. But it takes nothing away from under the mouse, and never plays out of sight."""
    p, bar, go, real = w.player, w.clipbar, threading.Event(), render.render
    left, no_key = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    last, other = w.edit.active()[-1], w.edit.active()[5]

    def held(shots, out, opts, progress=None, cancel=None):
        """(A Preview is ready when the test says so, not when this PC gets to it.)"""
        while not go.wait(0.01):
            if cancel():
                raise media.Cancelled
        return real(shots, out, opts, progress=progress, cancel=cancel)

    def pressed():
        """A shot plays from its clip, something is changed, and the button is pressed: a Preview is being made."""
        go.clear()
        s = w.edit.active()[3]
        w._select(s, play=True)
        base.wait(lambda: p.mode == "shot" and p.place > s.start + 0.2, "the shot", 10)
        w._toggle_shot(last)
        w.preview_btn.click()
        assert w.is_busy("preview") and p.mode == "shot"
        return s, w.preview_ready

    def it_is_ready(before):
        go.set()
        base.wait(lambda: w.preview_ready is not before, "a Preview that is ready", 60)
        events(30)

    def it_comes():
        base.wait(lambda: p.mode == "preview" and p.media.playbackState() == Playing and there_is_a_picture(w),
                  "the Preview", 60)
        assert w._shown is w.preview_ready
        assert [(s.clip, s.start, s.end) for s in w._shown.shots] == [(s.clip, s.start, s.end) for s in w._video_shots()]

    render.render = held
    try:
        # Something is changed while it is being made...
        pressed()
        n = w.preview_n
        w._toggle_shot(other)
        base.wait(lambda: w.preview_n > n and w.is_busy("preview"), "the next one on its way", 5)
        go.set()
        it_comes()
        # ... or in the very last moment: the one that is ready isn't of this video any more.
        _, before = pressed()
        w._toggle_shot(other)
        w.preview_timer.start(60000)
        it_is_ready(before)
        assert w.preview_timer.isActive() and p.mode == "shot"
        w.preview_timer.start(700)
        it_comes()
        # Changed and taken back: there is one of just this already, so nothing has to be made.
        pressed()
        w._toggle_shot(last)
        it_comes()
        assert not go.is_set() and not w.is_busy("preview") and w.preview_btn.text() == "Preview"
        # So there is right after something that doesn't change the video, and then it comes at once.
        w._select(w.edit.active()[3], play=True)
        events()
        w.refresh()
        assert p.mode == "shot" and w.preview_timer.isActive()
        w.preview_btn.click()
        assert p.mode == "preview"
        # A yellow bar is being pulled when it is ready: the picture there stays until the bar is let go.
        s, before = pressed()
        end = s.end
        places = [QPoint(round(bar._x(t)), bar.height() // 2) for t in (end, end - 1)]
        QTest.mousePress(bar, left, no_key, places[0])
        QTest.mouseMove(bar, places[1])
        it_is_ready(before)
        assert p.mode == "shot" and p.media.playbackState() != Playing
        QTest.mouseRelease(bar, left, no_key, places[1])
        assert s.end < end - 0.5
        it_comes()
        w._undo()
        assert s.end == end
        # The same with a box open, like the one with the free music, where a song may be playing.
        _, before = pressed()
        box = QDialog(w)
        box.setModal(True)
        box.show()
        it_is_ready(before)
        assert p.mode == "shot"
        box.close()
        it_comes()
        # Back on the first page nothing plays. It is there when one comes back and presses again.
        _, before = pressed()
        w._back()
        it_is_ready(before)
        assert w.pages.currentIndex() == 0 and p.mode is None and p.media.playbackState() != Playing
        w.last_btn.click()
        events()
        assert w.pages.currentIndex() == 2 and p.mode is None
        n = w.preview_n
        w.preview_btn.click()
        it_comes()
        assert w.preview_n == n
    finally:
        render.render = real
        go.set()
    for s in (last, other):
        if not s.enabled:
            w._toggle_shot(s)
    print("ok   asked for, the Preview comes whatever is changed meanwhile, but not under the mouse or out of sight")


def looking_through(w):
    """Dragged along the timeline, the mouse shows the picture at each moment, standing still: from clip to clip, or in
    the Preview, which then plays on if it was playing."""
    p, tl, act, seen = w.player, w.timeline, w.edit.active(), []
    p.video.item.videoSink().videoFrameChanged.connect(
        lambda f: f.isValid() and seen.append((p.source, f.startTime() / 1e6)))
    left, no_key = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier

    def at(t):
        return QPointF(tl._x(t), 30).toPoint()

    def middle(n) -> float:
        return (w._spans[n].start + w._spans[n].end) / 2

    def drag(a, b, steps=30, let_go=True):
        QTest.mousePress(tl, left, no_key, at(a))
        for k in range(steps + 1):
            t = a + (b - a) * k / steps
            QTest.mouseMove(tl, at(t))
            events(2)
            assert abs(tl.playhead - t) < 0.1 and not p.media.isPlaying(), (tl.playhead, t)       # (the line is under the mouse)
        if let_go:
            QTest.mouseRelease(tl, left, no_key, at(b))
            events(2)
        return tl._t(at(b).x())

    # From clip to clip: every shot on the way is seen, and it ends at the very picture where the mouse is let go.
    p.release()
    w._select(act[1])
    t = drag(middle(1), middle(8), 90)
    base.wait(lambda: p._next_still is None and not p._still_due.isActive(), "the last picture", 5)
    events(20)
    clips = {f for f, _ in seen}
    want = {proxies.proxy_path(act[n].clip) for n in range(1, 9)}
    assert len(clips & want) >= len(want) - 1, (len(clips), len(want))
    s, moment = line(w)
    assert s is act[8] is w.selected and p.mode == "shot" and not p.media.isPlaying() and abs(tl.playhead - t) < 0.02
    assert seen[-1][0] == proxies.proxy_path(s.clip) and abs(seen[-1][1] - moment) < 0.05, (seen[-1], moment)
    assert w.strip.place[0] is s and 60 < w.strip.place[1] < 132, w.strip.place        # (its tile is marked half way, and in view)
    assert w.strip.viewport().rect().contains(tile(w, s).center()) and "in the video" in p.caption.text()
    seen.clear()                                            # the play button goes on from there, to the shot's end
    p.toggle()
    base.wait(lambda: p.place > moment + 0.3, "playing on", 5)
    assert p.media.isPlaying() and min(x for _, x in seen) > moment - 0.05, (seen[:3], moment)
    p.media.pause()
    # The Preview begins where the line was put, not at the beginning of the shot there.
    t = drag(middle(5), middle(6) + 0.4)
    w.preview_btn.click()
    base.wait(lambda: p.preview_playing and there_is_a_picture(w), "the Preview", 60)
    assert t - 0.1 < tl.playhead < t + 1.5, (tl.playhead, t)
    # In the Preview: it stands still while the mouse is down, and plays on from there after it.
    t = drag(middle(2), middle(7), let_go=False)
    assert w.selected is act[7] and p.mode == "preview" and p.place > w._spans[7].start
    QTest.mouseRelease(tl, left, no_key, at(middle(7)))
    base.wait(lambda: p.media.isPlaying() and p.place > middle(7) + 0.3, "playing on", 5)
    assert tl.playhead < t + 2
    QTest.mouseClick(tl, left, no_key, at(middle(3)))       # (a click: the same)
    base.wait(lambda: p.media.isPlaying() and middle(3) + 0.2 < p.place < middle(3) + 2, "playing on", 5)
    p.media.pause()
    t = drag(middle(4), middle(1))
    events(20)
    assert not p.media.isPlaying() and p.mode == "preview" and abs(tl.playhead - t) < 0.02
    p.toggle()
    base.wait(lambda: p.media.isPlaying() and t + 0.2 < p.place < t + 2, "playing on", 5)
    # The bar under the picture: a click goes there.
    p.media.pause()
    bar = p.slider
    QTest.mouseClick(bar, left, no_key, QPointF(bar.width() * 0.6, bar.height() / 2).toPoint())
    events(20)
    assert abs(p.place / w.edit.total() - 0.6) < 0.02 and not p.media.isPlaying() and abs(tl.playhead - p.place) < 0.05
    # A part of the same shot, before and after its colours: the shot under the mouse is compared.
    p.compare_btn.click()
    assert p.mode == "shot" and p.comparing and not p.media.isPlaying()
    QTest.mouseClick(tl, left, no_key, at(middle(4)))
    assert p.comparing and w.selected is act[4] and "Shot 5 from" in p.caption.text()
    base.wait(lambda: p.media.isPlaying() and tl.playhead > middle(4) + 0.2, "playing on", 5)
    p.media.pause()
    drag(middle(4), middle(2))
    assert p.comparing and w.selected is act[2] and "Shot 3 from" in p.caption.text()
    p.compare_btn.click()
    assert p.mode == "preview" and not p.comparing and not p.media.isPlaying() and abs(p.place - middle(2)) < 0.1
    print("ok   dragging along the timeline looks through the video, from clip to clip or in the Preview")


def the_row_comes_along(w):
    """The shot the Preview is in is marked in the row, which comes along with it; unless it was scrolled elsewhere."""
    p, strip, bar, act = w.player, w.strip, w.strip.horizontalScrollBar(), w.edit.active()
    whole = strip.viewport().rect()

    def into(n):                                            # plays from just before shot n+1 into it
        p.media.pause()
        p.seek(w._spans[n].start - 0.4)
        base.wait(lambda: strip.place is not None and strip.place[0] is act[n - 1], "the shot before", 5)
        return lambda: (p.toggle(), base.wait(lambda: strip.place[0] is act[n] and p.place > w._spans[n].start, "the shot", 5),
                        p.media.pause(), events())
    n = next(n for n in range(3, len(act)) if tile(w, act[n]).center().x() > whole.width()) if bar.value() == 0 else 7
    go = into(n)
    bar.setValue(0)
    bar.setValue(max(0, tile(w, act[n]).center().x() - whole.width() - 10))         # (the shot before it is in view, it isn't)
    was = bar.value()
    assert whole.intersects(tile(w, act[n - 1])) and not whole.contains(tile(w, act[n]).center())
    go()
    assert whole.contains(tile(w, act[n])) and bar.value() > was
    go = into(n)
    bar.setValue(bar.maximum() if n < len(act) / 2 else 0)
    was = bar.value()
    assert not whole.intersects(tile(w, act[n - 1]))
    go()
    assert bar.value() == was
    print("ok   the shot the Preview is in is marked, and the row comes along with it")


def no_copy_yet(w):
    """A shot whose clip has no small copy yet: a still from it, instead of the shot before playing on under its name."""
    p, act = w.player, w.edit.active()
    s = act[6]
    w._select(act[2], play=True)
    base.wait(lambda: p.media.isPlaying(), "a shot", 5)
    copy = proxies.proxy_path(s.clip)
    p.release()
    away = copy.with_suffix(".away")
    copy.rename(away)
    try:
        w._select(act[2], play=True)
        base.wait(lambda: p.media.isPlaying(), "a shot", 5)
        w._select(s, play=True)
        events()
        assert p.stands_in and p.mode is None and not p.media.isPlaying() and p.video.kept.isVisible()
        assert "still being made" in p.caption.text() and not p.video.kept.pixmap().isNull()
        assert line(w)[0] is s and abs(line(w)[1] - s.start) < 0.05
        p.toggle()                                          # (nothing to play)
        w._copy_made()
        assert p.stands_in and not p.media.isPlaying()
        x = w._spans[6]
        QTest.mouseClick(w.timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         QPointF(w.timeline._x(x.start + 1.5), 30).toPoint())
        assert p.stands_in and abs(line(w)[1] - s.start - 1.5 * s.speed) < 0.1
    finally:
        away.rename(copy)
    w._copy_made()                                          # it has been made: the shot itself, standing still
    base.wait(lambda: there_is_a_picture(w), "the shot", 5)
    assert p.mode == "shot" and not p.stands_in and not p.media.isPlaying() and abs(line(w)[1] - s.start - 1.5 * s.speed) < 0.1
    p.toggle()
    base.wait(lambda: p.media.isPlaying() and p.place > s.start + 1.7 * s.speed, "playing", 5)
    p.media.pause()
    print("ok   a shot without a small copy is shown as a still, and plays when there is one")


def speeds(w):
    p = w.player
    s = w.edit.active()[4]
    w._select(s, play=True)
    base.wait(lambda: p.media.isPlaying() and p.place > s.start + 0.3, "the shot", 10)
    assert w.speed_slider.isVisible() and w.speed_box.isVisible() and w.speed_box.value() == s.speed
    # Typed (with a comma, as in Finland): the shot plays at just that speed at once, from where it is.
    w.speed_box.setFocus()
    w.speed_box.selectAll()
    QTest.keyClicks(w.speed_box, "1,35")
    w.refresh()                                              # (something else becoming known takes nothing away)
    assert w.speed_box.lineEdit().text().startswith("1.35") and s.speed_set is None
    at = p.place
    QTest.keyClick(w.speed_box, Qt.Key.Key_Return)
    plays_at = lambda v: abs(p.media.playbackRate() - v) < 1e-6      # noqa: E731 - (Qt rounds it a little)
    assert plays_at(1.35) and s.speed_set is None, (p.media.playbackRate(), s.speed_set)
    base.wait(lambda: s.speed_set is not None, "the edit", 5)
    assert s.speed == s.speed_set == 1.35 and plays_at(1.35) and p.place >= at and p.media.isPlaying()
    assert p.window_ == (s.start, s.end) and "1.35×" in w.speed_label.text() and "set by you" in w.speed_label.text()
    t, at = time.perf_counter(), p.place
    base.wait(lambda: p.place > at + 1.2 or not p.media.isPlaying(), "a while", 10)
    rate = (p.place - at) / (time.perf_counter() - t)
    assert 1.15 < rate < 1.55, rate
    # Every step of the slider is a speed of its own; faster than there is footage for, the shot gets shorter.
    long = s.length
    for v in (1.4, 0.95, 4.0):
        w.speed_slider.setValue(edits.speedmod.BY_HAND.index(v))
        assert w.speed_box.value() == v
        base.wait(lambda: s.speed_set == v, "the edit", 5)
        assert s.speed == v and abs(s.source_length - v * s.length) < 1e-3
        w._spans = edits.spans(w.edit)
    assert s.speed_short and s.length < long - 0.5 and "shorter" in w.speed_label.text(), (s.length, long, w.speed_label.text())
    # In the Preview it plays at that speed too.
    n = w.preview_n
    w.preview_btn.click()
    base.wait(lambda: p.mode == "preview" and p.media.isPlaying() and w.preview_n >= n, "the Preview", 120)
    x = next(x for x in w._shown.spans if x.shot is s)
    assert x.speed == 4.0 and abs((x.end - x.start) - s.source_length / 4) < 1e-6 and line(w)[0] is s
    # Another shot chosen right after the slider was moved: the one it was moved for gets the speed.
    other = w.edit.active()[2]
    w.speed_slider.setValue(edits.speedmod.BY_HAND.index(2.0))
    w._select(other)
    assert s.speed_set == 2.0 and other.speed_set is None and w.speed_box.value() == other.speed
    w._undo()
    assert s.speed_set != 2.0
    # Undo while the slider is still on its way takes that speed back, and the shot plays as it did.
    w._select(s, play=True)
    base.wait(lambda: p.mode == "shot" and p.media.isPlaying(), "the shot", 10)
    was = s.speed
    w.speed_slider.setValue(edits.speedmod.BY_HAND.index(0.3))
    assert plays_at(0.3) and s.speed == was
    w._undo()
    assert s.speed == was and plays_at(was) and w.speed_box.value() == was and not w.speed_timer.isActive()
    print("ok   a shot plays at just the speed it was set to")


def another_style(w):
    """With other shot lengths the moments are picked again: every shot is a new one. One stays at the same place all
    the same: at the moment filmed nearest to where one was."""
    p, moment = w.player, edits.viewmod.real_time

    def away(s, clip, t) -> float:
        """How far from a moment a shot was filmed, in seconds."""
        begins = moment(s.clip, s.start)
        return max(0.0, begins - moment(clip, t), moment(clip, t) - begins - s.source_length)

    def nearest(clip, t) -> float:
        return min(away(s, clip, t) for s in w.edit.active())
    s = w.edit.active()[6]
    w._select(s, play=True)
    base.wait(lambda: p.mode == "shot" and p.media.isPlaying(), "the shot", 10)
    p.media.pause()
    was, middle = list(w.edit.shots), (s.start + s.end) / 2

    def picked():
        base.wait(lambda: not w._picking and not w._repick_timer.isActive() and w.edit.shots[0] not in was, "the moments", 30)
    w._set_style(replace(styles.PRESETS["calm"], shortest=7.0, longest=10.0))
    picked()
    assert not any(o in was for o in w.edit.shots) and w.selected in w.edit.active()
    assert away(w.selected, s.clip, middle) == nearest(s.clip, middle), (number(w, w.selected), w.selected.clip.name, s.clip.name)
    base.wait(lambda: there_is_a_picture(w), "its picture", 10)
    assert p.mode == "shot" and p.window_ == (w.selected.start, w.selected.end) and p.media.playbackState() != Playing
    assert line(w)[0] is w.selected and w.strip.currentItem().data(Qt.ItemDataRole.UserRole) is w.selected
    # Undo brings the old shots back: there, too, the one at that place is chosen.
    there = w.selected
    w._undo()
    assert w.edit.shots == was and w.selected in w.edit.active() and w.selected.clip is there.clip
    assert away(w.selected, there.clip, (there.start + there.end) / 2) < 8 and line(w)[0] is w.selected
    # And the Preview, standing still in the middle of the video, stands still at about the same moment of the new one.
    n = w.preview_n
    w.preview_btn.click()
    base.wait(lambda: p.mode == "preview" and p.media.isPlaying() and not w.is_busy("preview"), "the Preview", 120)
    p.media.pause()
    p.seek(w._spans[8].start + 1.0)
    base.wait(lambda: abs(p.media.position() / 1000 - w._spans[8].start - 1.0) < 0.05, "shot 9", 5)
    x, n = w._spans[8], w.preview_n
    w._set_style(replace(styles.PRESETS["calm"], shortest=7.0, longest=10.0))
    picked()
    base.wait(lambda: w.preview_n > n and not w.is_busy("preview") and w._shown is w.preview_ready and there_is_a_picture(w),
              "the new Preview", 120)
    shot, t = line(w)
    assert p.media.playbackState() == Paused and away(shot, x.shot.clip, x.clip_from + 1.0) == nearest(x.shot.clip, x.clip_from + 1.0)
    if away(shot, x.shot.clip, x.clip_from + 1.0) == 0:
        assert abs(t - x.clip_from - 1.0) < 0.1
    w._undo()
    assert w.edit.shots == was
    print("ok   with other shot lengths one stays at the same moment")


def an_older_edit(w):
    """Until version 0.23 a shot set to 1.5x played at 1.3x when its clip had no more footage for its length."""
    s = w.edit.active()[4]
    w._set_speed(s, None)
    n, long = number(w, s) - 1, s.length
    s.speed_set, s.speed, s.speed_why = 1.5, 1.3, "hand"
    s.start = min(s.start, s.clip.duration - 1.5 * long - 0.5)
    s.end = s.start + 1.3 * long
    others = [(o.clip.name, round(o.start, 3), round(o.end, 3)) for o in w.edit.active() if o is not s]
    f = HOME / "older.reelcut"
    project.save({**w._edit_now(), "saved": "2026-12-25T10:00:00"}, f)
    w.open_edit(f)
    base.wait(lambda: w.reopened and w.pages.currentIndex() == 2 and base.quiet(w), "the edit", 120)
    s = w.edit.active()[n]
    assert s.speed == s.speed_set == 1.5 and abs(s.source_length - 1.5 * s.length) < 1e-3
    assert abs(s.length - long) < 0.01 or s.speed_short and 0.8 * long < s.length < long, (s.length, long)
    assert [(o.clip.name, round(o.start, 3), round(o.end, 3)) for o in w.edit.active() if o is not s] == others
    assert f"Shot {n + 1} now plays at just the speed you set" in w.folder_label.text(), w.folder_label.text()
    w._select(s)
    assert w.speed_label.text().startswith("1.5× as fast") and w.history.back() is None      # (nothing to undo)
    print("ok   an edit from an older version plays at the speed that was set")


def the_list_of_clips(w):
    """On the first page: clips can be taken off the list one after the other, without it jumping to its top."""
    def key(k):
        QTest.keyClick(box, k)
        events(4)

    def on_top():
        return box.itemAt(1, 1).data(0, Qt.ItemDataRole.UserRole)
    w._back()
    box = w.clip_list
    was = box.paths()
    box.setMinimumHeight(0)
    box.setFixedHeight(box.header().height() + 5 * box.visualItemRect(box.topLevelItem(0)).height() + 8)
    events()
    n = len(was)
    assert n >= 11 and box.verticalScrollBar().maximum() > 0, n
    box.setFocus()
    box.setCurrentItem(box.topLevelItem(n - 4))
    box.scrollToItem(box.topLevelItem(n - 6), box.ScrollHint.PositionAtTop)
    events()
    top = on_top()
    assert top == was[n - 6]
    for k in (n - 4, n - 3):                                # one after the other: the next one is chosen each time
        assert box.selected_paths() == [was[k]], (box.selected_paths(), was[k])
        key(Qt.Key.Key_Delete)
        assert was[k] not in w.clips and was[k] not in box.paths()
    assert box.selected_paths() == [was[n - 2]] and on_top() in (top, was[n - 7]), on_top()     # (the list got shorter)
    assert box.viewport().rect().contains(box.visualItemRect(box.currentItem()).center())
    key(Qt.Key.Key_Up)                                      # the arrow keys go on from there
    assert box.selected_paths() == [was[n - 5]]
    key(Qt.Key.Key_End)
    key(Qt.Key.Key_Delete)                                  # the last one: then the one before it
    assert box.selected_paths() == [was[n - 2]]
    # Two that are chosen stay so while others come on the list, and the list stays where it is
    box.setCurrentItem(box.topLevelItem(3))
    box.topLevelItem(4).setSelected(True)
    box.scrollToItem(box.topLevelItem(3), box.ScrollHint.PositionAtTop)
    events()
    chosen, top = box.selected_paths(), on_top()
    assert len(chosen) == 2
    w._add_paths([Path(was[n - 1]), Path(was[n - 4])])
    base.wait(lambda: len(w.clips) == n - 1 and not w._adding, "the clips on the list")
    events()
    assert box.selected_paths() == chosen and on_top() == top
    assert [p for p in was if p != was[n - 3]] == box.paths()
    w._remove_clips(list(w.clips))
    assert not box.paths() and not box.selected_paths()
    print("ok   clips are taken off the list without it jumping to its top")


def main():
    w = start()
    the_row_of_shots(w)
    the_preview(w)
    looking_through(w)
    the_row_comes_along(w)
    no_copy_yet(w)
    speeds(w)
    asked_for(w)
    another_style(w)
    an_older_edit(w)
    the_list_of_clips(w)
    w.close()


if __name__ == "__main__":
    try:
        main()
        print("All checks passed")
    finally:
        for d in (HOME, base.HOME):
            shutil.rmtree(d, ignore_errors=True)
