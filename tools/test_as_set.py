"""Tests that a shot plays in the window the way it is set: its brightness, blacks and warmth, the looks and the sliders are
on every picture while it plays, and "Before / after" is a line across that same picture, playing or not. With the real
window, small made-up clips and a stand-in for the AI, in a throw-away folder.

    python tools/test_as_set.py
"""
import shutil
import time
from dataclasses import replace

import test_place as place  # (first: a Reelcut folder of its own)
import test_open_edit as base
import numpy as np
from PySide6.QtGui import QImage

from reelcut import edit as edits, film, light, looks, proxies, widgets

events = place.events


def dots(image: QImage) -> np.ndarray:
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1)[:, :3 * image.width()].reshape(
        image.height(), image.width(), 3).astype(float)


def settled(w) -> bool:
    """Everything that was changed is in the picture that stands there."""
    p = w.player
    return not (w.change_timer.isActive() or w.settle_timer.isActive() or p.as_set._busy or p.as_set._next is not None
                or p._awaits or p._still_due.isActive() or p._look_due.isActive())


def filmed(w) -> np.ndarray:
    """The picture that stands there, as Qt's player gives it."""
    return dots(w.player.video.item.videoSink().videoFrame().toImage())


def seen(w) -> np.ndarray:
    return dots(w.player.video.as_set.pixmap().toImage())


def wanted(w, s, rgb: np.ndarray, more: float = 0.0) -> np.ndarray:
    """The same picture as it has to be, worked out the slow and exact way (every fourth dot)."""
    stops, black = s.correction(w.edit.even_light)
    g = w.grade
    v = light.preview_curve(rgb[::4, ::4] / 255, s.clip.colour, stops + g.exposure + more, black, g.exposure > 0.01)
    return np.clip(looks.apply(v, replace(g, exposure=0.0), s.warmth, s.blacks), 0, 1) * 255


def is_as_set(w, s):
    base.wait(lambda: settled(w), "the picture as it is set", 5)
    was, now = filmed(w), seen(w)
    off, changed = np.abs(now[::4, ::4] - wanted(w, s, was)).mean(), np.abs(now - was).mean()
    assert off < 1.5 and changed > 4, (off, changed)
    assert abs(w.player.video._time - w.player.video.item.videoSink().videoFrame().startTime() / 1e6) < 1e-6


def a_shot_plays_as_it_is_set(w):
    p, s = w.player, w.edit.active()[3]
    w._select(s)
    s.warmth, s.blacks = 0.5, -0.6
    w.refresh()
    keys = []
    p.as_set.done.connect(lambda made: keys.append(made[2]))
    w._select(s, play=True)
    base.wait(lambda: p.media.isPlaying() and p.place > s.start + 0.3, "playing", 10)
    assert p.video.as_set.isVisible() and not p.video.item.isVisible() and not p.comparing
    keys.clear()
    began = time.time()
    while time.time() < began + 1 and p.media.isPlaying():
        events(1)
    assert len(keys) > 12 * s.speed * (time.time() - began) and keys == sorted(keys), len(keys)      # (it plays, no slide show)
    p.media.pause()
    events()
    is_as_set(w, s)
    # A slider moved while it plays: seen at once, it plays on, and nothing else comes in its place.
    w._select(s, play=True)
    base.wait(lambda: p.media.isPlaying() and p.place > s.start + 0.2, "playing", 10)
    w.blacks.setValue(-100)
    w.grade_sliders["saturation"][0].setValue(60)
    events(20)
    assert p.media.isPlaying() and p.mode == "shot" and not p.comparing and p.stack.currentWidget() is p.video
    p.media.pause()
    events()
    is_as_set(w, s)
    # ... and while it stands still: the same picture, with other colours.
    was, at = seen(w), p.place
    w.warm.setValue(-20)
    base.wait(lambda: settled(w) and np.abs(seen(w) - was).mean() > 3, "the warmth", 5)
    assert not p.media.isPlaying() and p.place == at and not p.comparing
    is_as_set(w, s)
    # Another shot has its own settings, and nothing of this one's.
    other = w.edit.active()[5]
    w.grade_reset.click()
    other.exposure, other.warmth = 1.0, 0.4
    w._select(other, play=True)
    base.wait(lambda: p.media.isPlaying() and p.place > other.start + 0.2, "playing", 10)
    p.media.pause()
    events()
    is_as_set(w, other)
    print("ok   a shot plays with what is set for it, and a slider changes it as it plays")


def before_and_after(w):
    p, act = w.player, w.edit.active()
    s, side = act[3], p.sides
    s.warmth, s.blacks = 0.5, -0.6
    w._select(s, play=True)
    base.wait(lambda: p.media.isPlaying() and p.place > s.start + 0.2, "playing", 10)
    at = p.place
    p.compare_btn.click()
    assert p.comparing and p.mode == "shot" and p.media.isPlaying() and p.stack.currentWidget() is side     # (at once)
    assert p.slider.isEnabled() and "Shot 4 from" in p.caption.text()
    base.wait(lambda: p.place > at + 0.3, "playing on", 5)
    assert p.media.isPlaying() and p.comparing
    p.toggle()                                              # the play button: it stops and goes on, with the line there
    events()
    assert not p.media.isPlaying() and p.comparing
    base.wait(lambda: settled(w), "the picture", 5)
    assert np.array_equal(dots(side.before.toImage()), filmed(w)) and np.array_equal(dots(side.after.toImage()), seen(w))
    is_as_set(w, s)
    at = p.place
    p.toggle()
    base.wait(lambda: p.place > at + 0.2, "playing on", 5)
    assert p.media.isPlaying() and p.comparing and p.stack.currentWidget() is side
    # Another shot, clicked: it plays, before and after as well. To its end, and again from its beginning.
    other = act[4]
    w._select(other, play=True)
    base.wait(lambda: p.media.isPlaying() and p.place > other.start + 0.2, "the other shot", 10)
    assert p.comparing and p.stack.currentWidget() is side and "Shot 5 from" in p.caption.text()
    base.wait(lambda: p.over, "its end", 20)
    assert p.comparing and not p.media.isPlaying()
    p.toggle()
    base.wait(lambda: p.media.isPlaying() and other.start < p.place < other.start + 1, "from the beginning", 5)
    p.next_btn.click()
    base.wait(lambda: p.window_[0] == act[5].start and p.media.isPlaying() and p.place > act[5].start + 0.2, "the next one", 10)
    assert p.comparing and w.selected is act[5] and "Shot 6 from" in p.caption.text()
    # A slider changes what is at the right of the line. What is at its left stays as it was filmed.
    p.media.pause()
    base.wait(lambda: settled(w), "the picture", 5)
    left, right = dots(side.before.toImage()), dots(side.after.toImage())
    w.warm.setValue(20)
    base.wait(lambda: settled(w) and np.abs(dots(side.after.toImage()) - right).mean() > 3, "the warmth", 5)
    assert np.array_equal(dots(side.before.toImage()), left)
    # What its steadying leaves of the picture, at both sides.
    p.video.set_steadied(lambda t: (1.25, 0.05, 0.0))
    r = side.part()
    assert abs(r.width() - 0.8) < 1e-9 and abs(r.left() - 0.15) < 1e-9 and abs(r.top() - 0.1) < 1e-9, r
    assert abs(side.image().width() - 0.8 * side.after.width()) < 2
    p.video.set_steadied(None)
    # Let go: the same shot goes on by itself.
    p.toggle()
    events()
    p.compare_btn.click()
    events()
    assert not p.comparing and p.media.isPlaying() and p.mode == "shot" and p.stack.currentWidget() is p.video
    assert "Shot from" in p.caption.text()
    p.media.pause()
    print("ok   before and after is a line across the shot, which plays and stops as ever")


def from_the_preview(w):
    """The Preview has everything in it already: before and after, the shot it is at is shown in its place."""
    p = w.player
    w._select(w.edit.active()[3])
    w.preview_btn.click()
    base.wait(lambda: p.preview_playing and place.there_is_a_picture(w), "the Preview", 90)
    assert p.video.item.isVisible() and not p.video.as_set.isVisible()          # (nothing is put on it twice)
    was = w.selected.warmth
    w.warm.setValue(-4)                                     # (it is playing: it isn't taken away)
    events(20)
    assert w.selected.warmth == -0.2 != was and not w.change_timer.isActive()
    assert p.preview_playing and not p.comparing
    base.wait(lambda: not w.is_busy("preview") and not w.preview_timer.isActive() and not w.settle_timer.isActive()
              and w._shown is w.preview_ready, "the Preview as it is now", 90)
    p.media.pause()
    p.seek((w._spans[4].start + w._spans[4].end) / 2)
    base.wait(lambda: w._line[0] is not None and abs(w._line[0] - p.place) < 0.05, "there", 5)
    events(20)
    was, s = w._line[0], w._spans[4].shot
    p.compare_btn.click()
    assert p.mode == "shot" and p.comparing and not p.media.isPlaying() and w.selected is s
    base.wait(lambda: settled(w) and p.stack.currentWidget() is p.sides, "the shot there", 5)
    assert abs(w._line[0] - was) < 0.05 and np.array_equal(dots(p.sides.before.toImage()), filmed(w))
    p.toggle()
    base.wait(lambda: p.media.isPlaying() and w._line[0] > was + 0.3, "it plays", 5)
    p.media.pause()
    events()
    was = w._line[0]
    p.compare_btn.click()                                   # let go: the Preview again, at the same moment
    assert p.mode == "preview" and not p.comparing and not p.media.isPlaying()
    base.wait(lambda: place.there_is_a_picture(w), "the Preview", 10)
    assert abs(p.place - was) < 0.15 and p.video.item.isVisible() and not p.video.as_set.isVisible(), (p.place, was)
    # Something changed while it stands still: the chosen shot shows it at once, before and after.
    w._select(w._spans[2].shot)
    w.blacks.setValue(-70)
    base.wait(lambda: p.comparing and settled(w) and p.stack.currentWidget() is p.sides, "what the blacks do", 10)
    assert p.mode == "shot" and not p.media.isPlaying() and "Shot 3 from" in p.caption.text()
    s, rgb, now = w._spans[2].shot, dots(p.sides.before.toImage()), dots(p.sides.after.toImage())[::4, ::4]
    want = wanted(w, s, rgb)
    s.blacks = 0.0
    assert np.abs(now - want).mean() < 1.5 and wanted(w, s, rgb).mean() > want.mean() + 1, (now.mean(), want.mean())
    s.blacks = -0.7
    p.compare_btn.click()
    assert p.mode == "preview" and not w._over_preview
    # A shot that is clicked meanwhile isn't taken away for the Preview.
    p.compare_btn.click()
    base.wait(lambda: p.mode == "shot", "the shot", 5)
    w._select(w._spans[1].shot, play=True)
    p.compare_btn.click()
    assert p.mode == "shot" and not p.comparing
    p.media.pause()
    # Another part of a clip, drawn in its bar while the Preview shows: with the looks, and nothing that is set by hand.
    w.preview_btn.click()
    base.wait(lambda: p.preview_playing, "the Preview", 90)
    p.media.pause()
    s = w.selected
    s.warmth = 1.0
    w._set_grade(looks.Grade(saturation=0.8))
    w._part_drawn("start", 12.0, 14.0)
    base.wait(lambda: settled(w) and p.mode == "shot", "the picture there", 10)
    new = edits.another_part(s, 12.0, 14.0)
    new.auto_light = s.auto_light
    assert abs(p.video._time - 12) < 0.1 and not p.media.isPlaying()
    is_as_set(w, new)
    w._set_grade(looks.Grade())
    w.refresh()
    print("ok   before and after from the Preview, and back to it at the same moment")


def a_tall_video(w):
    """Before and after, it shows what the tall video keeps."""
    p, s = w.player, w.edit.active()[2]
    w.shape_box.setCurrentIndex(w.shape_box.findData("tall"))
    w._select(s, play=True)
    base.wait(lambda: p.media.isPlaying() and p.place > s.start + 0.2, "playing", 10)
    p.media.pause()
    base.wait(lambda: settled(w), "the picture", 5)
    assert p.video.edge.isVisible()
    p.compare_btn.click()
    r, im = p.sides.picture(), p.sides.image()
    assert abs(r.width() / r.height() - 9 / 16) < 0.01 and abs(im.width() / im.height() - 9 / 16) < 0.01, (r, im.size())
    p.toggle()                                              # (and so while it plays)
    at = p.place
    base.wait(lambda: p.place > at + 0.3, "playing on", 5)
    p.media.pause()
    base.wait(lambda: settled(w), "the picture", 5)
    r, im = p.sides.picture(), p.sides.image()
    assert abs(r.width() / r.height() - 9 / 16) < 0.01 and abs(im.width() / im.height() - 9 / 16) < 0.01, (r, im.size())
    left = p.sides.part().left()
    w.place.setValue(100)
    assert p.sides.part().left() > left and abs(p.sides.part().right() - 1) < 1e-6
    p.compare_btn.click()
    w.place_auto.click()
    w.shape_box.setCurrentIndex(w.shape_box.findData("wide"))
    print("ok   a tall video's shots before and after show the window that is kept")


def no_copy_yet(w):
    """The still that stands in for a shot is as it is set too."""
    p, s = w.player, w.edit.active()[-1]
    # (the Preview is made from the small copies: none is being made while one of them is away, or it fails now and then)
    base.wait(lambda: not w.is_busy("preview") and not w.preview_timer.isActive() and not w.settle_timer.isActive(), "the Preview", 90)
    w.make_preview = lambda *a, **k: None
    s.warmth = 0.8
    copy = proxies.proxy_path(s.clip)
    p.release()
    away = copy.with_suffix(".away")
    copy.rename(away)
    try:
        w._select(s, play=True)
        events()
        assert p.stands_in and p.video.kept.isVisible() and not p.video.as_set.isVisible()
        still = np.asarray(w._still_of(s, s.start), float)
        now = dots(p.video.kept.pixmap().toImage())
        assert np.abs(now[::4, ::4] - wanted(w, s, still)).mean() < 1.5 and np.abs(now - still).mean() > 3
        p.compare_btn.click()
        assert p.comparing and p.stands_in and p.stack.currentWidget() is p.sides
        assert np.array_equal(dots(p.sides.before.toImage()), still) and np.array_equal(dots(p.sides.after.toImage()), now)
        w.warm.setValue(-20)
        base.wait(lambda: not w.change_timer.isActive(), "the warmth", 5)
        assert np.abs(dots(p.sides.after.toImage()) - now).mean() > 3 and p.comparing and p.stands_in
    finally:
        away.rename(copy)
        del w.make_preview
    w._copy_made()
    base.wait(lambda: settled(w) and p.mode == "shot", "the shot itself", 10)
    assert p.comparing and p.stack.currentWidget() is p.sides and not p.media.isPlaying()
    is_as_set(w, s)
    p.compare_btn.click()
    print("ok   a still that stands in for a shot is as it is set")


def a_look_that_is_gone(w):
    """The user's own .cube file was deleted: the shot is shown as it was filmed, and that is said, once."""
    p, s, said = w.player, w.edit.active()[3], []
    say, w._say = w._say, lambda text, *a: said.append(text)
    try:
        w._set_grade(looks.Grade(looks=((looks.OWN, 1.0),), lut="0123456789abcdef.cube", lut_name="Gone.cube"))
        w._select(s, play=True)
        base.wait(lambda: p.media.isPlaying() and p.place > s.start + 0.5, "playing", 10)
        p.media.pause()
        base.wait(lambda: settled(w), "the picture", 5)
        assert np.array_equal(seen(w), filmed(w)) and len(said) == 1 and "as it was filmed" in said[0], said
    finally:
        w._say = say
        w._set_grade(looks.Grade())
        s.warmth = 0.5
        w.refresh()
    base.wait(lambda: settled(w), "the picture", 5)
    is_as_set(w, s)
    print("ok   a look that can't be found doesn't stop a shot from playing")


def the_newest_comes_first():
    """What can't be done in time is left out, and nothing of a file that was left comes any more."""
    a, came = widgets.AsSet(), []
    a.done.connect(lambda made: came.append(made[2]))
    a.how = lambda rgb, t: (time.sleep(0.05), rgb)[1]
    im = QImage(64, 36, QImage.Format.Format_RGB888)
    im.fill(0)
    for k in range(20):
        a.picture((im, float(k)))
    base.wait(lambda: not a._busy, "them", 5)
    assert came == [0.0, 19.0], came
    came.clear()
    a.picture((im, 20.0))
    a.forget()
    a.picture((im, 1.0))
    base.wait(lambda: came and not a._busy, "the other file's", 5)
    events(10)
    assert came == [1.0], came
    print("ok   the newest picture comes first")


def main():
    the_newest_comes_first()
    w = place.start(copies=1)
    a_shot_plays_as_it_is_set(w)
    before_and_after(w)
    from_the_preview(w)
    a_tall_video(w)
    no_copy_yet(w)
    a_look_that_is_gone(w)
    assert not base.problems, base.problems
    w.close()


if __name__ == "__main__":
    try:
        main()
        print("All checks passed")
    finally:
        for d in (place.HOME, base.HOME):
            shutil.rmtree(d, ignore_errors=True)
