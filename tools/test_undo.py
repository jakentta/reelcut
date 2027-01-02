"""Tests for Undo and Redo: first the steps themselves, with made-up shots; then every control of the review
page in the real window, with small made-up clips, a made-up song and a stand-in for the AI, in a throw-away
folder. After Undo everything has to be exactly as it was, and after Redo exactly as it became.

    python tools/test_undo.py
"""
import shutil
import sys
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_open_edit as base  # noqa: E402 - (first: it sets the throw-away folder)
from PySide6.QtCore import QPoint, Qt, QTime  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from reelcut import edit, looks, sound, undo  # noqa: E402
from test_edit import DISSOLVES, make  # noqa: E402

NAMES = {"style": "the style", "song": "the music", "order": "the order", "length": "the length"}
CTRL, SHIFT = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier


# ---------------------------------------------------------------------------------- the steps
def made(n=8):
    e = make(n, DISSOLVES)
    e.length_mode, e.target = "target", 40.0
    edit.fit(e)
    return e, undo.History()


def look(e):
    return [(id(s), s.start, s.end, s.speed, s.enabled, s.locked, s.exposure) for s in e.shots], e.target, e.held, e.order


def test_back_and_forth():
    e, h = made()

    def note(t, by_itself=False, **options):
        h.note(undo.state(e, {}, options), by_itself, when=t)
    note(0)
    assert h.back() is None and h.forth() is None
    looks_, words = [look(e)], []
    s = e.active()[2]
    for t, (text, change) in enumerate((
            ("the end of shot 3", lambda: edit.pull(s, s.start, s.end + 2.0)),
            ("the start of shot 3", lambda: edit.pull(s, s.start + 1.0, s.end)),
            ("leaving out shot 1", lambda: setattr(e.active()[0], "user", False)),
            ("the speed of shot 2", lambda: edit.set_speed_by_hand(e, s, 0.5)),
            ("the start and end of shot 2", lambda: edit.let_go(s)))):
        edit.by_hand(e, s, change)
        note(10 * t + 10)
        looks_.append(look(e))
        words.append(undo.describe(*h.back(), NAMES)[0])
        want = "the start and end of shot 3" if text == "the end of shot 3" else text     # (it had none set before)
        assert words[-1] == want, (words[-1], want)
    for want in reversed(looks_[:-1]):
        assert h.go(-1).put_back() is e and look(e) == want
    assert h.back() is None
    for want in looks_[1:]:
        h.go(1).put_back()
        assert look(e) == want
    assert h.forth() is None
    # A new change after going back: what was taken back is gone.
    h.go(-1).put_back()
    h.go(-1).put_back()
    e.active()[0].exposure = 0.5
    note(100)
    assert h.forth() is None and len(h.states) == 5


def test_what_reelcut_does_itself_is_no_step():
    e, h = made()
    h.note(undo.state(e, {}, {}), when=0)
    s, free = e.active()[2], e.active()[5]
    edit.by_hand(e, s, lambda: edit.pull(s, s.start, s.end + 1.0))
    h.note(undo.state(e, {}, {}), when=10)
    free.speed, free.end, free.auto_light = 0.5, free.end - 1.0, (0.4, 0.0)      # (something was measured)
    h.note(undo.state(e, {}, {}), when=20)
    assert len(h.states) == 2
    # Even where it reaches a shot set by hand, when it is known to come from Reelcut
    s.end -= 0.1
    h.note(undo.state(e, {}, {}), by_itself=True, when=30)
    assert len(h.states) == 2
    now = look(e)
    h.go(-1).put_back()
    assert not s.locked and free.speed == 1.0 and free.auto_light == (0.4, 0.0)  # (the light stays measured)
    h.go(1).put_back()
    assert look(e) == now


def test_a_slider_is_one_step_and_two_ticks_are_two():
    e, h = made()

    def note(t):
        h.note(undo.state(e, {}, {}), when=t)
    note(0)
    s = e.active()[1]
    for i in range(10):
        s.warmth = 0.1 * (i + 1)
        note(5 + 0.3 * i)
    assert len(h.states) == 2
    s.warmth = 0.2                      # a while later: another step
    note(20)
    assert len(h.states) == 3
    s.warmth = 1.0                      # ... and at once back to where it was: none after all
    note(20.4)
    assert len(h.states) == 2 and h.at == 1, len(h.states)
    for t, i in ((30, 0), (30.2, 2), (30.4, 4)):
        e.shots[i].user = False
        note(t)
    assert len(h.states) == 5
    e.shots[4].user = None
    note(30.5)
    assert len(h.states) == 6           # (a tick there and back is two steps)


def test_no_more_than_a_hundred():
    e, h = made()
    for i in range(300):
        e.shots[0].user = bool(i % 2)
        h.note(undo.state(e, {}, {}), when=i * 10)
    assert len(h.states) == undo.MOST + 1 and h.at == undo.MOST


def test_every_value_of_a_shot_is_kept():
    # A new field of a shot is put back too, unless it is named as one that never changes.
    names = set(edit.EditShot.__dataclass_fields__)
    assert undo._FIXED <= names and undo._KNOWN <= set(edit.Edit.__dataclass_fields__)
    assert {"start", "end", "user", "auto", "locked", "exposure", "warmth", "blacks", "speed", "speed_set", "window_at",
            "unpulled", "note", "sound", "volume", "steadied"} <= set(undo._VALUES)


# ---------------------------------------------------------------------------------- the window
def make_song(name: str, bpm: float, seconds: float) -> Path:
    """A drum on every beat, lower on the first of four."""
    rate = 22050
    t = np.arange(int(rate * seconds)) / rate
    x = np.zeros_like(t)
    for k, at in enumerate(np.arange(0.2, seconds - 0.3, 60 / bpm)):
        i = int(at * rate)
        n = np.arange(int(0.12 * rate)) / rate
        x[i:i + len(n)] += np.sin(2 * np.pi * (70 if k % 4 == 0 else 220) * n) * np.exp(-n * 40) * (1.0 if k % 4 == 0 else 0.6)
    f = base.HOME / name
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 30000).astype("<i2").tobytes())
    return f


def everything(w):
    """The open edit as it would be saved, and every choice remembered for the next video."""
    now = w._controls()
    return w._edit_now(), {k: str(v) for k, v in now["settings"].items()}, now["boxes"], w._exact, w.music_label.text()


def in_the_window():
    clips = base.with_sound(base.make_clips())
    sound.SpeechFinder = lambda: None                   # (someone speaks in every clip that has sound)
    sound.speech = lambda clip, finder=None, cancel=None: [(1.0, 15.0)] if clip.audio else []
    song, other = make_song("song.wav", 120, 45), make_song("other.wav", 100, 60)
    w = base.window()
    w._add_paths(clips)
    base.wait(lambda: len(w.clips) == 3 and w.go_btn.isEnabled(), "the clips")
    w.start_analysis()

    def calm():
        return base.quiet(w) and not w.is_busy("music") and not w.is_busy("follow") and not w._repick_timer.isActive() and not w._picking \
            and not w.settle_timer.isActive() and not w.note_timer.isActive() and not w.speed_timer.isActive() \
            and w.target_box.settled
    base.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and calm(), "the first edit", 240)
    h = w.history
    assert len(h.states) == 1 and not w.undo_btn.isEnabled() and not w.redo_btn.isEnabled()
    assert len(w.edit.active()) >= 3
    print("ok   a new edit, measured and all: nothing to undo yet")

    def press(key, mods=CTRL):
        QTest.keyClick(w.focusWidget() or w, key, mods)
        for _ in range(5):
            base.qapp.processEvents()

    done = []

    def step(what, change, words):
        """`change` is exactly one step, called `words`; back and forth again everything is as it was."""
        h.settled()
        before, n = everything(w), h.at
        change()
        base.wait(calm, what)
        after = everything(w)
        assert after != before, f"{what}: nothing changed"
        assert h.at == n + 1 and h.forth() is None, (what, n, h.at)
        assert words in w.undo_btn.toolTip(), (what, w.undo_btn.toolTip())
        w.undo_btn.click()
        base.wait(calm, what)
        now = everything(w)
        assert now == before, (what, "undo", differ(now, before))
        assert h.at == n and w.redo_btn.isEnabled() and words in w.redo_btn.toolTip(), (what, w.redo_btn.toolTip())
        assert words in w.statusBar().currentMessage(), w.statusBar().currentMessage()
        w.redo_btn.click()
        base.wait(calm, what)
        now = everything(w)
        assert now == after, (what, "redo", differ(now, after))
        done.append((what, before, after))

    def differ(a, b):
        out = []
        for x, y in zip(a, b):
            if isinstance(x, dict):
                out += [(k, x.get(k), y.get(k)) for k in x.keys() | y.keys() if x.get(k) != y.get(k)]
            elif x != y:
                out.append((x, y))
        return out

    def combo(box, i):
        return lambda: box.setCurrentIndex(i)

    def shot(k):
        w._select(w.edit.active()[k])
        return w.selected

    # 1. The shots
    s = shot(1)
    step("pull", lambda: w._trimmed(s.start + 0.5, s.end - 0.6), "the start and end of shot 2")
    step("pull the end", lambda: w._trimmed(s.start, s.end + 0.4), "the end of shot 2")
    step("let Reelcut decide", w.untrim.click, "the start and end of shot 2")
    step("brightness", lambda: w.bright.setValue(7), "the brightness of shot 2")
    step("Reelcut's brightness", w.bright_auto.click, "the brightness of shot 2")
    step("deeper blacks", lambda: w.blacks.setValue(-35), "the blacks of shot 2")
    step("cooler", lambda: w.warm.setValue(-9), "the colour of shot 2")
    step("steadied", w.steady_tick.click, "the steadying of shot 2")
    step("more zoom", lambda: w.steady_zoom.setValue(12), "the steadying of shot 2")
    step("not steadied", w.steady_tick.click, "the steadying of shot 2")
    step("speed", lambda: w.speed_slider.setValue(2), "the speed of shot 2")
    step("Reelcut's speed", w.speed_auto.click, "the speed of shot 2")
    k = next(i for i, x in enumerate(w.edit.active()) if x.clip.audio)
    heard = shot(k)
    mine = f"the sound of shot {k + 1}"
    step("louder", lambda: w.own_sound.setValue(w.own_sound.value() + 6), mine)
    step("all of its sound", combo(w.own_sound_box, w.own_sound_box.findData("all")), mine)
    assert (heard.sound, heard.volume) == ("all", 1.4), (heard.sound, heard.volume)
    step("silent", combo(w.own_sound_box, w.own_sound_box.findData("off")), mine)
    step("Reelcut's sound", w.own_sound_auto.click, mine)
    shot(1)
    step("untick", lambda: w._toggle_shot(w.edit.active()[0]), "leaving out shot 1")
    out = next(x for x in w.edit.shots if x.user is False)
    step("tick", lambda: w._toggle_shot(out), "taking in shot")
    s = next(x for x in w.edit.active() if (w._select(x), w.clipbar._rooms())[1])
    room = w.clipbar._rooms()[-1]
    w._select(s)
    step("another part", lambda: w._add_part(room[0], room[0] + min(2.0, room[1] - room[0])), "adding shot")
    assert w.selected.kind == "hand" and w.selected.enabled and s.enabled, w.selected
    w._other_part(w._parts(w.selected).index(s))
    assert w.selected is s
    step("drag", lambda: w._reordered(w.strip.shots()[::-1]), "the order of the shots")
    step("another order", combo(w.order_box, w.order_box.findData("buildup")), "the order of the shots")
    print("ok   the shots: their start and end, brightness, colour, speed, sound, ticks and order")

    # 2. The options
    step("music", lambda: w._load_song(song, switch_to_song=True), "the music")
    assert w.song.beats is not None and w.edit.beat is not None and w._length_mode() == "picks"      # (shots were changed by hand)
    step("matching the song", lambda: w.len_song.setChecked(True), "the length of the video")
    step("a pull, and the video isn't as long any more", lambda: w._trimmed(w.selected.start, w.selected.end - 0.8), "shot")
    step("fitted again", w.fit_btn.click, "fitting the video to the song")
    step("nudge", lambda: w.beat_offset_box.setValue(30), "moving the beats")
    step("bars", w.bar_btn.click, "where the bars start")
    step("no beats", lambda: w.beat_box.setChecked(False), "“Cut on the beat”")
    step("beats", lambda: w.beat_box.setChecked(True), "“Cut on the beat”")
    step("up to 10 % faster", w.beat_speed_box.click, "“Up to 10 % faster")
    step("another song", lambda: w._load_song(other), "the music")
    step("typed length", lambda: w.target_box.setTime(QTime(0, 0, 13)), "the length of the video")
    step("how the music ends", lambda: w.end_cut.setChecked(True), "how the music ends")
    step("a pull, and the length follows", lambda: w._trimmed(w.selected.start, w.selected.end - 0.8), "shot")
    step("the same length once more", lambda: w.target_box.setTime(QTime(0, 0, 14)), "the length of the video")
    step("keep this length", w.pin_box.click, "“Keep this length when I change a shot”")
    step("a pull, and the others make up", lambda: w._trimmed(w.selected.start, w.selected.end - 0.5), "shot")
    step("all the good moments", lambda: w.len_picks.setChecked(True), "the length of the video")
    step("no music", w.no_music.click, "the music")
    step("music again", lambda: w._load_song(song), "the music")
    step("matching it", lambda: w.len_song.setChecked(True), "the length of the video")
    step("no music, so no such length", w.no_music.click, "the music")
    assert w._length_mode() == "picks"
    step("transitions", lambda: w.tick_boxes["circle"].setChecked(True), "the style")
    a = w.analysis
    step("a style that picks again", combo(w.preset_box, w.preset_box.findData("calm")), "the style")
    assert w.analysis is not a
    step("talking to the camera", lambda: w.talk_box.setChecked(not w.talk_box.isChecked()),
         "“Keep the parts where someone talks")               # (only there when someone does)
    step("shortest shot", lambda: w.shortest_box.setValue(w.shortest_box.value() + 1), "the style")
    for name in ("even", "hold", "steady", "slow", "fast"):
        box = w._boxes()[name]
        step(name, box.click, f"“{box.text()}”")
    w.rate_talk_box.setChecked(not w.rate_talk_box.isChecked())        # (only there with 100 fps clips)
    base.wait(calm, "rate_talk")
    step("rate", lambda: w.rate_box.setChecked(not w.rate_box.isChecked()), "“Half speed")
    step("sound", combo(w.sound_box, 1), "the sound from the clips")
    step("codec", combo(w.codec_box, 1), "the kind of file")
    step("tall", combo(w.shape_box, w.shape_box.findData("tall")), "the shape of the video")
    shot(0)
    step("its window", lambda: w.place.setValue(20), "the window of shot 1")
    step("Reelcut's window", w.place_auto.click, "the window of shot 1")
    step("size", combo(w.size_box, 1 - w.size_box.currentIndex()), "the size of the video")
    step("wide", combo(w.shape_box, w.shape_box.findData("wide")), "the shape of the video")
    step("a look", lambda: w.look_rows["warm"][0].setChecked(True), "the colours")
    step("another look too", lambda: w.look_rows["cinematic"][0].setChecked(True), "the colours")
    step("less of it", lambda: w.look_rows["warm"][1].setValue(40), "the colours")
    step("film", lambda: w.film_box.setChecked(True), "the colours")
    step("contrast", lambda: w.grade_sliders["contrast"][0].setValue(25), "the colours")
    step("blacks", lambda: w.grade_sliders["blacks"][0].setValue(-20), "the colours")
    cube = base.HOME / "mine.cube"
    cube.write_text("LUT_3D_SIZE 2\n" + "\n".join(f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    step("a .cube file", lambda: w.use_cube(cube), "the colours")
    assert w._cube[0] and w.grade.strength(looks.OWN) == 1.0
    step("title", lambda: w.title_edit.setText("One"), "the title")
    step("under it", lambda: w.subtitle_edit.setText("Two"), "the text under the title")
    step("end", lambda: w.end_edit.setText("Three"), "the text at the end")
    step("subtitles", lambda: w.said_tab.as_file.setChecked(True), "the subtitles as a file")
    step("in the picture", lambda: w.said_tab.in_picture.setChecked(True), "the subtitles in the picture")
    # The clips themselves (test_more_clips.py has the rest)
    more = clips[0].with_name("more.mp4")
    more.write_bytes(clips[0].read_bytes() + b"\x00\x00\x00\x08free")
    w._back()
    w._add_paths([more])
    base.wait(lambda: len(w.clips) == 4 and w.add_btn.isEnabled(), "another clip on the list")
    step("another clip", w.add_btn.click, "adding 1 clip")
    w._ask = lambda *a: "keep"

    def keep(change):
        w._back()
        change()
        w.go_btn.click()
    step("one clip less", lambda: keep(lambda: w._remove_clips([str(clips[1])])), "taking off 1 clip")
    step("other words", lambda: keep(lambda: w.interests.setPlainText("boats")), "looking for other moments")
    missing = {"pin", "talking", "on_beat", "beat_speed", "beats", "sound", "even", "hold", "steady", "slow", "fast", "rate",
               "shape", "size", "codec", "title", "subtitle", "end_text",
               "said_file", "said_picture"} ^ (w._boxes().keys() - {"rate_talk"})
    assert not missing, missing
    print(f"ok   every option ({len(done)} steps in all, each back and forth)")

    # 3. All the way back, and forth again
    n = h.at
    assert n >= len(done)
    while h.back():
        press(Qt.Key.Key_Z)
    assert h.at == 0 and w.analysis is a and not w.undo_btn.isEnabled()
    first = everything(w)
    assert first == done[0][1], differ(first, done[0][1])
    press(Qt.Key.Key_Z)
    assert "Nothing more" in w.statusBar().currentMessage() and h.at == 0
    for i in range(n):
        press(Qt.Key.Key_Y) if i % 2 else press(Qt.Key.Key_Z, CTRL | SHIFT)
    base.wait(calm, "all of it")
    now = everything(w)
    assert h.at == n and now == done[-1][2], (h.at, n, differ(now, done[-1][2]))
    print(f"ok   all {n} steps back with Ctrl+Z, and forth with Ctrl+Y and Ctrl+Shift+Z")

    # 4. While typing: a text box doesn't keep the keys to itself, and a length half typed is dropped
    w.option_tabs.setCurrentIndex([w.option_tabs.tabText(i) for i in range(w.option_tabs.count())].index("Text"))
    h.settled()
    w.title_edit.setFocus()
    w.title_edit.selectAll()
    QTest.keyClicks(w.title_edit, "Lake")
    assert w.title_edit.text() == "Lake" and h.at == n + 1, h.at
    press(Qt.Key.Key_Z)
    assert w.title_edit.text() == "One" and h.at == n
    press(Qt.Key.Key_Y)
    assert w.title_edit.text() == "Lake"
    w._toggle_shot(w.edit.active()[0])
    press(Qt.Key.Key_Z)                                  # (the focus is still in the title)
    assert w.title_edit.text() == "Lake" and h.at == n + 1 and "leaving out" in w.statusBar().currentMessage()
    w.option_tabs.setCurrentIndex(0)
    was, at = w.target_box.time(), h.at
    w.target_box.setFocus()
    w.target_box.setSelectedSection(w.target_box.Section.SecondSection)
    QTest.keyClicks(w.target_box, "5")
    assert w.length_info.text().startswith("Press Enter")
    press(Qt.Key.Key_Z)
    assert w.target_box.time() == was and h.at == at and w.length_info.text().startswith("<b>Video")
    QTest.keyClicks(w.target_box, "5")
    assert w.length_info.text().startswith("Press Enter")         # (another one can be typed at once)
    w.undo_btn.click()
    assert w.target_box.time() == was and h.at == at
    w._show_details(True)
    was = w.longest_box.value()
    w.longest_box.setFocus()
    w.longest_box.selectAll()
    QTest.keyClicks(w.longest_box, "9")
    press(Qt.Key.Key_Z)
    assert w.longest_box.value() == was and w.longest_box.text().startswith(f"{was:.1f}") and h.at == at
    print("ok   Undo while typing")

    # 5. A slider pulled with the mouse is one step, however long it takes
    s = shot(1)
    h.settled()
    win = w.windowHandle()

    def on(t):
        return w.bright.mapTo(w, QPoint(int(w.bright.width() * t), w.bright.height() // 2))
    at, exposure = h.at, s.exposure
    v = (w.bright.value() + 20) / 40
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(win, left, Qt.KeyboardModifier.NoModifier, on(0.02 + 0.96 * v))
    for k in range(6):
        QTest.mouseMove(win, on(0.6 + 0.06 * k))
        QTest.qWait(300)
        assert h.at == at, "a step before the slider was let go"
    QTest.mouseRelease(win, left, Qt.KeyboardModifier.NoModifier, on(0.9))
    base.wait(lambda: not w.note_timer.isActive(), "the mouse being let go")
    assert s.exposure > 0.5 and h.at == at + 1, (s.exposure, h.at, at)
    press(Qt.Key.Key_Z)
    assert s.exposure == exposure and h.at == at
    print("ok   a slider pulled slowly is one step")

    # 6. Other shot lengths taken back before the moments are picked again
    at, before = h.at, everything(w)
    for wait_first in (False, True):
        w._set_style(replace(w.style, shortest=2.0, longest=5.0))
        if wait_first:
            base.wait(lambda: w._picking, "the picking")
        press(Qt.Key.Key_Z)
        base.wait(calm, "it being dropped")
        QTest.qWait(900)
        now = everything(w)
        assert now == before and h.at == at and not w.busy_bar.isVisible(), differ(now, before)
    print("ok   a style taken back while its moments are still being picked")

    # 7. What Reelcut finds out by itself is no step, and what was taken back can still be redone
    press(Qt.Key.Key_Z)
    at, more = h.at, len(h.states)
    w._views_changed = True
    w._after_light()
    w._proxy_progress(("listened", None, None))
    assert h.at == at and len(h.states) == more and w.redo_btn.isEnabled()
    # The song of last time comes in a moment after a new edit: no step, and Undo doesn't take it away.
    w.settings.setValue("music", str(song))
    w._set_song(None)
    w.settings.setValue("music", str(song))
    w.edit = None                                       # (the first one since the start)
    w._new_edit()
    s = w.edit.active()[0]
    w._toggle_shot(s)
    base.wait(calm, "the song of last time")
    assert w.song is not None and h.at == 1, h.at
    press(Qt.Key.Key_Z)
    assert s.enabled and w.song is not None and h.at == 0 and w.edit.beat is not None
    print("ok   nothing that comes in by itself is a step")

    # 8. Reopened, an edit starts with nothing to undo; on the first page the keys do nothing here
    w._toggle_shot(w.edit.active()[0])
    w._back()
    at = h.at
    press(Qt.Key.Key_Z)
    assert h.at == at == 1
    w.edit = None
    w.last_btn.click()
    base.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and calm(), "the edit coming back")
    assert h.at == 0 and len(h.states) == 1 and not w.undo_btn.isEnabled()
    step("a pull in a reopened edit", lambda: (shot(0), w._trimmed(w.selected.start, w.selected.end - 0.5)), "shot 1")
    print("ok   a reopened edit")
    if len(sys.argv) > 1:
        w.grab().save(sys.argv[1])
    assert w.close()
    assert not base.problems and not base.boxes, (base.problems, base.boxes)


if __name__ == "__main__":
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print("ok  ", name)
        in_the_window()
        print("All checks passed")
    finally:
        shutil.rmtree(base.HOME, ignore_errors=True)
