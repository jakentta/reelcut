"""Tests that the edit one is in goes on with other clips: new ones are added beside its own shots, which stay just as they
are; what was changed by hand stays when clips are taken off the list, or something else is looked for; and that one is
asked before any of it is lost. With the real window, small made-up clips and a stand-in for the AI, in a throw-away
folder.

    python tools/test_more_clips.py
"""
import json
import os
import shutil
import sys
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="reelcut-more-clips-"))
os.environ["REELCUT_HOME"] = str(HOME)                     # never the user's own Reelcut folder
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

import test_place as place  # noqa: E402
from PySide6.QtCore import Qt, QTime, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from reelcut import edit as edits, media, pipeline, project  # noqa: E402
from reelcut.app import MainWindow  # noqa: E402

base = place.base
MainWindow.make_preview = lambda self, *a, **k: None        # (not needed here)
CLIPS = base.HOME / "clips"
wait, qapp = base.wait, base.qapp
asked, answers = [], []                                     # what the big button asked, and what it is to be told


def ask(self, title, text, options):
    asked.append((text, {key: (label, note) for key, label, note in options}))
    return answers.pop(0)


real_ask, MainWindow._ask = MainWindow._ask, ask


def another(name: str, after: str) -> Path:
    """A new clip: the same picture as in an old one, but another file, filmed ten seconds after that one."""
    old = next(CLIPS.glob(f"{after}.mp4"))
    new = CLIPS / f"{name}.mp4"
    new.write_bytes(old.read_bytes() + b"\x00\x00\x00\x08free" * (len(name) + 2))
    os.utime(new, (old.stat().st_mtime + 10,) * 2)
    return new


def there(w):
    """Everything is found and measured, on the review page."""
    wait(lambda: w.pages.currentIndex() == 2 and w.edit is not None and base.quiet(w), "the review page", 60)


def put_on_the_list(w, *paths):
    n = len(w.clips) + len(paths)
    w._add_paths(list(paths))
    wait(lambda: len(w.clips) == n and not w._adding, "the clips on the list")


def all_of(s) -> tuple:
    return (s.clip.path.name, s.start, s.end, s.speed, s.enabled, s.user, s.locked, s.exposure, s.warmth, s.speed_set,
            s.window_at)


def same(a: list, b: list) -> bool:
    return len(a) == len(b) and all(x[0] == y[0] and all(abs(p - q) < 1e-6 for p, q in zip(x[1:4], y[1:4])) and x[4:] == y[4:]
                                    for x, y in zip(a, b))


def own(w, but=("new",)) -> list:
    """All the shots of the clips the edit had, in their order."""
    return [all_of(s) for s in w.edit.shots if not s.clip.path.name.startswith(but)]


def everything(w) -> dict:
    """How the edit stands: as it would be saved, its marks, what the page says of it, and its length."""
    return {**w._edit_now(), "marks": sorted(w.strip.fresh), "says": w.folder_label.text(), "seconds": w._target_seconds()}


def as_before(w, before: dict, but=()):
    now = everything(w)
    other = [(k, now[k], before[k]) for k in before if k not in but and now[k] != before[k]]
    assert now.keys() == before.keys() and not other, str(other)[:1500]


def filmed(s) -> tuple:
    """What comes first in time order, by the moment that was picked: a shot that is pulled doesn't change places with one
    from another clip that was filmed at the same time."""
    return s.clip.recorded, s.pick_start


def in_time(w) -> bool:
    at = [filmed(s) for s in w.edit.active()]
    return at == sorted(at)


def an_open_edit(w):
    """New clips come into the edit that is open, and nothing else in it moves."""
    # Some changes by hand first: one left out, one pulled, one faster and brighter.
    act = w.edit.active()
    w._toggle_shot(act[1])
    w._select(act[2])
    w._trimmed(act[2].start + 0.53, act[2].end - 0.41)
    w._select(act[3])
    w.speed_box.setValue(1.3)
    wait(lambda: not w.speed_timer.isActive(), "the speed")
    w.bright.setValue(5)
    wait(lambda: base.quiet(w) and not w.settle_timer.isActive() and not w.note_timer.isActive(), "the changes")
    shots, total, before = own(w), w.edit.total(), everything(w)
    assert len({s[1] for s in shots}) > 1 and sum(edits.touched(s) for s in w.edit.shots) == 3

    w._back()
    assert w.last_row.isVisible() and not w.add_btn.isVisible()             # (nothing new yet)
    a, b = another("new1", "clip1"), another("new2", "clip2-1")
    put_on_the_list(w, a, b)
    assert w.add_btn.isVisible() and w.add_btn.text() == "Add the 2 new clips to it" and w.last_btn.text() == "Back to it"
    w.add_btn.click()
    there(w)
    new = [s for s in w.edit.active() if s.clip.path in (a, b)]
    assert same(own(w), shots), (own(w), shots)
    assert {s.clip.path for s in new} == {a, b} and in_time(w) and not asked
    assert w.edit.total() > total + 3 and len(w.analysis.clips) == 8 and len(w.clips) == 8
    # They are marked, told of, and the first one is shown (it doesn't play by itself).
    assert w.strip.fresh == {s.clip.key for s in new}
    assert "2 new clips: their shots are marked “New”" in w.folder_label.text(), w.folder_label.text()
    assert w.selected is new[0] and w.player.window_ == (new[0].start, new[0].end)
    assert w.player.media.playbackState() != place.Playing
    x, _ = place.line(w)
    assert x is new[0]
    after = everything(w)
    print("ok   two new clips come into the open edit: its own shots stay just as they are")

    # One step to undo, and to redo.
    assert "adding 2 clips" in w.undo_btn.toolTip(), w.undo_btn.toolTip()
    w.undo_btn.click()
    there(w)
    as_before(w, before)
    assert not w.strip.fresh and "New" not in w.folder_label.text()
    w._back()
    assert w.add_btn.text() == "Add the 2 new clips to it"                    # (they are still on the list)
    w.last_btn.click()
    w.redo_btn.click()
    there(w)
    as_before(w, after)
    # A change after it, and both back again.
    w._toggle_shot(new[0])
    w._undo()
    as_before(w, after)
    w._undo()
    as_before(w, before)
    w._redo()
    print("ok   Undo takes them out again, and Redo puts them back")
    return a, b


def in_an_order_of_ones_own(w):
    """Shots that were dragged keep their order: a new one comes right after the one filmed before it."""
    w._reordered(w.strip.shots()[::-1])
    shots = own(w, ("new3",))
    assert w.edit.order == "custom" and not in_time(w)
    w._back()
    c = another("new3", "clip3")
    put_on_the_list(w, c)
    assert w.add_btn.text() == "Add the new clip to it"
    w.add_btn.click()
    there(w)
    act = w.edit.active()
    at = next(i for i, s in enumerate(act) if s.clip.path == c)
    assert same(own(w, ("new3",)), shots) and w.edit.order == "custom" and w.order_box.currentData() == "custom"
    before = max((s for s in act if s.clip.path != c and s.clip.recorded <= act[at].clip.recorded),
                 key=filmed)
    assert act[at - 1] is before, [s.clip.path.name for s in act]
    assert "1 new clip: its shots are marked" in w.folder_label.text()
    assert w.strip.fresh == {act[at].clip.key}                              # (the marks of the ones before are gone)
    print("ok   in an order of one's own, a new shot comes after the one filmed before it")
    w._undo()
    off_the_list(w, c)


def off_the_list(w, *paths):
    w._back()
    w._remove_clips([str(p) for p in paths])
    w.last_btn.click()
    assert w.pages.currentIndex() == 2


def a_clip_that_cannot_be_read(w):
    """It is named, and nothing in the edit changes: no step to undo either."""
    was, at = everything(w), w.history.at
    good = another("new4", "clip1")
    w._back()
    put_on_the_list(w, good)
    good.write_bytes(b"nothing to see " * 5000)
    w.add_btn.click()
    there(w)
    assert "new4.mp4 can't be read" in w.folder_label.text() and w.history.at == at, w.folder_label.text()
    as_before(w, was, but=("says",))
    off_the_list(w, good)
    good.unlink()
    print("ok   a new clip that can't be read is named, and nothing changes")


def clips_off_the_list(w):
    """The big button asks first when something was changed by hand; the shots of a clip taken off the list go."""
    act = w.edit.active()
    gone = act[-1].clip.path
    others = [x for x in own(w, ()) if x[0] != gone.name]
    w._back()
    w._remove_clips([str(gone)])
    # Cancel: nothing happens.
    e = w.edit
    answers.append("")
    w.go_btn.click()
    text, options = asked.pop()
    assert w.pages.currentIndex() == 0 and w.edit is e and not w.is_busy("analysis")
    assert "1 of its clips isn't on the list any more" in text and "the order of the shots by hand" in text, text
    assert list(options) == ["keep", "afresh"] and "isn't on the list go, the others stay" in options["keep"][1], options
    assert "Undo brings this edit back" in options["afresh"][1]
    answers.append("keep")
    w.go_btn.click()
    there(w)
    asked.clear()
    assert w.edit is e and same(own(w, ()), others) and gone not in {c.path for c in w.analysis.clips}
    assert "1 clip taken off, with its shots" in w.folder_label.text() and "taking off 1 clip" in w.undo_btn.toolTip()
    w._undo()
    assert gone in {c.path for c in w.analysis.clips} and any(s.clip.path == gone for s in w.edit.active())
    print("ok   it asks before anything is lost; the shots of a clip taken off the list go, the others stay")
    # The clip is back on the list with the edit's others when more are added.
    w._back()
    assert str(gone) not in w.clips
    put_on_the_list(w, gone)
    # Nothing is new then: the big button only goes back.
    answers.append("back")
    w.go_btn.click()
    text, options = asked.pop()
    assert list(options) == ["back", "afresh"] and options["back"][0] == "Back to it" and text.endswith("by hand."), (text, options)
    assert w.pages.currentIndex() == 2 and w.edit is e
    print("ok   with nothing new, it goes back to the edit")


def something_else_to_look_for(w):
    """What was changed by hand stays, and the others are chosen anew."""
    mine = {(s.clip.path.name, round(s.start, 2), s.user, s.speed_set) for s in w.edit.shots if edits.touched(s)}
    order = [s.clip.path.name for s in w.edit.active() if edits.touched(s)]
    e = w.edit
    w._back()
    w.interests.setPlainText("boats")
    answers.append("keep")
    w.go_btn.click()
    there(w)
    text, options = asked.pop()
    assert "You changed what to look for" in text and "Reelcut chooses the others anew" in options["keep"][1]
    assert w.edit is not e and w.analysis.settings.interests == "boats"
    now = {(s.clip.path.name, round(s.start, 2), s.user, s.speed_set) for s in w.edit.shots if edits.touched(s)}
    assert now == mine, (now, mine)
    assert [s.clip.path.name for s in w.edit.active() if edits.touched(s)] == order and w.edit.order == "custom"
    assert "stayed, and Reelcut chose the other shots anew" in w.folder_label.text(), w.folder_label.text()
    assert "looking for other moments" in w.undo_btn.toolTip()
    w._undo()
    assert w.edit is e and w.analysis.settings.interests != "boats"
    w._redo()
    assert w.edit is not e and w.analysis.settings.interests == "boats"
    print("ok   looking for something else keeps what was changed by hand")


def afresh(w):
    """Start afresh: all of it is Reelcut's own choice, and Undo brings the edit back all the same."""
    w.talk_box.setChecked(False)                                            # (as in some edit that was opened again)
    w.settings.setValue("talking", True)
    wait(lambda: base.quiet(w) and w._picks_are_right() and not w._repick_timer.isActive(), "the moments")
    before, mine = everything(w), sum(map(edits.touched, w.edit.shots))
    w._back()
    w.interests.setPlainText("trees")
    answers.append("afresh")
    w.go_btn.click()
    there(w)
    assert len(asked) == 1 and not any(edits.touched(s) for s in w.edit.shots) and in_time(w) and w.edit.order == "time"
    assert w.talk_box.isChecked() and "choosing all the shots anew" in w.undo_btn.toolTip() and not w.added_note
    asked.clear()
    # The edit as it was is among the earlier ones too, for as long as it isn't brought back.
    wait(lambda: w._kept == w._edit_now(), "the new edit being saved", 8)
    assert [a["by_hand"] for a in project.earlier()] == [mine], project.earlier()
    # Nothing in this one was changed by hand: no question.
    w._back()
    w.go_btn.click()
    there(w)
    assert not asked
    w._undo()
    w._undo()
    as_before(w, before)
    wait(lambda: w._kept == w._edit_now(), "the edit being saved", 8)
    assert not project.earlier()
    # Nor when none of its clips is on the list any more: that is another video.
    w._back()
    listed = dict(w.clips)
    w._remove_clips(list(w.clips))
    w.go_btn.click()
    assert base.boxes.pop().startswith("Drop some clips") and w.pages.currentIndex() == 0
    other = another("other", "clip1")
    put_on_the_list(w, other)
    w.go_btn.click()
    there(w)
    assert not asked and [c.path for c in w.analysis.clips] == [other]
    w._undo()
    as_before(w, before)
    assert len(w.analysis.clips) > 5
    w._back()
    w.clips = listed
    w.interests.setPlainText(w.analysis.settings.interests)
    w._save_clips()
    w._show_clips()
    w.last_btn.click()
    print("ok   starting afresh, and Undo brings the edit back")


def with_its_length_kept(w):
    """A pinned length stays: the others make room for the new ones."""
    w._set_order_box("time")
    w._order_changed()
    w.target_box.setTime(QTime(0, 0, 21))
    w.len_target.setChecked(True)
    wait(lambda: w.target_box.settled and base.quiet(w), "the new length")
    w.pin_box.setChecked(True)
    assert abs(w.edit.total() - 21) < 0.06
    w._back()
    c = another("new5", "clip2")
    put_on_the_list(w, c)
    answers.append("keep")
    w.go_btn.click()
    there(w)
    _, options = asked.pop()
    assert "The video keeps its length" in options["keep"][1], options
    assert abs(w.edit.total() - 21) < 0.06 and c in {x.path for x in w.analysis.clips}, w.edit.total()
    w._undo()
    w.pin_box.setChecked(False)
    off_the_list(w, c)
    print("ok   a video that is to keep its length keeps it")


def right_after_another_style(w):
    """The style was changed a moment before, and the moments aren't picked for it yet: both are one step."""
    mine = [all_of(s) for s in w.edit.shots if s.locked]
    before, at = everything(w), w.history.at
    c = another("new6", "clip3")
    w._set_style(replace(w.style, shortest=1.5, longest=4.0))
    assert w._repick_timer.isActive()
    w._back()
    put_on_the_list(w, c)
    w.add_btn.click()
    there(w)
    assert w.history.at == at + 1 and "adding 1 clip" in w.undo_btn.toolTip(), (w.history.at, at, w.undo_btn.toolTip())
    assert [all_of(s) for s in w.edit.shots if s.locked] == mine and tuple(w.analysis.settings.shot_lengths) == (1.5, 4.0)
    assert any(s.clip.path == c for s in w.edit.active()) and max(s.length for s in w.edit.active() if not s.fixed) < 4.5
    assert "What you changed by hand stayed" in w.folder_label.text()
    w._undo()
    as_before(w, before)
    # Stopped, the edit gets its new style all the same.
    w._set_style(replace(w.style, shortest=1.5, longest=4.0))
    w._back()
    w.add_btn.click()
    w.stop_analysis()
    wait(lambda: not w._repick_timer.isActive() and base.quiet(w) and w._picks_are_right(), "the new style", 30)
    assert w.pages.currentIndex() == 2 and tuple(w.analysis.settings.shot_lengths) == (1.5, 4.0)
    assert not w._picking and "the style" in w.undo_btn.toolTip() and c not in {x.path for x in w.analysis.clips}
    w._undo()
    as_before(w, before)
    off_the_list(w, c)
    print("ok   right after another style was chosen, both are one step; stopped, the style is still the new one")


def hdr_or_not(w):
    """A clip in normal colour for a video in HDR: the video is in normal colour then, for as long as its shots are in."""
    c = another("new9", "clip1")
    was = media.Clip.colour
    media.Clip.colour = property(lambda x: "normal" if x.path == c else "hlg")
    try:
        with w._by_itself():
            w.refit()
        assert w._hdr() and w.colour_box.isEnabled() and "10-bit" in w.colour_note.text(), w.colour_note.text()
        before = everything(w)
        w._back()
        put_on_the_list(w, c)
        w.add_btn.click()
        there(w)
        act = w.edit.active()
        at = next(i for i, s in enumerate(act) if s.clip.path == c)
        says = f"Shot {at + 1} isn't HDR (HLG) footage, so the video is in normal colour. Untick it to have it in HDR."
        assert not w._hdr() and not w.colour_box.isEnabled() and w.colour_note.text() == says, w.colour_note.text()
        assert f"The video was HDR until now. {says}" in w.folder_label.text(), w.folder_label.text()
        w._toggle_shot(act[at])                                             # without it, it is HDR again
        assert w._hdr() and w.colour_box.isEnabled() and "10-bit" in w.colour_note.text(), w.colour_note.text()
        assert w.colour_box.currentData() == "hdr"
        w._toggle_shot(act[at])
        assert not w._hdr() and w.colour_note.text() == says
        # ... and in normal colour, if one likes that better.
        w._toggle_shot(act[at])
        w.colour_box.setCurrentIndex(w.colour_box.findData("normal"))
        assert not w._hdr() and w.colour_box.isEnabled() and "every screen" in w.colour_note.text()
        for _ in range(5):
            w._undo()
        as_before(w, before)
        # Footage in normal colour that came in by itself goes when HDR is chosen, and the others stay as they are.
        w._toggle_shot(w.edit.active()[-1])                                 # (from now on it is one changed by hand)
        s = next(x for x in w.edit.active() if not any(y.locked or y.user for y in w.edit.shots if y.clip is x.clip))
        media.Clip.colour = property(lambda x: "normal" if x is s.clip else "hlg")
        kinds = [(x, x.kind) for x in w.edit.shots if x.clip is s.clip]
        for x, _ in kinds:
            x.kind = "extra"
        w.colour_box.setCurrentIndex(w.colour_box.findData("normal"))
        others = [all_of(x) for x in w.edit.active() if x.clip is not s.clip]
        assert w.edit.held and s.enabled and s.user is None, (w.edit.held, s.enabled, s.user)
        w.colour_box.setCurrentIndex(w.colour_box.findData("hdr"))
        assert not s.enabled and w._hdr() and [all_of(x) for x in w.edit.active()] == others
        for _ in range(3):
            w._undo()
        for x, kind in kinds:
            x.kind = kind
        w.refresh()
    finally:
        media.Clip.colour = was
    with w._by_itself():
        w.refit()
    off_the_list(w, c)
    print("ok   a clip that isn't HDR makes the video normal colour, and it says which shot does; without it, it is HDR again")


def the_last_edit(w):
    """After a restart, the last edit is there to carry on with, and to add to."""
    w._toggle_shot(w.edit.active()[0])
    wait(lambda: base.quiet(w) and not w.note_timer.isActive(), "the change")
    shots, n, asks = own(w, ("late",)), len(w.analysis.clips), w.analysis.settings.interests
    assert w.close()
    late = another("late1", "clip3")
    w = base.window()
    put_on_the_list(w, late)
    assert w.add_btn.text() == "Add the new clip to it" and w.last_btn.text() == "Carry on with it"
    # Carried on with, the new clip stays on the list.
    w.last_btn.click()
    there(w)
    assert same(own(w, ("late",)), shots) and len(w.analysis.clips) == n and str(late) in w.clips and w.history.at == 0
    w._back()
    assert w.add_btn.isVisible() and w.add_btn.text() == "Add the new clip to it"
    assert w.close()

    w = base.window()
    assert str(late) in w.clips and w.add_btn.isVisible()
    w.add_btn.click()
    there(w)
    assert same(own(w, ("late",)), shots) and any(s.clip.path == late for s in w.edit.active())
    assert "Your last edit" in w.folder_label.text() and "1 new clip" in w.folder_label.text() and w.reopened
    assert w.history.at == 1 and "adding 1 clip" in w.undo_btn.toolTip()
    # What becomes known of the clips later changes only the new shots here.
    got = []
    w.refit = lambda only=None: got.append(only)
    w._speeds_anew()
    del w.refit
    assert len(got) == 1 and {s.clip.path for s in got[0]} == {late}
    w._undo()
    assert same(own(w, ()), shots) and "Your last edit" in w.folder_label.text()
    assert w.close()
    print("ok   after a restart: carrying on with it, and adding a clip to it")

    # The big button asks about it too, and says what is lost.
    w = base.window()
    w.interests.setPlainText("clouds")
    answers.append("keep")
    w.go_btn.click()
    there(w)
    text, options = asked.pop()
    assert text.startswith("In your last edit, you changed") and "1 clip on the list is new." in text and "look for" in text, text
    assert "Your last edit stays on the first page" in options["afresh"][1]
    assert w.analysis.settings.interests == "clouds" == w._interests() != asks
    assert late in {c.path for c in w.analysis.clips} and w.reopened
    assert {x[0] for x in shots if x[5] is not None} <= {s.clip.path.name for s in w.edit.shots if s.user is not None}
    assert w.close()
    print("ok   ... and keeping the changes in it, with other words to look for")
    return late


def a_disk_that_is_off(late):
    """A clip of the last edit can't be found: nothing is added by itself, so that its shots aren't lost."""
    file = project.open_edit_file()
    whole = json.loads(file.read_text(encoding="utf-8"))
    away = CLIPS / "away.mp4"
    (CLIPS / "clip2.mp4").rename(away)
    new = another("late2", "clip1")
    w = base.window()
    put_on_the_list(w, new)
    w.add_btn.click()
    there(w)
    assert "clip2.mp4" in w.reopen_note and "nothing else has been done yet" in w.folder_label.text(), w.folder_label.text()
    assert new not in {c.path for c in w.analysis.clips} and str(new) in w.clips
    assert w.close()
    assert json.loads(file.read_text(encoding="utf-8")) == whole
    away.rename(CLIPS / "clip2.mp4")
    print("ok   with a clip missing, nothing is added by itself, and the saved edit stays whole")


def stopped_half_way(late):
    """Stop: the first page is as it was, or the edit is."""
    w = base.window()
    new = another("late3", "clip1-1")
    put_on_the_list(w, new)
    w.interests.setPlainText("clouds, and rain")
    listed = set(w.clips)
    being_read, go_on = threading.Event(), threading.Event()
    real = pipeline.analyse_clips

    def slow(*a, **k):
        being_read.set()
        go_on.wait(20)
        return real(*a, **k)
    pipeline.analyse_clips = slow
    try:
        w.add_btn.click()
        wait(being_read.is_set, "the last edit being opened", 30)
        assert w.pages.currentIndex() == 1
        w.stop_analysis()
        go_on.set()
        assert w.pages.currentIndex() == 0 and set(w.clips) == listed and w._interests() == "clouds, and rain"
        wait(lambda: not w._running, "the end of the work", 30)
        assert w.pages.currentIndex() == 0 and w.edit is None and w.add_btn.isVisible() and w.last_btn.isEnabled()
        # The edit is open, and the adding is stopped.
        pipeline.analyse_clips = real
        w.last_btn.click()
        there(w)
        was = everything(w)
        w._back()
        pipeline.analyse_clips = slow
        being_read.clear()
        go_on.clear()
        w.add_btn.click()
        wait(being_read.is_set, "the new clip being read", 30)
        w.stop_analysis()
        go_on.set()
        there(w)
        wait(lambda: not w._running, "the end of the work", 30)
        as_before(w, was)
        assert not w._how
    finally:
        pipeline.analyse_clips = real
    assert w.close()
    print("ok   stopped half way, everything is as it was before")


def the_question_itself():
    """The real box: its buttons, Enter and Esc."""
    w = base.window()
    options = [("keep", "Keep my changes", "They stay."), ("afresh", "Start afresh", "All of it anew. " * 20)]

    def press(what):
        def do():
            box = qapp.activeModalWidget()
            sizes.append([b.height() for b in box.buttons.values()])
            what(box)
        QTimer.singleShot(50, do)
        return real_ask(w, "Keep the changes you made?", "You changed 2 shots.", options)
    sizes = []
    assert press(lambda box: box.buttons["keep"].click()) == "keep"
    assert press(lambda box: box.buttons["afresh"].click()) == "afresh"
    assert press(lambda box: box.buttons[""].click()) == ""
    assert press(lambda box: QTest.keyClick(box, Qt.Key.Key_Return)) == "keep"
    assert press(lambda box: QTest.keyClick(box, Qt.Key.Key_Escape)) == ""
    assert sizes[0][1] > sizes[0][0] > 40                                   # (a longer text gets the room it needs)
    assert w.close()
    print("ok   the question: its buttons, Enter and Esc")


def main():
    w = place.start(copies=1)
    an_open_edit(w)
    in_an_order_of_ones_own(w)
    a_clip_that_cannot_be_read(w)
    clips_off_the_list(w)
    something_else_to_look_for(w)
    afresh(w)
    with_its_length_kept(w)
    right_after_another_style(w)
    hdr_or_not(w)
    late = the_last_edit(w)
    a_disk_that_is_off(late)
    stopped_half_way(late)
    the_question_itself()
    assert not base.problems and not base.boxes and not asked and not answers, (base.problems, base.boxes, asked, answers)


if __name__ == "__main__":
    try:
        main()
        print("All checks passed")
    finally:
        shutil.rmtree(base.HOME, ignore_errors=True)
        shutil.rmtree(HOME, ignore_errors=True)
