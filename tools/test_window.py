"""Drives the Reelcut window without showing it, on a real folder, and saves pictures of it.

    python tools/test_window.py "D:\\Videos\\Flight" --music "D:\\Music\\song.mp3" --out pictures

Checks: the analysis runs (from the cache when it was done before), every length setting gives
the right length, ticking/unticking/reordering/trimming keep it, a style change picks again,
the Preview is made and plays, and a short 1080p video is made (into --out, not next to the clips).
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import json
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QEvent, QEventLoop, QMimeData, QPoint, QPointF, Qt, QTime, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent, QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea  # noqa: E402

from reelcut import app as rapp  # noqa: E402
from reelcut import edit as edits  # noqa: E402
from reelcut import film, finder, library, light, media, paths, render, sound, space, spacebox  # noqa: E402
from reelcut.speed import BY_HAND  # noqa: E402

speed_steps = list(BY_HAND)


def tab_of(x) -> QScrollArea:
    """The scrolling tab page an option is on."""
    area = x.parentWidget()
    while not isinstance(area, QScrollArea):
        area = area.parentWidget()
    return area


def on_tab(x) -> bool:
    """Whether an option shows on its tab (whether that tab is open or not)."""
    return x.isVisibleTo(tab_of(x).widget())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--music", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interests", help="the words the clips were looked at for before (else the AI looks at them now)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rapp.setup_logging()
    qapp = QApplication(sys.argv)
    rapp.dark(qapp)
    problems: list[str] = []
    rapp.MainWindow.problem = lambda self, msg, *a: problems.append(msg)
    QMessageBox.exec = lambda self: 0                       # the "video is ready" box
    for name in ("information", "warning", "critical", "question"):   # any other box fails the test at once
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: problems.append(f"a box: {a[2] if len(a) > 2 else a}")))
    render_out = args.out / "window-test.mp4"
    render.output_path = lambda folder, name="Reelcut": render_out
    w = rapp.MainWindow()
    w.resize(1600, 1000)
    w.show()
    if args.interests:
        w.interests.setPlainText(args.interests)
    # Start from the usual choices, whatever an earlier run that stopped half-way left remembered.
    w.beat_box.setChecked(True)
    w.steady_box.setChecked(True)
    w.hold_box.setChecked(True)
    for box in (w.slow_box, w.fast_box, w.beat_speed_box, w.rate_box):
        box.setChecked(True)
    w.rate_talk_box.setChecked(False)
    w.order_box.setCurrentIndex(w.order_box.findData("time"))
    w.pin_box.setChecked(False)
    w.len_picks.setChecked(True)
    for key in ("size_tall", "size_square"):          # the sizes remembered for the other shapes
        w.settings.remove(key)
    w.shape_box.setCurrentIndex(w.shape_box.findData("wide"))
    for box in (w.title_edit, w.subtitle_edit, w.end_edit):
        box.setText("")
    check_dir = args.out / "looks"                   # its own .cube files, not the user's
    check_dir.mkdir(exist_ok=True)
    paths.looks_dir = lambda: check_dir

    def wait(cond, what, timeout=900):
        t = time.time()
        while not cond():
            qapp.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
            time.sleep(0.01)
            if problems:
                raise AssertionError(f"{what}: {problems}")
            if time.time() - t > timeout:
                raise TimeoutError(what)
        for _ in range(20):
            qapp.processEvents()

    def shot(name):
        qapp.sendPostedEvents(None, QEvent.Type.LayoutRequest)      # (everything in its place first, as on the screen)
        w.grab().save(str(args.out / f"{name}.png"))

    def check(cond, text):
        print(("ok   " if cond else "FAIL ") + text)
        if not cond:
            raise AssertionError(text)

    def mm(t):
        return rapp.mmss(t, True)

    def drop(paths):
        md = QMimeData()
        md.setUrls([QUrl.fromLocalFile(str(x)) for x in paths])
        w.dropEvent(QDropEvent(QPointF(50, 50), Qt.DropAction.CopyAction, md, Qt.MouseButton.LeftButton,
                               Qt.KeyboardModifier.NoModifier))

    # Start page: drop the folder on the window
    wait(lambda: not w._adding, "remembered clips")
    w._ask = lambda *a: "afresh"            # (about the changes in the edit there is: test_more_clips.py has the question)
    w._remove_clips(list(w.clips))
    shot("0-empty")
    all_clips, _ = media.find_clips(args.folder)
    drop([args.folder])
    wait(lambda: not w._adding, "adding clips")
    check(len(w.clips) == len(all_clips), f"dropping the folder adds its {len(all_clips)} clips")
    check(all(w.seen.get(str(c.path)) for c in all_clips), "all of them shown as seen by the AI before")
    shot("1-start")

    # Only some of the clips: only those are looked at
    keep = [str(c.path) for c in all_clips[:3]]
    w._remove_clips([x for x in list(w.clips) if x not in keep])
    w.start_analysis()
    wait(lambda: w.pages.currentIndex() != 1, "analysis of 3 clips")
    check(w.analysis is not None and len(w.analysis.clips) == 3, "with 3 clips on the list, only those 3 are used")
    check(not on_tab(w.size_note), "4K clips: no note about enlarging")
    check(not on_tab(w.sound_box) and not on_tab(w.sound_note),
          "drone clips have no sound: no clip sound choice is shown")

    # Two more clips for that edit, in which a shot was left out and one slowed down by hand
    def all_known():                        # (the song of last time, and how the picture moves, change the cuts too)
        wait(lambda: not any(w.is_busy(n) for n in ("music", "proxies", "light")), "the song, the copies and the light")
    all_known()
    act = w.edit.active()
    w._toggle_shot(act[-1])
    w._by_hand(act[0], lambda: edits.set_speed_by_hand(w.edit, act[0], 0.8))
    mine = [(s.clip.name, s.start, s.end, s.speed, s.enabled) for s in w.edit.shots]
    total = w.edit.total()
    w._back()
    two = [all_clips[5].path, all_clips[6].path]
    drop(two)
    wait(lambda: not w._adding, "adding 2 clips")
    check(w.add_btn.isVisible() and "2 new clips" in w.add_btn.text(), f"two more clips on the list: '{w.add_btn.text()}'")
    shot("1-more")
    w.add_btn.click()
    wait(lambda: w.pages.currentIndex() != 1, "the best moments of the 2 clips")
    all_known()
    came = [s for s in w.edit.shots if s.clip.path in two]
    check(w.pages.currentIndex() == 2 and len(w.analysis.clips) == 5 and any(s.enabled for s in came)
          and [(s.clip.name, s.start, s.end, s.speed, s.enabled) for s in w.edit.shots if s not in came] == mine,
          f"they come in with {sum(s.enabled for s in came)} shots, and the others stay as they were "
          f"({rapp.mmss(total)} -> {rapp.mmss(w.edit.total())})")
    shot("2-more")
    w._undo()
    check(len(w.analysis.clips) == 3 and [(s.clip.name, s.start, s.end, s.speed, s.enabled) for s in w.edit.shots] == mine,
          "Undo takes them out again")
    w._back()
    w._remove_clips([str(x) for x in two])

    # Clips smaller than 4K: 1080p is suggested, and choosing 4K says it only enlarges them
    small = [c for c in all_clips if max(c.width, c.height) < 3840]
    if small:
        remembered = w.settings.value("size", 0)
        drop([small[0].path])
        wait(lambda: not w._adding, "adding the 1080p clip")
        w._remove_clips([x for x in list(w.clips) if x != str(small[0].path)])
        check(len(w.clips) == 1, f"just {small[0].name} on the list")
        w.start_analysis()
        wait(lambda: w.pages.currentIndex() != 1, "analysis of a 1080p clip")
        check(w.size_box.currentIndex() == 1 and w.make_btn.text() == "Make 1080p video",
              f"only 1080p clips ({small[0].name}): 1080p suggested, not 4K")
        w.size_box.setCurrentIndex(0)
        wait(lambda: True, "")
        check(on_tab(w.size_note) and "1080p" in w.size_note.text() and "enlarges" in w.size_note.text(),
              f"choosing 4K anyway says so: '{w.size_note.text()[:60]}...'")
        check(w.settings.value("size", 0) == remembered, "and doesn't make 4K the choice for 4K clips")
        w._back()
        drop([args.folder])
        wait(lambda: not w._adding, "adding the folder back")
        w._remove_clips([x for x in list(w.clips) if x not in keep])
    drop([all_clips[5].path, all_clips[6].path])
    wait(lambda: not w._adding, "adding 2 clips")
    check(len(w.clips) == 5, "dropping two more clips adds them to the list")
    drop([args.folder])
    wait(lambda: not w._adding, "adding the folder again")
    check(len(w.clips) == len(all_clips), "dropping the folder again adds the rest, no doubles")

    # Flat (D-Log M) footage: the first page says so, and asks once for the camera's conversion file
    c0 = next(c for c in w.clips.values() if str(c.path) == str(all_clips[0].path))
    check(not w.flat_rows.isVisible() and not any(c.log for c in all_clips), "none of these clips is flat: nothing is asked")
    remembered_flat = w.settings.value("flat", "{}")
    w.settings.setValue("flat", "{}")
    w.clips[str(c0.path)] = dataclasses.replace(c0, log="D-Log M", camera="DJI Test")
    w._show_clips()

    def flat_row() -> str:
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        return " ".join(x.text() for x in w.flat_rows.findChildren(QLabel)) + " | " + \
            ", ".join(b.text() for b in w.flat_rows.findChildren(QPushButton))
    check(w.flat_rows.isVisible() and "1 clip in D-Log M" in flat_row() and "Use as filmed" in flat_row(),
          "a flat clip: its conversion file is asked for")
    to_normal = args.out / "Flat to normal.cube"
    to_normal.write_text("LUT_3D_SIZE 2\n" + "\n".join(f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    w.use_flat("DJI Test", to_normal)
    wait(lambda: not w.is_busy("seen"), "")
    now = w.clips[str(c0.path)]
    check(now.conversion and now.key != c0.key and not w.seen.get(str(c0.path)) and "Flat to normal" in flat_row()
          and "Change" in flat_row(), "converted: new to the AI, as it looks different")
    w.use_flat("DJI Test", None)
    wait(lambda: not w.is_busy("seen"), "")
    check(not w.clips[str(c0.path)].conversion and "used as filmed" in flat_row() and "| Choose the file…" in flat_row(),
          "or used as filmed")
    w.settings.setValue("flat", remembered_flat)
    w.clips[str(c0.path)] = c0
    w._show_clips()
    w._check_seen()
    wait(lambda: not w.is_busy("seen"), "")

    # Free up space: shown, but nothing cleared here (this is the real saved data)
    spaces = []
    spacebox.SpaceBox.exec = lambda box: spaces.append(box) or 0
    wait(lambda: not w.is_busy("tidy"), "tidying at the start")
    w._show_space()
    wait(lambda: spaces, "the space window")
    box = spaces[0]
    on_list = {c.key for c in w.clips.values()}
    box.grab().save(str(args.out / "1-space.png"))
    check(box.usage.big > 0 and box.usage.small > 0 and any(m.used for m in box.usage.models)
          and box.keep >= on_list and not any(c.key in on_list for c in box._clearable())
          and "Reelcut uses" in box.total.text(),
          f"'Free up space': {space.size_text(box.usage.total)} in all, {space.size_text(box.usage.big)} of stills and "
          f"preview copies, {len(box._clearable())} clips not on the list could be cleared, models: "
          f"{', '.join(f'{m.name} ({space.size_text(m.size)}, used: {m.used})' for m in box.usage.models)}")

    w.preset_box.setCurrentIndex(w.preset_box.findData("balanced"))
    w.even_box.setChecked(True)
    light._file(all_clips[1]).unlink(missing_ok=True)     # one clip never measured before
    w.lights.pop(all_clips[1].key, None)
    t = time.time()
    w.start_analysis()
    wait(lambda: w.pages.currentIndex() != 1, "analysis")
    check(w.pages.currentIndex() == 2 and w.edit is not None, f"analysis done in {time.time() - t:.0f} s")
    e = w.edit
    wait(lambda: w.player.preview_playing, "the Preview that plays by itself", timeout=1800)
    check(w._found is None and w.player.source == w.preview_ready.path and "Press Preview" in w.player.hint.text(),
          f"the Preview plays by itself {time.time() - t:.0f} s after the search was begun")
    shot("2-by-itself")
    w.player.release()                      # (what follows begins without one, as when an edit is opened again)
    w._drop_preview()

    # Lengths
    w.len_picks.setChecked(True)
    wait(lambda: True, "")
    # Every pick, except one where the camera only carries on from a better one (views.py).
    carry = [s for s in e.shots if s.kind == "pick" and s.carries_on is not None]
    check(len(e.active()) == sum(1 for s in e.shots if s.kind == "pick") - len(carry)
          and all(s.carries_on.enabled for s in carry),
          f"all good moments: {len(e.active())} shots, {e.total():.1f} s" + "".join(
              f"; {s.clip.name[-10:-6]} {s.start:.0f}-{s.end:.0f} s left out, the camera carries on from "
              f"{s.carries_on.clip.name[-10:-6]} {s.carries_on.start:.0f}-{s.carries_on.end:.0f} s" for s in carry))
    picks_total = e.total()
    w.target_box.setTime(QTime(0, 1, 47))
    wait(lambda: w.target_box.settled, "the new length")
    wait(lambda: True, "")
    check(w.len_target.isChecked() and abs(e.total() - 107) < 0.06,
          f"typing 1:47 chooses that length -> {e.total():.2f} s")
    check(w.len_picks.text().endswith(f"({rapp.mmss(picks_total)})"),
          f"'{w.len_picks.text()}' shows its length before it is chosen")
    w.target_box.setTime(QTime(0, 2, 0))
    wait(lambda: w.target_box.settled, "the new length")
    wait(lambda: True, "")
    check(abs(e.total() - 120) < 0.06, f"set length 2:00 -> {e.total():.2f} s")
    w._load_song(args.music, switch_to_song=True)
    wait(lambda: w.song is not None and w.song.path == args.music and not w.is_busy("music"), "music")
    w.len_song.setChecked(True)
    wait(lambda: True, "")
    song = w.song.duration
    check(abs(e.total() - song) < 0.06, f"match the song ({song:.2f} s) -> {e.total():.2f} s")

    # Cutting on the beat
    def cut_times(e):
        return [st + x.length for st, x in zip(e.starts(), e.active())][:-1]

    def on_grid(e, beats):
        grid = beats.grid(e.style.cut_on, song + 30)
        return all(min(abs(grid - t)) < 1e-6 for t in cut_times(e))
    b = w.song.beats
    check(b is not None and e.beat is not None and w.beat_box.isChecked() and "beats a minute" in w.beat_info.text()
          and w.timeline.beats is not None and on_grid(e, b),
          f"the song's beat found ({w.beat_info.text()}); all {len(cut_times(e))} cuts land on it")
    check(all(abs(j.duration - round(j.duration / b.beat) * b.beat) < 0.001 for j in e.joins()),
          f"transitions last whole beats ({sorted({round(j.duration, 3) for j in e.joins()})} s, a beat is {b.beat:.3f} s)")
    w.beat_offset_box.setValue(40)
    check(on_grid(e, b.moved(0.04)) and abs(e.total() - song) < 0.06, "moving the beats 40 ms later moves the cuts with them")
    w.beat_offset_box.setValue(0)
    w.order_box.setCurrentIndex(w.order_box.findData("music"))
    act = e.active()
    k = act.index(max(act, key=lambda x: x.score))
    if b.drop is not None:
        check(k > 0 and abs(cut_times(e)[k - 1] - b.drop) < 1e-6 and "big moment" in w.beat_info.text(),
              f"the best shot (shot {k + 1}) comes in on the song's big moment at {b.drop:.1f} s")
    shot("2-on-the-beat")
    w.order_box.setCurrentIndex(w.order_box.findData("time"))
    w.beat_box.setChecked(False)
    check(e.beat is None and not on_tab(w.nudge) and w.timeline.beats is None
          and all(j.duration in (0.0, e.style.overlap()) for j in e.joins()) and abs(e.total() - song) < 0.06,
          "unticking 'Cut on the beat' puts the cuts back where they were")
    w.beat_box.setChecked(True)
    check(w.colour_box.isEnabled() and w._hdr(), "all shots HLG -> HDR offered and chosen")
    shot("2-review-song")
    tabs = w.option_tabs
    names = [tabs.tabText(i) for i in range(tabs.count())]
    fits = []
    for i in range(tabs.count()):
        tabs.setCurrentIndex(i)
        QApplication.processEvents()
        area = tabs.widget(i)
        fits.append(area.verticalScrollBar().maximum() == 0)
        shot(f"2-tab-{i + 1}")
    check(all(fits) and tabs.height() > w.height() * 0.7,
          f"the options are on {tabs.count()} tabs ({', '.join(names)}), each showing all of its options "
          f"without scrolling, in a column {tabs.height()} px high: {fits}")
    options = tab_of(w.colour_box)         # the longest one: Colour
    tabs.setCurrentWidget(options)

    # Turning the mouse wheel over the options scrolls them and never changes a choice: scrolling
    # down over the boxes once turned "Wide" into "Square" and the clips' sound off unnoticed.
    tabs.setMaximumHeight(300)                 # (each tab fits the window now: squeeze them instead)
    bar = options.verticalScrollBar()
    wait(lambda: bar.maximum() > 0, "the options squeezed short enough to scroll", 10)
    bar.setValue(0)
    boxes = [w.shape_box, w.size_box, w.colour_box, w.sound_box, w.order_box, w.codec_box]
    numbers = [w.beat_offset_box, *(slider for slider, _, _ in w.grade_sliders.values())]

    def chosen() -> list:
        return [b.currentIndex() for b in boxes] + [n.value() for n in numbers]
    was = chosen()
    for target in boxes + numbers + [w.beat_offset_box.findChild(QLineEdit)]:
        mid = QPointF(target.width() / 2, target.height() / 2)
        QApplication.sendEvent(target, QWheelEvent(mid, QPointF(target.mapToGlobal(mid.toPoint())), QPoint(0, 0),
                                                   QPoint(0, -120), Qt.MouseButton.NoButton,
                                                   Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
    check(chosen() == was and bar.value() > 0,
          f"the mouse wheel over the choices scrolls the options ({bar.value()} px) and changes none of them")
    tabs.setMaximumHeight(16777215)
    wait(lambda: bar.maximum() == 0, "the options back to their size", 10)

    # Evening out the brightness
    wait(lambda: not w.is_busy("light"), "measuring the light")
    check(len(w.lights) == len(all_clips) and light.cached(all_clips[1]) is not None,
          f"light measured in all {len(w.lights)} clips (one afresh)")
    changes = {id(x): x.correction(True)[0] for x in e.active()}
    darkest = max(e.active(), key=lambda x: changes[id(x)])
    brightest = min(e.active(), key=lambda x: changes[id(x)])
    # (Shots with a bright sky or road in them are brightened less: they aren't short of light.)
    check(changes[id(darkest)] > 0.2 and changes[id(brightest)] < -0.2 and "brightened" in w.light_note.text(),
          f"dark shots brightened (up to {changes[id(darkest)]:+.2f}), bright ones darkened "
          f"({changes[id(brightest)]:+.2f}): {w.light_note.text()}")
    w._select(darkest)
    shot("3-brightness")
    check(w.bright.isVisible() and w.bright.value() == round(changes[id(darkest)] * 10)
          and "Reelcut" in w.bright_label.text(), f"the selected shot's brightness shows: {w.bright_label.text()}")
    w.bright.setValue(-5)
    check(darkest.exposure == -0.5 and darkest.correction(True)[0] == -0.5 and "you" in w.bright_label.text()
          and w.bright_auto.isEnabled(), "moving its slider sets it by hand")
    w._bright_reset()
    check(darkest.exposure is None and w.bright.value() == round(changes[id(darkest)] * 10),
          "Reelcut's choice puts it back")
    w.even_box.setChecked(False)
    check(all(x.correction(e.even_light) == (0.0, 0.0) for x in e.active()) and abs(e.total() - song) < 0.06,
          "evening out off: every shot as filmed")
    w.even_box.setChecked(True)
    w._select(None)

    # The colour looks: shown at once on a picture of the shot, before and after
    from reelcut.looks import Grade

    def sides():
        """The middles of the two pictures, as colours."""
        return [w.player.sides.before.toImage(), w.player.sides.after.toImage()]

    def differ() -> float:
        a, b = sides()
        pts = [(a.width() * i // 9, a.height() * j // 9) for i in range(1, 9) for j in range(1, 9)]
        def rgb(c):
            return c.red(), c.green(), c.blue()
        return sum(abs(x - y) for q in pts for x, y in zip(rgb(a.pixelColor(*q)), rgb(b.pixelColor(*q)))) / len(pts)
    target = e.active()[3]
    w._select(target)
    def ticked() -> list[str]:
        return [k for k, (box, *_) in w.look_rows.items() if box.isChecked()]
    check(w.grade == Grade() and not ticked() and not w.film_box.isChecked() and not on_tab(w.film_rows)
          and not any(on_tab(slider) for _, slider, *_ in w.look_rows.values()), "no look to start with")
    w.look_rows["cinematic"][0].click()
    if w.player.mode == "shot":                             # (a shot that is shown just changes)
        w.player.compare_btn.setChecked(True)

    def caught_up():
        p = w.player
        return not (w.change_timer.isActive() or w.settle_timer.isActive() or p.as_set._busy or p._awaits
                    or p.as_set._next is not None or p._still_due.isActive() or p._look_due.isActive())
    wait(lambda: w.player.comparing and w.player.sides.after is not None and caught_up(), "the before/after picture", 10)
    check(e.grade == Grade.of("cinematic") and w.player.compare_btn.isChecked() and "Shot 4" in w.player.caption.text()
          and differ() > 3, f"ticking Cinematic shows it at once, before and after: {w.player.caption.text()} "
          f"(looks {ticked()}, button {w.player.compare_btn.isChecked()}, colours differ by {differ():.1f})")

    def seen():
        """The before/after picture, once it has caught up."""
        wait(caught_up, "the before/after picture", 10)
        return w.player.sides.after.toImage()
    one = seen()
    w.look_rows["warm"][0].click()
    both = seen()
    check(e.grade == Grade.of("cinematic", "warm") and both != one and on_tab(w.look_rows["warm"][1]),
          "Warm on top of it: both are used at the same time")
    w.look_rows["warm"][1].setValue(40)
    check(e.grade.strength("warm") == 0.4 and e.grade.strength("cinematic") == 1 and w.look_rows["warm"][2].text() == "40%"
          and seen() != both, "each with its own strength")
    w.look_rows["warm"][0].click()
    check(e.grade == Grade.of("cinematic") and seen() == one and not on_tab(w.look_rows["warm"][1]), "unticked, it is gone")
    w.look_rows["warm"][0].click()
    check(e.grade.strength("warm") == 0.4, "ticked again, it is as strong as before")
    w.look_rows["warm"][0].click()
    w.film_box.click()
    check(e.grade == Grade.of("cinematic", **film.USUAL) and on_tab(w.film_rows) and seen() != one,
          f"film texture: {', '.join(f'{k} {v:.0%}' for k, v in film.USUAL.items())}")
    w.grade_sliders["grain"][0].setValue(80)
    shot("3-looks")
    w.film_box.click()
    check(e.grade == Grade.of("cinematic") and seen() == one and not on_tab(w.film_rows), "and off again")
    w.film_box.click()
    texture = {**film.USUAL, "grain": 0.8}
    check(e.grade == Grade.of("cinematic", **texture), "on again, it is as it was")
    w.film_box.click()
    w.grade_sliders["warmth"][0].setValue(60)
    was = differ()
    wait(caught_up, "the slider", 10)
    check(abs(w.grade.warmth - 0.6) < 1e-6 and e.grade == w.grade and differ() != was
          and w.grade_sliders["warmth"][1].text() == "+60", "a slider changes it as it moves")
    shot("3-look")
    w.warm.setValue(-10)
    check(target.warmth == -0.5 and "cooler" in w.warm_label.text() and w._video_shots()[3].warmth == -0.5
          and w._video_shots()[2].warmth == 0, f"one shot's own colour: {w.warm_label.text()}")
    w.warm_reset.click()
    check(target.warmth == 0, "and back as filmed")
    h = w.player.histogram
    w.player.levels_btn.click()
    wait(lambda: not h.isHidden(), "the histogram", 10)
    was = h.levels
    w.blacks.setValue(-80)
    wait(lambda: h.levels is not was and h.levels.dark < was.dark and caught_up(), "what the blacks do", 10)
    check(target.blacks == -0.8 and w._video_shots()[3].blacks == -0.8 and h.levels.dark < was.dark
          and abs(h.levels.bright - was.bright) < 0.03, f"the blacks of one shot, down: {was.dark:.0%} -> {h.words()}")
    shot("3-histogram")
    w.blacks_reset.click()
    w.player.levels_btn.click()
    check(target.blacks == 0 and h.isHidden(), "and back as filmed, the histogram put away")
    sd = w.player.sides
    QTest.mousePress(sd, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, sd.picture().center().toPoint())
    QTest.mouseMove(sd, QPoint(int(sd.picture().left() + sd.picture().width() * 0.2), 40))
    QTest.mouseRelease(sd, Qt.MouseButton.LeftButton)
    check(abs(sd.split - 0.2) < 0.02, "the line between the two can be dragged")
    w.player.next_shot()
    wait(lambda: w.player.media.isPlaying() and w.player.place > e.active()[4].start + 0.3, "the next shot", 30)
    check(w.selected is e.active()[4] and "Shot 5" in w.player.caption.text() and w.player.comparing
          and w.player.stack.currentWidget() is sd, "next plays the next shot, before and after")
    w.player.media.pause()
    w.grade_reset.click()
    check(w.grade == Grade.of("cinematic") and not w.grade_reset.isEnabled(), "the sliders reset, the look stays")
    cube = args.out / "Golden hour.cube"
    cube.write_text("LUT_3D_SIZE 2\n" + "\n".join(f"{r} {0.9 * g} {0.5 * b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    w.use_cube(cube)
    own = w.look_rows["own"][0]
    check(own.text() == "Golden hour" and ticked() == ["cinematic", "own"] and e.grade.strength("own") == 1
          and (check_dir / e.grade.lut).read_bytes() == cube.read_bytes(),
          "your own .cube file is one of the looks")
    (args.out / "bad.cube").write_text("not a table")
    w.use_cube(args.out / "bad.cube")
    check(problems and "bad.cube" in problems[-1] and own.text() == "Golden hour" and own.isChecked(),
          f"a broken one is refused, the look stays: {problems[-1]}")
    problems.clear()
    own.click()
    check(w.grade == Grade.of("cinematic") and on_tab(own), "unticked, it is still offered")
    w.look_rows["cinematic"][0].click()
    wait(caught_up, "", 10)
    check(w.grade == Grade() and not ticked(), "none ticked: as filmed again")
    w.player.compare_btn.setChecked(False)
    check(not w.player.comparing and w.player.stack.currentWidget() is not sd, "Before / after switched off")
    w._select(None)

    # Matching a song with "Keep this length" ticked: the other shots make up for a change made by hand
    check(w.pin_box.isEnabled() and not w.pin_box.isChecked(), "the song's length can be kept or not")
    w.pin_box.click()
    first = e.active()[0]
    w._toggle_shot(first)
    check(not first.enabled and abs(e.total() - song) < 0.06, f"untick a shot -> still {e.total():.2f} s")
    w._toggle_shot(first)
    check(first.enabled, "tick it again")
    shown = w.strip.shots()
    w._reordered(list(reversed(shown)))
    check(e.order == "custom" and e.active()[0] is [s for s in reversed(shown) if s.enabled][0],
          "drag to reorder -> my own order")
    w.order_box.setCurrentIndex(w.order_box.findData("time"))
    wait(lambda: True, "")
    s = e.active()[2]
    w._select(s)
    w._trimmed(round(s.start + 0.5, 1), round(s.start + 3.5, 1))
    check(s.locked and abs(s.length - 3.0) < 1e-6 and abs(e.total() - song) < 0.06,
          f"trim a shot to 3.0 s -> others adjust, still {e.total():.2f} s")
    shot("3-trimmed")
    w._untrim()
    check(not s.locked, "let Reelcut decide again")
    # ... and without it they stay as they are, until the video is fitted to the song again.
    tab = tabs.currentIndex()
    tabs.setCurrentIndex(0)                    # (where it is said)
    w.pin_box.click()
    keeps, total = {id(x): (x.start, x.end, x.speed) for x in e.active() if x is not s}, e.total()
    w._trimmed(s.start, s.start + [v for v in w.clipbar.lengths if v < s.source_length - 1][-1])
    moved = sum((x.start, x.end, x.speed) != keeps[id(x)] for x in e.active() if x is not s)
    check(len(e.active()) == len(keeps) + 1 and moved <= len(keeps) // 3 and e.total() < total - 0.5
          and w.fit_btn.isVisible() and "shorter than the song" in w.length_info.text(),
          f"without it {len(keeps) - moved} of the {len(keeps)} others stay just as they were: {total:.2f} -> {e.total():.2f} s")
    shot("3-off-the-song")
    w.fit_btn.click()
    check(abs(e.total() - song) < 0.06 and s.locked and not w.fit_btn.isVisible(), f"and fitted again: {e.total():.2f} s")
    w._untrim()
    w.fit_btn.click()
    tabs.setCurrentIndex(tab)

    # With a set length it's the length that follows: the other shots stay as they are, cuts on the beat ...
    def others(but):
        return {id(x): (round(x.start, 3), round(x.end, 3), x.speed) for x in e.active() if x is not but}

    def off_beat():
        grid = w.song.beats.grid("beat", e.total() + 5)
        return max(min(abs(grid - t)) for t in cut_times(e))

    def box_shows():
        return w._target_seconds() == int(round(e.total())) and e.target == e.total() == w._exact
    w.len_target.setChecked(True)
    w.target_box.setTime(QTime(0, 1, 30))
    wait(lambda: w.target_box.settled, "the new length")
    w.target_box.setTime(QTime(0, 2, 0))
    wait(lambda: w.target_box.settled, "the new length")
    was, s, n = e.total(), e.active()[2], len(e.active())
    w._select(s)
    before, longer = others(s), [v for v in w.clipbar.lengths if v > s.source_length + 1][0]
    w._trimmed(s.start, s.start + longer)
    moved = [i for i, v in others(s).items() if v != before[i]]
    check(s.locked and e.total() > was + 0.9 and len(moved) <= n // 3 and off_beat() <= 0.041 and box_shows(),
          f"a shot made longer: the video goes from {was:.2f} to {e.total():.2f} s, and {n - 1 - len(moved)} of the "
          f"{n - 1} others stay just as they were")
    check("Keep this length" in w.length_info.text() and w.settings.value("target_seconds", 0, type=int) == 120,
          "it says so, and the next video doesn't start from that length")
    shot("3-follows")
    mine, was, o = (s.start, s.end), e.total(), e.active()[5]
    w._toggle_shot(o)
    check(not o.enabled and len(e.active()) == n - 1 and (s.start, s.end) == mine and e.total() < was - 1 and box_shows(),
          f"a shot unticked: {e.total():.2f} s")
    w._toggle_shot(o)
    lengths, was = [x.length for x in e.active()], e.total()
    for box in (w.slow_box, w.beat_speed_box, w.hold_box):
        box.click()
        box.click()
    now = [x.length for x in e.active()]
    check(len(now) == len(lengths) and max(abs(a - b) for a, b in zip(now, lengths)) < 1e-6 and abs(e.total() - was) < 1e-6,
          f"options leave the lengths alone (still {e.total():.2f} s)")
    # ... unless "Keep this length" is ticked. A new length cuts the others again, but not the one set by hand.
    w.pin_box.click()
    o = e.active()[4]
    w._select(o)
    w._trimmed(o.start, o.start + [v for v in w.clipbar.lengths if v < o.source_length][-1])
    check(abs(e.total() - was) < 0.06 and (s.start, s.end) == mine and o.locked,
          f"with 'Keep this length' the others make up for it: {was:.2f} -> {e.total():.2f} s")
    w.pin_box.click()
    w.target_box.setTime(QTime(0, 1, 40))
    wait(lambda: w.target_box.settled, "the new length")
    check(abs(e.total() - 100) < 0.06 and (s.start, s.end) == mine and s.enabled,
          f"a new length, {e.total():.2f} s, keeps the shot set by hand")
    for x in (s, o):
        w._select(x)
        w._untrim()
        x.user = None
    w.target_box.setTime(QTime(0, 2, 0))
    wait(lambda: w.target_box.settled, "the new length")
    w.len_song.setChecked(True)
    wait(lambda: True, "")
    check(abs(e.total() - song) < 0.06, "as long as the song again")
    e.shots.sort(key=lambda x: (x.clip.recorded is None, x.clip.recorded, x.pick_start))
    w._select(None)

    # A click plays one shot from its preview copy; the mouse passing over the shots doesn't
    wait(lambda: not w.is_busy("proxies"), "preview copies", timeout=1800)
    e.shots.sort(key=lambda x: not x.enabled)            # (the shots in the video first, so that they are in view)
    w.refresh()
    w.strip.horizontalScrollBar().setValue(0)

    def mouse(widget, kind, at, held=True):
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        QApplication.sendEvent(widget, QMouseEvent(kind, QPointF(at), widget.mapToGlobal(QPointF(at)),
                                                   none if kind == QEvent.Type.MouseMove else left, left if held else none,
                                                   Qt.KeyboardModifier.NoModifier))

    def tile(i):
        return w.strip.visualItemRect(w.strip.item(i)).center() + QPoint(0, 20)
    was = w.player.mode, w.player.source, w.player.media.position(), w.selected
    for i in (0, 2, 1):
        mouse(w.strip.viewport(), QEvent.Type.MouseMove, tile(i), held=False)
        until = time.time() + 0.6
        wait(lambda: time.time() > until, "")
    check((w.player.mode, w.player.source, w.player.media.position(), w.selected) == was,
          "the mouse resting on a shot plays nothing")
    QTest.mouseClick(w.strip.viewport(), Qt.MouseButton.LeftButton, pos=tile(1))
    s = w.strip.shots()[1]
    wait(lambda: w.player.media.position() > s.start * 1000 + 300, "shot plays", timeout=30)
    check(w.player.mode == "shot" and w.selected is s and w.player.media.isPlaying(),
          f"a click plays it ({w.player.media.position() / 1000 - s.start:.1f} s in)")

    # Pulling a yellow bar shows the picture there, and it stays when the bar is let go
    pictures = []
    sink = w.player.video.item.videoSink()

    def came(f):
        pictures.append(f.startTime() / 1e6 if f.isValid() else -1)
    sink.videoFrameChanged.connect(came)
    bar = w.clipbar

    def stands():
        return [(id(x), x.start, x.end, x.speed, x.enabled, x.locked) for x in e.shots]
    stood = [stands()]
    for which, by in (("start", 0.6), ("end", -0.7), ("end", 0.4)):
        x = bar._x(bar.a if which == "start" else bar.b)
        to = bar._x((bar.a if which == "start" else bar.b) + by)
        pictures.clear()
        mouse(bar, QEvent.Type.MouseMove, QPointF(x, 30), held=False)
        mouse(bar, QEvent.Type.MouseButtonPress, QPointF(x, 30))
        for k in range(1, 9):
            mouse(bar, QEvent.Type.MouseMove, QPointF(x + (to - x) * k / 8, 30))
            QApplication.processEvents()
        now = bar.a if which == "start" else bar.b - rapp.LAST_PICTURE
        wait(lambda: pictures and now - 0.04 < pictures[-1] < now + 0.01, f"the picture at the {which} bar", 5)
        label = w.trim_label.text()
        mouse(bar, QEvent.Type.MouseButtonRelease, QPointF(to, 30), held=False)
        until = time.time() + 0.5
        wait(lambda: time.time() > until, "")
        stay = sum(x in stood[-1] for x in stands() if x[0] != id(s) and x[4])
        check((s.start, s.end) == (bar.a, bar.b) and s.locked and not w.player.media.isPlaying()
              and now - 0.04 < pictures[-1] < now + 0.01 and mm(s.start) in label and mm(s.end) in label
              and stay >= 2 * (len(e.active()) - 1) // 3,
              f"pulling its {which} by {by:+.1f} s shows the picture there, and {stay} of the {len(e.active()) - 1} others "
              f"stay just as they were: {w.player.caption.text()}")
        stood.append(stands())

    # Undo takes the pulls back one by one, and the picture follows; Redo brings them again
    def key(k):
        pictures.clear()
        QTest.keyClick(w, k, Qt.KeyboardModifier.ControlModifier)
        until = time.time() + 0.7
        wait(lambda: time.time() > until, "")

    def shown(at):
        return bool(pictures) and at - 0.04 < pictures[-1] < at + 0.01 and not w.player.media.isPlaying()
    seen = []
    for k, back, at in ((Qt.Key.Key_Z, 2, "end"), (Qt.Key.Key_Z, 1, "end"), (Qt.Key.Key_Z, 0, "start"),
                        (Qt.Key.Key_Y, 1, "start"), (Qt.Key.Key_Y, 2, "end"), (Qt.Key.Key_Y, 3, "end")):
        key(k)
        seen.append(stands() == stood[back] and w.selected is s and w.player.window_ == (s.start, s.end)
                    and shown(s.start if at == "start" else s.end - rapp.LAST_PICTURE))
    check(all(seen) and w.undo_btn.isEnabled() and not w.redo_btn.isEnabled(),
          f"Ctrl+Z takes the three pulls back one by one and Ctrl+Y brings them again, each with its picture {seen}")
    sink.videoFrameChanged.disconnect(came)
    shot("3-pulled")
    w._untrim()
    w.order_box.setCurrentIndex(w.order_box.findData("music"))          # (and the shots back in the order they had)
    w.order_box.setCurrentIndex(w.order_box.findData("time"))

    # Steadying: after the preview copies, the clips are checked for shake
    check(len(w.motions) == len(all_clips) and not w.motion_progress, f"all {len(all_clips)} clips checked for shake")
    numbers = {id(x): i + 1 for i, x in enumerate(e.active())}
    shaky = [x for x in e.active() if w.steady_of(x) is not None and w.steady_of(x).steadied]
    note = w.steady_note.text()
    print("      shake (4K px) by shot:", ", ".join(f"{numbers[id(x)]}: {w.steady_of(x).shake:.1f}" for x in e.active()))
    if shaky:
        check(all(w.strip.badges.get(id(x)) == ("Steadied", True) for x in shaky) and "steadied" in note
              and len(w.strip.badges) == len([x for x in w.strip.shots() if w.steady_of(x).steadied]),
              f"{len(shaky)} shots shake, each labelled 'Steadied': {note}")
        w._select(shaky[0])
        check("steadied" in w.trim_label.text(), "the selected shaky shot says so too")
        shot("4-steadied")
        w.steady_box.setChecked(False)
        check(all(w.strip.badges.get(id(x)) == ("Shakes", False) for x in shaky)
              and "Tick the box" in w.steady_note.text() and all(w._video_steady(x) is None for x in e.active())
              and not w.settings.value("steady", True, type=bool),
              f"steadying off: labelled 'Shakes', left as filmed: {w.steady_note.text()}")
        w.steady_box.setChecked(True)
        check(all(w._video_steady(x) is not None for x in shaky), "and on again")
        w._select(None)
    else:
        check("None of the shots shake" in note, f"no shot shakes: {note}")

    # Speed: once the clips' movement is known, fast shots are slowed down and slow passes sped up,
    # each keeping its length in the video.
    lengths, total = [x.length for x in e.active()], e.total()
    print("      speeds by shot:", ", ".join(f"{numbers[id(x)]}: {x.speed:g}{x.speed_why[:1]}" for x in e.active()
                                            if abs(x.speed - 1) > 1e-3) or "all as filmed")
    print("     ", w.speed_note.text())
    changed = [x for x in e.active() if abs(x.speed - 1) > 1e-3]
    check(all(abs(x.source_length - x.length * x.speed) < 2e-3 and x.speed_why for x in changed)
          and all(abs(v.speed - x.speed) < 1e-9 for v, x in zip(w._video_shots(), e.active()))
          and bool(w.speed_note.text()),
          f"{len(changed)} shots at another speed, each showing its length x speed of its clip: {w.speed_note.text()}")
    w.slow_box.setChecked(False)
    w.fast_box.setChecked(False)
    check(all(x.speed_why in ("", "beat") for x in e.active()) and abs(e.total() - total) < 0.06
          and not w.settings.value("slow_motion", True, type=bool) and ("tick" in w.speed_note.text()) == bool(changed),
          f"slow motion and speeding up off: back to as filmed, still {e.total():.1f} s: {w.speed_note.text()}")
    w.slow_box.setChecked(True)
    w.fast_box.setChecked(True)
    target = e.active()[2]
    w._select(target)
    check(w.speed_slider.isVisible(), "the selected shot has a speed slider")
    w.speed_slider.setValue(speed_steps.index(2.0))
    wait(lambda: target.speed_set == 2.0, "the speed (once the slider has come to rest)", 5)
    check(target.speed == 2.0 and "you" in w.speed_label.text() and w.speed_auto.isEnabled()
          and (abs(target.length - lengths[2]) < 0.06 or target.speed_short and target.length < lengths[2])
          and abs(target.source_length - 2 * target.length) < 2e-3 and w._video_shots()[2].speed == 2.0,
          f"setting it to 2x by hand: {w.speed_label.text()}, {target.source_length:.1f} s of its clip in "
          f"{target.length:.1f} s")
    shot("4-speed")
    w._speed_reset()
    check(target.speed_set is None and abs(e.total() - total) < 0.06, "Reelcut's choice again")
    w._select(None)

    # Holding the exposure: DJI drones record the exposure of every frame, and where the camera
    # changed it within a shot (the sky or the sun coming into view), that is undone.
    wait(lambda: not w.is_busy("light"), "the light measured")
    recorded = sum(w.cameras.get(c.key) is not None for c in all_clips)
    check(recorded >= len(all_clips) - 3, f"the camera's own record of every frame read for {recorded} of {len(all_clips)} clips")
    held = [x for x in e.active() if w.hold_of(x) is not None]
    note = w.hold_note.text()
    print("      exposure evened out by shot (stops):",
          ", ".join(f"{numbers[id(x)]}: {w.hold_of(x).range:.2f} of {w.hold_of(x).swing:.2f}" for x in held) or "none")
    if held:
        check("evened out" in note and all(w._video_hold(x) is not None for x in held)
              and all(w._video_hold(x) is None for x in e.active() if x not in held),
              f"{len(held)} shots have their exposure held: {note}")
        w._select(held[0])
        check("evened out" in w.trim_label.text(), "the selected held shot says so too")
        shot("4-held")
        w.hold_box.setChecked(False)
        check("Tick the box" in w.hold_note.text() and all(w._video_hold(x) is None for x in e.active())
              and not w.settings.value("hold_exposure", True, type=bool),
              f"holding off: left as filmed: {w.hold_note.text()}")
        w.hold_box.setChecked(True)
        check(all(w._video_hold(x) is not None for x in held), "and on again")
        w._select(None)
    else:
        check("None of the shots needs it" in note, f"no shot needs its exposure held: {note}")

    # Preview
    t = time.time()
    w.make_preview(autoplay=True)
    wait(lambda: w.player.mode == "preview" and w.player.media.duration() > 0, "preview")
    made = time.time() - t
    dur = w.player.media.duration() / 1000
    check(abs(dur - e.total()) < 0.3, f"preview made in {made:.1f} s, {dur:.1f} s long")
    wait(lambda: w.player.media.position() > 1500, "preview plays", timeout=30)
    marks = e.starts()                          # (it began at the shot looked at last)
    n = next(i for i, m in enumerate(marks) if m > w.player.place + 0.05)
    w.player.next_shot()
    wait(lambda: True, "")
    check(abs(w.player.media.position() / 1000 - marks[n]) < 0.6, f"next shot jumps to shot {n + 1}")
    w.player.seek(0.0)
    w.player.next_shot()
    wait(lambda: abs(w.player.media.position() / 1000 - marks[1]) < 0.6, "from the beginning, it jumps to shot 2", 5)
    shot("4-preview")

    # A change updates the Preview by itself
    n = w.preview_n
    w._toggle_shot(e.active()[0])
    wait(lambda: w.preview_n > n and not w.is_busy("preview") and w.player.media.duration() > 0, "auto preview")
    check(w.preview_n > n, "unticking a shot updates the Preview by itself")

    # A tall video for phones: each shot's window goes where something stands out, it can be
    # dragged on the picture, and the Preview is tall, with the title on it.
    def frame_at(video: Path, t: float, size: tuple[int, int]):
        import numpy as np
        raw = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-ss", f"{t:.2f}", "-i", str(video),
                              "-frames:v", "1", "-vf", "format=gray", "-f", "rawvideo", "-"], capture_output=True,
                             creationflags=media.NO_WINDOW).stdout
        return np.frombuffer(raw, np.uint8).reshape(size[1], size[0]).astype(float)

    def video_size(video: Path) -> tuple[int, int]:
        out = subprocess.run([str(paths.ffmpeg_tool("ffprobe")), "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
                             capture_output=True, text=True, creationflags=media.NO_WINDOW).stdout.strip()
        return tuple(int(v) for v in out.split(","))

    e = w.edit
    plain_preview = w.preview_dir / f"preview-{w.preview_n}.mp4"
    plain = frame_at(plain_preview, 2.5, (960, 540))
    w.shape_box.setCurrentIndex(w.shape_box.findData("tall"))
    wait(lambda: True, "")
    check(w.size_box.currentIndex() == 1 and w.make_btn.text() == "Make tall 1080p video"
          and w.size_box.itemText(1) == "1080p (1080 × 1920)",
          "tall: 1080 × 1920 suggested (the window from 4K is 1216 pixels wide)")
    w.size_box.setCurrentIndex(0)
    wait(lambda: True, "")
    check(on_tab(w.size_note) and "enlarges" in w.size_note.text(), f"4K tall says it enlarges: {w.size_note.text()}")
    w.size_box.setCurrentIndex(1)
    act = e.active()
    wait(lambda: all(x.clip.key in w.standouts for x in act), "what stands out in the clips", timeout=600)
    places = [w.window_at(x) for x in act]
    # The Preview follows the change of shape by itself.
    n = w.preview_n
    w.refresh()
    wait(lambda: w.preview_n > n and not w.preview_timer.isActive() and not w.is_busy("preview")
         and w.player.mode == "preview", "the Preview made tall by itself")
    tall_plain = w.preview_dir / f"preview-{w.preview_n}.mp4"
    check(video_size(tall_plain) == (304, 540), "the Preview turns tall by itself (304 × 540)")
    first = frame_at(tall_plain, 2.5, (304, 540))
    if w._video_steady(act[0]) is None:
        # The same moment in the wide Preview, where the first shot's window is.
        x0 = int(round((960 - 304) * places[0] / 2)) * 2
        away = abs(first - plain[:, x0:x0 + 304]).mean()
        check(away < 12, f"its first shot is the window placed for it (differs by {away:.1f} of 255)")
    print("      windows (0 = left, 1 = right):", ", ".join(f"{i + 1}: {p:.2f}" for i, p in enumerate(places)))
    check(all(0.0 <= p <= 1.0 for p in places),
          f"{sum(abs(p - 0.5) > 0.01 for p in places)} of {len(places)} shots' windows moved to what stands out")
    x = act[0]
    w._select(x, play=True)
    wait(lambda: w.player.mode == "shot" and w.player.video.window_ is not None
         and w.player.video.picture().width() > 10, "the shot with its window", timeout=60)
    check(abs(w.player.video.window_[0] - 1216 / 3840) < 0.01 and w.place.isVisible()
          and "Reelcut's choice" in w.place_label.text(),
          f"the shot shows the tall window, a third of the picture wide: {w.place_label.text()}")
    vp, r = w.player.video.viewport(), w.player.video._window_rect()
    left = QPoint(int(w.player.video.picture().left()) + 2, int(r.center().y()))
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, r.center().toPoint())
    QTest.mouseMove(vp, left)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, left)
    wait(lambda: True, "")
    check(x.window_at is not None and x.window_at < 0.05 and "set by you" in w.place_label.text()
          and w.place.value() < 5, f"dragging it to the left edge puts it there: {w.place_label.text()}")
    shot("5-tall-shot")
    w.place_auto.click()
    check(x.window_at is None and abs(w.player.video.window_[1] - places[0]) < 1e-6, "Reelcut's choice puts it back")
    w.title_edit.setText("Window test")
    w.preview_timer.stop()
    n = w.preview_n
    w.make_preview(autoplay=True)
    wait(lambda: w.preview_n > n and not w.is_busy("preview") and w.player.mode == "preview"
         and w.player.media.duration() > 0, "the tall Preview with a title")
    titled = frame_at(w.preview_dir / f"preview-{w.preview_n}.mp4", 2.5, (304, 540))
    away = abs(titled[:200] - first[:200]).mean()         # above the title: the same picture
    text = (titled[240:330] - first[240:330]).max()        # where the title is: white letters
    check(away < 3 and text > 80, f"the title is on it (letters up to {text:.0f} brighter), the rest unchanged")
    wait(lambda: w.player.media.position() > 1500, "the tall Preview plays", timeout=30)
    shown = w.player.video.picture()
    check(abs(shown.width() / shown.height() - 304 / 540) < 0.02, "and plays here, tall")
    shot("5-tall-preview")
    w.title_edit.setText("")
    w.shape_box.setCurrentIndex(w.shape_box.findData("wide"))
    wait(lambda: not w.is_busy("preview"), "")

    # Style change: picks again without the AI looking at everything again
    def restyled(what):
        wait(lambda: not w._repick_timer.isActive() and not w.is_busy("repick"), what)
        return w.edit

    def kinds(e):
        return {j.xfade for j in e.joins()}

    t = time.time()
    w.preset_box.setCurrentIndex(w.preset_box.findData("upbeat"))
    e = restyled("upbeat")
    # 200 s of 2-4 s shots from these 15 HDR clips needs more different views than they have: some
    # shots run longer rather than skip ahead along one flight (views.py), and the window says so.
    # (The music decides the exact lengths: where this song runs a little fast, three beats are
    # 1.997 s and nine 6.04 s, so the limits hold to a few hundredths of a second. And when the song
    # can't be divided otherwise, a shot or two run one beat past the limit.)
    act = e.active()
    longer = [sh for sh in act if sh.length > 4.0 + 1e-6]
    jumps = [k for k in range(1, len(act)) if e.views.same(act[k - 1].clip, act[k - 1].end, act[k].clip, act[k].start)]
    limit = 4.0 * e.stretch + 0.05
    check(all(2.0 - 0.05 <= sh.length <= limit + e.beat for sh in act) and sum(sh.length > limit for sh in act) <= 2
          and abs(e.total() - song) < 0.06 and on_grid(e, e.beats) and not jumps
          and (not longer or "longer than 4 s" in w.length_info.text()),
          f"upbeat style: {len(act)} shots of 2-4 s ({len(longer)} up to "
          f"{max(sh.length for sh in act):.2f} s, said so), all cuts on the beat, none where the camera "
          f"carries on ({jumps}), {e.total():.2f} s, in {time.time() - t:.0f} s")
    joins = [j.xfade for j in e.joins()]
    check(joins.count(None) > len(joins) / 2 and {"wipeleft", "zoomin"} <= set(joins),
          f"upbeat: mostly hard cuts ({joins.count(None)} of {len(joins)}), some wipes and zooms")
    w.preset_box.setCurrentIndex(w.preset_box.findData("calm"))
    e = restyled("calm")
    calm_join = e.style.overlap(e.beat)
    act = e.active()
    outside = [(round(sh.length, 2), sh.kind, sh.user, sh.locked) for sh in act
               if not 6.0 - 1e-6 <= sh.length <= 12.0 * e.stretch + 1e-6]
    jumps = [k for k in range(1, len(act)) if e.views.same(act[k - 1].clip, act[k - 1].end, act[k].clip, act[k].start)]
    check(not outside and kinds(e) == {"fade"}
          and all(j.duration == calm_join for j in e.joins()) and abs(calm_join - 2.0) <= e.beat / 2
          and abs(e.total() - song) < 0.06 and on_grid(e, e.beats) and not jumps,
          f"calm style: {len(act)} shots of 6-12 s, {calm_join:.2f} s dissolves (whole beats), "
          f"cuts on the bar, none where the camera carries on, {e.total():.2f} s"
          + (f" [outside {outside}, stretch {e.stretch}, kinds {kinds(e)}, on grid {on_grid(e, e.beats)}, "
             f"jumps {jumps}, short {e.shortfall:.1f}]" if outside or jumps or not on_grid(e, e.beats) else ""))
    w._show_details(True)
    w.tick_boxes["fadeblack"].setChecked(True)
    e = restyled("tick a transition")
    check(w.preset_box.currentData() == "custom" and kinds(e) == {"fade", "fadeblack"}
          and abs(e.total() - song) < 0.06, "ticking another transition makes it Custom, taking turns")
    w.shortest_box.setValue(5.0)
    e = restyled("shortest shot")
    check(min(sh.length for sh in e.active()) >= 5.0 - 1e-6 and w.analysis.settings.shot_lengths == (5.0, 12.0)
          and abs(e.total() - song) < 0.06, "the shortest shot set to 5 s: picked again")
    shot("5-custom")
    w.preset_box.setCurrentIndex(w.preset_box.findData("balanced"))
    e = restyled("balanced")
    check(w.preset_box.currentData() == "balanced" and kinds(e) == {None, "fade"}
          and not w.tick_boxes["fadeblack"].isChecked() and w.shortest_box.value() == 4.0,
          "back to Balanced: its settings are filled in again")
    shot("5-balanced-again")

    # The clips' own sound: a shot from a clip with sound goes through the whole path (speech is
    # looked for, the sound is mixed and handed to the Preview). The drone clip has no sound
    # stream, so its "sound" is silence and the music plays on, not lowered.
    e = w.edit
    voiced = e.active()[0].clip
    voiced.audio = True
    w.refresh()
    w.preview_timer.stop()          # this test makes the Preview itself
    remembered_sound = w.settings.value("clip_sound", "speech")
    check(on_tab(w.sound_box), "a clip with sound: the choice is offered")
    w.sound_box.setCurrentIndex(w.sound_box.findData("speech"))
    w.preview_timer.stop()
    shot("7-clip-sound")
    n = w.preview_n
    w.preview_ready = None          # (there may be one of just this edit already, from before the clip had sound)
    w.make_preview(autoplay=False)
    wait(lambda: w.preview_n > n and not w.is_busy("preview"), "preview with the clips' sound")
    prev = w.preview_dir / f"preview-{w.preview_n}.mp4"
    streams = subprocess.run([str(paths.ffmpeg_tool("ffprobe")), "-v", "error", "-show_entries",
                              "stream=codec_type", "-of", "csv=p=0", str(prev)], capture_output=True,
                             text=True, creationflags=media.NO_WINDOW).stdout.split()
    check(streams == ["video", "audio"] and not list(sound.sound_dir().glob("track-*.f32")),
          "the Preview has the mixed sound, and the mixed track file is tidied away")
    voiced.audio = False
    w.sound_box.setCurrentIndex(max(0, w.sound_box.findData(remembered_sound)))
    w.refresh()

    # Free music: the AI judges the mood, the songs are ranked, the first one is used. First the
    # music that needs no credit (shown first), then the bigger choice that needs a credit.
    seen = {}
    w.settings.setValue("music_source", library.FREE)

    def choose_first(box, source):
        box.show()
        if box.source != source:
            box.source_buttons[source].setChecked(True)
        for _ in range(10):
            qapp.processEvents()
        seen["feels"], seen["first"], seen["source"] = list(box.ai_feels), box._track(), box.source
        box.grab().save(str(args.out / f"8-music-finder-{source}.png"))
        box._use()
        box.player.stop()
        return 1
    finder.MusicFinder.exec = lambda box: choose_first(box, library.FREE)
    t = time.time()
    w._find_music()
    wait(lambda: "feels" in seen, "the music finder", timeout=300)
    first = seen["first"]
    check(seen["source"] == library.FREE and first is not None and not first.needs_credit,
          f"the music that needs no credit comes first: '{first.title}' ({', '.join(first.feels)}), "
          f"in {time.time() - t:.0f} s")
    wait(lambda: w.song is not None and w.song.path == library.local_path(first), "downloading the song", timeout=300)
    check(library.needs_no_credit(w.song.path) and library.credit_for(w.song.path) == ""
          and "no credit" in w.music_label.text(),
          f"downloaded {w.song.path.name} ({first.origin}), checked to be the file it published; no credit needed")
    free_song = w.song.path
    shot("8-music-free-chosen")

    seen.clear()
    finder.MusicFinder.exec = lambda box: choose_first(box, library.CREDITED)
    t = time.time()
    w._find_music()
    wait(lambda: "feels" in seen, "the music finder", timeout=300)
    check(seen["feels"] and seen["first"] is not None and seen["first"].needs_credit
          and w.settings.value("music_source") == library.CREDITED,
          f"the AI says the video feels {', '.join(seen['feels'])}; first song with a credit "
          f"'{seen['first'].title}' ({', '.join(seen['first'].feels)}), in {time.time() - t:.0f} s")
    wait(lambda: w.song is not None and w.song.path == library.local_path(seen["first"]), "downloading the song",
         timeout=300)
    check(library.credit_for(w.song.path) == seen["first"].credit and seen["first"].composer in seen["first"].credit
          and "credit" in w.music_label.text(), f"downloaded {w.song.path.name}; its credit is kept and mentioned")
    shot("8-music-chosen")

    # A short real video: 0:20, tall 1080p HDR, with a title, one shot's window moved by hand
    w.target_box.setTime(QTime(0, 0, 20))
    wait(lambda: w.target_box.settled, "the new length")
    w.shape_box.setCurrentIndex(w.shape_box.findData("tall"))
    w.size_box.setCurrentIndex(1)
    w.title_edit.setText("Reelcut")
    w.end_edit.setText("The end")
    wait(lambda: True, "")
    e = w.edit
    w._toggle_shot(next(x for x in e.shots if not x.enabled and x.kind == "pick"))    # one ticked in by hand
    w._select(e.active()[1])
    w.bright.setValue(-3)                                                            # one darkened by hand
    w.warm.setValue(6)                                                               # and made warmer
    w.look_rows["vivid"][0].click()                                                  # two looks on all of it
    w.look_rows["vivid"][1].setValue(70)
    w.look_rows["teal_orange"][0].click()
    w.film_box.click()                                                               # and film's texture, as above
    w.place.setValue(80)                                                             # its window moved
    w._select(e.active()[2])
    w.speed_slider.setValue(speed_steps.index(1.5))                                  # one sped up by hand
    w._select(None)

    long = e.total()
    check(long > 21 and w._target_seconds() == int(round(long)), f"the shot ticked in made it longer: {long:.2f} s")

    def state(ed):
        return [(x.clip.key, x.kind, round(x.start, 3), round(x.end, 3), x.enabled, x.locked, x.exposure,
                 x.window_at, x.warmth, round(x.speed, 4), x.speed_set) for x in ed.shots]
    before, before_style = state(e), w.style
    t = time.time()
    w.make_video()
    shot("6-making")
    wait(lambda: not w.is_busy("render"), "render")
    check(render_out.exists(), f"video made in {time.time() - t:.0f} s: {render_out.stat().st_size / 1e6:.0f} MB")
    probe = subprocess.run([str(paths.ffmpeg_tool("ffprobe")), "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height,profile,color_transfer:format=duration",
                            "-of", "compact=p=0", str(render_out)], capture_output=True, text=True,
                           creationflags=media.NO_WINDOW).stdout.strip()
    print("     ", probe)
    check("width=1080" in probe and "height=1920" in probe and "arib-std-b67" in probe and "Main 10" in probe,
          "tall 1080 × 1920 HDR (HLG, 10-bit)")
    length = float(probe.split("duration=")[1].split("|")[0])
    check(abs(length - e.total()) < 0.1, f"{length:.2f} s long, with cuts and dissolves mixed")
    credit_file = render_out.with_name(f"{render_out.stem} - music credit.txt")
    check(credit_file.exists() and library.credit_for(w.song.path) in credit_file.read_text(encoding="utf-8"),
          f"the music credit is saved next to it ({credit_file.name})")

    # Its edit is saved next to it, and reopening it puts everything back
    saved = render_out.with_suffix(".reelcut")
    kept = json.loads(saved.read_text(encoding="utf-8"))
    check(saved.exists() and len(kept["video_shots"]) == len(e.active()) and kept["steady"] is True
          and kept["on_beat"] is True and kept["hold_exposure"] is True
          and sum("zoom" in v for v in kept["video_shots"]) == sum(w._video_steady(x) is not None for x in e.active())
          and sum("held" in v for v in kept["video_shots"]) == sum(w._video_hold(x) is not None for x in e.active()),
          f"its edit is saved next to it ({saved.stat().st_size / 1000:.0f} kB), "
          f"{sum('zoom' in v for v in kept['video_shots'])} shots steadied, "
          f"{sum('held' in v for v in kept['video_shots'])} with the exposure held")
    check(kept["slow_motion"] is True and kept["speed_up"] is True and kept["beat_speed"] is True
          and [v.get("speed", 1) for v in kept["video_shots"]] == [round(x.speed, 4) for x in e.active()]
          and kept["video_shots"][2].get("speed") == e.active()[2].speed,
          f"the speeds are saved: {[v.get('speed', 1) for v in kept['video_shots']]}")
    check(kept["size"] == [1080, 1920] and kept["titles"]["title"] == "Reelcut"
          and kept["video_shots"][1].get("at") == 0.8 and kept["video_shots"][1].get("warmth") == 0.3
          and kept["look"] == {"looks": {"vivid": 0.7, "teal_orange": 1.0}, **texture},
          "the shape, the text, the looks and the shot's own window and colour are saved too")
    w.preset_box.setCurrentIndex(w.preset_box.findData("calm"))          # change things, to see them come back
    w.size_box.setCurrentIndex(0)
    w.target_box.setTime(QTime(0, 1, 0))
    wait(lambda: w.target_box.settled, "the new length")
    w.steady_box.setChecked(False)
    w.hold_box.setChecked(False)
    w.slow_box.setChecked(False)
    for box in (w.look_rows["vivid"][0], w.look_rows["teal_orange"][0], w.film_box):
        box.click()
    w.shape_box.setCurrentIndex(w.shape_box.findData("wide"))
    w.title_edit.setText("")
    w.end_edit.setText("")
    wait(lambda: not w.is_busy("repick"), "re-picking")
    t = time.time()
    w.open_edit(render_out)
    wait(lambda: w.reopened and w.pages.currentIndex() == 2 and not w.is_busy("analysis"), "reopening")
    r = w.edit
    parts = {"shots": state(r) == before, "style": w.style == before_style, "length": abs(r.total() - long) < 0.01,
             "size": w.size_box.currentIndex() == 1, "target": w._target_seconds() == int(round(long)),
             "label": "Reopened" in w.folder_label.text(), "steady": w.steady_box.isChecked() and r.steady,
             "hold": w.hold_box.isChecked() and r.hold_exposure,
             "speed": w.slow_box.isChecked() and r.slow_motion and w.fast_box.isChecked() and r.speed_up,
             "beat": w.beat_box.isChecked() and r.on_beat and r.beat is not None,
             "shape": w._video_shape() == "tall" and w._video_size() == (1080, 1920),
             "look": r.grade == w.grade == Grade.of(("vivid", 0.7), "teal_orange", **texture)
             and ticked() == ["vivid", "teal_orange"] and w.film_box.isChecked() and w.look_rows["vivid"][1].value() == 70,
             "text": w.title_edit.text() == "Reelcut" and w.end_edit.text() == "The end"}
    if not all(parts.values()):
        print("     differs:", [k for k, v in parts.items() if not v], f"length {r.total():.2f}")
        if not parts["shots"]:
            for a, b in zip(state(r), before):
                if a != b:
                    print("       now", a, "\n       was", b)
    check(state(r) == before and w.style == before_style and parts["length"] and r.held
          and w.size_box.currentIndex() == 1 and parts["target"] and "Reopened" in w.folder_label.text()
          and parts["steady"] and parts["hold"] and parts["speed"] and parts["beat"] and parts["shape"] and parts["text"] and parts["look"],
          f"reopened in {time.time() - t:.1f} s: the same {len(r.active())} shots, trims, ticks, brightness, "
          f"windows, text and settings")
    shot("7-reopened")

    # A short video with the music that needs no credit: a note of where it came from, no credit
    w._load_song(free_song)
    wait(lambda: w.song is not None and w.song.path == free_song and not w.is_busy("music"), "the free song")
    w.target_box.setTime(QTime(0, 0, 8))
    wait(lambda: w.target_box.settled, "the new length")
    w.len_target.setChecked(True)
    check(w.edit.total() < 20 and len(w.edit.active()) <= 5 and (abs(w.edit.total() - 10) < 0.06 or w.edit.unfit),
          f"0:10 asked for, with {sum(x.user is True for x in w.edit.active())} shots ticked by hand: {w.edit.total():.2f} s")
    w.shape_box.setCurrentIndex(w.shape_box.findData("wide"))
    for box in (w.title_edit, w.subtitle_edit, w.end_edit):
        box.setText("")
    free_out = args.out / "window-test-free-music.mp4"
    render.output_path = lambda folder, name="Reelcut": free_out
    w.make_video()
    wait(lambda: not w.is_busy("render"), "render")
    about = free_out.with_name(f"{free_out.stem} - music.txt")
    check(free_out.exists() and about.exists() and "needs no credit" in about.read_text(encoding="utf-8")
          and not free_out.with_name(f"{free_out.stem} - music credit.txt").exists(),
          f"a video with no-credit music: no credit file, just a note of where the music came from ({about.name})")
    w.settings.setValue("music_source", library.FREE)
    # Leave the remembered settings as a person would expect them.
    w._show_details(False)
    w.steady_box.setChecked(True)
    w.hold_box.setChecked(True)
    w.size_box.setCurrentIndex(0)
    w.target_box.setTime(QTime(0, 2, 0))
    wait(lambda: w.target_box.settled, "the new length")
    w._load_song(args.music)
    wait(lambda: w.song is not None and w.song.path == args.music, "the usual music back")
    w.len_song.setChecked(True)
    w.close()
    print("All window checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
