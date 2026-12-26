"""Tests for the sound of a single shot: louder, quieter, silent, all of it or only the speech, in the edit and in the
window, with a real Preview and a real video. With small made-up clips and a stand-in for the AI, in a throw-away folder.

    python tools/test_shot_sound.py [a folder for pictures]
"""
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
PICTURES = Path(sys.argv.pop()).resolve() if len(sys.argv) > 1 else None

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QContextMenuEvent, QFont  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QStyleOptionViewItem  # noqa: E402

from reelcut import app as rapp  # noqa: E402

PREVIEW = rapp.MainWindow.make_preview                  # (the shared part of the tests turns it off)
import test_open_edit as base  # noqa: E402

from reelcut import edit as edits  # noqa: E402
from reelcut import paths, proxies, render, sound  # noqa: E402

FFMPEG = str(paths.ffmpeg_tool("ffmpeg"))
R = sound.RATE
SPEECH = {"clip1.mp4": [(1.0, 7.0)], "clip2.mp4": []}                 # (someone speaks in the first one only)
HUM = {"clip1.mp4": 300, "clip2.mp4": 500}                            # what each of them sounds like


# ------------------------------------------------------------------------------------ the edit
def test_what_is_heard_and_why():
    import test_edit
    clip = replace(test_edit.clip(1), audio=True)
    s, drone = test_edit.shot(clip, 20, 26, 7), test_edit.shot(test_edit.clip(2), 20, 26, 7)
    e = edits.Edit([s, drone], style=test_edit.DISSOLVES)
    e.clip_sound, e.speech = "speech", {clip.key: [(s.start + 1, s.start + 3)]}
    own = lambda: edits.own_sound(e, s)                               # noqa: E731
    assert own() == ("speech", 1.0, "") and edits.own_sound(e, drone) == ("off", 0.0, "none")
    assert not edits.touched(s)
    # Louder and quieter; Reelcut's own choice again
    edits.set_volume_by_hand(e, s, 0.5)
    assert own() == ("speech", 0.5, "") and s.sound is None and edits.touched(s)
    edits.choose_sound(e, s, None)
    assert own() == ("speech", 1.0, "") and (s.sound, s.volume) == (None, None)
    # Silent, and from there "only speech" (which is what the video has: nothing to remember) or all of it
    edits.choose_sound(e, s, "off")
    assert own() == ("off", 0.0, "silent") and s.volume == 0
    edits.choose_sound(e, s, "speech")
    assert own() == ("speech", 1.0, "") and (s.sound, s.volume) == (None, None)
    edits.choose_sound(e, s, "all")
    assert own() == ("all", 1.0, "") and s.sound == "all"
    edits.set_volume_by_hand(e, s, 0.0)
    assert own() == ("off", 0.0, "silent")
    edits.set_volume_by_hand(e, s, 2.0)
    assert own() == ("all", 2.0, "")
    edits.choose_sound(e, s, None)
    # Nobody speaks in it: turned up, all of it is heard. The same when the clips' sound isn't used at all.
    for mode, speech, why in (("speech", [], "nobody"), ("off", [], "unused"), ("off", [(0.0, 99.0)], "unused")):
        e.clip_sound, e.speech = mode, {clip.key: speech}
        assert own() == ("off", 0.0, why), own()
        edits.set_volume_by_hand(e, s, 1.0)
        assert own() == ("all", 1.0, ""), own()
        edits.choose_sound(e, s, None)
    # Not listened to yet
    e.clip_sound, e.speech = "speech", {}
    assert own() == ("speech", 1.0, "soon")
    # Reelcut's own slow motion is silent, until the user wants to hear it; a speed they set themselves is heard
    e.speech = {clip.key: [(s.start, s.end)]}
    s.speed, s.speed_why = 0.5, "rate"
    assert own() == ("off", 0.0, "speed")
    edits.choose_sound(e, s, "speech")
    assert own() == ("speech", 1.0, "") and s.sound == "speech"
    edits.choose_sound(e, s, None)
    assert own()[2] == "speed"
    edits.set_volume_by_hand(e, s, 1.5)
    assert own() == ("speech", 1.5, "") and s.sound is None
    edits.choose_sound(e, s, None)
    s.speed_set = 0.5
    assert own() == ("speech", 1.0, "")


# ------------------------------------------------------------------------------------ the window
def give_sound(clips):
    """The first two get a hum each, the third stays silent, like a drone's."""
    for f in clips[:2]:
        new = f.with_name("new.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(f), "-f", "lavfi", "-i", f"sine=f={HUM[f.name]}:r={R}:d=20", "-map",
                        "0:v", "-map", "1:a", "-c:v", "copy", "-af", "volume=2", "-c:a", "aac", "-b:a", "192k", str(new)], check=True)
        new.replace(f)
    for n, f in enumerate(clips):                       # filmed one after the other
        os.utime(f, (1.7e9 + n * 60, 1.7e9 + n * 60))
    return clips


def heard_in(video: Path) -> np.ndarray:
    return sound.decode(video, channels=1)[:, 0]


def loud(x: np.ndarray, freq: float, a: float, b: float) -> float:
    seg = x[int(a * R): int(b * R)]
    n = np.arange(len(seg))
    return float(2 * abs((seg * np.exp(-2j * np.pi * freq * n / R)).mean()))


def pictures_of(video: Path) -> list[str]:
    """What is in the file for each picture (a fingerprint of the very bytes), and when it shows."""
    said = subprocess.run([FFMPEG, "-v", "error", "-i", str(video), "-map", "0:v", "-c", "copy", "-f", "framemd5", "-"],
                          capture_output=True, text=True, check=True).stdout
    return [x for x in said.splitlines() if not x.startswith("#")]


def events(n: int = 10):
    for _ in range(n):
        base.qapp.processEvents()


def main():
    base.qapp.setFont(QFont("Segoe UI", 9))
    boxes = []
    QMessageBox.exec = lambda box: boxes.append(box.text()) or 0
    sound.SpeechFinder = lambda: None
    sound.speech = lambda clip, finder=None, cancel=None: SPEECH.get(clip.path.name, [])
    sound.known = lambda clip: SPEECH.get(clip.path.name, []) if clip.audio else []
    clips = give_sound(base.make_clips())
    w = base.window()
    w.resize(2293, 912)
    w._add_paths(clips)
    base.wait(lambda: len(w.clips) == 3 and w.go_btn.isEnabled(), "the clips")
    w.start_analysis()
    base.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and base.quiet(w), "the first edit", 240)
    row, box, said, auto, strip, p = (w.own_sound, w.own_sound_box, w.own_sound_label, w.own_sound_auto, w.strip, w.player)
    p.audio.setMuted(True)

    def shot(n: int):
        return next(s for s in w.edit.active() if s.clip.path.name == f"clip{n}.mp4")

    def shows() -> tuple:
        return sound.BY_HAND[row.value()], box.currentData(), auto.isEnabled()

    # 1. What is true in the video, for each of them; and a mark on the pictures of those that have sound.
    talks, noise, silent = shot(1), shot(2), shot(3)
    w._select(talks)
    assert w.own_sound_row.isVisible() and shows() == (1.0, "speech", False), shows()
    assert "as loud as the others" in said.text() and "Reelcut's choice" in said.text()
    w._select(noise)
    assert shows() == (0.0, "off", False) and "silent in the video" in said.text() and "nobody speaks in it" in said.text(), (
        shows(), said.text())
    w._select(silent)
    assert shows() == (0.0, "off", False) and not row.isEnabled() and not box.isEnabled() and "filmed without sound" in said.text()
    assert strip.sounds == {id(talks): (1.0, False), id(noise): (0.0, False)}, strip.sounds
    assert "loudspeaker" in w.shot_hints.toolTip()
    n = [i for i, s in enumerate(w.edit.active(), 1) if s is noise][0]

    # 2. The slider: turned up, a shot of which nothing was heard is heard, all of it. One step for Undo.
    w._select(noise)
    steps = w.history.at
    for v in (0.05, 0.6, 1.0, 1.4):                     # (on its way there)
        row.setValue(sound.BY_HAND.index(v))
        assert shows() == (v, "all", True) and noise.volume == v and noise.sound == "all", (shows(), v)
    base.wait(lambda: not w.settle_timer.isActive() and not w.note_timer.isActive(), "the slider at rest")
    assert strip.sounds[id(noise)] == (1.4, True) and "140 %" in said.text() and "set by you" in said.text(), said.text()
    assert w.history.at == steps + 1, w.history.at - steps
    w._undo()
    assert f"the sound of shot {n}" in w.statusBar().currentMessage(), w.statusBar().currentMessage()
    noise, talks = shot(2), shot(1)
    assert (noise.sound, noise.volume) == (None, None) and shows() == (0.0, "off", False)
    w._redo()
    noise, talks = shot(2), shot(1)
    assert (noise.sound, noise.volume) == ("all", 1.4) and shows() == (1.4, "all", True)
    auto.click()
    assert (noise.sound, noise.volume) == (None, None) and shows() == (0.0, "off", False)
    w._undo()
    noise, talks = shot(2), shot(1)
    print("ok   the row with the sound of a shot, and Undo")

    # 3. The shot that plays follows it at once: silent, quieter, and never louder than it was recorded.
    base.wait(lambda: proxies.ready(talks.clip) and proxies.ready(noise.clip), "the small copies")
    w._select(talks, play=True)
    base.wait(lambda: p.media.isPlaying(), "the shot")
    assert p.audio.volume() == 1
    for v in (0.0, 0.5, 3.0):
        row.setValue(sound.BY_HAND.index(v))
        assert abs(p.audio.volume() - min(1, v)) < 1e-6 and p.media.isPlaying(), (v, p.audio.volume())
    row.setValue(sound.BY_HAND.index(0.5))
    w._select(noise, play=True)
    assert p.audio.volume() == 1.0
    w._select(talks, play=True)
    assert abs(p.audio.volume() - 0.5) < 1e-6 and shows() == (0.5, "speech", True)
    w._stepped(noise)                                   # (standing still, and then played)
    assert p.audio.volume() == 1.0 and not p.media.isPlaying()
    w._stepped(talks)
    assert abs(p.audio.volume() - 0.5) < 1e-6
    box.setCurrentIndex(box.findData("off"))
    assert p.audio.volume() == 0 and talks.volume == 0 and strip.sounds[id(talks)] == (0.0, True)
    assert "in the video" not in said.text() and "silent" in said.text() and "set by you" in said.text(), said.text()
    box.setCurrentIndex(box.findData("all"))
    assert p.audio.volume() == 1 and (talks.sound, talks.volume) == ("all", None)
    box.setCurrentIndex(box.findData("speech"))
    assert (talks.sound, talks.volume) == (None, None) and shows() == (1.0, "speech", False)
    print("ok   the shot that plays is as loud as it is set")

    # 4. The mark on the picture, and the right mouse button.
    def tile(s):
        i = strip.shots().index(s)
        strip.scrollToItem(strip.item(i))
        return strip.visualItemRect(strip.item(i))

    def mark(s) -> QPoint:
        o = QStyleOptionViewItem()
        strip.initViewItemOption(o)
        return strip.delegate.sound_rect(tile(s).adjusted(3, 3, -3, -3), o.font, s)[0].center().toPoint()

    def menu():
        base.wait(lambda: getattr(w, "shot_menu", None) is not None and w.shot_menu.isVisible(), "the menu", 10)
        got, w.shot_menu = w.shot_menu, None
        return got

    def choose(m, name) -> list[str]:
        ticked = [a.text() for a in m.actions() if a.isChecked()]
        next(a for a in m.actions() if a.text() == name).trigger()
        m.close()
        events()
        return ticked
    p.media.pause()
    w._select(silent)
    QTest.mouseClick(strip.viewport(), Qt.MouseButton.LeftButton, pos=mark(talks))
    assert choose(menu(), "Louder: 200 %") == ["Only speech", "As loud as the others"]
    assert w.selected is talks and talks.volume == 2.0 and shows() == (2.0, "speech", True)
    assert not p.media.isPlaying()                      # (a click on a mark is about the mark alone)
    if PICTURES:
        w.strip.fresh = {talks.clip.key}
        w.refresh()
        w.grab().save(str(PICTURES / "sound of a shot.png"))
        w.strip.fresh = set()
    QTest.mouseClick(strip.viewport(), Qt.MouseButton.LeftButton, pos=mark(talks))
    assert choose(menu(), "Silent") == ["Only speech", "Louder: 200 %"] and talks.volume == 0
    QTest.mouseClick(strip.viewport(), Qt.MouseButton.LeftButton, pos=mark(talks))
    assert choose(menu(), "Let Reelcut choose") == ["Silent"] and talks.volume is None
    for s, on in ((noise, True), (silent, False)):
        at = tile(s).center()
        QApplication.sendEvent(strip.viewport(), QContextMenuEvent(QContextMenuEvent.Reason.Mouse, at, strip.viewport().mapToGlobal(at)))
        m = menu()
        more = next(a for a in m.actions() if a.menu() is not None)
        assert more.text() == "Sound of this shot" and more.menu().isEnabled() == on and any(a.text() == "As filmed" for a in m.actions())
        if on:
            assert choose(more.menu(), "All of it") == ["All of it", "140 % (now)"]
        m.close()
        assert w.selected is s
    QTest.mouseClick(strip.viewport(), Qt.MouseButton.LeftButton, pos=tile(talks).center())
    assert w.selected is talks                          # (anywhere else on the picture: it is played, as ever)
    base.wait(lambda: p.media.isPlaying(), "the clicked shot")
    p.media.pause()
    print("ok   the loudspeaker on a shot's picture, and the right mouse button")

    # 5. A new Preview when only the sound changed: its pictures are the ones made before, to the last bit.
    edits.choose_sound(w.edit, noise, None)
    w.refresh()
    rapp.MainWindow.make_preview = PREVIEW
    made, real = [], render.render
    render.render = lambda shots, out, opts, **k: made.append(out) or real(shots, out, opts, **k)
    w.make_preview()
    base.wait(lambda: w.preview_ready is not None and not w.is_busy("preview"), "the Preview", 60)
    keep = w.preview_ready.path.with_name("kept.mp4")
    shutil.copyfile(w.preview_ready.path, keep)
    first = heard_in(keep)
    starts = dict(zip(map(id, w.edit.active()), w.edit.starts()))
    t1, t2 = starts[id(talks)], starts[id(noise)]
    # In the first shot the hum is heard where someone "speaks" in it, 1 to 7 s into the clip; in the second nothing is.
    a = t1 + 2.5 - talks.start
    assert loud(first, 300, a, a + 2) > 0.1 and loud(first, 500, t2 + 2, t2 + 4) < 0.002, loud(first, 500, t2 + 2, t2 + 4)
    p.media.pause()
    w._choose_sound(talks, None, volume=0.5)
    w._choose_sound(noise, "all")
    base.wait(lambda: not w.preview_timer.isActive() and not w.is_busy("preview") and
              w.preview_ready.same(w._video_shots(), w.preview_ready.opts, "speech"), "the Preview with another sound", 30)
    assert len(made) == 1, made                         # (no picture was made for it)
    assert p.source == w.preview_ready.path and p.audio.volume() == 1
    second = heard_in(w.preview_ready.path)
    assert pictures_of(keep) == pictures_of(w.preview_ready.path) and len(pictures_of(keep)) > 100
    assert abs(len(second) - len(first)) < 0.05 * R
    assert abs(loud(second, 300, a, a + 2) / loud(first, 300, a, a + 2) - 0.5) < 0.03
    assert loud(second, 500, t2 + 2, t2 + 4) > 0.03
    # Something else changed as well: the pictures are made too.
    w.warm.setValue(4)
    base.wait(lambda: len(made) == 2 and not w.is_busy("preview"), "the Preview with other pictures", 60)
    w.warm.setValue(0)
    render.render = real
    rapp.MainWindow.make_preview = lambda self, *a, **k: None
    print("ok   a Preview with another sound takes its pictures from the one before")

    # 6. Of all the clips only the sound of one shot is wanted: it says so, and the finished video has just that.
    w._choose_sound(talks, None)
    w.sound_box.setCurrentIndex(w.sound_box.findData("off"))
    n = [i for i, s in enumerate(w.edit.active(), 1) if s is noise][0]
    assert f"Only the music is heard, and shot {n}, as you chose." in w.sound_note.text(), w.sound_note.text()
    w._select(talks)
    assert shows() == (0.0, "off", False) and "isn't used in this video" in said.text()
    w.size_box.setCurrentIndex(1)
    w.make_video()
    base.wait(lambda: not w.is_busy("render") and boxes, "the video", 120)
    video = max(w.analysis.folder.rglob("Reelcut*.mp4"), key=lambda f: f.stat().st_mtime)
    x = heard_in(video)
    assert loud(x, 300, a, a + 2) < 0.002 and loud(x, 500, t2 + 2, t2 + 4) > 0.03, (loud(x, 300, a, a + 2), loud(x, 500, t2 + 2, t2 + 4))
    # The timeline for Premiere Pro has it too, and says what to do about shots at another speed.
    w._set_speed(noise, 2.0, play=False)
    w.make_timeline()
    base.wait(lambda: not w.is_busy("render") and len(boxes) > 1, "the timeline", 60)
    assert "Maintain Audio Pitch" in boxes[-1], boxes[-1]
    xml = next(w.analysis.folder.rglob("*(Premiere).xml")).read_text(encoding="utf-8")
    assert xml.count('id="shot-') and f"shot-{n}-sound-1" in xml and xml.count("-sound-1\"") == 1
    print("ok   one shot heard of a video without the clips' sound")

    # 7. Reopened, the shots sound as they did. An edit of an older version says what is heard now that wasn't.
    saved = json.loads(video.with_suffix(".reelcut").read_text(encoding="utf-8"))
    used = [s for s in saved["shots"] if s["user"] or s["user"] is None and s["auto"]]
    assert saved["sound_at_any_speed"] and [(s.get("sound"), s.get("volume")) for s in used].count(("all", None)) == 1
    w._choose_sound(noise, None, volume=0.3)
    w.open_edit(video)
    base.wait(lambda: w.reopened.startswith("Reopened") and base.quiet(w), "the reopened edit", 60)
    noise = shot(2)
    assert (noise.sound, noise.volume) == ("all", None) and not w.reopen_note, w.reopen_note
    for d in saved["shots"]:
        d.pop("sound", None)
        if Path(saved["clips"][d["clip"]]).name == "clip1.mp4" and d in used:
            d["speed"] = d["speed_set"] = 1.25
            d["end"] = d["start"] + 1.25 * (d["end"] - d["start"])
    saved.pop("sound_at_any_speed")
    saved["clip_sound"], saved["video"] = "speech", "an older one.mp4"
    old = video.with_name("an older one.reelcut")
    old.write_text(json.dumps(saved), encoding="utf-8")
    w.open_edit(old)
    base.wait(lambda: "older one" in w.reopened and base.quiet(w) and "is now heard" in w.reopen_note, "the note about it", 25)
    n = [i for i, s in enumerate(w.edit.active(), 1) if s.clip.path.name == "clip1.mp4"][0]
    assert f"Shot {n} is now heard at the speed you set for it" in w.folder_label.text(), w.folder_label.text()
    w._select(shot(1))
    assert shows() == (1.0, "speech", False) and shot(1).speed == 1.25
    w.close()
    assert not base.problems, base.problems
    print("ok   an edit that is opened again")


if __name__ == "__main__":
    try:
        test_what_is_heard_and_why()
        print("ok   what is heard of a shot, and why nothing is")
        main()
        print("All checks passed")
    finally:
        shutil.rmtree(base.HOME, ignore_errors=True)
