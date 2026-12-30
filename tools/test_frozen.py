"""Tests for three things: a part of a clip in which the picture stands still while the sound goes on is never picked, and
is told of; the Preview is made and played by itself once the moments have been found; and the yellow bar shows how far
the shot has played. With made-up numbers, then with the real window, small made-up clips and a stand-in for the AI.

    python tools/test_frozen.py
"""
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import app as rapp  # noqa: E402

MAKE = rapp.MainWindow.make_preview                     # (the shared part of the tests turns it off)
import test_open_edit as t  # noqa: E402

from reelcut import ai, edit, paths, picker, project, stills, technical  # noqa: E402
from reelcut.media import Clip  # noqa: E402
from reelcut.widgets import ClipBar  # noqa: E402


def checks(changes, step=1.0):
    """Stills whose picture changed by so much since the one before; 0 = the very same picture."""
    return [technical.StillCheck(t=step * i, sharp=100.0, bright=120.0, clipped_hi=0.0, clipped_lo=0.0,
                                 dx=0.0 if c < 0.01 else 0.02, change=c, matched=1.0 if c < 0.01 else 0.5)
            for i, c in enumerate(changes)]


def test_where_the_picture_stands_still():
    def found(changes, duration=None, step=1.0):
        return technical.frozen(checks(changes, step), duration or step * len(changes))
    assert found([0, .1, .1, .1, .1, .0015, 0, 0, 0]) == [(4.0, 9.0)]          # until the clip ends
    assert found([0, .1, 0, 0, .1, .1]) == [(1.0, 3.0)] and found([0, 0, 0, .1, .1]) == [(0.0, 2.0)]
    assert found([0, .1, .1, 0, 0, .1, .1, 0, 0, .1]) == [(2.0, 4.0), (6.0, 8.0)]
    # Written a little better now and then: still one. But calm footage before it isn't part of it, but for a second.
    assert found([0, .1, .1, .005, 0, 0, .005, 0, .004, 0]) == [(2.0, 10.0)]
    assert found([0] + [.004] * 10 + [0] * 4) == [(9.0, 15.0)]
    assert found([0, .1, 0, 0, .1, 0, 0, .1]) == [(1.0, 3.0), (4.0, 6.0)]
    # Real footage that is very calm, a pause of half a second, and a photo made into a video: none.
    assert found([0, .002, .0021, .002, .0022, .002]) == [] and found([0, .1, 0, .1, .1], step=0.5) == []
    assert found([0, 0, 0, 0, 0]) == [] and found([]) == [] and found([0]) == []
    # Stills in which there is nothing to follow (all of one colour) say nothing.
    blank = [technical.StillCheck(t=float(i), sharp=0.0, bright=90.0, clipped_hi=0.0, clipped_lo=0.0, change=1.0, matched=0.0)
             for i in range(6)]
    assert technical.frozen(blank, 6.0) == []


def pick(changes, interest, seconds=None):
    n = len(changes)
    c = Clip(Path("X:/GX010001.MP4"), float(seconds or n), 3840, 2160, 30, "h", "yuv", 8, "", "", "", "GoPro",
             datetime(2026, 9, 12), 1, 1, audio=True)
    st = stills.Stills([float(i) for i in range(n)], [Path(f"{i:05d}.jpg") for i in range(n)])
    ch = checks(changes)
    groups = picker.plan_groups(c, st, 1.0, 3)
    for g in groups:
        g.verdict = ai.Verdict(interest=interest(g.start), description="", faces=[False] * 3)
    r = picker.score_clip(c, st, ch, technical.judge(ch, drone=False), groups)
    picker.pick_moments(r, st)
    return r, picker.more_moments(r, st, (4.0, 8.0), [(m.start, m.end) for m in r.moments])


def test_it_is_never_picked():
    # The best the AI saw is the last picture, which stands still from 24 s on.
    moves, stops = [0] + [.1] * 35, [0] + [.1] * 24 + [0] * 11
    r, _ = pick(moves, lambda s: 9 if s > 22 else 6)
    assert r.moments[0].start >= 22 and r.frozen == []
    r, more = pick(stops, lambda s: 9 if s > 22 else 6)
    assert r.frozen == [(24.0, 36.0)] and r.moments and all(m.end <= 24 for m in r.moments + more), (r.moments, more)
    assert r.scores[23] > 0 and not any(r.scores[24:])
    # Hardly anything else in it: left out, and it says why.
    r, more = pick([0, .1, .1] + [0] * 12, lambda s: 9)
    assert not r.moments and not more and "stands still" in r.skipped, r.skipped


def test_the_yellow_bar():
    r, _ = pick([0] + [.1] * 29, lambda s: 8)
    s = edit.EditShot(r.clip, 10.0, 18.0, 8.0, "", [], [], Path(), "pick", [], [])
    b = ClipBar()
    b.resize(616, 80)
    b.set_shot(s, [], 1, 30)

    def yellow(at):
        """How bright the picture of the bar is at `at` seconds into the clip."""
        return b.grab().toImage().pixelColor(round(b._x(at) * b.devicePixelRatioF()), 14).red()
    empty = yellow(12)
    b.set_place(14.0)
    assert b.played() == 14.0 and yellow(12) > empty + 30 and yellow(16) == empty and yellow(14) > 240, (empty, yellow(12))
    for at, shown in ((9.0, None), (18.02, 18.0), (25.0, None), (None, None), (10.0, 10.0)):
        b.set_place(at)
        assert b.played() == shown, (at, b.played())
    b.drag = ("start", 0.0, 0.0, 0.0)           # (a bar is pulled: what was played doesn't matter now)
    assert b.played() is None
    b.drag = None
    b.set_shot(edit.EditShot(r.clip, 2.0, 12.0, 8.0, "", [], [], Path(), "pick", [], []), [], 1, 30)
    assert b.played() is None                   # (another shot: nothing of it has been played)


# ---------------------------------------------------------------------------------- the window
def stands_still(f: Path):
    """The clip's picture stops at 9 s, and its sound goes on."""
    new = f.with_name("new.mp4")
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-i", str(f), "-f", "lavfi", "-i", "sine=f=300:d=20",
                    "-filter_complex", "[0:v]trim=end=9,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=11[v]",
                    "-map", "[v]", "-map", "1:a", "-c:v", "h264_nvenc", "-g", "15", "-c:a", "aac", str(new)], check=True)
    new.replace(f)


def in_the_window():
    rapp.MainWindow.make_preview = MAKE         # (the shared part of the tests turns it off)
    clips = t.make_clips()
    stands_still(clips[1])

    def ready(w):
        return w.edit is not None and w.pages.currentIndex() == 2 and t.quiet(w)
    w = t.window()
    p, played = w.player, []
    p.position.connect(played.append)
    w._add_paths(clips[:2])
    t.wait(lambda: len(w.clips) == 2 and w.go_btn.isEnabled(), "the clips")
    w.start_analysis()
    t.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2, "the edit")
    assert w._found is not None and p.mode is None and "by itself" in p.hint.text()
    t.wait(lambda: p.preview_playing, "the Preview playing by itself")
    assert t.quiet(w) and p.source == w.preview_ready.path and w._found is None and "Press Preview" in p.hint.text()
    t.wait(lambda: played and played[-1] > 0.5, "the Preview going on")
    print("ok   the Preview is made and plays by itself once the moments are found")

    # The clip that stands still from 9 s on: nothing of that is picked, and a shot that has it says so.
    res = next(r for r in w.analysis.results if r.clip.path == clips[1])
    (a, b), = res.frozen
    assert 8 <= a <= 9.5 and b == res.clip.duration, res.frozen
    mine = [s for s in w.edit.shots if s.clip.path == clips[1]]
    assert mine and all(s.end <= 9.1 for s in mine), [(s.kind, s.start, s.end) for s in mine]
    s = mine[0]
    w._select(s)
    assert "stands still" not in w.trim_label.text()
    w._trimmed(4.0, 13.0)
    assert f"stands still from 0:0{int(a)}: the camera" in w.trim_label.text(), w.trim_label.text()
    print("ok   the part that stands still isn't picked, and is told of")

    # The yellow bar: filled as the shot plays, alone and in the Preview, and only for the shot that is chosen.
    bar = w.clipbar
    w._play_shot(s)
    t.wait(lambda: p.mode == "shot" and (bar.played() or 0) > s.start + 1, "the shot playing")
    assert abs(bar.place - p.place) < 0.3 and s.start < bar.played() < s.end
    t.wait(lambda: p.over, "the shot's end", 30)
    assert bar.played() > s.end - 0.3, (bar.played(), s.end)
    other = next(x for x in w.edit.active() if x is not s)
    w._select(other)
    assert bar.shot is other and bar.played() is None
    w.make_preview()                            # (as the button does)
    t.wait(lambda: p.preview_playing and not w.is_busy("preview"), "the Preview")
    x = next(x for x in w._shown.spans if x.shot is other)
    p.seek(x.start + 1.5)
    t.wait(lambda: bar.played() is not None, "the Preview in the chosen shot", 20)
    assert abs(bar.played() - (x.clip_from + (p.place - x.start) * x.speed)) < 0.5
    far = next(y for y in w._shown.spans if y.shot is not other)
    p.seek((far.start + far.end) / 2)
    t.wait(lambda: bar.played() is None, "the Preview in another shot", 20)
    assert w._in_clip("preview") is None        # (not only because that place isn't in the yellow stretch)
    p.media.pause()
    print("ok   the yellow bar shows how far the shot has played")

    # Another clip is added: the Preview comes again. But not when a shot is being looked at by then.
    w.pages.setCurrentIndex(0)
    w._add_paths(clips[2:])
    t.wait(lambda: len(w.clips) == 3 and w.go_btn.isEnabled(), "the new clip")
    w._add_new()
    t.wait(lambda: w.pages.currentIndex() == 2 and w._found is not None, "the new clip's shots")
    if w.found_timer.isActive():                # (a Preview that was still being made comes first: it isn't the one)
        w._show_newest()
        assert w._found is not None
    t.wait(lambda: p.preview_playing, "the Preview with the new clip")
    at = w._shown.spans[[y.shot for y in w._shown.spans].index(next(iter(
        s for s in w.edit.active() if s.clip.path == clips[2])))]
    assert at.start - 0.3 <= p.place <= at.end, (p.place, at.start, at.end)     # (from the first new shot on)
    p.media.pause()
    print("ok   ... and again when clips are added, from the first new one on")

    w._afresh()
    t.wait(lambda: w.pages.currentIndex() == 2 and w._found is not None, "all chosen anew")
    if p.mode is None:                          # (nothing is said of the Preview that was there before)
        assert p.caption.text() == "" and p.time.text() == "0:00 / 0:00", (p.caption.text(), p.time.text())
    s = w.edit.active()[0]
    t.wait(lambda: rapp.proxies.ready(s.clip), "its small copy")
    w._select(s, play=True)
    t.wait(lambda: w.preview_ready is not None and not w.is_busy("preview") and w._found is None, "the Preview")
    t.wait(lambda: p.over or not p.media.isPlaying(), "the shot's end", 30)
    assert p.mode == "shot" and w._playing is s and w.preview_btn.text() == "Preview"
    w.make_preview()
    t.wait(lambda: p.preview_playing, "the Preview when the button is pressed", 10)
    print("ok   a shot that is being looked at isn't taken away")

    # Every shot left out before the Preview was begun: there is nothing to wait for, and the player says so.
    w.found_timer.setInterval(3000)             # (time enough to untick them all)
    w._afresh()
    t.wait(lambda: w.pages.currentIndex() == 2 and w._found is not None, "all chosen anew")
    n = w.preview_n
    for s in list(w.edit.active()):
        w._toggle_shot(s)
    t.wait(lambda: w._found is None, "the waiting being over", 60)
    assert not w.edit.active() and not w.found_timer.isActive() and "Press Preview" in p.hint.text() and w.preview_n == n
    for s in list(w.edit.shots):
        w._toggle_shot(s)

    # Opened again, nothing plays by itself.
    t.wait(lambda: w._kept == w._edit_now(), "the edit being saved", 10)
    p.media.pause()
    assert w.close()
    w = t.window()
    for how in (w.last_btn.click, lambda: w.open_edit(project.open_edit_file())):      # (from the first page, or its file)
        w.edit = None
        how()
        t.wait(lambda: ready(w), "the edit coming back")
        assert w._found is None and not w.found_timer.isActive() and not w.is_busy("preview") and w.player.mode is None
    w.close()
    print("ok   an edit that is opened again waits for the button")
    assert not t.problems and not t.boxes, (t.problems, t.boxes)


if __name__ == "__main__":
    try:
        for x in [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]:
            x()
            print("ok  ", x.__name__)
        in_the_window()
        print("All checks passed")
    finally:
        shutil.rmtree(t.HOME, ignore_errors=True)
