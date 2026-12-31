"""Tests for a video that is to match its song, when shots are changed by hand: the other shots stay as they are, it says
how far off the song the video is, and it fits the song again at the press of a button, or always when "Keep this length" is
ticked. With the real window, small made-up clips, made-up songs and a stand-in for the AI.

    python tools/test_song_length.py [folder for pictures]
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
PICTURES = Path(sys.argv.pop()).resolve() if len(sys.argv) > 1 else None

import test_open_edit as t  # noqa: E402 - (first: a Reelcut folder of its own)
from test_undo import make_song  # noqa: E402

from reelcut import edit as edits  # noqa: E402
from reelcut import project  # noqa: E402


def main():
    clips = t.make_clips()
    song, longer = make_song("song.wav", 120, 21), make_song("longer.wav", 120, 26)
    w = t.window()
    w._add_paths(clips)
    t.wait(lambda: len(w.clips) == 3 and w.go_btn.isEnabled(), "the clips")
    w.start_analysis()

    def calm():
        return w.edit is not None and w.pages.currentIndex() == 2 and t.quiet(w) and not w.is_busy("music")
    t.wait(calm, "the edit")

    def load(f):
        w._load_song(f)
        t.wait(lambda: w.song is not None and w.song.path == f and calm(), "the song")

    def shots(but=None):
        return [(id(s), round(s.start, 3), round(s.end, 3), round(s.speed, 4)) for s in w.edit.active() if s is not but]

    def picture(name):
        if PICTURES:
            PICTURES.mkdir(parents=True, exist_ok=True)
            w.grab().save(str(PICTURES / f"{name}.png"))
    said, button = w.length_info.text, w.fit_btn

    # Not one shot changed yet: the video is cut to the song, and nothing is said of it.
    assert not w.pin_box.isEnabled() and not w.pin_box.isChecked()             # ("All the good moments")
    load(song)
    w.len_song.setChecked(True)
    e, L = w.edit, w.song.duration
    assert abs(e.total() - L) < 0.05 and w.pin_box.isEnabled() and button.isHidden() and "song" not in said(), said()
    assert w._music_options()["music_fade_out"] == 0
    picture("matched")

    # One is made shorter: just that one, and the video is that much shorter than the song.
    s = e.active()[1]
    w._select(s)
    others, was = shots(s), e.total()
    beats = [v for v in w.clipbar.lengths if v < s.source_length - 0.9]
    w._trimmed(s.start, s.start + beats[-1])
    off = L - e.total()
    assert shots(s) == others and abs(was - e.total() - off) < 0.05 and off > 0.9, (shots(s), others)
    assert f"It is {off:.1f} s shorter than the song" in said() and button.isVisible() and "not enough" not in said(), said()
    assert w._music_options()["music_fade_out"] == 3.0 and w.end_fade.isEnabled()                  # (the song goes on)
    picture("shorter")
    # Another one much longer, a tick, an option: always the same.
    o = e.active()[0]
    w._select(o)
    others = shots(o)
    more = [v for v in w.clipbar.lengths if v > o.source_length + off + 0.9]
    w._trimmed(o.start, o.start + more[0])
    assert shots(o) == others and e.total() > L + 0.5, (e.total(), L)
    assert f"It is {e.total() - L:.1f} s longer than the song: the song starts again" in said() and button.isVisible(), said()
    picture("longer")
    last = e.active()[-1]
    others = shots(last)
    w._toggle_shot(last)
    assert shots() == others
    w._toggle_shot(last)
    before = shots()
    w.steady_box.click()
    w.hold_box.click()
    t.wait(calm, "the options")
    assert shots() == before and button.isVisible()
    print("ok   a shot changed by hand leaves the others alone, and it says how far off the song the video is")

    # The last shot can be made to end just with the song.
    w._select(last)
    start = e.starts()[-1]
    ends = [start + v / last.speed for v in w.clipbar.lengths]
    k = min(range(len(ends)), key=lambda i: abs(ends[i] - L))
    assert abs(ends[k] - L) < 1e-6 and min(abs(v - L) for i, v in enumerate(ends) if i != k) > 0.2, (ends, L)
    others = shots(last)
    w._trimmed(last.start, last.start + w.clipbar.lengths[k])
    assert shots(last) == others and abs(e.total() - L) < 0.02 and button.isHidden() and "song" not in said(), (e.total(), said())
    assert w._music_options()["music_fade_out"] == 0
    w._select(o)
    assert not any(abs(e.starts()[0] + v / o.speed - L) < 1e-6 for v in w.clipbar.lengths)         # (only the last one)
    print("ok   the last shot can end with the song")

    # Fitted again when asked: the ones set by hand stay, the others make up for it, and Undo takes it back.
    w._untrim()
    w._select(last)
    w._untrim()
    for x in e.active():
        x.user = None
    w._select(s)
    w._trimmed(s.start, s.start + [v for v in w.clipbar.lengths if v < s.source_length + 2][-1])
    mine, before, total = (s.start, s.end), shots(), e.total()
    assert button.isVisible() and abs(total - L) > 0.05
    button.click()
    assert abs(w.edit.total() - L) < 0.05 and (s.start, s.end) == mine and shots(s) != before and button.isHidden(), w.edit.total()
    assert "fitting the video to the song" in w.undo_btn.toolTip(), w.undo_btn.toolTip()
    w._undo()
    assert shots() == before and abs(w.edit.total() - total) < 1e-6 and button.isVisible()
    # ... and always, when the length is to be kept: at once, and at every change.
    w.pin_box.click()
    assert abs(w.edit.total() - L) < 0.05 and (s.start, s.end) == mine and button.isHidden() and w.edit.pinned
    w._select(s)
    w._trimmed(s.start, s.end - 1.0)
    assert abs(w.edit.total() - L) < 0.05 and button.isHidden(), w.edit.total()
    w._undo()
    w._undo()
    assert shots() == before and not w.pin_box.isChecked() and button.isVisible()
    print("ok   it fits the song again when asked to, once or always")

    # Another song, or none: the shots stay, but for what brings the cuts to its beats.
    e = w.edit
    ids, lengths = [id(x) for x in e.active()], [x.length for x in e.active()]
    load(longer)
    assert [id(x) for x in e.active()] == ids and all(abs(a.length - b) < 0.3 for a, b in zip(e.active(), lengths))
    assert "shorter than the song" in said() and w._length_mode() == "song", said()
    now = shots()
    w.no_music.click()
    t.wait(calm, "no music")
    assert shots() == now and w._length_mode() == "picks" and w.settings.value("length_mode") == "picks" and button.isHidden()
    w._load_song(song, switch_to_song=True)     # (as when the first song is chosen: that makes a new edit match it)
    t.wait(lambda: w.song is not None and w.song.path == song and calm(), "the song again")
    assert [id(x) for x in e.active()] == ids and w._length_mode() == "picks"
    print("ok   another song, or none, leaves the shots as they are")

    # Asked for in words of its own, it is matched. And an edit opened again goes on as it was.
    w.len_song.setChecked(True)
    assert abs(e.total() - L) < 0.05
    s = e.active()[1]
    w._select(s)
    w._trimmed(s.start, s.end - 1.0)
    before, text = [x[1:] for x in shots()], said()
    assert "shorter than the song" in text
    t.wait(lambda: w._kept == w._edit_now(), "the edit being saved", 10)
    assert project.about(project.open_edit_file())["pinned"] is False
    assert w.close()
    w = t.window()
    w.last_btn.click()
    t.wait(lambda: calm() and w.song is not None, "the edit coming back")
    assert [x[1:] for x in shots()] == before, (shots(), before)
    assert w.length_info.text() == text and w.fit_btn.isVisible(), (w.length_info.text(), text)
    s = w.edit.active()[0]
    others = shots(s)
    w._select(s)
    w._trimmed(s.start, s.end - 1.0)
    assert shots(s) == others
    w.close()
    print("ok   an edit that is opened again goes on the same way")
    assert not t.problems and not t.boxes, (t.problems, t.boxes)


def test_the_last_shot_can_end_with_the_song():
    """Also when a beat is near the song's end: the bar has one place there, not two."""
    import test_by_hand as b
    e = b.fitted(6, b.DISSOLVES, 30.0, on_beat=True)
    s = e.active()[-1]
    start = e.starts()[-1]
    beats = edits.beat_lengths(e, s)
    for off in (0.0, 0.03, 0.2, -0.2):
        e.length_mode, e.music_length = "song", start + float(beats[5]) + off
        got = edits.beat_lengths(e, s)
        assert abs(got[5] - (e.music_length - start)) < 1e-9 and len(got) == len(beats) and (got[1:] > got[:-1]).all()
        assert (edits.beat_lengths(e, e.active()[0]) < e.music_length - 1e-6).any()
    e.music_length = start + s.clip.duration * 2            # (further than its clip goes)
    assert list(edits.beat_lengths(e, s)) == list(beats)
    e.length_mode = "target"
    assert list(edits.beat_lengths(e, s)) == list(beats)


if __name__ == "__main__":
    try:
        test_the_last_shot_can_end_with_the_song()
        main()
        print("All checks passed")
    finally:
        shutil.rmtree(t.HOME, ignore_errors=True)
