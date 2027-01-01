"""Tests for the timeline for Premiere Pro (reelcut/cutlist.py): first the file itself, for made-up shots, then the
button in the real window with small made-up clips, in a throw-away folder.

    python tools/test_cutlist.py

What Premiere makes of such a file was tried in Premiere Pro itself (version 27.0, December 2026): test edits were
imported, exported there as videos and compared with Reelcut's own, frame by frame. These tests hold on to what was
learned then: a transition name Premiere doesn't know gives a warning, a wipe's angle must not be below 0, a clip
filmed on its side needs its turn written out, and a clip's sound needs the shot's speed as well as its picture.
"""
import shutil
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_open_edit as base  # noqa: E402 - (first: it sets the throw-away folder)
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from reelcut import cutlist, looks, render, shape, sound, styles, titles  # noqa: E402
from reelcut.media import Clip  # noqa: E402
from reelcut.render import RenderOptions, Shot  # noqa: E402
from reelcut.styles import Join  # noqa: E402

CUT, FADE = Join(None, 0.0), Join("fade", 0.8)
FPS = Fraction(60000, 1001)


def clip(name="a.mp4", fps=59.94, w=3840, h=2160, audio=True, turned=0, seconds=60.0):
    return Clip(path=Path(r"C:\clips") / name, duration=seconds, width=w, height=h, fps=fps, codec="hevc",
                pix_fmt="yuv420p", bit_depth=8, transfer="bt709", primaries="bt709", matrix="bt709", camera="",
                recorded=datetime(2026, 1, 1), size=1, mtime_ns=1, audio=audio, turned=turned)


def options(joins, w=3840, h=2160, **kw):
    return RenderOptions(width=w, height=h, joins=joins, **kw)


def read(shots, opts, mode="off", song=None, speech=lambda c: []):
    text = cutlist.timeline(shots, opts, "test", mode, song, speech)
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n<xmeml version="4">')
    return ET.fromstring(text.split("<!DOCTYPE xmeml>\n")[1]).find("sequence")


def items(seq):
    return seq.findall("media/video/track/clipitem")


def number(e, tag):
    return int(e.findtext(tag))


def value(item, name):
    """The value of a filter's parameter: a number, or (across, down) for a place."""
    for p in item.iter("parameter"):
        if p.findtext("parameterid") == name:
            v = p.find("value")
            return (float(v.findtext("horiz")), float(v.findtext("vert"))) if len(v) else float(v.text)
    return None


def keys(item):
    return [(number(k, "when"), float(k.findtext("value"))) for k in item.iter("keyframe")]


def test_every_shot_is_where_the_video_has_it():
    a, b = clip(), clip("b.mp4", 29.97)
    shots = [Shot(a, 2.0, 6.0), Shot(a, 10.01, 13.0), Shot(b, 3.0, 6.5), Shot(a, 14.0, 18.0, speed=2.0),
             Shot(b, 7.0, 9.14, speed=1.07), Shot(a, 20.0, 22.0, speed=0.5)]
    joins = [CUT, FADE, FADE, CUT, FADE]
    opts = options(joins)
    seq = read(shots, opts)
    assert (seq.findtext("rate/timebase"), seq.findtext("rate/ntsc")) == ("60", "TRUE")
    # What render.py cuts, in frames: each shot's length, and how far it overlaps the one before
    counts, t, at = render._frame_counts(shots, joins, FPS), 0.0, []
    for s, j in zip(shots, joins + [CUT]):
        at.append(round(t * FPS))
        t += s.length - j.duration
    crossings = [(number(x, "start"), number(x, "end")) for x in seq.findall("media/video/track/transitionitem")]
    inner = iter(crossings[1:-1])
    for i, (e, s, n) in enumerate(zip(items(seq), shots, counts, strict=True)):
        before, after = i > 0 and joins[i - 1].xfade, i < len(joins) and joins[i].xfade
        assert number(e, "out") - number(e, "in") == n, i
        assert number(e, "start") == (-1 if before else at[i]) and number(e, "end") == (-1 if after else at[i] + n), i
        assert abs(number(e, "in") - s.start / s.speed * FPS) <= 0.5, i
        assert value(e, "speed") == (None if s.speed == 1 else s.speed * 100), i
        if after:
            assert next(inner) == (at[i + 1], at[i] + n), i
    assert number(seq, "duration") == at[-1] + counts[-1] == crossings[-1][1]


def test_frame_rates():
    for fps, want in ((23.976, ("24", "TRUE")), (24, ("24", "FALSE")), (25, ("25", "FALSE")), (29.97, ("30", "TRUE")),
                      (50, ("50", "FALSE")), (59.94, ("60", "TRUE")), (60, ("60", "FALSE"))):
        seq = read([Shot(clip(fps=fps), 1.0, 5.0)], options([]))
        got = seq.find("media/video/track/clipitem/file/rate")
        assert (seq.findtext("rate/timebase"), seq.findtext("rate/ntsc")) == want, fps
        assert (got.findtext("timebase"), got.findtext("ntsc")) == want, fps
    # A fast clip in a video of 60 frames a second: the clip keeps its own rate, everything is counted in the video's
    seq = read([Shot(clip(fps=119.88), 1.0, 5.0)], options([]))
    e = items(seq)[0]
    assert seq.findtext("rate/timebase") == "60" and e.findtext("file/rate/timebase") == "120"
    assert e.findtext("rate/timebase") == "60" and number(e, "in") == round(FPS)


def test_the_window_is_the_same_part_of_the_picture():
    for w, h, turned in ((3840, 2160, 0), (1920, 1080, 0), (5312, 4648, 0), (2160, 3840, 90), (2160, 3840, 270),
                         (3840, 2160, 180), (1080, 1920, 0)):
        for W, H in ((3840, 2160), (1920, 1080), (1080, 1920), (1080, 1080)):
            for at in (0.0, 0.3, 0.5, 1.0):
                e = items(read([Shot(clip(w=w, h=h, turned=turned), 1.0, 5.0, at=at)], options([], W, H)))[0]
                scale, (right, down) = (value(e, "scale") or 100.0) / 100, value(e, "center") or (0.0, 0.0)
                assert value(e, "rotation") == (turned or None)
                fw, fh = (h, w) if turned in (90, 270) else (w, h)
                assert (number(e.find("file"), ".//width"), number(e.find("file"), ".//height")) == (fw, fh)
                # Premiere: the clip's middle lies at the video's middle + the place x the size of the file
                left, top = w / 2 - (W / 2 + right * fw) / scale, h / 2 - (H / 2 + down * fh) / scale
                cw, ch, x, y = shape.window(w, h, W, H, at)
                what = (w, h, turned, W, H, at)
                assert abs(left - x) < 2.1 and abs(top - y) < 2.1, (what, left, top, x, y)
                assert W / scale <= cw + 0.1 and H / scale <= ch + 0.1, what
                assert left > -1.1 and top > -1.1 and left + W / scale < w + 1.1 and top + H / scale < h + 1.1, what
    e = items(read([Shot(clip(), 1.0, 5.0)], options([])))[0]
    assert e.find("filter") is None                 # nothing to say when the clip has the video's size


def test_transitions_premiere_knows():
    known = {"Cross Dissolve", "Dip to Color Dissolve", "Edge Wipe"}
    names = [n for _, _, x in styles.TRANSITIONS.values() for n in x]
    shots = [Shot(clip(), 2.0 * i, 2.0 * i + 3.0) for i in range(len(names) + 1)]
    opts = options([Join(n, 0.5) for n in names])
    made = read(shots, opts).findall("media/video/track/transitionitem")[1:-1]
    assert len(made) == len(names)
    for n, t in zip(names, made):
        e = t.find("effect")
        assert e.findtext("name") == e.findtext("effectid") in known, n
        assert number(t, "end") - number(t, "start") in (29, 30, 31), n
        angle = value(t, "directionofwipe")
        assert angle == {"wipeleft": 270, "smoothleft": 270, "wiperight": 90, "smoothright": 90}.get(n), n
    assert made[names.index("fadeblack")].findtext("effect/name") == "Dip to Color Dissolve"
    assert cutlist.other_transitions(shots, opts) == ["fades through white", "blur dissolves", "pushes", "slide-overs",
                                                      "zooms", "circles", "pixelations"]
    assert cutlist.other_transitions(shots[:3], options([FADE, Join("wipeleft", 0.5)])) == []


def test_two_transitions_never_share_a_frame():
    for lengths, T in (((4, 1.0, 4), 0.8), ((1.0, 1.0, 1.0, 1.0), 0.9), ((0.7, 5), 0.5), ((5, 1.2), 1.0), ((1.5,), 0), ((2.5,), 0)):
        shots = [Shot(clip(), 3.0 * i, 3.0 * i + n) for i, n in enumerate(lengths)]
        seq = read(shots, options([Join("fade", T)] * (len(shots) - 1)))
        spans = [(number(t, "start"), number(t, "end")) for t in seq.findall("media/video/track/transitionitem")]
        assert all(a < b for a, b in spans), (lengths, spans)
        assert all(x[1] <= y[0] for x, y in zip(spans, spans[1:])), (lengths, spans)
        assert spans[0][0] == 0 and spans[-1][1] == number(seq, "duration"), (lengths, spans)
        for e in items(seq):
            assert number(e, "out") > number(e, "in")
    seq = read([Shot(clip(), 1.0, 5.0)], options([], fade_in=0, fade_out=0))
    assert not seq.findall("media/video/track/transitionitem")


def test_the_clips_own_sound():
    a, quiet = clip(), clip("drone.mp4", audio=False)
    shots = [Shot(a, 2.0, 6.0), Shot(a, 10.0, 14.0, speed=1.05), Shot(quiet, 1.0, 5.0), Shot(a, 20.0, 24.0, speed=0.5),
             Shot(a, 30.0, 34.0)]
    joins = [FADE, FADE, CUT, CUT]
    speech = {a.key: [(11.0, 12.5), (31.0, 33.5)]}
    opts = options(joins, music=Path(r"C:\music\song.mp3"))

    def tracks(mode, got=lambda c: speech.get(c.key)):
        seq = read(shots, opts, mode, 100.0, got)
        return seq, [[e.get("id") for e in t.findall("clipitem")] for t in seq.findall("media/audio/track")]
    assert tracks("off")[1] == [["music-1-1"], ["music-1-2"]]
    # "all": shots that overlap are on different tracks; the drone's and the slow motion have no sound
    seq, got = tracks("all")
    assert got == [["shot-1-sound-1", "shot-5-sound-1"], ["shot-1-sound-2", "shot-5-sound-2"],
                   ["shot-2-sound-1"], ["shot-2-sound-2"], ["music-1-1"], ["music-1-2"]], got
    by = {e.get("id"): e for e in seq.iter("clipitem")}
    for i in (1, 2, 5):
        picture, own = by[f"shot-{i}"], by[f"shot-{i}-sound-1"]
        assert number(own, "in") == number(picture, "in") and number(own, "out") == number(picture, "out")
        assert number(own, "end") - number(own, "start") == number(own, "out") - number(own, "in")
        assert value(own, "speed") == value(picture, "speed")
        assert [x.findtext("linkclipref") for x in picture.findall("link")] == [f"shot-{i}", f"shot-{i}-sound-1", f"shot-{i}-sound-2"]
    assert not by["shot-3"].findall("link") and not by["shot-4"].findall("link")
    # A link says where the other one is: its track and its number on it
    kinds = {"video": seq.findall("media/video/track"), "audio": seq.findall("media/audio/track")}
    for e in seq.iter("clipitem"):
        for x in e.findall("link"):
            on = kinds[x.findtext("mediatype")]
            there = on[number(x, "trackindex") - 1 if x.find("trackindex") is not None else 0].findall("clipitem")
            assert there[number(x, "clipindex") - 1].get("id") == x.findtext("linkclipref"), ET.tostring(x)
    # As loud all through where someone speaks (quiet under the music where nobody does), and the music down there
    line = keys(by["shot-5-sound-1"])
    assert {round(v, 6) for _, v in line} <= {0.0, 1.0} and (line or value(by["shot-5-sound-1"], "level") is None), line
    p = sound.pieces(shots, joins)[4]
    music = keys(by["music-1-1"])
    down = [v for f, v in music if abs(f - (p.at + 1.0) * FPS) <= 1]
    assert len(down) == 1 and abs(down[0] - sound.DUCK) < 1e-6, music
    # (the first words come so early that the music begins low, and it stays so until the last ones)
    assert music[0][1] == 0 and music[-1][1] < 0.01 and len(music) < 20, music
    assert all(abs(v - sound.DUCK) < 1e-3 for f, v in music if opts.music_fade_in * FPS + 1 < f < (p.at + 1.0) * FPS + 2), music
    # "speech": only the shots where someone speaks, and nothing in between; not looked for yet: all of it
    seq, got = tracks("speech")
    assert [t for t in got if t[0].startswith("shot")] == [["shot-2-sound-1", "shot-5-sound-1"], ["shot-2-sound-2", "shot-5-sound-2"]]
    line = keys(next(e for e in seq.iter("clipitem") if e.get("id") == "shot-5-sound-1"))
    assert line[0][1] == 0 and max(v for _, v in line) == 1
    assert "shot-1-sound-1" in tracks("speech", lambda c: None)[1][0]


def test_the_sound_of_a_single_shot():
    a = clip()
    shots = [Shot(a, 2.0, 6.0), Shot(a, 10.0, 14.0, volume=2.0), Shot(a, 20.0, 24.0, volume=0.0), Shot(a, 30.0, 34.0, sound="all"),
             Shot(a, 40.0, 42.0, speed=0.5, own_speed=True, volume=4.0), Shot(a, 50.0, 54.0, volume=0.3)]
    joins = [CUT] * 5
    spoken = {a.key: [(0.0, 26.0), (39.0, 60.0)]}               # (in all of them but the fourth)

    def levels(mode, music=True, shots=shots):
        opts = options(joins, **({"music": Path(r"C:\music\song.mp3")} if music else {}))
        seq = read(shots, opts, mode, 100.0 if music else None, lambda c: spoken[c.key])
        found = {int(e.get("id").split("-")[1]): e for e in seq.iter("clipitem") if e.get("id").endswith("-sound-1")}
        return {n: round(max([v for _, v in keys(e)] or [value(e, "level") or 1.0]), 3) for n, e in found.items() if n and
                not e.get("id").startswith("music")}
    # Louder, silent (not there at all), all of its sound in a video with speech only, the loudest Premiere has, quieter
    for music in (True, False):
        assert levels("speech", music) == {1: 1.0, 2: 2.0, 4: 1.0, 5: 3.981, 6: 0.3}, levels("speech", music)
    # Only what was chosen for one shot, when the clips' sound isn't used
    assert levels("off") == {4: 1.0}
    # Its own sound, wanted by itself, is as loud beside the music as without it; that of the others is under it
    e = {x.get("id"): x for x in read(shots, options(joins, music=Path(r"C:\music\song.mp3")), "all", 100.0,
                                      lambda c: []).iter("clipitem")}
    assert value(e["shot-4-sound-1"], "level") is None and abs(value(e["shot-1-sound-1"], "level") - sound.UNDER_MUSIC) < 1e-6
    # At another speed a shot sounds higher or lower there, and that is said - only if it is heard
    opts = options(joins)
    said = lambda c: spoken[c.key]                                                              # noqa: E731
    assert cutlist.off_pitch(shots, opts, "speech", said) and not cutlist.off_pitch(shots, opts, "off", said)
    silent = [replace(s, volume=0.0) if s.speed != 1 else s for s in shots]
    assert not cutlist.off_pitch(silent, opts, "speech", said) and not cutlist.off_pitch(shots[:4], options(joins[:3]), "all", said)
    assert not cutlist.off_pitch(shots, opts, "speech", lambda c: [])                         # (nobody speaks in it)
    assert not cutlist.off_pitch([replace(shots[4], volume=None, own_speed=False)], options([]), "all", said)


def test_the_music():
    song = Path(r"C:\music\song.mp3")
    shots = [Shot(clip(), 5.0 * i, 5.0 * i + 5.0) for i in range(5)]
    seq = read(shots, options([CUT] * 4, music=song), song=10.0)
    left, right = seq.findall("media/audio/track")
    assert [t.get("currentExplodedTrackIndex") for t in (left, right)] == ["0", "1"]
    spans = [(number(e, "start"), number(e, "end"), number(e, "in"), number(e, "out")) for e in left.findall("clipitem")]
    ten, end = round(10 * FPS), number(seq, "duration")
    assert spans == [(0, ten, 0, ten), (ten, 2 * ten, 0, ten), (2 * ten, end, 0, end - 2 * ten)], spans
    assert [e.findtext("sourcetrack/trackindex") for e in (left.find("clipitem"), right.find("clipitem"))] == ["1", "2"]
    # The song's own end is the video's: no fades, nothing about loudness
    e = read(shots, options([CUT] * 4, music=song, music_fade_in=0.0, music_fade_out=0.0), song=25.0).find("media/audio/track/clipitem")
    assert e.find("filter") is None


def test_files():
    odd = replace(clip("yö & päivä #1 100%.mp4"))
    shots = [Shot(odd, 1.0, 4.0), Shot(clip(), 1.0, 4.0), Shot(odd, 8.0, 12.0)]
    seq = read(shots, options([CUT, CUT]), "all")
    full = [f for f in seq.iter("file") if len(f)]
    assert [f.findtext("name") for f in full] == [odd.name, "a.mp4"]         # each once, then by its number
    url = full[0].findtext("pathurl")
    assert url.startswith("file://localhost/C%3A/clips/") and url.isascii() and "#" not in url and "&" not in url
    assert unquote(url.removeprefix("file://localhost/")) == "C:/clips/" + odd.name
    assert [e.find("file").get("id") for e in items(seq)] == ["file-1", "file-2", "file-1"]
    far = cutlist._url(Path(r"\\server\share\a b.mp4"))
    assert unquote(far).endswith("//server/share/a b.mp4"), far
    drone = read([Shot(clip(audio=False), 1.0, 4.0)], options([]), "all")
    assert drone.find("media/video/track/clipitem/file/media/audio") is None and not drone.findall("media/audio/track")


def test_what_is_left_out():
    s = Shot(clip(), 1.0, 5.0)
    assert cutlist.left_out([s], options([])) == []
    assert cutlist.left_out([s], options([], grade=looks.Grade(looks=(("warm", 0.0),)))) == []
    assert cutlist.left_out([s], options([], grade=looks.Grade.of("warm", grain=0.3), titles=titles.Titles("Hello"))) == [
        "the looks and colours", "the film texture", "the text"]
    assert cutlist.left_out([replace(s, stops=0.4)], options([])) == ["the brightness and colour of single shots"]


def test_never_over_another_file():
    f = base.HOME / "timeline.xml"
    cutlist.write(f, [Shot(clip(), 1.0, 5.0)], options([]))
    was = f.read_bytes()
    try:
        cutlist.write(f, [Shot(clip(), 1.0, 9.0)], options([]))
        raise AssertionError("written over")
    except FileExistsError:
        pass
    assert f.read_bytes() == was


# ------------------------------------------------------------------------------- in the window
def in_the_window():
    from test_undo import make_song
    shown = []
    QMessageBox.exec = lambda self: shown.append(self.text()) or 0
    clips, song = base.make_clips(), make_song("song.wav", 120, 45)
    before = [(f.read_bytes(), f.stat().st_mtime_ns) for f in clips]
    w = base.window()
    w._add_paths(clips)
    base.wait(lambda: len(w.clips) == 3 and w.go_btn.isEnabled(), "the clips")
    w.start_analysis()
    base.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and base.quiet(w), "the first edit", 240)
    w._load_song(song)
    base.wait(lambda: w.song is not None and base.quiet(w) and not w.is_busy("music"), "the song")
    w._select(w.edit.active()[1])
    w._trimmed(w.selected.start + 0.5, w.selected.end - 0.4)
    w.title_edit.setText("A title")
    base.wait(lambda: base.quiet(w) and not w.note_timer.isActive(), "the changes")
    steps = len(w.history.states)

    def save():
        n = len(shown)
        w.premiere_btn.click()
        assert not w.premiere_btn.isEnabled() and not w.make_btn.isEnabled()
        base.wait(lambda: len(shown) > n and w.premiere_btn.isEnabled(), "the timeline")
        return sorted((base.HOME / "clips" / "Output").glob("*.xml"), key=lambda f: f.stat().st_mtime_ns)
    files = save()
    assert len(files) == 1 and files[0].name.startswith("Reelcut ") and files[0].name.endswith(" (Premiere).xml")
    assert files[0].name in shown[0] and "File &gt; Import" in shown[0] and "the text" in shown[0], shown[0]
    seq = ET.fromstring(files[0].read_text("utf-8").split("<!DOCTYPE xmeml>\n")[1]).find("sequence")
    active = w.edit.active()
    assert [e.findtext("name") for e in items(seq)] == [s.clip.name for s in active]
    fps = cutlist.exact_rate(30)
    assert [number(e, "in") for e in items(seq)] == [round(s.start / s.speed * fps) for s in active]
    assert abs(number(seq, "duration") - w.edit.total() * fps) <= 1
    assert seq.find("media/audio/track/clipitem").findtext("name") == "song.wav"
    first = files[0].read_bytes()
    files = save()                                  # again: a new file, the first one untouched
    assert len(files) == 2 and files[0].read_bytes() == first
    assert [(f.read_bytes(), f.stat().st_mtime_ns) for f in clips] == before
    assert len(w.history.states) == steps           # (nothing to undo: the edit is the same)

    # Where the music came from is saved beside a timeline and a video alike, with the credit when it needs one
    out, library = base.HOME / "clips" / "Output", base.rapp.library
    for credit, about, end, said in (("Song by A\nLicence B", "Song by A\nLicence B\nISRC 1", " - music credit.txt", "Song by A<br>Licence B"),
                                     ("Song by A", "", " - music credit.txt", "Song by A"),
                                     ("", "From C, public domain", " - music.txt", "needs no credit")):
        library.credit_for, library.credit_file_text = lambda m, c=credit: c, lambda m, a=about: a
        new = save()[-1]
        assert (out / (new.stem + end)).read_text("utf-8") == (about or credit + "\n") and said in shown[-1], shown[-1]
    n = len(shown)
    w.make_btn.click()
    base.wait(lambda: len(shown) > n and w.make_btn.isEnabled(), "the video", 90)
    video, = out.glob("*.mp4")
    assert "The video is ready" in shown[-1] and video.name in shown[-1] and "needs no credit" in shown[-1], shown[-1]
    assert video.stat().st_size > 100_000 and (out / (video.stem + " - music.txt")).exists() and list(out.glob("*.reelcut"))
    print("ok   the music's note beside each, and the video is made as before")
    if len(sys.argv) > 1:
        w.option_tabs.setCurrentIndex([w.option_tabs.tabText(i) for i in range(w.option_tabs.count())].index("Video"))
        base.qapp.processEvents()
        w.grab().save(sys.argv[1])
    print("ok   the button saves the open edit:", len(active), "shots;", files[1].name)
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
