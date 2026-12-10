"""Tests for finding free music, with a made-up library (no internet needed).

    python tools/test_library.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import library, styles  # noqa: E402

PIECES = [
    {"title": "Sunny Fields", "filename": "Sunny Fields.mp3", "length": "00:03:10", "bpm": "104",
     "feel": "Bright, Uplifting", "genre": "5", "isrc": "USUAN1100001", "instruments": "Guitar", "description": ""},
    {"title": "Still Lake", "filename": "Still Lake.mp3", "length": "00:04:00", "bpm": "70",
     "feel": "Calming, Relaxed, Mystical", "genre": "22", "isrc": "USUAN1100002"},
    {"title": "Chase", "filename": "Chase.mp3", "length": "00:02:30", "bpm": "150",
     "feel": "Action, Driving, Epic", "genre": "22", "isrc": "USUAN1100003"},
    {"title": "Short Sun", "filename": "Short Sun.mp3", "length": "00:00:50", "bpm": "104",
     "feel": "Bright, Uplifting", "genre": "5", "isrc": "USUAN1100004"},
    {"title": "Spooky", "filename": "Spooky.mp3", "length": "00:03:00", "bpm": "90",
     "feel": "Eerie, Dark", "genre": "22", "isrc": "USUAN1100005"},
    {"title": "Jingle", "filename": "Jingle.mp3", "length": "00:03:00", "bpm": "120",
     "feel": "Bright", "genre": "9", "isrc": "USUAN1100006"},
    {"title": "Someone Else's", "filename": "Other.mp3", "length": "00:03:00", "bpm": "100",
     "feel": "Bright, Uplifting", "genre": "5", "isrc": "GBXYZ1100007"},
    {"title": "Tiny", "filename": "Tiny.mp3", "length": "00:00:20", "bpm": "100",
     "feel": "Bright", "genre": "5", "isrc": "USUAN1100008"},
]
GENRES = [{"id": 5, "genre": "Contemporary"}, {"id": 9, "genre": "Holiday"}, {"id": 22, "genre": "Soundtrack"}]


def fake_library():
    library._fetch = lambda url, name: PIECES if name == "pieces.json" else GENRES


def test_only_suitable_free_pieces_are_offered():
    fake_library()
    got = {t.title for t in library.catalogue()}
    assert got == {"Sunny Fields", "Still Lake", "Chase", "Short Sun"}, got
    # Eerie (never for a flying video), Holiday, not the composer's own recording, under 45 s: left out.


def test_the_mood_and_the_style_choose():
    fake_library()
    cat = library.catalogue()
    first = lambda w: library.rank(cat, w)[0].title          # noqa: E731
    assert first(library.Wanted(["Bright", "Uplifting"], "balanced", 120)) == "Sunny Fields"
    assert first(library.Wanted(["Calming", "Relaxed"], "calm", 120)) == "Still Lake"
    assert first(library.Wanted(["Epic", "Action"], "quick", 90)) == "Chase"
    # Same mood, but the video is longer than a short piece: the long one wins.
    ranked = [t.title for t in library.rank(cat, library.Wanted(["Bright"], "balanced", 100))]
    assert ranked.index("Sunny Fields") < ranked.index("Short Sun")
    # With no mood from the AI, the style still gives a sensible order.
    assert first(library.Wanted([], "calm", 120)) == "Still Lake"


def test_custom_styles_count_as_the_nearest_pace():
    assert library.pace_of(styles.PRESETS["upbeat"]) == "upbeat"
    assert library.pace_of(styles.Style(4.0, 8.0, (("fade", 1),), 1.0)) == "balanced"   # the 1:30 video's
    assert library.pace_of(styles.Style(9.0, 14.0, (("fade", 1),), 2.0)) == "calm"
    assert library.pace_of(styles.Style(1.0, 2.0, (("cut", 1),), 0.3)) == "quick"


def test_the_credit_is_in_the_composers_words():
    fake_library()
    t = next(t for t in library.catalogue() if t.title == "Sunny Fields")
    assert t.credit == ("Sunny Fields Kevin MacLeod (incompetech.com)\n"
                        "Licensed under Creative Commons: By Attribution 4.0\n"
                        "https://creativecommons.org/licenses/by/4.0/")
    assert t.url == "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Sunny%20Fields.mp3"
    tmp = Path(tempfile.mkdtemp(prefix="reelcut-library-test-"))
    try:
        song = tmp / t.filename
        song.write_bytes(b"x")
        library._write_note(t, song)
        assert library.credit_for(song) == t.credit
        text = library.credit_file_text(song)
        assert t.credit in text and "USUAN1100001" in text
        other = tmp / "own song.mp3"
        other.write_bytes(b"x")
        assert library.credit_for(other) == "" and library.credit_file_text(other) == ""
        assert library.credit_for(None) == ""
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_music_that_needs_no_credit():
    free = library.free_catalogue()
    assert len(free) > 100, len(free)
    for t in free:
        assert t.source == library.FREE and not t.needs_credit and t.credit == "", t
        assert len(t.md5) == 32 and t.length >= 45 and t.url.startswith("https://archive.org/download/freepd/"), t
    titles = {t.title for t in free}
    # Pieces whose own tags carry a licence that asks for credit are never among them.
    assert not titles & {"Adventures of Flying Jack", "Fanfare X", "The Enemy", "Beyond Part 2"}
    w = library.Wanted(["Calming", "Relaxed"], "calm", 120)
    best = library.rank(free, w)[:5]
    assert all({"Calming", "Relaxed"} & set(t.feels) for t in best), [(t.title, t.feels) for t in best]
    w = library.Wanted(["Epic", "Driving"], "quick", 90)
    assert "Epic" in library.rank(free, w)[0].feels


class FakeResponse:
    def __init__(self, data):
        self.data, self.headers = data, {"Content-Length": str(len(data))}

    def read(self, n=-1):
        out, self.data = (self.data, b"") if n < 0 else (self.data[:n], self.data[n:])
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_a_no_credit_song_is_checked_and_noted():
    import hashlib
    import urllib.request
    real_open, real_dir = urllib.request.urlopen, library.music_dir
    tmp = Path(tempfile.mkdtemp(prefix="reelcut-library-test-"))
    try:
        library.music_dir = lambda: tmp
        good = b"the song FreePD published"
        t = library.Track(title="Lake Song", filename="misc/Lake Song.mp3", length=120, bpm=None, feels=["Calming"],
                          genre="", instruments="", description="", source=library.FREE, composer="Someone",
                          md5=hashlib.md5(good).hexdigest(), files_url="https://archive.org/download/freepd/")
        urllib.request.urlopen = lambda req, timeout=0: FakeResponse(b"something else")
        try:
            library.download(t)
            raise AssertionError("a file that isn't FreePD's was accepted")
        except library.LibraryError as e:
            assert "not the file" in str(e)
        assert not library.local_path(t).exists() and not list(tmp.rglob("*.part"))
        urllib.request.urlopen = lambda req, timeout=0: FakeResponse(good)
        p = library.download(t)
        assert p == tmp / "FreePD" / "Lake Song.mp3" and p.read_bytes() == good
        assert library.needs_no_credit(p) and library.credit_for(p) == ""
        text = library.credit_file_text(p)
        assert "needs no credit" in text and "Lake Song" in text and "Free Of Attribution" in text and t.md5 in text
    finally:
        urllib.request.urlopen, library.music_dir = real_open, real_dir
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
