"""Tests for finding free music, with a made-up library (no internet needed).

    python tools/test_library.py
"""
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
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
    freepd = [t for t in free if t.origin == library.FREEPD_NAME]
    cc0 = [t for t in free if t.origin != library.FREEPD_NAME]
    assert len(freepd) > 100 and len(cc0) > 700, (len(freepd), len(cc0))
    assert sum(t.url.startswith("https://huggingface.co/") for t in free) > 0.95 * len(free)
    assert len({library.local_path(t) for t in free}) == len(free), "two songs would be the same file on the PC"
    for t in free:
        assert t.source == library.FREE and not t.needs_credit and t.credit == "", t
        assert t.length >= 45 and (len(t.sha256) == 64 or len(t.md5) == 32), t
        # From the quick place, in a version of it that can't change; the Internet Archive as a backup.
        assert (t.url.startswith("https://huggingface.co/datasets/") and re.search(r"/resolve/[0-9a-f]{40}/", t.url)
                or t.url.startswith("https://archive.org/download/")), t
        assert not t.backup_url or t.backup_url.startswith("https://archive.org/download/") and len(t.md5) == 32, t
        assert t.licence_page.startswith(("http://web.archive.org/", "https://freemusicarchive.org/music/")), t
    for t in cc0:
        assert t.composer and t.feels and t.licence_words == library.CC0_WORDS and 0 <= t.liked <= 1, t
        assert t.licence_page.startswith("https://freemusicarchive.org/music/"), t
        assert not any(w in (t.title + t.description).lower() for w in ("halloween", "christmas", "spooky")), t
    assert sum(1 for t in cc0 if t.bpm) > 0.9 * len(cc0)
    titles = {t.title for t in free}
    # Pieces whose own tags carry a licence that asks for credit are never among them.
    assert not titles & {"Adventures of Flying Jack", "Fanfare X", "The Enemy", "Beyond Part 2"}
    w = library.Wanted(["Calming", "Relaxed"], "calm", 120)
    best = library.rank(free, w)[:5]
    assert all({"Calming", "Relaxed"} & set(t.feels) for t in best), [(t.title, t.feels) for t in best]
    w = library.Wanted(["Epic", "Driving"], "quick", 90)
    assert "Epic" in library.rank(free, w)[0].feels
    # Whatever the mood and the style, there is a page of songs that suit, by several artists.
    for feel in library.FEELS:
        for style in library.STYLE_ENERGY:
            first = library.mixed(library.rank(free, library.Wanted([feel], style, 90)))[:12]
            assert sum(feel in t.feels for t in first) >= 6, (feel, style, [(t.title, t.feels) for t in first])
            assert len({t.composer for t in first}) >= 4, (feel, style, [t.composer for t in first])


def test_the_music_that_needs_a_credit():
    songs = library.credited_catalogue()
    ftu = [t for t in songs if t.origin == library.FTU_NAME]
    scott = [t for t in songs if t.origin == library.SCOTT_NAME]
    assert len(ftu) > 900 and len(scott) > 150 and len(ftu) + len(scott) == len(songs), (len(ftu), len(scott))
    paths = {str(library.local_path(t)).lower() for t in songs}
    assert len(paths) == len(songs), "two songs would be the same file on the PC"
    for t in songs:
        assert t.source == library.CREDITED and t.needs_credit and t.title in t.credit and t.composer in t.credit, t
        assert 45 <= t.length <= 600 and t.feels and t.advice and 0 <= t.liked <= 1, t
        assert t.licence_page.startswith("https://") and "%25" not in t.url and " " not in t.url, t
        assert not any(w in f"{t.title} {t.genre}".lower().split() for w in ("christmas", "halloween", "vocal")), t
    assert all(t.url.startswith("https://eu.data.freetouse.com/music/tracks/") and t.song_id in t.url for t in ftu)
    assert all(t.url.startswith("https://www.scottbuckley.com.au/") and t.url.endswith(".mp3") for t in scott)
    # Each in the words its maker asks for.
    assert ftu[0].credit == ("Music from Free To Use\nSource: https://freetouse.com/music\n"
                             f"{ftu[0].title} by {ftu[0].composer}")
    assert scott[0].credit == f"'{scott[0].title}' by Scott Buckley - released under CC-BY 4.0. www.scottbuckley.com.au"
    # Cinematic music, which the other lists are short of.
    first = library.mixed(library.rank(songs, library.Wanted(["Epic"], "balanced", 90)), 18)[:18]
    assert sum("Epic" in t.feels for t in first) >= 15 and len({t.composer for t in first}) >= 6, first


def test_the_search():
    t = song("Lake Song", "Ann Lee")
    t.genre = "Lofi, piano"
    assert library.matches(t, "") and library.matches(t, " LAKE  ann ") and library.matches(t, "piano bright")
    assert not library.matches(t, "lake guitar")


def song(title, composer="", **k):
    return library.Track(title=title, filename=f"{title}.mp3", length=120, bpm=100, feels=["Bright"], genre="",
                         instruments="", description="", source=library.FREE, composer=composer, **k)


def test_one_artist_does_not_fill_the_list():
    ranked = [song(f"a{n}", "A") for n in range(10)] + [song(f"b{n}", "B") for n in range(4)] + \
             [song(f"c{n}", "C") for n in range(4)] + [song("x"), song("y"), song("z"), song("q")]
    got = library.mixed(ranked, 12, 3)
    assert len(got) == len(ranked) and {id(t) for t in got} == {id(t) for t in ranked}
    first = [t.title for t in got[:12]]
    assert first == ["a0", "a1", "a2", "b0", "b1", "b2", "c0", "c1", "c2", "x", "y", "z"], first
    assert [t.title for t in got[12:16]] == ["a3", "a4", "a5", "b3"], [t.title for t in got[12:]]
    # Kevin MacLeod's library is all by him: nothing to mix.
    his = [library.Track(title=str(n), filename="x.mp3", length=99, bpm=None, feels=[], genre="", instruments="",
                         description="") for n in range(30)]
    assert library.mixed(his) == his


def test_names_windows_accepts():
    t = song("x", 'A "B" / C?')
    t.filename = 'folder/A "B" - What? Why: this*.mp3.mp3'
    t.origin = "FMA"
    assert library.local_path(t).name == "A _B_ - What_ Why_ this_.mp3", library.local_path(t)
    assert library.local_path(t).parent.name == "A _B_ _ C_"
    t.filename = "y" * 300 + ".mp3"
    assert len(library.local_path(t).name) < 110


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

        # The quick place is down, or has another file by now: the second place is used.
        for first in (OSError("no answer"), b"another file"):
            t.title, t.filename = "Backed Up", f"misc/Backed Up {type(first).__name__}.mp3"
            t.backup_url = "https://archive.org/download/freepd/misc/Backed%20Up.mp3"
            asked = []

            def answer(req, timeout=0):
                asked.append(req.full_url)
                if len(asked) == 1:
                    if isinstance(first, OSError):
                        raise first
                    return FakeResponse(first)
                return FakeResponse(good)
            urllib.request.urlopen = answer
            assert library.download(t).read_bytes() == good and asked == t.places, asked
        # A song known by its SHA-256.
        s = library.Track(**{**vars(t), "title": "Sha", "filename": "Sha.mp3", "md5": "", "backup_url": "",
                             "sha256": hashlib.sha256(good).hexdigest()})
        urllib.request.urlopen = lambda req, timeout=0: FakeResponse(b"something else")
        try:
            library.download(s)
            raise AssertionError("another file was accepted")
        except library.LibraryError as e:
            assert "not the file" in str(e)
        urllib.request.urlopen = lambda req, timeout=0: FakeResponse(good)
        assert f"SHA-256: {s.sha256}" in library.credit_file_text(library.download(s))

        # A song from an artist who gives their music away: kept in the artist's own folder, and the
        # note points to the artist's page that says CC0.
        good = b"the artist's own file"
        a = library.Track(title="Sweet Sun", filename="SomeItem/Sweet_Sun.mp3", length=150, bpm=118, feels=["Bright"],
                          genre="Folk", instruments="", description="", source=library.FREE,
                          composer="Loyalty Freak Music", md5=hashlib.md5(good).hexdigest(),
                          files_url="https://archive.org/download/", origin="Loyalty Freak Music (Free Music Archive)",
                          licence_page="https://freemusicarchive.org/music/Loyalty_Freak_Music/x/sweet-sun/",
                          licence_words=library.CC0_WORDS)
        urllib.request.urlopen = lambda req, timeout=0: FakeResponse(good)
        p = library.download(a)
        assert p == tmp / "Loyalty Freak Music" / "Sweet_Sun.mp3" and library.needs_no_credit(p)
        text = library.credit_file_text(p)
        assert "artist's own page" in text and library.CC0_WORDS in text and a.licence_page in text, text
    finally:
        urllib.request.urlopen, library.music_dir = real_open, real_dir
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_free_to_use_song_is_asked_about_before_it_is_downloaded():
    import json
    import urllib.request
    real_open, real_dir = urllib.request.urlopen, library.music_dir
    tmp = Path(tempfile.mkdtemp(prefix="reelcut-library-test-"))
    t = next(t for t in library.credited_catalogue() if t.song_id)
    try:
        library.music_dir = lambda: tmp
        for answer, said in (({"data": {"is_premium": True}}, "no longer free"), ({"ok": False}, "Could not ask")):
            asked = []

            def reply(req, timeout=0):
                asked.append(req.full_url)
                return FakeResponse(json.dumps(answer).encode())
            urllib.request.urlopen = reply
            try:
                library.download(t)
                raise AssertionError("downloaded without knowing that it is free")
            except library.LibraryError as e:
                assert said in str(e), e
            assert asked == [library.FTU_SONG + t.song_id] and not library.local_path(t).exists()
        urllib.request.urlopen = lambda req, timeout=0: FakeResponse(
            b'{"data": {"is_premium": false}}' if "api." in req.full_url else b"the song")
        p = library.download(t)
        assert p.read_bytes() == b"the song" and library.credit_for(p) == t.credit and not library.needs_no_credit(p)
        text = library.credit_file_text(p)
        assert t.credit in text and "not by a company" in text and "https://freetouse.com/license" in text, text
    finally:
        urllib.request.urlopen, library.music_dir = real_open, real_dir
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
