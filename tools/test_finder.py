"""Tests for the window that finds free music: the song's timeline, the search and the two kinds of
music, in the real window with songs made up here (no internet, nothing is heard).

    python tools/test_finder.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TMP = Path(tempfile.mkdtemp(prefix="reelcut-finder-test-"))
os.environ["REELCUT_HOME"] = str(TMP / "home")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QPoint, Qt, QUrl  # noqa: E402
from PySide6.QtMultimedia import QMediaPlayer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from reelcut import finder, library, paths  # noqa: E402

PLAYING, PAUSED = QMediaPlayer.PlaybackState.PlayingState, QMediaPlayer.PlaybackState.PausedState
LONG = 60


def track(title, composer, feels=("Bright",), **k):
    return library.Track(title=title, filename=title + ".mp3", length=LONG, bpm=100, feels=list(feels),
                         genre=k.pop("genre", ""), instruments="", description=f"By {composer}.",
                         source=k.pop("source", library.FREE), composer=composer, **k)


def make_song(t):
    p = library.local_path(t)
    p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=300:duration={LONG}", "-b:a", "128k", str(p)], check=True)


def wait(what, name, timeout=15):
    end = time.time() + timeout
    while not what():
        assert time.time() < end, f"timed out: {name}"
        QTest.qWait(20)


def window():
    songs = [track("Sunny Road", "Ann"), track("Still Water", "Ben", ("Calming",)), track("Gone", "Cy", ("Dark",)),
             track("Big Sky", "Scott Buckley", ("Epic",), genre="Cinematic", source=library.CREDITED,
                   origin=library.SCOTT_NAME, licence_page="https://example.com/", advice="Put the credit in.",
                   credit_words="'Big Sky' by Scott Buckley")]
    for t in songs[:2]:
        make_song(t)
    box = finder.MusicFinder(None, songs, library.Wanted(["Bright"], "balanced", 50), ["Bright"], "")
    box.audio.setMuted(True)
    box.show()
    QTest.qWait(50)
    return box


def pick(box, title):
    i = next(i for i, t in enumerate(box.shown) if t.title == title)
    box.list.setCurrentItem(box.list.topLevelItem(i))


def spot(box, share):
    return QPoint(int(box.bar.width() * share), box.bar.height() // 2)


def start(box, title):
    pick(box, title)
    box.listen_btn.click()
    wait(lambda: box.player.playbackState() == PLAYING and box.player.position() > 200 and box.bar.isEnabled(),
         "the song starts")


def near(box, seconds, room=3.0):
    return abs(box.player.position() / 1000 - seconds) < room and abs(box.bar.value() / 1000 - seconds) < room


def test_the_timeline_follows_the_song():
    box = window()
    assert not box.bar.isEnabled() and box.whole.text() == "0:00"
    start(box, "Sunny Road")
    assert "Sunny Road" in box.now.text() and box.whole.text() == "1:00" and box.listen_btn.text().endswith("Pause")
    a = box.bar.value()
    wait(lambda: box.bar.value() > a + 800, "the handle moves with the song")
    assert box.time.text() in ("0:01", "0:02", "0:03"), box.time.text()
    box.reject()


def test_a_click_and_a_drag_skip_to_another_part():
    box = window()
    start(box, "Sunny Road")
    QTest.mouseClick(box.bar, Qt.MouseButton.LeftButton, pos=spot(box, 0.5))
    assert 28 <= box.bar.value() / 1000 <= 32, box.bar.value()
    wait(lambda: box.going is None and near(box, 30), "the song goes to where it was clicked")
    assert box.player.playbackState() == PLAYING
    wait(lambda: box.listen_btn.text().endswith("Pause"), "the button says it is being heard")

    # While the handle is dragged the song plays on, and the handle stays under the mouse.
    QTest.mousePress(box.bar, Qt.MouseButton.LeftButton, pos=spot(box, 0.5))
    QTest.mouseMove(box.bar, spot(box, 0.75))
    QTest.qWait(700)
    assert 43 <= box.bar.value() / 1000 <= 47 and box.time.text().startswith("0:4"), (box.bar.value(), box.time.text())
    assert box.player.position() < 40000
    QTest.mouseRelease(box.bar, Qt.MouseButton.LeftButton, pos=spot(box, 0.75))
    wait(lambda: box.going is None and near(box, 45), "the song goes to where the handle was let go")

    # The arrow keys: five seconds.
    box.bar.setFocus()
    QTest.keyClick(box.bar, Qt.Key.Key_Left)
    wait(lambda: box.going is None and near(box, 41), "five seconds back")

    # The very end: a little is still heard, then a click starts it again from there.
    QTest.mouseClick(box.bar, Qt.MouseButton.LeftButton, pos=QPoint(box.bar.width() - 1, box.bar.height() // 2))
    wait(lambda: box.ended and box.player.playbackState() == PAUSED, "the song ends")
    QTest.qWait(300)
    assert box.bar.value() == box.bar.maximum() and box.time.text() == "1:00", (box.bar.value(), box.time.text())
    assert box.listen_btn.text().endswith("Listen")
    QTest.mouseClick(box.bar, Qt.MouseButton.LeftButton, pos=spot(box, 0.25))
    wait(lambda: box.player.playbackState() == PLAYING and box.going is None and near(box, 15), "it plays on from there")

    # Played to its end once more: Listen starts it from the beginning.
    box._go_to(58500)
    wait(lambda: box.ended and box.player.playbackState() == PAUSED, "the song ends again")
    box.listen_btn.click()
    wait(lambda: box.player.playbackState() == PLAYING and box.going is None and near(box, 1), "from its beginning")
    box.reject()


def test_pause_and_another_song():
    box = window()
    start(box, "Sunny Road")
    box.listen_btn.click()
    wait(lambda: box.player.playbackState() == PAUSED, "paused")
    assert box.listen_btn.text().endswith("Listen")
    QTest.mouseClick(box.bar, Qt.MouseButton.LeftButton, pos=spot(box, 0.5))
    wait(lambda: near(box, 30), "a paused song can be moved too")
    assert box.player.playbackState() == PAUSED
    box.listen_btn.click()
    wait(lambda: box.player.playbackState() == PLAYING and box.player.position() > 30000, "it goes on from there")

    # Looking at another song leaves the one being heard alone; listening to it starts from its beginning.
    pick(box, "Still Water")
    assert "Sunny Road" in box.now.text() and box.listen_btn.text().endswith("Listen") and box.bar.value() > 28000
    box.listen_btn.click()
    assert "Still Water" in box.now.text() and box.bar.value() == 0
    wait(lambda: box.player.playbackState() == PLAYING and 200 < box.player.position() < 5000, "the other song")
    assert box.bar.value() < 6000, box.bar.value()
    box.reject()


def test_a_song_that_cannot_be_played():
    box = window()
    pick(box, "Gone")
    box.playing = box._track()
    box._timeline(box.playing)
    box.starting, box.elsewhere = True, []
    box._listen_failed()
    assert box.playing is None and not box.bar.isEnabled() and "Couldn't play it" in box.about.text()
    assert box.listen_btn.text().endswith("Listen")
    box._go_to(5000)                                   # nothing to move: nothing happens
    box.reject()


def test_the_search_and_the_music_that_needs_a_credit():
    box = window()
    assert {t.title for t in box.shown} == {"Sunny Road", "Still Water", "Gone"}
    box.search.setText("ben calm")
    assert [t.title for t in box.shown] == ["Still Water"]
    box.search.setText("no such song")
    assert not box.shown and not box.use_btn.isEnabled() and "No song" in box.about.text()
    box.search.clear()
    assert len(box.shown) == 3
    box.source_buttons[library.CREDITED].setChecked(True)
    assert [t.title for t in box.shown] == ["Big Sky"] and "Scott Buckley" in box.list.topLevelItem(0).text(0)
    assert "https://example.com/" in box.about.text() and "Put the credit in." in box.about.text()
    box.search.setText("cinematic")
    assert len(box.shown) == 1
    if os.environ.get("REELCUT_PICTURE"):
        box.grab().save(os.environ["REELCUT_PICTURE"])
    box._use()
    assert box.chosen.title == "Big Sky"


if __name__ == "__main__":
    app = QApplication([])
    code = 1
    try:
        tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
        for t in tests:
            t()
            print("ok ", t.__name__, flush=True)
        print(f"All {len(tests)} tests passed", flush=True)
        code = 0
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        for box in QApplication.topLevelWidgets():
            if isinstance(box, finder.MusicFinder):
                box.player.setSource(QUrl())              # (Windows can't delete a song that a player still holds)
        shutil.rmtree(TMP, ignore_errors=True)
    sys.stdout.flush()
    os._exit(code)
