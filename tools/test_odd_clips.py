"""Tests with clips that are a little out of the ordinary, and with things going wrong on the way: titles in other
alphabets, files that are no video, cameras set to another time zone, clips in which every picture is a whole one,
files damaged by a power cut, a clip that can't be read any more, and an AI engine that goes away in the middle.

    python tools/test_odd_clips.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="reelcut-odd-"))
os.environ["REELCUT_HOME"] = str(HOME / "data")            # never the user's own Reelcut folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from reelcut import ai, light, media, paths, pipeline, sound, stills, technical  # noqa: E402

CLIPS = HOME / "clips"
CLIPS.mkdir()


def make(name: str, *more: str, seconds: float = 4, rate: str = "30", where: Path = CLIPS) -> Path:
    where.mkdir(exist_ok=True)
    f = where / name
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=s=640x360:r={rate}:d={seconds}", "-pix_fmt", "yuv420p", "-c:v", "h264_nvenc", "-g", "15",
                    *more, str(f)], check=True)
    return f


def clip(name: str, camera: str = "", at: datetime = datetime(2026, 3, 1, 12, 0), clock=None) -> media.Clip:
    return media.Clip(path=Path(name), duration=20, width=1920, height=1080, fps=50, codec="h264", pix_fmt="yuv420p",
                      bit_depth=8, transfer="bt709", primaries="bt709", matrix="bt709", camera=camera, recorded=at,
                      size=1, mtime_ns=1, clock=clock)


def test_titles_in_other_alphabets():
    # (Windows' own letters can't hold them. One such clip kept a whole folder from being added.)
    folder = HOME / "titles"
    for i, title in enumerate(("日本語の動画", "Привет", "Kesä mökillä", "🚀 ракета", "plain")):
        make(f"t{i}.mp4", "-metadata", f"title={title}", "-metadata", f"comment={title}", where=folder)
    clips, skipped = media.find_clips(folder)
    assert len(clips) == 5 and not skipped, (len(clips), skipped)
    assert all(c.width == 640 and abs(c.fps - 30) < 1e-6 and abs(c.duration - 4) < 0.1 and c.first == 0 for c in clips)
    assert not sound._has_sound(clips[0].path)
    late = make("late.mp4", "-vf", "setpts=PTS+0.2/TB", "-f", "mp4", where=HOME / "late")
    both = HOME / "late" / "both.mp4"           # the sound begins first, the picture 0.2 s after it
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=4", "-itsoffset", "0.2",
                    "-i", str(late), "-map", "1:v", "-map", "0:a", "-c:v", "copy", "-c:a", "aac", str(both)], check=True)
    assert abs(media.probe(both).first - 0.2) < 0.05, media.probe(both).first


def test_files_that_are_no_video():
    folder = HOME / "mixed"
    make("good.mp4", where=folder)
    make("odd.mp4", where=folder)
    (folder / "empty.mp4").write_bytes(b"")
    (folder / "text.mov").write_text("this is no video", encoding="utf-8")
    real = media.probe

    def probe(path):
        if path.name == "odd.mp4":
            raise TypeError("something nobody thought of")
        return real(path)
    media.probe = probe
    try:
        clips, skipped = media.find_clips(folder)
    finally:
        media.probe = real
    assert [c.name for c in clips] == ["good.mp4"], clips
    assert len(skipped) == 3 and all(any(n in s for s in skipped) for n in ("odd.mp4", "empty.mp4", "text.mov")), skipped


def test_phones_do_not_fly():
    for name in ("DJI Mini4 Pro", "DJI Air 3", "FC3582", "DJI Mavic 3", "DJI Neo", "DJI Flip", "DJI Avata 2", "DJI FPV"):
        assert clip("a.mp4", name).is_drone, name
    for name in ("iPhone 13 mini", "iPad Air (5th generation)", "Galaxy Z Flip5", "HERO12 Black", "DJI Osmo Pocket 3",
                 "Osmo Action 4", "FCPX 10.7", "", "Lavf60.3.100"):
        assert not clip("a.mp4", name).is_drone, name


def test_what_a_file_says_about_the_clock():
    noon = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    tags = {"creation_time": "2026-03-01T12:00:00.000000Z"}
    f, begins = Path("MVI_0001.MP4"), noon.timestamp()
    for hours in (0, -8, 3, 5.5, 10, -9.5):
        # Dated when the recording ended, or (some cameras) when it began.
        for after in (0, 90.4):
            assert media._clock(f, tags, begins + hours * 3600 + after + 1.2, 90.4) == hours * 2, (hours, after)
    assert media._clock(f, tags, begins + 8 * 3600 + 700, 90) is None              # copied later: nothing to go by
    assert media._clock(f, tags, begins + 20 * 3600, 90) is None                   # (no time zone is that far)
    assert media._clock(f, {}, begins, 90) is None
    assert media._clock(f, {"creation_time": "nonsense"}, begins, 90) is None
    assert media._clock(f, {"creation_time": "1970-01-01T00:00:00Z"}, begins, 90) is None
    assert media._clock(f, tags | {"com.android.version": "14"}, begins + 7200, 90) is None       # phones know their zone
    assert media._clock(Path("DJI_20260301120000_0001_D.MP4"), tags, begins + 7200, 90) is None   # (its name says when)


def test_a_camera_set_to_another_time_zone():
    start = datetime(2026, 3, 1, 12, 0)

    def two(clocks):
        """Clips of two cameras, filmed in turns, ten minutes apart; the times one of them noted are 8 hours late."""
        a = [clip(f"DSC0{i}.MP4", at=start + timedelta(minutes=20 * i), clock=0) for i in range(4)]
        b = [clip(f"MVI_0{i}.MP4", at=start + timedelta(hours=8, minutes=20 * i + 10), clock=k) for i, k in enumerate(clocks)]
        return a, b

    def order(clips):
        return [c.name for c in sorted(clips, key=lambda c: (c.recorded, c.name))]
    a, b = two([-16] * 4)
    media.right_clocks(a + b)
    in_turns = [x.name for pair in zip(a, b) for x in pair]
    assert order(a + b) == in_turns, order(a + b)
    media.right_clocks(a + b)                                   # (asked again, nothing more changes)
    assert order(a + b) == in_turns and [c.moved for c in b] == [-16] * 4 and not any(c.moved for c in a)
    # One of them was copied later, so that nothing can be told from its file: the others tell.
    a, b = two([-16, None, -16, -16])
    media.right_clocks(a + b)
    assert order(a + b) == in_turns
    # Clips added one after the other: the first alone can't tell, the second makes it sure.
    a, b = two([-16, -16])
    media.right_clocks(a + b[:1])
    assert b[0].recorded == start + timedelta(hours=8, minutes=10)
    media.right_clocks(a + b)
    assert [c.recorded for c in b] == [start + timedelta(minutes=10), start + timedelta(minutes=30)]
    media.right_clocks(a + b[:1])                               # taken off the list again: what is known stays known
    assert b[0].recorded == start + timedelta(minutes=10)
    # Left as they are: an hour off (summer time can do that to a file), or only by chance a whole number.
    for clocks in ([-2] * 4, [2] * 4, [None] * 4, [-16, None, None, None], [-16, 5, None, None], [-16, -16, 0, 0, 0]):
        a, b = two(clocks)
        was = [c.recorded for c in a + b]
        media.right_clocks(a + b)
        assert [c.recorded for c in a + b] == was, clocks


def test_the_same_with_real_files():
    folder, noon = HOME / "cameras", datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    for i in range(2):
        for name, wrong in (("DSC0", 0), ("MVI_0", 8)):
            t = noon + timedelta(minutes=20 * i + (10 if wrong else 0))
            noted = t + timedelta(hours=wrong)
            f = make(f"{name}{i}.mp4", "-metadata", f"creation_time={noted:%Y-%m-%dT%H:%M:%S}.000000Z", where=folder)
            os.utime(f, (t.timestamp() + 4,) * 2)
    clips, skipped = media.find_clips(folder)
    assert [c.name for c in clips] == ["DSC00.mp4", "MVI_00.mp4", "DSC01.mp4", "MVI_01.mp4"], [(c.name, c.recorded, c.clock) for c in clips]
    assert clips[1].recorded == (noon + timedelta(minutes=10)).astimezone().replace(tzinfo=None)


def test_clips_of_whole_pictures():
    # Every picture is complete ("all-intra", ProRes): 60 a second used to become 60 stills a second.
    c = media.probe(make("whole.mp4", "-g", "1", rate="60", seconds=8, where=HOME / "whole"))
    st = stills.pull(c)
    apart = np.diff(st.times)
    assert 14 <= len(st.times) <= 19 and 0.44 < apart.min() and apart.max() < 0.56, (len(st.times), apart)
    assert len(list(st.files[0].parent.glob("*.jpg"))) == len(st.files)
    L = light.measure(c)
    assert np.allclose(L.times, st.times, atol=0.002), (L.times, st.times)
    # In ordinary footage every complete picture is taken, however far apart they are.
    for gop, n in (("6", 40), ("15", 16), ("30", 8)):
        t = stills.pull(media.probe(make(f"g{gop}.mp4", "-g", gop, seconds=8, where=HOME / "whole"))).times
        assert len(t) == n, (gop, len(t))


def test_files_damaged_by_a_power_cut():
    c = media.probe(make("cut.mp4", seconds=6))
    st = stills.pull(c)
    checks = technical.analyse(c, st)
    folder = paths.cache_dir() / c.key
    index, checked = folder / "stills" / "index.json", folder / "technical.json"
    made = st.files[0].stat().st_mtime_ns
    assert stills.pull(c) == st and st.files[0].stat().st_mtime_ns == made            # as it was: nothing is made again
    for damage in (index.read_text()[:60], "", "[]", "\x00" * 200, '{"version": 2}'):
        index.write_text(damage)
        again = stills.pull(c)
        assert again.times == st.times and all(f.stat().st_size for f in again.files), damage
        assert json.loads(index.read_text())["times"] == st.times
    st.files[3].write_bytes(b"")                                                      # an empty picture; one that is gone
    assert stills.pull(c).files[3].stat().st_size > 1000
    st.files[2].unlink()
    assert stills.pull(c).files[2].stat().st_size > 1000
    for damage in (checked.read_text()[:100], "", "\x00" * 50, '{"version": 1}'):
        checked.write_text(damage)
        assert technical.analyse(c, st) == checks, damage
        assert len(json.loads(checked.read_text())["checks"]) == len(checks)
    assert not list(folder.rglob("*.part"))


def _answer(self, model, images, text, timeout=300, schema=None, system=None):
    if schema is ai.SAME_SCHEMA:
        return {"message": {"content": json.dumps({"first": "a", "second": "b", "same": False})}}
    return {"message": {"content": json.dumps({"interest": 8, "description": "a made-up picture", "problems": []})}}


def test_one_clip_that_can_not_be_read():
    files = [make(f"n{i}.mp4", seconds=8, where=HOME / "one") for i in range(4)]
    clips = [media.probe(f) for f in files]
    files[1].unlink()                                       # gone since it was put on the list
    files[2].write_bytes(files[2].read_bytes()[:3000])      # damaged
    real = ai.OllamaServer.start, ai.OllamaServer.chat, ai.OllamaServer.installed
    ai.OllamaServer.start, ai.OllamaServer.chat = lambda self: None, _answer
    ai.OllamaServer.installed = lambda self: {"made-up"}
    said = []
    try:
        s = pipeline.Settings(model="made-up")
        a = pipeline.analyse_clips(clips, s, say=said.append)
        assert [c.name for c in a.clips] == ["n0.mp4", "n3.mp4"] and a.unread == ["n1.mp4", "n2.mp4"], (a.clips, a.unread)
        assert len(a.results) == 2 and {m.clip.name for m in a.moments} == {"n0.mp4", "n3.mp4"}
        assert any("n1.mp4, n2.mp4 can't be read, so they are left out" in t for t in said), said
        assert pipeline.repick(a, (2.0, 4.0)).unread == a.unread
        # None of them: a plain word on why.
        for bad, word in (([clips[1]], "Is the disk they are on connected?"), ([clips[1], clips[2]], "None of the clips can be read")):
            try:
                pipeline.analyse_clips(bad, s, say=said.append)
            except ValueError as ex:
                assert word in str(ex), ex
            else:
                raise AssertionError("no clip could be read, and yet it went on")
        # No room for the stills: it doesn't go on through all the other clips.
        room, tried = shutil.disk_usage, []
        usage, pull = type(room(HOME)), stills.pull
        shutil.disk_usage = lambda p: usage(10 ** 9, 10 ** 9, 0)
        stills.pull = lambda c, **k: (tried.append(c.name), pull(c, **k))[1]
        try:
            pipeline.analyse_clips([clips[1], clips[2], clips[0]], s, say=said.append)
        except stills.NoRoom as ex:
            assert "no room left on the disk" in str(ex) and tried == ["n0.mp4", "n1.mp4"], (ex, tried)
        else:
            raise AssertionError("the disk is full, and yet it went on")
        finally:
            shutil.disk_usage, stills.pull = room, pull
    finally:
        ai.OllamaServer.start, ai.OllamaServer.chat, ai.OllamaServer.installed = real


def test_the_ai_is_started_once():
    started = []

    class Engine:
        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, *a):
            pass

    def popen(*a, **k):
        time.sleep(0.3)                          # (long enough for the other one to ask as well)
        started.append(1)
        return Engine()
    server = ai.OllamaServer(port=1)
    server.running = lambda: bool(started)
    real = ai.subprocess.Popen, ai.win.ends_with_us
    ai.subprocess.Popen, ai.win.ends_with_us = popen, lambda p: None
    try:
        asking = [threading.Thread(target=server.start) for _ in range(4)]
        for t in asking:
            t.start()
        for t in asking:
            t.join(10)
    finally:
        ai.subprocess.Popen, ai.win.ends_with_us = real
    assert len(started) == 1 and isinstance(server.proc, Engine), started


def test_the_ai_goes_away_in_the_middle():
    todo, asked = [], Counter()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            what = todo.pop(0) if todo else "answer"
            asked[what] += 1
            if what == "gone":
                self.connection.close()
                return
            body = json.dumps({"message": {"content": "{}"}} if what == "answer" else {"error": "the model stopped"}).encode()
            self.send_response({"answer": 200, "stopped": 500, "refused": 400}[what])
            self.send_header("Content-Length", str(len(body) + (50 if what == "half" else 0)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    web = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    server = ai.OllamaServer(port=web.server_port)
    starts = []
    server.start = lambda: starts.append(1)
    server.proc = object()                       # (one that Reelcut started)

    def chat():
        return server.chat("m", [], "?")
    for first, again in (("gone", 1), ("stopped", 0)):          # asked once more, and it answers
        todo[:], starts[:] = [first], []
        assert chat() == {"message": {"content": "{}"}} and len(starts) == again, (first, starts)
    for first in (["gone", "gone"], ["stopped", "stopped"], ["refused"]):
        todo[:] = first
        try:
            chat()
        except ai.AIError as ex:
            assert ("stopped answering" if first[0] == "gone" else "refused the request") in str(ex), ex
            assert "WinError" not in str(ex) and "urlopen" not in str(ex)
        else:
            raise AssertionError(first)
        assert not todo
    server.proc, starts[:], todo[:] = None, [], ["gone"]         # stopped by Reelcut itself: it isn't started again
    try:
        chat()
    except ai.AIError:
        assert not starts
    else:
        raise AssertionError("it was asked again")
    web.shutdown()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for t in tests:
            t()
            print("ok ", t.__name__)
    finally:
        shutil.rmtree(HOME, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
