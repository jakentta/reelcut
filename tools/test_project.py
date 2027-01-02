"""Tests for saving an edit next to its video and reopening it, with made-up shots (no clips, no AI).

    python tools/test_project.py
"""
import json
import sys
import tempfile
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import edit, paths, project, render, sound, styles  # noqa: E402
from reelcut.titles import Titles  # noqa: E402
from test_edit import DISSOLVES, clip, made_up_beats, make, shot  # noqa: E402


def state(e: edit.Edit) -> list:
    return [(s.clip.key, s.kind, round(s.start, 3), round(s.end, 3), s.enabled, s.locked, s.exposure) for s in e.shots]


def save_and_load(e: edit.Edit, folder: Path, music=Path("song.mp3")) -> project.Saved:
    clips = list({s.clip.key: s.clip for s in e.shots}.values())
    video = folder / "Reelcut 2026-12-10 10-00.mp4"
    shots = [render.Shot(s.clip, s.start, s.end, *s.correction(e.even_light)) for s in e.active()]
    data = project.snapshot(e, clips, "lone trees", music, (3840, 2160), "hevc", "hdr", video, shots)
    project.save(data, project.edit_file(video))
    video.write_bytes(b"")
    return project.load(video)                  # found from the video, as when it is dropped


def found_all(saved: project.Saved) -> dict:
    return {i: Path(p) for i, p in enumerate(saved.clips)}


def test_round_trip_puts_everything_back():
    e = make(6)
    e.length_mode, e.target = "target", 40
    edit.fit(e)
    act = e.active()
    act[0].user = False                          # left out by hand
    act[1].start, act[1].end, act[1].locked = act[1].start + 0.5, act[1].end - 0.5, True   # trimmed
    act[2].exposure = -0.4                       # darkened by hand
    e.shots.reverse()
    e.order = "custom"                           # dragged into an order of my own
    edit.fit(e)
    before, total = state(e), e.total()
    with tempfile.TemporaryDirectory() as d:
        saved = save_and_load(e, Path(d))
    assert saved.interests == "lone trees" and saved.style == DISSOLVES and saved.target == 40
    assert saved.music == "song.mp3" and saved.size == (3840, 2160) and len(saved.video_shots) == len(e.active())
    base = make(6)
    again, kept = project.restore(base, [s.clip for s in base.shots], saved, found_all(saved))
    assert kept == 0
    assert state(again) == before and abs(again.total() - total) < 1e-6
    assert saved.steady is True and again.steady is True          # shots that shake were steadied
    assert saved.hold_exposure is True and again.hold_exposure is True   # and the exposure held
    edit.fit(again)                              # and changing nothing changes nothing
    assert state(again) == before


def test_steadying_off_is_kept_and_older_edits_had_none():
    import json
    e = make(4)
    e.steady = False
    e.hold_exposure = False
    with tempfile.TemporaryDirectory() as d:
        saved = save_and_load(e, Path(d))
        assert saved.steady is False and saved.hold_exposure is False
        e.hold_exposure = True
        f = save_and_load(e, Path(d)).path
        data = json.loads(f.read_text(encoding="utf-8"))
        assert data["hold_exposure"] is True
        del data["steady"], data["hold_exposure"]  # saved before steadying and holding existed
        f.write_text(json.dumps(data), encoding="utf-8")
        old = project.load(f)
        assert old.steady is False and old.hold_exposure is False   # those videos had neither: reopen them so


def test_tall_video_windows_and_text_are_kept():
    from reelcut import titles
    e = make(4)
    act = e.active()
    act[1].window_at = 0.2                        # this shot's window moved by hand
    clips = list({s.clip.key: s.clip for s in e.shots}.values())
    with tempfile.TemporaryDirectory() as d:
        video = Path(d) / "Reelcut 2026-12-11 10-00.mp4"
        shots = [render.Shot(s.clip, s.start, s.end, at=s.window_at if s.window_at is not None else 0.7)
                 for s in act]
        t = titles.Titles("Summer", "from above", "The end")
        data = project.snapshot(e, clips, "", None, (1080, 1920), "h264", "normal", video, shots, titles=t)
        project.save(data, project.edit_file(video))
        assert [v.get("at") for v in data["video_shots"]] == [0.7, 0.2, 0.7, 0.7]
        saved = project.load(project.edit_file(video))
        assert saved.size == (1080, 1920) and saved.titles == t
        base = make(4)
        again, _ = project.restore(base, [s.clip for s in base.shots], saved, found_all(saved))
        assert [s.window_at for s in again.active()] == [None, 0.2, None, None]
        # Videos made before: wide, no text, every window Reelcut's.
        del data["titles"]
        for x in data["shots"]:
            x.pop("window_at", None)
        project.edit_file(video).write_text(json.dumps(data), encoding="utf-8")
        old = project.load(project.edit_file(video))
        assert old.titles == titles.Titles() and not old.titles
        again, _ = project.restore(make(4), [s.clip for s in base.shots], old, found_all(old))
        assert all(s.window_at is None for s in again.shots)


def test_the_colour_look_is_kept_and_older_edits_had_none():
    from reelcut.looks import Grade
    e = make(4)
    e.grade = Grade.of(("cinematic", 0.6), "warm", contrast=0.2, exposure=-0.3, grain=0.3)
    e.active()[1].warmth = -0.35                   # one shot made cooler
    e.active()[2].blacks = -0.4                    # ... and one with its blacks drawn down
    e.active()[0].steadied, e.active()[3].steadied = 0.08, 0.0         # one steadied by hand, one left as filmed
    with tempfile.TemporaryDirectory() as d:
        saved = save_and_load(e, Path(d))
        assert saved.grade == e.grade and [v.get("warmth") for v in saved.video_shots] == [None, None, None, None]
        again, _ = project.restore(make(4), [s.clip for s in e.shots], saved, found_all(saved))
        assert again.grade == e.grade and [s.warmth for s in again.active()] == [0.0, -0.35, 0.0, 0.0]
        assert [s.blacks for s in again.active()] == [0.0, 0.0, -0.4, 0.0]
        assert [s.steadied for s in again.active()] == [0.08, None, None, 0.0]
        data = json.loads(saved.path.read_text(encoding="utf-8"))
        data["look"] = {"look": "cinematic", "strength": 0.6, "tint": 0.1}       # saved when there was one look at a time
        saved.path.write_text(json.dumps(data), encoding="utf-8")
        assert project.load(saved.path).grade == Grade.of(("cinematic", 0.6), tint=0.1)
        del data["look"]                           # saved before looks existed
        saved.path.write_text(json.dumps(data), encoding="utf-8")
        assert project.load(saved.path).grade == Grade()
        e.grade = Grade()
        assert "look" not in json.loads(save_and_load(e, Path(d)).path.read_text(encoding="utf-8"))


def test_flat_clips_keep_their_conversion():
    e = make(3)
    c = e.active()[1].clip
    c.log, c.conversion, c.conversion_name = "D-Log M", "0123456789abcdef.cube", "DJI to Rec709"
    with tempfile.TemporaryDirectory() as d:
        saved = save_and_load(e, Path(d))
        i = saved.clips.index(str(c.path))
        assert saved.converted == {i: ("0123456789abcdef.cube", "DJI to Rec709")}
        c.conversion = ""
        assert save_and_load(e, Path(d)).converted == {}


def test_cuts_on_the_beat_are_kept_and_older_edits_had_none():
    e = make(6, styles.PRESETS["balanced"])
    e.beats = made_up_beats()
    edit.fit(e)
    clips = list({s.clip.key: s.clip for s in e.shots}.values())
    with tempfile.TemporaryDirectory() as d:
        video = Path(d) / "Reelcut 2026-12-10 10-00.mp4"
        shots = [render.Shot(s.clip, s.start, s.end) for s in e.active()]
        data = project.snapshot(e, clips, "", Path("song.mp3"), (1920, 1080), "hevc", "normal", video, shots,
                                beat_offset=40, bar_shift=5)
        f = project.save(data, project.edit_file(video))
        saved = project.load(f)
        assert (saved.on_beat, saved.beat_offset, saved.bar_shift) == (True, 40, 1)
        assert saved.style.cut_on == "beat"
        again, kept = project.restore(e, clips, saved, found_all(saved))
        assert again.on_beat and kept == 0
        for key in ("on_beat", "beat_offset", "bar_shift", "tempo"):
            del data[key]                        # saved before cutting on the beat existed
        del data["style"]["cut_on"]
        project.save(data, f)
        old = project.load(f)
        assert (old.on_beat, old.beat_offset, old.bar_shift) == (False, 0, 0) and old.style.cut_on == "beat"


def test_speeds_are_kept_and_older_edits_had_none():
    from test_speed import motion
    e = make(6)
    e.motions = {s.clip.key: motion(90, across=0.4 if i % 2 else 0.0, forward=0.0 if i % 2 else 0.02)
                 for i, s in enumerate(x for x in e.shots if x.kind == "pick")}
    e.beat_speed, e.speed_up = False, True
    a = e.active()
    a[0].speed_set = 2.0                         # set by hand
    edit.fit(e)
    a[1].start, a[1].end, a[1].locked = a[1].start, a[1].end - 0.4, True    # slowed by Reelcut, then trimmed
    edit.fit(e)
    assert a[1].speed == 0.5 and a[0].speed == 2.0 and any(s.speed == 3.0 for s in a)
    before, speeds = state(e), [s.speed for s in e.shots]
    clips = list({s.clip.key: s.clip for s in e.shots}.values())
    with tempfile.TemporaryDirectory() as d:
        video = Path(d) / "Reelcut 2026-12-10 10-00.mp4"
        shots = [render.Shot(s.clip, s.start, s.end, speed=s.speed) for s in e.active()]
        data = project.snapshot(e, clips, "", None, (3840, 2160), "hevc", "hdr", video, shots)
        f = project.save(data, project.edit_file(video))
        saved = project.load(f)
        assert (saved.slow_motion, saved.speed_up, saved.beat_speed, saved.slow_high_rate) == (True, True, False, True)
        assert saved.slow_speech is False
        assert sorted(v.get("speed", 1) for v in saved.video_shots) == sorted(s.speed for s in e.active())
        base = make(6)
        again, kept = project.restore(base, [s.clip for s in base.shots], saved, found_all(saved))
        assert (again.slow_motion, again.speed_up, again.beat_speed, again.slow_high_rate) == (True, True, False, True)
        again.motions = {s.clip.key: e.motions[s.clip.key] for s in again.shots if s.clip.key in e.motions}
        edit.fit(again)
        assert state(again) == before and [s.speed for s in again.shots] == speeds
        assert [s.speed_set for s in again.shots] == [s.speed_set for s in e.shots]
        del data["slow_speech"]                  # version 0.11.2 slowed the shots with speech in them too
        project.save(data, f)
        assert project.load(f).slow_speech and project.restore(make(6), [s.clip for s in base.shots], project.load(f),
                                                               found_all(saved))[0].slow_speech
        for key in ("slow_motion", "speed_up", "beat_speed", "slow_high_rate"):
            del data[key]                        # saved before speed existed
        project.save(data, f)
        old = project.load(f)
        assert (old.slow_motion, old.speed_up, old.beat_speed, old.slow_high_rate) == (False, False, False, False)
        assert old.slow_speech is False


def test_the_sound_of_a_shot_is_kept_and_older_edits_had_none():
    e = make(6)
    for i, s in enumerate(e.shots):
        e.shots[i].clip = replace(s.clip, audio=True)
    e.clip_sound = "speech"
    edit.fit(e)
    a = e.active()
    a[0].sound, a[1].volume, a[2].sound, a[2].volume, a[3].volume = "all", 2.4, "speech", 0.35, 0.0
    a[4].speed_set = 0.5
    edit.fit(e)
    want = [(s.sound, s.volume) for s in e.shots]
    clips = list({s.clip.key: s.clip for s in e.shots}.values())
    with tempfile.TemporaryDirectory() as d:
        video = Path(d) / "Reelcut 2026-12-26 10-00.mp4"
        shots = [render.Shot(s.clip, s.start, s.end, speed=s.speed, own_speed=s.speed_set is not None, sound=s.sound,
                             volume=s.volume) for s in e.active()]
        data = project.snapshot(e, clips, "", None, (3840, 2160), "hevc", "hdr", video, shots, clip_sound="speech")
        f = project.save(data, project.edit_file(video))
        saved = project.load(f)
        assert saved.clip_sound == "speech" and not saved.quiet_speeds

        def again() -> edit.Edit:
            base = make(6)
            return project.restore(base, [s.clip for s in base.shots], project.load(f), found_all(saved))[0]
        assert [(s.sound, s.volume) for s in again().shots] == want
        assert [(v.get("sound"), v.get("volume"), v.get("own_speed")) for v in saved.video_shots][:5] == [
            ("all", None, None), (None, 2.4, None), ("speech", 0.35, None), (None, 0.0, None), (None, None, True)]
        assert project.about(f)["by_hand"] == 5 == sum(edit.touched(s) for s in e.shots)
        # Nothing that can't be: a hand-edited file, or a later version's
        used = [s for s in data["shots"] if s.get("sound") or s.get("volume") is not None]
        used[0]["sound"], used[1]["volume"], used[2]["volume"] = "loud", 99, -1
        project.save(data, f)
        got = again().active()
        assert (got[0].sound, got[1].volume, got[2].volume) == (None, sound.LOUDEST, 0.0)
        # Version 0.23 and older: no sound of its own for a shot, and none was heard at a speed set by hand
        for s in data["shots"]:
            s.pop("sound", None), s.pop("volume", None)
        del data["sound_at_any_speed"]
        project.save(data, f)
        assert project.load(f).quiet_speeds and all((s.sound, s.volume) == (None, None) for s in again().shots)


def test_changed_moments_are_kept_as_in_the_video():
    e = make(6)
    e.length_mode, e.target = "target", 40
    edit.fit(e)
    with tempfile.TemporaryDirectory() as d:
        saved = save_and_load(e, Path(d))
    used = [(s.clip.key, s.start, s.end) for s in e.active()]
    # The AI's moments are different now: shifted by 3 s in some clips, gone from others.
    base = edit.Edit([shot(clip(i), 23, 29, 6.0) if i % 2 else shot(clip(i), 70, 76, 6.0) for i in range(6)],
                     style=DISSOLVES)
    clips = [s.clip for s in base.shots]
    again, kept = project.restore(base, clips, saved, found_all(saved))
    again.length_mode, again.target = "target", 40
    assert kept == len(used)
    assert [(s.clip.key, s.start, s.end) for s in again.active()] == used
    assert all(s.locked and s.user is True and s.note == project.KEPT_NOTE for s in again.active())
    assert all(not s.enabled for s in again.shots if s.note != project.KEPT_NOTE)   # new moments: offered only
    edit.fit(again)                              # the video's shots stay exactly as they were
    assert [(s.clip.key, s.start, s.end) for s in again.active()] == used and abs(again.total() - 40) < 0.01


def test_the_open_edit_saved_by_itself():
    """The edit open in the window, saved without a video: what the first page says about it."""
    e = make(6)
    e.length_mode, e.target = "target", 40
    edit.fit(e)
    e.active()[0].user = False
    edit.fit(e)
    clips = list({s.clip.key: s.clip for s in e.shots}.values())
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "open-edit.reelcut"
        assert project.about(f) is None                                    # none yet
        project.save(project.snapshot(e, clips, "lone trees", None, (3840, 2160), "hevc", "hdr", Path(""), []), f)
        got = project.about(f)
        assert (got["clips"], got["shots"], got["video"]) == (len(clips), len(e.active()), ""), got
        assert abs(got["length"] - e.total()) < 0.02, (got["length"], e.total())
        saved = project.load(f)
        base = make(6)
        again, kept = project.restore(base, [s.clip for s in base.shots], saved, found_all(saved))
        assert kept == 0 and state(again) == state(e)
        # The AI's moments have changed since: kept, with words that fit an edit no video was made of.
        moved = make(6)
        for s in moved.shots:
            s.pick_start, s.pick_end = s.pick_start + 1.5, s.pick_end + 1.5
        again, kept = project.restore(moved, [s.clip for s in moved.shots], saved, found_all(saved))
        assert kept == len(e.active()) and all(s.note == project.LEFT_NOTE for s in again.active())
        # Slow motion shows less of the clip in the same time; the length is the video's.
        e.active()[0].speed_set = 0.5
        edit.fit(e)
        project.save(project.snapshot(e, clips, "x", None, (3840, 2160), "hevc", "hdr", Path(""), []), f)
        assert abs(project.about(f)["length"] - e.total()) < 0.02
        # What there is to lose: the clips it is made of, what was looked for, and how much was changed by hand.
        got = project.about(f)
        assert got["paths"] == [str(c.path) for c in clips] and got["interests"] == "x"
        assert (got["by_hand"], got["own"], got["pinned"]) == (2, [], False), got        # (one left out, one slowed down)
        for change in ("exposure", "warmth", "blacks", "window_at"):
            s = next(s for s in e.active() if not edit.touched(s))
            setattr(s, change, 0.3)
        next(s for s in e.active() if not edit.touched(s)).locked = True
        project.save(project.snapshot(e, clips, "x", None, (3840, 2160), "hevc", "hdr", Path(""), []), f)
        assert project.about(f)["by_hand"] == sum(edit.touched(s) for s in e.shots) == 7
        e.order, e.pinned = "custom", True
        e.grade = replace(e.grade, warmth=0.2)
        project.save(project.snapshot(e, clips, "x", None, (3840, 2160), "hevc", "hdr", Path(""), [],
                                      titles=Titles("A day out")), f)
        got = project.about(f)
        assert got["own"] == ["the order of the shots", "the title", "the colours"] and got["pinned"] is True, got
        for broken in ("", "{", "[]", '{"reelcut_edit": 99}', '{"reelcut_edit": 1, "shots": 3}'):
            f.write_text(broken, encoding="utf-8")
            assert project.about(f) is None, broken


def test_the_edits_one_was_in_before():
    """When another edit is begun, the one before isn't lost, if there was any work in it."""
    real = project.paths.data_dir
    with tempfile.TemporaryDirectory() as d:
        project.paths.data_dir = lambda: Path(d)
        try:
            def one(n, work=None, minute=0, by_hand=True):
                e = make(n)
                edit.fit(e)
                e.active()[0].user = True if by_hand else None
                clips = list({s.clip.key: s.clip for s in e.shots}.values())
                data = project.snapshot(e, clips, "x", None, (3840, 2160), "hevc", "hdr", Path(""), [])
                return {**data, "saved": f"2026-12-26T14:{minute:02}:00", **({"work": work} if work else {})}

            def names():
                return [(a["work"], a["shots"]) for a in project.earlier()]

            def last():
                return project.about(project.open_edit_file())["work"]
            assert project.earlier() == []
            project.keep_open(one(4, "1", by_hand=False))
            project.keep_open(one(5, "2", 2))                       # nothing was changed in the first one
            assert (last(), names()) == ("2", [])
            project.keep_open(one(5, "2", 3))                       # the same edit once more
            assert (last(), names()) == ("2", [])
            project.keep_open(one(6, "3", 4))
            assert (last(), names()) == ("3", [("2", 5)])
            project.keep_open(one(5, "2", 5))                       # back to the one before, with Undo: it is there once
            assert (last(), names()) == ("2", [("3", 6)])
            project.keep_open(one(4, "4", 6))
            assert (last(), names()) == ("4", [("2", 5), ("3", 6)])
            assert project.take_back(project.earlier()[1]["file"]) == project.open_edit_file()
            assert (last(), names()) == ("3", [("4", 4), ("2", 5)])
            # One saved by an older Reelcut has no name: it goes by the time it was saved then.
            project.save(one(6, minute=7), project.open_edit_file())
            old = "2026-12-26 14-07-00"
            assert last() == project.load(project.open_edit_file()).work == old
            project.keep_open(one(6, old, 8))
            assert (last(), names()) == (old, [("4", 4), ("2", 5)])
            project.keep_open(one(5, "5", 9))
            assert (last(), names()) == ("5", [(old, 6), ("4", 4), ("2", 5)])
            assert project.earlier()[0]["file"].name == f"{old}.reelcut"
            # A damaged one is left out, and there are never more than a few dozen: the oldest go.
            (project.earlier_dir() / "broken.reelcut").write_text("{", encoding="utf-8")
            for i in range(10, 10 + project.EARLIER):
                project.keep_open(one(4, str(i), i))
            assert last() == str(9 + project.EARLIER) and len(names()) == project.EARLIER
            assert names()[0] == (str(8 + project.EARLIER), 4) and names()[-1] == ("5", 5), names()
            # Its title or colours are the user's own as well; the title helps to tell which one it is.
            project.save({**one(4, "8", by_hand=False), "titles": {"title": " Kesä "}}, project.open_edit_file())
            got = project.about(project.open_edit_file())
            assert got["changed"] and got["own"] == ["the title"] and got["title"] == "Kesä" and not got["by_hand"]
            # A name can't lead out of the folder.
            project.save(one(4, "../../7"), project.open_edit_file())
            assert last() == "7"
        finally:
            project.paths.data_dir = real
    assert project.folder_name(["D:/Flights/2026-09-12/a.mp4", "D:/Flights/2026-09-12/b.mp4", "E:/c.mp4"]) == "2026-09-12"
    assert project.folder_name(["D:/Flights/2026-12-10/DJI_001/a.mp4"]) == "2026-12-10"
    assert project.folder_name(["D:/Flights/20260912/a.mp4"]) == "20260912"              # (a date, not a camera's folder)
    assert project.folder_name(["E:/DCIM/100GOPRO/a.mp4"]) == project.folder_name(["E:/a.mp4"]) == str(Path("E:/"))


def test_a_reopened_edit_keeps_its_order():
    # Since it was saved, Reelcut has learnt better when some of the clips were filmed, or scores them differently:
    # sorted anew, the shots would change places. They don't, until one asks for it.
    for order in ("time", "buildup"):
        e = make(6)
        e.order = order
        edit.fit(e)
        with tempfile.TemporaryDirectory() as d:
            saved = save_and_load(e, Path(d))
        for changed in (False, True):
            base = make(6)
            if changed:
                for s in base.shots[:3]:
                    s.clip.recorded += timedelta(hours=8)
                    s.score += 5
            again, kept = project.restore(base, [s.clip for s in base.shots], saved, found_all(saved))
            assert state(again) == state(e) and kept == 0, (order, changed)
            assert again.order == ("custom" if changed else order)
            again.order = order                      # (asked for)
            edit.fit(again)
            assert ([s.clip.key for s in again.active()] == [s.clip.key for s in e.active()]) != changed


def test_missing_clip_and_moved_folder():
    with tempfile.TemporaryDirectory() as d:
        new = Path(d) / "moved"
        (new / "Output").mkdir(parents=True)
        (new / "DJI_0001.MP4").write_bytes(b"")
        data = {"reelcut_edit": 1, "clips": [r"Z:\old place\DJI_0001.MP4", r"Z:\old place\DJI_0002.MP4"],
                "style": DISSOLVES.to_dict(), "shots": []}
        f = new / "Output" / "Reelcut 2026-12-10 10-00.reelcut"
        f.write_text(json.dumps(data), encoding="utf-8")
        # Their old drive is a network drive that is off: it takes 20 seconds to say so, and is asked only once.
        asked, real = [], (Path.is_dir, Path.is_file)

        def slow(answer):
            def ask(self, *a, **k):
                if self.drive == "Z:":
                    asked.append(self)
                    return False
                return answer(self, *a, **k)
            return ask
        Path.is_dir, Path.is_file = map(slow, real)
        try:
            found, missing = project.find_clips(project.load(f))
        finally:
            Path.is_dir, Path.is_file = real
        assert found == {0: new / "DJI_0001.MP4"} and missing == ["DJI_0002.MP4"] and asked == [Path("Z:\\")], asked
        there = paths.There()
        assert there(f) and not there(new / "DJI_0002.MP4") and not there(new / "gone" / "DJI_0001.MP4") and not there(new)


def test_what_is_not_an_edit():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        video = d / "holiday.mp4"
        video.write_bytes(b"")
        cases = {d / "bad.reelcut": "not json", d / "other.reelcut": json.dumps({"hello": 1}),
                 d / "newer.reelcut": json.dumps({"reelcut_edit": 99}),
                 d / "broken.reelcut": json.dumps({"reelcut_edit": 1, "clips": []})}
        for f, text in cases.items():
            f.write_text(text, encoding="utf-8")
        words = {video: "no saved edit next to", d / "bad.reelcut": "can't be read",
                 d / "other.reelcut": "not an edit", d / "newer.reelcut": "newer Reelcut",
                 d / "broken.reelcut": "damaged", d / "gone.reelcut": "wasn't found"}
        for f, expect in words.items():
            try:
                project.load(f)
            except project.NotAnEdit as ex:
                assert expect in str(ex), (f.name, str(ex))
            else:
                raise AssertionError(f"{f.name} opened")
        assert project.find_edit(video) is None
        (d / "holiday.reelcut").write_text("{}", encoding="utf-8")
        assert project.find_edit(video) == d / "holiday.reelcut"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
