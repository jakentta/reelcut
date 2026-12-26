"""Tests for fitting the edit to a length or a song, with made-up shots (no clips, no AI).

    python tools/test_edit.py
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import beats, camera, edit, styles, views  # noqa: E402
from reelcut.media import Clip  # noqa: E402


def clip(n: int, duration: float = 90.0, transfer: str = "arib-std-b67") -> Clip:
    return Clip(path=Path(f"DJI_{n:04d}.MP4"), duration=duration, width=3840, height=2160, fps=59.94,
                codec="hevc", pix_fmt="yuv420p10le", bit_depth=10, transfer=transfer, primaries="bt2020",
                matrix="bt2020nc", camera="DJI Mini4 Pro", recorded=datetime(2026, 9, 12, 14, n), size=1, mtime_ns=1)


def shot(c: Clip, start: float, end: float, score: float, kind: str = "pick", good=None) -> edit.EditShot:
    times = np.arange(0, c.duration, 0.5)
    scores = np.full(len(times), 3.0)
    lo, hi = good or (start, end)
    scores[(times >= lo) & (times < hi)] = score
    s = edit.EditShot(c, start, end, score, "test", [], [], Path("x.jpg"), kind, times, scores)
    s.auto = kind == "pick"
    return s


def made_up_beats(bpm=120.0, seconds=200.0, first=1, drop=64.25) -> beats.Beats:
    """Beats without a song: even, a bar starting on the second beat, loud after `drop`."""
    times = np.arange(0.25, seconds, 60 / bpm)
    energy = np.where(times >= drop, 0.9, 0.3)
    return beats.Beats(times, first, bpm, energy, drop, seconds)


DISSOLVES = styles.Style(4.0, 8.0, (("fade", 1),), 1.0)     # 1-second dissolves throughout


def make(n_picks: int = 10, style: styles.Style = DISSOLVES) -> edit.Edit:
    shots = []
    for i in range(n_picks):
        c = clip(i)
        shots.append(shot(c, 20, 26, 6 + i * 0.2, good=(10, 40)))
        shots.append(shot(c, 60, 66, 5.0, "extra", good=(58, 75)))
    return edit.Edit(shots, style=style)


def test_all_picks_keeps_pick_lengths():
    e = make()
    edit.fit(e)
    assert len(e.active()) == 10 and all(s.kind == "pick" for s in e.active())
    assert abs(e.total() - (10 * 6 - 9 * 1.0)) < 1e-6


def test_exact_target_length_drops_weakest_picks():
    e = make()
    e.length_mode, e.target = "target", 30
    edit.fit(e)
    assert abs(e.total() - 30) < 0.01, e.total()
    used = e.active()
    assert all(s.kind == "pick" for s in used)
    weakest_used = min(s.score for s in used)
    assert all(s.score < weakest_used for s in e.shots if s.kind == "pick" and not s.enabled)
    lo, hi = 4.0, 8.0
    assert all(lo - 1e-6 <= s.length <= hi + 1e-6 for s in used)


def test_song_longer_than_picks_lengthens_then_adds_footage():
    e = make()
    e.length_mode, e.music_length = "song", 95.0
    edit.fit(e)
    assert abs(e.total() - 95.0) < 0.01, e.total()
    assert e.shortfall == 0
    assert any(s.kind == "extra" for s in e.active())
    # Picks grew into the good footage around them, not into the poor footage.
    for s in e.active():
        if s.kind == "pick":
            assert 10 - 1e-6 <= s.start and s.end <= 40 + 1e-6, (s.start, s.end)


def test_not_enough_footage_is_reported():
    e = make(2)
    e.length_mode, e.target = "target", 300
    edit.fit(e)
    assert e.shortfall > 200
    assert all(s.length <= 8.0 + 1e-6 for s in e.active())


def test_hand_choices_are_kept():
    e = make()
    weakest = min((s for s in e.shots if s.kind == "pick"), key=lambda s: s.score)
    weakest.user = True                       # ticked by hand: stays in
    best = max((s for s in e.shots if s.kind == "pick"), key=lambda s: s.score)
    best.user = False                         # unticked by hand: stays out
    trimmed = e.shots[4]
    trimmed.start, trimmed.end, trimmed.locked, trimmed.user = 21.0, 23.5, True, True
    e.length_mode, e.target = "target", 30
    edit.fit(e)
    assert weakest.enabled and not best.enabled and trimmed.enabled
    assert (trimmed.start, trimmed.end) == (21.0, 23.5)
    assert abs(e.total() - 30) < 0.01


def test_shots_from_one_clip_never_overlap():
    c = clip(1, 60)
    shots = [shot(c, 10, 16, 8, good=(0, 60)), shot(c, 20, 26, 7.5, good=(0, 60)), shot(c, 30, 36, 7, good=(0, 60))]
    e = edit.Edit(shots, style=DISSOLVES, length_mode="target", target=40)
    edit.fit(e)
    act = sorted(e.active(), key=lambda s: s.start)
    for a, b in zip(act, act[1:]):
        assert a.end + edit.GAP - 1e-6 <= b.start, (a.start, a.end, b.start, b.end)


def test_hdr_only_fills_with_hdr_footage():
    e = make()
    for i in range(1, len(e.shots), 4):   # every other clip's extra footage is in normal colour
        e.shots[i].clip = clip(i // 2, transfer="bt709")
    e.length_mode, e.target, e.hdr_only = "target", 80, True
    edit.fit(e)
    assert all(s.clip.colour == "hlg" for s in e.active())
    assert abs(e.total() - 80) < 0.01
    normal = e.shots[1]
    normal.user = True                # ticked by hand: goes in even so
    edit.fit(e)
    assert normal.enabled and abs(e.total() - 80) < 0.01


def test_picks_length_is_known_before_choosing_it():
    e = make()
    e.shots[0].user = False                   # one pick unticked by hand
    e.shots[1].user = True                    # one extra stretch ticked by hand
    e.length_mode, e.target = "target", 150
    edit.fit(e)
    expected = edit.picks_length(e)           # worked out while another length is chosen
    e.length_mode = "picks"
    edit.fit(e)
    assert abs(e.total() - expected) < 1e-6, (e.total(), expected)


def test_any_length_to_the_second():
    for target in (47, 61, 107, 133):
        e = make()
        e.length_mode, e.target = "target", target
        edit.fit(e)
        assert abs(e.total() - target) < 0.06, (target, e.total())


def test_build_up_puts_the_best_shot_last():
    e = make()
    e.order = "buildup"
    edit.fit(e)
    scores = [s.score for s in e.active()]
    assert scores == sorted(scores) and scores[-1] == max(s.score for s in e.shots if s.kind == "pick")




def test_mixed_cuts_and_transitions_still_hit_the_length():
    for key, preset in styles.PRESETS.items():
        for target in (45, 90, 133):
            e = make(40, preset)
            e.length_mode, e.target = "target", target
            edit.fit(e)
            joins = e.joins()
            assert len(joins) == len(e.active()) - 1
            assert abs(e.total() - target) < 0.06, (key, target, e.total())
            # The shots' start times agree with the joins: each overlap is its own transition's.
            st = e.starts()
            for i, j in enumerate(joins):
                assert abs(st[i + 1] - (st[i] + e.active()[i].length - j.duration)) < 1e-6
            lo, hi = preset.lengths
            assert all(lo - 1e-6 <= s.length <= hi + 1e-6 for s in e.active()), key


def test_preset_joins():
    def kinds(key, n=40):
        return [j.xfade for j in styles.PRESETS[key].joins(n)]
    assert set(kinds("quick")) == {None}                              # hard cuts only
    assert set(kinds("calm")) == {"fade"}                             # dissolves only
    assert {None, "fade"} == set(kinds("balanced"))                   # both
    up = kinds("upbeat")
    assert up.count(None) > len(up) / 2                               # mostly cuts...
    assert {"wipeleft", "wiperight", "zoomin"} <= set(up)            # ...some wipes (both ways) and zooms
    assert kinds("upbeat") == up                                      # the same every time
    assert all(a != b for a, b in zip(up, up[1:]) if a)               # no transition twice in a row
    assert styles.PRESETS["calm"].joins(5)[0].duration == 2.0
    assert all(j.duration == 0 for j in styles.PRESETS["quick"].joins(5))


def test_transition_never_longer_than_half_the_shortest_shot():
    s = styles.Style(2.0, 4.0, (("fade", 1),), 3.0)
    assert s.overlap() == 1.0
    assert styles.Style(2.0, 4.0, (("cut", 1),), 3.0).overlap() == 0.0


def test_changing_a_setting_makes_it_custom():
    b = styles.PRESETS["balanced"]
    assert styles.preset_of(b) == "balanced"
    assert styles.preset_of(styles.Style(5.0, 8.0, b.transitions, b.duration)) == "custom"
    ticked = styles.with_ticks(b, ["cut", "fade", "wipe"])
    assert styles.preset_of(ticked) == "custom"
    assert styles.preset_of(styles.with_ticks(ticked, ["cut", "fade"])) == "balanced"
    up = styles.PRESETS["upbeat"]
    # Unticking and ticking a transition again keeps how often it comes up: Upbeat again.
    assert styles.preset_of(styles.with_ticks(styles.with_ticks(up, ["cut", "wipe"]), ["cut", "wipe", "zoom"])) == "upbeat"
    assert styles.preset_of(styles.with_ticks(up, ["cut", "wipe", "zoom"])) == "upbeat"
    assert styles.describe(b) == "4–8 s shots · dissolves (0.8 s) and hard cuts"
    assert styles.describe(up) == "2–4 s shots · mostly hard cuts, some wipes and zooms (0.4 s)"
    assert styles.describe(styles.PRESETS["quick"]) == "1–2.5 s shots · hard cuts"


def test_light_is_evened_out_and_hand_settings_win():
    from reelcut import light
    e = make(6)
    edit.fit(e)
    # Made-up light: clip 0 is a stop dark, clip 5 a stop bright, the rest in the middle.
    lights = {}
    for i, s in enumerate(e.shots):
        k = {0: 0.18, 5: 0.72}.get(i // 2, 0.36)
        lights[s.clip.key] = light.Light(np.arange(0, 90, 0.5), np.full(180, k), np.full(180, 0.005), np.full(180, 1.0))
    T = edit.correct_light(e, lights)
    assert abs(T - 0.36) < 1e-9
    dark, bright = e.shots[0], e.shots[10]
    assert dark.correction(True)[0] == 0.7 and bright.correction(True)[0] == -0.7
    assert dark.correction(False) == (0.0, 0.0)                    # evening out switched off
    dark.exposure = -0.4                                           # set by hand
    assert dark.correction(True)[0] == -0.4 and dark.correction(False)[0] == -0.4
    # Unticking shots doesn't move the middle (it comes from the picks as picked).
    bright.user = False
    edit.fit(e)
    assert edit.correct_light(e, lights) == T

# --- one flight is not cut into bits that skip ahead (views.py) ---------------------------------------

START = datetime(2026, 9, 12, 15, 0)


def flight(n: int, after: float, duration: float = 120.0, cam: str = "DJI Mini4 Pro") -> Clip:
    """A clip recorded `after` seconds past START."""
    c = clip(n, duration)
    c.recorded, c.camera = START + timedelta(seconds=after), cam
    return c


def record(c: Clip, heading, speed: float = 3.0, start_m: float = 0.0) -> camera.Camera:
    """A made-up DJI record: the drone flies north at `speed` m/s; heading(t) gives the camera's
    heading in degrees."""
    t = np.arange(0, c.duration, 1 / 30)
    lat = (start_m + speed * t) / views.EARTH
    return camera.Camera(t, np.zeros(len(t)), np.full(len(t), -10.0), np.full(len(t), 5600.0),
                         np.array([heading(x) for x in t], dtype=float), lat, np.zeros(len(t)))


def three_bits(c: Clip) -> list:
    return [shot(c, 20, 26, 6.3, good=(0, 120)), shot(c, 40, 46, 6.2, "extra", good=(0, 120)),
            shot(c, 60, 66, 6.1, "extra", good=(0, 120))]


def test_one_straight_flight_gives_one_shot():
    c = flight(1, 0)
    others = [shot(flight(10 + i, 600 * (i + 1)), 20, 26, 5.0 + 0.1 * i, good=(0, 120)) for i in range(6)]
    e = edit.Edit(three_bits(c) + others, style=DISSOLVES, length_mode="target", target=40)
    e.views = views.Views({c.key: record(c, lambda t: 45.0)})       # straight on, 20 s = 60 m
    edit.fit(e)
    from_c = [s for s in e.active() if s.clip is c]
    assert len(from_c) == 1 and from_c[0].start <= 20 <= from_c[0].end, [(s.start, s.end) for s in from_c]
    left = [s for s in e.shots if s.clip is c and s not in from_c]
    assert all(s.carries_on is from_c[0] for s in left)
    assert abs(e.total() - 40) < 0.01                              # the others fill the length
    # Without a record, bits 20 s apart are still the same view; far apart, they are different.
    e.views = views.Views({})
    edit.fit(e)
    assert len([s for s in e.active() if s.clip is c]) == 1


def test_a_new_view_in_the_same_clip_is_used():
    c = flight(1, 0)
    e = edit.Edit(three_bits(c), style=DISSOLVES, length_mode="target", target=18)
    # The camera turns round between the bits: each one shows something new.
    e.views = views.Views({c.key: record(c, lambda t: 0.0 if t < 30 else 90.0 if t < 50 else 180.0)})
    edit.fit(e)
    assert len(e.active()) == 3


def test_shots_never_grow_into_the_same_view():
    c = flight(1, 0)
    # The camera turns slowly from 0 to 60 degrees between 25 and 55 s: the two bits are different
    # views, but the first one grown on to 44 s would meet the second in the middle of the turn.
    turn = (lambda t: 0.0 if t < 25 else 60.0 if t > 55 else 2.0 * (t - 25))
    e = edit.Edit([shot(c, 18, 24, 7, good=(0, 120)), shot(c, 56, 62, 6.9, good=(0, 120))],
                  style=styles.Style(4.0, 30.0, (("fade", 1),), 1.0), length_mode="target", target=51)
    e.views = views.Views({c.key: record(c, turn, speed=0.5)})
    edit.fit(e)
    a, b = sorted(e.active(), key=lambda s: s.start)
    assert not e.views.same(c, a.end, c, b.start), (a.start, a.end, b.start, b.end)
    assert abs(e.total() - 51) < 0.01                              # they grew away from each other
    assert a.start < 18 and a.end <= 40.5, (a.start, a.end)


def test_too_little_different_footage_gives_longer_shots():
    # Six flights, each one straight line: one shot each, and 2-4 s shots can't fill 30 s.
    clips = [flight(i, 600 * i) for i in range(6)]
    e = edit.Edit([s for c in clips for s in three_bits(c)], style=styles.Style(2.0, 4.0, (("cut", 1),), 0.0),
                  length_mode="target", target=30)
    e.views = views.Views({c.key: record(c, lambda t: 45.0) for c in clips})
    edit.fit(e)
    act = e.active()
    assert len(act) == 6 and abs(e.total() - 30) < 0.01 and e.shortfall == 0
    assert e.stretch > 1 and max(s.length for s in act) <= 4.0 * e.stretch + 1e-6
    # On the beat too: the cuts move onto it, and the length is still reached.
    e.beats, e.on_beat = made_up_beats(), True
    edit.fit(e)
    assert abs(e.total() - 30) < 0.01 and len(e.active()) == 6


def test_clips_filmed_back_to_back_count_as_one_flight():
    a, b = flight(1, 0, 60), flight(2, 63, 60)                    # the drone stopped and started again
    shots = [shot(a, 40, 46, 6.3, good=(0, 60)), shot(b, 4, 10, 6.0, good=(0, 60))]
    others = [shot(flight(10 + i, 600 * (i + 1)), 20, 26, 5.0, good=(0, 120)) for i in range(4)]
    e = edit.Edit(shots + others, style=DISSOLVES)
    e.views = views.Views({a.key: record(a, lambda t: 10.0), b.key: record(b, lambda t: 12.0, start_m=190)})
    edit.fit(e)
    assert shots[0].enabled and not shots[1].enabled and shots[1].carries_on is shots[0]
    # Another camera filming at the same time shows something else.
    c = flight(3, 50, 60, cam="GoPro HERO12")
    shots.append(shot(c, 4, 10, 6.0, good=(0, 60)))
    e.shots.append(shots[-1])
    edit.fit(e)
    assert shots[-1].enabled
    # Ticked by hand, a bit goes in even so.
    shots[1].user = True
    edit.fit(e)
    assert shots[1].enabled


def test_a_length_the_chosen_shots_cannot_give():
    """Then the video comes as near to it as they allow. (It was filled with all the footage there is: 73 s for 20.)"""
    def made(n_mine, seconds, own=None, style=DISSOLVES, beats=None):
        e = make(10, style)
        e.length_mode, e.target, e.beats = "target", float(seconds), beats
        for s in [s for s in e.shots if s.kind == "pick"][:n_mine]:
            s.user = True
            if own:
                s.locked, s.end = True, s.start + own
        edit.fit(e)
        return e
    # Four shots set to 7 s make 25 s: too long for 20, and one more shot would be too much for 26.
    for seconds in (20, 26):
        e = made(4, seconds, 7.0)
        assert len(e.active()) == 4 and abs(e.total() - 25) < 1e-6 and e.unfit and not e.shortfall
    assert abs(made(4, 25, 7.0).total() - 25) < 1e-6 and not made(4, 25, 7.0).unfit
    e = made(4, 40, 7.0)
    assert abs(e.total() - 40) < 0.01 and not e.unfit
    # Three shots ticked, too many for 8 s: as short as the style lets them be, on the beat as well.
    e = made(3, 8)
    assert len(e.active()) == 3 and abs(e.total() - 10) < 0.01 and e.unfit
    e = made(3, 10, style=styles.PRESETS["balanced"], beats=made_up_beats())
    assert len(e.active()) == 3 and e.total() < 13 and e.unfit
    # A style with long shots, for a very short video.
    e = made(0, 10, style=styles.Style(12.0, 20.0, (("cut", 1),), 1.0))
    assert len(e.active()) == 1 and abs(e.total() - 12) < 0.01 and e.unfit
    # Too little footage is still told apart from that.
    e = made(4, 400, 7.0)
    assert e.shortfall > 200 and not e.unfit and len(e.active()) == 20


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
