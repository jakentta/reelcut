"""Tests for changing shots by hand: the others stay as they are, and the video's length follows - unless it is
pinned. With made-up shots and beats (no clips, no AI).

    python tools/test_by_hand.py
"""
import os
import random
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import beats, edit, project, styles  # noqa: E402
from test_edit import DISSOLVES, clip, made_up_beats, make, shot  # noqa: E402

UPBEAT = styles.PRESETS["upbeat"]


def spans(e, but=()):
    return {id(s): (round(s.start, 6), round(s.end, 6), s.speed) for s in e.active() if s not in but}


def off_beat(e) -> list[float]:
    """How far each cut is from the nearest beat."""
    grid = e.beats.grid("beat", e.total() + 5)
    return [float(np.abs(grid - (st + s.length)).min()) for st, s in zip(e.starts(), e.active())]


def fitted(n=10, style=DISSOLVES, target=50.0, on_beat=False, mode="target"):
    e = make(n, style)
    e.length_mode, e.target = mode, target
    if on_beat:
        e.beats = made_up_beats()
    edit.fit(e)
    return e


def pull(e, s, start, end):
    edit.by_hand(e, s, lambda: edit.pull(s, start, end))


def test_the_others_stay_and_the_length_follows():
    e = fitted()
    s, total = e.active()[2], e.total()
    others = spans(e, [s])
    pull(e, s, s.start, s.end + 3.3)
    assert spans(e, [s]) == others and s.locked and s.user is True
    assert abs(e.total() - (total + 3.3)) < 1e-6 and e.target == e.total() and not e.shortfall
    # Changing another one doesn't touch the first, nor does a third, shorter one.
    for k, d in ((5, -1.2), (0, 0.7)):
        o = e.active()[k]
        before = spans(e, [o])
        pull(e, o, o.start, o.end + d)
        assert spans(e, [o]) == before
    assert abs(e.total() - (total + 3.3 - 1.2 + 0.7)) < 1e-6


def test_options_and_measurements_leave_a_held_edit_alone():
    e = fitted()
    s = e.active()[2]
    pull(e, s, s.start, s.end + 3.3)
    lengths, total = [x.length for x in e.active()], e.total()
    e.slow_motion, e.clip_sound = False, "all"
    edit.keep(e)
    assert [x.length for x in e.active()] == lengths and e.total() == total == e.target


def test_an_option_moves_no_shot_along_its_clip():
    # Shots in slow motion, some two to a clip: the speeds are decided again at every option.
    for on_beat in (False, True):
        e = fitted(12, UPBEAT if on_beat else DISSOLVES, 60.0, on_beat=on_beat)
        for s in e.shots:
            s.clip.fps = 119.88
        e.slow_high_rate = True
        s = e.active()[0]
        o = shot(s.clip, 33, 38, 6.0)
        e.shots.append(o)
        s.user = o.user = True
        edit.fit(e)
        assert sum(s.speed == 0.5 for s in e.active()) > 8
        end, was = s.end, o.start
        pull(e, s, s.start, o.start + 1.0)                           # the other one gives way ...
        pull(e, s, s.start, end)                                     # ... and has room again, but stays where it is
        assert o.speed == 0.5 and o.start > was + 0.5
        before, lengths = [(x.start, x.end, x.speed) for x in e.active()], [x.length for x in e.active()]
        for _ in range(3):
            edit.keep(e)
            assert [(x.start, x.end, x.speed) for x in e.active()] == before
        e.slow_high_rate = False
        edit.keep(e)
        assert all(x.speed != 0.5 or x.locked for x in e.active())
        assert np.allclose([x.length for x in e.active()], lengths, atol=1e-9)
        for x in e.active():
            assert not any(o.clip is x.clip and o.start < x.end and x.start < o.end for o in e.active() if o is not x)


def test_a_new_length_cuts_the_others_again_but_not_yours():
    e = fitted()
    s = e.active()[2]
    pull(e, s, s.start, s.end + 2.0)
    mine = (s.start, s.end)
    e.target = 40.0
    edit.fit(e)
    assert not e.held and (s.start, s.end) == mine and s.enabled and abs(e.total() - 40) < 0.01
    # Pinned, the window cuts again after each change: the others make up for it.
    o = next(x for x in e.active() if x is not s)
    edit.pull(o, o.start, o.end - 1.5)
    edit.fit(e)
    assert abs(e.total() - 40) < 0.01 and (s.start, s.end) == mine


def test_the_bars_go_from_beat_to_beat():
    for style in (UPBEAT, styles.PRESETS["balanced"], styles.PRESETS["quick"], styles.PRESETS["calm"]):
        e = fitted(12, style, 45.0, on_beat=True)
        assert max(off_beat(e)[:-1]) < 1e-6
        s = e.active()[3]
        choices = edit.beat_lengths(e, s)
        longer = choices[choices > s.length + 0.1][1]                  # two beats longer
        assert abs(longer - s.length - 2 * e.beat) < 1e-6
        others, total = spans(e, [s]), e.total()
        pull(e, s, s.start, s.start + longer * s.speed)
        assert spans(e, [s]) == others and abs(e.total() - total - 2 * e.beat) < 1e-6
        assert max(off_beat(e)[:-1]) < 1e-6, style


def test_leaving_a_shot_out_and_putting_it_back():
    e = fitted(12, UPBEAT, 45.0, on_beat=True)
    s = e.active()[4]
    first, second = e.active()[:2]
    before, total, n = spans(e), e.total(), len(e.active())
    was = second.length
    edit.by_hand(e, s, lambda: setattr(s, "user", False))
    assert len(e.active()) == n - 1 and e.total() < total - 1
    assert max(off_beat(e)[:-1]) < 1e-6
    changed = [i for i, v in spans(e).items() if v != before[i]]
    assert not changed, changed
    edit.by_hand(e, s, lambda: setattr(s, "user", True))
    assert spans(e) == before and abs(e.total() - total) < 1e-6
    # The first one starts before the first beat, so the shot that comes first instead takes that up.
    edit.by_hand(e, first, lambda: setattr(first, "user", False))
    changed = [i for i, v in spans(e).items() if v != before[i]]
    assert changed == [id(second)] and max(off_beat(e)[:-1]) < 1e-6
    assert abs(second.length - was) <= e.beat / 2 + 1e-6


def test_a_moment_ticked_in_comes_as_it_was_picked():
    e = fitted(10, DISSOLVES, 30.0)
    out = next(s for s in e.shots if s.kind == "pick" and not s.enabled)
    others = spans(e)
    edit.by_hand(e, out, lambda: setattr(out, "user", True))
    assert out.enabled and abs(out.length - (out.pick_end - out.pick_start)) < 1e-6
    assert spans(e, [out]) == others


def test_a_neighbour_gives_way_and_keeps_its_length():
    c = clip(1, 90)
    a, b = shot(c, 10, 16, 8), shot(c, 30, 36, 7)
    far = shot(clip(2, 60), 20, 26, 6)
    e = edit.Edit([a, b, far], style=DISSOLVES)
    b.user = True                                                      # (so soon after a, Reelcut leaves it out)
    edit.fit(e)
    length = b.length
    pull(e, a, 10.0, 32.0)                                             # into the footage b shows
    assert b.start >= a.end + edit.GAP - 1e-6 and abs(b.length - length) < 1e-6 and b.enabled
    assert (far.start, far.end) == (20, 26)
    # A shot set by hand stays where it was put, even so.
    where = (b.start, b.end)
    edit.pull(b, *where)
    pull(e, a, 10.0, where[0] + 1)
    assert (b.start, b.end) == where


def test_speed_set_by_hand():
    e = fitted(12, UPBEAT, 45.0, on_beat=True)
    s = e.active()[3]
    others, L, total = spans(e, [s]), s.length, e.total()
    edit.by_hand(e, s, lambda: edit.set_speed_by_hand(e, s, 2.0))
    assert s.speed == 2.0 and s.speed_why == "hand" and abs(s.length - L) < 1e-6     # more of its clip, just as long
    assert spans(e, [s]) == others and abs(e.total() - total) < 1e-6
    edit.by_hand(e, s, lambda: edit.set_speed_by_hand(e, s, None))
    assert s.speed == 1.0 and s.speed_set is None and abs(s.length - L) < 1e-6
    # Trimmed by hand, it goes on showing that part of its clip, so it takes half the time; the rest stays.
    pull(e, s, s.start, s.start + edit.beat_lengths(e, s)[7] * s.speed)
    part = s.source_length
    others = spans(e, [s])
    edit.by_hand(e, s, lambda: edit.set_speed_by_hand(e, s, 2.0))
    assert abs(s.source_length - part) <= e.beat + 1e-6 and spans(e, [s]) == others
    assert max(off_beat(e)[:-1]) < 1e-6


def test_let_go_brings_back_what_reelcut_chose():
    e = fitted(12, UPBEAT, 45.0, on_beat=True)
    s, before, total = e.active()[3], spans(e), e.total()
    pull(e, s, s.start, s.start + edit.beat_lengths(e, s)[9] * s.speed)
    pull(e, s, s.start, s.start + edit.beat_lengths(e, s)[6] * s.speed)
    edit.by_hand(e, s, lambda: edit.let_go(s), afresh=True)
    assert not s.locked and spans(e) == before and abs(e.total() - total) < 1e-6


def test_the_order_changed_by_hand():
    e = fitted(12, UPBEAT, 45.0, on_beat=True)
    before = {id(s): s.length for s in e.active()}

    def turn_round():
        e.shots, e.order = e.shots[::-1], "custom"
    edit.by_hand(e, None, turn_round)
    now = {id(s): s.length for s in e.active()}
    assert max(off_beat(e)[:-1]) < 1e-6
    # Only the first one, and those with the odd lengths at both ends of the video, had to change, by half a beat.
    changed = [abs(now[i] - before[i]) for i in now if abs(now[i] - before[i]) > 1e-3]
    assert len(changed) <= 2 and max(changed) <= e.beat / 2 + 1e-6, changed


def test_another_song_or_a_nudge():
    e = fitted(12, UPBEAT, 45.0, on_beat=True)
    s = e.active()[3]
    pull(e, s, s.start, s.start + edit.beat_lengths(e, s)[9] * s.speed)
    mine, lengths = (s.start, s.end), {id(x): x.length for x in e.active()}
    e.beats = made_up_beats(bpm=97.0)
    edit.keep(e, beats_moved=True)
    assert (s.start, s.end) == mine
    assert all(abs(x.length - lengths[id(x)]) <= e.beat / 2 + 1e-6 for x in e.active())
    later = [d for x, d in zip(e.active(), off_beat(e)) if x is not s]
    assert max(later) < 1e-6


def test_many_changes_never_drift_off_the_beat():
    # A song whose tempo wanders, as a band's does: whole beats aren't all the same.
    rng = np.random.default_rng(3)
    gaps = 0.5 + 0.003 * np.sin(np.arange(700) / 25) + rng.normal(0, 0.004, 700)
    times = 0.3 + np.cumsum(gaps)
    b = beats.Beats(times, 0, 120.0, np.full(700, 0.5), None, float(times[-1] + 1))
    random.seed(5)
    for style in (UPBEAT, styles.PRESETS["quick"]):
        e = make(20, style)
        e.length_mode, e.target, e.beats = "target", 80.0, b
        edit.fit(e)
        mine, touched = {}, []
        for _ in range(60):
            act = e.active()
            s = random.choice(act)
            if random.random() < 0.3 and len(act) > 6 and id(s) not in mine:
                edit.by_hand(e, s, lambda: setattr(s, "user", False))
            else:
                L = edit.beat_lengths(e, s)
                L = L[(L > 2) & (L < 9)]
                v = float(random.choice(list(L)))
                if s.start + v * s.speed > s.clip.duration:
                    continue
                before = {id(x): x.length for x in act if x is not s}
                pull(e, s, s.start, s.start + v * s.speed)
                mine[id(s)] = s.length
                others = [abs(x.length - before[id(x)]) for x in act if x is not s]
                assert max(others) <= e.beat / 2 + 1e-6
                touched.append(max(others))
            for x in e.active():
                if id(x) in mine:
                    assert abs(x.length - mine[id(x)]) < 1e-9                                  # yours: exactly
            cuts = [d for x, d in zip(e.active(), off_beat(e)[:-1]) if id(x) not in mine]
            assert max(cuts, default=0) <= edit.NEAR + 1e-6
            joins = [0.0] + [j.duration for j in e.joins()] + [0.0]
            assert all(x.length >= joins[k] + joins[k + 1] for k, x in enumerate(e.active()))
        # Mostly the others don't change at all, and otherwise by a few pictures at most.
        assert np.mean(np.array(touched) < 1e-9) > 0.3 and np.percentile(touched, 90) < 0.12, touched


def test_a_new_style_keeps_what_you_set():
    old = fitted(10, DISSOLVES, 60.0)
    act = old.active()
    a, b, c, d = act[1], act[4], act[6], act[7]
    pull(old, a, a.start + 1.0, a.end + 2.5)
    edit.by_hand(old, b, lambda: setattr(b, "user", False))
    c.exposure, c.warmth, c.blacks, c.sound, c.volume, c.steadied = 0.7, 0.4, -0.2, "all", 0.35, 0.12
    edit.by_hand(old, d, lambda: edit.set_speed_by_hand(old, d, 0.5))
    mine = (a.start, a.end)
    # The same clips, picked again for shorter shots: other shots, a little beside the old ones.
    new = edit.Edit([shot(s.clip, s.pick_start + 1, s.pick_start + 4, s.score, s.kind)
                     for s in old.shots], style=replace(UPBEAT))
    edit.carry_over(new, old)
    new.length_mode, new.target = "target", 40.0
    edit.fit(new)
    kept = [s for s in new.active() if s.clip is a.clip and s.locked]
    assert len(kept) == 1 and (kept[0].start, kept[0].end) == mine
    assert not [s for s in new.active() if s.clip is b.clip and s.kind == "pick"]
    c2 = next(s for s in new.shots if s.clip is c.clip and s.kind == "pick")
    assert (c2.exposure, c2.warmth, c2.blacks, c2.sound, c2.volume) == (0.7, 0.4, -0.2, "all", 0.35) and c2.user is None
    assert c2.steadied == 0.12
    assert next(s for s in new.shots if s.clip is d.clip and s.kind == "pick").speed_set == 0.5
    assert abs(new.total() - 40) < 0.05 and len(new.shots) == len(old.shots)


def picked(numbers, score=lambda n: 6 + n % 7 * 0.4, style=DISSOLVES) -> edit.Edit:
    """An edit as Reelcut picks it from these clips: a pick and some more good footage in each."""
    return edit.Edit([s for n in numbers for s in (shot(clip(n), 20, 26, score(n), good=(10, 40)),
                                                   shot(clip(n), 60, 66, 5.0, "extra", good=(58, 75)))], style=style)


def add(e, fresh, gone=()):
    """The clips of `fresh` come into the edit; returns its shots of those that are new."""
    had, now = {s.clip.key for s in e.shots}, {s.clip.key for s in fresh.shots}
    new = []

    def change():
        new.extend(edit.bring_in(e, fresh, had, now))
        edit.choose_new(e, new)
    edit.by_hand(e, None, change)
    return new


def test_more_clips_for_an_edit():
    old, every = range(0, 20, 2), range(20)                  # (every other clip is new, filmed between two old ones)
    for on_beat in (False, True):
        e = picked(old)
        e.length_mode, e.target = "target", 32.0
        if on_beat:
            e.beats = made_up_beats()
        edit.fit(e)
        used = len(e.active())
        assert 4 <= used < 10, used
        s = e.active()[1]
        pull(e, s, s.start + 0.5, s.end + 1.0)
        mine, total = spans(e), e.total()
        new = add(e, picked(every))
        came = [s for s in e.active() if s in new]
        assert len(new) == 20 and all(s.clip.recorded.minute % 2 for s in new) and len(e.shots) == 40
        # As strict with the new ones as with the others: the same share of them, and the best ones.
        assert len(came) == round(10 * used / 10) and min(s.score for s in came) >= sorted(
            (s.score for s in new if s.kind == "pick"), reverse=True)[len(came) - 1]
        assert not on_beat or max(off_beat(e)) <= edit.NEAR + 1e-6, off_beat(e)
        # The others stay just as they are (on the beat, one may take up what is left over: half a beat at most).
        now = spans(e, came)
        moved = [k for k in mine if now[k] != mine[k]]
        assert now.keys() == mine.keys() and (not moved or on_beat and all(abs(now[k][1] - mine[k][1]) < 0.26 for k in moved))
        assert e.target == e.total() > total + 8 and [s.clip.recorded for s in e.active()] == sorted(s.clip.recorded for s in e.active())
    # A video of all the good moments gets all the new ones.
    e = picked(old)
    edit.fit(e)
    new = add(e, picked(every))
    assert len(e.active()) == 20 and sum(s.enabled for s in new) == 10
    # Clips that are gone take their shots with them, and nothing else.
    left = {k: v for k, v in spans(e).items() if next(s for s in e.shots if id(s) == k).clip.recorded.minute < 15}
    assert not add(e, picked(range(15))) and spans(e) == left and len(left) == 15
    # In an order of one's own, each comes right after the one filmed before it.
    e = picked(old)
    edit.fit(e)
    e.shots.sort(key=lambda s: -s.clip.recorded.minute)
    e.order = "custom"
    add(e, picked([*old, 7, 19]))
    assert [s.clip.recorded.minute for s in e.active()] == [18, 19, 16, 14, 12, 10, 8, 6, 7, 4, 2, 0]
    # One filmed before all the others comes before the first of them.
    e = picked(range(5, 8))
    edit.fit(e)
    e.shots.sort(key=lambda s: -s.clip.recorded.minute)
    e.order = "custom"
    add(e, picked([2, 5, 6, 7]))
    assert [s.clip.recorded.minute for s in e.active()] == [7, 6, 2, 5]


def test_new_clips_that_show_the_same_again():
    def fresh(better):
        """Of clips 0 to 5: 1 shows the same as 0, and 3 as 2. The `better` ones count."""
        f = picked(range(6))
        pick = {s.clip.recorded.minute: s for s in f.shots if s.kind == "pick"}
        for a, b in ((0, 1), (2, 3)):
            best, other = (pick[a], pick[b]) if a in better else (pick[b], pick[a])
            other.kind, other.repeat_of, other.auto = "repeat", best, False
        return f
    for better in ({0, 2}, {1, 3}):
        e = picked([0, 2, 4])
        edit.fit(e)
        out = next(s for s in e.active() if s.clip.recorded.minute == 2)
        edit.by_hand(e, out, lambda: setattr(out, "user", False))          # (left out: what shows the same may come in)
        new = {s.clip.recorded.minute: s for s in add(e, fresh(better)) if s.kind != "extra"}
        own = next(s for s in e.active() if s.clip.recorded.minute == 0)
        assert new[1].kind == "repeat" and new[1].repeat_of is own and not new[1].enabled, better
        assert new[5].enabled and own.kind == "pick"
        assert new[3].enabled == (3 in better) and (new[3].repeat_of is (None if 3 in better else out)), better
    # What it shows the same as isn't in the edit at all: then it is a moment of its own.
    e = picked([0, 4])
    e.shots = [s for s in e.shots if s.clip.recorded.minute]
    edit.fit(e)
    had, new = {clip(0).key, clip(4).key}, []

    def change():
        new.extend(edit.bring_in(e, fresh({0, 2}), had, {clip(n).key for n in range(6)}))
        edit.choose_new(e, new)
    edit.by_hand(e, None, change)
    assert next(s for s in new if s.clip.recorded.minute == 1 and s.kind != "extra").enabled


def test_a_video_in_hdr_takes_no_other_clips_by_itself():
    e = picked(range(4))
    edit.fit(e)
    f = picked(range(6))
    for s in f.shots:
        if s.clip.recorded.minute == 5:
            s.clip = replace(s.clip, transfer="bt709")
    e.hdr_only = True
    new = add(e, f)
    assert {s.clip.recorded.minute for s in e.active()} == set(range(5)) and any(s.clip.transfer == "bt709" for s in new)


def test_the_moments_picked_again_keep_an_order_of_ones_own():
    old = picked(range(6))
    edit.fit(old)
    act = old.active()
    pull(old, act[2], act[2].start + 1.0, act[2].end + 1.0)
    old.shots.sort(key=lambda s: (s.clip.recorded.minute * 5) % 6)          # 0 5 4 3 2 1
    old.order = "custom"
    # Other moments of the same clips, one clip less and one more.
    now = [n for n in range(7) if n != 4]
    new = edit.Edit([shot(clip(n), 22, 25, 7.0) for n in now], style=replace(UPBEAT))
    edit.carry_over(new, old, [s.clip for s in new.shots])
    edit.fit(new)
    assert [s.clip.recorded.minute for s in new.active()] == [0, 5, 6, 3, 2, 1] and new.order == "custom"
    kept = next(s for s in new.active() if s.locked)
    assert (kept.start, kept.end) == (act[2].start, act[2].end) and kept.clip.recorded.minute == 2


def test_clips_read_anew_keep_what_was_set():
    old = picked(range(4))
    edit.fit(old)
    act = old.active()
    pull(old, act[0], act[0].start, act[0].end + 1.0)
    act[1].exposure = 0.5
    pull(old, act[2], act[2].start, act[2].end + 1.0)
    before = [(s, s.clip, s.start, s.end) for s in old.shots]
    # The first two are turned into normal colour now, the third is another, shorter file, and the fourth is gone.
    clips = [replace(clip(0), conversion="abcdef123"), replace(clip(1), conversion="abcdef123"), clip(2, duration=26.5)]
    new = edit.Edit([shot(c, 20, 26, 7.0) for c in clips], style=replace(DISSOLVES))
    edit.carry_over(new, old, clips)
    a, b, c = new.shots
    assert a.clip is clips[0] and a.locked and (a.start, a.end) == (act[0].start, act[0].end) and a not in old.shots
    assert b.clip is clips[1] and b.exposure == 0.5 and not c.locked and c.user is None and c.end <= 26.5
    assert [(s, s.clip, s.start, s.end) for s in old.shots] == before       # (Undo goes back to these)


def test_only_some_shots_get_another_speed():
    e = picked(range(6))
    for s in e.shots:
        s.clip = replace(s.clip, fps=119.88)
    e.slow_high_rate = False
    edit.fit(e)
    act, lengths = e.active(), [s.length for s in e.active()]
    pull(e, act[0], act[0].start, act[0].end + 0.5)
    e.slow_high_rate = True
    before = spans(e)
    edit.keep(e, only=[act[3]])
    assert act[3].speed == 0.5 and spans(e, [act[3]]) == {k: v for k, v in before.items() if k != id(act[3])}
    edit.keep(e)
    assert all(s.speed == 0.5 for s in act[1:]) and [s.length for s in act[1:]] == lengths[1:]


def test_saved_and_reopened():
    e = fitted(10, DISSOLVES, 60.0)
    s = e.active()[1]
    pull(e, s, s.start, s.end + 2.37)
    e.pinned = True
    clips = list({x.clip.key: x.clip for x in e.shots}.values())
    d = project.snapshot(e, clips, "", None, (3840, 2160), "hevc", "hdr", Path("v.mp4"), [])
    assert d["pinned"] is True and abs(d["target"] - e.total()) < 1e-3
    e.pinned = False
    assert "pinned" not in project.snapshot(e, clips, "", None, (3840, 2160), "hevc", "hdr", Path("v.mp4"), [])


def test_a_length_that_is_pinned_down_is_still_wanted():
    """In an edit that is opened again the shots stay as they are when an option changes. What they are short of the song,
    or of a length that is kept, is told all the same: the music fades out then, where it would end with the video."""
    for mode, pinned, short in (("song", False, True), ("target", True, True), ("target", False, False), ("picks", False, False)):
        e = fitted(4, DISSOLVES, 20.0)
        total = e.total()
        e.length_mode, e.target, e.music_length, e.pinned = mode, 90.0, 90.0, pinned
        edit.keep(e)
        assert e.held and abs(e.total() - total) < 1e-9 and not e.unfit
        assert abs(e.shortfall - (90 - total if short else 0)) < 1e-6, (mode, pinned, e.shortfall)
        assert e.target == (total if mode == "target" and not pinned else 90.0)
        e.target = e.music_length = total - 1
        edit.keep(e)
        assert e.unfit == short and not e.shortfall


def test_another_part_of_a_clip():
    for on_beat in (False, True):
        e = fitted(10, DISSOLVES, 60.0, on_beat)
        s = e.active()[3]
        others = {id(x): (x.start, x.end) for x in e.active()}
        a = s.end + 5
        b = a + (10 * e.beat if on_beat else 5.0)
        new = edit.another_part(s, a, b, "seen here")
        total, n, off = e.total(), len(e.active()), off_beat(e) if on_beat else []
        edit.by_hand(e, new, lambda: edit.put_in(e, new, s))
        act = e.active()
        assert len(act) == n + 1 and act[act.index(s) + 1] is new and (new.start, new.end) == (a, b)
        assert (s.start, s.end) == others[id(s)] and e.total() > total + 2
        if on_beat:
            assert max(off_beat(e)[:-1]) < 0.05 and off_beat(e)[-1] <= off[-1] + 0.05, (off, off_beat(e))     # (the last is the video's end)
        # An earlier part comes before it, also in an order of the user's own
        e.order = "custom"
        early = edit.another_part(s, 1.0, 1.0 + (b - a))
        edit.by_hand(e, early, lambda: edit.put_in(e, early, s))
        act = e.active()
        assert act.index(early) + 1 == act.index(s) == act.index(new) - 1
        # Another length, another style: both parts stay, the user's as they were chosen
        e.length_mode, e.target = "target", 90.0
        edit.fit(e)
        assert s.enabled and new.enabled and early.enabled and (new.start, new.end) == (a, b)
        # Pulled, and handed back: as it was chosen
        edit.pull(new, a + 1, b + 1)
        edit.let_go(new)
        assert (new.start, new.end, new.locked) == (a, b, True)


def test_another_part_saved_and_reopened():
    import copy
    e = fitted(6, DISSOLVES, 40.0)
    fresh = edit.Edit([copy.copy(x) for x in e.shots], style=e.style)
    s = e.active()[2]
    parts = [edit.another_part(s, s.end + 3, s.end + 8, "one"), edit.another_part(s, s.start + 0.5, s.end - 0.5, "over it")]
    for new in parts:
        edit.by_hand(e, new, lambda: edit.put_in(e, new, s))
    parts[1].user = False
    clips = list({x.clip.key: x.clip for x in e.shots}.values())
    d = project.snapshot(e, clips, "", None, (3840, 2160), "hevc", "hdr", Path("v.mp4"), [])
    with tempfile.TemporaryDirectory() as t:
        saved = project.load(project.save(d, Path(t) / "v.reelcut"))
    again, kept = project.restore(fresh, clips, saved, {i: c.path for i, c in enumerate(clips)})
    assert kept == 0

    def look(x):
        return [(o.clip.key, o.kind, round(o.start, 3), round(o.end, 3), o.enabled, o.locked, o.note) for o in x.shots]
    assert look(again) == look(e), (look(again), look(e))


def test_drawing_another_part_in_the_bar():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from reelcut.widgets import ClipBar
    app = QApplication.instance() or QApplication([])
    bar, s = ClipBar(), shot(clip(1, 34.0), 27, 33.9, 8)
    bar.resize(1000, 60)
    got = []
    for name in ("changed", "added", "other"):
        getattr(bar, name).connect(lambda *x, name=name: got.append((name, *x)))

    def mouse(*what):
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        for kind, t in what:
            p = QPointF(bar._x(t), 30)
            app.sendEvent(bar, QMouseEvent(kind, p, bar.mapToGlobal(p), none if kind == move else left,
                                           none if kind == up else left, Qt.KeyboardModifier.NoModifier))
        out = got[:]
        got.clear()
        return out
    move, down, up = QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease

    def fresh(others=(), step=None, new=6.0):
        bar.set_shot(s, list(others), 1.0, 34.0, None, new, step)
    fresh()
    assert not mouse((move, 10)) and bar.ghost == (7.0, 13.0)              # shown before anything is done
    assert not mouse((move, 30)) and bar.ghost is None
    assert mouse((down, 10), (up, 10)) == [("added", 7.0, 13.0)] and bar.ghost is None
    assert mouse((down, 1), (up, 1)) == [("added", 0.0, 6.0)]
    [(_, a, b)] = mouse((down, 25.9), (up, 25.9))                          # never into the shot itself
    assert abs(b - 26.5) < 1e-6 and abs(b - a - 6) < 1e-6
    assert mouse((down, 5), (move, 8), (move, 10), (up, 10)) == [("added", 5.0, 10.0)]
    assert mouse((down, 10), (move, 8), (move, 5), (up, 5)) == [("added", 5.0, 10.0)]
    [(_, a, b)] = mouse((down, 20), (move, 25), (move, 33), (up, 33))
    assert (a, round(b, 3)) == (20.0, 26.5)
    [(_, a, b)] = mouse((down, 5), (move, 9), (move, 5.1), (up, 5.1))      # there and back: as short as it may be
    assert (a, b) == (5.0, 6.0)
    # Another shot of the clip is clicked; between them there is room, or not
    fresh([(5.0, 10.0)])
    assert mouse((down, 7), (up, 7)) == [("other", 0)]
    [(_, a, b)] = mouse((down, 12), (move, 9), (move, 2), (up, 2))         # drawn as far as the other shot
    assert (a, b) == (10.5, 12.0)
    fresh([(0.5, 26.0)])
    assert not bar._rooms() and not mouse((move, 26.5), (down, 26.5), (up, 26.5))
    # On the beat: whole beats
    fresh(step=0.47)
    [(_, a, b)] = mouse((down, 5), (move, 8), (move, 10), (up, 10))
    assert a == 5 and abs((b - a) / 0.47 - 11) < 0.01, (a, b)
    # The other mouse buttons do nothing, whatever they are over
    fresh([(5.0, 10.0)])
    for t in (7, 15, 27, 30, 33.9):
        for button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            for kind, held in ((down, button), (up, Qt.MouseButton.NoButton)):
                p = QPointF(bar._x(t), 30)
                app.sendEvent(bar, QMouseEvent(kind, p, bar.mapToGlobal(p), button, held, Qt.KeyboardModifier.NoModifier))
    assert not got and bar.drag is None and (bar.a, bar.b) == (s.start, s.end)
    # Where no part can be added, as before
    fresh(new=None)
    assert not mouse((move, 10), (down, 10), (move, 15), (up, 15)) and bar.ghost is None


def test_the_yellow_bars():
    """The bar itself, pulled with the mouse: to a beat with the cuts on the beat, anywhere without."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from reelcut.widgets import ClipBar
    app = QApplication.instance() or QApplication([])
    bar, s = ClipBar(), shot(clip(1, 40.0), 10, 16, 8)
    bar.resize(1000, 60)
    got = []
    bar.changed.connect(lambda a, b: got.append((a, b)))

    def drag(at, to):
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        for kind, t, held in ((QEvent.Type.MouseMove, at, none), (QEvent.Type.MouseButtonPress, at, left),
                              (QEvent.Type.MouseMove, (at + to) / 2, left), (QEvent.Type.MouseMove, to, left),
                              (QEvent.Type.MouseButtonRelease, to, none)):
            p = QPointF(bar._x(t), 30)
            app.sendEvent(bar, QMouseEvent(kind, p, bar.mapToGlobal(p), none if kind == QEvent.Type.MouseMove else left,
                                           held, Qt.KeyboardModifier.NoModifier))
        return got.pop()
    lengths = np.arange(1, 90) * 0.47
    bar.set_shot(s, [], 1.0, 40.0, lengths)
    a, b = drag(16, 18.1)
    assert a == 10 and abs((b - a) - 17 * 0.47) < 1e-9, (a, b)
    bar.set_shot(s, [], 1.0, 40.0, lengths)
    a, b = drag(10, 6.05)
    assert b == 16 and abs((b - a) - 21 * 0.47) < 1e-9, (a, b)
    bar.set_shot(s, [], 1.0, 40.0, lengths)
    a, b = drag(16, 60)                                      # not past the end of the clip
    assert b <= 40 and 40 - b < 0.47
    bar.set_shot(s, [], 1.0, 40.0, lengths)
    a, b = drag(16, 9)                                       # nor shorter than it may be
    assert abs((b - a) - 3 * 0.47) < 1e-9, (a, b)
    bar.set_shot(s, [], 1.0, 40.0, lengths)
    a, b = drag(13, 15.33)                                   # moved as a whole: just as long, and anywhere
    assert abs((b - a) - 6) < 1e-9 and abs(a - 12.3) < 0.06, (a, b)
    bar.set_shot(s, [], 1.0, 40.0)
    a, b = drag(16, 18.13)
    assert (a, b) == (10, 18.1), (a, b)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
