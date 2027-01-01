"""Tests that someone talking to the camera goes into the video, in whole sentences: finding it from what the
AI sees and what is heard, picking the moments, and cutting them. With made-up answers and shots, then with the
real window, made-up clips and stand-ins for the AI and the speech finder, in a throw-away folder.

    python tools/test_to_camera.py
"""
import json
import os
import random
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

import test_open_edit as t                                  # (its window, clips folder and stand-in for the AI)
from reelcut import ai, edit, media, paths, picker, pipeline, project, sound, styles, technical, to_camera
from reelcut.media import Clip
from reelcut.stills import Stills
from test_edit import DISSOLVES, made_up_beats

LEAD, TAIL = to_camera.LEAD, to_camera.TAIL


def near(a, b, by=0.02):
    return abs(a - b) <= by


# ---------------------------------------------------------------------------------- finding it
def seen(duration: float, *on: tuple[float, float]):
    """A look every second; yes in these stretches."""
    times = [i + 0.0 for i in range(int(duration))]
    return to_camera.looks(times, [any(a <= x < b for a, b in on) for x in times], duration)


def find(said, speaking, duration, faces=None):
    return to_camera.find(said, speaking, faces or speaking, duration)


def test_a_face_and_a_voice_together():
    said = [(2.0, 4.0), (4.6, 7.0), (20.0, 24.0)]
    parts = find(said, seen(40, (0, 10)), 40)
    assert len(parts) == 1, parts                            # the voice at 20 s: nobody faces the camera
    p = parts[0]
    assert near(p.start, 2.0 - LEAD) and near(p.end, 7.0 + TAIL) and p.said == ((2.0, 4.0), (4.6, 7.0))
    assert find(said, seen(40), 40) == []          # a voice alone
    assert find([], seen(40, (0, 40)), 40) == []   # a face alone
    assert find([(2.0, 3.0)], seen(40, (0, 40)), 40) == []         # "Hey!" is no talking


def test_pauses_and_looks_away():
    face = seen(60, (0, 60))
    assert len(find([(2, 5), (6.5, 9)], face, 60)) == 1            # a breath
    assert len(find([(2, 5), (8, 11)], face, 60)) == 2             # a pause: two parts
    # The camera swings to what is talked about, and back: one part. Away for long: two.
    said = [(2, 5), (5.5, 9), (9.5, 14)]
    assert [p.said for p in find(said, seen(60, (0, 5), (10, 15)), 60)] == [tuple(said)]
    said = [(2, 5), (5.5, 12), (12.5, 18), (18.5, 22)]
    assert [len(p.said) for p in find(said, seen(60, (0, 5), (19, 23)), 60)] == [1, 1]


def test_the_face_is_enough_while_the_talking_goes_on():
    said = [(1.0, 3.0), (3.5, 6.0), (6.8, 8.5), (9.0, 12.0), (15.0, 17.0)]
    speaking = seen(30, (7, 9))                              # seen speaking in one look only
    assert [p.said for p in find(said, speaking, 30)] == [((6.8, 8.5),)]
    assert [p.said for p in find(said, speaking, 30, seen(30, (0, 9)))] == [tuple(said[:3])]    # turned away then
    assert [p.said for p in find(said, speaking, 30, seen(30, (0, 30)))] == [tuple(said[:4])]   # a long pause


def test_never_into_the_next_sentence():
    said = [(1.0, 3.0), (3.2, 6.0), (6.4, 9.0)]
    p, = find(said, seen(20, (3, 6)), 20)
    assert p.said == ((3.2, 6.0),)
    assert near(p.start, 3.1) and near(p.end, 6.2), p        # halfway into the short silences
    p, = find([(0.1, 4.0)], seen(4.2, (0, 5)), 4.2)
    assert p.start == 0.0 and p.end == 4.2                   # nor past the clip's ends


def test_shorter_by_whole_sentences():
    said = [(1.0, 4.0), (4.5, 6.0), (6.5, 14.0), (14.5, 16.0)]
    whole, = find(said, seen(20, (0, 20)), 20)
    assert to_camera.shorten(whole, 30, said) is whole
    for most in (16.0, 12.0, 9.0, 7.0, 5.0, 3.0):
        p = to_camera.shorten(whole, most, said)
        assert p.end - p.start <= most + 1e-6 and set(p.said) <= set(whole.said), (most, p)
        assert p.start <= p.said[0][0] and p.end >= p.said[-1][1]
    assert to_camera.shorten(whole, 9.0, said).said == ((6.5, 14.0),)        # the most that is said in 9 s
    assert to_camera.shorten(whole, 1.0, said) is None


# ---------------------------------------------------------------------------------- the question
def clip(name="GX010001.MP4", duration=60.0, camera="GoPro HERO", audio=True) -> Clip:
    return Clip(path=Path(name), duration=duration, width=3840, height=2160, fps=59.94, codec="hevc",
                pix_fmt="yuv420p", bit_depth=8, transfer="bt709", primaries="bt709", matrix="bt709", camera=camera,
                recorded=datetime(2026, 9, 12, 14, 0, 45), size=1, mtime_ns=1, audio=audio)


def test_each_kind_of_footage_gets_its_own_question():
    asked = []

    class Server:
        def start(self):
            pass

        def chat(self, model, images, text, timeout=300, schema=None, system=None):
            asked.append((schema, text))
            answer = {"interest": 9, "description": "a man talks", "problems": []}
            if schema is ai.SCHEMA_GROUND:
                answer.update(who="a man", face=["to camera", "away", "none"], speaking=True, covered=False)
            return {"message": {"content": json.dumps(answer)}}
    keep = ai.Scorer._image
    ai.Scorer._image = lambda self, f: b""
    try:
        files = [Path(f"{i}.jpg") for i in range(3)]
        on_ground, drone = clip(), clip("DJI_0001.MP4", camera="DJI Mini4 Pro")
        for c in (on_ground, drone):
            (paths.cache_dir() / c.key).mkdir(parents=True, exist_ok=True)       # (its stills make it otherwise)
        now, before = (ai.Scorer(Server(), "m", "dogs", ground=g) for g in (True, False))
        v = now.score(on_ground, "0.000", files, 0.0, 2.0)
        assert asked[-1][0] is ai.SCHEMA_GROUND and "speaking to it" in asked[-1][1] and "dogs" in asked[-1][1]
        assert v.faces == [True, False, False] and v.speaking and v.interest == 9
        assert now.score(on_ground, "0.000", files, 0.0, 2.0) == v and len(asked) == 1            # (kept)
        d = now.score(drone, "0.000", files, 0.0, 2.0)
        assert asked[-1][0] is None and d.faces == [] and not d.speaking
        # What an older version kept about a drone's clip is read, and what is kept now can be read by one.
        assert now._cache_file(drone) == before._cache_file(drone) != now._cache_file(on_ground)
        assert "faces" not in next(iter(now.load(drone).values()))
        # An older edit: footage from the ground with the question it had then.
        before.score(on_ground, "0.000", files, 0.0, 2.0)
        assert asked[-1][0] is None and before._cache_file(on_ground) != now._cache_file(on_ground)
    finally:
        ai.Scorer._image = keep


def test_what_the_answers_become():
    v = ai.Scorer._ground_verdict({"interest": 8, "covered": True, "face": ["to camera"], "speaking": True}, 3)
    assert v.interest == 1 and v.problems == [ai.LENS_COVERED] and v.faces == [True, False, False]
    v = ai.Scorer._ground_verdict({}, 2)
    assert v.interest == 0 and v.faces == [False, False] and not v.speaking


# ---------------------------------------------------------------------------------- picking
def result(c: Clip, said, talk=(), score=lambda x: 5.0, move=0.0, problems=lambda x: []):
    """A clip with a still every half second, looked at once a second in groups of three. `talk`: where someone
    near faces the camera and speaks; `move`: how far the picture moves between two stills."""
    times = [round(0.5 * i, 3) for i in range(int(c.duration * 2))]
    st = Stills(times, [Path(f"{i:05d}.jpg") for i in range(len(times))])
    checks = [technical.StillCheck(t=times[i], sharp=100.0, bright=120.0, clipped_hi=0.0, clipped_lo=0.0, dx=move * (-1) ** i,
                                   change=0.0) for i in range(len(times))]
    groups = picker.plan_groups(c, st, 1.0, 3)
    for g in groups:
        on = [any(a <= times[i] < b for a, b in talk) for i in g.indices]
        x = times[g.indices[0]]
        g.verdict = ai.Verdict(interest=score(x), raw_interest=int(score(x)), description=f"look at {x:g}",
                               problems=problems(x), faces=[] if c.is_drone else on, speaking=any(on))
    return picker.score_clip(c, st, checks, technical.judge(checks), groups, said), st


def test_talking_comes_first_whole_and_shaky():
    said = [(1.0, 5.0), (5.4, 13.0), (30.0, 33.0)]
    r, st = result(clip(duration=39.0), said, talk=[(0, 14), (29, 34)], score=lambda x: 3.0 if x < 15 else 5.0, move=0.2)
    picker.pick_moments(r, st, (2.0, 6.0))
    talks = [m for m in r.moments if m.talk]
    assert [(round(m.start, 2), round(m.end, 2)) for m in talks] == [(0.7, 13.5), (29.7, 33.5)], r.moments
    assert all(m.score >= picker.TALK_SCORE for m in talks) and len(r.moments) == 2      # (and no fives beside them)
    assert all(r.faces[r.times.index(float(m.best_still.stem) / 2)] for m in talks)      # its picture shows the face
    # Described by a look at the speaking, also when most of it shows something else.
    r2, st2 = result(clip(duration=39.0), [(1.0, 4.0), (4.4, 12.0), (12.4, 15.0)], talk=[(0, 4), (12, 16)])
    picker.pick_moments(r2, st2, (2.0, 6.0))
    m, = r2.moments
    speaking = {g.verdict.description for g in r2.groups if g.verdict.speaking}
    assert m.end - m.start > 14 and m.description in speaking and len(speaking) < len(r2.groups) / 2, m.description
    # Without the wish for it: judged like anything else, one moment of the style's length from a short clip.
    r.moments, r.skipped = [], ""
    picker.pick_moments(r, st, (2.0, 6.0), talking=False)
    assert len(r.moments) <= 1 and not any(m.talk for m in r.moments) and r.talks_found


def test_somebody_far_off_is_no_face():
    # The camera shows the pool while the talking goes on, then swings to the face: the AI takes someone in the
    # water for a face in two stills of three. That sentence isn't said to the camera, and it isn't the shot's picture.
    c = clip(duration=39.0)
    r, st = result(c, [(3.0, 5.0), (6.0, 10.0), (10.5, 14.0), (14.5, 19.0)], talk=[(6, 20)])
    for g in r.groups:
        if g.end <= 6:
            g.verdict.faces, g.verdict.speaking = [True, False, True], False
    r = picker.score_clip(c, st, [], technical.judge([]) or [technical.TechVerdict(1.0, [])] * len(st.times), r.groups, r.said)
    picker.pick_moments(r, st, (2.0, 6.0))
    m = next(m for m in r.moments if m.talk)
    assert m.talk.said[0] == (6.0, 10.0), m.talk
    assert 9 <= float(m.best_still.stem) / 2 <= 17, m.best_still          # (not where the camera swings)


def test_other_moments_beside_the_talking():
    said = [(1.0, 9.0)]
    r, st = result(clip(duration=39.0), said, talk=[(0, 16)], score=lambda x: 8.0 if x < 16 or 24 <= x < 32 else 3.0)
    picker.pick_moments(r, st, (2.0, 6.0))
    a, b = r.moments
    assert a.talk and not b.talk and b.start >= 23, (b.start, b.end)     # (not the same face going on at 9 to 16 s)
    more = picker.more_moments(r, st, (2.0, 6.0), [(m.start, m.end) for m in r.moments])
    assert not any(x.start < o.end + picker.BESIDE - 1e-6 and o.start - picker.BESIDE < x.end + 1e-6
                   for x in more for o in r.moments), more
    # Two parts of the same face talking are never "the same thing".
    r, st = result(clip(duration=39.0), [(1.0, 5.0), (12.0, 17.0)], talk=[(0, 20)])
    picker.pick_moments(r, st, (2.0, 6.0))
    assert len(r.moments) == 2 and picker.candidate_pairs(r.moments) == []


def test_nobody_there_counts_less():
    empty = "nobody there and nothing happening"
    r, st = result(clip(duration=30.0), [], problems=lambda x: [empty] if x < 15 else [])
    assert max(r.scores[:25]) < 0.85 * min(r.scores[35:])


def test_footage_from_a_drone_is_judged_as_before():
    c = clip("DJI_0001.MP4", camera="DJI Mini4 Pro")
    r, st = result(c, None, move=0.0, score=lambda x: 7.0)
    assert r.faces == [] and r.talks_found == [] and r.scores[4] < 7.0       # (hovering still counts against it)
    r, st = result(clip(), None, move=0.0, score=lambda x: 7.0)
    assert r.scores[4] == 7.0                                                # (a tripod doesn't)


def test_a_clip_that_cannot_be_listened_to():
    a, b, c = (clip(f"GX01000{i}.MP4") for i in range(3))
    keep, told = (sound.SpeechFinder, sound.clear_speech, sound.known_clear), []

    def speech(x, finder=None, cancel=None):
        if x is b:
            raise RuntimeError("damaged")
        return [(1.0, 5.0)]
    try:
        sound.SpeechFinder, sound.clear_speech, sound.known_clear = lambda: "finder", speech, lambda x: None
        said = pipeline._listen([a, b, c], None, lambda: None, None, told.append)
        assert said == {a.key: [(1.0, 5.0)], c.key: [(1.0, 5.0)]} and "GX010001" in told[0] and len(told) == 1

        def no_internet():
            raise OSError("no internet")
        sound.SpeechFinder, sound.known_clear = no_internet, lambda x: [(1.0, 5.0)] if x is a else None
        told.clear()
        assert set(pipeline._listen([a, b, c], None, lambda: None, None, told.append)) == {a.key}     # (known already)
        assert "GX010001" in told[0] and "GX010002" in told[0] and "GX010000" not in told[0]
    finally:
        sound.SpeechFinder, sound.clear_speech, sound.known_clear = keep


# ---------------------------------------------------------------------------------- cutting
def shot(c: Clip, start: float, end: float, score: float, kind="pick", said=None, voices=None) -> edit.EditShot:
    times = np.arange(0, c.duration, 0.5)
    s = edit.EditShot(c, start, end, score, "test", [], [], Path("x.jpg"), kind, times, np.full(len(times), score))
    s.auto = kind == "pick"
    if said:
        s.talk = s.whole_talk = to_camera.cut(tuple(said), voices or said, c.duration)
        s.voices = voices or said
        s.start, s.end = s.talk.start, s.talk.end
        s.pick_start, s.pick_end = s.start, s.end
    return s


def sentences(rng, at: float, n: int) -> list[tuple[float, float]]:
    out = []
    for _ in range(n):
        b = at + rng.uniform(0.6, 5.0)
        out.append((round(at, 2), round(b, 2)))
        at = b + rng.uniform(0.3, 1.8)
    return out


def random_edit(rng, style=None) -> edit.Edit:
    """Clips with someone talking, and other moments beside them."""
    shots = []
    for i in range(rng.randint(2, 7)):
        c = clip(f"GX01{i:04d}.MP4", duration=rng.uniform(40, 120))
        c.recorded = datetime(2026, 9, 12, 14, i * 3)
        at = rng.uniform(0.2, 6)
        while at < c.duration - 12:
            if rng.random() < 0.5:
                said = [x for x in sentences(rng, at, rng.randint(1, 5)) if x[1] < c.duration - 0.2]
                if sum(b - a for a, b in said) >= to_camera.LEAST:
                    shots.append(shot(c, 0, 1, rng.uniform(7, 9), said=said))
                    at = shots[-1].end
            else:
                L = rng.uniform(3, 6)
                shots.append(shot(c, at, at + L, rng.uniform(5, 9), rng.choice(("pick", "pick", "extra"))))
                at += L
            at += rng.uniform(1.0, 12.0)
    return edit.Edit(shots, style=style or rng.choice(list(styles.PRESETS.values()) + [DISSOLVES]))


def sound_cuts(e: edit.Edit) -> None:
    """Nobody is cut off in the middle of a sentence, and no footage is used twice."""
    act = e.active()
    d = [0.0] + [j.duration for j in e.joins()] + [0.0]
    for k, s in enumerate(act):
        if s.talk is not None and not s.locked:
            assert s.start <= s.talk.start + 1e-6 and s.end >= s.talk.end - 1e-6, (s.start, s.end, s.talk)
            assert s.speed == 1.0 and set(s.talk.said) <= set(s.whole_talk.said)
            assert s.start >= 0 and s.end <= s.clip.duration + 1e-6, (s.start, s.end, s.clip.duration)
            alone = [o for o in act if o is not s and o.clip is s.clip]
            if not alone:                                    # room for the transitions where the clip has it
                assert s.start <= max(0.0, s.talk.start - d[k]) + 1e-3, (k, s.start, s.talk, d)
                assert s.end >= min(s.clip.duration, s.talk.end + d[k + 1]) - 1e-3, (k, s.end, s.talk, d)
        for o in act[k + 1:]:
            assert o.clip is not s.clip or o.start >= s.end - 1e-6 or s.start >= o.end - 1e-6, (s, o)
    for a, b, j in zip(act, act[1:], e.joins()):
        if a.talk and b.talk and a.clip is b.clip:
            assert j.duration == 0


def test_whole_sentences_at_any_length():
    rng = random.Random(7)
    hit = half = 0
    for i in range(250):
        e = random_edit(rng)
        edit.fit(e)
        assert all(s.enabled for s in e.shots if s.talk), "all the good moments: everyone who talks is in"
        assert all(s.talk == s.whole_talk for s in e.shots if s.talk)
        sound_cuts(e)
        assert near(edit.picks_length(e), e.total(), 0.01), (edit.picks_length(e), e.total())
        e.length_mode, e.target = "target", rng.randint(8, 150)
        if rng.random() < 0.4:
            e.beats, e.on_beat = made_up_beats(rng.choice((90, 120, 128))), True
            e.order = rng.choice(("time", "music"))
        edit.fit(e)
        sound_cuts(e)
        off = e.total() - e.target
        if abs(off) > 0.06:                                  # said so in the window
            assert e.unfit or e.shortfall > 0, (i, off)
        hit += abs(off) <= 0.06
        talk = sum(s.talk.end - s.talk.start for s in e.active() if s.talk)
        half += talk <= e.target / 2 + 1e-6
    assert hit > 200 and half > 150, (hit, half)
    print(f"     ({hit} of 250 to the second; talking takes up more than half in {250 - half}, with too little else)")


def test_a_set_length_leaves_room_for_the_rest():
    c = [clip(f"GX01{i:04d}.MP4") for i in range(8)]
    for i, x in enumerate(c):
        x.recorded = datetime(2026, 9, 12, 14, i)
    said = [(5.0, 10.0), (10.5, 15.0), (15.5, 21.0), (21.6, 30.0)]
    e = edit.Edit([shot(c[0], 0, 1, 8.0, said=said)] + [shot(x, 20, 26, 6.0) for x in c[1:]], style=styles.PRESETS["upbeat"])
    e.length_mode, e.target = "target", 30
    edit.fit(e)
    talk = next(s for s in e.active() if s.talk)
    assert talk.length <= 15 and 1 <= len(talk.talk.said) < 4 and near(e.total(), 30, 0.05), (talk, e.total())
    # With hardly anything else to show, more of it than half.
    few = edit.Edit([shot(c[0], 0, 1, 8.0, said=said), shot(c[1], 20, 24, 6.0)], style=styles.PRESETS["quick"])
    few.length_mode, few.target = "target", 24
    edit.fit(few)
    assert next(s for s in few.active() if s.talk).length > 14, few.total()
    e.target = 50                                            # room for all of it
    edit.fit(e)
    assert next(s for s in e.active() if s.talk).talk.said == tuple(said) and near(e.total(), 50, 0.05), e.total()


def test_by_hand_it_is_a_shot_like_any_other():
    rng = random.Random(3)
    for _ in range(60):
        e = random_edit(rng)
        edit.fit(e)
        s = rng.choice([x for x in e.active() if x.talk] or e.active())
        others = [(o, o.start, o.end) for o in e.active() if o is not s]
        a, b = s.start, s.end
        edit.by_hand(e, s, lambda: edit.pull(s, a + 0.4, b - 0.5))
        assert (s.start, s.end) == (a + 0.4, b - 0.5) and s.locked
        assert all((o.start, o.end) == (x, y) for o, x, y in others)
        edit.by_hand(e, s, lambda: edit.let_go(s), afresh=True)
        assert near(s.start, a, 1e-6) and near(s.end, b, 1e-6)
        edit.by_hand(e, s, lambda: setattr(s, "user", False))
        assert s not in e.active()
        edit.by_hand(e, s, lambda: setattr(s, "user", None))
        sound_cuts(e)


def test_nothing_is_said_under_a_transition_after_changes_by_hand():
    """The transitions go by the place in the video: leaving out one shot gives the later ones other neighbours."""
    rng = random.Random(11)
    changed = alone = 0
    for i in range(120):
        e = random_edit(rng, rng.choice([styles.PRESETS[k] for k in ("calm", "balanced", "upbeat")]))
        if rng.random() < 0.5:
            e.beats, e.on_beat = made_up_beats(rng.choice((90, 120))), True
        edit.fit(e)
        for _ in range(4):
            mixed = edit.transitions(e)
            was = {id(s): (s.start, s.end) for s in e.active()}
            s = rng.choice(e.shots)
            edit.by_hand(e, s, lambda: setattr(s, "user", not s.enabled))
            sound_cuts(e)
            for o in e.active():
                if o.talk is not None and id(o) in was and mixed[id(o)] == edit.transitions(e)[id(o)]:
                    assert (o.start, o.end) == was[id(o)], "its transitions are the same, and so is it"
                    alone += 1
                elif o.talk is not None and id(o) in was:
                    changed += 1
    assert changed > 100 and alone > 100, (changed, alone)
    # At another speed they take more of the clip, or less.
    c = [clip(f"GX01{i:04d}.MP4") for i in range(3)]
    for i, x in enumerate(c):
        x.recorded = datetime(2026, 9, 12, 14, i)
    e = edit.Edit([shot(c[0], 10, 15, 7.0), shot(c[1], 0, 1, 8.0, said=[(20.0, 26.0)]), shot(c[2], 10, 15, 7.0)], style=DISSOLVES)
    edit.fit(e)
    talk, d = e.active()[1], e.joins()[0].duration
    assert d > 0 and near(talk.start, talk.talk.start - d, 1e-6) and near(talk.end, talk.talk.end + d, 1e-6)
    edit.by_hand(e, talk, lambda: edit.set_speed_by_hand(e, talk, 1.5))
    assert near(talk.start, talk.talk.start - 1.5 * d, 1e-6) and near(talk.end, talk.talk.end + 1.5 * d, 1e-6), (talk, d)
    # With a song, the transitions last whole beats.
    mixed, e.beats, e.on_beat = edit.transitions(e), made_up_beats(90), True
    edit.keep(e, beats_moved=True, mixed=mixed)
    d2 = e.joins()[0].duration
    assert abs(d2 - d) > 0.05 and near(talk.start, talk.talk.start - 1.5 * d2, 1e-6), (d, d2, talk)


def test_talking_is_not_slowed_down():
    from reelcut import speed
    c = clip()
    c.fps = 119.88
    said = [(5.0, 9.0)]
    e = edit.Edit([shot(c, 0, 1, 8.0, said=said), shot(c, 30, 35, 7.0)], style=styles.PRESETS["quick"])
    e.slow_high_rate, e.slow_speech, e.speech = True, True, {c.key: said}
    edit.fit(e)
    talk, other = e.active()
    assert talk.speed == 1.0 and other.speed == speed.SLOW, (talk.speed, other.speed)
    edit.by_hand(e, talk, lambda: edit.set_speed_by_hand(e, talk, 0.5))      # (unless one wants it)
    assert talk.speed == 0.5 and near(talk.length, 2 * (talk.end - talk.start), 1e-6)


def test_the_choice_is_saved():
    base = random_edit(random.Random(5))
    edit.fit(base)
    clips = list({s.clip.key: s.clip for s in base.shots}.values())

    def saved(talking):
        base.talking = talking
        d = project.snapshot(base, clips, "dogs", None, (1920, 1080), "hevc", "normal", t.HOME / "x.mp4", [])
        project.save(d, t.HOME / "x.reelcut")
        return project.load(t.HOME / "x.reelcut")
    for talking in (True, False):
        s = saved(talking)
        assert s.talking is talking and not s.before_talking
    # Its moments are those an older version chose: still so after opening and saving it again.
    s = saved(None)
    assert s.before_talking
    again, _ = project.restore(base, clips, s, {i: c.path for i, c in enumerate(clips)})
    assert again.talking is None


# ---------------------------------------------------------------------------------- the window
class Finder:
    """A stand-in for the speech finder: whatever is loud is speech."""
    def chances(self, samples, cancel=None):
        n = len(samples) // sound.CHUNK
        loud = np.abs(samples[:n * sound.CHUNK]).reshape(n, sound.CHUNK).max(axis=1) > 0.02
        return loud.astype(np.float32)


def answer(self, model, images, text, timeout=300, schema=None, system=None, sure=False):
    """Someone talks to the camera in the 25-second clip, from 0 to 15 s; nothing much happens in it otherwise."""
    if schema is ai.SAME_SCHEMA:
        return {"message": {"content": json.dumps({"first": "a", "second": "b", "same": False})}}
    if schema is not ai.SCHEMA_GROUND:
        return {"message": {"content": json.dumps({"interest": 8, "description": "as before", "problems": []})}}
    talks = "clip 0:25 long" in text and int(text.split("from 0:")[1][:2]) < 14
    return {"message": {"content": json.dumps({
        "who": "a man", "face": ["to camera" if talks else "none"] * 3, "speaking": talks, "covered": False,
        "description": "a man talks" if talks else "a view", "interest": 3 if "0:25 long" in text else 8,
        "problems": []})}}


def make_clips() -> list[Path]:
    out, busy = [], []
    (t.HOME / "clips").mkdir(exist_ok=True)
    for n, (seconds, volume) in enumerate(((25, "(between(t,2,8)+between(t,8.8,13))*0.5"), (20, "between(t,3,9)*0.5"),
                                           (20, "0"))):
        f = t.HOME / "clips" / f"talk{n + 1}.mp4"
        busy.append(subprocess.Popen(
            [str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "lavfi", "-i",
             f"mandelbrot=s=1600x900:r=1:start_scale=0.0{n + 1}:end_scale=0.0{n + 1}:maxiter=300",
             "-f", "lavfi", "-i", f"sine=f=300:d={seconds}",
             "-vf", f"loop=-1:1,fps=30,crop=1280:720:x='n/6':y='n/9',trim=duration={seconds},setpts=PTS-STARTPTS",
             "-af", f"volume='{volume}':eval=frame", "-frames:v", str(30 * seconds), "-pix_fmt", "yuv420p",
             "-c:v", "h264_nvenc", "-g", "15", "-c:a", "aac", str(f)]))
        out.append(f)
    assert not any(p.wait(60) for p in busy)
    for n, f in enumerate(out):
        os.utime(f, (1.7e9 + n * 60, 1.7e9 + n * 60))
    return out


def in_the_window():
    ai.OllamaServer.chat = answer
    sound.SpeechFinder = Finder
    ai.OllamaServer.installed = lambda self: ["qwen3-vl:4b-instruct"]
    clips = make_clips()
    w = t.window()
    w._add_paths(clips)
    t.wait(lambda: len(w.clips) == 3 and w.go_btn.isEnabled(), "the clips")
    w.start_analysis()

    def calm():
        return t.quiet(w) and not w._repick_timer.isActive() and not w._picking and not w.note_timer.isActive()
    t.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and calm(), "the first edit", 240)

    def talks():
        return [(s.clip.path.name, round(s.talk.start, 1), round(s.talk.end, 1)) for s in w.edit.active() if s.talk]
    assert talks() == [("talk1.mp4", 1.7, 13.5)], talks()    # (the voice in the second clip: nobody is seen)
    assert w.talk_box.isVisibleTo(w.option_tabs.widget(0)) and w.talk_box.isChecked()
    assert "1 of someone talking to the camera" in w.length_info.text(), w.length_info.text()
    w.grab().save(str(t.HOME / "talking.png"))
    talk = next(s for s in w.edit.active() if s.talk)
    assert w.strip.tags[id(talk)] == "Talking to the camera"
    print("ok   the clip where someone talks is in, from before the first word to after the last")

    w.talk_box.click()
    t.wait(calm, "the moments without it")
    assert talks() == [] and not w.analysis.settings.talking and not w.talk_box.isHidden() and w.edit.talking is False
    assert not any(s.clip.path.name == "talk1.mp4" for s in w.edit.active())        # (a 3 of 10, as the AI gave it)
    w._undo()
    t.wait(calm, "undo")
    assert talks() == [("talk1.mp4", 1.7, 13.5)] and w.talk_box.isChecked() and w.analysis.settings.talking
    w._redo()
    t.wait(calm, "redo")
    assert talks() == [] and not w.talk_box.isChecked()
    print("ok   one tick leaves it out, and Undo brings it back")

    # Saved with the edit; the next video starts with the last choice.
    t.wait(lambda: w._kept == w._edit_now(), "the edit being saved", 10)
    assert w.close()
    w = t.window()
    assert not w.talk_box.isChecked()
    w.talk_box.setChecked(True)
    w.last_btn.click()
    t.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and calm(), "the edit coming back")
    assert talks() == [] and not w.talk_box.isChecked() and "older" not in w.folder_label.text()
    w.talk_box.click()
    t.wait(calm, "the talking again")
    assert talks() == [("talk1.mp4", 1.7, 13.5)]
    w.sound_box.setCurrentIndex(w.sound_box.findData("off"))
    t.wait(calm, "no clip sound")
    assert "nobody hears what is said" in w.sound_note.text(), w.sound_note.text()
    w.sound_box.setCurrentIndex(w.sound_box.findData("speech"))
    t.wait(calm, "the clip sound")
    t.wait(lambda: w._kept == w._edit_now(), "the edit being saved", 10)
    assert w.close()
    print("ok   the choice is saved with the edit")

    # An edit saved by an older version: the same moments as then when its answers are there, and it says so.
    file = project.open_edit_file()
    d = json.loads(file.read_text(encoding="utf-8"))
    del d["talking"]
    old = ai.Scorer(ai.OllamaServer(), "qwen3-vl:4b-instruct", d["interests"], ground=False)
    s = pipeline.Settings(interests=d["interests"])
    for f in clips:
        c = media.probe(f)
        st = pipeline.stills.pull(c)
        for g in picker.plan_groups(c, st, s.every, s.group):
            old.score(c, f"{st.times[g.indices[0]]:.3f}", [st.files[i] for i in g.indices], g.start, g.end)
    file.write_text(json.dumps(d), encoding="utf-8")
    w = t.window()
    w.last_btn.click()
    t.wait(lambda: w.edit is not None and w.pages.currentIndex() == 2 and calm(), "the older edit coming back")
    assert not w.analysis.scorer.ground and w.talk_box.isHidden() and w.edit.talking is None
    assert "an older reelcut chose its moments" in w.folder_label.text().lower(), w.folder_label.text()
    w.close()
    print("ok   an edit from an older version opens with the moments it had")
    assert not t.problems and not t.boxes, (t.problems, t.boxes)


if __name__ == "__main__":
    try:
        tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
        for x in tests:
            x()
            print("ok  ", x.__name__)
        in_the_window()
        print("All checks passed")
    finally:
        shutil.rmtree(t.HOME, ignore_errors=True)
