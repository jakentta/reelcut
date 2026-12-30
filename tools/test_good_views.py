"""Tests that good views filmed by hand are told from dull ones, by a second question to the AI, and that this changes nothing
else: footage from a drone, people, someone talking to the camera, and edits saved before. With made-up answers, then with the
real window, made-up clips and a stand-in for the AI, in a throw-away folder.

    python tools/test_good_views.py
"""
import json
import math
import shutil
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import test_open_edit as t                                  # (first: it sets the throw-away folder)
from reelcut import ai, edit, paths, picker, pipeline, project, stills, styles, technical
from reelcut.media import Clip

GOOD = dict(people=False, photo=True, beautiful=True, stands_out=True, ordinary=False, spoiled=False)
DULL = dict(people=False, photo=False, beautiful=False, stands_out=False, ordinary=True, spoiled=True)
HIGH, LOW = 7.8, 3.2        # their scores when the AI is 99 % sure of each answer


def clip(name="GX010001.MP4", camera="GoPro", seconds=30.0) -> Clip:
    return Clip(Path("X:/") / name, seconds, 3840, 2160, 30, "h", "yuv", 8, "", "", "", camera, datetime(2026, 9, 12), 1, 1, audio=True)


def reply(answers: dict, chances: dict | None = None) -> dict:
    """What the AI engine sends: the answers as text, and how likely each word of them was."""
    out = {"message": {"content": json.dumps(answers)}}
    if chances is None:
        return out
    words = [{"token": "{", "logprob": 0.0, "top_logprobs": []}]
    for i, (k, v) in enumerate(answers.items()):
        p = chances.get(k, 0.99 if v else 0.01)
        words += [{"token": x} for x in ((', "' if i else '"'), k[:3], k[3:], '":')]
        words.append({"token": " true" if v else " false", "top_logprobs": [
            {"token": " true", "logprob": math.log(p)}, {"token": " false", "logprob": math.log(1 - p)},
            {"token": " maybe", "logprob": -9.0}]})
    return {**out, "logprobs": words + [{"token": "}"}]}


def test_how_sure_it_is():
    sure = ai.how_sure(reply(GOOD, {"photo": 0.7, "ordinary": 0.2}))
    assert abs(sure["photo"] - 0.7) < 1e-4 and abs(sure["ordinary"] - 0.2) < 1e-4 and sure["beautiful"] == 0.99, sure
    assert ai.how_sure(reply(DULL)) == {k: float(v) for k, v in DULL.items()}           # (it doesn't tell: yes is 1, no is 0)
    for bad in ({}, {"message": {"content": "{\"people\": fal"}}, {"message": {"content": "[true]"}}):
        assert ai.how_sure(bad) == {} and ai.view_score(ai.how_sure(bad)) is None


def test_the_score_of_a_view():
    def score(**p):
        return ai.view_score(ai.how_sure(reply(GOOD, p)))
    best, worst = ai.view_score(ai.how_sure(reply(GOOD))), ai.view_score(ai.how_sure(reply(DULL)))
    assert best == 8.5 and worst == 2.5, (best, worst)
    # The surer it is, the higher: two views with the same plain answers aren't the same.
    assert best > score(photo=0.9) > score(photo=0.6) > score(photo=0.4) > score(photo=0.4, spoiled=0.9) > worst
    assert ai.view_score(ai.how_sure(reply({**GOOD, "people": True}))) is None
    assert ai.view_score({k: 0.5 for k in GOOD}) == ai.VIEW_MIDDLE
    assert ai.view_score({"people": 0.0, "photo": 1.0}) is None                         # (half an answer)


class Server:
    """A stand-in for the AI engine. `first`: its answer to the question about everything not from a drone."""
    def __init__(self, first: dict, view: dict):
        self.first, self.view, self.asked = first, view, []

    def start(self):
        pass

    def chat(self, model, images, text, timeout=300, schema=None, system=None, sure=False):
        self.asked.append("view" if schema is ai.SCHEMA_VIEW else "first" if schema is ai.SCHEMA_GROUND else "drone")
        if schema is ai.SCHEMA_VIEW:
            assert sure and len(images) == 1 and system == ai.SYSTEM_VIEW
            return reply(self.view, {})
        assert not sure
        return reply(self.first)


def look(c: Clip, first: dict, view: dict = GOOD, views: bool = True, key: str = "0.000"):
    """One look at a clip: the verdict, what was asked, and who asked."""
    server = Server({"who": "x", "face": ["none"] * 3, "speaking": False, "covered": False, "description": "a view",
                     "problems": [], "interest": 6, **first}, view)
    scorer = ai.Scorer(server, "m", "mountains", views=views)
    (paths.cache_dir() / c.key).mkdir(parents=True, exist_ok=True)
    return scorer.score(c, key, [Path(f"{i}.jpg") for i in range(3)], 0.0, 3.0), server.asked, scorer


def test_when_it_is_asked():
    keep = ai.Scorer._image
    ai.Scorer._image = lambda self, f: f.name.encode()
    try:
        n = iter(range(100, 200))

        def new(**k):
            return clip(f"GX010{next(n)}.MP4", **k)
        v, asked, scorer = look(c := new(), {"problems": [ai.NOBODY_THERE, "too dark"]})
        assert asked == ["first", "view"] and v.interest == HIGH and v.raw_interest == 6 and v.problems == ["too dark"], (v, asked)
        assert look(new(), {}, DULL)[0].interest == LOW
        # Kept: neither is asked again, and an older version can read all of its own file.
        v2, asked, _ = look(c, {})
        assert v2 == v and asked == []
        old = json.loads(scorer._cache_file(c).read_text())["0.000"]
        assert old["interest"] == 6 and ai.NOBODY_THERE in old["problems"] and set(old) == set(ai.Verdict.__dataclass_fields__)
        # People, a face near the camera, someone speaking, a covered lens, or what the viewer asked for: as before.
        v, asked, _ = look(new(), {}, {**GOOD, "people": True})
        assert v.interest == 6 and asked == ["first", "view"]
        # Somebody in it, whom the second question misses: it can only gain by that.
        for words, view, score in (("A cyclist passes a long wall.", DULL, 6), ("Two cats on a roof", DULL, 6),
                                   ("Someone rows across a lake", GOOD, HIGH), ("A mandarin tree by the road", DULL, LOW)):
            v, asked, _ = look(new(), {"description": words}, view)
            assert v.interest == score and asked == ["first", "view"], (words, v)
        for first, score in (({"face": ["none", "to camera", "none"]}, 6), ({"speaking": True}, 6), ({"covered": True}, 1),
                             ({"interest": 7}, 7), ({"interest": 9}, 9)):
            v, asked, _ = look(new(), first)
            assert v.interest == score and asked == ["first"], (first, v, asked)
        # Never of a drone's clips.
        v, asked, scorer = look(d := new(camera="DJI Mini4 Pro"), {})
        assert v.interest == 6 and asked == ["drone"] and not scorer._view_file(d).exists() and scorer.seen_all(d)
        # An edit from before: the scores it had, with nothing asked; and as good as new when looked at anew.
        v, asked, before = look(c, {}, views=False)
        assert v.interest == 6 and asked == [] and list(before.load(c)) == ["0.000"]
        v, asked, _ = look(e := new(), {}, views=False)
        now = ai.Scorer(None, "m", "mountains")
        assert asked == ["first"] and now.load(e) == {} and not now.seen_all(e)          # (one more thing to ask)
        v, asked, _ = look(e, {})
        assert asked == ["view"] and v.interest == HIGH and list(now.load(e)) == ["0.000"] and now.seen_all(e)
        assert not ai.Scorer(None, "m", "mountains", ground=False).views                      # (version 0.15 had neither)
    finally:
        ai.Scorer._image = keep


def test_the_best_view_of_a_clip_is_picked():
    c = clip(seconds=39.0)
    times = [0.5 * i for i in range(78)]
    st = stills.Stills(times, [Path(f"{i:05d}.jpg") for i in range(78)])
    checks = [technical.StillCheck(t=x, sharp=100.0, bright=120.0, clipped_hi=0.0, clipped_lo=0.0, dx=0.0, change=0.0) for x in times]
    groups = picker.plan_groups(c, st, 1.0, 3)
    for g in groups:                                       # (all sixes before: then it is the first stretch there is)
        g.verdict = ai.Verdict(interest=8.2 if 21 <= g.start < 30 else 4.8, raw_interest=6, description="a view", faces=[False] * 3)
    r = picker.score_clip(c, st, checks, technical.judge(checks), groups)
    picker.pick_moments(r, st)
    m, = r.moments
    assert m.start >= 21 and m.end <= 33 and m.score > 7.5, m


# ---------------------------------------------------------------------------------- the window
asked = []


def answer(self, model, images, text, timeout=300, schema=None, system=None, sure=False):
    """Every clip is one long view that gets a 6. The second question likes only what comes late in it: the stand-in
    is asked in order, look by look, so it counts them."""
    if schema is ai.SAME_SCHEMA:
        return reply({"first": "a", "second": "b", "same": False})
    asked.append("view" if schema is ai.SCHEMA_VIEW else "first")
    if schema is ai.SCHEMA_VIEW:
        return reply(GOOD if asked.count("view") % 7 in (5, 6) else DULL, {})
    return reply({"who": "nobody", "face": ["none"] * 3, "speaking": False, "covered": False, "description": "a view",
                  "problems": [], "interest": 6})


def in_the_window():
    ai.OllamaServer.chat = answer
    clips = t.make_clips()

    def calm(w):
        return w.edit is not None and w.pages.currentIndex() == 2 and t.quiet(w)

    def moments(w):
        return sorted((s.clip.path.name, round(s.start, 3), round(s.end, 3)) for s in w.edit.shots)
    file = project.open_edit_file()

    # As version 0.24 did it: made, and saved without a word about views.
    real = pipeline.analyse_clips
    pipeline.analyse_clips = lambda c, s, **k: real(c, replace(s, before_views=True), **k)
    w = t.window()
    w._add_paths(clips)
    t.wait(lambda: len(w.clips) == 3 and w.go_btn.isEnabled(), "the clips")
    w.start_analysis()
    t.wait(lambda: calm(w), "the edit as it was made before")
    pipeline.analyse_clips = real
    before = moments(w)
    t.wait(lambda: file.exists() and w._kept == w._edit_now(), "the edit being saved", 10)
    assert w.close() and "view" not in asked and len(asked) == 21, asked
    d = json.loads(file.read_text(encoding="utf-8"))
    assert "views_judged" not in d
    asked.clear()

    # Opened by this one: the same moments, the AI isn't asked a thing, and it says so. Saved again, still so.
    for _ in range(2):
        w = t.window()
        assert not any(w.seen.values())        # (the first page: the clips would be looked at once more for a new edit)
        w.last_btn.click()
        t.wait(lambda: calm(w), "the older edit coming back")
        assert moments(w) == before and asked == [] and not w.analysis.scorer.views, (moments(w), before, asked)
        assert not any(s.note for s in w.edit.shots), [s.note for s in w.edit.shots]        # (none that no moment matches)
        assert "an older reelcut chose its moments" in w.folder_label.text().lower(), w.folder_label.text()
        assert w.close()
        assert "views_judged" not in json.loads(file.read_text(encoding="utf-8"))
    print("ok   an edit from an older version opens with the moments it had")

    # Started afresh: only the second question is asked, once a look, and the best views come out.
    w = t.window()
    w.last_btn.click()
    t.wait(lambda: calm(w), "the older edit")
    w._afresh()
    t.wait(lambda: calm(w) and w.analysis.scorer.views, "the moments chosen anew")
    assert set(asked) == {"view"} and len(asked) == 21, asked
    now = moments(w)
    assert now != before and all(a >= 11 for _, a, _ in now), (before, now)
    t.wait(lambda: w._kept == w._edit_now(), "the edit being saved", 10)
    assert w.close() and json.loads(file.read_text(encoding="utf-8"))["views_judged"] is True
    print("ok   a new edit has the best views, after one more question")

    asked.clear()
    w = t.window()
    t.wait(lambda: len(w.seen) == 3 and all(w.seen.values()), "the first page")
    w.last_btn.click()
    t.wait(lambda: calm(w), "the new edit coming back")
    assert moments(w) == now and asked == [] and w.analysis.scorer.views
    assert "older reelcut" not in w.folder_label.text().lower(), w.folder_label.text()
    w.close()
    print("ok   and opens again as it was")
    assert not t.problems and not t.boxes, (t.problems, t.boxes)


def test_what_is_saved():
    e = edit.Edit([], style=styles.PRESETS["balanced"])
    for views in (True, False):
        e.views_judged = views
        d = project.snapshot(e, [], "mountains", None, (1920, 1080), "hevc", "normal", t.HOME / "x.mp4", [])
        project.save(d, t.HOME / "x.reelcut")
        assert project.load(t.HOME / "x.reelcut").before_views is not views and ("views_judged" in d) is views


if __name__ == "__main__":
    try:
        for x in [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]:
            x()
            print("ok  ", x.__name__)
        in_the_window()
        print("All checks passed")
    finally:
        shutil.rmtree(t.HOME, ignore_errors=True)
