"""Tests for the moment picker, with made-up scores (no clips, no AI needed).

    python tools/test_picker.py
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import ai, picker, styles  # noqa: E402
from reelcut.media import Clip  # noqa: E402
from reelcut.stills import Stills  # noqa: E402
from reelcut.technical import TechVerdict  # noqa: E402


def fake_clip(duration: float, name: str = "DJI_20260912140045_0032_D.MP4", camera: str = "DJI Mini4 Pro") -> Clip:
    return Clip(path=Path(name), duration=duration, width=3840, height=2160, fps=59.94, codec="hevc",
                pix_fmt="yuv420p10le", bit_depth=10, transfer="arib-std-b67", primaries="bt2020",
                matrix="bt2020nc", camera=camera, recorded=datetime(2026, 9, 12, 14, 0, 45),
                size=1, mtime_ns=1)


def fake_stills(duration: float, step: float = 0.5005) -> Stills:
    times, t = [], 0.0
    while t < duration:
        times.append(round(t, 4))
        t += step
    return Stills(times, [Path(f"{i:05d}.jpg") for i in range(len(times))])


def test_groups_cover_every_moment():
    # The bug this guards against: tiny gaps between groups gave some stills the wrong score.
    clip = fake_clip(74.7)
    st = fake_stills(74.7)
    groups = picker.plan_groups(clip, st, every=1.0, size=3)
    assert groups[0].start == 0.0 and abs(groups[-1].end - clip.duration) < 1e-9
    for a, b in zip(groups, groups[1:]):
        assert a.end == b.start, (a, b)
    for t in st.times:
        owners = [g for g in groups if g.start <= t < g.end]
        assert len(owners) == 1, (t, owners)


def test_best_stretch_and_takeoff():
    clip = fake_clip(60.0)
    st = fake_stills(60.0)
    groups = picker.plan_groups(clip, st, every=1.0, size=3)
    for g in groups:
        mid = (g.start + g.end) / 2
        if mid < 9:
            g.verdict = ai.Verdict(interest=1, description="car bonnet", problems=["take-off or landing"])
        elif 30 <= mid < 40:
            g.verdict = ai.Verdict(interest=8, description="lone tree in canola")
        else:
            g.verdict = ai.Verdict(interest=5, description="fields")
    tech = [TechVerdict(1.0, []) for _ in st.times]
    res = picker.score_clip(clip, st, [], tech, groups)
    assert all(s <= 1.0 for t, s in zip(res.times, res.scores) if t < 8.5)
    lo, hi = styles.PRESETS["balanced"].lengths
    best = picker._best_window(__import__("numpy").array(res.times), __import__("numpy").array(res.scores),
                               clip.duration, lo, hi, [])
    _, raw, start, end = best
    high = [g for g in groups if g.verdict.interest == 8]
    assert high[0].start - 0.3 <= start and end <= high[-1].end + 0.3, (start, end)
    assert lo <= end - start <= hi
    assert raw > 7.5


def test_nothing_good_is_left_out():
    clip = fake_clip(30.0)
    st = fake_stills(30.0)
    groups = picker.plan_groups(clip, st, every=1.0, size=3)
    for g in groups:
        g.verdict = ai.Verdict(interest=3, description="plain ground")
    res = picker.score_clip(clip, st, [], [TechVerdict(1.0, []) for _ in st.times], groups)
    picker.pick_moments(res, st, styles.PRESETS["balanced"].lengths)
    assert res.skipped and not res.moments


def test_where_text():
    assert "first seconds" in ai.where_text(0.0, 2.5, 74.7)
    assert "last seconds" in ai.where_text(72.0, 74.7, 74.7)
    assert "seconds of the clip" not in ai.where_text(30.0, 33.0, 74.7)


def test_is_drone():
    assert fake_clip(10).is_drone
    assert not fake_clip(10, "GX010123.MP4", "GoPro HERO11").is_drone
    assert not fake_clip(10, "DJI_0001.MP4", "DJI OsmoAction2").is_drone



def test_repeats_need_every_pair_to_agree():
    """A picture the AI calls "the same" as unrelated ones doesn't chain them into one group: at the
    pool, chaining through one such picture made 15 of 22 moments repeats of one shot."""
    clip = fake_clip(60)
    ms = [picker.Moment(clip, i * 5.0, i * 5.0 + 2, score, f"moment {i}", [], [], Path(f"{i}.jpg"), [])
          for i, score in enumerate((9, 8, 7, 6, 5, 4))]
    # 0, 1 and 2 show the same thing; 3 is "the same" as 0, 4 and 5, which have nothing in common
    same = {(0, 1), (0, 2), (1, 2), (0, 3), (3, 4), (3, 5)}
    real = picker.candidate_pairs
    picker.candidate_pairs = lambda moments: [(i, j, 0.5, 0.0) for i in range(len(moments))
                                              for j in range(i + 1, len(moments))]
    try:
        picker.mark_repeats(ms, same=lambda x, y: tuple(sorted((ms.index(x), ms.index(y)))) in same)
    finally:
        picker.candidate_pairs = real
    out = [i for i, m in enumerate(ms) if m.repeat_of is not None]
    assert out == [2] and ms[2].repeat_of is ms[0], out      # (as a chain: 2, 3, 4 and 5)


def test_a_new_clip_is_a_new_shot_unless_from_a_drone():
    """A drone that stops filming and starts again flies on the same way; someone with an action
    camera who does that means to start a new shot."""
    from dataclasses import replace
    from datetime import timedelta
    from reelcut import views
    v = views.Views({})
    for camera, name, carries_on in (("GoPro HERO11", "GX01165{}.MP4", False), ("DJI Mini4 Pro", "DJI_{}.MP4", True)):
        a = fake_clip(20, name.format(4), camera)
        b = replace(fake_clip(20, name.format(5), camera), recorded=a.recorded + timedelta(seconds=25))
        assert v.same(a, 18.0, b, 5.0) == carries_on, camera       # 12 s apart, in two clips
        assert v.same(a, 2.0, a, 14.0), camera                     # 12 s apart in one clip: carried on
        assert v.same(a, 18.0, b, 2.0), camera                     # under 10 s apart: always


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
