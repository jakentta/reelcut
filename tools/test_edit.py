"""Tests for fitting the edit to a length or a song, with made-up shots (no clips, no AI).

    python tools/test_edit.py
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import edit  # noqa: E402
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


def make(n_picks: int = 10) -> edit.Edit:
    shots = []
    for i in range(n_picks):
        c = clip(i)
        shots.append(shot(c, 20, 26, 6 + i * 0.2, good=(10, 40)))
        shots.append(shot(c, 50, 56, 5.0, "extra", good=(45, 65)))
    return edit.Edit(shots)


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
    e = edit.Edit(shots, length_mode="target", target=40)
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


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
