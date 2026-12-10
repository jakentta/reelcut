"""Tests for steadying shaky shots (reelcut/steady.py).

    python tools/test_steady.py

The last test makes a small shaky clip (a still picture moved about by ffmpeg), lets Reelcut
steady it and measures how much shake is left: about 15 seconds.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import media, paths, proxies, render, steady  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="reelcut-steady-"))
paths.cache_dir = lambda: TMP / "cache"          # keep the test's preview copies out of the real cache
FPS = 30000 / 1001


def motion(x_px, y_px=None, left=None, right=None, seconds=20.0):
    """A Motion from the picture's path in 4K pixels (functions of time); the halves move alike
    unless given."""
    t = np.arange(int(seconds * FPS)) / FPS
    x = np.array([x_px(v) for v in t]) / steady.UNIT[0]
    y = np.array([y_px(v) for v in t]) / steady.UNIT[1] if y_px else np.zeros_like(t)
    whole = np.stack([np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])], 1)
    lh = whole if left is None else left(t)
    rh = whole if right is None else right(t)
    return steady.Motion(t, x, y, np.ones(len(t), bool), lh.copy(), rh.copy())


def test_a_steady_shot_is_left_as_filmed():
    m = motion(lambda t: 30 * t)                  # a slow, smooth pan
    st = steady.for_shot(m, 2, 12)
    assert st.known and not st.shakes and not st.steadied and st.zoom == 1.0, st


def test_a_shaky_shot_is_steadied():
    def shake(t):
        return 6 * np.sin(2 * np.pi * 2.3 * t) + 4 * np.sin(2 * np.pi * 3.7 * t + 1)
    m = motion(lambda t: 30 * t + shake(t), lambda t: 0.7 * shake(t + 0.4))
    st = steady.for_shot(m, 2, 12)
    assert st.shakes and st.steadied, st
    assert steady.LEAST_ZOOM <= st.zoom <= steady.MOST_ZOOM
    # The window moves with the shake, so the picture stays put.
    t = st.times + 2
    want = np.array([shake(v) for v in t]) / steady.UNIT[0]
    inner = slice(30, -30)
    assert np.corrcoef(st.dx[inner], want[inner])[0, 1] > 0.95
    assert abs(np.std(st.dx[inner]) / np.std(want[inner]) - 1) < 0.15
    # Never further than the enlarging leaves room for.
    room = (1 - 1 / st.zoom) / 2
    assert np.abs(st.dx).max() <= room + 1e-12 and np.abs(st.dy).max() <= room + 1e-12


def test_halves_moving_apart_is_not_shake():
    # Flying forward: the left half drifts left and the right half right, wobbling in opposite
    # directions (the near ground passing). The whole-frame fit sees no common shake.
    def wobble(t):
        return 8 * np.sin(2 * np.pi * 2.0 * t)
    t = np.arange(int(20 * FPS)) / FPS
    w = np.array([wobble(v) for v in t]) / steady.UNIT[0]
    step = np.diff(w, prepend=w[0])
    left = np.stack([-step, np.zeros_like(t)], 1)
    right = np.stack([step, np.zeros_like(t)], 1)
    m = motion(lambda v: 0.0, left=lambda _: left, right=lambda _: right)
    st = steady.for_shot(m, 2, 12)
    assert not st.shakes and not st.steadied, st


def test_fast_moves_are_not_judged():
    m = motion(lambda t: 1500 * t + 6 * np.sin(2 * np.pi * 2.3 * t))   # sweeping across fast
    st = steady.for_shot(m, 2, 12)
    assert not st.known and not st.steadied, st


def test_the_window_commands():
    t = np.arange(90) / FPS
    st = steady.Steady(5.0, 3.0, 1.04, t, 0.01 * np.sin(2 * np.pi * t), np.zeros_like(t))
    flt, size = steady.crop_filter(st, "st3", (1920, 1080), FPS, 3.0, TMP)
    cw, ch = size
    assert (cw, ch) == (1846, 1038), size              # 4 % smaller, even sizes
    m = __import__("re").search(r"sendcmd=f=(steady-\w+\.txt),crop@st3=w=1846:h=1038:x=(\d+):y=(\d+):exact=1", flt)
    assert m, flt
    lines = (TMP / m.group(1)).read_text().splitlines()
    assert lines[0].startswith("0.0000 crop@st3 x 37, crop@st3 y 21;"), lines[0]
    xs = [int(l.split(" x ")[1].split(",")[0]) for l in lines]
    assert max(xs) == 37 + 19 and min(xs) == 37 - 19, (min(xs), max(xs))   # 1 % of 1920 each way
    times = [float(l.split()[0]) for l in lines]
    assert times == sorted(times) and len(set(xs[i] for i in range(len(xs)))) > 10
    # The small preview copies are enlarged first, so the window can move in half pixels.
    flt2, size2 = steady.crop_filter(st, "st0", (960, 540), FPS, 3.0, TMP, finer=2)
    assert flt2.startswith("scale=1920:1080:flags=bicubic,") and size2 == (1846, 1038)


def test_render_places_the_window_after_the_colour():
    from datetime import datetime
    c = media.Clip(path=Path("a.MP4"), duration=60, width=3840, height=2160, fps=60000 / 1001, codec="hevc",
                   pix_fmt="yuv420p10le", bit_depth=10, transfer="arib-std-b67", primaries="bt2020",
                   matrix="bt2020nc", camera="DJI", recorded=datetime(2026, 9, 12), size=1, mtime_ns=1)
    t = np.arange(300) / FPS
    st = steady.Steady(5.0, 5.0, 1.02, t, 0.002 * np.sin(t), 0.001 * np.cos(t))
    for hdr in (False, True):
        cmd, _ = render.build_command([render.Shot(c, 10, 15, steady=st)], Path("out.mp4"),
                                      render.RenderOptions(hdr=hdr, fade_in=0, fade_out=0))
        g = cmd[cmd.index("-filter_complex") + 1]
        part = g.split(";")[0]
        assert "crop@st0=w=3764:h=2118" in part, part
        colour = part.index("format=yuv420p" if not hdr else "format=yuv444p10le")
        assert colour < part.index("crop@st0"), part   # zscale given cropped frames repeated pictures
        assert part.index("crop@st0") < part.index("scale=3840:2160")
    # A shot that doesn't shake gets no window.
    cmd, _ = render.build_command([render.Shot(c, 10, 15, steady=steady.Steady(1.0, 5.0))], Path("out.mp4"),
                                  render.RenderOptions())
    assert "crop@" not in cmd[cmd.index("-filter_complex") + 1]


def _ff(*args):
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", *args], check=True)


def _shake_in(video: Path) -> steady.Steady:
    """How much a video shakes, measured the way Reelcut measures clips."""
    real_make, real_file = proxies.make, steady._file
    proxies.make = lambda clip, **k: video
    steady._file = lambda clip: TMP / (video.stem + ".npz")
    try:
        m = steady.measure(media.probe(video))
    finally:
        proxies.make, steady._file = real_make, real_file
    return steady.for_shot(m, 1.0, m.times[-1] - 1.0)


def test_a_shaky_clip_comes_out_steady():
    # A still picture, moved about by a few pixels as if the wind were catching the drone.
    shaky = TMP / "shaky.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=s=2100x1200:r=30000/1001:d=1",
        "-vf", "trim=end_frame=1,loop=loop=420:size=1:start=0,setpts=N/(30000/1001)/TB,"
               "crop=1920:1080:'90+5*sin(2*PI*2.1*t)+3*sin(2*PI*3.3*t)':'60+4*sin(2*PI*1.7*t+1)',format=yuv420p",
        "-frames:v", "420", "-c:v", "h264_nvenc", "-b:v", "20M", str(shaky))
    clip = media.probe(shaky)
    m = steady.measure(clip)
    assert m is not None and len(m.times) > 400
    st = steady.for_shot(m, 0.5, 13.5)
    assert st.shakes and st.steadied, st
    before = _shake_in(shaky).shake
    out = TMP / "steadied.mp4"
    render.render([render.Shot(clip, 0.5, 13.5, steady=st)], out,
                  render.RenderOptions(width=1920, height=1080, fade_in=0, fade_out=0, hdr=False, codec="h264"))
    after = _shake_in(out).shake
    print(f"    shake {before:.1f} -> {after:.1f} (4K pixels), enlarged {(st.zoom - 1) * 100:.1f} %")
    assert after < 0.4 * before, (before, after)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for t in tests:
            t()
            print("ok ", t.__name__)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
