"""Tests for steadying shaky shots (reelcut/steady.py).

    python tools/test_steady.py

The last tests make small clips (a still picture moved about), shaky ones and smooth ones, filmed at different
rates, let Reelcut steady them and measure how much shake is left: about a minute.
"""
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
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
    m = re.match(r"sendcmd=f=(steady-\w+\.txt),crop@st3=w=1846:h=1038:x=(\d+):y=(\d+):exact=1,"
                 r"convolution@st3x=.*mode=row,convolution@st3y=.*mode=column$", flt)
    assert m, flt
    lines = (TMP / m.group(1)).read_text().splitlines()
    assert lines[0].startswith("0.0000 crop@st3 x 37, crop@st3 y 21, convolution@st3x 0m '0 0 0 1024 0 0 0', "), lines[0]
    xs = [int(x) for x in re.findall(r"crop@st3 x (\d+)", "\n".join(lines))]        # (told when it changes)
    assert max(xs) == 37 + 19 and min(xs) == 37 - 19, (min(xs), max(xs))   # 1 % of 1920 each way
    times = [float(l.split()[0]) for l in lines]
    assert times == sorted(times) and len(set(xs[i] for i in range(len(xs)))) > 10


def test_the_window_moves_between_the_pixels():
    # A picture of waves, whose value is known at any place: each picture of the steadied shot is what there is where
    # the window is, to a fraction of a pixel, and so are its colours (with half as many pixels, or with as many: HDR).
    W, H, n = 320, 180, 24
    t = np.arange(n) / FPS
    st = steady.Steady(5.0, 3.0, 1.10, t, 0.030 * np.sin(5 * t + 0.3), 0.028 * np.cos(7 * t))

    def waves(x, y, plane):
        return 0.5 + 0.35 * np.sin(2 * np.pi * (x / (29 + 6 * plane) + y / (41 - 5 * plane)) + plane)
    for fmt, per, most, kind in (("yuv420p", 2, 255, np.uint8), ("yuv444p10le", 1, 1023, "<u2")):
        def planes(w, h, left=0.0, top=0.0):
            for p, d in ((0, 1), (1, per), (2, per)):
                y, x = np.mgrid[0:h // d, 0:w // d] * d
                yield waves(x + left, y + top, p) * most
        folder = TMP / "between"
        flt, (cw, ch) = steady.crop_filter(st, "st1", (W, H), FPS, n / FPS, folder, colours=per)
        one = b"".join(np.rint(p).astype(kind).tobytes() for p in planes(W, H))
        made = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{W}x{H}",
                               "-r", "30000/1001", "-i", "-", "-vf", flt, "-f", "rawvideo", "-pix_fmt", fmt, "-"],
                              input=one * n, capture_output=True, cwd=folder, check=True).stdout
        got = np.frombuffer(made, kind).reshape(n, -1)
        rests = []
        for i in range(n):
            left, top = (W - cw) / 2 + st.dx[i] * W, (H - ch) / 2 + st.dy[i] * H
            rests += [left % 1, top % 1]
            at = 0
            for p, want in enumerate(planes(cw, ch, left, top)):
                have = got[i, at:at + want.size].reshape(want.shape)
                at += want.size
                off = np.abs(have - want)[4:-4, 4:-4].max() / most
                assert off < 0.012, (fmt, i, p, off)         # (a whole pixel away it would be up to 0.07)
        assert max(rests) > 0.9 and np.ptp(rests) > 0.9      # (it was between the pixels, all kinds of ways)


def test_steadied_by_hand():
    def sway(t):                                             # slow and far, which Reelcut by itself leaves as it is
        return 45 * np.sin(2 * np.pi * 0.45 * t) + 5 * np.sin(2 * np.pi * 2.3 * t)
    m = motion(lambda t: 60 * t + sway(t), lambda t: 0.5 * sway(t + 0.4))

    def left_over(m, st, i):
        move, path, whole = ((st.dx, m.x, 3840), (st.dy, m.y, 2160))[i]
        at = (path[np.searchsorted(m.times, st.times + 2 - 1e-6)] - move) * whole        # (the picture less the window's moves)
        return np.sqrt(np.mean(np.diff(at, 2) ** 2))
    jerks = [[np.sqrt(np.mean(np.diff(m.x[60:360] * 3840, 2) ** 2)), np.sqrt(np.mean(np.diff(m.y[60:360] * 2160, 2) ** 2))]]
    for most in (0.01, 0.03, 0.10):
        st = steady.by_hand(m, 2, 12, most)
        assert st.steadied and not st.pending and st.asked == most and 1.01 <= st.zoom <= 1 + most + 1e-9, (most, st.zoom)
        room = (1 - 1 / st.zoom) / 2
        assert np.abs(st.dx).max() <= room + 1e-9 and np.abs(st.dy).max() <= room + 1e-9, most     # never past the edge
        jerks.append([left_over(m, st, 0), left_over(m, st, 1)])
    filmed, little, *more = jerks
    for i in (0, 1):
        assert little[i] < 0.3 * filmed[i] and all(x[i] < 0.02 * filmed[i] for x in more), jerks        # with room: still
    # Zoomed in no further than it takes: with more room than it can use, and for a shot that doesn't shake at all.
    assert 1.02 < st.zoom < 1.05 and steady.by_hand(m, 2, 12, 0.20).zoom < 1.05, st.zoom
    calm = steady.by_hand(motion(lambda t: 30 * t), 2, 12, 0.10)
    assert calm.steadied and calm.zoom == steady.LEAST_ZOOM, calm
    for most in (0.05, 0.20):                                # (nor is a fast, even pan made a slower one)
        pan = motion(lambda t: 300 * t + sway(t) / 5)
        st = steady.by_hand(pan, 2, 12, most)
        assert st.zoom < 1.015 and left_over(pan, st, 0) < 0.01, (most, st.zoom, left_over(pan, st, 0))
    # Nothing in the picture to go by: left as filmed.
    m.sure[:] = np.arange(len(m.sure)) % 3 == 0
    assert not steady.by_hand(m, 2, 12, 0.10).steadied


def test_when_a_shot_is_steadied_in_the_same_way():
    # A Preview is made anew only when it would look different: that its clip has been followed since changes nothing.
    m = motion(lambda t: 5 * np.sin(9 * t))
    by_itself = steady.for_shot(m, 2, 12)
    five, ten = steady.by_hand(m, 2, 12, 0.05), steady.by_hand(m, 2, 12, 0.10)
    assert steady.alike(None, None) and steady.alike(by_itself, by_itself) and steady.alike(five, steady.by_hand(m, 2, 12, 0.05))
    waits = steady.waiting(0.05)
    assert waits.pending and waits.steadied and steady.alike(waits, five) and steady.alike(five, waits)
    for a, b in ((five, ten), (five, None), (None, five), (five, by_itself), (by_itself, steady.for_shot(m, 2, 12))):
        assert not steady.alike(a, b), (a, b)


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


def _rated(fps, first=0.0):
    return SimpleNamespace(fps=float(Fraction(fps)), first=first)


def test_which_rates_go_evenly_into_the_copies():
    for even in ("30000/1001", "30", "60000/1001", "60", "120000/1001", "120", "240", "90"):
        assert steady.uneven_rate(_rated(even)) is None, even
    for uneven in ("24000/1001", "24", "25", "48", "50", "100", "15", "10"):
        assert abs(steady.uneven_rate(_rated(uneven)) - float(Fraction(uneven))) < 1e-9, uneven
    # A phone's rate changes all the time (this is its average): when each picture was filmed isn't known.
    for phone in ("29.83", "27.31", "59.41", "0"):
        assert steady.uneven_rate(_rated(phone)) is None, phone
    t = np.arange(50) / FPS
    assert steady.filmed(_rated("60000/1001"), t) is t


def test_when_the_pictures_in_a_copy_were_filmed():
    # Clips whose every picture shows its own number, copied the way the preview copies are.
    for fps, first in (("24000/1001", 0), ("24", 0), ("25", 0), ("50", 0), ("100", 0), ("48", 0), ("25", 0.05), ("50", 0.05)):
        cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-f", "lavfi", "-i",
               f"nullsrc=s=16x16:r={fps}:d=9,geq=lum='16+mod(N,200)':cb=128:cr=128",
               "-vf", f"settb=1/90000,setpts=PTS+{first}/TB,fps={proxies.FPS}", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
        got = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.uint8).reshape(-1, 384)[:, 0]
        begins = round(first * FPS) / FPS
        when = steady.filmed(_rated(fps, first), np.arange(len(got)) / FPS + begins)
        number = np.rint((when - first) * float(Fraction(fps)))
        ok = got[:-3] == (16 + number[:-3] % 200)          # (at the very end the last picture stays)
        assert ok.all(), (fps, first, np.flatnonzero(~ok)[:5], got[:8], number[:8])


def test_which_picture_a_shot_begins_with():
    # Clips whose every picture shows its own number, cut the way shots are.
    for fps in ("25", "24000/1001", "60000/1001"):
        f = TMP / f"numbers-{fps.replace('/', '_')}.mp4"
        _ff("-f", "lavfi", "-i", f"nullsrc=s=160x96:r={fps}:d=3,geq=lum='20+3*mod(N,70)':cb=128:cr=128", "-pix_fmt", "yuv420p",
            "-c:v", "h264_nvenc", "-b:v", "20M", str(f))
        rate = float(Fraction(fps))
        for start in (0.0, 0.5, 0.51, 0.517, 0.98, 1.0, 1.001, 1.002, 1.02, 1.0187):
            raw = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-ss", f"{start:.3f}", "-i", str(f),
                                  "-frames:v", "1", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], capture_output=True).stdout
            number = round((raw[40 * 160 + 80] - 20) / 3)
            first, when = steady.pictures(SimpleNamespace(fps=rate, first=0.0), start)
            assert 0 <= first + 5e-4 < 1 / rate + 1e-3, (fps, start, first)
            assert round((round(start, 3) + first) * rate) == number, (fps, start, first, number)
            assert np.allclose(when(np.array([0.1, 0.2])), [0.1, 0.2])
    # Of four pictures a copy shows the one after the moment it stands for: the window follows that.
    _, when = steady.pictures(_rated("120000/1001"), 1.0)
    assert np.allclose(when(np.array([0.5])), 0.5 - 1001 / 120000)
    _, when = steady.pictures(_rated("60000/1001"), 1.0)
    assert np.allclose(when(np.array([0.5])), 0.5)


def test_the_path_between_the_pictures():
    at = np.cumsum(np.where(np.arange(120) % 3 == 0, 0.02, 0.04))
    t = np.linspace(at[1], at[-2], 500)
    x = np.sin(2 * np.pi * 3 * at)
    assert np.abs(steady._between(t, at, x) - np.sin(2 * np.pi * 3 * t)).max() < 0.02      # (straight lines: 0.07)
    assert np.allclose(steady._between(t, at, 5 * at + 1), 5 * t + 1)
    assert np.allclose(steady._between(at, at, x), x)


def test_what_is_not_known_stays_unknown():
    # Copies of a 25-frame clip: the movement into one picture couldn't be followed, nor one half's into another.
    clip = _rated("25")
    t = np.arange(240) / FPS
    when = steady.filmed(clip, t)
    pace = 0.02                                             # of the width, a second
    x = when * pace
    step = np.diff(x, prepend=0.0)
    lost, half = np.flatnonzero(step > 0)[[40, 100]]
    sure = np.ones(len(t), bool)
    sure[lost] = False
    both = np.stack([step, np.zeros_like(step)], 1)
    left, right = both.copy(), both.copy()
    left[0] = right[0] = left[lost] = right[lost] = left[half] = np.nan
    m = steady._at_their_time(steady.Motion(t, x, np.zeros_like(x), sure, left, right), when)
    assert np.allclose(m.x, t * pace, atol=1e-6), np.abs(m.x - t * pace).max()       # smooth, and at its true pace
    assert 1 <= (~m.sure).sum() <= 2 and abs(np.flatnonzero(~m.sure)[0] - lost) <= 1
    known = ~np.isnan(m.right).any(1)
    assert np.allclose(m.right[known][:, 0], pace / FPS, atol=1e-6)
    gone = np.flatnonzero(np.isnan(m.left).any(1))
    assert {lost, half} <= set(gone) and len(gone) <= 8 and len(np.flatnonzero(~known)) <= 5, (gone, lost, half)
    whole = m.halves()                                      # and what is unknown goes on as the whole picture does
    assert not whole[2][gone].any() and np.abs(whole[0][30:-30]).max() < 1e-6


_WIDE = None


def _filmed_clip(name: str, fps: str, where, seconds: float = 7.0, larger=lambda t: 1.0) -> Path:
    """A clip of a still picture, which is at `where(t)` (points of a 1280 wide frame) at each moment, and `larger(t)` times as
    large around the middle of the frame."""
    global _WIDE
    import cv2
    if _WIDE is None:
        small = np.random.default_rng(3).integers(0, 256, (110, 300, 3), np.uint8)
        _WIDE = cv2.GaussianBlur(cv2.resize(small, (2700, 990), interpolation=cv2.INTER_CUBIC), (0, 0), 2.0)
    f = TMP / f"{name}-{fps.replace('/', '_')}.mp4"
    p = subprocess.Popen([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", "1280x720", "-r", fps, "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "h264_nvenc", "-b:v", "20M",
                          str(f)], stdin=subprocess.PIPE)
    for j in range(int(seconds * Fraction(fps))):
        x, y = where(float(j / Fraction(fps)))
        k = larger(float(j / Fraction(fps)))
        p.stdin.write(cv2.warpAffine(_WIDE, np.float32([[k, 0, 640 - k * (x + 640)], [0, k, 360 - k * (y + 360)]]), (1280, 720),
                                     flags=cv2.INTER_CUBIC).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return f


def test_a_smooth_pan_is_smooth_at_any_rate():
    # In their copies some pictures come twice, or every second one is left out but now and then not: that is no shake.
    for fps in ("24000/1001", "25", "50", "30000/1001"):
        clip = media.probe(_filmed_clip("pan", fps, lambda t: (40 + 130 * t, 60)))
        st = steady.for_shot(steady.measure(clip), 0.5, 6.5)
        assert st.known and st.shake < 1.0 and not st.steadied, (fps, st.shake)
        assert ("even" in steady._file(clip).name) == (fps != "30000/1001") and steady._file(clip).exists()


def test_shaky_clips_of_other_rates_come_out_steady():
    def where(t):
        return (60 + 3.4 * np.sin(2 * np.pi * 2.1 * t) + 2 * np.sin(2 * np.pi * 3.3 * t),
                60 + 2.7 * np.sin(2 * np.pi * 1.7 * t + 1))
    for fps in ("25", "50"):
        clip = media.probe(_filmed_clip("shaky", fps, where))
        st = steady.for_shot(steady.measure(clip), 0.5, 6.5)
        assert st.shakes and st.steadied and 9 < st.shake < 11.5, (fps, st)
        for preview in (False, True):
            out = TMP / f"out-{fps}-{preview}.mp4"
            size = (960, 540) if preview else (1280, 720)
            render.render([render.Shot(clip, 0.5, 6.5, steady=st)], out,
                          render.RenderOptions(width=size[0], height=size[1], fade_in=0, fade_out=0, hdr=False, codec="h264",
                                               preview=preview))
            after = _shake_in(out).shake
            print(f"    {fps} pictures a second, {'the Preview' if preview else 'the video'}: shake {st.shake:.1f} -> {after:.1f}")
            assert after < 0.25 * st.shake, (fps, preview, st.shake, after)


def _moves(video: Path) -> tuple[float, float]:
    """How much the middle of a video jerks from one picture to the next, and how far it sways (4K pixels)."""
    m = steady.follow(media.probe(video))
    assert m.sure.all()
    p = np.stack([m.x * 3840, m.y * 2160], 1)[10:-10]
    i = np.arange(len(p))
    sway = p - np.stack([np.polyval(np.polyfit(i, p[:, k], 2), i) for k in (0, 1)], 1)
    return float(np.sqrt((np.diff(p, 2, axis=0) ** 2).sum(1).mean())), float(np.sqrt((sway ** 2).sum(1).mean()))


def test_steadied_by_hand_in_the_video():
    # Carried by hand while walking on: it shakes and sways, and the picture grows all the while.
    def where(t):
        return (70 + 12 * np.sin(2 * np.pi * 0.5 * t) + 5 * np.sin(2 * np.pi * 2.3 * t),
                70 + 8 * np.sin(2 * np.pi * 0.4 * t + 1) + 4 * np.sin(2 * np.pi * 1.9 * t))
    for fps in ("30000/1001", "50"):
        clip = media.probe(_filmed_clip("carried", fps, where, larger=lambda t: 1 + 0.02 * t))
        assert steady.followed(clip) is None

        def made(kind):
            preview, pictures = kind
            out = TMP / f"by-hand-{fps[:2]}-{preview}-{pictures}.mp4"
            size = (960, 540) if preview else (1280, 720)
            # (Its clip isn't followed yet, or the window doesn't know it: the video waits for that.)
            render.render([render.Shot(clip, 0.5, 6.5, steady=steady.waiting(0.10))], out,
                          render.RenderOptions(width=size[0], height=size[1], fade_in=0, fade_out=0, hdr=False, codec="h264",
                                               preview=preview, fps=Fraction(pictures * 1000, 1001)))
            return out
        kinds = (False, 30), (True, 30), (False, 60)
        with ThreadPoolExecutor(3) as pool:                  # (three videos at once: the clip is followed once for all of them)
            files = list(pool.map(made, kinds))
        was = _moves(clip.path)
        for (preview, pictures), out in zip(kinds, files):
            jerk, sway = _moves(out)
            print(f"    {fps[:2]} pictures a second, {'the Preview' if preview else f'the video of {pictures}'}: jerk {was[0]:.1f} -> "
                  f"{jerk:.1f}, sway {was[1]:.0f} -> {sway:.0f} (4K pixels)")
            assert jerk < (0.45 if preview else 0.3) * was[0] and sway < 0.2 * was[1], (fps, preview, pictures, was, jerk, sway)
        assert steady.followed(clip) is not None and steady._middle_file(clip).exists()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for t in tests:
            t()
            print("ok ", t.__name__)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
