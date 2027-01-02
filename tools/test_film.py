"""Tests for film's halation, glow and grain (film.py): each does what it says and nothing else, and
the video gets the same as the window's before/after picture. No clips and no graphics card needed.

    python tools/test_film.py
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import film, paths  # noqa: E402
from reelcut.looks import Grade  # noqa: E402

W, H = 1280, 720
LUMA = np.array(film.NORMAL.luma)


def scene(w: int = W, h: int = H, back: float = 0.08) -> np.ndarray:
    """A dark evening: a bright sky at the top, lamps small and large, a blue sign (0-1), as sharp as a
    lens draws them."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) * (720 / h)
    img = np.full((h, w, 3), back, np.float32)
    img[y < 160] = 0.97
    for cx, cy, r, c in ((300, 420, 5, (1, 1, 1)), (640, 420, 40, (1, 0.98, 0.92)), (1000, 420, 14, (1, 0.97, 0.9))):
        img[np.hypot(x - cx, y - cy) < r] = c
    img[(np.abs(x - 1000) < 60) & (np.abs(y - 610) < 25)] = (0.55, 0.85, 1.0)
    return cv2.GaussianBlur(img, (0, 0), 1.5 * h / 720)


def through_ffmpeg(img: np.ndarray, grade: Grade, hdr: bool = False, frames: int = 1) -> np.ndarray:
    """The picture as frames of a video that go through film.steps: (before, after), 0-1."""
    h, w = img.shape[:2]
    m, pix, inside = ("bt2020", "yuv444p10le", "yuv420p10le") if hdr else ("bt709", "yuv420p", "yuv420p")
    rgb = f"scale=in_color_matrix={m}:in_range=tv:out_range=pc,format=rgb48le"
    steps = ";".join([f"[0:v]scale=out_color_matrix={m}:out_range=tv,format={pix},split[a][b]", f"[a]{rgb}[was]",
                      *film.steps("b", "film", w, h, grade, hdr), f"[film]format={inside},{rgb}[now]",
                      "[was][now]vstack"])
    out = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s",
                          f"{w}x{h}", "-r", "30", "-i", "-", "-filter_complex", steps, "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"],
                         input=(np.clip(img, 0, 1) * 65535 + 0.5).astype("<u2").tobytes() * frames, capture_output=True)
    assert out.returncode == 0, out.stderr.decode()[-1500:]
    both = np.frombuffer(out.stdout, "<u2").reshape(frames, 2, h, w, 3).astype(np.float32) / 65535
    return both[0] if frames == 1 else both


def test_nothing_chosen_adds_nothing():
    im = Image.fromarray((scene(320, 180) * 255).astype(np.uint8))
    assert not film.used(Grade()) and not film.used(Grade.of("warm", contrast=1)) and film.picture(im, Grade()) is im
    assert film.used(Grade(halation=0.1)) and film.used(Grade(glow=0.1)) and film.used(Grade(grain=0.1))
    flat = np.full((180, 320, 3), 0.5, np.float32)                       # no bright things: nothing to spread
    assert np.array_equal(film.apply(flat, Grade(halation=1, glow=1)), flat)


def test_halation_is_red_orange_round_bright_things():
    img = scene()
    more = film.apply(img, Grade(halation=1)) - img
    r, g, b = more[420, 640 + 40 + 6]                                     # just beside the large lamp
    assert r > 0.10 and r > 2 * g > 4 * b, (r, g, b)
    near, far = more[420, 640 + 46, 0], more[420, 640 + 90, 0]
    assert near > 4 * far >= 0, (near, far)                               # an edge, not a fog
    assert more[60, 640].max() < 0.01 and more[420, 640].max() < 0.01     # the bright things stay as they are
    assert more[420, 300 + 10, 0] > 0.02                                  # a small light has it too


def test_glow_has_the_colour_of_the_light():
    img = scene()
    more = film.apply(img, Grade(glow=1)) - img
    sign, lamp = more[560, 1000], more[420, 640 + 60]
    assert sign[2] > sign[0] and sign[2] > 0.01, sign                      # blue round the blue sign
    assert lamp[0] > lamp[2] > 0, lamp
    down = more[[170, 200, 240], 100, 1]                                  # it fades gently away from the sky
    assert down[0] > down[1] > down[2] > 0.002, down
    out = film.apply(img, Grade(halation=1, glow=1, grain=1))
    assert out.min() >= 0 and out.max() <= 1


def test_grain_changes_no_brightness_and_leaves_black_and_white():
    for v in (0.1, 0.3, 0.5, 0.8):
        flat = np.full((720, 1280, 3), v, np.float32)
        out = film.apply(flat, Grade(grain=1))
        assert abs(out.mean() - v) * 255 < 0.1 and np.ptp(out, axis=-1).max() < 1e-6, (v, out.mean())     # grey grain
    mid = film.apply(np.full((720, 1280, 3), 0.5, np.float32), Grade(grain=1)).std()
    assert abs(mid - film.GRAIN_MOST) < 0.002, mid
    for v in (0.0, 1.0):
        assert np.ptp(film.apply(np.full((180, 320, 3), v, np.float32), Grade(grain=1))) == 0
    # As coarse in a 4K video as in a 1080p one, seen at the same size.
    seen = []
    for w, h in ((1920, 1080), (3840, 2160)):
        g = film.grain_layer(np.full((h, w), 0.5, np.float32), Grade(grain=1))
        seen.append(np.asarray(Image.fromarray(g).resize((640, 360), Image.BOX)).std())
    assert abs(seen[0] / seen[1] - 1) < 0.1, seen


def test_the_video_gets_the_same_as_the_picture():
    # Halation and glow, in normal colour and in HDR, in wide, tall and square videos and the small Preview.
    light = Grade(halation=0.8, glow=0.6)
    for name, (w, h), hdr in (("1080p", (1920, 1080), False), ("1080p HDR", (1920, 1080), True), ("tall", (1080, 1920), False),
                              ("Preview", (960, 540), False), ("tall Preview", (304, 540), False)):
        was, now = through_ffmpeg(scene(w, h) if not hdr else scene(w, h) * 0.9, light, hdr)
        want = film.apply(was, light, film.HLG if hdr else film.NORMAL)
        y = np.abs((now - want) @ LUMA) * 255
        added = np.abs((want - was) @ LUMA).max() * 255
        print(f"    {name}: adds up to {added:.0f} of 255; the video is within {y.mean():.2f} on average, "
              f"{np.percentile(y, 99):.1f} for 99 %")
        # (ffmpeg's quick blur has a slightly longer tail than a true one: a few per cent of what is added.)
        assert added > 15 and y.mean() < 0.01 * added and np.percentile(y, 99) < 0.1 * added, name


def test_the_video_gets_the_same_grain():
    steps = (0.02, 0.15, 0.35, 0.5, 0.65, 0.85, 0.99)                     # a grey staircase, from black to white
    img = np.repeat(np.repeat(np.array(steps, np.float32), 180)[None, :, None], 1080, 0).repeat(3, -1)[:, :1260]
    for hdr in (False, True):
        both = through_ffmpeg(img, Grade(grain=1), hdr, frames=3)
        want = film.apply(both[0, 0], Grade(grain=1), film.HLG if hdr else film.NORMAL)
        for i, v in enumerate(steps):
            at = np.s_[60:1020, i * 180 + 30:i * 180 + 150]
            (was, now), w = ((x[at] @ LUMA) * 255 for x in both[0]), (want[at] @ LUMA) * 255
            assert abs(now.std() - w.std()) < 0.12 * w.std() + 0.35, (hdr, v, now.std(), w.std())
            # Not darker or brighter. (One flat grey is itself up to half a step off in 8 bits; grain evens that out.)
            assert abs(now.mean() - was.mean()) < (0.35 if hdr else 0.7), (hdr, v, now.mean() - was.mean())
        # Another grain in every frame, or it looks like dirt on the glass.
        a, b = (both[k, 1, 100:1000, 580:700].ravel() - both[k, 0, 100:1000, 580:700].ravel() for k in (0, 1))
        assert abs(np.corrcoef(a, b)[0, 1]) < 0.05, hdr


def test_it_is_the_same_while_a_shot_plays():
    """`quick`, for every picture of a shot that plays, against the exact way."""
    img = scene(960, 540)
    img[180:280, 600:900] = np.linspace(0.6, 1, 300)[None, :, None]          # (and something that gets bright slowly)
    img = np.round(img * 255).astype(np.uint8)
    for w, h in ((960, 540), (540, 960)):
        was = img if w > h else np.ascontiguousarray(np.rot90(img))
        for g in (Grade(halation=0.4), Grade(glow=0.3), Grade(halation=1, glow=1)):
            want, got = film.apply(was / np.float32(255), g) * 255, film.quick(was, g).astype(float)
            added, off = np.abs(want - was), np.abs(got - want)         # (half a step off is what whole numbers cost)
            most = 7 if g.halation == 1 else 2
            assert added.max() > 15 and off.mean() < 0.45 and np.percentile(off, 99.5) < most, (g, off.mean(), np.percentile(off, 99.5))
    flat = np.full((540, 960, 3), 217, np.uint8)                        # a bright sky doesn't turn orange
    assert np.array_equal(film.quick(flat, Grade(halation=1)), flat)
    grey, g = np.full((540, 960, 3), 128, np.uint8), Grade(grain=0.6)
    a, b = film.quick(grey, g, 1).astype(float), film.quick(grey, g, 2).astype(float)
    exact = film.apply(grey / np.float32(255), g) * 255
    assert abs(a.std() / exact.std() - 1) < 0.05 and abs(a.mean() - 128) < 0.2, (a.std(), exact.std())
    assert np.ptp(a, axis=2).max() == 0 and abs(np.corrcoef(a[..., 0].ravel(), b[..., 0].ravel())[0, 1]) < 0.05      # (another every time)
    assert film.quick(grey, Grade()) is grey


def test_every_choice_and_size_can_be_made():
    img = scene(320, 180)
    for i in range(1, 8):
        g = Grade(halation=0.5 * (i & 1), glow=0.5 * (i >> 1 & 1), grain=0.5 * (i >> 2 & 1))
        for hdr in (False, True):
            was, now = through_ffmpeg(img, g, hdr)
            assert np.abs(now - was).max() > 0.01, (g, hdr)
    for w, h in ((540, 540), (608, 1080), (1080, 1080), (2160, 3840)):
        was, now = through_ffmpeg(np.full((h, w, 3), 0.4, np.float32), Grade(halation=0.4, glow=0.3, grain=0.35))
        assert now.shape == (h, w, 3) and abs(now.mean() - was.mean()) * 255 < 0.7, (w, h)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
