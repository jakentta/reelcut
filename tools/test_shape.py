"""Tests for tall and square videos (the window cut from each shot, placed on what stands out)
and for the title and end text.

    python tools/test_shape.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import media, paths, render, shape, standout, titles  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="reelcut-shape-"))


def test_sizes_and_windows():
    assert shape.size("wide", True) == (3840, 2160) and shape.size("wide", False) == (1920, 1080)
    assert shape.size("tall", False) == (1080, 1920) and shape.size("tall", True) == (2160, 3840)
    assert shape.size("square", True) == (2160, 2160)
    assert [shape.of(*shape.size(k, False)) for k in ("wide", "tall", "square")] == ["wide", "tall", "square"]
    # A tall window from 4K footage: the full height, 1216 pixels wide, from the left edge to the right.
    assert shape.window(3840, 2160, 1080, 1920, 0.0) == (1216, 2160, 0, 0)
    assert shape.window(3840, 2160, 1080, 1920, 0.5) == (1216, 2160, 1312, 0)
    assert shape.window(3840, 2160, 1080, 1920, 1.0) == (1216, 2160, 2624, 0)
    assert shape.window(3840, 2160, 2160, 2160, 0.5) == (2160, 2160, 840, 0)      # square: no scaling
    assert shape.window(3840, 2160, 1920, 1080) == (3840, 2160, 0, 0)            # same shape: all of it
    assert shape.cuts(3840, 2160, 1920, 1080) is None and shape.cuts(3840, 2160, 1080, 1920) == "x"
    # Tall phone footage in a wide video: the window moves up and down.
    assert shape.cuts(1080, 1920, 1920, 1080) == "y"
    assert shape.window(1080, 1920, 1920, 1080, 0.0) == (1080, 608, 0, 0)
    assert shape.preview_size("wide") == (960, 540) and shape.preview_size("tall") == (304, 540)
    assert shape.preview_size("square") == (540, 540)


def _standout(cols: np.ndarray) -> standout.Standout:
    cols = np.asarray(cols, float)
    cols = cols / cols.sum(axis=1, keepdims=True)
    return standout.Standout(np.arange(len(cols)) * 0.5, cols, np.full((len(cols), 36), 1 / 36))


def test_the_window_goes_where_something_stands_out():
    flat = np.ones((10, 64))
    assert standout.place(_standout(flat), 0, 5, 0.32) == 0.5
    left = flat.copy()
    left[:, 4:8] += 3.0                      # a lone tree near the left edge
    at = standout.place(_standout(left), 0, 5, 0.32)
    assert at < 0.15, at
    right = flat.copy()
    right[:, 55:60] += 3.0
    assert standout.place(_standout(right), 0, 5, 0.32) > 0.85
    # Only a little more to one side: the window stays in the middle.
    slight = flat.copy()
    slight[:, :20] *= 1.05
    assert standout.place(_standout(slight), 0, 5, 0.32) == 0.5
    # Only the part of the clip the shot covers counts: the tree is there only after 3 s.
    late = flat.copy()
    late[6:, 4:8] += 3.0
    assert standout.place(_standout(late), 0, 2, 0.32) == 0.5
    assert standout.place(_standout(late), 3, 5, 0.32) < 0.15
    # Nothing measured (yet), or a window as wide as the picture: the middle.
    assert standout.place(None, 0, 5, 0.32) == 0.5 and standout.place(_standout(left), 0, 5, 1.0) == 0.5


def test_a_dark_tree_in_a_bright_field_stands_out():
    rng = np.random.default_rng(1)
    field = 200 + rng.normal(0, 6, (36, 64))              # canola: bright, a little texture
    yy, xx = np.mgrid[:36, :64]
    tree = ((xx - 9) ** 2 + (yy - 20) ** 2) < 9
    field[tree] = 40
    s = standout.saliency(field)
    cols = s.sum(0) / s.sum()
    assert abs(int(cols.argmax()) - 9) <= 3, int(cols.argmax())
    it = standout.Standout(np.array([0.0]), cols[None, :], (s.sum(1) / s.sum())[None, :])
    assert standout.place(it, 0, 1, 0.32) < 0.2


def test_text_pictures():
    t = titles.Titles("Above the fields", "September", "Thanks for watching")
    cards = titles.cards(t, 3840, 2160, 60.0, False, TMP)
    assert len(cards) == 2
    first, end = cards
    assert first.start == titles.TITLE_FROM and first.end == titles.TITLE_TO
    assert end.end == 60.0 and abs(end.start - (60.0 - titles.END_FOR)) < 1e-9
    assert first.width < 3840 * titles.MOST_WIDE + 400 and first.width % 2 == 0 and first.height % 2 == 0
    from PIL import Image
    img = np.asarray(Image.open(first.path))
    assert img[..., 3].max() == 255 and img[..., :3].max() == 255        # white letters
    hdr = np.asarray(Image.open(titles.cards(t, 3840, 2160, 60.0, True, TMP)[0].path))
    assert hdr[..., :3].max() == 191                                       # HLG diffuse white, not full glare
    # A long title in a tall video is made smaller or put on two lines, never wider than the video.
    long = titles.cards(titles.Titles("A very long title for a summer of flying over fields"), 1080, 1920,
                        30.0, False, TMP)[0]
    assert long.width <= 1080, long.width
    # No text: nothing. A short video: the title and the end text don't meet.
    assert titles.cards(titles.Titles(), 1920, 1080, 30.0, False, TMP) == []
    short = titles.cards(t, 1920, 1080, 8.0, False, TMP)
    assert short[0].end < short[1].start


# --- real videos ---------------------------------------------------------------------------------
def _ff(*args):
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", *args], check=True)


def _frames(video: Path, w: int, h: int) -> np.ndarray:
    raw = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-i", str(video), "-vf",
                          f"format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def test_a_tall_video_keeps_each_shots_window():
    # Black on the left, grey in the middle, white on the right (the size of a preview copy, so
    # it can stand in for one).
    bands = TMP / "bands.mp4"
    _ff("-f", "lavfi", "-i", "color=c=black:s=960x540:r=30000/1001:d=4",
        "-vf", "drawbox=x=320:y=0:w=320:h=540:c=0x808080:t=fill,drawbox=x=640:y=0:w=320:h=540:c=white:t=fill",
        "-frames:v", "120", "-c:v", "h264_nvenc", "-b:v", "10M", "-pix_fmt", "yuv420p", str(bands))
    clip = media.probe(bands)
    shots = [render.Shot(clip, 0.0, 1.0, at=0.0), render.Shot(clip, 1.0, 2.0, at=0.5),
             render.Shot(clip, 2.0, 3.0, at=1.0)]
    for preview in (False, True):
        out = TMP / f"tall{'-preview' if preview else ''}.mp4"
        if preview:
            real = render.proxies.proxy_path
            render.proxies.proxy_path = lambda c: bands
        try:
            opts = (render.preview_options("tall", transition=0, fade_in=0, fade_out=0) if preview else
                    render.RenderOptions(width=360, height=640, transition=0, fade_in=0, fade_out=0, codec="h264"))
            render.render(shots, out, opts)
        finally:
            if preview:
                render.proxies.proxy_path = real
        w, h = (opts.width, opts.height)
        f = _frames(out, w, h)
        third = len(f) // 3
        means = [f[k * third + third // 2].mean() for k in range(3)]
        assert means[0] < 30 and 100 < means[1] < 150 and means[2] > 220, means
        print(f"    {'Preview' if preview else 'video'} {w} x {h}: left {means[0]:.0f}, middle {means[1]:.0f}, "
              f"right {means[2]:.0f}")


def test_the_title_and_end_text_fade_in_and_out():
    grey = TMP / "dark.mp4"
    _ff("-f", "lavfi", "-i", "color=c=0x303030:s=1280x720:r=30000/1001:d=12", "-frames:v", "360",
        "-c:v", "h264_nvenc", "-b:v", "10M", "-pix_fmt", "yuv420p", str(grey))
    clip = media.probe(grey)
    out = TMP / "titled.mp4"
    t = titles.Titles("Hello", "", "The end")
    opts = render.RenderOptions(width=640, height=360, fade_in=0, fade_out=0, codec="h264", titles=t)
    cmd, _ = render.build_command([render.Shot(clip, 0, 12)], out, opts)
    assert cmd.count("-loop") == 2 and cmd[cmd.index("-filter_complex") + 1].count("overlay=") == 2
    render.render([render.Shot(clip, 0, 12)], out, opts)
    f = _frames(out, 640, 360)
    fps = 30000 / 1001
    middle = lambda s: f[int(s * fps), 140:220, 200:440].max()      # noqa: E731
    before, title, between, end = middle(0.2), middle(2.5), middle(5.5), middle(10.0)
    assert before < 70 and title > 200 and between < 70 and end > 200, (before, title, between, end)
    fading = middle(titles.TITLE_FROM + titles.FADE / 2)
    assert 70 < fading < title, fading                                   # half way in
    print(f"    brightest in the middle: {before} before, {title} title, {fading} fading in, {between} between, "
          f"{end} end text")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for test in tests:
            test()
            print("ok ", test.__name__)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
