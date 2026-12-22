"""Tests for clips filmed with the camera on its side or upside down, with small made-up clips.

A camera held on its side records as always and only marks the file; players turn the picture by
that mark. The made-up clip has a different colour in each corner, so a picture that lies on its
side, is upside down or is squashed is caught at once.

    python tools/test_turned.py
"""
import os
import subprocess
import sys
import tempfile
import threading
from fractions import Fraction
from pathlib import Path

import numpy as np

HOME = tempfile.TemporaryDirectory(prefix="reelcut-turned-", ignore_cleanup_errors=True)
os.environ["REELCUT_HOME"] = HOME.name
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import media, paths, proxies, render, space, steady, stills  # noqa: E402

FFMPEG = str(paths.ffmpeg_tool("ffmpeg"))
WORK = Path(HOME.name) / "clips"
W, H = 640, 360
# As the camera stores it: red top left, green top right, blue bottom left, white bottom right.
CORNERS = {"red": (255, 0, 0), "green": (0, 200, 0), "blue": (0, 0, 255), "white": (255, 255, 255)}
STORED = [["red", "green"], ["blue", "white"]]
# The same picture the right way up, for each mark (ffprobe's `rotation`).
UPRIGHT = {0: STORED,
           -90: [["blue", "red"], ["white", "green"]],          # turned a quarter clockwise
           90: [["green", "white"], ["red", "blue"]],           # a quarter the other way
           180: [["white", "blue"], ["green", "red"]]}


def run(*args) -> bytes:
    r = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", *map(str, args)],
                       capture_output=True, creationflags=media.NO_WINDOW)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    return r.stdout


def make_clips() -> dict[int, Path]:
    WORK.mkdir(parents=True, exist_ok=True)
    boxes = ",".join(f"drawbox=x={x}:y={y}:w={W // 2}:h={H // 2}:color=0x{r:02x}{g:02x}{b:02x}:t=fill"
                     for (r, g, b), (x, y) in zip(CORNERS.values(), ((0, 0), (W // 2, 0), (0, H // 2), (W // 2, H // 2))))
    plain = WORK / "plain.mp4"
    run("-f", "lavfi", "-i", f"color=black:s={W}x{H}:r=30000/1001:d=6", "-vf", f"{boxes},format=yuv420p",
        "-c:v", "h264_nvenc", "-cq", "15", "-g", "15", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-colorspace", "bt709", plain)
    out = {0: plain}
    for r in (-90, 90, 180):
        out[r] = WORK / f"turned{r}.mp4"
        run("-display_rotation:v:0", r, "-i", plain, "-c", "copy", out[r])
    return out


def corners(rgb: np.ndarray) -> list[list[str]]:
    """The name of the colour in each corner of a picture (a little in from the edges)."""
    h, w = rgb.shape[:2]
    names, table = list(CORNERS), np.array(list(CORNERS.values()), float)
    return [[names[int(np.abs(table - rgb[int(h * y), int(w * x)].astype(float)).sum(1).argmin())]
             for x in (0.12, 0.88)] for y in (0.12, 0.88)]


def picture(path: Path, w: int, h: int, at: float = 0.0) -> np.ndarray:
    raw = run("-ss", at, "-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
    assert len(raw) == w * h * 3, f"{path.name} is not {w} x {h}"
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3)


def test_the_mark_is_read(files):
    for r, (w, h, turned) in {0: (W, H, 0), -90: (H, W, 90), 90: (H, W, 270), 180: (W, H, 180)}.items():
        c = media.probe(files[r])
        assert (c.width, c.height, c.turned) == (w, h, turned), (r, c.width, c.height, c.turned)
        # What was made while the clip was taken to lie on its side is not used again.
        plain = media.cache_key(c.path, c.size, c.mtime_ns)
        assert (c.key == plain) == (r == 0) and media.file_key(c.key) == plain
        assert space.is_kept(c.key, {plain}) and not space.is_kept(c.key, {"other-0123456789ab"})
    c = media.probe(files[-90])
    c.conversion = "abcdef0123.cube"
    assert media.file_key(c.key) == media.cache_key(c.path, c.size, c.mtime_ns), c.key


def test_stills_and_copies_are_upright(files):
    import cv2
    for r, path in files.items():
        c = media.probe(path)
        want = UPRIGHT[r]
        st = stills.pull(c)
        im = cv2.cvtColor(cv2.imdecode(np.fromfile(str(st.files[1]), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert (im.shape[1] > im.shape[0]) == (c.width > c.height), (r, im.shape)
        assert corners(im) == want, (r, corners(im))
        # Made on the processor instead, they are the same.
        there = WORK / f"slow{r}"
        there.mkdir()
        assert stills._run(stills._command(c, there, gpu=False, every_frame=False), c, None, None)
        im = cv2.cvtColor(cv2.imread(str(sorted(there.glob("*.jpg"))[1])), cv2.COLOR_BGR2RGB)
        assert corners(im) == want, (r, "processor", corners(im))
        copy = proxies.make(c)
        w, h = proxies._size(c)
        assert (w, h) == ((540, 960) if c.height > c.width else (960, 540))
        assert corners(picture(copy, w, h, 1.0)) == want, (r, "copy")
        assert media.probe(copy).turned == 0, "the copy must not be turned once more by a player"


def test_a_copy_is_made_however_much_ffmpeg_says(files):
    """About a clip with damaged frames ffmpeg says a lot; it once waited for ever for someone to read it."""
    c = media.probe(files[180])
    proxies.proxy_path(c).unlink(missing_ok=True)
    real = proxies._command
    proxies._command = lambda *a: [{"error": "debug"}.get(x, x) for x in real(*a)]
    try:
        job = threading.Thread(target=proxies.make, args=(c,), daemon=True)
        job.start()
        job.join(30)
        assert not job.is_alive(), "stuck"
        assert proxies.ready(c)
    finally:
        proxies._command = real


def test_a_turned_shot_fits_among_the_others(files):
    """The same size as the video, as with 4K clips in a 4K video: no step made the picture fit, so
    the turned shot could not be joined to the others and the whole video failed (error -22)."""
    plain = media.probe(files[0])
    for r in (-90, 90, 180):
        c = media.probe(files[r])
        for join in (0.0, 0.5):
            shots = [render.Shot(plain, 0.5, 2.0), render.Shot(c, 1.0, 3.0), render.Shot(plain, 3.0, 4.5)]
            out = WORK / f"video{r}-{join}.mp4"
            opts = render.RenderOptions(width=W, height=H, codec="h264", quality=18, transition=join, fade_in=0, fade_out=0)
            render.render(shots, out, opts)
            made = media.probe(out)
            assert (made.width, made.height) == (W, H) and abs(made.duration - (5 - 2 * join)) < 0.1
            assert corners(picture(out, W, H, 0.5)) == STORED
            got = corners(picture(out, W, H, 2.2))
            # A wide video shows a wide piece of an upright picture: here its middle, where the
            # upper and lower colours meet.
            assert got == UPRIGHT[r], (r, join, got)


def test_a_shaky_turned_shot_is_steadied(files):
    """Steadying cuts the picture to a slightly smaller window: of the upright picture."""
    plain, c = media.probe(files[0]), media.probe(files[-90])
    t = np.arange(0, 6, 1001 / 30000)
    m = steady.Motion(t, 0.0015 * np.sin(2 * np.pi * 7 * t), 0.0015 * np.cos(2 * np.pi * 7 * t), np.ones(len(t), bool),
                      unit=steady.unit(c))
    st = steady.for_shot(m, 1.0, 3.0)
    assert st.steadied, st
    out = WORK / "steadied.mp4"
    opts = render.RenderOptions(width=W, height=H, codec="h264", quality=18, transition=0, fade_in=0, fade_out=0)
    render.render([render.Shot(plain, 0.5, 2.0), render.Shot(c, 1.0, 3.0, steady=st)], out, opts)
    assert corners(picture(out, W, H, 2.5)) == UPRIGHT[-90]
    # And the picture is followed upright: 2160 of a 4K frame's pixels across, 3840 down.
    got = steady.measure(c)
    assert got is not None and got.unit == steady.cached(c).unit == (2160.0, 3840.0) and len(got.times) > 150


def test_the_preview_matches(files):
    plain, c = media.probe(files[0]), media.probe(files[90])
    for x in (plain, c):
        proxies.make(x)
    out = WORK / "preview.mp4"
    render.render([render.Shot(plain, 0.5, 2.0), render.Shot(c, 1.0, 3.0)], out,
                  render.preview_options(transition=0, fade_in=0, fade_out=0))
    assert corners(picture(out, 960, 540, 2.5)) == UPRIGHT[90]


def test_a_tall_video_shows_all_of_an_upright_clip(files):
    c = media.probe(files[-90])
    out = WORK / "tall.mp4"
    opts = render.RenderOptions(width=H, height=W, codec="h264", quality=18, fade_in=0, fade_out=0, fps=Fraction(30000, 1001))
    render.render([render.Shot(c, 1.0, 3.0)], out, opts)
    im = picture(out, H, W, 1.0)
    assert corners(im) == UPRIGHT[-90]


if __name__ == "__main__":
    clips = make_clips()
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(clips)
            print(f"ok   {name[5:].replace('_', ' ')}")
        except Exception as e:                                  # (each problem on its own line)
            failed += 1
            print(f"FAIL {name[5:].replace('_', ' ')}: {type(e).__name__}: {str(e)[:400]}")
    HOME.cleanup()
    print("All tests passed." if not failed else f"{failed} of {len(tests)} failed.")
    sys.exit(1 if failed else 0)
