"""Tests for turning HLG footage into normal colour (colour.py): where grey lands, highlights
eased in rather than cut off, colours keeping their hue, the look-up table matching the maths,
and the video and the Preview copies both following it.

    python tools/test_colour.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import colour, light, media, paths, proxies, render, stills  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="reelcut-colour-"))
W, H = 960, 540


def test_grey_lands_where_the_hlg_guide_puts_it():
    g = colour.grey
    assert g(0.0) == 0.0
    assert abs(g(0.40) - 0.50) < 0.005, g(0.40)               # grass, BT.2408's example
    assert 0.85 < g(0.75) < 0.90, g(0.75)                     # diffuse white, a little below the top
    ramp = g(np.linspace(0, 1, 1001))
    assert np.all(np.diff(ramp) > 0)                          # every level brighter than the last
    assert 0.98 < ramp[-1] < 1.0                              # the brightest HLG reaches the top
    # The top tenth of HLG still spans a good range, where the plain conversion had cut it off.
    assert ramp[-1] - g(0.9) > 0.02 and g(0.9) - g(0.8) > 0.03


def test_colours_keep_their_hue():
    for name, hlg, order in (("canola", (0.62, 0.58, 0.22), "rgb"), ("grass", (0.33, 0.40, 0.20), "grb"),
                             ("sky", (0.46, 0.52, 0.66), "bgr"), ("red car", (0.55, 0.28, 0.18), "rgb")):
        out = colour.hlg_to_normal(np.array(hlg))
        got = "".join("rgb"[i] for i in np.argsort(-out))
        assert got == order, (name, out)
    # Canola stays a deep yellow: blue near zero, as the drone's own normal-colour mode records it
    # (8-11 of 255). Easing vivid colours in light, before encoding, had lifted it to about 54.
    assert colour.hlg_to_normal(np.array((0.57, 0.54, 0.18)))[2] * 255 < 25    # the clips' canola, in the middle
    # Colours beyond what normal colour can show are eased toward grey, not cut to 0 on a channel.
    pure = colour.hlg_to_normal(np.eye(3) * 0.7)
    assert np.all(pure >= 0) and np.all(pure.max(1) > 0.4)
    # The brightest canola is eased in: still yellow, and brighter still means brighter.
    shades = colour.hlg_to_normal(np.array([[s, s * 0.93, s * 0.35] for s in (0.7, 0.8, 0.9, 1.0)]))
    luma = shades @ np.array([0.2126, 0.7152, 0.0722])
    assert np.all(np.diff(luma) > 0.01) and np.all(shades[:, 2] < shades[:, 1]), shades


def _through_table(name: str, rgb: np.ndarray) -> np.ndarray:
    """HLG colours (n x 3, 0-1) through ffmpeg's lut3d with the table."""
    src = (rgb.reshape(1, -1, 3) * 65535 + 0.5).astype("<u2")
    out = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le",
                          "-s", f"{src.shape[1]}x1", "-i", "-", "-vf",
                          f"format=gbrp16le,lut3d=file={name}:interp=tetrahedral,format=rgb48le", "-f", "rawvideo", "-"],
                         input=src.tobytes(), capture_output=True, check=True, cwd=TMP).stdout
    return np.frombuffer(out, "<u2").reshape(-1, 3) / 65535


def test_the_table_matches_the_maths():
    name = colour.lut_file(TMP)
    lines = (TMP / name).read_text().splitlines()
    assert lines[1] == f"LUT_3D_SIZE {colour.SIZE}" and len(lines) == 2 + colour.SIZE ** 3
    # Everyday colours, from dark to the brightest HLG holds: closely.
    everyday = np.array([[s * c for c in col] for col in (
        (0.62, 0.58, 0.22), (0.33, 0.40, 0.20), (0.46, 0.52, 0.66), (0.55, 0.28, 0.18), (0.5, 0.5, 0.5),
        (0.60, 0.47, 0.38), (0.30, 0.25, 0.20)) for s in np.linspace(0.2, 1.6, 57)]).clip(0, 1)
    err = np.abs(_through_table(name, everyday) - colour.hlg_to_normal(everyday)) * 255
    assert err.max() < 3, err.max()      # furthest: the brightest canola's blue, 18 for 16 (it sits at the edge)
    # All kinds of colours, the most vivid too: where a colour crosses the edge of normal colour
    # the maths bends within one step of the table, which the table rounds off.
    rng = np.random.default_rng(1)
    rgb = rng.random((65536, 3)) ** 0.8
    rgb[:, 2] *= rng.random(65536) ** 0.5                       # plenty of yellows
    err_all = np.abs(_through_table(name, rgb) - colour.hlg_to_normal(rgb)) * 255
    print(f"    table vs maths: everyday colours within {err.max():.2f} of 255; all kinds 99 % within "
          f"{np.percentile(err_all, 99):.2f}, the most vivid up to {err_all.max():.1f}")
    assert np.percentile(err_all, 99) < 2.5


# --- real videos ---------------------------------------------------------------------------------
def _pattern() -> np.ndarray:
    """An HLG test picture: a grey ramp along the top, the brightest canola to the darkest along
    the middle, and patches of sky, grass and a red car."""
    img = np.zeros((H, W, 3))
    img[:180] = np.linspace(0, 1, W)[None, :, None]
    s = np.linspace(0.3, 1.0, W)[None, :]
    img[180:360] = np.stack([s, s * 0.93, s * 0.35], -1)
    for k, c in enumerate(((0.46, 0.52, 0.66), (0.33, 0.40, 0.20), (0.55, 0.28, 0.18), (0.75, 0.75, 0.75))):
        img[360:, k * W // 4:(k + 1) * W // 4] = c
    return img


def _hlg_clip() -> media.Clip:
    path = TMP / "hlg.mp4"
    src = (_pattern() * 65535 + 0.5).astype("<u2")
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le",
                    "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-vf",
                    "scale=out_color_matrix=bt2020:out_range=tv,format=p010le,setparams=" + render.HDR_TAGS, "-frames:v", "60",
                    "-c:v", "hevc_nvenc", "-profile:v", "main10", "-rc", "constqp", "-qp", "4",
                    "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
                    str(path)], input=src.tobytes() * 60, check=True)
    clip = media.probe(path)
    assert clip.colour == "hlg", clip
    return clip


def _frame(video: Path, matrix: str, at: float = 1.0) -> np.ndarray:
    """A frame as RGB 0-1: 16-bit for the 10-bit source, 8-bit for the 8-bit videos (read as 16-bit,
    an 8-bit video comes out up to a level too dark: its values are shifted, not scaled)."""
    deep = matrix == "bt2020"
    out = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-ss", str(at), "-i", str(video),
                          "-frames:v", "1", "-vf", f"scale=in_color_matrix={matrix}:in_range=tv:out_range=pc,"
                          f"format={'rgb48le' if deep else 'rgb24'}", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    if deep:
        return np.frombuffer(out, "<u2").reshape(H, W, 3) / 65535
    return np.frombuffer(out, np.uint8).reshape(H, W, 3) / 255


def _inside(img: np.ndarray) -> np.ndarray:
    """The pattern's areas away from their edges (colour is stored at half size, so edges blur)."""
    keep = np.ones((H, W), bool)
    keep[175:185] = keep[355:365] = False
    for k in range(1, 4):
        keep[360:, k * W // 4 - 6:k * W // 4 + 6] = False
    return img[keep]


def _labels(video: Path) -> str:
    """How the file says its colours are to be shown: primaries, transfer and matrix."""
    return subprocess.run([str(paths.ffmpeg_tool("ffprobe")), "-v", "error", "-select_streams", "v:0",
                           "-show_entries", "stream=color_primaries,color_transfer,color_space", "-of", "csv=p=0",
                           str(video)], capture_output=True, text=True, check=True).stdout.strip()


def _flat_top(img: np.ndarray) -> float:
    """How much of the grey ramp is cut off flat at the top."""
    row = img[90, :, 1]
    return float((row >= row.max() - 1 / 255).mean())


def test_the_video_and_the_preview_follow_it():
    clip = _hlg_clip()
    src = _frame(clip.path, "bt2020")
    want = colour.hlg_to_normal(src)
    opts = render.RenderOptions(width=W, height=H, transition=0, fade_in=0, fade_out=0, codec="h264", quality=12)
    # The video, as filmed and with a correction (+0.5 stop), which joins the conversion in
    # 16-bit colour.
    for stops in (0.0, 0.5):
        out = TMP / f"normal-{stops}.mp4"
        render.render([render.Shot(clip, 0, 2, stops, 0.0)], out, opts)
        got = _frame(out, "bt709")
        expected = want if stops == 0 else colour.hlg_to_normal(light.curve(src, "hlg", stops, 0.0))
        err = np.abs(_inside(got) - _inside(expected)) * 255
        print(f"    video ({stops:+.1f} stop): within {np.percentile(err, 99):.1f} of 255 for 99 % of the picture, "
              f"{_flat_top(got):.0%} of the grey ramp flat at the top")
        assert np.percentile(err, 99) < 3.5 and abs(np.mean(_inside(got) - _inside(expected))) * 255 < 1, err
        # (Brightening a ramp that already reaches HLG's top cuts its top off: in real shots the
        # correction stops before highlights run out of room, see light.py.)
        assert stops > 0 or _flat_top(got) < 0.02
        # Labelled as normal colour, or a player would show it as HDR.
        assert _labels(out) == "bt709,bt709,bt709", _labels(out)
    # The Preview copy: made the same way.
    copy = proxies.make(clip)
    try:
        assert _labels(copy) == "bt709,bt709,bt709", _labels(copy)
        got = _frame(copy, "bt709")
        err = np.abs(_inside(got) - _inside(want)) * 255
        print(f"    preview copy: within {np.percentile(err, 99):.1f} of 255 for 99 % of the picture")
        assert np.percentile(err, 99) < 4.5 and abs(np.mean(_inside(got) - _inside(want))) * 255 < 1, err
        # The stills too (the shots' pictures in the window and what the AI looks at).
        still = stills.pull(clip)
        raw = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-i", str(still.files[0]), "-vf",
                              f"scale={W}:{H},format=rgb24", "-f", "rawvideo", "-"], capture_output=True,
                             check=True).stdout
        got = np.frombuffer(raw, np.uint8).reshape(H, W, 3) / 255
        err = np.abs(_inside(got) - _inside(want)) * 255
        print(f"    still: within {np.percentile(err, 50):.1f} of 255 for half the picture, "
              f"{_flat_top(got):.0%} of the grey ramp flat at the top")
        assert np.percentile(err, 50) < 2.5 and abs(np.mean(_inside(got) - _inside(want))) * 255 < 2, err
        # A small 8-bit picture holds the very top of the ramp (250 to 252 of 255) in a level or two.
        assert _flat_top(got) < 0.1
    finally:
        shutil.rmtree(copy.parent, ignore_errors=True)          # this test's own cache folder
    # The plain conversion used before cut a third of the ramp off.
    plain = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-i", str(clip.path), "-frames:v", "1",
                            "-vf", "zscale=tin=arib-std-b67:pin=bt2020:min=bt2020nc:t=bt709:p=bt709:m=bt709:r=tv,"
                            "scale=in_range=tv:out_range=pc,format=rgb48le",
                            "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    old = np.frombuffer(plain, "<u2").reshape(H, W, 3) / 65535
    print(f"    the plain conversion: {_flat_top(old):.0%} of the grey ramp flat at the top")
    assert _flat_top(old) > 0.25


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for test in tests:
            test()
            print("ok ", test.__name__)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
