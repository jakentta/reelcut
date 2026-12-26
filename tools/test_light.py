"""Tests for evening out the exposure, with made-up numbers (no clips needed, except that the
Preview's conversion table is measured with the bundled ffmpeg).

    python tools/test_light.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import light  # noqa: E402


def test_hlg_maths():
    assert abs(float(light.to_scene(0.75, "hlg")) - 1.0) < 1e-9              # 75 % = diffuse white
    assert abs(float(light.from_scene(0.18, "hlg")) - 0.378) < 0.002         # mid grey at 38 %
    x = np.linspace(0, 1, 101)
    for colour in ("hlg", "normal"):
        assert np.allclose(light.from_scene(light.to_scene(x, colour), colour), x, atol=1e-9)


def test_one_stop_doubles_the_light():
    for colour in ("hlg", "normal"):
        for level in (0.05, 0.18, 0.5):
            s = light.from_scene(level, colour)
            out = light.to_scene(light.curve(s, colour, 1.0, 0.0), colour)
            assert abs(float(out) - 2 * level) < 1e-6, (colour, level)
    assert float(light.curve(0.0, "hlg", 1.0, 0.0)) == 0.0                   # black stays black
    assert float(light.curve(1.0, "hlg", 0.5, 0.0)) == 1.0                   # the top stays the top


def test_correction_is_partial_limited_and_keeps_highlights():
    T = 0.36
    stops, black = light.correction((T / 2, 0.001, 1.0), "hlg", T)           # a stop dark
    assert abs(stops - light.STRENGTH) < 0.01 and black == 0.0              # brought 70 % of the way
    stops, _ = light.correction((T / 16, 0.001, 0.2), "hlg", T)              # four stops dark
    assert stops == light.MOST                                               # never more than 1.5
    stops, _ = light.correction((T * 4, 0.001, 2.0), "hlg", T)               # two stops bright
    assert stops == -1.4
    # Dark, but the highlights are near the top already: brightened only as far as they have room.
    stops, _ = light.correction((T / 2, 0.001, 2.5), "hlg", T)
    assert abs(stops - np.log2(3.0 / 2.5)) < 0.01
    stops, _ = light.correction((T / 2, 0.001, 3.5), "hlg", T)               # past the room: not at all
    assert stops == 0.0
    # No dark areas at all (hazy, or a frame full of canola): a gentle black point, no more.
    _, black = light.correction((T, 0.3, 1.0), "hlg", T)
    assert black == light.BLACK_MOST
    _, black = light.correction((T, 0.005, 1.0), "hlg", T)                   # real darks: none
    assert black == 0.0


def test_span_and_target():
    L = light.Light(np.arange(0, 20, 0.5), np.r_[np.full(20, 0.2), np.full(20, 0.8)],
                    np.full(40, 0.01), np.full(40, 1.0))
    key, black, white = L.span(2, 6)
    assert abs(key - 0.2) < 1e-9
    key, _, _ = L.span(8.25, 11.25)                                          # half dark, half bright
    assert abs(key - 0.4) < 1e-9                                             # geometric mean
    assert light.target([(0.1, 0, 0), (0.4, 0, 0), None, (0.2, 0, 0)]) == 0.2


def test_preview_matches_the_conversion():
    hlg, normal = light._hlg_to_normal()
    assert normal[0] == 0 and abs(np.interp(0.75, hlg, normal) - 0.87) < 0.02   # HLG white -> near the top
    assert np.all(np.diff(normal) > 0) and normal[-1] > 0.98                    # nothing cut off
    # Brightening in the Preview: an HLG level, converted, corrected = corrected, then converted.
    for v in (0.2, 0.35, 0.5):
        n = np.interp(v, hlg, normal)
        expected = np.interp(light.curve(v, "hlg", 0.5, 0.0), hlg, normal)
        assert abs(float(light.preview_curve(n, "hlg", 0.5, 0.0)) - expected) < 0.01, v


def test_quick_curve_for_the_preview():
    import subprocess
    from reelcut import paths
    fn = lambda v: light.preview_curve(v, "hlg", 0.54, 0.01)
    e = light.lut_expression(fn)
    assert len(e) < 2000
    ramp = np.repeat(np.tile(np.arange(256, dtype=np.uint8), (2, 1))[:, :, None], 3, axis=2)
    r = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "256x2", "-i", "-", "-vf", f"format=gbrp,lutrgb=r='{e}':g='{e}':b='{e}',format=rgb24",
                        "-f", "rawvideo", "-"], input=ramp.tobytes(), capture_output=True, check=True)
    got = np.frombuffer(r.stdout, np.uint8).reshape(2, 256, 3)[0, :, 1].astype(float)
    want = np.clip(fn(np.arange(256) / 255), 0, 1) * 255
    assert np.abs(got - want).max() <= 1.0, np.abs(got - want).max()     # within one step of 255


def test_lut_file(tmp=Path(__file__).resolve().parent / "_test.cube"):
    try:
        light.write_lut(tmp, lambda x: light.curve(x, "hlg", 0.5, 0.01), size=16)
        lines = tmp.read_text().splitlines()
        assert lines[0] == "LUT_1D_SIZE 16" and len(lines) == 17
        values = [float(line.split()[0]) for line in lines[1:]]
        assert values[0] == 0.0 and values == sorted(values) and values[-1] <= 1.0
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
