"""Tests for the colour looks (looks.py): nothing chosen changes nothing, greys stay in order,
colours keep their hue or go where the look says, looks add up, .cube files are read right (and bad
ones refused), and the Preview, the normal video and the HDR video all show the same look.

    python tools/test_looks.py
"""
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
import test_colour as tc  # noqa: E402  (its HLG test clip and the way it reads frames)
from reelcut import colour, light, looks, media, paths, proxies, render  # noqa: E402
from reelcut.looks import Grade  # noqa: E402

TMP = tc.TMP
paths.looks_dir = lambda: TMP / "looks"          # not the user's own .cube files
(TMP / "looks").mkdir()
RNG = np.random.default_rng(3)
RAMP = np.repeat(np.linspace(0, 1, 513)[:, None], 3, 1)
EVERY = [Grade.of(k) for k in looks.LOOKS] + [
    Grade(contrast=1, saturation=1, warmth=1, tint=1), Grade(contrast=-1, saturation=-1, warmth=-1, tint=-1),
    Grade.of("vivid", contrast=1, saturation=1), Grade.of(("muted", 0.5), warmth=-0.5),
    Grade.of("warm", "cinematic"), Grade.of("teal_orange", "density", ("moody", 0.6)), Grade.of(*looks.LOOKS)]
COLOURS = {"canola": (0.90, 0.89, 0.29), "grass": (0.33, 0.45, 0.22), "sky": (0.45, 0.60, 0.85),
           "red post": (0.61, 0.13, 0.18), "skin": (0.80, 0.60, 0.50)}


def _hue(c) -> float:
    a, b = looks._lab(looks._decode(np.array(c)))[1:]
    return float(np.degrees(np.arctan2(b, a)))


def _turned(c, g: Grade) -> float:
    """How far a grade turns a colour's hue, in degrees (-180 to 180)."""
    return (_hue(looks.apply(np.array([c]), g)[0]) - _hue(c) + 180) % 360 - 180


def _colourful(c) -> float:
    return float(np.hypot(*looks._lab(looks._decode(np.array(c, dtype=float)))[1:]))


def test_nothing_chosen_changes_nothing():
    v = RNG.random((5000, 3))
    assert np.array_equal(looks.apply(v, Grade()), v) and np.array_equal(looks.apply_hlg(v, Grade()), v)
    assert Grade().neutral and Grade.of(("vivid", 0)).neutral and Grade(exposure=1).neutral
    assert Grade(halation=1, glow=1, grain=1).neutral                 # film.py's: no table of colours
    assert looks.lut_file(TMP, Grade(exposure=0.5)) is None           # brightness is light.py's
    for g in (Grade(contrast=0.01), Grade.of(("vivid", 0.01))):       # and a little changes little
        assert np.abs(looks.apply(v, g) - v).max() < 0.01 and np.abs(looks.apply_hlg(v, g) - v).max() < 0.05
    im = Image.fromarray((v[:4096].reshape(64, 64, 3) * 255).astype(np.uint8))
    assert np.array_equal(np.asarray(looks.picture(im, "hlg", Grade())), np.asarray(im))


def test_greys_stay_in_order_and_inside():
    for g in EVERY:
        for fn in (looks.apply, looks.apply_hlg):
            y = fn(RAMP, g) @ np.array([0.2126, 0.7152, 0.0722])
            # (Several contrasty looks and lifted blacks together: the very darkest greys may dip, but
            # by far less than the eye or an 8-bit video could show.)
            dip = (np.maximum.accumulate(y) - y).max() * 255
            assert dip < (1e-3 if len(g.looks) < 2 else 0.2), (g, fn.__name__, dip)
            any_colour = fn(RNG.random((5000, 3)), g)
            assert np.isfinite(any_colour).all() and any_colour.min() >= 0 and any_colour.max() <= 1
    # Contrast and saturation leave greys grey; black and white stay put.
    out = looks.apply(RAMP, Grade.of("vivid"))
    assert np.abs(out - out[:, :1]).max() < 1e-6 and out[0].max() < 1e-6 and out[-1].min() > 0.999
    assert np.ptp(looks.apply(RNG.random((500, 3)), Grade(saturation=-1)), axis=1).max() < 1e-6      # black and white


def test_looks_do_what_they_say():
    grey = np.full((1, 3), 0.5)
    warm, cool = looks.apply(grey, Grade(warmth=1))[0], looks.apply(grey, Grade(warmth=-1))[0]
    assert warm[0] > warm[1] > warm[2] and cool[0] < cool[1] < cool[2], (warm, cool)
    assert abs(warm @ np.array([0.2126, 0.7152, 0.0722]) - 0.5) < 0.01            # warmer, not brighter
    green, magenta = looks.apply(grey, Grade(tint=-1))[0], looks.apply(grey, Grade(tint=1))[0]
    assert green[1] > max(green[0], green[2]) and magenta[1] < min(magenta[0], magenta[2])
    shot = looks.apply(grey, Grade(), warmth=0.5)[0]
    assert shot[0] > shot[2] and np.allclose(shot, looks.apply(grey, Grade(warmth=0.5))[0])   # one shot's own
    # Blacks: only the darkest parts, in the whole video or in one shot, together no further than the slider goes.
    dark, mid = np.full((1, 3), 0.15), np.full((1, 3), 0.55)
    down, up = Grade(blacks=-0.5), Grade(blacks=0.5)
    assert looks.apply(dark, down).max() < 0.08 and looks.apply(dark, up).min() > 0.17
    assert np.abs(looks.apply(mid, down) - mid).max() < 0.01 and np.abs(looks.apply(mid, up) - mid).max() < 0.01
    assert np.allclose(looks.apply(dark, Grade(), blacks=-0.5), looks.apply(dark, down))
    assert np.allclose(looks.apply(dark, Grade(blacks=-0.8), blacks=-0.8), looks.apply(dark, Grade(blacks=-1)))
    assert looks.apply_hlg(dark, down).max() < 0.12 and np.abs(looks.apply_hlg(mid, down) - mid).max() < 0.01
    water = np.array([[0.20, 0.24, 0.30]])                         # (dark blue water stays blue, and as blue)
    was, now = (looks._lab(looks._decode(c))[0] for c in (water, looks.apply(water, down)))
    assert abs(np.arctan2(*now[2:0:-1]) - np.arctan2(*was[2:0:-1])) < 0.02 and now[0] < was[0] - 0.03
    assert abs(np.hypot(*now[1:]) / now[0] - np.hypot(*was[1:]) / was[0]) < 0.01
    for name, c in COLOURS.items():
        for look in ("natural", "vivid"):                          # more colour must not turn it into another colour
            assert abs(_turned(c, Grade.of(look))) < 5, (name, look, _turned(c, Grade.of(look)))
    # Vivid lifts the pale sky more than the canola, which is vivid already.
    def gain(c):
        a, b = (np.hypot(*looks._lab(looks._decode(x))[1:]) for x in (np.array(c), looks.apply(np.array([c]), Grade.of("vivid"))[0]))
        return b / a
    assert gain((0.62, 0.70, 0.80)) > 1.3 and gain(COLOURS["canola"]) < 1.25, (gain((0.62, 0.70, 0.80)), gain(COLOURS["canola"]))


def test_the_looks_of_the_cinema():
    def seen(c, look):
        return looks.apply(np.array([c], dtype=float), Grade.of(look))[0]
    dark, light = (0.18, 0.18, 0.18), (0.80, 0.80, 0.80)

    # Teal and orange: skies and shadows one way, skin and warm light the other; a red car stays red.
    r, g, b = seen(dark, "teal_orange")
    assert r < g - 0.01 and r < b - 0.01, (r, g, b)
    r, g, b = seen(light, "teal_orange")
    assert r > g > b, (r, g, b)
    assert 195 < _hue(seen(COLOURS["sky"], "teal_orange")) % 360 < 245 < _hue(COLOURS["sky"]) % 360
    assert 45 < _hue(seen(COLOURS["skin"], "teal_orange")) < 75 and abs(_turned(COLOURS["red post"], Grade.of("teal_orange"))) < 15

    # Film density: strong colours get deeper, by getting darker; greys hardly change; cyan in the shadows.
    for name in ("sky", "canola", "skin", "red post"):
        c, now = COLOURS[name], seen(COLOURS[name], "density")
        was, is_ = (looks._lab(looks._decode(np.array(x)))[0] for x in (c, now))
        rich = (_colourful(now) / is_) / (_colourful(c) / was)
        assert is_ < was - 0.02 and rich > (0.93 if name == "red post" else 1.05), (name, was, is_, rich)
    r, g, b = seen(dark, "density")
    assert r < g - 0.02 and r < b - 0.02 and abs(np.mean(seen((0.5,) * 3, "density")) - 0.5) < 0.05

    # Moody with a pop: blacks lifted and cool, the greens and blues quiet, the warm things as they were.
    black = seen((0, 0, 0), "moody")
    assert 0.03 < black.mean() < 0.15 and black[2] > black[0], black
    kept = {k: _colourful(seen(c, "moody")) / _colourful(c) for k, c in COLOURS.items()}
    assert min(kept["skin"], kept["red post"]) > 0.95 and max(kept["grass"], kept["sky"]) < 0.80, kept
    assert abs(_turned(COLOURS["skin"], Grade.of("moody"))) < 12

    # Retro neon: washed out (no real black), magenta in the shadows, cyan in the light.
    black, r_g_b, bright = seen((0, 0, 0), "neon"), seen(dark, "neon"), seen(light, "neon")
    assert black.mean() > 0.04 and r_g_b[1] < min(r_g_b[0], r_g_b[2]) and bright[0] < min(bright[1], bright[2])


def test_colours_go_round_the_circle_in_order():
    # A look that turns hues must not turn one past its neighbour: a smooth sky or a sunset would fold
    # back on itself, with an edge down the middle.
    for name, r in looks.LOOKS.items():
        if r.hues:
            turn = looks._hue_curves(r.hues)[:, 0]
            slope = 1 + np.diff(np.append(turn, turn[0])) * looks.HUE_STEPS / 360
            assert slope.min() > 0.1, (name, slope.min())
    a = np.radians(np.arange(0, 360, 0.5))
    ring = looks._encode(np.maximum(looks._light(np.stack([np.full_like(a, 0.65), 0.07 * np.cos(a), 0.07 * np.sin(a)], -1)), 0))
    for g in EVERY[:9]:
        out = looks.apply(ring, g)
        step = np.linalg.norm(np.diff(out, axis=0, append=out[:1]), axis=1) * 255       # half a degree further on
        assert step.max() < 4, (g, step.max())


def test_looks_add_up():
    # In any order they were ticked it is the same look, and each does its part.
    both = Grade.of("cinematic", ("warm", 0.8))
    assert both == Grade.of(("warm", 0.8), "cinematic") and both.looks == (("warm", 0.8), ("cinematic", 1.0))
    v = RNG.random((3000, 3))
    one_by_one = looks.apply(looks.apply(v, Grade.of(("warm", 0.8))), Grade.of("cinematic"))
    assert np.abs(looks.apply(v, both) - one_by_one).max() < 1e-9
    for one, other in (("warm", "cinematic"), ("cinematic", "warm")):
        assert np.abs(looks.apply(v, Grade.of(one, other)) - looks.apply(v, Grade.of(one))).mean() > 0.01
    assert looks.lut_file(TMP, both) == looks.lut_file(TMP, Grade.of(("warm", 0.8), "cinematic"))
    # Ticking and unticking.
    g = both.with_look("neon", 0.5)
    assert g.strength("neon") == 0.5 and g.strength("vivid") is None and g.with_look("neon", None) == both
    assert g.with_look("warm", 0).strength("warm") == 0 and Grade.of(("warm", 0)).used == []
    # One look alone keeps the table it always had (cached ones stay good), whatever film's effects are.
    alone = looks.lut_file(TMP, Grade.of("warm"))
    assert alone == looks.lut_file(TMP, Grade.of("warm", ("vivid", 0), grain=0.5, exposure=0.3))


def _cube_text(fn, n=17, head="", low=0.0, high=1.0) -> str:
    g = np.linspace(low, high, n)
    rows = [fn(np.array([r, gg, b])) for b in g for gg in g for r in g]
    return f"{head}LUT_3D_SIZE {n}\n" + "\n".join("%.6f %.6f %.6f" % tuple(r) for r in rows)


def test_cube_files_are_read_right():
    v = RNG.random((2000, 3))
    swap = looks.parse_cube(_cube_text(lambda c: c[[2, 1, 0]], head='# a comment\nTITLE "Swap"\n'))     # red <-> blue
    assert swap.title == "Swap" and np.abs(swap(v) - v[:, ::-1]).max() < 1e-5
    half = looks.parse_cube(_cube_text(lambda c: c / 2, 9, "DOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n", high=2.0))
    assert np.abs(half(v) - v / 2).max() < 1e-5                    # a table for values up to 2
    curve = looks.parse_cube("LUT_1D_SIZE 3\r\n0 0 0\r\n0.8 0.5 0.2\r\n1 1 1\r\n")
    assert np.allclose(curve(np.full((1, 3), 0.5)), [[0.8, 0.5, 0.2]])
    both = looks.parse_cube("LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n0 0 0\n0.5 0.5 0.5\n" + _cube_text(lambda c: c, 2).split("\n", 1)[1])
    assert np.abs(both(v) - v / 2).max() < 1e-6
    for bad in ("", "hello", "LUT_3D_SIZE 2\n0 0 0\n", "LUT_3D_SIZE two\n", "LUT_3D_SIZE 1\n0 0 0\n",
                _cube_text(lambda c: c, 3).replace("1.000000", "nan", 1), _cube_text(lambda c: c, 3) + "\n0.1 0.2"):
        try:
            looks.parse_cube(bad)
        except looks.BadCube as ex:
            assert str(ex)
        else:
            raise AssertionError(f"accepted: {bad[:40]!r}")


def test_your_own_cube_file():
    f = TMP / "My look.cube"
    f.write_text(_cube_text(lambda c: np.array([c[0], c[1] * 0.8, c[2] * 0.6])), encoding="utf-8-sig")
    lut = looks.add_cube(f)
    assert looks.add_cube(f) == lut and looks.has_cube(lut) and not looks.has_cube("../x.cube") and not looks.has_cube("")
    f.unlink()                                                     # the copy is enough
    g = Grade.of(looks.OWN, lut=lut, lut_name="My look")
    v = RNG.random((3000, 3))
    assert np.abs(looks.apply(v, g) - v * [1, 0.8, 0.6]).max() < 1e-5
    assert np.abs(looks.apply(v, Grade.of((looks.OWN, 0.5), lut=lut)) - v * [1, 0.9, 0.8]).max() < 1e-5       # half of it
    # With others it comes last.
    warm = looks.apply(v, Grade.of("warm"))
    assert np.abs(looks.apply(v, Grade.of(looks.OWN, "warm", lut=lut)) - warm * [1, 0.8, 0.6]).max() < 1e-5
    # In HDR a .cube that changes nothing changes nothing, and this one takes blue and green away.
    (TMP / "same.cube").write_text(_cube_text(lambda c: c, 5))
    same = Grade.of(looks.OWN, lut=looks.add_cube(TMP / "same.cube"))
    assert np.abs(looks.apply_hlg(v, same) - v).max() < 1e-4
    grey = looks.apply_hlg(np.full((1, 3), 0.5), g)[0]
    assert grey[0] > grey[1] > grey[2], grey


def test_how_bright_a_picture_is():
    a = np.zeros((100, 100, 3), np.uint8)
    a[10:90], a[90:] = (128, 128, 128), (255, 255, 255)
    x = looks.levels(Image.fromarray(a))
    assert x.counts.shape == (3, x.BINS) and (x.counts.sum(1) == 10000).all()
    assert (x.counts[:, [0, 64, 127]] == [1000, 8000, 1000]).all() and abs(x.black - 0.1) < 1e-9 and abs(x.white - 0.1) < 1e-9
    assert x.dark == 0 and abs(x.bright - 1) < 1e-6
    grey = Image.fromarray(np.tile(np.linspace(60, 200, 256).astype(np.uint8)[None, :, None], (40, 1, 3)))
    was, now = (looks.levels(looks.picture(grey, "normal", Grade(), blacks=b)) for b in (0.0, -1.0))
    assert was.black == was.white == 0 and now.dark < was.dark - 0.05 and abs(now.bright - was.bright) < 0.01


def test_kept_with_the_edit():
    g = Grade.of(("cinematic", 0.7), "warm", contrast=-0.25, blacks=-0.3, warmth=0.1, exposure=0.4, halation=0.4,
                 grain=1)
    assert Grade.from_dict(g.to_dict()) == g and Grade().to_dict() == {} and Grade.from_dict(None) == Grade()
    assert Grade.from_dict({"looks": {"from the future": 1, "warm": 7, "vivid": "x"}, "contrast": 9, "tint": "x",
                            "grain": -1}) == Grade.of("warm", contrast=1)
    # Saved before looks could be combined: one look and its strength.
    assert Grade.from_dict({"look": "cinematic", "strength": 0.7, "contrast": -0.25}) == Grade.of(("cinematic", 0.7), contrast=-0.25)
    assert Grade.from_dict({"look": "muted"}) == Grade.of("muted") and Grade.from_dict({"look": "none", "warmth": 1}) == Grade(warmth=1)
    assert Grade.from_dict({"look": "own", "lut": "a.cube", "lut_name": "A"}) == Grade.of(looks.OWN, lut="a.cube", lut_name="A")


def test_the_tables_match_the_maths():
    from concurrent.futures import ThreadPoolExecutor
    everyday = np.array([[s * x for x in c] for c in COLOURS.values() for s in np.linspace(0.1, 1.1, 40)]).clip(0, 1)

    def check(g, hdr):
        name = looks.lut_file(TMP, g, 0.2, hdr)
        err = np.abs(tc._through_table(name, everyday) - (looks.apply_hlg if hdr else looks.apply)(everyday, g, 0.2)) * 255
        assert np.percentile(err, 99) < 3 and err.max() < 8, (g, hdr, err.max())
        return name
    with ThreadPoolExecutor(4) as pool:                  # (a table takes about two seconds to work out)
        name = list(pool.map(lambda x: check(*x), [(g, hdr) for g in EVERY for hdr in (False, True)]))[-1]
    # Made once; tables nobody has used for days are cleared away.
    old = TMP / "look-normal-0123456789ab.cube"
    old.write_text("x")
    os.utime(old, (time.time() - 9e5,) * 2)
    looks.lut_file(TMP, Grade(contrast=0.123))
    assert not old.exists() and (TMP / name).exists()


def test_preview_video_and_hdr_show_the_same_look():
    clip = tc._hlg_clip()
    src = tc._frame(clip.path, "bt2020")
    keep = dict(transition=0, fade_in=0, fade_out=0)
    size = dict(width=tc.W, height=tc.H, quality=12)
    copy = proxies.make(clip)
    try:
        for g, w, b in ((Grade.of("vivid"), 0.0, 0.0), (Grade.of("cinematic", contrast=0.2), 0.4, 0.0),
                        (Grade.of("warm", "teal_orange", ("density", 0.6)), 0.0, 0.0), (Grade(), 0.0, -0.5)):
            shots = [render.Shot(clip, 0, 2, warmth=w, blacks=b)]
            want = looks.apply(colour.hlg_to_normal(src), g, w, b)
            for kind, opts in (("preview", render.preview_options(grade=g, **keep)),
                               ("normal", render.RenderOptions(codec="h264", grade=g, **size, **keep)),
                               ("hdr", render.RenderOptions(hdr=True, grade=g, **size, **keep))):
                out = render.render(shots, TMP / f"look-{kind}.mp4", opts)
                hdr = kind == "hdr"
                got = tc._frame(out, "bt2020" if hdr else "bt709")
                expected = looks.apply_hlg(src, g, w, b) if hdr else want
                err = np.abs(tc._inside(got) - tc._inside(expected)) * 255
                name = " + ".join(k for k, _ in g.looks) or "blacks down"
                print(f"    {name}, {kind}: within {np.percentile(err, 50):.1f} of 255 for half the picture, "
                      f"{np.percentile(err, 99):.1f} for 99 %")
                assert np.percentile(err, 50) < 1.6 and np.percentile(err, 99) < (9 if kind == "preview" else 5)
                assert abs(np.mean(tc._inside(got) - tc._inside(expected))) * 255 < 1.2     # nor darker or brighter
                assert tc._labels(out) == ("bt2020nc,arib-std-b67,bt2020" if hdr else "bt709,bt709,bt709"), tc._labels(out)
                if hdr:
                    # Seen in normal colour, it is the same look: compared as the eye does (in Oklab), and
                    # away from the highlights, which have more room in HDR.
                    seen = colour.hlg_to_normal(got)
                    mid = (want.max(-1) < 0.8) & (want.max(-1) > 0.15)
                    off = np.linalg.norm(looks._lab(looks._decode(seen[mid])) - looks._lab(looks._decode(want[mid])), axis=-1)
                    print(f"    {name}: the HDR video, seen in normal colour, is within {np.percentile(off, 50):.3f} "
                          f"for half and {np.percentile(off, 95):.3f} for 95 % (0.02 is just visible)")
                    assert np.percentile(off, 50) < 0.012 and np.percentile(off, 95) < 0.04
    finally:
        shutil.rmtree(copy.parent, ignore_errors=True)


def test_a_normal_clip_gets_it_too_and_brightness_comes_first():
    import subprocess
    path = TMP / "normal.mp4"
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=0x5a7846:s=960x540:r=30:d=2", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709", "-c:v", "h264_nvenc", "-rc", "constqp",
                    "-qp", "4", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(path)], check=True)
    clip = media.probe(path)
    assert clip.colour == "normal"
    plain = tc._frame(clip.path, "bt709")[100, 100]
    g = Grade.of("warm", exposure=0.5)
    out = render.render([render.Shot(clip, 0, 2)], TMP / "normal-out.mp4", render.RenderOptions(
        width=960, height=540, transition=0, fade_in=0, fade_out=0, codec="h264", quality=12, grade=g))
    got = tc._frame(out, "bt709")[100, 100]
    brighter = np.asarray(looks.picture(Image.fromarray((np.full((2, 2, 3), plain) * 255).astype(np.uint8)), "normal",
                                        Grade(exposure=0.5)))[0, 0] / 255
    want = looks.apply(brighter[None], g)[0]
    assert np.abs(got - want).max() * 255 < 3, (got * 255, want * 255)
    # And the window's before/after picture shows the same.
    seen = np.asarray(looks.picture(Image.fromarray(np.full((8, 8, 3), np.round(plain * 255), np.uint8)), "normal", g))[4, 4]
    assert np.abs(seen - got * 255).max() < 4, (seen, got * 255)


def test_a_shot_plays_as_it_is_set():
    """What is put on every picture while a shot plays (looks.recolour, looks.playing), against the exact way."""
    rgb = np.random.default_rng(3).integers(0, 256, (90, 160, 3), np.uint8)
    for kind in ("hlg", "normal"):
        for g, stops, black, warmth, blacks in ((Grade(), 0.6, 0.0, 0.0, 0.0), (Grade(), -0.4, 0.01, 0.3, -0.5),
                                                (Grade.of("cinematic", contrast=0.3, exposure=0.3), 0.2, 0.0, -0.4, 0.3)):
            v = light.preview_curve(rgb / 255, kind, stops + g.exposure, black, g.exposure > 0.01)
            want = np.clip(looks.apply(v, looks.replace(g, exposure=0.0), warmth, blacks), 0, 1) * 255
            off = np.abs(looks.playing(kind, g, stops, black, warmth, None, blacks)(rgb, 0.0) - want)
            assert off.mean() < 1 and np.percentile(off, 99) < 6, (kind, g, off.mean(), np.percentile(off, 99))
    # Nothing set: nothing is done. The exposure held steady: every picture by its own moment in the shot.
    assert looks.playing("hlg", Grade()) is None
    assert looks.recolour(rgb, "hlg", Grade()) is rgb
    hold = light.Hold(np.array([0.0, 2.0]), np.array([-0.5, 0.5]), 1.0)
    put, grey = looks.playing("normal", Grade(), hold=hold, start=10.0), np.full((4, 4, 3), 100, np.uint8)
    a, b, c, late = (int(put(grey, t)[0, 0, 0]) for t in (10.0, 11.0, 12.0, 15.0))
    assert a < b == 100 < c == late, (a, b, c, late)


# --- flat footage ------------------------------------------------------------------------------------------
def _flatten(v):
    """A made-up flat colour like D-Log M: lifted blacks, a low top and weak colours."""
    v = np.asarray(v, dtype=float)
    grey = (v @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    return 0.14 + 0.62 * (grey + 0.55 * (v - grey)) ** 0.8


def _unflatten(f):
    g = np.clip((np.asarray(f, dtype=float) - 0.14) / 0.62, 0, None) ** (1 / 0.8)
    grey = (g @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    return np.clip(grey + (g - grey) / 0.55, 0, 1)


def test_dji_says_when_a_clip_is_flat():
    from reelcut import camera

    def part(number: int, body: bytes) -> bytes:
        return bytes([number << 3 | 2, len(body)]) + body

    def track(mode: int | None) -> bytes:
        """The start of a clip's record, as DJI writes it (normal colour is simply left out)."""
        colour_mode = part(3, b"" if mode is None else bytes([1 << 3, mode]))
        return part(1, b"dvtm_test.proto") + part(2, part(1, b"head") + part(2, part(1, b"lens") + colour_mode)) + part(3, b"frame")
    assert camera._log_of(track(19)) == "D-Log M" and camera._log_of(track(2)) == "D-Log"
    assert camera._log_of(track(None)) == "" and camera._log_of(track(9)) == "" and camera._log_of(track(1)) == ""    # HLG, D-Cinelike
    assert camera._log_of(b"") == "" and camera._log_of(b"\xff\xff\xff") == ""


def test_flat_footage_is_converted_first():
    import subprocess
    from dataclasses import replace
    from reelcut import light, space, stills
    scene = np.clip(colour.hlg_to_normal(tc._pattern()), 0.02, 0.97)           # a picture in normal colour
    made = {}
    for name, img in (("plain", scene), ("flat", _flatten(scene))):
        made[name] = TMP / f"{name}.mp4"
        subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le",
                        "-s", f"{tc.W}x{tc.H}", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,"
                        "format=p010le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709", "-frames:v", "60",
                        "-c:v", "hevc_nvenc", "-profile:v", "main10", "-rc", "constqp", "-qp", "4", "-color_primaries", "bt709",
                        "-color_trc", "bt709", "-colorspace", "bt709", str(made[name])],
                       input=(img * 65535 + 0.5).astype("<u2").tobytes() * 60, check=True)
    cube = TMP / "Flat to normal.cube"
    n = 33
    g = np.linspace(0, 1, n)
    rows = _unflatten(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)).transpose(2, 1, 0, 3).reshape(-1, 3)
    cube.write_text(f"LUT_3D_SIZE {n}\n" + "\n".join("%.6f %.6f %.6f" % tuple(r) for r in rows))
    plain, flat = media.probe(made["plain"]), media.probe(made["flat"])
    assert flat.colour == "normal" and flat.log == ""                           # no DJI record in a made-up clip
    flat = replace(flat, log="D-Log M", camera="DJI Test")
    clip = looks.convert(flat, looks.add_cube(cube), "Flat to normal")
    # Converted, it is another clip to the caches, but one that belongs to the same file.
    assert clip.key != flat.key and space.is_kept(clip.key, {flat.key}) and not space.is_kept(clip.key, {plain.key})
    assert looks.convert(clip, "").key == flat.key and "converted" in clip.describe() and "flat" in flat.describe()
    want = scene
    size = dict(width=tc.W, height=tc.H, quality=12, transition=0, fade_in=0, fade_out=0, codec="h264")
    folders = []
    try:
        for look in (Grade(), Grade.of("vivid")):
            out = render.render([render.Shot(clip, 0, 2)], TMP / "flat-out.mp4", render.RenderOptions(grade=look, **size))
            err = np.abs(tc._inside(tc._frame(out, "bt709")) - tc._inside(looks.apply(want, look))) * 255
            print(f"    flat clip in the video ({'vivid' if look.looks else 'no look'}): within {np.percentile(err, 50):.1f} of 255 for half the "
                  f"picture, {np.percentile(err, 99):.1f} for 99 %")
            assert np.percentile(err, 50) < 1.5 and np.percentile(err, 99) < 6
        # The same correction as for the clip that was normal to start with: its light is measured converted.
        a, b = light.measure(plain), light.measure(clip)
        folders += [paths.cache_dir() / plain.key, paths.cache_dir() / clip.key]
        assert np.abs(np.log2(a.key / b.key)).max() < 0.05 and np.abs(a.white - b.white).max() < 0.05, (a.key, b.key)
        two = [tc._frame(render.render([render.Shot(c, 0, 2, 0.4, 0.01)], TMP / "two.mp4", render.RenderOptions(**size)), "bt709")
               for c in (plain, clip)]
        assert np.percentile(np.abs(tc._inside(two[0]) - tc._inside(two[1])), 99) * 255 < 6
        # The Preview's copy and the stills are converted too, and the Preview doesn't do it twice.
        copy = proxies.make(clip)
        out = render.render([render.Shot(clip, 0, 2)], TMP / "flat-preview.mp4", render.preview_options(
            transition=0, fade_in=0, fade_out=0))
        still = np.asarray(Image.open(stills.pull(clip).files[0]).convert("RGB").resize((tc.W, tc.H))) / 255
        for what, got in (("copy", tc._frame(copy, "bt709")), ("preview", tc._frame(out, "bt709")), ("still", still)):
            err = np.abs(tc._inside(got) - tc._inside(want)) * 255
            print(f"    flat clip, {what}: within {np.percentile(err, 50):.1f} of 255 for half the picture")
            assert np.percentile(err, 50) < 2.5, what
    finally:
        for f in folders:
            shutil.rmtree(f, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for test in tests:
            test()
            print("ok ", test.__name__)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
