"""Tests for the colour looks (looks.py): nothing chosen changes nothing, greys stay in order,
colours keep their hue, .cube files are read right (and bad ones refused), and the Preview, the
normal video and the HDR video all show the same look.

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

import test_colour as tc  # noqa: E402  (its HLG test clip and the way it reads frames)
from reelcut import colour, looks, media, paths, proxies, render  # noqa: E402
from reelcut.looks import Grade  # noqa: E402

TMP = tc.TMP
paths.looks_dir = lambda: TMP / "looks"          # not the user's own .cube files
(TMP / "looks").mkdir()
RNG = np.random.default_rng(3)
RAMP = np.repeat(np.linspace(0, 1, 513)[:, None], 3, 1)
EVERY = [Grade(k) for k in looks.LOOKS] + [
    Grade(contrast=1, saturation=1, warmth=1, tint=1), Grade(contrast=-1, saturation=-1, warmth=-1, tint=-1),
    Grade("vivid", contrast=1, saturation=1), Grade("muted", strength=0.5, warmth=-0.5)]
COLOURS = {"canola": (0.90, 0.89, 0.29), "grass": (0.33, 0.45, 0.22), "sky": (0.45, 0.60, 0.85),
           "red post": (0.61, 0.13, 0.18), "skin": (0.80, 0.60, 0.50)}


def _hue(c) -> float:
    a, b = looks._lab(looks._decode(np.array(c)))[1:]
    return float(np.degrees(np.arctan2(b, a)))


def test_nothing_chosen_changes_nothing():
    v = RNG.random((5000, 3))
    assert np.array_equal(looks.apply(v, Grade()), v) and np.array_equal(looks.apply_hlg(v, Grade()), v)
    assert Grade().neutral and Grade("vivid", strength=0).neutral and Grade(exposure=1).neutral
    assert looks.lut_file(TMP, Grade(exposure=0.5)) is None           # brightness is light.py's
    for g in (Grade(contrast=0.01), Grade("vivid", strength=0.01)):   # and a little changes little
        assert np.abs(looks.apply(v, g) - v).max() < 0.01 and np.abs(looks.apply_hlg(v, g) - v).max() < 0.05
    im = Image.fromarray((v[:4096].reshape(64, 64, 3) * 255).astype(np.uint8))
    assert np.array_equal(np.asarray(looks.picture(im, "hlg", Grade())), np.asarray(im))


def test_greys_stay_in_order_and_inside():
    for g in EVERY:
        for fn in (looks.apply, looks.apply_hlg):
            out = fn(RAMP, g)
            assert np.all(np.diff(out @ np.array([0.2126, 0.7152, 0.0722])) > -1e-6), (g, fn.__name__)
            any_colour = fn(RNG.random((5000, 3)), g)
            assert np.isfinite(any_colour).all() and any_colour.min() >= 0 and any_colour.max() <= 1
    # Contrast and saturation leave greys grey; black and white stay put.
    out = looks.apply(RAMP, Grade("vivid"))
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
    for name, c in COLOURS.items():
        for look in ("natural", "vivid"):                          # more colour must not turn it into another colour
            d = abs((_hue(looks.apply(np.array([c]), Grade(look))[0]) - _hue(c) + 180) % 360 - 180)
            assert d < 5, (name, look, d)
    # Vivid lifts the pale sky more than the canola, which is vivid already.
    def gain(c):
        a, b = (np.hypot(*looks._lab(looks._decode(x))[1:]) for x in (np.array(c), looks.apply(np.array([c]), Grade("vivid"))[0]))
        return b / a
    assert gain((0.62, 0.70, 0.80)) > 1.3 and gain(COLOURS["canola"]) < 1.25, (gain((0.62, 0.70, 0.80)), gain(COLOURS["canola"]))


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
    g = Grade(looks.OWN, lut=lut, lut_name="My look")
    v = RNG.random((3000, 3))
    assert g.name == "My look" and np.abs(looks.apply(v, g) - v * [1, 0.8, 0.6]).max() < 1e-5
    assert np.abs(looks.apply(v, Grade(looks.OWN, 0.5, lut)) - v * [1, 0.9, 0.8]).max() < 1e-5        # half of it
    # In HDR a .cube that changes nothing changes nothing, and this one takes blue and green away.
    (TMP / "same.cube").write_text(_cube_text(lambda c: c, 5))
    same = Grade(looks.OWN, lut=looks.add_cube(TMP / "same.cube"))
    assert np.abs(looks.apply_hlg(v, same) - v).max() < 1e-4
    grey = looks.apply_hlg(np.full((1, 3), 0.5), g)[0]
    assert grey[0] > grey[1] > grey[2], grey


def test_kept_with_the_edit():
    g = Grade("cinematic", 0.7, contrast=-0.25, warmth=0.1, exposure=0.4)
    assert Grade.from_dict(g.to_dict()) == g and Grade().to_dict() == {} and Grade.from_dict(None) == Grade()
    assert Grade.from_dict({"look": "from the future", "contrast": 9, "tint": "x"}) == Grade(contrast=1)


def test_the_tables_match_the_maths():
    everyday = np.array([[s * x for x in c] for c in COLOURS.values() for s in np.linspace(0.1, 1.1, 40)]).clip(0, 1)
    for g in EVERY:
        for hdr, fn in ((False, looks.apply), (True, looks.apply_hlg)):
            name = looks.lut_file(TMP, g, 0.2, hdr)
            err = np.abs(tc._through_table(name, everyday) - fn(everyday, g, 0.2)) * 255
            assert np.percentile(err, 99) < 3 and err.max() < 8, (g, hdr, err.max())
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
        for g, w in ((Grade("vivid"), 0.0), (Grade("cinematic", contrast=0.2), 0.4)):
            shots = [render.Shot(clip, 0, 2, warmth=w)]
            want = looks.apply(colour.hlg_to_normal(src), g, w)
            for kind, opts in (("preview", render.preview_options(grade=g, **keep)),
                               ("normal", render.RenderOptions(codec="h264", grade=g, **size, **keep)),
                               ("hdr", render.RenderOptions(hdr=True, grade=g, **size, **keep))):
                out = render.render(shots, TMP / f"look-{kind}.mp4", opts)
                hdr = kind == "hdr"
                got = tc._frame(out, "bt2020" if hdr else "bt709")
                expected = looks.apply_hlg(src, g, w) if hdr else want
                err = np.abs(tc._inside(got) - tc._inside(expected)) * 255
                print(f"    {g.look}, {kind}: within {np.percentile(err, 50):.1f} of 255 for half the picture, "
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
                    print(f"    {g.look}: the HDR video, seen in normal colour, is within {np.percentile(off, 50):.3f} "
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
    g = Grade("warm", exposure=0.5)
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
        for look in (Grade(), Grade("vivid")):
            out = render.render([render.Shot(clip, 0, 2)], TMP / "flat-out.mp4", render.RenderOptions(grade=look, **size))
            err = np.abs(tc._inside(tc._frame(out, "bt709")) - tc._inside(looks.apply(want, look))) * 255
            print(f"    flat clip in the video ({look.look}): within {np.percentile(err, 50):.1f} of 255 for half the "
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
