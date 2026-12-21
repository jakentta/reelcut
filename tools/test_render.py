"""Tests for how the video is put together (the ffmpeg command), without making a video.

    python tools/test_render.py
"""
import re
import sys
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import looks, render, styles  # noqa: E402
from reelcut.media import Clip  # noqa: E402


def clip(name="a.MP4", fps=60000 / 1001, w=3840, h=2160, transfer="arib-std-b67", depth=10) -> Clip:
    return Clip(path=Path(name), duration=120, width=w, height=h, fps=fps, codec="hevc",
                pix_fmt="yuv420p10le" if depth > 8 else "yuv420p", bit_depth=depth, transfer=transfer,
                primaries="bt2020", matrix="bt2020nc", camera="DJI Mini4 Pro",
                recorded=datetime(2026, 9, 12), size=1, mtime_ns=1)


def graph(cmd):
    return cmd[cmd.index("-filter_complex") + 1]


def test_dissolve_offsets_and_length():
    shots = [render.Shot(clip(), 10, 16), render.Shot(clip(), 30, 38), render.Shot(clip(), 50, 55)]
    opts = render.RenderOptions(transition=1.0)
    cmd, length = render.build_command(shots, Path("out.mp4"), opts)
    assert abs(length - (6 + 8 + 5 - 2)) < 1e-9
    offsets = [float(x) for x in re.findall(r"xfade=transition=fade:duration=1.000:offset=([\d.]+)", graph(cmd))]
    # Each dissolve starts one second before the end of everything so far.
    assert offsets == [5.0, 12.0], offsets
    assert "fade=t=out:st=15.000:d=2.000" in graph(cmd)
    assert cmd[cmd.index("-t", cmd.index("-filter_complex")) + 1] == "17.000"


def test_every_cut_falls_on_its_frame():
    # Hard cuts at times that aren't whole frames: each shot gets exactly the frames it covers, so
    # the cuts can't drift later shot by shot (they did, by a frame a shot, before).
    lengths = (1.517, 2.033, 1.25, 3.001, 0.987, 2.5)
    shots = [render.Shot(clip(), 10 + i, 10 + i + L) for i, L in enumerate(lengths)]
    fps = Fraction(60000, 1001)
    cmd, length = render.build_command(shots, Path("out.mp4"), render.RenderOptions(transition=0, fps=fps))
    counts = [int(x) for x in re.findall(r"trim=end_frame=(\d+)", graph(cmd))]
    assert len(counts) == len(shots)
    cuts = [round(t * fps) for t in np.cumsum(lengths)]
    assert list(np.cumsum(counts)) == cuts, (counts, cuts)
    # With dissolves, each shot covers its own stretch of the video, overlaps included.
    cmd, length = render.build_command(shots, Path("out.mp4"), render.RenderOptions(transition=0.5, fps=fps))
    counts = [int(x) for x in re.findall(r"trim=end_frame=(\d+)", graph(cmd))]
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1] - 0.5 * np.arange(1, len(lengths))])
    assert counts == [round((a + L) * fps) - round(a * fps) for a, L in zip(starts, lengths)]


def test_inputs_are_cut_from_the_originals():
    shots = [render.Shot(clip("x.MP4"), 12.5, 18.5), render.Shot(clip("y.MP4"), 3, 9)]
    cmd, _ = render.build_command(shots, Path("out.mp4"), render.RenderOptions())
    inputs = [Path(cmd[i + 1]) for i, a in enumerate(cmd) if a == "-i"]
    assert [x.name for x in inputs] == ["x.MP4", "y.MP4"] and all(x.is_absolute() for x in inputs)
    assert Path(cmd[-1]).is_absolute()          # ffmpeg runs in another folder: full paths only
    assert cmd[cmd.index("-ss") + 1] == "12.500" and cmd[cmd.index("-t") + 1] == "6.000"


def test_colour_size_and_frame_rate():
    shots = [render.Shot(clip("hlg.MP4"), 0, 12),
             render.Shot(clip("sdr.MP4", fps=30000 / 1001, transfer="bt709", depth=8), 0, 5),
             render.Shot(clip("small.MP4", fps=30000 / 1001, w=1920, h=1080, transfer="bt709", depth=8), 0, 5)]
    cmd, _ = render.build_command(shots, Path("out.mp4"), render.RenderOptions())
    parts = graph(cmd).split(";")
    assert "lut3d=file=hlg-to-normal" in parts[0] and "lut3d" not in parts[1]   # only HLG is converted
    resized = [bool(re.search(r"(?<!z)scale=3840:2160", p)) for p in parts[:3]]
    assert resized == [False, False, True], resized   # only the 1080p clip is enlarged
    # Most of the video's time is 59.94 fps, so the whole video is.
    assert all("fps=60000/1001" in p for p in parts[:3])
    assert render._frame_rate(shots, render.RenderOptions()) == Fraction(60000, 1001)


def test_never_more_than_60_frames_a_second():
    fast, normal = clip("fast.MP4", fps=120000 / 1001), clip("normal.MP4", fps=30000 / 1001)
    rate = lambda *shots: render._frame_rate(list(shots), render.RenderOptions())
    assert rate(render.Shot(fast, 0, 9)) == Fraction(60000, 1001)       # every second frame
    assert rate(render.Shot(clip("pal.MP4", fps=100.0), 0, 9)) == 50    # not 60: that would be uneven
    assert rate(render.Shot(clip("240.MP4", fps=240.0), 0, 9)) == 60
    assert rate(render.Shot(normal, 0, 9)) == Fraction(30000, 1001)     # slower ones as they are
    # 60 and 120 fps shots want the same video, so together they outweigh the 30 fps one.
    assert rate(render.Shot(fast, 0, 4), render.Shot(clip(), 0, 4), render.Shot(normal, 0, 6)) == Fraction(60000, 1001)


def test_music_is_cut_and_faded():
    shots = [render.Shot(clip(), 0, 10), render.Shot(clip(), 20, 30)]
    cmd, length = render.build_command(shots, Path("out.mp4"), render.RenderOptions(music=Path("song.mp3")))
    g = graph(cmd)
    assert f"atrim=0:{length:.3f}" in g and "afade=t=out" in g
    song = str(Path("song.mp3").absolute())
    assert cmd[cmd.index(song) - 3:cmd.index(song)] == ["-stream_loop", "-1", "-i"]


def test_all_hlg_stays_hdr_for_youtube():
    shots = [render.Shot(clip("a.MP4"), 0, 10), render.Shot(clip("b.MP4", w=1920, h=1080), 20, 30)]
    assert render.can_be_hdr(shots)
    cmd, _ = render.build_command(shots, Path("out.mp4"), render.RenderOptions(hdr=True, codec="h264"))
    g = graph(cmd)
    assert "zscale" not in g and "lut3d" not in g and "yuv420p," not in g   # never converted to normal colour
    assert "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc:range=tv" in g
    assert g.split(";")[-1].rstrip("[vout]").endswith("format=p010le")
    # HDR is always 10-bit H.265, even if H.264 was chosen, labelled as HLG / BT.2020.
    assert cmd[cmd.index("-c:v") + 1] == "hevc_nvenc" and cmd[cmd.index("-profile:v") + 1] == "main10"
    for flag, value in (("-color_primaries", "bt2020"), ("-color_trc", "arib-std-b67"),
                        ("-colorspace", "bt2020nc"), ("-color_range", "tv")):
        assert cmd[cmd.index(flag) + 1] == value, flag


def test_mixed_footage_is_normal_colour():
    shots = [render.Shot(clip("hlg.MP4"), 0, 10), render.Shot(clip("sdr.MP4", transfer="bt709", depth=8), 0, 5)]
    assert not render.can_be_hdr(shots)
    try:
        render.build_command(shots, Path("out.mp4"), render.RenderOptions(hdr=True))
    except ValueError:
        pass
    else:
        raise AssertionError("expected a ValueError")
    cmd, _ = render.build_command(shots, Path("out.mp4"), render.RenderOptions())
    assert cmd[cmd.index("-color_trc") + 1] == "bt709" and cmd[cmd.index("-profile:v") + 1] == "main"


def test_shot_shorter_than_dissolve_is_refused():
    try:
        render.build_command([render.Shot(clip(), 0, 5), render.Shot(clip(), 0, 0.8)], Path("o.mp4"),
                             render.RenderOptions(transition=1.0))
    except ValueError:
        return
    raise AssertionError("expected a ValueError")




def test_each_join_its_own_way():
    shots = [render.Shot(clip(), 10, 16), render.Shot(clip(), 30, 38), render.Shot(clip(), 50, 55),
             render.Shot(clip(), 60, 66)]
    joins = [styles.Join(None, 0.0), styles.Join("wipeleft", 0.5), styles.Join("zoomin", 1.0)]
    cmd, length = render.build_command(shots, Path("out.mp4"), render.RenderOptions(joins=joins))
    g = graph(cmd)
    assert abs(length - (6 + 8 + 5 + 6 - 1.5)) < 1e-9
    assert "[v0][v1]concat=n=2:v=1:a=0[x1]" in g                                 # a hard cut
    assert "[x1][v2]xfade=transition=wipeleft:duration=0.500:offset=13.500[x2]" in g
    assert "[x2][v3]xfade=transition=zoomin:duration=1.000:offset=17.500[x3]" in g
    try:
        render.build_command(shots[:2], Path("out.mp4"), render.RenderOptions(joins=[styles.Join("fade", 7.0)]))
        raise AssertionError("a transition longer than a shot was accepted")
    except ValueError:
        pass


def test_exposure_curve_only_where_needed():
    shots = [render.Shot(clip("a.MP4"), 0, 6, 0.5, 0.0), render.Shot(clip("b.MP4"), 0, 6),
             render.Shot(clip("c.MP4", transfer="bt709", depth=8), 0, 6, -0.3, 0.02)]
    parts = graph(render.build_command(shots, Path("out.mp4"), render.RenderOptions())[0]).split(";")
    assert "lut1d=file=hlg-" in parts[0] and "in_color_matrix=bt2020" in parts[0]
    assert "lut1d" not in parts[1]                                   # nothing to correct
    assert "lut1d=file=normal-" in parts[2] and "in_color_matrix=bt709" in parts[2]
    # The curve comes before HLG is converted to normal colour, so it works on the original light.
    assert parts[0].index("lut1d") < parts[0].index("lut3d=file=hlg-to-normal")
    # ... straight on in 16-bit colour, with no trip to YUV and back between the two.
    assert "lut1d=file=hlg-" in parts[0] and "format=gbrp16le,lut3d" not in parts[0]
    assert parts[0].count("format=gbrp16le") == 1 and "zscale" not in parts[0]
    name = parts[0].split("lut1d=file=")[1].split(",")[0]
    assert (render.luts_dir() / name).exists()
    # A colour look comes last, in the same go, and one shot's own warmth gives it its own table.
    looked = render.RenderOptions(grade=looks.Grade("vivid"))
    parts = [p for p in graph(render.build_command([render.Shot(clip("a.mp4"), 1, 6, stops=0.4), render.Shot(
        clip("b.mp4", transfer="bt709", depth=8), 1, 6, warmth=0.5)], Path("o.mp4"), looked)[0]).split(";")]
    assert parts[0].index("lut3d=file=hlg-to-normal") < parts[0].index("lut3d=file=look-normal-")
    assert parts[0].count("format=gbrp16le") == 1 and parts[0].index("look-normal-") < parts[0].index("setparams")
    tables = [p.split("lut3d=file=look-normal-")[1].split(":")[0] for p in parts[:2]]
    assert tables[0] != tables[1] and all((render.luts_dir() / f"look-normal-{t}").exists() for t in tables)
    hdr = graph(render.build_command(shots[:1], Path("o.mp4"), render.RenderOptions(hdr=True, grade=looks.Grade("vivid")))[0])
    assert "lut3d=file=look-hlg-" in hdr and "hlg-to-normal" not in hdr and "look-normal" not in hdr
    # The Preview's copies are in normal colour already: their own matching curve.
    prev = graph(render.build_command(shots[:1], Path("p.mp4"), render.preview_options())[0])
    assert "lutrgb=r=" in prev and "lut1d" not in prev

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
