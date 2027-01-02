"""Tests for how the video is put together (the ffmpeg command), without making a video.

    python tools/test_render.py
"""
import re
import sys
import tempfile
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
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


def test_4k_gets_the_data_it_needs():
    def most(fps=60000 / 1001, **kw):
        cmd, _ = render.build_command([render.Shot(clip(fps=fps), 0, 9)], Path("out.mp4"), render.RenderOptions(**kw))
        return (cmd[cmd.index("-maxrate") + 1], cmd[cmd.index("-bufsize") + 1]) if "-maxrate" in cmd else None
    assert most() == most(hdr=True) == most(width=2160, height=3840) == most(fps=50.0) == ("60M", "60M")
    assert most(hdr=True, codec="h264") == ("60M", "60M")               # HDR is H.265 whatever was chosen
    assert most(fps=30000 / 1001) == most(fps=24.0) == most(fps=30.0) == ("40M", "40M")
    assert most(fps=120000 / 1001) == ("60M", "60M")                    # made at 60
    # The card's own limit is high enough for these: a lower one would make them worse.
    assert most(codec="h264") is most(width=1920, height=1080) is most(width=2160, height=2160) is None
    cmd, _ = render.build_command([render.Shot(clip(), 0, 9)], Path("out.mp4"), render.preview_options())
    assert "-maxrate" not in cmd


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
    looked = render.RenderOptions(grade=looks.Grade.of("vivid"))
    parts = [p for p in graph(render.build_command([render.Shot(clip("a.mp4"), 1, 6, stops=0.4), render.Shot(
        clip("b.mp4", transfer="bt709", depth=8), 1, 6, warmth=0.5)], Path("o.mp4"), looked)[0]).split(";")]
    assert parts[0].index("lut3d=file=hlg-to-normal") < parts[0].index("lut3d=file=look-normal-")
    assert parts[0].count("format=gbrp16le") == 1 and parts[0].index("look-normal-") < parts[0].index("setparams")
    tables = [p.split("lut3d=file=look-normal-")[1].split(":")[0] for p in parts[:2]]
    deeper = [graph(render.build_command([render.Shot(clip("a.mp4"), 1, 6, blacks=b)], Path("o.mp4"), render.RenderOptions())[0])
              for b in (-0.3, -0.6)]                            # (one shot's own blacks are enough for one, and each has its own)
    assert len({g.split("lut3d=file=look-normal-")[1].split(":")[0] for g in deeper}) == 2
    assert tables[0] != tables[1] and all((render.luts_dir() / f"look-normal-{t}").exists() for t in tables)
    hdr = graph(render.build_command(shots[:1], Path("o.mp4"), render.RenderOptions(hdr=True, grade=looks.Grade.of("vivid")))[0])
    assert "lut3d=file=look-hlg-" in hdr and "hlg-to-normal" not in hdr and "look-normal" not in hdr
    # The Preview's copies are in normal colour already: their own matching curve.
    prev = graph(render.build_command(shots[:1], Path("p.mp4"), render.preview_options())[0])
    assert "lutrgb=r=" in prev and "lut1d" not in prev


def test_film_effects_go_over_the_joined_picture_and_under_the_titles():
    from reelcut import film, titles
    shots = [render.Shot(clip("a.MP4"), 0, 6), render.Shot(clip("b.MP4"), 0, 6)]
    for opts in (render.RenderOptions(), render.RenderOptions(hdr=True), render.preview_options()):
        opts.titles = titles.Titles("A day out")
        plain = graph(render.build_command(shots, Path("o.mp4"), opts)[0])
        opts.grade = looks.Grade(**film.USUAL)
        parts = graph(render.build_command(shots, Path("o.mp4"), opts)[0]).split(";")
        film_parts = [i for i, x in enumerate(parts) if "fm_" in x]
        joined, title = (next(i for i, x in enumerate(parts) if w in x) for w in ("xfade", "overlay"))
        assert joined < min(film_parts) and max(film_parts) < title and parts[title].startswith("[film]")
        # The rest of it is as without them, and nothing at all is done when they are not chosen.
        assert "fm_" not in plain and [x for x in parts if "fm_" not in x and "[film]" not in x] == \
            [x for x in plain.split(";") if "overlay" not in x or x != parts[title].replace("[film]", x.split("]")[0] + "]")]


def test_the_reason_a_video_failed_is_the_first_error():
    # What ffmpeg said when a clip lay on its side in a 4K video. Reelcut used to show the last three
    # lines, which say nothing about it; every line after the first two only follows from it.
    follows = """[fc#0 @ 0000013d7b54bc80] Error reinitializing filters!
[fc#0 @ 0000013d7b54bc80] Task finished with error code: -22 (Invalid argument)
[fc#0 @ 0000013d7b54bc80] Terminating thread with return code -22 (Invalid argument)
[vost#0:0/hevc_nvenc @ 0000013d7b5ae0c0] [enc:hevc_nvenc @ 0000013d7b550040] Could not open encoder before EOF
[vost#0:0/hevc_nvenc @ 0000013d7b5ae0c0] Task finished with error code: -22 (Invalid argument)
[vost#0:0/hevc_nvenc @ 0000013d7b5ae0c0] Terminating thread with return code -22 (Invalid argument)
[out#0/mp4 @ 0000013d7b5a5ac0] Nothing was written into output file, because at least one of its streams received no packets.
"""
    said = """[hevc @ 000002740fdf9f00] Could not find ref with POC 3
[hevc @ 000002740fdf9f00] Error constructing the frame RPS.
[Parsed_concat_21 @ 0000013d11396500] Input link in0:v0 parameters (size 2160x3840, SAR 1:1) do not match
[Parsed_concat_21 @ 0000013d11396500] Failed to configure output pad on Parsed_concat_21
""" + follows
    why = render.why_failed(said, 4294967274)
    assert "“Input link in0:v0 parameters (size 2160x3840, SAR 1:1) do not match”" in why, why
    # Only the lines that follow: the first of those is better than nothing. Nothing at all: the code.
    assert "Error reinitializing filters!" in render.why_failed(follows, 4294967274)
    assert "without saying why (code -22)" in render.why_failed("", 4294967274)
    assert "crashed (code C0000005)" in render.why_failed("\n", 0xC0000005)


def test_known_reasons_are_told_in_plain_words():
    gone = """[in#1 @ 0000021e1386c980] Error opening input: No such file or directory
Error opening input file H:\\Clips\\GX01 a.b.MP4.
Error opening input files: No such file or directory
"""
    assert render.why_failed(gone, 1) == ("GX01 a.b.MP4 can't be found. Is the disk it is on connected? If the clip was "
                                          "moved or deleted, untick the shots from it and try again.")
    assert "choose another one" in render.why_failed(gone.replace("GX01 a.b.MP4", "My song.MP3"), 1)
    cut = """[in#1 @ 00000169f33fb100] moov atom not found
[in#1 @ 00000169f3423080] Error opening input: Invalid data found when processing input
Error opening input file C:/clips/cut.mp4.
"""
    assert render.why_failed(cut, 1).startswith("cut.mp4 can't be read")
    # The card's memory can run out in the encoder or in a clip's decoder: the same advice for both.
    for x in ("[hevc_nvenc @ 0000013d7b550040] OpenEncodeSessionEx failed: out of memory (10): (no details)",
              "[hevc @ 0000013d7b550040] decoder->cvdl->cuvidCreateDecoder(&decoder->decoder, params) failed -> "
              "CUDA_ERROR_OUT_OF_MEMORY: out of memory"):
        assert "graphics card ran out of memory" in render.why_failed(x + "\n[vost#0:0 @ 00] Terminating thread", 1), x
        # But a clip that no longer fits on the card is read by the processor: not why a video fails.
        if "cuvid" in x:
            why = render.why_failed(x + "\n[Parsed_concat_21 @ 00] The sizes do not match", 1)
            assert "The sizes do not match" in why, why
    assert "disk is full" in render.why_failed("[out#0/mp4 @ 00] Error writing trailer: No space left on device", 1)
    assert "driver is too old" in render.why_failed(
        "[hevc_nvenc @ 00] Driver does not support the required nvenc API version. Required: 13.0 Found: 12.1", 1)


def test_a_failed_videos_log_is_kept():
    logs = render.paths.logs_dir
    with tempfile.TemporaryDirectory(prefix="reelcut-failed-") as d:
        render.paths.logs_dir = lambda: Path(d)
        try:
            missing = clip(str(Path(d) / "not there.mp4"))
            for n in range(render.KEEP_FAILED + 2):
                preview = n == 0
                out = Path(d) / f"out{n}.mp4"
                # (the Preview is made from a small copy, which isn't there either)
                opts = render.preview_options() if preview else render.RenderOptions()
                try:
                    render.render([render.Shot(missing, 0, 5)], out, opts)
                    raise AssertionError("a video from a clip that is not there")
                except render.Failed as ex:
                    assert "can't be found" in str(ex), ex
                    assert ex.log.exists() and ex.log.name.startswith("failed-preview" if preview else "failed-video"), ex.log
                    assert "Error opening input file" in ex.log.read_text(encoding="utf-8")
                    assert not out.exists()
                kept = Path(d) / f"failed-video 2000-01-01 00-00-0{n}.log"      # (as if made at another moment)
                ex_log = sorted(Path(d).glob("failed-*.log"), key=lambda f: f.stat().st_mtime)[-1]
                ex_log.replace(kept)
            assert len(list(Path(d).glob("failed-*.log"))) == render.KEEP_FAILED
            # A Preview made meanwhile doesn't write over the video's log.
            assert (Path(d) / "render.log").exists() and (Path(d) / "preview.log").exists()
        finally:
            render.paths.logs_dir = logs


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"All {len(tests)} tests passed")
