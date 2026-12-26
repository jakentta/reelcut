"""Tests for holding the exposure steady within a shot: reading the drone's record of each frame,
working out the hold, the highlight shoulder, and a video that follows it frame by frame.

    python tools/test_hold.py
"""
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import camera, light, media, paths, render  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="reelcut-hold-test-"))


# --- a made-up drone record, written the way DJI writes it --------------------------------------
def _varint(n: int) -> bytes:
    out = b""
    while True:
        b, n = n & 0x7F, n >> 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def _field(num: int, value) -> bytes:
    if isinstance(value, float):
        return _varint(num << 3 | 5) + struct.pack("<f", value)
    if isinstance(value, int):
        return _varint(num << 3) + _varint(value)
    return _varint(num << 3 | 2) + _varint(len(value)) + value


def _record(iso: float, shutter: tuple[int, int], kelvin: int, pitch_deg: float) -> bytes:
    half = np.radians(pitch_deg) / 2
    q = (float(np.cos(half)), 0.0, float(np.sin(half)), 0.0)          # a tilt about the side axis
    cam = (_field(9, _field(1, iso)) + _field(10, _field(1, _varint(shutter[0]) + _varint(shutter[1])))
           + _field(24, _field(1, kelvin)))
    gimbal = b"".join(_field(i + 1, v) for i, v in enumerate(q) if v)  # (zero values are left out)
    return _field(3, _field(1, 7) + _field(2, cam) + _field(4, _field(4, gimbal)))


def test_the_drones_record_is_read():
    data = _field(1, b"dvtm_Mini4_Pro.proto") + b"".join(
        _record(100.0, (1, 1000) if i < 60 else (1, 250), 5600, -20.0 if i < 60 else 0.0) for i in range(120))
    cam = camera._parse(data, 30.0)
    assert cam is not None and len(cam.times) == 120 and abs(cam.times[-1] - 119 / 30) < 1e-9
    assert np.allclose(cam.ev[:60], np.log2(1 / 1000)) and np.allclose(cam.ev[60:], np.log2(1 / 250))
    assert abs(cam.swing(0, 4) - 2.0) < 1e-6                              # 1/1000 -> 1/250: two stops
    assert np.allclose(cam.pitch[:60], -20.0, atol=0.01) and np.allclose(cam.pitch[60:], 0.0, atol=0.01)
    assert np.all(cam.kelvin == 5600)
    assert camera._parse(b"\x00\x01\x02 not a record at all", 30.0) is None
    assert camera._parse(_field(1, b"dvtm_x") + _record(5.0, (1, 100), 0, 0) * 50, 30.0) is None   # ISO 5: not real


# --- the hold -----------------------------------------------------------------------------------
def _camera(ev_at, seconds=10.0, fps=30.0):
    t = np.arange(int(seconds * fps)) / fps
    return camera.Camera(t, np.array([ev_at(x) for x in t], dtype=float), np.zeros(len(t)), np.zeros(len(t)))


def _light(cam, follow, white=1.0, seconds=10.0):
    """Measured twice a second; the same spots move `follow` stops per stop of the camera's exposure."""
    t = np.arange(0, seconds, 0.5)
    ev = np.interp(t, cam.times, cam.ev)
    n = len(t)
    return light.Light(t, np.full(n, 0.2), np.full(n, 0.01), np.broadcast_to(np.asarray(white, float), (n,)).copy(),
                       follow * (ev - ev[0]))


def test_a_shot_is_held_as_far_as_the_picture_followed():
    cam = _camera(lambda t: -12.0 if t < 5 else -13.0)                    # the sky comes in: a stop down
    lit = _light(cam, 0.7)
    assert abs(light.follows(cam, lit, 1, 9) - 0.7) < 0.02
    h = light.hold(cam, lit, 1, 9, "hlg", 0.0)
    assert h is not None and abs(h.swing - 1.0) < 0.01
    # Brightened after the change and darkened before it, around the shot's own middle, by 0.7.
    assert abs(h.at(1.0) + 0.35) < 0.03 and abs(h.at(7.5) - 0.35) < 0.03, (h.at(1.0), h.at(7.5))
    assert abs(h.range - 0.7) < 0.03
    # What the picture shows (its own change + the hold) stays where it was.
    seen = np.interp(h.times + 1, lit.times, lit.same) + h.stops
    assert np.ptp(seen[np.abs(h.times + 1 - 5) > 0.5]) < 0.06
    # The picture didn't follow (the camera was following the scene): left as filmed.
    assert light.hold(cam, _light(cam, 0.0), 1, 9, "hlg", 0.0) is None
    assert light.hold(cam, _light(cam, -0.5), 1, 9, "hlg", 0.0) is None
    # The camera hardly moved: nothing to hold.
    small = _camera(lambda t: -12.0 if t < 5 else -12.1)
    assert light.hold(small, _light(small, 1.0), 1, 9, "hlg", 0.0) is None
    # No record (not a DJI clip), or the light isn't measured yet.
    assert light.hold(None, lit, 1, 9, "hlg", 0.0) is None and light.hold(cam, None, 1, 9, "hlg", 0.0) is None


def test_bright_frames_are_not_pushed_far_past_the_top():
    cam = _camera(lambda t: -10.0 if t < 5 else -13.0)                    # the sun: three stops down
    h = light.hold(cam, _light(cam, 1.0, white=3.7), 1, 9, "hlg", 0.0)
    most = np.log2(light.SHOULDER_MOST * light._top("hlg") / 3.7)
    assert h is not None and h.stops.max() <= most + 0.01 and h.stops.min() < -1.0, (h.stops.max(), most)
    # The shot's own correction counts too: already brightened by half a stop, half a stop less room.
    h2 = light.hold(cam, _light(cam, 1.0, white=3.7), 1, 9, "hlg", 0.5)
    assert h2.stops.max() <= most - 0.5 + 0.01


def test_the_shoulder_eases_highlights_in():
    x = np.linspace(0, 1, 2001)
    for colour in ("hlg", "normal"):
        assert np.array_equal(light.curve(x, colour, 0.0, 0.01, True), light.curve(x, colour, 0.0, 0.01, False))
        for stops in (0.02, 0.5, 1.0, 1.5):
            y = light.curve(x, colour, stops, 0.0, True)
            assert np.all(np.diff(y) >= -1e-12) and abs(y[-1] - 1.0) < 1e-9          # rises, top stays the top
            mid = float(light.from_scene(0.18, colour))                               # mid-tones: a plain change
            assert abs(np.interp(mid, x, y) - float(light.curve(mid, colour, stops, 0.0))) < 1e-6
            # Highlights keep their detail: the brightest tenth still has many levels (10-bit). Normal
            # colour has far less room above white than HLG, so fewer.
            levels = len(np.unique(np.round(y[x > 0.9] * 1023)))
            least = {"hlg": (25, 10), "normal": (10, 3)}[colour][stops > 1.0]
            assert levels >= least, (colour, stops, levels)
        # Darkening is the plain change of exposure.
        assert np.allclose(light.curve(x, colour, -0.7, 0.0, True), light.curve(x, colour, -0.7, 0.0))
    # Smooth from one step of the hold to the next.
    assert np.abs(light.curve(x, "hlg", 0.62, 0, True) - light.curve(x, "hlg", 0.6, 0, True)).max() < 0.005


# --- a video that follows the hold -----------------------------------------------------------------
def _ff(*args):
    subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-y", *args], check=True)


def _greys(video: Path) -> np.ndarray:
    """The average brightness code (Y, 16-235) of every frame, as stored."""
    raw = subprocess.run([str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-i", str(video), "-vf",
                          "scale=64:36,format=yuv444p", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 3, 36 * 64)[:, 0].mean(1)


def test_the_video_follows_the_hold_frame_by_frame():
    grey = TMP / "grey.mp4"
    _ff("-f", "lavfi", "-i", "color=c=0x505050:s=1280x720:r=30000/1001:d=5", "-frames:v", "150",
        "-c:v", "h264_nvenc", "-b:v", "10M", "-pix_fmt", "yuv420p", str(grey))
    clip = media.probe(grey)
    assert clip.colour == "normal"
    source = _greys(grey).mean()
    t = np.arange(150) * 1001 / 30000
    hold = light.Hold(t, np.where(t < 2.0, 0.0, np.where(t < 3.0, 1.0, -0.5)), 1.5)
    for preview in (False, True):
        out = TMP / f"held{'-preview' if preview else ''}.mp4"
        if preview:
            real = render.proxies.proxy_path
            render.proxies.proxy_path = lambda c: grey
        try:
            opts = (render.preview_options(fade_in=0, fade_out=0) if preview else
                    render.RenderOptions(width=1280, height=720, fade_in=0, fade_out=0, hdr=False, codec="h264"))
            render.render([render.Shot(clip, 0.0, 4.0, hold=hold)], out, opts)
        finally:
            if preview:
                render.proxies.proxy_path = real
        g = _greys(out)
        fps = 30000 / 1001 if preview else clip.fps
        n = np.arange(len(g)) / fps
        before, up, down = g[n < 1.9].mean(), g[(n > 2.1) & (n < 2.9)].mean(), g[n > 3.1].mean()
        v = (before - 16) / 219
        want_up = float(light.curve(v, "normal", 1.0, 0.0, True)) * 219 + 16
        want_down = float(light.curve(v, "normal", -0.5, 0.0, True)) * 219 + 16
        assert abs(before - source) < 2 and abs(up - want_up) < 3 and abs(down - want_down) < 3, (before, up, down, want_up, want_down)
        # The change lands on its own frame: the first brighter frame is the first one at 2 s or later.
        first = int(np.argmax(g > (before + up) / 2))
        assert first == int(np.ceil(2.0 * fps - 1e-6)), (first, 2.0 * fps)
        print(f"    {'Preview' if preview else 'video'}: {before:.0f} -> {up:.0f} (wanted {want_up:.0f}) -> {down:.0f} "
              f"(wanted {want_down:.0f}); the change on frame {first}")


def test_old_edits_and_unheld_shots_are_unchanged():
    c = media.Clip(path=Path("a.MP4"), duration=60, width=3840, height=2160, fps=60000 / 1001, codec="hevc",
                   pix_fmt="yuv420p10le", bit_depth=10, transfer="arib-std-b67", primaries="bt2020", matrix="bt2020nc",
                   camera="", recorded=None, size=1, mtime_ns=1)
    cmd = render.build_command([render.Shot(c, 0, 6, 0.5, 0.0)], Path("out.mp4"), render.RenderOptions())[0]
    g = cmd[cmd.index("-filter_complex") + 1]
    assert "sendcmd" not in g and "lut1d=file=hlg-" in g
    t = np.arange(0, 6, 0.1)
    held = render.build_command([render.Shot(c, 0, 6, 0.5, 0.0, hold=light.Hold(t, 0.3 * np.sin(t), 0.8))],
                                Path("out.mp4"), render.RenderOptions())[0]
    g = held[held.index("-filter_complex") + 1]
    assert "sendcmd=f=hold-" in g and "lut1d@hold0=file=hlg-" in g
    assert g.index("lut1d@hold0") < g.index("lut3d=file=hlg-to-normal")     # before HLG is converted


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for t in tests:
            t()
            print("ok ", t.__name__)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
