"""What the camera itself recorded about each frame.

DJI drones (the Mini 4 Pro among them) write a small record for every frame into the clip, in a
track of its own ("DJI meta"): the ISO and shutter speed the camera chose for that frame, the white
balance, where the gimbal pointed and more. Reelcut reads the exposure from it: how bright the
camera made each frame. When the camera tilts up past the horizon, or the sun comes into view, its
automatic exposure turns the brightness down, and the land in the picture darkens with it (1.4
stops in one test clip, 2.2 stops in two seconds in another). Knowing the exact change for every
frame, light.py can undo it.

The record is a protocol buffer ("dvtm_Mini4_Pro.proto"). Its layout is not published, so the
fields were found by reading test clips: ISO at 3.2.9.1, the shutter speed as two whole numbers
(1, 3520 = 1/3520 s) at 3.2.10.1, the aperture (17, 10 = f/1.7) at 3.2.11.1, the white balance in
kelvin at 3.2.24.1, the gimbal's direction as a quaternion at 3.4.4, and where the drone was
(latitude and longitude in radians) at 3.3.4.1.2-3. Clips are checked: the values must be
plausible in almost every frame, or the record is not used.

Where the camera pointed and where the drone was also tell when two moments show the same view
(views.py): the drone flying on along the same line, or a new direction. The position stays in
Reelcut's cache on this computer; it is never written anywhere else.

Reading it takes under a second (only the small track is read); the result is cached per clip.
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
from dataclasses import dataclass

import numpy as np

from . import paths
from .media import NO_WINDOW, Clip

VERSION = 2           # 2: adds the gimbal's heading and the drone's position


@dataclass
class Camera:
    times: np.ndarray        # seconds from the start of the clip, one per frame
    ev: np.ndarray           # the exposure the camera chose, in stops: log2(ISO / 100 x shutter seconds)
    pitch: np.ndarray        # the gimbal's tilt in degrees (0 = level, -90 = straight down)
    kelvin: np.ndarray       # the white balance
    yaw: np.ndarray | None = None    # the gimbal's heading in degrees (compass-like, -180..180)
    lat: np.ndarray | None = None    # where the drone was, in radians (NaN where there was no fix)
    lon: np.ndarray | None = None

    def pose(self, t: float) -> tuple[float, float, float, float] | None:
        """(heading, tilt, latitude, longitude) at `t` seconds, or None when not recorded."""
        if self.yaw is None or self.lat is None or self.lon is None or not len(self.times):
            return None
        i = min(len(self.times) - 1, int(np.searchsorted(self.times, t)))
        v = (float(self.yaw[i]), float(self.pitch[i]), float(self.lat[i]), float(self.lon[i]))
        return None if any(math.isnan(x) for x in v) else v

    def swing(self, start: float, end: float) -> float:
        """How far, in stops, the camera's exposure moved during this stretch."""
        inside = (self.times >= start) & (self.times <= end)
        return float(np.ptp(self.ev[inside])) if inside.sum() > 1 else 0.0


# --- protocol buffers, read without a schema --------------------------------------------------------
def _varint(b: bytes, i: int) -> tuple[int, int]:
    x = s = 0
    while True:
        c = b[i]
        i += 1
        x |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return x, i


def _fields(b: bytes):
    """(field number, wire type, value) of each field of a message; sub-messages stay bytes."""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v = struct.unpack_from("<d", b, i)[0]
            i += 8
        elif wt == 5:
            v = struct.unpack_from("<f", b, i)[0]
            i += 4
        elif wt == 2:
            size, i = _varint(b, i)
            v = b[i:i + size]
            i += size
        else:
            raise ValueError("not a protocol buffer")
        if i > n:
            raise ValueError("cut short")
        yield f, wt, v


def _get(b: bytes, *path: int):
    """The value at a path of field numbers (the first match), or None."""
    for depth, want in enumerate(path):
        found = None
        for f, wt, v in _fields(b):
            if f == want:
                found = v
                break
        if found is None:
            return None
        if depth < len(path) - 1:
            if not isinstance(found, bytes):
                return None
            b = found
        else:
            return found
    return None


def _packed(b) -> list[int]:
    out, i = [], 0
    while isinstance(b, bytes) and i < len(b):
        v, i = _varint(b, i)
        out.append(v)
    return out


def _frame(msg: bytes) -> tuple[float, float, float, float, float, float, float] | None:
    """(ISO, shutter seconds, kelvin, gimbal pitch, gimbal heading, latitude, longitude) of one
    frame's record (angles in degrees, the position in radians; NaN for what isn't there)."""
    cam = _get(msg, 2)
    if not isinstance(cam, bytes):
        return None
    iso = _get(cam, 9, 1)
    shutter = _packed(_get(cam, 10, 1))
    kelvin = _get(cam, 24, 1)
    if not isinstance(iso, float) or len(shutter) != 2 or not shutter[1]:
        return None
    gimbal = _get(msg, 4, 4)
    q = [0.0, 0.0, 0.0, 0.0]
    if isinstance(gimbal, bytes):
        for f, wt, v in _fields(gimbal):
            if wt == 5 and 1 <= f <= 4:
                q[f - 1] = v
    w, x, y, z = q
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))) if any(q) else math.nan
    yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) if any(q) else math.nan
    lat, lon = _get(msg, 3, 4, 1, 2), _get(msg, 3, 4, 1, 3)
    if not (isinstance(lat, float) and isinstance(lon, float) and abs(lat) <= math.pi / 2
            and abs(lon) <= math.pi and (lat, lon) != (0.0, 0.0)):
        lat = lon = math.nan
    return iso, shutter[0] / shutter[1], float(kelvin or 0), pitch, yaw, lat, lon


def _parse(data: bytes, fps: float) -> Camera | None:
    """The track is one record per frame, one after another: together they read as a single
    message whose field 3 repeats, once per frame (the first record also has fields 1 and 2)."""
    rows = []
    try:
        for f, wt, v in _fields(data):
            if f == 3 and wt == 2:
                rows.append(_frame(v))
    except (ValueError, IndexError, struct.error):
        return None
    good = [r for r in rows if r and 25 <= r[0] <= 25600 and 1 / 32000 <= r[1] <= 2]
    if len(rows) < 2 or len(good) < 0.98 * len(rows):
        return None
    times = np.arange(len(rows)) / fps
    iso = np.array([r[0] if r else np.nan for r in rows])
    shutter = np.array([r[1] if r else np.nan for r in rows])
    ev = np.log2(iso / 100 * shutter)
    ok = ~np.isnan(ev)
    ev = np.interp(times, times[ok], ev[ok])
    kelvin = np.array([r[2] if r else np.nan for r in rows])
    pitch = np.array([r[3] if r else np.nan for r in rows])
    yaw, lat, lon = (np.array([r[k] if r else np.nan for r in rows]) for k in (4, 5, 6))
    return Camera(times, ev, pitch, kelvin, yaw, lat, lon)


# --- the colour mode ------------------------------------------------------------------------------------
# DJI's own numbers for the camera's colour mode (message ColorMode in the description of this record
# that comes with Gyroflow's telemetry-parser). Those meant to be converted before they are shown:
LOGS = {2: "D-Log", 19: "D-Log M", 22: "D-Log2"}


def _log_of(data: bytes) -> str:
    """The flat colour mode named in the first record of the track, or "" for any other mode (HLG is
    9; normal colour is 0, which is left out)."""
    try:
        mode = _get(data, 2, 2, 3, 1)
    except (ValueError, IndexError, struct.error):
        return ""
    return LOGS.get(mode, "") if isinstance(mode, int) else ""


def log_profile(path) -> str:
    """"D-Log M" (or "D-Log", "D-Log2") when a DJI camera's record says the clip was filmed in it,
    otherwise "". The file's own colour labels don't tell: they say normal colour."""
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-v", "error", "-t", "0.2", "-i", str(path),
           "-map", "0:d:0", "-c", "copy", "-f", "data", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=30, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return _log_of(r.stdout) if r.stdout[:64].find(b"dvtm_") >= 0 else ""


# --- reading a clip ------------------------------------------------------------------------------
def _file(clip: Clip):
    return paths.cache_dir() / clip.key / f"camera-v{VERSION}.json"


def known(clip: Clip) -> bool:
    """Whether the clip's record was read before (then read() is quick)."""
    return _file(clip).exists()


def read(clip: Clip) -> Camera | None:
    """The camera's own record of each frame, or None when the clip has none (other cameras)."""
    f = _file(clip)
    if f.exists():
        try:
            d = json.loads(f.read_text())
            if not d:
                return None
            return Camera(*(np.array([np.nan if v is None else v for v in d[k]], dtype=np.float64)
                            for k in ("times", "ev", "pitch", "kelvin", "yaw", "lat", "lon")))
        except (OSError, ValueError, KeyError):
            pass
    cam = None
    try:
        cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-v", "error", "-i", str(clip.path),
               "-map", "0:d:0", "-c", "copy", "-f", "data", "-"]
        r = subprocess.run(cmd, capture_output=True, timeout=120, creationflags=NO_WINDOW)
        if r.returncode == 0 and r.stdout[:64].find(b"dvtm_") >= 0:
            cam = _parse(r.stdout, clip.fps or 30.0)
    except (OSError, subprocess.TimeoutExpired):
        return None                                   # not remembered: tried again next time
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({} if cam is None else {
        "times": [round(t, 4) for t in cam.times], "ev": [round(e, 4) for e in cam.ev],
        "pitch": [None if math.isnan(p) else round(p, 2) for p in cam.pitch],
        "kelvin": [None if math.isnan(k) else round(k) for k in cam.kelvin],
        "yaw": [None if math.isnan(y) else round(y, 2) for y in cam.yaw],
        "lat": [None if math.isnan(v) else round(v, 9) for v in cam.lat],
        "lon": [None if math.isnan(v) else round(v, 9) for v in cam.lon]}))
    return cam
