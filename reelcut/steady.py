"""Steadying shaky shots.

Drone footage is mostly steady (the gimbal sees to that), but wind can make a shot shake. Reelcut
follows how the picture moves from one frame to the next in the clip's preview copy: it finds a few
hundred corners, follows them into the next frame (optical flow) and fits one movement to all of
them, so a bird or a car crossing doesn't count (OpenCV). The path the camera meant to take is
that movement smoothed over about a third of a second; what is left over is shake. The left and
right halves of the picture are also followed apart: real shake moves both alike, while the
tracking's own small errors (and the near ground passing faster than the far, when flying forward)
don't. Only the shake both halves agree on counts when deciding whether a shot shakes.

A shot that shakes is steadied by moving a slightly smaller window with the shake, so the picture
stays put, and enlarging it back to the full frame: a zoom of a few per cent at most, worked out
per shot from how much it shakes. Shots that don't shake are left exactly as filmed (enlarging
costs a little sharpness). Fast camera moves are left alone too: at speed the tracking is less
certain, and shake doesn't show while the picture sweeps past. Only side-to-side and up-and-down
shake is taken out; the gimbal keeps the horizon level.

The copies have 29.97 pictures a second. A clip filmed at 24, 25 or 50 doesn't go evenly into that: some of its
pictures are shown twice, or every second one is left out but now and then not. A perfectly smooth pan then moves
in jerks in the copy (up to version 0.22 those counted as shake, and such a clip was "steadied" into jerks it
didn't have). So for these clips each place is noted at the moment its picture was really filmed.

Steadied by hand (see by_hand): the user ticks a shot and says how far it may be zoomed in. Then not only the quick
trembling is taken out but the slow swaying too, as far as that room goes: of all the paths the camera could have taken
without the window leaving the picture, the calmest. How the picture moves is then followed at its middle (see follow):
at its corner, as above, a picture that grows while the camera flies forward seems to shake.

This is the standard way of stabilising video: no AI is needed for it.
"""
from __future__ import annotations

import functools
import hashlib
import subprocess
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import paths, proxies
from .media import NO_WINDOW, Cancelled, Clip

VERSION = 2
MIDDLE_VERSION = 1              # of how the picture's middle moves (follow)
TRACK_W, TRACK_H = 640, 360     # the preview copy is followed at this size
NOISE = 1.3                     # pictures (Gaussian): what changes faster is the following's own error, not shake
SMOOTH = 0.3                    # seconds: movement slower than this is the camera's own path
FAST = 25.0                     # 4K pixels per frame (at 30 fps): faster than this, nothing is steadied
SHAKES = 3.0                    # 4K pixels of shake (RMS) from which a shot is steadied
LEAST_CALM = 1.0                # seconds of the shot slow enough to judge, at least
EASE = 0.4                      # seconds (Gaussian): how gently steadying starts and stops
MOST_ZOOM = 1.05                # never enlarged by more than 5 %
LEAST_ZOOM = 1.01
BY_HAND, MOST_BY_HAND = 0.05, 0.20      # steadied by hand: zoomed in by 5 % unless chosen otherwise, 20 % at most
PACE = 2.0                      # seconds (Gaussian): a movement slower than this is how the shot was meant to go
AS_STILL = 0.5                  # seconds: over this long a move counts as still as it can be, not only as even
FEW_POINTS = 20                 # fewer corners agreeing than this: that frame's movement is unknown
COPY_RATE = 30000 / 1001        # pictures a second in the preview copies
UNIT = (3840.0, 2160.0)         # shake is given in pixels of a 4K frame, whatever the footage


@dataclass
class Motion:
    """How the picture moves through a clip: where it is in each frame of the preview copy."""
    times: np.ndarray            # each frame's time in the clip (seconds)
    x: np.ndarray                # the picture's position across, as a fraction of the frame's width
    y: np.ndarray                # and up and down, as a fraction of its height
    sure: np.ndarray             # the movement into this frame was followed reliably
    left: np.ndarray | None = None   # (frames, 2): the left half's move into each frame (x, y); NaN = unknown
    right: np.ndarray | None = None  # the same for the right half
    unit: tuple[float, float] = UNIT     # the frame's size in 4K pixels: (2160, 3840) for an upright picture
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def fps(self) -> float:
        if len(self.times) < 2:
            return 30000 / 1001
        return float(1 / np.median(np.diff(self.times)))

    def parts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The shake across and up and down (fractions of the frame), and how much of it may be
        taken out in each frame (1 = all of it, 0 = none: the camera moves fast or the tracking is
        unsure). Worked out once per clip."""
        if "parts" not in self._cache:
            fps = self.fps
            jx = self.x - _smooth(self.x, SMOOTH * fps)
            jy = self.y - _smooth(self.y, SMOOTH * fps)
            step = np.hypot(np.diff(self.x, prepend=self.x[:1]) * self.unit[0],
                            np.diff(self.y, prepend=self.y[:1]) * self.unit[1]) * fps / (30000 / 1001)
            speed = _smooth(step, 0.2 * fps)
            weight = np.clip((FAST - speed) / (0.4 * FAST), 0.0, 1.0)
            weight[~self.sure] = 0.0
            # Eases in and out over about a second: a sudden stop would jolt the picture itself.
            weight = np.minimum(weight, _smooth(weight, EASE * fps))
            self._cache["parts"] = (jx, jy, weight)
        return self._cache["parts"]

    def halves(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The shake of the left and right halves, (frames, 2) each (x, y), and where both are known."""
        if self.left is None or self.right is None:
            return None
        if "halves" not in self._cache:
            fps = self.fps
            step = np.stack([np.diff(self.x, prepend=self.x[:1]), np.diff(self.y, prepend=self.y[:1])], 1)
            known = ~(np.isnan(self.left).any(1) | np.isnan(self.right).any(1))
            out = []
            for half in (self.left, self.right):
                path = np.cumsum(np.where(np.isnan(half), step, half), axis=0)
                out.append(np.stack([path[:, k] - _smooth(path[:, k], SMOOTH * fps) for k in (0, 1)], 1))
            self._cache["halves"] = (out[0], out[1], known)
        return self._cache["halves"]


@dataclass
class Steady:
    """What steadying does to one shot."""
    shake: float                  # how much it shakes in its calm parts (4K pixels, RMS); 0 = unknown
    calm: float                   # seconds of the shot slow and sure enough to judge
    zoom: float = 1.0             # 1.0 = left as filmed
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))   # from the shot's start
    dx: np.ndarray = field(default_factory=lambda: np.zeros(0))      # the window's move (fraction of width)
    dy: np.ndarray = field(default_factory=lambda: np.zeros(0))
    asked: float = 0.0            # steadied by hand: how far it may be zoomed in (0.05 = 5 %); 0 = Reelcut's choice

    def at(self, t: float) -> tuple[float, float]:
        """Where the window is at a moment of the shot (seconds from its start): how far from the middle."""
        return float(np.interp(t, self.times, self.dx)), float(np.interp(t, self.times, self.dy))

    @property
    def pending(self) -> bool:
        """Steadied by hand, but its clip has still to be followed (see settled)."""
        return self.asked > 0 and self.steadied and not len(self.times)

    @property
    def shakes(self) -> bool:
        return self.shake >= SHAKES

    @property
    def steadied(self) -> bool:
        return self.zoom > 1.0

    @property
    def known(self) -> bool:
        return self.calm >= LEAST_CALM


def _smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing, the ends held."""
    if sigma < 0.5 or len(a) < 2:
        return a.astype(np.float64)
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.concatenate([np.full(r, a[0]), a, np.full(r, a[-1])]).astype(np.float64)
    return np.convolve(padded, k, mode="valid")


def _surely(at: np.ndarray) -> np.ndarray:
    """A followed path without the following's own error: half a pixel or so from each picture to the next, which would be
    put into the picture as a tremble. What is left over from the smoothing is smoothed again, twice, and added: once
    alone took a quarter of a shake at 4 a second for an error, this takes a twentieth."""
    out, left = np.zeros(len(at)), at.astype(np.float64)
    for _ in range(3):
        slow = _smooth(left, NOISE)
        out, left = out + slow, left - slow
    return out


def for_shot(m: Motion, start: float, end: float) -> Steady:
    """How much a shot (start..end in its clip) shakes, and the steadying it gets."""
    jx, jy, w = m.parts()
    inside = (m.times >= start - 1e-6) & (m.times <= end + 1e-6)
    if inside.sum() < 2:
        return Steady(0.0, 0.0)
    calm = inside & (w > 0.99)
    calm_s = float(calm.sum() / m.fps)
    if calm_s < LEAST_CALM:
        return Steady(0.0, calm_s)
    h = m.halves()
    both = calm & h[2] if h is not None else None
    if both is not None and both.sum() / m.fps >= LEAST_CALM:
        # What both halves agree on is shake; where they differ is the tracking's own error.
        same = ((h[0][both] + h[1][both]) / 2) * m.unit
        differ = ((h[0][both] - h[1][both]) / 2) * m.unit
        real = np.maximum(0.0, (same ** 2).mean(0) - (differ ** 2).mean(0))
        shake = float(np.sqrt(real.sum()))
    else:
        shake = float(np.sqrt(np.mean((jx[calm] * m.unit[0]) ** 2 + (jy[calm] * m.unit[1]) ** 2)))
    if shake < SHAKES:
        return Steady(shake, calm_s)
    cx, cy = ((_surely(at) - at + j)[inside] * w[inside] for at, j in ((m.x, jx), (m.y, jy)))
    # Room for nearly all of the shake (a rare bigger jolt is only partly taken out).
    slack = max(float(np.percentile(np.abs(cx), 99.5)), float(np.percentile(np.abs(cy), 99.5)))
    zoom = min(MOST_ZOOM, max(LEAST_ZOOM, 1 / (1 - 2 * slack)))
    room = (1 - 1 / zoom) / 2
    return Steady(shake, calm_s, zoom, m.times[inside] - start, np.clip(cx, -room, room), np.clip(cy, -room, room))


# --- by hand ------------------------------------------------------------------------------------------
def waiting(most: float) -> Steady:
    """A shot steadied by hand whose clip isn't followed yet."""
    return Steady(0.0, 0.0, 1 + most, asked=most)


def alike(a: Steady | None, b: Steady | None) -> bool:
    """Whether a shot (the same stretch of the same clip) is steadied in the same way."""
    return a is b or (a is not None and b is not None and a.asked > 0 and a.asked == b.asked and a.steadied == b.steadied)


@functools.lru_cache(maxsize=6)
def _pull(n: int, step: int) -> np.ndarray:
    """What draws a path of `n` places, `step` pictures apart, towards its calmest form (see calmest)."""
    one = np.diff(np.eye(n), axis=0)
    two = np.diff(one, axis=0)
    still, hold = step / (AS_STILL * COPY_RATE), 0.003 * step ** 4
    return np.linalg.inv(still ** 2 * one.T @ one + two.T @ two + hold * np.eye(n)) * hold


def calmest(x: np.ndarray, room: float) -> np.ndarray:
    """The calmest path that is never further than `room` from the path `x`: it moves as little as it can, and as evenly.
    (Least squares of its speed and of the change of that, by the alternating direction method: one step pulls the
    path straight, the next puts it back into the room it has.) Smoothing with one width for all of a shot has to be as weak
    as its worst moment needs; this holds still wherever there is room for it."""
    n = len(x)
    if n < 4 or room <= 0:
        return x.astype(np.float64)
    step = -(-n // 600)                         # (a long shot: a place for every second or third picture is enough)
    parts = [x[i:i + step] for i in range(0, n, step)]
    low = np.array([p.max() for p in parts]) - room
    high = np.array([p.min() for p in parts]) + room
    low, high = np.minimum(low, (low + high) / 2), np.maximum(high, (low + high) / 2)
    pull = _pull(len(parts), step)
    path = z = np.array([p.mean() for p in parts])
    left = np.zeros(len(parts))
    for _ in range(400):
        path = pull @ (z - left)
        z = np.clip(path + left, low, high)
        left += path - z
    if step > 1:
        path = np.interp(np.arange(n), [i * step + (len(p) - 1) / 2 for i, p in enumerate(parts)], path)
    return np.clip(path, x - room, x + room)


def _pace(path: np.ndarray) -> np.ndarray:
    """The slow movement in a path. At its ends it goes on as it went (mirrored), rather than coming to a stop."""
    more = min(int(3 * PACE * COPY_RATE), len(path) - 1)
    before, after = 2 * path[0] - path[more:0:-1], 2 * path[-1] - path[-2:-more - 2:-1]
    return _smooth(np.concatenate([before, path, after]), PACE * COPY_RATE)[more:more + len(path)]


def by_hand(m: Motion, start: float, end: float, most: float) -> Steady:
    """The steadying of a shot (start..end in its clip) that may be zoomed in by `most` (0.05 = 5 %). `m`: from follow.
    What is made calm is the way the picture strays from the shot's own slow movement: made calm itself, a smooth pan
    became a slower one, and used all the room for that."""
    inside = (m.times >= start - 1e-6) & (m.times <= end + 1e-6)
    if inside.sum() < 4 or m.sure[inside].mean() < 0.5:         # (nothing in the picture to go by)
        return Steady(0.0, 0.0, asked=most)
    room = (1 - 1 / (1 + most)) / 2
    strays = []
    for at in (m.x, m.y):
        path = _surely(at)[inside]
        strays.append(path - _pace(path))
    dx, dy = (at - calmest(at, room) for at in strays)
    used = max(float(np.abs(dx).max()), float(np.abs(dy).max()))
    zoom = min(1 + most, max(LEAST_ZOOM, 1 / (1 - 2 * used)))   # (no further than it needs)
    return Steady(0.0, 0.0, zoom, m.times[inside] - start, dx, dy, most)


def settled(shots: list, cancel=None) -> list:
    """The same shots (render.Shot), where the ones steadied by hand have their steadying worked out: the clips that
    nobody followed yet are followed now."""
    from dataclasses import replace
    out = []
    for s in shots:
        if s.steady is not None and s.steady.pending:
            m = follow(s.clip, cancel=cancel)
            s = replace(s, steady=by_hand(m, s.start, s.end, s.steady.asked) if m is not None else None)
        out.append(s)
    return out


# --- following the picture ------------------------------------------------------------------------
def unit(clip: Clip) -> tuple[float, float]:
    """The clip's frame in 4K pixels: upright footage is 2160 across and 3840 down."""
    upright = getattr(clip, "height", 0) > getattr(clip, "width", 0)
    return UNIT[::-1] if upright else UNIT


def uneven_rate(clip: Clip) -> float | None:
    """The clip's pictures a second, when they don't go evenly into its copy's: 24, 25, 48, 50, 100 ... None for the
    others (30, 60, 120), and for phones, whose rate changes all the time: when each picture was filmed isn't known."""
    fps = getattr(clip, "fps", 0.0)
    whole = round(fps)
    for rate in (whole, whole / 1.001):
        if whole and abs(fps - rate) < 0.002:
            times = rate / COPY_RATE
            return None if round(times) and abs(times - round(times)) < 0.02 else rate
    return None


def filmed(clip: Clip, t: np.ndarray) -> np.ndarray:
    """When the pictures were filmed that the clip's copy shows at the moments `t` (seconds)."""
    rate = uneven_rate(clip)
    if rate is None or not len(t):
        return t
    # The copy shows the last picture whose time, rounded to one of the copy's own, has come (ffmpeg's `fps` step).
    first = getattr(clip, "first", 0.0)
    j = np.arange(int(np.max(t) * rate) + 3)
    shown = np.floor((first + j / rate) * COPY_RATE + 0.5 + 1e-6)
    k = np.rint(np.asarray(t) * COPY_RATE)
    return first + j[np.maximum(0, np.searchsorted(shown, k, side="right") - 1)] / rate


def pictures(clip: Clip, start: float, copy: bool = False):
    """For a shot from `start` on, made of the clip or of its `copy`: how long after its start the first picture comes
    (a shot seldom starts right on one), and what tells from the moments of its pictures where on the followed path
    they are."""
    rate = COPY_RATE if copy else (getattr(clip, "fps", 0.0) or COPY_RATE)
    start, begins = round(start, 3), 0.0 if copy else getattr(clip, "first", 0.0)      # (as ffmpeg is told it)
    first = begins + max(0.0, np.ceil((start - begins) * rate - 0.0005)) / rate - start
    if copy:
        return first, lambda t: filmed(clip, start + t) - start
    # Of three or more pictures a copy shows one that is a little later than the moment it stands for.
    late = 0.0 if uneven_rate(clip) else max(0, (round(rate / COPY_RATE) + 1) // 2 - 1) / rate
    return first, lambda t: t - late


def _between(t: np.ndarray, at: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Between the places `x` at the times `at`: where it was at the times `t`, along a smooth curve (past the last
    one it goes straight on: the last picture of a copy can be a moment after the last one filmed)."""
    if len(at) < 3:
        return np.interp(t, at, x)
    h = np.diff(at)
    s = np.diff(x) / h
    slope = np.concatenate([s[:1], (h[1:] * s[:-1] + h[:-1] * s[1:]) / (h[1:] + h[:-1]), s[-1:]])
    i = np.clip(np.searchsorted(at, t, side="right") - 1, 0, len(h) - 1)
    u = np.clip((t - at[i]) / h[i], 0.0, 1.0)
    a, b = x[i], x[i + 1]
    return (a + (b - a) * u * u * (3 - 2 * u)
            + h[i] * u * (1 - u) * (slope[i] * (1 - u) - slope[i + 1] * u) + np.maximum(0.0, t - at[-1]) * s[-1])


def _at_their_time(m: Motion, when: np.ndarray) -> Motion:
    """The same path when the pictures followed were filmed at the moments `when`: at even times, as in other clips.
    A picture shown twice is one place; where the movement wasn't known it went on as its neighbours did."""
    first = np.flatnonzero(np.diff(when, prepend=-1.0) > 1e-9)         # each picture, where it is shown first
    at = when[first] - when[0]
    if len(first) < 3:
        return m
    sure = m.sure[first]
    took = np.diff(at, prepend=0.0)
    took[0] = 1.0
    even = m.times
    i = np.clip(np.searchsorted(at, even - 1e-9), 0, len(at) - 1)      # the picture each even moment leads up to

    def path(moves):
        pace = moves / took
        if sure.any() and not sure.all():
            n = np.arange(len(pace))
            pace[~sure] = np.interp(n[~sure], n[sure], pace[sure])
        return np.cumsum(pace * took)

    whole = [path(np.diff(a, prepend=a[:1])[first]) for a in (m.x, m.y)]
    x, y = (_between(even, at, w) for w in whole)
    halves = []
    for half in (m.left, m.right):
        moves, out = half[first], np.empty_like(half)
        unknown = np.isnan(moves).any(1)
        for k in (0, 1):
            places = np.cumsum(np.where(unknown, np.diff(whole[k], prepend=0.0), moves[:, k]))
            out[:, k] = np.diff(_between(even, at, places), prepend=0.0)
        so_far = np.cumsum(unknown)
        before = np.concatenate([i[:1], i[:-1]])
        out[(so_far[i] > so_far[before]) | unknown[before]] = np.nan   # (a move from one even moment to the next)
        halves.append(out)
    return Motion(even, x, y, sure[i], *halves, m.unit)


def _file(clip: Clip) -> Path:
    # (Clips of 24, 25 or 50 pictures a second have a file of their own: up to version 0.22 their jerks were in it.)
    return paths.cache_dir() / clip.key / f"motion{'-even' if uneven_rate(clip) else ''}-v{VERSION}.npz"


def cached(clip: Clip) -> Motion | None:
    f = _file(clip)
    if not f.exists():
        return None
    try:
        d = np.load(f)
        return Motion(d["times"], d["x"], d["y"], d["sure"].astype(bool), d["left"], d["right"], unit(clip))
    except (OSError, ValueError, KeyError):
        return None


def measure(clip: Clip, progress=None, cancel=None) -> Motion | None:
    """How the picture moves through the clip, from the cache when it was followed before.
    About 5 ms per frame of the preview copy: 15 s for a 90-second clip."""
    got = cached(clip)
    if got is not None:
        return got
    import cv2

    src = proxies.make(clip, cancel=cancel)
    frame = unit(clip)
    across, down = (TRACK_W, TRACK_H) if frame == UNIT else (TRACK_H, TRACK_W)
    # Frames are read with Reelcut's own ffmpeg (OpenCV's reader garbled some frames in tests).
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(src),
           "-map", "0:v:0", "-vf", f"fps={proxies.FPS},scale={across}:{down}:flags=area,format=gray",
           "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    size = across * down
    rate = COPY_RATE
    total = max(1, int(getattr(clip, "duration", 0) * rate))
    times, dxs, dys, sure, left, right = [], [], [], [], [], []
    prev = None
    nan = (np.nan, np.nan)

    def move(p0, p1, least):
        if len(p0) < least:
            return None
        fit, agree = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if fit is None or agree is None or int(agree.sum()) < least:
            return None
        return float(fit[0, 2]) / across, float(fit[1, 2]) / down
    try:
        while True:
            if cancel and cancel():
                raise Cancelled
            raw = proc.stdout.read(size)
            if len(raw) < size:
                break
            t = len(times) / rate
            g = np.frombuffer(raw, np.uint8).reshape(down, across)
            whole, halves = None, (nan, nan)
            if prev is not None:
                pts = cv2.goodFeaturesToTrack(prev, 300, 0.01, 12, blockSize=7)
                if pts is not None and len(pts) >= FEW_POINTS:
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(21, 21), maxLevel=3)
                    found = st.ravel() == 1
                    p0, p1 = pts[found], nxt[found]
                    if len(p0) >= FEW_POINTS:
                        whole = move(p0, p1, FEW_POINTS)
                        on_left = p0[:, 0, 0] < across / 2
                        halves = tuple(move(p0[side], p1[side], FEW_POINTS // 2) or nan for side in (on_left, ~on_left))
            times.append(t)
            dxs.append(whole[0] if whole else 0.0)
            dys.append(whole[1] if whole else 0.0)
            left.append(halves[0])
            right.append(halves[1])
            sure.append(whole is not None or prev is None)
            prev = g
            if progress and len(times) % 60 == 0:
                progress(min(1.0, len(times) / total))
    finally:
        proc.kill()
        proc.wait()
    if len(times) < 2:
        return None
    sure_a = np.array(sure, bool)
    dx_a, dy_a = np.array(dxs), np.array(dys)
    if sure_a.any() and not sure_a.all():       # unknown steps: as the neighbours moved
        i = np.arange(len(dx_a))
        dx_a[~sure_a] = np.interp(i[~sure_a], i[sure_a], dx_a[sure_a])
        dy_a[~sure_a] = np.interp(i[~sure_a], i[sure_a], dy_a[sure_a])
    m = Motion(np.array(times), np.cumsum(dx_a), np.cumsum(dy_a), sure_a, np.array(left, float), np.array(right, float),
               frame)
    if uneven_rate(clip):
        begins = round(getattr(clip, "first", 0.0) * COPY_RATE) / COPY_RATE      # (the copy's first picture)
        m = _at_their_time(m, filmed(clip, m.times + begins))
    f = _file(clip)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part.npz")
    np.savez_compressed(tmp, times=m.times, x=m.x, y=m.y, sure=m.sure, left=m.left, right=m.right)
    tmp.replace(f)
    return m


def _middle_file(clip: Clip) -> Path:
    return paths.cache_dir() / clip.key / f"middle-v{MIDDLE_VERSION}.npz"


def followed(clip: Clip) -> Motion | None:
    """How the middle of the picture moves, if the clip was followed before."""
    try:
        d = np.load(_middle_file(clip))
        return Motion(d["times"], d["x"], d["y"], d["sure"].astype(bool), unit=unit(clip))
    except (OSError, ValueError, KeyError):
        return None


def _middle_moved(a: np.ndarray, b: np.ndarray) -> tuple[float, float] | None:
    """How far the middle of the picture moved from one picture to the next (fractions of the frame)."""
    import cv2
    pts = cv2.goodFeaturesToTrack(a, 300, 0.01, 12, blockSize=7)
    if pts is None or len(pts) < FEW_POINTS:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(21, 21), maxLevel=3)
    found = st.ravel() == 1
    if found.sum() < FEW_POINTS:
        return None
    fit, agree = cv2.estimateAffinePartial2D(pts[found], nxt[found], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if fit is None or agree is None or int(agree.sum()) < FEW_POINTS:
        return None
    down, across = a.shape
    middle = np.array([across / 2, down / 2])
    x, y = fit[:, :2] @ middle + fit[:, 2] - middle
    return float(x) / across, float(y) / down


_following = threading.Lock()


def follow(clip: Clip, progress=None, cancel=None) -> Motion | None:
    """How the middle of the picture moves through the clip, from the cache when it was followed before. Each picture and
    the next are a task of their own, so four are worked on at a time."""
    with _following:                            # (the window and a video being made can want the same clip)
        got = followed(clip)
        if got is not None:
            return got
        src = proxies.make(clip, cancel=cancel)
        across, down = (TRACK_W, TRACK_H) if unit(clip) == UNIT else (TRACK_H, TRACK_W)
        cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(src),
               "-map", "0:v:0", "-vf", f"fps={proxies.FPS},scale={across}:{down}:flags=area,format=gray",
               "-f", "rawvideo", "-"]
        total = max(1, int(getattr(clip, "duration", 0) * COPY_RATE))
        moves: list = [(0.0, 0.0)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        try:
            with ThreadPoolExecutor(4) as pool:
                due: deque = deque()
                before = None
                while True:
                    if cancel and cancel():
                        raise Cancelled
                    raw = proc.stdout.read(across * down)
                    if len(raw) < across * down:
                        break
                    now = np.frombuffer(raw, np.uint8).reshape(down, across)
                    if before is not None:
                        due.append(pool.submit(_middle_moved, before, now))
                    before = now
                    if len(due) > 32:
                        moves.append(due.popleft().result())
                        if progress and len(moves) % 60 == 0:
                            progress(min(1.0, len(moves) / total))
                moves += [d.result() for d in due]
        finally:
            proc.kill()
            proc.wait()
        if len(moves) < 2:
            return None
        sure = np.array([m is not None for m in moves])
        steps = np.array([m or (0.0, 0.0) for m in moves])
        if not sure.all():                      # unknown steps: as the neighbours moved
            i = np.arange(len(steps))
            for k in (0, 1):
                steps[~sure, k] = np.interp(i[~sure], i[sure], steps[sure, k])
        x, y = np.cumsum(steps, axis=0).T
        m = Motion(np.arange(len(steps)) / COPY_RATE, x, y, sure, unit=unit(clip))
        if uneven_rate(clip):
            begins = round(getattr(clip, "first", 0.0) * COPY_RATE) / COPY_RATE      # (the copy's first picture)
            none = np.full((len(steps), 2), np.nan)
            m = _at_their_time(Motion(m.times, x, y, sure, none, none, m.unit), filmed(clip, m.times + begins))
        f = _middle_file(clip)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".part.npz")
        np.savez_compressed(tmp, times=m.times, x=m.x, y=m.y, sure=m.sure)
        tmp.replace(f)
        return m


# --- in the video ------------------------------------------------------------------------------
def _between_pixels(f: float) -> str:
    """The weights of seven pixels that give the picture `f` pixels further on (Lanczos; in 1024ths, as whole numbers)."""
    k = np.arange(-3, 4) - f
    w = np.where(np.abs(k) < 3, np.sinc(k) * np.sinc(k / 3), 0.0)
    w = np.rint(1024 * w / w.sum()).astype(int)
    w[3 + int(round(f))] += 1024 - w.sum()
    return " ".join(map(str, w))


def crop_filter(st: Steady, label: str, size: tuple[int, int], fps: float, length: float, folder: Path,
                first: float = 0.0, when=None, colours: int = 2) -> tuple[str, tuple[int, int]]:
    """The filters that steady a shot (a window moved frame by frame, given to ffmpeg as a list
    of commands in a file in `folder`, where ffmpeg runs), and the size of the picture after.

    ffmpeg's `crop` moves the window in whole pixels only. That alone made a steadied picture tremble (by half a pixel of a 4K
    frame, which was more from one picture to the next than some shots shook as filmed), so two filters after it
    move the picture the rest of the way: a weighted mean of the pixels beside each other, then of those one above the
    other. `colours`: 2 where the colours have half as many pixels each way (4:2:0), and so rests of their own; 1 where
    they have as many as the brightness (4:4:4, an HDR video).
    `first`, `when`: see `pictures`.
    It goes after the colour conversion, on planar frames (render.py)."""
    W, H = size
    cw = max(2, int(round(W / st.zoom / 2)) * 2)
    ch = max(2, int(round(H / st.zoom / 2)) * 2)
    n = max(1, int(np.ceil(length * fps - 1e-6)))
    t = first + np.arange(n) / fps
    on_path = when(t) if when is not None else t
    # Where the window is in each frame, the whole pixels of it, and what is left: for the brightness, and for the colours.
    where = [np.clip((full - kept) / 2 + np.interp(on_path, st.times, move) * full, 0, full - kept)
             for full, kept, move in ((W, cw, st.dx), (H, ch, st.dy))]
    whole = [np.rint(at).astype(int) for at in where]
    rest = [(at - px, at / colours - px // colours) for at, px in zip(where, whole)]
    steps = []
    for i in range(n):
        step = {f"crop@{label} x": str(whole[0][i]), f"crop@{label} y": str(whole[1][i])}
        for name, (light, colour) in zip("xy", rest):
            a, b = _between_pixels(light[i]), _between_pixels(colour[i])
            step |= {f"convolution@{label}{name} {p}m": f"'{m}'" for p, m in enumerate((a, b, b))}
        steps.append(step)
    lines, now = [], {}
    for i, step in enumerate(steps):
        new = [f"{what} {to}" for what, to in step.items() if now.get(what) != to]
        if new:
            at = max(0.0, t[i] - 0.5 / fps)        # half a frame early, so it is there for frame i
            lines.append(f"{at:.4f} {', '.join(new)};")
            now = step
    text = "\n".join(lines) + "\n"
    name = f"steady-{hashlib.sha1(text.encode() + f'{cw}x{ch}'.encode()).hexdigest()[:12]}.txt"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / name).exists():
        (folder / name).write_text(text, encoding="utf-8")
    begin = steps[0]
    chain = [f"sendcmd=f={name}", f"crop@{label}=w={cw}:h={ch}:x={whole[0][0]}:y={whole[1][0]}:exact=1"]
    for axis, mode in (("x", "row"), ("y", "column")):
        chain.append(f"convolution@{label}{axis}=" + ":".join(
            f"{p}m={begin[f'convolution@{label}{axis} {p}m']}:{p}rdiv=1/1024:{p}mode={mode}" for p in range(3)))
    return ",".join(chain), (cw, ch)
