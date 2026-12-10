"""Where the eye goes in the picture, so a tall or square video keeps it in its window.

A tall video cut from a wide drone shot keeps only a third of the picture's width. The middle is
a fair guess, but a lone tree, a house or a silo off to one side would be cut away. So Reelcut
looks for what stands out from its surroundings: the "spectral residual" method (Hou and Zhang,
2007), which finds what is unlike the rest of the picture's texture (a tree in a field of canola,
a road through the fields), with no AI and in about a millisecond per picture.

It is measured twice a second through each clip, from the preview copy's keyframes (which are
every half second, so only they are decoded), and remembered: a column profile (how much stands
out at each point across the picture) and a row profile (down the picture, for tall footage in
a wide video). Placing the window for a shot then takes no time at all.

The window moves from the middle only when the place it moves to holds clearly more of what
stands out (MOVE_FROM); otherwise it stays in the middle. A window can always be moved by hand.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

from . import paths, proxies
from .media import NO_WINDOW, Cancelled, Clip

VERSION = 1
W, H = 64, 36           # the pictures are looked at this small: it is what the method needs
MOVE_FROM = 1.12        # the window leaves the middle only for a place with this much more


@dataclass
class Standout:
    times: np.ndarray   # seconds into the clip
    cols: np.ndarray    # (n, W): how much stands out at each point across the picture, each row adds up to 1
    rows: np.ndarray    # (n, H): ... and down the picture


def _file(clip: Clip):
    return paths.cache_dir() / clip.key / f"standout-v{VERSION}.npz"


def cached(clip: Clip) -> Standout | None:
    f = _file(clip)
    if not f.exists():
        return None
    try:
        d = np.load(f)
        return Standout(d["times"], d["cols"], d["rows"])
    except (OSError, ValueError, KeyError):
        return None


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """A Gaussian blur, made of two passes along each side (edges repeated)."""
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        b = np.pad(a, pad, mode="edge")
        a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), axis, b)
    return a


def saliency(gray: np.ndarray) -> np.ndarray:
    """How much each point stands out (spectral residual), for a small grey picture."""
    f = np.fft.fft2(gray.astype(np.float64))
    amp = np.log(np.abs(f) + 1e-9)
    # The log spectrum minus its local average (3 x 3) is what is unusual about this picture.
    p = np.pad(amp, 1, mode="wrap")
    avg = sum(p[1 + dy:1 + dy + amp.shape[0], 1 + dx:1 + dx + amp.shape[1]]
              for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
    s = np.abs(np.fft.ifft2(np.exp(amp - avg + 1j * np.angle(f)))) ** 2
    return _blur(s, 2.5)


def measure(clip: Clip, cancel=None) -> Standout:
    got = cached(clip)
    if got is not None:
        return got
    src = proxies.make(clip, cancel=cancel)
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-loglevel", "error",
           "-skip_frame", "nokey", "-i", str(src), "-map", "0:v:0", "-fps_mode", "passthrough",
           "-vf", f"scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    frames = []
    try:
        while True:
            if cancel and cancel():
                raise Cancelled
            raw = proc.stdout.read(W * H)
            if len(raw) < W * H:
                break
            frames.append(np.frombuffer(raw, np.uint8).reshape(H, W))
    finally:
        proc.kill()
        proc.wait()
    cols, rows = [], []
    for g in frames:
        s = saliency(g)
        total = s.sum() or 1.0
        cols.append(s.sum(0) / total)
        rows.append(s.sum(1) / total)
    n = len(frames)
    # The preview copies have a keyframe every 15 frames at 30000/1001 a second.
    times = np.arange(n) * 15 * 1001 / 30000
    got = Standout(times, np.array(cols, dtype=np.float32).reshape(n, W),
                   np.array(rows, dtype=np.float32).reshape(n, H))
    f = _file(clip)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part.npz")
    np.savez_compressed(tmp, times=got.times, cols=got.cols, rows=got.rows)
    tmp.replace(f)
    return got


def place(it: Standout | None, start: float, end: float, share: float, axis: str = "x") -> float:
    """Where a window `share` of the picture wide (axis "x") or high ("y") should sit for the
    shot from `start` to `end`: 0 = left or top, 1 = right or bottom, 0.5 = the middle."""
    if it is None or not len(it.times) or share >= 0.999:
        return 0.5
    near = (it.times >= start - 0.25) & (it.times <= end + 0.25)
    if not near.any():
        near = np.abs(it.times - (start + end) / 2) == np.abs(it.times - (start + end) / 2).min()
    prof = (it.cols if axis == "x" else it.rows)[near].mean(axis=0).astype(np.float64)
    n = len(prof)
    width = share * n
    # How much of what stands out each place of the window holds (fractions of a bin counted).
    edges = np.concatenate([[0.0], np.cumsum(prof)])

    def held(left: float) -> float:
        return float(np.interp(left + width, np.arange(n + 1), edges) - np.interp(left, np.arange(n + 1), edges))
    room = n - width
    lefts = np.linspace(0, room, 101)
    scores = np.array([held(x) for x in lefts])
    middle = held(room / 2)
    best = int(scores.argmax())
    if middle <= 0 or scores[best] < middle * MOVE_FROM:
        return 0.5
    return float(lefts[best] / room) if room > 0 else 0.5
