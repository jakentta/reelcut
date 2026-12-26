"""Speed (brief 7.4 and 7.5): slow motion, speeding up slow stretches, and a little faster to keep a
shot's footage when its cut moves onto a beat.

Reelcut's own choice of speed never changes how long a shot is in the video, only how much of its clip it
shows: at twice the speed it shows twice as much of the clip in the same time. So the edit is fitted first
(edit.fit), at the clips' own speed, and the speeds come last, for the lengths it chose: the cuts
stay on the beat and the video keeps its length.

  - Slow motion: a shot where the picture moves fast (a quarter of the frame a second or more), from
    a clip filmed at 50 or 60 frames a second or more, plays at half speed. Every frame the camera
    took is shown, so it stays smooth (60 frames a second at half speed is 30 a second).
  - Speeding up (an option, off unless chosen): a shot where the camera moves slowly and
    steadily, a slow pass high over the fields, plays two or three times as fast, so it shows more
    in the same time. Never one where the camera is (nearly) still, and only as far as the clip has
    footage around the shot and the picture stays at a comfortable pace. Whole speeds only,
    so every second or third frame is shown, evenly.
  - On the beat: when a cut moves onto a beat and would trim a little off a shot, up to 10 % faster
    keeps all of it instead (see edit.on_the_music).
A speed the user sets is kept to exactly, whatever it is: where the clip hasn't the footage for the shot's
length at it, the shot gets shorter. Shots whose start and end were set by hand keep them: their speed is
the user's, and their length in the video follows from it. A clip whose own sound is kept only gets Reelcut's speed changes up to
10 %, which its sound can follow without sounding wrong (see sound.py).

How fast the picture moves comes from the camera-movement measurement of steady.py: the whole
picture's path across and up and down, and its two halves moving apart (flying forward), each taken
over a second, so the shake itself doesn't count.
"""
from __future__ import annotations

import numpy as np

SLOW = 0.5            # Reelcut's slow motion: half speed
SMOOTH_RATE = 24.0    # slow motion only while at least this many of the clip's own frames are shown a second
FAST_PACE = 0.25      # the picture crosses this much of the frame's width a second or more: slow motion
SLOW_PACE = 0.03      # slower than this (yet moving, see STILL_PACE): sped up
STILL_PACE = 0.005    # slower than this the camera is (nearly) still: speeding up would show nothing new
AIM_PACE = 0.07       # a sped-up shot moves at about this pace, and never faster than TOP_PACE
TOP_PACE = 0.12
SURE = 0.9            # speeding up only where the movement was followed in this share of the frames
STEPS = (2.0, 3.0)    # Reelcut's own speeds for speeding up: whole ones, every 2nd or 3rd frame
LEAST, MOST = 0.25, 4.0                              # the user can set any speed in between, to a hundredth
QUICK = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)  # ... these with one click
BY_HAND = tuple(round(0.05 * i, 2) for i in range(5, 40)) + tuple(round(0.1 * i, 2) for i in range(20, 41))
                      # ... and these with the slider: every 0.05 up to twice as fast, then every 0.1
HIGH_RATE = 90.0      # clips filmed at 100 or 120 fps: an option plays every shot from them at half speed
BEAT_FIT = 0.10       # on the beat: at most this much faster
SOUND_FOLLOWS = 0.10  # a shot's own sound is kept up to this much faster or slower (sound.py)
PACE_SPAN = 1.0       # seconds over which the camera's path is taken


def pace(m) -> np.ndarray:
    """How fast the picture moves in each frame of the camera-movement measurement (steady.Motion),
    as a share of the frame's width a second: its path across and up and down, plus how fast its
    two halves move apart or together (flying forward or back). Worked out once per clip."""
    if "pace" not in m._cache:
        fps = m.fps
        h = max(1, int(round(PACE_SPAN * fps / 2)))
        x = np.asarray(m.x, dtype=float)
        y = np.asarray(m.y, dtype=float) * (m.unit[1] / m.unit[0])  # in widths too
        spread = np.zeros_like(x)
        if m.left is not None and m.right is not None:
            spread = np.cumsum(np.nan_to_num(np.asarray(m.right)[:, 0] - np.asarray(m.left)[:, 0]))

        def over(v):
            p = np.pad(v, h, mode="edge")
            return (p[2 * h:] - p[:-2 * h]) * fps / (2 * h)
        m._cache["pace"] = np.hypot(over(x), over(y)) + np.abs(over(spread)) / 2
    return m._cache["pace"]


def pace_of(m, start: float, end: float) -> tuple[float, float, float]:
    """(typical pace, the pace it reaches at its fastest, the share of frames followed reliably) over
    start..end in the clip."""
    inside = (m.times >= start - 1e-6) & (m.times <= end + 1e-6)
    if inside.sum() < 3:
        return 0.0, 0.0, 0.0
    p = pace(m)[inside]
    return float(np.median(p)), float(np.percentile(p, 90)), float(np.mean(m.sure[inside]))


def smooth_enough(clip, speed: float) -> bool:
    """Whether the clip has enough frames for this speed to look smooth."""
    return (clip.fps or 30.0) * speed >= SMOOTH_RATE - 0.5


def high_rate(clip) -> bool:
    """Filmed at 100 or 120 frames a second (often for slow motion): at half speed a 50 or 60 fps video
    still shows 50-60 of its own frames a second, (nearly) every one the camera took."""
    return (clip.fps or 0.0) >= HIGH_RATE


def choose(clip, m, start: float, end: float, slow_motion: bool, speed_up: bool) -> tuple[float, str]:
    """Reelcut's speed for start..end of a clip, and why: "fast" (slow motion), "slow" (sped up)
    or "" (as filmed)."""
    if m is None:
        return 1.0, ""
    typical, _top, sure = pace_of(m, start, end)
    if slow_motion and smooth_enough(clip, SLOW) and typical >= FAST_PACE:
        return SLOW, "fast"
    if speed_up and sure >= SURE and STILL_PACE <= typical < SLOW_PACE:
        steps = [v for v in STEPS if v * typical <= AIM_PACE * 1.15]
        if steps:
            return steps[-1], "slow"
    return 1.0, ""


def as_set(v: float) -> float:
    """A speed the user asked for, as it is used: to a hundredth, and not beyond the slowest and the fastest."""
    return round(min(max(float(v), LEAST), MOST), 2)


def number(speed: float) -> str:
    """'1.35×', '2×': as few decimals as it takes."""
    return f"{speed:.2f}".rstrip("0").rstrip(".") + "×"


def describe(speed: float) -> str:
    """'2× as fast', 'half speed' and the like, for the window."""
    if abs(speed - 1) < 1e-3:
        return "as filmed"
    if abs(speed - 0.5) < 1e-3:
        return "half speed"
    if abs(speed - 0.25) < 1e-3:
        return "quarter speed"
    if speed < 1:
        return f"{number(speed)} speed"
    return f"{(speed - 1) * 100:.0f} % faster" if speed < 1.25 - 1e-3 else f"{number(speed)} as fast"


def badge(speed: float) -> str:
    """A short mark for the shot's tile: '2×', '½×'."""
    if abs(speed - 1) < 1e-3:
        return ""
    names = {0.5: "½×", 0.25: "¼×", 0.75: "¾×"}
    for k, v in names.items():
        if abs(speed - k) < 1e-3:
            return v
    return number(speed)
