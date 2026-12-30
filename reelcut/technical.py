"""Technical checks on the stills, no AI needed: sharpness, exposure and camera movement.

Movement is measured between neighbouring stills (half a second to a second apart) by matching
features and fitting a shift + turn + zoom. From that:
  - fast sideways sweeps (the drone yawing round) and fast up/down sweeps (camera tilting) are bad,
  - sudden changes of direction (jerky moves) are bad,
  - nothing changing at all (hovering) is dull,
  - a steady push forward (the picture slowly growing) is good.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from . import paths
from .media import Clip
from .stills import Stills

VERSION = 2           # 2: measured on stills in the new HLG colours (stills VERSION 2)
_W = 384  # movement is measured on half-size stills; plenty for whole-frame motion


@dataclass
class StillCheck:
    t: float
    sharp: float          # variance of the Laplacian (higher = sharper)
    bright: float         # mean brightness 0-255
    clipped_hi: float     # share of pixels blown out to white
    clipped_lo: float     # share of pixels crushed to black
    dx: float = 0.0       # sideways movement since the previous still, in frame widths per second
    dy: float = 0.0       # up/down movement, frame heights per second
    turn: float = 0.0     # rotation, degrees per second
    zoom: float = 0.0     # log of scale change per second (positive = moving in)
    change: float = 0.0   # how much the picture changed apart from the movement (0-1)
    matched: float = 1.0  # share of features that could be followed (low = scene changed a lot)


def _gray(path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    return img


def _motion(a: np.ndarray, b: np.ndarray, orb, matcher):
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return None
    matches = matcher.match(da, db)
    if len(matches) < 12:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    M, inliers = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return None
    ratio = float(inliers.sum()) / max(len(ka), len(kb))
    scale = math.hypot(M[0, 0], M[1, 0])
    angle = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    h, w = a.shape
    # Movement of the picture's centre, so a zoom about the centre does not count as a shift.
    cx, cy = w / 2, h / 2
    nx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
    ny = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
    warped = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = 16
    diff = float(np.mean(cv2.absdiff(warped[m:-m, m:-m], b[m:-m, m:-m]))) / 255.0
    return (nx - cx) / w, (ny - cy) / h, angle, math.log(max(scale, 1e-3)), diff, ratio


SAME = 0.0003         # stills that differ less are one and the same picture
TOUCHED_UP = 0.008    # ... and up to so much when it is only written a little better, as happens every second or so


def frozen(checks: list[StillCheck], duration: float) -> list[tuple[float, float]]:
    """Where the picture stands still while the clip goes on, by the first and last still that show it: the camera (or
    a program that repaired the clip) wrote one picture again and again, often until the clip ends, with the sound going
    on. Such stills are exactly alike, but for a touch now and then. A camera never films the same picture twice, not
    even on a tripod or on a drone that hovers: of 8,700 other stills the calmest two differed by 0.002. Nowhere when
    all of the clip is one picture, as in a video made of a photo: that is what it is about."""
    def alike(c: StillCheck, by: float) -> bool:
        return c.matched >= 0.8 and c.change < by and max(abs(c.dx), abs(c.dy), abs(c.zoom)) < 0.001
    runs: list[list[int]] = []                 # the first and last still of each
    for i in range(1, len(checks)):
        if not alike(checks[i], SAME):
            continue
        last = runs[-1][1] if runs else 0
        if runs and checks[i - 1].t - checks[last].t <= 2.1 and all(alike(c, TOUCHED_UP) for c in checks[last + 1:i]):
            runs[-1][1] = i
        else:
            runs.append([i - 1, i])
    out = []
    for first, b in runs:
        a = first                              # (at most a second more, in which it has only just begun to stand still)
        while a > 0 and checks[first].t - checks[a - 1].t <= 1.1 and alike(checks[a], TOUCHED_UP):
            a -= 1
        out.append((0.0 if a == 0 else checks[a].t, duration if b == len(checks) - 1 else checks[b].t))
    out = [(a, b) for a, b in out if b - a >= 0.9]
    return [] if out == [(0.0, duration)] else out


def analyse(clip: Clip, stills: Stills, progress=None) -> list[StillCheck]:
    cache = paths.cache_dir() / clip.key / "technical.json"
    try:
        data = json.loads(cache.read_text())
        if data.get("version") == VERSION and len(data["checks"]) == len(stills.times):
            return [StillCheck(**c) for c in data["checks"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass                                # none yet, or damaged by a power cut: checked (again)

    orb = cv2.ORB_create(nfeatures=800, fastThreshold=12)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    checks: list[StillCheck] = []
    prev_small = None
    for i, (t, f) in enumerate(zip(stills.times, stills.files)):
        g = _gray(f)
        lap = cv2.Laplacian(g, cv2.CV_64F)
        hist = np.bincount(g.ravel(), minlength=256) / g.size
        c = StillCheck(t=t, sharp=float(lap.var()), bright=float(g.mean()),
                       clipped_hi=float(hist[250:].sum()), clipped_lo=float(hist[:6].sum()))
        small = cv2.resize(g, (_W, round(_W * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
        if prev_small is not None:
            dt = max(t - checks[-1].t, 1e-3)
            mo = _motion(prev_small, small, orb, matcher)
            if mo is None:
                c.matched, c.change = 0.0, 1.0
                c.dx = c.dy = c.turn = c.zoom = 0.0
            else:
                dx, dy, ang, zoom, diff, ratio = mo
                c.dx, c.dy, c.turn, c.zoom = dx / dt, dy / dt, ang / dt, zoom / dt
                c.change, c.matched = diff, ratio
        checks.append(c)
        prev_small = small
        if progress:
            progress((i + 1) / len(stills.times))
    tmp = cache.with_suffix(".part")
    tmp.write_text(json.dumps({"version": VERSION, "checks": [asdict(c) for c in checks]}))
    os.replace(tmp, cache)
    return checks


@dataclass
class TechVerdict:
    factor: float        # multiplies the AI's score: 1 = fine, lower = worse
    notes: list[str]     # plain-English reasons


def judge(checks: list[StillCheck], drone: bool = True, faces: list[bool] | None = None) -> list[TechVerdict]:
    """Turns the raw measurements into a quality factor per still.

    The rules for movement are made for a drone. A camera that isn't on a `drone` doesn't hover, nor is a push
    forward anything special there. And where someone near has their `faces` to the camera (for each still), they
    hold it themselves or it follows them: only what is behind them moves, so it isn't held against the still.

    Sharpness depends on what is in the picture (plain sky is never "sharp"), so blur is a
    sudden drop compared with the stills around it, not a fixed number. HLG stills are converted
    with their highlights eased in (colour.py), so the top of a still means the camera itself ran
    out of room there, as with normal footage. (With the plain conversion used before, 55-100 % of
    the stills of the HLG test clips had over 12 % of the picture cut to white, so HDR clips needed
    a looser limit; now none do.)
    """
    if not checks:
        return []
    sharps = np.array([c.sharp for c in checks])
    out = []
    for i, c in enumerate(checks):
        f, notes = 1.0, []
        near = [k for k in range(max(0, i - 4), min(len(checks), i + 5)) if abs(checks[k].t - c.t) <= 2.1]
        rel = c.sharp / (float(np.median(sharps[near])) or 1.0)
        if rel < 0.5:
            f *= 0.6; notes.append("blurry")
        elif rel < 0.7:
            f *= 0.85; notes.append("a bit soft")
        if c.clipped_hi > 0.12:
            f *= 0.85; notes.append("too bright in places")
        if c.clipped_lo > 0.20 or c.bright < 35:
            f *= 0.85; notes.append("too dark")
        if i > 0 and not (faces and faces[i]):
            sideways, updown = abs(c.dx), abs(c.dy)
            if c.matched == 0.0:
                f *= 0.6; notes.append("picture changing too fast")
            elif sideways > 0.30:
                f *= 0.5; notes.append("fast turn")
            elif sideways > 0.18:
                f *= 0.75; notes.append("turning")
            if updown > 0.25:
                f *= 0.7; notes.append("camera tilting fast")
            if abs(c.turn) > 4:
                f *= 0.8; notes.append("picture rolling")
            prev = checks[i - 1]
            if i > 1 and prev.matched > 0 and c.matched > 0:
                jerk = math.hypot(c.dx - prev.dx, c.dy - prev.dy)
                if jerk > 0.15:
                    f *= 0.8; notes.append("jerky")
            moving = math.hypot(c.dx, c.dy) + abs(c.zoom)
            if not drone:
                pass
            elif moving < 0.006 and c.change < 0.02:
                f *= 0.8; notes.append("hovering, nothing changing")
            elif 0.008 < c.zoom < 0.15 and math.hypot(c.dx, c.dy) < 0.12 and "jerky" not in notes:
                f *= 1.05; notes.append("smooth move forward")
        out.append(TechVerdict(min(f, 1.05), notes))
    return out
