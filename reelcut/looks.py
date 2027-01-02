"""Colour looks: ready-made looks, sliders, and your own .cube file.

This is a look, not "AI grading": a fixed change of colour, the same for every shot (plus a
cooler/warmer setting for single shots). It comes after everything that repairs the picture
(light.py evens out the brightness, colour.py turns HLG into normal colour).

How a look is worked out
------------------------
All of it happens on the finished normal-colour picture, in Oklab: a colour space in which
lightness, hue and colourfulness can be changed one at a time without the others shifting.

- Warmth and tint move the white point, the way a camera's white balance does (in mireds along the
  colours of daylight, and across them for green-magenta), so greys keep their brightness.
- Contrast is a gentle S-curve on lightness, steepest at mid grey, with black and white kept in
  place. Colourfulness follows lightness, so colours don't go dull or gaudy with it.
- More colour lifts faint colours most, vivid ones less, and those at the edge of what a screen
  can show not at all, so a field of canola doesn't turn into one flat neon patch while the sky is
  still pale. Less colour fades all of them alike.
- A look may also tint shadows and highlights, lift the blacks and soften the whites, as film does.
- A look can treat every hue its own way ("Teal and orange" turns blues to teal and greens to olive;
  "Moody with a pop" quietens everything but warm hues). The curves are smooth all the way round the
  colour circle, so a sky that goes from blue to orange stays one even sky.
- "Film density" makes colours as dyes do: by taking light away. The brightest of a colour's three
  parts stays and the others go down, so it gets richer and darker instead of glowing.

- Where a change would push a colour past what the screen can show, it is eased in towards the
  edge. Colours that were already there stay as they are, so no look at all changes nothing.

Looks can be combined, each used as much as wanted. They are done one after the other, always in the
order of LOOKS (the light first, then the palette, then the tones of film, and the user's .cube file
last), so it makes no difference in which order they were ticked.

HDR
---
A look is always defined on normal colour. For an HDR (HLG) video the same *change* is carried
over: every HLG colour is converted to normal colour (colour.py), given the look there, and the
difference that made (in Oklab, in proportion to the HDR picture's own lightness) is added to the
HDR colour. So the HDR video gets the look the Preview shows, highlights above white keep their
room, and .cube files, which are made for normal colour, work in HDR too.

Either way the result is one 3D look-up table, applied by ffmpeg (lut3d) in 16-bit colour.

Two things are done elsewhere. Brightness is added to every shot's own correction and done by light.py
on the original light, where highlights that normal colour has already eased in can still be kept.
Halation, glow and grain (film.py) spread over the picture, so no table of colours can hold them.
"""
from __future__ import annotations

import functools
import hashlib
import os
import re
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
from PIL import Image

from . import colour, film, light, paths

VERSION = 1
SIZE = 65
PREVIEW_SIZE = 33                # the Preview's table: quicker to make, a hair less exact
KEEP_DAYS = 3                    # a table not used for this long is cleared (a full one is 7 MB)
OWN = "own"                      # the user's own .cube file, among the looks
EXPOSURE_MOST = 1.5              # the brightness slider's reach, in stops

NAMES = {"natural": "Natural", "warm": "Warm", "vivid": "Vivid", "teal_orange": "Teal and orange",
         "density": "Film density", "cinematic": "Cinematic", "moody": "Moody with a pop",
         "muted": "Muted film", "neon": "Retro neon"}
BRIEF = {
    "natural": "a touch more contrast and colour",
    "warm": "golden light, as late in the day",
    "vivid": "strong contrast and colour",
    "teal_orange": "teal skies and shadows, orange skin",
    "density": "deep, rich colour, cyan shadows",
    "cinematic": "calmer colour, cool shadows",
    "moody": "cool and quiet, warm things stand out",
    "muted": "soft and faded",
    "neon": "washed-out cyan and magenta",
}
ABOUT = {
    "natural": "A touch more contrast and colour.",
    "warm": "Golden light, as late in the day.",
    "vivid": "Strong contrast and colour; already vivid colours are held back.",
    "teal_orange": "Skies, water and shadows go teal; skin, sand and golden light go orange.",
    "density": "Deep, rich colours, as the dyes of a cinema film make them: stronger by getting darker, "
               "not by glowing. Cyan in the shadows.",
    "cinematic": "Deeper contrast, calmer colour, cool shadows and warm highlights.",
    "moody": "Cool, quiet colours and soft, lifted blacks. Only warm things stand out: skin, wood, a red light.",
    "muted": "Soft and faded: lifted blacks, gentle whites, less colour.",
    "neon": "Washed-out cyan and magenta, clean and a little faded, as in science fiction from the eighties.",
}


@dataclass(frozen=True)
class Grade:
    """What was chosen for the whole video. The sliders run from -1 to 1, film's own effects from 0
    to 1; 0 changes nothing."""
    looks: tuple[tuple[str, float], ...] = ()    # the looks chosen (keys of LOOKS, or OWN), each with how
                                                 # much of it is used: 0 (nothing) to 1 (all of it)
    lut: str = ""                # OWN: the file's name in Reelcut's looks folder (see add_cube)
    lut_name: str = ""           # ... and what it was called where it came from
    exposure: float = 0.0        # brightness of the whole video, in stops (done by light.py)
    contrast: float = 0.0
    blacks: float = 0.0          # the darkest parts drawn down to black (below 0) or lifted (light.draw_blacks)
    saturation: float = 0.0
    warmth: float = 0.0
    tint: float = 0.0            # below 0 greener, above 0 more magenta
    halation: float = 0.0        # a red-orange glow round bright things (these three are done by film.py)
    glow: float = 0.0            # bright things shine softly into what is around them
    grain: float = 0.0

    def __post_init__(self):
        # In the order they are done, whatever order they were ticked in: the same looks are the same grade.
        order = [*LOOKS, OWN]
        chosen = {k: float(s) for k, s in self.looks if k in order}
        object.__setattr__(self, "looks", tuple((k, chosen[k]) for k in order if k in chosen))

    @classmethod
    def of(cls, *chosen, **more) -> "Grade":
        """Grade.of("warm", ("cinematic", 0.6), contrast=0.2): all of Warm, 60 % of Cinematic."""
        return cls(tuple((k, 1.0) if isinstance(k, str) else k for k in chosen), **more)

    def strength(self, look: str) -> float | None:
        """How much of a look is used; None when it isn't chosen."""
        return dict(self.looks).get(look)

    def with_look(self, look: str, strength: float | None) -> "Grade":
        """The same with this look too, or with another strength of it; None takes it away."""
        rest = tuple((k, s) for k, s in self.looks if k != look)
        return replace(self, looks=rest if strength is None else (*rest, (look, strength)))

    @property
    def sliders(self) -> bool:
        return any(abs(v) > 1e-4 for v in (self.contrast, self.blacks, self.saturation, self.warmth, self.tint))

    @property
    def used(self) -> list[tuple[str, float]]:
        """The looks that change anything, in the order they are done."""
        return [(k, s) for k, s in self.looks if s > 1e-4 and (k != OWN or self.lut)]

    @property
    def neutral(self) -> bool:
        """True when no colours change (the brightness may, and film's own effects: those are
        light.py's and film.py's)."""
        return not self.sliders and not self.used

    def to_dict(self) -> dict:
        """Only what was changed."""
        base = Grade()
        out = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()
               if v != getattr(base, k)}
        if self.looks:
            out["looks"] = {k: round(s, 3) for k, s in self.looks}
        return out

    @classmethod
    def from_dict(cls, d) -> "Grade":
        if not isinstance(d, dict):
            return cls()
        chosen = d.get("looks")
        if not isinstance(chosen, dict):         # saved before looks could be combined: one, and its strength
            chosen = {str(d["look"]): d.get("strength", 1.0)} if "look" in d else {}
        out = {}
        for f in fields(cls):
            if f.name not in d or f.name == "looks":
                continue
            v = d[f.name]
            try:
                if isinstance(f.default, str):
                    out[f.name] = str(v)
                else:
                    lo, hi = {"exposure": (-EXPOSURE_MOST, EXPOSURE_MOST), "halation": (0, 1), "glow": (0, 1),
                              "grain": (0, 1)}.get(f.name, (-1, 1))
                    out[f.name] = min(hi, max(lo, float(v)))
            except (TypeError, ValueError):
                continue
        looks = []
        for k, s in chosen.items():
            try:
                looks.append((str(k), min(1.0, max(0.0, float(s)))))
            except (TypeError, ValueError):
                continue
        return cls(tuple(looks), **out)


# --- Oklab ----------------------------------------------------------------------------------------
_TO_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929],          # from BT.709 light
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005]])
_TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                    [1.9779984951, -2.4285922050, 0.4505937099],
                    [0.0259040371, 0.7827717662, -0.8086757660]])
_FROM_LMS, _FROM_LAB = np.linalg.inv(_TO_LMS), np.linalg.inv(_TO_LAB)
MID = 0.565                      # mid grey (18 %) in Oklab lightness: where contrast pivots


def _lab(light):
    return np.cbrt(light @ _TO_LMS.T) @ _TO_LAB.T


def _light(lab):
    return (lab @ _FROM_LAB.T) ** 3 @ _FROM_LMS.T


def _decode(v):                  # a normal screen: BT.1886, as colour.py encodes
    return np.sign(v) * np.abs(v) ** 2.4


def _encode(x):
    return np.sign(x) * np.abs(x) ** (1 / 2.4)


# --- white point ----------------------------------------------------------------------------------
_XYZ = np.array([[0.4123908, 0.3575843, 0.1804808], [0.2126390, 0.7151687, 0.0721923],
                 [0.0193308, 0.1191948, 0.9505322]])                       # BT.709 light -> XYZ
_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
WARMTH_MIRED = 45.0              # what warmth 1 moves the white point by (6500 K -> about 5000 K)
TINT_DUV = 0.012                 # what tint 1 moves it across the daylight colours by


def _daylight(mired: float, duv: float) -> np.ndarray:
    """XYZ (Y = 1) of daylight at this colour temperature, moved `duv` across the line of daylight
    colours (above 0 = greener) in the CIE 1960 diagram."""
    def uv(m):
        t = 1e6 / m
        x = ((-4.6070e9 / t ** 3 + 2.9678e6 / t ** 2 + 0.09911e3 / t + 0.244063) if t <= 7000 else
             (-2.0064e9 / t ** 3 + 1.9018e6 / t ** 2 + 0.24748e3 / t + 0.237040))
        y = -3 * x * x + 2.870 * x - 0.275
        d = -2 * x + 12 * y + 3
        return np.array([4 * x / d, 6 * y / d])
    p, step = uv(mired), uv(mired + 1) - uv(mired - 1)
    across = np.array([-step[1], step[0]]) / np.hypot(*step)
    if across[1] < 0:
        across = -across
    u, v = p + duv * across
    d = 2 * u - 8 * v + 4
    x, y = 3 * u / d, 2 * v / d
    return np.array([x / y, 1.0, (1 - x - y) / y])


@functools.lru_cache(maxsize=256)
def _white_matrix(warmth: float, tint: float) -> np.ndarray:
    """BT.709 light -> BT.709 light with the white point moved."""
    base = 1e6 / 6504
    a = _BRADFORD @ _daylight(base, 0.0)
    b = _BRADFORD @ _daylight(base + WARMTH_MIRED * warmth, -TINT_DUV * tint)
    adapt = np.linalg.inv(_BRADFORD) @ np.diag(b / a) @ _BRADFORD
    return np.linalg.inv(_XYZ) @ adapt @ _XYZ


# --- the adjustments ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Recipe:
    """What a look (or the sliders) does. Contrast, blacks, saturation, warmth and tint as the sliders."""
    contrast: float = 0.0
    blacks: float = 0.0
    saturation: float = 0.0
    warmth: float = 0.0
    tint: float = 0.0
    shadows: tuple[float, float] = (0.0, 0.0)      # tint of the shadows: Oklab a (red-green), b (yellow-blue)
    highlights: tuple[float, float] = (0.0, 0.0)   # ... and of the highlights
    fade: float = 0.0                              # black lifted to this lightness
    soft: float = 0.0                              # white lowered by this much
    floor: tuple[float, float] = (0.0, 0.0)        # tint of the lifted black itself
    mids: float = 0.0                              # the middle darkened by this much
    density: float = 0.0                           # colours richer the way dyes make them, by taking light away
    # What is done to each hue, at points round the colour circle: (hue in degrees, turned by so many
    # degrees, x colourful, x light, how much of the look's tint it takes). Red is at 29, orange 60,
    # yellow 110, green 142, cyan 195, blue 264, magenta 328. Drawn smoothly from point to point.
    hues: tuple[tuple[float, float, float, float, float], ...] = ()


LOOKS = {                        # in the order they are done when several are chosen
    "natural": Recipe(contrast=0.22, saturation=0.18),
    "warm": Recipe(contrast=0.14, saturation=0.12, warmth=0.55, highlights=(0.004, 0.012)),
    "vivid": Recipe(contrast=0.42, saturation=0.60),
    "teal_orange": Recipe(
        contrast=0.28, shadows=(-0.018, -0.013), highlights=(0.009, 0.017),
        hues=((0, 14, 0.95, 1.00, 0.8), (29, 7, 1.05, 1.00, 0.5), (58, 0, 1.15, 1.02, 0.4), (85, -8, 1.05, 1.00, 0.6),
              (108, -14, 0.92, 1.00, 0.8), (130, -12, 0.62, 0.95, 1.0), (155, 12, 0.60, 0.95, 1.0), (178, 20, 0.80, 0.96, 1.0),
              (205, 2, 1.10, 0.97, 1.0), (232, -15, 1.10, 0.95, 1.0), (262, -36, 1.00, 0.92, 1.0), (290, -50, 0.70, 0.93, 1.0),
              (320, -15, 0.55, 0.97, 1.0), (342, 14, 0.70, 1.00, 0.9))),
    "density": Recipe(
        contrast=0.42, density=1.3, shadows=(-0.030, -0.022), highlights=(0.003, 0.014), soft=0.03,
        # (little of the shadows' cyan for reds and browns: with more of it dark reds went dull)
        hues=((29, 4, 1.0, 1.0, 0.1), (60, 0, 1.0, 1.0, 0.3), (110, -5, 1.0, 1.0, 0.8), (140, 2, 1.0, 0.98, 1.0),
              (200, 0, 1.05, 0.97, 1.0), (262, -14, 1.0, 0.97, 1.0), (328, 0, 1.0, 1.0, 1.0))),
    "cinematic": Recipe(contrast=0.50, saturation=-0.18, shadows=(-0.016, -0.020), highlights=(0.010, 0.022),
                        soft=0.02),
    "moody": Recipe(
        contrast=0.12, mids=0.045, fade=0.07, soft=0.04, floor=(-0.007, -0.016), shadows=(-0.017, -0.027),
        highlights=(-0.004, -0.006),
        hues=((20, 0, 1.15, 1.03, 0.1), (75, 0, 1.15, 1.03, 0.1), (98, -4, 0.92, 1.00, 0.4), (112, -5, 0.72, 1.00, 0.6),
              (128, 0, 0.42, 0.95, 1.0), (180, 10, 0.45, 0.95, 1.0), (255, -18, 0.50, 0.93, 1.0), (310, 0, 0.35, 0.95, 1.0),
              (350, 8, 0.75, 1.00, 0.5))),
    "muted": Recipe(contrast=-0.12, saturation=-0.34, warmth=0.12, fade=0.09, soft=0.045,
                    shadows=(-0.004, -0.008), highlights=(0.004, 0.010)),
    "neon": Recipe(
        contrast=0.08, fade=0.075, soft=0.05, floor=(0.012, -0.030), shadows=(0.022, -0.032), highlights=(-0.020, -0.012),
        hues=((0, -6, 1.15, 1.00, 0.6), (29, -24, 1.10, 1.00, 0.6), (60, -44, 0.85, 1.00, 0.7), (90, -52, 0.55, 1.00, 0.9),
              (110, -20, 0.40, 1.00, 1.0), (128, 40, 0.55, 1.00, 1.0), (150, 40, 0.80, 1.00, 1.0), (195, 5, 1.15, 1.00, 0.9),
              (240, -22, 1.10, 1.00, 0.9), (268, -20, 1.05, 0.98, 0.9), (290, 20, 1.00, 0.98, 0.9), (330, 10, 1.15, 1.00, 0.7))),
}
CONTRAST_MOST = 0.70             # the S-curve's strength at contrast 1 (it stays rising up to 0.89)
COLOUR_MOST = 0.85               # how much faint colours gain at saturation 1
VIVID = 0.16                     # colourfulness (Oklab) from which colours count as vivid
EDGE_FROM, EDGE = 0.50, 0.90     # a colour's lowest channel this far below its highest (1 = at zero): from
                                 # here colours gain less, to here nothing


def _contrast(L, amount: float):
    """An S-curve through black, mid grey and white."""
    c = CONTRAST_MOST * amount
    x = np.clip(L, 0, 1)
    return L - 2 * c * (x ** 3 - (1 + MID) * x ** 2 + MID * x)


def _blacks(L, amount: float):
    """The darkest parts drawn down or lifted, by their lightness: the colours in them keep their hue. (Done to red, green
    and blue each for itself, as a camera's own black level is, dark water went red and blue.)"""
    grey = np.maximum(L, 0) ** (3 / 2.4)                # the signal of a grey this light
    x = np.minimum(grey, 1)
    new = grey + light.from_scene(light.draw_blacks(light.to_scene(x, "normal"), amount), "normal") - x
    return np.maximum(new, 0) ** (2.4 / 3)


def _more(light, C):
    """How far a colour takes part in "more colour" (1 = all the way). Vivid colours do less, and those
    near the edge of what the screen can show have nowhere to go: pushed on, one channel stops at zero
    before the other and the hue turns (red posts went crimson)."""
    s = _encode(light)
    top = np.maximum(s.max(-1), 1e-6)
    room = np.clip((EDGE - (top - s.min(-1)) / top) / (EDGE - EDGE_FROM), 0, 1)
    return (0.2 + 0.8 * np.exp(-(C / VIVID) ** 2)) * room * room * (3 - 2 * room)


HUE_STEPS = 720                  # the hue curves are worked out at every half degree
HUE_SMOOTH = 7.0                 # degrees: their corners are rounded off this wide
COLOURED = 0.05                  # colourfulness (Oklab) from which a colour counts as having a hue


@functools.lru_cache(maxsize=32)
def _hue_curves(points) -> np.ndarray:
    """A recipe's `hues` as curves round the colour circle: turn, colour, light and tint."""
    at, grid = np.array([p[0] for p in points], float), np.arange(HUE_STEPS) * 360 / HUE_STEPS
    soft = np.exp(-2 * (np.pi * HUE_SMOOTH / 360 * np.fft.fftfreq(HUE_STEPS, 1 / HUE_STEPS)) ** 2)
    return np.stack([np.fft.ifft(np.fft.fft(np.interp(grid, at, np.array([p[k] for p in points], float), period=360))
                                 * soft).real for k in range(1, 5)], -1)


def _by_hue(L, ab, light, points):
    """Every hue treated its own way. Greys have no hue: what is done comes in with the colour.
    Returns lightness, colour, and how much of the look's tint each takes."""
    C = np.hypot(ab[..., 0], ab[..., 1])
    at = np.arctan2(ab[..., 1], ab[..., 0]) / (2 * np.pi) % 1.0 * HUE_STEPS
    i = at.astype(int) % HUE_STEPS
    f = (at - np.floor(at))[..., None]
    curves = _hue_curves(points)
    turn, gain, lift, tint = np.moveaxis(curves[i] * (1 - f) + curves[(i + 1) % HUE_STEPS] * f, -1, 0)
    has_hue = C / (C + COLOURED)
    lift = 1 + (lift - 1) * has_hue
    gain = lift * np.where(gain > 1, 1 + (gain - 1) * _more(light, C), gain)
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    ab = np.stack([ab[..., 0] * c - ab[..., 1] * s, ab[..., 0] * s + ab[..., 1] * c], -1) * gain[..., None]
    return L * lift, ab, 1 + (tint - 1) * has_hue


def _denser(light, amount: float):
    """Colours as dyes make them (light of BT.709, 0-1): the brightest of a colour's three parts stays,
    the others lose light, and a strong colour gets darker as a whole. Greys stay as they are."""
    top = np.maximum(light.max(-1, keepdims=True), 1e-9)
    e = top / 64                                                       # (nothing is counted past 6 stops down)
    down = np.log2((top + e) / (np.maximum(light, 0) + e))             # stops each part is below the brightest
    far = down.max(-1, keepdims=True)
    richer = 1 + 0.45 * amount * np.exp(-(far / 3.2) ** 2)             # deep colours have less far to go
    darker = 0.42 * amount * far / (far + 1.8)
    return ((top + e) * 2.0 ** (-down * richer) - e) * 2.0 ** -darker


def _adjust(v, r: Recipe):
    """A recipe on normal colour (0-1, last axis = R, G, B), before the result is fitted back into
    what the screen can show."""
    light = _decode(v)
    if abs(r.warmth) > 1e-6 or abs(r.tint) > 1e-6:
        light = light @ _white_matrix(round(r.warmth, 4), round(r.tint, 4)).T
    if r.density:
        light = _denser(light, r.density)
    lab = _lab(light)
    L, ab, tinted = lab[..., 0], lab[..., 1:], 1.0
    if r.hues:
        L, ab, tinted = _by_hue(L, ab, light, r.hues)
        tinted = tinted[..., None]
    new = _contrast(_blacks(L, r.blacks) if r.blacks else L, r.contrast)
    ab = ab * (new / np.maximum(L, 1e-6))[..., None]
    if r.saturation:
        if r.saturation > 0:
            gain = 1 + COLOUR_MOST * r.saturation * _more(light, np.hypot(ab[..., 0], ab[..., 1]))
        else:
            gain = np.full(L.shape, 1 + r.saturation)
        ab = ab * gain[..., None]
    x = np.clip(new, 0, 1)
    if r.mids:
        new = new - 4 * r.mids * x * (1 - x)
    if r.soft:
        new = new - r.soft * x ** 3
    if r.fade:
        new = new + r.fade * (1 - x) ** 2
    # Shadows' tint is strongest at a quarter of the way up, highlights' at three quarters; pure
    # black and white stay clean (unless the look tints its lifted black).
    dark, bright = 9.5 * x * (1 - x) ** 3, 9.5 * x ** 3 * (1 - x)
    ab = ab + tinted * (dark[..., None] * np.array(r.shadows) + bright[..., None] * np.array(r.highlights))
    if any(r.floor):
        ab = ab + (1 - x[..., None]) ** 6 * np.array(r.floor)
    return _encode(_light(np.concatenate([new[..., None], ab], -1)))


def _ease(x, start):
    """Above `start` the rest of the way to 1 is approached and never passed."""
    room = np.maximum(1 - start, 1e-6)
    return np.where(x <= start, x, start + room * -np.expm1(-np.maximum(x - start, 0) / room))


def _fit(new, was, low: float = 0.85, high: float = 0.88):
    """`new` colours brought inside 0-1 by easing, judged against the colours they came from: what
    was already further out than the easing starts is left there."""
    top0, top = was.max(-1, keepdims=True), np.maximum(new.max(-1, keepdims=True), 1e-6)
    far0 = (top0 - was) / np.maximum(top0, 1e-6)
    far = (top - new) / top                                    # 1 = this channel is at zero
    far = _ease(far, np.clip(np.maximum(far0, low), 0, 1))
    new = top - far * top
    return np.clip(_ease(new, np.clip(np.maximum(top0, high), 0, 1)), 0, 1)


def _both(video: float, shot: float) -> float:
    """The blacks of the whole video and those of a shot, together: no further than one slider goes."""
    return min(1.0, max(-1.0, video + shot))


def _recipe(v, r: Recipe):
    return v if r == Recipe() else _fit(_adjust(v, r), v)


def apply(v, grade: Grade, warmth: float = 0.0, blacks: float = 0.0):
    """The sliders and the looks, one after the other, on normal colour (0-1, last axis = R, G, B).
    `warmth`: one shot's own cooler (below 0) or warmer setting, on top; `blacks`: its own blacks, likewise."""
    v = np.asarray(v, dtype=np.float64)
    out = _recipe(v, Recipe(grade.contrast, _both(grade.blacks, blacks), grade.saturation, grade.warmth + warmth, grade.tint))
    for look, strength in grade.used:
        new = read_cube(looks_dir() / grade.lut)(out) if look == OWN else _recipe(out, LOOKS[look])
        out = out + strength * (np.clip(new, 0, 1) - out)
    return out


# --- HDR --------------------------------------------------------------------------------------------
_FROM_709 = np.linalg.inv(colour._TO_709)


def _hlg_signal(scene):
    """Scene light (diffuse white 0.265) -> HLG signal, without a limit at the top."""
    x = np.maximum(scene, 0)
    return np.where(x <= 1 / 12, np.sqrt(3 * x),
                    colour._A * np.log(np.maximum(12 * x - colour._B, 1e-12)) + colour._C) - np.sqrt(3 * np.maximum(-scene, 0))


def apply_hlg(rgb, grade: Grade, warmth: float = 0.0, blacks: float = 0.0):
    """The same look on an HLG picture (BT.2020, full range 0-1), which stays HLG."""
    rgb = np.asarray(rgb, dtype=np.float64)
    e = colour.hlg_scene(rgb)
    ys = np.maximum(e @ colour._LUM_2020, 1e-12)
    white = colour.WHITE_SCENE ** colour.GAMMA
    shown = (e * (ys ** (colour.GAMMA - 1))[..., None] / white) @ colour._TO_709.T     # diffuse white = 1
    normal = colour.hlg_to_normal(rgb)
    was, now = _lab(_decode(normal)), _lab(_decode(apply(normal, grade, warmth, blacks)))
    lab = _lab(shown)
    scale = np.maximum(lab[..., :1] / np.maximum(was[..., :1], 1e-4), 0.35)
    scale = np.where(was[..., :1] < 1e-3, 0.35, scale)
    light = _light(lab + (now - was) * scale) @ _FROM_709.T
    yd = np.maximum(light @ colour._LUM_2020, 0) * white                              # back to scene light
    ys = np.maximum(yd, 1e-12) ** (1 / colour.GAMMA)
    scene = light * white * (ys ** (1 - colour.GAMMA))[..., None]
    same = np.abs(now - was).max(-1, keepdims=True) < 1e-9
    return np.where(same, rgb, _fit(_hlg_signal(scene), rgb, 0.9, 0.95))


# --- .cube files -----------------------------------------------------------------------------------
class BadCube(ValueError):
    """The file isn't a .cube look-up table Reelcut can use."""


class Cube:
    """A .cube look-up table: a 3D table, a curve per channel, or a curve followed by a table."""

    def __init__(self, table=None, curve=None, low=(0.0, 0.0, 0.0), high=(1.0, 1.0, 1.0), title: str = ""):
        self.table, self.curve, self.title = table, curve, title
        self.low, self.high = np.array(low, float), np.array(high, float)

    def __call__(self, v):
        x = np.clip((np.asarray(v, dtype=np.float64) - self.low) / (self.high - self.low), 0, 1)
        if self.curve is not None:
            at = np.linspace(0, 1, len(self.curve))
            x = np.stack([np.interp(x[..., k], at, self.curve[:, k]) for k in range(3)], -1)
            if self.table is not None:
                x = np.clip(x, 0, 1)
        return x if self.table is None else _look_up(self.table, x)


def _look_up(table, x):
    """`table[r, g, b]` at x (0-1), blended along the diagonal of each cell (tetrahedral), as
    ffmpeg does it."""
    n = table.shape[0] - 1
    p = np.clip(x, 0, 1) * n
    i = np.minimum(p.astype(int), n - 1)
    f = p - i
    order = np.argsort(-f, axis=-1, kind="stable")
    at = i.copy()
    out = np.zeros(x.shape)
    last = np.ones(x.shape[:-1])
    for k in range(3):
        axis = order[..., k:k + 1]
        here = np.take_along_axis(f, axis, -1)[..., 0]
        out += (last - here)[..., None] * table[at[..., 0], at[..., 1], at[..., 2]]
        np.put_along_axis(at, axis, np.take_along_axis(at, axis, -1) + 1, -1)
        last = here
    return out + last[..., None] * table[at[..., 0], at[..., 1], at[..., 2]]


_NUMBER = re.compile(r"^[-+.\d]")


def parse_cube(text: str) -> Cube:
    """Reads a .cube file (Adobe's and DaVinci Resolve's kinds)."""
    n1 = n3 = 0
    low, high, title, rows = [0.0] * 3, [1.0] * 3, "", []
    try:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if _NUMBER.match(line):
                rows.append([float(x) for x in line.split()[:3]])
                continue
            word, _, rest = line.partition(" ")
            word = word.upper()
            if word == "TITLE":
                title = rest.strip().strip('"')
            elif word == "LUT_3D_SIZE":
                n3 = int(rest)
            elif word == "LUT_1D_SIZE":
                n1 = int(rest)
            elif word == "DOMAIN_MIN":
                low = [float(x) for x in rest.split()[:3]]
            elif word == "DOMAIN_MAX":
                high = [float(x) for x in rest.split()[:3]]
            elif word in ("LUT_3D_INPUT_RANGE", "LUT_1D_INPUT_RANGE"):
                a, b = (float(x) for x in rest.split()[:2])
                low, high = [a] * 3, [b] * 3
    except ValueError:
        raise BadCube("it has a line that can't be read") from None
    if not n1 and not n3:
        raise BadCube("it doesn't say how big its table is, so it isn't a .cube file")
    if n3 and not 2 <= n3 <= 256 or n1 and not 2 <= n1 <= 65536:
        raise BadCube("its table has an unusual size")
    if len(rows) != n1 + n3 ** 3 or any(len(r) != 3 for r in rows):
        raise BadCube("it is incomplete: some of its numbers are missing")
    data = np.array(rows, dtype=np.float64)
    if not np.isfinite(data).all() or len(low) != 3 or len(high) != 3 or any(b <= a for a, b in zip(low, high)):
        raise BadCube("it has numbers that make no sense")
    curve = data[:n1] if n1 else None
    table = data[n1:].reshape(n3, n3, n3, 3).transpose(2, 1, 0, 3) if n3 else None      # red changes fastest
    return Cube(table, curve, low, high, title)


def looks_dir() -> Path:
    """Copies of the .cube files the user chose: a video's saved edit still finds its file when the
    original has been moved. Kept by "Free up space"."""
    return paths.looks_dir()


@functools.lru_cache(maxsize=8)
def _read(path: str, mtime: int) -> Cube:
    return parse_cube(Path(path).read_text(encoding="utf-8-sig", errors="replace"))


def read_cube(path: Path) -> Cube:
    try:
        return _read(str(path), path.stat().st_mtime_ns)
    except OSError:
        raise BadCube(f"the file {path.name} can't be read") from None


def add_cube(path: Path) -> str:
    """Checks a .cube file and keeps a copy; returns the copy's name (the same file always gets the
    same name)."""
    read_cube(path)
    data = path.read_bytes()
    name = f"{hashlib.sha1(data).hexdigest()[:16]}.cube"
    out = looks_dir() / name
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(data)
        os.replace(tmp, out)
    return name


def has_cube(name: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{16}\.cube", name)) and (looks_dir() / name).is_file()


# --- flat footage ------------------------------------------------------------------------------------------
def convert(clip, lut: str, name: str = ""):
    """The flat clip (D-Log M) with the user's conversion file; with "" as it was filmed."""
    return replace(clip, conversion=lut, conversion_name=name if lut else "")


def conversion(clip):
    """What turns the flat clip's colours (0-1) into normal colour."""
    return read_cube(looks_dir() / clip.conversion)


def conversion_filter(clip) -> list[str]:
    """The ffmpeg steps for it, in 16-bit colour, ending in normal colour. ffmpeg must run in
    paths.luts_dir(), where the table is written the first time."""
    name = f"convert-{VERSION}-{clip.conversion}"
    out = paths.luts_dir() / name
    if not out.exists():
        cube = conversion(clip)
        plain = cube.table is not None and cube.curve is None and not cube.low.any() and (cube.high == 1).all()
        g = np.linspace(0, 1, SIZE)
        write_cube(out, np.clip(cube.table if plain else cube(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)), 0, 1))
    matrix = "bt2020" if clip.matrix.startswith("bt2020") else "bt709"
    return [f"scale=in_color_matrix={matrix}:in_range=tv:out_range=pc:threads=0", "format=gbrp16le",
            f"lut3d=file={name}:interp=tetrahedral",
            "scale=out_color_matrix=bt709:in_range=pc:out_range=tv:threads=0", "format=yuv444p10le",
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"]


# --- the tables --------------------------------------------------------------------------------------
def table(grade: Grade, warmth: float = 0.0, hdr: bool = False, size: int = SIZE, blacks: float = 0.0) -> np.ndarray:
    g = np.linspace(0, 1, size)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)
    return (apply_hlg if hdr else apply)(grid, grade, warmth, blacks)


def write_cube(path: Path, values: np.ndarray) -> None:
    n = values.shape[0]
    rows = values.transpose(2, 1, 0, 3).reshape(-1, 3)
    text = f"LUT_3D_SIZE {n}\n" + "\n".join(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in rows) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.part")
    tmp.write_text(text)
    os.replace(tmp, path)


def _tidy(folder: Path) -> None:
    """Clears tables not used for KEEP_DAYS days: every slider setting seen in the Preview makes one."""
    for f in folder.glob("look-*.cube"):
        try:
            if time.time() - f.stat().st_mtime > KEEP_DAYS * 86400:
                f.unlink()
        except OSError:
            pass


def lut_file(folder: Path, grade: Grade, warmth: float = 0.0, hdr: bool = False, size: int = SIZE,
             blacks: float = 0.0) -> str | None:
    """The table in `folder` (written the first time), as the bare file name ffmpeg is given.
    None when the colours don't change."""
    if grade.neutral and abs(warmth) < 1e-4 and abs(blacks) < 1e-4:
        return None
    used = [grade.contrast, grade.saturation, grade.warmth + warmth, grade.tint]
    if abs(_both(grade.blacks, blacks)) >= 1e-4:
        used += ["blacks", _both(grade.blacks, blacks)]
    for look, strength in grade.used:
        used += [look, grade.lut if look == OWN else "", strength]
    made = f"{VERSION}|{colour.VERSION if hdr else ''}|{size}|" + "|".join(
        f"{x:.4f}" if isinstance(x, float) else str(x) for x in used)
    name = f"look-{'hlg' if hdr else 'normal'}-{hashlib.sha1(made.encode()).hexdigest()[:12]}.cube"
    if (folder / name).exists():
        os.utime(folder / name)
    else:
        write_cube(folder / name, table(grade, warmth, hdr, size, blacks))
        _tidy(folder)
    return name


# --- how bright a picture is ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Levels:
    """How much of a picture is how bright (its histogram), from black to white."""
    counts: np.ndarray       # for red, green and blue: how many dots are this bright, in BINS steps
    dark: float              # how bright its darkest parts are (the darkest hundredth), 0 to 1
    bright: float            # ... and its brightest ones
    black: float             # how much of it is pure black, with nothing to be seen in it, 0 to 1
    white: float             # ... and pure white
    BINS = 128


def levels(im: Image.Image) -> Levels:
    a = np.asarray(im.convert("RGB")).reshape(-1, 3)
    grey = a @ np.array([0.2126, 0.7152, 0.0722]) / 255
    return Levels(np.stack([np.bincount(a[:, c] >> 1, minlength=Levels.BINS) for c in range(3)]),
                  float(np.percentile(grey, 1)), float(np.percentile(grey, 99)),
                  float((a.max(1) <= 2).mean()), float((a.min(1) >= 253).mean()))


# --- a picture for the window ---------------------------------------------------------------------------
SMALL = 25                       # a smaller table, quick enough to follow a slider


@functools.lru_cache(maxsize=24)
def _small_table(grade: Grade, warmth: float, blacks: float = 0.0) -> np.ndarray:
    """It lies flat, for cv2.remap: a square for every blue, side by side, with red across and green down."""
    t = np.clip(table(grade, warmth, size=SMALL, blacks=blacks), 0, 1).astype(np.float32) * 255
    return np.ascontiguousarray(t.transpose(1, 2, 0, 3).reshape(SMALL, SMALL * SMALL, 3))


def recolour(rgb: np.ndarray, kind: str, grade: Grade, stops: float = 0.0, black: float = 0.0, warmth: float = 0.0,
             held: bool = False, blacks: float = 0.0) -> np.ndarray:
    """`picture` without film's own effects, on dots from 0 to 255: some 8 ms for one of 960 x 540, so a shot can be seen
    so while it plays."""
    import cv2
    stops += grade.exposure
    curve = np.arange(256) / 255
    if (abs(stops) >= 0.01 or black >= 1e-4) and kind in ("hlg", "normal"):
        curve = np.clip(light.preview_curve(curve, kind, stops, black, held or grade.exposure > 0.01), 0, 1)
    if grade.neutral and abs(warmth) < 1e-4 and abs(blacks) < 1e-4:
        out = np.round(curve * 255).astype(np.uint8)
        return rgb if np.array_equal(out, np.arange(256)) else cv2.LUT(rgb, out)
    flat = _small_table(replace(grade, exposure=0.0, halation=0.0, glow=0.0, grain=0.0), round(warmth, 3), round(blacks, 3))
    at = (curve * (SMALL - 1)).astype(np.float32)
    below = np.minimum(at.astype(int), SMALL - 2)
    r, g, b = cv2.split(rgb)
    x, y = cv2.add(cv2.LUT(r, at), cv2.LUT(b, (below * SMALL).astype(np.float32))), cv2.LUT(g, at)
    up = cv2.LUT(b, (at - below).astype(np.float32))            # how far it is to the next blue
    lower, upper = (cv2.remap(flat, x + n, y, cv2.INTER_LINEAR) for n in (0, SMALL))
    return cv2.convertScaleAbs(cv2.blendLinear(lower, upper, 1 - up, up))


def picture(im: Image.Image, kind: str, grade: Grade, stops: float = 0.0, black: float = 0.0,
            warmth: float = 0.0, held: bool = False, blacks: float = 0.0) -> Image.Image:
    """A still in normal colour as it will look in the video: the shot's brightness (`stops` and
    `black`, see light.py; `kind` is the clip's colour), then the looks with its own `warmth` and `blacks`,
    then film's own effects. For a shot that can't be played yet; `playing` is for one that is."""
    return film.picture(Image.fromarray(recolour(np.asarray(im.convert("RGB")), kind, grade, stops, black, warmth, held, blacks)),
                        grade)


def playing(clip_colour: str, grade: Grade, stops: float = 0.0, black: float = 0.0, warmth: float = 0.0, hold=None,
            blacks: float = 0.0, start: float = 0.0):
    """What does the same to every picture of a shot while it plays: a function of its dots and the moment in its clip
    (seconds). `hold`: how its exposure is held steady (light.Hold), from its `start` on. None: nothing is changed."""
    if grade == Grade() and abs(stops) < 0.01 and black < 1e-4 and abs(warmth) < 1e-4 and abs(blacks) < 1e-4 and hold is None:
        return None

    def put(rgb: np.ndarray, t: float) -> np.ndarray:
        more = float(hold.at(t - start)) if hold is not None else 0.0
        out = recolour(rgb, clip_colour, grade, stops + more, black, warmth, hold is not None, blacks)
        return film.quick(out, grade, seed=round(t * 1000) & 0xFFFF)
    return put
