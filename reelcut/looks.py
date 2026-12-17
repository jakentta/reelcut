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
- Where a change would push a colour past what the screen can show, it is eased in towards the
  edge. Colours that were already there stay as they are, so no look at all changes nothing.

HDR
---
A look is always defined on normal colour. For an HDR (HLG) video the same *change* is carried
over: every HLG colour is converted to normal colour (colour.py), given the look there, and the
difference that made (in Oklab, in proportion to the HDR picture's own lightness) is added to the
HDR colour. So the HDR video gets the look the Preview shows, highlights above white keep their
room, and .cube files, which are made for normal colour, work in HDR too.

Either way the result is one 3D look-up table, applied by ffmpeg (lut3d) in 16-bit colour.

Brightness is the exception: it is added to every shot's own correction and done by light.py on
the original light, where highlights that normal colour has already eased in can still be kept.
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
from PIL import Image, ImageFilter

from . import colour, light, paths

VERSION = 1
SIZE = 65
PREVIEW_SIZE = 33                # the Preview's table: quicker to make, a hair less exact
KEEP_DAYS = 3                    # a table not used for this long is cleared (a full one is 7 MB)
OWN = "own"                      # the look is the user's own .cube file
EXPOSURE_MOST = 1.5              # the brightness slider's reach, in stops

NAMES = {"none": "None (as filmed)", "natural": "Natural", "warm": "Warm", "vivid": "Vivid",
         "cinematic": "Cinematic", "muted": "Muted film"}
ABOUT = {
    "none": "",
    "natural": "A touch more contrast and colour.",
    "warm": "Golden light, as late in the day.",
    "vivid": "Strong contrast and colour; already vivid colours are held back.",
    "cinematic": "Deeper contrast, calmer colour, cool shadows and warm highlights.",
    "muted": "Soft and faded: lifted blacks, gentle whites, less colour.",
}


@dataclass(frozen=True)
class Grade:
    """What was chosen for the whole video. The sliders run from -1 to 1; 0 changes nothing."""
    look: str = "none"           # a key of NAMES, or OWN
    strength: float = 1.0        # of the look: 0 (nothing) to 1 (all of it)
    lut: str = ""                # OWN: the file's name in Reelcut's looks folder (see add_cube)
    lut_name: str = ""           # ... and what it was called where it came from
    exposure: float = 0.0        # brightness of the whole video, in stops (done by light.py)
    contrast: float = 0.0
    saturation: float = 0.0
    warmth: float = 0.0
    tint: float = 0.0            # below 0 greener, above 0 more magenta

    @property
    def sliders(self) -> bool:
        return any(abs(v) > 1e-4 for v in (self.contrast, self.saturation, self.warmth, self.tint))

    @property
    def has_look(self) -> bool:
        return self.strength > 1e-4 and (self.look in LOOKS or (self.look == OWN and bool(self.lut)))

    @property
    def neutral(self) -> bool:
        """True when no colours change (the brightness may: that is light.py's)."""
        return not self.sliders and not self.has_look

    @property
    def name(self) -> str:
        if self.look == OWN:
            return self.lut_name or "Your own .cube file"
        return NAMES.get(self.look, NAMES["none"])

    def to_dict(self) -> dict:
        """Only what was changed."""
        base = Grade()
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()
                if v != getattr(base, k)}

    @classmethod
    def from_dict(cls, d) -> "Grade":
        if not isinstance(d, dict):
            return cls()
        out = {}
        for f in fields(cls):
            if f.name not in d:
                continue
            v = d[f.name]
            try:
                if isinstance(f.default, str):
                    out[f.name] = str(v)
                else:
                    lo, hi = {"strength": (0, 1), "exposure": (-EXPOSURE_MOST, EXPOSURE_MOST)}.get(f.name, (-1, 1))
                    out[f.name] = min(hi, max(lo, float(v)))
            except (TypeError, ValueError):
                continue
        g = cls(**out)
        if g.look not in NAMES and g.look != OWN:
            return cls(**{**out, "look": "none"})
        return g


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
    """What a look (or the sliders) does. Contrast, saturation, warmth and tint as the sliders."""
    contrast: float = 0.0
    saturation: float = 0.0
    warmth: float = 0.0
    tint: float = 0.0
    shadows: tuple[float, float] = (0.0, 0.0)      # tint of the shadows: Oklab a (red-green), b (yellow-blue)
    highlights: tuple[float, float] = (0.0, 0.0)   # ... and of the highlights
    fade: float = 0.0                              # black lifted to this lightness
    soft: float = 0.0                              # white lowered by this much


LOOKS = {
    "natural": Recipe(contrast=0.22, saturation=0.18),
    "warm": Recipe(contrast=0.14, saturation=0.12, warmth=0.55, highlights=(0.004, 0.012)),
    "vivid": Recipe(contrast=0.42, saturation=0.60),
    "cinematic": Recipe(contrast=0.50, saturation=-0.18, shadows=(-0.016, -0.020), highlights=(0.010, 0.022),
                        soft=0.02),
    "muted": Recipe(contrast=-0.12, saturation=-0.34, warmth=0.12, fade=0.09, soft=0.045,
                    shadows=(-0.004, -0.008), highlights=(0.004, 0.010)),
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


def _adjust(v, r: Recipe):
    """A recipe on normal colour (0-1, last axis = R, G, B), before the result is fitted back into
    what the screen can show."""
    light = _decode(v)
    if abs(r.warmth) > 1e-6 or abs(r.tint) > 1e-6:
        light = light @ _white_matrix(round(r.warmth, 4), round(r.tint, 4)).T
    lab = _lab(light)
    L, ab = lab[..., 0], lab[..., 1:]
    new = _contrast(L, r.contrast)
    ab = ab * (new / np.maximum(L, 1e-6))[..., None]
    if r.saturation:
        if r.saturation > 0:
            C = np.hypot(ab[..., 0], ab[..., 1])
            # Colours already near the edge of what the screen can show have nowhere to go: pushed on,
            # one channel stops at zero before the other and the hue turns (red posts went crimson).
            s = _encode(light)
            top = np.maximum(s.max(-1), 1e-6)
            room = np.clip((EDGE - (top - s.min(-1)) / top) / (EDGE - EDGE_FROM), 0, 1)
            room = room * room * (3 - 2 * room)
            gain = 1 + COLOUR_MOST * r.saturation * (0.2 + 0.8 * np.exp(-(C / VIVID) ** 2)) * room
        else:
            gain = np.full(L.shape, 1 + r.saturation)
        ab = ab * gain[..., None]
    x = np.clip(new, 0, 1)
    if r.soft:
        new = new - r.soft * x ** 3
    if r.fade:
        new = new + r.fade * (1 - x) ** 2
    # Shadows' tint is strongest at a quarter of the way up, highlights' at three quarters; pure
    # black and white stay clean.
    dark, bright = 9.5 * x * (1 - x) ** 3, 9.5 * x ** 3 * (1 - x)
    ab = ab + dark[..., None] * np.array(r.shadows) + bright[..., None] * np.array(r.highlights)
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


def _recipe(v, r: Recipe):
    return v if r == Recipe() else _fit(_adjust(v, r), v)


def apply(v, grade: Grade, warmth: float = 0.0):
    """The look and the sliders on normal colour (0-1, last axis = R, G, B). `warmth`: one shot's
    own cooler (below 0) or warmer setting, on top."""
    v = np.asarray(v, dtype=np.float64)
    out = _recipe(v, Recipe(grade.contrast, grade.saturation, grade.warmth + warmth, grade.tint))
    if grade.has_look:
        base = out
        out = read_cube(looks_dir() / grade.lut)(base) if grade.look == OWN else _recipe(base, LOOKS[grade.look])
        out = base + grade.strength * (np.clip(out, 0, 1) - base)
    return out


# --- HDR --------------------------------------------------------------------------------------------
_FROM_709 = np.linalg.inv(colour._TO_709)


def _hlg_signal(scene):
    """Scene light (diffuse white 0.265) -> HLG signal, without a limit at the top."""
    x = np.maximum(scene, 0)
    return np.where(x <= 1 / 12, np.sqrt(3 * x),
                    colour._A * np.log(np.maximum(12 * x - colour._B, 1e-12)) + colour._C) - np.sqrt(3 * np.maximum(-scene, 0))


def apply_hlg(rgb, grade: Grade, warmth: float = 0.0):
    """The same look on an HLG picture (BT.2020, full range 0-1), which stays HLG."""
    rgb = np.asarray(rgb, dtype=np.float64)
    e = colour.hlg_scene(rgb)
    ys = np.maximum(e @ colour._LUM_2020, 1e-12)
    white = colour.WHITE_SCENE ** colour.GAMMA
    shown = (e * (ys ** (colour.GAMMA - 1))[..., None] / white) @ colour._TO_709.T     # diffuse white = 1
    normal = colour.hlg_to_normal(rgb)
    was, now = _lab(_decode(normal)), _lab(_decode(apply(normal, grade, warmth)))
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
def table(grade: Grade, warmth: float = 0.0, hdr: bool = False, size: int = SIZE) -> np.ndarray:
    g = np.linspace(0, 1, size)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)
    return (apply_hlg if hdr else apply)(grid, grade, warmth)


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


def lut_file(folder: Path, grade: Grade, warmth: float = 0.0, hdr: bool = False, size: int = SIZE) -> str | None:
    """The table in `folder` (written the first time), as the bare file name ffmpeg is given.
    None when the colours don't change."""
    if grade.neutral and abs(warmth) < 1e-4:
        return None
    used = [grade.contrast, grade.saturation, grade.warmth + warmth, grade.tint]
    if grade.has_look:
        used += [grade.look, grade.lut if grade.look == OWN else "", grade.strength]
    made = f"{VERSION}|{colour.VERSION if hdr else ''}|{size}|" + "|".join(
        f"{x:.4f}" if isinstance(x, float) else str(x) for x in used)
    name = f"look-{'hlg' if hdr else 'normal'}-{hashlib.sha1(made.encode()).hexdigest()[:12]}.cube"
    if (folder / name).exists():
        os.utime(folder / name)
    else:
        write_cube(folder / name, table(grade, warmth, hdr, size))
        _tidy(folder)
    return name


# --- a picture for the window ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=24)
def _small_table(grade: Grade, warmth: float):
    """A smaller table, quick enough to follow a slider."""
    n = 25
    return ImageFilter.Color3DLUT(n, table(grade, warmth, size=n).transpose(2, 1, 0, 3).astype(np.float32).ravel())


def picture(im: Image.Image, kind: str, grade: Grade, stops: float = 0.0, black: float = 0.0,
            warmth: float = 0.0, held: bool = False) -> Image.Image:
    """A still in normal colour as it will look in the video: the shot's brightness (`stops` and
    `black`, see light.py; `kind` is the clip's colour), then the look. For the window's
    before/after picture."""
    stops += grade.exposure
    if abs(stops) >= 0.01 or black >= 1e-4:
        if kind in ("hlg", "normal"):
            curve = light.preview_curve(np.arange(256) / 255, kind, stops, black, held or grade.exposure > 0.01)
            im = im.point([int(v) for v in np.clip(np.round(curve * 255), 0, 255)] * 3)
    if not grade.neutral or abs(warmth) >= 1e-4:
        im = im.filter(_small_table(replace(grade, exposure=0.0), round(warmth, 3)))
    return im
