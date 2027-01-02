"""Film's own imperfections: halation, glow and grain.

A digital picture is clean to the point of looking sterile. Film isn't, and its flaws are pleasant
ones. Three of them, each with its own slider (looks.Grade: halation, glow, grain):

- Halation: light that goes right through the film bounces back from its base and lights the film
  once more, mostly the layer for red. So bright things get a red-orange edge where they meet
  something dark: a lamp, the sun behind a tree, the glitter on water.
- Glow: a lens (or a mist filter in front of it) spreads a little of every bright thing over what is
  around it, in the light's own colour.
- Grain: the silver grains and dye clouds the picture is made of, different in every frame. Clearest
  in the mid-tones, gone in pure black and white.

How it is done
--------------
It is one layer added to the finished picture, after all the shots are joined and before the titles,
which stay clean. The layer is made on a small copy (720 pixels high) and then enlarged: light spread
this softly has no fine detail to lose, and in 4K it would take many times longer.

- The bright parts are found by their brightness, on a curve that counts the very brightest most.
- Halation is what a narrow blur spreads *beyond* the bright parts (the blur less the parts
  themselves), so a bright sky doesn't turn orange, only what is dark next to it does. Small lights
  spread little, yet they are where one looks for it: a curve raises them.
- Glow is the bright parts in their own colours, blurred widely.
- Both are weakened where the picture is bright already, so they never push anything past white.
- Grain is noise, enlarged with the rest of the layer, so it is as coarse in a 4K video as in a 1080p
  one seen at the same size.

In an HDR (HLG) video the same is done on the HLG picture, where white sits lower (`HLG`).

`steps` writes it as ffmpeg filters for the video and the Preview; `picture` does the same to a still,
and `quick` to every picture of a shot while it plays in the window.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from PIL import Image

GRID = 720                       # the layer is made on a copy this high (the picture's shorter side)
NARROW, WIDE = 10.7, 45.0        # how far halation and glow reach: the blurs' sigma on that copy
TINT = (1.0, 0.34, 0.06)         # halation's red-orange, as the red, green and blue it adds
HALATION_MOST, GLOW_MOST = 2.2, 0.9      # what the sliders do at 1
SMALL_LIGHTS = 8.0               # how much more small lights halate than the blur alone would give them
GRAIN_MOST = 0.045               # grain at 1: its size (standard deviation) in the mid-tones, of black to white
USUAL = {"halation": 0.40, "glow": 0.30, "grain": 0.35}      # a pleasant amount of each, to start from
NOISE = 60                       # the strength ffmpeg's noise is made with, before it is brought down to size


@dataclass(frozen=True)
class Levels:
    """Where light counts as bright, in the picture's own signal (0-1)."""
    start: float                 # from here on it spreads a little
    full: float                  # ... and from here on fully
    scale: float                 # a step of light in normal colour is this much of the signal here
    matrix: str
    luma: tuple[float, float, float]


NORMAL = Levels(0.70, 1.00, 1.00, "bt709", (0.2126, 0.7152, 0.0722))
HLG = Levels(0.58, 0.90, 0.80, "bt2020", (0.2627, 0.6780, 0.0593))


def used(grade) -> bool:
    return any(v > 1e-3 for v in (grade.halation, grade.glow, grade.grain))


def _size(w: int, h: int) -> tuple[int, int]:
    """The copy's size: the picture's with its shorter side GRID (never larger than it is), in even numbers."""
    k = min(1.0, GRID / min(w, h))
    return max(2, 2 * round(w * k / 2)), max(2, 2 * round(h * k / 2))


def _grain_size(w: int, h: int, grade) -> float:
    """How strong the grain is on its grid. A picture smaller than the grid (the Preview) shows less
    of it, as a full-size video does when it is shown that small."""
    return GRAIN_MOST * grade.grain * min(1.0, min(w, h) / GRID)


# --- as ffmpeg filters --------------------------------------------------------------------------------
def steps(last: str, out: str, w: int, h: int, grade, hdr: bool = False) -> list[str]:
    """The filters that add the layer to the picture [last] (w x h; yuv420p, or yuv444p10le when `hdr`),
    giving [out] (yuv420p, or yuv420p10le).

    The copy stays in video colours (YUV, 12 bits: in 8 the soft light would show steps) from start to
    end, one plane a step where one is enough. Every trip to grey or RGB and back is a slow conversion:
    with seven of them the layer took 22 ms a 4K frame, like this about 8."""
    lv = HLG if hdr else NORMAL
    halation, glow, grain = (v > 1e-3 for v in (grade.halation, grade.glow, grade.grain))
    gw, gh = _size(w, h)
    k = min(gw, gh) / GRID
    y = "clip((val-256)/3504,0,1)"                                    # the brightness, 0-1
    bright = f"4095*pow(clip(({y}-{lv.start})/{lv.full - lv.start:.4f},0,1),2)"
    three = "mergeplanes=0x000000:yuv444p12le"                        # one plane as all three
    main = "format=yuv420p10le," if hdr else ""
    parts = [f"[{last}]{main}split[fm_in][fm_a]",
             f"[fm_a]scale={gw}:{gh}:flags=area:threads=0,format=yuv444p12le,split={1 + 2 * glow}[fm_y]" + "[fm_n][fm_c]" * glow,
             f"[fm_y]extractplanes=y,split={3 * halation + 2 * glow + grain}" + "[fm_b1][fm_b2][fm_d1]" * halation
             + "[fm_b3][fm_d2]" * glow + "[fm_m]" * grain]
    layers = []
    if halation:
        # Its strength at each place, one plane; the colour is put on at the end, as what it adds to Y, U and V.
        t = np.array(TINT) * HALATION_MOST * grade.halation * lv.scale / (1 - np.exp(-SMALL_LIGHTS / 2)) / 2
        ty = float(t @ np.array(lv.luma))
        tu, tv = (t[2] - ty) / (2 * (1 - lv.luma[2])), (t[0] - ty) / (2 * (1 - lv.luma[0]))
        parts += [f"[fm_b1]lut=c0='{bright}',gblur=sigma={NARROW * k:.3f}[fm_h1]", f"[fm_b2]lut=c0='{bright}'[fm_h2]",
                  f"[fm_h1][fm_h2]blend=all_mode=subtract,lut=c0='4095*(1-exp(-{SMALL_LIGHTS}*val/4095))'[fm_h3]",
                  f"[fm_d1]lut=c0='4095*pow(1-{y},2)'[fm_h4]",
                  f"[fm_h3][fm_h4]blend=all_mode=multiply,{three},lutyuv=y='2048+val*{ty * 3504 / 4095:.5f}'"
                  f":u='2048+val*{tu * 3584 / 4095:.5f}':v='2048+val*{tv * 3584 / 4095:.5f}'[fm_halation]"]
        layers.append("fm_halation")
    if glow:
        # The bright parts let through onto black, blurred, and let through once more where it is dark.
        parts += ["[fm_n]lutyuv=y=256:u=2048:v=2048,split[fm_n1][fm_n2]", f"[fm_b3]lut=c0='{bright}',{three}[fm_g1]",
                  f"[fm_n1][fm_c][fm_g1]maskedmerge,gblur=sigma={WIDE * k:.3f}[fm_g2]",
                  f"[fm_d2]lut=c0='4095*{GLOW_MOST * grade.glow * lv.scale:.5f}*(1-{y})',{three}[fm_g3]",
                  "[fm_n2][fm_g2][fm_g3]maskedmerge,lutyuv=y='val+1792':u=val:v=val[fm_glow]"]
        layers.append("fm_glow")
    if grain:
        # Noise on flat grey (8 bits: ffmpeg's noise knows no more), let through where the picture is
        # neither black nor white.
        size = _grain_size(w, h, grade) * 219 / 255 / (NOISE / 3 ** 0.5 / 255)
        parts += [f"[fm_m]lut=c0='4095*{size:.5f}*pow(clip(4*{y}*(1-{y}),0,1),0.75)',{three},split[fm_r1][fm_r2]",
                  "[fm_r2]lutyuv=y=2048:u=2048:v=2048,split[fm_r3][fm_r4]",
                  f"[fm_r4]scale=threads=0,format=yuv444p,noise=c0s={NOISE}:c0f=t,scale=threads=0,format=yuv444p12le[fm_r5]",
                  "[fm_r3][fm_r5][fm_r1]maskedmerge[fm_grain]"]
        layers.append("fm_grain")
    while len(layers) > 1:
        a, b = layers.pop(0), layers.pop(0)
        parts.append(f"[{a}][{b}]blend=all_mode=grainmerge[{a}{len(layers)}]")
        layers.insert(0, f"{a}{len(layers)}")
    parts += [f"[{layers[0]}]scale={w}:{h}:flags=bicubic:threads=0,format={'yuv420p10le' if hdr else 'yuv420p'}[fm_layer]",
              f"[fm_in][fm_layer]blend=all_mode=grainmerge[{out}]"]
    return parts


# --- the same on a still --------------------------------------------------------------------------------
def light_layer(rgb: np.ndarray, grade, lv: Levels = NORMAL) -> np.ndarray:
    """What halation and glow add to a picture (0-1, last axis = R, G, B). Like the video's, it is worked
    out on a copy: in a field of flowers seen at full size, every one would count as a bright light."""
    import cv2
    h, w = rgb.shape[:2]
    if min(h, w) > GRID:
        layer = light_layer(cv2.resize(rgb, _size(w, h), interpolation=cv2.INTER_AREA), grade, lv)
        return cv2.resize(layer, (w, h), interpolation=cv2.INTER_CUBIC)
    k = min(h, w) / GRID
    y = rgb @ np.array(lv.luma, dtype=rgb.dtype)
    dark = (1 - y)[..., None]
    bright = np.clip((y - lv.start) / (lv.full - lv.start), 0, 1) ** 2

    def blur(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma * k, borderType=cv2.BORDER_REPLICATE)

    out = np.zeros_like(rgb)
    if grade.halation > 1e-3:
        spread = np.maximum(blur(bright, NARROW) - bright, 0)
        spread = (1 - np.exp(-SMALL_LIGHTS * spread)) / (1 - np.exp(-SMALL_LIGHTS / 2)) / 2
        out += spread[..., None] * np.array(TINT, dtype=rgb.dtype) * dark * HALATION_MOST * grade.halation * lv.scale
    if grade.glow > 1e-3:
        out += blur(bright[..., None] * rgb, WIDE) * GLOW_MOST * grade.glow * lv.scale
    return out * dark


def grain_layer(y: np.ndarray, grade, seed: int = 1) -> np.ndarray:
    """What the grain adds to the brightness `y` (0-1)."""
    import cv2
    h, w = y.shape
    gw, gh = _size(w, h)
    noise = np.random.default_rng(seed).normal(0, 1, (gh, gw)).astype(np.float32)
    if (gw, gh) != (w, h):
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return noise * np.clip(4 * y * (1 - y), 0, 1) ** 0.75 * _grain_size(w, h, grade)


def apply(rgb: np.ndarray, grade, lv: Levels = NORMAL, seed: int = 1) -> np.ndarray:
    """The effects on a picture (0-1, last axis = R, G, B)."""
    rgb = np.asarray(rgb, dtype=np.float32)
    out = rgb + light_layer(rgb, grade, lv)
    if grade.grain > 1e-3:
        out = out + grain_layer(rgb @ np.array(lv.luma, dtype=np.float32), grade, seed)[..., None]
    return np.clip(out, 0, 1)


@functools.lru_cache(maxsize=4)
def _noise(w: int, h: int) -> np.ndarray:
    """Noise for a picture this large, and a little more: another part of it is taken for every picture."""
    return np.random.default_rng(1).normal(0, 1, (h + 64, w + 64)).astype(np.float32)


def quick(rgb: np.ndarray, grade, seed: int = 1) -> np.ndarray:
    """`apply` for a small picture (0-255), fast enough for every picture of a shot while it plays. What is soft is worked
    out on a smaller copy, and what depends on the brightness alone is looked up. (Taken the exact way, all three took
    140 ms a picture.)"""
    import cv2
    if not used(grade):
        return rgb
    h, w = rgb.shape[:2]
    k, lv, x = min(h, w) / GRID, NORMAL, np.arange(256, dtype=np.float32) / 255
    y = cv2.transform(rgb, np.array([lv.luma], dtype=np.float32))
    bright = np.clip((x - lv.start) / (lv.full - lv.start), 0, 1) ** 2

    def soft(a, less: int, sigma: float):
        a = cv2.resize(a, (max(2, w // less), max(2, h // less)), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(a, (0, 0), sigma * k / less, borderType=cv2.BORDER_REPLICATE), (w, h),
                          interpolation=cv2.INTER_LINEAR)

    layer = None
    if grade.glow > 1e-3:
        few = rgb[::2, ::2]
        lit = cv2.LUT(y[::2, ::2], bright * 255 * GLOW_MOST * grade.glow * lv.scale / 255)
        layer = cv2.multiply(soft(cv2.multiply(few, cv2.merge([lit] * 3), dtype=cv2.CV_32F), 8, WIDE),
                             cv2.merge([cv2.LUT(y, 1 - x)] * 3))
    flat = None                                                 # what is the same for red, green and blue
    if grade.grain > 1e-3:
        at = np.random.default_rng(seed).integers(0, 64, 2)
        flat = cv2.multiply(_noise(w, h)[at[0]:at[0] + h, at[1]:at[1] + w],
                            cv2.LUT(y, 255 * _grain_size(w, h, grade) * np.clip(4 * x * (1 - x), 0, 1) ** 0.75))
    if grade.halation > 1e-3:
        b = cv2.LUT(y, bright)
        spread = cv2.exp(cv2.multiply(cv2.max(cv2.subtract(soft(b, 4, NARROW), b), 0), -SMALL_LIGHTS))
        most = 255 * HALATION_MOST * grade.halation * lv.scale / (1 - np.exp(-SMALL_LIGHTS / 2)) / 2
        red = cv2.multiply(cv2.subtract(1.0, spread), cv2.LUT(y, (1 - x) ** 2 * np.float32(most)))
        part = cv2.merge([red if t == 1 else cv2.multiply(red, t) for t in TINT])
        layer = part if layer is None else cv2.add(layer, part)
    if flat is not None:
        flat = cv2.merge([flat] * 3)
        layer = flat if layer is None else cv2.add(layer, flat)
    return cv2.add(rgb, layer, dtype=cv2.CV_8U)


def picture(im: Image.Image, grade) -> Image.Image:
    """A still in normal colour as it will look in the video."""
    if not used(grade):
        return im
    return Image.fromarray((apply(np.asarray(im.convert("RGB")) / np.float32(255), grade) * 255 + 0.5).astype(np.uint8))
