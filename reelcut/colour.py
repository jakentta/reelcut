"""Turning HLG footage (the drone's HDR) into normal colour.

The plain conversion (ffmpeg's zscale, HLG straight to BT.709) puts HLG's diffuse white (75 % of
the signal) at the top of normal colour and cuts everything brighter off flat. In bright daylight
that is a lot: a canola field, a sunny road and most of the sky are above diffuse white, and in
the test clips 30-74 % of the pixels came out as flat, detail-less colour (neon yellow canola,
white sky). It also made the mid-tones about a fifth brighter than intended.

This conversion follows ITU-R BT.2408 (the broadcasters' guide to HLG), which recommends
converting display light and easing highlights in ("down-mapping"), not cutting them off:

1. The HLG signal becomes scene light (BT.2100), then display light with HLG's own system gamma
   (1.2), as an HLG screen shows it: diffuse white = 1.0, the brightest HLG can hold about 4.9.
2. Brightness is mapped so that grass (HLG 40 %) lands at 50 % of normal colour and diffuse white
   at 90 %, the figures BT.2408 gives, by one smooth power curve. Colour ratios are kept in light,
   so colours do not wash out or shift as they get darker or brighter.
3. The result is encoded for a normal screen (BT.1886, gamma 2.4).
4. Colours more vivid than normal colour can show (BT.709 holds less than HLG's BT.2020; such a
   colour would need negative light in one channel) are eased in, channel by channel: how far each
   channel sits below the brightest one (1 = at zero, more = below zero) is compressed smoothly
   from 0.8, so that the most vivid colours in the test footage (1.76) just reach zero. Ordinary
   colours are untouched. This is done after encoding, on purpose: done on light (moving vivid
   colours toward grey of the same brightness), it lifted the faint blue in yellow canola, which
   the screen's gamma magnifies, so every canola field turned mustard (blue 54 of 255 instead of
   about 20; the drone's own normal-colour mode gives 8-11).
5. Highlights: each channel is eased into the top from 78 % of the signal, the way film handles
   light, so bright crops and clouds keep their texture and the brightest colours turn gently
   toward white instead of being cut flat.

It is worked out once as a 3D look-up table of 65 points a side, which ffmpeg applies (lut3d,
tetrahedral). On the test clips the table is within 1 of 255 of the exact maths for 99 % of
pixels; where a colour crosses the edge of normal colour the maths bends sharply within one step
of the table, which the table rounds off (by up to 4.5 of 255 for the most vivid 0.1 %, 10 at
most), softening the edge a little further. The table only blends between neighbouring values, so this never adds a
step or a band.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

VERSION = 1
SIZE = 65
NAME = f"hlg-to-normal-v{VERSION}.cube"

# HLG (ITU-R BT.2100)
_A, _B, _C = 0.17883277, 0.28466892, 0.55991073
_LUM_2020 = np.array([0.2627, 0.6780, 0.0593])
_LUM_709 = np.array([0.2126, 0.7152, 0.0722])
_TO_709 = np.array([[1.6605, -0.5876, -0.0728],      # BT.2020 -> BT.709 primaries, in light
                    [-0.1246, 1.1329, -0.0083],
                    [-0.0182, -0.1006, 1.1187]])
GAMMA = 1.2                    # HLG system gamma (1000 cd/m2 screen)
WHITE_SCENE = 0.26496          # scene light of the 75 % signal: diffuse white

# Where things land in normal colour (signal, 0-1)
WHITE = 0.90                   # diffuse white (BT.2408: HLG 75 % -> about 90 % here)
GRASS = 0.50                   # grass, HLG 40 % (BT.2408's example)
KNEE = 0.78                    # highlights are eased into the top from here
REACH_FROM = 0.8               # vivid colours start easing in from here (see _ease_reach)
REACH_MOST = 1.8               # ... so that this lands on the edge (test footage: up to 1.76)


def hlg_scene(signal):
    """HLG signal (0-1) -> scene light (0-1, diffuse white 0.265): the BT.2100 inverse OETF."""
    v = np.clip(np.asarray(signal, dtype=np.float64), 0, 1)
    return np.where(v <= 0.5, v * v / 3, (np.exp((v - _C) / _A) + _B) / 12)


def _power() -> float:
    """The power of the brightness curve that puts grass and diffuse white where BT.2408 does."""
    grass = (hlg_scene(0.40) / WHITE_SCENE) ** GAMMA
    return float(np.log(GRASS / WHITE) / np.log(grass))


def _ease_reach(dist):
    """How far a channel sits below the brightest one (0 = as bright, 1 = at zero, more = it would
    need negative light), compressed smoothly from REACH_FROM so that REACH_MOST lands on 1 (the
    same curve as the film industry's ACES gamut compression)."""
    t, most, p = REACH_FROM, REACH_MOST, 1.2
    s = (most - t) / (((1 - t) / (most - t)) ** -p - 1) ** (1 / p)
    over = np.maximum(dist - t, 0)
    return np.where(dist <= t, dist, t + over / (1 + (over / s) ** p) ** (1 / p))


def hlg_to_normal(rgb):
    """HLG R'G'B' (BT.2020, full range 0-1, last axis = R, G, B) -> normal colour R'G'B' (BT.709,
    full range 0-1)."""
    e = hlg_scene(rgb)
    ys = np.maximum(e @ _LUM_2020, 1e-12)
    # Display light, as an HLG screen shows it (the OOTF), diffuse white = 1.0, in BT.709's
    # colours: a colour beyond them has a channel below zero.
    d = (e * (ys ** (GAMMA - 1))[..., None] / WHITE_SCENE ** GAMMA) @ _TO_709.T
    # Brightness: one power curve; colour ratios kept in light
    y = np.maximum(d @ _LUM_709, 1e-12)
    light = d * ((WHITE * y ** _power()) ** 2.4 / y)[..., None]
    # Encoded for the screen (negative light keeps its sign)
    v = np.sign(light) * np.abs(light) ** (1 / 2.4)
    # Vivid colours eased in, so that no channel goes below zero
    top = v.max(-1, keepdims=True)
    v = top - _ease_reach((top - v) / np.maximum(top, 1e-12)) * top
    # Highlights eased into the top, channel by channel
    out = np.where(v <= KNEE, v, 1 - (1 - KNEE) * np.exp(-(v - KNEE) / (1 - KNEE)))
    return np.clip(out, 0, 1)


def grey(signal):
    """What the conversion does to grey: HLG signal -> normal signal."""
    s = np.asarray(signal, dtype=np.float64)
    return hlg_to_normal(np.repeat(s[..., None], 3, -1))[..., 0]


def lut_file(folder: Path) -> str:
    """The 3D look-up table in `folder` (written the first time), as the bare file name ffmpeg is
    given (it runs in that folder)."""
    path = folder / NAME
    if not path.exists():
        g = np.linspace(0, 1, SIZE)
        table = hlg_to_normal(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1))
        rows = table.transpose(2, 1, 0, 3).reshape(-1, 3)        # .cube order: red changes fastest
        text = f"TITLE \"Reelcut HLG to normal colour v{VERSION}\"\nLUT_3D_SIZE {SIZE}\n" + \
            "\n".join(f"{r:.6f} {g_:.6f} {b:.6f}" for r, g_, b in rows) + "\n"
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.part")
        tmp.write_text(text)
        os.replace(tmp, path)
    return NAME


def hlg_filter(folder: Path, threads: bool = True) -> list[str]:
    """The ffmpeg steps from HLG video (BT.2020, video range) to normal colour as 10-bit 4:4:4
    (BT.709, video range). ffmpeg must run in `folder`. The frames are labelled as normal colour
    too: the table changes the colours but not the label, and frames still labelled HLG make an
    HLG-labelled file, which a player would show as HDR."""
    t = ":threads=0" if threads else ""
    return [f"scale=in_color_matrix=bt2020:in_range=tv:out_range=pc{t}", "format=gbrp16le",
            f"lut3d=file={lut_file(folder)}:interp=tetrahedral",
            f"scale=out_color_matrix=bt709:in_range=pc:out_range=tv{t}", "format=yuv444p10le",
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"]
