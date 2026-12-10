"""Title text at the start of the video and a line of text at the end (brief 7.7).

Simple on purpose: one font, centred, white with a soft shadow so it reads on a bright sky or a
yellow field, fading in and out. Each text is drawn once as a picture (with Pillow) and laid over
the video by ffmpeg, which is quicker than drawing it on every frame and lets the shadow be soft.

In an HDR video the text is diffuse white (75 % of the HLG signal, about 200 nits) rather than the
brightest the screen can show, which would glare.

The fonts are Windows' own Segoe UI (semibold for the title, regular for the smaller line);
nothing is bundled. Elsewhere Pillow's own font stands in.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FADE = 0.8          # seconds the text takes to fade in and out
TITLE_FROM = 0.6    # the title comes in this long after the start ...
TITLE_TO = 4.6      # ... and is gone by here
END_FOR = 5.0       # the end text comes in this long before the end, and fades out with the video

BIG = 0.08          # the title's letters, as a share of the video's shorter side
SMALL = 0.04        # the smaller line under it
END = 0.065         # the end text
MOST_WIDE = 0.88    # no line wider than this share of the video


@dataclass
class Titles:
    title: str = ""
    subtitle: str = ""      # a smaller line under the title (a place, a date)
    end: str = ""

    def __bool__(self) -> bool:
        return bool(self.title.strip() or self.subtitle.strip() or self.end.strip())

    def to_dict(self) -> dict:
        return {"title": self.title, "subtitle": self.subtitle, "end": self.end}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Titles":
        d = d or {}
        return cls(str(d.get("title") or ""), str(d.get("subtitle") or ""), str(d.get("end") or ""))


@dataclass
class Card:
    path: Path          # the picture of the text (transparent around it)
    width: int
    height: int
    start: float        # when it starts to fade in, seconds into the video
    end: float          # when it has faded out


@lru_cache(maxsize=None)
def _font(bold: bool, size: int):
    for name in (("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)       # Pillow finds Windows' fonts by name
        except OSError:
            continue
    return ImageFont.load_default(size)


def _fit(text: str, bold: bool, share: float, width: int, short: int) -> tuple[list[str], object]:
    """The text in one line, made smaller to fit the width; or, if it would get too small, in
    two lines broken at the space nearest the middle."""
    size = max(8, int(short * share))
    most = width * MOST_WIDE
    lines = [text]
    for attempt in range(2):
        f = _font(bold, size)
        widest = max(f.getlength(x) for x in lines)
        if widest <= most:
            return lines, f
        smaller = int(size * most / widest)
        if smaller >= size * 0.7 or attempt or " " not in text.strip():
            return lines, _font(bold, max(8, smaller))
        spaces = [i for i, ch in enumerate(text) if ch == " "]
        cut = min(spaces, key=lambda i: abs(i - len(text) / 2))
        lines = [text[:cut].strip(), text[cut + 1:].strip()]
    return lines, _font(bold, size)


def _picture(parts: list[tuple[list[str], object]], short: int, grey: int) -> Image.Image:
    rows = [(line, f) for lines, f in parts for line in lines]
    boxes = [f.getbbox(line) for line, f in rows]
    gap = int(short * 0.02)
    pad = int(short * 0.05)
    width = int(max(b[2] - b[0] for b in boxes)) + 2 * pad
    heights = [b[3] - b[1] for b in boxes]
    height = int(sum(heights) + gap * (len(rows) - 1)) + 2 * pad
    width += width % 2
    height += height % 2
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    y = pad
    for (line, f), b, h in zip(rows, boxes, heights):
        draw.text(((width - (b[2] - b[0])) / 2 - b[0], y - b[1]), line, font=f, fill=255)
        y += h + gap
    # A soft shadow: the letters blurred, a little below and to the right.
    shadow = mask.filter(ImageFilter.GaussianBlur(short * 0.012)).point(lambda v: int(v * 0.85))
    out = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dark = Image.new("RGBA", (width, height), (0, 0, 0, 255))
    dark.putalpha(shadow)
    off = max(1, int(short * 0.003))
    out.alpha_composite(dark, (off, off))
    light = Image.new("RGBA", (width, height), (grey, grey, grey, 255))
    light.putalpha(mask)
    out.alpha_composite(light)
    return out


def cards(t: Titles | None, width: int, height: int, length: float, hdr: bool, folder: Path) -> list[Card]:
    """Pictures of the title and the end text for a video of this size and length, saved in
    `folder` (kept, and reused when the same text is made again)."""
    if not t:
        return []
    short = min(width, height)
    grey = 191 if hdr else 255                   # HLG: 0.75 of the signal is diffuse white
    out = []
    folder.mkdir(parents=True, exist_ok=True)

    def card(parts, start, end):
        key = repr(([(lines, f.size if hasattr(f, "size") else 0) for lines, f in parts], width, height, grey))
        path = folder / f"text-{hashlib.sha1(key.encode()).hexdigest()[:12]}.png"
        if not path.exists():
            _picture(parts, short, grey).save(path)
        w, h = Image.open(path).size
        out.append(Card(path, w, h, start, end))

    parts = []
    if t.title.strip():
        parts.append(_fit(t.title.strip(), True, BIG, width, short))
    if t.subtitle.strip():
        parts.append(_fit(t.subtitle.strip(), False, SMALL, width, short))
    if parts:
        card(parts, min(TITLE_FROM, length * 0.1), min(TITLE_TO, max(length * 0.45, 2 * FADE + 0.5)))
    if t.end.strip():
        card([_fit(t.end.strip(), True, END, width, short)], max(length - END_FOR, length * 0.55), length)
    return out
