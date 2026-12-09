"""Contact sheets: the picks, and an overview of every clip with its score line."""
from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .picker import ClipResult, Moment

BG = (24, 24, 27)
PANEL = (39, 39, 44)
TEXT = (236, 236, 240)
DIM = (160, 160, 170)
GOOD = (96, 200, 120)
BAD = (235, 110, 90)
ACCENT = (250, 204, 21)


def _font(size: int, bold: bool = False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _thumb(path: Path, w: int, h: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im.thumbnail((w, h), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return canvas


def picks_sheet(moments: list[Moment], out: Path, title: str, chosen: set[int] | None = None) -> None:
    cols, tw, th = 3, 640, 360
    small = (tw - 8) // 3
    sh = round(small * 9 / 16)
    tile_h = th + 6 + sh + 150
    rows = max(1, (len(moments) + cols - 1) // cols)
    W, H = cols * (tw + 24) + 24, 90 + rows * (tile_h + 24)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f_big, f, f_small = _font(22, True), _font(19), _font(16)
    size = 30
    while size > 14 and d.textlength(title, font=_font(size, True)) > W - 48:
        size -= 1
    d.text((24, 24), title, fill=TEXT, font=_font(size, True))
    for n, m in enumerate(moments):
        x = 24 + (n % cols) * (tw + 24)
        y = 90 + (n // cols) * (tile_h + 24)
        d.rectangle((x - 6, y - 6, x + tw + 6, y + tile_h), fill=PANEL)
        img.paste(_thumb(m.best_still, tw, th), (x, y))
        for k, p in enumerate(m.stills):
            img.paste(_thumb(p, small, sh), (x + k * (small + 4), y + th + 6))
        ty = y + th + 6 + sh + 8
        left_out = m.repeat_of is not None or (chosen is not None and id(m) not in chosen)
        colour = DIM if left_out else ACCENT
        d.text((x, ty), f"{n + 1}.  {m.score:.1f}", fill=colour, font=f_big)
        d.text((x + 90, ty + 3), f"{m.clip.path.stem}   {mmss(m.start)} – {mmss(m.end)}  ({m.length:.1f} s)",
               fill=TEXT, font=f)
        lines = textwrap.wrap(m.description or "(no description)", 62)[:2]
        for k, line in enumerate(lines):
            d.text((x, ty + 34 + k * 24), line, fill=TEXT, font=f)
        extra = []
        if m.repeat_of is not None:
            extra.append(f"LEFT OUT: same as {m.repeat_of.clip.path.stem} {mmss(m.repeat_of.start)}")
        elif chosen is not None and id(m) not in chosen:
            extra.append("LEFT OUT: does not fit the target length")
        if m.problems:
            extra.append("AI: " + ", ".join(m.problems))
        if m.notes:
            extra.append("Checks: " + ", ".join(m.notes))
        for k, line in enumerate(textwrap.wrap("   ".join(extra), 75)[:3]):
            d.text((x, ty + 86 + k * 20), line, fill=BAD if line.startswith("LEFT") else DIM, font=f_small)
    img.save(out, quality=88)


def overview_sheet(results: list[ClipResult], stills_for, out: Path, title: str) -> None:
    """One row per clip: stills across the whole clip, the score line, and the picked stretches."""
    label_w, strip_n, tw = 330, 14, 140
    th = round(tw * 9 / 16)
    graph_h = 70
    row_h = th + graph_h + 26
    W = label_w + strip_n * tw + 24
    H = 90 + len(results) * row_h + 20
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f_title, f_b, f, f_small = _font(30, True), _font(18, True), _font(16), _font(13)
    d.text((24, 24), title, fill=TEXT, font=f_title)
    for r, res in enumerate(results):
        y = 90 + r * row_h
        c = res.clip
        d.rectangle((12, y - 4, W - 12, y + row_h - 10), fill=PANEL)
        d.text((24, y), c.path.stem, fill=TEXT, font=f_b)
        d.text((24, y + 26), f"{c.recorded:%H:%M:%S}   {mmss(c.duration)}", fill=DIM, font=f)
        d.text((24, y + 48), c.describe().split(", ", 2)[2] if c.describe().count(", ") >= 2 else "", fill=DIM, font=f_small)
        if res.skipped:
            for k, line in enumerate(textwrap.wrap("Left out: " + res.skipped, 36)[:3]):
                d.text((24, y + 72 + k * 18), line, fill=BAD, font=f_small)
        else:
            d.text((24, y + 72), f"{len(res.moments)} moment" + ("s" if len(res.moments) != 1 else ""),
                   fill=GOOD, font=f_small)
        stills = stills_for(c)
        x0 = label_w
        span = strip_n * tw
        for k in range(strip_n):
            t = (k + 0.5) * c.duration / strip_n
            img.paste(_thumb(stills.files[stills.nearest(t)], tw - 2, th), (x0 + k * tw, y))
        gy = y + th + 4
        d.rectangle((x0, gy, x0 + span, gy + graph_h), fill=(30, 30, 34))
        def px(t):
            return x0 + t / max(c.duration, 0.1) * span
        for m in res.moments:
            d.rectangle((px(m.start), gy, px(m.end), gy + graph_h),
                        fill=(60, 90, 60) if m.repeat_of is None else (80, 70, 50))
        for g in res.groups:
            v = g.verdict
            if v and v.interest <= 1 and v.problems:
                d.rectangle((px(g.start), gy + graph_h - 5, px(g.end), gy + graph_h), fill=BAD)
        for level in (5, 10):
            yy = gy + graph_h - level / 10 * (graph_h - 6)
            d.line((x0, yy, x0 + span, yy), fill=(55, 55, 62))
        pts = [(px(t), gy + graph_h - s / 10 * (graph_h - 6)) for t, s in zip(res.times, res.scores)]
        if len(pts) > 1:
            d.line(pts, fill=ACCENT, width=2)
        for sec in range(0, int(c.duration) + 1, 10):
            d.text((px(sec) + 2, gy + 1), f"{sec}s" if sec % 30 == 0 else "", fill=DIM, font=f_small)
    img.save(out, quality=88)
