"""The video's shape: wide (16:9, like the clips), tall (9:16, for phones) or square (1:1).

A tall or square video is cut from the wide picture: a window the height of the frame, as wide as
the shape needs. It sits in the middle unless it is moved for a shot (0 = the left edge of the
picture, 1 = the right edge). Footage of another shape (a tall phone clip in a wide video, say)
is cut the other way, with the window moving up and down.

From 4K clips a tall window is 1215 pixels wide, so a tall video is sharpest at 1080 x 1920;
"4K" tall (2160 x 3840) only enlarges it. A square window from 4K is exactly 2160 x 2160.
"""
from __future__ import annotations

SHAPES = {"wide": (16, 9), "tall": (9, 16), "square": (1, 1)}
NAMES = {"wide": "Wide (16:9)", "tall": "Tall (9:16), for phones", "square": "Square (1:1)"}


def size(shape: str, big: bool) -> tuple[int, int]:
    """The video's width and height: "big" is 4K, otherwise 1080p."""
    long, short = (3840, 2160) if big else (1920, 1080)
    if shape == "tall":
        return short, long
    if shape == "square":
        return short, short
    return long, short


def of(width: int, height: int) -> str:
    """The shape of a video of this size."""
    if width > height:
        return "wide"
    return "tall" if width < height else "square"


def preview_size(shape: str, width: int = 960, height: int = 540) -> tuple[int, int]:
    """The Preview's size: the window of that shape in the 960 x 540 preview copies, unenlarged."""
    a, b = SHAPES.get(shape, SHAPES["wide"])
    if width * b >= height * a:
        return max(2, round(height * a / b / 2) * 2), height
    return width, max(2, round(width * b / a / 2) * 2)


def window(w: int, h: int, out_w: int, out_h: int, at: float = 0.5) -> tuple[int, int, int, int]:
    """The part of a w x h picture that fills an out_w x out_h video: (width, height, x, y).
    `at` places it across the picture (0 = left or top, 1 = right or bottom). Whole, even pixels,
    as the colour in the frames is stored for pairs of pixels."""
    at = min(1.0, max(0.0, at))
    if w * out_h > h * out_w + out_h:              # the picture is wider: cut its sides
        cw = min(w, max(2, round(h * out_w / out_h / 2) * 2))
        return cw, h, int(round((w - cw) * at / 2)) * 2, 0
    if w * out_h < h * out_w - out_w:              # taller: cut the top and bottom
        ch = min(h, max(2, round(w * out_h / out_w / 2) * 2))
        return w, ch, 0, int(round((h - ch) * at / 2)) * 2
    return w, h, 0, 0


def cuts(w: int, h: int, out_w: int, out_h: int) -> str | None:
    """Which way the window can move for this footage: "x" (across), "y" (up and down) or None
    (the footage already has the video's shape)."""
    cw, ch, _, _ = window(w, h, out_w, out_h)
    if cw < w:
        return "x"
    if ch < h:
        return "y"
    return None
