"""Subtitles: what is said in the video, from the text of words.py, as a file (.srt) and in the picture.

Only what can be heard is written: the words inside the shots, and none where the clips' own sound is off or
a shot plays too fast or too slowly for its sound to be used (see sound.py). The words go by the usual rules
for subtitles: two lines at most, no longer than can be read at a glance, and on screen long enough to read.

In the picture they are drawn like the title (titles.py), but there can be hundreds, so they don't each get an
input of their own: they are one stream of pictures, with an empty one wherever nothing is said.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from . import sound, titles

LINE = {"wide": 42, "square": 30, "tall": 30}     # letters on a line
LINES = 2
LONGEST = 7.0       # seconds one subtitle stays at most
SHORTEST = 1.0      # ... and at least, if there is room
STAYS = 0.4         # it stays this long after the last word, but not into the next shot
APART = 0.08        # between two of them, so that the eye sees the change
TOGETHER = 0.6      # two short ones this close can be shown as one

SIZE = 0.05         # the letters, as a share of the video's shorter side
FROM_EDGE = {"wide": 0.06, "square": 0.06, "tall": 0.2}   # above the bottom, as a share of the height (phones
                                                          # put buttons and text over the bottom of a tall video)


@dataclass(frozen=True)
class Cue:
    start: float            # seconds into the video
    end: float
    lines: tuple[str, ...]


def _shape(width: int, height: int) -> str:
    return "wide" if width > height * 1.1 else "tall" if height > width * 1.1 else "square"


def _letters(ws) -> int:
    return sum(len(w.text) + 1 for w in ws) - 1


def _break(texts: list[str]) -> int:
    """Where to divide some words in two: near the middle, and after a comma rather than within a phrase."""
    whole = len(" ".join(texts))

    def cost(i):
        a = len(" ".join(texts[:i]))
        return abs(a - whole / 2) - (whole * 0.15 if texts[i - 1][-1] in ",;:.?!…" else 0)
    return min(range(1, len(texts)), key=cost)


def _fits(texts: list[str], letters: int) -> bool:
    return len(_two(texts, letters)) == 1 or max(map(len, _two(texts, letters))) <= letters


def _two(texts: list[str], letters: int) -> tuple[str, ...]:
    """On one line if there is room, or else on two of about the same length."""
    one = " ".join(texts)
    if len(one) <= letters or len(texts) < 2:
        return (one,)
    i = _break(texts)
    if max(len(" ".join(texts[:i])), len(" ".join(texts[i:]))) > letters:     # (the comma was too far to one side)
        i = min(range(1, len(texts)), key=lambda i: max(len(" ".join(texts[:i])), len(" ".join(texts[i:]))))
    return " ".join(texts[:i]), " ".join(texts[i:])


def _parts(ws: list, letters: int) -> list[list]:
    """A sentence divided until each part fits on the screen and isn't there too long."""
    if len(ws) < 2 or (_fits([w.text for w in ws], letters) and ws[-1].end - ws[0].start <= LONGEST):
        return [ws]
    i = _break([w.text for w in ws])
    return _parts(ws[:i], letters) + _parts(ws[i:], letters)


def cues(shots, joins, known: dict, length: float, mode: str, width: int, height: int) -> list[Cue]:
    """The subtitles of a video of these shots (render.Shot). `known`: the lines of each clip by its key
    (words.Line), `mode`: which of the clips' sound is heard (sound.py)."""
    if mode not in ("speech", "all"):
        return []
    letters = LINE[_shape(width, height)]
    found = []                              # [start, end, words, the end of its shot]
    for s, p in zip(shots, sound.pieces(shots, joins)):
        if not p.heard:
            continue
        mine: list[list] = []
        until = min(length, p.at + p.length)
        for line in known.get(s.clip.key) or ():
            heard = list(line.heard(s.start, s.end))
            for ws in _parts(heard, letters) if heard else ():
                a = p.at + max(0.0, ws[0].start - s.start) / p.speed
                b = min(until, p.at + (ws[-1].end - s.start) / p.speed)
                last = mine[-1] if mine else None
                if (last and a - last[1] <= TOGETHER and min(b - a, last[1] - last[0]) < SHORTEST
                        and b - last[0] <= LONGEST and _letters(last[2] + ws) <= letters):
                    last[1], last[2] = b, last[2] + ws           # ("Yes." "I know.")
                else:
                    mine.append([a, b, ws, until])
        found += mine
    found.sort(key=lambda x: x[0])
    out = []
    for i, (a, b, ws, until) in enumerate(found):
        after = found[i + 1][0] - APART if i + 1 < len(found) else length
        end = min(after, max(min(b + STAYS, until), min(a + SHORTEST, length)))
        if end - a < 0.2:                   # two shots that speak at once in a dissolve
            end = min(length, a + 0.2)
        if out and out[-1].end > a:
            a = out[-1].end
        if end > a:
            out.append(Cue(round(a, 3), round(end, 3), _two([w.text for w in ws], letters)))
    return out


# --- as a file ---------------------------------------------------------------------------------
def _clock(t: float) -> str:
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def srt(found: list[Cue]) -> str:
    return "".join(f"{i}\n{_clock(c.start)} --> {_clock(c.end)}\n" + "\n".join(c.lines) + "\n\n"
                   for i, c in enumerate(found, 1))


def save(found: list[Cue], beside: Path) -> Path:
    """Saved next to a video under its name, so YouTube takes it and players find it. Never over another file."""
    path = beside.with_suffix(".srt")
    with open(path, "x", encoding="utf-8", newline="\r\n") as f:
        f.write(srt(found))
    return path


# --- in the picture ----------------------------------------------------------------------------
@dataclass
class Stream:
    list: Path              # what ffmpeg reads: the pictures and how long each is shown
    x: int
    y: int


def _draw(lines, width: int, height: int, size: int, room: int, grey: int) -> Image.Image:
    font = titles._font(True, size)
    widest = max(font.getlength(x) for x in lines)
    if widest > room:
        font = titles._font(True, max(8, int(size * room / widest)))
    mask, edge = Image.new("L", (width, height), 0), Image.new("L", (width, height), 0)
    row, line = int(size * 1.25), max(1, round(size * 0.05))
    y = height - size // 2 - row * len(lines)                 # one line sits where the lower of two does
    for text in lines:
        at = ((width - font.getlength(text)) / 2, y)
        ImageDraw.Draw(mask).text(at, text, font=font, fill=255)
        ImageDraw.Draw(edge).text(at, text, font=font, fill=255, stroke_width=line)
        y += row
    # A thin dark edge and a soft shadow: unlike a title, it has to be read on whatever is behind it.
    shadow = edge.filter(ImageFilter.GaussianBlur(size * 0.12)).point(lambda v: min(255, int(v * 1.1)))
    out = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    for alpha, colour in ((shadow, 0), (edge.point(lambda v: int(v * 0.8)), 0), (mask, grey)):
        layer = Image.new("RGBA", (width, height), (colour, colour, colour, 255))
        layer.putalpha(alpha)
        out.alpha_composite(layer)
    return out


def stream(found: list[Cue], width: int, height: int, hdr: bool, folder: Path) -> Stream | None:
    """The pictures of the subtitles for a video of this size, saved in `folder`."""
    if not found:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    size = max(8, int(min(width, height) * SIZE))
    w = int(width * 0.94) // 2 * 2
    h = math.ceil(size * (1.25 * LINES + 1)) // 2 * 2
    grey = 191 if hdr else 255              # (diffuse white, as for the title)
    Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(folder / "none.png")
    # Without a frame rate the times would be rounded to 1/25 of a second.
    text, t = "ffconcat version 1.0\n", 0.0

    def show(name, until):
        nonlocal text, t
        if until - t >= 0.001:
            text += f"file {name}\noption framerate 1000\nduration {until - t:.3f}\n"
            t = until
    for i, c in enumerate(found):
        _draw(c.lines, w, h, size, int(width * titles.MOST_WIDE), grey).save(folder / f"{i}.png", compress_level=1)
        show("none.png", c.start)
        show(f"{i}.png", c.end)
    show("none.png", t + 1.0)
    path = folder / "list.txt"
    path.write_text(text + "file none.png\noption framerate 1000\n", encoding="utf-8")
    y = height - h - int(height * FROM_EDGE[_shape(width, height)]) + size // 2
    return Stream(path, (width - w) // 2, y)
