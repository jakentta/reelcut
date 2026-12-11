"""Draws Reelcut's icon, reelcut/reelcut.ico: a canola-yellow strip of film with a cut through it,
on the window's dark grey. Drawn large and scaled down for each size Windows asks for.

    python tools/make_icon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
YELLOW, DARK, EDGE = (242, 193, 46, 255), (29, 31, 34, 255), (58, 62, 68, 255)
N = 1024


def draw() -> Image.Image:
    im = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((24, 24, N - 24, N - 24), radius=210, fill=DARK, outline=EDGE, width=14)
    top, bottom = 312, 712
    # The strip, in two pieces either side of a slanted cut.
    gap, lean = 70, 110                         # width of the cut, and how far it slants
    mid = N / 2
    left = [(112, top), (mid - gap / 2 + lean / 2, top), (mid - gap / 2 - lean / 2, bottom), (112, bottom)]
    right = [(mid + gap / 2 + lean / 2, top), (N - 112, top), (N - 112, bottom), (mid + gap / 2 - lean / 2, bottom)]
    d.polygon(left, fill=YELLOW)
    d.polygon(right, fill=YELLOW)
    # Sprocket holes along both edges, then the cut cleared again so it stays clean.
    for x in range(150, N - 150 + 1, 104):
        for y in (top + 34, bottom - 34 - 52):
            centre = [mid + lean / 2 - lean * (yy - top) / (bottom - top) for yy in (y, y + 52)]
            if min(centre) - gap / 2 - 24 < x + 56 and x < max(centre) + gap / 2 + 24:
                continue                    # a hole the cut would slice through
            d.rounded_rectangle((x, y, x + 56, y + 52), radius=12, fill=DARK)
    cut = [(mid - gap / 2 + lean / 2, top - 2), (mid + gap / 2 + lean / 2, top - 2),
           (mid + gap / 2 - lean / 2, bottom + 2), (mid - gap / 2 - lean / 2, bottom + 2)]
    d.polygon(cut, fill=DARK)
    return im


def main() -> None:
    big = draw()
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    out = ROOT / "reelcut" / "reelcut.ico"
    big.resize((256, 256), Image.LANCZOS).save(out, sizes=[(s, s) for s in sizes])
    print("Written", out)


if __name__ == "__main__":
    main()
