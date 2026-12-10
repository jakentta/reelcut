"""Edit styles: how long the shots are and how they are joined (brief sections 7.1 to 7.3).

A preset (Calm, Balanced, Upbeat, Quick) fills in every setting; changing a setting by hand makes
the style "Custom". When several transitions are ticked they take turns between the shots, in an
order that is the same every time, so the Preview and the real video always match.

With music, the cuts land on the music (see beats.py and edit.py): on any beat, or on the first
beat of a bar, of every 2 bars or of every 4 bars, as the style says; and each transition lasts a
whole number of beats, so it finishes on the beat its cut is on.
"""
from __future__ import annotations

import functools
import random
from dataclasses import dataclass

# What the window offers: name, plural (for descriptions), and ffmpeg's xfade transitions.
# Two xfade names take turns (to the left, then to the right).
TRANSITIONS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "cut": ("Hard cut", "hard cuts", ()),
    "fade": ("Dissolve", "dissolves", ("fade",)),
    "fadeblack": ("Fade through black", "fades through black", ("fadeblack",)),
    "fadewhite": ("Fade through white", "fades through white", ("fadewhite",)),
    "blur": ("Blur dissolve", "blur dissolves", ("hblur",)),
    "wipe": ("Wipe", "wipes", ("wipeleft", "wiperight")),
    "smooth": ("Soft wipe", "soft wipes", ("smoothleft", "smoothright")),
    "slide": ("Push", "pushes", ("slideleft", "slideright")),
    "cover": ("Slide over", "slide-overs", ("coverleft", "coverright")),
    "zoom": ("Zoom", "zooms", ("zoomin",)),
    "circle": ("Circle", "circles", ("circleopen", "circleclose")),
    "pixelize": ("Pixelate", "pixelations", ("pixelize",)),
}
SHORTEST, LONGEST = 1.0, 30.0       # the shot lengths the window allows
CUT_ON = {"beat": "On any beat", "bar": "On the first beat of a bar", "2bars": "Every 2 bars",
          "4bars": "Every 4 bars"}
MIN_TRANSITION, MAX_TRANSITION = 0.2, 3.0


@dataclass(frozen=True)
class Join:
    """How two neighbouring shots are joined."""
    xfade: str | None               # ffmpeg's xfade transition; None = a hard cut
    duration: float                 # how long the two shots overlap (0 for a hard cut)


@dataclass(frozen=True)
class Style:
    shortest: float = 4.0           # seconds
    longest: float = 8.0
    transitions: tuple[tuple[str, int], ...] = (("cut", 1), ("fade", 1))   # (kind, how often)
    duration: float = 0.8           # transition length in seconds
    cut_on: str = "beat"            # with music: cuts on any "beat", or the first beat of a "bar",
                                    # of every "2bars" or "4bars"

    @property
    def lengths(self) -> tuple[float, float]:
        return self.shortest, self.longest

    def kinds(self) -> list[str]:
        return [k for k, _ in self.transitions]

    def overlap(self, beat: float | None = None) -> float:
        """The transition length actually used: none for hard cuts only, and at most half the
        shortest shot, so a shot's two transitions never meet. With music (`beat` = seconds per
        beat) it is a whole number of beats, as near the chosen length as that allows."""
        if not any(k != "cut" for k in self.kinds()):
            return 0.0
        most = self.shortest / 2
        if beat and beat > 0:
            n = max(1, int(round(self.duration / beat)))
            while n > 1 and n * beat > most + 1e-9:
                n -= 1
            if n * beat <= most + 1e-9:
                return round(n * beat, 3)
        return round(min(self.duration, most), 2)

    def joins(self, n_shots: int, beat: float | None = None) -> list[Join]:
        """The joins between `n_shots` shots, first to last."""
        return list(_joins(self, n_shots, round(beat, 4) if beat else None))

    def total_overlap(self, n_shots: int, beat: float | None = None) -> float:
        return sum(j.duration for j in _joins(self, n_shots, round(beat, 4) if beat else None))

    def to_dict(self) -> dict:
        return {"shortest": self.shortest, "longest": self.longest,
                "transitions": [list(t) for t in self.transitions], "duration": self.duration,
                "cut_on": self.cut_on}

    @staticmethod
    def from_dict(d: dict) -> "Style":
        """Raises ValueError for anything that isn't a style."""
        try:
            st = Style(float(d["shortest"]), float(d["longest"]),
                       tuple((str(k), int(w)) for k, w in d["transitions"]), float(d["duration"]),
                       str(d.get("cut_on", "beat")))
        except (KeyError, TypeError, ValueError) as ex:
            raise ValueError(f"not an edit style: {ex}") from None
        if not st.transitions or any(k not in TRANSITIONS or w < 1 for k, w in st.transitions):
            raise ValueError("not an edit style: unknown transitions")
        if st.cut_on not in CUT_ON:
            raise ValueError("not an edit style: unknown beat setting")
        return st


@functools.lru_cache(maxsize=64)
def _joins(style: Style, n: int, beat: float | None = None) -> tuple[Join, ...]:
    T = style.overlap(beat)
    pool = [(k, w) for k, w in style.transitions if k in TRANSITIONS and w > 0]
    if n < 2:
        return ()
    if not pool or T <= 0:
        return (Join(None, 0.0),) * (n - 1)
    rng = random.Random(20261209)       # the same turns every time
    others = [k for k, _ in pool if k != "cut"]
    turn: dict[str, int] = {}
    out, prev = [], None
    for _ in range(n - 1):
        options = pool
        if prev not in (None, "cut") and len(others) > 1:
            options = [p for p in pool if p[0] != prev]     # no transition twice in a row
        kind = rng.choices([k for k, _ in options], weights=[w for _, w in options])[0]
        prev = kind
        names = TRANSITIONS[kind][2]
        if not names:
            out.append(Join(None, 0.0))
            continue
        i = turn.get(kind, 0)
        turn[kind] = i + 1
        out.append(Join(names[i % len(names)], T))
    return tuple(out)


def _mix(**weights: int) -> tuple[tuple[str, int], ...]:
    """Transitions in the window's order, so equal mixes compare equal."""
    return tuple((k, weights[k]) for k in TRANSITIONS if k in weights)


# The presets, from the brief (section 7.1).
PRESETS: dict[str, Style] = {
    "calm": Style(6.0, 12.0, _mix(fade=1), 2.0, "bar"),
    "balanced": Style(4.0, 8.0, _mix(cut=1, fade=1), 0.8),
    "upbeat": Style(2.0, 4.0, _mix(cut=3, wipe=1, zoom=1), 0.4),
    "quick": Style(1.0, 2.5, _mix(cut=1), 0.3),
}
NAMES = {"calm": "Calm", "balanced": "Balanced", "upbeat": "Upbeat", "quick": "Quick", "custom": "Custom"}


def preset_of(style: Style) -> str:
    """Which preset this style is, or "custom"."""
    for key, p in PRESETS.items():
        if (p.lengths == style.lengths and dict(p.transitions) == dict(style.transitions)
                and (p.overlap() == 0 or abs(p.duration - style.duration) < 1e-6) and p.cut_on == style.cut_on):
            return key
    return "custom"


def with_ticks(style: Style, ticked: list[str]) -> Style:
    """The style with these transitions ticked: the ones kept keep how often they come up."""
    old = dict(style.transitions)
    mix = _mix(**{k: old.get(k, 1) for k in ticked}) or _mix(cut=1)
    return Style(style.shortest, style.longest, mix, style.duration, style.cut_on)


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _beat_words(style: Style) -> str:
    return {"bar": " · cuts on the bar", "2bars": " · cuts every 2 bars",
            "4bars": " · cuts every 4 bars"}.get(style.cut_on, "")


def describe(style: Style) -> str:
    """For example "4–8 s shots · dissolves (0.8 s) and hard cuts"."""
    lengths = f"{style.shortest:g}–{style.longest:g} s shots"
    pool = [(k, w) for k, w in style.transitions if k in TRANSITIONS]
    others = [TRANSITIONS[k][1] for k, _ in pool if k != "cut"]
    cuts = sum(w for k, w in pool if k == "cut")
    if not others or style.overlap() <= 0:
        return f"{lengths} · hard cuts" + _beat_words(style)
    t = f"({style.overlap():g} s)"
    if not cuts:
        joins = f"{_and(others)} {t}" if len(others) == 1 else f"{_and(others)} taking turns {t}"
    elif cuts * 2 > sum(w for _, w in pool):
        joins = f"mostly hard cuts, some {_and(others)} {t}"
    else:
        joins = f"{_and(others)} {t} and hard cuts"
    return f"{lengths} · {joins}" + _beat_words(style)
