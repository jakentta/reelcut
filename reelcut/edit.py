"""The edit: which shots go in the video, in what order, and how long each one is.

There are three ways to set the video's length:
  "picks"   every good moment the AI found, each as long as it was picked;
  "target"  a chosen length, e.g. 2 minutes;
  "song"    exactly as long as the chosen song, so the video ends when the song ends.

For a set length, Reelcut chooses how many shots to use and stretches or trims each one, within
the edit style's shortest and longest shot, so the video comes out at exactly that length (the
transitions between shots overlap them, and a hard cut doesn't, so the style's joins count too):
  - too much good footage: the lowest-scoring moments are left out;
  - too little: shots are lengthened into the good footage around them, then further good
    stretches of the clips are added, and last the moments that show the same thing as better ones.
A shot grows towards whichever side scores better, so it takes in the better footage.
Shots the user ticked, unticked or trimmed by hand are left as they are.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import light, picker
from .media import Clip
from .styles import Join, Style

MARGIN = 0.3        # keep this far from the very start and end of a clip
GAP = 0.5           # two shots from the same clip stay at least this far apart
STEP = 0.1          # shots grow and shrink in steps of this many seconds
EXTRA_COST = 1.5    # how much Reelcut prefers longer shots over adding lesser footage
KIND_WEIGHT = {"pick": 1.0, "extra": 0.9, "repeat": 0.85}


@dataclass(eq=False)
class EditShot:
    clip: Clip
    pick_start: float
    pick_end: float
    score: float
    description: str
    problems: list[str]
    notes: list[str]
    still: Path
    kind: str                       # "pick", "extra" (more footage) or "repeat" (same as a better pick)
    times: np.ndarray               # the clip's still times and scores, for growing and shrinking
    scores: np.ndarray
    repeat_of: "EditShot | None" = None
    start: float = -1.0
    end: float = -1.0
    user: bool | None = None        # ticked (True) or unticked (False) by hand; None = Reelcut decides
    auto: bool = False              # Reelcut's own choice
    locked: bool = False            # start and end set by hand
    auto_light: tuple[float, float] = (0.0, 0.0)   # Reelcut's exposure correction: (stops, black)
    exposure: float | None = None   # brightness set by hand, in stops; None = Reelcut decides
    note: str = ""                  # shown on the shot instead of Reelcut's own note (e.g. reopened edits)

    def __post_init__(self):
        if self.start < 0:
            self.start, self.end = self.pick_start, self.pick_end

    @property
    def enabled(self) -> bool:
        return self.user if self.user is not None else self.auto

    @property
    def length(self) -> float:
        return self.end - self.start

    @property
    def priority(self) -> float:
        return self.score * KIND_WEIGHT[self.kind]

    def score_at(self, t: float) -> float:
        if not len(self.times):
            return 0.0
        return float(self.scores[int(np.abs(self.times - t).argmin())])

    def most_possible(self) -> float:
        return max(0.0, self.clip.duration - 2 * MARGIN)

    def correction(self, even: bool) -> tuple[float, float]:
        """(stops, black) for the video: set by hand, or Reelcut's when evening out is on."""
        stops, black = self.auto_light if even else (0.0, 0.0)
        return (self.exposure, black) if self.exposure is not None else (stops, black)


@dataclass
class Edit:
    shots: list[EditShot]
    style: Style = field(default_factory=Style)
    order: str = "time"             # "time", "buildup" (best shot last) or "custom" (dragged by hand)
    length_mode: str = "picks"      # "picks", "target" or "song"
    target: float = 120.0
    music_length: float | None = None
    music_end: str = "fade"         # when the music is longer than the video: "fade" or "cut"
    hdr_only: bool = False          # fill the length only with HLG (HDR) footage, so the video stays HDR
    even_light: bool = True         # even out the brightness of the shots (see light.py)
    steady: bool = True             # steady the shots that shake (see steady.py)
    shortfall: float = 0.0          # seconds short of the wanted length (not enough good footage)

    def active(self) -> list[EditShot]:
        return [s for s in self.shots if s.enabled]

    def visible(self) -> list[EditShot]:
        """Shots shown in the review strip: everything except unused extra footage."""
        return [s for s in self.shots if s.enabled or s.kind != "extra" or s.user is False]

    def joins(self) -> list[Join]:
        """How each active shot is joined to the next one."""
        return self.style.joins(len(self.active()))

    def total(self) -> float:
        act = self.active()
        return sum(s.length for s in act) - self.style.total_overlap(len(act))

    def starts(self) -> list[float]:
        """When each active shot starts in the video."""
        act = self.active()
        joins = self.style.joins(len(act)) + [Join(None, 0.0)]
        out, t = [], 0.0
        for s, j in zip(act, joins):
            out.append(t)
            t += s.length - j.duration
        return out

    def wanted_length(self) -> float | None:
        if self.length_mode == "target":
            return self.target
        if self.length_mode == "song" and self.music_length:
            return self.music_length
        return None


def picks_length(edit: Edit) -> float:
    """How long the video would be with "all the good moments", without changing the edit:
    every pick, each as long as it was picked, plus shots ticked by hand, minus shots unticked."""
    lengths = []
    for s in edit.shots:
        if s.user is False:
            continue
        if s.user is None and (s.kind != "pick" or (edit.hdr_only and s.clip.colour != "hlg")):
            continue
        lengths.append(s.length if s.locked else s.pick_end - s.pick_start)
    return sum(lengths) - edit.style.total_overlap(len(lengths))


def from_analysis(a, style: Style | None = None) -> Edit:
    """All shots Reelcut could use: the picks, their repeats, and further good stretches."""
    shots: list[EditShot] = []
    by_moment: dict[int, EditShot] = {}
    for res in a.results:
        times, scores = np.array(res.times), np.array(res.scores)
        st = a.stills_for(res.clip)

        def add(m: picker.Moment, kind: str):
            s = EditShot(res.clip, float(m.start), float(m.end), float(m.score), m.description, m.problems, m.notes,
                         m.best_still, kind, times, scores)
            s.auto = kind == "pick"
            by_moment[id(m)] = s
            shots.append(s)
        for m in res.moments:
            add(m, "repeat" if m.repeat_of is not None else "pick")
        taken = [(m.start, m.end) for m in res.moments]
        for m in picker.more_moments(res, st, a.settings.shot_lengths, taken):
            add(m, "extra")
    for res in a.results:
        for m in res.moments:
            if m.repeat_of is not None:
                by_moment[id(m)].repeat_of = by_moment.get(id(m.repeat_of))
    shots.sort(key=lambda s: (s.clip.recorded, s.pick_start))
    return Edit(shots, style=style or Style(*a.settings.shot_lengths))


def apply_order(edit: Edit) -> None:
    if edit.order == "time":
        edit.shots.sort(key=lambda s: (s.clip.recorded, s.pick_start))
    elif edit.order == "buildup":
        # Rising scores, the best shot last; unused shots after the used ones, in time order.
        edit.shots.sort(key=lambda s: (not s.enabled, s.score if s.enabled else 0,
                                       s.clip.recorded, s.pick_start))


def _bounds(shot: EditShot, chosen: list[EditShot]) -> tuple[float, float]:
    """How far a shot may grow without running into another chosen shot from the same clip."""
    lo, hi = MARGIN, shot.clip.duration - MARGIN
    for o in chosen:
        if o is shot or o.clip is not shot.clip:
            continue
        if o.pick_end <= shot.pick_start:
            lo = max(lo, o.end + GAP)
        elif o.pick_start >= shot.pick_end:
            hi = min(hi, o.start - GAP)
    return lo, hi


def resize(shot: EditShot, length: float, left: float, right: float) -> None:
    """Grows or trims a shot to `length` seconds, towards whichever side has better footage."""
    a = max(shot.pick_start, left)
    b = min(shot.pick_end, right)
    if b - a < STEP:   # the pick itself does not fit between its neighbours
        mid = min(max((shot.pick_start + shot.pick_end) / 2, left), right)
        a, b = mid, mid
    while b - a < length - 1e-6:
        can_l, can_r = a - STEP >= left - 1e-9, b + STEP <= right + 1e-9
        if not (can_l or can_r):
            break
        if can_l and (not can_r or shot.score_at(a - STEP) > shot.score_at(b + STEP)):
            a -= STEP
        else:
            b += STEP
    while b - a > length + STEP - 1e-6:
        if shot.score_at(a) < shot.score_at(b - STEP):
            a += STEP
        else:
            b -= STEP
    if b - a > length:
        b = a + length
    shot.start, shot.end = round(float(a), 3), round(float(b), 3)


def _distribute(chosen: list[EditShot], need: float, lo: float, hi: float) -> None:
    """Shares out `need` seconds of shot length among the chosen shots, then cuts them to fit."""
    limits = {}
    for s in chosen:
        if not s.locked:
            top = min(hi, s.most_possible())
            limits[s] = [min(lo, top), top]
    for _round in range(4):
        lengths = {s: (s.length if s.locked else min(max(s.pick_end - s.pick_start, limits[s][0]), limits[s][1]))
                   for s in chosen}
        for _ in range(200):
            diff = need - sum(lengths.values())
            if abs(diff) < 1e-3:
                break
            room = [s for s in limits if (limits[s][1] - lengths[s] > 1e-4 if diff > 0 else lengths[s] - limits[s][0] > 1e-4)]
            if not room:
                break
            share = diff / len(room)
            for s in room:
                lengths[s] = min(max(lengths[s] + share, limits[s][0]), limits[s][1])
        # Cut each shot from its clip, in clip order, so neighbours from one clip never overlap.
        for s in sorted(limits, key=lambda s: (id(s.clip), s.pick_start)):
            s.start, s.end = s.pick_start, s.pick_end
        for s in sorted(limits, key=lambda s: (id(s.clip), s.pick_start)):
            left, right = _bounds(s, chosen)
            resize(s, lengths[s], left, right)
        # A shot that could not grow as far as asked (a neighbour was in the way): try again
        # with its real limit, so the others make up the difference.
        short = [s for s in limits if s.length < lengths[s] - 1e-3]
        if not short:
            return
        for s in short:
            limits[s][1] = s.length
            limits[s][0] = min(limits[s][0], s.length)


def fit(edit: Edit) -> None:
    """Chooses the shots and their lengths for the edit's length setting."""
    lo, hi = edit.style.lengths
    ideal = (lo + hi) / 2
    for s in edit.shots:
        if not s.locked:
            s.start, s.end = s.pick_start, s.pick_end
    L = edit.wanted_length()
    free = [s for s in edit.shots if s.user is None]
    if edit.hdr_only:
        # Footage in normal colour goes in only when ticked by hand (the video then can't be HDR).
        for s in free:
            if s.clip.colour != "hlg":
                s.auto = False
        free = [s for s in free if s.clip.colour == "hlg"]
    edit.shortfall = 0.0
    if L is None:
        for s in free:
            s.auto = s.kind == "pick"
        apply_order(edit)
        return

    must = [s for s in edit.shots if s.user is True]
    # The AI's picks first (best first), then the other footage only to fill the length.
    ranked = sorted(free, key=lambda s: (s.kind != "pick", -s.priority))
    best, best_cost = None, None
    for k in range(len(ranked) + 1):
        chosen = must + ranked[:k]
        if not chosen:
            continue
        need = L + edit.style.total_overlap(len(chosen))
        locked = sum(s.length for s in chosen if s.locked)
        unlocked = [s for s in chosen if not s.locked]
        low = locked + sum(min(lo, s.most_possible()) for s in unlocked)
        high = locked + sum(min(hi, s.most_possible()) for s in unlocked)
        if not (low - 1e-6 <= need <= high + 1e-6):
            continue
        avg = (need - locked) / len(unlocked) if unlocked else ideal
        cost = abs(avg - ideal) + EXTRA_COST * sum(1 for s in ranked[:k] if s.kind != "pick")
        if best_cost is None or cost < best_cost:
            best, best_cost = chosen, cost
    if best is None:
        # Not enough usable footage for this length: use all of it, each shot as long as it can be.
        best = must + ranked
    chosen_set = set(map(id, best))
    for s in free:
        s.auto = id(s) in chosen_set
    _distribute(best, L + edit.style.total_overlap(len(best)), lo, hi)
    apply_order(edit)
    missing = L - edit.total()
    edit.shortfall = missing if missing > 0.05 else 0.0


def correct_light(edit: Edit, lights: dict) -> float | None:
    """Works out each shot's exposure correction from the clips' measured light (`lights`, by clip
    key). The middle brightness comes from the AI's picks as they were picked, so it doesn't move
    when shots are ticked, unticked or trimmed. Returns that middle brightness."""
    def stats(s, a, b):
        L = lights.get(s.clip.key)
        return L.span(a, b) if L is not None else None
    target = light.target([stats(s, s.pick_start, s.pick_end) for s in edit.shots if s.kind == "pick"])
    for s in edit.shots:
        st = stats(s, s.start, s.end)
        s.auto_light = light.correction(st, s.clip.colour, target) if st and target else (0.0, 0.0)
    return target
