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

With music, the cuts then land on the music (brief 7.4): every cut moves to a beat, or to the
first beat of a bar (or of every 2 or 4 bars), as the style says, and each transition lasts a
whole number of beats and finishes on its beat. All the cuts are placed together (dynamic
programming), so the video keeps its exact length and no shot runs out of footage, while each
shot stays as near the length it would have had as the beats allow. The song's loudness shapes
the lengths a little: longer shots where the music is quiet, shorter ones where it is loud, and
a long last shot when the video ends with the song. With the order "Best shot on the big moment",
the highest-scoring shot comes in exactly on the song's big moment (where the chorus or the drop
begins), the rest staying in the order they were filmed.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import beats as beatmod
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
    window_at: float | None = None  # for a tall or square video: where its window sits, set by hand
                                    # (0 = left or top, 1 = right or bottom); None = Reelcut decides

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
    order: str = "time"             # "time", "music" (time order, best shot on the song's big moment),
                                    # "buildup" (best shot last) or "custom" (dragged by hand)
    length_mode: str = "picks"      # "picks", "target" or "song"
    target: float = 120.0
    music_length: float | None = None
    music_end: str = "fade"         # when the music is longer than the video: "fade" or "cut"
    hdr_only: bool = False          # fill the length only with HLG (HDR) footage, so the video stays HDR
    even_light: bool = True         # even out the brightness of the shots (see light.py)
    steady: bool = True             # steady the shots that shake (see steady.py)
    hold_exposure: bool = True      # undo the camera's own exposure changes within a shot (light.py)
    on_beat: bool = True            # with music: the cuts land on its beats (videos before it didn't)
    beats: "beatmod.Beats | None" = field(default=None, compare=False, repr=False)
                                    # the song's beats (moved by the user's nudge), if any
    shortfall: float = 0.0          # seconds short of the wanted length (not enough good footage)

    @property
    def beat(self) -> float | None:
        """Seconds per beat, when the cuts land on the music."""
        b = self.beats
        return b.beat if self.on_beat and b is not None and len(b.times) > 8 else None

    def active(self) -> list[EditShot]:
        return [s for s in self.shots if s.enabled]

    def visible(self) -> list[EditShot]:
        """Shots shown in the review strip: everything except unused extra footage."""
        return [s for s in self.shots if s.enabled or s.kind != "extra" or s.user is False]

    def joins(self) -> list[Join]:
        """How each active shot is joined to the next one."""
        return self.style.joins(len(self.active()), self.beat)

    def total_overlap(self, n_shots: int) -> float:
        return self.style.total_overlap(n_shots, self.beat)

    def total(self) -> float:
        act = self.active()
        return sum(s.length for s in act) - self.total_overlap(len(act))

    def starts(self) -> list[float]:
        """When each active shot starts in the video."""
        act = self.active()
        joins = self.style.joins(len(act), self.beat) + [Join(None, 0.0)]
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
    every pick, each as long as it was picked, plus shots ticked by hand, minus shots unticked.
    With the cuts on the music, the lengths change a little, so it is worked out on a copy."""
    if edit.beat is not None:
        trial = replace(edit, shots=[copy.copy(s) for s in edit.shots], length_mode="picks")
        fit(trial)
        return trial.total()
    lengths = []
    for s in edit.shots:
        if s.user is False:
            continue
        if s.user is None and (s.kind != "pick" or (edit.hdr_only and s.clip.colour != "hlg")):
            continue
        lengths.append(s.length if s.locked else s.pick_end - s.pick_start)
    return sum(lengths) - edit.total_overlap(len(lengths))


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
    if edit.order in ("time", "music"):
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
        on_the_music(edit)
        return

    must = [s for s in edit.shots if s.user is True]
    # The AI's picks first (best first), then the other footage only to fill the length.
    ranked = sorted(free, key=lambda s: (s.kind != "pick", -s.priority))

    def choose(lo: float, hi: float, spare: float = 0.0) -> list[EditShot] | None:
        best, best_cost = None, None
        for k in range(len(ranked) + 1):
            chosen = must + ranked[:k]
            if not chosen:
                continue
            need = L + edit.total_overlap(len(chosen))
            locked = sum(s.length for s in chosen if s.locked)
            unlocked = [s for s in chosen if not s.locked]
            low = locked + sum(min(lo, s.most_possible()) for s in unlocked)
            high = locked + sum(min(hi, s.most_possible()) for s in unlocked)
            if not (low + spare - 1e-6 <= need <= high - spare + 1e-6):
                continue
            avg = (need - locked) / len(unlocked) if unlocked else ideal
            cost = abs(avg - ideal) + EXTRA_COST * sum(1 for s in ranked[:k] if s.kind != "pick")
            if best_cost is None or cost < best_cost:
                best, best_cost = chosen, cost
        return best

    # With the cuts on the music a shot can only be some lengths (whole beats or bars, plus its
    # transition): the shots are chosen for the longest and shortest of those inside the style,
    # so they stay inside it once the cuts are moved.
    # (And with a step to spare, for the first and last shots, which take up what is left over.)
    on_grid = _lengths_on_the_music(edit, lo, hi, len(must) + sum(1 for s in ranked if s.kind == "pick"))
    best = choose(*on_grid) if on_grid else None
    if best is not None:
        lo, hi = on_grid[:2]
    else:
        best = choose(lo, hi)
    if best is None:
        # Not enough usable footage for this length: use all of it, each shot as long as it can be.
        best = must + ranked
    chosen_set = set(map(id, best))
    for s in free:
        s.auto = id(s) in chosen_set
    _distribute(best, L + edit.total_overlap(len(best)), lo, hi)
    apply_order(edit)
    # When there is too little footage for the length, the video is shorter: it then ends on a
    # beat too, rather than at the length it couldn't reach.
    on_the_music(edit, L if abs(edit.total() - L) < 0.05 else None)
    missing = L - edit.total()
    edit.shortfall = missing if missing > 0.05 else 0.0


def _lengths_on_the_music(edit: Edit, lo: float, hi: float, n: int) -> tuple[float, float, float] | None:
    """The shortest and longest a shot can be inside the style with its cuts on the music (a
    whole number of beats or bars apart, plus the transition coming into it), and that step."""
    if edit.beat is None:
        return None
    into = {round(j.duration, 4) for j in edit.style.joins(max(2, n), edit.beat)}   # transitions into a shot
    order = list(beatmod.GRIDS)
    start = order.index(edit.style.cut_on) if edit.style.cut_on in order else len(order) - 1
    for every in order[start:]:                     # as on_the_music: closer beats when bars don't fit
        step = edit.beat * {"beat": 1, "bar": 4, "2bars": 8, "4bars": 16}[every]
        bottom = max(d + step * np.ceil((lo - d) / step - 1e-9) for d in into)
        top = min(d + step * np.floor((hi - d) / step + 1e-9) for d in into)
        if top - bottom >= step - 1e-9:             # at least two lengths to share the video out with
            return float(bottom), float(top), float(step)
    return None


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


# --- cutting on the music ---------------------------------------------------------------------
SHAPE = 0.4         # shots up to 20 % longer where the music is quietest, 20 % shorter where loudest
                    # (within the style's shortest and longest)
OUT_OF_STYLE = 25.0 # a shot outside the style's shortest-longest only when nothing else fits:
                    # this much for the distance outside, and 1.0 for being outside at all


def _best_on_the_big_moment(edit: Edit, drop: float) -> EditShot | None:
    """Moves the best shot to where the song's big moment falls in the video (the rest keep their
    order); returns the shot that now comes just before it, whose end goes on the big moment."""
    act = edit.active()
    if len(act) < 3:
        return None
    best = max((s for s in act if not s.locked), key=lambda s: s.score, default=None)
    if best is None:
        return None
    starts = edit.starts()
    if drop >= starts[-1] + act[-1].length - edit.style.shortest:
        return None
    # The place: where a shot starts nearest the big moment now (never the first place).
    j = min(range(1, len(act)), key=lambda k: abs(starts[k] - drop))
    others = [s for s in act if s is not best]
    edit.shots.remove(best)
    if j < len(others):
        edit.shots.insert(edit.shots.index(others[j]), best)
    else:
        edit.shots.insert(edit.shots.index(others[-1]) + 1, best)
    return others[j - 1]


def _place(act: list[EditShot], D: list[float], grid: np.ndarray, b, want: list[float],
           limit: list[float], lo: float, hi: float, end: float | None, fixed: dict[int, float],
           last_long: bool) -> list[float] | None:
    """Where each shot ends in the video (dynamic programming over the grid): each shot as near its
    wanted length as the beats allow. `fixed` = shot number -> the time it must end at."""
    n = len(act)
    # The end, when fixed, decides where the last shot Reelcut may change must end: the shots
    # after it (set by hand) keep their lengths.
    last_free = max((k for k, s in enumerate(act) if not s.locked), default=-1)
    if end is not None and last_free >= 0:
        fixed = dict(fixed)
        fixed[last_free] = end - sum(act[k].length - D[k - 1] for k in range(last_free + 1, n))
    times_k, backs = [], []
    t_prev, c_prev = np.array([0.0]), np.array([0.0])
    for k, s in enumerate(act):
        d_in = D[k - 1] if k > 0 else 0.0
        start = t_prev - d_in                       # where shot k starts, for each way so far
        if s.locked:
            times_k.append(start + s.length)
            backs.append(np.arange(len(start)))
            t_prev = start + s.length
            continue
        least = max(0.5, d_in + D[k] + 0.2)         # room for the transitions at both ends
        most = min(limit[k], max(hi * 1.5, want[k] * 1.25))
        if k in fixed:
            cand = np.array([fixed[k]])
        else:
            cand = grid[(grid >= start.min() + least - 1e-6) & (grid <= start.max() + most + 1e-6)]
        if not len(cand):
            return None
        L = cand[None, :] - start[:, None]
        loud = b.energy_at((cand[None, :] + start[:, None]) / 2)
        w = max(want[k], 0.5) * (1 + SHAPE / 2 - SHAPE * loud)
        w = np.clip(w, min(lo, want[k]), max(hi, want[k]))
        if last_long and k == n - 1:
            w = np.maximum(w, hi)                   # the closing shot as long as the style allows
        cost = ((L - w) / w) ** 2
        outside = np.maximum(0.0, lo - L) + np.maximum(0.0, L - hi)
        cost = cost + OUT_OF_STYLE * (outside / max(lo, 0.5)) ** 2 + (outside > 1e-3)
        feasible = (L >= least - 1e-6) & (L <= most + 1e-6)
        total = np.where(feasible, c_prev[:, None] + cost, np.inf)
        best_prev = np.argmin(total, axis=0)
        best = total[best_prev, np.arange(len(cand))]
        keep = np.isfinite(best)
        if not keep.any():
            return None
        times_k.append(cand[keep])
        backs.append(best_prev[keep])
        t_prev, c_prev = cand[keep], best[keep]
    if end is not None and last_free < 0:
        return None
    i = int(np.argmin(c_prev))
    ends = [0.0] * n
    for k in range(n - 1, -1, -1):
        ends[k] = float(times_k[k][i])
        i = int(backs[k][i])
    return ends


def on_the_music(edit: Edit, end: float | None = None) -> bool:
    """Moves every cut onto the music (see the notes at the top). `end` is the video's length when
    it is fixed (a set length, or the song's); otherwise the last shot ends on the music too.
    Returns False when the cuts couldn't be put on the music (the shots are then left as they were)."""
    b = edit.beats
    beat = edit.beat
    if beat is None or b is None:
        return False
    act = edit.active()
    n = len(act)
    if n == 0 or all(s.locked for s in act):
        return False
    lo, hi = edit.style.lengths
    D = [j.duration for j in edit.style.joins(n, beat)] + [0.0]
    span = (end if end is not None else edit.total()) + 2 * hi
    before_order = list(edit.shots)
    before = {id(s): (s.start, s.end) for s in act}
    last_long = edit.length_mode == "song"

    def attempt(grid: np.ndarray, fixed: dict[int, float]) -> bool:
        act = edit.active()
        want = [s.length for s in act]
        limit = [s.length if s.locked else s.most_possible() for s in act]
        for _round in range(5):
            ends = _place(act, D, grid, b, want, limit, lo, hi, end, fixed, last_long)
            if ends is None:
                return False
            starts = [0.0] + [ends[k - 1] - D[k - 1] for k in range(1, n)]
            lengths = [e - st for st, e in zip(starts, ends)]
            # Cut each shot from its clip, in clip order, so neighbours from one clip never overlap.
            free = sorted((k for k, s in enumerate(act) if not s.locked),
                          key=lambda k: (id(act[k].clip), act[k].pick_start))
            for k in free:
                act[k].start, act[k].end = act[k].pick_start, act[k].pick_end
            for k in free:
                left, right = _bounds(act[k], act)
                resize(act[k], lengths[k], left, right)
            short = [k for k in free if act[k].length < lengths[k] - 1e-3]
            if not short:
                # Shots are cut to the millisecond: take up the rounding in video order, so it
                # can't add up over many shots.
                t = 0.0
                for k, s in enumerate(act):
                    if not s.locked:
                        s.end = s.start + (ends[k] - t)
                    t += s.length - D[k]
                return True
            for k in short:                         # a neighbour was in the way: its real limit
                limit[k] = act[k].length
        return False

    def undo():
        edit.shots = list(before_order)
        for s in act:
            s.start, s.end = before[id(s)]

    # The style's spacing first; when the bars are too far apart for its shot lengths, closer ones.
    order = list(beatmod.GRIDS)
    for every in order[order.index(edit.style.cut_on):] if edit.style.cut_on in order else ["beat"]:
        grid = b.grid(every, span)
        if len(grid) < 2:
            continue
        if edit.order == "music" and b.drop is not None:
            before_drop = _best_on_the_big_moment(edit, b.drop)
            if before_drop is not None:
                if attempt(grid, {edit.active().index(before_drop): b.drop}):
                    return True
                undo()
        if attempt(grid, {}):
            return True
        undo()
    return False
