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

No two shots join where the camera simply carried on (views.py): a further bit of a clip, or of a
clip filmed straight after, is used only where it shows a new view, and shots never grow towards
each other until they would. Otherwise one slow drone flight came out as three bits a few
seconds apart, each skipping ahead on the same path. Reelcut's own choices give way to the better
shot; shots ticked by hand stay in. When that leaves too little footage for the length, shots run
longer than the style's longest (up to 2x, see STRETCH), one continuous take rather than skips.

With music, the cuts then land on the music (brief 7.4): every cut moves to a beat, or to the
first beat of a bar (or of every 2 or 4 bars), as the style says, and each transition lasts a
whole number of beats and finishes on its beat. All the cuts are placed together (dynamic
programming), so the video keeps its exact length and no shot runs out of footage, while each
shot stays as near the length it would have had as the beats allow. The song's loudness shapes
the lengths a little: longer shots where the music is quiet, shorter ones where it is loud, and
a long last shot when the video ends with the song. With the order "Best shot on the big moment",
the highest-scoring shot comes in exactly on the song's big moment (where the chorus or the drop
begins), the rest staying in the order they were filmed.

Speed comes last (speed.py): a shot's speed doesn't change its length in the video, only how much of
its clip it shows, so the edit is fitted at the clips' own speed, and then shots where the picture
moves fast are slowed down, slow steady passes are sped up (when chosen), and a shot that a cut
on the beat would trim a little plays up to 10 % faster instead, each as far as its clip has the
footage. At another speed a shot's own sound isn't heard, so shots in which someone speaks keep theirs.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import beats as beatmod
from . import light, picker
from . import speed as speedmod
from . import views as viewmod
from .looks import Grade
from .media import Clip
from .sound import BRIEF
from .styles import Join, Style

MARGIN = 0.3        # keep this far from the very start and end of a clip
GAP = 0.5           # two shots from the same clip stay at least this far apart
SCAN = 0.5          # how finely a shot's room to grow before it would carry on from another is found
STRETCH = (1.25, 1.5, 2.0)   # too little different footage for the length: shots up to these x the
                             # style's longest, tried in turn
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
    carries_on: "EditShot | None" = None   # left out by Reelcut: the camera carries on from this shot
    warmth: float = 0.0             # this shot cooler (below 0) or warmer (above), set by hand (looks.py)
    speed: float = 1.0              # how fast it plays (2 = twice as fast): its length in the video is
                                    # its part of the clip divided by this (speed.py)
    speed_set: float | None = None  # the speed set by hand; None = Reelcut decides
    speed_why: str = ""             # why it has its speed: "fast" (slow motion), "rate" (filmed at 100 or
                                    # 120 fps, all slowed), "slow" (sped up), "beat"
                                    # (a little faster, to keep its footage on the beat), "hand", "" (as filmed)
    speed_short: bool = False       # the speed set by hand was more than the clip had footage for

    def __post_init__(self):
        if self.start < 0:
            self.start, self.end = self.pick_start, self.pick_end

    @property
    def enabled(self) -> bool:
        return self.user if self.user is not None else self.auto

    @property
    def length(self) -> float:
        """How long it is in the video."""
        return (self.end - self.start) / self.speed

    @property
    def source_length(self) -> float:
        """How much of its clip it shows."""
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
    grade: Grade = field(default_factory=Grade)   # the colour looks and sliders (looks.py)
    shortfall: float = 0.0          # seconds short of the wanted length (not enough good footage)
    views: "viewmod.Views | None" = field(default=None, compare=False, repr=False)
                                    # the same-view test, with the camera records known (views.py)
    stretch: float = field(default=1.0, compare=False, repr=False)
                                    # shots may run this x the style's longest (set by fit, see STRETCH)
    slow_motion: bool = True        # slow down shots where the picture moves fast (speed.py)
    slow_high_rate: bool = True     # shots from clips filmed at 100 or 120 fps play at half speed
    slow_speech: bool = False       # ... also those in which someone speaks (without their sound then)
    speed_up: bool = False          # speed up slow, steady passes (an option: off unless chosen)
    beat_speed: bool = True         # a little faster, rather than trim a shot to put its cut on a beat
    motions: dict | None = field(default=None, compare=False, repr=False)
                                    # how the picture moves in each clip, by clip key (steady.Motion)
    clip_sound: str = field(default="off", compare=False)
                                    # what is heard of the clips' own sound: "speech", "all" or "off" (sound.py)
    speech: dict | None = field(default=None, compare=False, repr=False)
                                    # where someone speaks in each clip listened to so far, by clip key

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
        _reset_speeds(trial)
        _fit(trial)                  # (speeds don't change the length)
        return trial.total()
    must = [s for s in edit.shots if s.user is True]
    picks = sorted((s for s in edit.shots if s.user is None and s.kind == "pick"
                    and not (edit.hdr_only and s.clip.colour != "hlg")), key=lambda s: -s.priority)
    used = must + _different(edit, picks, must, mark=False)
    lengths = [s.length if s.locked else s.pick_end - s.pick_start for s in used]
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


def _span(s: EditShot) -> tuple[float, float]:
    """The part of its clip a shot was chosen for: as set by hand, or its moment."""
    return (s.start, s.end) if s.locked else (s.pick_start, s.pick_end)


def _when(s: EditShot) -> float:
    return viewmod.real_time(s.clip, _span(s)[0])


def _carries_on(views: viewmod.Views, s: EditShot, o: EditShot) -> bool:
    """Whether two shots side by side would join where the camera simply carried on: judged
    from the end of the one filmed first to the start of the other (see views.py)."""
    if _when(s) > _when(o):
        s, o = o, s
    (_, a1), (b0, _) = _span(s), _span(o)
    if s.clip is o.clip and b0 < a1:
        return True                                     # they overlap
    return views.same(s.clip, a1, o.clip, b0)


def _different(edit: Edit, candidates: list[EditShot], keep: list[EditShot],
               mark: bool = True) -> list[EditShot]:
    """`candidates`, best first, leaving out any where the camera carries on from a shot already
    kept, or from `keep` (the shots ticked by hand). With `mark`, each one left out remembers
    which shot (EditShot.carries_on)."""
    views = edit.views or viewmod.Views()
    kept, out = list(keep), []
    for s in candidates:
        other = next((o for o in kept if _carries_on(views, s, o)), None)
        if mark:
            s.carries_on = other
        if other is None:
            kept.append(s)
            out.append(s)
    return out


def _bounds(shot: EditShot, chosen: list[EditShot], views: viewmod.Views | None = None,
            length: float | None = None, pending: set[int] | None = None) -> tuple[float, float]:
    """How far a shot may grow without running into another chosen shot from the same clip, nor
    (with `views`) so far towards the shots filmed just before and after it that the camera would
    seem to carry on from one to the other. `length` is how long it will be (no need to look
    further than that). When the shot filmed next is in `pending` (ids of shots still to be cut),
    this one takes at most half the room between them, so the next one gets its share."""
    lo, hi = MARGIN, shot.clip.duration - MARGIN
    for o in chosen:
        if o is shot or o.clip is not shot.clip:
            continue
        if o.pick_end <= shot.pick_start:
            lo = max(lo, o.end + GAP)
        elif o.pick_start >= shot.pick_end:
            hi = min(hi, o.start - GAP)
    if views is None:
        return lo, hi
    a, b = _span(shot)
    here = _when(shot)
    others = [o for o in chosen if o is not shot]
    prev = max((o for o in others if _when(o) < here), key=_when, default=None)
    nxt = min((o for o in others if _when(o) > here), key=_when, default=None)
    reach = length if length is not None else hi - lo
    # (When the shot's own moment already carries on from its neighbour, both were wanted - by
    # hand - and that is left alone.)
    if prev is not None and not views.same(prev.clip, prev.end, shot.clip, a):
        t = _reach(lambda x: not views.same(prev.clip, prev.end, shot.clip, x), a, max(lo, b - reach))
        lo = max(lo, min(t, a))
    if nxt is not None and not views.same(shot.clip, b, nxt.clip, nxt.start):
        share = pending is not None and id(nxt) in pending
        t = _reach(lambda x: not views.same(shot.clip, x, nxt.clip, nxt.start), b,
                   min(hi, a + reach * (2 if share else 1)))
        hi = min(hi, max(b + (t - b) / 2 if share else t, b))
    return lo, hi


def _reach(ok, start: float, stop: float) -> float:
    """How far from `start` towards `stop` every moment is `ok`: looked at every SCAN seconds,
    then the edge found to a few hundredths (with the cuts on the beat, shots are whole beats
    long, so a shot cut short by a coarse edge couldn't be put on the music)."""
    d = 1.0 if stop >= start else -1.0
    t = start
    while True:
        n = t + d * SCAN
        if (n - stop) * d > 1e-9:
            n = stop
            if (n - t) * d <= 1e-9 or ok(n):
                return n
            break
        if not ok(n):
            break
        t = n
    for _ in range(5):                       # the edge is between t (ok) and n (not)
        m = (t + n) / 2
        if ok(m):
            t = m
        else:
            n = m
    return t


def _cut(free: list[EditShot], chosen: list[EditShot], lengths: dict[int, float],
         views: viewmod.Views | None) -> None:
    """Cuts each shot in `free` from its clip at its length (by id), in the order they were filmed,
    so neighbours from one clip never overlap and no two shots meet where the camera carried on."""
    order = sorted(free, key=lambda s: viewmod.real_time(s.clip, s.pick_start))
    for s in order:
        s.start, s.end = s.pick_start, s.pick_end
    # First each shot takes at most half the room towards the next (or the one filmed first would
    # take it all, leaving the next too little), then those still short take what is left.
    pending = set(map(id, order))
    for s in order:
        pending.discard(id(s))
        left, right = _bounds(s, chosen, views, lengths[id(s)], pending)
        resize(s, lengths[id(s)], left, right)
    if views is not None:
        for s in order:
            if s.length < lengths[id(s)] - 1e-3:
                left, right = _bounds(s, chosen, views, lengths[id(s)])
                resize(s, lengths[id(s)], left, right)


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
    if b - a < length - 1e-6:          # less than a step of room left on either side: use it
        b += min(length - (b - a), max(0.0, right - b))
        a -= min(length - (b - a), max(0.0, a - left))
    while b - a > length + STEP - 1e-6:
        if shot.score_at(a) < shot.score_at(b - STEP):
            a += STEP
        else:
            b -= STEP
    if b - a > length:
        b = a + length
    shot.start, shot.end = round(float(a), 3), round(float(b), 3)


def _distribute(chosen: list[EditShot], need: float, lo: float, hi: float,
                views: viewmod.Views | None = None) -> None:
    """Shares out `need` seconds of shot length among the chosen shots, then cuts them to fit."""
    limits = {}
    for s in chosen:
        if not s.locked:
            top = min(hi, s.most_possible())
            limits[s] = [min(lo, top), top]
    for _round in range(10):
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
        _cut(list(limits), chosen, {id(s): lengths[s] for s in limits}, views)
        # A shot that could not grow as far as asked (a neighbour was in the way): try again
        # with its real limit, so the others make up the difference.
        short = [s for s in limits if s.length < lengths[s] - 1e-3]
        if not short:
            return
        for s in short:
            limits[s][1] = s.length
            limits[s][0] = min(limits[s][0], s.length)


def fit(edit: Edit) -> None:
    """Chooses the shots and their lengths for the edit's length setting, then their speeds."""
    _reset_speeds(edit)
    _fit(edit)
    _speeds(edit)


def _reset_speeds(edit: Edit) -> None:
    """Back to the clips' own speed, which the edit is fitted at. A shot whose start and end were
    set by hand keeps its speed as it was (or the user's, if they set one): its length in the
    video follows from them."""
    for s in edit.shots:
        if s.locked:
            if s.speed_set is not None:
                s.speed, s.speed_why = s.speed_set, "hand"
        else:
            s.speed, s.speed_why = 1.0, ""
        s.speed_short = False


def _fit(edit: Edit) -> None:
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
    edit.stretch = 1.0
    for s in edit.shots:
        s.carries_on = None
    must = [s for s in edit.shots if s.user is True]
    if L is None:
        picks = sorted((s for s in free if s.kind == "pick"), key=lambda s: -s.priority)
        used = set(map(id, _different(edit, picks, must)))
        for s in free:
            s.auto = id(s) in used
        apply_order(edit)
        on_the_music(edit)
        return

    # The AI's picks first (best first), then the other footage only to fill the length; none
    # where the camera only carries on from a better shot.
    ranked = _different(edit, sorted(free, key=lambda s: (s.kind != "pick", -s.priority)), must)

    def choose(lo: float, hi: float, spare: float = 0.0, extra_cost: float = EXTRA_COST) -> list[EditShot] | None:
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
            cost = abs(avg - ideal) + extra_cost * sum(1 for s in ranked[:k] if s.kind != "pick")
            if best_cost is None or cost < best_cost:
                best, best_cost = chosen, cost
        return best

    # With the cuts on the music a shot can only be some lengths (whole beats or bars, plus its
    # transition): the shots are chosen for the longest and shortest of those inside the style,
    # so they stay inside it once the cuts are moved.
    # (And with a step to spare, for the first and last shots, which take up what is left over.)
    n_picks = len(must) + sum(1 for s in ranked if s.kind == "pick")
    # Each try: the shots (None = choose them), the shortest and longest shot, a margin, and how
    # far shots may run past the style's longest. With the cuts on the music, the lengths it allows.
    on_grid = _lengths_on_the_music(edit, lo, hi, n_picks)
    tries = ([(None, *on_grid, 1.0)] if on_grid else []) + [(None, lo, hi, 0.0, 1.0)]
    if any(s.carries_on is not None for s in free):
        # Too little different footage for the length inside the style: longer shots, each one
        # continuous, rather than bits where the camera only carries on - only as much longer as
        # needed, and as many shots as keep them nearest the style's own length (extra footage
        # is no longer held back then). (Shots can't always grow as far as `choose` reckons - not
        # into the view of the shot filmed next - so each try is checked by cutting the shots.)
        for f in STRETCH:
            g = _lengths_on_the_music(edit, lo, hi * f, len(must) + len(ranked))
            tries.append(("stretch", *(g[:2] if g else (lo, hi * f)), 0.0, f))
    views = edit.views or viewmod.Views()

    def use(best: list[EditShot], a: float, b: float, f: float) -> None:
        chosen_set = set(map(id, best))
        for s in free:
            s.auto = id(s) in chosen_set
        edit.stretch = f
        _distribute(best, L + edit.total_overlap(len(best)), a, b, views)

    for how, a, b, spare, f in tries:
        best = choose(a, b, spare, 0.0) if how == "stretch" else choose(a, b, spare)
        if best:
            use(best, a, b, f)
            if abs(edit.total() - L) < 0.05:
                break
    else:
        # Not enough usable footage for this length: use all of it, each shot as long as it can be.
        f = tries[-1][-1]
        use(must + ranked, lo, hi * f, f)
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
    hi *= edit.stretch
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
            free = [k for k, s in enumerate(act) if not s.locked]
            _cut([act[k] for k in free], act, {id(act[k]): lengths[k] for k in free},
                 edit.views or viewmod.Views())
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
                    _keep_footage(edit, before)
                    return True
                undo()
        if attempt(grid, {}):
            _keep_footage(edit, before)
            return True
        undo()
    return False


def _keep_footage(edit: Edit, before: dict[int, tuple[float, float]]) -> None:
    """Where putting a cut on a beat trimmed a little off a shot (`before`: each shot's part of its
    clip until then, by id), the shot plays up to 10 % faster and keeps all of it, if that footage is
    still free (speed.py)."""
    if not edit.beat_speed:
        return
    act = edit.active()
    views = edit.views or viewmod.Views()
    for s in act:
        if s.locked or id(s) not in before:
            continue
        a, b = before[id(s)]
        L = s.length
        if not (L + 0.02 < b - a <= L * (1 + speedmod.BEAT_FIT) + 1e-6):
            continue
        left, right = _bounds(s, act, views, b - a)
        if a >= left - 1e-6 and b <= right + 1e-6:
            s.start, s.end = a, b
            s.speed = (b - a) / L
            s.speed_why = "beat"


def _set_speed(s: EditShot, v: float, act: list[EditShot], views: viewmod.Views) -> bool:
    """Plays a shot at speed `v` for the same time in the video: its part of the clip grows or
    shrinks to `v` x its length, around its moment and towards its better footage. False when the
    clip hasn't the footage for it (the shot is then left as it was)."""
    L = s.length
    was = (s.start, s.end, s.speed)
    need = L * v
    left, right = _bounds(s, act, views, need)
    resize(s, need, left, right)
    if s.end - s.start < need - 1e-3:
        s.start, s.end, s.speed = was
        return False
    # Exactly that speed and length: resize keeps to the millisecond, so the end goes where they say.
    s.end, s.speed = s.start + need, v
    return True


def speaks(edit: Edit, s: EditShot) -> bool | None:
    """Whether someone is heard speaking in this part of the clip (a cough or a single word doesn't count).
    None when the clip hasn't been listened to yet."""
    if edit.clip_sound not in ("speech", "all") or not s.clip.audio:
        return False
    spans = (edit.speech or {}).get(s.clip.key)
    if spans is None:
        return None
    return sum(max(0.0, min(s.end, b) - max(s.start, a)) for a, b in spans) >= BRIEF


def _speeds(edit: Edit) -> None:
    """Each shot's speed, for the length the edit gave it (see speed.py): set by hand, or Reelcut's
    slow motion and speeding up when they are on. Slow motion goes first, as it frees footage.
    Shots from clips filmed at 100 or 120 fps are slowed when that is chosen, whatever the picture does.

    A shot in which someone speaks keeps its own speed, as at any other its sound isn't heard; so does one
    whose clip hasn't been listened to yet. (The user can choose to slow the 100 and 120 fps ones all the same.)"""
    act = edit.active()
    views = edit.views or viewmod.Views()
    motions = edit.motions or {}
    plans = []
    for s in act:
        if s.locked:
            continue
        if s.speed_set is not None:
            plans.append((s, s.speed_set, "hand"))
            continue
        silent = speaks(edit, s) is False
        if edit.slow_high_rate and speedmod.high_rate(s.clip):
            if silent or edit.slow_speech:
                plans.append((s, speedmod.SLOW, "rate"))
            continue
        if edit.clip_sound == "all" and s.clip.audio:     # all of its sound is heard, not only speech
            silent = False
        v, why = speedmod.choose(s.clip, motions.get(s.clip.key), s.start, s.end,
                                 edit.slow_motion and silent, edit.speed_up and silent)
        if why:
            plans.append((s, v, why))
    for s, v, why in sorted(plans, key=lambda p: (p[1] > 1, -p[0].priority)):
        if why == "hand":
            if not _set_speed(s, v, act, views):
                left, right = _bounds(s, act, views, s.length * v)
                # As fast as there is footage for, in steps of 0.05:
                most = math.floor(min(v, (right - left) / s.length) * 20 + 1e-6) / 20
                if most > 1:
                    _set_speed(s, most, act, views)
                s.speed_short = True
            s.speed_why = "hand"
        elif why in ("fast", "rate"):
            if _set_speed(s, v, act, views):
                s.speed_why = why
        else:
            m = motions.get(s.clip.key)
            for step in [x for x in speedmod.STEPS if x <= v][::-1]:
                was = (s.start, s.end, s.speed)
                if not _set_speed(s, step, act, views):
                    continue
                typical, top, _ = speedmod.pace_of(m, s.start, s.end)
                if typical * step <= speedmod.AIM_PACE * 1.15 and top * step <= speedmod.TOP_PACE:
                    s.speed_why = "slow"
                    break
                s.start, s.end, s.speed = was     # faster stretches came in: too fast at this speed
