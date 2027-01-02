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

Where someone talks to the camera (to_camera.py) the shot is as long as what is said, whatever the style's
shot lengths and wherever the beats are: it starts just before a sentence and ends just after one. It is
longer by the transitions at its ends, so nothing is said under a dissolve, and two of them from one clip
follow each other with a hard cut. With a set length, talking takes up half the video at most (more when
there is too little else), and where a part doesn't fit, as many whole sentences of it as do.

Once the user changes a shot by hand (its start or end, its tick, its place, its speed), the others stay
as they are too, and the video gets longer or shorter (by_hand): cutting all of them again at every pull
felt as if Reelcut undid one's work. From then on the edit is `held`: options and new measurements change
the shots' speed or light, not their lengths (keep), until the user asks for something that needs a new
cut, such as another length or style. Only when the length is pinned ("Keep this length") do the other shots
make up for a change, as they did before. A video that matches the song is no exception (it was, up to 0.26):
someone who sets nearly every shot by hand can't have the others change each time.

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
footage. In Reelcut's slow motion a shot's own sound isn't heard, so shots in which someone speaks keep their speed.
A speed the user set comes first instead, and is kept to exactly: such a shot is fitted at its speed,
and where its clip hasn't the footage to be as long as it was, it is shorter in the video.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import beats as beatmod
from . import light, picker, to_camera
from . import sound as soundmod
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
TALK_SHARE = 0.5    # with a set length, talking to the camera takes up this much of the video at most; more only when
                    # there is too little else to show
KIND_WEIGHT = {"pick": 1.0, "extra": 0.9, "repeat": 0.85, "hand": 1.0}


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
    kind: str                       # "pick", "extra" (more footage), "repeat" (same as a better pick) or
                                    # "hand" (a part of the clip the user chose: another_part)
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
    blacks: float = 0.0             # its darkest parts drawn down to black (below 0) or lifted, set by hand (ditto)
    steadied: float | None = None   # steadied by hand: how far it may be zoomed in (0.05 = 5 %), 0 = as filmed,
                                    # None = Reelcut's choice (steady.py)
    speed: float = 1.0              # how fast it plays (2 = twice as fast): its length in the video is
                                    # its part of the clip divided by this (speed.py)
    speed_set: float | None = None  # the speed set by hand; None = Reelcut decides
    speed_why: str = ""             # why it has its speed: "fast" (slow motion), "rate" (filmed at 100 or
                                    # 120 fps, all slowed), "slow" (sped up), "beat"
                                    # (a little faster, to keep its footage on the beat), "hand", "" (as filmed)
    speed_short: bool = False       # at the speed set by hand its clip hasn't the footage for its length: it is shorter
    unsped: float | None = None     # ... and this is how long it was in the video, to go back to
    sound: str | None = None        # what is heard of its own sound, chosen by hand: "speech" or "all"; None = as in
                                    # the whole video (Edit.clip_sound)
    volume: float | None = None     # ... and how loud, set by hand (1 = as Reelcut makes it, 0 = silent); see own_sound
    unpulled: tuple | None = None   # start, end, speed and speed_why before it was set by hand, to go back to
    talk: "to_camera.Talk | None" = None   # someone talks to the camera in it: what is said, sentence by sentence
    whole_talk: "to_camera.Talk | None" = field(default=None, repr=False)   # ... all of it (`talk`: the part used)
    voices: list | None = field(default=None, repr=False)    # ... and where any voice is heard in its clip

    def __post_init__(self):
        if self.start < 0:
            self.start, self.end = self.pick_start, self.pick_end

    @property
    def enabled(self) -> bool:
        return self.user if self.user is not None else self.auto

    @property
    def fixed(self) -> bool:
        """Its start and end are decided: by hand, or by what is said in it. The other shots fit around it."""
        return self.locked or self.talk is not None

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
        """How long it can be in the video at the very most."""
        return max(0.0, self.clip.duration - 2 * MARGIN) / self.speed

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
    unfit: bool = False             # the shots the user chose can't add up to the wanted length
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
    views_judged: bool = True       # its moments were chosen with good and dull views filmed by hand told apart
                                    # (ai.view_score); no: by version 0.24 or older, and they stay the same
    talking: bool | None = True     # someone talking to the camera goes in, whole (chosen when the moments are
                                    # picked). None: picked by a version that didn't look for it
    pinned: bool = False            # a set length, or the song's, stays when a shot is changed by hand: the others
                                    # make up for it
    held: bool = field(default=False, compare=False, repr=False)
                                    # a shot was changed by hand, so all the shots stay as they are (by_hand)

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

    def joins(self, shots: list[EditShot] | None = None) -> list[Join]:
        """How each active shot (or each of `shots`) is joined to the next one: as the style says, but someone
        who goes on talking is never wiped or dissolved into themselves."""
        act = self.active() if shots is None else shots
        out = self.style.joins(len(act), self.beat)
        for i, (a, b) in enumerate(zip(act, act[1:])):
            if a.talk is not None and b.talk is not None and a.clip is b.clip:
                out[i] = Join(None, 0.0)
        return out

    def total_overlap(self, shots: list[EditShot]) -> float:
        """How many seconds the transitions between these shots take, put in the video's order."""
        if not any(s.talk is not None for s in shots):
            return self.style.total_overlap(len(shots), self.beat)
        return sum(j.duration for j in self.joins(_in_order(self, shots)))

    def total(self) -> float:
        act = self.active()
        return sum(s.length for s in act) - sum(j.duration for j in self.joins(act))

    def starts(self) -> list[float]:
        """When each active shot starts in the video."""
        act = self.active()
        joins = self.joins(act) + [Join(None, 0.0)]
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


@dataclass(frozen=True)
class Span:
    """Where a shot is in the video, as the video was cut at some time: from `start` to `end` it shows its clip from
    `clip_from` on, at `speed`."""
    start: float
    end: float
    shot: EditShot
    clip_from: float
    speed: float


def spans(edit: Edit) -> list[Span]:
    return [Span(t, t + s.length, s, s.start, s.speed) for t, s in zip(edit.starts(), edit.active())]


def span_at(t: float, spans: list[Span]) -> Span | None:
    """The shot at `t` in the video (where two of them mix: the later one, which begins there)."""
    return next((x for x in reversed(spans) if x.start <= t + 1e-6), spans[0] if spans else None)


def same_place(t: float, was: list[Span], now: list[Span]) -> float:
    """Where the moment `t` of the video as it `was` is in the video as it is `now`: at the same picture. Where that
    isn't in it any more, as near to it as its shot goes; and when the whole shot is gone, where the one after it
    starts (or the one before it, at the end). In a video of other shots (picked again), the one filmed nearest to
    that moment."""
    x = span_at(t, was)
    if x is None or not now:
        return 0.0
    at = x.clip_from + (t - x.start) * x.speed              # (in its clip)
    there = {id(y.shot): y for y in now}
    y = there.get(id(x.shot)) or next((y for y in now if y.shot.clip is x.shot.clip
                                       and y.clip_from <= at <= y.clip_from + (y.end - y.start) * y.speed), None)
    if y is None and 2 * sum(id(z.shot) in there for z in was) < len(was):
        def away(y):
            begins = viewmod.real_time(y.shot.clip, y.clip_from)
            return max(begins - when, when - begins - (y.end - y.start) * y.speed)
        when = viewmod.real_time(x.shot.clip, at)
        y = min(now, key=away)
    if y is not None:
        return min(max(y.start + (at - y.clip_from) / y.speed, y.start), y.end) if y.shot.clip is x.shot.clip else y.start
    i = was.index(x)
    y = next((there[id(z.shot)] for z in was[i + 1:] + was[:i][::-1] if id(z.shot) in there), now[-1])
    return y.start


def picks_length(edit: Edit) -> float:
    """How long the video would be with "all the good moments", without changing the edit:
    every pick, each as long as it was picked, plus shots ticked by hand, minus shots unticked.
    With the cuts on the music, the lengths change a little, so it is worked out on a copy."""
    if edit.beat is not None or any(s.talk is not None or s.speed_set is not None for s in edit.shots):
        trial = replace(edit, shots=[copy.copy(s) for s in edit.shots], length_mode="picks")
        _reset_speeds(trial)
        _fit(trial)                  # (speeds don't change the length)
        return trial.total()
    must = [s for s in edit.shots if s.user is True]
    picks = sorted((s for s in edit.shots if s.user is None and s.kind == "pick"
                    and not (edit.hdr_only and s.clip.colour != "hlg")), key=lambda s: -s.priority)
    used = must + _different(edit, picks, must, mark=False)
    lengths = [s.length if s.locked else s.pick_end - s.pick_start for s in used]
    return sum(lengths) - edit.total_overlap(used)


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
            if m.talk is not None:
                s.talk, s.whole_talk, s.voices = m.talk, m.talk, res.said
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


def _in_order(edit: Edit, shots: list[EditShot]) -> list[EditShot]:
    """These shots in the order they would have in the video (see apply_order)."""
    if edit.order == "custom":
        at = {id(s): i for i, s in enumerate(edit.shots)}
        return sorted(shots, key=lambda s: at[id(s)])
    if edit.order == "buildup":
        return sorted(shots, key=lambda s: (s.score, s.clip.recorded, s.pick_start))
    return sorted(shots, key=lambda s: (s.clip.recorded, s.pick_start))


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
    if s.talk is not None or o.talk is not None:
        return False                                    # a sentence later, or something else than the face (picker.py)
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
    a0, b0 = max(a, lo), min(b, hi)          # (a moment picked from a clip's very first frame starts a little later)
    # (When the shot's own moment already carries on from its neighbour, both were wanted - by
    # hand - and that is left alone.)
    if prev is not None and not views.same(prev.clip, prev.end, shot.clip, a):
        t = _reach(lambda x: not views.same(prev.clip, prev.end, shot.clip, x), a, max(lo, b0 - reach))
        lo = max(lo, min(t, a))
    if nxt is not None and not views.same(shot.clip, b, nxt.clip, nxt.start):
        share = pending is not None and id(nxt) in pending
        t = _reach(lambda x: not views.same(shot.clip, x, nxt.clip, nxt.start), b,
                   min(hi, a0 + reach * (2 if share else 1)))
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
    """Cuts each shot in `free` from its clip at its length in the video (by id), in the order they were
    filmed, so neighbours from one clip never overlap and no two shots meet where the camera carried on."""
    order = sorted(free, key=lambda s: viewmod.real_time(s.clip, s.pick_start))
    for s in order:
        s.start, s.end = s.pick_start, s.pick_end
    # First each shot takes at most half the room towards the next (or the one filmed first would
    # take it all, leaving the next too little), then those still short take what is left.
    pending = set(map(id, order))
    for s in order:
        pending.discard(id(s))
        need = lengths[id(s)] * s.speed
        left, right = _bounds(s, chosen, views, need, pending)
        resize(s, need, left, right)
    if views is not None:
        for s in order:
            if _too_short(s, lengths[id(s)]):
                need = lengths[id(s)] * s.speed
                left, right = _bounds(s, chosen, views, need)
                resize(s, need, left, right)


def _too_short(s: EditShot, length: float) -> bool:
    """Whether a shot came out shorter than `length` in the video. (Its start and end are whole milliseconds.)"""
    return s.source_length < length * s.speed - 1e-3


def resize(shot: EditShot, length: float, left: float, right: float) -> None:
    """Grows or trims a shot to `length` seconds of its clip, towards whichever side has better footage."""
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
        if not s.fixed:
            top = min(hi, s.most_possible())
            limits[s] = [min(lo, top), top]
    for _round in range(10):
        lengths = {s: (s.length if s.fixed else min(max(s.pick_end - s.pick_start, limits[s][0]), limits[s][1]))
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
        short = [s for s in limits if _too_short(s, lengths[s])]
        if not short:
            return
        for s in short:
            limits[s][1] = s.length
            limits[s][0] = min(limits[s][0], s.length)


def fit(edit: Edit) -> None:
    """Chooses the shots and their lengths for the edit's length setting, then their speeds."""
    edit.held = False
    _reset_speeds(edit)
    _fit(edit)
    _speeds(edit)
    _mark_short(edit)


def _stays_in(edit: Edit, s: EditShot) -> bool:
    """In the video whatever Reelcut would choose: ticked by hand, or there already with a speed set by hand (a shot
    that is left out because its speed was changed would be a surprise)."""
    return s.user is True or (s.user is None and s.auto and s.speed_set is not None
                              and not (edit.hdr_only and s.clip.colour != "hlg"))


def _reset_speeds(edit: Edit) -> None:
    """Back to the clips' own speed, which the edit is fitted at, or to the speed the user set. A shot whose
    start and end were set by hand keeps its speed as it was: its length in the video follows from them."""
    for s in edit.shots:
        if s.speed_set is not None:
            s.speed, s.speed_why = s.speed_set, "hand"
        elif not s.locked:
            s.speed, s.speed_why = 1.0, ""
        s.speed_short, s.unsped = False, None


def _as_picked(edit: Edit) -> None:
    """The shots with a speed set by hand as long in the video as they were picked: they show more of their clip
    for it, or less - as far as there is footage."""
    act = edit.active()
    for s in act:
        if not s.fixed and s.speed_set is not None:
            need = (s.pick_end - s.pick_start) * s.speed
            resize(s, need, *_bounds(s, act, edit.views or viewmod.Views(), need))


def _mark_short(edit: Edit) -> None:
    """Finds the shots that are shorter than they were picked because their clip hasn't more footage for the speed
    set by hand."""
    act, views = edit.active(), edit.views or viewmod.Views()
    for s in act:
        L = s.pick_end - s.pick_start
        if s.fixed or s.speed_set is None or s.speed <= 1 or s.length >= L - 0.05:
            continue
        left, right = _bounds(s, act, views, L * s.speed)
        if (right - left) / s.speed < L - 0.05:
            s.speed_short, s.unsped = True, L


def transitions(edit: Edit, act: list[EditShot] | None = None) -> dict[int, tuple[float, float]]:
    """How much of its clip each shot in the video shows while it mixes with the one before it and the one after it,
    by id."""
    act = edit.active() if act is None else act
    d = [0.0] + [j.duration for j in edit.joins(act)] + [0.0]
    return {id(s): (d[k] * s.speed, d[k + 1] * s.speed) for k, s in enumerate(act)}


def _room_for_words(edit: Edit, shots: list[EditShot], placed: bool = False,
                    was: dict[int, tuple[float, float]] | None = None) -> None:
    """Makes the shots of someone talking, among those chosen for the video, longer by the transitions at their
    ends, as far as the clip and its other shots allow: nothing is said while two shots mix. `placed`: the shots
    are in the video's order already. `was` (what `transitions` told before a change): they are cut already too, and
    one whose transitions are as they were stays as it is."""
    if not any(s.talk is not None and not s.locked for s in shots):
        return
    act = shots if placed else _in_order(edit, shots)
    now = transitions(edit, act)

    def part(o: EditShot) -> tuple[float, float]:
        if was is None:
            return _span(o)
        gap = 0.0 if o.talk is not None else GAP
        return o.start - gap, o.end + gap
    for s in act:
        if s.talk is None or s.locked or was is not None and was.get(id(s)) == now[id(s)]:
            continue
        into, out = now[id(s)]
        near = [part(o) for o in act if o is not s and o.clip is s.clip]
        before = max([b for _, b in near if b <= s.talk.start + 1e-6], default=0.0)
        after = min([a for a, _ in near if a >= s.talk.end - 1e-6], default=s.clip.duration)
        s.start = min(s.talk.start, max(before, s.talk.start - into))
        s.end = max(s.talk.end, min(after, s.talk.end + out))


def _talks_that_fit(edit: Edit, free: list[EditShot], must: list[EditShot], room: float) -> list[EditShot]:
    """Which parts of someone talking go into a video of a set length, in `room` seconds: best first, each cut to
    whole sentences where it would take too much (EditShot.talk is then the part that is used)."""
    join = edit.style.overlap(edit.beat)        # (each is longer by its transitions: see _room_for_words)
    talks = sorted((s for s in free if s.talk is not None), key=lambda s: -s.priority)
    if not talks:
        return []
    room -= sum(s.length for s in must if s.talk is not None)
    out = []
    for s in talks:
        t = to_camera.shorten(s.talk, room - join, s.voices)
        if t is not None:
            s.talk, s.start, s.end = t, t.start, t.end
            room -= t.end - t.start + join
            out.append(s)
    return out


def _fit(edit: Edit) -> None:
    """Chooses the shots and cuts them (see the top of this file)."""
    L = edit.wanted_length()
    room = TALK_SHARE * L if L is not None else 0.0
    tried = []
    while True:
        missing, less_said = _fit_with(edit, L, room)
        tried.append((abs(missing), room))
        if missing <= 0.05 or not less_said or room >= L or len(tried) == 5:
            break
        room = min(L, room + max(missing, L / 10))      # too little else to show: then more is said
    best = min(tried)
    if best[0] < tried[-1][0] - 0.01:
        _fit_with(edit, L, best[1])


def _fit_with(edit: Edit, L: float | None, talk_room: float) -> tuple[float, bool]:
    """One try, for a video of `L` seconds (None: all the good moments) with `talk_room` seconds for someone
    talking to the camera. Returns how much shorter the video came out, and whether some of the talking didn't
    get in."""
    lo, hi = edit.style.lengths
    ideal = (lo + hi) / 2
    for s in edit.shots:
        if not s.locked:
            s.start, s.end = s.pick_start, s.pick_end
            if s.talk is not None:
                s.talk = s.whole_talk
    must = [s for s in edit.shots if _stays_in(edit, s)]
    free = [s for s in edit.shots if s.user is None and s not in must]
    if edit.hdr_only:
        # Footage in normal colour goes in only when ticked by hand (the video then can't be HDR).
        for s in free:
            if s.clip.colour != "hlg":
                s.auto = False
        free = [s for s in free if s.clip.colour == "hlg"]
    edit.shortfall, edit.unfit = 0.0, False
    edit.stretch = 1.0
    for s in edit.shots:
        s.carries_on = None
    if L is None:
        picks = sorted((s for s in free if s.kind == "pick"), key=lambda s: -s.priority)
        used = set(map(id, _different(edit, picks, must)))
        for s in free:
            s.auto = id(s) in used
        apply_order(edit)
        _room_for_words(edit, edit.active())
        _as_picked(edit)
        on_the_music(edit)
        return 0.0, False

    # The AI's picks first (best first), then the other footage only to fill the length; none
    # where the camera only carries on from a better shot.
    # Someone talking to the camera comes before all of them.
    talks = _talks_that_fit(edit, free, must, talk_room)
    ranked = _different(edit, talks + sorted((s for s in free if s.talk is None),
                                             key=lambda s: (s.kind != "pick", -s.priority)), must)
    less_said = any(s.talk is not None and (s not in talks or s.talk != s.whole_talk) for s in free)

    def reach(chosen: list[EditShot], lo: float, hi: float) -> tuple[float, float, float]:
        """The length these shots need together, and the least and the most they can be."""
        _room_for_words(edit, chosen)
        locked = sum(s.length for s in chosen if s.fixed)
        most = [s.most_possible() for s in chosen if not s.fixed]
        return (L + edit.total_overlap(chosen), locked + sum(min(lo, m) for m in most),
                locked + sum(min(hi, m) for m in most))

    def choose(lo: float, hi: float, spare: float = 0.0, extra_cost: float = EXTRA_COST) -> list[EditShot] | None:
        best, best_cost = None, None
        for k in range(len(ranked) + 1):
            chosen = must + ranked[:k]
            if not chosen:
                continue
            need, low, high = reach(chosen, lo, hi)
            locked = sum(s.length for s in chosen if s.fixed)
            unlocked = [s for s in chosen if not s.fixed]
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
        _room_for_words(edit, best)
        _distribute(best, L + edit.total_overlap(best), a, b, views)

    nearest = None
    for how, a, b, spare, f in tries:
        best = choose(a, b, spare, 0.0) if how == "stretch" else choose(a, b, spare)
        if best:
            use(best, a, b, f)
            off_by = abs(edit.total() - L)
            if off_by < 0.05:
                break
            if nearest is None or off_by < nearest[0]:
                nearest = off_by, (best, a, b, f)
    else:
        # Not enough usable footage for this length: use all of it, each shot as long as it can be.
        f = tries[-1][-1]
        best = must + ranked
        # Or no number of shots gives this length, as those ticked or set by hand are too long for it, or leave
        # less over than another shot needs: then as near to it as they come.
        off = {}
        for k in range(len(ranked) + 1):
            if must or k:
                need, low, high = reach(must + ranked[:k], lo, hi * f)
                off[k] = low - need if low > need else min(0.0, high - need)
        if off and max(off.values()) > 1e-6 and not any(abs(v) <= 1e-6 for v in off.values()):
            best = must + ranked[:min(off, key=lambda k: abs(off[k]))]
            edit.unfit = True
        use(best, lo, hi * f, f)
        if nearest and nearest[0] < abs(edit.total() - L):
            use(*nearest[1])
    apply_order(edit)
    # When there is too little footage for the length, the video is shorter: it then ends on a
    # beat too, rather than at the length it couldn't reach.
    on_the_music(edit, L if abs(edit.total() - L) < 0.05 else None)
    missing = L - edit.total()
    # (With talking left out there is enough to show: it just doesn't add up with whole sentences.)
    edit.unfit = (edit.unfit or less_said) and abs(missing) > 0.05
    edit.shortfall = missing if missing > 0.05 and not edit.unfit else 0.0
    return missing, less_said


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
    best = max((s for s in act if not s.fixed), key=lambda s: s.score, default=None)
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
    last_free = max((k for k, s in enumerate(act) if not s.fixed), default=-1)
    if end is not None and last_free >= 0:
        fixed = dict(fixed)
        fixed[last_free] = end - sum(act[k].length - D[k - 1] for k in range(last_free + 1, n))
    times_k, backs = [], []
    t_prev, c_prev = np.array([0.0]), np.array([0.0])
    for k, s in enumerate(act):
        d_in = D[k - 1] if k > 0 else 0.0
        start = t_prev - d_in                       # where shot k starts, for each way so far
        if s.fixed:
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
    if n == 0 or all(s.fixed for s in act):
        return False
    lo, hi = edit.style.lengths
    hi *= edit.stretch
    span = (end if end is not None else edit.total()) + 2 * hi
    before_order = list(edit.shots)
    before = {id(s): (s.start, s.end) for s in act}
    last_long = edit.length_mode == "song"

    def attempt(grid: np.ndarray, fixed: dict[int, float]) -> bool:
        act = edit.active()
        D = [j.duration for j in edit.joins(act)] + [0.0]
        want = [s.length for s in act]
        limit = [s.length if s.fixed else s.most_possible() for s in act]
        for _round in range(5):
            ends = _place(act, D, grid, b, want, limit, lo, hi, end, fixed, last_long)
            if ends is None:
                return False
            starts = [0.0] + [ends[k - 1] - D[k - 1] for k in range(1, n)]
            lengths = [e - st for st, e in zip(starts, ends)]
            free = [k for k, s in enumerate(act) if not s.fixed]
            _cut([act[k] for k in free], act, {id(act[k]): lengths[k] for k in free},
                 edit.views or viewmod.Views())
            short = [k for k in free if _too_short(act[k], lengths[k])]
            if not short:
                # Shots are cut to the millisecond: take up the rounding in video order, so it
                # can't add up over many shots.
                t = 0.0
                for k, s in enumerate(act):
                    if not s.fixed:
                        s.end = s.start + (ends[k] - t) * s.speed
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
                _room_for_words(edit, edit.active(), placed=True)      # (someone talking has other neighbours now)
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
        if s.fixed or s.speed_set is not None or id(s) not in before:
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


def _at_speed(s: EditShot, v: float, act: list[EditShot], views: viewmod.Views) -> None:
    """Plays a shot at just the speed the user set, for as long in the video as before (before another speed made
    it shorter, if one did). Where its clip hasn't the footage for that, it is as long as there is."""
    L = s.unsped or s.length
    need = L * v
    resize(s, need, *_bounds(s, act, views, need))
    short = s.source_length < need - 1e-3
    if not short:
        s.end = s.start + need
    s.speed, s.speed_why = v, "hand"
    s.speed_short, s.unsped = short, L if short else None


def own_sound(edit: Edit, s: EditShot) -> tuple[str, float, str]:
    """What is heard of a shot's own sound in the video ("speech", "all", or "off" when nothing is), how loud, and why
    nothing is: "none" (its clip has no sound), "silent" (the user wants it so), "unused" (the clips' sound isn't used),
    "speed" (Reelcut's slow motion, or sped up by it), "nobody" (only speech is used, and there is none in it). "soon": the
    clip hasn't been listened to yet, so whether there is speech in it isn't known."""
    if not s.clip.audio:
        return "off", 0.0, "none"
    kind, loud = soundmod.of_a_shot(edit.clip_sound, s.sound, s.volume, s.speed, s.speed_set is not None)
    if kind == "off":
        return kind, 0.0, "silent" if s.volume == 0 else "unused" if (s.sound or edit.clip_sound) == "off" else "speed"
    if kind == "speech":
        spans = (edit.speech or {}).get(s.clip.key)
        if spans is None:
            return kind, loud, "soon"
        if not any(a < s.end and s.start < b for a, b in spans):
            return "off", 0.0, "nobody"
    return kind, loud, ""


def set_volume_by_hand(edit: Edit, s: EditShot, v: float) -> None:
    """How loud the user wants a shot's own sound to be (0 = silent). One of which nothing was heard is heard then, and
    all of it: nobody speaks in it, or the clips' sound isn't used in this video."""
    s.volume = v
    if v > 0 and own_sound(edit, s)[2] in ("nobody", "unused"):
        s.sound = "all"


def choose_sound(edit: Edit, s: EditShot, kind: str | None) -> None:
    """What the user wants to hear of a shot's own sound: "speech", "all" or nothing ("off"); None for Reelcut's own
    choice."""
    if kind is None:
        s.sound = s.volume = None
    elif kind == "off":
        s.volume = 0.0
    else:
        s.volume = s.volume or None             # (it was silent)
        same = soundmod.of_a_shot(edit.clip_sound, None, s.volume, s.speed, s.speed_set is not None)[0] == kind
        s.sound = None if same else kind


def speaks(edit: Edit, s: EditShot) -> bool | None:
    """Whether someone is heard speaking in this part of the clip (a cough or a single word doesn't count).
    None when the clip hasn't been listened to yet."""
    if edit.clip_sound not in ("speech", "all") or not s.clip.audio:
        return False
    spans = (edit.speech or {}).get(s.clip.key)
    if spans is None:
        return None
    return sum(max(0.0, min(s.end, b) - max(s.start, a)) for a, b in spans) >= BRIEF


def _speeds(edit: Edit, shots: list[EditShot] | None = None) -> None:
    """Each shot's speed (or only that of `shots`), for the length the edit gave it (see speed.py): set by hand,
    or Reelcut's slow motion and speeding up when they are on. Slow motion goes first, as it frees footage.
    Shots from clips filmed at 100 or 120 fps are slowed when that is chosen, whatever the picture does.

    A shot in which someone speaks keeps its own speed, as its sound isn't heard at one of Reelcut's; so does one
    whose clip hasn't been listened to yet. (The user can choose to slow the 100 and 120 fps ones all the same, and set
    any shot to any speed: then its sound is heard.)"""
    act = edit.active()
    views = edit.views or viewmod.Views()
    motions = edit.motions or {}
    plans = []
    for s in act if shots is None else shots:
        if s.fixed:
            continue
        if s.speed_set is not None:
            if abs(s.speed - s.speed_set) > 1e-6:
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
            _at_speed(s, v, act, views)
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


# --- changes made by hand --------------------------------------------------------------------------
NEAR = 0.04          # a cut this near its beat (seconds) can't be told from one on it, so no shot is changed for it:
                     # a song's beats are never quite even, and the cuts move along them when a shot is pulled
ON_IT = 0.05         # ... and a cut this near one was meant to be on it


def by_hand(edit: Edit, shot: EditShot | None, change, afresh: bool = False) -> None:
    """Makes a change the user asked for (`change()`), to `shot` or to the order, and leaves every other shot
    as it is: the video gets longer or shorter. A shot ticked in comes in as long as it was picked; so does
    `shot` with `afresh` (handed back to Reelcut).

    With the cuts on the beat, the shots are whole beats long and so is what a yellow bar changes
    (beat_lengths), so the later cuts move from beat to beat. Where something is left over all the same
    (another shot comes first now, or the song's beats aren't even), the next shot Reelcut may change takes it
    up, half a beat at most. So does the shot that was the last one, when there is one after it now: the video ended
    where it was to end, but this is a cut."""
    on_beat, mixed = _on_a_beat(edit), transitions(edit)
    act = edit.active()
    there, last = {id(s) for s in act}, act[-1:]
    speed = shot.speed if shot is not None else 1.0
    change()
    if afresh and shot is not None:
        there.discard(id(shot))
    if edit.order in ("time", "buildup"):
        apply_order(edit)
    act = edit.active()
    if afresh and shot is not None:
        mixed.pop(id(shot), None)
    _room_for_words(edit, act, placed=True, was=mixed)      # (other transitions may be at the ends of someone talking)
    new = [s for s in act if id(s) not in there and not s.fixed]
    for s in new:
        _move_clear(s, act)
    if shot is not None and shot.enabled:
        for o in act:                       # (a neighbour shows the footage next to it instead, for as long)
            if o is not shot and not o.fixed:
                _move_clear(o, act, shot)
    _speeds(edit, [s for s in new if not s.speed_why or s.speed_set is not None])
    own = {id(shot)} if shot is not None and shot.locked and abs(shot.speed - speed) > 1e-6 else set()
    _settle(edit, on_beat | {id(s) for s in new + (last if last != act[-1:] else [])}, own)
    _follow(edit)


def keep(edit: Edit, beats_moved: bool = False, mixed: dict[int, tuple[float, float]] | None = None,
         only: list[EditShot] | None = None) -> None:
    """A held edit after an option changed, or something about the clips became known: every shot keeps its
    length in the video, and only the speeds are decided again. A shot whose speed comes out as it was goes on
    showing just the same part of its clip. When the beats aren't where they were (another song, a nudge), each
    cut goes to the beat nearest to it. `mixed`: what `transitions` told before the option changed (with music they
    last whole beats). `only`: the shots whose speed may change (all of them)."""
    act = edit.active()
    views = edit.views or viewmod.Views()
    on_beat, long = _on_a_beat(edit), [s.length for s in act]
    was = {id(s): (s.start, s.end, s.speed) for s in act}
    for s in act if only is None else [s for s in act if s in only]:
        if not s.fixed and s.speed_set is None and s.speed_why and not (s.speed_why == "beat" and edit.beat_speed):
            if _set_speed(s, 1.0, act, views):
                s.speed_why = ""
    _speeds(edit, None if only is None else [s for s in act if s in only])
    same = [s for s in act if s.speed == was[id(s)][2]]
    while True:                             # (not where a shot with a new speed shows that footage now)
        ids = {id(s) for s in same}
        clear = [s for s in same if not any(o.clip is s.clip and o.start < was[id(s)][1] and was[id(s)][0] < o.end
                                            for o in act if id(o) not in ids)]
        if len(clear) == len(same):
            break
        same = clear
    for s in same:
        s.start, s.end, s.speed = was[id(s)]
    if mixed is not None:
        _room_for_words(edit, act, placed=True, was=mixed)
    if beats_moved:
        _settle(edit, set(map(id, act)), near=0.0)
    elif any(abs(s.length - L) > 1e-6 for s, L in zip(act, long)):
        _settle(edit, on_beat)              # (one saved by an older version now plays at just the speed set for it)
    _follow(edit)


def set_speed_by_hand(edit: Edit, s: EditShot, v: float | None) -> None:
    """The speed the user chose for a shot, or None for Reelcut's own choice. A shot set by hand, or of someone
    talking, goes on showing the same part of its clip, so it gets longer or shorter; any other keeps its length
    in the video, if its clip has the footage."""
    s.speed_set = v
    if s.fixed:
        s.speed, s.speed_why = (v, "hand") if v is not None else (1.0, "")
        s.speed_short, s.unsped = False, None
        return
    act, views = edit.active(), edit.views or viewmod.Views()
    _at_speed(s, 1.0 if v is None else v, act, views)
    if v is None:
        s.speed_why, s.speed_short, s.unsped = "", False, None
        if s.enabled:
            _speeds(edit, [s])


def pull(s: EditShot, start: float, end: float) -> None:
    """Sets a shot's start and end by hand (and so puts it in the video)."""
    if not s.locked:
        s.unpulled = (s.start, s.end, s.speed, s.speed_why)
    s.start, s.end, s.locked = start, end, True
    s.speed_short, s.unsped = False, None
    if s.user is None:
        s.user = True


def let_go(s: EditShot) -> None:
    """Hands a shot's start and end back to Reelcut: as they were before they were set by hand. (A part the user
    chose goes back to how it was chosen: Reelcut has no better idea of it.)"""
    if s.kind == "hand":
        s.start, s.end = s.pick_start, s.pick_end
        return
    s.locked = False
    if s.unpulled is not None:
        (s.start, s.end, s.speed, s.speed_why), s.unpulled = s.unpulled, None
        if s.speed_why == "hand" and s.speed_set is None:       # (that speed was taken back meanwhile)
            s.end, s.speed, s.speed_why = s.start + (s.end - s.start) / s.speed, 1.0, ""
    else:
        s.start, s.end, s.speed, s.speed_why = s.pick_start, s.pick_end, 1.0, ""


def another_part(beside: EditShot, start: float, end: float, description: str = "", still: Path | None = None) -> EditShot:
    """A shot of another part of the same clip as `beside`, chosen by the user (put_in takes it into the edit)."""
    of = [float(v) for t, v in zip(beside.times, beside.scores) if start <= t <= end]
    s = EditShot(beside.clip, start, end, sum(of) / len(of) if of else beside.score, description, [], [],
                 still if still is not None else beside.still, "hand", beside.times, beside.scores)
    s.user = s.locked = True
    if beside.speed_why == "rate":                  # (its clip plays at half speed: so does this part of it)
        s.speed, s.speed_why = beside.speed, "rate"
    return s


def put_in(edit: Edit, new: EditShot, beside: EditShot) -> None:
    """Puts another part of a clip beside the shot it was chosen from, in the order they were filmed. The user
    wants both, so the clip's other shots in the video stay in as well: Reelcut would leave out one that the camera
    only carries on from, the next time it chooses."""
    for s in edit.active():
        if s.clip is new.clip:
            s.user = True
    edit.shots.insert(edit.shots.index(beside) + (new.start > beside.start), new)


def beat_lengths(edit: Edit, s: EditShot) -> np.ndarray | None:
    """How long a shot can be in the video for the cut after it to land on a beat; None when the cuts aren't
    on the music. The last shot of a video that matches the song can end just with it."""
    beat = edit.beat
    if beat is None:
        return None
    most = s.clip.duration / s.speed
    act = edit.active()
    if s not in act:
        return beat * np.arange(1, int(most / beat) + 1)
    start = edit.starts()[act.index(s)]
    grid = edit.beats.grid("beat", start + most)
    ends, song = grid[grid > start + 0.1], edit.music_length if edit.length_mode == "song" else None
    if s is act[-1] and song and start + 0.1 < song <= start + most:
        ends = np.sort(np.append(ends[np.abs(ends - song) > beat / 2], song))
    return ends - start


def touched(s: EditShot) -> bool:
    """Whether the user has done something to this shot: ticked it or not, pulled it, or given it a look, a speed or a
    sound."""
    return (s.user is not None or s.locked or bool(s.warmth) or bool(s.blacks)
            or any(v is not None for v in (s.exposure, s.window_at, s.speed_set, s.sound, s.volume, s.steadied)))


def carry_over(edit: Edit, old: Edit, clips: list[Clip] | None = None) -> None:
    """What the user set by hand in `old`, put on `edit`: the moments of its clips, picked again for other shot lengths or
    other words to look for. A shot ticked or trimmed by hand stays in just as it was; one left out stays out; and shots
    that were dragged into an order of their own keep it. `clips`: those of `edit`, if they aren't just the same (the
    changes to the shots of any other clip go with it)."""
    here = {c.path: c for c in clips} if clips is not None else None
    used: set[int] = set()
    for o in old.shots:
        clip = o.clip if here is None else here.get(o.clip.path)
        if clip is None or not touched(o) or clip is not o.clip and o.end > clip.duration:   # (another, shorter file now)
            continue

        def shared(s):
            return min(s.pick_end, o.end) - max(s.pick_start, o.start)
        near = max((s for s in edit.shots if s.clip is clip and id(s) not in used), key=shared, default=None)
        if near is not None and shared(near) < 0.5 * min(o.source_length, near.pick_end - near.pick_start):
            near = None
        if near is None and o.user is not True:
            continue
        if near is None or o.locked:
            # As it was, start and end included. (Another moment picked from the same footage is then left
            # out by itself, as one that only carries on from it.)
            at = edit.shots.index(near) if near is not None else len(edit.shots)
            if clip is not o.clip:                  # (read anew: `old` keeps its own shot)
                like = near or next((s for s in edit.shots if s.clip is clip), o)
                o = copy.copy(o)
                o.clip, o.times, o.scores = clip, like.times, like.scores
                o.still = near.still if near is not None else o.still
            edit.shots[at:at + (near is not None)] = [o]
            o.repeat_of = o.carries_on = o.unpulled = None      # (they are about the shots before)
            for s in edit.shots:
                if near is not None and s.repeat_of is near:
                    s.repeat_of = o
            used.add(id(o))
            continue
        for name in ("user", "exposure", "window_at", "warmth", "blacks", "speed_set", "sound", "volume", "steadied"):
            setattr(near, name, getattr(o, name))
        used.add(id(near))
    if old.order == "custom":
        _order_as(edit, old)
    apply_order(edit)


def _order_as(edit: Edit, old: Edit) -> None:
    """The shots in the order the user gave them in `old`: each at the place of the one that showed most of the same
    footage there, and any other right after the one filmed before it."""
    def place(s: EditShot) -> int | None:
        if s in old.shots:
            return old.shots.index(s)
        shared = [(min(o.end, s.pick_end) - max(o.start, s.pick_start), -i) for i, o in enumerate(old.shots)
                  if o.enabled and o.clip.path == s.clip.path]
        most, i = max(shared, default=(0.0, 0))
        return -i if most > 0 else None
    places = {id(s): place(s) for s in edit.shots}
    others = [s for s in edit.shots if places[id(s)] is None]
    edit.shots = sorted((s for s in edit.shots if places[id(s)] is not None), key=lambda s: (places[id(s)], *_filmed(s)))
    _put_between(edit, others, {id(s) for s in edit.shots})
    edit.order = "custom"


def _filmed(s: EditShot) -> tuple:
    return s.clip.recorded, s.pick_start


def _put_between(edit: Edit, new: list[EditShot], among: set[int]) -> None:
    """Puts these shots in the list, whatever order that is in: each right after the one filmed last before it, of
    those in `among` (ids), or before the first one filmed later."""
    among = set(among)
    for s in sorted(new, key=_filmed):
        known = [(_filmed(o), i) for i, o in enumerate(edit.shots) if id(o) in among]
        before = max((x for x in known if x[0] <= _filmed(s)), default=None)
        after = min(known, default=None)
        edit.shots.insert(before[1] + 1 if before else after[1] if after else len(edit.shots), s)
        among.add(id(s))


def bring_in(edit: Edit, fresh: Edit, had: set[str], now: set[str]) -> list[EditShot]:
    """Other clips for an edit. `fresh` is one made anew of all its clips; `had`: the keys of those it was made of until
    now, `now`: of those it is made of from now on. Its own shots stay just as they are (but those of clips that are
    gone, go), and what `fresh` found in the clips that are new to it is put beside them: in its place, but not in the
    video yet (choose_new). Returns those new shots."""
    def key(s):
        return s.clip.key, round(s.pick_start, 2), round(s.pick_end, 2)
    edit.shots = [s for s in edit.shots if s.clip.key in now]
    own = {key(s): s for s in edit.shots}
    new = [s for s in fresh.shots if s.clip.key not in had]
    # Which of the new ones show the same as one that is there? In `fresh` the better one of them counts; here the one
    # that is in the video already does.
    for s in fresh.shots:
        best = s.repeat_of
        if best is None or (s.clip.key in had) == (best.clip.key in had):
            continue
        if best.clip.key in had:
            s.repeat_of = own.get(key(best))
            if s.repeat_of is None:             # (it isn't in this edit)
                s.kind = "pick"
        elif best.kind == "pick" and key(s) in own and own[key(s)].enabled:
            best.kind, best.repeat_of = "repeat", own[key(s)]
    for s in new:
        if s.repeat_of is not None and s.repeat_of.kind == "repeat" and s.repeat_of.repeat_of is not None:
            s.repeat_of = s.repeat_of.repeat_of
        s.auto = False
    _put_between(edit, new, {id(s) for s in edit.active()})
    return new


def choose_new(edit: Edit, new: list[EditShot]) -> None:
    """Takes the best of these shots, from clips that are new to the edit, into the video. All the good moments, if that is
    what the video is made of. In one of a set length only the best few of the others are: it is as strict with these
    then (but at least one goes in, and all that someone says to the camera)."""
    ids = {id(s) for s in new}
    others = [s for s in edit.shots if id(s) not in ids and s.kind == "pick" and s.talk is None and s.user is not False]
    good = [s for s in new if s.kind == "pick" and not (edit.hdr_only and s.clip.colour != "hlg")]
    good = _different(edit, sorted(good, key=lambda s: (s.talk is None, -s.priority)), edit.active())
    if edit.length_mode != "picks" and others:
        talks = [s for s in good if s.talk is not None]
        rest = [s for s in good if s.talk is None]
        n = round(len(rest) * sum(s.enabled for s in others) / len(others))
        good = talks + rest[:max(n, 0 if talks else 1)]
    for s in good:
        s.auto = True


def _follow(edit: Edit) -> None:
    """The shots stay as they are and the video is as long as they make it; the length that was set goes by that. One
    that is pinned down is still what is wanted, and so is the song's: what the video is short of it is told."""
    edit.held = True
    if edit.length_mode == "target" and not edit.pinned and edit.active():
        edit.target = edit.total()
    tell_length(edit)


def tell_length(edit: Edit) -> None:
    """Whether the video is shorter or longer than it was to be, with the shots it has now."""
    L = edit.wanted_length()
    missing = L - edit.total() if L and edit.active() else 0.0
    edit.shortfall, edit.unfit = missing if missing > 0.05 else 0.0, missing < -0.05


def _on_a_beat(edit: Edit) -> set[int]:
    """The shots (ids) whose end is on a beat of the music."""
    if edit.beat is None:
        return set()
    act = edit.active()
    grid = edit.beats.grid("beat", edit.total() + 2 * edit.beat)
    if not len(grid):
        return set()
    return {id(s) for s, start in zip(act, edit.starts()) if np.abs(grid - (start + s.length)).min() <= ON_IT}


def _move_clear(s: EditShot, act: list[EditShot], of: EditShot | None = None) -> None:
    """When a shot shows footage that another one (or just `of`) shows too, it moves along its clip to the nearest
    footage that is free, as long as before. It stays where it is when there is none within its own length."""
    near = [o for o in act if o is not s and o.clip is s.clip]
    if not any(o.start < s.end and s.start < o.end for o in (near if of is None else [of]) if o in near):
        return
    need, edge, free = s.source_length, MARGIN, []
    for o in sorted(near, key=lambda o: o.start):
        free.append((edge, o.start - GAP))
        edge = max(edge, o.end + GAP)
    free.append((edge, s.clip.duration - MARGIN))
    starts = [min(max(s.start, a), b - need) for a, b in free if b - a >= need]
    best = min(starts, key=lambda a: abs(a - s.start), default=None)
    if best is not None and abs(best - s.start) < need:
        s.start, s.end = best, best + need


def _settle(edit: Edit, which: set[int], own: set[int] = frozenset(), near: float = NEAR) -> None:
    """Puts the cuts back on the beat after a change, by as little as it takes: going through the video, each shot
    in `which` (ids) ends on the beat nearest to where it would end, if that is further off than `near`. Shots set
    by hand keep their length, except those in `own`."""
    if edit.beat is None:
        return
    act = edit.active()
    D = [j.duration for j in edit.joins()] + [0.0]
    grid = edit.beats.grid("beat", edit.total() + (len(act) + 2) * edit.beat)
    start = 0.0
    for k, s in enumerate(act):
        if len(grid) and (id(s) in own or id(s) in which and not s.fixed):
            least = max(0.5, (D[k - 1] if k else 0.0) + D[k] + 0.2)      # room for the transitions at both ends
            off = np.abs(grid - (start + s.length))
            for end in grid[np.argsort(off)[:3]] if off.min() > near else ():
                if end - start >= least - 1e-6 and _set_length(s, float(end - start), act):
                    break
        start += s.length - D[k]


def _set_length(s: EditShot, length: float, act: list[EditShot]) -> bool:
    """Gives a shot this length in the video by moving its end, and its start where the end can't go further.
    False (and nothing changed) when its clip has no footage for it."""
    more = length * s.speed - s.source_length
    if more > 0:
        near = [o for o in act if o is not s and o.clip is s.clip]
        after = max(0.0, min([o.start - GAP for o in near if o.start >= s.end] + [s.clip.duration - MARGIN]) - s.end)
        before = max(0.0, s.start - max([o.end + GAP for o in near if o.end <= s.start] + [MARGIN]))
        if more > after + before + 1e-9 and more > ON_IT:
            return False
        s.start = max(0.0, s.start - min(before, max(0.0, more - after)))
    s.end = s.start + length * s.speed
    return True
