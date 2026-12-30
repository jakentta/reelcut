"""Combining the AI's scores and the technical checks, and picking the best moments."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

from . import to_camera
from .ai import NOBODY_THERE, Verdict
from .media import Clip
from .stills import Stills
from .technical import StillCheck, TechVerdict, frozen, judge
from .views import APART, SOON

MIN_SCORE = 4.5        # a clip whose best moment scores below this is left out
SECOND_MOMENT = 6.0    # a further moment from the same clip must score at least this...
SECOND_SHARE = 0.9     # ...and, in a clip under two minutes, at least this share of the clip's best
SECOND_MIN_CLIP = 40.0 # only clips at least this long can give two moments (and from two minutes on, one more
                       # for every further minute: a camera left running for long films more than two things)
BESIDE = 0.5           # other moments stay this many seconds off someone talking to the camera (as edit.GAP)
MAX_REPEATS = 2        # keep at most this many moments showing the same thing

# How much each problem the AI reports lowers the score (take-off, propellers and blocked views
# already cap the AI's score at 1).
PROBLEM_FACTORS = {
    "ground close up (not a planned top-down view)": 0.6,
    "mostly sky": 0.7,
    "horizon tilted": 0.85,
    "blurry": 0.7,
    "too dark": 0.85,
    "too bright": 0.9,
    "camera turning or tilting quickly": 0.8,
    "nothing in particular to see": 0.8,
    # ... in footage not filmed from a drone (a covered lens caps the score at 1 as well)
    "camera swinging round or pointing at nothing": 0.8,
    NOBODY_THERE: 0.8,
}

TALK_SCORE = 7.0       # someone talking to the camera counts for at least this much, whatever the AI gives the picture


@dataclass
class Group:
    start: float          # the stills' span: from half a step before the first to half after the last
    end: float
    indices: list[int]    # which stills the AI was shown
    verdict: Verdict | None = None


@dataclass
class Moment:
    clip: Clip
    start: float
    end: float
    score: float
    description: str
    problems: list[str]
    notes: list[str]
    best_still: Path
    stills: list[Path]                 # start, middle, end
    repeat_of: "Moment | None" = None
    similar: list[tuple[str, float, float]] = field(default_factory=list)
    talk: to_camera.Talk | None = None   # someone talks to the camera in it, and what is said when

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class ClipResult:
    clip: Clip
    times: list[float]
    scores: list[float]                # combined, 0-10, per still
    groups: list[Group]
    tech: list[TechVerdict]
    moments: list[Moment] = field(default_factory=list)
    skipped: str = ""
    faces: list[bool] = field(default_factory=list)            # per still: someone near has their face to the camera
    talks_found: list[to_camera.Talk] = field(default_factory=list)   # where someone talks to it
    talks: list[to_camera.Talk] = field(default_factory=list)  # ... and those that are moments of their own
    said: list[tuple[float, float]] = field(default_factory=list)   # where any voice is heard
    frozen: list[tuple[float, float]] = field(default_factory=list)     # where the picture stands still (technical.py)


def plan_groups(clip: Clip, stills: Stills, every: float, size: int) -> list[Group]:
    """Which stills the AI looks at: one every `every` seconds, `size` at a time."""
    picks, t = [], 0.0
    while t <= clip.duration - 0.2:
        i = stills.nearest(t)
        if not picks or i != picks[-1]:
            picks.append(i)
        t += every
    groups = []
    for k in range(0, len(picks), size):
        idx = picks[k:k + size]
        # Each group starts exactly where the previous one ends (halfway between their stills),
        # so every moment of the clip belongs to exactly one group.
        start = 0.0 if not groups else groups[-1].end
        if k + size < len(picks):
            end = (stills.times[idx[-1]] + stills.times[picks[k + size]]) / 2
        else:
            end = clip.duration
        groups.append(Group(start, end, idx))
    return groups


def _look_faces(stills: Stills, groups: list[Group]) -> tuple[list[float], list[bool], list[bool], list[bool]]:
    """What the AI said of each still it was shown: its time, whether someone near has their face to the
    camera, whether they could be speaking to it, and whether they seem to be. They could when the face is there in
    every still of that look (in one or two of three it was often somebody far off) and not under water."""
    times, faces, could, speaking = [], [], [], []
    for g in groups:
        v = g.verdict
        for k, i in enumerate(g.indices):
            on = bool(v and k < len(v.faces) and v.faces[k])
            times.append(stills.times[i])
            faces.append(on)
            could.append(on and all(v.faces) and not any(w in v.description.lower() for w in ("underwater", "under water")))
            speaking.append(on and v.speaking)
    return times, faces, could, speaking


def score_clip(clip: Clip, stills: Stills, checks: list[StillCheck], tech: list[TechVerdict],
               groups: list[Group], said: list[tuple[float, float]] | None = None) -> ClipResult:
    """The score of every still, and where someone talks to the camera. `said`: where a voice is heard in the clip."""
    faces, talks = [], []
    if any(g.verdict and g.verdict.faces for g in groups):       # (the question for footage not from a drone)
        times, near, could, speaking = _look_faces(stills, groups)
        at = np.abs(np.array(stills.times)[:, None] - np.array(times)[None, :]).argmin(axis=1)
        faces = [near[k] for k in at]
        tech = judge(checks, drone=False, faces=faces) if checks else tech
        talks = to_camera.find(said or [], to_camera.looks(times, speaking, clip.duration),
                               to_camera.looks(times, could, clip.duration), clip.duration)
    scores = []
    for i, t in enumerate(stills.times):
        g = [g for g in groups if g.start <= t][-1] if t >= groups[0].start else groups[0]
        v = g.verdict
        s = float(v.interest) if v else 0.0
        if v:
            for p in v.problems:
                s *= PROBLEM_FACTORS.get(p, 1.0)
        s *= tech[i].factor
        scores.append(min(10.0, s))
    still = frozen(checks, clip.duration)
    scores = [0.0 if any(a <= t <= b for a, b in still) else s for t, s in zip(stills.times, scores)]
    return ClipResult(clip, list(stills.times), scores, groups, tech, faces=faces, talks_found=talks, said=list(said or []),
                      frozen=still)


class Stretches:
    """Every stretch of a clip that could be a shot: lo to hi seconds long, in half seconds, starting at a
    still. Worked out once, so that looking for one more takes no time, even in a clip of half an hour."""

    def __init__(self, res: ClipResult, lo: float, hi: float):
        times, scores = np.array(res.times), np.array(res.scores)
        starts, self.duration = np.maximum(0.0, times - 0.25), res.clip.duration
        found = [np.zeros((0, 6))]
        for k, length in enumerate(np.arange(lo, hi + 0.01, 0.5)):
            ends = starts + length
            a, b = np.searchsorted(times, starts), np.searchsorted(times, ends)      # its stills: a up to b
            b[ends > self.duration + 0.01] = 0
            for n in np.unique(b - a):
                if n < 2:
                    continue
                i = np.flatnonzero(b - a == n)
                inside = scores[a[i][:, None] + np.arange(n)]
                # Mostly the average, but one bad moment inside drags the whole stretch down.
                score = 0.7 * inside.mean(axis=1) + 0.3 * inside.min(axis=1)
                prefer = score * (1 + 0.025 * (length - lo))       # a little preference for longer shots
                found.append(np.stack([prefer, score, starts[i], ends[i], i, np.full(len(i), k)], axis=1))
        every = np.concatenate(found)
        # The best first; of equally good ones the earliest, and then the shortest.
        self.every = every[np.lexsort((every[:, 5], every[:, 4], -every[:, 0]))]
        self.keep_from([], 0)

    def keep_from(self, taken, apart: float) -> None:
        """From now on only what lies at least `apart` seconds from each (score, start, end) in `taken`."""
        self.free = np.ones(len(self.every), bool)
        for _, a, b in taken:
            self.block(a - apart, b + apart)

    def block(self, start: float, end: float) -> None:
        """From now on nothing that overlaps start..end."""
        self.free &= ~((self.every[:, 2] < end) & (self.every[:, 3] > start))

    def best(self):
        """(score, start, end) of the best one left, or None."""
        left = np.flatnonzero(self.free)
        if not len(left):
            return None
        _, score, start, end, *_ = self.every[left[0]]
        return float(score), start, min(end, self.duration)


def _describe(res: ClipResult, start: float, end: float) -> Verdict | None:
    overlap = [(min(end, g.end) - max(start, g.start), g) for g in res.groups if g.verdict]
    overlap = [o for o in overlap if o[0] > 0]
    if not overlap:
        return None
    # The group that overlaps most; ties go to the higher-scoring one.
    return max(overlap, key=lambda o: (round(o[0], 1), o[1].verdict.interest))[1].verdict


def most_moments(duration: float) -> int:
    """How many moments a clip this long can give: 1 under 40 s, 2 under two minutes, then 1 more a minute."""
    return 1 if duration < SECOND_MIN_CLIP else max(2, int(duration // 60) + 1)


def _beside_talks(res: ClipResult, lengths: tuple[float, float]) -> Stretches:
    """The stretches left beside the parts where someone talks to the camera, which are taken as they are. One
    that only goes on from them doesn't count either: the same face, just before or after. And none in which the
    picture stands still."""
    out = Stretches(res, *lengths)
    for a, b in res.frozen:                # (it may have begun just after the still before)
        out.block(max((t for t in res.times if t < a), default=0.0), b)
    if not res.talks or not len(out.every):
        return out
    start, end = out.every[:, 2], out.every[:, 3]
    a, b = np.searchsorted(res.times, start), np.searchsorted(res.times, end)
    upto = np.concatenate([[0], np.cumsum(res.faces)])
    same_face = upto[b] - upto[a] >= 0.5 * np.maximum(1, b - a)
    for t in res.talks:
        out.block(t.start - BESIDE, t.end + BESIDE)
        out.free &= ~(same_face & (start < t.end + SOON) & (end > t.start - SOON))
    return out


def pick_moments(res: ClipResult, stills: Stills, lengths: tuple[float, float] = (4.0, 8.0),
                 talking: bool = True) -> None:
    """Picks a clip's best moment (more in a long clip, see most_moments), each between the shortest and
    longest shot length in seconds. With `talking`, all the parts where someone talks to the camera as well,
    each as long as what is said, and the best moment is then one of what else there is."""
    lo, hi = lengths
    clip = res.clip
    res.talks = list(res.talks_found) if talking else []
    for t in res.talks:
        res.moments.append(talk_moment(res, stills, t))
    if clip.duration < lo:
        if not res.moments:
            res.skipped = f"shorter than the shortest shot ({lo:g} s)"
        return
    stretches = _beside_talks(res, lengths)
    free = stretches.free.copy()
    first = stretches.best()
    if res.moments and (first is None or first[0] < SECOND_MOMENT - 1e-9):
        return                         # (beside the talking it is a further moment, so it has to be a good one)
    if first is None or first[0] < MIN_SCORE:
        best = first[0] if first else 0
        res.skipped = (f"nothing good enough (best stretch scored {best:.1f} of 10)" if first or not res.frozen else
                       "the camera filmed only a picture that stands still in most of it")
        return
    most, found, looks = most_moments(clip.duration), [first], {}

    def look(w):
        inside = [i for i, t in enumerate(res.times) if w[1] <= t < w[2]]
        f = stills.files[max(inside, key=lambda i: res.scores[i])]
        if f not in looks:
            looks[f] = _signature(f)
        return looks[f]
    # A further moment must be well apart from the others and show something different. A clip of two minutes
    # or more is like several clips: there a moment only has to be good in itself, not nearly as good as the
    # clip's best one; when one looks like another the search goes on; and it looks first for moments so far
    # apart that any two of them can follow each other in the video (views.py).
    # (A hair less than 6: a stretch of nothing but sixes adds up to 5.999999999999999.)
    enough = SECOND_MOMENT - 1e-9 if most > 2 else max(SECOND_MOMENT, SECOND_SHARE * first[0])
    for apart in (APART, 8.0) if most > 2 else (8.0,):
        stretches.keep_from(found, apart)
        stretches.free &= free
        while len(found) < most:
            w = stretches.best()
            if w is None or w[0] < enough:
                break
            if all(picture_similarity(look(f), look(w)) < 0.8 for f in found):
                found.append(w)
                stretches.block(w[1] - apart, w[2] + apart)
            elif most > 2:
                stretches.block(w[1], w[2])
            else:
                break
    for raw, start, end in sorted(found, key=lambda f: f[1]):
        res.moments.append(make_moment(res, stills, start, end, raw))
    res.moments.sort(key=lambda m: m.start)


def talk_moment(res: ClipResult, stills: Stills, t: to_camera.Talk) -> Moment:
    """The shot of a part where someone talks to the camera."""
    inside = [s for s, x, f in zip(res.scores, res.times, res.faces) if t.start <= x < t.end and f]
    m = make_moment(res, stills, t.start, t.end, max(TALK_SCORE, float(np.mean(inside))) if inside else TALK_SCORE)
    m.start, m.end, m.talk = t.start, t.end, t
    # Its picture and its words: a look at someone speaking, rather than whatever is in the middle of it. Best one
    # with more of the same before and after, as the camera may be swinging to the face or away from it.
    speaks = [bool(g.verdict and g.verdict.speaking and any(g.verdict.faces)) for g in res.groups]
    looks = [k for k, g in enumerate(res.groups) if speaks[k] and g.start < t.end and g.end > t.start]
    if looks:
        def how_good(k: int) -> tuple:
            g = res.groups[k]
            return (all(g.verdict.faces), sum(speaks[max(0, k - 1):k + 2]), g.verdict.interest,
                    min(g.end, t.end) - max(g.start, t.start))
        g = res.groups[max(looks, key=how_good)]
        m.description, m.problems = g.verdict.description, g.verdict.problems
        shown = [i for i, f in zip(g.indices, g.verdict.faces) if f and t.start <= res.times[i] <= t.end]
        if shown:
            m.best_still = stills.files[shown[len(shown) // 2]]
    return m


def make_moment(res: ClipResult, stills: Stills, start: float, end: float, raw: float) -> Moment:
    inside = [i for i, t in enumerate(res.times) if start <= t < end] or [stills.nearest((start + end) / 2)]
    best_i = max(inside, key=lambda i: res.scores[i])
    v = _describe(res, start, end)
    notes = sorted({n for i in inside for n in res.tech[i].notes})
    return Moment(
        clip=res.clip, start=round(start, 2), end=round(end, 2), score=round(raw, 2),
        description=v.description if v else "", problems=v.problems if v else [], notes=notes,
        best_still=stills.files[best_i],
        stills=[stills.files[inside[0]], stills.files[inside[len(inside) // 2]], stills.files[inside[-1]]])


EXTRA_MIN_SCORE = 4.0


def more_moments(res: ClipResult, stills: Stills, lengths: tuple[float, float],
                 taken: list[tuple[float, float]]) -> list[Moment]:
    """Further good stretches of a clip, apart from the ones already taken: up to 3, in clips of two
    minutes or more one for every half a minute. Used only when a longer video needs more footage than
    the main picks give."""
    lo, hi = lengths
    if res.skipped or res.clip.duration < lo:
        return []
    stretches = _beside_talks(res, lengths)
    # Spaced so that any two could follow each other: closer than views.SOON, the camera has
    # always just carried on (and edit.py would only ever use one of them).
    talks = {(t.start, t.end) for t in res.talks}
    for a, b in taken:
        if (a, b) not in talks:
            stretches.block(a - SOON, b + SOON)
    out = []
    for _ in range(max(3, int(res.clip.duration // 30))):
        w = stretches.best()
        if w is None or w[0] < EXTRA_MIN_SCORE:
            break
        out.append(make_moment(res, stills, w[1], w[2], w[0]))
        stretches.block(w[1] - SOON, w[2] + SOON)
    return out


# --- leaving out repeats ------------------------------------------------------------------------
_STOP = set("a an the of in on at and with from by to over through under above below into its is "
            "are seen view aerial drone shot field fields".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP and len(w) > 2}


def _signature(path: Path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    small = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = (gray - gray.mean()) / (gray.std() + 1e-6)
    return hist, gray


def picture_similarity(a, b) -> float:
    colours = cv2.compareHist(a[0], b[0], cv2.HISTCMP_CORREL)
    layout = float((a[1] * b[1]).mean())   # -1..1, how alike the light and dark areas are
    return 0.5 * max(0.0, colours) + 0.5 * max(0.0, layout)


def word_similarity(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / max(1, len(wa | wb))


REPEAT_MINUTES = 20    # only moments filmed this close together can be "the same thing"


def _when(m: Moment):
    return m.clip.recorded + timedelta(seconds=m.start)


def candidate_pairs(moments: list[Moment]) -> list[tuple[int, int, float, float]]:
    """Pairs of moments that might show the same thing: filmed within REPEAT_MINUTES of each
    other (the same flight and place) and at least a little alike in picture or description.

    Picture likeness alone cannot decide it: the same tree from another height or angle can
    look less alike than two different trees in the same yellow field. So these pairs are only
    candidates; the AI is asked about each one (see ai.Scorer.same_subject). Moments far apart in
    time are never compared, because the AI cannot reliably tell two look-alike trees apart.
    """
    sigs = [None if m.talk else _signature(m.best_still) for m in moments]
    out = []
    for i in range(len(moments)):
        for j in range(i + 1, len(moments)):
            if moments[i].talk or moments[j].talk:      # the same face, but something else is said
                continue
            if abs((_when(moments[i]) - _when(moments[j])).total_seconds()) > REPEAT_MINUTES * 60:
                continue
            pic = picture_similarity(sigs[i], sigs[j])
            words = word_similarity(moments[i].description, moments[j].description)
            if pic >= 0.3 or words >= 0.5:
                out.append((i, j, pic, words))
    return out


def mark_repeats(moments: list[Moment], same=None, progress=None) -> None:
    """Moments that show the same thing as better ones are marked as repeats (keep the best two).

    `same(a, b)` answers whether two moments show the same subject (the AI). Without it, only
    near-identical pictures count as the same.

    A group of moments showing "the same thing" is one where every two of them were judged the
    same, not a chain: the AI sometimes calls one picture the same as several unrelated ones, and
    chaining through such a picture once made 15 of 22 moments, all filmed at one swimming pool,
    "repeats" of a single shot.
    """
    linked: set[tuple[int, int]] = set()
    pairs = candidate_pairs(moments)
    for n, (i, j, pic, words) in enumerate(pairs):
        if progress:
            progress(n, len(pairs))
        is_same = same(moments[i], moments[j]) if same else (pic >= 0.85 or (pic >= 0.7 and words >= 0.5))
        if is_same:
            linked |= {(i, j), (j, i)}
            for a, b in ((i, j), (j, i)):
                moments[a].similar.append((f"{moments[b].clip.path.stem} {moments[b].start:.0f}s",
                                           round(pic, 2), round(words, 2)))
    groups: list[list[int]] = []
    for i in sorted(range(len(moments)), key=lambda i: -moments[i].score):
        # the best group this moment is the same as, all of it; or a group of its own
        group = next((g for g in groups if all((i, k) in linked for k in g)), None)
        if group is None:
            groups.append([i])
        elif len(group) >= MAX_REPEATS:
            moments[i].repeat_of = moments[group[0]]
        else:
            group.append(i)


def fit_length(moments: list[Moment], target: float) -> list[Moment]:
    """Drops the lowest-scoring moments until the total fits the target length."""
    chosen = [m for m in moments if m.repeat_of is None]
    while chosen and sum(m.length for m in chosen) > target:
        chosen.remove(min(chosen, key=lambda m: m.score))
    return chosen
