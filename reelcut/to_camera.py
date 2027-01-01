"""Finding where someone talks to the camera, the backbone of a video blog.

The picture alone can't tell it, nor can the sound: a face near the camera may just be swimming or
smiling, and a voice may be anybody's. Together they can. The AI says for each still whether someone
near has their face to the camera, and for every look whether they seem to be speaking to it (ai.py);
the speech finder says when a voice is heard (sound.py). Where the two agree, someone is talking to the
camera.

Such a part of a clip is not a moment like the others. It is worth as much as what is said in it, which
Reelcut can't judge, so it goes into the video whatever the AI thinks of the picture. And it is as long as
what is said: it starts just before a sentence and ends just after one, never in the middle. So these
shots don't take the style's shot length, and don't move to a beat (edit.py).

A short look away in between (the camera swings to what is being talked about, and back) belongs to it. So
does what is said just before and after with the face still to the camera: the AI sees three stills at a time,
and between two words anyone's mouth is shut.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

PAUSE = 2.0         # seconds of silence that end a talking part
ASIDE = 10.0        # what is said off camera in between belongs to it when it lasts no longer than this
FACE = 0.4          # a sentence is said to the camera when the face is there, speaking, for this share of it
STILL_THERE = 0.6   # ... and the one before or after it as well, when the face is there for this share of it
LEAST = 1.5         # a part with less speech than this (seconds) is a remark, not talking to the camera
LEAD, TAIL = 0.3, 0.5   # the shot starts this long before the first word and ends this long after the last


@dataclass(frozen=True)
class Talk:
    start: float                            # seconds into the clip
    end: float
    said: tuple[tuple[float, float], ...]   # when something is said in it, sentence by sentence


def _share(looks: list[tuple[float, float, bool]], a: float, b: float) -> float:
    """For how much of a..b the face is to the camera."""
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y, on in looks if on) / max(b - a, 1e-6)


def looks(times: list[float], on: list[bool], duration: float) -> list[tuple[float, float, bool]]:
    """What was seen in each still (yes or no), as stretches (from, to, yes): each still stands for the time up
    to halfway to its neighbours."""
    edges = [0.0] + [(a + b) / 2 for a, b in zip(times, times[1:])] + [duration]
    return list(zip(edges, edges[1:], on))


def find(said: list[tuple[float, float]], speaking: list[tuple[float, float, bool]],
         faces: list[tuple[float, float, bool]], duration: float) -> list[Talk]:
    """The parts of a clip where someone talks to the camera. `said`: where a voice is heard (sound.clear_speech),
    `speaking` and `faces`: where someone is seen speaking to the camera, and where a face near it is turned to
    it at all (looks())."""
    said = sorted(said)
    to_camera = [_share(speaking, a, b) >= FACE for a, b in said]
    for order in (range(1, len(said)), range(len(said) - 2, -1, -1)):       # forth, then back
        for i in order:
            near = i - order.step
            quiet = said[max(i, near)][0] - said[min(i, near)][1]
            if to_camera[near] and quiet <= PAUSE and _share(faces, *said[i]) >= STILL_THERE:
                to_camera[i] = True
    parts: list[list[int]] = []
    for i, (a, _) in enumerate(said):
        if not to_camera[i]:
            continue
        if parts:
            last = parts[-1][-1]
            quiet = max((said[k + 1][0] - said[k][1] for k in range(last, i)), default=0.0)
            if quiet <= PAUSE and (i == last + 1 or a - said[last][1] <= ASIDE):
                parts[-1] += range(last + 1, i + 1)
                continue
        parts.append([i])
    out = []
    for p in parts:
        spans = tuple(said[i] for i in p)
        if sum(b - a for a, b in spans) >= LEAST:
            out.append(cut(spans, said, duration))
    return out


def cut(spans: tuple[tuple[float, float], ...], said: list[tuple[float, float]], duration: float) -> Talk:
    """A shot of these sentences, with a little air around them, but not so much that the end of the sentence
    before is heard, or the beginning of the one after."""
    a, b = spans[0][0], spans[-1][1]
    before = max((y for _, y in said if y <= a), default=None)
    after = min((x for x, _ in said if x >= b), default=None)
    start = max(0.0, a - (LEAD if before is None else min(LEAD, (a - before) / 2)))
    end = min(duration, b + (TAIL if after is None else min(TAIL, (after - b) / 2)))
    return Talk(round(start, 3), min(round(end, 3), math.floor(duration * 1000) / 1000), tuple((round(x, 3), round(y, 3)) for x, y in spans))


def shorten(talk: Talk, most: float, said: list[tuple[float, float]] | None = None) -> Talk | None:
    """The sentences that fit in `most` seconds, one after the other, with the most said in them (the first
    of equally good ones). None when not even LEAST seconds of speech fit."""
    if talk.end - talk.start <= most + 1e-6:
        return talk
    said, best, best_amount = list(said or talk.said), None, 0.0
    for i in range(len(talk.said)):
        for j in range(i, len(talk.said)):
            t = cut(talk.said[i:j + 1], said, talk.end)
            if t.end - t.start > most + 1e-6:
                break
            amount = sum(b - a for a, b in t.said)
            if amount >= LEAST and amount > best_amount + 0.05:
                best, best_amount = t, amount
    return best
