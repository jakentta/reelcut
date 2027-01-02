"""Undo and Redo on the review page.

No control tells of its change here. Whenever something has happened to the edit, the window hands over how
everything stands now (a `State`), and `History` compares that with how it stood before. Where something the
user decides is different (a tick, a yellow bar, a slider, an option), that is a step to go back over. Where
only Reelcut's own choices moved (the light has been measured, the speeds were decided again), there is
nothing to take back, and the last state is brought up to date instead. So no control can be forgotten, and
going back puts back everything a change brought along, to the hundredth of a second.

A state holds no pictures or footage, only what each shot and each control is set to.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, fields

from .edit import Edit, EditShot

MOST = 100          # steps remembered
PAUSE = 1.0         # a slider moved again within this many seconds, or a word typed on: still the same step

# What never changes about a shot (its clip, its description), and its light, which is worked out afresh.
_FIXED = {"clip", "still", "times", "scores", "description", "problems", "notes", "score", "auto_light"}
_VALUES = tuple(f.name for f in fields(EditShot) if f.name not in _FIXED)

# What is known about the clips and the music: always the newest, also after going back.
_KNOWN = {"shots", "beats", "views", "motions", "speech", "music_length"}

# Moved bit by bit: one step until it has come to rest.
_GRADUAL = {"exposure", "blacks", "warmth", "steadied", "speed", "own_sound", "window", "grade", "style", "beats", "title", "subtitle",
            "end_text"}


@dataclass(eq=False)
class State:
    """How everything stands: the edit with its shots, and what the controls show."""
    edit: Edit
    about: dict                                 # the edit's own settings and results
    shots: list[tuple[EditShot, tuple]]         # every shot in its order, and all that can change about it
    window: dict                                # what the window's controls show (app.MainWindow._controls)
    made: dict = field(repr=False)              # what the user decided: {(what, the shot's id or None): how}

    def put_back(self) -> Edit:
        """The edit as it stood. (The window puts its controls back itself.)"""
        for s, values in self.shots:
            for name, v in zip(_VALUES, values):
                setattr(s, name, v)
        self.edit.shots = [s for s, _ in self.shots]
        for name, v in self.about.items():
            setattr(self.edit, name, v)
        return self.edit


def state(edit: Edit, window: dict, options: dict) -> State:
    """How things stand now. `options`: those of the window's choices that the user makes, by name."""
    made = {(name, None): v for name, v in options.items()}
    made["order", None] = tuple(id(s) for s in edit.shots) if edit.order == "custom" else edit.order
    for s in edit.shots:
        for what, v in (("tick", s.user), ("range", (round(s.start, 3), round(s.end, 3)) if s.locked else None),
                        ("exposure", s.exposure), ("warmth", s.warmth or None),
                        ("blacks", s.blacks or None), ("speed", s.speed_set), ("steadied", s.steadied),
                        ("window", s.window_at), ("own_sound", (s.sound, s.volume))):
            if v is not None and v != (None, None):
                made[what, id(s)] = v
    return State(edit, {f.name: getattr(edit, f.name) for f in fields(Edit) if f.name not in _KNOWN},
                 [(s, tuple(getattr(s, name) for name in _VALUES)) for s in edit.shots], window, made)


def _changed(a: State, b: State) -> set:
    return {k for k in a.made.keys() | b.made.keys() if a.made.get(k) != b.made.get(k)}


def _number(st: State, shot: EditShot) -> int | None:
    """Which shot of the video it was then (from 1)."""
    user, auto = _VALUES.index("user"), _VALUES.index("auto")
    n = 0
    for s, values in st.shots:
        used = values[user] if values[user] is not None else values[auto]
        n += bool(used)
        if s is shot:
            return n if used else None
    return None


def describe(before: State, after: State, names: dict[str, str]) -> tuple[str, EditShot | None]:
    """What was changed between the two, in words, and the shot it was changed in. `names`: what the options are
    called, the ones that bring others along first (a new song can change the length too); a function tells it from the
    two states."""
    changed = _changed(before, after)
    kinds = {what for what, _ in changed}
    for name, text in names.items():
        if name in kinds and name not in ("order", "length"):
            return text(before, after) if callable(text) else text, None
    every = {id(s): s for s, _ in before.shots + after.shots}
    there = {id(s) for s, _ in before.shots}
    added = next((s for s, _ in after.shots if id(s) not in there and s.kind == "hand"), None)
    if added is not None and ("tick", id(added)) in changed:
        return f"adding shot {_number(after, added)}", added
    for what, text in (("range", "the start and end of"), ("speed", "the speed of"), ("exposure", "the brightness of"),
                       ("blacks", "the blacks of"), ("steadied", "the steadying of"),
                       ("warmth", "the colour of"), ("own_sound", "the sound of"), ("window", "the window of"), ("tick", "")):
        ids = [i for w, i in changed if w == what]
        if not ids:
            continue
        shot = every[ids[0]]
        n, was = _number(after, shot), _number(before, shot)
        if what == "tick":
            text = "leaving out" if n is None else "taking in"
        elif what == "range":
            a, b = before.made.get((what, ids[0])), after.made.get((what, ids[0]))
            if a and b and a[0] == b[0]:
                text = "the end of"
            elif a and b and a[1] == b[1]:
                text = "the start of"
        n = n or was
        return f"{text} shot {n}" if n else f"{text} a shot", shot
    for name in ("order", "length"):
        if name in kinds:
            return names[name], None
    return "the last change", None


class History:
    """The states one after the other, and where we are among them."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.states: list[State] = []
        self.at = -1
        self._last: tuple | None = None         # what changed last, and when: more of the same joins it

    def note(self, now: State, by_itself: bool = False, when: float | None = None) -> None:
        """How things stand now. A step, if the user changed something; `by_itself`: nobody did."""
        when = time.monotonic() if when is None else when
        if not self.states:
            self.states, self.at = [now], 0
            return
        changed = _changed(self.states[self.at], now)
        if not changed or by_itself:
            self.states[self.at] = now
            return
        same = (self._last is not None and self._last[0] == changed and when - self._last[1] < PAUSE
                and {what for what, _ in changed} <= _GRADUAL)
        self._last = (changed, when)
        del self.states[self.at + 1:]           # (what was taken back can't be redone after a new change)
        if same:
            self.states[self.at] = now
            if not _changed(self.states[self.at - 1], now):     # moved back to where it was: no step after all
                self.states.pop(self.at - 1)
                self.at -= 1
                self._last = None
            return
        self.states.append(now)
        del self.states[:-(MOST + 1)]
        self.at = len(self.states) - 1

    def settled(self) -> None:
        """Whatever comes next is a step of its own."""
        self._last = None

    def back(self) -> tuple[State, State] | None:
        """The state before this one and this one, or None at the beginning."""
        return (self.states[self.at - 1], self.states[self.at]) if self.at > 0 else None

    def forth(self) -> tuple[State, State] | None:
        """This state and the one after it that was taken back, or None."""
        return (self.states[self.at], self.states[self.at + 1]) if 0 <= self.at < len(self.states) - 1 else None

    def go(self, step: int) -> State:
        self._last = None
        self.at += step
        return self.states[self.at]

    def everywhere(self, window: dict, options: dict) -> None:
        """Something that came in by itself, and was meant to be there from the beginning (the song of last time): not in
        the edits before this one, though (other clips, or everything chosen anew)."""
        clips = ("clips", None)
        for st in self.states:
            if st.made.get(clips) == self.states[self.at].made.get(clips):
                st.window.update(window)
                st.made.update({(name, None): v for name, v in options.items()})
