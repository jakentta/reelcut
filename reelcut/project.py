"""The edit saved next to every video Reelcut makes, so it can be reopened and made again.

"Reelcut 2026-12-10 14-05.mp4" gets "Reelcut 2026-12-10 14-05.reelcut" beside it: a small text
file (JSON) with the clips, the settings, and every shot with its start, end and state (ticked,
trimmed, brightness), plus a record of exactly what went into the video.

Reopening reads the clips again (the AI's answers are remembered, so it takes seconds) and puts
every shot back as it was. If the AI's moments have changed since (new interests, a newer
Reelcut), a shot that no longer matches one of them is kept exactly as it was in the video.

The edit that is open in the window is saved the same way, by itself, a few seconds after every
change (open_edit_file), so closing Reelcut, an update or a crash loses nothing. When another edit is begun,
or opened, the one before goes with the earlier ones, if anything in it was changed by hand (keep_open).
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import edit as edits
from . import paths
from . import sound as soundmod
from . import speed as speedmod
from .looks import Grade
from .media import Clip
from .steady import MOST_BY_HAND
from .styles import Style
from .titles import Titles

SUFFIX = ".reelcut"
VERSION = 1
KEPT_NOTE = "As in the saved video"
LEFT_NOTE = "As you left it"             # the same, for an edit that no video was made of yet
EARLIER = 30                             # how many of the edits one was in before are kept


class NotAnEdit(Exception):
    """The file is not an edit Reelcut can open (shown to the user as it is)."""


@dataclass
class Saved:
    path: Path                      # the .reelcut file
    clips: list[str]                # every clip that was looked at, as saved
    interests: str
    style: Style
    order: str
    length_mode: str
    target: float
    music: str | None
    music_end: str
    size: tuple[int, int]
    codec: str
    colour: str
    even_light: bool
    shots: list[dict]
    video: str = ""
    video_shots: list[dict] = field(default_factory=list)
    clip_sound: str = "off"        # the clips' own sound (see sound.py); videos before it had none
    music_credit: str = ""
    steady: bool = False           # shots that shake steadied (see steady.py); videos before it weren't
    hold_exposure: bool = False    # the camera's exposure changes within shots undone (light.py); ditto
    on_beat: bool = False          # cuts on the music's beats (see edit.py); videos before it weren't
    beat_offset: int = 0           # the user's nudge to the beats, in thousandths of a second
    bar_shift: int = 0             # ... and how many beats later the bars start
    titles: Titles = field(default_factory=Titles)   # text at the start and the end (videos before it had none)
    subtitles: tuple[str, ...] = ()    # what is said: as a "file", in the "picture", or both (see subtitles.py)
    grade: Grade = field(default_factory=Grade)      # the colour looks and sliders (videos before it had none)
    converted: dict[int, tuple[str, str]] = field(default_factory=dict)   # flat clips (by number) and the file
                                   # that turned each into normal colour: its copy's name, and its own name
    slow_motion: bool = False      # Reelcut's slow motion and speeding up, and a little faster on the beat
    speed_up: bool = False         # (see speed.py); videos before them had none
    beat_speed: bool = False
    slow_high_rate: bool = False   # clips filmed at 100 or 120 fps at half speed (videos before it: no)
    slow_speech: bool = False      # ... also where someone speaks (version 0.11.2 slowed those without asking)
    quiet_speeds: bool = False     # saved by a version (0.23 or older) that left a shot's own sound out at any speed
                                   # but about its own, also one the user had set
    talking: bool = False          # the parts where someone talks to the camera kept whole (to_camera.py)
    before_talking: bool = False   # saved by a version (0.15 or older) that didn't look for them
    before_views: bool = False     # saved by a version (0.24 or older) that gave all views filmed by hand the same score
    pinned: bool = False           # "Keep this length": the other shots make up for one changed by hand
    work: str = ""                 # which edit it is (see new_work): one saved before 0.23 goes by when that was


def edit_file(video: Path) -> Path:
    return video.with_suffix(SUFFIX)


def open_edit_file() -> Path:
    """Where the edit that is open in the window is saved by itself (see app._keep_edit)."""
    return paths.data_dir() / f"open-edit{SUFFIX}"


def about(path: Path) -> dict | None:
    """What a saved edit is, in short, for the first page: how many `clips` and `shots`, its `length`
    in seconds and when it was `saved`; the `paths` of its clips and the `interests` they were looked at for; how many
    shots were changed `by_hand`, what else is the user's `own` (in words), and so whether anything in it was `changed` by
    the user; whether it keeps its length whatever shots are in it (`pinned`); its `title`; and which edit it is (`work`).
    None when there is none, or it can't be opened."""
    try:
        saved = load(path)
        d = json.loads(saved.path.read_text(encoding="utf-8"))
        used = [s for s in saved.shots if s.get("user") or (s.get("user") is None and s.get("auto"))]
        length = sum((float(s["end"]) - float(s["start"])) / _speed(s.get("speed") or 1.0) for s in used)
        length -= sum(float(j[1]) for j in d.get("joins", []))
        when = datetime.fromisoformat(d["saved"])
    except (NotAnEdit, OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None
    if not used or not saved.clips:
        return None
    by_hand = sum(any(s.get(k) is not None for k in ("user", "exposure", "window_at", "speed_set", "sound", "volume", "steadied"))
                  or bool(s.get("locked") or s.get("warmth") or s.get("blacks")) for s in saved.shots)   # (as edit.touched says)
    own = [what for what, there in (("the order of the shots", saved.order == "custom"),
                                    ("the title", saved.titles != Titles()), ("the colours", saved.grade != Grade())) if there]
    return {"clips": len(saved.clips), "shots": len(used), "length": length, "saved": when, "video": saved.video,
            "paths": saved.clips, "interests": saved.interests, "by_hand": by_hand, "own": own,
            "changed": bool(by_hand or own), "title": saved.titles.title.strip(), "work": saved.work,
            "pinned": saved.length_mode in ("song", "target") and saved.pinned}


def folder_name(clips: list[str]) -> str:
    """The folder most of these clips are in: the user's own, as "2026-09-12", not the one the camera made in it (as
    "DJI_001" or "100GOPRO")."""
    folder = Path(Counter(str(Path(c).parent) for c in clips).most_common(1)[0][0])
    while re.fullmatch(r"DCIM|DJI_\d+|\d{3}(?!\d{5})[A-Z0-9_]{5}", folder.name):
        folder = folder.parent
    return folder.name or str(folder)


# ---------------------------------------------------------------------------------- the edits one was in before

def earlier_dir() -> Path:
    return paths.data_dir() / "edits"


def new_work() -> str:
    """A name for an edit that is begun now: it is the same one for as long as one goes on with it, also when it is
    opened again."""
    return f"{datetime.now():%Y-%m-%d %H-%M-%S-%f}"


def keep_open(data: dict) -> None:
    """Saves the edit that is open in the window as the last one. When that was another edit until now, that one goes
    with the earlier ones."""
    put_aside(but=data["work"])
    save(data, open_edit_file())           # (it may have been one of those itself: an edit is in one place only)
    (earlier_dir() / f"{data['work']}{SUFFIX}").unlink(missing_ok=True)


def put_aside(but: str | None = None) -> None:
    """The last edit goes with the earlier ones, if anything in it was changed by hand, unless it is the one called
    `but`."""
    got = about(open_edit_file())
    if got is None or got["work"] == but or not got["changed"]:
        return
    earlier_dir().mkdir(parents=True, exist_ok=True)
    os.replace(open_edit_file(), earlier_dir() / f"{got['work']}{SUFFIX}")
    for old in earlier()[EARLIER:]:
        old["file"].unlink(missing_ok=True)


def earlier() -> list[dict]:
    """The edits one was in before, the one changed last first: what `about` tells of each, and its `file`."""
    got = [(about(f), f) for f in earlier_dir().glob(f"*{SUFFIX}")]
    return sorted(({**a, "file": f} for a, f in got if a is not None), key=lambda a: a["saved"], reverse=True)


def take_back(file: Path) -> Path:
    """One of the earlier edits is the last one again, and the one that was goes with the earlier ones."""
    put_aside()
    os.replace(file, open_edit_file())
    return open_edit_file()


def find_edit(path: Path) -> Path | None:
    """The edit file for a dropped or chosen file: itself, or the one saved next to a video."""
    if path.suffix.lower() == SUFFIX:
        return path if path.is_file() else None
    f = edit_file(path)
    return f if f.is_file() else None


# ---------------------------------------------------------------------------------- saving

def _shot(s: edits.EditShot, clip_index: dict[str, int], shot_index: dict[int, int]) -> dict:
    return {
        "clip": clip_index[s.clip.key], "kind": s.kind,
        "pick": [round(s.pick_start, 3), round(s.pick_end, 3)],
        "start": round(s.start, 3), "end": round(s.end, 3),
        "score": round(s.score, 2), "description": s.description, "problems": s.problems, "notes": s.notes,
        "user": s.user, "auto": s.auto, "locked": s.locked, "exposure": s.exposure, "note": s.note,
        "repeat_of": shot_index.get(id(s.repeat_of)) if s.repeat_of else None,
        **({"window_at": round(s.window_at, 3)} if s.window_at is not None else {}),
        **({"warmth": round(s.warmth, 3)} if s.warmth else {}),
        **({"blacks": round(s.blacks, 3)} if s.blacks else {}),
        **({"speed": round(s.speed, 4)} if abs(s.speed - 1) > 1e-6 else {}),
        **({"speed_set": s.speed_set} if s.speed_set is not None else {}),
        **({"unsped": round(s.unsped, 3)} if s.unsped is not None else {}),
        **({"sound": s.sound} if s.sound is not None else {}),
        **({"volume": s.volume} if s.volume is not None else {}),
        **({"steadied": round(s.steadied, 3)} if s.steadied is not None else {}),
    }


def snapshot(edit: edits.Edit, clips: list[Clip], interests: str, music: Path | None,
             size: tuple[int, int], codec: str, colour: str, video: Path, video_shots: list,
             clip_sound: str = "off", music_credit: str = "", beat_offset: int = 0, bar_shift: int = 0,
             titles: Titles | None = None, subtitles: tuple[str, ...] = ()) -> dict:
    """Everything needed to reopen the edit, taken when the video is started (the edit may
    change while it is being made). `video_shots` are the render.Shot objects that went in."""
    clip_index = {c.key: i for i, c in enumerate(clips)}
    for s in edit.shots:                  # a shot from a clip that isn't on the list (shouldn't happen)
        if s.clip.key not in clip_index:
            clip_index[s.clip.key] = len(clips)
            clips = clips + [s.clip]
    shot_index = {id(s): i for i, s in enumerate(edit.shots)}
    joins = edit.joins()
    return {
        "reelcut_edit": VERSION,
        "saved": datetime.now().isoformat(timespec="seconds"),
        "video": video.name,
        "clips": [str(c.path) for c in clips],
        **({"converted": {str(i): [c.conversion, c.conversion_name] for i, c in enumerate(clips) if c.conversion}}
           if any(c.conversion for c in clips) else {}),
        "interests": interests,
        "style": edit.style.to_dict(),
        "order": edit.order,
        "length_mode": edit.length_mode,
        "target": round(edit.target, 3),
        **({"pinned": True} if edit.pinned else {}),
        **({"talking": edit.talking} if edit.talking is not None else {}),
        **({"views_judged": True} if edit.views_judged else {}),
        "music": str(music) if music else None,
        "music_end": edit.music_end,
        "size": list(size), "codec": codec, "colour": colour,
        "even_light": edit.even_light,
        "steady": edit.steady,
        "hold_exposure": edit.hold_exposure,
        "slow_motion": edit.slow_motion, "speed_up": edit.speed_up, "beat_speed": edit.beat_speed,
        "slow_high_rate": edit.slow_high_rate, "slow_speech": edit.slow_speech,
        "on_beat": edit.beat is not None,
        **({"beat_offset": int(beat_offset), "bar_shift": int(bar_shift) % 4,
            "tempo": round(edit.beats.tempo, 3)} if edit.beat is not None else {}),
        "clip_sound": clip_sound, "sound_at_any_speed": True,
        "music_credit": music_credit,
        **({"titles": titles.to_dict()} if titles else {}),
        **({"subtitles": list(subtitles)} if subtitles else {}),
        **({"look": edit.grade.to_dict()} if edit.grade != Grade() else {}),
        "shots": [_shot(s, clip_index, shot_index) for s in edit.shots],
        # A record of exactly what is in the video, shot by shot, and how each joins the next.
        "video_shots": [{"clip": clip_index[v.clip.key], "start": round(v.start, 3), "end": round(v.end, 3),
                         "stops": v.stops, "black": v.black,
                         **({"zoom": round(v.steady.zoom, 4)} if v.steady is not None and v.steady.steadied else {}),
                         **({"held": round(v.hold.range, 2)} if v.hold is not None else {}),
                         **({"warmth": round(v.warmth, 3)} if v.warmth else {}),
                         **({"blacks": round(v.blacks, 3)} if v.blacks else {}),
                         **({"at": round(v.at, 3)} if abs(v.at - 0.5) > 1e-4 else {}),
                         **({"speed": round(v.speed, 4)} if abs(v.speed - 1) > 1e-6 else {}),
                         **({"own_speed": True} if v.own_speed else {}),
                         **({"sound": v.sound} if v.sound is not None else {}),
                         **({"volume": v.volume} if v.volume is not None else {})}
                        for v in video_shots],
        "joins": [[j.xfade or "cut", j.duration] for j in joins],
    }


def save(data: dict, path: Path) -> Path:
    tmp = path.with_suffix(SUFFIX + ".part")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------------- reading

def load(path: Path) -> Saved:
    f = find_edit(path)
    if f is None:
        if path.suffix.lower() == SUFFIX:
            raise NotAnEdit(f"{path.name} wasn't found.")
        raise NotAnEdit(f"There is no saved edit next to {path.name}. Reelcut saves one next to every "
                        f"video it makes (from this version on), with the same name ending in {SUFFIX}.")
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        raise NotAnEdit(f"{f.name} can't be read: {ex}") from None
    if not isinstance(d, dict) or "reelcut_edit" not in d:
        raise NotAnEdit(f"{f.name} is not an edit saved by Reelcut.")
    if d["reelcut_edit"] > VERSION:
        raise NotAnEdit(f"{f.name} was saved by a newer Reelcut. Update Reelcut to open it.")
    try:
        size = d.get("size", [3840, 2160])
        return Saved(
            path=f, clips=[str(x) for x in d["clips"]], interests=str(d.get("interests", "")),
            style=Style.from_dict(d["style"]), order=d.get("order", "time"),
            length_mode=d.get("length_mode", "picks"), target=float(d.get("target", 120.0)),
            music=d.get("music"), music_end=d.get("music_end", "fade"),
            size=(int(size[0]), int(size[1])), codec=d.get("codec", "hevc"), colour=d.get("colour", "hdr"),
            even_light=bool(d.get("even_light", True)), shots=list(d["shots"]),
            video=d.get("video", ""), video_shots=list(d.get("video_shots", [])),
            clip_sound=d.get("clip_sound", "off") if d.get("clip_sound") in ("speech", "all", "off") else "off",
            music_credit=str(d.get("music_credit") or ""), steady=bool(d.get("steady", False)),
            hold_exposure=bool(d.get("hold_exposure", False)),
            on_beat=bool(d.get("on_beat", False)), beat_offset=int(d.get("beat_offset", 0)),
            bar_shift=int(d.get("bar_shift", 0)) % 4,
            titles=Titles.from_dict(d.get("titles") if isinstance(d.get("titles"), dict) else None),
            subtitles=tuple(x for x in ("file", "picture") if x in (d.get("subtitles") or ())),
            grade=Grade.from_dict(d.get("look")),
            converted={int(i): (str(v[0]), str(v[1])) for i, v in (d.get("converted") or {}).items()},
            slow_motion=bool(d.get("slow_motion", False)), speed_up=bool(d.get("speed_up", False)),
            beat_speed=bool(d.get("beat_speed", False)), slow_high_rate=bool(d.get("slow_high_rate", False)),
            slow_speech=bool(d.get("slow_speech", d.get("slow_high_rate", False))),
            pinned=bool(d.get("pinned", False)), talking=bool(d.get("talking", False)),
            before_talking="talking" not in d, before_views=not d.get("views_judged", False),
            quiet_speeds="sound_at_any_speed" not in d,
            work=re.sub(r"[^0-9 -]", "", str(d.get("work") or d.get("saved") or "").translate({ord("T"): " ", ord(":"): "-"})))
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as ex:
        raise NotAnEdit(f"{f.name} is damaged and can't be opened ({ex}).") from None


def find_clips(saved: Saved, there=None) -> tuple[dict[int, Path], list[str]]:
    """Where each saved clip is now: where it was, or (when the folder was moved or copied
    elsewhere) next to the Output folder the edit is in, or beside the edit itself.
    Returns {clip number: path} and the names of the clips not found."""
    there = there or paths.There()
    found, missing = {}, []
    for i, p in enumerate(saved.clips):
        name = Path(p).name
        for cand in (Path(p), saved.path.parent.parent / name, saved.path.parent / name):
            if there(cand):
                found[i] = cand
                break
        else:
            missing.append(name)
    return found, missing


def _same_file(a: Path, b: Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def analysis_context(a):
    """For shots made from what was saved: the clip's scores through time, and its nearest still."""
    results = {r.clip.key: r for r in a.results}

    def context(clip: Clip, t: float):
        res = results.get(clip.key)
        try:
            st = a.stills_for(clip)
            still = st.files[st.nearest(t)]
        except (KeyError, ValueError, IndexError):
            still = Path()
        return np.array(res.times if res else []), np.array(res.scores if res else []), still
    return context


def _no_context(clip: Clip, t: float):
    return np.array([]), np.array([]), Path()


def _speed(v) -> float:
    return min(max(float(v), speedmod.LEAST), speedmod.MOST)


def restore(base: edits.Edit, clips: list[Clip], saved: Saved, found: dict[int, Path],
            context=_no_context) -> tuple[edits.Edit, int]:
    """The saved edit, put back on `base`, a fresh edit made from the AI's moments in `clips`.
    Returns the edit and how many shots in the video no longer match one of the AI's moments
    exactly (those are kept just as they were, start and end fixed)."""
    clip_of = {i: next((c for c in clips if _same_file(c.path, p)), None) for i, p in found.items()}

    used: set[int] = set()
    shots: list[edits.EditShot] = []
    kept = 0
    kept_note = KEPT_NOTE if saved.video else LEFT_NOTE
    for d in saved.shots:
        clip = clip_of.get(d.get("clip"))
        if clip is None:
            continue
        start, end = float(d["start"]), float(d["end"])
        pick = (float(d["pick"][0]), float(d["pick"][1]))
        in_video = d.get("user") is True or (d.get("user") is None and d.get("auto"))
        by_hand = d.get("kind") == "hand"          # a part the user chose: none of the AI's moments, but as it was
        same = [s for s in base.shots if id(s) not in used and s.clip.key == clip.key]
        exact = next((s for s in same if s.kind == d.get("kind") and abs(s.pick_start - pick[0]) < 0.05
                      and abs(s.pick_end - pick[1]) < 0.05), None)
        if by_hand:
            times, scores, still = context(clip, (start + end) / 2)
            s = edits.EditShot(clip, pick[0], pick[1], float(d.get("score", 0)), d.get("description", ""), [], [],
                               still, "hand", times, scores)
            s.user, s.locked, s.start, s.end = bool(in_video), True, start, end
        elif exact is not None:
            s = exact
            s.user, s.auto, s.locked = d.get("user"), bool(d.get("auto")), bool(d.get("locked"))
            s.start, s.end = start, end
        else:
            # The AI's moments have changed: the nearest one stands in (its picture and words),
            # or, failing that, the shot is made from what was saved.
            def overlap(s):
                return max(0.0, min(s.pick_end, end) - max(s.pick_start, start))
            near = max(same, key=overlap, default=None)
            if near is not None and overlap(near) >= 0.5 * min(end - start, near.pick_end - near.pick_start):
                s = near
            elif in_video:
                times, scores, still = context(clip, (start + end) / 2)
                s = edits.EditShot(clip, pick[0], pick[1], float(d.get("score", 0)), d.get("description", ""),
                                   list(d.get("problems", [])), list(d.get("notes", [])), still,
                                   "pick", times, scores)
            else:
                continue                  # a shot that wasn't used and the AI no longer offers
            if in_video:
                s.user, s.locked, s.note = True, True, kept_note
                s.start, s.end = start, end
                kept += 1
            elif d.get("user") is False:
                s.user = False
        exp = d.get("exposure")
        s.exposure = float(exp) if exp is not None else None
        at = d.get("window_at")
        s.window_at = min(1.0, max(0.0, float(at))) if at is not None else None
        s.warmth = min(1.0, max(-1.0, float(d.get("warmth") or 0.0)))
        s.blacks = min(1.0, max(-1.0, float(d.get("blacks") or 0.0)))
        v = d.get("steadied")
        s.steadied = min(MOST_BY_HAND, max(0.0, float(v))) if v is not None else None
        v = d.get("speed_set")
        s.speed_set = _speed(v) if v is not None else None
        s.speed = _speed(d.get("speed") or 1.0)    # (a shot fixed by hand keeps it; fit sets the others')
        if d.get("unsped"):
            s.unsped, s.speed_short = float(d["unsped"]), True
        s.sound = d["sound"] if d.get("sound") in ("speech", "all") else None
        s.volume = min(soundmod.LOUDEST, max(0.0, float(d["volume"]))) if d.get("volume") is not None else None
        if d.get("note") and not s.note:
            s.note = str(d["note"])
        used.add(id(s))
        shots.append(s)
    # The AI's other moments, not in the saved edit: offered, but left out of the video.
    for s in base.shots:
        if id(s) not in used:
            if s.user is None:
                s.auto = False
            shots.append(s)

    e = edits.Edit(shots, style=saved.style, order=saved.order, length_mode=saved.length_mode,
                   target=saved.target, music_end=saved.music_end, even_light=saved.even_light,
                   steady=saved.steady, hold_exposure=saved.hold_exposure, on_beat=saved.on_beat,
                   grade=saved.grade, slow_motion=saved.slow_motion, speed_up=saved.speed_up,
                   beat_speed=saved.beat_speed, slow_high_rate=saved.slow_high_rate,
                   slow_speech=saved.slow_speech, pinned=saved.pinned,
                   talking=None if saved.before_talking else saved.talking,
                   views_judged=not saved.before_views,
                   held=True)                  # as it was made: a change to one shot leaves the others alone
    if e.order in ("time", "buildup"):
        as_saved, was = list(e.shots), e.active()
        edits.apply_order(e)
        if any(s is not o for s, o in zip(e.active(), was)):
            # Reelcut knows better now when some of the clips were filmed (media.right_clocks), or scores them
            # differently: the edit comes back in the order it had all the same.
            e.shots, e.order = as_saved, "custom"
    return e, kept
