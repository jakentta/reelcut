"""The whole analysis of a folder, start to finish: clips -> stills -> checks -> AI -> picks.

Used by the command-line tools now and by the window later. Everything is cached, so running
it again on the same folder only does what is new; with the same description of what is
interesting, it takes seconds.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import ai, looks, media, paths, picker, sound, stills, styles, technical

log = logging.getLogger("reelcut")

# What the first page starts with, for any footage: the user's own words take its place.
DEFAULT_INTERESTS = ("beautiful wide views, a lone tree or building that stands out, water, sunsets, animals, "
                     "people having fun, fast action")


@dataclass
class Settings:
    interests: str = DEFAULT_INTERESTS
    every: float = 1.0          # seconds between the stills the AI looks at
    group: int = 3              # how many stills the AI sees at once
    shot_lengths: tuple[float, float] = (4.0, 8.0)   # shortest and longest shot, see styles.py
    target: float = 0.0         # target length in seconds; 0 = no limit
    model: str = "auto"
    subfolders: bool = False
    only: str = ""              # only clips whose name contains this (for testing)
    talking: bool = True        # the parts where someone talks to the camera go in, whole (to_camera.py)
    as_before: bool = False     # for an edit saved by version 0.15 or older: the same moments as then, if the AI's
                                # answers from then are all there (footage from a drone is judged the same way anyway)
    before_views: bool = False  # for an edit saved by version 0.24 or older: the same moments as then, with views filmed by
                                # hand all scored alike (see ai.view_score)
    log_lut: str = ""           # a .cube file for clips filmed in D-Log M (the window sets it per camera itself)


@dataclass
class Analysis:
    folder: Path
    settings: Settings
    clips: list[media.Clip]
    skipped: list[str]
    stills: dict[str, stills.Stills]
    results: list[picker.ClipResult]
    moments: list[picker.Moment]      # every moment found, repeats included
    chosen: list[picker.Moment]       # the ones that go in the video, in recording order
    model: ai.ModelChoice
    scorer: ai.Scorer
    gpu: str
    unread: list[str] = field(default_factory=list)      # the names of the clips left out because they can't be read

    def stills_for(self, clip: media.Clip) -> stills.Stills:
        return self.stills[clip.key]


def _model_file() -> Path:
    return paths.data_dir() / "model.json"


def _remembered_model(gpu: str) -> str | None:
    try:
        data = json.loads(_model_file().read_text())
        return data["model"] if data.get("gpu") == gpu else None
    except (OSError, ValueError, KeyError):
        return None


def _remember_model(gpu: str, model: str) -> None:
    _model_file().write_text(json.dumps({"gpu": gpu, "model": model}))


@functools.lru_cache(maxsize=1)
def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, creationflags=media.NO_WINDOW, timeout=10)
        return out.stdout.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        return "unknown graphics card"


def minutes(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    return f"{seconds / 60:.0f} minutes"


def add_arguments(ap) -> None:
    """The analysis options, shared by the command-line tools."""
    ap.add_argument("folder", type=Path)
    ap.add_argument("--interests", default=DEFAULT_INTERESTS, help="what you find interesting, in plain words")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between the stills the AI looks at")
    ap.add_argument("--group", type=int, default=3, help="how many stills the AI sees at once")
    ap.add_argument("--style", choices=list(styles.PRESETS), default="balanced", help="sets the shot length")
    ap.add_argument("--target", type=float, default=0, help="target length in seconds (0 = no limit)")
    ap.add_argument("--model", default="auto", help="auto, or a model name such as qwen3-vl:4b-instruct")
    ap.add_argument("--subfolders", action="store_true")
    ap.add_argument("--only", default="", help="only clips whose name contains this (for testing)")
    ap.add_argument("--no-talking", action="store_true",
                    help="don't keep all the parts where someone talks to the camera")
    ap.add_argument("--log-lut", default="", metavar="FILE",
                    help="for clips filmed in D-Log M: the .cube file that turns them into normal colour (DJI's own, "
                         "from dji.com/lut)")


def settings_from(args) -> Settings:
    return Settings(args.interests, args.every, args.group, styles.PRESETS[args.style].lengths, args.target, args.model,
                    args.subfolders, args.only, talking=not args.no_talking, log_lut=args.log_lut)


def console_progress():
    """A progress printer for the command line."""
    names = {"stills": "Pulling stills", "checks": "Checking sharpness and movement",
             "download": "Downloading the AI model (MB)",
             "ai": "The AI is looking at the stills", "listen": "Listening for speech",
             "repeats": "Asking the AI which picks show the same thing"}
    state = {"stage": None}

    def show(stage, done, total, left):
        if stage != state["stage"]:
            if state["stage"]:
                print()
            state["stage"] = stage
        text = f"\r  {names[stage]}: {done + (0 if stage == 'ai' else 1)}/{total}"
        if left is not None:
            text += f", about {minutes(left)} left"
        print(text + "    ", end="", flush=True)
    return show


def analyse_folder(folder: Path, s: Settings, say=print, progress=None, cancel=None,
                   server: ai.OllamaServer | None = None) -> Analysis:
    """Every clip in a folder (see analyse_clips)."""
    say(f"Reading the clips in {folder} ...")
    clips, skipped = media.find_clips(folder, s.subfolders)
    if s.only:
        clips = [c for c in clips if s.only in c.name]
    if not clips:
        raise ValueError("No video clips were found in this folder.")
    flat = [c for c in clips if c.log]
    if flat and s.log_lut:
        try:
            lut = looks.add_cube(Path(s.log_lut))
        except looks.BadCube as ex:
            raise SystemExit(f"{s.log_lut} can't be used to convert the clips: {ex}.")
        clips = [looks.convert(c, lut, Path(s.log_lut).stem) if c.log else c for c in clips]
    elif flat:
        say(f"Flat clips ({flat[0].log}), used as filmed: {len(flat)}. Give their conversion file with --log-lut.")
    return analyse_clips(clips, s, folder, say, progress, cancel, server, skipped)


def output_folder(clips: list[media.Clip]) -> Path:
    """Where the video goes: the clips' folder (the first clip's, if they come from several)."""
    return clips[0].path.parent


def done_before(clip: media.Clip, interests: str, every: float = 1.0, group: int = 3) -> bool:
    """True when the AI has already looked at all of this clip for these interests (it won't again). Its
    stills may have been cleared to free up space (see space.py): they are made again in seconds."""
    model = _remembered_model(gpu_name())
    if not model:
        return False
    scorer = ai.Scorer(ai.OllamaServer(), model, interests, every, group)
    answers = scorer.load(clip)
    # (Stopped half-way, it has answers for the first part of the clip only: they go by time, 3 s apart.)
    return bool(answers) and scorer.seen_all(clip) and max(map(float, answers)) > clip.duration - 2 * every * group


def analyse_clips(clips: list[media.Clip], s: Settings, folder: Path | None = None, say=print, progress=None,
                  cancel=None, server: ai.OllamaServer | None = None, skipped: list[str] | None = None) -> Analysis:
    """The whole analysis of the given clips. Only what is not cached is done: a clip the AI has
    looked at before (for the same interests) is not looked at again.

    `say(text)` gets plain-English messages; `progress(stage, done, total, seconds_left)` is
    called while work is going on; `cancel()` returning True stops it (raises media.Cancelled)."""
    def check_cancel():
        if cancel and cancel():
            raise media.Cancelled

    if not clips:
        raise ValueError("There are no clips to look at.")
    media.right_clocks(clips)
    clips = sorted(clips, key=lambda c: (c.recorded, c.name))
    folder = folder or output_folder(clips)
    skipped = skipped or []
    unread: dict[str, Exception] = {}

    def leave_out(c: media.Clip, ex: Exception):
        """A damaged clip, or one on a disk that is off now, doesn't keep the others from being looked at."""
        log.warning("%s is left out: %s", c.name, ex)
        unread[c.name] = ex

    # 1. Stills (fast, graphics card)
    all_stills: dict[str, stills.Stills] = {}
    for n, c in enumerate(clips):
        check_cancel()
        if progress:
            progress("stills", n, len(clips), None)
        try:
            all_stills[c.key] = stills.pull(c, cancel=cancel)
        except (media.Cancelled, stills.NoRoom):
            raise
        except Exception as ex:
            leave_out(c, ex)

    # 2. Technical checks (no AI)
    checks, verdicts = {}, {}
    for n, c in enumerate(clips):
        check_cancel()
        if progress:
            progress("checks", n, len(clips), None)
        if c.key not in all_stills:
            continue
        try:
            checks[c.key] = technical.analyse(c, all_stills[c.key])
            verdicts[c.key] = technical.judge(checks[c.key])
        except Exception as ex:
            leave_out(c, ex)
    if unread:
        if len(checks) == 0:
            there = paths.There()
            gone = not any(there(c.path) for c in clips)
            raise ValueError("None of the clips can be found. Is the disk they are on connected?" if gone else
                             f"None of the clips can be read. {next(iter(unread.values()))}")
        clips = [c for c in clips if c.key in checks]
        say(f"{', '.join(unread)} can't be read, so {'it is' if len(unread) == 1 else 'they are'} left out.")

    # 3. The AI
    gpu = gpu_name()
    server = server or ai.OllamaServer()
    plans = {c.key: picker.plan_groups(c, all_stills[c.key], s.every, s.group) for c in clips}
    keys = {c.key: [f"{all_stills[c.key].times[g.indices[0]]:.3f}" for g in plans[c.key]] for c in clips}

    def all_cached(model: str, ground: bool = True) -> bool:
        sc = ai.Scorer(server, model, s.interests, s.every, s.group, ground=ground, views=not s.before_views)
        return all(k in sc.load(c) for c in clips for k in keys[c.key])

    choice, ground = None, True
    remembered = _remembered_model(gpu) if s.model == "auto" else None
    if remembered and s.as_before and all_cached(remembered, ground=False):
        choice, ground = ai.ModelChoice(remembered, 1.0, note="(answers from the last run)"), False
    elif remembered and all_cached(remembered):
        # Done before with the model that suits this graphics card: no need to start the AI.
        choice = ai.ModelChoice(remembered, 1.0, note="(answers from the last run)")
    elif remembered:
        # The model was chosen for this graphics card before: use it again, no need to test.
        server.start()
        if remembered not in server.installed():
            say("Downloading the AI model (one time only)...")
            server.download(remembered, (lambda d, t: progress("download", d, t, None)) if progress else None)
        choice = ai.ModelChoice(remembered, 1.0)
    elif s.model == "auto":
        server.start()
        sample = [p.read_bytes() for p in all_stills[clips[0].key].files[:s.group]]
        choice = ai.choose_model(server, sample, say=say,
                                 download_progress=(lambda d, t: progress("download", d, t, None)) if progress else None)
        _remember_model(gpu, choice.model)
    else:
        choice = ai.ModelChoice(s.model, 1.0)
    scorer = ai.Scorer(server, choice.model, s.interests, s.every, s.group, ground=ground, views=not s.before_views)
    todo = sum(1 for c in clips for k in keys[c.key] if k not in scorer.load(c))
    done, t0 = 0, time.time()
    for c in clips:
        st = all_stills[c.key]
        cached = scorer.load(c)
        for g, key in zip(plans[c.key], keys[c.key]):
            check_cancel()
            fresh = key not in cached
            g.verdict = scorer.score(c, key, [st.files[i] for i in g.indices], g.start, g.end)
            if fresh:
                done += 1
                if progress:
                    progress("ai", done, todo, (time.time() - t0) / done * (todo - done))

    # 4. Listening where someone has their face to the camera: are they talking? (Mostly known by now: the window
    # listens to its small copies meanwhile. Otherwise the clip itself is read, a few seconds from a slow disk.)
    listen = [c for c in clips if c.audio and any(any(g.verdict.faces) and g.verdict.speaking for g in plans[c.key])]
    said = _listen(listen, progress, check_cancel, cancel, say)

    # 5. Picking
    results = [picker.score_clip(c, all_stills[c.key], checks[c.key], verdicts[c.key], plans[c.key], said.get(c.key))
               for c in clips]
    a = Analysis(folder, s, clips, skipped, all_stills, results, [], [], choice, scorer, gpu, list(unread))
    _pick(a, progress, check_cancel)
    return a


def _listen(clips: list[media.Clip], progress, check_cancel, cancel, say) -> dict[str, list]:
    """Where a voice is heard in these clips, by clip key; without those that can't be listened to."""
    said, finder, deaf = {}, None, []
    for n, c in enumerate(clips):
        check_cancel()
        if progress:
            progress("listen", n, len(clips), None)
        if finder is None and sound.known_clear(c) is None:
            try:
                finder = sound.SpeechFinder()
            except Exception as ex:             # (it couldn't be downloaded: no internet, say)
                log.warning("speech finder: %s", ex)
                finder = False
        if finder is False and sound.known_clear(c) is None:
            deaf.append(c.path.name)
            continue
        try:
            said[c.key] = sound.clear_speech(c, finder or None, cancel)
        except media.Cancelled:
            raise
        except Exception as ex:                 # (a damaged clip)
            log.warning("speech in %s: %s", c.path.name, ex)
            deaf.append(c.path.name)
    if deaf:
        say(f"Reelcut couldn't listen for speech in {', '.join(deaf)}, so it can't tell where someone talks to the camera there.")
    return said


def _pick(a: Analysis, progress=None, check_cancel=lambda: None) -> None:
    for res in a.results:
        res.moments, res.skipped = [], ""
        picker.pick_moments(res, a.stills[res.clip.key], a.settings.shot_lengths, a.settings.talking)
    a.moments = [m for r in a.results for m in r.moments]

    def same(x, y):
        check_cancel()
        return a.scorer.same_subject(x.best_still, y.best_still, drone=x.clip.is_drone and y.clip.is_drone)
    picker.mark_repeats(a.moments, same=same,
                        progress=(lambda n, total: progress("repeats", n, total, None)) if progress else None)
    s = a.settings
    a.chosen = (picker.fit_length(a.moments, s.target) if s.target
                else [m for m in a.moments if m.repeat_of is None])
    a.chosen.sort(key=lambda m: (m.clip.recorded, m.start))


def keep_known(a: Analysis, old: Analysis, asked: list[media.Clip]) -> None:
    """For an edit that goes on with other clips (`a`: what was found in those that were `asked` for): a clip of it that
    can't be read just now, as its disk is off, say, stays in it with what is known of it."""
    have = {c.key for c in a.clips}
    for c in asked:
        res = next((r for r in old.results if r.clip.key == c.key), None)
        if c.key not in have and res is not None and c.key in old.stills:
            a.clips.append(c)
            a.results.append(res)
            a.stills[c.key] = old.stills[c.key]
            if c.name in a.unread:
                a.unread.remove(c.name)
    a.clips.sort(key=lambda c: (c.recorded, c.name))


def repick(a: Analysis, lengths: tuple[float, float], progress=None, cancel=None,
           talking: bool | None = None) -> Analysis:
    """The same analysis picked again for other shot lengths, or with or without all the `talking` to the camera.
    Needs no AI apart from, perhaps, a few "is this the same thing?" questions about new pairs of picks."""
    def check_cancel():
        if cancel and cancel():
            raise media.Cancelled
    results = [dataclasses.replace(r, moments=[], skipped="") for r in a.results]
    settings = dataclasses.replace(a.settings, shot_lengths=tuple(lengths),
                                   talking=a.settings.talking if talking is None else talking)
    b = dataclasses.replace(a, settings=settings, results=results, moments=[], chosen=[])
    _pick(b, progress, check_cancel)
    return b
