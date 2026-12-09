"""The whole analysis of a folder, start to finish: clips -> stills -> checks -> AI -> picks.

Used by the command-line tools now and by the window later. Everything is cached, so running
it again on the same folder only does what is new; with the same description of what is
interesting, it takes seconds.
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from . import ai, media, picker, stills, technical

DEFAULT_INTERESTS = ("lone trees in the canola, the town from above, roads cutting through yellow fields, "
                     "the reveal over the treeline")


@dataclass
class Settings:
    interests: str = DEFAULT_INTERESTS
    every: float = 1.0          # seconds between the stills the AI looks at
    group: int = 3              # how many stills the AI sees at once
    style: str = "balanced"     # shot length, see picker.STYLES
    target: float = 0.0         # target length in seconds; 0 = no limit
    model: str = "auto"
    subfolders: bool = False
    only: str = ""              # only clips whose name contains this (for testing)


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

    def stills_for(self, clip: media.Clip) -> stills.Stills:
        return self.stills[clip.key]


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
    ap.add_argument("--style", choices=list(picker.STYLES), default="balanced")
    ap.add_argument("--target", type=float, default=0, help="target length in seconds (0 = no limit)")
    ap.add_argument("--model", default="auto", help="auto, or a model name such as qwen3-vl:4b-instruct")
    ap.add_argument("--subfolders", action="store_true")
    ap.add_argument("--only", default="", help="only clips whose name contains this (for testing)")


def settings_from(args) -> Settings:
    return Settings(args.interests, args.every, args.group, args.style, args.target, args.model,
                    args.subfolders, args.only)


def console_progress():
    """A progress printer for the command line."""
    names = {"stills": "Pulling stills", "checks": "Checking sharpness and movement",
             "ai": "The AI is looking at the stills", "repeats": "Asking the AI which picks show the same thing"}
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
    """`say(text)` gets plain-English messages; `progress(stage, done, total, seconds_left)` is
    called while work is going on; `cancel()` returning True stops it (raises media.Cancelled)."""
    def check_cancel():
        if cancel and cancel():
            raise media.Cancelled

    say(f"Reading the clips in {folder} ...")
    clips, skipped = media.find_clips(folder, s.subfolders)
    if s.only:
        clips = [c for c in clips if s.only in c.name]
    if not clips:
        raise ValueError("No video clips were found in this folder.")

    # 1. Stills (fast, graphics card)
    all_stills: dict[str, stills.Stills] = {}
    for n, c in enumerate(clips):
        check_cancel()
        if progress:
            progress("stills", n, len(clips), None)
        all_stills[c.key] = stills.pull(c, cancel=cancel)

    # 2. Technical checks (no AI)
    checks, verdicts = {}, {}
    for n, c in enumerate(clips):
        check_cancel()
        if progress:
            progress("checks", n, len(clips), None)
        checks[c.key] = technical.analyse(c, all_stills[c.key])
        verdicts[c.key] = technical.judge(checks[c.key], hdr=c.colour != "normal")

    # 3. The AI
    gpu = gpu_name()
    server = server or ai.OllamaServer()
    server.start()
    sample = [p.read_bytes() for p in all_stills[clips[0].key].files[:s.group]]
    if s.model == "auto":
        choice = ai.choose_model(server, sample, say=say)
    else:
        server.chat(s.model, sample, "Describe this in one sentence. Answer in JSON.")
        choice = ai.ModelChoice(s.model, server.gpu_share(s.model) or 0.0)
    scorer = ai.Scorer(server, choice.model, s.interests, s.every, s.group)

    plans = {c.key: picker.plan_groups(c, all_stills[c.key], s.every, s.group) for c in clips}
    keys = {c.key: [f"{all_stills[c.key].times[g.indices[0]]:.3f}" for g in plans[c.key]] for c in clips}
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

    # 4. Picking
    results = []
    for c in clips:
        res = picker.score_clip(c, all_stills[c.key], checks[c.key], verdicts[c.key], plans[c.key])
        picker.pick_moments(res, all_stills[c.key], s.style)
        results.append(res)
    moments = [m for r in results for m in r.moments]

    def same(a, b):
        check_cancel()
        return scorer.same_subject(a.best_still, b.best_still)
    picker.mark_repeats(moments, same=same,
                        progress=(lambda n, total: progress("repeats", n, total, None)) if progress else None)
    chosen = picker.fit_length(moments, s.target) if s.target else [m for m in moments if m.repeat_of is None]
    chosen.sort(key=lambda m: (m.clip.recorded, m.start))
    return Analysis(folder, s, clips, skipped, all_stills, results, moments, chosen, choice, scorer, gpu)
