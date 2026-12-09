"""Proof of picks (build step 1): does the AI pick the moments a person would?

Pulls stills from every clip in a folder, scores them with the vision AI against a plain-words
description of what is interesting, picks the best moments, prints them, and saves two contact
sheets: the picks, and an overview of every clip with its score line.

    python tools/proof_of_picks.py "D:\\Videos\\Flight" --interests "lone trees, the town from above"

Everything is cached: stopping it (Ctrl+C) and running it again carries on where it stopped,
and a second run with a different style or length does not ask the AI again.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import ai, media, paths, picker, sheet, stills, technical  # noqa: E402

DEFAULT_INTERESTS = ("lone trees in the canola, the town from above, roads cutting through yellow fields, "
                     "the reveal over the treeline")


def minutes(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    return f"{seconds / 60:.0f} minutes"


def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, creationflags=media.NO_WINDOW, timeout=10)
        return out.stdout.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        return "unknown graphics card"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--interests", default=DEFAULT_INTERESTS, help="what you find interesting, in plain words")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between the stills the AI looks at")
    ap.add_argument("--group", type=int, default=3, help="how many stills the AI sees at once")
    ap.add_argument("--style", choices=list(picker.STYLES), default="balanced")
    ap.add_argument("--target", type=float, default=0, help="target length in seconds (0 = no limit)")
    ap.add_argument("--model", default="auto", help="auto, or a model name such as qwen3-vl:4b-instruct")
    ap.add_argument("--subfolders", action="store_true")
    ap.add_argument("--only", default="", help="only clips whose name contains this (for testing)")
    ap.add_argument("--out", type=Path, default=paths.program_dir() / "picks")
    args = ap.parse_args()

    print(f"Reading the clips in {args.folder} ...")
    clips, skipped = media.find_clips(args.folder, args.subfolders)
    if args.only:
        clips = [c for c in clips if args.only in c.name]
    for s in skipped:
        print("  skipped:", s)
    if not clips:
        print("No video clips found.")
        return 1
    total = sum(c.duration for c in clips)
    print(f"{len(clips)} clips, {minutes(total)} in total:")
    for c in clips:
        print(f"  {c.name}  {c.recorded:%Y-%m-%d %H:%M:%S}  {c.describe()}  ({c.camera or 'unknown camera'})")

    # 1. Stills (fast, graphics card)
    print("\nPulling stills ...")
    t0 = time.time()
    all_stills: dict[str, stills.Stills] = {}
    for n, c in enumerate(clips, 1):
        print(f"  {n}/{len(clips)} {c.name}", end="", flush=True)
        all_stills[c.key] = stills.pull(c)
        print(f"  {len(all_stills[c.key].times)} stills")
    print(f"  done in {minutes(time.time() - t0)}")

    # 2. Technical checks (no AI)
    print("Checking sharpness, exposure and camera movement ...")
    checks = {c.key: technical.analyse(c, all_stills[c.key]) for c in clips}
    verdicts = {c.key: technical.judge(checks[c.key], hdr=c.colour != "normal") for c in clips}

    # 3. The AI
    print(f"\nGraphics card: {gpu_name()}")
    server = ai.OllamaServer()
    server.start()
    sample = [p.read_bytes() for p in all_stills[clips[0].key].files[:args.group]]
    if args.model == "auto":
        choice = ai.choose_model(server, sample)
    else:
        server.chat(args.model, sample, "Describe this in one sentence. Answer in JSON.")
        choice = ai.ModelChoice(args.model, server.gpu_share(args.model) or 0.0)
    print(f"AI model: {choice.model}, {choice.gpu_share:.0%} on the graphics card. {choice.note}")
    scorer = ai.Scorer(server, choice.model, args.interests, args.every, args.group)
    print(f'What is interesting: "{scorer.interests}"\n')

    plans = {c.key: picker.plan_groups(c, all_stills[c.key], args.every, args.group) for c in clips}
    todo = sum(1 for c in clips for g in plans[c.key] if f"{all_stills[c.key].times[g.indices[0]]:.3f}" not in scorer.load(c))
    total_groups = sum(len(p) for p in plans.values())
    print(f"The AI looks at {total_groups} groups of stills ({total_groups - todo} already done earlier).")
    done, t_ai, timed = 0, time.time(), 0
    for n, c in enumerate(clips, 1):
        st = all_stills[c.key]
        cached = scorer.load(c)
        for g in plans[c.key]:
            key = f"{st.times[g.indices[0]]:.3f}"
            fresh = key not in cached
            g.verdict = scorer.score(c, key, [st.files[i] for i in g.indices], g.start, g.end)
            if fresh:
                done += 1
                timed += 1
                left = (time.time() - t_ai) / timed * (todo - done)
                print(f"\r  clip {n}/{len(clips)}  {done}/{todo} groups  about {minutes(left)} left   ",
                      end="", flush=True)
    if todo:
        print(f"\n  AI done in {minutes(time.time() - t_ai)} ({(time.time() - t_ai) / max(todo, 1):.1f} s per group)")

    # 4. Picking
    results = []
    for c in clips:
        res = picker.score_clip(c, all_stills[c.key], checks[c.key], verdicts[c.key], plans[c.key])
        picker.pick_moments(res, all_stills[c.key], args.style)
        results.append(res)
    moments = [m for r in results for m in r.moments]
    print("Asking the AI which picks show the same thing ...")
    picker.mark_repeats(moments, same=lambda a, b: scorer.same_subject(a.best_still, b.best_still),
                        progress=lambda n, total: print(f"\r  {n + 1}/{total} pairs", end="", flush=True))
    print()
    chosen = picker.fit_length(moments, args.target) if args.target else [m for m in moments if m.repeat_of is None]
    chosen_ids = {id(m) for m in chosen}

    # 5. Report
    print(f"\nPicks ({args.style} style, shots {picker.STYLES[args.style][0]:g}-{picker.STYLES[args.style][1]:g} s):")
    lines = []
    for r in results:
        head = f"{r.clip.name}  ({sheet.mmss(r.clip.duration)})"
        if r.skipped:
            lines.append(f"{head}\n    left out: {r.skipped}")
            continue
        lines.append(head)
        for m in r.moments:
            mark = ""
            if m.repeat_of is not None:
                mark = f"   [left out: same as {m.repeat_of.clip.name} {sheet.mmss(m.repeat_of.start)}]"
            elif id(m) not in chosen_ids:
                mark = "   [left out: does not fit the target length]"
            lines.append(f"    {sheet.mmss(m.start)} - {sheet.mmss(m.end)}  score {m.score:.1f}  {m.description}{mark}")
            if m.problems or m.notes:
                lines.append(f"        {', '.join(m.problems + m.notes)}")
    report = "\n".join(lines)
    print(report)
    kept_len = sum(m.length for m in chosen)
    summary = (f"\n{len(chosen)} moments kept, {kept_len:.0f} seconds in total, from {minutes(total)} of footage. "
               f"{sum(1 for r in results if r.skipped)} clips left out, "
               f"{sum(1 for m in moments if m.repeat_of is not None)} moments left out as the same as better ones.")
    print(summary)

    out = args.out / f"{args.folder.name}-{datetime.now():%Y%m%d-%H%M}"
    out.mkdir(parents=True, exist_ok=True)
    title = f'{args.folder.name}: "{scorer.interests}"   ({choice.model}, {args.style})'
    # Kept picks first (in recording order), then the ones left out.
    ordered = sorted(moments, key=lambda m: (id(m) not in chosen_ids, m.clip.recorded, m.start))
    sheet.picks_sheet(ordered, out / "picks.jpg", title, chosen_ids)
    sheet.overview_sheet(results, lambda c: all_stills[c.key], out / "overview.jpg", title)
    (out / "picks.txt").write_text(f"{title}\n\n{report}\n{summary}\n", encoding="utf-8")
    (out / "picks.json").write_text(json.dumps({
        "folder": str(args.folder), "interests": scorer.interests, "model": choice.model,
        "style": args.style, "every": args.every, "group": args.group,
        "moments": [{"clip": m.clip.name, "start": m.start, "end": m.end, "score": m.score,
                     "description": m.description, "problems": m.problems, "notes": m.notes,
                     "kept": id(m) in chosen_ids,
                     "repeat_of": f"{m.repeat_of.clip.name} {m.repeat_of.start}" if m.repeat_of else None,
                     "similar": m.similar} for m in ordered],
        "clips": [{"clip": r.clip.name, "skipped": r.skipped,
                   "groups": [{"start": g.start, "end": g.end, **(g.verdict.__dict__ if g.verdict else {})}
                              for g in r.groups]} for r in results],
    }, indent=1), encoding="utf-8")
    print(f"\nSaved: {out / 'picks.jpg'}\n       {out / 'overview.jpg'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except media.Cancelled:
        print("\nStopped. Run again to carry on where it stopped.")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nStopped. Run again to carry on where it stopped.")
        sys.exit(1)
