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
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import media, paths, pipeline, sheet  # noqa: E402


def report(a: pipeline.Analysis) -> tuple[str, str]:
    chosen_ids = {id(m) for m in a.chosen}
    lines = []
    for r in a.results:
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
    total = sum(c.duration for c in a.clips)
    summary = (f"{len(a.chosen)} moments kept, {sum(m.length for m in a.chosen):.0f} seconds in total, "
               f"from {pipeline.minutes(total)} of footage. "
               f"{sum(1 for r in a.results if r.skipped)} clips left out, "
               f"{sum(1 for m in a.moments if m.repeat_of is not None)} moments left out as the same as better ones.")
    return "\n".join(lines), summary


def save_sheets(a: pipeline.Analysis, out_root: Path) -> Path:
    chosen_ids = {id(m) for m in a.chosen}
    s = a.settings
    out = out_root / f"{a.folder.name}-{datetime.now():%Y%m%d-%H%M}"
    out.mkdir(parents=True, exist_ok=True)
    title = f'{a.folder.name}: "{a.scorer.interests}"   ({a.model.model}, {s.shot_lengths[0]:g}-{s.shot_lengths[1]:g} s shots)'
    # Kept picks first (in recording order), then the ones left out.
    ordered = sorted(a.moments, key=lambda m: (id(m) not in chosen_ids, m.clip.recorded, m.start))
    sheet.picks_sheet(ordered, out / "picks.jpg", title, chosen_ids)
    sheet.overview_sheet(a.results, a.stills_for, out / "overview.jpg", title)
    text, summary = report(a)
    (out / "picks.txt").write_text(f"{title}\n\n{text}\n\n{summary}\n", encoding="utf-8")
    (out / "picks.json").write_text(json.dumps({
        "folder": str(a.folder), "interests": a.scorer.interests, "model": a.model.model,
        "shot_lengths": list(s.shot_lengths), "every": s.every, "group": s.group,
        "moments": [{"clip": m.clip.name, "start": m.start, "end": m.end, "score": m.score,
                     "description": m.description, "problems": m.problems, "notes": m.notes,
                     "kept": id(m) in chosen_ids,
                     "repeat_of": f"{m.repeat_of.clip.name} {m.repeat_of.start}" if m.repeat_of else None,
                     "similar": m.similar} for m in ordered],
        "clips": [{"clip": r.clip.name, "skipped": r.skipped,
                   "groups": [{"start": g.start, "end": g.end, **(g.verdict.__dict__ if g.verdict else {})}
                              for g in r.groups]} for r in a.results],
    }, indent=1), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pipeline.add_arguments(ap)
    ap.add_argument("--out", type=Path, default=paths.program_dir() / "picks")
    args = ap.parse_args()

    a = pipeline.analyse_folder(args.folder, pipeline.settings_from(args), progress=pipeline.console_progress())
    print(f"\n\n{len(a.clips)} clips. Graphics card: {a.gpu}. AI model: {a.model.model}, "
          f"{a.model.gpu_share:.0%} on the graphics card. {a.model.note}")
    for s in a.skipped:
        print("  skipped:", s)
    lo, hi = a.settings.shot_lengths
    text, summary = report(a)
    print(f"\nPicks (shots {lo:g}-{hi:g} s):\n{text}\n\n{summary}")
    out = save_sheets(a, args.out)
    print(f"\nSaved: {out / 'picks.jpg'}\n       {out / 'overview.jpg'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (media.Cancelled, KeyboardInterrupt):
        print("\nStopped. Run again to carry on where it stopped.")
        sys.exit(1)
