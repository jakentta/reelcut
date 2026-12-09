"""First real video (build step 2): the picks, cut from the 4K originals, joined with dissolves,
with a music track underneath.

    python tools/make_video.py "D:\\Videos\\Flight" --music "D:\\Music\\song.mp3"

Uses the same analysis as tools/proof_of_picks.py (from the cache when it was run before), and
saves the video in an "Output" folder next to the clips. The clips themselves are never changed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import media, paths, pipeline, render, sheet  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pipeline.add_arguments(ap)
    ap.add_argument("--music", type=Path, help="music file (mp3, wav, m4a, flac)")
    ap.add_argument("--transition", type=float, default=1.0, help="dissolve length in seconds (0 = hard cuts)")
    ap.add_argument("--resolution", choices=["4k", "1080p"], default="4k")
    ap.add_argument("--codec", choices=["hevc", "h264"], default="hevc")
    ap.add_argument("--colour", choices=["auto", "hdr", "normal"], default="auto",
                    help="auto = HDR (HLG) when every shot is HLG footage, otherwise normal colour")
    ap.add_argument("--shots", type=int, default=0, help="only the first N shots (for a quick test)")
    ap.add_argument("--out", type=Path, help="where to save the video (default: Output folder next to the clips)")
    args = ap.parse_args()
    if args.music and not args.music.exists():
        print(f"The music file was not found: {args.music}")
        return 1

    a = pipeline.analyse_folder(args.folder, pipeline.settings_from(args), progress=pipeline.console_progress())
    a.scorer.server.stop()   # free the graphics card's memory for the video
    shots = [render.Shot(m.clip, m.start, m.end) for m in a.chosen]
    if args.shots:
        shots = shots[:args.shots]
    w, h = (3840, 2160) if args.resolution == "4k" else (1920, 1080)
    hdr = args.colour == "hdr" or (args.colour == "auto" and render.can_be_hdr(shots))
    opts = render.RenderOptions(width=w, height=h, transition=args.transition, music=args.music, codec=args.codec,
                                hdr=hdr)
    out = args.out or render.output_path(args.folder)
    length = render.video_length(shots, opts)

    colour = "HDR (HLG, 10-bit H.265)" if hdr else "normal colour"
    print(f"\n\nMaking a {args.resolution} {colour} video of {len(shots)} shots, {sheet.mmss(length)} long:")
    for i, s in enumerate(shots, 1):
        print(f"  {i:2}. {s.clip.name}  {sheet.mmss(s.start)} - {sheet.mmss(s.end)}")
    t0 = time.time()

    def show(f):
        spent = time.time() - t0
        left = spent / f * (1 - f) if f > 0.02 else None
        print(f"\r  {f:.0%}" + (f", about {pipeline.minutes(left)} left" if left else "") + "     ", end="", flush=True)
    render.render(shots, out, opts, progress=show)
    spent = time.time() - t0
    size = out.stat().st_size / 1e6
    print(f"\nDone in {pipeline.minutes(spent)} ({length / spent:.2f}x real time). {size:,.0f} MB")
    print(f"Saved: {out}")
    probe = subprocess.run([str(paths.ffmpeg_tool("ffprobe")), "-v", "error", "-show_entries",
                            "stream=codec_name,profile,width,height,r_frame_rate,pix_fmt,color_transfer,"
                            "color_primaries:format=duration,bit_rate",
                            "-of", "compact=p=0", str(out)], capture_output=True, text=True,
                           creationflags=media.NO_WINDOW)
    print(probe.stdout.strip())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (media.Cancelled, KeyboardInterrupt):
        print("\nStopped.")
        sys.exit(1)
