"""First real video (build step 2): the picks, cut from the 4K originals, joined with dissolves,
with a music track underneath.

    python tools/make_video.py "D:\\Videos\\Flight" --music "D:\\Music\\song.mp3"

Uses the same analysis as tools/proof_of_picks.py (from the cache when it was run before), and
saves the video in an "Output" folder next to the clips. The clips themselves are never changed.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reelcut import (camera, light, looks, media, paths, pipeline, render, shape, sheet, sound, standout, steady,  # noqa: E402
                     titles, views)


def chosen_looks(text: str, strength: float) -> dict:
    """The looks named in `text`: "warm,cinematic:60" is all of Warm (or `strength` of it, 0-100) and
    60 % of Cinematic; the path of a .cube file is a look too. As parts of a looks.Grade."""
    found, own = [], {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        name, much = re.fullmatch(r"(.*?)(?::(\d+(?:\.\d+)?))?", part).groups()
        much = min(100.0, float(much or strength)) / 100
        cube = Path(name)
        if name in looks.NAMES:
            found.append((name, much))
        elif name == "none":
            continue
        elif cube.suffix.lower() != ".cube" or not cube.exists():
            raise ValueError(f"There is no look called {name}. Choose from {', '.join(looks.NAMES)}, or give a .cube file.")
        else:
            try:
                own = dict(lut=looks.add_cube(cube), lut_name=cube.stem)
            except looks.BadCube as ex:
                raise ValueError(f"{cube.name} can't be used as a look: {ex}.") from None
            found.append((looks.OWN, much))
    return dict(looks=tuple(found), **own)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pipeline.add_arguments(ap)
    ap.add_argument("--music", type=Path, help="music file (mp3, wav, m4a, flac)")
    ap.add_argument("--transition", type=float, default=1.0, help="dissolve length in seconds (0 = hard cuts)")
    ap.add_argument("--resolution", choices=["4k", "1080p"], default="4k")
    ap.add_argument("--shape", choices=list(shape.SHAPES), default="wide",
                    help="wide (16:9), tall (9:16, for phones) or square (1:1); a tall or square window is "
                         "placed on what stands out in each shot")
    ap.add_argument("--title", default="", help="title text at the start")
    ap.add_argument("--subtitle", default="", help="a smaller line under the title")
    ap.add_argument("--end-text", default="", help="text at the end")
    ap.add_argument("--codec", choices=["hevc", "h264"], default="hevc")
    ap.add_argument("--colour", choices=["auto", "hdr", "normal"], default="auto",
                    help="auto = HDR (HLG) when every shot is HLG footage, otherwise normal colour")
    ap.add_argument("--as-filmed", action="store_true",
                    help="leave each shot's brightness as filmed (normally dark and bright shots are evened out)")
    ap.add_argument("--no-hold", action="store_true",
                    help="leave the camera's own exposure changes within each shot as filmed (normally, in "
                         "clips from DJI drones, they are evened out)")
    ap.add_argument("--no-steady", action="store_true",
                    help="leave shots that shake as filmed (normally they are steadied, enlarged a few per cent)")
    ap.add_argument("--look", default="none", metavar="LOOK",
                    help=f"colour looks: {', '.join(looks.NAMES)}, or the path of your own .cube file; several are "
                         "combined, each with its own strength if you like: warm,cinematic:60")
    for name, what in (("strength", "how much of the looks to use, 0 to 100 (normally 100)"),
                       ("brightness", "the whole video, in stops (-1.5 to 1.5)"),
                       ("contrast", "-100 to 100"),
                       ("blacks", "the darkest parts, -100 (darker, down to black) to 100 (lighter)"), ("saturation", "-100 to 100"),
                       ("warmth", "-100 (cooler) to 100 (warmer)"), ("tint", "-100 (greener) to 100 (more magenta)"),
                       ("halation", "a red-orange glow round bright things, as on film, 0 to 100"),
                       ("glow", "bright things shine softly into what is around them, 0 to 100"),
                       ("grain", "film grain, 0 to 100")):
        ap.add_argument(f"--{name}", type=float, default=100 if name == "strength" else 0, help=what)
    ap.add_argument("--clip-sound", choices=list(sound.MODES), default="speech",
                    help="the clips' own sound: only where someone speaks (the music is lowered then), "
                         "all of it under the music, or none (drone clips have none anyway)")
    ap.add_argument("--shots", type=int, default=0, help="only the first N shots (for a quick test)")
    ap.add_argument("--out", type=Path, help="where to save the video (default: Output folder next to the clips)")
    args = ap.parse_args()
    if args.music and not args.music.exists():
        print(f"The music file was not found: {args.music}")
        return 1

    try:
        sliders = looks.Grade.from_dict(dict(exposure=args.brightness, **{
            k: getattr(args, k) / 100 for k in ("contrast", "blacks", "saturation", "warmth", "tint", "halation", "glow", "grain")}))
        grade = replace(sliders, **chosen_looks(args.look, args.strength))
    except ValueError as ex:
        print(ex)
        return 1

    a = pipeline.analyse_folder(args.folder, pipeline.settings_from(args), progress=pipeline.console_progress())
    a.scorer.server.stop()   # free the graphics card's memory for the video
    picks = a.chosen
    # No two picks where the camera only carries on from one to the other (reelcut/views.py): one
    # long drone flight would otherwise come out as bits that skip ahead. The better one stays.
    look = views.Views({c.key: camera.read(c) for c in {m.clip.key: m.clip for m in picks}.values()})

    def carries_on(m, o) -> bool:
        first, then = sorted((m, o), key=lambda x: views.real_time(x.clip, x.start))
        return (first.clip is then.clip and then.start < first.end) or \
            look.same(first.clip, first.end, then.clip, then.start)
    kept: list = []
    for m in sorted(picks, key=lambda m: -m.score):
        if not any(carries_on(m, o) for o in kept):
            kept.append(m)
    if len(kept) < len(picks):
        print(f"Left out {len(picks) - len(kept)} moment(s) where the camera only carries on from another")
    picks = [m for m in picks if any(m is k for k in kept)]
    if args.as_filmed:
        shots = [render.Shot(m.clip, m.start, m.end) for m in picks]
    else:
        # Even out the brightness: measure each clip's light (about 4 s per clip, then remembered)
        # and bring each shot part of the way to the middle brightness of all the shots.
        lights = {c.key: light.measure(c) for c in {m.clip.key: m.clip for m in picks}.values()}
        stats = [lights[m.clip.key].span(m.start, m.end) if lights.get(m.clip.key) else None for m in picks]
        middle = light.target(stats)
        shots = [render.Shot(m.clip, m.start, m.end, *(light.correction(st, m.clip.colour, middle) if st else (0.0, 0.0)))
                 for m, st in zip(picks, stats)]
        print("Brightness evened out: " + ", ".join(f"{x.stops:+.1f}" if abs(x.stops) >= 0.05 else "0"
                                                    for x in shots) + " stops")
    if args.shots:
        shots = shots[:args.shots]
    if not args.no_hold:
        # The camera's own record of each frame (DJI drones): undo its exposure changes within shots.
        held = []
        for i, s in enumerate(shots, 1):
            lit, cam = light.measure(s.clip), camera.read(s.clip)
            s.hold = (light.hold(cam, lit, s.start, s.end, s.clip.colour, s.stops + grade.exposure)
                      if lit and cam else None)
            if s.hold is not None:
                held.append(f"{i} ({s.hold.range:.1f})")
        print("Exposure held steady (stops evened out): shots " + ", ".join(held) if held else
              "No shot needs its exposure held.")
    if not args.no_steady:
        # Follow the picture in each clip's preview copy (about a fifth of a second per second of
        # footage, then remembered) and steady the shots that shake.
        motions = {c.key: steady.measure(c) for c in {s.clip.key: s.clip for s in shots}.values()}
        for s in shots:
            m = motions.get(s.clip.key)
            st = steady.for_shot(m, s.start, s.end) if m is not None else None
            s.steady = st if st is not None and st.steadied else None
        done = [f"{i} ({(s.steady.zoom - 1) * 100:.0f} %)" for i, s in enumerate(shots, 1) if s.steady]
        print("Steadied (enlarged): shots " + ", ".join(done) if done else "No shot shakes.")
    w, h = shape.size(args.shape, args.resolution == "4k")
    for s in shots:
        axis = shape.cuts(s.clip.width, s.clip.height, w, h)
        if axis:
            cw, ch, _, _ = shape.window(s.clip.width, s.clip.height, w, h)
            s.at = standout.place(standout.measure(s.clip), s.start, s.end,
                                  cw / s.clip.width if axis == "x" else ch / s.clip.height, axis)
    if args.shape != "wide":
        print("Window of each shot (0 = left, 1 = right): " + ", ".join(f"{s.at:.2f}" for s in shots))
    hdr = args.colour == "hdr" or (args.colour == "auto" and render.can_be_hdr(shots))
    opts = render.RenderOptions(width=w, height=h, transition=args.transition, music=args.music, codec=args.codec,
                                hdr=hdr, titles=titles.Titles(args.title, args.subtitle, args.end_text), grade=grade)
    out = args.out or render.output_path(args.folder)
    length = render.video_length(shots, opts)

    colour = "HDR (HLG, 10-bit H.265)" if hdr else "normal colour"
    print(f"\n\nMaking a {args.shape} {w} x {h} {colour} video of {len(shots)} shots, {sheet.mmss(length)} long:")
    for i, s in enumerate(shots, 1):
        print(f"  {i:2}. {s.clip.name}  {sheet.mmss(s.start)} - {sheet.mmss(s.end)}")
    t0 = time.time()

    def show(f):
        spent = time.time() - t0
        left = spent / f * (1 - f) if f > 0.02 else None
        print(f"\r  {f:.0%}" + (f", about {pipeline.minutes(left)} left" if left else "") + "     ", end="", flush=True)
    track = sound.soundtrack(shots, opts, args.clip_sound)
    if track:
        opts.soundtrack = track
        print("  The clips' own sound is mixed in, with the music lowered where someone speaks.")
    try:
        render.render(shots, out, opts, progress=show)
    finally:
        if track:
            track.unlink(missing_ok=True)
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
