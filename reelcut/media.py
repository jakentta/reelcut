"""Finding video clips in a folder and reading their details with ffprobe."""
from __future__ import annotations

import functools
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from . import paths

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mts", ".m2ts", ".360"}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# DJI_20260912140045_0032_D.MP4 -> recorded 2026-09-12 14:00:45 (camera's local time)
_DJI_NAME = re.compile(r"DJI_(\d{14})_")


TURNED = "-turned"       # in the cache key of a clip filmed on its side or upside down
CONVERTED = "-lut"       # in the cache key of flat footage that is converted


class Cancelled(Exception):
    """The user pressed Cancel."""


@dataclass
class Clip:
    path: Path
    duration: float
    width: int               # the right way up (see `turned`)
    height: int
    fps: float
    codec: str
    pix_fmt: str
    bit_depth: int
    transfer: str
    primaries: str
    matrix: str
    camera: str
    recorded: datetime
    size: int
    mtime_ns: int
    audio: bool = False      # has sound of its own (drones record none)
    log: str = ""            # filmed in a flat colour meant to be converted: "D-Log M" (see camera.log_profile)
    conversion: str = ""     # ... the .cube file that turns it into normal colour, in Reelcut's looks folder
    conversion_name: str = ""   # ... and what the user's file was called
    turned: int = 0          # degrees clockwise (90, 180, 270) that put the picture in the file the right way up

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def colour(self) -> str:
        """'hlg' or 'pq' for high-dynamic-range footage, otherwise 'normal'. Flat footage (`log`) is
        normal too: that is what it is converted to before anything else is done with it, or
        what it is treated as when the user wants it as filmed."""
        if self.transfer == "arib-std-b67":
            return "hlg"
        if self.transfer == "smpte2084":
            return "pq"
        return "normal"

    @property
    def is_drone(self) -> bool:
        cam = self.camera.lower()
        if any(w in cam for w in ("osmo", "action", "pocket", "gopro", "hero", "insta360")):
            return False
        if any(w in cam for w in ("mini", "air", "mavic", "avata", "neo", "flip", "fpv", "phantom",
                                  "inspire", "spark", "matrice", "fc")):
            return True
        # DJI drones without a camera tag still name their files DJI_YYYYMMDDhhmmss_NNNN_D.
        return bool(re.match(r"DJI_\d{14}_\d{4}_[DV]\.", self.name, re.I)) and not cam

    @property
    def key(self) -> str:
        """Identifies this exact file for the caches: path, size and modification time. Flat footage
        that is converted looks different, so its stills, preview copy and answers are its own. So
        are a turned clip's: up to version 0.11.2 they were made lying on their side."""
        key = cache_key(self.path, self.size, self.mtime_ns)
        if self.turned:
            key += f"{TURNED}{self.turned}"
        return f"{key}{CONVERTED}{self.conversion[:6]}" if self.conversion else key

    @property
    def upright(self) -> list[str]:
        """The ffmpeg steps that put the picture the right way up. Needed only for pictures that were
        worked on in the graphics card's own memory (stills, preview copies): others ffmpeg turns itself."""
        return {90: ["transpose=clock"], 180: ["hflip", "vflip"], 270: ["transpose=cclock"]}.get(self.turned, [])

    def as_stored(self, w: int, h: int) -> tuple[int, int]:
        """The size `w` x `h` of the picture as it lies in the file, before `upright`."""
        return (h, w) if self.turned in (90, 270) else (w, h)

    def describe(self) -> str:
        colour = {"hlg": "HLG", "pq": "HDR (PQ)", "normal": "normal colour"}[self.colour]
        if self.log:
            colour = f"{self.log}, converted to normal colour" if self.conversion else f"{self.log} (flat)"
        return (f"{self.width}x{self.height}, {self.fps:.2f} fps, {self.codec.upper()} {self.bit_depth}-bit, "
                f"{colour}, {self.duration:.1f} s")


def cache_key(path: Path, size: int, mtime_ns: int) -> str:
    """The name of a clip's folder in Reelcut's cache: its name and a code from its place, size
    and date, so a clip that is moved or changed counts as new."""
    return _cache_key(str(path), size, mtime_ns)


@functools.lru_cache(maxsize=10000)
def _cache_key(path: str, size: int, mtime_ns: int) -> str:
    """Remembered: choosing the shots asks for it thousands of times, and asking Windows each time for
    the full name of the file took most of the time a new cut took."""
    raw = f"{str(Path(path).resolve()).lower()}|{size}|{mtime_ns}"
    return f"{Path(path).stem}-{hashlib.sha1(raw.encode()).hexdigest()[:12]}"


_KEY = re.compile(rf"(.*-[0-9a-f]{{12}})(?:{TURNED}\d+)?(?:{CONVERTED}.*)?")


def file_key(key: str) -> str:
    """The cache key of the file itself, from the key of a clip that is turned or converted."""
    m = _KEY.fullmatch(key)
    return m.group(1) if m else key


def _turned(stream: dict) -> int:
    """How far the picture has to be turned, clockwise, to be the right way up. A camera held on its
    side or upside down records as always and only marks the file; players turn it by that mark."""
    for d in stream.get("side_data_list") or []:
        if "rotation" in d:
            angle = -float(d["rotation"]) % 360
            quarters = round(angle / 90)
            return quarters % 4 * 90 if abs(angle - quarters * 90) <= 2 else 0
    return 0


def _bit_depth(pix_fmt: str, bits_raw: str | None) -> int:
    if bits_raw and str(bits_raw).isdigit():
        return int(bits_raw)
    m = re.search(r"p(\d+)(le|be)?$", pix_fmt)
    return int(m.group(1)) if m else 8


def _recorded(path: Path, tags: dict, mtime: float) -> datetime:
    m = _DJI_NAME.search(path.name)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    created = tags.get("creation_time")
    if created:
        try:
            utc = datetime.fromisoformat(created.replace("Z", "+00:00"))
            if utc.year > 2000:
                return utc.astimezone().replace(tzinfo=None)
        except ValueError:
            pass
    return datetime.fromtimestamp(mtime)


def probe(path: Path) -> Clip:
    cmd = [str(paths.ffmpeg_tool("ffprobe")), "-v", "error",
           "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt,"
           "bits_per_raw_sample,color_transfer,color_primaries,color_space:stream_side_data=rotation:"
           "format=duration:format_tags",
           "-of", "json", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, creationflags=NO_WINDOW)
    if out.returncode != 0:
        raise ValueError(f"Could not read {path.name}: {out.stderr.strip()[:200]}")
    info = json.loads(out.stdout)
    streams = info.get("streams") or []
    video = [s for s in streams if s.get("codec_type") == "video"]
    if not video:
        raise ValueError(f"{path.name} has no video in it.")
    s = video[0]
    fmt = info.get("format", {})
    tags = fmt.get("tags", {}) or {}
    rate = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1"
    try:
        fps = float(Fraction(rate)) if rate != "0/0" else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0
    st = path.stat()
    pix_fmt = s.get("pix_fmt", "")
    turned = _turned(s)
    size = int(s.get("width") or 0), int(s.get("height") or 0)
    width, height = size[::-1] if turned in (90, 270) else size
    clip = Clip(
        path=path,
        duration=float(fmt.get("duration") or 0.0),
        width=width,
        height=height,
        fps=fps,
        codec=s.get("codec_name", "?"),
        pix_fmt=pix_fmt,
        bit_depth=_bit_depth(pix_fmt, s.get("bits_per_raw_sample")),
        transfer=s.get("color_transfer", ""),
        primaries=s.get("color_primaries", ""),
        matrix=s.get("color_space", ""),
        camera=tags.get("encoder", "") or tags.get("com.apple.quicktime.model", ""),
        recorded=_recorded(path, tags, st.st_mtime),
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        audio=any(x.get("codec_type") == "audio" for x in streams),
        turned=turned,
    )
    if clip.bit_depth > 8 and clip.colour == "normal":      # flat footage says "normal colour" in the file's labels
        from . import camera
        clip.log = camera.log_profile(path)
    return clip


def find_clips(folder: Path, include_subfolders: bool = False, progress=None) -> tuple[list[Clip], list[str]]:
    """All video clips in the folder, oldest first, plus plain-English notes about skipped files."""
    pattern = "**/*" if include_subfolders else "*"
    files = sorted(p for p in folder.glob(pattern)
                   if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and not p.name.startswith("."))
    clips, skipped = [], []
    for i, f in enumerate(files):
        if progress:
            progress(i, len(files), f.name)
        try:
            c = probe(f)
        except ValueError as e:
            skipped.append(str(e))
            continue
        if c.duration < 2:
            skipped.append(f"{f.name} is shorter than 2 seconds.")
            continue
        clips.append(c)
    clips.sort(key=lambda c: (c.recorded, c.name))
    return clips, skipped
