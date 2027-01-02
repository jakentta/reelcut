"""What Reelcut keeps on this PC, and freeing up space.

Everything is in Reelcut's own folder (%USERPROFILE%\\.reelcut), never next to the clips:
  cache\\<clip>\\   one folder for each clip Reelcut has seen, named after the clip and a code made
                  from its place, size and date (a clip that is moved or changed counts as new):
      ai-*.json, view-*.json, technical.json, light-*.json, motion-*.npz, camera-*.json, standout-*.npz
                  the AI's answers and the measurements: small (under half a MB a clip). Always
                  kept, so the AI never has to look at a clip again.
      stills\\     the stills the AI looked at (about a third of the space): made again in a few
                  seconds (12 s for 2 minutes of 4K), without the AI.
      preview-*.mp4
                  the small preview copy (about two thirds): made again in the background (23 s
                  for 2 minutes of 4K).
      words-*.json
                  what is said in the clip, as text, with the user's corrections. Always kept.
  edits\\          the edits one was in before, with the changes made by hand (project.keep_open): small, the last 30.
  models\\         the AI models (Ollama's own files, and the speech AI in a folder of its own).
  music\\          songs downloaded from the free music libraries.

Each time a clip is used its folder is marked. When Reelcut starts, the stills and preview copies
of clips not used for UNUSED_DAYS days are cleared by themselves, and so are files left from older
versions of Reelcut (for example the movement measured the older way) and leftover sound files.
"Free up space" in the window clears them for every clip not on the list now, and can remove an AI
model this PC doesn't use.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import paths
from .media import cache_key, file_key

UNUSED_DAYS = 60
MARK = "last-used"
BIG = ("stills",)                                   # folders of a clip that can be made again
BIG_FILES = re.compile(r"preview(-tall)?-v\d+\.mp4$")   # ... and files
VERSIONED = re.compile(r"^(preview|preview-tall|light|motion|motion-even|camera|standout)-v(\d+)\.(mp4|json|npz)$")
NOT_CLIPS = {"luts", "music", "music-library", "preview", "sound"}


def key_of(path: Path) -> str:
    """The name of a clip's folder in the cache (media.Clip.key), from the file itself."""
    st = path.stat()
    return cache_key(path, st.st_size, st.st_mtime_ns)


def is_kept(key: str, keep) -> bool:
    """Whether a clip's folder belongs to a clip in `keep` (keys from key_of), also when it holds the
    converted version of flat footage or a clip that is turned the right way up."""
    return key in keep or file_key(key) in keep


def mark_used(key: str) -> None:
    """Notes that a clip was used now, so its stills and preview copy are kept a while longer."""
    d = paths.cache_dir() / key
    if d.is_dir():
        try:
            (d / MARK).touch()
        except OSError:
            pass


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _current_versions() -> dict[str, int]:
    from . import camera, light, proxies, standout, steady
    return {"preview": proxies.VERSION, "preview-tall": proxies.VERSION, "light": light.VERSION,
            "motion": steady.VERSION, "motion-even": steady.VERSION, "middle": steady.MIDDLE_VERSION,
            "camera": camera.VERSION, "standout": standout.VERSION}


@dataclass
class ClipCache:
    folder: Path
    last_used: float                 # seconds since 1970
    big: int                         # bytes in stills and preview copies (can be made again)
    small: int                       # bytes in the AI's answers and the measurements (always kept)

    @property
    def key(self) -> str:
        return self.folder.name


def _last_used(folder: Path) -> float:
    mark = folder / MARK
    if mark.exists():
        return mark.stat().st_mtime
    times = [p.stat().st_mtime for p in folder.iterdir()]
    return max(times) if times else folder.stat().st_mtime


def _is_big(p: Path) -> bool:
    return (p.is_dir() and p.name in BIG) or (p.is_file() and bool(BIG_FILES.match(p.name)))


def clip_caches() -> list[ClipCache]:
    root = paths.cache_dir()
    out = []
    if not root.is_dir():
        return out
    for d in root.iterdir():
        if not d.is_dir() or d.name in NOT_CLIPS:
            continue
        big = small = 0
        for p in d.iterdir():
            if _is_big(p):
                big += _size(p)
            else:
                small += _size(p)
        out.append(ClipCache(d, _last_used(d), big, small))
    return out


def _old_versions(folder: Path) -> list[Path]:
    now = _current_versions()
    out = []
    for p in folder.iterdir():
        m = VERSIONED.match(p.name)
        if m and int(m.group(2)) != now.get(m.group(1), int(m.group(2))):
            out.append(p)
    return out


def _remove(p: Path) -> int:
    n = _size(p)
    try:
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        return n
    except OSError:
        return 0


def free(keep: set[str] = frozenset(), unused_days: float | None = UNUSED_DAYS) -> int:
    """Clears the stills and preview copies of clips not in `keep` (their cache keys) and not used
    for `unused_days` days (None: whatever their age), and leftovers that are no longer needed.
    The AI's answers and the measurements are always kept. Returns the bytes freed."""
    freed = 0
    now = time.time()
    for c in clip_caches():
        for p in _old_versions(c.folder):
            freed += _remove(p)
        if is_kept(c.key, keep):
            continue
        if unused_days is not None and now - c.last_used < unused_days * 86400:
            continue
        for p in list(c.folder.iterdir()):
            if _is_big(p):
                freed += _remove(p)
    # A mixed soundtrack is tidied away once its video is made; one left by a stopped video isn't.
    sound = paths.cache_dir() / "sound"
    if sound.is_dir():
        for p in sound.glob("*.f32"):
            if now - p.stat().st_mtime > 86400:
                freed += _remove(p)
    return freed


# --- the AI models -------------------------------------------------------------------------------
@dataclass
class Model:
    name: str                        # e.g. "qwen3-vl:4b-instruct"
    size: int
    used: bool | None                # used on this PC (None: not known yet)


def models(used: str | None) -> list[Model]:
    """The AI models on this PC, from Ollama's own list of them (no need to start it). `used` is
    the model chosen for this graphics card, if one has been."""
    root = paths.models_dir() / "manifests"
    out = []
    if not root.is_dir():
        return out
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            size = sum(int(layer.get("size", 0)) for layer in d.get("layers", []))
        except (OSError, ValueError, TypeError):
            continue
        parts = f.relative_to(root).parts            # registry / namespace / model / tag
        name = f"{parts[-2]}:{parts[-1]}" if parts[-3:-2] == ("library",) else "/".join(parts[1:-1]) + f":{parts[-1]}"
        out.append(Model(name, size, None if used is None else name == used))
    return sorted(out, key=lambda m: m.name)


@dataclass
class Usage:
    clips: list[ClipCache] = field(default_factory=list)
    models: list[Model] = field(default_factory=list)
    speech: int = 0                  # the speech AI that writes down what is said (words.py)
    music: int = 0                   # downloaded songs
    other: int = 0                   # the rest of the cache (small)
    folder: Path = Path()

    @property
    def big(self) -> int:
        return sum(c.big for c in self.clips)

    @property
    def small(self) -> int:
        return sum(c.small for c in self.clips)

    @property
    def total(self) -> int:
        return self.big + self.small + sum(m.size for m in self.models) + self.speech + self.music + self.other


def usage(used_model: str | None) -> Usage:
    from . import words
    u = Usage(clip_caches(), models(used_model), speech=words.size_on_disk(), folder=paths.data_dir())
    music = paths.data_dir() / "music"
    u.music = _size(music) if music.is_dir() else 0
    root = paths.cache_dir()
    if root.is_dir():
        u.other = sum(_size(root / n) for n in NOT_CLIPS if (root / n).exists())
        u.other += sum(p.stat().st_size for p in root.iterdir() if p.is_file())
    return u


def size_text(n: int) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.1f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.0f} MB"
    return f"{n / 1e3:.0f} kB"
