"""Tests for what Reelcut keeps on this PC and freeing up space (reelcut/space.py), on made-up
saved files in a temporary folder.

    python tools/test_space.py
"""
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throwaway  # noqa: E402, F401 - (first: a Reelcut folder of its own)
from reelcut import paths, space  # noqa: E402
from reelcut.media import Clip  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="reelcut-space-"))
paths.data_dir = lambda: TMP
paths.cache_dir = lambda: TMP / "cache"
paths.models_dir = lambda: TMP / "models"
DAY = 86400


PREVIEW = f"preview-v{space._current_versions()['preview']}.mp4"   # the copy as made now


def clip_folder(key: str, days_ago: float) -> Path:
    d = TMP / "cache" / key
    (d / "stills").mkdir(parents=True, exist_ok=True)
    (d / "ai-1234.json").write_text("{}" * 500)
    (d / "technical.json").write_text("{}" * 2000)
    (d / f"light-v{space._current_versions()['light']}.json").write_text("{}" * 100)
    (d / f"camera-v{space._current_versions()['camera']}.json").write_text("{}" * 100)
    (d / "motion-v1.npz").write_bytes(b"x" * 3000)     # measured the older way: no longer used
    (d / "motion-v2.npz").write_bytes(b"x" * 3000)
    (d / "motion-even-v2.npz").write_bytes(b"x" * 3000)
    (d / PREVIEW).write_bytes(b"x" * 400_000)
    for i in range(5):
        (d / "stills" / f"{i:05d}.jpg").write_bytes(b"x" * 40_000)
    (d / "stills" / "index.json").write_text("{}")
    t = time.time() - days_ago * DAY
    for p in [d, *d.rglob("*")]:
        os.utime(p, (t, t))
    return d


def test_what_is_kept_and_what_is_cleared():
    old = clip_folder("OLD-aaaaaaaaaaaa", 70)
    new = clip_folder("NEW-bbbbbbbbbbbb", 3)
    listed = clip_folder("LISTED-cccccccccccc", 100)     # on the list now: never cleared
    sound = TMP / "cache" / "sound"
    sound.mkdir(parents=True, exist_ok=True)
    (sound / "left-over.f32").write_bytes(b"x" * 1000)
    os.utime(sound / "left-over.f32", (time.time() - 2 * DAY,) * 2)
    (sound / "being-made.f32").write_bytes(b"x" * 1000)

    u = space.usage(None)
    assert len(u.clips) == 3 and u.big == 3 * (400_000 + 5 * 40_000 + 2), u.big
    freed = space.free(keep={listed.name})
    assert not (old / "stills").exists() and not (old / PREVIEW).exists()
    assert (old / "ai-1234.json").exists() and (old / "technical.json").exists() and (old / "motion-v2.npz").exists()
    assert (old / "motion-even-v2.npz").exists()
    assert (new / "stills").exists() and (new / PREVIEW).exists()          # used 3 days ago
    assert (listed / "stills").exists() and (listed / PREVIEW).exists()
    assert not any((d / "motion-v1.npz").exists() for d in (old, new, listed))    # older versions: gone
    assert not (sound / "left-over.f32").exists() and (sound / "being-made.f32").exists()
    assert freed == 400_000 + 5 * 40_000 + 2 + 3 * 3000 + 1000, freed

    # "Free up space": every clip not on the list, whatever its age.
    space.free(keep={listed.name}, unused_days=None)
    assert not (new / "stills").exists() and (listed / "stills").exists()
    assert space.usage(None).big == 400_000 + 5 * 40_000 + 2


def test_using_a_clip_keeps_it():
    d = clip_folder("USED-dddddddddddd", 90)
    space.mark_used(d.name)
    space.free()
    assert (d / "stills").exists()                       # used just now, though its files are old
    assert abs(space._last_used(d) - time.time()) < 5


def test_the_key_is_the_clips_own():
    f = TMP / "DJI_0001.MP4"
    f.write_bytes(b"x" * 1234)
    st = f.stat()
    c = Clip(path=f, duration=10, width=3840, height=2160, fps=59.94, codec="hevc", pix_fmt="yuv420p10le",
             bit_depth=10, transfer="arib-std-b67", primaries="bt2020", matrix="bt2020nc", camera="",
             recorded=datetime(2026, 9, 12), size=st.st_size, mtime_ns=st.st_mtime_ns)
    assert space.key_of(f) == c.key


def test_ai_models_and_which_is_used():
    root = TMP / "models" / "manifests" / "registry.ollama.ai" / "library" / "qwen3-vl"
    root.mkdir(parents=True, exist_ok=True)
    for tag, size in (("4b-instruct", 3_300_000_000), ("8b-instruct", 6_200_000_000)):
        (root / tag).write_text(json.dumps({"layers": [{"size": size - 1000}, {"size": 1000}]}))
    ms = space.models("qwen3-vl:4b-instruct")
    assert [(m.name, m.size, m.used) for m in ms] == [("qwen3-vl:4b-instruct", 3_300_000_000, True),
                                                     ("qwen3-vl:8b-instruct", 6_200_000_000, False)]
    assert all(m.used is None for m in space.models(None))      # no model chosen yet: nothing to offer
    assert space.size_text(6_200_000_000) == "6.2 GB" and space.size_text(17_000_000) == "17 MB"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    try:
        for t in tests:
            t()
            print("ok ", t.__name__)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} tests passed")
