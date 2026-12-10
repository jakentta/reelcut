"""The music: its length and a simple waveform to draw under the shots.

The song can set the video's length ("match the song") and is drawn under the shot strip so it is
clear where each shot sits. Its beats (beats.py) decide where the cuts go.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import paths
from .media import NO_WINDOW

MUSIC_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg"}
RATE = 4000          # samples per second read for the waveform (plenty for drawing it)
STEP = 0.05          # one waveform bar per this many seconds


@dataclass
class Song:
    path: Path
    duration: float
    peaks: np.ndarray    # loudness per STEP seconds, 0..1
    beats: object = field(default=None, repr=False, compare=False)   # beats.Beats, once worked out

    @property
    def name(self) -> str:
        return self.path.stem


def load(path: Path, with_beats: bool = False) -> Song:
    """Reads a music file once: its exact length and its waveform, and its beats if wanted (about a
    second the first time, then remembered)."""
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-hide_banner", "-nostdin", "-v", "error", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, creationflags=NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        msg = r.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError(f"Could not read the music file {path.name}" + (f": {msg[-1]}" if msg else "."))
    samples = np.frombuffer(r.stdout, np.float32)
    duration = len(samples) / RATE
    n = int(STEP * RATE)
    usable = samples[: len(samples) // n * n].reshape(-1, n)
    peaks = np.sqrt((usable ** 2).mean(axis=1)) if len(usable) else np.zeros(1)
    top = np.percentile(peaks, 99) if peaks.size else 0
    peaks = np.clip(peaks / top, 0, 1) if top > 0 else peaks
    song = Song(path, float(duration), peaks.astype(np.float32))
    if with_beats:
        from . import beats
        try:
            song.beats = beats.of(path)
        except (OSError, ValueError) as ex:      # the song still plays; the cuts just aren't on its beat
            import logging
            logging.getLogger(__name__).warning("beats of %s: %s", path, ex)
    return song
