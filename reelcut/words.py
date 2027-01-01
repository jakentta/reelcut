"""What is said in the clips, written down as text with its times.

The speech AI is NVIDIA's Parakeet TDT 0.6B v3 (licence CC BY 4.0), in the form made for onnxruntime by
istupakov. It knows 25 European languages, hears by itself which one is spoken, also when it changes in the
middle of a clip, and says when each word was said. It runs on the processor, so it never has to take turns
with the AI that looks at the pictures, and is still about ten times as fast as the speech itself.
Two others were tried on real clips: Canary has to be told the language (told the wrong one, it translates),
and Whisper took some 25 times as long and wrote things nobody said where there was only noise.

Only the parts where the speech finder heard a voice (sound.py) are written down, not the calls it misses beside a
rapid: of the words written down there, two of three were others when the water was taken out first. The model is downloaded
once (660 MB), when the user asks for the text. What was written down is kept for each clip, and so are the
user's corrections.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import threading
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import paths, sound
from .media import Cancelled, Clip

NAME = "Parakeet"
SOURCE = "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/14bad591109f9512ad41f964d38c55b3c5d4a67e/"
FILES = {       # name: (bytes, SHA-256)
    "vocab.txt": (93939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
    "nemo128.onnx": (138778, "52a876971ab68a567d3654ae5790234601146ca2808381204e00fdc5b99a3c07"),
    "decoder_joint-model.int8.onnx": (23543873, "4a4a463225c6fb65618ce2d26b4a38e825a372a170b7dcbc1cd23a3e6d6dc5b0"),
    "encoder-model.int8.onnx": (636386400, "9aae7296cc0207f48dab8f983a8a359ec21cf7bdc224d0e70af1a817681cc441"),
}
SIZE = sum(n for n, _ in FILES.values())
CACHE_FILE = "words-v1.json"        # in the clip's folder; holds the user's corrections, so never cleared

RATE = 16000
STEP = 0.08                 # seconds of sound for each step of the model
MOST_AT_ONCE = 10           # words' parts at one step (it never needs that many)
# The model hears better with something before and after to go by: sentences up to TOGETHER seconds apart are
# given to it in one go, up to ABOUT seconds; a longer stretch without a pause is cut where it is quietest.
TOGETHER, ABOUT, LONGEST = 3.0, 30.0, 60.0
AIR = 0.5                   # seconds of sound around them
# How the text is divided into lines: at the end of a sentence, at a pause, and when it gets too long to read.
PAUSE, LONG = 1.2, 90       # seconds, letters


class WordsError(RuntimeError):
    pass


@dataclass(frozen=True)
class Word:
    start: float            # seconds into the clip
    end: float
    text: str


@dataclass(frozen=True)
class Line:
    """A sentence, or as much of it as can be read at once."""
    words: tuple[Word, ...]
    fixed: bool = False     # corrected by the user

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    def heard(self, a: float, b: float) -> tuple[Word, ...]:
        """The words of it said between two moments of the clip."""
        return tuple(w for w in self.words if a <= (w.start + w.end) / 2 < b)


# --- the model -------------------------------------------------------------------------------
def model_dir() -> Path:
    return paths.models_dir() / "parakeet-tdt-0.6b-v3"


def ready() -> bool:
    """Whether the model is on this PC. (Each file was checked when it was downloaded.)"""
    d = model_dir()
    return all((d / name).is_file() and (d / name).stat().st_size == n for name, (n, _) in FILES.items())


def size_on_disk() -> int:
    d = model_dir()
    return sum(p.stat().st_size for p in d.iterdir() if p.is_file()) if d.is_dir() else 0


def remove_model() -> None:
    d = model_dir()
    if d.is_dir():
        for p in d.iterdir():
            p.unlink()
        d.rmdir()


def download(progress=None, cancel=None) -> None:
    """Gets the files of the model that aren't here yet, checked. A stopped download goes on where it was."""
    d = model_dir()
    d.mkdir(parents=True, exist_ok=True)
    before = 0
    for name, (size, sha) in FILES.items():
        p = d / name
        if not (p.is_file() and p.stat().st_size == size):
            _fetch(name, p, size, sha, lambda n: progress and progress(before + n, SIZE), cancel)
        before += size


def _fetch(name: str, p: Path, size: int, sha: str, progress, cancel) -> None:
    part = p.with_name(p.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    try:
        if have < size:
            head = {"User-Agent": "Reelcut"} | ({"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(urllib.request.Request(SOURCE + name, headers=head), timeout=60) as r:
                if have and r.status != 206:            # (it sends the whole file after all)
                    have = 0
                with part.open("ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        if cancel and cancel():
                            raise Cancelled
                        f.write(chunk)
                        have += len(chunk)
                        progress(have)
    except OSError as e:
        raise WordsError(f"The speech AI could not be downloaded: {e}. Turn the text on again to go on "
                         f"from where it stopped.") from e
    if have < size:
        raise WordsError("The download of the speech AI broke off. Turn the text on again to go on from where it stopped.")
    h = hashlib.sha256()
    with part.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    if h.hexdigest() != sha:
        part.unlink()
        raise WordsError("The downloaded speech AI was not the expected file, so it wasn't used.")
    part.replace(p)


def _alphabets() -> set[str]:
    """Which of Greek and Cyrillic letters the user's Windows is set up for (its languages and keyboards)."""
    codes = set()
    try:
        u32, k32 = ctypes.windll.user32, ctypes.windll.kernel32
        codes |= {k32.GetUserDefaultUILanguage(), k32.GetUserDefaultLCID()}
        n = u32.GetKeyboardLayoutList(0, None)
        got = (ctypes.c_void_p * max(n, 1))()
        u32.GetKeyboardLayoutList(n, got)
        codes |= {h or 0 for h in got}
    except (AttributeError, OSError):
        pass
    main = {c & 0x3FF for c in codes}
    return ({"GREEK"} if 0x08 in main else set()) | ({"CYRILLIC"} if main & {0x02, 0x19, 0x22, 0x23, 0x2F, 0x1A} else set())


class Writer:
    """The speech AI, loaded: it takes about 1 GB of memory until it is let go."""

    def __init__(self, alphabets: set[str] | None = None):
        import onnxruntime
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = max(2, (os.cpu_count() or 4) // 3)      # (the window needs some as well)
        opts.inter_op_num_threads = 1

        def load(name):
            return onnxruntime.InferenceSession(str(model_dir() / name), sess_options=opts,
                                                providers=["CPUExecutionProvider"])
        self.features, self.encoder, self.decoder = (load(n) for n in (
            "nemo128.onnx", "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx"))
        self.parts: list[str] = []
        for line in (model_dir() / "vocab.txt").read_text(encoding="utf-8").splitlines():
            part, _, number = line.rpartition(" ")
            assert int(number) == len(self.parts)
            self.parts.append(part)
        self.blank = self.parts.index("<blk>")
        # Now and then it takes a mumble for Russian. Letters nobody here uses are never the answer.
        alphabets = _alphabets() if alphabets is None else alphabets
        unwanted = {"GREEK", "CYRILLIC"} - alphabets
        self.never = np.array([any(unicodedata.name(c, "").split(" ")[0] in unwanted for c in p) or
                               (p.startswith("<") and p != "<blk>") for p in self.parts])
        shapes = {x.name: x.shape for x in self.decoder.get_inputs()}
        self._empty = [np.zeros((shapes[n][0], 1, shapes[n][2]), np.float32) for n in ("input_states_1", "input_states_2")]

    def words(self, samples: np.ndarray) -> list[Word]:
        """What is said in 16 kHz mono sound, with times from its beginning."""
        if len(samples) < RATE // 10:
            return []
        wave = np.asarray(samples, np.float32)[None]
        names = [i.name for i in self.features.get_inputs()]
        feats, n = self.features.run(None, dict(zip(names, (wave, np.array([wave.shape[1]], np.int64)))))
        out, n = self.encoder.run(["outputs", "encoded_lengths"], {"audio_signal": feats, "length": n})
        out, n = out[0], min(int(n[0]), out.shape[2])
        found, last, state, t, here = [], self.blank, self._empty, 0, 0
        while t < n:
            scores, s1, s2 = self.decoder.run(["outputs", "output_states_1", "output_states_2"], {
                "encoder_outputs": out[None, :, t:t + 1], "targets": np.array([[last]], np.int32),
                "target_length": np.array([1], np.int32), "input_states_1": state[0], "input_states_2": state[1]})
            scores = scores.reshape(-1)
            of_parts = np.where(self.never, -np.inf, scores[:len(self.parts)])
            part, skip = int(of_parts.argmax()), int(scores[len(self.parts):].argmax())
            if part != self.blank:
                last, state = part, (s1, s2)
                found.append((t * STEP, (t + max(skip, 1)) * STEP, self.parts[part]))
                here += 1
            if skip > 0:
                t, here = t + skip, 0
            elif part == self.blank or here >= MOST_AT_ONCE:
                t, here = t + 1, 0
        return _whole_words(found)


def _whole_words(parts: list[tuple[float, float, str]]) -> list[Word]:
    out: list[Word] = []
    for a, b, text in parts:
        new = text.startswith("\u2581")             # (the model's mark for the beginning of a word)
        text = text.replace("\u2581", " ").strip()
        if out and not new:
            out[-1] = Word(out[-1].start, b, out[-1].text + text)
        elif text or new:
            out.append(Word(a, b, text))
    return [w for w in out if w.text]


# --- from a clip to its lines ----------------------------------------------------------------
def stretches(said: list[tuple[float, float]], duration: float, samples: np.ndarray | None = None) -> list[tuple[float, float]]:
    """The parts of the clip given to the model one by one, from where speech was found in it."""
    groups: list[list[float]] = []
    for a, b in sorted(said):
        if groups and a - groups[-1][1] < TOGETHER and b - groups[-1][0] <= ABOUT:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    cut: list[tuple[float, float]] = []
    for a, b in groups:
        while b - a > LONGEST:
            m = _quietest(samples, a + ABOUT, a + LONGEST) if samples is not None else a + ABOUT
            cut.append((a, m))
            a = m
        cut.append((a, b))
    out = []
    for i, (a, b) in enumerate(cut):
        before = cut[i - 1][1] if i else -1e9
        after = cut[i + 1][0] if i + 1 < len(cut) else 1e9
        out.append((max(0.0, a - min(AIR, (a - before) / 2)), min(duration, b + min(AIR, (after - b) / 2))))
    return out


def _quietest(samples: np.ndarray, a: float, b: float) -> float:
    n = RATE // 5
    x = samples[int(a * RATE):int(b * RATE)]
    loud = [float(np.square(x[i:i + n]).mean()) for i in range(0, max(1, len(x) - n), n // 2)]
    return a + (int(np.argmin(loud)) * (n // 2) + n / 2) / RATE


_ENDS = re.compile(r"[?!…]$|(?<!\d)(?<!\bMr)(?<!\bMrs)(?<!\bDr)\.$")     # (not "20." nor "Mr.")


def lines(words: list[Word]) -> list[Line]:
    out: list[list[Word]] = []
    for w in words:
        if out:
            now = out[-1]
            letters = sum(len(x.text) + 1 for x in now)
            if not (_ENDS.search(now[-1].text) or w.start - now[-1].end >= PAUSE or letters + len(w.text) > LONG
                    or (letters > LONG * 0.6 and now[-1].text[-1] in ",;:")):
                now.append(w)
                continue
        out.append([w])
    return [Line(tuple(x)) for x in out]


def corrected(line: Line, text: str) -> Line:
    """The line with the user's words in it. As many words as before keep their times; otherwise they are spread
    over the time the line took."""
    new = text.split()
    if not new or new == line.text.split():
        return line
    old = line.words
    if len(new) == len(old):
        return Line(tuple(Word(w.start, w.end, t) for w, t in zip(old, new)), True)
    # By letters: a long word takes longer to say.
    done, whole, at = 0, sum(len(t) + 1 for t in new), []
    for t in new:
        at.append((done / whole, (done + len(t) + 1) / whole))
        done += len(t) + 1
    a, d = line.start, line.end - line.start
    return Line(tuple(Word(round(a + x * d, 3), round(a + y * d, 3), t) for (x, y), t in zip(at, new)), True)


# --- kept for each clip ------------------------------------------------------------------------
_saving = threading.Lock()


def _file(clip: Clip) -> Path:
    return paths.cache_dir() / clip.key / CACHE_FILE


def known(clip: Clip) -> list[Line] | None:
    """What was written down for this clip before, or None if it hasn't been listened to."""
    if not clip.audio:
        return []
    try:
        d = json.loads(_file(clip).read_text(encoding="utf-8"))
        return [Line(tuple(Word(*w) for w in x["words"]), bool(x.get("fixed"))) for x in d["lines"] if x["words"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def keep(clip: Clip, found: list[Line]) -> None:
    f = _file(clip)
    d = {"model": "parakeet-tdt-0.6b-v3", "lines": [
        {"words": [[round(w.start, 3), round(w.end, 3), w.text] for w in x.words]} | ({"fixed": True} if x.fixed else {})
        for x in found]}
    with _saving:
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(".part")
        part.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        part.replace(f)


def write_down(clip: Clip, writer: Writer, cancel=None) -> list[Line]:
    """What is said in the clip. Kept, so asked again it's instant."""
    hit = known(clip)
    if hit is not None:
        return hit
    said = sound.clear_speech(clip, cancel=cancel)
    words: list[Word] = []
    if said:
        x = sound.decode(sound.quick_source(clip), rate=RATE, channels=1)[:, 0]
        for a, b in stretches(said, len(x) / RATE, x):
            if cancel and cancel():
                raise Cancelled
            words += [Word(round(a + w.start, 3), round(a + w.end, 3), w.text)
                      for w in writer.words(x[int(a * RATE):int(b * RATE)])]
    found = lines(words)
    keep(clip, found)
    return found


# --- what the window shows ---------------------------------------------------------------------
@dataclass(frozen=True)
class Row:
    """One line of the list: `at` is where it is said, in the video or in the clip."""
    at: float
    text: str
    key: str                        # the clip
    line: Line
    shot: object = field(default=None, compare=False)      # the shot of the video it is heard in, if it is
    n: int = 0                      # ... its number


def in_video(shots, starts, known_lines: dict[str, list[Line]]) -> list[Row]:
    """What is said in the video, at its times: only the words that are in the shots."""
    out = []
    for n, (s, st) in enumerate(zip(shots, starts), 1):
        for line in known_lines.get(s.clip.key) or ():
            heard = line.heard(s.start, s.end)
            if heard:
                text = " ".join(w.text for w in heard)
                text = ("… " if heard[0] is not line.words[0] else "") + text + ("" if heard[-1] is line.words[-1] else " …")
                out.append(Row(st + max(0.0, heard[0].start - s.start) / s.speed, text, s.clip.key, line, s, n))
    return out


def in_clip(key: str, found: list[Line], shots) -> list[Row]:
    """Everything said in one clip, at the clip's times, and the shot each line is in."""
    out = []
    for line in found:
        hit = next(((s, n) for n, s in enumerate(shots, 1) if s.clip.key == key and line.heard(s.start, s.end)), (None, 0))
        out.append(Row(line.start, line.text, key, line, *hit))
    return out


def at(found: list[Line] | None, t: float) -> Line | None:
    """The line being said at a moment of the clip. It stays for a second, or until the next one."""
    now = None
    for line in found or ():
        if line.start - 0.05 <= t:
            now = line
    return now if now is not None and t <= now.end + 1.0 else None
