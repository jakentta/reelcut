"""The vision AI: Reelcut's own copy of Ollama running Qwen3-VL, all on this PC.

- Starts Ollama in the background on its own port, with the models in Reelcut's own data
  folder, and stops it again when Reelcut closes.
- Uses the 8B model when it fits completely in the graphics card's memory, otherwise the 4B one.
- Asks for JSON answers at temperature 0, and caches every answer, keyed by clip + time +
  prompt + model, so changing only the edit options never runs the AI again.
"""
from __future__ import annotations

import atexit
import base64
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import paths, win
from .media import NO_WINDOW, Clip

MODELS = ["qwen3-vl:8b-instruct", "qwen3-vl:4b-instruct"]
MODEL_SIZES_GB = {"qwen3-vl:8b-instruct": 6.2, "qwen3-vl:4b-instruct": 3.3}
NUM_CTX = 4096
PROMPT_VERSION = 3
IN_THE_AIR = "a drone flying in the air"
ON_THE_GROUND = "a camera sitting on a car, on the ground or held by a person"

PROBLEMS = [
    "take-off or landing",
    "propeller or drone in view",
    "something blocking the view",
    "ground close up (not a planned top-down view)",
    "mostly sky",
    "horizon tilted",
    "blurry",
    "too dark",
    "too bright",
    "camera turning or tilting quickly",
    "nothing in particular to see",
]

SYSTEM = (
    "You help pick the best moments from drone and action-camera videos for a short highlight video. "
    "You are shown a few stills taken one second apart from one clip, in order. Judge the moment they "
    "show together. Look carefully at the whole picture, including the edges and the bottom. Be strict "
    "and use the whole scale: in a typical flight most moments score 3 to 6, and only a few score 8 or more."
)

USER = """What the viewer finds interesting: {interests}

These stills are from {where}.

Answer in this order:
- "bottom_edge": what is along the bottom edge of the pictures?
- "taken_from": were these taken from a drone flying in the air, or from a camera sitting on a car, on the ground or held by a person?
- "blocked": is any part of the pictures covered by something very close to the camera (a car, a roof, a hand, a propeller, a leg of the drone)?
- "description": one short sentence (at most 15 words) naming the main subject, e.g. "lone tree in a yellow canola field, seen from above".
- "problems": any of these that you can see, or an empty list: {problems}.
  Part of a car, a person, hands, a landing pad, or the ground right below the drone, at the start or end of a clip, means "take-off or landing".
  Anything close to the camera covering part of the picture (a car bonnet, a roof, a branch, a finger) is "something blocking the view".
- "camera": how the view changes across the stills.
- "interest": the score for the highlight video, 0 to 10:
  9-10: exactly what the viewer described, well framed and striking. A shot to open or end the video with.
  7-8: clearly shows something the viewer described, or is a strong, attractive shot.
  5-6: pleasant scenery, but nothing the viewer asked for in particular.
  2-4: dull: empty transit, plain ground or sky, nothing to look at.
  0-1: unusable: take-off or landing, propellers or the drone in view, something blocking the view, badly blurred.
  Any problem lowers the score.

Answer only with JSON."""

# The order of the fields matters: the model writes them in this order, so it looks at the edges,
# describes what it sees and lists the problems before it decides the score. Small models miss a
# car bonnet along the bottom when asked for a list of problems, but see it when asked plainly
# what is along the bottom edge.
SCHEMA = {
    "type": "object",
    "properties": {
        "bottom_edge": {"type": "string"},
        "taken_from": {"type": "string", "enum": [IN_THE_AIR, ON_THE_GROUND]},
        "blocked": {"type": "boolean"},
        "description": {"type": "string"},
        "problems": {"type": "array", "items": {"type": "string", "enum": PROBLEMS}},
        "camera": {"type": "string", "enum": ["still", "forward", "backward", "sideways", "orbit",
                                              "rising", "descending", "turning", "tilting"]},
        "interest": {"type": "integer", "minimum": 0, "maximum": 10},
    },
    "required": ["bottom_edge", "taken_from", "blocked", "description", "problems", "camera", "interest"],
}


def where_text(start: float, end: float, duration: float) -> str:
    def mmss(t: float) -> str:
        return f"{int(t // 60)}:{int(t % 60):02d}"
    s = f"{mmss(start)} to {mmss(end)} of a clip {mmss(duration)} long"
    if start < 4:
        s += " (the first seconds of the clip)"
    elif end > duration - 4:
        s += " (the last seconds of the clip)"
    return s


SAME_QUESTION = (
    "Two stills from drone videos. Name the main subject of each in a few words, then say whether they "
    "show the SAME subject: the same individual tree, building or town, possibly from a different height, "
    "angle or distance. Two different trees in similar fields are NOT the same. Answer in JSON."
)
# For footage not filmed from a drone (people, animals, action): a repeat is the same people doing
# the same thing again, not the same place. Asked the drone question about 125 pairs of moments
# filmed at a swimming pool, the AI found all 8 real repeats but called 26 other pairs "the same"
# too, whatever the people did: it was the same pool. Of the versions tried, this one found 6 of
# the 8 with one wrong "same".
SAME_QUESTION_GROUND = (
    "Two stills from videos. For each, say in a few words who is in it and what they are doing. Then say "
    "whether both show the same person or people doing the same thing (the same activity, in the same spot), "
    "even if seen from a different angle or distance, or a moment later. Other people, or the same people "
    "doing something else, are NOT the same. Answer in JSON."
)
SAME_SCHEMA = {
    "type": "object",
    "properties": {"first": {"type": "string"}, "second": {"type": "string"}, "same": {"type": "boolean"}},
    "required": ["first", "second", "same"],
}


class AIError(RuntimeError):
    pass


MAX_LOG = 5_000_000        # bytes: a full log is moved aside (one older one is kept), or it would grow for ever


def _log_file() -> Path:
    f = paths.logs_dir() / "ollama.log"
    try:
        if f.stat().st_size > MAX_LOG:
            os.replace(f, f.with_name("ollama-before.log"))
    except OSError:                        # none yet, or another program reads it
        pass
    return f


class OllamaServer:
    """Reelcut's own copy of Ollama."""

    def __init__(self, port: int = paths.OLLAMA_PORT):
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None

    def _call(self, path: str, body: dict | None = None, timeout: float = 600, method: str | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data,
                                     headers={"Content-Type": "application/json"},
                                     method=method or ("POST" if body is not None else "GET"))
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def running(self) -> bool:
        try:
            self._call("/api/version", timeout=2)
            return True
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def start(self) -> None:
        if self.running():
            return
        env = dict(os.environ)
        env.update({
            "OLLAMA_HOST": f"127.0.0.1:{self.port}",
            "OLLAMA_MODELS": str(paths.models_dir()),
            "OLLAMA_FLASH_ATTENTION": "1",     # less graphics memory for the same work
            "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_MAX_LOADED_MODELS": "1",
            "OLLAMA_NO_CLOUD": "1",            # never use Ollama's online models
            "OLLAMA_KEEP_ALIVE": "30m",
        })
        log = open(_log_file(), "ab")
        self.proc = subprocess.Popen([str(paths.ollama_exe()), "serve"], env=env, stdout=log,
                                     stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        win.ends_with_us(self.proc)        # also when Reelcut crashes
        atexit.register(self.stop)
        for _ in range(120):
            if self.running():
                return
            if self.proc.poll() is not None:
                raise AIError("The AI engine stopped as soon as it started. See ollama.log in Reelcut's logs folder.")
            time.sleep(0.5)
        raise AIError("The AI engine did not start within a minute.")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    # --- models ---------------------------------------------------------------------------
    def installed(self) -> set[str]:
        return {m["name"] for m in self._call("/api/tags").get("models", [])}

    def download(self, model: str, progress=None) -> None:
        """Downloads a model, calling progress(done_bytes, total_bytes)."""
        req = urllib.request.Request(self.url + "/api/pull", json.dumps({"model": model}).encode(),
                                     {"Content-Type": "application/json"})
        layers: dict[str, tuple[int, int]] = {}
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                msg = json.loads(line)
                if "error" in msg:
                    raise AIError(f"Downloading the AI model failed: {msg['error']}")
                if msg.get("digest") and msg.get("total"):
                    layers[msg["digest"]] = (msg.get("completed", 0), msg["total"])
                    if progress:
                        progress(sum(c for c, _ in layers.values()), sum(t for _, t in layers.values()))

    def remove(self, model: str) -> None:
        """Deletes a model from this PC (its files are shared with no other model)."""
        req = urllib.request.Request(self.url + "/api/delete", json.dumps({"model": model}).encode(),
                                     {"Content-Type": "application/json"}, method="DELETE")
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()

    def unload(self, model: str) -> None:
        try:
            self._call("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        except (urllib.error.URLError, OSError):
            pass

    def gpu_share(self, model: str) -> float | None:
        """How much of the loaded model is in graphics memory (1.0 = all of it)."""
        for m in self._call("/api/ps").get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return m.get("size_vram", 0) / max(m.get("size", 1), 1)
        return None

    def chat(self, model: str, images: list[bytes], text: str, timeout: float = 300,
             schema: dict | None = None, system: str | None = SYSTEM) -> dict:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": text,
                         "images": [base64.b64encode(i).decode() for i in images]})
        body = {
            "model": model, "stream": False, "think": False, "format": schema or SCHEMA, "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX, "num_predict": 200},
            "messages": messages,
        }
        try:
            return self._call("/api/chat", body, timeout=timeout)
        except urllib.error.HTTPError as e:
            raise AIError(f"The AI engine refused the request: {e.read().decode(errors='replace')[:300]}")


@dataclass
class ModelChoice:
    model: str
    gpu_share: float
    note: str = ""


# Graphics card memory each model needs to run entirely on the card (the 8B one fits only 88% in
# 8 GB), so a card that is clearly too small never downloads it just to find that out.
MIN_GPU_GB = {"qwen3-vl:8b-instruct": 10.0, "qwen3-vl:4b-instruct": 0.0}


def gpu_memory_gb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, creationflags=NO_WINDOW, timeout=10)
        return int(out.stdout.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def choose_model(server: OllamaServer, sample_images: list[bytes], say=print,
                 download_progress=None) -> ModelChoice:
    """The 8B model if it runs entirely on the graphics card, otherwise the 4B one."""
    have = server.installed()
    gb = gpu_memory_gb()
    models = [m for m in MODELS if gb is None or gb >= MIN_GPU_GB[m]] or MODELS[-1:]
    if models[0] != MODELS[0]:
        say(f"The graphics card has {gb:.0f} GB of memory, so Reelcut uses the {models[0]} model, "
            f"which fits in it completely.")
    for i, model in enumerate(models):
        if model not in have:
            say(f"Downloading the AI model ({MODEL_SIZES_GB[model]:.1f} GB, one time only)...")
            server.download(model, download_progress)
        say(f"Loading the AI model {model}...")
        # Load with real stills so the picture part of the model is in memory too.
        server.chat(model, sample_images, "Describe this in one sentence. Answer in JSON.")
        share = server.gpu_share(model) or 0.0
        if share >= 0.999:
            return ModelChoice(model, share)
        if i + 1 < len(models):
            say(f"The {model} model does not fit completely in the graphics card's memory "
                f"({share:.0%} fits; the rest would run slowly on the processor). "
                f"Switching to the smaller {models[i + 1]} model, which fits.")
            server.unload(model)
        else:
            return ModelChoice(model, share, note=f"Only {share:.0%} of the AI model fits in the graphics "
                                                  "card's memory, so the analysis will be slower.")
    raise AIError("No AI model could be loaded.")


@dataclass
class Verdict:
    interest: int           # after Reelcut's own rules (see Scorer.score)
    description: str
    problems: list[str] = field(default_factory=list)
    camera: str = ""
    raw_interest: int = 0   # what the AI said
    bottom_edge: str = ""
    taken_from: str = ""
    blocked: bool = False
    seconds: float = 0.0


def prompt_id(interests: str, model: str, every: float, group: int, width: int) -> str:
    raw = json.dumps([PROMPT_VERSION, SYSTEM, USER, PROBLEMS, interests.strip(), model, every, group, width])
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


class Scorer:
    """Scores groups of stills against the user's description, caching every answer on disk."""

    def __init__(self, server: OllamaServer, model: str, interests: str, every: float = 1.0,
                 group: int = 3, width: int = 768):
        self.server, self.model, self.interests = server, model, interests.strip()
        self.every, self.group, self.width = every, group, width
        self.pid = prompt_id(interests, model, every, group, width)

    def text(self, where: str) -> str:
        return USER.format(interests=self.interests, where=where,
                           problems=", ".join(f'"{p}"' for p in PROBLEMS))

    def _cache_file(self, clip: Clip) -> Path:
        return paths.cache_dir() / clip.key / f"ai-{self.pid}.json"

    def load(self, clip: Clip) -> dict[str, dict]:
        return _load(self._cache_file(clip))

    def _image(self, path: Path) -> bytes:
        if self.width >= 768:
            return path.read_bytes()
        import cv2
        import numpy as np
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        h = round(img.shape[0] * self.width / img.shape[1])
        ok, buf = cv2.imencode(".jpg", cv2.resize(img, (self.width, h), interpolation=cv2.INTER_AREA),
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes()

    def score(self, clip: Clip, key: str, files: list[Path], start: float, end: float) -> Verdict:
        cache = self.load(clip)
        if key in cache:
            return Verdict(**cache[key])
        t = time.time()
        self.server.start()   # does nothing when it is already running
        r = self.server.chat(self.model, [self._image(f) for f in files],
                             self.text(where_text(start, end, clip.duration)))
        try:
            ans = json.loads(r["message"]["content"])
        except (KeyError, json.JSONDecodeError):
            ans = {"interest": 0, "description": "(the AI gave no readable answer)", "problems": []}
        raw = max(0, min(10, int(ans.get("interest", 0))))
        problems = [p for p in ans.get("problems", []) if p in PROBLEMS]
        interest = raw
        # The model notices these when asked plainly, but does not always lower its score for them.
        if clip.is_drone and ans.get("taken_from") == ON_THE_GROUND:
            problems.insert(0, "take-off or landing")
        if ans.get("blocked") and "something blocking the view" not in problems:
            problems.insert(0, "something blocking the view")
        if {"take-off or landing", "propeller or drone in view", "something blocking the view"} & set(problems):
            interest = min(interest, 1)
        v = Verdict(interest=interest, raw_interest=raw,
                    description=str(ans.get("description", "")).strip(),
                    problems=list(dict.fromkeys(problems)), camera=str(ans.get("camera", "")),
                    bottom_edge=str(ans.get("bottom_edge", "")).strip(),
                    taken_from=str(ans.get("taken_from", "")), blocked=bool(ans.get("blocked", False)),
                    seconds=round(time.time() - t, 2))
        cache[key] = v.__dict__
        _save(self._cache_file(clip), cache)
        return v

    def same_subject(self, a: Path, b: Path, drone: bool = True) -> bool:
        """Do two stills show the same tree, building or place (both from a drone), or the same
        thing happening again (other footage)? Answers are cached."""
        question = SAME_QUESTION if drone else SAME_QUESTION_GROUND
        base = paths.cache_dir()
        pair = "|".join(sorted(str(p.resolve().relative_to(base.resolve())) for p in (a, b)))
        f = base / f"same-{hashlib.sha1((self.model + question).encode()).hexdigest()[:12]}.json"
        cache = _load(f)
        if pair not in cache:
            self.server.start()
            r = self.server.chat(self.model, [a.read_bytes(), b.read_bytes()], question,
                                 schema=SAME_SCHEMA, system=None)
            try:
                cache[pair] = bool(json.loads(r["message"]["content"]).get("same", False))
            except (KeyError, json.JSONDecodeError):
                cache[pair] = False
            _save(f, cache)
        return cache[pair]


def _load(path: Path) -> dict:
    """The answers saved in a file; none when there is no file, or a power cut damaged it (the AI is asked again)."""
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=0))
    tmp.replace(path)
