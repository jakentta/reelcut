"""The vision AI: Reelcut's own copy of Ollama running Qwen3-VL, all on this PC.

- Starts Ollama in the background on its own port, with the models in Reelcut's own data
  folder, and stops it again when Reelcut closes.
- Uses the 8B model when it fits completely in the graphics card's memory, otherwise the 4B one.
- Asks for JSON answers at temperature 0, and caches every answer, keyed by clip + time +
  prompt + model, so changing only the edit options never runs the AI again.
- Asks one question about footage from a drone, and another about everything else, which is mostly
  about people: a video blog, a day out, sports. Asked the drone question, the AI wrote "man speaking
  indoors, looking at camera" and gave it 3 of 10, below a still view of an empty swimming pool.
- Asks a few more things about a view with nobody near in it, not filmed from a drone: the question about
  everything else gives nearly all of those the same score, good and dull ones alike.
"""
from __future__ import annotations

import atexit
import base64
import hashlib
import http.client
import json
import logging
import math
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import paths, win
from .media import NO_WINDOW, Clip

logger = logging.getLogger("reelcut")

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


# --- the same for footage not filmed from a drone -----------------------------------------------------
GROUND_VERSION = 1
LENS_COVERED = "lens covered"
NOBODY_THERE = "nobody there and nothing happening"
GROUND_PROBLEMS = [
    LENS_COVERED,
    "blurry",
    "too dark",
    "too bright",
    "camera swinging round or pointing at nothing",
    NOBODY_THERE,
]
TO_CAMERA, AWAY, NOBODY = "to camera", "away", "none"

SYSTEM_GROUND = (
    "You help pick the best moments from someone's own videos (video blogs, family and travel videos, sports), filmed with "
    "a phone, a camera or an action camera, for a short video. You are shown a few stills taken one second apart from one "
    "clip, in order. Judge the moment they show together. Be strict and use the whole scale: most moments score 3 to 6, and "
    "only a few score 8 or more."
)

# Tried on moments filmed with an action camera at a swimming pool. "speaking" was right about nearly all of them;
# "face" alone also means swimmers under water and children playing, who aren't talking to anybody. Named first among
# the 7-8s, "someone speaking to the camera" made everything else a 6.
USER_GROUND = """What the viewer finds interesting: {interests}

These stills are from {where}.

Answer in this order:
- "who": who or what is in the pictures, and what they are doing, in at most 12 words.
- "face": for each still in order, "to camera" when someone close to the camera has their face turned to it, clearly seen; "away" when the people in it are further off, turned away, or their face is hidden; "none" when nobody is in it.
- "speaking": does someone close to the camera seem to be speaking to it, as in a video blog? Never under water.
- "covered": is most of the picture hidden by something touching the lens (a finger, a hand, cloth)? A hand beside someone's face is not that.
- "description": one short sentence (at most 15 words) naming the main subject.
- "problems": any of these that you can see, or an empty list: {problems}.
- "interest": the score for the video, 0 to 10:
  9-10: exactly what the viewer described, clear, well framed and striking. A shot to open or end the video with.
  7-8: clearly shows something the viewer described; or people or animals having fun, doing or feeling something, well seen; or someone talking or reacting to the camera with a clear face.
  5-6: people or animals are there, but far off, turned away or doing little; or a pleasant view.
  2-4: dull: nobody there, nothing happening and nothing the viewer described, only a place, water, a wall or the ground, or the camera just looking around.
  0-1: unusable: the lens covered, badly blurred, or filmed by accident.
  Any problem lowers the score.

Answer only with JSON."""

SCHEMA_GROUND = {
    "type": "object",
    "properties": {
        "who": {"type": "string"},
        "face": {"type": "array", "items": {"type": "string", "enum": [TO_CAMERA, AWAY, NOBODY]},
                 "minItems": 1, "maxItems": 3},
        "speaking": {"type": "boolean"},
        "covered": {"type": "boolean"},
        "description": {"type": "string"},
        "problems": {"type": "array", "items": {"type": "string", "enum": GROUND_PROBLEMS}},
        "interest": {"type": "integer", "minimum": 0, "maximum": 10},
    },
    "required": ["who", "face", "speaking", "covered", "description", "problems", "interest"],
}


# --- ... and about a view with nobody near in it --------------------------------------------------------
# Of 40 views filmed by hand, good and dull ones, the question above gave 24 a 6 and 13 a 5.
# Other wordings of "give it a score" did hardly better: the small model finds a number it likes and stays with it.
# Asked plain yes-or-no questions it does see the difference, most of all in how sure it is of each answer. Of all the
# pairs of those views that are clearly not equally good, the question above put 63 % in the right order, these 93 %; of
# drone views they were not made with, 99 %. One still is enough, and takes a second.
VIEW_VERSION = 1
SYSTEM_VIEW = "You judge views for a travel video."
USER_VIEW = """Look at this view, filmed by someone on a trip.

Answer each with true or false:
- "people": are people or animals the main thing in the picture?
- "photo": would most people stop here to take a photo of the view?
- "beautiful": is it a beautiful view, one for a travel brochure?
- "stands_out": is there something special to see: the sea, a mountain view, a cliff, a waterfall, a sunset, a dramatic sky, snow?
- "ordinary": is it an everyday sight that nobody would look at twice?
- "spoiled": is the view spoiled: seen through a dirty windscreen, partly hidden by a car's dashboard, blurred, or grey and dull?

Answer only with JSON."""
VIEW_FOR, VIEW_AGAINST = ("photo", "beautiful", "stands_out"), ("ordinary", "spoiled")
SCHEMA_VIEW = {
    "type": "object",
    "properties": {k: {"type": "boolean"} for k in ("people", *VIEW_FOR, *VIEW_AGAINST)},
    "required": ["people", *VIEW_FOR, *VIEW_AGAINST],
}
VIEW_UP_TO = 6        # a look that the first question gave more than this clearly shows what the viewer described, or fun
VIEW_MIDDLE, VIEW_STEP = 5.5, 0.5     # the score of a view that is neither, and what being surer of the answers adds
SUREST = 6.0          # (as the logarithm of the odds: 400 to 1)
# Whom the first question's description may name. From its one still the second often misses somebody small or half hidden,
# whom the first saw in one of its three: then it may find the view better than the first did, but never worse.
SOMEBODY = re.compile(
    r"\b(m[ae]n|wom[ae]n|child(ren)?|boys?|girls?|people|persons?|toddlers?|bab(y|ies)|kids?|adults?|teen\w*|someone|somebody|"
    r"famil(y|ies)|friends?|couple|crowd|swimmers?|divers?|surfers?|skiers?|hikers?|walkers?|runners?|cyclists?|riders?|players?|"
    r"dogs?|pupp(y|ies)|cats?|kittens?|horses?|cows?|sheep|birds?|ducks?|animals?)\b", re.I)


def how_sure(reply: dict) -> dict[str, float]:
    """How sure the AI is that each yes-or-no question in its reply is to be answered with yes, from 0 to 1. Without
    what it says of that (an engine that doesn't tell), 1 or 0 for its plain answers."""
    try:
        said = json.loads(reply["message"]["content"])
    except (KeyError, TypeError, ValueError):
        return {}
    if not isinstance(said, dict):
        return {}
    out = {k: float(v) for k, v in said.items() if isinstance(v, bool)}
    text = ""
    for token in reply.get("logprobs") or []:
        if token["token"].strip(" ,}\n") in ("true", "false") and text.count('"') >= 2:
            key = text.rsplit('"', 2)[1]
            yes, no = (sum(math.exp(o["logprob"]) for o in token.get("top_logprobs") or [] if o["token"].strip() == w)
                       for w in ("true", "false"))
            if key in out and yes + no > 0:
                out[key] = round(yes / (yes + no), 5)
        text += token["token"]
    return out


def view_score(sure: dict[str, float]) -> float | None:
    """How good a view is, about 2.5 to 8.5 of 10; None when it is about people or animals, or the AI didn't say."""
    if sure.get("people", 1.0) > 0.5 or not all(k in sure for k in VIEW_FOR + VIEW_AGAINST):
        return None

    def odds(p: float) -> float:
        p = min(max(p, 1e-6), 1 - 1e-6)
        return min(max(math.log(p / (1 - p)), -SUREST), SUREST)
    good = sum(odds(sure[k]) for k in VIEW_FOR) - sum(odds(sure[k]) for k in VIEW_AGAINST)
    return round(VIEW_MIDDLE + VIEW_STEP * good / len(VIEW_FOR + VIEW_AGAINST), 2)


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
        self._starting = threading.Lock()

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
        with self._starting:                   # (two jobs that ask at the same moment start it once)
            if not self.running():
                self._start()

    def _start(self) -> None:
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
        proc = subprocess.Popen([str(paths.ollama_exe()), "serve"], env=env, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        self.proc = proc
        win.ends_with_us(proc)             # also when Reelcut crashes
        atexit.register(self.stop)
        for _ in range(120):
            if self.running():
                return
            if proc.poll() is not None:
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
             schema: dict | None = None, system: str | None = SYSTEM, sure: bool = False) -> dict:
        """`sure`: the reply also says how likely each word of the answer was (see how_sure)."""
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": text,
                         "images": [base64.b64encode(i).decode() for i in images]})
        body = {
            "model": model, "stream": False, "think": False, "format": schema or SCHEMA, "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX, "num_predict": 200},
            "messages": messages,
            **({"logprobs": True, "top_logprobs": 12} if sure else {}),
        }
        for again in (True, False):
            try:
                return self._call("/api/chat", body, timeout=timeout)
            except urllib.error.HTTPError as e:
                said = e.read().decode(errors="replace")[:300]
                if e.code < 500 or not again:
                    raise AIError(f"The AI engine refused the request: {said}")
                logger.warning("the AI engine: %s", said)       # (its model stopped, say: asked again, it is loaded anew)
            except TimeoutError:
                raise AIError("The AI engine didn't answer for minutes. Try again: what it has done already is kept.")
            except (OSError, http.client.HTTPException, ValueError) as e:
                # It went away in the middle. Started again and asked once more, unless Reelcut itself stopped it.
                if self.proc is None or not again:
                    raise AIError("The AI engine stopped answering. Try again: what it has done already is kept.") from e
                logger.warning("the AI engine went away: %s", e)
                self.start()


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
    interest: float         # after Reelcut's own rules (see Scorer.score)
    description: str
    problems: list[str] = field(default_factory=list)
    camera: str = ""
    raw_interest: int = 0   # what the AI said
    bottom_edge: str = ""
    taken_from: str = ""
    blocked: bool = False
    seconds: float = 0.0
    # Footage not filmed from a drone (the drone question doesn't ask these):
    faces: list[bool] = field(default_factory=list)   # for each still: someone near has their face to the camera
    speaking: bool = False                            # ... and seems to be speaking to it


def prompt_id(interests: str, model: str, every: float, group: int, width: int) -> str:
    raw = json.dumps([PROMPT_VERSION, SYSTEM, USER, PROBLEMS, interests.strip(), model, every, group, width])
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def ground_id(interests: str, model: str, every: float, group: int, width: int) -> str:
    raw = json.dumps([GROUND_VERSION, SYSTEM_GROUND, USER_GROUND, GROUND_PROBLEMS, interests.strip(), model, every,
                      group, width])
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def view_id(model: str, width: int) -> str:
    raw = json.dumps([VIEW_VERSION, SYSTEM_VIEW, USER_VIEW, model, width])
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def may_be_a_view(verdict: dict) -> bool:
    """Whether a saved answer about footage not from a drone could be of a view with nobody near in it, which
    is worth a second question."""
    return (verdict["interest"] <= VIEW_UP_TO and not verdict.get("speaking") and not any(verdict.get("faces") or [])
            and LENS_COVERED not in verdict["problems"])


class Scorer:
    """Scores groups of stills against the user's description, caching every answer on disk.
    `ground`: footage that isn't from a drone gets the question made for it. Without it, it gets the drone
    question, as up to version 0.15: only to open an edit from then with the same moments.
    `views`: views with nobody near in them, not from a drone, are judged by a second question. Without it, as up
    to version 0.24: to open an edit from then with the same moments."""

    def __init__(self, server: OllamaServer, model: str, interests: str, every: float = 1.0,
                 group: int = 3, width: int = 768, ground: bool = True, views: bool = True):
        self.server, self.model, self.interests = server, model, interests.strip()
        self.every, self.group, self.width = every, group, width
        self.pid = prompt_id(interests, model, every, group, width)
        self.ground_pid = ground_id(interests, model, every, group, width) if ground else self.pid
        self.ground, self.views = ground, ground and views
        self.view_pid = view_id(model, width)

    def text(self, where: str, ground: bool = False) -> str:
        return (USER_GROUND if ground else USER).format(
            interests=self.interests, where=where,
            problems=", ".join(f'"{p}"' for p in (GROUND_PROBLEMS if ground else PROBLEMS)))

    def _cache_file(self, clip: Clip) -> Path:
        return paths.cache_dir() / clip.key / f"ai-{self.pid if clip.is_drone else self.ground_pid}.json"

    def _view_file(self, clip: Clip) -> Path:
        # (A file of its own: an older version, gone back to, wouldn't understand the other one with this in it.)
        return paths.cache_dir() / clip.key / f"view-{self.view_pid}.json"

    def load(self, clip: Clip) -> dict[str, dict]:
        """The saved answers of the looks about which there is nothing more to ask."""
        saved = _load(self._cache_file(clip))
        if not self.views or clip.is_drone or not saved:
            return saved
        views = _load(self._view_file(clip))
        return {k: v for k, v in saved.items() if k in views or not may_be_a_view(v)}

    def seen_all(self, clip: Clip) -> bool:
        """Whether the AI has nothing more to say of the looks it has begun with."""
        return len(self.load(clip)) == len(_load(self._cache_file(clip)))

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
        v = self._first(clip, key, files, start, end)
        if self.views and not clip.is_drone and may_be_a_view(v.__dict__):
            score = view_score(self._sure_of_view(clip, key, files[len(files) // 2]))
            if score is not None and SOMEBODY.search(v.description):
                score = max(score, v.interest)
            if score is not None:              # (nobody there: that is no fault in a view)
                return replace(v, interest=score, problems=[p for p in v.problems if p != NOBODY_THERE])
        return v

    def _sure_of_view(self, clip: Clip, key: str, still: Path) -> dict[str, float]:
        """The answers to the second question, about one still."""
        cache = _load(self._view_file(clip))
        if key not in cache:
            self.server.start()
            cache[key] = how_sure(self.server.chat(self.model, [self._image(still)], USER_VIEW, schema=SCHEMA_VIEW,
                                                   system=SYSTEM_VIEW, sure=True))
            _save(self._view_file(clip), cache)
        return cache[key]

    def _first(self, clip: Clip, key: str, files: list[Path], start: float, end: float) -> Verdict:
        cache = _load(self._cache_file(clip))
        if key in cache:
            return Verdict(**cache[key])
        t = time.time()
        self.server.start()   # does nothing when it is already running
        ground = self.ground and not clip.is_drone
        r = self.server.chat(self.model, [self._image(f) for f in files],
                             self.text(where_text(start, end, clip.duration), ground),
                             **({"schema": SCHEMA_GROUND, "system": SYSTEM_GROUND} if ground else {}))
        try:
            ans = json.loads(r["message"]["content"])
        except (KeyError, json.JSONDecodeError):
            ans = {"interest": 0, "description": "(the AI gave no readable answer)", "problems": []}
        v = self._ground_verdict(ans, len(files)) if ground else self._verdict(ans, clip)
        v.seconds = round(time.time() - t, 2)
        # (For a drone clip just what earlier versions know: after going back to one, it reads this file.)
        cache[key] = {k: x for k, x in v.__dict__.items() if ground or k not in ("faces", "speaking")}
        _save(self._cache_file(clip), cache)
        return v

    @staticmethod
    def _ground_verdict(ans: dict, stills: int) -> Verdict:
        raw = max(0, min(10, int(ans.get("interest", 0))))
        problems = [p for p in ans.get("problems", []) if p in GROUND_PROBLEMS]
        if ans.get("covered") and LENS_COVERED not in problems:
            problems.insert(0, LENS_COVERED)
        faces = [f == TO_CAMERA for f in ans.get("face", [])][:stills]
        return Verdict(interest=min(raw, 1) if LENS_COVERED in problems else raw, raw_interest=raw,
                       description=str(ans.get("description", "")).strip(), problems=list(dict.fromkeys(problems)),
                       blocked=bool(ans.get("covered", False)), faces=faces + [False] * (stills - len(faces)),
                       speaking=bool(ans.get("speaking", False)))

    @staticmethod
    def _verdict(ans: dict, clip: Clip) -> Verdict:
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
        return Verdict(interest=interest, raw_interest=raw,
                       description=str(ans.get("description", "")).strip(),
                       problems=list(dict.fromkeys(problems)), camera=str(ans.get("camera", "")),
                       bottom_edge=str(ans.get("bottom_edge", "")).strip(),
                       taken_from=str(ans.get("taken_from", "")), blocked=bool(ans.get("blocked", False)))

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
