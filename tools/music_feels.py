"""The feel and tempo of songs that come with no labels (used by build_cc0_index.py --feels).

Feels (Bright, Calming...) come from the artists' own words: the song's title, its album and the
genres the artist gave it on the Free Music Archive ("chill", "ambient", "positive", "anxiety",
"dance"...). How lively the song sounds, measured from the sound, puts its feels in order. The
tempo comes from Reelcut's own beat finder (reelcut/beats.py).

How good the word rules are was checked on Kevin MacLeod's library, where every piece was labelled
by hand: given only each piece's title and genre, see check() and FEEL_CHECK in cc0.json.
"""
from __future__ import annotations

import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reelcut import beats, library, paths  # noqa: E402

# Words, and the feels they speak for (the first counts most).
WORDS = [
    (r"\bchill|lo-?fi|relax|easy|lazy|sunday|softly|\bsoft\b|slow|lounge|calm", ["Relaxed", "Calming"]),
    (r"ambient|ambiant|minimal|\bdrone\b|meditat|cosmic|float|breath|peace|quiet", ["Calming", "Mystical"]),
    (r"dance|disco|house|techno|electro|robot|party|club|groov|funk|bounce", ["Grooving", "Bouncy", "Driving"]),
    (r"hip-?hop|\bbeats?\b|r&b|rnb|soul|jazz|swing|blues", ["Grooving", "Relaxed"]),
    (r"folk|acoustic|guitar|country|ukulele", ["Relaxed", "Uplifting"]),
    (r"positive|happy|\bsun|summer|picnic|\blove|joy|yippee|sweet|smile|ice cream|beach|alive|good|"
     r"bright|cheer|fun\b|holiday|friend|hug", ["Bright", "Bouncy", "Uplifting"]),
    (r"adventure|journey|travel|\broad|explor|discover|hero|quest|rpg|role playing|hope|rise|fly|sky",
     ["Uplifting", "Epic"]),
    (r"\brock|punk|metal|loud|energy|power", ["Driving", "Action"]),
    (r"chiptune|8-?bit|video ?game|\bkart|pixel|arcade", ["Bouncy", "Action"]),
    (r"synth ?pop|\bpop\b", ["Bright", "Bouncy"]),
    (r"\bsad|melanchol|alone|lonely|\blost|rain|tear|\bcry|goodbye|farewell|memor|nostalg|childhood|"
     r"forgotten|depress|sorrow|grief|miss", ["Somber", "Calming"]),
    (r"anxi|evil|dark|death|fear|danger|threat|doom|hell|shadow", ["Dark", "Intense"]),
    (r"action|chas|fight|battle|boss|attack|\bhit\b|race|\brun\b|escape|war\b", ["Action", "Intense"]),
    (r"myster|secret|investigat|truth|clue|strange|weird|unknown|suspense", ["Mysterious", "Mystical"]),
    (r"dream|magic|fairy|wonder|\bstar|night|moon|space", ["Mystical", "Calming"]),
    (r"epic|grand|glory|triumph|majest|orchestr|cinematic", ["Epic", "Uplifting"]),
]
TITLE, ALBUM, GENRE = 2.0, 0.6, 0.6      # a whole album shares its name and genres: the song's own title counts most
GENTLE = ["Uplifting", "Relaxed", "Bright", "Grooving", "Calming", "Bouncy"]   # when the words say too little


def word_feels(title: str, album: str = "", genres: list[str] = ()) -> dict[str, float]:
    score: dict[str, float] = {}
    genres = [re.sub(r"\s*\d+$", "", g) for g in genres]          # (FMA adds numbers to some genre names)
    for text, weight in ((title, TITLE), (album, ALBUM), (" ".join(genres), GENRE)):
        low = text.lower()
        for pattern, feels in WORDS:
            if re.search(pattern, low):
                for n, f in enumerate(feels):
                    score[f] = score.get(f, 0.0) + weight / (1 + 0.5 * n)
    return score


def order(score: dict[str, float], lively: float | None) -> list[str]:
    """Up to three feels: only those the words speak for, in order of the words and of how close
    each feel's liveliness is to the song's measured liveliness (0..1). When the words say too
    little, gentle feels that suit the measured liveliness fill in (never a dark or sad one)."""
    def near(f: str) -> float:
        return 1 - abs(library.FEELS[f][1] - lively) if lively is not None else 0.0
    out = sorted((f for f in score if score[f] > 0), key=lambda f: score[f] + near(f), reverse=True)[:3]
    if len(out) < 2:
        out += sorted((f for f in GENTLE if f not in out), key=near, reverse=True)[:2 - len(out)]
    return out


# --- the sound ------------------------------------------------------------------------------------
# How lively a song sounds (0 calm .. 1 lively): a straight line through measures of the sound,
# fitted to the feels Kevin MacLeod gave 154 of his pieces (r = 0.54 when each piece is guessed from
# the others; the happy-or-sad side could not be heard reliably, r = 0.2, so it is not used).
LIVELY = {"names": ["beat_hits", "onset_mean", "loud_db", "centroid", "high_share", "flatness", "chroma_change"],
          "mean": [0.7049, 0.38312, -15.21611, 7.1012, 0.00013, 0.02675, 0.19199],
          "sd": [0.18212, 0.07994, 5.42978, 0.855, 0.00027, 0.02532, 0.08499],
          "weights": [0.0174, 0.0272, 0.0411, -0.0267, 0.0224, 0.0627, 0.008], "intercept": 0.5254}
FEEL_CHECK = ("Word rules, on the 388 of Kevin MacLeod's 802 suitable pieces whose title or genre has such "
              "words: the first feel is one of his own in 60 % (always guessing his commonest, Grooving: 39 %), "
              "one of the three in 80 %. Liveliness from the sound: r = 0.54 on 154 of his pieces.")


def lively(m: dict[str, float]) -> float:
    z = [(m[n] - mu) / sd for n, mu, sd in zip(LIVELY["names"], LIVELY["mean"], LIVELY["sd"])]
    v = LIVELY["intercept"] + sum(w * x for w, x in zip(LIVELY["weights"], z))
    return float(np.clip(v, 0, 1))


def sound_measures(y: np.ndarray) -> dict[str, float]:
    S, chroma = beats._spectrum(y)
    onset, _ = beats._onsets(S)
    frames, tempo = beats._best_beats(onset)
    power = np.expm1(S)
    _, mids = beats._bands()
    tot = power.sum(1) + 1e-9
    n = len(y) // (beats.RATE // 2)
    seg = y[: n * (beats.RATE // 2)].reshape(n, -1).astype(np.float64)
    db = 10 * np.log10((seg ** 2).mean(1) + 1e-10)
    step = int(beats.FPS)
    return {"tempo": float(tempo), "beat_hits": beats._on_hits(onset, frames), "onset_mean": float(np.mean(onset)),
            "loud_db": float(np.percentile(db, 90)),
            "centroid": float(np.median((power @ np.log2(mids)) / tot)),
            "high_share": float(np.median(power[:, mids > 4000].sum(1) / tot)),
            "flatness": float(np.median(np.exp(np.mean(np.log(power + 1e-9), 1)) / (power.mean(1) + 1e-9))),
            "chroma_change": float(np.mean(1 - np.sum(chroma[step:] * chroma[:-step], 1))) if len(chroma) > step else 0.0}


def read_part(url: str, length: float, seconds: float = 75.0) -> np.ndarray:
    """`seconds` of sound from a third of the way into a song, without downloading all of it."""
    head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Reelcut (building its music list)"})
    size = int(urllib.request.urlopen(head, timeout=60).headers["Content-Length"])
    a = int(size * 0.3) if length > seconds * 1.5 else 0
    b = min(size - 1, a + int(size / max(length, 1) * seconds))
    req = urllib.request.Request(url, headers={"User-Agent": "Reelcut (building its music list)",
                                               "Range": f"bytes={a}-{b}"})
    data = urllib.request.urlopen(req, timeout=120).read()
    cmd = [str(paths.ffmpeg_tool("ffmpeg")), "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(beats.RATE),
           "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, input=data, capture_output=True).stdout, np.float32)


def main(out: Path, save) -> int:
    """Hears every song in the list that has no feel yet (a minute and a quarter of each)."""
    import json
    sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads(out.read_text(encoding="utf-8"))
    pieces = data["pieces"]
    for n, p in enumerate(pieces):
        p["album"] = re.sub(r"\s+Album$", "", p.get("album", ""))
        live = p.get("lively")
        if live is None:
            try:
                y = read_part(str(data["files"]) + urllib.parse.quote(p["file"]), float(p["length"]))
                m = sound_measures(y)
                live = p["lively"] = round(lively(m), 3)
                p["bpm"] = int(round(m["tempo"])) if 30 <= m["tempo"] <= 250 else None
            except (OSError, ValueError) as e:
                print(f"  {p['title']}: could not be heard ({e})")
        p["feels"] = order(word_feels(p["title"], p.get("album", ""), p.get("genres", [])), live)
        print(f"{n + 1:3}/{len(pieces)} {p['artist'][:8]:8} {p['title'][:40]:40} {p.get('bpm')} bpm, "
              f"lively {live if live is None else round(live, 2)}: {', '.join(p['feels'])}", flush=True)
        if n % 20 == 19:
            save(pieces, FEEL_CHECK)
    save(pieces, FEEL_CHECK)
    return 0
