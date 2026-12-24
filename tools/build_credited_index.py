"""Builds reelcut/credited.json: free music that needs a credit in the video's description, offered
alongside Kevin MacLeod's library.

    python tools/build_credited_index.py       (about half an hour; a run that is stopped goes on where it was)

Two places (their own rules, read 2026-12-24):

- Free To Use (freetouse.com): songs by its own artists, free in videos people post on YouTube and
  other social media, earning money included, with a credit in the description. "You may cut, trim, and
  loop our music." Not for a company's or a brand's videos. Its list is open to any program and free
  for hobby apps like this one, which show the song, the artist and a link to Free To Use. Songs marked
  "premium" need a paid licence and are left out; as a song's mark can change, Reelcut asks again just
  before it downloads one (library.py).
- Scott Buckley (scottbuckley.com.au): cinematic and orchestral music, "free for use in any project
  (including commercial) as long as I'm credited" (CC BY 4.0). Each song's own page says so.

The songs themselves are never part of Reelcut: only this list is, and a chosen song comes from its
own site. Left out are songs under 45 seconds or over 10 minutes, Christmas, Halloween, medieval and
horror music, and songs with singing (heard with the speech finder). Feels come from the labels people
at Free To Use gave each song, and from Scott Buckley's words about his; tempo from the beat finder.
"""
from __future__ import annotations

import concurrent.futures as cf
import html
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

import build_cc0_index as base  # noqa: E402

OUT = ROOT / "reelcut" / "credited.json"
base.WORK = Path(tempfile.gettempdir()) / "reelcut-credited"
FTU = "https://api.freetouse.com/v3/music/tracks/"
FTU_FILES = "https://eu.data.freetouse.com/music/tracks/"
SCOTT = "https://www.scottbuckley.com.au/library/wp-json/wp/v2/posts?per_page=100&page="
SCOTT_WORDS = "Creative Commons Attribution 4.0 International License"
VOICE = 0.2

# What Free To Use's labels say about the feel (the first counts most).
LABELS = {
    "Happy": "Bright Bouncy", "Upbeat": "Bouncy Bright", "Fun": "Bouncy Bright", "Kids": "Bouncy Bright",
    "Summer": "Bright Uplifting", "Tropical": "Bright Grooving", "Vlog": "Bright Relaxed", "Morning": "Relaxed Bright",
    "Uplifting": "Uplifting Bright", "Inspiring": "Uplifting", "Travel": "Uplifting Bright", "Corporate": "Uplifting",
    "Adventure": "Epic Uplifting", "Drone": "Uplifting Epic", "Timelapse": "Uplifting Driving",
    "Cinematic": "Epic Uplifting", "Epic": "Epic", "Powerful": "Epic Driving", "Movie": "Epic",
    "Dramatic": "Intense Epic", "Action": "Action Driving", "Hype": "Action Driving", "Energetic": "Driving Action",
    "Exciting": "Driving Action", "Sports": "Driving Action", "Workout": "Driving Action", "Rock": "Driving",
    "EDM": "Driving Uplifting", "Party": "Bouncy Driving", "Dance": "Bouncy Driving", "House": "Grooving Driving",
    "Trap": "Intense Grooving", "Phonk": "Intense Driving", "Technology": "Driving", "Gaming": "Driving",
    "Chill": "Relaxed", "Lofi": "Relaxed Calming", "Relaxing": "Calming Relaxed", "Calm": "Calming Relaxed",
    "Peaceful": "Calming", "Meditative": "Calming Mystical", "Ambient": "Calming Mystical", "Nature": "Calming",
    "Romantic": "Calming Uplifting", "Emotional": "Somber Uplifting", "Sad": "Somber", "Night": "Mystical Relaxed",
    "Aesthetic": "Mystical Relaxed", "Mysterious": "Mysterious Dark", "Funky": "Grooving Bouncy", "Disco": "Grooving Bouncy",
    "Hip Hop": "Grooving", "Jazz": "Grooving Relaxed", "Cool": "Grooving", "Retro": "Grooving",
    "groovy": "Grooving", "dreamy": "Mystical Calming", "ominous": "Dark Mysterious", "dark": "Dark Intense",
    "hopeful": "Uplifting", "positive": "Bright Uplifting", "joyful": "Bright", "playful": "Bouncy", "gentle": "Calming",
    "melancholy": "Somber", "orchestral": "Epic", "inspirational": "Uplifting", "motivational": "Uplifting",
    "magical": "Mystical", "tense": "Intense Dark", "aerial": "Uplifting Epic", "trailer": "Epic", "bright": "Bright",
}
NOT_LABELS = {"Halloween", "Christmas", "Medieval", "Vocal", "horror", "scary", "creepy", "true crime", "sneaky",
              "holiday", "vocals", "xmas"}


def the_feels(labels: list[str]) -> dict[str, float]:
    score: dict[str, float] = {}
    for at, name in enumerate(labels):
        for n, f in enumerate(LABELS.get(name, "").split()):
            score[f] = score.get(f, 0.0) + 1.5 / (1 + 0.2 * at) / (1 + 0.7 * n)
    return score


def ftu_songs() -> list[dict]:
    data = json.loads(base.get(FTU + "all?order=downloads"))["data"]
    return [{"id": t["id"], "title": t["title"].strip(), "artist": ", ".join(a["name"] for _, a in sorted(
        t["artists"], key=lambda a: a[0])), "length": float(t["duration"]), "downloads": int(t["downloads"] or 0),
        "page": FTU_FILES + t["id"] + "/file/mp3/file.mp3", "premium": bool(t["is_premium"])} for t in data]


def ftu_labels(s: dict) -> dict:
    t = json.loads(base.get(FTU + s["id"]))["data"]
    time.sleep(0.4)
    return {"labels": [x["name"] if isinstance(x, dict) else x for _, x in sorted(t["tags_categories"], key=lambda x: x[0])],
            "kinds": [x["name"] for _, x in sorted(t["categories"], key=lambda x: x[0])], "premium": bool(t["is_premium"])}


def scott_songs() -> list[dict]:
    posts, n = [], 1
    while True:
        got = json.loads(base.get(SCOTT + str(n)))
        posts += got
        if len(got) < 100:
            break
        n += 1
    out = []
    for p in posts:
        text = p["content"]["rendered"]
        file = re.search(r'https?://[^"\s]+?\.mp3', text)
        if file and SCOTT_WORDS in base.text_of(text):
            out.append({"title": html.unescape(p["title"]["rendered"]).strip(), "page": file.group(0).replace("http://", "https://"),
                        "licence_page": p["link"], "words": base.text_of(text.split("<!--more-->")[0].split("<table")[0])[:600]})
    return out


def scott_length(s: dict) -> float:
    from reelcut import paths
    r = subprocess.run([str(paths.ffmpeg_tool("ffprobe")), "-v", "error", "-user_agent", base.UA, "-show_entries",
                        "format=duration", "-of", "csv=p=0", s["page"]], capture_output=True, text=True, timeout=90)
    time.sleep(0.3)
    return float(r.stdout.strip())


def fits(s: dict) -> bool:
    return base.SHORTEST <= s["length"] <= base.LONGEST and not base.NOT_WORDS.search(s["title"])


def main() -> int:
    import music_feels
    ftu = [s for s in base.kept("ftu.json", ftu_songs) if not s["premium"] and fits(s)]
    scott = base.kept("scott.json", scott_songs)
    print(f"Free To Use: {len(ftu)} songs; Scott Buckley: {len(scott)}")
    labels = base.for_all("labels", {s["page"]: s for s in ftu}, ftu_labels, cf.ThreadPoolExecutor(3))
    lengths = base.for_all("lengths", {s["page"]: s for s in scott}, scott_length, cf.ThreadPoolExecutor(3))
    ftu = [{**s, **labels[s["page"]]} for s in ftu if s["page"] in labels]
    ftu = [s for s in ftu if not s["premium"] and not NOT_LABELS & set(s["labels"])]
    scott = [{**s, "length": lengths[s["page"]]} for s in scott if s["page"] in lengths]
    scott = [s for s in scott if fits(s)]
    print(f"Hearing {len(ftu)} + {len(scott)}")
    heard = base.for_all("heard", {s["page"]: (s["page"], s["length"]) for s in scott + ftu}, base.hear,
                         cf.ProcessPoolExecutor(4))

    pieces, out, used = [], {}, set()
    for s in scott + ftu:
        h = heard.get(s["page"]) or {"error": "not heard"}
        ours = "id" in s
        name = (s.get("artist", "Scott Buckley"), s["title"].lower())
        why = "could not be heard" if "error" in h else "a voice in it" if h["voice"] > VOICE else "twice" if name in used else ""
        if why:
            out[why] = out.get(why, 0) + 1
            continue
        used.add(name)
        score = the_feels(s["labels"]) if ours else music_feels.word_feels(s["title"], s["words"], ["cinematic"])
        row = {"from": "freetouse", "id": s["id"], "title": s["title"], "artist": s["artist"], "kinds": s["kinds"][:4],
               "tags": [x for x in s["labels"] if x not in s["kinds"]][:4], "downloads": s["downloads"]} if ours else \
              {"from": "scottbuckley", "file": s["page"], "title": s["title"], "artist": "Scott Buckley",
               "licence_page": s["licence_page"]}
        pieces.append({**row, "length": round(s["length"], 2), "bpm": h["bpm"], "lively": h["lively"],
                       "feels": music_feels.order(score, h["lively"])})
    pieces.sort(key=lambda p: (p["from"], p["artist"].lower(), p["title"].lower()))
    head = {"about": "Free music that needs a credit in the video's description. Built by tools/build_credited_index.py.",
            "built": date.today().isoformat()}
    rows = ",\n".join("  " + json.dumps(p, ensure_ascii=False) for p in pieces)
    OUT.write_text(json.dumps(head, indent=1, ensure_ascii=False)[:-2] + ',\n "pieces": [\n' + rows + "\n ]\n}\n",
                   encoding="utf-8")
    json.loads(OUT.read_text(encoding="utf-8"))
    print(f"{len(pieces)} songs by {len({p['artist'] for p in pieces})} artists. Left out: {out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    base.WORK.mkdir(parents=True, exist_ok=True)
    sys.exit(main())
