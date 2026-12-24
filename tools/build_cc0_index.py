"""Builds reelcut/cc0.json: music that needs no credit, from artists who give their music away as
public domain (CC0) on the Free Music Archive (FMA), offered alongside FreePD's.

    python tools/build_cc0_index.py                (makes the whole list again, about 20 minutes)
    python tools/build_cc0_index.py --only-freepd  (only adds the quicker copies to freepd.json)
    python tools/build_cc0_index.py --only-ondrosik  (only adds Ondrosik's songs, see below)

Where the licence comes from: a song is listed only when its own FMA page, where the artist
published it, says it "is licensed under a CC0 1.0 Universal License".

Where the files come from: FMA lets people download only when signed in, so Reelcut gets them from a
public copy of its CC0 songs at Hugging Face (SoundSafari/Public-Domain-Music, about 5,000 songs). A
song starts playing there in 1 to 3 seconds; the Internet Archive, used before, took 6 to 20. A
file is used only when it has the very same size as the artist's own file on FMA, and its SHA-256 is
kept so every download is checked. The exact version of the copy is named in the address, so the
files behind it can't change. Songs that are also at the Internet Archive have that as a second place.

Which songs: FMA has every kind of music, noise and poetry included. Kept are 45 seconds to 10
minutes, in genres that suit a video (KINDS), without the ones that don't (NOT_KINDS), without
singing or talking over the music (heard with the speech finder Reelcut uses for clips), and without
rude titles, Halloween, Christmas or horror. Recorded classical music is left out too: YouTube often
mistakes one recording of a piece for another and shows a false claim.

The feel of each song (Bright, Calming...) is not written anywhere: tools/music_feels.py works it out
from the artist's own words for it (title, album, genres) and how lively it sounds, and its tempo with
Reelcut's beat finder. It hears a minute and a quarter of each song.

Ondrosik's songs (piano, film music) are not in that copy. They come from the catalogue the artist put
on the Internet Archive as CC0; only songs whose own FMA page says CC0 too are taken. The Archive's CC0
label alone is not enough: people have put it on game and film soundtracks that are not theirs.

What has been looked up is kept in a work folder, so a run that is stopped goes on where it was.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import html
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "reelcut" / "cc0.json"
FREEPD = ROOT / "reelcut" / "freepd.json"
WORK = Path(tempfile.gettempdir()) / "reelcut-cc0"

SEARCH = "https://freemusicarchive.org/search?adv=1&music-filter-public-domain=1&pageSize=200&page="
HF = "https://huggingface.co/"
SONGS = "SoundSafari/Public-Domain-Music"          # copies of FMA's CC0 songs, "Artist - Title.mp3"
FREEPD_COPY = "Youmiel/FreePD-Data"                # FreePD's files, kept when the site closed
IA_FILES = "https://archive.org/download/"
CC0_WORDS = "is licensed under a CC0 1.0 Universal License"
CC0_LINK = "creativecommons.org/publicdomain/zero/1.0/"

KINDS = {"Instrumental", "Soundtrack", "Ambient", "Ambient Electronic", "Chill-out", "Lo-fi Instrumental",
         "Hip-Hop Beats", "Easy Listening", "Lounge", "Chiptune", "Chip Music", "Minimal Electronic", "Techno",
         "House", "Dance", "New Age", "Synth Pop", "Electronic", "Post-Rock", "Trip-Hop", "Lo-fi Hip-Hop",
         "Lo-fi Electronic", "Lo-fi Soul-RnB", "Vaporwave", "Disco", "Funk", "Deep Funk", "Jazz", "Modern Jazz",
         "Drum & Bass", "Downtempo", "IDM", "Acoustic", "Minimalism", "Contemporary Classical", "Composed Music",
         "Dubstep", "Bigbeat", "Breakbeat", "Surf", "Piano", "Latin", "Reggae - Dub", "Space-Rock", "Celtic"}
NOT_KINDS = {"Noise", "Noise-Rock", "Historic", "Spoken", "Spoken Word", "Spoken Weird", "Field Recordings",
             "Sound Collage", "Audio Collage", "Sound Art", "Sound Effects", "Sound Poetry", "Poetry", "Radio Art",
             "Radio Theater", "Rap", "Punk", "Post-Punk", "Hardcore", "Metal", "Sludge", "Loud-Rock", "Goth",
             "Industrial", "Halloween", "Holiday", "Christmas", "Comedy", "Classical", "20th Century Classical",
             "Symphony", "Opera", "Rock Opera", "Musical Theater", "Choral Music", "Gospel", "Free-Jazz", "Jazz: Out",
             "Jazz: Vocal", "Easy Listening: Vocal", "Freak-Folk", "Improv", "Singer-Songwriter", "Electroacoustic",
             "Drone", "Glitch", "No Wave", "Polka", "Compilation"}
# These say little by themselves: fine when the artist also calls the song instrumental or a soundtrack.
UNSURE = {"Avant-Garde", "Unclassifiable", "Novelty", "Electro-Punk", "Kid-Friendly"}
NO_SINGER = {"Instrumental", "Soundtrack", "Lo-fi Instrumental", "Hip-Hop Beats", "Ambient"}
NOT_WORDS = re.compile(
    r"hallowe|spook|horror|christmas|\bholiday|x-?mas|creepy|scary|santa\b|jingle|"
    r"\bsex|fuck|\bshit|\bcul\b|bitch|porn|suicid|\brape|nazi|hitler|\bcunt|\bdick\b|pussy|\bass(hole)?\b|whore|"
    r"merde|putain|\bpiss|nigg|\bkill|murder|cocaine|heroin|\bmeth\b|karaoke|a ?capp?ella|\bdemo\b", re.I)
SHORTEST, LONGEST = 45.0, 600.0
# The share of a song in which the speech finder hears a voice. Songs their artists call instrumental had
# at most 0.14 (18 songs), clearly sung ones 0.41 or more; between them the artist's word decides.
VOICE, VOICE_UNSURE = 0.2, 0.04
UA = "Reelcut (building its music list)"


def get(url: str, method: str = "GET", tries: int = 4):
    for n in range(tries):
        try:
            req = urllib.request.Request(url, method=method, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return dict(r.headers) if method == "HEAD" else r.read()
        except OSError:
            if n == tries - 1:
                raise
            time.sleep(4 * (n + 1))


def text_of(page: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", s.lower()))


def seconds(v) -> float:
    total = 0.0
    try:
        for p in str(v or "0").split(":"):
            total = total * 60 + float(p)
    except ValueError:
        return 0.0
    return total


def kept(name: str, make):
    """What `make()` found, kept in the work folder."""
    f = WORK / name
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    data = make()
    f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def tracks_on(page: str) -> list[tuple[dict, str]]:
    """The songs on an FMA page: what the page says about each, and the page's text after it."""
    out = []
    for part in page.split("data-track-info='")[1:]:
        info, _, rest = part.partition("'")
        out.append((json.loads(html.unescape(info)), rest))
    return out


# --- 1. what there is ----------------------------------------------------------------------------
def public_domain_songs() -> list[dict]:
    """Every song FMA lists as public domain: title, artist, album, genres and length."""
    def page(n: int):
        text = get(SEARCH + str(n)).decode("utf-8", "replace")
        found = []
        for t, rest in tracks_on(text):
            album = re.search(r"ptxt-album.*?<a[^>]*>\s*(.*?)\s*</a>", rest, re.S)
            genres = re.search(r"ptxt-genre(.*?)</span>", rest, re.S)
            length = re.search(r">\s*(\d+(?::\d\d)+)\s*</span>", rest)
            found.append({"title": t["title"], "artist": t["artistName"], "page": t["url"],
                          "album": html.unescape(album.group(1)) if album else "",
                          "genres": [html.unescape(g) for g in re.findall(r"<a[^>]*>\s*(.*?)\s*</a>", genres.group(1),
                                                                          re.S)] if genres else [],
                          "length": seconds(length.group(1)) if length else 0.0})
        time.sleep(0.5)
        return found, max(map(int, re.findall(r"page=(\d+)", text)), default=1)
    first, last = page(1)
    with cf.ThreadPoolExecutor(4) as ex:
        rest = [s for found, _ in ex.map(page, range(2, last + 1)) for s in found]
    return list({s["page"]: s for s in first + rest}.values())


def copies(dataset: str) -> dict:
    """The song files in a Hugging Face collection, and the address of exactly this version of it."""
    version = json.loads(get(f"{HF}api/datasets/{dataset}"))["sha"]
    url, files = f"{HF}api/datasets/{dataset}/tree/{version}?recursive=true&limit=1000", []
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
            files += json.load(r)
            link = r.headers.get("Link") or ""
        url = link.split("<")[1].split(">")[0] if 'rel="next"' in link else ""
    return {"at": f"{HF}datasets/{dataset}/resolve/{version}/",
            "files": [{"path": f["path"], "size": f["size"], "sha256": (f.get("lfs") or {}).get("oid", "")}
                      for f in files if f["path"].lower().endswith(".mp3")]}


def suits(s: dict) -> bool:
    genres = set(s["genres"])
    return (SHORTEST <= s["length"] <= LONGEST and bool(genres & KINDS) and not genres & NOT_KINDS
            and (not genres & UNSURE or bool(genres & NO_SINGER))
            and not NOT_WORDS.search(" ".join([s["title"], s["album"], s["artist"], *genres])))


# --- 2. one song ---------------------------------------------------------------------------------
def look(s: dict) -> dict:
    """The song's own page: its licence, how liked it is, and which copy is the artist's very file."""
    page = get(s["page"]).decode("utf-8", "replace")
    words = text_of(page)
    said = f"{s['title']} by {s['artist']} {CC0_WORDS}".lower() in words.lower() and CC0_LINK in page
    size = -1
    for t, _ in tracks_on(page):
        if t.get("url") == s["page"] and t.get("fileUrl"):
            size = int(get(t["fileUrl"], "HEAD").get("Content-Length") or -1)
            break
    n = re.search(r"Downloads ([\d.]+)(K|M)?", words)
    got = int(float(n.group(1)) * {"K": 1e3, "M": 1e6, None: 1}[n.group(2)]) if n else 0
    same = [c for c in s["copies"] if c["size"] == size]
    time.sleep(0.3)
    return {"cc0": said, "downloads": got, "copy": same[0] if same else None}


def hear(job: tuple[str, float]) -> dict:
    """The tempo of a song, how lively it sounds, and how much of it has a voice in it."""
    import numpy as np

    import music_feels
    from reelcut import beats, sound
    url, length = job
    for n in range(3):
        try:
            y = music_feels.read_part(url, length)
            break
        except OSError as e:
            if n == 2:
                return {"error": str(e)}
            time.sleep(5)
    if len(y) < 20 * beats.RATE:
        return {"error": "could not be read"}
    m = music_feels.sound_measures(y)
    global _voice
    _voice = globals().get("_voice") or sound.SpeechFinder()
    at = np.arange(0, len(y), beats.RATE / sound.VAD_RATE)
    chances = _voice.chances(np.interp(at, np.arange(len(y)), y).astype(np.float32))
    return {"bpm": int(round(m["tempo"])) if 30 <= m["tempo"] <= 250 else None,
            "lively": round(music_feels.lively(m), 3), "voice": round(float((chances > 0.5).mean()), 3)}


def for_all(name: str, todo: dict[str, object], work, pool) -> dict[str, dict]:
    """`work` for every song, kept as it goes along."""
    f = WORK / f"{name}.json"
    done = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    left = {k: v for k, v in todo.items() if k not in done}
    t0 = time.time()
    with pool as ex:
        jobs = {ex.submit(work, v): k for k, v in left.items()}
        for n, j in enumerate(cf.as_completed(jobs), 1):
            try:
                done[jobs[j]] = j.result()
            except Exception as e:                                # tried again on the next run
                print(f"  {jobs[j]}: {e}")
            if n % 50 == 0 or n == len(jobs):
                tmp = f.with_suffix(".part")
                tmp.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, f)
                print(f"  {name}: {n} of {len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    return done


# --- 3. the list -----------------------------------------------------------------------------------
def build() -> int:
    import music_feels
    print("Free Music Archive: every public-domain song")
    songs = kept("songs.json", public_domain_songs)
    fast = kept("copies.json", lambda: copies(SONGS))
    print(f"  {len(songs)} songs; {len(fast['files'])} files in the copy")
    by: dict[str, list] = {}
    for c in fast["files"]:
        by.setdefault(norm(re.sub(r"(\.mp3)+$", "", c["path"], flags=re.I)), []).append(c)

    before = {p["licence_page"]: p for p in json.loads(OUT.read_text(encoding="utf-8"))["pieces"]} if OUT.exists() else {}
    todo = []
    for s in songs:
        s["copies"] = by.get(norm(f"{s['artist']} - {s['title']}"), [])
        if s["copies"] and (suits(s) or s["page"] in before):
            todo.append(s)
    print(f"Each song's own page ({len(todo)} that could suit)")
    pages = for_all("pages", {s["page"]: s for s in todo}, look, cf.ThreadPoolExecutor(4))
    out: dict[str, int] = {}
    good = []
    for s in todo:
        p = pages.get(s["page"])
        if p is None or not p["cc0"] or not p["copy"]:
            why = "page not read" if p is None else "its page doesn't say CC0" if not p["cc0"] else "not the artist's very file"
            out[why] = out.get(why, 0) + 1
            continue
        good.append({**s, **p["copy"], "downloads": p["downloads"]})
    print(f"Hearing {len(good)} songs")
    heard = for_all("heard", {s["page"]: (fast["at"] + urllib.parse.quote(s["path"]), s["length"]) for s in good}, hear,
                    cf.ProcessPoolExecutor(4))

    pieces, used = [], set()
    for s in sorted(good, key=lambda s: -s["downloads"]):
        h = heard.get(s["page"]) or {"error": "not heard"}
        old = before.get(s["page"], {})
        limit = VOICE if set(s["genres"]) & NO_SINGER or old else VOICE_UNSURE
        why = ("could not be heard" if "error" in h else "a voice in it" if h["voice"] > limit
               else "the same file twice" if s["sha256"] in used else None)
        if why:
            out[why] = out.get(why, 0) + 1
            continue
        used.add(s["sha256"])
        backup = old.get("backup") or (old["file"] if old.get("md5") else "")
        pieces.append({"title": s["title"], "artist": s["artist"], "album": s["album"], "genres": s["genres"],
                       "file": s["path"], "length": round(s["length"], 2), "sha256": s["sha256"], "size": s["size"],
                       "licence_page": s["page"], "downloads": s["downloads"], "bpm": h["bpm"], "lively": h["lively"],
                       "feels": music_feels.order(music_feels.word_feels(s["title"], s["album"], s["genres"]), h["lively"]),
                       **({"backup": backup, "md5": old["md5"]} if backup else {})})
    have = {p["licence_page"] for p in pieces}
    for page, p in before.items():                       # songs that are only at the Internet Archive stay
        if page not in have and p.get("md5") and not (pages.get(page) or {}).get("copy"):
            pieces.append({**p, "files": p.get("files") or IA_FILES})
    save(pieces, fast["at"])
    print(f"{len(pieces)} songs by {len({p['artist'] for p in pieces})} artists. Left out: "
          + ", ".join(f"{n} {why}" for why, n in out.items()))
    return 0


def ondrosik() -> int:
    import music_feels
    item = "Ondrosik-Free-music-catalog"
    data = json.loads(OUT.read_text(encoding="utf-8"))
    pieces = [p for p in data["pieces"] if p["artist"] != "Ondrosik"]
    about = json.loads(get("https://archive.org/metadata/" + item))
    assert CC0_LINK in about["metadata"]["licenseurl"], about["metadata"]["licenseurl"]
    files = {norm(f.get("title") or f["name"][:-4]): f for f in about["files"] if f["name"].lower().endswith(".mp3")}
    songs = [s for s in kept("songs.json", public_domain_songs) if s["artist"] == "Ondrosik" and suits(s)]
    for s in songs:
        f = files.get(norm(s["title"]))
        if not f or abs(seconds(f["length"]) - s["length"]) > 2.5:
            continue
        p = look({**s, "copies": []})
        path = f"{item}/{f['name']}"
        h = hear((IA_FILES + urllib.parse.quote(path), s["length"])) if p["cc0"] else {"error": "its page doesn't say CC0"}
        print(f"  {s['title']}: {h}", flush=True)
        if "error" in h or h["voice"] > VOICE:
            continue
        pieces.append({"title": s["title"], "artist": s["artist"], "album": s["album"], "genres": s["genres"],
                       "file": path, "length": round(s["length"], 2), "md5": f["md5"], "size": int(f["size"]),
                       "licence_page": s["page"], "downloads": p["downloads"], "bpm": h["bpm"], "lively": h["lively"],
                       "feels": music_feels.order(music_feels.word_feels(s["title"], s["album"], s["genres"]), h["lively"]),
                       "files": IA_FILES})
    save(pieces, data["files"])
    print(f"{sum(p['artist'] == 'Ondrosik' for p in pieces)} songs by Ondrosik")
    return 0


def save(pieces: list[dict], files: str) -> None:
    import music_feels
    pieces.sort(key=lambda p: (p["artist"].lower(), p["album"].lower(), p["title"].lower()))
    head = {"about": "Public-domain (CC0) music that needs no credit. Built by tools/build_cc0_index.py.",
            "licence": "CC0 1.0 Universal (public domain): " + CC0_WORDS + ", on each song's own page at the "
                       "Free Music Archive (licence_page)",
            "files": files, "backup_files": IA_FILES, "feel_check": music_feels.FEEL_CHECK,
            "built": date.today().isoformat()}
    rows = ",\n".join("  " + json.dumps(p, ensure_ascii=False) for p in pieces)      # a line for each song
    OUT.write_text(json.dumps(head, indent=1, ensure_ascii=False)[:-2] + ',\n "pieces": [\n' + rows + "\n ]\n}\n",
                   encoding="utf-8")
    json.loads(OUT.read_text(encoding="utf-8"))
    print(f"Saved {OUT}")


def freepd() -> int:
    """Adds the quicker copies to FreePD's list: only files that are the very same (by MD5)."""
    data = json.loads(FREEPD.read_text(encoding="utf-8"))
    fast = copies(FREEPD_COPY)
    by: dict[str, list] = {}
    for c in fast["files"]:
        by.setdefault(norm(Path(c["path"]).stem), []).append(c["path"])

    def same(p: dict) -> str:
        for path in by.get(norm(Path(p["file"]).stem), []):
            if hashlib.md5(get(fast["at"] + urllib.parse.quote(path))).hexdigest() == p["md5"].lower():
                return path
        return ""
    with cf.ThreadPoolExecutor(6) as ex:
        found = list(ex.map(same, data["pieces"]))
    for p, path in zip(data["pieces"], found):
        p.pop("fast", None)
        if path:
            p["fast"] = path
    pieces = data.pop("pieces")
    data = {**data, "fast_files": fast["at"], "pieces": pieces}
    FREEPD.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{sum(map(bool, found))} of {len(found)} FreePD songs have the same file in the quicker place")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    WORK.mkdir(parents=True, exist_ok=True)
    sys.exit(freepd() if "--only-freepd" in sys.argv else ondrosik() if "--only-ondrosik" in sys.argv else build())
