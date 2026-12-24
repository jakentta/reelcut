"""Free music to choose from, from two kinds of places:

1. Music that needs no credit at all (public domain, CC0), from two lists that come with Reelcut:
   - FreePD.com (2008-2025), which released its music as "Free for Commercial Use, Free Of
     Royalties, Free Of Attribution, Creative Commons 0". The site has closed; its files are kept at
     Hugging Face and by the Internet Archive. The list (freepd.json, beside this file) was made by
     tools/build_freepd_index.py from FreePD's own archived pages. Each piece has a feel taken from
     FreePD's category and the mood pictures FreePD gave it.
   - Artists who give their music away as CC0 on the Free Music Archive: the list (cc0.json) was
     made by tools/build_cc0_index.py, taking only songs whose own page there says CC0, whose copy
     at Hugging Face has the very size of the artist's file, and that have no singing. Feels from the
     artist's own words for the song (title, album, genres) and how lively it sounds; tempo from
     Reelcut's beat finder.
   Songs come from Hugging Face, where they start within a few seconds, and from the Internet Archive
   (often 10 seconds or more) when that fails. Each download is checked against the file's known
   SHA-256 or MD5.

2. Music that needs a credit in the video's description. Two lists come with Reelcut (credited.json, made by
tools/build_credited_index.py): Scott Buckley's cinematic music (scottbuckley.com.au, Creative Commons
Attribution 4.0), and songs by the artists of Free To Use (freetouse.com), free in videos people post on
YouTube and other social media, but not in a company's. The third is Kevin MacLeod's library at
incompetech.com. About 1,400 pieces, all free to use in any video under the Creative Commons Attribution 4.0
licence. The library's own answers (incompetech.com/music/royalty-free/faq.html and youtubeFAQ.html,
read 2026-12-10) about YouTube videos: "Yes, AND you can monetize the videos. Be sure to credit me",
with the credit in the video's description. Reelcut writes the credit out in the form the composer
gives. Only his own recordings are offered (their ISRC code starts with his USUAN), all of which the
library publishes under that licence. Each piece is labelled with its feel
(Bright, Calming, Driving...), tempo and length, and the whole list is a single file, so finding
suitable music happens on this PC; only the song you choose is downloaded.

What suits the video is decided from:
  - the mood the AI sees in the shots (it is shown a few stills and what the shots show),
  - the style: Calm wants slower music than Quick,
  - the length: a song shorter than the video would have to start again.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path

from . import paths
from .media import Cancelled

SITE = "https://incompetech.com/music/royalty-free/"
CATALOG_URL = SITE + "pieces.json"
GENRES_URL = SITE + "genre.json"
FILES_URL = SITE + "mp3-royaltyfree/"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
COMPOSER = "Kevin MacLeod"
REFRESH_DAYS = 14
OWN_RECORDINGS = "USUAN"          # the composer's own ISRC prefix: every piece he licenses CC BY 4.0
USER_AGENT = "Reelcut (video editor)"

FREE = "freepd"                   # Track.source of the music that needs no credit
CREDITED = "incompetech"
FREEPD_LIST = Path(__file__).with_name("freepd.json")
FREEPD_NAME = "FreePD.com"
CC0_LIST = Path(__file__).with_name("cc0.json")
CREDITED_LIST = Path(__file__).with_name("credited.json")
FTU_NAME, FTU_PAGE = "Free To Use", "https://freetouse.com/music"
FTU_FILES = "https://eu.data.freetouse.com/music/tracks/"
FTU_SONG = "https://api.freetouse.com/v3/music/tracks/"
SCOTT_NAME = "Scott Buckley"
FREEPD_WORDS = "Free for Commercial Use, Free Of Royalties, Free Of Attribution, Creative Commons 0"
CC0_WORDS = "licensed under a CC0 1.0 Universal License"

# The feels offered for a drone video, each placed by how happy (-1..1) and how lively (0..1)
# it sounds, so pieces can be compared with the mood wanted even when the words differ.
FEELS = {
    "Bright": (0.9, 0.6), "Uplifting": (0.9, 0.7), "Bouncy": (0.8, 0.75), "Grooving": (0.4, 0.6),
    "Relaxed": (0.5, 0.2), "Calming": (0.5, 0.1), "Mystical": (0.1, 0.3), "Mysterious": (-0.3, 0.4),
    "Epic": (0.4, 0.9), "Driving": (0.2, 0.8), "Action": (0.0, 1.0), "Intense": (-0.2, 0.9),
    "Somber": (-0.8, 0.2), "Dark": (-0.9, 0.5),
}
# Never suggested: they don't suit a flying video (the user can still choose any file).
NOT_FOR_THIS = {"Eerie", "Unnerving", "Humorous", "Suspenseful", "Aggressive", "Ren Faire", "Medieval"}
NOT_GENRES = {"Horror", "Holiday", "Stings", "Polka", "Silent Film Score"}

# How lively each style is, and the tempo (beats per minute) that goes with it.
STYLE_ENERGY = {"calm": 0.2, "balanced": 0.5, "upbeat": 0.7, "quick": 0.9}
STYLE_TEMPO = {"calm": (60, 100), "balanced": (80, 125), "upbeat": (100, 140), "quick": (115, 170)}


class LibraryError(RuntimeError):
    pass


@dataclass
class Track:
    title: str
    filename: str
    length: float
    bpm: int | None
    feels: list[str]
    genre: str
    instruments: str
    description: str
    isrc: str = ""
    score: float = 0.0
    why: list[str] = field(default_factory=list)
    source: str = CREDITED
    composer: str = COMPOSER
    md5: str = ""                 # music that needs no credit: the file's known MD5, checked after downloading
    files_url: str = FILES_URL
    origin: str = ""              # music that needs no credit: where it was published (FreePD.com, ...)
    licence_page: str = ""        # ... the page that gives it away
    licence_words: str = ""       # ... and the words it uses
    sha256: str = ""              # ... the file's known SHA-256, where that is what is known
    backup_url: str = ""          # ... a second place that has the same file
    liked: float = 0.5            # how often it is downloaded there, against the others (0..1)
    credit_words: str = ""        # the credit it needs, when it isn't Kevin MacLeod's
    advice: str = ""              # ... and what else to know before the video goes public
    song_id: str = ""             # Free To Use's own number for it

    @property
    def url(self) -> str:
        return self.files_url + urllib.parse.quote(self.filename)

    @property
    def places(self) -> list[str]:
        """Where the song can be had, the quickest first."""
        return [self.url] + ([self.backup_url] if self.backup_url else [])

    @property
    def needs_credit(self) -> bool:
        return self.source != FREE

    @property
    def credit(self) -> str:
        return (self.credit_words or credit_text(self.title)) if self.needs_credit else ""

    @property
    def mood(self) -> tuple[float, float]:
        known = [FEELS[f] for f in self.feels if f in FEELS]
        if not known:
            return (0.0, 0.5)
        return (sum(v for v, _ in known) / len(known), sum(e for _, e in known) / len(known))


def credit_text(title: str) -> str:
    """The credit the licence asks for, word for word in the form the composer gives (his FAQ)."""
    return (f"{title} {COMPOSER} (incompetech.com)\n"
            f"Licensed under Creative Commons: By Attribution 4.0\n{LICENSE_URL}")


# --- the list of pieces ----------------------------------------------------------------------
def _dir() -> Path:
    d = paths.cache_dir() / "music-library"
    d.mkdir(parents=True, exist_ok=True)
    return d


def music_dir() -> Path:
    """Where chosen songs are kept (they stay, so a song is downloaded once)."""
    d = paths.data_dir() / "music"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get(url: str, timeout: float = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _fetch(url: str, name: str) -> list:
    """A list from the library's site, kept for REFRESH_DAYS; the kept copy is used when offline."""
    f = _dir() / name
    fresh = f.exists() and time.time() - f.stat().st_mtime < REFRESH_DAYS * 86400
    if not fresh:
        try:
            data = json.loads(_get(url))
            if not isinstance(data, list) or not data:
                raise ValueError("not a list")
            tmp = f.with_suffix(".part")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(f)
            return data
        except (OSError, ValueError) as e:
            if not f.exists():
                raise LibraryError("Could not reach the free music library (incompetech.com). "
                                   f"Is the PC online? ({e})") from e
    return json.loads(f.read_text(encoding="utf-8"))


def _seconds(text: str | None) -> float:
    try:
        parts = [float(x) for x in str(text).split(":")]
    except ValueError:
        return 0.0
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


def catalogue() -> list[Track]:
    """Every piece in the library that could suit a drone video."""
    pieces = _fetch(CATALOG_URL, "pieces.json")
    try:
        genres = {str(g["id"]): g["genre"] for g in _fetch(GENRES_URL, "genre.json")}
    except (LibraryError, KeyError, TypeError):
        genres = {}
    out = []
    for p in pieces:
        try:
            feels = [f.strip() for f in (p.get("feel") or "").split(",") if f.strip()]
            genre = genres.get(str(p.get("genre")), "")
            length = _seconds(p.get("length"))
            if (not p.get("filename") or not feels or length < 45 or genre in NOT_GENRES
                    or NOT_FOR_THIS.intersection(feels) or not any(f in FEELS for f in feels)):
                continue
            isrc = str(p.get("isrc") or "")
            if not isrc.startswith(OWN_RECORDINGS):
                continue                     # not one of his own recordings: never offered
            bpm = int(p["bpm"]) if str(p.get("bpm") or "").isdigit() else None
            out.append(Track(title=str(p.get("title") or p["filename"]), filename=str(p["filename"]),
                             length=length, bpm=bpm if bpm and 30 <= bpm <= 250 else None, feels=feels,
                             genre=genre, instruments=str(p.get("instruments") or ""),
                             description=str(p.get("description") or ""), isrc=isrc))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _bpm(v) -> int | None:
    try:
        b = int(v)
    except (TypeError, ValueError):
        return None
    return b if 30 <= b <= 250 else None


def free_catalogue() -> list[Track]:
    """The music that needs no credit (the lists come with Reelcut)."""
    out = []
    try:
        data = json.loads(FREEPD_LIST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    files, page = str(data.get("files") or ""), str(data.get("licence_source") or "")
    fast = str(data.get("fast_files") or "")
    for p in data.get("pieces", []):
        try:
            composer = str(p.get("composer") or "").strip()
            category = str(p.get("category") or "").capitalize()
            about = (f"By {composer}. " if composer else "") + f"From FreePD's {category} music."
            quick = str(p.get("fast") or "") if fast else ""
            out.append(Track(title=str(p["title"]), filename=quick or str(p["file"]), length=float(p["length"]),
                             bpm=_bpm(p.get("bpm")), feels=[f for f in p.get("feels", []) if f in FEELS], genre="",
                             instruments="", description=about, source=FREE, composer=composer, md5=str(p["md5"]),
                             files_url=fast if quick else files, origin=FREEPD_NAME, licence_page=page,
                             licence_words=FREEPD_WORDS,
                             backup_url=files + urllib.parse.quote(str(p["file"])) if quick else ""))
        except (KeyError, TypeError, ValueError):
            continue
    try:
        data = json.loads(CC0_LIST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    files, backups = str(data.get("files") or ""), str(data.get("backup_files") or "")
    counts = sorted(int(p.get("downloads") or 0) for p in data.get("pieces", []))
    for p in data.get("pieces", []):
        try:
            artist, album = str(p["artist"]), str(p.get("album") or "")
            genres = [str(g) for g in p.get("genres", [])]
            about = f"By {artist}" + (f", from the album “{album}”" if album else "") + "."
            if genres:
                about += f" {', '.join(genres)}."
            out.append(Track(title=str(p["title"]), filename=str(p["file"]), length=float(p["length"]),
                             bpm=_bpm(p.get("bpm")), feels=[f for f in p.get("feels", []) if f in FEELS],
                             genre="", instruments="", description=about, source=FREE, composer=artist,
                             md5=str(p.get("md5") or ""), sha256=str(p.get("sha256") or ""),
                             files_url=str(p.get("files") or files),
                             backup_url=backups + urllib.parse.quote(str(p["backup"])) if p.get("backup") else "",
                             origin=f"{artist} (Free Music Archive)", licence_page=str(p["licence_page"]),
                             licence_words=CC0_WORDS,
                             liked=bisect.bisect_left(counts, int(p.get("downloads") or 0)) / len(counts)))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def credited_catalogue() -> list[Track]:
    """Scott Buckley's and Free To Use's music, which needs a credit (the list comes with Reelcut)."""
    try:
        pieces = json.loads(CREDITED_LIST.read_text(encoding="utf-8"))["pieces"]
    except (OSError, ValueError, KeyError):
        return []
    counts = sorted(int(p["downloads"]) for p in pieces if "downloads" in p)
    out = []
    for p in pieces:
        try:
            title, artist = str(p["title"]), str(p["artist"])
            same = dict(title=title, length=float(p["length"]), bpm=_bpm(p.get("bpm")), composer=artist,
                        feels=[f for f in p.get("feels", []) if f in FEELS], instruments="", source=CREDITED)
            if p["from"] == "freetouse":
                words = [str(x) for x in [*p.get("kinds", []), *p.get("tags", [])]]
                out.append(Track(
                    **same, filename=f"{p['id']}/file/mp3/file.mp3", files_url=FTU_FILES, song_id=str(p["id"]),
                    genre=", ".join(words), description=f"By {artist}.", origin=FTU_NAME, licence_page=FTU_PAGE,
                    credit_words=f"Music from Free To Use\nSource: {FTU_PAGE}\n{title} by {artist}",
                    advice="For videos by people, not by a company or a brand. Put the credit in the description "
                           "before the video goes public, or YouTube may show a claim.",
                    liked=bisect.bisect_left(counts, int(p["downloads"])) / len(counts)))
            else:
                folder, _, name = str(p["file"]).rpartition("/")
                out.append(Track(
                    **same, filename=urllib.parse.unquote(name), files_url=folder + "/", genre="Cinematic",
                    description=f"By {artist}.", origin=SCOTT_NAME, licence_page=str(p["licence_page"]),
                    credit_words=f"'{title}' by Scott Buckley - released under CC-BY 4.0. www.scottbuckley.com.au",
                    advice="Put the credit in the description before the video goes public, or YouTube may "
                           "show a claim."))
        except (KeyError, TypeError, ValueError):
            continue
    return out


# --- choosing --------------------------------------------------------------------------------
@dataclass
class Wanted:
    feels: list[str]              # best first
    style: str = "balanced"       # styles.py's key
    length: float | None = None   # the video's length; None when the video follows the song
    usual: float = 120.0          # the video's length with all the good moments (for "match the song")


def matches(t: Track, words: str) -> bool:
    """True when every word searched for is in the song's title, artist, kind or feel."""
    about = " ".join([t.title, t.composer, t.genre, t.instruments, t.description, *t.feels]).lower()
    return all(w in about for w in words.lower().split())


def _tie(title: str) -> float:
    return int(hashlib.sha1(title.encode()).hexdigest()[:6], 16) / 0xFFFFFF * 0.01


def rank(tracks: list[Track], w: Wanted) -> list[Track]:
    """The pieces, best for the video first. Each gets a score and the reasons for it."""
    weights = [3.0, 2.0, 1.5, 1.0, 1.0, 1.0]
    want = [f for f in w.feels if f in FEELS]
    if want:
        tw = sum(weights[i] for i in range(len(want)))
        mood = (sum(FEELS[f][0] * weights[i] for i, f in enumerate(want)) / tw,
                sum(FEELS[f][1] * weights[i] for i, f in enumerate(want)) / tw)
    else:
        mood = (0.6, STYLE_ENERGY.get(w.style, 0.5))
    energy = 0.5 * mood[1] + 0.5 * STYLE_ENERGY.get(w.style, 0.5)      # the style counts as much as the mood
    lo, hi = STYLE_TEMPO.get(w.style, (80, 130))
    out = []
    for t in tracks:
        why = []
        same = [f for f in t.feels if f in want]
        s = sum(weights[want.index(f)] for f in same) / 3.0              # 0..about 2.5
        v, e = t.mood
        s += 1.5 * (1 - min(1.0, math.hypot(v - mood[0], (e - energy) * 1.4) / 1.2))
        if same:
            why.append(", ".join(same))
        if t.bpm:
            if lo <= t.bpm <= hi:
                s += 0.8
                why.append(f"{t.bpm} beats a minute suits the style")
            else:
                off = (lo - t.bpm if t.bpm < lo else t.bpm - hi) / 20
                s -= min(1.5, 0.4 * off)
        else:
            s += 0.3              # tempo not known: neither helped nor held back against songs whose is
        need = w.length
        if need:
            if t.length < need - 1:
                s -= 2.0 + (need - t.length) / 60           # it would have to start again
            elif t.length <= need * 1.6 + 60:
                s += 0.6
                why.append("long enough")
        else:
            # The video will follow the song: about as long as all the good moments suits best.
            r = t.length / max(w.usual, 30)
            s += 0.6 if 0.6 <= r <= 1.5 else -0.3 * abs(math.log(max(r, 1e-3)))
        s += 0.3 * t.liked            # of songs that suit equally well, the ones people choose
        t.score = s + _tie(t.title)
        t.why = why
        out.append(t)
    out.sort(key=lambda t: -t.score)
    return out


def mixed(ranked: list[Track], page: int = 12, each: int = 3) -> list[Track]:
    """The same songs in nearly the same order, with at most `each` by one artist among every `page`:
    a few artists have given away hundreds of songs, and would fill the list by themselves."""
    out: list[Track] = []
    left = list(ranked)
    while left:
        count: dict[str, int] = {}
        now, later = [], []
        for t in left:
            if len(now) < page and (not t.composer or count.get(t.composer, 0) < each):
                count[t.composer] = count.get(t.composer, 0) + 1
                now.append(t)
            else:
                later.append(t)
        if len(now) < page:                       # only a few artists left: as they come
            return out + now + later
        out += now
        left = later
    return out


# --- the AI's view of the mood ------------------------------------------------------------
MOOD_SYSTEM = "You choose background music for short videos filmed with a drone. Answer only with JSON."
MOOD_QUESTION = """These are stills from a video made of {n} shots, edited in a {style} style.
What the shots show:
{shots}

What feel should the background music have? Choose up to three of these words, the best first:
{feels}
Bright scenery in sunshine usually suits Bright or Uplifting music; still water, fog or evening
light suit Calming, Relaxed or Mystical; mountains, coast and big views suit Epic; grey weather,
winter or ruins can be Somber or Mysterious. A {style} style of editing suits {pace} music."""
MOOD_SCHEMA = {
    "type": "object",
    "properties": {
        "feels": {"type": "array", "items": {"type": "string", "enum": list(FEELS)}, "minItems": 1, "maxItems": 3},
        "why": {"type": "string"},
    },
    "required": ["feels", "why"],
}
PACE = {"calm": "slow, gentle", "balanced": "medium-paced", "upbeat": "lively", "quick": "fast, energetic"}


def ask_mood(server, model: str, images: list[bytes], descriptions: list[str], style: str,
             style_name: str) -> tuple[list[str], str]:
    """The feels the AI suggests (best first) and why, in a sentence. Three stills at most: that
    is what fits in what the AI can take in at once (see ai.NUM_CTX)."""
    images = images[:3]
    shots = "\n".join(f"- {d}" for d in descriptions[:12] if d) or "- (no descriptions)"
    text = MOOD_QUESTION.format(n=len(descriptions), style=style_name.lower(), shots=shots,
                                feels=", ".join(FEELS), pace=PACE.get(style, "medium-paced"))
    r = server.chat(model, images, text, schema=MOOD_SCHEMA, system=MOOD_SYSTEM, timeout=180)
    try:
        d = json.loads(r["message"]["content"])
        feels = [f for f in d.get("feels", []) if f in FEELS][:3]
        why = str(d.get("why", "")).strip()
    except (KeyError, TypeError, ValueError):
        feels, why = [], ""
    if not feels:
        raise LibraryError("The AI gave no answer about the mood.")
    return feels, why


def pace_of(style) -> str:
    """A styles.Style as one of the preset keys, for its pace: a Custom style counts as the preset
    with the nearest shot lengths."""
    from . import styles
    key = styles.preset_of(style)
    if key in STYLE_ENERGY:
        return key
    mean = (style.shortest + style.longest) / 2
    return "calm" if mean >= 8 else "balanced" if mean >= 4.5 else "upbeat" if mean >= 2.2 else "quick"


def style_feels(style: str) -> list[str]:
    """The feels to start from when the AI can't be asked."""
    return {"calm": ["Calming", "Relaxed", "Uplifting"], "balanced": ["Uplifting", "Bright", "Relaxed"],
            "upbeat": ["Bright", "Bouncy", "Uplifting"], "quick": ["Driving", "Epic", "Action"]}.get(
        style, ["Uplifting", "Bright"])


# --- getting a song -----------------------------------------------------------------------
def _file_name(text: str, longest: int = 100) -> str:
    """A name Windows accepts: artists use quotes, question marks and slashes in theirs."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text).strip(" .")[:longest].strip(" .") or "_"


def local_path(t: Track) -> Path:
    if t.source == FREE:          # (their own folders: some titles are also in the other library)
        folder = "FreePD" if t.origin in ("", FREEPD_NAME) else t.composer
        name = re.sub(r"(\.mp3)+$", "", t.filename.rsplit("/", 1)[-1], flags=re.I)
        return music_dir() / _file_name(folder, 60) / (_file_name(name) + ".mp3")
    if t.origin == FTU_NAME:      # (all its files have the same name)
        return music_dir() / FTU_NAME / (_file_name(f"{t.title} - {t.composer}") + ".mp3")
    if t.origin == SCOTT_NAME:
        return music_dir() / SCOTT_NAME / _file_name(t.filename)
    return music_dir() / t.filename


def _check_still_free(t: Track) -> None:
    """Free To Use may move a song to its paid ones: that counts for downloads from then on."""
    if not t.song_id:
        return
    try:
        paid = json.loads(_get(FTU_SONG + t.song_id))["data"]["is_premium"]
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as e:
        raise LibraryError(f"Could not ask {t.origin} whether {t.title} is still free: {e}") from e
    if paid is not False:
        raise LibraryError(f"{t.title} is no longer free at {t.origin}. Please choose another song.")


def _is_the_file(t: Track, p: Path) -> bool:
    """True when the download is the very file that was published (as far as Reelcut knows it)."""
    known = {kind: v.lower() for kind, v in (("sha256", t.sha256), ("md5", t.md5)) if v}
    data = p.read_bytes()                         # (a song is a few MB)
    return not known or any(hashlib.new(kind, data).hexdigest() == v for kind, v in known.items())


def download(t: Track, progress=None, cancel=None) -> Path:
    """Downloads the song once (a few MB) into Reelcut's music folder, with a note of its credit
    beside it, and returns where it is. If the first place doesn't answer, or has another file by
    now, the second one is asked."""
    p = local_path(t)
    if p.exists() and p.stat().st_size > 0:
        _write_note(t, p)
        return p
    _check_still_free(t)
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix(p.suffix + ".part")
    problem = ""
    for url in t.places:
        try:
            _download_to(part, url, 20 if len(t.places) > 1 else 60, progress, cancel)
        except Cancelled:
            part.unlink(missing_ok=True)
            raise
        except (OSError, HTTPException) as e:
            part.unlink(missing_ok=True)
            problem = problem or f"Could not download {t.title}: {e}"
            continue
        if _is_the_file(t, part):
            part.replace(p)
            _write_note(t, p)
            return p
        part.unlink(missing_ok=True)
        problem = (f"The download of {t.title} was not the file {t.origin or FREEPD_NAME} published, so it was "
                   "not used. Try again later, or choose another song.")
    raise LibraryError(problem)


def _download_to(part: Path, url: str, timeout: float, progress, cancel) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            if cancel and cancel():
                raise Cancelled
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress and total:
                progress(done / total)


def _note_path(p: Path) -> Path:
    return p.with_name(p.name + ".json")


def _write_note(t: Track, p: Path) -> None:
    if t.source == FREE:
        note = {"title": t.title, "composer": t.composer, "from": t.origin or FREEPD_NAME, "needs_credit": False,
                "licence": "CC0 (public domain): free for any use, no credit needed",
                "licence_words": t.licence_words or FREEPD_WORDS, "licence_url": t.licence_page, "credit": "",
                "md5": t.md5, "sha256": t.sha256, "feels": t.feels, "bpm": t.bpm, "source": t.url}
    elif t.credit_words:
        note = {"title": t.title, "composer": t.composer, "from": t.origin, "needs_credit": True,
                "licence": "CC BY 4.0" if t.origin == SCOTT_NAME else "Free To Use License (free, with credit)",
                "licence_url": LICENSE_URL if t.origin == SCOTT_NAME else "https://freetouse.com/license",
                "credit": t.credit, "advice": t.advice, "page": t.licence_page, "feels": t.feels, "bpm": t.bpm,
                "source": t.url}
    else:
        note = {"title": t.title, "composer": COMPOSER, "from": "incompetech.com", "needs_credit": True,
                "licence": "CC BY 4.0", "licence_url": LICENSE_URL, "credit": t.credit, "isrc": t.isrc,
                "feels": t.feels, "bpm": t.bpm, "source": t.url}
    _note_path(p).write_text(json.dumps(note, indent=1, ensure_ascii=False), encoding="utf-8")


def _note(music: Path | None) -> dict:
    if not music:
        return {}
    try:
        d = json.loads(_note_path(Path(music)).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def needs_no_credit(music: Path | None) -> bool:
    """True for a song from the music that needs no credit (public domain)."""
    return _note(music).get("needs_credit") is False


def credit_for(music: Path | None) -> str:
    """The credit a song from the library needs; "" for any other music."""
    if not music:
        return ""
    try:
        return str(json.loads(_note_path(Path(music)).read_text(encoding="utf-8")).get("credit", ""))
    except (OSError, ValueError, AttributeError):
        return ""


def credit_file_text(music: Path | None) -> str:
    """What goes in the note next to the video. For music that needs a credit: the credit, and the
    recording's ISRC code, which shows where the music came from if anyone ever claims it on
    YouTube. For music that needs none: where it came from and its licence, for the same reason."""
    n = _note(music)
    if n.get("needs_credit") is False:
        mark = f"SHA-256: {n['sha256']}" if n.get("sha256") else f"MD5: {n.get('md5', '')}"
        by = f" by {n['composer']}" if n.get("composer") else ""
        words = n.get("licence_words") or FREEPD_WORDS
        how = (f"which gave it away as “{words}”" if words == FREEPD_WORDS
               else f"where the artist's own page says it is “{words}”")
        return (f"The music needs no credit: “{n.get('title', '')}”{by}, from {n.get('from', FREEPD_NAME)}, "
                f"{how} (public domain).\n\n"
                "(Not for the description: if YouTube ever shows a claim on the music, which can happen even "
                "with public-domain music when someone has wrongly registered it, this shows where it came "
                "from and that it is free to use.)\n"
                f"Licence: {n.get('licence_url', '')}\nFile: {n.get('source', '')}\n{mark}\n")
    credit = credit_for(music)
    if not credit:
        return ""
    isrc = str(n.get("isrc") or "")
    text = "Put this in the video's description on YouTube:\n\n" + credit + "\n"
    if n.get("advice"):
        text += (f"\n(Not for the description: {n['advice']}\n"
                 f"Song: {n.get('page', '')}\nLicence: {n.get('licence_url', '')})\n")
    if isrc:
        text += (f"\n(Not for the description: if YouTube ever shows a claim on the music, the recording's "
                 f"ISRC code {isrc} and the licence above show it is free to use.)\n")
    return text
