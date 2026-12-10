"""Builds reelcut/cc0.json: more music that needs no credit, from artists who give their music
away as public domain (CC0), offered alongside FreePD's.

    python tools/build_cc0_index.py              (the list: titles, licences, files)
    python tools/build_cc0_index.py --feels      (adds the feel and tempo of each song)

Where the licence comes from: each artist's own pages on the Free Music Archive (FMA), where the
artists publish their music. A song is listed only when its own FMA page says it "is licensed under
a CC0 1.0 Universal License". FMA lets people download only when signed in, so the files come from
the Internet Archive instead, where these albums are kept: a file is used only when it has the very
same name and size as the artist's file on FMA, and its MD5 is kept so every download is checked.

Left out: songs under 45 seconds, and anything for Halloween, Christmas or horror.

The feel of each song (Bright, Calming...) is not written anywhere, so `--feels` works it out
(tools/music_feels.py): from the artist's own words for it (title, album, genres) and how lively it
sounds, and its tempo with Reelcut's beat finder. It reads a minute and a quarter of each song.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reelcut" / "cc0.json"
FMA = "https://freemusicarchive.org/music/"
ARTISTS = {"Komiku": "Komiku", "Loyalty_Freak_Music": "Loyalty Freak Music"}     # FMA handle: name
IA_SEARCH = "https://archive.org/advancedsearch.php"
IA_FILES = "https://archive.org/download/"
CC0_WORDS = "is licensed under a CC0 1.0 Universal License"
CC0_LINK = "creativecommons.org/publicdomain/zero/1.0/"
NOT_FOR_THIS = ("halloween", "spooky", "horror", "christmas", "holiday", "xmas", "creepy", "scary")
SHORTEST = 45.0
UA = "Reelcut (building its music list)"


def get(url: str, method: str = "GET", tries: int = 3):
    for n in range(tries):
        try:
            req = urllib.request.Request(url, method=method, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r if method == "HEAD" else r.read()
        except OSError:
            if n == tries - 1:
                raise
            time.sleep(5)


def text_of(page: bytes) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page.decode("utf-8", "replace"))))


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def fma_albums(handle: str) -> list[str]:
    found: list[str] = []
    for page in range(1, 10):
        url = FMA + handle + (f"/?page={page}" if page > 1 else "")
        links = re.findall(rf'href="({re.escape(FMA + handle)}/[^/"]+/?)"', get(url).decode("utf-8", "replace"))
        new = [a for a in dict.fromkeys(links) if a not in found]
        if not new:
            break
        found += new
        time.sleep(1)
    return found


def fma_songs(handle: str) -> dict[str, dict]:
    """The artist's songs on FMA whose own page says CC0, by normalised file name."""
    out = {}
    for album in fma_albums(handle):
        page = get(album)
        time.sleep(1)
        title = re.search(rb"<h1[^>]*>(.*?)</h1>", page, re.S)
        album_title = re.sub(r"\s+Album$", "", text_of(title.group(1)).strip()) if title else ""
        for raw in re.findall(rb"data-track-info='([^']+)'", page):
            t = json.loads(html.unescape(raw.decode("utf-8", "replace")))
            if t.get("artistName", "").lower() != ARTISTS[handle].lower():
                continue
            song = get(t["url"])
            time.sleep(1)
            words = text_of(song)
            cc0 = f"{t['title']} by {t['artistName']} {CC0_WORDS}".lower() in words.lower() and CC0_LINK.encode() in song
            genres = [urllib.parse.unquote(g).replace("_", " ")
                      for g in dict.fromkeys(re.findall(rb'href="https://freemusicarchive.org/genre/([^/"]+)/?"', song))]
            out[norm(t["fileName"])] = {"title": t["title"], "album": album_title, "page": t["url"], "cc0": cc0,
                                        "file_url": t["fileUrl"], "genres": [g.decode() if isinstance(g, bytes) else g
                                                                            for g in genres]}
            print(f"  {'CC0' if cc0 else '---'} {album_title[:30]:30} {t['title'][:50]}", flush=True)
    return out


def ia_files(artist: str) -> list[dict]:
    q = urllib.parse.urlencode({"q": f'creator:"{artist}" AND mediatype:audio', "fl[]": "identifier",
                                "rows": 500, "output": "json"})
    items = [d["identifier"] for d in json.loads(get(f"{IA_SEARCH}?{q}"))["response"]["docs"]]
    out = []
    for ident in items:
        m = json.loads(get(f"https://archive.org/metadata/{ident}"))
        time.sleep(0.5)
        for f in m.get("files", []):
            if f["name"].lower().endswith(".mp3") and f.get("source") == "original" and f.get("md5"):
                out.append({"item": ident, "name": f["name"], "md5": f["md5"], "size": int(f.get("size") or 0),
                            "length": seconds(f.get("length"))})
    return out


def seconds(v) -> float:
    try:
        parts = [float(x) for x in str(v or "0").split(":")]
    except ValueError:
        return 0.0
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


def build() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pieces, left_out = [], []
    for handle, artist in ARTISTS.items():
        print(f"{artist}: the songs on FMA")
        songs = fma_songs(handle)
        print(f"{artist}: the files at the Internet Archive")
        seen = set()
        for f in ia_files(artist):
            key = norm(Path(f["name"]).name)
            s = songs.get(key)
            label = Path(f["name"]).stem
            if s is None or key in seen:
                continue                                   # not the artist's FMA song, or a second copy
            words = " ".join([s["title"], s["album"], *s["genres"]]).lower()
            why = None
            if not s["cc0"]:
                why = "its FMA page doesn't say CC0"
            elif f["length"] < SHORTEST:
                why = f"shorter than {SHORTEST:.0f} s"
            elif any(w in words for w in NOT_FOR_THIS):
                why = "Halloween, Christmas or horror"
            else:
                head = get(s["file_url"], "HEAD")
                time.sleep(0.5)
                if int(head.headers.get("Content-Length") or -1) != f["size"]:
                    why = "not the same file as the artist's on FMA"
            if why:
                left_out.append((label, why))
                continue
            seen.add(key)
            pieces.append({"title": s["title"], "artist": artist, "album": s["album"], "genres": s["genres"],
                           "file": f"{f['item']}/{f['name']}", "length": round(f["length"], 2), "md5": f["md5"],
                           "size": f["size"], "licence_page": s["page"], "feels": [], "bpm": None})
    pieces.sort(key=lambda p: (p["artist"], p["album"].lower(), p["title"].lower()))
    old = {p["file"]: p for p in json.loads(OUT.read_text(encoding="utf-8")).get("pieces", [])} if OUT.exists() else {}
    for p in pieces:                                       # keep feels already heard
        if p["file"] in old:
            p["feels"], p["bpm"] = old[p["file"]].get("feels", []), old[p["file"]].get("bpm")
    save(pieces)
    print(f"{len(pieces)} songs kept, {len(left_out)} left out:")
    for t, why in left_out:
        print(f"  {t}: {why}")
    return 0


def save(pieces: list[dict], feel_check: str = "") -> None:
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    data = {"about": "Public-domain (CC0) music that needs no credit. Built by tools/build_cc0_index.py.",
            "licence": "CC0 1.0 Universal (public domain): " + CC0_WORDS + ", on each song's own page at the "
                       "Free Music Archive (licence_page)",
            "artists": {a: FMA + h for h, a in ARTISTS.items()}, "files": IA_FILES,
            "feel_check": feel_check or old.get("feel_check", ""), "built": date.today().isoformat(),
            "pieces": pieces}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    if "--feels" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from music_feels import main as feels_main
        sys.exit(feels_main(OUT, save))
    sys.exit(build())
