"""Builds reelcut/freepd.json: the music from FreePD.com that Reelcut offers as needing no credit.

    python tools/build_freepd_index.py
    python tools/build_freepd_index.py --tempo      (adds each piece's tempo, from Reelcut's beat finder)

FreePD.com (2008-2025) gave away music "Free for Commercial Use, Free Of Royalties, Free Of
Attribution, Creative Commons 0" (its front page, archived 2024-05-28). The site has closed; its
files are kept in the Internet Archive's "freepd" item, which is where Reelcut downloads them.

To offer only what FreePD itself published, a piece is listed only when:
  - it is on one of FreePD's own category pages, as archived by the Wayback Machine,
  - the same file is in the Internet Archive copy (its MD5 is kept, and every download is checked
    against it; spot checks found the copy byte-for-byte the same as FreePD's own files),
  - nothing in the file's own tags mentions a licence that asks for credit (a few pieces carry
    "CC BY" tags from the composer's other releases: left out, to be safe),
  - it isn't horror, comedy or a jingle (by FreePD's category and the mood pictures it gave each
    piece), and is at least 45 seconds long.
The list doesn't change any more (the site is closed), so it is built once and shipped with Reelcut.
"""
from __future__ import annotations

import html
import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ITEM = "freepd"
META_URL = f"https://archive.org/metadata/{ITEM}"
FILES_URL = f"https://archive.org/download/{ITEM}/"
CATEGORIES = ["upbeat", "epic", "romantic", "electronic", "world", "scoring", "misc"]
FRONT_PAGE = "http://web.archive.org/web/20240528025710/https://www.freepd.com/"
LICENCE_WORDS = "Free for Commercial Use, Free Of Royalties, Free Of Attribution, Creative Commons 0"
OUT = Path(__file__).resolve().parent.parent / "reelcut" / "freepd.json"

# The feel each category starts from, and what FreePD's mood pictures add (see library.FEELS).
CATEGORY_FEELS = {
    "upbeat": ["Bright", "Bouncy", "Uplifting"], "epic": ["Epic", "Driving"], "romantic": ["Calming", "Relaxed"],
    "electronic": ["Grooving", "Driving"], "world": ["Grooving", "Mystical"], "scoring": ["Mysterious", "Intense"],
    "misc": [],
}
PICTURES = {
    "Bright": "🙂😀😊😃😁🥳🌞☀🥰☺😄👍🌻🎈",
    "Uplifting": "✨🌟🦅🌠🚀",
    "Bouncy": "💃🕺🍾🤹",
    "Grooving": "🕶🎷🍸🌃🎧🎸",
    "Calming": "🧘😌🌊🍃🌿🌸🌺☁🎐🕯🌌🐬🪴💆🛀",
    "Relaxed": "🌴🍹🌳🌲🍂🌤⛅",
    "Epic": "⚔🛡🗡🏰🎖🏹🏔🎥🎻",
    "Action": "💥🧨🏎🏃🤼",
    "Mystical": "🔮🧝🧙🐉🧚🍄",
    "Mysterious": "🐍🕵🔎🌘🌓",
    "Intense": "😬😨😱😧⚡💣⚠",
    "Somber": "😢💔😔😥😫🪦",
    "Dark": "😈😡😠🔪💉⛓👽🕸⚰",
}
NOT_FOR_THIS = "🤪🙊🤡🧟🎃👻💀🤭"     # comedy and horror: never offered
CREDIT_WORDS = ("attribution", "cc by", "cc-by", "by 4.0", "by 3.0")


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Reelcut (building its music list)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


KNOWN_PAGES = {     # FreePD's category pages as the Wayback Machine archived them (found 2026-12-10)
    "upbeat": "http://web.archive.org/web/20250106221458/https://freepd.com/upbeat.php",
    "epic": "http://web.archive.org/web/20231225170828/https://freepd.com/epic.php",
    "romantic": "http://web.archive.org/web/20240203034658/https://freepd.com/romantic.php",
    "electronic": "http://web.archive.org/web/20241217205507/https://freepd.com/electronic.php",
    "world": "http://web.archive.org/web/20241215182328/https://freepd.com/world.php",
    "scoring": "http://web.archive.org/web/20250108092110/https://freepd.com/scoring.php",
    "misc": "http://web.archive.org/web/20250121173813/https://freepd.com/misc.php",
}


def snapshot(category: str) -> str:
    """The archived copy of FreePD's page for a category nearest the site's last year."""
    if category in KNOWN_PAGES:
        return KNOWN_PAGES[category]
    for stamp in ("20250101", "20240101", "20230101"):
        d = json.loads(get(f"https://archive.org/wayback/available?url=freepd.com/{category}.php&timestamp={stamp}"))
        url = d.get("archived_snapshots", {}).get("closest", {}).get("url")
        if url:
            return url
    raise RuntimeError(f"No archived FreePD page for {category}")


def pieces_on(page: str) -> list[dict]:
    out = []
    for row in re.findall(r"<tr>(.*?)</tr>", page, re.S):
        m = re.search(r'/music/([^"]+?\.mp3)"', row)
        if not m:
            continue
        title = re.search(r"<b>(.*?)</b>", row, re.S)
        pics = re.search(r'class="midemoji">(.*?)</span>', row, re.S)
        out.append({"file": urllib.parse.unquote(html.unescape(m.group(1))),
                    "title": html.unescape(title.group(1)).strip() if title else "",
                    "pictures": pics.group(1).strip() if pics else ""})
    return out


def feels_for(category: str, pictures: str) -> list[str]:
    counts = {f: sum(pictures.count(ch) for ch in chars) for f, chars in PICTURES.items()}
    found = [f for f, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n]
    return list(dict.fromkeys(found + CATEGORY_FEELS[category]))[:4]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    front = get(FRONT_PAGE).decode("utf-8", "replace")
    if LICENCE_WORDS not in html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", front))):
        print("FreePD's archived front page no longer shows its licence words: stopping.")
        return 1
    meta = json.loads(get(META_URL))
    copy = {f["name"]: f for f in meta["files"] if f["name"].lower().endswith(".mp3")}
    kept, left_out, pages = [], [], {}
    for cat in CATEGORIES:
        url = snapshot(cat)
        pages[cat] = url
        for p in pieces_on(get(url).decode("utf-8", "replace")):
            f = copy.get(f"{cat}/{p['file']}")
            why = None
            if f is None:
                why = "not in the Internet Archive copy"
            else:
                tags = " ".join(str(f.get(k) or "") for k in ("album", "comment", "genre", "title", "artist", "track"))
                length = float(f.get("length") or 0)
                if any(w in tags.lower() for w in CREDIT_WORDS):
                    why = "its tags mention a licence that asks for credit"
                elif any(ch in p["pictures"] for ch in NOT_FOR_THIS):
                    why = "comedy or horror"
                elif length < 45:
                    why = "shorter than 45 s"
            if why:
                left_out.append((p["title"] or p["file"], why))
                continue
            kept.append({"title": p["title"] or p["file"][:-4], "file": f["name"], "category": cat,
                         "length": round(float(f["length"]), 2), "md5": f["md5"], "size": int(f["size"]),
                         "composer": str(f.get("artist") or f.get("creator") or "").strip(),
                         "pictures": p["pictures"], "feels": feels_for(cat, p["pictures"])})
    kept.sort(key=lambda x: (x["category"], x["title"].lower()))
    data = {"about": "Music from FreePD.com that needs no credit. Built by tools/build_freepd_index.py.",
            "licence": "CC0 (public domain dedication): " + LICENCE_WORDS,
            "licence_source": FRONT_PAGE, "pages": pages, "files": FILES_URL, "built": date.today().isoformat(),
            "pieces": kept}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(kept)} pieces kept, {len(left_out)} left out:")
    for t, why in left_out:
        print(f"  {t}: {why}")
    print(f"Saved {OUT}")
    return 0


def tempo() -> int:
    """The tempo of each piece that has none yet, heard from a minute and a quarter of it."""
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from music_feels import read_part, sound_measures
    data = json.loads(OUT.read_text(encoding="utf-8"))
    for n, p in enumerate(data["pieces"]):
        if p.get("bpm"):
            continue
        try:
            bpm = sound_measures(read_part(FILES_URL + urllib.parse.quote(p["file"]), float(p["length"])))["tempo"]
            p["bpm"] = int(round(bpm)) if 30 <= bpm <= 250 else None
        except (OSError, ValueError) as e:
            print(f"  {p['title']}: could not be heard ({e})")
        print(f"{n + 1:3}/{len(data['pieces'])} {p['title'][:40]:40} {p.get('bpm')} bpm", flush=True)
        if n % 20 == 19:
            OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(tempo() if "--tempo" in sys.argv else main())
