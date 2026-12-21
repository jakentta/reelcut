"""The window for finding free music: songs (library.py) that suit the video, best first, to listen
to and choose from: music that needs no credit, or Kevin MacLeod's, which needs one."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QDialog, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QPushButton, QRadioButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from . import library

SHOWN = 18
ABOUT = {
    library.FREE: ("Public domain (CC0): free for any use with no credit needed, YouTube videos that earn "
                   "money included. From artists who give their music away on the Free Music Archive, and from "
                   "FreePD.com. Each download is checked to be the very file that was published."),
    library.CREDITED: ("From Kevin MacLeod's free library (incompetech.com). Free to use, also on YouTube "
                       "videos that earn money, as long as the video's description gives the credit: "
                       "Reelcut saves it next to the video for you."),
}


def _mmss(t: float) -> str:
    t = int(round(t))
    return f"{t // 60}:{t % 60:02d}"


def _first_sentence(text: str) -> str:
    text = text.strip()
    for end in (". ", "! "):
        i = text.find(end)
        if 0 < i < len(text) - 2:
            return text[:i + 1]
    return text


class MusicFinder(QDialog):
    """Shows the songs that suit the video. After exec(), `chosen` is the Track to use (or None) and
    `source` the kind of music last shown (library.FREE or library.CREDITED)."""

    def __init__(self, parent, tracks: list[library.Track], wanted: library.Wanted, ai_feels: list[str],
                 why: str, note: str = "", source: str = library.FREE, missing: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Free music for the video")
        self.resize(860, 620)
        self.tracks = tracks
        self.wanted = wanted
        self.ai_feels = list(ai_feels)
        self.chosen: library.Track | None = None
        self.shown: list[library.Track] = []
        self.extra = 0
        count = {k: sum(1 for t in tracks if t.source == k) for k in ABOUT}
        self.source = source if count.get(source) else max(count, key=count.get)

        lay = QVBoxLayout(self)
        title = QLabel("<b>Free music that suits this video</b>")
        title.setStyleSheet("font-size:15px;")
        lay.addWidget(title)
        if ai_feels:
            seen = (f"The AI sees a {library.PACE.get(wanted.style, 'medium-paced').split(',')[0]} video "
                    f"that feels <b>{', '.join(ai_feels)}</b>")
            if why:
                seen += f": <i>{_first_sentence(why)}</i>"
        else:
            seen = "Starting from the editing style" + (f" ({note})" if note else "") + "."
        self.seen = QLabel(seen)
        self.seen.setWordWrap(True)
        lay.addWidget(self.seen)

        row = QHBoxLayout()
        self.sources = QButtonGroup(self)
        self.source_buttons: dict[str, QRadioButton] = {}
        for key, text in ((library.FREE, f"Needs no credit ({count[library.FREE]:,} songs)"),
                          (library.CREDITED, f"By Kevin MacLeod, needs a credit in the description "
                                             f"({count[library.CREDITED]:,} songs)")):
            b = QRadioButton(text)
            b.setEnabled(count[key] > 0)
            if not count[key] and missing:
                b.setToolTip(missing)
            b.setChecked(key == self.source)
            b.toggled.connect(lambda on, key=key: on and self._source_chosen(key))
            self.sources.addButton(b)
            self.source_buttons[key] = b
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

        lay.addWidget(QLabel("Feel of the music (click to change):"))
        grid = QGridLayout()
        self.feel_buttons: dict[str, QPushButton] = {}
        for i, f in enumerate(library.FEELS):
            b = QPushButton(f)
            b.setCheckable(True)
            b.setChecked(f in wanted.feels)
            b.toggled.connect(lambda on, f=f: self._feel_toggled(f, on))
            self.feel_buttons[f] = b
            grid.addWidget(b, i // 7, i % 7)
        lay.addLayout(grid)

        self.list = QTreeWidget()
        self.list.setHeaderLabels(["Song", "Feel", "Tempo", "Length"])
        self.list.setRootIsDecorated(False)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setAlternatingRowColors(True)
        h = self.list.header()
        h.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for c in (2, 3):
            h.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.list.currentItemChanged.connect(lambda *_: self._selected())
        self.list.itemDoubleClicked.connect(lambda *_: self._listen())
        lay.addWidget(self.list, 1)
        self.about = QLabel("")
        self.about.setWordWrap(True)
        self.about.setStyleSheet("color:#9aa0a8;")
        self.about.setMinimumHeight(36)
        lay.addWidget(self.about)

        row = QHBoxLayout()
        self.listen_btn = QPushButton("▶  Listen")
        self.listen_btn.clicked.connect(self._listen)
        self.more_btn = QPushButton("Show more")
        self.more_btn.clicked.connect(self._more)
        row.addWidget(self.listen_btn)
        row.addWidget(self.more_btn)
        row.addStretch(1)
        self.use_btn = QPushButton("Use this song")
        self.use_btn.setObjectName("primary")
        self.use_btn.clicked.connect(self._use)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        row.addWidget(self.use_btn)
        row.addWidget(cancel)
        lay.addLayout(row)
        self.licence = QLabel("")
        self.licence.setWordWrap(True)
        self.licence.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.licence)

        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setVolume(0.8)
        self.player.setAudioOutput(self.audio)
        self.player.playbackStateChanged.connect(lambda *_: self._listen_state())
        self.player.errorOccurred.connect(lambda *_: self._listen_failed())
        self.playing: library.Track | None = None
        self.elsewhere: list[str] = []      # more places that have the song being played
        self.starting = False               # it was asked for, but is not heard yet
        self._fill()

    # --- the list -----------------------------------------------------------------------
    def _source_chosen(self, key: str):
        self.source = key
        self.extra = 0
        self._fill()

    def _feel_toggled(self, feel: str, on: bool):
        feels = [f for f in self.wanted.feels if f != feel]
        if on:
            feels.append(feel)
        self.wanted.feels = feels
        self.extra = 0
        self._fill()

    def _more(self):
        self.extra += SHOWN
        self._fill(keep=True)

    def _fill(self, keep=False):
        current = self._track()
        ranked = library.mixed(library.rank([t for t in self.tracks if t.source == self.source], self.wanted), SHOWN)
        self.licence.setText(ABOUT[self.source])
        self.shown = ranked[:SHOWN + self.extra]
        self.list.setColumnHidden(2, not any(t.bpm for t in self.shown))     # (FreePD gives no tempo)
        self.list.clear()
        for t in self.shown:
            by = f"   ({t.composer})" if t.composer and t.source == library.FREE else ""
            it = QTreeWidgetItem([t.title + by, ", ".join(t.feels), f"{t.bpm} bpm" if t.bpm else "",
                                  _mmss(t.length)])
            if self.wanted.length and t.length < self.wanted.length - 1:
                it.setToolTip(3, "Shorter than the video: it would start again from the beginning")
                it.setForeground(3, Qt.GlobalColor.darkYellow)
            it.setToolTip(0, t.description)
            self.list.addTopLevelItem(it)
        self.more_btn.setEnabled(len(self.shown) < len(ranked))
        index = self.shown.index(current) if keep and current in self.shown else 0
        if self.shown:
            self.list.setCurrentItem(self.list.topLevelItem(index))
        self._selected()

    def _track(self) -> library.Track | None:
        it = self.list.currentItem()
        i = self.list.indexOfTopLevelItem(it) if it else -1
        return self.shown[i] if 0 <= i < len(self.shown) else None

    def _selected(self):
        t = self._track()
        self.use_btn.setEnabled(t is not None)
        self.listen_btn.setEnabled(t is not None)
        if t is None:
            self.about.setText("")
            return
        bits = [t.description] if t.description else []
        if t.instruments:
            bits.append(f"Instruments: {t.instruments}.")
        if t.genre:
            bits.append(f"Style: {t.genre}.")
        self.about.setText(" ".join(bits))
        self._listen_state()

    # --- listening ---------------------------------------------------------------------
    def _listen(self):
        t = self._track()
        if t is None:
            return
        again = self.playing is t and (self.starting
                                       or self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState)
        self.starting = False
        self.player.stop()
        if again:
            self.playing = None
            self._listen_state()
            return
        self.playing = t
        local = library.local_path(t)
        places = [str(local)] if local.exists() else t.places
        self.elsewhere = [] if local.exists() else places[1:]
        self.player.setSource(QUrl.fromLocalFile(places[0]) if local.exists() else QUrl(places[0]))
        self.starting = True
        self.player.play()
        self._listen_state()

    def _listen_failed(self):
        if self.elsewhere:                       # (not from inside Qt's own signal)
            url = self.elsewhere.pop(0)
            t = self.playing
            QTimer.singleShot(0, lambda: self.playing is t and (self.player.setSource(QUrl(url)), self.player.play()))
            return
        self.starting = False
        self._listen_state()
        self.about.setText(f"Couldn't play it: {self.player.errorString() or 'the library could not be reached'}")

    def _listen_state(self):
        on = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if on:
            self.starting = False
        mine = self.playing is not None and self.playing is self._track()
        self.listen_btn.setText("▶  Listen" if not mine else "Starting…" if self.starting
                                else "■  Stop" if on else "▶  Listen")

    def _use(self):
        self.chosen = self._track()
        if self.chosen is not None:
            self.accept()

    def done(self, r):
        self.player.stop()
        super().done(r)
