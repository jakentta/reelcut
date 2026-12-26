"""The window for finding free music: songs (library.py) that suit the video, best first, to listen
to and choose from: music that needs no credit, or music that needs one in the video's description."""
from __future__ import annotations

import html
import time

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QDialog, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QMenu, QPushButton, QRadioButton, QSlider, QStyle, QStyleOptionSlider,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from . import library

SHOWN = 18
ABOUT = {
    library.FREE: ("Public domain (CC0): free for any use with no credit needed, YouTube videos that earn "
                   "money included. From artists who give their music away on the Free Music Archive, and from "
                   "FreePD.com. Each download is checked to be the very file that was published."),
    library.CREDITED: ("Free to use, also on YouTube videos that earn money, as long as the video's description "
                       "gives the credit: Reelcut saves it next to the video for you. By Kevin MacLeod "
                       "(incompetech.com), Scott Buckley (scottbuckley.com.au) and the artists of "
                       "Free To Use (freetouse.com)."),
}
# Good free music that a program can't fetch: the user gets it from the site, as any song of their own.
ELSEWHERE = (
    ("StreamBeats: no credit needed", "https://streambeats.com/",
     "About 1,500 songs: lo-fi, synthwave, electronic, hip-hop. Free for videos on YouTube and the like"),
    ("YouTube Audio Library: mostly no credit", "https://www.youtube.com/audiolibrary",
     "YouTube's own free music. You sign in with your YouTube account"),
)
STEP_MS = 5000                       # an arrow key on the song's timeline


class SeekBar(QSlider):
    """A song's timeline: a click goes straight to that point, the handle can be dragged, and the
    arrow keys go five seconds. `asked` tells where to (ms), once the mouse lets go; while it is dragged
    only `looking` tells, as every jump in a song from the internet takes a moment."""
    asked = Signal(int)
    looking = Signal(int)

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.pulled = False

    def _at(self, x: float) -> int:
        o = QStyleOptionSlider()
        self.initStyleOption(o)
        part = lambda c: self.style().subControlRect(QStyle.ComplexControl.CC_Slider, o, c, self)   # noqa: E731
        groove, handle = part(QStyle.SubControl.SC_SliderGroove), part(QStyle.SubControl.SC_SliderHandle)
        return QStyle.sliderValueFromPosition(self.minimum(), self.maximum(),
                                              int(x - groove.x() - handle.width() / 2), groove.width() - handle.width())

    def _go(self, x: float):
        self.setValue(self._at(x))
        self.looking.emit(self.value())

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.pulled = True
            self._go(e.position().x())

    def mouseMoveEvent(self, e):
        if self.pulled:
            self._go(e.position().x())

    def mouseReleaseEvent(self, e):
        if self.pulled and e.button() == Qt.MouseButton.LeftButton:
            self.pulled = False
            self.asked.emit(self.value())

    def keyPressEvent(self, e):
        way = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(e.key())
        if way is None:
            e.ignore()
            return
        self.setValue(self.value() + way * STEP_MS)
        self.asked.emit(self.value())

    def wheelEvent(self, e):
        e.ignore()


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
        self.setMinimumSize(680, 520)       # (smaller, the lines about the song would be cut off)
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
                          (library.CREDITED, f"Needs a credit in the description "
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

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by song, artist or kind of music (piano, cinematic, lofi…)")
        self.search.setClearButtonEnabled(True)
        self.search.setStyleSheet("placeholder-text-color:#9aa0a8;")       # (black on the dark window otherwise)
        self.search.textChanged.connect(self._searched)
        lay.addWidget(self.search)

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
        self.about.setOpenExternalLinks(True)
        self.about.setStyleSheet("color:#9aa0a8;")
        self.about.setMinimumHeight(36)
        lay.addWidget(self.about)

        row = QHBoxLayout()
        self.now = QLabel("")
        self.now.setTextFormat(Qt.TextFormat.PlainText)
        self.now.setFixedWidth(230)
        self.time = QLabel("0:00")
        self.whole = QLabel("0:00")
        self.bar = SeekBar()
        self.bar.setToolTip("Where the song is playing. Click or drag to go to another part of it; "
                            "the left and right arrow keys go five seconds")
        self.bar.looking.connect(lambda ms: self.time.setText(_mmss(ms / 1000)))
        self.bar.asked.connect(self._go_to)
        for part in (self.now, self.time):
            row.addWidget(part)
        row.addWidget(self.bar, 1)
        row.addWidget(self.whole)
        lay.addLayout(row)

        row = QHBoxLayout()
        self.listen_btn = QPushButton("▶  Listen")
        self.listen_btn.clicked.connect(self._listen)
        self.more_btn = QPushButton("Show more")
        self.more_btn.clicked.connect(self._more)
        row.addWidget(self.listen_btn)
        row.addWidget(self.more_btn)
        self.places_btn = QPushButton("Other places")
        self.places_btn.setToolTip("Websites with more free music. Download a song there, then choose it in "
                                   "Reelcut with “Your own…”")
        menu = QMenu(self.places_btn)
        menu.setToolTipsVisible(True)
        for name, url, tip in ELSEWHERE:
            act = menu.addAction(name)
            act.setToolTip(tip)
            act.triggered.connect(lambda _=False, url=url: QDesktopServices.openUrl(QUrl(url)))
        self.places_btn.setMenu(menu)
        row.addWidget(self.places_btn)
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
        # Qt's player (6.12.1) can hang, and the window with it, when a song with sound comes to its very end.
        # Set to repeat it never gets there: Reelcut stops the song itself, see _position.
        self.player.setLoops(QMediaPlayer.Loops.Infinite)
        self.player.playbackStateChanged.connect(lambda *_: self._listen_state())
        self.player.errorOccurred.connect(lambda *_: self._listen_failed())
        self.player.positionChanged.connect(self._position)
        self.player.durationChanged.connect(self._duration)
        self.playing: library.Track | None = None
        self.elsewhere: list[str] = []      # more places that have the song being played
        self.starting = False               # it was asked for, but is not heard yet
        self.ended = False                  # played to its end: listening again starts from the beginning
        self.going: tuple[int, float] | None = None     # (where to, since when): a jump on its way
        self._timeline(None)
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

    def _searched(self):
        self.extra = 0
        self._fill()

    def _more(self):
        self.extra += SHOWN
        self._fill(keep=True)

    def _fill(self, keep=False):
        current = self._track()
        words = self.search.text()
        ranked = library.mixed(library.rank([t for t in self.tracks if t.source == self.source
                                             and library.matches(t, words)], self.wanted), SHOWN)
        self.licence.setText(ABOUT[self.source])
        self.shown = ranked[:SHOWN + self.extra]
        self.list.setColumnHidden(2, not any(t.bpm for t in self.shown))     # (FreePD gives no tempo)
        self.list.clear()
        for t in self.shown:
            by = f"   ({t.composer})" if t.composer else ""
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
            self.about.setText("No song here has those words." if self.search.text().strip() else "")
            self._listen_state()
            return
        bits = [html.escape(t.description, quote=False)] if t.description else []
        if t.instruments:
            bits.append(f"Instruments: {html.escape(t.instruments, quote=False)}.")
        if t.genre:
            bits.append(f"Style: {html.escape(t.genre, quote=False)}.")
        if t.advice:
            bits.append(f"From <a href='{t.licence_page}'>{t.origin}</a>. {t.advice}")
        self.about.setText(" ".join(bits))
        self._listen_state()

    # --- listening ---------------------------------------------------------------------
    def _listen(self):
        t = self._track()
        if t is None:
            return
        state = self.player.playbackState()
        if self.playing is t and self.starting:              # not heard yet, and not wanted after all
            self.starting, self.playing, self.elsewhere = False, None, []
            self.player.stop()
            self._timeline(None)
            self._listen_state()
            return
        if self.playing is t and state == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            return
        if self.playing is t and state == QMediaPlayer.PlaybackState.PausedState:
            if self.ended:
                self._go_to(0)
            self.player.play()
            return
        self.starting = False
        self.player.stop()
        self.playing = t
        self._timeline(t)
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
        self.playing = None
        self._timeline(None)
        self._listen_state()
        self.about.setText(f"Couldn't play it: {self.player.errorString() or 'the library could not be reached'}")

    def _listen_state(self):
        on = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if on:
            self.starting = False
        mine = self.playing is not None and self.playing is self._track()
        self.listen_btn.setText("▶  Listen" if not mine else "Starting…" if self.starting or on and self.fetching
                                else "❚❚  Pause" if on else "▶  Listen")

    # --- the timeline ------------------------------------------------------------------
    def _timeline(self, t: library.Track | None):
        """Shows the song being listened to, from its beginning (None: no song)."""
        self.going, self.ended, self.heard = None, False, 0
        self.fetching = False                             # the part skipped to is still on its way
        self.bar.pulled = False
        self.bar.setEnabled(False)                        # (until it can be played)
        self.bar.setRange(0, int((t.length if t else 0) * 1000))
        self.bar.setValue(0)
        self.time.setText("0:00")
        self.whole.setText(_mmss(t.length if t else 0))
        name = (t.title + (f" ({t.composer})" if t.composer else "")) if t else "Listen to a song to see it here"
        self.now.setText(self.now.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, self.now.width()))
        self.now.setToolTip(name if t else "")

    def _duration(self, ms: int):
        if self.playing is not None and ms > 0:
            self.bar.setRange(0, ms)
            self.whole.setText(_mmss(ms / 1000))

    def _position(self, ms: int):
        if self.playing is None or self.starting or self.ended:
            return
        self.bar.setEnabled(self.player.isSeekable())
        if self.going is not None:              # the player still tells the old place for a moment
            to, since = self.going
            if abs(ms - to) > 1500 and time.monotonic() - since < 4:
                return
            self.going = None
        elif ms < 1000 and self.heard > self.bar.maximum() - 2000 or ms >= self.bar.maximum() - 150:
            self.ended = True                   # the end (or just past it, at the beginning again)
            self.time.setText(self.whole.text())
            self.bar.setValue(self.bar.maximum())
            QTimer.singleShot(0, lambda: self.ended and self.player.pause())   # (not from inside Qt's own signal)
            return
        if self.fetching and ms != self.heard:
            self.fetching = False
            self._listen_state()
        self.heard = ms
        if not self.bar.pulled:
            self.bar.setValue(ms)
            self.time.setText(_mmss(ms / 1000))

    def _go_to(self, ms: int):
        """Another part of the song: it plays on from there (or waits there, when it was paused)."""
        if self.playing is None:
            return
        ms = max(0, min(ms, self.bar.maximum() - 500))    # (at the very end there is nothing to hear)
        self.going = (ms, time.monotonic())
        self.heard = ms
        again, self.ended = self.ended, False
        self.bar.setValue(ms)
        self.time.setText(_mmss(ms / 1000))
        self.player.setPosition(ms)
        if again:
            self.player.play()                            # it had played to its end
        self.fetching = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self._listen_state()

    def _use(self):
        self.chosen = self._track()
        if self.chosen is not None:
            self.accept()

    def done(self, r):
        self.player.stop()
        super().done(r)
