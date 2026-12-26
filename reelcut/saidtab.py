"""The Speech tab: what is said, line by line with its times, in the whole video or in one clip."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QProgressBar,
                               QPushButton, QRadioButton, QVBoxLayout, QWidget)

from . import words
from .widgets import mmss

DIM = "color:#9aa0a8;"


class SaidTab(QWidget):
    turned = Signal(bool)           # the tick at the top
    showing = Signal()              # the video or the clip was chosen
    chosen = Signal(object)         # a line was clicked (words.Row)
    correct = Signal(object)        # ... and is to be corrected

    def __init__(self, on: bool):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.on = QCheckBox("Show what is said, as text")
        self.on.setToolTip("An AI on this PC writes down what is said in the clips. It knows 25 European languages and "
                           "hears by itself which one is spoken. Nothing is sent anywhere.")
        self.on.setChecked(on)
        self.on.toggled.connect(self.turned)
        lay.addWidget(self.on)
        self.note = QLabel("")
        self.note.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)      # (it has the whole tab at first)
        self.note.setWordWrap(True)
        self.note.setStyleSheet(DIM)
        lay.addWidget(self.note)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.bar.hide()
        lay.addWidget(self.bar)

        self.body = QWidget()
        inner = QVBoxLayout(self.body)
        inner.setContentsMargins(0, 4, 0, 0)
        row = QHBoxLayout()
        self.which = QButtonGroup(self)
        self.in_video, self.in_clip = QRadioButton("In the video"), QRadioButton("In the whole clip")
        self.in_video.setToolTip("What is heard in the video as it is now, with the times in the video")
        self.in_clip.setToolTip("Everything said in the clip of the shot you clicked, also what isn't in the video")
        for i, b in enumerate((self.in_video, self.in_clip)):
            self.which.addButton(b, i)
            row.addWidget(b)
        row.addStretch(1)
        self.in_video.setChecked(True)
        self.which.idToggled.connect(lambda _, on: on and self.showing.emit())
        inner.addLayout(row)
        self.where = QLabel("")
        self.where.setWordWrap(True)
        self.where.setStyleSheet(DIM)
        inner.addWidget(self.where)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.setMinimumHeight(120)
        self.list.setStyleSheet("QListWidget { font-size:14px; } QListWidget::item { padding:4px 2px; }")
        self.list.itemClicked.connect(lambda item: self.chosen.emit(item.data(Qt.ItemDataRole.UserRole)))
        self.list.currentItemChanged.connect(lambda *_: self.fix.setEnabled(self.list.currentItem() is not None))
        inner.addWidget(self.list, 1)
        row = QHBoxLayout()
        hint = QLabel("Click a line to hear it.")
        hint.setStyleSheet(DIM)
        row.addWidget(hint, 1)
        self.fix = QPushButton("Correct the text…")
        self.fix.setToolTip("Put right what the AI misheard. Your correction is kept for this clip.")
        self.fix.setEnabled(False)
        self.fix.clicked.connect(lambda: self.correct.emit(self.list.currentItem().data(Qt.ItemDataRole.UserRole)))
        row.addWidget(self.fix)
        inner.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Subtitles:"))
        self.as_file, self.in_picture = QCheckBox("As a file"), QCheckBox("In the picture")
        self.as_file.setToolTip("“Make the video” also saves the text as a small .srt file next to the video. Add it to the "
                                "video on YouTube, and viewers can turn the subtitles on and off.")
        self.in_picture.setToolTip("The text becomes part of the video itself: everybody sees it, and it can't be turned "
                                   "off. The Preview shows it too.")
        for b in (self.as_file, self.in_picture):
            row.addWidget(b)
        row.addStretch(1)
        inner.addLayout(row)
        lay.addWidget(self.body, 1)
        self.rows: list[words.Row] = []
        self.silent: list[bool] = []
        self.body.setVisible(on)

    def minimumSizeHint(self) -> QSize:             # (the list scrolls by itself)
        return QSize(0, 200)

    def set_state(self, note: str, done: float | None):
        """The line under the tick, and how far the work has come (None: nothing is being done)."""
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self.bar.setVisible(done is not None)
        self.bar.setValue(int(1000 * (done or 0)))

    def set_rows(self, rows: list[words.Row], where: str, silent: list[bool] | None = None):
        """`silent`: for each of them, whether its shot is silent in the video."""
        silent = silent or [False] * len(rows)
        self.where.setText(where)
        self.where.setVisible(bool(where))
        same = len(rows) == len(self.rows) and all(
            (a.at, a.text, a.key, a.n, a.shot is None) == (b.at, b.text, b.key, b.n, b.shot is None)
            for a, b in zip(rows, self.rows)) and silent == self.silent
        self.rows, self.silent = rows, silent
        if same:                                    # (only the shots behind them may be new)
            for i, r in enumerate(rows):
                self.list.item(i).setData(Qt.ItemDataRole.UserRole, r)
            return
        at = self.list.verticalScrollBar().value()
        now = self.list.currentRow()
        self.list.clear()
        clip = self.in_clip.isChecked()
        for r, quiet in zip(rows, silent):
            item = QListWidgetItem(f"{mmss(r.at)}   {r.text}")
            item.setData(Qt.ItemDataRole.UserRole, r)
            if clip and r.shot is None:
                item.setForeground(QColor("#9aa0a8"))
                item.setToolTip("Not in the video")
            else:
                item.setToolTip(f"Shot {r.n}" + (", which is silent in the video" if quiet else "") +
                                ("  ·  corrected by you" if r.line.fixed else ""))
                if quiet:
                    item.setForeground(QColor("#9aa0a8"))
            self.list.addItem(item)
        if 0 <= now < len(rows):
            self.list.setCurrentRow(now)
        self.list.verticalScrollBar().setValue(at)
        self.fix.setEnabled(self.list.currentItem() is not None)

    def mark(self, key: str, line: words.Line | None, n: int = 0):
        """The line being heard now (of shot `n`, when the video plays)."""
        if line is None:
            return
        for i, r in enumerate(self.rows):
            if r.key == key and r.line is line and (not n or self.in_clip.isChecked() or r.n == n):
                if self.list.currentRow() != i:
                    self.list.setCurrentRow(i)
                    self.list.scrollToItem(self.list.item(i))
                return
