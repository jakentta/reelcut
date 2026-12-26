"""The "Free up space" window: what Reelcut keeps on this PC, and clearing what can be made again."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from . import paths, space

DIM = "color:#9aa0a8;"


class SpaceBox(QDialog):
    """`keep`: the cache keys of the clips on the list now (theirs are never cleared here).
    `remove_model(name)` deletes an AI model (it starts the AI engine, a few seconds)."""

    def __init__(self, parent, usage: space.Usage, keep: set[str], remove_model, remove_speech=None):
        super().__init__(parent)
        self.setWindowTitle("Space Reelcut uses on this PC")
        self.setMinimumWidth(640)
        self.usage, self.keep, self.remove_model, self.remove_speech = usage, keep, remove_model, remove_speech
        self.freed = 0
        lay = QVBoxLayout(self)
        self.total = QLabel()
        self.total.setStyleSheet("font-size:15px;")
        lay.addWidget(self.total)
        row = QHBoxLayout()
        where = QLabel(f"Everything is in {usage.folder}, never next to your clips.")
        where.setStyleSheet(DIM)
        where.setWordWrap(True)
        row.addWidget(where, 1)
        open_btn = QPushButton("Open the folder")
        open_btn.clicked.connect(lambda: os.startfile(str(usage.folder)))   # noqa: S606 (Reelcut's own folder)
        row.addWidget(open_btn)
        lay.addLayout(row)

        # Clips
        lay.addSpacing(8)
        self.clips_title = QLabel()
        lay.addWidget(self.clips_title)
        row = QHBoxLayout()
        self.clips_line = QLabel()
        row.addWidget(self.clips_line, 1)
        self.clear_btn = QPushButton("Clear them for the clips not on the list")
        self.clear_btn.clicked.connect(self._clear)
        row.addWidget(self.clear_btn)
        lay.addLayout(row)
        note = QLabel(f"They are made again if a clip is used again: the stills in a few seconds, the preview "
                      f"copy in the background (about 20 seconds for 2 minutes of 4K). The AI's answers and the measurements are always kept, so the AI "
                      f"never has to look at a clip again. Clips not used for {space.UNUSED_DAYS // 30} months "
                      f"are cleared by themselves.")
        note.setWordWrap(True)
        note.setStyleSheet(DIM)
        lay.addWidget(note)

        # AI models
        lay.addSpacing(8)
        lay.addWidget(QLabel("<b>AI models</b>"))
        self.model_grid = QGridLayout()
        self.model_grid.setColumnStretch(0, 1)
        self.model_rows: dict[str, tuple[QLabel, QPushButton | None]] = {}
        for i, m in enumerate(usage.models):
            state = {True: "used on this PC", False: "not used on this PC", None: ""}[m.used]
            label = QLabel(f"{m.name}  ·  {space.size_text(m.size)}" + (f"  ·  {state}" if state else ""))
            self.model_grid.addWidget(label, i, 0)
            btn = None
            if m.used is False:
                btn = QPushButton("Remove")
                btn.clicked.connect(lambda _, m=m: self._remove(m))
                self.model_grid.addWidget(btn, i, 1)
            self.model_rows[m.name] = (label, btn)
        if not usage.models:
            self.model_grid.addWidget(QLabel("None yet: the AI model is downloaded the first time it's needed."), 0, 0)
        lay.addLayout(self.model_grid)
        if any(m.used is False for m in usage.models):
            hint = QLabel("A model this PC doesn't use was tried and found too big for its graphics card. "
                          "If it were ever needed, Reelcut would download it again.")
            hint.setWordWrap(True)
            hint.setStyleSheet(DIM)
            lay.addWidget(hint)

        self.speech_line = self.speech_btn = None
        if usage.speech:
            row = QHBoxLayout()
            self.speech_line = QLabel(f"The speech AI, which writes down what is said  ·  {space.size_text(usage.speech)}")
            row.addWidget(self.speech_line, 1)
            self.speech_btn = QPushButton("Remove")
            self.speech_btn.setToolTip("Turns the text off. What was written down so far is kept.")
            self.speech_btn.clicked.connect(self._remove_speech)
            row.addWidget(self.speech_btn)
            lay.addLayout(row)

        # Music
        lay.addSpacing(8)
        music = QLabel(f"<b>Downloaded music</b>  ·  {space.size_text(usage.music)}<br>"
                       f"<span style='{DIM}'>Songs from the free music libraries, kept so a video can be made "
                       f"again with them.</span>")
        music.setWordWrap(True)
        lay.addWidget(music)

        row = QHBoxLayout()
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addSpacing(6)
        lay.addLayout(row)
        self._show()

    def showEvent(self, event):
        super().showEvent(event)
        self.setMinimumHeight(self.layout().totalHeightForWidth(self.minimumWidth()))       # (lower, its texts would be cut off)

    def _clearable(self) -> list[space.ClipCache]:
        return [c for c in self.usage.clips if not space.is_kept(c.key, self.keep) and c.big > 0]

    def _show(self):
        u = self.usage
        self.total.setText(f"<b>Reelcut uses {space.size_text(u.total)} on this PC</b>")
        self.clips_title.setText(f"<b>Clips Reelcut has seen</b>  ·  {len(u.clips)}")
        clearable = self._clearable()
        line = (f"Preview copies and stills: {space.size_text(u.big)}  ·  the AI's answers: "
                f"{space.size_text(u.small)}")
        if self.freed:
            line += f"<br><span style='color:#7fc8a9'>Cleared {space.size_text(self.freed)}.</span>"
        self.clips_line.setText(line)
        self.clear_btn.setEnabled(bool(clearable))
        self.clear_btn.setToolTip(f"{len(clearable)} clips, {space.size_text(sum(c.big for c in clearable))}"
                                  if clearable else "Nothing to clear: only the clips on the list have any")

    def _clear(self):
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.freed += space.free(keep=self.keep, unused_days=None)
            self.usage.clips = space.clip_caches()
        finally:
            QGuiApplication.restoreOverrideCursor()
        self._show()

    def _remove_speech(self):
        size = space.size_text(self.usage.speech)
        if QMessageBox.question(self, "Remove the speech AI", f"Remove the speech AI ({size})?\n\nWhat was written down so "
                                f"far is kept. If you turn the text on again, it is downloaded again."
                                ) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.remove_speech()
        except OSError as ex:
            QMessageBox.warning(self, "Reelcut", f"The speech AI couldn't be removed: {ex}")
            return
        self.usage.speech = 0
        self.speech_line.setText(f"The speech AI  ·  removed ({size} freed)")
        self.speech_btn.hide()
        self._show()

    def _remove(self, m: space.Model):
        sure = QMessageBox.question(
            self, "Remove the AI model",
            f"Remove the AI model {m.name} ({space.size_text(m.size)})?\n\nReelcut doesn't use it on this PC. "
            f"If it were ever needed, it would be downloaded again.")
        if sure != QMessageBox.StandardButton.Yes:
            return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.remove_model(m.name)
        except Exception as ex:                 # the AI engine couldn't start, or refused
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Reelcut", f"The model couldn't be removed: {ex}")
            return
        QGuiApplication.restoreOverrideCursor()
        self.usage.models = [x for x in self.usage.models if x.name != m.name]
        label, btn = self.model_rows[m.name]
        label.setText(f"{m.name}  ·  removed ({space.size_text(m.size)} freed)")
        if btn is not None:
            btn.hide()
        self._show()


def kept_keys(clips: list[Path]) -> set[str]:
    """The cache keys of these clips (the ones on the list), for those that still exist."""
    out, there = set(), paths.There()
    for p in clips:
        try:
            if there(p):
                out.add(space.key_of(p))
        except OSError:
            pass
    return out
