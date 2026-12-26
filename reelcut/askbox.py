"""A question with a few big answers, each with a line about what it does."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

WIDTH = 560


class Answer(QPushButton):
    """One answer: a button as wide as the box, with what it is called and, smaller, what happens then."""

    def __init__(self, label: str, note: str):
        super().__init__()
        self.setObjectName("answer")
        self.setAccessibleName(label)
        self.setAccessibleDescription(note)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 11, 16, 12)
        lay.setSpacing(3)
        self.top, self.note = QLabel(label), QLabel(note)
        self.top.setStyleSheet("font-size:15px; font-weight:bold; background:none;")
        self.note.setStyleSheet("color:#b9bdc4; background:none;")
        self.note.setWordWrap(True)
        for lab in (self.top, self.note):
            lab.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            lay.addWidget(lab)

    def sizeHint(self) -> QSize:                # (a button would only make room for its own text)
        return QSize(WIDTH, self.layout().heightForWidth(WIDTH))


class AskBox(QDialog):
    """`answers`: (key, what it is called, what it does), the first one for Enter. `answer` is the key of the one that was
    pressed, or "" (Cancel, Esc)."""

    def __init__(self, parent, title: str, text: str, answers: list[tuple[str, str, str]]):
        super().__init__(parent)
        self.setWindowTitle("Reelcut")
        self.answer = ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(10)
        head, what = QLabel(title), QLabel(text)
        head.setStyleSheet("font-size:18px; font-weight:bold;")
        for lab in (head, what):
            lab.setWordWrap(True)
            lab.setFixedWidth(WIDTH)
            lay.addWidget(lab)
        lay.addSpacing(4)
        self.buttons: dict[str, QPushButton] = {}
        for key, label, note in answers:
            b = Answer(label, note)
            b.setFixedSize(b.sizeHint())
            b.setDefault(not self.buttons)
            b.setAutoDefault(True)
            b.clicked.connect(lambda _, key=key: self._chosen(key))
            lay.addWidget(b)
            self.buttons[key] = b
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        lay.addLayout(row)
        self.buttons[""] = cancel

    def _chosen(self, key: str):
        self.answer = key
        self.accept()

    def ask(self) -> str:
        self.exec()
        return self.answer
