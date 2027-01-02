"""The parts of the window that Qt does not have ready-made: the shot strip, the timeline with the
song's waveform, the bar for nudging a shot's start and end, and the video player."""
from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Qt's player reads the small copies on the processor. On the graphics card it sets up a decoder for every file it
# opens, and the window stood still for a fifth of a second at each click on a shot. (Measured for a 960 x 540 copy: the
# first picture after 7 ms instead of 40, the window held up for 3 ms instead of 200, the same pictures to the last
# bit, and 5 % of one core while it plays.) It must be set before the player is loaded.
os.environ.setdefault("QT_FFMPEG_DECODING_HW_DEVICE_TYPES", ",")

import numpy as np
from PySide6.QtCore import (QEvent, QItemSelectionModel, QLocale, QObject, QPointF, QRect, QRectF, QSize, QSizeF, Qt, QTimer,
                            QUrl, Signal)
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap,
                           QPolygonF, QTransform)
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QGraphicsVideoItem
from PySide6.QtWidgets import (QAbstractItemView, QAbstractScrollArea, QAbstractSlider, QAbstractSpinBox,
                               QApplication, QComboBox, QDoubleSpinBox, QFrame, QGraphicsItem, QGraphicsPixmapItem, QGraphicsRectItem,
                               QGraphicsScene,
                               QGraphicsView, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QListView, QListWidget, QListWidgetItem, QPushButton,
                               QScrollArea, QScrollBar, QSizePolicy, QSlider, QSplitter, QStackedWidget, QStyle, QStyledItemDelegate,
                               QStyleOptionSlider, QTimeEdit, QToolButton, QToolTip, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import music
from . import speed as speedmod
from .edit import GAP, EditShot

ACCENT = QColor("#f2c12e")        # canola yellow
DIM = QColor("#8a8f98")
PANEL = QColor("#26282c")
PANEL_2 = QColor("#30333a")


def mmss(t: float, tenths: bool = False) -> str:
    t = max(0.0, t)
    if tenths:
        t = round(t, 1)                 # (first, or 59.96 would be "0:60.0")
        return f"{int(t // 60)}:{t % 60:04.1f}"
    t = round(t)
    return f"{int(t // 60)}:{int(t % 60):02d}"


def short_name(clip) -> str:
    m = re.search(r"_(\d{4})(?:_|$)", clip.path.stem)
    return m.group(1) if m else clip.path.stem[:14]


_pixmaps: dict[Path, QPixmap] = {}


class Slider(QSlider):
    """A slider for a setting. A double click on it, or on its name, puts it back (as in Lightroom). With the mouse it
    catches at its `home`, the place where it changes nothing: one with more steps than points on the screen could
    often not be put there at all."""
    put_back = Signal()             # double-clicked (for one that goes back to something else than its home)
    CATCHES = 2                     # points to either side of it

    def __init__(self, home: int | None = 0, goes_home: bool = True, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.home, self.goes_home = home, goes_home

    def named(self, name: QWidget) -> None:
        """`name`: what is written beside it. A double click there counts too."""
        name.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._back()
            return True
        return super().eventFilter(obj, event)

    def setToolTip(self, text: str):
        super().setToolTip(f"{text}\nDouble-click to put it back.")

    def _back(self):
        if self.goes_home and self.home is not None:
            self.setValue(self.home)
        self.put_back.emit()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._back()

    def _x(self, value: int) -> int:
        """How far along the groove a value is, in points."""
        o = QStyleOptionSlider()
        self.initStyleOption(o)
        groove, handle = (self.style().subControlRect(QStyle.ComplexControl.CC_Slider, o, part, self).width()
                          for part in (QStyle.SubControl.SC_SliderGroove, QStyle.SubControl.SC_SliderHandle))
        return QStyle.sliderPositionFromValue(self.minimum(), self.maximum(), value, groove - handle)

    def mouseMoveEvent(self, e):
        was = self.value()
        heard = self.blockSignals(True)
        super().mouseMoveEvent(e)
        if self.isSliderDown() and self.home is not None and abs(self._x(self.value()) - self._x(self.home)) <= self.CATCHES:
            self.setSliderPosition(self.home)
        self.blockSignals(heard)
        if self.value() != was:
            self.valueChanged.emit(self.value())


class ClickSlider(QSlider):
    """A slider that goes straight to where it is clicked, and can be dragged on from there. (Qt's own takes one
    step that way. Under the picture a step is a hundredth of a second, so a click did nothing one could see.)"""

    def value_at(self, x: float) -> int:
        o = QStyleOptionSlider()
        self.initStyleOption(o)
        groove, handle = (self.style().subControlRect(QStyle.ComplexControl.CC_Slider, o, part, self)
                          for part in (QStyle.SubControl.SC_SliderGroove, QStyle.SubControl.SC_SliderHandle))
        return QStyle.sliderValueFromPosition(self.minimum(), self.maximum(),
                                              int(x - groove.x() - handle.width() / 2), groove.width() - handle.width())

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(True)
            self.setSliderPosition(self.value_at(e.position().x()))

    def mouseMoveEvent(self, e):
        if self.isSliderDown():
            self.setSliderPosition(self.value_at(e.position().x()))

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)


class LengthBox(QTimeEdit):
    """A length in minutes and seconds. Cutting the video to a new length takes a moment, so it is not
    done at every key: `ready` comes once the length is typed (Enter, or a click somewhere else), and
    with the arrows once they have stopped."""
    ready = Signal()
    typing = Signal()       # a length is being typed
    left = Signal()         # ... and came out as it was

    def __init__(self):
        super().__init__()
        self.setKeyboardTracking(False)
        self._typed = self._due = False
        self._used = self.time()                  # the length the video has now
        self._soon = QTimer(self, singleShot=True, interval=400)
        self._soon.timeout.connect(self._use)
        self.timeChanged.connect(self._changed)
        self.editingFinished.connect(self._use)
        self.lineEdit().textEdited.connect(self._key)

    @property
    def settled(self) -> bool:
        return not self._due

    def setTime(self, t):
        super().setTime(t)
        if self.signalsBlocked():                 # set by the program itself, to show what is in use
            self._used = self.time()

    def _key(self, _text):
        self._typed = True
        self._soon.stop()
        self.typing.emit()

    def _changed(self, _time):
        self._due = True
        if not self._typed:           # (while typing, Qt also tells of it when going from minutes to seconds)
            self._soon.start()

    def stepBy(self, steps):
        super().stepBy(steps)
        if self._typed or self._due:
            self._typed = False
            self._soon.start()

    def drop_typing(self) -> bool:
        """Undo in the middle of typing: the length is as it was. (False when none is being typed; one that
        the arrows have just set is used at once.)"""
        if not self._typed:
            self._use()
            return False
        self._soon.stop()
        self._typed = self._due = False
        self.blockSignals(True)
        self.setTime(self._used)
        self.blockSignals(False)
        self.setSelectedSection(self.currentSection())       # (ready for typing another one)
        self.left.emit()
        return True

    def _use(self):
        self._soon.stop()
        due, typed = self._due and self.time() != self._used, self._typed
        self._due = self._typed = False
        self._used = self.time()
        if due:
            self.ready.emit()
        elif typed:
            self.left.emit()


class UndoKeys(QObject):
    """Text and number boxes keep Ctrl+Z to themselves, for the typing in them. Next to controls of every other
    kind that would take back something else than what was changed last, so here the boxes let go of it."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.ShortcutOverride and (event.matches(QKeySequence.StandardKey.Undo)
                                                             or event.matches(QKeySequence.StandardKey.Redo)):
            event.ignore()
            return True
        return False


class NumberBox(QDoubleSpinBox):
    """A number with decimals, typed with a point or a comma, whichever Windows itself uses."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLocale(QLocale.c())             # (it shows a point, as the rest of Reelcut does)

    def validate(self, text, pos):
        return super().validate(text.replace(",", "."), pos)

    def valueFromText(self, text):
        return super().valueFromText(text.replace(",", "."))

    def typing(self) -> bool:
        """A number is being typed in it, and isn't taken yet."""
        return self.hasFocus() and self.text() != f"{self.prefix()}{self.textFromValue(self.value())}{self.suffix()}"


class WheelGuard(QObject):
    """Turning the mouse wheel over a choice box, a number box or a slider in a scrolling column
    scrolls the column, instead of quietly changing the choice the pointer happens to pass over.
    (Otherwise scrolling down the options turned "Wide" into "Square" and the clips' sound into
    "None" without anyone noticing.) Installed once, on the whole application."""

    def eventFilter(self, obj, event):
        if event.type() != QEvent.Type.Wheel or not isinstance(obj, QWidget):
            return False
        # From what the pointer is over (a box, or a part of one such as a number box's text) up
        # to the scrolling area around it.
        guarded, area = False, obj
        while area is not None and not isinstance(area, QAbstractScrollArea):
            if isinstance(area, QScrollBar):
                return False
            if isinstance(area, (QComboBox, QAbstractSpinBox, QAbstractSlider)):
                guarded = True
            if area.isWindow():
                return False    # not in a scrolling column: the wheel works as usual
            area = area.parentWidget()
        if not guarded or area is None:
            return False
        if isinstance(area, Under) and not area.verticalScrollBar().maximum():
            return False            # (all of it shows: nothing to scroll)
        bar = (area.verticalScrollBar() if area.verticalScrollBar().maximum() > 0 or
               not area.horizontalScrollBar().maximum() > 0 else area.horizontalScrollBar())
        QApplication.sendEvent(bar, event)
        return True


def guard_wheel(app: QApplication):
    if not hasattr(app, "_wheel_guard"):
        app._wheel_guard = WheelGuard(app)
        app.installEventFilter(app._wheel_guard)


def thumb(path: Path, w: int, h: int) -> QPixmap:
    key = (path, w, h)
    if key not in _pixmaps:
        pm = QPixmap(str(path))
        _pixmaps[key] = pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                  Qt.TransformationMode.SmoothTransformation) if not pm.isNull() else pm
    return _pixmaps[key]


# --- the clips to look at -------------------------------------------------------------------------
def picture_text(clip) -> str:
    w, h = max(clip.width, clip.height), min(clip.width, clip.height)
    size = "4K" if (w, h) == (3840, 2160) else "2.7K" if w == 2688 else f"{h}p" if w * 9 == h * 16 else \
        f"{clip.width}×{clip.height}"
    if clip.height > clip.width:
        size += " upright"
    hdr = {"hlg": "  ·  HDR (HLG)", "pq": "  ·  HDR (PQ)"}.get(clip.colour, "")
    if clip.log:
        hdr = f"  ·  {clip.log}" + (", converted" if clip.conversion else "")
    return f"{size} {clip.fps:.0f} fps{hdr}"


class ClipList(QTreeWidget):
    """The clips Reelcut will look at. Empty, it invites you to drop clips or folders on it."""
    removed = Signal(list)          # paths (str) taken off the list with the Delete key

    def __init__(self, parent=None):
        super().__init__(parent)
        self.highlight = False
        self.setColumnCount(5)
        self.setHeaderLabels(["Clip", "Filmed", "Length", "Picture", "AI"])
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setMinimumHeight(self.sizeHint().height())
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for i in range(1, 5):
            self.header().setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)

    def sizeHint(self):
        return QSize(600, 90)       # (a few of the clips; it takes all the room there is)

    def set_clips(self, clips, seen: dict[str, bool]):
        """The clips on the list. It stays where it was scrolled to, and the chosen ones stay chosen; when they are
        gone, the one that came after them is, so several can be taken off one after the other."""
        was, chosen = self.paths(), set(self.selected_paths())
        bar = self.verticalScrollBar()
        before, top = bar.value(), self.itemAt(1, 1)
        top = top.data(0, Qt.ItemDataRole.UserRole) if top is not None and before else None
        self.clear()
        for c in clips:
            done = seen.get(str(c.path))
            it = QTreeWidgetItem([c.name, c.recorded.strftime("%d %b %Y  %H:%M"), mmss(c.duration),
                                  picture_text(c), "seen before" if done else "new"])
            it.setToolTip(0, str(c.path))
            it.setData(0, Qt.ItemDataRole.UserRole, str(c.path))
            it.setForeground(4, QColor("#7fb77e") if done else DIM)
            for col in (1, 2):
                it.setTextAlignment(col, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.addTopLevelItem(it)
        there = {it.data(0, Qt.ItemDataRole.UserRole): it for it in self._items()}
        keep = [p for p in was if p in chosen and p in there]
        if chosen and not keep:
            i = next(i for i, p in enumerate(was) if p in chosen)
            keep = [p for p in was[i:] if p in there][:1] or [p for p in was[:i] if p in there][-1:]
        if keep:
            self.setCurrentItem(there[keep[0]], 0, QItemSelectionModel.SelectionFlag.NoUpdate)
        for p in keep:
            there[p].setSelected(True)
        self.doItemsLayout()                    # (at once: until then the list can't be scrolled as far as it is long)
        if top in there:
            self.scrollToItem(there[top], QAbstractItemView.ScrollHint.PositionAtTop)
        else:
            bar.setValue(before)
        if keep and not chosen.intersection(there):
            self.scrollToItem(there[keep[0]])
        self.viewport().update()

    def _items(self) -> list[QTreeWidgetItem]:
        return [self.topLevelItem(i) for i in range(self.topLevelItemCount())]

    def paths(self) -> list[str]:
        return [it.data(0, Qt.ItemDataRole.UserRole) for it in self._items()]

    def selected_paths(self) -> list[str]:
        return [it.data(0, Qt.ItemDataRole.UserRole) for it in self.selectedItems()]

    def set_highlight(self, on: bool):
        self.highlight = on
        self.viewport().update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.selectedItems():
            self.removed.emit(self.selected_paths())
            return
        super().keyPressEvent(e)

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.topLevelItemCount() and not self.highlight:
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.viewport().rect()).adjusted(12, 12, -12, -12)
        if self.topLevelItemCount():
            p.setPen(QPen(ACCENT, 2, Qt.PenStyle.DashLine))
            p.setBrush(QColor(242, 193, 46, 25))
            p.drawRoundedRect(r, 10, 10)
            return
        p.setPen(QPen(ACCENT if self.highlight else QColor("#4a4d52"), 2, Qt.PenStyle.DashLine))
        p.setBrush(QColor(242, 193, 46, 25) if self.highlight else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, 10, 10)
        f = p.font()
        f.setPixelSize(21)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("#e6e6e6"))
        p.drawText(r.adjusted(0, -16, 0, -16), Qt.AlignmentFlag.AlignCenter, "Drop clips or folders here")
        p.setFont(self.font())
        p.setPen(DIM)
        p.drawText(r.adjusted(0, 16, 0, 16), Qt.AlignmentFlag.AlignCenter,
                   "Only the clips you put here are looked at. Or use Add clips… or Add a folder… below.")


# --- the shot strip -----------------------------------------------------------------------------
THUMB_W, THUMB_H = 192, 108
TILE_W, TILE_H = THUMB_W + 16, THUMB_H + 92


def speaker(p: QPainter, r: QRectF, colour: QColor, loud: float) -> None:
    """A loudspeaker that fills `r` (16 wide, 14 high): with two waves, with one when it is turned down, or crossed out
    when nothing is heard."""
    p.save()
    p.translate(r.topLeft())
    p.scale(r.width() / 16, r.height() / 14)
    body = QPainterPath(QPointF(0.5, 4.6))
    for x, y in ((3.6, 4.6), (7.6, 1.2), (7.6, 12.8), (3.6, 9.4), (0.5, 9.4)):
        body.lineTo(x, y)
    body.closeSubpath()
    p.fillPath(body, colour)
    p.setPen(QPen(colour, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    if loud <= 0:
        p.drawLine(QPointF(10.4, 4.8), QPointF(14.8, 9.2))
        p.drawLine(QPointF(14.8, 4.8), QPointF(10.4, 9.2))
    else:
        p.drawArc(QRectF(6.6, 4.2, 4.8, 5.6), -55 * 16, 110 * 16)
        if loud >= 1:
            p.drawArc(QRectF(5.0, 1.4, 10.0, 11.2), -55 * 16, 110 * 16)
    p.restore()


class ShotDelegate(QStyledItemDelegate):
    speed = Signal(object)          # the mark with its speed was clicked
    sound = Signal(object)          # ... the one with its sound

    def __init__(self, strip: "ShotStrip"):
        super().__init__(strip)
        self.strip = strip

    def sizeHint(self, option, index):
        return QSize(TILE_W, TILE_H)

    @staticmethod
    def check_rect(r) -> QRectF:
        return QRectF(r.x() + 14, r.y() + 14, 24, 24)

    @classmethod
    def on_check(cls, tile, pos) -> bool:
        """Whether `pos` is on the tick box (or just beside it) of the shot shown at `tile`."""
        return cls.check_rect(tile.adjusted(3, 3, -3, -3)).adjusted(-4, -4, 4, 4).contains(QPointF(pos))

    @classmethod
    def speed_rect(cls, r, font, shot) -> tuple[QRectF, str]:
        """Where a shot's speed stands on its picture (left of the length), and what it says."""
        mark = speedmod.badge(shot.speed) or "1×"
        w = QFontMetrics(font).horizontalAdvance(mark) + 12
        return QRectF(r.x() + 5 + THUMB_W - 52 - w - 4, r.y() + 5 + THUMB_H - 24, w, 19), mark

    def sound_rect(self, r, font, shot) -> tuple[QRectF, str] | None:
        """Where the loudspeaker is on a shot's picture (left of its number), and what stands beside it. None for a
        shot without one."""
        loud, by_hand = self.strip.sounds.get(id(shot), (None, False))
        if loud is None:
            return None
        text = f"{loud:.0%}".replace("%", " %") if by_hand and loud not in (0, 1) else ""
        w = 26 + (QFontMetrics(font).horizontalAdvance(text) + 6 if text else 0)
        return QRectF(r.x() + 5 + THUMB_W - 34 - 6 - w, r.y() + 5 + 8, w, 22), text

    def paint(self, p: QPainter, option, index):
        shot: EditShot = index.data(Qt.ItemDataRole.UserRole)
        if shot is None:
            return
        r = option.rect.adjusted(3, 3, -3, -3)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        p.setPen(QPen(ACCENT, 2) if selected else Qt.PenStyle.NoPen)
        p.setBrush(PANEL_2 if (hover or selected) else PANEL)
        p.drawRoundedRect(QRectF(r), 8, 8)

        tr = QRectF(r.x() + 5, r.y() + 5, THUMB_W, THUMB_H)
        path = QPainterPath()
        path.addRoundedRect(tr, 6, 6)
        p.setClipPath(path)
        p.setOpacity(1.0 if shot.enabled else 0.35)
        pm = thumb(shot.still, THUMB_W, THUMB_H)
        if not pm.isNull():
            p.drawPixmap(tr.toRect(), pm, QRectF((pm.width() - THUMB_W) / 2, (pm.height() - THUMB_H) / 2,
                                                  THUMB_W, THUMB_H).toRect())
        p.setOpacity(1.0)
        # Where one is in the video: how much of this shot has been played, along the foot of its picture
        if self.strip.place is not None and self.strip.place[0] is shot:
            foot = QRectF(tr.x(), tr.bottom() - 4, tr.width(), 4)
            p.fillRect(foot, QColor(0, 0, 0, 160))
            p.fillRect(QRectF(foot.topLeft(), QSizeF(self.strip.place[1], 4)), ACCENT)
        p.setClipping(False)

        # Tick box
        cr = self.check_rect(r)
        p.setPen(QPen(QColor("#111"), 1.5))
        p.setBrush(ACCENT if shot.enabled else QColor(20, 20, 20, 170))
        p.drawRoundedRect(cr, 5, 5)
        if shot.enabled:
            p.setPen(QPen(QColor("#111"), 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawPolyline([QPointF(cr.x() + 6, cr.y() + 12.5), QPointF(cr.x() + 10.5, cr.y() + 17),
                            QPointF(cr.x() + 18.5, cr.y() + 7.5)])

        # Shot number in the video
        number = self.strip.numbers.get(id(shot))
        if number:
            nr = QRectF(tr.right() - 34, tr.y() + 8, 28, 22)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(nr, 11, 11)
            p.setPen(QColor("white"))
            f = p.font()
            f.setBold(True)
            p.setFont(f)
            p.drawText(nr, Qt.AlignmentFlag.AlignCenter, str(number))
        # Whether its own sound is heard: click it to change that
        mark = self.sound_rect(r, option.font, shot)
        if mark is not None:
            sr, text = mark
            loud, by_hand = self.strip.sounds[id(shot)]
            colour = ACCENT if by_hand else QColor("#b8bcc4")
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(sr, 5, 5)
            speaker(p, QRectF(sr.x() + 5, sr.y() + 4, 16, 14), colour, loud)
            p.setFont(option.font)
            p.setPen(colour)
            p.drawText(sr.adjusted(26, 0, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        # It came in with the clips added last
        if self.strip.fresh and shot.clip.key in self.strip.fresh:
            f = QFont(option.font)
            f.setBold(True)
            p.setFont(f)
            box = QRectF(cr.right() + 6, cr.y() + 2, QFontMetrics(f).horizontalAdvance("New") + 14, 20)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#7fc8a9"))
            p.drawRoundedRect(box, 5, 5)
            p.setPen(QColor("#111"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, "New")
        # Length, bottom right of the picture
        lr = QRectF(tr.right() - 52, tr.bottom() - 24, 46, 19)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRoundedRect(lr, 5, 5)
        p.setPen(QColor("white"))
        f = QFont(option.font)
        p.setFont(f)
        p.drawText(lr, Qt.AlignmentFlag.AlignCenter, f"{shot.length:.1f} s")
        # Its speed, left of the length: click it to change it
        sr, mark = self.speed_rect(r, option.font, shot)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRoundedRect(sr, 5, 5)
        p.setPen(ACCENT if mark != "1×" else QColor("#b8bcc4"))
        p.drawText(sr, Qt.AlignmentFlag.AlignCenter, mark)
        # A word about the shot (such as "Steadied"), bottom left of the picture
        badge = getattr(self.strip, "badges", {}).get(id(shot))
        if badge:
            text, good = badge
            fm = QFontMetrics(f)
            br = QRectF(tr.x() + 6, tr.bottom() - 24, fm.horizontalAdvance(text) + 14, 19)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(br, 5, 5)
            p.setPen(QColor("#7fc8a9") if good else QColor("#e0a35f"))
            p.drawText(br, Qt.AlignmentFlag.AlignCenter, text)

        # Text under the picture
        x, y, w = r.x() + 8, tr.bottom() + 6, r.width() - 16
        f = QFont(option.font)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("white") if shot.enabled else DIM)
        line1 = f"{short_name(shot.clip)}  ·  {mmss(shot.start)}"
        p.drawText(QRectF(x, y, w, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, line1)
        p.setPen(ACCENT if shot.enabled else DIM)
        p.drawText(QRectF(x, y, w, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                   f"{shot.score:.1f}")
        f.setBold(False)
        p.setFont(f)
        fm = QFontMetrics(f)
        p.setPen(QColor("#d6d6d6") if shot.enabled else DIM)
        lines = _wrap(shot.description or "(no description)", fm, w, 2)
        for i, line in enumerate(lines):
            p.drawText(QRectF(x, y + 20 + i * (fm.height()), w, fm.height()),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, line)
        tag = self.strip.tag(shot)
        if tag:
            f2 = QFont(f)
            f2.setItalic(True)
            p.setFont(f2)
            p.setPen(DIM)
            p.drawText(QRectF(x, r.bottom() - 21, w, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       QFontMetrics(f2).elidedText(tag, Qt.TextElideMode.ElideRight, int(w)))
        p.restore()

    def editorEvent(self, event, model, option, index):
        if event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            hit = next((signal for on, signal in ((self._on_speed, self.speed), (self._on_sound, self.sound))
                        if on(option, index, event.position())), None)
            self.strip.on_mark = hit is not None
            if hit is not None:
                hit.emit(index.data(Qt.ItemDataRole.UserRole))
        return super().editorEvent(event, model, option, index)

    def _on_speed(self, option, index, pos) -> bool:
        shot = index.data(Qt.ItemDataRole.UserRole)
        r, _ = self.speed_rect(option.rect.adjusted(3, 3, -3, -3), option.font, shot)
        return r.adjusted(-4, -4, 4, 4).contains(QPointF(pos))

    def _on_sound(self, option, index, pos) -> bool:
        shot = index.data(Qt.ItemDataRole.UserRole)
        mark = self.sound_rect(option.rect.adjusted(3, 3, -3, -3), option.font, shot)
        return mark is not None and mark[0].adjusted(-2, -4, 2, 4).contains(QPointF(pos))

    def helpEvent(self, event, view, option, index):
        shot = index.data(Qt.ItemDataRole.UserRole)
        if shot is not None:
            loud = self.strip.sounds.get(id(shot), (None, False))[0]
            for on, text in ((self._on_speed, "The speed of this shot. Click to change it."),
                             (self._on_sound, f"This shot's own sound {'is heard' if loud else 'is not heard'} in the video. "
                                              "Click to change that.")):
                if on(option, index, event.pos()):
                    QToolTip.showText(event.globalPos(), text, view)
                    return True
        return super().helpEvent(event, view, option, index)


def _wrap(text: str, fm: QFontMetrics, width: float, max_lines: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for wd in words:
        trial = f"{cur} {wd}".strip()
        if fm.horizontalAdvance(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = wd
            if len(lines) == max_lines:
                break
    if len(lines) < max_lines and cur:
        lines.append(cur)
    elif len(lines) == max_lines:
        rest = " ".join(words[len(" ".join(lines).split()):])
        if rest:
            lines[-1] = fm.elidedText(lines[-1] + " " + rest, Qt.TextElideMode.ElideRight, int(width))
    return lines


class ShotStrip(QListWidget):
    """The shots as a row of pictures: tick or untick them, drag them into another order, click one
    to play it and to change it. (Resting the mouse on one used to play it as well: the pictures
    are on the way to everything below them, so shots started playing that nobody asked for.)

    The row stays where it is whatever happens to the shots: it is only filled anew when other shots, or
    another order, are to be shown, and then a shot that was in view stays in its place on the screen."""
    toggled = Signal(object)        # EditShot
    reordered = Signal(list)        # EditShots in their new order
    chosen = Signal(object)         # EditShot clicked (but not on one of its marks)
    speed = Signal(object)          # EditShot whose speed is to be changed (its mark was clicked)
    sound = Signal(object)          # ... whose sound is
    menu = Signal(object)           # EditShot under the right mouse button
    stepped = Signal(object)        # EditShot come to with the arrow keys

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tick: EditShot | None = None      # the shot on whose tick box the mouse button went down
        self.on_mark = False                    # the last click was on a mark, which opens a menu
        self.numbers: dict[int, int] = {}
        self.tags: dict[int, str] = {}
        self.badges: dict[int, tuple[str, bool]] = {}
        self.sounds: dict[int, tuple[float, bool]] = {}     # how loud a shot's own sound is, and whether that was set by hand
        self.place: tuple[EditShot, int] | None = None      # see set_place
        self.fresh: set[str] = set()                        # the clips (their keys) that were added last
        self.setViewMode(QListView.ViewMode.ListMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setUniformItemSizes(True)
        self.setSpacing(2)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setMouseTracking(True)
        self.setFixedHeight(TILE_H + 26)
        self.delegate = ShotDelegate(self)
        self.delegate.speed.connect(self.speed)
        self.delegate.sound.connect(self.sound)
        self.setItemDelegate(self.delegate)
        # (What a click does can fill the row anew before it ends, so it can end on no shot.)
        self.itemClicked.connect(lambda it: it is not None and not self.on_mark
                                 and self.chosen.emit(it.data(Qt.ItemDataRole.UserRole)))

    def tag(self, shot) -> str:
        return self.tags.get(id(shot), "")

    def set_shots(self, shots: list[EditShot], numbers: dict[int, int], tags: dict[int, str], selected=None,
                  badges: dict[int, tuple[str, bool]] | None = None, sounds: dict[int, tuple[float, bool]] | None = None):
        """badges: a word shown on the picture (bottom left), and whether it is good news. sounds: see there (none for a
        shot without a loudspeaker on it)."""
        self.numbers, self.tags, self.badges, self.sounds = numbers, tags, badges or {}, sounds or {}
        old = self.shots()
        self.blockSignals(True)
        if len(old) != len(shots) or any(a is not b for a, b in zip(old, shots)):
            self._fill(shots, old, selected)
        i = next((i for i, s in enumerate(shots) if s is selected), -1)
        if i < 0:
            self.setCurrentItem(None)
            self.clearSelection()
        elif self.currentRow() != i or not self.item(i).isSelected():
            self._choose(i)
        self.blockSignals(False)
        self.viewport().update()

    def _fill(self, shots: list[EditShot], old: list[EditShot], selected):
        """Puts other shots in the row, or the same ones in another order. One that is in view before and after
        stays just where it is: the chosen one, or else the one nearest the middle."""
        bar, view = self.horizontalScrollBar(), self.viewport().rect()
        there = {id(s) for s in shots}
        at = {id(s): self.visualItemRect(self.item(i)).x() for i, s in enumerate(old)}
        seen = [s for s in old if id(s) in there and view.left() - TILE_W < at[id(s)] < view.right()]
        middle = view.center().x() - TILE_W / 2
        keep = min(seen, key=lambda s: (s is not selected, abs(at[id(s)] - middle)), default=None)
        was = bar.value()
        self.clear()
        for s in shots:
            it = QListWidgetItem()
            it.setData(Qt.ItemDataRole.UserRole, s)
            it.setSizeHint(QSize(TILE_W, TILE_H))
            it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsDragEnabled)
            self.addItem(it)
        self.doItemsLayout()                    # (at once: until then the row can't be scrolled as far as it is long)
        bar.setValue(was)
        if keep is not None:
            i = next(i for i, s in enumerate(shots) if s is keep)
            bar.setValue(bar.value() + self.visualItemRect(self.item(i)).x() - at[id(keep)])

    def shots(self) -> list[EditShot]:
        return [self.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.count())]

    def _tile(self, shot) -> QRect | None:
        i = next((i for i, s in enumerate(self.shots()) if s is shot), -1)
        return self.visualItemRect(self.item(i)) if i >= 0 else None

    def set_place(self, shot: EditShot | None, share: float = 0.0, follow: bool = False):
        """Marks where one is in the video: in this shot, this far into it (0 to 1). `follow`: the video is playing, so
        when it goes on into a shot out of view, the row comes along; but not when it had been scrolled to other shots,
        nor under the mouse, which may be about to tick one."""
        was, now = self.place, (shot, round(min(1.0, max(0.0, share)) * THUMB_W)) if shot is not None else None
        if now == was:
            return
        self.place = now
        old = self._tile(was[0]) if was is not None else None
        new = self._tile(shot) if shot is not None else None
        for r in (old, new):
            if r is not None:
                self.viewport().update(r)
        if follow and old is not None and new is not None and was[0] is not shot and not self.underMouse():
            view = self.viewport().rect()
            if view.intersects(old) and not view.contains(new.center()):
                bar = self.horizontalScrollBar()
                bar.setValue(bar.value() + new.x() - TILE_W)        # (the one before it stays in view)

    def _choose(self, i: int):
        """The i-th shot is the chosen one, and the row stays where it is (Qt would scroll it there by itself)."""
        self.setAutoScroll(False)
        self.selectionModel().setCurrentIndex(self.model().index(i, 0), QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self.setAutoScroll(True)                # (needed while a shot is dragged past the row's edge)

    def select(self, shot, scroll: bool = True):
        """scroll: also brings it into view. (Not after a click on a tick box: the row would move under the mouse.)"""
        i = next((i for i, s in enumerate(self.shots()) if s is shot), -1)
        if i >= 0:
            self._choose(i)
            if scroll:
                self.scrollToItem(self.item(i))

    def dropEvent(self, event):
        before = self.shots()
        super().dropEvent(event)
        after = self.shots()
        if any(a is not b for a, b in zip(before, after)):      # (let go where it was: nothing changed)
            self.reordered.emit(after)

    # A click on a tick box is about that alone: it doesn't choose the shot, play it or drag it.
    def _on_tick(self, e) -> EditShot | None:
        it = self.itemAt(e.position().toPoint())
        on = it is not None and self.delegate.on_check(self.visualItemRect(it), e.position())
        return it.data(Qt.ItemDataRole.UserRole) if on else None

    def mousePressEvent(self, e):
        self._tick = self._on_tick(e) if e.button() == Qt.MouseButton.LeftButton else None
        if self._tick is None:
            super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        self._tick = self._on_tick(e) if e.button() == Qt.MouseButton.LeftButton else None
        if self._tick is None:                  # (ticked and unticked again quickly: two clicks)
            super().mouseDoubleClickEvent(e)

    def mouseMoveEvent(self, e):
        if self._tick is None:
            super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        shot, self._tick = self._tick, None
        if shot is None:
            super().mouseReleaseEvent(e)
        elif self._on_tick(e) is shot:
            self.toggled.emit(shot)

    def keyPressEvent(self, e):
        before = self.currentItem()
        super().keyPressEvent(e)
        now = self.currentItem()
        if now is not None and now is not before:
            self.stepped.emit(now.data(Qt.ItemDataRole.UserRole))

    def contextMenuEvent(self, e):
        it = self.itemAt(e.pos())
        if it is not None:
            self.menu.emit(it.data(Qt.ItemDataRole.UserRole))

    def wheelEvent(self, e):
        d = e.angleDelta()
        if abs(d.y()) > abs(d.x()):
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - d.y())
            e.accept()
        else:
            super().wheelEvent(e)


# --- the timeline: shots and the song's waveform --------------------------------------------------
class Timeline(QWidget):
    """The whole video from start to end: where each shot sits, with the song's waveform under it,
    its beats (taller marks where a bar starts) and its big moment. The yellow line is the place in the
    video: click anywhere to go there, or drag along to look through the video."""
    looked = Signal(float, object, bool)    # the mouse is down at this moment, where this shot is; and whether it just
                                            # went down (else it was dragged there)
    let_go = Signal(bool)                   # ... and up again; whether it was dragged (else it was a click)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.spans: list[tuple[float, float, int, EditShot]] = []
        self.total = 0.0
        self.song: music.Song | None = None
        self.song_end = "fade"
        self.beats = None                # the song's beats (beats.Beats), when the cuts are on them
        self.playhead: float | None = None
        self.selected = None
        self._held: float | None = None         # the mouse is down: where it went down (None: it isn't)
        self._drags = False                     # ... and has been moved from there
        self.setMinimumHeight(86)
        self.setToolTip("Click to go to that moment, or drag along here to look through the video")

    def set_edit(self, spans, total, song, song_end, beats=None):
        self.spans, self.total, self.song, self.song_end = spans, total, song, song_end
        self.beats = beats
        self.update()

    def set_playhead(self, t: float | None):
        if t != self.playhead:
            self.playhead = t
            self.update()

    def axis(self) -> float:
        a = self.total
        if self.song and self.song.duration > a:
            a = self.song.duration
        return max(a, 1.0)

    def _x(self, t: float) -> float:
        return 10 + (self.width() - 20) * t / self.axis()

    def _t(self, x: float) -> float:
        return (x - 10) / max(1, self.width() - 20) * self.axis()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#1d1f22"))
        lane = QRectF(0, 18, W, 26)
        wave = QRectF(0, 48, W, H - 52)
        # Time marks
        step = next((s for s in (5, 10, 15, 30, 60, 120, 300, 600) if self.axis() / s <= 12), 1800)
        t = 0.0
        while t <= self.axis() + 0.01:
            x = self._x(t)
            p.setPen(QColor("#3a3d44"))
            p.drawLine(QPointF(x, 14), QPointF(x, H))
            p.setPen(DIM)
            p.drawText(QRectF(x + 3, 0, 60, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, mmss(t))
            t += step
        # Shots
        for i, (a, b, n, shot) in enumerate(self.spans):
            rr = QRectF(self._x(a), lane.y(), self._x(b) - self._x(a), lane.height())
            colour = QColor("#4b6fa8") if i % 2 == 0 else QColor("#3d5a88")
            if shot is self.selected:
                colour = ACCENT.darker(115)
            p.setPen(QPen(QColor("#15171a"), 1))
            p.setBrush(colour)
            p.drawRoundedRect(rr, 3, 3)
            p.setPen(QColor("#111") if shot is self.selected else QColor("white"))
            if rr.width() > 14:
                p.drawText(rr, Qt.AlignmentFlag.AlignCenter, str(n))
        # The video's end
        if self.total:
            x = self._x(self.total)
            p.fillRect(QRectF(x, wave.y(), W - x, wave.height()), QColor(0, 0, 0, 0))
        # The song's waveform
        if self.song is not None and len(self.song.peaks):
            peaks, dur = self.song.peaks, self.song.duration
            mid = wave.center().y()
            half = wave.height() / 2 - 2
            x0, x1 = int(self._x(0)), int(self._x(self.axis()))
            for x in range(x0, x1, 2):
                t = self._t(x)
                in_video = t <= self.total
                if t >= dur:
                    if not in_video:
                        break
                    t = t % dur          # the song starts again
                v = float(peaks[min(len(peaks) - 1, int(t / music.STEP))])
                if in_video and self.song_end == "fade" and self.total - self._t(x) < 3 and self.song.duration > self.total + 0.05:
                    v *= max(0.0, (self.total - self._t(x)) / 3)
                p.setPen(QPen(QColor("#7fb77e") if in_video else QColor("#4a4d52"), 1.4))
                p.drawLine(QPointF(x, mid - v * half), QPointF(x, mid + v * half))
            self._draw_beats(p, wave)
            if dur < self.total:
                k = 1
                while dur * k < self.total:
                    x = self._x(dur * k)
                    p.setPen(QPen(QColor("#e07a5f"), 1.5, Qt.PenStyle.DashLine))
                    p.drawLine(QPointF(x, wave.y()), QPointF(x, wave.bottom()))
                    k += 1
        else:
            p.setPen(DIM)
            p.drawText(wave, Qt.AlignmentFlag.AlignCenter, "No music chosen")
        if self.total and self.axis() > self.total + 0.05:
            x = self._x(self.total)
            p.setPen(QPen(QColor("#e07a5f"), 2))
            p.drawLine(QPointF(x, lane.y()), QPointF(x, H))
        if self.playhead is not None:
            x = self._x(self.playhead)
            p.setPen(QPen(ACCENT, 2))
            p.drawLine(QPointF(x, 12), QPointF(x, H))
            p.setPen(QPen(QColor("#15171a"), 1))    # (a handle on it: it can be taken hold of)
            p.setBrush(ACCENT)
            p.drawPolygon([QPointF(x - 7, 1), QPointF(x + 7, 1), QPointF(x + 7, 10), QPointF(x, 18), QPointF(x - 7, 10)])

    def _draw_beats(self, p: QPainter, wave: QRectF):
        b = self.beats
        if b is None or not len(b.times):
            return
        end = max(self.total, 0.0)
        per_px = self.axis() / max(1, self.width() - 20)
        top, bottom = wave.y(), wave.bottom()
        if b.beat / per_px >= 4:                     # beats only when they are 4 pixels apart
            p.setPen(QPen(QColor(255, 255, 255, 34), 1))
            for t0 in b.grid("beat", end):
                x = self._x(t0)
                p.drawLine(QPointF(x, bottom - 6), QPointF(x, bottom))
        if b.beat * 4 / per_px >= 3:
            p.setPen(QPen(QColor(255, 255, 255, 80), 1))
            for t0 in b.grid("bar", end):
                x = self._x(t0)
                p.drawLine(QPointF(x, bottom - 16), QPointF(x, bottom))
        if b.drop is not None:
            k = 0
            while b.drop + k * b.duration < end:
                x = self._x(b.drop + k * b.duration)
                p.setPen(QPen(QColor("#f2c14e"), 1.5, Qt.PenStyle.DotLine))
                p.drawLine(QPointF(x, top), QPointF(x, bottom))
                fm = p.fontMetrics()
                r = QRectF(x + 2, top, fm.horizontalAdvance("big moment") + 8, fm.height())
                p.fillRect(r, QColor(29, 31, 34, 215))      # (or it can't be read on the waveform)
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, "big moment")
                k += 1
                if b.duration <= 0:
                    break

    def _look(self, x: float, first: bool = False):
        t = min(max(0.0, self._t(x)), self.total)
        # (Where two shots mix, the later one: it is the one that begins there.)
        shot = next((s for a, b, _, s in reversed(self.spans) if a <= t < b), self.spans[-1][3])
        self.looked.emit(t, shot, first)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.spans:
            self._held, self._drags = e.position().x(), False
            self._look(self._held, first=True)

    def mouseMoveEvent(self, e):
        if self._held is None or not self.spans:
            return
        x = e.position().x()
        self._drags = self._drags or abs(x - self._held) >= DRAWN       # (a hand that shakes a little only clicks)
        self._look(x)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._held is not None:
            self._held = None
            self.let_go.emit(self._drags)


# --- nudging a shot's start and end ---------------------------------------------------------------
DRAWN = 6           # the mouse moved this many points with its button down: a part is drawn, not just clicked


# What a click on a clip's free parts does, in as many words as there is room for.
FREE_PARTS = ("Click or drag on the green to use another part of this clip too", "Click on the green to use that part too",
              "Click on the green for more")


class ClipBar(QWidget):
    """One clip from start to end, with the AI's score along it. The chosen shot is the yellow
    stretch: drag its edges to change where it starts and ends, or drag the middle to move it.
    With the cuts on the beat an edge goes from beat to beat (`lengths`: how long the stretch can be).
    A click on a free part of the clip, or a drag across it, makes another shot of that part."""
    pulled = Signal(str, float, float)      # while it is dragged: "start", "end" or "move", and both ends
    changed = Signal(float, float)          # let go: the shot's new start and end
    drawn = Signal(str, float, float)       # another part being drawn: which end moves, and both ends
    added = Signal(float, float)            # ... and let go (or just clicked): a new shot
    other = Signal(int)                     # another shot of the clip was clicked: which of `others`

    def __init__(self, parent=None):
        super().__init__(parent)
        self.shot: EditShot | None = None
        self.others: list[tuple[float, float]] = []
        self.min_len = 1.0
        self.max_len = 30.0
        self.lengths = None             # the lengths an edge can be pulled to; None = any
        self.a = self.b = 0.0
        self.drag = None
        self.new_len = None             # how long a new shot is when it is just clicked; None = none can be added
        self.step = None                # ... and with the cuts on the beat, whole times this
        self.ghost: tuple[float, float] | None = None       # the new shot, as it would be
        self.place: float | None = None     # where in the clip the picture is that is shown, when it is of this shot
        self.setMinimumHeight(67)
        self.setMouseTracking(True)

    def set_shot(self, shot, others, min_len, max_len, lengths=None, new_len=None, step=None):
        if shot is not self.shot:
            self.drag = self.place = None       # (another shot came up under the mouse: the pull was not for it)
        if not (self.drag and self.drag[0] == "new"):
            self.ghost = None
        self.new_len, self.step = new_len, step
        self.shot, self.others, self.min_len, self.max_len = shot, others, min_len, max_len
        self.lengths = lengths
        if shot and not (self.drag and self.drag[0]):       # (while a bar is held, it stays under the mouse)
            self.a, self.b = shot.start, shot.end
        self.update()

    def set_place(self, t: float | None):
        """The shot plays, and is at `t` in its clip (None: something else is shown)."""
        if t != self.place:
            self.place = t
            self.update()

    def played(self) -> float | None:
        """How far the yellow stretch is filled: up to the place that is shown, if that is in it and no bar is held."""
        if self.place is None or self.drag and self.drag[0] or not self.a - 0.05 <= self.place <= self.b + 0.05:
            return None
        return min(max(self.place, self.a), self.b)

    def _x(self, t):
        return 8 + (self.width() - 16) * t / max(self.shot.clip.duration, 0.1)

    def _t(self, x):
        return (x - 8) / max(1, self.width() - 16) * self.shot.clip.duration

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#1d1f22"))
        if not self.shot:
            p.setPen(DIM)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Click a shot to change where it starts and ends")
            return
        line = p.fontMetrics().height()
        top, bottom = 6, self.height() - line - 2       # (under it, a line of text)
        # The AI's score along the clip
        s = self.shot
        if len(s.times):
            path = QPainterPath(QPointF(self._x(0), bottom))
            for t, v in zip(s.times, s.scores):
                path.lineTo(self._x(float(t)), bottom - (bottom - top) * float(v) / 10)
            path.lineTo(self._x(s.clip.duration), bottom)
            path.closeSubpath()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(127, 183, 126, 110))
            p.drawPath(path)
        for a, b in self.others:
            p.fillRect(QRectF(self._x(a), top, self._x(b) - self._x(a), bottom - top), QColor(120, 140, 180, 90))
        if self.ghost:
            g = QRectF(self._x(self.ghost[0]), top, self._x(self.ghost[1]) - self._x(self.ghost[0]), bottom - top)
            p.setPen(QPen(QColor("#e8eaed"), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(QColor(255, 255, 255, 40))
            p.drawRect(g)
            words = f"+ {self.ghost[1] - self.ghost[0]:.1f} s"
            for text in ("+ Use this part too", words, "+"):
                if self.drag and text != words and text != "+":
                    continue                    # (while it is drawn, how long it is says more)
                if p.fontMetrics().horizontalAdvance(text) + 8 < g.width():
                    p.drawText(g, Qt.AlignmentFlag.AlignCenter, text)
                    break
        rr = QRectF(self._x(self.a), top, self._x(self.b) - self._x(self.a), bottom - top)
        p.setPen(QPen(ACCENT, 2))
        p.setBrush(QColor(242, 193, 46, 60))
        p.drawRect(rr)
        at = self.played()
        if at is not None:                      # what has been played of it, up to a white line
            x = self._x(at)
            p.fillRect(QRectF(rr.left(), top, x - rr.left(), bottom - top), QColor(242, 193, 46, 110))
            p.fillRect(QRectF(x - 1, top, 2, bottom - top), QColor("#ffffff"))
        p.setBrush(ACCENT)
        for x in (rr.left(), rr.right()):
            p.drawRoundedRect(QRectF(x - 4, top + (bottom - top) / 2 - 12, 8, 24), 3, 3)
        if self.drag and self.drag[0] in ("start", "end", "move"):
            # Where the bar being pulled is, beside it: outside the stretch if there is room. (When all of
            # it is moved: where it starts, as the picture shown is the first one.)
            end = self.drag[0] == "end"
            t, x = (self.b, rr.right()) if end else (self.a, rr.left())
            w, h = p.fontMetrics().horizontalAdvance(mmss(t, True)) + 10, p.fontMetrics().height() + 4
            left = x + 8 if end else x - 8 - w
            left = x + 8 if left < 2 else x - 8 - w if left + w > self.width() - 2 else left
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(QRectF(left, top + 1, w, h), 3, 3)
            p.setPen(ACCENT)
            p.drawText(QRectF(left, top + 1, w, h), Qt.AlignmentFlag.AlignCenter, mmss(t, True))
        p.setPen(DIM)
        words, ends = QRectF(8, bottom + 2, self.width() - 16, line), mmss(s.clip.duration)
        p.drawText(words, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "0:00")
        p.drawText(words, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, ends)
        wide = p.fontMetrics().horizontalAdvance
        for text in FREE_PARTS if self._rooms() else ():
            if wide(text) + 2 * wide(ends) + 40 < words.width():
                p.drawText(words, Qt.AlignmentFlag.AlignCenter, text)
                break

    def _rooms(self) -> list[tuple[float, float]]:
        """The free parts of the clip that are long enough for another shot."""
        if not self.shot or self.new_len is None:
            return []
        out, at = [], 0.0
        for a, b in sorted([(self.a, self.b), *self.others]):
            out.append((at, a - GAP))
            at = max(at, b + GAP)
        out.append((at, self.shot.clip.duration))
        return [(a, b) for a, b in out if b - a >= self._new_length(0.0, b - a) - 1e-6]

    def _new_length(self, length: float, room: float) -> float:
        """As long as asked, but not too short, and not more than there is room for if that can be."""
        if self.step is None:
            return max(self.min_len, min(round(length, 1), room))
        least = math.ceil(self.min_len / self.step - 1e-6)
        return self.step * max(least, min(round(length / self.step), math.floor(room / self.step + 1e-6)))

    def _new(self, t0: float, t: float | None = None) -> tuple[float, float] | None:
        """The new shot for a click at `t0`, or for a drag from there to `t`. None: no room there."""
        room = next(((a, b) for a, b in self._rooms() if a - GAP <= t0 <= b + GAP), None)
        if room is None:
            return None
        lo, hi = room
        if t is None:
            n = self._new_length(self.new_len, hi - lo)
            a = t0 - n / 2
        else:
            t0, t = min(max(t0, lo), hi), min(max(t, lo), hi)
            n = self._new_length(abs(t - t0), hi - lo)
            a = t0 if t >= t0 else t0 - n
        a = round(max(lo, min(a, hi - n)), 3)
        return a, round(a + n, 3)

    def _other_at(self, x) -> int | None:
        return next((i for i, (a, b) in enumerate(self.others) if self._x(a) <= x <= self._x(b)), None)

    def leaveEvent(self, _):
        if self.ghost and not self.drag:
            self.ghost = None
            self.update()

    def _hit(self, x):
        if abs(x - self._x(self.a)) <= 7:
            return "start"
        if abs(x - self._x(self.b)) <= 7:
            return "end"
        if self._x(self.a) < x < self._x(self.b):
            return "move"
        return None

    def mousePressEvent(self, e):
        if not self.shot or e.button() != Qt.MouseButton.LeftButton:
            return
        x = e.position().x()
        kind = self._hit(x)
        if kind is None and self._other_at(x) is not None:
            self.other.emit(self._other_at(x))
            return
        if kind is None and self._new(self._t(x)):
            kind, self.ghost = "new", self._new(self._t(x))
        self.drag = (kind, self._t(x), self.a, self.b)
        if self.drag[0] in ("start", "end"):
            self.pulled.emit(self.drag[0], self.a, self.b)
            self.update()

    def mouseMoveEvent(self, e):
        if not self.shot:
            return
        x = e.position().x()
        if not self.drag or not self.drag[0]:
            hit = self._hit(x)
            other = hit is None and self._other_at(x) is not None
            ghost = None if hit or other or self.drag else self._new(self._t(x))
            self.setCursor(Qt.CursorShape.SizeHorCursor if hit in ("start", "end") else
                           Qt.CursorShape.OpenHandCursor if hit == "move" else
                           Qt.CursorShape.PointingHandCursor if other or ghost else Qt.CursorShape.ArrowCursor)
            if ghost != self.ghost:
                self.ghost = ghost
                self.update()
            return
        kind, t0, a0, b0 = self.drag
        if kind == "new":
            if abs(x - self._x(t0)) >= DRAWN or self.drag[2] is None:
                self.drag = ("new", t0, None, None)         # (from here on it is a drag, also when it comes back)
                before, self.ghost = self.ghost, self._new(t0, self._t(x))
                if self.ghost != before:
                    self.update()
                    self.drawn.emit("end" if self._t(x) >= t0 else "start", *self.ghost)
            return
        before = (self.a, self.b)
        t, dur = self._t(x), self.shot.clip.duration
        if kind == "start":
            room = min(self.max_len, b0)
            on_beat = self._on_beat(b0 - t, room)
            self.a = round(b0 - min(max(b0 - t, self.min_len), room), 1) if on_beat is None else b0 - on_beat
        elif kind == "end":
            room = min(self.max_len, dur - a0)
            on_beat = self._on_beat(t - a0, room)
            self.b = round(a0 + min(max(t - a0, self.min_len), room), 1) if on_beat is None else a0 + on_beat
            self.b = min(self.b, dur)
        else:
            d = round(min(max(t - t0, -a0), dur - b0), 1)       # (moved as it is, just as long)
            d = min(max(d, -a0), dur - b0)
            self.a, self.b = a0 + d, b0 + d
        self.update()
        if (self.a, self.b) != before:
            self.pulled.emit(kind, self.a, self.b)

    def _on_beat(self, length: float, room: float) -> float | None:
        """The length nearest to `length` that ends the shot on a beat. None: any length will do."""
        if self.lengths is None:
            return None
        fits = [v for v in self.lengths if self.min_len - 1e-6 <= v <= room + 1e-6]
        return float(min(fits, key=lambda v: abs(v - length))) if fits else None

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        drag, self.drag = self.drag, None
        self.update()
        if drag and drag[0] == "new":
            ghost, self.ghost = self.ghost, None
            if ghost and self.shot:
                self.added.emit(*ghost)
            return
        if drag and drag[0] and self.shot:
            if (self.a, self.b) != (drag[2], drag[3]):
                self.changed.emit(self.a, self.b)
            else:                               # nothing was pulled: as the shot is now
                self.a, self.b = self.shot.start, self.shot.end


# --- the player ------------------------------------------------------------------------------------
class AsSet(QObject):
    """Puts what is set for a shot (its brightness, the looks, the film texture) on each of its pictures while it plays.
    That is done beside the window's own thread, one picture after the other. Those that come meanwhile make place for the
    newest: on a slow PC some are left out, and the sound doesn't wait."""
    done = Signal(object)           # (the picture as filmed, as it is set, its moment in the file in seconds)
    failed = Signal(str)
    _made = Signal(int, object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.how: Callable[[np.ndarray, float], np.ndarray] | None = None       # (looks.playing)
        self._next = None           # the picture that comes next, as the player gave it
        self._last = None           # the one that shows: (as filmed, its moment)
        self._turn = 0              # (what was asked for before `forget` isn't shown any more)
        self._busy = False
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="pictures")
        self._made.connect(self._ready)

    def forget(self):
        """Another file: the pictures of this one aren't wanted any more."""
        self._turn += 1
        self._next = self._last = None
        self._busy = False

    def picture(self, frame):
        self._next = frame
        self._go()

    def again(self):
        """The picture that shows, as it is set now."""
        if self._next is None and self._last is not None:
            self._next = self._last
            self._go()

    def _go(self):
        if self._busy or self._next is None:
            return
        new, self._next = self._next, None
        if not isinstance(new, tuple):
            new = new.toImage().convertToFormat(QImage.Format.Format_RGB888), new.startTime() / 1e6
        self._last = new
        if new[0].isNull():
            return
        if self.how is None:
            self.done.emit((new[0], new[0], new[1]))
            return
        self._busy = True
        self._pool.submit(self._work, self._turn, self.how, *new)

    def _work(self, turn: int, how, image: QImage, at: float):
        error = None
        try:
            w, h = image.width(), image.height()
            dots = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())[:, :3 * w].reshape(h, w, 3)
            out = np.ascontiguousarray(how(dots, at))
            made = QImage(out.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        except Exception as ex:             # (the user's own .cube file may be gone)
            made, error = image, f"{ex}"
        try:
            self._made.emit(turn, (image, made, at), error)
        except RuntimeError:                # (the window was closed meanwhile)
            pass

    def _ready(self, turn: int, made, error):
        if turn != self._turn:
            return
        self._busy = False
        self.done.emit(made)
        if error is not None:
            self.how = None                 # (said once; what comes now is shown as filmed)
            self.failed.emit(error)
        self._go()


class VideoView(QGraphicsView):
    """The picture. For a tall or square video it shows the window that will be kept, the rest of
    the picture dimmed, and the window can be dragged across (or up and down) with the mouse."""
    moving = Signal(float)          # the window being dragged: where it is (0 = left/top, 1 = right/bottom)
    moved = Signal(float)           # ... and where it was let go
    changed = Signal()              # another part of the picture is shown, or kept (see part)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsVideoItem()
        self.frame_ = QGraphicsRectItem()       # (a shot that is steadied is drawn larger than the picture: see steer)
        self.frame_.setPen(QPen(Qt.PenStyle.NoPen))
        self.scene().addItem(self.frame_)
        self.item.setParentItem(self.frame_)
        self.as_set = QGraphicsPixmapItem(self.frame_)      # a shot's picture with what is set for it, over the one as filmed
        self.as_set.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.as_set.hide()
        self._steadied: Callable[[float], tuple[float, float, float]] | None = None
        self._time = 0.0                        # of the picture that shows (seconds into its file)
        self.dims = []
        for _ in range(2):
            r = QGraphicsRectItem()
            r.setBrush(QBrush(QColor(0, 0, 0, 165)))
            r.setPen(QPen(Qt.PenStyle.NoPen))
            r.setZValue(1)
            r.hide()
            self.scene().addItem(r)
            self.dims.append(r)
        self.edge = QGraphicsRectItem()
        pen = QPen(QColor(255, 255, 255, 200), 1)
        pen.setCosmetic(True)
        self.edge.setPen(pen)
        self.edge.setZValue(2)
        self.edge.hide()
        self.scene().addItem(self.edge)
        self.kept = QGraphicsPixmapItem()       # the last picture, while another file opens (keep_picture)
        self.kept.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.kept.setZValue(0.5)
        self.kept.hide()
        self.scene().addItem(self.kept)
        self.setBackgroundBrush(QColor("#000"))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.item.nativeSizeChanged.connect(lambda _: self._fit())
        self.window_: tuple[float, float, str] | None = None     # (share kept, where, "x" or "y")
        self._grab: float | None = None

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def picture(self) -> QRectF:
        """Where the picture is drawn, in the view."""
        return self.item.boundingRect().translated(self.item.pos())

    def _fit(self):
        r = QRectF(self.viewport().rect())
        self.scene().setSceneRect(r)
        self.item.setPos(0, 0)
        self.item.setSize(r.size())
        self.frame_.setRect(self.picture())
        self._fit_as_set()
        self.steer()
        self._fit_kept()
        self._show_window()

    def set_steadied(self, how: Callable[[float], tuple[float, float, float]] | None):
        """Shows what plays as it will be steadied in the video. `how` tells for a moment of the file how much it is zoomed in
        and where the window is that is kept of the picture, across and down (fractions of it, from the middle)."""
        self._steadied = how
        self.frame_.setFlag(QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape, how is not None)
        self.steer()

    def steer(self, time: float | None = None):
        """Puts the picture (the one of this moment) where its steadying has it."""
        self._time = self._time if time is None else time
        if self._steadied is None:
            if not self.item.transform().isIdentity():
                self.item.setTransform(QTransform())
                self._fit_as_set()
                self.changed.emit()
            return
        zoom, x, y = self._steadied(self._time)
        p, room = self.item.boundingRect(), (1 - 1 / zoom) / 2
        self.item.setTransform(QTransform().translate(p.left(), p.top()).scale(zoom, zoom).translate(
            -p.left() - (room + x) * p.width(), -p.top() - (room + y) * p.height()))
        self._fit_as_set()
        self.changed.emit()

    def _fit_as_set(self):
        """It lies just where the picture as filmed does, which it covers."""
        size, p = self.as_set.pixmap().size(), self.item.boundingRect()
        if self.as_set.isVisible() and not size.isEmpty() and p.width() > 0:
            self.as_set.setTransform(QTransform.fromScale(p.width() / size.width(), p.height() / size.height()) *
                                     QTransform.fromTranslate(p.left(), p.top()) * self.item.transform())

    def show_as_set(self, picture: QPixmap | None, time: float = 0.0):
        """The picture that shows, with what is set for it, instead of the one that the player draws (None: that one)."""
        on = picture is not None
        self.as_set.setPixmap(picture if on else QPixmap())
        self.as_set.setVisible(on)
        self.item.setVisible(not on)            # (drawing it as well takes as long again, and nobody sees it)
        if on:
            self.steer(time)
            self._fit_as_set()

    def part(self) -> QRectF:
        """What of the picture is in the video, as fractions of it: what its steadying and the window leave."""
        zoom, x, y = self._steadied(self._time) if self._steadied is not None else (1.0, 0.0, 0.0)
        room = (1 - 1 / zoom) / 2
        r = QRectF(room + x, room + y, 1 / zoom, 1 / zoom)
        if self.window_ is None:
            return r
        share, at, axis = self.window_
        if axis == "x":
            return QRectF(r.left() + r.width() * (1 - share) * at, r.top(), r.width() * share, r.height())
        return QRectF(r.left(), r.top() + r.height() * (1 - share) * at, r.width(), r.height() * share)

    def _fit_kept(self):
        size = QSizeF(self.kept.pixmap().size())
        if self.kept.isVisible() and not size.isEmpty():
            r, much = self.viewport().rect(), min(self.viewport().width() / size.width(),
                                                  self.viewport().height() / size.height())
            self.kept.setTransform(QTransform.fromScale(much, much))
            self.kept.setPos((r.width() - size.width() * much) / 2, (r.height() - size.height() * much) / 2)

    def keep_picture(self):
        """The picture stays as it is until `let_picture_go`: while a file opens there would be none, for half a
        second."""
        frame = self.item.videoSink().videoFrame()
        image = self.as_set.pixmap().toImage() if self.as_set.isVisible() else frame.toImage() if frame.isValid() else QImage()
        if not image.isNull() and self._steadied is not None:
            zoom, x, y = self._steadied(self._time)
            w, h, room = image.width(), image.height(), (1 - 1 / zoom) / 2
            image = image.copy(round((room + x) * w), round((room + y) * h), round(w / zoom), round(h / zoom))
        if not image.isNull():                  # (else an older one may still be kept: it stays)
            self.kept.setPixmap(QPixmap.fromImage(image))
            self.kept.show()
            self._fit_kept()

    def show_picture(self, picture: QPixmap):
        """Shows this picture, until `let_picture_go`."""
        self.kept.setPixmap(picture)
        self.kept.setVisible(not picture.isNull())
        self._fit_kept()

    def let_picture_go(self):
        self.kept.hide()
        self.kept.setPixmap(QPixmap())

    def set_window(self, share: float | None, at: float = 0.5, axis: str = "x"):
        """Shows the window kept for a video of another shape: `share` of the picture's width
        (axis "x") or height ("y"), at `at`. None hides it."""
        self.window_ = None if share is None or share >= 0.999 else (share, min(1.0, max(0.0, at)), axis)
        self._show_window()

    def _window_rect(self) -> QRectF | None:
        if self.window_ is None:
            return None
        share, at, axis = self.window_
        p = self.picture()
        if p.width() < 2 or p.height() < 2:
            return None
        if axis == "x":
            w = p.width() * share
            return QRectF(p.left() + (p.width() - w) * at, p.top(), w, p.height())
        h = p.height() * share
        return QRectF(p.left(), p.top() + (p.height() - h) * at, p.width(), h)

    def _show_window(self):
        self.changed.emit()
        r = self._window_rect()
        if r is None:
            for d in self.dims + [self.edge]:
                d.hide()
            self.unsetCursor()
            return
        p = self.picture()
        if self.window_[2] == "x":
            self.dims[0].setRect(QRectF(p.left(), p.top(), r.left() - p.left(), p.height()))
            self.dims[1].setRect(QRectF(r.right(), p.top(), p.right() - r.right(), p.height()))
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.dims[0].setRect(QRectF(p.left(), p.top(), p.width(), r.top() - p.top()))
            self.dims[1].setRect(QRectF(p.left(), r.bottom(), p.width(), p.bottom() - r.bottom()))
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.edge.setRect(r.adjusted(0.5, 0.5, -0.5, -0.5))
        for d in self.dims + [self.edge]:
            d.show()

    def _at(self, pos) -> float | None:
        if self.window_ is None:
            return None
        share, at, axis = self.window_
        p = self.picture()
        if axis == "x":
            room = p.width() * (1 - share)
            return None if room < 1 else (pos.x() - self._grab - p.left()) / room
        room = p.height() * (1 - share)
        return None if room < 1 else (pos.y() - self._grab - p.top()) / room

    def mousePressEvent(self, e):
        r = self._window_rect()
        if r is None or e.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(e)
        pos = e.position()
        axis = self.window_[2]
        # Grabbed where it was clicked inside the window; a click outside it brings its middle there.
        if r.contains(pos):
            self._grab = pos.x() - r.left() if axis == "x" else pos.y() - r.top()
        else:
            self._grab = r.width() / 2 if axis == "x" else r.height() / 2
            self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        if self._grab is None:
            return super().mouseMoveEvent(e)
        at = self._at(e.position())
        if at is not None:
            at = min(1.0, max(0.0, at))
            self.window_ = (self.window_[0], at, self.window_[2])
            self._show_window()
            self.moving.emit(at)

    def mouseReleaseEvent(self, e):
        if self._grab is None:
            return super().mouseReleaseEvent(e)
        self._grab = None
        if self.window_ is not None:
            self.moved.emit(self.window_[1])

    def wheelEvent(self, e):
        e.ignore()          # no scrolling the picture


class CompareView(QWidget):
    """One picture twice: as filmed on the left of a line, as it will be on the right. The line can
    be dragged across the picture."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.before = self.after = None
        self.part: Callable[[], QRectF] | None = None       # what of them is in the video (None: all), see VideoView.part
        self.split = 0.5
        self.setCursor(Qt.CursorShape.SplitHCursor)

    def set_pictures(self, before: QPixmap | None, after: QPixmap | None, part: Callable[[], QRectF] | None = None):
        self.before, self.after, self.part = before, after, part
        self.update()

    def _shown(self) -> QRectF:
        """What is drawn of the pictures, in their own dots."""
        size, r = self.before.size(), self.part() if self.part is not None else QRectF(0, 0, 1, 1)
        return QRectF(r.left() * size.width(), r.top() * size.height(), r.width() * size.width(), r.height() * size.height())

    def hold(self):
        """What is shown stays as it is until there are other pictures, whatever is set for them."""
        if self.before is not None and self.part is not None:
            self.part = lambda r=self.part(): r

    def image(self) -> QImage:
        """What is seen of it, as it will be in the video."""
        return self.after.copy(self._shown().toRect()).toImage()

    def picture(self) -> QRectF:
        """Where the picture is drawn: as large as fits, in the middle."""
        if self.before is None or self.before.isNull():
            return QRectF()
        size = self._shown().size().scaled(QSizeF(self.size()), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2, size.width(), size.height())

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#000"))
        r = self.picture()
        if r.isEmpty():
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x = r.left() + r.width() * self.split
        full = self._shown()
        for picture, a, b in ((self.before, r.left(), x), (self.after, x, r.right())):
            p.save()
            p.setClipRect(QRectF(a, r.top(), b - a, r.height()))
            p.drawPixmap(r, picture, full)
            p.restore()
        p.setPen(QPen(QColor(255, 255, 255, 220), 2))
        p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        p.setBrush(QColor(255, 255, 255, 235))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(x, r.center().y()), 9, 9)
        p.setPen(QPen(QColor("#20242a"), 1.6))
        for d in (-1, 1):
            p.drawPolyline([QPointF(x + d * 2.5, r.center().y() - 3.5), QPointF(x + d * 5.5, r.center().y()),
                            QPointF(x + d * 2.5, r.center().y() + 3.5)])
        for text, left in (("As filmed", True), ("In the video", False)):
            w = p.fontMetrics().horizontalAdvance(text) + 16
            box = QRectF(r.left() + 10 if left else r.right() - 10 - w, r.top() + 10, w, p.fontMetrics().height() + 6)
            if (left and box.right() > x - 4) or (not left and box.left() < x + 4):
                continue                        # no room on that side of the line
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 150))
            p.drawRoundedRect(box, 4, 4)
            p.setPen(QColor("#fff"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _drag(self, e):
        r = self.picture()
        if r.width() > 1:
            self.split = min(1.0, max(0.0, (e.position().x() - r.left()) / r.width()))
            self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag(e)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._drag(e)


class Histogram(QWidget):
    """How much of the picture is how bright, from black at the left to white at the right: red, green and blue, and grey
    where they are alike. Under it how bright the darkest and the brightest parts are. It lies beside the picture where there
    is room for it, else in a corner of it."""
    SIZE = QSize(300, 128)
    BESIDE = QSize(360, 190)
    SHOWS = 0.005                   # this much of the picture in pure black or white is worth a word

    def __init__(self, parent=None):
        super().__init__(parent)
        self.levels = None
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)      # (the picture under it is still clicked)
        self.hide()

    def show_levels(self, levels, picture: QRectF):
        """`picture`: where the picture is, in the widget this one lies on. None: there is nothing to tell."""
        self.levels = levels
        if levels is None or picture.width() < 2:
            self.hide()
            return
        room = self.parentWidget().width() - int(picture.right()) - 20
        beside = room >= self.SIZE.width()
        most = self.BESIDE.boundedTo(QSize(room, int(picture.height()))) if beside else \
            self.SIZE.boundedTo((picture.size() * 0.45).toSize())
        x = int(picture.right()) + (10 if beside else -10 - most.width())
        self.setGeometry(x, int(picture.bottom()) - most.height() - (0 if beside else 10), most.width(), most.height())
        self.show()
        self.raise_()
        self.update()

    def words(self) -> tuple[str, str]:
        x = self.levels
        said = (f"Pure black: {x.black:.0%}" if x.black >= self.SHOWS else f"Darkest: {x.dark:.0%}",
                f"Pure white: {x.white:.0%}" if x.white >= self.SHOWS else f"Brightest: {x.bright:.0%}")
        if sum(self.fontMetrics().horizontalAdvance(t) for t in said) > self.width() - 32:
            return said[0].split(": ")[1], said[1].split(": ")[1]       # (no room for the words: they'd run into each other)
        return said

    def paintEvent(self, _):
        if self.levels is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(22, 24, 28, 225))
        p.drawRoundedRect(QRectF(self.rect()), 6, 6)
        line = p.fontMetrics().height() + 4
        r = QRectF(self.rect()).adjusted(10, 10, -10, -line - 6)
        if r.height() > 8:
            p.setPen(QPen(QColor(255, 255, 255, 30), 1))
            for i in range(5):                          # black, three steps between, white
                x = r.left() + r.width() * i / 4
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            counts = self.levels.counts.astype(float)
            # (A single tall spike, a patch of one even colour, must not press all the rest flat.)
            most = max(1.0, float(np.sort(counts, axis=None)[-max(1, counts.size // 50)]))
            high = np.minimum(counts / most, 1) ** 0.7
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)     # (all three together are grey)
            p.setPen(Qt.PenStyle.NoPen)
            n = high.shape[1]
            for c, colour in enumerate((QColor(125, 25, 25), QColor(25, 115, 25), QColor(25, 35, 130))):
                shape = QPolygonF([r.bottomLeft()])
                for i, v in enumerate(high[c]):
                    shape.append(QPointF(r.left() + r.width() * (i + 0.5) / n, r.bottom() - r.height() * v))
                shape.append(r.bottomRight())
                p.setBrush(colour)
                p.drawPolygon(shape)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        under = QRectF(10, self.height() - line - 3, self.width() - 20, line)
        for text, share, side in zip(self.words(), (self.levels.black, self.levels.white),
                                     (Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight)):
            p.setPen(QColor("#e0a35f") if share >= self.SHOWS else QColor("#d5d8dc"))
            p.drawText(under, side | Qt.AlignmentFlag.AlignVCenter, text)


class Caption(QLabel):
    """One line about what is shown. Where there is no room for all of it, its end is left out (and told when the mouse is on
    it): it never keeps the window from getting narrower."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.full = ""

    def setText(self, text: str):
        self.full = text
        self._fit()

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def _fit(self):
        text = self.fontMetrics().elidedText(self.full, Qt.TextElideMode.ElideRight, max(self.width(), 100))
        super().setText(text)
        self.setToolTip(self.full if text != self.full else "")


class Hints(QLabel):
    """Short hints in one line: as many of them as there is room for, each one whole. All of them when the mouse
    rests on it."""

    def __init__(self, *parts: str, parent=None):
        super().__init__(" · ".join(parts), parent)
        self.setStyleSheet("color:#9aa0a8;")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)        # (never in the way)
        self.parts: tuple[str, ...] = ()
        self.say(*parts)

    def say(self, *parts: str):
        """Other hints from now on."""
        if parts != self.parts:
            self.parts = parts
            self.setToolTip(" · ".join(parts))
            self._fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        if not self.parts:
            return
        self.ensurePolished()
        wide = self.fontMetrics().horizontalAdvance
        fits = (" · ".join(self.parts[:n]) for n in range(len(self.parts), 0, -1))
        text = next((t for t in fits if wide(t) <= self.width()), self.parts[0])
        if text != self.text():
            self.setText(text)


class Rows(QWidget):
    """Rows of controls, one under the other, or two side by side where there is room for that: what is above them then
    has more. The rows say what they are about ("Speed of this shot:"), and in less words ("Speed:") where that makes room
    for two. (Each is a widget of its own; the ones that are hidden take no place.)"""
    BESIDE = 24                     # between two side by side

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list[QWidget] = []
        self.names: list[QLabel] = []       # what each of them is about ...
        self.words: list[str] = []          # ... in full
        self.wide = 0                       # how much room there is: that of the part around it (see Under)
        self.short, self._placed = False, None
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(self.BESIDE)

    def add(self, name: QLabel, lay: QHBoxLayout) -> QWidget:
        """`name` is the first thing in the row."""
        lay.setContentsMargins(0, 0, 0, 0)
        row = QWidget(self)             # (without this one around it, it would be a window of its own once shown)
        row.setLayout(lay)
        self.rows.append(row)
        self.names.append(name)
        self.words.append(name.text())
        return row

    def call(self, row: QWidget, words: str) -> None:
        """Another name for a row."""
        self.words[self.rows.index(row)] = words

    def arrange(self) -> None:
        """Puts them in their places, for the room there is and the rows that are to be seen."""
        shown = [i for i, r in enumerate(self.rows) if not r.isHidden()]
        self.setVisible(bool(shown))
        if not shown:
            return

        def called(short: bool) -> list[str]:
            return [re.sub(r" of [^:]*:", ":", x) if short else x for x in self.words]

        def widest(short: bool) -> int:
            self.names[0].ensurePolished()
            wide = self.names[0].fontMetrics().horizontalAdvance
            return max(wide(x) for i, x in enumerate(called(short)) if i in shown) + 2
        # What a row needs beside its name (that has the same width in all of them: the sliders stand above each other)
        # (A row counts its name at the least width it was given, also if the words need more.)
        rest = max(self.rows[i].minimumSizeHint().width() - (self.names[i].minimumWidth() or self.names[i].minimumSizeHint().width())
                   for i in shown)
        n, short = next(((2, s) for s in (False, True) if len(shown) > 1 and self.wide >= 2 * (rest + widest(s)) + self.BESIDE),
                        (1, False))
        for name, text in zip(self.names, called(short)):
            name.setMinimumWidth(widest(short))
            if name.text() != text:
                name.setText(text)
        self.short = short
        if self._placed == (n, shown):
            return
        self._placed = n, shown
        for r in self.rows:
            self.grid.removeWidget(r)
        for at, i in enumerate(shown):
            self.grid.addWidget(self.rows[i], at // n, at % n)
        for k in range(2):
            self.grid.setColumnStretch(k, 1 if k < n else 0)


class Under(QScrollArea):
    """What is under the picture. It scrolls when the picture is pulled down over it."""
    wide = Signal(int)              # how much room there is from side to side, also when it has to scroll

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if e.oldSize().width() != e.size().width():
            self.wide.emit(e.size().width() - self.verticalScrollBar().sizeHint().width())


class PictureSplit(QSplitter):
    """The picture, and what is under it, with a line between them to pull up and down. Until it is pulled,
    everything under the picture shows, and the picture gets the rest (but in a low window it gets enough to see
    something in it, and the part under it scrolls). After that the part under it keeps the height it was given."""
    pulled = Signal(int)            # the height of the part under the picture (0 = all of it)
    PICTURE, LOWEST = 200, 160      # how high the picture is at least, until the line is pulled (see _room)

    def __init__(self, above: QWidget, under: QWidget, height: int = 0, parent=None):
        super().__init__(Qt.Orientation.Vertical, parent)
        self.asked = height
        self.whole = False          # show all of what is under it, whatever was asked ("Bigger")
        self.content, self.area = under, Under()
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setWidgetResizable(True)
        self.area.setWidget(under)
        self.addWidget(above)
        self.addWidget(self.area)
        self.setStretchFactor(0, 1)
        self.setStretchFactor(1, 0)
        self.setChildrenCollapsible(False)
        self.handle(1).setToolTip("Drag up or down: a smaller or a bigger picture")
        self.splitterMoved.connect(self._moved)
        under.installEventFilter(self)

    def full(self) -> int:
        """How high all of what is under the picture is."""
        lay = self.content.layout()
        w, least = self.area.width(), lay.totalMinimumSize()
        bar = self.area.horizontalScrollBar().sizeHint().height() if least.width() > w else 0
        return bar + max(least.height(), lay.totalHeightForWidth(max(w, least.width())) if lay.hasHeightForWidth()
                         else lay.totalSizeHint().height())

    def _room(self) -> int:
        """How high the part under the picture may be by itself: the picture has its room first, and what goes with it.
        (If only a little is missing, the picture is that much lower: better than scrolling for a few points.)"""
        above, full = self.widget(0), self.full()
        room = self.height() - self.handleWidth() - (above.around() if isinstance(above, Player) else 0)
        return full if full <= room - self.LOWEST else max(60, room - self.PICTURE)

    def fit(self):
        full = self.full()
        want = full if self.whole else min(self.asked or self._room(), full)
        self.area.setMinimumHeight(full if self.whole else min(60, full))
        self.area.setMaximumHeight(full)            # (no empty space under it)
        self.setSizes([max(1, self.height() - self.handleWidth() - want), want])

    def _moved(self, *_):
        h = self.area.height()
        self.asked = 0 if self.full() <= min(h, self._room()) else h        # (0: as it would be by itself)
        self.pulled.emit(self.asked)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.LayoutRequest:
            QTimer.singleShot(0, self, self.fit)    # (a row more or less under the picture)
        return super().eventFilter(obj, event)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()


class Player(QWidget):
    """Plays either the Preview of the whole edit or one shot, from its clip's preview copy and with what is set for it put
    on every picture (`set_look`). A shot can be seen before and after that, at either side of a line (`comparing`)."""
    position = Signal(float)        # seconds into the Preview (None when showing one shot)
    compare = Signal(bool)          # "Before / after" pressed
    step = Signal(int)              # previous (-1) or next (1) shot, beside a shot played alone
    shot_position = Signal(float)   # seconds into the clip, while one shot plays
    bigger = Signal(bool)           # "Bigger" pressed: more room for the picture, or as it was
    full = Signal(bool)             # "Full screen" pressed, or the picture double-clicked
    resized = Signal()              # there is more or less room for the picture
    measure = Signal(bool)          # "Histogram" pressed: show how bright the picture is, or put it away
    HINT = "Press Preview to watch the whole video.\nClick a shot below to see just that shot."

    def __init__(self, parent=None):
        super().__init__(parent)
        self.media = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.media.setAudioOutput(self.audio)
        # Qt's player (6.12.1) can hang, and the window with it, when a file with sound comes to its very end.
        # Set to repeat it never gets there: Reelcut stops it itself, just before (see _position).
        self.media.setLoops(QMediaPlayer.Loops.Infinite)
        self._was = 0                   # where it was at the last report (ms)
        self._jumped = 0.0              # when it was last sent somewhere else
        self.stack = QStackedWidget()
        self.hint = QLabel(self.HINT)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setStyleSheet("background:#000; color:#9aa0a8; font-size:15px;")
        self.video = VideoView()
        self.media.setVideoOutput(self.video.item)
        self.sides = CompareView()
        self.video.changed.connect(lambda: self.comparing and self.sides.update())
        self.as_set = AsSet(self)
        self.as_set.done.connect(self._picture_made)
        self._look = None               # what the pictures of the shot get, and of which shot it is (see set_look)
        self._look_due = QTimer(self, singleShot=True, interval=250)
        self._look_due.timeout.connect(self.as_set.again)
        self.stack.addWidget(self.hint)
        self.stack.addWidget(self.video)
        self.stack.addWidget(self.sides)
        self.histogram = Histogram(self.stack)

        def button(icon, tip, slot):
            b = QToolButton()
            b.setIcon(self.style().standardIcon(icon))
            b.setToolTip(tip)
            b.setIconSize(QSize(22, 22))
            b.clicked.connect(slot)
            return b
        self.prev_btn = button(QStyle.StandardPixmap.SP_MediaSkipBackward, "Previous shot", self.prev_shot)
        self.play_btn = button(QStyle.StandardPixmap.SP_MediaPlay, "Play / pause (space)", self.toggle)
        self.next_btn = button(QStyle.StandardPixmap.SP_MediaSkipForward, "Next shot", self.next_shot)
        self.slider = ClickSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)      # (the arrow keys stay with the row of shots)
        self.slider.sliderPressed.connect(lambda: setattr(self, "_plays_on", self.media.isPlaying()))
        self.slider.sliderMoved.connect(self._slider_moved)
        self.slider.sliderReleased.connect(self._slider_released)
        self.time = QLabel("0:00 / 0:00")
        self.time.setMinimumWidth(100)
        self.caption = Caption()
        self.caption.setStyleSheet("color:#9aa0a8;")
        self.controls = controls = QHBoxLayout()
        controls.setSpacing(6)
        for w in (self.prev_btn, self.play_btn, self.next_btn):
            controls.addWidget(w)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.time)
        self.compare_btn = QPushButton("Before / after")
        self.compare_btn.setCheckable(True)
        self.compare_btn.setToolTip("The shot as it was filmed on the left of a line, and as it will be in the video on the "
                                    "right: its brightness, the looks, the film texture and the colour sliders.\n"
                                    "It can be played so, and the line can be dragged.")
        self.compare_btn.toggled.connect(self.compare)
        controls.addWidget(self.compare_btn)
        self.levels_btn = QPushButton("Histogram")
        self.levels_btn.setCheckable(True)
        self.levels_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.levels_btn.setToolTip("How bright the picture is, as it will be in the video: black is at the left, white at the "
                                   "right, and the higher the hill, the more of the picture is that bright.\n"
                                   "Nothing at the left end: no real black, so \"Blacks\" can go down. "
                                   "Piled up against the right end: the brightest parts have gone white.")
        self.levels_btn.toggled.connect(self.measure)
        controls.addWidget(self.levels_btn)
        self.bigger_btn, self.full_btn = QPushButton("Bigger"), QPushButton("Full screen")
        self.bigger_btn.setToolTip("A bigger picture: the shots and the sliders under it are put away until you press this again")
        self.full_btn.setToolTip("Only the picture, on the whole screen (F11, or double-click the picture). Esc goes back.")
        for b, signal in ((self.bigger_btn, self.bigger), (self.full_btn, self.full)):
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)        # (the space bar plays, it doesn't press these again)
            b.toggled.connect(signal)
            controls.addWidget(b)
        self._tight = False             # (in a narrow window: see resizeEvent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.stack, 1)
        self.said = QLabel("")          # what is being said (shown when the user wants the text)
        self.said.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.said.setWordWrap(True)
        self.said.setTextFormat(Qt.TextFormat.PlainText)
        self.said.setStyleSheet("font-size:16px;")
        self.said.setFixedHeight(2 * 22 + 4)        # two lines, also when nobody speaks: the picture stays put
        self.said.hide()
        lay.addWidget(self.said)
        lay.addWidget(self.caption)
        lay.addLayout(controls)

        self.mode = None            # "preview" or "shot"
        self.comparing = False      # a shot is shown before and after
        self._sides = None          # a still that stands in for a shot, before and after
        self._pair = None           # the picture of the shot that shows: as filmed, as it is set, its moment
        self._awaits = False        # a file was opened: its picture at the place wanted hasn't come yet
        self.marks: list[float] = []
        self.window_ = (0.0, 0.0)   # the shot's start and end, in "shot" mode
        self._from = 0.0            # where in it playing begins, when its file has just opened
        self._finished = False      # the shot has played to its end (or stands still, see show_still), and waits
        self._on = False            # ... at a picture from which it is to play on, not from the beginning
        self._plays_on = False      # the bar is dragged: it was playing, and plays on when let go
        self.stands_in = False      # a picture is shown instead of a shot (show_picture)
        self._still: float | None = None        # the one picture shown (seconds), while it stands still
        self._next_still: float | None = None   # ... and the one wanted after it, while it is on its way
        self._still_due = QTimer(self, singleShot=True, interval=250)
        self._still_due.timeout.connect(self._still_shown)
        self.source: Path | None = None
        self._leaving = False       # the old file is being let go of, for another one
        self._pending = None        # a file is opening: (where it is to begin, whether to play)
        self._aim: float | None = None          # ... it has opened: where it is on its way to
        self._tries = 0
        self._kept_due = QTimer(self, singleShot=True, interval=4000)   # (the last picture is never kept for good)
        self._kept_due.timeout.connect(self._await_no_more)
        for w in (self.stack, self.hint, self.video.viewport(), self.sides):
            w.installEventFilter(self)
        self.media.positionChanged.connect(self._position)
        self.media.durationChanged.connect(self._duration)
        self.media.playbackStateChanged.connect(self._state)
        self.media.mediaStatusChanged.connect(self._status)
        self.video.item.videoSink().videoFrameChanged.connect(self._frame_came)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
            self.full_btn.toggle()
            return True
        if event.type() == QEvent.Type.Resize and obj is self.stack:
            QTimer.singleShot(0, self.resized)          # (the picture in it gets its new size after this)
        return super().eventFilter(obj, event)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        tight = self.width() < 800              # the buttons give some of their room to the bar that shows the place
        if tight != self._tight:
            self._tight = tight
            for b in (self.compare_btn, self.levels_btn, self.bigger_btn, self.full_btn):
                b.setStyleSheet("padding: 7px 5px;" if tight else "")
            self.controls.setSpacing(4 if tight else 6)

    def minimumSizeHint(self) -> QSize:
        """It can be made as narrow as the buttons are then, not as they are now."""
        least = super().minimumSizeHint()
        return least if self._tight else least - QSize(4 * 2 * (14 - 5) + 2 * (self.controls.count() - 1), 0)

    def shown(self) -> tuple[object, float | None, Callable[[], QImage], QRectF] | None:
        """The picture that is to be seen: what tells it from others, where in its file it is (seconds; None for a still),
        what gives the picture itself (as it will be in the video), and where it lies. None: there is none."""
        what = self.stack.currentWidget()
        if what is self.sides and self.sides.after is not None:
            return self.sides.after.cacheKey(), None, self.sides.image, self.sides.picture()
        if what is not self.video:
            return None
        kept = self.video.kept
        if kept.isVisible():
            return kept.pixmap().cacheKey(), None, kept.pixmap().toImage, kept.sceneBoundingRect()
        as_set = self.video.as_set
        if as_set.isVisible():
            return as_set.pixmap().cacheKey(), self.video._time, as_set.pixmap().toImage, self.video.picture()
        frame = self.video.item.videoSink().videoFrame()
        if not frame.isValid():
            return None
        return (self.source, frame.startTime()), frame.startTime() / 1e6, frame.toImage, self.video.picture()

    def around(self) -> int:
        """How high all of it is that goes with the picture: what is said, the line about the shot, the buttons."""
        lay = self.layout()
        return lay.totalMinimumSize().height() - lay.itemAt(0).minimumSize().height()

    # Loading
    @property
    def place(self) -> float:
        """Where in its file the picture is, or is about to be (seconds)."""
        for t in (self._next_still, self._still, self._pending[0] if self._pending else None, self._aim):
            if t is not None:
                return t
        return self.media.position() / 1000

    @property
    def over(self) -> bool:
        """What was shown has played to its end."""
        return self._finished and self._still is None

    @property
    def looked(self) -> bool:
        """It stands at a picture that was looked for (see look and show_still), and would play on from there."""
        return self._finished and self._on

    @property
    def ends(self) -> tuple[float, float]:
        """Where what is shown begins and ends in its file."""
        return self.window_ if self.mode == "shot" else (0.0, max(0.0, self.media.duration() / 1000))

    def takes(self, path: Path) -> bool:
        """Whether a picture from this file can be asked for now: from the one that is open, or when that one has
        shown its first. (Opening each takes Qt's player a moment: one after the other, or none is ever seen.)"""
        return self.source == path or self._pending is None and not self._still_due.isActive()

    def show_preview(self, path: Path, marks: list[float], at: float = 0.0, play: bool = True, over: bool = False):
        """The whole video, from `at` on. `over`: it has played to its end, and its last picture shows."""
        self.mode = "preview"
        self.video.set_window(None)
        self.marks = marks
        self.caption.setText("Preview of the whole video (small copy; the real video is made from the originals)")
        self._load(path, max(0.0, at - 0.15) if over else at, play and not over)
        self.video.set_steadied(None)           # (it is in the file already)
        self._finished = over

    def show_shot(self, path: Path, start: float, end: float, caption: str, rate: float = 1.0, at: float | None = None,
                  go_on: bool = False, volume: float = 1.0):
        """Plays from `start` to `end`, or from `at` in between. `go_on`: when it is playing already, it just goes on (it
        ends elsewhere now, or plays at another speed). `volume`: how loud, 1 (as recorded) at most."""
        if go_on and self.mode == "shot" and self.source == path and self._pending is None and \
                self.media.isPlaying() and start <= self.place < end - 0.1:
            self.window_ = (start, end)
            self.caption.setText(caption)
            self.media.setPlaybackRate(rate)
            self.audio.setVolume(volume)
            self._duration(self.media.duration())
            return
        self.mode = "shot"
        self.window_ = (start, end)
        self._from = start if at is None else min(max(at, start), end)
        self.marks = []
        self.caption.setText(caption)
        self.said.clear()
        self._load(path, self._from, True, rate, volume)

    def show_still(self, path: Path, start: float, end: float, at: float, caption: str, rate: float = 1.0,
                   on: bool = False, volume: float = 1.0):
        """One picture of a shot, standing still: the one at the yellow bar while that is pulled. The play
        button then plays the shot from `start` to `end`, or with `on` from this picture on."""
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
        self.mode = "shot"
        self.window_ = (start, end)
        self._from = start
        self.marks = []
        self.caption.setText(caption)
        self.said.clear()
        if self.source != path:
            self._load(path, at, False, rate, volume)
        else:
            self._show_view()
            self.media.setPlaybackRate(rate)
            self.audio.setVolume(volume)
            self._duration(self.media.duration())
        self._finished, self._on = True, on     # (as after playing it: play begins at its start)
        self._tell(at)
        self._show_at(at)

    def look(self, at: float):
        """The picture at `at` in what is shown, standing still, while a place is looked for with the mouse. The play
        button goes on from there."""
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
        self._finished = self._on = True
        a, b = self.ends
        at = max(a, min(at, b) if b > a else at)
        self._tell(at)
        self._show_at(at)
        (self.shot_position if self.mode == "shot" else self.position).emit(at)

    def _tell(self, at: float):
        """The bar and the time beside it, for a picture that stands still."""
        a, b = self.ends
        if not self.slider.isSliderDown():
            self.slider.setValue(int((at - a) * 1000))
        tenths = self.mode == "shot"
        self.time.setText(f"{mmss(at - a, tenths)} / {mmss(b - a, tenths)}")

    def show_picture(self, picture: QPixmap, caption: str, sides: tuple[QPixmap, QPixmap] | None = None):
        """A picture that stands in for a shot which can't be played yet. `sides`: what of it is in the video, as filmed and
        as it will be there."""
        comparing = self.comparing and sides is not None
        self.release()                      # (nothing plays on behind it)
        self.stands_in = True
        self.video.show_picture(picture)
        self._sides = sides
        self.caption.setText(caption)
        self.set_comparing(comparing)

    def _show_at(self, at: float):
        """One picture after the other: the next is asked for when the last one has come. Asked for
        every picture the mouse passes, Qt's player falls behind and shows nothing until it stops."""
        self._aim = None
        if self._pending:                       # the file is still opening
            self._pending = (at, False)
        elif self._still_due.isActive():
            self._next_still = at
            return
        else:
            self._next_still = None             # (an older one, still waiting, must not come after this)
            self._seek_still(at)
        self._still = at

    def _seek_still(self, at: float):
        self._still_due.start()
        d = self.media.duration() / 1000        # (at the file's very end the player shows black)
        # (5 ms on: at the very moment one picture gives way to the next, the player shows the old one.)
        self._jump(int(1000 * (min(at + 0.005, d - 0.05) if d > 0 else at + 0.005)))
        if self.media.playbackState() == QMediaPlayer.PlaybackState.StoppedState:
            self.media.pause()                  # a file just opened shows nothing until it plays or waits

    def _frame_came(self, frame):
        if self._awaits and frame.isValid() and self._pending is None and self.source is not None and \
                abs(frame.startTime() / 1e6 - self.place) < 1:
            self._awaits = False
            self._kept_due.stop()
            if self.mode != "shot":
                QTimer.singleShot(0, self.video.let_picture_go)     # (the new one is there)
        if frame.isValid() and self.mode == "shot":
            if not self._awaits:                # (else it is the old file's, or the new one's first)
                self._look_due.stop()
                self.as_set.picture(frame)
        elif frame.isValid():
            self.video.steer(frame.startTime() / 1e6)
        if self._aim is not None and frame.isValid() and not self.media.isPlaying():    # (standing still)
            QTimer.singleShot(0, lambda at=frame.startTime() / 1e6: self._came_to(at))      # (no place is told then)
        if self._still_due.isActive():
            self._still_due.stop()
            QTimer.singleShot(0, self._still_shown)     # (not from inside Qt's own signal)

    def _still_shown(self):
        at, self._next_still = self._next_still, None
        if at is not None and self._still is not None:
            self._show_at(at)

    @property
    def preview_playing(self) -> bool:
        return self.mode == "preview" and self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def _await_no_more(self):
        """The picture that was waited for didn't come: whatever comes is shown."""
        self._awaits = False
        self.video.let_picture_go()

    def set_look(self, how: Callable[[np.ndarray, float], np.ndarray] | None, key, shot):
        """What the pictures of the shot that is shown get (looks.playing; None: nothing). `key` tells it from others, and
        `shot` whether it is another one: then the picture that still shows, of the one before, stays as it is."""
        if self._look == (shot, key):
            return
        same, self._look = self._look is not None and self._look[0] == shot, (shot, key)
        self.as_set.how = how
        if same:
            self.as_set.again()
        else:
            self._look_due.start()              # (if no new picture comes, it was the same one)

    def _picture_made(self, made):
        """A picture of the shot has what is set for it."""
        if self.mode != "shot" or self._awaits:
            return
        self._pair = made
        self.video.show_as_set(QPixmap.fromImage(made[1]), made[2])
        self.video.let_picture_go()
        if self.comparing:
            self.sides.set_pictures(QPixmap.fromImage(made[0]), self.video.as_set.pixmap(), self.video.part)
            self._show_view()

    def _show_view(self):
        """A shot lies on top, or the same before and after as soon as there is a picture of it."""
        self.stack.setCurrentWidget(self.sides if self.comparing and self.sides.before is not None else self.video)

    def set_comparing(self, on: bool):
        """A shot before and after, at either side of a line, playing or not; or only as it will be in the video."""
        self.compare_btn.blockSignals(True)
        self.compare_btn.setChecked(on)
        self.compare_btn.blockSignals(False)
        if not on:
            self.sides.set_pictures(None, None)
        elif self.stands_in and self._sides is not None:
            self.sides.set_pictures(*self._sides)
        elif not self.comparing and self.mode == "shot" and self._pair is not None:
            self.sides.set_pictures(QPixmap.fromImage(self._pair[0]), QPixmap.fromImage(self._pair[1]), self.video.part)
        self.comparing = on
        if self.mode == "shot" or self.stands_in:
            self._show_view()

    def _load(self, path: Path, at: float, play: bool, rate: float = 1.0, volume: float = 1.0):
        self._finished = self._on = self.stands_in = False
        self._still = self._next_still = self._aim = None
        self._still_due.stop()
        if self.mode != "shot":
            self.comparing = False
        self.set_comparing(self.comparing)
        self.media.setPlaybackRate(rate)          # a shot at its own speed (and its pitch); the Preview has it built in
        self.audio.setVolume(volume)              # ... and so for how loud it is
        self._show_view()
        if self.source != path:
            self.video.keep_picture()
            self.sides.hold()
            self._kept_due.start()
            self._awaits, self._look, self._pair = True, None, None
            self.as_set.forget()
            if self.mode != "shot":
                self.video.show_as_set(None)
            self.source = path
            self._pending = (at, play)
            # Stop first: switching files while playing leaves Qt's player stuck at the start.
            self._leaving = True                  # (it then says that the old file is loaded, and at 0:00)
            self.media.stop()
            self._leaving = False
            self.media.setSource(QUrl.fromLocalFile(str(path)))
        elif self._pending:                       # (the same file, still opening)
            self._pending = (at, play)
        else:
            self._jump(int(at * 1000))
            self._play_or_wait(play)
        self._duration(self.media.duration())

    def _status(self, status):
        if self._pending and not self._leaving and status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
            pending, self._pending = self._pending, None
            # Not from inside Qt's own signal: doing it there can leave the player stuck.
            QTimer.singleShot(0, lambda: self._start_at(*pending))

    def _start_at(self, at: float, play: bool):
        if self._still is not None:
            self._seek_still(self._still)
            return
        d = self.media.duration() / 1000
        if d > 0:                                 # (at the file's very end the player shows black)
            at = min(at, max(0.0, d - 0.12))
        self._aim, self._tries = at, 3
        self._jump(int(at * 1000))
        self._play_or_wait(play)

    def _play_or_wait(self, play: bool):
        if play:
            self.media.play()
        elif self.media.playbackState() != QMediaPlayer.PlaybackState.PausedState:
            self.media.pause()                    # (a file just opened shows nothing until it plays or waits)

    def release(self):
        """Lets go of the file being shown (so it can be replaced)."""
        self._still = self._next_still = self._pending = self._aim = None
        self._finished = self._on = self.stands_in = False
        self._still_due.stop()
        self._kept_due.stop()
        self._look_due.stop()
        self._awaits, self._look, self._pair, self._sides = False, None, None, None
        self.as_set.forget()
        self.video.let_picture_go()
        self.video.show_as_set(None)
        self.media.stop()
        self.media.setSource(QUrl())
        self.source = None
        self.mode = None
        self.said.clear()
        self.set_comparing(False)
        self.video.set_window(None)
        self.video.set_steadied(None)
        self.stack.setCurrentWidget(self.hint)
        self.caption.setText("")
        self.slider.setValue(0)
        self.time.setText("0:00 / 0:00")

    # Controls
    def _jump(self, ms: int):
        self._jumped = time.monotonic()
        self.media.setPosition(ms)

    def _go_to(self, t: float):
        """To `t` seconds into the file, playing on if it plays."""
        self._finished = self._on = False
        self._still = self._next_still = self._aim = None
        if self._pending:                    # the file is still opening
            self._pending = (t, self._pending[1])
        else:
            self._jump(int(t * 1000))

    def set_rate(self, rate: float):
        """How fast the shot plays, from now on (while its speed is being chosen)."""
        if self.mode == "shot":
            self.media.setPlaybackRate(rate)

    def set_volume(self, volume: float):
        """How loud the shot plays, from now on."""
        if self.mode == "shot":
            self.audio.setVolume(volume)

    def toggle(self):
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
            return
        if self.place > self.ends[1] - 0.2:
            self._on = False                 # (at its very end: from the beginning)
        self.play_on()

    def play_on(self):
        """Plays from where it stands. What has played to its end, or stands still only to show a picture, plays from its
        beginning."""
        if self.source is None:
            return
        at = None
        if self._finished:
            at = self.place if self._on else self.ends[0]
            self._finished = self._on = False
            self._still = self._next_still = None
        if self._pending is not None:        # (the file is still opening)
            self._pending = (self._pending[0] if at is None else at, True)
            return
        if at is not None:
            self._jump(int(at * 1000))
        self.media.play()

    def seek(self, t: float):
        if self.mode == "preview":
            self._go_to(t)

    def prev_shot(self):
        # (A shot played alone begins again first, when it has played a little.)
        if self.stands_in or self.mode == "shot" and self.place < self.window_[0] + 1:
            self.step.emit(-1)
            return
        if self.mode == "preview":
            earlier = [m for m in self.marks if m < self.place - 0.6]
            self._go_to(earlier[-1] if earlier else 0.0)
        elif self.mode == "shot":
            self._go_to(self.window_[0])

    def next_shot(self):
        if self.stands_in or self.mode == "shot":
            self.step.emit(1)
            return
        if self.mode == "preview":
            later = [m for m in self.marks if m > self.place + 0.05]
            if later:
                self._go_to(later[0])

    def _slider_moved(self, v):
        if self.source is not None:
            self.look(self.ends[0] + v / 1000)

    def _slider_released(self):
        """Let go: it plays on if it was playing."""
        self._slider_moved(self.slider.value())
        if self._plays_on and self.place < self.ends[1] - 0.2:
            self.play_on()

    def _duration(self, d):
        if self.mode == "shot":
            a, b = self.window_
            self.slider.setRange(0, int((b - a) * 1000))
        else:
            self.slider.setRange(0, max(0, d))
        if self.mode == "preview" and d > 0:        # (standing still, it says nothing of where it is)
            at = d / 1000 if self._finished else self.place
            self.slider.setValue(int(at * 1000))
            self.time.setText(f"{mmss(at)} / {mmss(d / 1000)}")

    def _position(self, ms):
        if self._pending is not None:           # (another file is opening: this is the old one's)
            return
        t = ms / 1000
        if not self._came_to(t):
            return
        whole, was, self._was = self.media.duration(), self._was, ms
        if whole > 0 and not self._finished and self._pending is None \
                and was > whole - 1000 and ms < 500 and self.media.isPlaying() \
                and time.monotonic() - self._jumped > 1:
            self._over(back=True)               # it ran past its end and began again
            return
        if self.mode == "shot":
            a, b = self.window_
            if self._finished or self.media.duration() <= 0:        # (0: the file is still opening)
                return
            if t < a - 0.5:
                self._jump(int(self._from * 1000))     # the file has just opened, at its beginning
                return
            # Played once: stop on its last picture. (Before the file's own end: there Qt's player
            # lets go of the picture and shows black.)
            if t >= min(b - 0.03, self.media.duration() / 1000 - 0.12):
                self._over()
                return
            if not self.slider.isSliderDown():
                self.slider.setValue(int((t - a) * 1000))
            self.time.setText(f"{mmss(t - a, True)} / {mmss(b - a, True)}")
            self.shot_position.emit(t)
        else:
            if self._finished:
                return
            if whole > 0 and ms >= whole - 120 and self.media.isPlaying():
                self._over()
                return
            if not self.slider.isSliderDown():
                self.slider.setValue(ms)
            self.time.setText(f"{mmss(t)} / {mmss(self.media.duration() / 1000)}")
            self.position.emit(t)

    def _came_to(self, t: float) -> bool:
        """Whether the player is where it was sent when the file opened. It can open at its beginning: then it is
        sent there once more."""
        if self._aim is not None and t < self._aim - 0.5 and self._tries:
            self._tries -= 1
            self._jump(int(self._aim * 1000))
            return False
        self._aim = None
        return True

    def _over(self, back: bool = False):
        """The shot or the Preview has played to its end. `back`: a little too far, so its last picture
        has to be fetched again."""
        self._finished, self._on = True, False
        self.slider.setValue(self.slider.maximum())
        a, b = self.window_ if self.mode == "shot" else (0.0, self.media.duration() / 1000)
        tenths = self.mode == "shot"
        self.time.setText(f"{mmss(b - a, tenths)} / {mmss(b - a, tenths)}")
        if not tenths:
            self.position.emit(b)
        # (Not from inside Qt's own signal, as in _status; and not if another shot came up.)
        QTimer.singleShot(0, lambda: self._stay(back))

    def _stay(self, back: bool = False):
        """The shot has played: its last picture stays (unless another shot came up meanwhile)."""
        if self._finished and self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
            if back:
                self._jump(max(0, self.media.duration() - 120))

    def _state(self, st):
        icon = (QStyle.StandardPixmap.SP_MediaPause if st == QMediaPlayer.PlaybackState.PlayingState
                else QStyle.StandardPixmap.SP_MediaPlay)
        self.play_btn.setIcon(self.style().standardIcon(icon))
