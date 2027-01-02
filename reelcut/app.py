"""The Reelcut window: drop in clips, let the AI find the best moments, check and change the
edit, watch a Preview, and make the 4K video.

    python -m reelcut
"""
from __future__ import annotations

import html
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import fields, replace
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from PySide6.QtCore import QByteArray, QEvent, QPoint, QRectF, QSettings, Qt, QThread, QTime, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QIcon, QImage, QKeySequence, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QBoxLayout, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMenu,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QScrollArea,
                               QSizePolicy, QSlider, QSpinBox, QSplitter, QStackedWidget, QTabWidget, QVBoxLayout, QWidget)

from . import (ai, camera, film, library, light, looks, media, music, paths, pipeline, project, proxies, render,
               shape, sound, space, standout, steady, styles, subtitles, titles, update)
from . import edit as edits
from . import views as viewmod
from . import finder, spacebox
from . import cutlist, speed, undo, words
from .askbox import AskBox
from .saidtab import SaidTab
from .start import setup_logging                 # noqa: F401 - (the window test starts here)
from .version import VERSION
from .widgets import (ACCENT, ClipBar, ClipList, Hints, LengthBox, NumberBox, PictureSplit, Player, Rows, ShotStrip, Slider, Timeline,
                      UndoKeys, guard_wheel, mmss, picture_text, short_name)

log = logging.getLogger("reelcut")

ORDERS = [("time", "In the order they were filmed"), ("music", "Best shot on the song's big moment"),
          ("buildup", "Build up to the best shot"), ("custom", "My own order (drag the shots)")]
REMEMBERED = ("preset", "custom_style", "order", "length_mode", "target_seconds", "pin_length", "music", "music_end",
              "on_beat", "beat_speed", "clip_sound", "shape", "size", "size_tall", "size_square", "codec", "colour",
              "even_light", "hold_exposure", "steady", "slow_motion", "speed_up", "slow_high_rate", "slow_speech",
              "talking", "look_file", "look_file_name", "subtitles_file", "subtitles_picture")
                             # the choices the next video starts with: Undo takes them back too
LAST_PICTURE = 0.02          # a shot's last picture is this long before its end (at 60 frames a second)
STAGES = {
    "stills": (0.00, 0.06, "Pulling stills from the clips"),
    "checks": (0.06, 0.10, "Checking sharpness and camera movement"),
    "download": (0.10, 0.10, "Downloading the AI model (only the first time)"),
    "ai": (0.10, 0.95, "The AI is looking at the footage"),
    "listen": (0.95, 0.96, "Listening to what is said to the camera"),
    "repeats": (0.96, 1.00, "Checking which moments show the same thing"),
}


# What can be heard of a single shot's own sound
OWN_SOUND = {"speech": "Only speech", "all": "All of it", "off": "Silent"}


class Job(QThread):
    """Runs slow work away from the window, so the window never freezes."""
    progress = Signal(object)
    done = Signal(object)
    failed = Signal(str)        # "" when it was stopped

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.log: Path | None = None        # the file that tells the most about how it failed, if not Reelcut's own
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def cancelled(self) -> bool:
        return self._stop.is_set()

    def run(self):
        try:
            result = self.fn(self)
        except media.Cancelled:
            self.failed.emit("")
        except Exception as e:   # shown to the user, details in the log
            log.exception("work failed")
            self.log = getattr(e, "log", None)
            self.failed.emit(str(e) or e.__class__.__name__)
        else:
            self.done.emit(result)


def _numbers(ns: list[int]) -> str:
    """3 → "3"; [3, 7, 12] → "3, 7 and 12"; [1, 2, 3, 4, 9] → "1–4 and 9"."""
    runs: list[list[int]] = []
    for n in ns:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    words = []
    for a, b in runs:
        words += [f"{a}–{b}"] if b - a >= 2 else [str(n) for n in range(a, b + 1)]
    return listed(words)


def listed(words: list[str], last: str = "and") -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + f" {last} " + words[-1]


def _day(when: datetime) -> str:
    """"today at 14:05", "yesterday at 21:44" or "20 December at 9:03"."""
    days = (date.today() - when.date()).days
    day = {0: "today", 1: "yesterday"}.get(days) or f"{when.day} {when:%B}" + (f" {when.year}" if days > 300 else "")
    return f"{day} at {when.hour}:{when:%M}"


def _which(clips: list[str], title: str) -> str:
    """Which edit it is: the folder its clips are in, and its title if it has one."""
    title = " ".join(title.split())
    return project.folder_name(clips) + (f"  ·  “{title if len(title) < 40 else title[:38].rstrip() + '…'}”" if title else "")


def _pixmap(im: Image.Image) -> QPixmap:
    return QPixmap.fromImage(QImage(im.tobytes(), im.width, im.height, 3 * im.width, QImage.Format.Format_RGB888))


def _small(im: QImage) -> Image.Image | None:
    """A small copy, enough to measure. (Dots are left out, not mixed: mixed, the darkest and brightest would be gone.)"""
    if im.isNull():
        return None
    im = im.scaled(256, 256, Qt.AspectRatioMode.KeepAspectRatio).convertToFormat(QImage.Format.Format_RGB888)
    return Image.frombytes("RGB", (im.width(), im.height()), bytes(im.constBits()), "raw", "RGB", im.bytesPerLine())


def heading(text: str) -> QLabel:
    lab = QLabel(text.upper())
    lab.setStyleSheet("color:#9aa0a8; font-weight:bold; letter-spacing:1px; margin-top:6px;")
    return lab


class Made(NamedTuple):
    """A Preview that was made."""
    path: Path
    marks: list[float]              # where each shot starts in it
    spans: list[edits.Span]         # ... and what it shows when: a later change can move or remove shots
    shots: list[render.Shot]        # what it was made of
    opts: render.RenderOptions
    sound: str

    def of(self, shots: list[render.Shot], but: tuple[str, ...] = ()) -> bool:
        """Whether it was made of just these shots. `but`: what of them may be different."""
        names = [f.name for f in fields(render.Shot) if f.name not in but]

        def alike(a, b):
            return all(steady.alike(a.steady, b.steady) if n == "steady" else
                       getattr(a, n) is getattr(b, n) if n in ("clip", "hold") else
                       getattr(a, n) == getattr(b, n) for n in names)
        return len(self.shots) == len(shots) and all(map(alike, self.shots, shots))

    def same(self, shots: list[render.Shot], opts: render.RenderOptions, sound: str, there: bool = True) -> bool:
        """Whether a Preview of this would come out just the same. `there`: and its file is there."""
        return self.sound == sound and self.opts == opts and self.of(shots) and (not there or self.path.is_file())

    def looks_same(self, shots: list[render.Shot], opts: render.RenderOptions) -> bool:
        """Whether it would show just the same pictures, and only sound different (and its file is there)."""
        a, b = (replace(o, **dict.fromkeys(render.SOUND_OPTIONS)) for o in (self.opts, opts))
        return a == b and self.of(shots, render.SOUND_OF_A_SHOT) and self.path.is_file()


class MainWindow(QMainWindow):
    update_news = Signal(str)       # from the update check, which runs away from the window
    update_ready = Signal(str)      # (the version) a new version is downloaded and checked
    update_checked = Signal(object, str)   # (new version or None, what to say): the button's check ended
    asked_for = Signal()            # another Reelcut was started: this window shows itself instead

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Reelcut")
        self.settings = QSettings("Reelcut", "Reelcut")
        self.server = ai.OllamaServer()
        self.analysis: pipeline.Analysis | None = None
        self.edit: edits.Edit | None = None
        self.song: music.Song | None = None
        self.selected: edits.EditShot | None = None
        self.jobs: dict[str, Job] = {}
        self._running: set[Job] = set()
        self.preview_n = 0
        self.preview_wanted = False
        self.lights: dict[str, light.Light] = {}     # each clip's measured light, by clip key
        self.light_progress: tuple[int, int] | None = None
        self.motions: dict[str, steady.Motion] = {}  # how the picture moves in each clip, by clip key
        self.speeches: dict[str, list] = {}          # where someone speaks in each clip, by clip key
        self._listening = False                      # ... being found right now, in the clips still missing
        self.words: dict[str, list[words.Line]] = {} # what is said in each clip, as text, by clip key
        self._words_at: tuple | None = None          # how far writing it down has come: ("clip" or "download", done, of)
        self._words_note = ""                        # ... or what went wrong
        self._words_run: object | None = None        # ... in which run
        self._copied = False                         # the small copies are made: it can begin
        self._listed: list[media.Clip] = []          # the clips it is written down for
        self._playing_clip: media.Clip | None = None # whose picture the player shows, when it isn't the Preview
        self._playing: edits.EditShot | None = None  # ... and the shot, if it is one
        self._captioned = False                      # what the player says under it is about that shot as it is
        self._waits: tuple | None = None             # (a shot, a moment in its clip) shown as soon as its copy is made
        self._wanted: tuple | None = None            # (the moment under the mouse on the timeline, the shot there), not shown yet
        self._plays_on = False                       # ... and the Preview was playing when the mouse went down on it
        self._speed_asked: tuple | None = None       # (a shot, the speed its slider was moved to a moment ago)
        self._speed_of: edits.EditShot | None = None # whose speed the slider and the number box show
        self._quiet_speeds = False                   # the edit is of a version that heard nothing at a speed set by hand
        self.motion_progress: tuple[int, int] | None = None
        self._steadies: dict[tuple, steady.Steady] = {}
        self.middles: dict[str, steady.Motion | None] = {}      # ... and how its middle does, for steadying by hand (_follow)
        self.cameras: dict[str, camera.Camera | None] = {}   # the camera's record of each frame (DJI), by clip key
        self._views_changed = False                  # camera records came in since the last choice of shots
        self._holds: dict[tuple, light.Hold | None] = {}
        self.standouts: dict[str, standout.Standout] = {}   # what stands out where, in each clip (by key)
        self.grade = looks.Grade()                   # the colour look and sliders (not remembered: it suits
                                                     # some footage, so each start begins as filmed)
        self._picture: tuple | None = None           # the still shown before/after: (its file, the image)
        self.preview_ready: Made | None = None       # the newest Preview
        self._shown: Made | None = None              # the one in the player (it can be older, until the next is made)
        self._making: Made | None = None             # the one being made
        self._preview_due = False                    # the button was pressed for one, and it hasn't come yet
        self._found: tuple | None = None             # the moments have just been found: the Preview is made and played by
                                                     # itself, unless the player shows something else by then than this
        self._spans: list[edits.Span] = []           # where every shot is in the video now
        self._line: tuple[float | None, list] = (None, [])     # the line on the timeline, and the shots it was for
        self._restore: tuple | None = None            # a saved edit waiting for its clips' analysis
        self._how = ""                               # what the search on its way is for (see _find), "" when there is none
        self._asked: list[media.Clip] = []           # ... and the clips it is about
        self._then = None                            # ... and what to do when the saved edit is open
        self._whole = True                           # ... in which nothing was missing
        self._page: tuple[dict, str] = ({}, "")      # the list of clips and the words on the first page before that
        self._origin: tuple[int, str] = (0, "")      # which edit this is, by number, and what made it (for Undo)
        self._work = ""                              # ... and the name it is saved under (see project.new_work)
        self._unkept = False                         # it couldn't be saved by itself
        self.added_note = ""                         # what the page says about clips that were added to the edit
        self.reopened: str = ""                      # what the page says about a reopened edit ("" = a new one)
        self.reopen_note: str = ""
        self.from_video: str = ""                    # the video whose edit is open, if it is one's
        self._kept: dict | None = None               # the open edit as it was last saved by itself
        self.history = undo.History()                # the steps Undo goes back over
        self._itself = False                         # what happens now is Reelcut's own doing: no step to undo
        self._hush = 0                               # several changes on their way that make one step
        self._picking = False                        # the moments are being picked again for other shot lengths
        self.preview_dir = paths.cache_dir() / "preview"
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        for old in self.preview_dir.glob("*.mp4"):
            try:
                old.unlink()
            except OSError:                    # (another program has it open: next time, then)
                pass
        self.gpu = re.sub(r", (\d+) MiB$", lambda m: f" ({round(int(m.group(1)) / 1024)} GB)", pipeline.gpu_name())

        # What there is to say now and then. It has no bar of its own under the pages: that would take its height from the
        # picture and the shots all the time.
        self.about = QLabel(f"Graphics card: {self.gpu}  ·  everything runs on this PC  ·  Reelcut {VERSION}")
        self.about.setStyleSheet("color:#9aa0a8;")
        self.news, self.news_rows = QWidget(), {}    # about an update, on the page that is open (see _place_news)
        row = QHBoxLayout(self.news)
        row.setContentsMargins(0, 0, 0, 0)
        self.update_label = QLabel("")
        self.update_label.setStyleSheet(f"color:{ACCENT.name()};")
        self.update_label.setWordWrap(True)
        row.addWidget(self.update_label, 1)
        self.update_now_btn = QPushButton("Update now")
        self.update_now_btn.setToolTip("Closes Reelcut, installs the new version (it takes a minute or two) and "
                                       "opens Reelcut again.")
        self.update_now_btn.clicked.connect(self._update_now)
        row.addWidget(self.update_now_btn)
        # It has the room that is there, and never makes a page wider.
        self.news.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        for x in (self.news, self.update_label, self.update_now_btn):
            x.hide()

        self.pages = QStackedWidget()
        self.setCentralWidget(self.pages)
        self.pages.addWidget(self._start_page())
        self.pages.addWidget(self._work_page())
        self.pages.addWidget(self._review_page())
        self.pages.currentChanged.connect(lambda i: i == 2 and self.fit_timer.start())
        self.pages.currentChanged.connect(self._place_news)
        self._place_news(0)
        self._lasting = ""                          # what is said beside the edit for as long as it is so ...
        self.told_timer = QTimer(self, singleShot=True)                     # ... and what is said for a moment goes
        self.told_timer.timeout.connect(lambda: self._tell(self._lasting))
        guard_wheel(QApplication.instance())     # the wheel scrolls the options, never changes them
        self.preview_timer = QTimer(self, singleShot=True, interval=700)
        self.preview_timer.timeout.connect(lambda: self.make_preview(autoplay=False))
        self.found_timer = QTimer(self, interval=300)                       # the first one waits until all is measured
        self.found_timer.timeout.connect(self._preview_of_found)
        self.show_timer = QTimer(self, singleShot=True, interval=100)       # a Preview waits for the mouse to be let go
        self.show_timer.timeout.connect(self._show_newest)
        self.change_timer = QTimer(self, singleShot=True, interval=30)      # follows a slider, without falling behind
        self.change_timer.timeout.connect(self._show_change)
        self._over_preview = False                  # a shot is shown before and after in the place of the Preview
        self.levels_timer = QTimer(self, interval=200)                      # the histogram follows what is shown
        self.levels_timer.timeout.connect(self._measure)
        self._measured = None                                               # ... and what it was last made of
        self.player.levels_btn.setChecked(self.settings.value("histogram", False, type=bool))
        self.settle_timer = QTimer(self, singleShot=True, interval=300)     # a slider has come to rest
        self.settle_timer.timeout.connect(self.refresh)
        self.speed_timer = QTimer(self, singleShot=True, interval=350)      # ... the one for a shot's speed
        self.speed_timer.timeout.connect(self._speed_settled)
        self.keep_timer = QTimer(self, interval=3000)                       # the open edit is saved by itself
        self.keep_timer.timeout.connect(self._keep_edit)
        self.keep_timer.start()
        self.note_timer = QTimer(self, singleShot=True, interval=100)       # a step ends when the mouse is let go
        self.note_timer.timeout.connect(self._note)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._space)
        QShortcut(QKeySequence(Qt.Key.Key_F11), self, activated=lambda: self.pages.currentIndex() == 2 and
                  self.player.full_btn.toggle())
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._leave_full_screen)
        for keys, slot in (("Ctrl+Z", self._undo), ("Ctrl+Y", self._redo), ("Ctrl+Shift+Z", self._redo)):
            QShortcut(QKeySequence(keys), self, activated=slot)
        self.resize(1500, 950)

        # Automatic updates: only in a copy installed by the setup program (see update.py).
        self.update_news.connect(self._update_news)
        self.update_ready.connect(self._show_ready)
        self.update_checked.connect(self._update_checked)
        self._update_stop: threading.Event | None = None
        self._closing = threading.Event()      # stops the button's download when Reelcut closes
        self._checking = False                 # the button's check is running
        self._update_asked = False             # the user checked or pressed "Update now": install even if not automatic
        self._reopen = False                   # open Reelcut again once the update is in
        self._one = None                       # what keeps a second Reelcut from opening (win.OnlyOne)
        self.asked_for.connect(self._come_forward)
        self._ends_at = float("-inf")          # when Windows last said that it is shutting down
        QApplication.instance().commitDataRequest.connect(self._windows_ends)
        if update.wanted():
            self._show_pending()
            if update.news:                    # what became of the last update, if it went wrong
                self._update_news(update.news)
            if self.auto_update_box.isChecked():
                self._start_updates()

    # ------------------------------------------------------------------ one window
    def as_it_was(self):
        """The window's size and place as it was left. The first time it has the size it was made for, or fills the
        screen if there is less room than that."""
        was = self.settings.value("window")
        if isinstance(was, QByteArray) and self.restoreGeometry(was):
            return
        room = self.screen().availableSize()
        if room.width() < self.width() or room.height() < self.height() + 40:       # (its title bar comes on top of it)
            self.resize(room * 0.85)                                    # (what it gets once it is made smaller)
            self.setWindowState(Qt.WindowState.WindowMaximized)

    def _remember_window(self):
        if not self.windowState() & (Qt.WindowState.WindowFullScreen | Qt.WindowState.WindowMinimized):
            self.settings.setValue("window", self.saveGeometry())

    def only_one(self, one):
        """From now on, starting Reelcut again brings this window to the front instead."""
        self._one = one
        one.listen(self.asked_for.emit)

    def _windows_ends(self, *_):
        """Windows is about to shut down: the open edit is saved at once, there may be little time left.
        (closeEvent comes next, unless another program stops the shutting down.)"""
        self._ends_at = time.monotonic()
        self._keep_edit()

    def _come_forward(self):
        if self._closing.is_set():
            return                             # (asked just before this one closed: no answer, so the new one waits and opens)
        self.setWindowState((self.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
        self.show()
        self.raise_()
        self.activateWindow()
        self._one.answer()

    # ------------------------------------------------------------------ jobs
    def run_job(self, name: str, fn, progress=None, done=None, failed=None) -> Job:
        """Runs `fn` away from the window. Once another job of the same name has taken its place, nothing is heard of
        it any more: what it still had to say could come in after the new one began, or even after it ended."""
        self.drop_job(name)
        job = Job(fn, self)

        def heard(tell):
            return lambda what: tell(what) if self.jobs.get(name) is job else None
        if progress:
            job.progress.connect(heard(progress))
        if done:
            job.done.connect(heard(done))
        job.failed.connect(heard(lambda msg: self._job_failed(name, msg, failed)))
        job.finished.connect(lambda: self._running.discard(job))
        self._running.add(job)
        self.jobs[name] = job
        job.start()
        return job

    def drop_job(self, name: str):
        """Stops a job that isn't wanted any more. Nothing is heard of it."""
        job = self.jobs.pop(name, None)
        if job is not None and job.isRunning():
            job.cancel()

    def _job_failed(self, name, msg, handler):
        if handler:
            handler(msg)
        elif msg:
            self.problem(msg)

    def problem(self, msg: str, details: Path | None = None):
        QMessageBox.warning(self, "Reelcut", f"{msg}\n\nMore details are in the log file:\n"
                                             f"{details or paths.logs_dir() / 'reelcut.log'}")

    def is_busy(self, name: str) -> bool:
        j = self.jobs.get(name)
        return j is not None and j.isRunning() and not j.cancelled()

    # ------------------------------------------------------------------ page 1: choose the clips
    def _start_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.addStretch(1)
        box = QWidget()
        box.setMinimumWidth(900)
        box.setMaximumWidth(1100)
        lay = QVBoxLayout(box)
        title = QLabel("Reelcut")
        title.setStyleSheet(f"font-size:40px; font-weight:bold; color:{ACCENT.name()};")
        lay.addWidget(title)
        sub = QLabel("Finds the best moments in your drone and action-camera clips and makes a video from them.\n"
                     "Your clips are only read, never changed.")
        sub.setStyleSheet("font-size:15px; color:#c8c8c8;")
        lay.addWidget(sub)
        lay.addSpacing(14)
        self.last_row = QFrame()                   # the edit that was open last, to carry on with
        self.last_row.setObjectName("details")
        row = QHBoxLayout(self.last_row)
        row.setContentsMargins(12, 8, 8, 8)
        self.last_label = QLabel("")
        row.addWidget(self.last_label, 1)
        self.earlier_btn = QPushButton("Earlier edits…")
        self.earlier_btn.setToolTip(f"The edits you were in before, with the changes you made in them by hand.\n"
                                    f"Reelcut keeps the last {project.EARLIER} by itself.")
        self.earlier_btn.clicked.connect(self._show_earlier)
        row.addWidget(self.earlier_btn)
        self.last_btn = QPushButton("Carry on with it")
        self.last_btn.setToolTip("Puts the edit back as you left it: the same clips, shots, order, trims and settings.\n"
                                 "Reelcut saves the open edit by itself, a few seconds after every change.")
        self.last_btn.clicked.connect(self._carry_on)
        row.addWidget(self.last_btn)
        self.add_btn = QPushButton("Add the new clips to it")
        self.add_btn.setObjectName("primary")
        self.add_btn.setToolTip("Finds the best moments of the clips that are new on the list, and puts them in the edit, "
                                "beside its own shots.\nThose stay just as they are (but if the video is to keep its length, "
                                "they make room).")
        self.add_btn.clicked.connect(self._add_new)
        row.addWidget(self.add_btn)
        self.last_row.hide()
        lay.addWidget(self.last_row)
        lay.addWidget(heading("Clips"))
        self.clip_list = ClipList()
        self.clip_list.removed.connect(self._remove_clips)
        lay.addWidget(self.clip_list, 1)
        row = QHBoxLayout()
        add_files = QPushButton("Add clips…")
        add_files.clicked.connect(self._choose_clips)
        add_folder = QPushButton("Add a folder…")
        add_folder.clicked.connect(self._choose_folder)
        remove = QPushButton("Remove")
        remove.setToolTip("Take the selected clips off the list (the files are not touched)")
        remove.clicked.connect(lambda: self._remove_clips(self.clip_list.selected_paths()))
        clear = QPushButton("Clear")
        clear.clicked.connect(lambda: self._remove_clips(list(self.clips)))
        for w in (add_files, add_folder, remove, clear):
            row.addWidget(w)
        self.subfolders = QCheckBox("Folders: include the folders inside")
        self.subfolders.setChecked(self.settings.value("subfolders", False, type=bool))
        self.subfolders.toggled.connect(lambda on: self.settings.setValue("subfolders", on))
        row.addWidget(self.subfolders)
        row.addStretch(1)
        lay.addLayout(row)
        self.clip_summary = QLabel("")
        self.clip_summary.setWordWrap(True)
        self.clip_summary.setStyleSheet("color:#c8c8c8;")
        lay.addWidget(self.clip_summary)
        self.flat_rows = QWidget()                 # a line for each camera with flat (D-Log M) clips on the list
        self.flat_lay = QVBoxLayout(self.flat_rows)
        self.flat_lay.setContentsMargins(0, 4, 0, 0)
        self.flat_rows.hide()
        lay.addWidget(self.flat_rows)
        lay.addSpacing(8)
        lay.addWidget(heading("What do you find interesting?"))
        self.interests = QPlainTextEdit(self.settings.value("interests", pipeline.DEFAULT_INTERESTS))
        self.interests.setFixedHeight(64)
        self.interests.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.interests.textChanged.connect(lambda: self._seen_timer.start())
        lay.addWidget(self.interests)
        hint = QLabel("Plain words. The AI looks for these. Changing them makes the AI look at the clips again.")
        hint.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(hint)
        lay.addSpacing(12)
        self.go_btn = QPushButton("Find the best moments")
        self.go_btn.setObjectName("primary")
        self.go_btn.clicked.connect(self.start_analysis)
        row = QHBoxLayout()
        row.addWidget(self.go_btn)
        row.addSpacing(12)
        reopen = QPushButton("Reopen a video Reelcut made…")
        reopen.setToolTip("Puts its edit back as it was, so you can change it and make the video again.\n"
                          "You can also drop the video (or its .reelcut file) into the window.")
        reopen.clicked.connect(self._choose_edit)
        row.addWidget(reopen)
        row.addStretch(1)
        self.auto_update_box = QCheckBox("Update automatically")
        self.auto_update_box.setToolTip(
            "New versions of Reelcut come from its page on GitHub: it looks twice a day, downloads a new "
            "version in the background, checks that it really comes from Reelcut, and installs it when you "
            "close Reelcut.\nApart from finding music, this is the only thing Reelcut does online.")
        self.auto_update_box.setChecked(self.settings.value("auto_update", True, type=bool))
        self.auto_update_box.toggled.connect(self._auto_update_changed)
        self.auto_update_box.setVisible(update.wanted())
        row.addWidget(self.auto_update_box)
        self.check_btn = QPushButton("Check for updates")
        self.check_btn.setObjectName("link")
        self.check_btn.setToolTip("Looks on Reelcut's GitHub page for a new version now, and downloads it if there "
                                  "is one.\nIt is installed when you close Reelcut, or straight away with “Update now”.")
        self.check_btn.clicked.connect(self._check_updates)
        self.check_btn.setVisible(update.wanted())
        row.addWidget(self.check_btn)
        row.addSpacing(12)
        self.space_btn = QPushButton("Free up space…")
        self.space_btn.setObjectName("link")
        self.space_btn.setToolTip("What Reelcut keeps on this PC (stills, preview copies, AI models), "
                                  "and clearing what can be made again")
        self.space_btn.clicked.connect(self._show_space)
        row.addWidget(self.space_btn)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(self.about)
        row.addSpacing(24)
        self.news_rows[0] = QHBoxLayout()           # (near the button that looks for an update)
        self.update_now_btn.ensurePolished()
        self.update_label.ensurePolished()
        self.news.setMinimumHeight(max(self.update_now_btn.sizeHint().height(), 2 * self.update_label.fontMetrics().height() + 4))
        self.news_rows[0].addStrut(self.news.minimumHeight())       # (its button, or two lines: nothing moves when it comes)
        row.addLayout(self.news_rows[0], 1)
        lay.addLayout(row)
        # (In the middle by room at its sides. Centred by the layout, a text in it that takes two lines would get the
        # height it needs in the whole width of the window, one line, and the buttons above it would lie on the list.)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(box)
        row.addStretch(1)
        outer.addLayout(row, 24)
        outer.addStretch(1)

        self.clips: dict[str, media.Clip] = {}
        self._last: dict | None = None             # what is known of the last edit (project.about)
        self.seen: dict[str, bool] = {}
        self.skipped_notes: list[str] = []
        self._adding = 0
        self._seen_timer = QTimer(self, singleShot=True, interval=800)
        self._seen_timer.timeout.connect(self._check_seen)
        self.setAcceptDrops(True)
        saved = self.settings.value("clips", []) or []      # (a list of one can come back as plain text)
        saved = [Path(x) for x in ([saved] if isinstance(saved, str) else saved) if x]
        if saved:
            QTimer.singleShot(0, lambda: self._add_paths(saved, quiet=True))
        QTimer.singleShot(3000, lambda: self._tidy(saved))
        self._show_clips()
        self._show_last()
        area = QScrollArea()                    # (in a window too low for all of it, it scrolls)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidgetResizable(True)
        area.setWidget(page)
        return area

    # ------------------------------------------------------------------ space
    def _tidy(self, on_list: list[Path]):
        """Clears, by itself, the stills and preview copies of clips not used for a long while
        (never those on the list), and leftovers no longer needed (see space.py)."""
        def done(freed):
            if freed:
                log.info("tidied away %s of stills and preview copies", space.size_text(freed))
        self.run_job("tidy", lambda job: space.free(keep=spacebox.kept_keys(on_list)), done=done,
                     failed=lambda msg: log.warning("tidying: %s", msg))

    def _show_space(self):
        if self.is_busy("tidy"):
            return
        self.space_btn.setEnabled(False)
        on_list = [c.path for c in self.clips.values()]

        def work(job):
            return space.usage(pipeline._remembered_model(pipeline.gpu_name())), spacebox.kept_keys(on_list)

        def done(result):
            self.space_btn.setEnabled(True)
            usage, keep = result
            if self.analysis is not None:            # the clips being edited are kept too
                keep |= {c.key for c in self.analysis.clips}

            def remove_model(name):
                server = ai.OllamaServer()
                server.start()
                server.remove(name)

            def remove_speech():
                self.said_tab.on.setChecked(False)       # (or it would be downloaded again at once)
                j = self.jobs.get("words")
                if j is not None:
                    j.wait(20000)
                words.remove_model()
            self.space_box = spacebox.SpaceBox(self, usage, keep, remove_model, remove_speech)
            self.space_box.exec()
            self.space_box = None

        def failed(msg):
            self.space_btn.setEnabled(True)
            if msg:
                self.problem(msg)
        self.run_job("space", work, done=done, failed=failed)

    def _choose_clips(self):
        start = self.settings.value("last_dir", "")
        exts = " ".join(f"*{e}" for e in sorted(media.VIDEO_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(self, "Choose clips", start, f"Video clips ({exts})")
        if files:
            self.settings.setValue("last_dir", str(Path(files[0]).parent))
            self._add_paths([Path(f) for f in files])

    def _choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder of clips", self.settings.value("last_dir", ""))
        if d:
            self.settings.setValue("last_dir", d)
            self._add_paths([Path(d)])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()
            self.clip_list.set_highlight(True)

    def dragLeaveEvent(self, e):
        self.clip_list.set_highlight(False)

    def dropEvent(self, e):
        self.clip_list.set_highlight(False)
        found = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        if not found:
            return
        e.acceptProposedAction()
        saved = next((f for f in (project.find_edit(p) for p in found if p.is_file()) if f), None)
        if saved is not None:
            self.open_edit(saved)
            return
        if self.pages.currentIndex() == 2 and not self.is_busy("render"):
            self._back()                       # new clips: back to the list, to look at them
        if self.pages.currentIndex() == 0:
            self._add_paths(found)

    def _add_paths(self, found: list[Path], quiet=False):
        """Adds dropped or chosen clips, and the clips in dropped or chosen folders. `quiet`: those of last time, as far
        as they are still there."""
        subfolders = self.subfolders.isChecked()
        interests = self._interests()
        chosen = self._flat_choices()               # flat clips are converted as was chosen for their camera before
        self._adding += 1
        self._show_clips()

        def work(job):
            clips, notes, there = [], [], paths.There()
            for p in found:
                if quiet and not there(p):
                    continue
                if p.is_dir():
                    c, skipped = media.find_clips(p, subfolders)
                    clips += c
                    notes += skipped
                elif p.suffix.lower() in media.VIDEO_EXTENSIONS:
                    try:
                        clips.append(media.probe(p))
                    except Exception as ex:   # not a video Reelcut can read
                        notes.append(f"{p.name}: {ex}")
                else:
                    notes.append(f"{p.name}: not a video clip")
            clips = [looks.convert(c, *chosen[c.camera]) if c.log and c.camera in chosen else c for c in clips]
            seen = {str(c.path): pipeline.done_before(c, interests) for c in clips}
            return clips, notes, seen

        def done(result):
            clips, notes, seen = result
            self._adding -= 1
            for c in clips:
                self.clips[str(c.path)] = c
            media.right_clocks(list(self.clips.values()))
            self.seen.update(seen)
            self.skipped_notes = notes if not quiet else []
            self._save_clips()
            self._show_clips()

        def failed(msg):
            self._adding -= 1
            self._show_clips()
            if msg:
                self.problem(msg)
        self.run_job(f"adding-{time.time()}", work, done=done, failed=failed)

    def _choose_edit(self):
        start = self.settings.value("last_dir", "")
        f, _ = QFileDialog.getOpenFileName(self, "Reopen a video Reelcut made", start,
                                           f"Videos made by Reelcut, or their edits (*.mp4 *{project.SUFFIX})")
        if f:
            self.open_edit(Path(f))

    def open_edit(self, path: Path, then=None):
        """Reopens the edit saved next to a video Reelcut made: the same clips, settings and shots. `then`: what to do
        once it is open."""
        if self.is_busy("render") or self.is_busy("analysis") or self._adding:
            QMessageBox.information(self, "Reelcut", "Wait until Reelcut has finished what it is doing, then try again.")
            return
        try:
            saved = project.load(path)
        except project.NotAnEdit as ex:
            QMessageBox.information(self, "Reelcut", str(ex))
            return
        if saved.path.parent not in (project.open_edit_file().parent, project.earlier_dir()):
            self.settings.setValue("last_dir", str(saved.path.parent))
        self._adding += 1
        self._then = then
        self._show_clips()

        def work(job):
            there = paths.There()
            found, missing = project.find_clips(saved, there)
            clips, notes = {}, list(missing)
            for i, p in found.items():
                try:
                    clips[i] = media.probe(p)
                    lut, name = saved.converted.get(i, ("", ""))
                    if lut and looks.has_cube(lut):
                        clips[i] = looks.convert(clips[i], lut, name)
                    elif lut and f"the conversion file ({name})" not in notes:
                        notes.append(f"the conversion file ({name})")
                except Exception as ex:   # not readable any more
                    notes.append(f"{p.name} ({ex})")
            song = None
            if saved.music and there(Path(saved.music)):
                try:
                    song = music.load(Path(saved.music), with_beats=True)
                except Exception as ex:
                    log.warning("music %s: %s", saved.music, ex)
            return clips, notes, song

        def done(result):
            self._adding -= 1
            clips, notes, song = result
            if not clips:
                self._show_clips()
                QMessageBox.information(self, "Reelcut", "None of the clips in this edit can be found:\n"
                                        + "\n".join(notes[:10]))
                return
            self._apply_saved(saved, clips, notes, song)

        def failed(msg):
            self._adding -= 1
            self._show_clips()
            if msg:
                self.problem(msg)
        self.run_job("open-edit", work, done=done, failed=failed)

    def _apply_saved(self, saved: project.Saved, clips: dict, notes: list[str], song):
        """Puts the saved settings in the controls, then has the clips read (seconds, when the AI
        has seen them before); _analysis_done then puts the shots back."""
        self._keep_edit()                      # (all that was changed in the edit that is open until now)
        if saved.path.parent == project.earlier_dir():
            try:
                saved.path = project.take_back(saved.path)     # (it is the last one from now on)
            except OSError:
                log.exception("could not take the earlier edit back")
        self._drop_repick()                    # (it is for the old edit)
        self.history.clear()
        self.added_note, self.strip.fresh = "", set()
        self.edit = None                       # nothing reacts to the controls while they are set
        self.analysis = None
        self.selected = None
        self._page = self.clips, self._interests()
        self.clips = {str(c.path): c for c in clips.values()}
        media.right_clocks(list(self.clips.values()))
        self._save_clips()
        self.skipped_notes = []
        self._show_clips()                     # (its buttons were off while the clips were read)
        if saved.interests:
            self.interests.setPlainText(saved.interests)
        self._set_style(saved.style)
        self._set_order_box(saved.order)
        self.settings.setValue("order", saved.order)
        self._set_target(saved.target)
        self.pin_box.blockSignals(True)
        self.pin_box.setChecked(saved.pinned)
        self.pin_box.blockSignals(False)
        self.talk_box.blockSignals(True)
        self.talk_box.setChecked(saved.talking)
        self.talk_box.blockSignals(False)
        self._show_song(song)
        self.settings.setValue("music", str(song.path) if song else "")
        mode = saved.length_mode
        if mode == "song" and song is None:    # the music is missing: keep the video's length
            mode = "target"
        {"picks": self.len_picks, "target": self.len_target, "song": self.len_song}.get(mode, self.len_picks).setChecked(True)
        (self.end_cut if saved.music_end == "cut" else self.end_fade).setChecked(True)
        self.shape_box.blockSignals(True)           # the saved shape and size, without making them the default
        self.shape_box.setCurrentIndex(max(0, self.shape_box.findData(shape.of(*saved.size))))
        self.shape_box.blockSignals(False)
        self._size_labels()
        self.size_box.blockSignals(True)
        self.size_box.setCurrentIndex(0 if min(saved.size) >= 2160 else 1)      # (a square one in 4K is 2160 x 2160)
        self.size_box.blockSignals(False)
        self._set_titles(saved.titles)
        if saved.subtitles and words.ready():       # (they need the text; without its AI, see the note below)
            self.said_tab.on.setChecked(True)
        for name, box in self._subtitle_boxes().items():
            box.blockSignals(True)
            box.setChecked(name in saved.subtitles)
            box.blockSignals(False)
        i = self.codec_box.findData(saved.codec)
        if i >= 0:                                  # (nor the saved codec)
            self.codec_box.blockSignals(True)
            self.codec_box.setCurrentIndex(i)
            self.codec_box.blockSignals(False)
        self.settings.setValue("colour", saved.colour)
        self.even_box.setChecked(saved.even_light)
        self.steady_box.blockSignals(True)          # as in the saved video, without changing the default
        self.steady_box.setChecked(saved.steady)
        self.steady_box.blockSignals(False)
        self.hold_box.blockSignals(True)            # (the same for holding the exposure)
        self.hold_box.setChecked(saved.hold_exposure)
        self.hold_box.blockSignals(False)
        self.beat_box.blockSignals(True)            # (the same for the cuts on the beat)
        self.beat_box.setChecked(saved.on_beat)
        self.beat_box.blockSignals(False)
        for box, on in ((self.slow_box, saved.slow_motion), (self.fast_box, saved.speed_up),
                        (self.beat_speed_box, saved.beat_speed),
                        (self.rate_box, saved.slow_high_rate),
                        (self.rate_talk_box, saved.slow_speech)):     # (and the speeds)
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
        self._set_nudge(saved.beat_offset, saved.bar_shift)
        if any(c.audio for c in clips.values()):    # (with drone clips alone it makes no difference)
            self.sound_box.blockSignals(True)
            self.sound_box.setCurrentIndex(max(0, self.sound_box.findData(saved.clip_sound)))
            self.sound_box.blockSignals(False)
            self.settings.setValue("clip_sound", saved.clip_sound)
        if saved.music and song is None:
            notes.append(f"the music ({Path(saved.music).name})")
        g = saved.grade
        if g.strength(looks.OWN) is not None and not looks.has_cube(g.lut):
            notes.append(f"the colour file ({g.lut_name or 'your own .cube file'})")
            g = replace(g.with_look(looks.OWN, None), lut="", lut_name="")
        self._set_grade(g)
        found = {i: c.path for i, c in clips.items()}
        self._restore = (saved, found, notes)
        s = self._to_look_for()
        self.settings.setValue("interests", s.interests)
        # (One of drone clips only has nothing to keep as it was: clips filmed by hand that are added to it are new.)
        by_hand = any(not c.is_drone for c in self.clips.values())
        self._find(list(self.clips.values()), replace(s, as_before=saved.before_talking,
                                                      before_views=saved.before_views and by_hand))

    def _restore_edit(self, a: pipeline.Analysis):
        saved, found, notes = self._restore
        self._restore = None
        base = edits.from_analysis(a, style=saved.style)
        self.edit, kept = project.restore(base, a.clips, saved, found, project.analysis_context(a))
        mine = saved.path == project.open_edit_file()        # the open edit, saved by itself
        # (With something missing it is another one, once anything is changed in it: the whole one then stays as well.)
        self._work = saved.work if mine and not notes else project.new_work()
        self.from_video = saved.video
        self.reopened = "Your last edit" if mine else f"Reopened {saved.video or saved.path.name}"
        self._sync_edit()
        sorted_now = self.edit.order != saved.order          # (its shots would go in another order now: they keep theirs)
        self._set_order_box(self.edit.order)
        edits.tell_length(self.edit)
        edits.correct_light(self.edit, self.lights)
        self._show_size()
        self.refresh()
        text = []
        if notes:
            text.append("not found, so left out: " + ", ".join(notes[:4]) + (" …" if len(notes) > 4 else ""))
        if kept:
            text.append(f"{kept} shot{'s' if kept != 1 else ''} kept just as {'you left them' if mine else 'in the video'} "
                        f"(the AI's moments have changed since)")
        if saved.before_talking and not a.scorer.ground and any(c.audio and not c.is_drone for c in a.clips):
            text.append("an older Reelcut chose its moments, without the parts where someone talks to the camera: to have "
                        "them chosen anew, go back to the clips and start again")
        elif a.settings.before_views:
            text.append("an older Reelcut chose its moments, and didn't tell good views filmed by hand from dull ones: to have "
                        "them chosen anew, go back to the clips and start again")
        if saved.subtitles and not self.said_tab.on.isChecked():
            text.append("it has subtitles: to have them again, tick “Show what is said, as text” on the tab Speech")
        if sorted_now:
            how = dict(ORDERS)[saved.order]
            text.append(f"its shots are in the order they had; Reelcut would sort them differently now: to have that, choose “{how}” "
                        f"as the order")
        self.reopen_note = "; ".join(text)
        self._quiet_speeds = saved.quiet_speeds
        self._whole = not notes
        self._note()
        # What is saved of it already stays as it is until something is changed: with a clip not found
        # (its disk is off, say), saving at once would drop that clip's shots for good.
        self._kept = self._edit_now()

    # ------------------------------------------------------------------ the open edit, kept safe
    def _snapshot(self, video: Path, shots: list, credit: str = "") -> dict:
        """The open edit, as it is saved next to `video` (made of `shots`), or by itself."""
        return project.snapshot(self.edit, self.analysis.clips, self.analysis.settings.interests,
                                self.song.path if self.song else None, self._video_size(), self.codec_box.currentData(),
                                self.settings.value("colour", "hdr"), video, shots, clip_sound=self._sound_mode(),
                                music_credit=credit, beat_offset=self.beat_offset_box.value(),
                                bar_shift=self.bar_shift, titles=self._titles(),
                                subtitles=self._subtitles())

    def _edit_now(self) -> dict | None:
        """The open edit, to compare with what was saved last."""
        if self.edit is None or self.analysis is None or not self.edit.shots:
            return None
        data = self._snapshot(Path(self.from_video), [])
        data.pop("saved")
        return {**data, "work": self._work}

    def _keep_edit(self):
        """Saves the open edit by itself when something in it changed (every 3 seconds, and on closing),
        so that closing Reelcut, an update or a crash loses nothing. The first page offers it again."""
        try:
            now = self._edit_now()
            if now is None or now == self._kept:
                return
            project.keep_open({**now, "saved": datetime.now().isoformat(timespec="seconds")})
            self._kept, self._unkept = now, False
        except Exception:                      # never in the way of the work (and tried again in 3 seconds)
            if not self._unkept:
                log.exception("could not save the open edit")
            self._unkept = True

    def _show_last(self):
        """The row about the last edit on the first page, if there is one, and the ones before it."""
        got = self._last = project.about(project.open_edit_file())
        before = self._another(got) or any(project.earlier_dir().glob(f"*{project.SUFFIX}"))
        self.earlier_btn.setVisible(before)
        open_now = self.edit is not None and self.analysis is not None
        self.last_row.setVisible(open_now or got is not None or before)
        for x in (self.last_label, self.last_btn, self.add_btn):
            x.setVisible(open_now or got is not None)
        if not open_now and got is None:
            return
        # (The open one may be another than the one saved last: a video's, say, in which nothing was changed yet.)
        n, m, length, which = (
            (len(self.edit.active()), len(self.analysis.clips), self.edit.total(),
             _which([str(c.path) for c in self.analysis.clips], self.title_edit.text()))
            if open_now else (got["shots"], got["clips"], got["length"], _which(got["paths"], got["title"])))
        text = (f"<b>{'The edit you were in' if open_now else 'Your last edit'}</b>: {n} shot{'s' if n != 1 else ''} from "
                f"{m} clip{'s' if m != 1 else ''}, {mmss(length)} long")
        which = html.escape(which if open_now else f"{which}  ·  changed {_day(got['saved'])}", quote=False)
        self.last_label.setText(f"{text}<br><span style='color:#9aa0a8'>{which}</span>")
        self.last_btn.setText("Back to it" if open_now else "Carry on with it")
        self._show_new()

    def _another(self, last: dict | None) -> bool:
        """Whether the edit that was saved last (project.about) is another than the one that is open, with something
        changed in it by hand. (An edit that is opened isn't saved before anything is changed in it.)"""
        return self.edit is not None and last is not None and last["work"] != self._work and last["changed"]

    def _show_earlier(self):
        menu = self._earlier_edits()
        self.keep_timer.stop()                 # (the files stay where they are while it is open)
        menu.exec(self.earlier_btn.mapToGlobal(QPoint(0, self.earlier_btn.height())))
        self.keep_timer.start()

    def _earlier_edits(self) -> QMenu:
        """The edits one was in before, to go on with one of them."""
        self._keep_edit()
        menu, got, last = QMenu(self), project.earlier(), project.about(project.open_edit_file())
        if self._another(last):
            got = sorted([{**last, "file": project.open_edit_file()}, *got], key=lambda a: a["saved"], reverse=True)
        for a in got:
            n, m = a["shots"], a["clips"]
            text = (f"{_which(a['paths'], a['title'])}  ·  {n} shot{'s' if n != 1 else ''} from {m} clip{'s' if m != 1 else ''}, "
                    f"{mmss(a['length'])} long  ·  {_day(a['saved'])}")
            act = menu.addAction(text.replace("&", "&&"))
            act.triggered.connect(lambda _=False, f=a["file"]: self.open_edit(f))
        if menu.isEmpty():
            menu.addAction("None of them can be read").setEnabled(False)
        return menu

    def _show_new(self):
        """Clips on the list that the last edit isn't made of can be added to it."""
        n = len(self._new_clips())
        self.add_btn.setVisible(n > 0)
        self.add_btn.setText(f"Add the {n} new clips to it" if n != 1 else "Add the new clip to it")
        for b in (self.earlier_btn, self.last_btn, self.add_btn):
            b.setEnabled(not self._adding)

    def _new_clips(self) -> list[media.Clip]:
        """The clips on the list that aren't in the edit: the one that is open, or else the last one."""
        if self.edit is not None and self.analysis is not None:
            there = {c.path for c in self.analysis.clips}
        elif self._last is not None:
            there = {Path(x) for x in self._last["paths"]}
        else:
            return []
        return [c for c in self.clips.values() if c.path not in there]

    def _carry_on(self):
        """Back to the edit that is still open, or to the one that was open when Reelcut last closed."""
        if self.edit is not None and self.analysis is not None:
            media.right_clocks(self.analysis.clips)     # (other clips on the list may have told something else)
            self.pages.setCurrentIndex(2)
        else:
            self._open_last()

    def _open_last(self, then: str = ""):
        """Opens the last edit again. Clips that were put on the list since then stay on it; with `then` they come into
        the edit at once ("add"), or the edit is of just the clips on the list from now on ("keep")."""
        def go_on():
            listed, text = self._page
            if then == "keep":
                self.clips = listed
                self.interests.setPlainText(text)
            else:
                self.clips = {**listed, **self.clips}
            self._save_clips()
            self._show_clips()
            if then and not self._whole:
                # (To go on would lose the shots of a clip that can't be found just now, as its disk is off, say.)
                self.reopen_note += ("; nothing else has been done yet: to go on without it, go back to the clips and press "
                                     "the button again")
                self._show_folder()
                self._note()
            elif then:
                (self._add_new if then == "add" else self._keep_changes)()
        self.open_edit(project.open_edit_file(), go_on)

    def _remove_clips(self, paths: list[str]):
        for p in paths:
            self.clips.pop(p, None)
        self._save_clips()
        self._show_clips()

    def _save_clips(self):
        self.settings.setValue("clips", list(self.clips))

    def _interests(self) -> str:
        return self.interests.toPlainText().strip() or pipeline.DEFAULT_INTERESTS

    def _check_seen(self):
        clips, interests = list(self.clips.values()), self._interests()

        def done(seen):
            self.seen.update(seen)
            self._show_clips()
        self.run_job("seen", lambda job: {str(c.path): pipeline.done_before(c, interests) for c in clips}, done=done)

    def _show_clips(self):
        clips = sorted(self.clips.values(), key=lambda c: (c.recorded, c.name))
        self.clip_list.set_clips(clips, self.seen)
        self.go_btn.setEnabled(not self._adding)        # wait until every clip has been read
        self._show_new()
        if self._adding:
            text = "Reading the clips…"
        elif not clips:
            text = ""
        else:
            total = sum(c.duration for c in clips)
            new = [c for c in clips if not self.seen.get(str(c.path))]
            text = f"<b>{len(clips)} clip{'s' if len(clips) != 1 else ''}</b>, {pipeline.minutes(total)} of footage."
            if len(new) < len(clips):
                text += f" The AI has seen {len(clips) - len(new)} of them before and won't look at those again."
            if new:
                text += (f" For {'the other' if len(new) < len(clips) else 'these'} {len(new)} it needs about "
                         f"{pipeline.minutes(sum(c.duration for c in new))} on this graphics card.")
        if self.skipped_notes:
            text += (f"<br><span style='color:#e0a35f'>Not added: "
                     f"{'; '.join(self.skipped_notes[:4])}{' …' if len(self.skipped_notes) > 4 else ''}</span>")
        self.clip_summary.setText(text)
        self._show_flat(clips)

    # ------------------------------------------------------------------ flat (D-Log M) footage
    def _flat_choices(self) -> dict[str, tuple[str, str]]:
        """What was chosen for each camera's flat clips: (the conversion file's copy, its name), or
        ("", "") for "as filmed"."""
        try:
            kept = json.loads(self.settings.value("flat", "{}"))
            return {cam: (lut, name) for cam, (lut, name) in kept.items() if not lut or looks.has_cube(lut)}
        except (ValueError, TypeError, AttributeError):
            return {}

    def _show_flat(self, clips: list[media.Clip]):
        while self.flat_lay.count():
            self.flat_lay.takeAt(0).widget().deleteLater()
        cameras: dict[str, list[media.Clip]] = {}
        for c in clips:
            if c.log:
                cameras.setdefault(c.camera, []).append(c)
        self.flat_rows.setVisible(bool(cameras))
        choices = self._flat_choices()
        for name, flat in cameras.items():
            n, used = len(flat), {c.conversion_name for c in flat if c.conversion}
            waiting = not used and name not in choices
            what = f"<b>{n} clip{'s' if n != 1 else ''} in {flat[0].log}</b>" + (f" ({name})" if name else "")
            if used:
                text = f"{what}: turned into normal colour with “{', '.join(sorted(used))}”."
            elif not waiting:
                text = f"{what}: used as filmed, flat and greyish."
            else:
                text = (f"{what}: a flat, greyish colour meant to be converted. Choose DJI's conversion file for this "
                        f"camera, “{flat[0].log} to Rec.709” (free at <a style='color:{ACCENT.name()}' "
                        f"href='https://www.dji.com/lut'>dji.com/lut</a>), and Reelcut turns "
                        f"{'them' if n != 1 else 'it'} into normal colour.")
            row = QFrame()
            row.setObjectName("details")
            lay = QHBoxLayout(row)
            lay.setContentsMargins(10, 8, 10, 8)
            label = QLabel(text)
            label.setWordWrap(True)
            label.setOpenExternalLinks(True)
            lay.addWidget(label, 1)
            choose = QPushButton("Change…" if used else "Choose the file…")
            choose.clicked.connect(lambda _, n=name: self._choose_flat(n))
            lay.addWidget(choose)
            if used or waiting:
                leave = QPushButton("Use as filmed")
                leave.clicked.connect(lambda _, n=name: self.use_flat(n, None))
                lay.addWidget(leave)
            self.flat_lay.addWidget(row)

    def _choose_flat(self, camera_name: str):
        path, _ = QFileDialog.getOpenFileName(self, "Choose the conversion file", self.settings.value("look_folder", ""),
                                              "Colour look-up tables (*.cube)")
        if path:
            self.use_flat(camera_name, Path(path))

    def use_flat(self, camera_name: str, path: Path | None):
        """Converts this camera's flat clips with a .cube file, or (None) uses them as filmed. Remembered
        for the camera."""
        lut, name = "", ""
        if path is not None:
            try:
                lut, name = looks.add_cube(path), path.stem
            except (looks.BadCube, OSError) as ex:
                self.problem(f"“{path.name}” can't be used to convert the clips: {ex}.")
                return
            self.settings.setValue("look_folder", str(path.parent))
        self.settings.setValue("flat", json.dumps({**self._flat_choices(), camera_name: (lut, name)}))
        for p, c in self.clips.items():
            if c.log and c.camera == camera_name:
                self.clips[p] = looks.convert(c, lut, name)
                self.seen.pop(p, None)            # in other colours it is a new clip to the AI
        self._show_clips()
        self._check_seen()

    # ------------------------------------------------------------------ page 2: working
    def _work_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.addStretch(1)
        box = QWidget()
        box.setFixedWidth(720)
        lay = QVBoxLayout(box)
        self.work_title = QLabel("Getting started…")
        self.work_title.setStyleSheet("font-size:22px; font-weight:bold;")
        lay.addWidget(self.work_title)
        self.work_bar = QProgressBar()
        self.work_bar.setRange(0, 1000)
        self.work_bar.setTextVisible(False)
        self.work_bar.setFixedHeight(14)
        lay.addWidget(self.work_bar)
        self.work_detail = QLabel("")
        self.work_detail.setStyleSheet("font-size:14px; color:#c8c8c8;")
        lay.addWidget(self.work_detail)
        self.work_proxies = QLabel("")
        self.work_proxies.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.work_proxies)
        self.work_note = QLabel("")
        self.work_note.setWordWrap(True)
        self.work_note.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.work_note)
        lay.addSpacing(10)
        stop = QPushButton("Stop")
        stop.clicked.connect(self.stop_analysis)
        lay.addWidget(stop, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addSpacing(10)
        tip = QLabel("You can stop at any time: next time Reelcut carries on where it stopped.")
        tip.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(tip)
        outer.addWidget(box, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch(2)
        return page

    def start_analysis(self):
        """The big button: a new edit of the clips on the list. When the one there is has changes made by hand, it is
        asked first whether they are to stay."""
        if self._adding:
            return
        if not self.clips:
            QMessageBox.information(self, "Reelcut", "Drop some clips or a folder of clips into the window first, "
                                                      "or use Add clips… or Add a folder….")
            return
        what = self._keep_or_not()
        if what == "keep" and self.edit is not None:
            self._keep_changes()
        elif what:                             # ("keep": of an edit that isn't open; "back": nothing is new)
            {"keep": lambda: self._open_last("keep"), "back": self._carry_on, "afresh": self._afresh}[what]()

    def _afresh(self):
        """A new edit of the clips on the list: everything is chosen by Reelcut."""
        self.settings.setValue("interests", self._interests())
        # (A reopened edit may have shown it otherwise. The tick itself follows when the moments are found.)
        self._find(list(self.clips.values()), replace(self._to_look_for(), talking=self._talking_too()))

    def _talking_too(self) -> bool:
        """Whether a new edit has the parts in which someone talks to the camera, whole."""
        return self.settings.value("talking", True, type=bool)

    def _to_look_for(self) -> pipeline.Settings:
        """What the moments are chosen by, as the controls say now."""
        return pipeline.Settings(interests=self._interests(), shot_lengths=self.style.lengths,
                                 talking=self.talk_box.isChecked())

    def _against_the_list(self) -> tuple[int, int, str]:
        """How the list differs from the edit there is: how many clips are new on it, how many of the edit's aren't on
        it any more, and what else would make Reelcut choose other moments (in words)."""
        here = {c.path: c for c in self.clips.values()}
        a = self.analysis if self.edit is not None else None
        there = {c.path: c for c in a.clips} if a is not None else {Path(x): None for x in self._last["paths"]}
        changed = [(c, here[p]) for p, c in there.items() if c is not None and p in here and here[p].key != c.key]
        other = ""
        if self._interests() != (a.settings.interests if a is not None else self._last["interests"]):
            other = "You changed what to look for."
        elif any(c.conversion == x.conversion for c, x in changed):
            other = "Some of its clips have changed on the disk."
        elif changed:
            other = "Some of its clips are turned into normal colour in another way now."
        elif a is not None and not self._picks_are_right():
            other = "You changed how the moments are chosen."
        elif a is not None and not a.scorer.ground and any(c.audio and not c.is_drone for c in a.clips):
            other = "An older Reelcut chose its moments, without the parts where someone talks to the camera."
        return len(here.keys() - there.keys()), len(there.keys() - here.keys()), other

    def _keep_or_not(self) -> str:
        """What the big button does when there is an edit already: "afresh", without asking if nothing in it was
        changed by hand, or none of its clips is on the list any more; "keep" the changes, "back" to it as nothing is new,
        or "" (nothing at all)."""
        open_now = self.edit is not None and self.analysis is not None
        if not open_now and self._last is None:
            return "afresh"
        if open_now:                           # (its title and colours stay on their page anyway)
            n = sum(map(edits.touched, self.edit.shots))
            own = ["the order of the shots"] if self.edit.order == "custom" else []
            pinned, there = self._pinned(), len(self.analysis.clips)
        else:
            n, own, pinned, there = self._last["by_hand"], self._last["own"], self._last["pinned"], len(self._last["paths"])
        new, gone, other = self._against_the_list()
        if not (n or own) or gone == there:
            return "afresh"
        mine = listed([f"{n} shot{'s' if n != 1 else ''}"] * (n > 0) + own, "and")
        text = [f"In {'the edit that is open' if open_now else 'your last edit'}, you changed {mine} by hand."]
        if new:
            text.append(f"{new} clip{'s' if new != 1 else ''} on the list {'are' if new != 1 else 'is'} new.")
        if gone:
            text.append(f"{gone} of its clips {'are' if gone != 1 else 'is'}n't on the list any more.")
        if other:
            text.append(other)
        keep = "Keep my changes"
        if len(text) == 1:
            keep = "Back to it" if open_now else "Carry on with it"
            what = "Nothing on this page has changed since, so it stays as it is."
        elif other or pinned:
            what = ("The shots you changed stay just as you made them, and those you left out stay out. "
                    + ("The video keeps its length: " if pinned and not other else "") + "Reelcut chooses the others anew.")
        else:
            what = " ".join(
                [f"Its shots stay as they are, and the best moments of the new clip{'s' if new != 1 else ''} are added."] * (new > 0)
                + [f"The shots of the clip{'s' if gone != 1 else ''} that {'are' if gone != 1 else 'is'}n't on the list go"
                   + ("." if new else ", the others stay as they are.")] * (gone > 0))
        return self._ask("Keep the changes you made?", " ".join(text), [
            ("keep" if len(text) > 1 else "back", keep, what),
            ("afresh", "Start afresh", "Reelcut chooses all the shots anew. " + (
                "Undo brings this edit back, and it stays on the first page, under “Earlier edits”." if open_now else
                "Your last edit stays on the first page, under “Earlier edits”."))])

    def _ask(self, title: str, text: str, answers: list[tuple[str, str, str]]) -> str:
        return AskBox(self, title, text, answers).ask()

    def _add_new(self):
        """The clips that are new on the list come into the edit: its own shots stay just as they are."""
        if self._adding:
            return
        if self.edit is None or self.analysis is None:
            self._open_last("add")
            return
        a, new = self.analysis, self._new_clips()
        if not new:                            # (its clips had only moved, say)
            self.added_note = "All the clips on the list were in it already"
            self._show_folder()
            self.pages.setCurrentIndex(2)
            return
        # (The words are the edit's own, whatever the page says now: for others, its clips had to be looked at again.)
        s = replace(a.settings, shot_lengths=self.style.lengths, talking=self.talk_box.isChecked())
        self._find(a.clips + new, s, "stay" if self._picks_are_right() else "carry")

    def _keep_changes(self):
        """The edit is made of the clips on the list from now on, and what was set by hand in it stays."""
        new, gone, other = self._against_the_list()
        if not new and not gone and not other:
            self._carry_on()
            return
        s, before = self._to_look_for(), self.analysis
        if not before.scorer.ground:           # (an older Reelcut didn't have the choice)
            s = replace(s, talking=self._talking_too()) if other else replace(s, as_before=before.settings.as_before)
        if not other:                          # (its shots stay as they are, so its moments have to as well)
            s = replace(s, before_views=before.settings.before_views)
        self.settings.setValue("interests", s.interests)
        left = any(s.clip.path in {c.path for c in self.clips.values()} for s in self.edit.active())
        self._find(list(self.clips.values()), s, "stay" if left and not other else "carry")

    def _find(self, clips: list[media.Clip], s: pipeline.Settings, how: str = "new"):
        """Has the best moments of these clips found, for a "new" edit (or the one in _restore), or for the edit that is
        open: then all its shots "stay" as they are, or what was set by hand in it is to "carry" over to other moments."""
        if self._restore is None:
            self._then = None                  # (it was for an edit that couldn't be opened)
        self._note()                           # (what was changed last is a step of its own)
        self._drop_repick()                    # (the moments are picked for the style as it is now anyway)
        known = {c.key: c for c in self.analysis.clips} if how != "new" else {}
        clips = [known.get(c.key, c) for c in clips]        # (its shots are told by it: a clip read anew is still the same)
        clips.sort(key=lambda c: (c.recorded, c.name))
        self._how, self._asked = how, clips
        self.clips.update({str(c.path): c for c in clips})  # (what the edit is made of is on the list too)
        self._save_clips()
        self.work_title.setText("Reading the clips…")
        self.work_detail.setText("")
        self.work_proxies.setText("")
        self.work_note.setText(f"Everything runs on this PC, on the {self.gpu}."
                               + (" What you changed in your edit stays." if how != "new" else ""))
        self.work_bar.setValue(0)
        self.pages.setCurrentIndex(1)
        self._t0 = time.time()

        def work(job):
            a = pipeline.analyse_clips(clips, s, say=lambda t: job.progress.emit(("say", t)),
                                       progress=lambda *p: job.progress.emit(("progress",) + p),
                                       cancel=job.cancelled, server=self.server)
            self.server.stop()      # frees the graphics card; it starts again by itself if needed
            return a
        def done(a):
            if job.cancelled():                # (stopped at the last moment)
                self._analysis_failed("")
            else:
                self._analysis_done(a)
        job = self.run_job("analysis", work, self._analysis_progress, done, self._analysis_failed)
        self.start_proxies(clips)
        self.start_light(clips)

    def start_light(self, clips: list[media.Clip]):
        """Measures the light in the clips not measured before (about 4 s per 80 s of 4K), and
        reads the camera's own record of every frame where there is one (DJI drones; half a second
        a clip), for holding the exposure steady within shots."""
        self.drop_job("light")                 # (it was for other clips)
        self.light_progress = None
        for c in clips:
            got = light.cached(c)
            if got is not None:
                self.lights[c.key] = got
            if c.key not in self.cameras and camera.known(c):
                self.cameras[c.key] = camera.read(c)
        todo = [c for c in clips if (c.key not in self.lights and light.measurable(c)) or c.key not in self.cameras]
        if not todo:
            return

        def work(job):
            for i, c in enumerate(todo):
                if job.cancelled():
                    raise media.Cancelled
                job.progress.emit((i, len(todo), None))
                got = light.measure(c, cancel=job.cancelled)
                job.progress.emit((i + 1, len(todo), (c.key, got, camera.read(c))))

        def progress(p):
            done, total, got = p
            if got:
                if got[1] is not None:
                    self.lights[got[0]] = got[1]
                self.cameras[got[0]] = got[2]
                if got[2] is not None and self.edit is not None and \
                        any(s.clip.key == got[0] for s in self.edit.shots):
                    self._views_changed = True     # where the camera pointed: may change the choice
            self.light_progress = (done, total)
            if self.edit is not None and (done == total or done % 4 == 0):
                self._after_light()            # the corrections fill in as the clips are measured
            elif self.edit is not None:
                self._light_note()

        def done(_):
            self.light_progress = None
            self._after_light()
            self._exact_speeds()

        def failed(msg):
            self.light_progress = None
            if msg:
                log.warning("light: %s", msg)
                self._after_light()
                self._exact_speeds()
        self.run_job("light", work, progress, done, failed)

    def start_proxies(self, clips: list[media.Clip]):
        """Makes the small preview copies, then listens for speech in them (sound.py: a fifth of a second
        a clip) and follows the picture in them to find shots that shake (steady.py: about a fifth of a
        second per second of footage, on the processor)."""
        for c in clips:
            if c.key not in self.motions:
                got = steady.cached(c)
                if got is not None:
                    self.motions[c.key] = got
        todo = [c for c in clips if c.key not in self.motions]
        self.motion_progress = (0, len(todo)) if todo else None
        for c in clips:
            if c.key not in self.standouts:
                got = standout.cached(c)
                if got is not None:
                    self.standouts[c.key] = got
        looks = [c for c in clips if c.key not in self.standouts]
        for c in clips:
            if c.key not in self.speeches:
                got = sound.known(c)
                if got is not None:
                    self.speeches[c.key] = got
        listen = {c.key for c in clips if c.key not in self.speeches}
        self._listening = bool(listen)
        self._stop_words()
        self._listed, self._copied, self._words_note = [c for c in clips if c.audio], False, ""

        def work(job):
            finder = None
            for i, c in enumerate(clips):
                if job.cancelled():
                    raise media.Cancelled
                job.progress.emit((i, len(clips)))
                try:
                    proxies.make(c, cancel=job.cancelled)
                except media.Cancelled:
                    raise
                except Exception as ex:          # (the other clips still get theirs)
                    log.warning("copies: %s", ex)
                    continue
                if c.key not in listen:
                    continue
                try:
                    finder = finder or sound.SpeechFinder()
                    job.progress.emit(("speech", c.key, sound.speech(c, finder, job.cancelled)))
                except media.Cancelled:
                    raise
                except Exception as ex:          # (the video still gets its sound: it listens again then)
                    log.warning("speech: %s", ex)
                    if finder is None:           # the speech finder can't be downloaded or opened
                        listen.clear()
            job.progress.emit((len(clips), len(clips)))
            if self._listening:
                job.progress.emit(("listened", None, None))
            job.progress.emit(("copied", None, None))
            for i, c in enumerate(todo):
                if job.cancelled():
                    raise media.Cancelled
                try:
                    got = steady.measure(c, cancel=job.cancelled)
                except media.Cancelled:
                    raise
                except Exception as ex:          # a clip that can't be followed is left as filmed
                    log.warning("steady: %s: %s", c.name, ex)
                    got = None
                job.progress.emit(("motion", i + 1, len(todo), c.key, got))
            for c in looks:
                # What stands out where (for a tall or square video): a second or two a clip.
                if job.cancelled():
                    raise media.Cancelled
                try:
                    job.progress.emit(("standout", c.key, standout.measure(c, cancel=job.cancelled)))
                except media.Cancelled:
                    raise
                except Exception as ex:
                    log.warning("standout: %s: %s", c.name, ex)

        def done(_):
            self.motion_progress = None
            # How the picture moves in each clip decides the speeds: Reelcut's choice is made again
            # (but not in a reopened edit, which shows the video as it was made until something changes).
            with self._by_itself():
                if todo:
                    self._speeds_anew()
                else:
                    self.refresh()

        def failed(msg):
            if msg:
                log.warning("proxies: %s", msg)
            self.motion_progress = None
            self._listening = False
            self._keep_telling("")
            self.refresh()
        self.run_job("proxies", work, self._proxy_progress, done, failed)

    def _proxy_progress(self, p):
        if p[0] == "speech":
            self.speeches[p[1]] = p[2]
            return
        if p[0] == "listened":
            # Shots without speech may be slowed now (but nothing changes by itself in a reopened edit).
            self._listening = False
            with self._by_itself():
                self._speeds_anew()
            self._heard_at_speeds()
            return
        if p[0] == "copied":
            self._copied = True
            self._write_words()
            return
        if p[0] == "standout":
            self.standouts[p[1]] = p[2]
            if self.edit is not None and shape.of(*self._video_size()) != "wide":
                self.refresh()
            return
        if p[0] == "motion":
            _, i, n, key, got = p
            if got is not None:
                self.motions[key] = got
            self.motion_progress = (i, n)
            if self.pages.currentIndex() == 1:
                self.work_proxies.setText(f"Small preview copies of the clips: all made  ·  "
                                          f"checking them for shake: {i} of {n}")
            self.refresh()
            return
        i, n = p
        self._copy_made()
        text = ("Small preview copies of the clips: all made" if i >= n else
                f"Making small preview copies of the clips at the same time: {i + 1} of {n}")
        self.work_proxies.setText(text)
        self._keep_telling(f"Making preview copies of the clips: {i + 1} of {n}" if i < n else "")

    # ------------------------------------------------------------------ what is said, as text
    def _stop_words(self):
        if self.is_busy("words"):
            self.jobs["words"].cancel()
        self._words_run = self._words_at = None

    def _words_turned(self, on: bool):
        self.settings.setValue("write_words", on)
        self.said_tab.body.setVisible(on)
        self.player.said.clear()
        self.player.said.setVisible(on)
        self.picture_split.fit()
        self._words_note = ""
        if on:
            self._write_words()
        else:
            self._stop_words()
            self._show_words()
        if self.said_tab.in_picture.isChecked():
            self._said_anew(True)

    def _write_words(self):
        """Writes down what is said in the clips on the page (words.py), on the processor and away from the
        window. Begins once the small copies are made: they are quicker to read than the originals."""
        if not self.said_tab.on.isChecked():
            return
        for c in self._listed:
            if c.key not in self.words:
                got = words.known(c)
                if got is not None:
                    self.words[c.key] = got
        todo = [c for c in self._listed if c.key not in self.words]
        if not todo or not self._copied:
            self._show_words()
            return

        def work(job):
            if not words.ready():
                job.progress.emit(("download", 0, words.SIZE))
                words.download(lambda n, total: job.progress.emit(("download", n, total)), job.cancelled)
            writer, missed = None, []
            for i, c in enumerate(todo):
                if job.cancelled():
                    raise media.Cancelled
                job.progress.emit(("clip", i, len(todo)))
                try:
                    if writer is None and sound.clear_speech(c, cancel=job.cancelled):      # (nothing to load for silent clips)
                        writer = words.Writer()
                    job.progress.emit(("words", c, words.write_down(c, writer, job.cancelled)))
                except media.Cancelled:
                    raise
                except Exception as ex:                  # (the other clips still get theirs)
                    log.exception("words: %s", c.name)
                    missed.append(f"{short_name(c)} ({ex})")
            return missed

        # What a run has to say can come in just after it has ended, or after another one has begun.
        run = self._words_run = object()

        def progress(p):
            if self._words_run is run:
                if p[0] == "words":
                    self.words[p[1].key] = p[2]
                else:
                    self._words_at = p
                self._show_words()

        def done(missed):
            if self._words_run is not run:
                return
            self._words_at = None
            self._words_note = f"This could not be written down for {listed(missed)}." if missed else ""
            self._show_words()
            self._said_anew()

        def failed(msg):
            if self._words_run is not run:
                return
            self._words_at = None
            self._words_note = msg
            self._show_words()
        self._words_note = ""
        self._words_at = ("clip", 0, len(todo))
        self.run_job("words", work, progress, done, failed)
        self._show_words()

    def _show_words(self):
        """The Speech tab: how far it has come, and the lines."""
        tab, e = self.said_tab, self.edit
        on, at, done = tab.on.isChecked(), self._words_at, None
        if not on:
            note = ("An AI on this PC writes down what is said in the clips, with the times. It knows 25 European "
                    "languages, English and Finnish among them.")
            if not words.ready():
                note += f" The first time, it is downloaded ({words.SIZE / 1e6:.0f} MB)."
        elif self._words_note:
            note = self._words_note
        elif at is not None and at[0] == "download":
            note = f"Downloading the speech AI (only the first time): {at[1] / 1e6:.0f} of {at[2] / 1e6:.0f} MB"
            done = at[1] / at[2]
        elif at is not None:
            note = f"Writing down what is said: clip {at[1] + 1} of {at[2]}"
            done = at[1] / at[2]
        elif self._listed and not self._copied:
            note = "It begins when the small preview copies of the clips are made."
        elif not self._listed:
            note = "None of these clips has sound of its own."
        else:
            note = ""
        tab.set_state(note, done)
        if e is None or not on:
            tab.set_rows([], "")
            return
        busy = at is not None or not self._copied
        if tab.in_video.isChecked():
            rows = words.in_video(e.active(), e.starts(), self.words)
            where = ("" if not rows and (busy or not self._listed) else "Nothing is said in the video." if not rows else
                     "The clips' sound is turned off (on the tab Music and sound): nobody hears this in the video."
                     if self._sound_mode() == "off" and not self._heard() else "")
        elif self.selected is None:
            rows, where = [], "Click a shot to see what is said in its clip."
        else:
            c = self.selected.clip
            found = self.words.get(c.key, [] if not c.audio else None)
            rows = words.in_clip(c.key, found or [], e.active())
            where = (f"Clip {short_name(c)}" + (":" if rows else ": still to come." if found is None and busy else
                     ": nothing is said." if found is not None else ": not written down."))
            if any(r.shot is None for r in rows) and any(r.shot is not None for r in rows):
                where = f"Clip {short_name(c)} (what is grey isn't in the video):"
        heard = {id(s) for s in e.active() if edits.own_sound(e, s)[0] != "off"}
        tab.set_rows(rows, where, [r.shot is not None and id(r.shot) not in heard for r in rows])

    def _video_says(self, t: float):
        """The Preview has come to `t`: shows what is being said there."""
        e = self.edit
        if e is None or not self.said_tab.on.isChecked() or self.player.mode != "preview":
            return
        text = ""
        x = edits.span_at(t, self._shown.spans) if self._shown is not None else None    # (the video as it is in it)
        if x is not None:
            key, until = x.shot.clip.key, x.clip_from + (x.end - x.start) * x.speed
            line = words.at(self.words.get(key), x.clip_from + (t - x.start) * x.speed)
            if line is not None:
                text = " ".join(w.text for w in line.heard(x.clip_from, until))
                n = next((n for n, y in enumerate(self._spans, 1) if y.shot is x.shot), None)
                self.said_tab.mark(key, line, n)
        self.player.said.setText(text)

    def _clip_says(self, t: float):
        """The same for a shot played from its clip, `t` seconds into the clip."""
        if self._playing_clip is None or not self.said_tab.on.isChecked():
            return
        key = self._playing_clip.key
        line = words.at(self.words.get(key), t)
        a, b = self.player.window_
        heard = line.heard(a, b) if line is not None else ()
        self.player.said.setText(" ".join(w.text for w in heard))
        if heard:
            self.said_tab.mark(key, line)

    def _play_line(self, row: words.Row):
        """A line was clicked: it is played, in the Preview when that is open, or from its clip."""
        shot = row.shot if row.shot is not None and self.edit is not None and row.shot in self.edit.active() else None
        if shot is not None and self.said_tab.in_video.isChecked() and self.player.mode == "preview" and self._shown:
            self.player.seek(edits.same_place(max(0.0, row.at - 0.2), self._spans, self._shown.spans))
            self.player.media.play()
            return
        clip = next((c for c in self._listed if c.key == row.key), None)
        if shot is not None:
            heard = row.line.heard(shot.start, shot.end) or row.line.words
            self._select(shot)
            self._show_shot(shot, at=heard[0].start - 0.2)
        elif clip is not None and proxies.ready(clip):
            if self.player.mode == "preview":
                self.player.media.pause()
            self._playing_clip, self._playing = clip, None
            a, b = max(0.0, row.line.start - 0.3), min(clip.duration, row.line.end + 0.5)
            self.player.show_shot(proxies.proxy_path(clip), a, b,
                                  f"Said in {short_name(clip)} at {mmss(row.line.start, True)} (not in the video)")
            self.player.video.set_window(None)
            self._as_in_video()

    def _correct_line(self, row: words.Row):
        clip = next((c for c in self._listed if c.key == row.key), None)
        found = self.words.get(row.key)
        if clip is None or found is None or not any(x is row.line for x in found):
            return
        text, ok = QInputDialog.getMultiLineText(
            self, "Correct the text", f"What is said in {short_name(clip)} at {mmss(row.line.start)}?\n"
                                      f"(Leave it empty to take the line away.)", row.line.text)
        if not ok:
            return
        new = [words.corrected(x, text) if x is row.line else x for x in found if text.strip() or x is not row.line]
        try:
            words.keep(clip, new)
        except OSError as ex:
            self.problem(f"The correction could not be saved: {ex}")
            return
        self.words[row.key] = new
        self.player.said.clear()
        self._show_words()
        self._said_anew()

    def _subtitle_boxes(self) -> dict:
        return {"file": self.said_tab.as_file, "picture": self.said_tab.in_picture}

    def _subtitles(self) -> tuple[str, ...]:
        """How the subtitles are wanted (subtitles.py). None without the text they are made of."""
        return tuple(k for k, b in self._subtitle_boxes().items() if b.isChecked()) if self.said_tab.on.isChecked() else ()

    def _subtitles_turned(self, name: str, on: bool):
        self.settings.setValue(f"subtitles_{name}", on)
        if name == "picture":
            self._said_anew(True)
        self._note()

    def _said_anew(self, turned: bool = False):
        """The Preview is made again when the subtitles in its picture change."""
        if self.edit is not None and (turned or "picture" in self._subtitles()) and (
                self.player.mode == "preview" or self.preview_wanted):
            self.preview_timer.start()

    def _cues(self, shots, opts, mode: str) -> list[subtitles.Cue]:
        return subtitles.cues(shots, opts.joins, dict(self.words), render.video_length(shots, opts), mode, opts.width, opts.height)

    def _await_words(self, job, shots):
        """In a job: what is said in these shots is still being written down, and the subtitles need it."""
        todo = {s.clip.key for s in shots if s.clip.audio}
        while todo - self.words.keys() and (self._words_at is not None or (not self._copied and self.is_busy("proxies"))):
            if job.cancelled():
                raise media.Cancelled
            job.progress.emit(("said",))
            time.sleep(0.3)

    def _subtitle_note(self, cues, shots, path, said, mode) -> str:
        """Saves the subtitles beside a video or a timeline, if they are wanted as a file. What to say of them."""
        if not said:
            return ""
        missing = {s.clip.key: short_name(s.clip) for s in shots if s.clip.audio and s.clip.key not in self.words}
        without = f" What is said in {listed(list(missing.values()))} could not be written down, so it isn't in them." if missing else ""
        if not cues:
            return "<br><br>There are no subtitles: " + (
                "the clips' sound is turned off (on the tab Music and sound)." if mode == "off" and not sound.wanted(shots, mode)
                else "what is said could not be written down." if missing else "nothing is said in the video.")
        if "file" not in said:
            return without and f"<br><br>The subtitles are in the picture.{without}"
        try:
            return f"<br><br>The subtitles are in “{subtitles.save(cues, path).name}”.{without}"
        except OSError as ex:
            log.warning("saving the subtitles: %s", ex)
            return f"<br><br>The subtitles could not be saved: {ex}"

    def _analysis_progress(self, p):
        if p[0] == "say":
            text = p[1].strip()
            if text:
                self.work_detail.setText(text)
            return
        _, stage, done, total, left = p
        lo, hi, name = STAGES.get(stage, (0, 0, stage))
        self.work_title.setText(name + "…")
        if stage == "download":
            self.work_detail.setText(f"{done / 1e6:,.0f} of {total / 1e6:,.0f} MB")
            frac = lo
        else:
            frac = lo + (hi - lo) * (done / total if total else 1)
            count = done if stage in ("ai", "repeats") else done + 1
            unit = {"stills": "clip", "checks": "clip", "listen": "clip", "ai": "look",
                    "repeats": "pair"}.get(stage, "")
            text = f"{count:,} of {total:,}" + (f" {unit}s" if unit else "")
            if left is not None:
                text += f"  ·  about {pipeline.minutes(left)} left"
            self.work_detail.setText(text)
        self.work_bar.setValue(int(frac * 1000))

    def stop_analysis(self):
        """Back to the edit that was open before, or to the clips."""
        self._forget_search()
        for name in ("analysis", "proxies", "light", "words"):
            j = self.jobs.get(name)
            if j:
                j.cancel()
        self._show_last()
        a = self.analysis
        self.pages.setCurrentIndex(0 if a is None else 2)
        if a is not None:
            media.right_clocks(a.clips)
            self.start_proxies(a.clips)        # (what was still missing for its own clips)
            self.start_light(a.clips)
            self.refresh()

    def _forget_search(self):
        """The search was stopped, or went wrong. When it was for a saved edit, the first page is as it was before."""
        if self._restore is not None:
            self.clips, text = self._page
            self.interests.setPlainText(text)
            self.settings.setValue("interests", text)
            self._save_clips()
            self._show_clips()
        self._restore = self._then = None
        self._how = ""
        if self.edit is not None and not self._picks_are_right():
            self._repick_timer.start()         # (its style was changed just before the search)

    def _analysis_failed(self, msg):
        self._forget_search()
        self._show_last()
        if msg or self.pages.currentIndex() == 1:       # (stopped: stop_analysis has shown the right page)
            self.pages.setCurrentIndex(0)
        if msg:
            self.problem(msg)

    def _analysis_done(self, a: pipeline.Analysis):
        how, self._how = self._how, ""
        origin, saved = self._origin, self._restore is not None
        if how != "new" and self.edit is not None:
            self._go_on_with(a, how)
        else:
            old, self.analysis = self.analysis, a
            self.selected = self._playing = self._speed_asked = None
            self._drop_preview()
            if self._restore is not None:
                self._restore_edit(a)
            else:
                self.reopened = self.reopen_note = self.from_video = ""
                self._quiet_speeds = False
                self._origin = (self._origin[0] + 1, "choosing all the shots anew")
                self._work = project.new_work()
                if old is not None and not {c.path for c in old.clips} & {c.path for c in a.clips}:
                    self._set_titles(titles.Titles())       # (another video: these were about the one before)
                    self._set_grade(looks.Grade())
                self._tick_talking(a)
                self._new_edit()
            self.player.release()
        self.pages.setCurrentIndex(2)
        self._show_folder()
        self._show_about()
        if not self.is_busy("light"):           # (otherwise once it is done)
            self._exact_speeds()
        self._heard_at_speeds()                 # (or once the clips have been listened to)
        then, self._then = self._then, None
        if then is not None:                    # (there is more to come for the edit that was opened)
            then()
        elif not saved and self._origin != origin and self.edit is not None and self.edit.active():
            self._found = self._in_player()
            self.player.hint.setText("The Preview is on its way: it plays here by itself when it is ready.\n"
                                     "Click a shot below to see just that shot.")
            self.found_timer.start()

    def _tick_talking(self, a: pipeline.Analysis):
        self.talk_box.blockSignals(True)
        self.talk_box.setChecked(a.settings.talking)
        self.talk_box.blockSignals(False)

    def _go_on_with(self, a: pipeline.Analysis, how: str):
        """The edit that is open goes on with other clips (see _find): one step to undo."""
        e, old = self.edit, self.analysis
        self.player.release()
        pipeline.keep_known(a, old, self._asked)
        had, now = {c.key for c in old.clips} | {s.clip.key for s in e.shots}, {c.key for c in a.clips}
        paths, before = {c.path for c in a.clips}, {c.path for c in old.clips}
        came, went = [c for c in a.clips if c.path not in before], [c for c in old.clips if c.path not in paths]
        if not came and not went and how != "carry":
            self.analysis = a                   # (none of the new ones can be read: nothing changes, and the page says so)
            return
        was_hdr, shot, was, self.selected = self._hdr(), self.selected, self._spans, None
        did = [f"{word} {len(c)} clip{'s' if len(c) != 1 else ''}"
               for word, c in (("adding", came), ("taking off", went)) if c]
        self._origin = (self._origin[0] + 1, " and ".join(did) or "looking for other moments")
        with self._one_step():
            self.analysis = a
            self._tick_talking(a)
            if how == "carry":
                self._new_edit(before=e)
            else:
                fresh = edits.from_analysis(a, style=self.style)

                def change():
                    new = edits.bring_in(e, fresh, had, now)
                    self._sync_edit()           # (whether the video is still HDR, say)
                    edits.choose_new(e, new)
                self._by_hand(None, change)
            self.strip.fresh = {c.key for c in came}
            self.added_note = self._about_the_new(came, went, how == "carry", was_hdr)
            self._show_size()
            self.refresh()
        first = next((s for s in self.edit.active() if s.clip.key in self.strip.fresh), None)
        if first is not None:                   # what is new is to be seen
            self._select(first)
            self._show_shot(first, still="start")
        elif shot is not None and shot in self.edit.shots:
            self._select(shot)
        elif shot is not None:
            self._choose_instead(shot, was)

    def _about_the_new(self, came: list[media.Clip], went: list[media.Clip], anew: bool, was_hdr: bool) -> str:
        """What the page says once the edit has gone on with other clips."""
        said, n, m = [], len(came), len(went)
        if came:
            shots = [s for s in self.edit.shots if s.clip.key in self.strip.fresh]
            used = len({s.clip.key for s in shots if s.enabled})
            clips, them = (f"{n} new clips", "them") if n != 1 else ("1 new clip", "it")
            if used:
                said.append(f"{clips}{f', {used} of them in the video' if used < n else ''}: "
                            f"{'their' if used > 1 else 'its'} shots are marked “New”")
            elif shots:
                said.append(f"{clips}, but nothing in {them} went into the video by itself: tick “Show all good footage” to "
                            f"see what there is")
            else:
                said.append(f"{clips}, but Reelcut found no good moments in {them}")
        if went:
            said.append(f"{m} clip{'s' if m != 1 else ''} taken off, with {'their' if m != 1 else 'its'} shots")
        if anew:
            said.append("What you changed by hand stayed, and Reelcut chose the other shots anew")
        if came and self._interests() != self.analysis.settings.interests:
            said.append("The AI looked for the same in the new clips as in the others, not for what you have written since")
        if was_hdr and not self._hdr():
            said.append("The video was HDR until now. " + self._not_hdr())
        return ". ".join(said)

    def _show_folder(self):
        a = self.analysis
        if a is None:
            return
        where = str(a.folder / "Output").replace("\\", "\\\u200b")      # (a long one can go on in the next line)
        text = (f"<b>{len(a.clips)} clips</b>  ·  {sum(c.duration for c in a.clips) / 60:.0f} minutes of footage"
                f"  ·  the video is saved in {where}")
        notes = []
        if self.reopened:
            text = f"<b>{self.reopened}</b>  ·  " + text
            notes += [self.reopen_note[0].upper() + self.reopen_note[1:]] if self.reopen_note else []
        if a.unread:
            names = listed(a.unread) if len(a.unread) < 5 else f"{', '.join(a.unread[:3])} and {len(a.unread) - 3} other clips"
            notes.append(f"{names} can't be read, so {'it is' if len(a.unread) == 1 else 'they are'} left out")
        if self.added_note:
            text += f"<br><span style='color:#7fc8a9'>{self.added_note}.</span>"
        for note in notes:
            text += f"<br><span style='color:#e0a35f'>{note}.</span>"
        self.folder_label.setText(text)

    def _exact_speeds(self):
        """Until version 0.23 a shot played slower than it was set to when its clip had no more footage. In such an
        edit, opened again, it gets the speed that was set - once its clips are measured: that tells how far a shot
        can reach."""
        e = self.edit
        off = [s for s in e.active() if s.speed_set is not None and abs(s.speed - s.speed_set) > 1e-3] if e and self.reopened else []
        if not off:
            return
        with self._by_itself():
            self.refit()
        n = [i for i, s in enumerate(e.active(), 1) if any(s is o for o in off)]
        if n:
            self._say_of_reopened(f"shot {n[0]} now plays at just the speed you set for it" if len(n) == 1 else
                                  f"shots {_numbers(n)} now play at just the speed you set for them")

    def _heard_at_speeds(self):
        """Until version 0.24 a shot's own sound wasn't heard at a speed set by hand. In such an edit, opened again, it
        is now, and that is said - once its clips have been listened to: mostly only speech is heard."""
        e = self.edit
        if e is None or not self._quiet_speeds or self._listening:
            return
        self._quiet_speeds = False
        n = [i for i, s in enumerate(e.active(), 1) if s.speed_set is not None and edits.own_sound(e, s)[0] != "off"
             and abs(s.speed - 1) > speed.SOUND_FOLLOWS + 1e-6]
        if n:
            self._say_of_reopened(f"shot {n[0]} is now heard at the speed you set for it, before it was silent" if len(n) == 1 else
                                  f"shots {_numbers(n)} are now heard at the speed you set for them, before they were silent")

    def _say_of_reopened(self, note: str):
        """What is different in an edit of an older version, at the top."""
        self.reopen_note = "; ".join(t for t in (self.reopen_note, note) if t)
        self._show_folder()
        with self._by_itself():                 # (Undo comes back to it with that note)
            self.refresh()

    def _show_about(self):
        """Which AI looked at the clips, on the first page."""
        model = self.analysis.model.model.split(":")[1].replace("-instruct", "").upper()
        self.about.setText(f"AI: Qwen3-VL {model} on the {self.gpu}  ·  everything runs on this PC  ·  Reelcut {VERSION}")

    # ------------------------------------------------------------------ page 3: review
    def _review_page(self) -> QWidget:
        # Two columns: the player, shots and timeline on the left; the options on the right, from
        # the top of the window to the bottom, so they all show without scrolling.
        page = QWidget()
        outer = QHBoxLayout(page)
        outer.setContentsMargins(10, 6, 10, 6)
        left = QWidget()
        lay = QVBoxLayout(left)
        lay.setContentsMargins(0, 0, 6, 0)

        self.top_part = QWidget()
        top = QHBoxLayout(self.top_part)
        top.setContentsMargins(0, 0, 0, 0)
        back = QPushButton("← Change the clips")
        back.setToolTip("To the list of clips: add some to this edit, take some off, or look for something else in them.\n"
                        "The changes you made here can stay.")
        back.clicked.connect(self._back)
        top.addWidget(back)
        self.folder_label = QLabel("")
        self.folder_label.setWordWrap(True)      # (or a long note would make the window wider than the screen)
        self.folder_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.folder_label, 1)
        self.undo_btn, self.redo_btn = QPushButton("Undo"), QPushButton("Redo")
        for b, slot in ((self.undo_btn, self._undo), (self.redo_btn, self._redo)):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)     # (what is being typed somewhere stays so until then)
            b.clicked.connect(slot)
            top.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self.top_part)

        self.player = Player()
        self.player.bigger.connect(lambda _: self._show_parts())
        self.player.full.connect(self._full_screen)
        self.player.position.connect(lambda _: self._show_line())
        self.player.position.connect(self._video_says)
        self.player.shot_position.connect(lambda _: self._show_line())
        self.player.shot_position.connect(self._clip_says)
        self.player.video.moving.connect(self._window_dragged)
        self.player.video.moved.connect(lambda _: self._place_released())
        self.player.measure.connect(self._measure_pressed)
        self.player.resized.connect(lambda: self.levels_timer.isActive() and self._measure())
        self.player.compare.connect(self._compare_pressed)
        self.player.as_set.failed.connect(self._look_failed)
        self.player.step.connect(self._step)
        under = QWidget()
        self.picture_split = PictureSplit(self.player, under, self.settings.value("under_height", 0, type=int))
        self.picture_split.pulled.connect(lambda h: self.settings.setValue("under_height", h))
        lay.addWidget(self.picture_split, 1)

        # (In parts, so that a bigger picture can put them away: see _show_parts.)
        self.shots_part, self.shot_part = QWidget(), QWidget()
        page_lay, lay = QVBoxLayout(under), QVBoxLayout(self.shots_part)
        page_lay.setContentsMargins(0, 0, 0, 0)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(heading("Shots"))
        self.shot_hints = Hints()
        row.addWidget(self.shot_hints, 1)
        self.show_all = QCheckBox("Show all good footage")
        self.show_all.setToolTip("Also show further good stretches of the clips that are not in the video")
        self.show_all.toggled.connect(lambda _: self.refresh())
        row.addWidget(self.show_all)
        lay.addLayout(row)
        self.strip = ShotStrip()
        self.strip.toggled.connect(self._toggle_shot)
        self.strip.reordered.connect(self._reordered)
        self.strip.chosen.connect(lambda s: self._select(s, play=True))
        self.strip.stepped.connect(self._stepped)
        self.strip.speed.connect(lambda s: self._menu_for(s, self._speeds_to_choose))
        self.strip.sound.connect(lambda s: self._menu_for(s, self._sounds_to_choose))
        self.strip.menu.connect(lambda s: self._menu_for(s, self._shot_menu))
        QShortcut(QKeySequence(Qt.Key.Key_Delete), page, activated=self._leave_out,
                  context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        lay.addWidget(self.strip)
        page_lay.addWidget(self.shots_part)
        self.timeline = Timeline()
        self.timeline.looked.connect(self._look_there)
        self.timeline.let_go.connect(self._looked)
        self._look_due = QTimer(self, singleShot=True)
        self._look_due.timeout.connect(self._look)
        page_lay.addWidget(self.timeline)
        page_lay.addWidget(self.shot_part)
        lay = QVBoxLayout(self.shot_part)
        lay.setContentsMargins(0, 0, 0, 0)

        trim = self.trim_grid = QGridLayout()
        trim.setColumnStretch(1, 1)
        self.trim_label = QLabel("")
        self.trim_label.setMinimumWidth(300)
        self.trim_label.setWordWrap(True)
        trim.addWidget(self.trim_label, 0, 0)
        self.clipbar = ClipBar()
        self.clipbar.pulled.connect(self._pulled)
        self.clipbar.changed.connect(self._trimmed)
        self.clipbar.drawn.connect(self._part_drawn)
        self.clipbar.added.connect(self._add_part)
        self.clipbar.other.connect(self._other_part)
        trim.addWidget(self.clipbar, 0, 1)
        self.steady_part = QWidget()                     # (its place: see _rows_have)
        self.steady_lay = QBoxLayout(QBoxLayout.Direction.TopToBottom, self.steady_part)
        self.steady_lay.setContentsMargins(8, 0, 8, 0)
        self.steady_lay.setSpacing(4)
        self.steady_tick = QCheckBox("Steady this shot")
        self.steady_tick.setToolTip("Holds this shot still: the picture is zoomed in a little and moved against the shake. "
                                    "(For all the shots that shake there is a tick on the tab Video.)")
        self.steady_tick.clicked.connect(self._steady_ticked)
        self.steady_lay.addWidget(self.steady_tick)
        row = QHBoxLayout()
        row.setSpacing(6)
        name = QLabel("Zoom in:")
        row.addWidget(name)
        self.steady_zoom = Slider(round(steady.BY_HAND * 100))
        self.steady_zoom.setRange(1, round(steady.MOST_BY_HAND * 100))
        self.steady_zoom.setPageStep(1)
        self.steady_zoom.setFixedWidth(120)
        self.steady_zoom.named(name)
        self.steady_zoom.setToolTip("How far the picture may be zoomed in to hold it still. The further, the slower the swaying "
                                    "that is taken out too, and the less of the picture's edges and sharpness is left.")
        self.steady_zoom.valueChanged.connect(self._steady_moved)
        row.addWidget(self.steady_zoom)
        self.steady_label = QLabel("")
        self.steady_label.setMinimumWidth(self.steady_label.fontMetrics().horizontalAdvance("up to 20 %") + 4)
        row.addWidget(self.steady_label, 1)
        self.steady_lay.addLayout(row)
        self.untrim = QPushButton("Let Reelcut decide")
        self.untrim.setToolTip("Undo your change to this shot's start and end")
        self.untrim.clicked.connect(self._untrim)
        trim.addWidget(self.untrim, 0, 3)
        lay.addLayout(trim)

        def narrows(slider: QSlider) -> QSlider:            # (in a narrow window the sliders get shorter ...
            slider.setMinimumWidth(120)
            slider.setMaximumWidth(260)
            return slider

        def wraps(label: QLabel) -> QLabel:                 # ... and what is said about them goes on in a second line)
            label.ensurePolished()
            label.setWordWrap(True)
            label.setMinimumSize(150, 2 * label.fontMetrics().lineSpacing())
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            return label
        pal = QSlider().palette()                        # no filled bar: the middle is "as filmed"
        pal.setColor(QPalette.ColorRole.Highlight, QColor("#3a3f47"))
        self.shot_rows = rows = Rows()                   # (what is looked for most comes first)
        self.picture_split.area.wide.connect(self._rows_have)
        lay.addWidget(rows)
        row = QHBoxLayout()
        self.speed_shot_title = QLabel("Speed of this shot:   slower")
        row.addWidget(self.speed_shot_title)
        self.speed_slider = Slider(speed.BY_HAND.index(1.0), goes_home=False)
        self.speed_slider.put_back.connect(self._speed_reset)
        self.speed_slider.named(self.speed_shot_title)
        self.speed_slider.setRange(0, len(speed.BY_HAND) - 1)       # quarter speed ... 4x as fast
        self.speed_slider.setPageStep(5)
        self.speed_slider.setPalette(pal)
        about = ("Slower is slow motion, faster speeds the shot up. The shot keeps its length in the video: it shows less "
                 "of its clip, or more. (If you set its start and end yourself, it gets longer or shorter instead.)")
        self.speed_slider.setToolTip(about)
        self.speed_slider.valueChanged.connect(lambda i: self._ask_speed(speed.BY_HAND[i]))
        self.speed_slider.sliderReleased.connect(self._speed_settled)
        row.addWidget(narrows(self.speed_slider), 1)
        self.speed_more = QLabel("faster")
        row.addWidget(self.speed_more)
        self.speed_box = NumberBox()
        self.speed_box.setDecimals(2)
        self.speed_box.setRange(speed.LEAST, speed.MOST)
        self.speed_box.setSingleStep(0.05)
        self.speed_box.setSuffix("×")
        self.speed_box.setKeyboardTracking(False)        # (a number half typed is no speed yet)
        self.speed_box.setToolTip(f"The exact speed, from {speed.LEAST:g} to {speed.MOST:g}: type it, or use the arrows. "
                                  f"1 is as filmed, 0.5 is half speed, 2 is twice as fast.")
        self.speed_box.valueChanged.connect(self._ask_speed)
        row.addWidget(self.speed_box)
        row.addSpacing(6)
        self.speed_label = QLabel("")
        row.addWidget(wraps(self.speed_label), 2)
        self.speed_auto = QPushButton("Reelcut's choice")
        self.speed_auto.setToolTip("Undo your change to this shot's speed")
        self.speed_auto.clicked.connect(self._speed_reset)
        row.addWidget(self.speed_auto)
        self.speed_row = rows.add(self.speed_shot_title, row)
        row = QHBoxLayout()
        self.own_sound_title = QLabel("Sound of this shot:   quieter")
        row.addWidget(self.own_sound_title)
        self.own_sound = Slider(sound.BY_HAND.index(1.0))
        self.own_sound.named(self.own_sound_title)
        self.own_sound.setRange(0, len(sound.BY_HAND) - 1)          # silent ... four times as loud
        self.own_sound.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.own_sound.setTickInterval(sound.BY_HAND.index(1.0))    # a mark in the middle: as loud as the others
        self.own_sound.setPageStep(5)
        self.own_sound.setPalette(pal)
        self.own_sound.setToolTip("How loud this shot's own sound is in the video. In the middle it is as loud as that of the "
                                  "other shots (Reelcut evens them out), at the left end it is silent.")
        self.own_sound.valueChanged.connect(self._own_sound_moved)
        row.addWidget(narrows(self.own_sound), 1)
        self.own_sound_more = QLabel("louder")
        row.addWidget(self.own_sound_more)
        self.own_sound_box = QComboBox()
        for kind, name in OWN_SOUND.items():
            self.own_sound_box.addItem(name, kind)
        self.own_sound_box.setToolTip("What is heard of this shot's own sound: only what is said, with the noise between left "
                                      "out, all of it, or nothing. (For all the clips it is chosen on the tab Music and sound.)")
        self.own_sound_box.currentIndexChanged.connect(
            lambda i: self._choose_sound(self.selected, self.own_sound_box.itemData(i)))
        row.addWidget(self.own_sound_box)
        row.addSpacing(6)
        self.own_sound_label = QLabel("")
        row.addWidget(wraps(self.own_sound_label), 2)
        self.own_sound_auto = QPushButton("Reelcut's choice")
        self.own_sound_auto.setToolTip("Undo your change to this shot's sound")
        self.own_sound_auto.clicked.connect(lambda: self._choose_sound(self.selected, None))
        row.addWidget(self.own_sound_auto)
        self.own_sound_row = rows.add(self.own_sound_title, row)
        row = QHBoxLayout()
        self.bright_title = QLabel("Brightness of this shot:   darker")
        row.addWidget(self.bright_title)
        self.bright = Slider(goes_home=False)
        self.bright.put_back.connect(self._bright_reset)
        self.bright.named(self.bright_title)
        self.bright.setRange(-20, 20)                    # tenths of a stop
        self.bright.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.bright.setTickInterval(10)                  # a mark at each whole stop, and the middle
        self.bright.setPalette(pal)
        self.bright.setToolTip("Brighten or darken this shot, in stops (one stop doubles or halves the light)")
        self.bright.valueChanged.connect(self._bright_moved)
        row.addWidget(narrows(self.bright), 1)
        self.bright_more = QLabel("brighter")
        row.addWidget(self.bright_more)
        row.addSpacing(16)
        self.bright_label = QLabel("")
        row.addWidget(wraps(self.bright_label), 2)
        self.bright_auto = QPushButton("Reelcut's choice")
        self.bright_auto.setToolTip("Undo your change to this shot's brightness")
        self.bright_auto.clicked.connect(self._bright_reset)
        row.addWidget(self.bright_auto)
        self.bright_row = rows.add(self.bright_title, row)
        row = QHBoxLayout()
        self.blacks_title = QLabel("Blacks of this shot:   deeper")
        row.addWidget(self.blacks_title)
        self.blacks = Slider()
        self.blacks.named(self.blacks_title)
        self.blacks.setRange(-100, 100)
        self.blacks.setPageStep(10)
        self.blacks.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.blacks.setTickInterval(100)                 # a mark in the middle: as filmed
        self.blacks.setPalette(pal)
        self.blacks.setToolTip("Only the darkest parts of this shot: to the left they get darker, down to real black, to the "
                               "right lighter. For dark water or forest that looks grey. \"Histogram\" above shows what it does.")
        self.blacks.valueChanged.connect(self._blacks_moved)
        row.addWidget(narrows(self.blacks), 1)
        self.blacks_more = QLabel("lighter")
        row.addWidget(self.blacks_more)
        row.addSpacing(16)
        self.blacks_label = QLabel("")
        row.addWidget(wraps(self.blacks_label), 2)
        self.blacks_reset = QPushButton("As filmed")
        self.blacks_reset.setToolTip("Undo your change to this shot's blacks")
        self.blacks_reset.clicked.connect(lambda: self.blacks.setValue(0))
        row.addWidget(self.blacks_reset)
        self.blacks_row = rows.add(self.blacks_title, row)
        row = QHBoxLayout()
        self.warm_title = QLabel("Colour of this shot:   cooler")
        row.addWidget(self.warm_title)
        self.warm = Slider()
        self.warm.named(self.warm_title)
        self.warm.setRange(-20, 20)
        self.warm.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.warm.setTickInterval(20)                    # a mark in the middle: as filmed
        self.warm.setPalette(pal)
        self.warm.setToolTip("For a shot that looks bluer or yellower than the others: the camera judges the "
                             "colour of the light anew in each clip. Cooler is bluer, warmer is yellower.")
        self.warm.valueChanged.connect(self._warm_moved)
        row.addWidget(narrows(self.warm), 1)
        self.warm_more = QLabel("warmer")
        row.addWidget(self.warm_more)
        row.addSpacing(16)
        self.warm_label = QLabel("")
        row.addWidget(wraps(self.warm_label), 2)
        self.warm_reset = QPushButton("As filmed")
        self.warm_reset.setToolTip("Undo your change to this shot's colour")
        self.warm_reset.clicked.connect(lambda: self.warm.setValue(0))
        row.addWidget(self.warm_reset)
        self.warm_row = rows.add(self.warm_title, row)
        more = self.speed_more, self.own_sound_more, self.bright_more, self.blacks_more, self.warm_more
        for w in more:                                   # (what comes after the sliders, one above the other)
            w.setMinimumWidth(max(x.sizeHint().width() for x in more))
        row = QHBoxLayout()
        self.place_title = QLabel("Window of the tall video:   left")
        row.addWidget(self.place_title)
        self.place = Slider(None)
        self.place.put_back.connect(self._place_reset)
        self.place.named(self.place_title)
        self.place.setRange(0, 100)
        self.place.setPalette(pal)                       # no filled bar here either
        self.place.setToolTip("Where this shot's window sits in the picture. You can also drag it on the picture above.")
        self.place.valueChanged.connect(self._place_moved)
        self.place.sliderReleased.connect(self._place_released)
        row.addWidget(narrows(self.place), 1)
        self.place_more = QLabel("right")
        row.addWidget(self.place_more)
        row.addSpacing(16)
        self.place_label = QLabel("")
        row.addWidget(wraps(self.place_label), 2)
        self.place_auto = QPushButton("Reelcut's choice")
        self.place_auto.setToolTip("Undo your change to where this shot's window sits")
        self.place_auto.clicked.connect(self._place_reset)
        row.addWidget(self.place_auto)
        self.place_row = rows.add(self.place_title, row)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        self.options_part = self._options_panel()
        split.addWidget(self.options_part)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setCollapsible(1, False)
        split.setSizes([1100, 400])
        outer.addWidget(split)
        self._undo_keys = UndoKeys(self)
        for box in page.findChildren(QLineEdit) + page.findChildren(QAbstractSpinBox):
            box.installEventFilter(self._undo_keys)
        self._show_undo()
        return page

    def _options_panel(self) -> QWidget:
        # The options on six tabs, so none of them needs scrolling to (each tab still scrolls in a
        # window too small for it, and the wheel guard needs a scrolling area round the boxes).
        self.option_tabs = QTabWidget()
        self.option_tabs.setDocumentMode(True)
        self.option_tabs.setUsesScrollButtons(False)
        self.option_tabs.tabBar().setDrawBase(False)
        self.fit_timer = QTimer(self, singleShot=True, interval=0)
        self.fit_timer.timeout.connect(self._fit_options)

        def tab(name: str) -> QVBoxLayout:
            page = QWidget()
            page.installEventFilter(self)
            lay = QVBoxLayout(page)
            lay.setContentsMargins(12, 8, 4, 0)
            scroll = QScrollArea()
            scroll.setWidget(page)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.option_tabs.addTab(scroll, name)
            return lay

        # Style: a preset, with the details behind "More choices"
        self.style = self._saved_style()
        lay = tab("Style and length")
        row = QHBoxLayout()
        self.preset_box = QComboBox()
        for key, name in styles.NAMES.items():
            self.preset_box.addItem(name, key)
        self.preset_box.currentIndexChanged.connect(lambda _: self._preset_chosen())
        row.addWidget(self.preset_box, 1)
        self.more_btn = QPushButton()
        self.more_btn.setObjectName("link")
        self.more_btn.clicked.connect(lambda: self._show_details(not self.details.isVisible()))
        row.addWidget(self.more_btn)
        lay.addLayout(row)
        self.style_info = QLabel("")
        self.style_info.setWordWrap(True)
        self.style_info.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.style_info)

        self.details = QFrame()
        self.details.setObjectName("details")
        grid = QGridLayout(self.details)
        grid.setContentsMargins(10, 8, 10, 10)
        grid.setVerticalSpacing(6)
        row = QHBoxLayout()
        row.addWidget(QLabel("Shots:"))
        self.shortest_box, self.longest_box = NumberBox(), NumberBox()
        for box in (self.shortest_box, self.longest_box):
            box.setRange(styles.SHORTEST, styles.LONGEST)
            box.setSingleStep(0.5)
            box.setDecimals(1)
            box.setSuffix(" s")
            box.setKeyboardTracking(False)
            box.valueChanged.connect(lambda _, b=box: self._lengths_changed(b))
        row.addWidget(self.shortest_box)
        row.addWidget(QLabel("to"))
        row.addWidget(self.longest_box)
        row.addStretch(1)
        grid.addLayout(row, 0, 0, 1, 3)
        grid.addWidget(QLabel("Transitions between the shots:"), 1, 0, 1, 3)
        self.tick_boxes: dict[str, QCheckBox] = {}
        for i, (key, (name, _, _)) in enumerate(styles.TRANSITIONS.items()):
            box = QCheckBox(name)
            box.toggled.connect(lambda _: self._ticks_changed())
            self.tick_boxes[key] = box
            grid.addWidget(box, 2 + i // 3, i % 3)
        r = 2 + (len(styles.TRANSITIONS) + 2) // 3
        hint = QLabel("Tick one to use it throughout, or several to take turns.")
        hint.setStyleSheet("color:#9aa0a8;")
        grid.addWidget(hint, r, 0, 1, 3)
        row = QHBoxLayout()
        name = QLabel("Length:")
        row.addWidget(name)
        self.dissolve = Slider(round(styles.PRESETS["balanced"].duration * 10))
        self.dissolve.named(name)
        self.dissolve.setRange(int(styles.MIN_TRANSITION * 10), int(styles.MAX_TRANSITION * 10))
        self.dissolve.valueChanged.connect(lambda _: self._duration_changed())
        self.dissolve_label = QLabel()
        self.dissolve_label.setMinimumWidth(90)
        row.addWidget(self.dissolve, 1)
        row.addWidget(self.dissolve_label)
        grid.addLayout(row, r + 1, 0, 1, 3)
        row = QHBoxLayout()
        row.addWidget(QLabel("With music, cut:"))
        self.cut_on_box = QComboBox()
        for key, name in styles.CUT_ON.items():
            self.cut_on_box.addItem(name, key)
        self.cut_on_box.setToolTip("Where in the music the cuts may go. When the bars are too far apart "
                                   "for the shot lengths, closer beats are used.")
        self.cut_on_box.currentIndexChanged.connect(lambda _: self._cut_on_changed())
        row.addWidget(self.cut_on_box, 1)
        grid.addLayout(row, r + 2, 0, 1, 3)
        lay.addWidget(self.details)
        row = QHBoxLayout()
        row.addWidget(QLabel("Order:"))
        self.order_box = QComboBox()
        for key, name in ORDERS:
            self.order_box.addItem(name, key)
        self.order_box.setCurrentIndex(max(0, self.order_box.findData(self.settings.value("order", "time"))))
        self.order_box.currentIndexChanged.connect(lambda _: self._order_changed())
        row.addWidget(self.order_box, 1)
        lay.addLayout(row)
        self.talk_box = QCheckBox("Keep the parts where someone talks to the camera")
        self.talk_box.setToolTip("Whole sentences, however long they are. With a set length they take up half the video\n"
                                 "at most, when there is enough else to show. Off: they are judged like any other footage.")
        self.talk_box.setChecked(self.settings.value("talking", True, type=bool))
        self.talk_box.toggled.connect(self._talking_changed)
        lay.addWidget(self.talk_box)
        self._repick_timer = QTimer(self, singleShot=True, interval=700)
        self._repick_timer.timeout.connect(self._repick)
        self._show_style()
        self._show_details(self.settings.value("details", False, type=bool))

        # Length
        lay.addWidget(heading("Length of the video"))
        self.len_group = QButtonGroup(self)
        self.len_picks = QRadioButton("All the good moments")
        self.len_target = QRadioButton("Set the length:")
        self.len_song = QRadioButton("Match the song")
        row = QHBoxLayout()
        row.addWidget(self.len_target)
        # Any length to the second: click the minutes or the seconds and type, or use the arrows.
        self.target_box = LengthBox()
        self.target_box.blockSignals(True)            # (not a choice made by hand)
        self.target_box.setDisplayFormat("m:ss")
        self.target_box.setMinimumTime(QTime(0, 0, 10))
        self.target_box.setMaximumTime(QTime(0, 59, 59))
        self.target_box.setTime(QTime(0, 0).addSecs(int(self.settings.value("target_seconds", 120))))
        self.target_box.blockSignals(False)
        self.target_box.setToolTip("Minutes and seconds: click either and type, then press Enter. "
                                   "Or use the arrows.")
        self.target_box.ready.connect(self._target_edited)
        self.target_box.typing.connect(lambda: self.length_info.setText("Press Enter when the length is right."))
        self.target_box.left.connect(self.refresh)
        row.addWidget(self.target_box)
        self._exact: float | None = None              # the length to the hundredth, when it followed a change by hand
        row.addStretch(1)
        for i, b in enumerate((self.len_picks, self.len_target, self.len_song)):
            self.len_group.addButton(b, i)
        lay.addWidget(self.len_picks)
        lay.addLayout(row)
        lay.addWidget(self.len_song)
        self.len_song.setToolTip("Reelcut chooses the shots and their lengths so that the video ends with the song")
        # (for a set length and for the song's)
        self.pin_box = QCheckBox("Keep this length when I change a shot")
        self.pin_box.setToolTip("Off: when you change a shot by hand, the other shots stay as they are and the video\n"
                                "gets longer or shorter. On: the other shots make up for the change, so the video\n"
                                "keeps the length you set, or the song's.")
        self.pin_box.setChecked(self.settings.value("pin_length", False, type=bool))
        self.pin_box.toggled.connect(self._pin_changed)
        lay.addSpacing(4)
        lay.addWidget(self.pin_box)
        mode = self.settings.value("length_mode", "picks")
        {"picks": self.len_picks, "target": self.len_target, "song": self.len_song}.get(mode, self.len_picks).setChecked(True)
        self.len_group.idToggled.connect(lambda i, on: on and self._length_changed())
        self.length_info = QLabel("")
        self.length_info.setWordWrap(True)
        lay.addWidget(self.length_info)
        self.fit_btn = QPushButton("Fit the video to the song again")
        self.fit_btn.setToolTip("Once: the shots you changed stay as they are, and Reelcut chooses the others and their\n"
                                "lengths anew, so that the video ends with the song. Undo brings them back.")
        self.fit_btn.clicked.connect(self._fit_again)
        self.fit_btn.hide()
        row = QHBoxLayout()
        row.addWidget(self.fit_btn)
        row.addStretch(1)
        lay.addLayout(row)

        # Music
        lay.addStretch(1)
        lay = tab("Music and sound")
        row = QHBoxLayout()
        self.find_music_btn = QPushButton("Find free music…")
        self.find_music_btn.setToolTip("Songs from a free music library that suit the video: the AI judges "
                                       "its mood, and the style sets the pace")
        self.find_music_btn.clicked.connect(self._find_music)
        pick_music = QPushButton("Your own…")
        pick_music.setToolTip("Choose a music file on this PC")
        pick_music.clicked.connect(self._choose_music)
        self.no_music = QPushButton("No music")
        self.no_music.clicked.connect(lambda: self._set_song(None))
        row.addWidget(self.find_music_btn)
        row.addWidget(pick_music)
        row.addWidget(self.no_music)
        row.addStretch(1)
        lay.addLayout(row)
        self.music_label = QLabel("No music")
        self.music_label.setWordWrap(True)
        lay.addWidget(self.music_label)
        row = QHBoxLayout()
        self.beat_box = QCheckBox("Cut on the beat")
        self.beat_box.setToolTip("Every cut lands on a beat of the music (or the first beat of a bar, as the "
                                 "style says), and each transition lasts whole beats")
        self.beat_box.setChecked(self.settings.value("on_beat", True, type=bool))
        self.beat_box.toggled.connect(self._on_beat_changed)
        row.addWidget(self.beat_box)
        self.beat_info = QLabel("")
        self.beat_info.setStyleSheet("color:#9aa0a8;")
        row.addWidget(self.beat_info, 1)
        lay.addLayout(row)
        self.nudge = QWidget()
        row = QHBoxLayout(self.nudge)
        row.setContentsMargins(22, 0, 0, 0)
        row.addWidget(QLabel("Beats a little off? Move them:"))
        self.beat_offset_box = QSpinBox()
        self.beat_offset_box.setRange(-400, 400)
        self.beat_offset_box.setSingleStep(10)
        self.beat_offset_box.setSuffix(" ms")
        self.beat_offset_box.setKeyboardTracking(False)
        self.beat_offset_box.setToolTip("Later (more) or earlier (less), in thousandths of a second")
        self.beat_offset_box.valueChanged.connect(lambda _: self.refit())
        row.addWidget(self.beat_offset_box)
        self.bar_btn = QPushButton("Bars start a beat later")
        self.bar_btn.setToolTip("For when the cuts that should fall on the first beat of a bar fall on "
                                "another beat: each press moves the bars on by one beat")
        self.bar_btn.clicked.connect(self._shift_bars)
        row.addWidget(self.bar_btn)
        row.addStretch(1)
        lay.addWidget(self.nudge)
        self.bar_shift = 0
        self.beat_speed_box = QCheckBox("Up to 10 % faster, rather than trim a shot")
        self.beat_speed_box.setToolTip("When putting a cut on a beat would trim a little off a shot, the shot "
                                       "plays a little faster instead (at most 10 %, too little to notice) and "
                                       "keeps all of its moment.")
        self.beat_speed_box.setChecked(self.settings.value("beat_speed", True, type=bool))
        self.beat_speed_box.toggled.connect(lambda on: (self.settings.setValue("beat_speed", on), self.refit()))
        self.beat_speed_row = QWidget()
        row = QHBoxLayout(self.beat_speed_row)
        row.setContentsMargins(22, 0, 0, 0)
        row.addWidget(self.beat_speed_box)
        lay.addWidget(self.beat_speed_row)
        row = QHBoxLayout()
        self.end_label = QLabel("When the song is longer:")
        self.end_label.setToolTip("When the song is longer than the video")
        row.addWidget(self.end_label)
        self.end_group = QButtonGroup(self)
        self.end_fade = QRadioButton("Fade it out")
        self.end_cut = QRadioButton("Stop it")
        self.end_fade.setToolTip("Fade the music out at the end of the video")
        self.end_cut.setToolTip("Stop the music at the end of the video")
        self.end_group.addButton(self.end_fade, 0)
        self.end_group.addButton(self.end_cut, 1)
        (self.end_cut if self.settings.value("music_end", "fade") == "cut" else self.end_fade).setChecked(True)
        self.end_group.idToggled.connect(lambda i, on: on and self._music_end_changed())
        row.addWidget(self.end_fade)
        row.addWidget(self.end_cut)
        row.addStretch(1)
        lay.addLayout(row)
        self.music_note = QLabel("")
        self.music_note.setWordWrap(True)
        self.music_note.setStyleSheet("color:#e0a35f;")
        lay.addWidget(self.music_note)
        row = QHBoxLayout()
        self.sound_label = QLabel("Sound from the clips:")
        row.addWidget(self.sound_label)
        self.sound_box = QComboBox()
        self.sound_box.addItem("Only where someone speaks", "speech")
        self.sound_box.addItem("All of it, under the music", "all")
        self.sound_box.addItem("None", "off")
        self.sound_box.setCurrentIndex(max(0, self.sound_box.findData(self.settings.value("clip_sound", "speech"))))
        self.sound_box.currentIndexChanged.connect(self._sound_changed)
        row.addWidget(self.sound_box, 1)
        lay.addLayout(row)
        self.sound_note = QLabel("")
        self.sound_note.setWordWrap(True)
        self.sound_note.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.sound_note)

        # Output
        lay.addStretch(1)
        lay = tab("Video")
        row = QHBoxLayout()
        row.addWidget(QLabel("Shape:"))
        self.shape_box = QComboBox()
        for key in ("wide", "tall", "square"):
            self.shape_box.addItem(shape.NAMES[key], key)
        self.shape_box.setCurrentIndex(max(0, self.shape_box.findData(self.settings.value("shape", "wide"))))
        self.shape_box.setToolTip("Tall (9:16) is for phones: YouTube Shorts, Instagram Reels, TikTok. A tall or "
                                  "square video is cut from the wide picture, keeping what stands out in each "
                                  "shot; drag the window over the picture to move it.")
        self.shape_box.currentIndexChanged.connect(self._shape_changed)
        row.addWidget(self.shape_box, 1)
        self.size_box = QComboBox()
        self.size_box.addItem("4K", True)
        self.size_box.addItem("1080p", False)
        self.size_box.setCurrentIndex(int(self.settings.value(self._size_key(), 1 if self._video_shape() == "tall" else 0)))
        self._size_labels()
        self.size_box.currentIndexChanged.connect(self._output_changed)
        row.addWidget(self.size_box, 1)
        lay.addLayout(row)
        self.size_note = QLabel("")
        self.size_note.setWordWrap(True)
        self.size_note.setStyleSheet("color:#9aa0a8;")
        self.size_note.hide()
        lay.addWidget(self.size_note)
        row = QHBoxLayout()
        row.addWidget(QLabel("File:"))
        self.codec_box = QComboBox()
        self.codec_box.addItem("H.265 (smaller file)", "hevc")
        self.codec_box.addItem("H.264 (plays everywhere)", "h264")
        self.codec_box.setToolTip("How the video is packed. An HDR video is always H.265.")
        self.codec_box.setCurrentIndex(int(self.settings.value("codec", 0)))
        self.codec_box.currentIndexChanged.connect(self._output_changed)
        row.addWidget(self.codec_box, 1)
        lay.addLayout(row)
        self.premiere_btn = QPushButton("Save as a timeline for Premiere Pro")
        self.premiere_btn.setToolTip("For going on with the edit in Adobe Premiere Pro: every shot, transition and speed "
                                     "in its place, with your original clips and the music. Nothing is copied.")
        self.premiere_btn.clicked.connect(self.make_timeline)
        lay.addWidget(self.premiere_btn)
        self.even_box = QCheckBox("Even out the brightness of the shots")
        self.even_box.setToolTip("Measured from the clips. Each shot is brought part of the way to the middle "
                                 "brightness, so a dark or bright moment doesn't stand out.")
        self.even_box.setChecked(self.settings.value("even_light", True, type=bool))
        self.even_box.toggled.connect(self._even_changed)
        lay.addWidget(self.even_box)
        self.light_note = QLabel("")
        self.light_note.setWordWrap(True)
        self.light_note.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.light_note)
        self.hold_box = QCheckBox("Hold the exposure steady within shots")
        self.hold_box.setToolTip("A drone's camera turns its exposure down when the sky or the sun comes into "
                                 "view, and the ground goes darker with it. DJI drones record the exposure of "
                                 "every frame, so Reelcut can undo those changes within a shot, as if the "
                                 "exposure had been locked. Highlights are eased in, never cut off flat.")
        self.hold_box.setChecked(self.settings.value("hold_exposure", True, type=bool))
        self.hold_box.toggled.connect(self._hold_changed)
        lay.addWidget(self.hold_box)
        self.hold_note = QLabel("")
        self.hold_note.setWordWrap(True)
        self.hold_note.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.hold_note)
        self.steady_box = QCheckBox("Steady the shots that shake")
        self.steady_box.setToolTip("(For a single shot: \"Steady this shot\" beside its yellow bars.) "
                                   "Wind can make a drone shot shake. Those shots are held still by moving the "
                                   "picture against the shake, enlarged a little (at most 5 %) so the edges "
                                   "stay filled. Shots that don't shake are left exactly as filmed.")
        self.steady_box.setChecked(self.settings.value("steady", True, type=bool))
        self.steady_box.toggled.connect(self._steady_changed)
        lay.addWidget(self.steady_box)
        self.steady_note = QLabel("")
        self.steady_note.setWordWrap(True)
        self.steady_note.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.steady_note)
        row = QHBoxLayout()
        self.speed_title = QLabel("Speed:")
        row.addWidget(self.speed_title)
        self.slow_box = QCheckBox("Slow motion")
        self.slow_box.setToolTip("Shots where the picture moves fast play at half speed. Only clips filmed at 50 "
                                 "frames a second or more, so that the slow motion stays smooth. A shot keeps "
                                 "its length in the video; it shows less of its clip.")
        self.slow_box.setChecked(self.settings.value("slow_motion", True, type=bool))
        self.slow_box.toggled.connect(lambda on: (self.settings.setValue("slow_motion", on), self.refit()))
        row.addWidget(self.slow_box)
        self.fast_box = QCheckBox("Speed up slow parts")
        self.fast_box.setToolTip("Slow, steady passes (a drone flying slowly forward or turning gently) play 2 or "
                                 "3 times as fast, so they don't drag. A shot keeps its length in the video; it "
                                 "shows more of its clip, where the clip has it. Off unless you tick it: the note "
                                 "below names the shots it would speed up.")
        self.fast_box.setChecked(self.settings.value("speed_up", False, type=bool))     # (off unless chosen)
        self.fast_box.toggled.connect(lambda on: (self.settings.setValue("speed_up", on), self.refit()))
        row.addWidget(self.fast_box)
        row.addStretch(1)
        lay.addLayout(row)
        self.rate_box = QCheckBox("Half speed for clips filmed at 100 or 120 fps")
        self.rate_box.setToolTip("Shots from clips filmed at 100 or 120 frames a second play at half speed, "
                                 "whether the picture moves fast or not. In a 50 or 60 fps video that shows (nearly) "
                                 "every frame the camera took, so the slow motion is smooth. A shot keeps its length "
                                 "in the video; it shows half as much of its clip.\nShown only when there are such "
                                 "clips.")
        self.rate_box.setChecked(self.settings.value("slow_high_rate", True, type=bool))
        self.rate_box.toggled.connect(lambda on: (self.settings.setValue("slow_high_rate", on), self.refit()))
        self.rate_box.hide()
        lay.addWidget(self.rate_box)
        self.rate_talk_box = QCheckBox("also where someone speaks (without the sound)")
        self.rate_talk_box.setToolTip("In Reelcut's slow motion a shot's own sound isn't heard, so shots in which someone "
                                      "speaks play at normal speed. Tick this to slow them too. (The row “Sound of this shot” "
                                      "turns the sound of a single one on again.)")
        self.rate_talk_box.setChecked(self.settings.value("slow_speech", False, type=bool))
        self.rate_talk_box.toggled.connect(lambda on: (self.settings.setValue("slow_speech", on), self.refit()))
        self.rate_talk_box.hide()
        row = QHBoxLayout()
        row.addSpacing(24)
        row.addWidget(self.rate_talk_box)
        lay.addLayout(row)
        self.speed_note = QLabel("")
        self.speed_note.setWordWrap(True)
        self.speed_note.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.speed_note)
        lay.addStretch(1)
        self._colour_tab(tab("Colour"))
        # Text: the title, a smaller line under it, and text at the end.
        lay = tab("Text")
        grid = QGridLayout()
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("none")
        self.subtitle_edit = QLineEdit()
        self.subtitle_edit.setPlaceholderText("none (a place or a date)")
        self.end_edit = QLineEdit()
        self.end_edit.setPlaceholderText("none")
        tip = ("White, with a soft shadow, fading in and out: the title over the first few seconds, "
               "the end text over the last five.")
        self.text_labels = []
        for r, (label, box) in enumerate((("Title:", self.title_edit), ("Under it:", self.subtitle_edit),
                                          ("At the end:", self.end_edit))):
            text = QLabel(label)
            text.setToolTip(tip)
            box.setToolTip(tip)
            grid.addWidget(text, r, 0)
            grid.addWidget(box, r, 1)
            box.textChanged.connect(self._titles_changed)
            self.text_labels.append(text)
        lay.addLayout(grid)
        note = QLabel(tip)
        note.setWordWrap(True)
        note.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(note)
        lay.addStretch(1)
        self.said_tab = SaidTab(self.settings.value("write_words", False, type=bool))
        self.said_tab.turned.connect(self._words_turned)
        self.said_tab.showing.connect(self._show_words)
        self.said_tab.chosen.connect(self._play_line)
        self.said_tab.correct.connect(self._correct_line)
        for name, box in self._subtitle_boxes().items():
            box.setChecked(self.settings.value(f"subtitles_{name}", False, type=bool))
            box.toggled.connect(lambda on, name=name: self._subtitles_turned(name, on))
        tab("Speech").addWidget(self.said_tab, 1)
        self.player.said.setVisible(self.said_tab.on.isChecked())
        self._show_words()

        # The buttons stay in view below the options, whatever the window's height.
        bottom = QWidget()
        lay = QVBoxLayout(bottom)
        lay.setContentsMargins(10, 8, 4, 0)
        self.told = QLabel("")                      # (over the buttons, where there is room: they stay where they are)
        self.told.setWordWrap(True)
        self.told.setTextFormat(Qt.TextFormat.PlainText)
        self.told.setStyleSheet("color:#c8c8c8;")
        self.told.hide()
        lay.addWidget(self.told)
        self.news_rows[2] = QHBoxLayout()
        lay.addLayout(self.news_rows[2])
        self.preview_btn = QPushButton("Preview")
        self.preview_btn.setToolTip("Makes the whole video quickly from small copies and plays it here")
        self.preview_btn.clicked.connect(lambda: self.make_preview(autoplay=True))
        self.make_btn = QPushButton("Make 4K video")
        self.make_btn.setObjectName("primary")
        self.make_btn.setToolTip("Saved in an “Output” folder next to the clips. Nothing is ever overwritten.")
        self.make_btn.clicked.connect(self.make_video)
        row = QHBoxLayout()
        row.addWidget(self.preview_btn, 1)
        row.addWidget(self.make_btn, 1)
        lay.addLayout(row)
        self.busy_label = QLabel("")
        self.busy_label.setWordWrap(True)
        lay.addWidget(self.busy_label)
        row = QHBoxLayout()
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 1000)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedHeight(10)
        self.busy_stop = QPushButton("Stop")
        self.busy_stop.clicked.connect(self._stop_busy)
        row.addWidget(self.busy_bar, 1)
        row.addWidget(self.busy_stop)
        lay.addLayout(row)
        self._busy(None)
        self._output_changed()

        # The tab used last, by its name. (It was a number until the Colour tab came, in another setting:
        # an older Reelcut can't read a name there.)
        names = [self.option_tabs.tabText(i) for i in range(self.option_tabs.count())]
        page = self.settings.value("options_page", "") or \
            {"1": names[1], "2": names[2], "3": "Text"}.get(str(self.settings.value("options_tab", 0)), "")
        self.option_tabs.setCurrentIndex(names.index(page) if page in names else 0)
        self.option_tabs.currentChanged.connect(lambda i: self.settings.setValue("options_page", names[i]))
        for box in self.option_tabs.findChildren(QComboBox):
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(8)
        side = QWidget()
        side.setMinimumWidth(380)
        side.setMaximumWidth(520)
        col = QVBoxLayout(side)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self.option_tabs, 1)
        col.addWidget(bottom)
        return side

    def _colour_tab(self, lay: QVBoxLayout):
        """HDR or normal colour, the looks (any of them together), film's texture and the sliders."""
        row = QHBoxLayout()
        row.addWidget(QLabel("Colour:"))
        self.colour_box = QComboBox()
        self.colour_box.addItem("HDR (HLG), like the clips", "hdr")
        self.colour_box.addItem("Normal colour (SDR)", "normal")
        self.colour_box.setCurrentIndex(max(0, self.colour_box.findData(self.settings.value("colour", "hdr"))))
        self.colour_box.currentIndexChanged.connect(self._colour_changed)
        row.addWidget(self.colour_box, 1)
        lay.addLayout(row)
        self.colour_note = QLabel("")
        self.colour_note.setWordWrap(True)
        self.colour_note.setStyleSheet("color:#9aa0a8;")
        lay.addWidget(self.colour_note)
        lay.addSpacing(6)

        def slider_row(grid, r, name, tip, slider):
            """A name, its slider and its value; `name` is a text, or the tick that stands for one."""
            label = QLabel(name) if isinstance(name, str) else name
            value = QLabel("")
            value.setMinimumWidth(62)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if label is not name:               # (a double click on a tick would only tick it twice)
                slider.named(label)
            for wid in (label, slider):
                wid.setToolTip(tip)
            for c, wid in enumerate((label, slider, value)):
                grid.addWidget(wid, r, c)
            return value

        def table() -> QGridLayout:
            grid = QGridLayout()
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setVerticalSpacing(4)
            grid.setHorizontalSpacing(8)
            grid.setColumnMinimumWidth(0, 142)          # the sliders of the three groups one above the other
            grid.setColumnStretch(1, 1)
            return grid

        # The looks: any of them together, each used as much as wanted
        row = QHBoxLayout()
        row.addWidget(heading("Looks"))
        hint = QLabel("tick one, or combine several")
        hint.setStyleSheet("color:#9aa0a8; margin-top:6px;")            # (in line with the heading)
        row.addWidget(hint, 1)
        self.cube_btn = QPushButton("Your own .cube file…")
        self.cube_btn.setObjectName("link")
        self.cube_btn.setStyleSheet("margin-top:6px;")
        self.cube_btn.setToolTip("A look made in another program (one for normal, Rec.709 colour)")
        self.cube_btn.clicked.connect(self._choose_cube)
        row.addWidget(self.cube_btn)
        lay.addLayout(row)
        grid = table()
        self.look_rows: dict[str, tuple[QCheckBox, QSlider, QLabel, QLabel]] = {}
        for r, key in enumerate([*looks.NAMES, looks.OWN]):
            box = QCheckBox(looks.NAMES.get(key, ""))
            box.toggled.connect(lambda on, k=key: self._look_ticked(k, on))
            slider = Slider(100)
            slider.setRange(0, 100)
            slider.setPageStep(20)
            slider.setValue(100)
            slider.valueChanged.connect(lambda v, k=key: self._set_grade(self.grade.with_look(k, v / 100), show=True))
            value = slider_row(grid, r, box, looks.ABOUT.get(key, "Your own .cube file"), slider)
            slider.setToolTip("How much of this look is used")
            about = QLabel(looks.BRIEF.get(key, "your own .cube file"))     # there until the look is ticked
            about.setStyleSheet("color:#9aa0a8;")
            about.setToolTip(box.toolTip())
            grid.addWidget(about, r, 1, 1, 2)
            self.look_rows[key] = (box, slider, value, about)
        lay.addLayout(grid)
        self._cube = ("", "")                           # the user's .cube file: its copy's name, and its own
        last = self.settings.value("look_file", "")     # (the one used last is still offered)
        self._offer_cube(*(last, self.settings.value("look_file_name", "") or last)
                         if last and looks.has_cube(last) else ("", ""))
        lay.addSpacing(6)

        # Film's texture, and the sliders
        self.grade_sliders: dict[str, tuple[QSlider, QLabel, int]] = {}
        self.film_box = QCheckBox("Film texture")
        self.film_box.setToolTip("What real film does to a picture, to soften the very clean look of a digital camera: "
                                 "red-orange light round bright things, a soft glow, and grain")
        self.film_box.toggled.connect(self._film_ticked)
        self.film_about = QLabel("red-orange light, a soft glow and grain")
        self.film_about.setStyleSheet("color:#9aa0a8;")
        self.film_about.setToolTip(self.film_box.toolTip())
        grid = table()
        grid.addWidget(self.film_box, 0, 0)
        grid.addWidget(self.film_about, 0, 1)
        lay.addLayout(grid)
        self.film_rows = QWidget()
        grid = table()
        self.film_rows.setLayout(grid)
        for r, (key, name, tip) in enumerate((
                ("halation", "Halation", "A red-orange glow round bright things: on film, light that comes back "
                                         "from behind it"),
                ("glow", "Glow", "Bright things shine softly into what is around them"),
                ("grain", "Grain", "The grain of film: strongest in the middle tones, none in black and white"))):
            slider = Slider(round(film.USUAL[key] * 100))
            slider.setRange(0, 100)
            slider.setPageStep(20)
            slider.valueChanged.connect(self._grade_moved)
            self.grade_sliders[key] = (slider, slider_row(grid, r, name, tip, slider), 100)
        grid.setContentsMargins(24, 0, 0, 0)
        grid.setColumnMinimumWidth(0, 118)
        lay.addWidget(self.film_rows)
        self._film_last = dict(film.USUAL)              # what a new tick starts from
        lay.addSpacing(6)

        row = QHBoxLayout()
        row.addWidget(heading("Adjust"), 1)
        self.grade_reset = QPushButton("Reset")
        self.grade_reset.setObjectName("link")
        self.grade_reset.setStyleSheet("margin-top:6px;")
        self.grade_reset.setToolTip("These six sliders back to the middle")
        self.grade_reset.clicked.connect(lambda: self._set_grade(
            replace(self.grade, exposure=0.0, contrast=0.0, blacks=0.0, saturation=0.0, warmth=0.0, tint=0.0), show=True))
        row.addWidget(self.grade_reset)
        lay.addLayout(row)
        grid = table()
        pal = QPalette(QApplication.palette())
        pal.setColor(QPalette.ColorRole.Highlight, QColor("#3a3f47"))     # no filled bar: the middle is "unchanged"
        most = int(looks.EXPOSURE_MOST * 10)
        for r, (key, name, hi, per, tip) in enumerate((
                ("exposure", "Brightness", most, 10,
                 "The whole video darker or brighter, in stops. Highlights are eased in, never cut off flat."),
                ("contrast", "Contrast", 100, 100, "Darks darker and brights brighter, or the other way round"),
                ("blacks", "Blacks", 100, 100,
                 "Only the darkest parts. Left: darker, down to real black. Right: lighter. "
                 "(For a single shot: \"Blacks of this shot\" under the picture.)"),
                ("saturation", "Saturation", 100, 100,
                 "Stronger or weaker colours. Faint colours gain the most, already vivid ones the least; "
                 "all the way down is black and white."),
                ("warmth", "Warmth", 100, 100, "Left: cooler, bluer. Right: warmer, more golden."),
                ("tint", "Tint", 100, 100, "Left: greener. Right: more magenta."))):
            slider = Slider()
            slider.setRange(-hi, hi)
            slider.setPageStep(max(1, hi // 5))
            slider.setPalette(pal)
            slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            slider.setTickInterval(hi)
            slider.valueChanged.connect(self._grade_moved)
            self.grade_sliders[key] = (slider, slider_row(grid, r, name, tip, slider), per)
        lay.addLayout(grid)
        lay.addStretch(1)
        self._set_grade(self.grade)

    # ------------------------------------------------------------------ the edit
    # ------------------------------------------------------------------ the style
    def _saved_style(self) -> styles.Style:
        key = self.settings.value("preset", "") or self.settings.value("style", "balanced")
        if key == "custom":
            try:
                return styles.Style.from_dict(json.loads(self.settings.value("custom_style", "{}")))
            except ValueError:
                key = "balanced"
        return styles.PRESETS.get(key, styles.PRESETS["balanced"])

    def _show_style(self):
        """Shows the current style in the controls (without them reacting to it)."""
        st = self.style
        controls = [self.preset_box, self.shortest_box, self.longest_box, self.dissolve, self.cut_on_box,
                    *self.tick_boxes.values()]
        for w in controls:
            w.blockSignals(True)
        self.preset_box.setCurrentIndex(self.preset_box.findData(styles.preset_of(st)))
        self.shortest_box.setValue(st.shortest)
        self.longest_box.setValue(st.longest)
        for key, box in self.tick_boxes.items():
            box.setChecked(key in st.kinds())
        self.dissolve.setValue(int(round(st.duration * 10)))
        self.cut_on_box.setCurrentIndex(max(0, self.cut_on_box.findData(st.cut_on)))
        for w in controls:
            w.blockSignals(False)
        T = st.overlap()
        self.dissolve.setEnabled(T > 0)
        if T == 0:
            self.dissolve_label.setText("Hard cuts only")
        elif T < st.duration:
            self.dissolve_label.setText(f"{T:g} s")
            self.dissolve.setToolTip(f"Shortened to {T:g} s: at most half the shortest shot")
        else:
            self.dissolve_label.setText(f"{T:g} s")
            self.dissolve.setToolTip("")
        self.style_info.setText(styles.describe(st))

    def _show_details(self, on: bool):
        self.details.setVisible(on)
        self.more_btn.setText("Fewer choices ▴" if on else "More choices ▾")
        self.settings.setValue("details", on)

    def _preset_chosen(self):
        key = self.preset_box.currentData()
        if key == "custom":
            self._show_details(True)           # Custom: the choices are in the details
            self.settings.setValue("preset", "custom")
            self._save_custom(self.style)
            return
        self._set_style(styles.PRESETS[key])

    def _lengths_changed(self, changed):
        lo, hi = self.shortest_box.value(), self.longest_box.value()
        if hi < lo + 0.5:                      # keep the longest at least half a second above the shortest
            if changed is self.shortest_box:
                hi = min(styles.LONGEST, lo + 0.5)
                lo = hi - 0.5
            else:
                lo = max(styles.SHORTEST, hi - 0.5)
                hi = lo + 0.5
        st = self.style
        self._set_style(replace(st, shortest=lo, longest=hi))

    def _ticks_changed(self):
        ticked = [k for k, b in self.tick_boxes.items() if b.isChecked()]
        st = styles.with_ticks(self.style, ticked)
        if st.overlap() > 0 and self.style.overlap() == 0 and st.duration < 0.5:
            st = replace(st, duration=0.5)   # from hard cuts: a sensible length
        self._set_style(st)

    def _cut_on_changed(self):
        self._set_style(replace(self.style, cut_on=self.cut_on_box.currentData()))

    def _duration_changed(self):
        st = self.style
        self._set_style(replace(st, duration=self.dissolve.value() / 10))

    def _save_custom(self, st: styles.Style):
        self.settings.setValue("custom_style", json.dumps(st.to_dict()))

    def _set_style(self, st: styles.Style):
        """Uses this style: the shots are picked again if their lengths changed, otherwise only the
        transitions and the fit to the length change (instantly)."""
        self.style = st
        key = styles.preset_of(st)
        self.settings.setValue("preset", key)
        if key == "custom":
            self._save_custom(st)
        self._show_style()
        if self.analysis is None or self.edit is None:
            return
        if not self._picks_are_right():
            self._repick_timer.start()         # waits a moment, in case more changes follow
        else:
            self.recut()

    def _picks_are_right(self) -> bool:
        """Whether the moments were picked for what the controls say now."""
        s = self.analysis.settings
        return tuple(self.style.lengths) == tuple(s.shot_lengths) and self.talk_box.isChecked() == s.talking

    def _talking_changed(self, on):
        self.settings.setValue("talking", on)
        if self.analysis is None or self.edit is None:
            return
        if self._picks_are_right():
            self.recut()                       # (ticked and unticked again at once)
        else:
            self._repick_timer.start()

    def _length_mode(self) -> str:
        return ("target", "song")[self.len_group.checkedId() - 1] if self.len_group.checkedId() > 0 else "picks"

    def _new_edit(self, before: edits.Edit | None = None):
        """An edit of the moments picked. `before`: the edit until now, when only the shot lengths changed (or the
        clips, or what to look for): what was set by hand in it stays."""
        a = self.analysis
        if before is None:
            self.added_note, self.strip.fresh = "", set()
            self._drop_repick()                # (it is for the edit until now)
            if self.edit is None:              # (or else Undo brings back the one there was)
                self.history.clear()
        self.edit = edits.from_analysis(a, style=self.style)
        if before is not None:
            edits.carry_over(self.edit, before, a.clips)
        elif self._exact is not None:          # (the last video's length had followed the changes made in it)
            self._set_target(int(self.settings.value("target_seconds", 120)))
            self._exact = None
        if self.edit.order != "custom":        # (else the shots are in the order they were dragged into before)
            self.edit.order = self.order_box.currentData()
        if self.edit.order == "custom" and before is None:
            self.edit.order = "time"
            self._set_order_box("time")
        if self.song is None and self.settings.value("music", ""):
            self._load_song(Path(self.settings.value("music")), by_itself=True)
        if before is None:
            self._suggest_size()               # (or else it stays as it is: a reopened edit has its own)
        self.recut()

    def recut(self):
        """Chooses the shots and their lengths anew, for the settings in the controls. (Shots set by hand stay.)"""
        e = self.edit
        if e is None:
            return
        self._sync_edit()
        edits.fit(e)
        edits.correct_light(e, self.lights)
        self.refresh()

    def refit(self, only: list[edits.EditShot] | None = None):
        """After an option changed, or something about the clips became known. Once a shot was changed by hand, all
        of them keep their lengths, and only what the option is about changes (edit.keep). `only`: the shots whose speed
        may change by it."""
        e = self.edit
        if e is None:
            return
        before, mixed = e.beats if e.beat else None, edits.transitions(e)
        self._sync_edit()
        now = e.beats if e.beat else None
        same = before is now or before is not None and now is not None and np.array_equal(before.times, now.times)
        if not e.held or not same and self._pinned():
            self.recut()
            return
        edits.keep(e, beats_moved=not same and now is not None, mixed=mixed, only=only)
        edits.correct_light(e, self.lights)
        self._show_length()
        self.refresh()

    def _by_hand(self, shot, change, afresh=False):
        """A change made by hand to a shot (or to their order): the others stay as they are, and the video gets
        longer or shorter - unless its length is pinned: then the others make up for it."""
        e = self.edit
        if e is None:
            return
        self._sync_edit()
        if self._pinned():
            change()
            self.recut()
            return
        edits.by_hand(e, shot, change, afresh)
        edits.correct_light(e, self.lights)
        self._show_length()
        self.refresh()

    def _pinned(self) -> bool:
        """Whether the video keeps its length when a shot is changed by hand."""
        mode = self._length_mode()
        return self.pin_box.isChecked() and (mode == "target" or mode == "song" and self.song is not None)

    def _pin_changed(self, on):
        self.settings.setValue("pin_length", on)
        if self.edit is not None:
            self.edit.pinned = on
            if on and self._off_the_song():     # (the length to keep is the song's, and the video hasn't got it)
                self.recut()
            else:
                self.refresh()

    def _fit_again(self):
        """Matches the song once more, after changes by hand: one step to undo."""
        self._origin = (self._origin[0] + 1, "fitting the video to the song")
        self.recut()

    def _off_the_song(self) -> float:
        """How many seconds longer than the song the video has become by the changes made by hand (less than 0: shorter),
        when it was to match it. 0.0 as well when it is off for another reason, such as too little footage."""
        e = self.edit
        if not e.held or e.length_mode != "song" or not e.music_length or not e.active() or not \
                any(s.user is not None or s.locked or s.speed_set is not None for s in e.shots):
            return 0.0
        off = e.total() - e.music_length
        return off if abs(off) > 0.05 else 0.0

    def _show_length(self):
        """The set length follows the changes made by hand. (It isn't remembered for the next video.)"""
        e = self.edit
        if e.length_mode == "target" and e.active():
            self._set_target(e.target)

    def _set_target(self, seconds: float):
        """Shows a length in the box, without cutting the video to it."""
        self._exact = seconds
        whole = max(1, int(round(seconds)))
        self.target_box.blockSignals(True)
        self.target_box.setMinimumTime(QTime(0, 0, min(10, whole)))
        self.target_box.setTime(QTime(0, 0).addSecs(whole))
        self.target_box.blockSignals(False)

    def _sync_edit(self):
        """Copies the settings in the controls to the edit."""
        e = self.edit
        e.style = self.style
        e.length_mode = self._length_mode()
        e.target = self._target_seconds()
        if self._exact is not None and max(1, int(round(self._exact))) == e.target:
            e.target = self._exact             # (the box shows whole seconds)
        e.pinned = self.pin_box.isChecked()
        # (None: its moments are still those an older Reelcut chose, and stay so when it is opened again.)
        e.talking = self.talk_box.isChecked() if self.analysis.scorer.ground else None
        e.views_judged = not self.analysis.settings.before_views
        e.music_length = self.song.duration if self.song else None
        e.music_end = "cut" if self.end_cut.isChecked() else "fade"
        e.hdr_only = self._picks_hdr() and self.settings.value("colour", "hdr") == "hdr"
        e.even_light = self.even_box.isChecked()
        e.steady = self.steady_box.isChecked()
        e.hold_exposure = self.hold_box.isChecked()
        e.on_beat = self.beat_box.isChecked()
        e.beats = self._song_beats()
        e.views = viewmod.Views(self.cameras)
        e.grade = self.grade
        e.slow_motion = self.slow_box.isChecked()
        e.slow_high_rate = self.rate_box.isChecked()
        e.speed_up = self.fast_box.isChecked()
        e.beat_speed = self.beat_speed_box.isChecked()
        e.motions = self.motions
        e.slow_speech = self.rate_talk_box.isChecked()
        e.clip_sound = self._sound_mode()
        e.speech = self.speeches

    def _speeds_anew(self):
        """How the picture moves in the clips, or where someone speaks, became known: Reelcut decides the speeds again.
        In a reopened edit only those of the shots that came in with other clips since: it shows the video as it was
        made until something is changed."""
        new = [s for s in self.edit.shots if s.clip.key in self.strip.fresh] if self.edit is not None else []
        if self.edit is not None and (not self.reopened or new):
            self.refit(new if self.reopened else None)
        else:
            self.refresh()

    def _after_light(self):
        """New light measurements, and perhaps new camera records: with those, Reelcut can tell
        where the camera only carries on (views.py), so its own choice of shots is made again -
        but not in a reopened edit, which shows the video as it was made until something changes."""
        changed, self._views_changed = self._views_changed, False
        with self._by_itself():
            if changed and self.edit is not None and not self.reopened:
                self.refit()
            else:
                self._relight()

    def _relight(self):
        """New light measurements: only the brightness corrections change, not the shots."""
        if self.edit is not None:
            edits.correct_light(self.edit, self.lights)
            self.refresh()

    def refresh(self):
        e = self.edit
        if e is None:
            return
        active = e.active()
        numbers = {id(s): i + 1 for i, s in enumerate(active)}
        tags = {}
        for s in e.shots:
            if s.user is False:
                tags[id(s)] = "Left out by you"
            elif s.note:
                tags[id(s)] = s.note
            elif s.kind == "hand":
                tags[id(s)] = "Added by you"
            elif s.locked:
                tags[id(s)] = "Start and end set by you"
            elif s.user is True:
                tags[id(s)] = "Kept in by you"
            elif s.talk is not None and s.carries_on is None:
                hidden = e.hdr_only and s.clip.colour != "hlg"
                tags[id(s)] = ("Talking to the camera" if s.enabled or hidden else
                               "Left out: no room for more talking in a video this long")
            elif s.carries_on is not None:
                n = numbers.get(id(s.carries_on))
                tags[id(s)] = (f"Left out: the camera just carries on from shot {n}" if n else
                               "Left out: the camera just carries on from a shot already in")
            elif s.kind == "repeat":
                n = numbers.get(id(s.repeat_of)) if s.repeat_of else None
                tags[id(s)] = f"Shows the same as shot {n}" if n else "Shows the same as another shot"
            elif s.kind == "extra":
                tags[id(s)] = "More good footage from this clip"
            elif s.problems:
                tags[id(s)] = "Note: " + ", ".join(s.problems)
        shown = e.shots if self.show_all.isChecked() else e.visible()
        badges = {}
        for s in shown:
            st = self.steady_of(s)
            if self._video_steady(s) is not None:
                badges[id(s)] = "Steadied", True
            elif st is not None and st.steadied:
                badges[id(s)] = "Shakes", False
        sounds = {}
        for s in shown:
            if s.clip.audio:
                kind, loud, _ = edits.own_sound(e, s)
                sounds[id(s)] = (loud if kind != "off" else 0.0, (s.sound, s.volume) != (None, None))
        self.strip.set_shots(shown, numbers, tags, self.selected, badges, sounds)
        self.shot_hints.say("Tick or untick (or press Delete)", "drag to change the order", "click to play it and change it",
                            f"click its speed (1×, ½×){' or its loudspeaker' if sounds else ''} to change that")
        self._spans = edits.spans(e)
        total = e.total()
        self.timeline.selected = self.selected
        self.timeline.set_edit([(x.start, x.end, i, x.shot) for i, x in enumerate(self._spans, 1)], total, self.song,
                               e.music_end, e.beats if e.beat else None)
        self._stay_in_video()
        self._show_line()
        self._as_in_video()
        self._follow()
        if self.player.mode == "shot" and self._captioned and self._playing in e.shots:
            self.player.caption.setText(self._caption(self._playing))      # (it may have been left out, or taken in)

        # The length line
        n_extra = sum(1 for s in active if s.kind == "extra")
        n_rep = sum(1 for s in active if s.kind == "repeat")
        text = f"<b>Video: {mmss(total)}</b>  ·  {len(active)} shots"
        talks = sum(s.talk is not None for s in active)
        if talks:
            text += f"  ·  {talks} of someone talking to the camera"
        more = []
        if n_extra:
            more.append(f"{n_extra} from further good footage")
        if n_rep:
            more.append(f"{n_rep} showing something already in it")
        if more:
            text += f"<br><span style='color:#9aa0a8'>To fill the length: {', '.join(more)}.</span>"
        longest = e.style.lengths[1]
        if e.stretch > 1 and any(s.length > longest + 0.05 for s in active if not s.fixed):
            text += (f"<br><span style='color:#9aa0a8'>Some shots are longer than {longest:g} s: the rest of "
                     f"the footage only carries on from shots already in, so longer shots fill the "
                     f"length instead of bits that skip ahead.</span>")
        off = 0.0 if e.pinned else self._off_the_song()
        if off:
            much = f"{abs(off):.1f} s" if abs(off) < 9.95 else mmss(abs(off))
            text += (f"<br><span style='color:#e0a35f'>It is {much} " + (
                "longer than the song: the song starts again there." if off > 0 else
                "shorter than the song.") + "</span><br><span style='color:#9aa0a8'>The other shots stay as they are when "
                "you change one.</span>")
        elif e.shortfall:
            text += (f"<br><span style='color:#e0a35f'>There is not enough good footage for "
                     f"{mmss(e.wanted_length())}; the video will be {mmss(total)}.</span>")
        elif e.unfit:
            why = ("With the shots you chose yourself" if any(s.user is True for s in active) else
                   "With only whole sentences" if any(s.talk is not None for s in e.shots) else
                   "With shots as long as this style's")
            text += (f"<br><span style='color:#e0a35f'>{why}, it can't be just {mmss(e.wanted_length())}; "
                     f"the video will be {mmss(total)}.</span>")
        self.fit_btn.setVisible(bool(off))
        self.pin_box.setEnabled(e.length_mode != "picks")
        if e.held and e.length_mode == "target" and self._exact is not None and not e.pinned:
            text += ("<br><span style='color:#9aa0a8'>It follows the shots you change. Tick “Keep this length” "
                     "to have the others make up for it.</span>")
        self.length_info.setText(text)

        # Only when someone does; ticked or not, what was found stays known.
        self.talk_box.setVisible(any(r.talks_found for r in self.analysis.results))

        # Each choice shows its length before it is chosen.
        picks = total if e.held and e.length_mode == "picks" else edits.picks_length(e)
        self.len_picks.setText(f"All the good moments ({mmss(picks)})")

        # Music lines
        self.len_song.setEnabled(self.song is not None)
        self.len_song.setText(f"Match the song ({mmss(self.song.duration)})" if self.song else
                              "Match the song (choose music first)")
        self.no_music.setEnabled(self.song is not None)
        longer = bool(self.song is not None and self.song.duration > total + 0.05)     # (also when it was to match it)
        for w in (self.end_label, self.end_fade, self.end_cut):
            w.setEnabled(longer)
        note = ""
        if self.song and self.song.duration < total - 0.05:
            note = (f"The song is shorter than the video, so it starts again from the beginning at "
                    f"{mmss(self.song.duration)}.")
            if e.length_mode != "song":
                note += " Choose “Match the song” to fit the video to it."
        elif self.song and e.length_mode == "song" and not e.shortfall:
            note = ""
        self.music_note.setText(note)
        self.music_note.setVisible(bool(note))
        self._sound_state()
        self._beat_state()
        self._light_note()
        self._hold_note()
        self._steady_note()
        self._speed_note()
        for note in (self.hold_note, self.speed_note):
            note.setVisible(bool(note.text()))
        self._colour_state()
        self._update_trim()
        self._show_words()
        if self.player.mode == "preview" or self.preview_wanted:
            self.preview_timer.start()          # keep the Preview up to date
        if self.player.stands_in:
            self.change_timer.start()
        self._note()

    # ------------------------------------------------------------------ undo
    def _boxes(self) -> dict:
        """The controls Undo puts back as they are; the others (_controls) take more than a box."""
        return {"pin": self.pin_box, "talking": self.talk_box, "on_beat": self.beat_box, "beat_speed": self.beat_speed_box,
                "beats": self.beat_offset_box, "sound": self.sound_box, "even": self.even_box, "hold": self.hold_box,
                "steady": self.steady_box, "slow": self.slow_box, "fast": self.fast_box, "rate": self.rate_box,
                "rate_talk": self.rate_talk_box, "shape": self.shape_box, "size": self.size_box,
                "codec": self.codec_box, "title": self.title_edit, "subtitle": self.subtitle_edit,
                "end_text": self.end_edit, "said_file": self.said_tab.as_file, "said_picture": self.said_tab.in_picture}

    def _controls(self) -> dict:
        """What every control on this page shows, and the settings they are remembered in."""
        def shown(box):
            return (box.isChecked() if isinstance(box, QCheckBox) else box.currentIndex() if isinstance(box, QComboBox)
                    else box.text() if isinstance(box, QLineEdit) else box.value())
        return {"analysis": self.analysis, "style": self.style, "grade": self.grade, "cube": self._cube,
                "film": self._film_last, "song": self.song, "bar_shift": self.bar_shift,
                "order": self.order_box.currentIndex(), "length": self.len_group.checkedId(),
                "seconds": self._target_seconds(), "exact": self._exact, "end": self.end_group.checkedId(),
                "boxes": {name: shown(box) for name, box in self._boxes().items()},
                "origin": self._origin, "work": self._work, "fresh": frozenset(self.strip.fresh),
                "about": (self.reopened, self.reopen_note, self.from_video, self.added_note),
                "settings": {key: self.settings.value(key) for key in REMEMBERED}}

    def _options(self, now: dict) -> dict:
        """Of those (`now`), what the user chooses: a difference here is a step."""
        mode = self._length_mode()
        # (A length that followed the shots is none that was asked for.)
        asked = None if mode != "target" else "it follows" if now["exact"] is not None else now["seconds"]
        return {**now["boxes"], "clips": now["origin"][0],
                "style": now["style"], "grade": now["grade"], "bars": now["bar_shift"],
                "song": now["song"].path if now["song"] else None, "music_end": now["end"],
                "colour": now["settings"]["colour"], "length": (mode, asked)}

    def _option_names(self) -> dict[str, str]:
        """What the options are called when they are taken back. The ones that bring others along come first."""
        def quoted(*names):
            return {name: f"“{self._boxes()[name].text()}”" for name in names}
        return {"clips": lambda before, after: after.window["origin"][1],
                "style": "the style", "song": "the music", "shape": "the shape of the video",
                "size": "the size of the video", "codec": "the kind of file", "colour": "HDR or normal colour",
                "grade": "the colours", "sound": "the sound from the clips", "music_end": "how the music ends",
                "beats": "moving the beats", "bars": "where the bars start",
                "title": "the title", "subtitle": "the text under the title", "end_text": "the text at the end",
                "said_file": "the subtitles as a file", "said_picture": "the subtitles in the picture",
                **quoted("pin", "talking", "on_beat", "beat_speed", "even", "hold", "steady", "slow", "fast", "rate"),
                "rate_talk": "half speed where someone speaks",
                "order": "the order of the shots", "length": "the length of the video"}

    def _note(self):
        """Something may have changed: if the user changed it, it is now a step for Undo (see undo.py)."""
        if self.edit is None or self._hush or self._picking or self._repick_timer.isActive() or self._how:
            return                              # (or on its way to be: another edit, or the same with other clips)
        if QApplication.mouseButtons() != Qt.MouseButton.NoButton:      # a slider or a window on its way
            self.note_timer.start()
            return
        now = self._controls()
        self.history.note(undo.state(self.edit, now, self._options(now)), self._itself)
        self._show_undo()

    @contextmanager
    def _by_itself(self):
        """What happens in here is Reelcut's own doing (something about the clips became known)."""
        self._note()                            # (what the user changed just before it is a step all the same)
        self._itself = True
        try:
            yield
        finally:
            self._itself = False

    @contextmanager
    def _one_step(self):
        """What changes in here is one step to undo."""
        self._hush += 1
        try:
            yield
        finally:
            self._hush -= 1
        self._note()

    def _show_undo(self):
        for b, word, keys, step in ((self.undo_btn, "Undo", "Ctrl+Z", self.history.back()),
                                    (self.redo_btn, "Redo", "Ctrl+Y", self.history.forth())):
            b.setEnabled(step is not None)
            what = undo.describe(*step, self._option_names())[0] if step else "nothing yet"
            b.setToolTip(f"{word}: {what}  ({keys})")

    def _undo(self):
        self._go(-1)

    def _redo(self):
        self._go(1)

    def _go(self, step: int):
        """One step back (-1), or forth again (1)."""
        if self.edit is None or self.pages.currentIndex() != 2 or \
                QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            return
        if self.target_box.drop_typing():       # a length half typed: that is what is taken back
            return
        box = QApplication.focusWidget()
        if isinstance(box, (QSpinBox, QDoubleSpinBox)) and \
                box.text() != f"{box.prefix()}{box.textFromValue(box.value())}{box.suffix()}":
            box.setValue(box.value())           # (and so is any other number)
            return
        if self._picking or self._repick_timer.isActive():
            # Other shot lengths were chosen and the moments aren't picked yet: that is the step to take back.
            if step < 0 and self.history.states:
                said = self.talk_box.isChecked()
                self._drop_repick()
                self._put_back(self.history.states[self.history.at])
                self._say("Undone: " + ("the style" if said == self.talk_box.isChecked() else
                                        self._option_names()["talking"]))
            return
        self._speed_settled(play=False)         # (a speed chosen a moment ago is a step too)
        self._note()                            # (what a slider has just changed)
        ends = self.history.back() if step < 0 else self.history.forth()
        if ends is None:
            self._say("Nothing more to undo" if step < 0 else "Nothing to redo")
            return
        what, shot = undo.describe(*ends, self._option_names())
        self._put_back(self.history.go(step), shot)
        self._say(f"{'Undone' if step < 0 else 'Redone'}: {what}")

    def _say(self, text: str, seconds: float = 6):
        """Something to read beside the edit, for a moment."""
        self._tell(text)
        self.told_timer.start(int(seconds * 1000))

    def _keep_telling(self, text: str):
        """... and for as long as it is so, until "" comes. What is over at once isn't worth a word."""
        self._lasting = text
        if self.told_timer.isActive():
            return                             # (it comes once that is through)
        if text and self.told.isHidden():
            self.told_timer.start(700)
        else:
            self._tell(text)

    def _tell(self, text: str):
        self.told.setText(text)
        self.told.setVisible(bool(text))

    def _put_back(self, st: undo.State, shot: edits.EditShot | None = None):
        """Everything as it stood then. `shot`: the one that changes, to show it."""
        now, shows, was, a = st.window, self.selected, self._spans, self.analysis
        self.settle_timer.stop()
        self.speed_timer.stop()
        self._speed_asked = None
        self.edit = None                        # nothing reacts to the controls while they are set
        self.analysis = now["analysis"]
        self._origin, self._work, self.strip.fresh = now["origin"], now["work"], set(now["fresh"])
        self.reopened, self.reopen_note, self.from_video, self.added_note = now["about"]
        for key, v in now["settings"].items():
            if v is None:
                self.settings.remove(key)
            else:
                self.settings.setValue(key, v)
        self.style = now["style"]
        self._show_style()
        if now["cube"] != self._cube:
            self._offer_cube(*now["cube"])
        self._film_last = now["film"]
        self._set_grade(now["grade"])
        self._show_song(now["song"])
        self.bar_shift = now["bar_shift"]
        for name, box in self._boxes().items():
            v = now["boxes"][name]
            box.blockSignals(True)
            (box.setChecked if isinstance(box, QCheckBox) else box.setCurrentIndex if isinstance(box, QComboBox)
             else box.setText if isinstance(box, QLineEdit) else box.setValue)(v)
            box.blockSignals(False)
            if name == "shape":
                self._size_labels()
        self.order_box.blockSignals(True)
        self.order_box.setCurrentIndex(now["order"])
        self.order_box.blockSignals(False)
        self._set_target(now["seconds"])
        self._exact = now["exact"]
        for group, i in ((self.len_group, now["length"]), (self.end_group, now["end"])):
            group.blockSignals(True)
            group.button(i).setChecked(True)
            group.blockSignals(False)
        self.edit = st.put_back()
        self._sync_edit()                       # (with what has become known since)
        edits.correct_light(self.edit, self.lights)
        self._show_size()
        there = {id(s) for s in self.edit.shots}
        self.selected = s = next((s for s in (shot, shows) if s is not None and id(s) in there), None)
        self._show_folder()
        self._itself = True                     # (going back is no new step)
        try:
            if a is not None and {c.key for c in a.clips} != {c.key for c in self.analysis.clips}:
                media.right_clocks(self.analysis.clips)
                self.start_proxies(self.analysis.clips)     # (what may still be missing for these clips)
                self.start_light(self.analysis.clips)
            self.refresh()
        finally:
            self._itself = False
        if s is not None:
            self.strip.select(s)
        elif shows is not None:
            self._choose_instead(shows, was)
        if self.player.mode == "shot":
            if self.selected is None:
                self.player.release()
            elif s is None:
                pass                            # (the one instead is shown already)
            elif s is not shows or self.player.window_ != (s.start, s.end):
                end = s is shows and abs(self.player.window_[0] - s.start) < 1e-3       # (only its end moved)
                self._show_shot(s, still="end" if end else "start")
            else:
                self.player.set_rate(s.speed)
                self._show_window(s)

    def _set_order_box(self, key):
        self.order_box.blockSignals(True)
        self.order_box.setCurrentIndex(self.order_box.findData(key))
        self.order_box.blockSignals(False)

    def _target_seconds(self) -> int:
        return QTime(0, 0).secsTo(self.target_box.time())

    def _target_edited(self):
        self._exact = None
        self.settings.setValue("target_seconds", self._target_seconds())
        if not self.len_target.isChecked():
            self.len_target.setChecked(True)      # typing a length means "use this length"
        else:
            self._length_changed()

    def _length_changed(self):
        self.settings.setValue("length_mode", self._length_mode())
        self.recut()

    def _music_end_changed(self):
        self.settings.setValue("music_end", "cut" if self.end_cut.isChecked() else "fade")
        self.refit()

    def _order_changed(self):
        key = self.order_box.currentData()
        self.settings.setValue("order", key)
        e = self.edit
        if e is None:
            return
        if e.held and key != "music":
            self._by_hand(None, lambda: setattr(e, "order", key))
            return
        e.order = key                          # (the best shot on the big moment: that needs a new cut)
        if key in ("time", "music"):
            edits.apply_order(e)
        self.recut()

    def _video_shape(self) -> str:
        return self.shape_box.currentData() or "wide"

    def _video_size(self) -> tuple[int, int]:
        return shape.size(self._video_shape(), bool(self.size_box.currentData()))

    def _size_key(self) -> str:
        """The setting that remembers the size: one for each shape (tall is best at 1080p)."""
        return {"wide": "size", "tall": "size_tall", "square": "size_square"}[self._video_shape()]

    def _size_labels(self):
        for i, big in enumerate((True, False)):
            w, h = shape.size(self._video_shape(), big)
            self.size_box.setItemText(i, f"{'4K' if big else '1080p'} ({w} × {h})")

    def _shape_changed(self, *_):
        self.settings.setValue("shape", self._video_shape())
        self._size_labels()
        self._suggest_size()
        if self.selected is not None and self.player.mode == "shot":
            self._show_window(self.selected)
        self._show_place()
        self.refresh()

    def _output_changed(self, *_):
        # The size is remembered only when the clips are 4K: with smaller clips 1080p is always
        # suggested first, so choosing 4K once doesn't make it the default for 1080p clips.
        if self._clips_4k():
            self.settings.setValue(self._size_key(), self.size_box.currentIndex())
        self.settings.setValue("codec", self.codec_box.currentIndex())
        self._show_size()
        self._colour_state()
        self._note()

    def _clips_4k(self) -> bool:
        a = self.analysis
        return a is None or any(max(c.width, c.height) >= 3840 for c in a.clips)

    def _suggest_size(self):
        """4K only when there is 4K footage (and the last choice for 4K clips was 4K); smaller
        clips get 1080p, so nothing is enlarged unless you choose it."""
        first = 1 if self._video_shape() == "tall" else 0     # tall: 1080 x 1920 is as sharp as it gets
        index = int(self.settings.value(self._size_key(), first)) if self._clips_4k() else 1
        self.size_box.blockSignals(True)
        self.size_box.setCurrentIndex(index)
        self.size_box.blockSignals(False)
        self._show_size()

    def _show_size(self):
        big = self.size_box.currentIndex() == 0
        kind = {"wide": "", "tall": "tall ", "square": "square "}[self._video_shape()]
        self.make_btn.setText(f"Make {kind}{'4K' if big else '1080p'} video")
        a = self.analysis
        w, h = self._video_size()
        clips = a.clips if a is not None else []
        kept = [shape.window(c.width, c.height, w, h)[:2] for c in clips]
        if big and a is not None and not self._clips_4k():
            largest = max(a.clips, key=lambda c: c.width * c.height)
            self.size_note.setText(f"The clips are {picture_text(largest).split()[0]}, so 4K only "
                                   "enlarges them. (YouTube does stream 4K uploads a little sharper.)")
            self.size_note.show()
        elif big and kept and max(cw for cw, _ in kept) < w * 0.9:
            most = max(cw for cw, _ in kept)
            phones = ", and is what phones show" if kind else ""
            self.size_note.setText(f"A {kind.strip() or 'wide'} window from these clips is {most} pixels wide, so "
                                   f"{w} × {h} enlarges it. {shape.size(self._video_shape(), False)[0]} × "
                                   f"{shape.size(self._video_shape(), False)[1]} is just as sharp{phones}.")
            self.size_note.show()
        else:
            self.size_note.hide()

    def _picks_hdr(self) -> bool:
        """True when every moment the AI picked is HLG (HDR) footage, but for those the user left out: then other footage
        isn't used to fill the length."""
        e = self.edit
        picks = [x for x in e.shots if x.kind == "pick" and x.user is not False] if e else []
        return bool(picks) and all(x.clip.colour == "hlg" for x in picks)

    def _hdr(self) -> bool:
        """The video stays HDR when HDR is chosen and every shot in it is HLG footage."""
        e = self.edit
        return (e is not None and self.settings.value("colour", "hdr") == "hdr"
                and render.can_be_hdr([render.Shot(x.clip, x.start, x.end) for x in e.active()]))

    def _not_hdr(self) -> str:
        """What keeps the video from being HDR, in words."""
        act = self.edit.active()
        n = [str(i) for i, x in enumerate(act, 1) if x.clip.colour != "hlg"]
        so = "so the video is in normal colour"
        if len(n) == len(act):
            return f"The footage isn't HDR (HLG), {so}"
        if len(n) == 1:
            return f"Shot {n[0]} isn't HDR (HLG) footage, {so}. Untick it to have it in HDR"
        which = f"Shots {listed(n, 'and')}" if len(n) < 7 else f"{len(n)} of the {len(act)} shots"
        return f"{which} aren't HDR (HLG) footage, {so}. Untick them to have it in HDR"

    def _colour_changed(self, *_):
        self.settings.setValue("colour", self.colour_box.currentData())
        e = self.edit
        if e is None:
            return
        self._sync_edit()
        out = [s for s in e.active() if s.user is None and s.clip.colour != "hlg"] if e.hdr_only else []
        if not out:
            self.refit()
        elif e.held:                           # footage in normal colour has to go, and the other shots stay as they are
            self._by_hand(None, lambda: [setattr(s, "auto", False) for s in out])
        else:
            self.recut()

    def _colour_state(self):
        e = self.edit
        if e is None:
            return
        # Offered when the video is HDR then, or would be without what was ticked by hand.
        offered = self._picks_hdr() or render.can_be_hdr([render.Shot(x.clip, x.start, x.end) for x in e.active()])
        want = self.settings.value("colour", "hdr")
        self.colour_box.blockSignals(True)
        self.colour_box.setEnabled(offered)
        key = want if offered else "normal"
        self.colour_box.setCurrentIndex(max(0, self.colour_box.findData(key)))
        self.colour_box.blockSignals(False)
        hdr = self._hdr()
        self.codec_box.setEnabled(not hdr)
        normal = sorted({short_name(x.clip) for x in e.shots if x.clip.colour != "hlg"})
        if hdr:
            text = ("10-bit H.265 in HLG, labelled so YouTube shows it as HDR. "
                    "(The Preview here is in normal colour.)")
            if normal and e.hdr_only:
                text += (f" Footage in normal colour ({', '.join(normal)}) is used only if you tick it, "
                         f"which would make the video normal colour.")
            elif normal:
                text += f" With footage in normal colour in it ({', '.join(normal)}), it would be in normal colour."
            self.colour_note.setText(text)
        elif want == "hdr" and e.active():
            self.colour_note.setText(self._not_hdr() + ".")
        else:
            self.colour_note.setText("Converted to normal colour: looks the same on every screen.")
        flat = sorted({short_name(x.clip) for x in e.active() if x.clip.log and not x.clip.conversion})
        if flat:
            self.colour_note.setText(f"Clips {', '.join(flat)} are flat and greyish (D-Log M). To turn them into normal "
                                     f"colour, go back to the clips and choose their conversion file.")

    def _repick(self):
        """Picks the moments again for new shot lengths, or with or without all the talking to the camera (no AI
        needed, about a second)."""
        if self.analysis is None or self.is_busy("repick"):
            return
        if self._picks_are_right():
            self.recut()
            return
        lengths, talking = self.style.lengths, self.talk_box.isChecked()
        self._busy("Picking the moments again" + (f" for {lengths[0]:g}–{lengths[1]:g} s shots…" if tuple(lengths) !=
                   tuple(self.analysis.settings.shot_lengths) else "…"), stop=False)
        self._picking = True
        a = self.analysis

        def work(job):
            b = pipeline.repick(a, lengths, progress=lambda *p: job.progress.emit(p), cancel=job.cancelled,
                                talking=talking)
            self.server.stop()
            return b

        def progress(p):
            stage, done, total, _ = p
            if stage == "repeats" and total:
                self.busy_label.setText(f"Checking which moments show the same thing: {done} of {total}")
                self.busy_bar.setValue(int(1000 * done / total))

        def done(b):
            if job.cancelled():                # taken back, or another edit was opened meanwhile
                return
            self._picking = False
            self._busy(None)
            self.analysis = b
            shot, was, self.selected = self.selected, self._spans, None
            self._new_edit(self.edit)
            if shot is not None:
                self._choose_instead(shot, was)
            if not self._picks_are_right():
                self._repick_timer.start()     # changed again while picking

        def failed(msg):
            if job.cancelled():
                return
            self._picking = False
            self._busy(None)
            if msg:
                self.problem(msg)
        job = self.run_job("repick", work, progress, done, failed)

    def _drop_repick(self):
        """Picking the moments again, waiting or on its way, isn't wanted any more."""
        self._repick_timer.stop()
        if self._picking:
            self._picking = False
            self.drop_job("repick")             # (gone at once: the next one needn't wait for it to end)
            self._busy(None)

    def _toggle_shot(self, shot):
        """Ticks a shot, or unticks it. When it was the chosen one, the one after it in the video is chosen instead (or
        the one before, at the end): one goes on at the same place."""
        out, was = shot.enabled, self._spans
        self._by_hand(shot, lambda: setattr(shot, "user", not shot.enabled))
        if out and shot is self.selected:
            self._choose_instead(shot, was, scroll=False)   # (the mouse is on the tick box: another click brings it back)

    def _choose_instead(self, shot, was: list[edits.Span], scroll=True):
        """The chosen shot isn't in the video any more (as it `was`): the one that is at its place now is chosen."""
        there = next(((x.start + x.end) / 2 for x in was if x.shot is shot), None)
        x = edits.span_at(edits.same_place(there, was, self._spans), self._spans) if there is not None else None
        if x is None:                           # (it was the only one)
            return
        self._select(x.shot, scroll=scroll)
        if self.player.mode == "shot" or self.player.stands_in:
            self._show_shot(x.shot, still="start")

    def _leave_out(self):
        """The Delete key: the chosen shot is left out of the video. (It stays in the row, to be ticked again.)"""
        s = self.selected
        if s is not None and self.edit is not None and s in self.edit.shots and s.enabled:
            self._toggle_shot(s)
            self.strip.select(self.selected)

    def _reordered(self, shown):
        e = self.edit
        ids = {id(s) for s in shown}
        self._set_order_box("custom")
        self.settings.setValue("order", "custom")

        def change():
            e.shots = list(shown) + [s for s in e.shots if id(s) not in ids]
            e.order = "custom"
        self._by_hand(None, change)

    def _select(self, shot, play=False, scroll=True):
        if self._speed_asked is not None and self._speed_asked[0] is not shot:
            self._speed_settled(play=False)     # (its slider was moved a moment ago)
        self.selected = shot
        self.strip.select(shot, scroll)
        self.timeline.selected = shot
        self.timeline.update()
        self._update_trim()
        if self.said_tab.in_clip.isChecked():
            self._show_words()
        if play:
            self._play_shot(shot)

    def _stepped(self, shot):
        """The arrow keys: the shot before or after is chosen, and its first picture shown."""
        self._select(shot)
        x = next((x for x in self._spans if x.shot is shot), None)
        if self.player.mode != "preview":
            self._show_shot(shot, still="start")
        elif x is not None:
            self.player.seek(edits.same_place(x.start, self._spans, self._shown.spans))

    # ------------------------------------------------------------------ the place in the video
    def _show_line(self):
        """The line on the timeline stands where the picture is in the video: in the Preview, or in a shot played from
        its clip. (After a change, the Preview shows the video as it was until the new one is made.) When the picture
        isn't in the video, the line stays where it was, at the same shot."""
        p, now = self.player, self._spans
        at, was = self._line
        x = next((x for x in now if x.shot is self._playing), None) if p.mode == "shot" else None
        if self._wanted is not None:
            at = min(self._wanted[0], now[-1].end if now else 0.0)      # (under the mouse, which is ahead of the picture)
        elif p.mode == "preview" and self._shown is not None:
            at = edits.same_place(p.place, self._shown.spans, now)
        elif x is not None:
            at = min(max(x.start + (p.place - x.clip_from) / x.speed, x.start), x.end)
        elif at is not None and was is not now:
            at = edits.same_place(at, was, now)
        self._line = (at, now)
        self.timeline.set_playhead(at)
        self.clipbar.set_place(self._in_clip())
        x = edits.span_at(at, now) if at is not None else None
        if x is None:
            self.strip.set_place(None)
        else:
            self.strip.set_place(x.shot, (at - x.start) / max(x.end - x.start, 0.01), follow=p.preview_playing)

    def _in_clip(self) -> float | None:
        """Where in the chosen shot's clip the picture is that is shown, by itself or in the Preview; None when it is of
        another shot."""
        s, at, mode = self.selected, self.player.place, self.player.mode
        if s is None:
            return None
        if mode == "shot":
            return at if self._playing is s else None
        x = edits.span_at(at, self._shown.spans) if mode == "preview" and self._shown is not None else None
        return x.clip_from + (at - x.start) * x.speed if x is not None and x.shot is s else None

    def _stay_in_video(self):
        """When the shot the Preview is in has been left out of the video, it goes on with the next one at once."""
        p, made = self.player, self._shown
        if p.mode != "preview" or made is None:
            return
        x = edits.span_at(p.place, made.spans)
        if x is not None and not any(y.shot is x.shot for y in self._spans):
            p.seek(edits.same_place(edits.same_place(p.place, made.spans, self._spans), self._spans, made.spans))

    def _look_there(self, t: float, shot, first: bool):
        """The mouse is down on the timeline at `t`, where `shot` is (`first`: it just went down there, else it was
        dragged there): that moment is shown, standing still."""
        if first:
            self._plays_on = self.player.preview_playing
        self._wanted = (t, shot)
        self._show_line()
        if not self._look_due.isActive():
            self._look_due.start(0)

    def _look(self, now: bool = False):
        """Shows the moment asked for last, in the Preview when that is open, or else from the shot's clip. Opening a
        clip takes the player a moment, so the mouse can be ahead: then it waits until the clip before has been seen
        (`now`: it doesn't)."""
        if self._wanted is None:
            return
        (t, shot), p = self._wanted, self.player
        x = next((x for x in self._spans if x.shot is shot), None)
        whole = p.mode == "preview" and self._shown is not None
        if x is not None and not (now or whole or p.takes(proxies.proxy_path(shot.clip))):
            self._look_due.start(10)
            return
        self._wanted = None
        if x is None:                           # (it was left out meanwhile)
            return
        if shot is not self.selected:
            self._select(shot)
        if whole:
            p.look(edits.same_place(t, self._spans, self._shown.spans))
        else:
            self._show_shot(shot, still="there", at=x.clip_from + (t - x.start) * x.speed)

    def _looked(self, dragged: bool):
        """The mouse button was let go: the Preview plays on from there if it was playing. A shot shown from its clip
        plays on after a click, and stands still after a drag."""
        self._look_due.stop()
        self._look(now=True)
        if self._plays_on or not dragged and self.player.mode == "shot":
            self.player.play_on()
        self._plays_on = False

    def _update_trim(self):
        s = self.selected
        e = self.edit
        if s is None or e is None or s not in e.shots:
            self.clipbar.set_shot(None, [], 1, 1)
            self.trim_label.setText("")
            self.untrim.setEnabled(False)
            self._show_rows()
            return
        others = [(o.start, o.end) for o in self._parts(s)]
        lengths = edits.beat_lengths(e, s)          # (with the cuts on the beat, a bar goes from beat to beat)
        self.clipbar.set_shot(s, others, max(1.0, 2 * e.style.overlap(e.beat) + 0.1) * s.speed, s.clip.duration,
                              None if lengths is None else lengths * s.speed,
                              (e.style.shortest + e.style.longest) / 2 * s.speed,
                              None if lengths is None else e.beat * s.speed)
        self._trim_text(s, s.start, s.end)
        self.untrim.setEnabled(s.locked and (s.kind != "hand" or (s.start, s.end) != (s.pick_start, s.pick_end)))
        self._show_rows()

    def _show_rows(self):
        """The rows with what can be changed in the chosen shot, for what it is now."""
        for show in (self._show_steadied, self._show_speed, self._show_own_sound, self._show_bright, self._show_blacks,
                     self._show_warm, self._show_place):
            show()
        self.shot_rows.arrange()

    def _rows_have(self, wide: int):
        # The tick for steadying stands beside the clip's bar, where it costs the picture nothing, or under it.
        beside = wide >= 1100
        self.trim_grid.addWidget(self.steady_part, *((0, 2, Qt.AlignmentFlag.AlignVCenter) if beside else (1, 0, 1, 4)))
        self.steady_lay.setDirection(QBoxLayout.Direction.TopToBottom if beside else QBoxLayout.Direction.LeftToRight)
        self.steady_lay.setContentsMargins(*((8, 0, 8, 0) if beside else (0, 0, 0, 0)))
        self.shot_rows.wide = wide
        self.shot_rows.arrange()

    def _parts(self, s) -> list:
        """The other shots of the same clip that are in the video."""
        return [o for o in self.edit.active() if o.clip is s.clip and o is not s]

    def _other_part(self, i):
        """Another shot of the clip was clicked in the bar."""
        self._select(self._parts(self.selected)[i], play=True)

    def _part_drawn(self, bar, a, b):
        """Another part of the clip is being drawn in the bar: shows the picture at the end that moves."""
        s = self.selected
        if s is None or not proxies.ready(s.clip):
            return
        self.player.show_still(proxies.proxy_path(s.clip), a, b, a if bar == "start" else max(a, b - LAST_PICTURE),
                               f"Another part of {short_name(s.clip)}, {mmss(a, True)} – {mmss(b, True)}: "
                               "let go to add it to the video", rate=s.speed)
        self._show_window(s)
        new = edits.another_part(s, a, b)       # (it is no shot yet: nothing is set for it, and it isn't steadied)
        new.auto_light = s.auto_light
        self.player.video.set_steadied(None)
        self.player.set_look(*self._look_of(new), "a part")

    def _add_part(self, a, b):
        """The user chose another part of the selected shot's clip: a shot of its own."""
        e, s = self.edit, self.selected
        if e is None or s is None:
            return
        mid = (a + b) / 2
        res = next((r for r in self.analysis.results if r.clip.key == s.clip.key), None)
        seen = next((g.verdict.description for g in (res.groups if res else [])
                     if g.verdict is not None and g.start <= mid <= g.end), "")
        still = project.analysis_context(self.analysis)(s.clip, mid)[2]
        new = edits.another_part(s, a, b, seen, still)
        self._by_hand(new, lambda: edits.put_in(e, new, s))
        self._select(new, play=True)

    def _trim_text(self, s, start: float, end: float):
        """What the shot is, beside its yellow bars: with the start and end it has, or would have."""
        state = "in the video" if s.enabled else "not in the video"
        played = "" if abs(s.speed - 1) < 1e-3 else f", {speed.describe(s.speed)}"
        self.trim_label.setText(f"<b>{short_name(s.clip)}</b>  {mmss(start, True)} – {mmss(end, True)}  "
                                f"({(end - start) / s.speed:.1f} s{played}, {state})<br>"
                                f"<span style='color:#9aa0a8'>{s.description}</span>" + self._frozen_line(s, start, end)
                                + self._hold_line(s) + self._steady_line(s))

    def _frozen_line(self, s, start: float, end: float) -> str:
        """Says when the picture stands still in a part of the shot while its sound goes on: it is no fault of Reelcut's."""
        res = next((r for r in self.analysis.results if r.clip.key == s.clip.key), None) if self.analysis else None
        for a, b in res.frozen if res is not None else ():
            if min(end, b) - max(start, a) > 0.2:
                until = "" if b >= s.clip.duration - 0.1 else f" to {mmss(b)}"
                return (f"<br><span style='color:#e0a35f'>The picture stands still from {mmss(a)}{until}: the camera "
                        f"recorded it that way.</span>")
        return ""

    def _show_bright(self):
        s, e = self.selected, self.edit
        on = s is not None and e is not None and s in e.shots
        self.bright_row.setVisible(on)
        if not on:
            return
        stops, black = s.correction(e.even_light)
        self.bright.blockSignals(True)
        self.bright.setValue(int(round(stops * 10)))
        self.bright.blockSignals(False)
        amount = "as filmed" if abs(stops) < 0.05 else f"{stops:+.1f} stop{'s' if abs(stops) >= 1.05 else ''}"
        if s.exposure is not None:
            who = "set by you"
        elif not light.measurable(s.clip):
            who = "this footage can't be measured"
        elif s.clip.key not in self.lights:
            who = "measuring the light…"
        elif not e.even_light:
            who = "evening out is off"
        else:
            who = "Reelcut's choice"
        self.bright_label.setText(f"{amount}  ·  <span style='color:#9aa0a8'>{who}</span>")
        self.bright_auto.setEnabled(s.exposure is not None)

    def _bright_moved(self, v):
        s = self.selected
        if s is None:
            return
        s.exposure = v / 10
        self.refresh()
        self.change_timer.start()

    def _bright_reset(self):
        if self.selected is not None:
            self.selected.exposure = None
            self.refresh()
            self.change_timer.start()

    def _show_blacks(self):
        s, e = self.selected, self.edit
        on = s is not None and e is not None and s in e.shots
        self.blacks_row.setVisible(on)
        if not on:
            return
        self.blacks.blockSignals(True)
        self.blacks.setValue(int(round(s.blacks * 100)))
        self.blacks.blockSignals(False)
        self.blacks_label.setText(f"{s.blacks * 100:+.0f}  ·  <span style='color:#9aa0a8'>set by you</span>" if s.blacks
                                  else "as filmed")
        self.blacks_reset.setEnabled(bool(s.blacks))

    def _blacks_moved(self, v):
        s = self.selected
        if s is None:
            return
        s.blacks = v / 100
        self._show_blacks()
        self.settle_timer.start()
        self.change_timer.start()

    def _show_warm(self):
        s, e = self.selected, self.edit
        on = s is not None and e is not None and s in e.shots
        self.warm_row.setVisible(on)
        if not on:
            return
        self.warm.blockSignals(True)
        self.warm.setValue(int(round(s.warmth * 20)))
        self.warm.blockSignals(False)
        amount = f"{abs(s.warmth):.0%} {'warmer' if s.warmth > 0 else 'cooler'}" if s.warmth else "as filmed"
        self.warm_label.setText(amount + ("  ·  <span style='color:#9aa0a8'>set by you</span>" if s.warmth else ""))
        self.warm_reset.setEnabled(bool(s.warmth))

    def _warm_moved(self, v):
        s = self.selected
        if s is None:
            return
        s.warmth = v / 20
        self._show_warm()
        self.settle_timer.start()
        self.change_timer.start()

    # ------------------------------------------------------------------ the sound of a single shot
    def _any_sound(self) -> bool:
        """Whether any of the clips has sound of its own. (Drones record none.)"""
        return self.analysis is not None and any(c.audio for c in self.analysis.clips)

    def _heard(self) -> list[int]:
        """The numbers of the shots whose own sound is heard in the video."""
        e = self.edit
        return [i for i, s in enumerate(e.active(), 1) if edits.own_sound(e, s)[0] != "off"]

    def _show_own_sound(self):
        s, e = self.selected, self.edit
        on = s is not None and e is not None and s in e.shots and self._any_sound()
        self.own_sound_row.setVisible(on)
        if not on:
            return
        kind, v, why = edits.own_sound(e, s)
        for w in (self.own_sound, self.own_sound_box):
            w.setEnabled(why != "none")
            w.blockSignals(True)
        self.own_sound.setValue(min(range(len(sound.BY_HAND)), key=lambda i: abs(sound.BY_HAND[i] - v)))
        self.own_sound_box.setCurrentIndex(self.own_sound_box.findData(kind))
        for w in (self.own_sound, self.own_sound_box):
            w.blockSignals(False)
        by_hand = (s.sound, s.volume) != (None, None)
        self.own_sound_auto.setEnabled(by_hand)
        amount = "as loud as the others" if v == 1 else f"{v * 100:.0f} %"
        if kind == "off":                       # (one that Reelcut leaves silent is heard when it is clicked: see _loudness)
            amount = "silent" if by_hand or why == "none" else "silent in the video"
        who = {"none": "this clip was filmed without sound", "unused": "the clips' sound isn't used in this video",
               "speed": "it plays in slow motion" if s.speed < 1 else "it is sped up", "nobody": "nobody speaks in it",
               "soon": "listening for speech…" if self._listening else ""}.get(why, "")
        if by_hand and why != "none":
            who = "set by you" + (f"; {who}" if who else "") + ("; this loud in the Preview" if v > 1 else "")
        who = who or "Reelcut's choice"
        self.own_sound_label.setText(f"{amount}  ·  <span style='color:#9aa0a8'>{who}</span>")

    def _own_sound_moved(self, i: int):
        s = self.selected
        if s is None or self.edit is None:
            return
        edits.set_volume_by_hand(self.edit, s, sound.BY_HAND[i])
        self._show_own_sound()
        self._sound_follows(s)
        self.settle_timer.start()

    def _choose_sound(self, s, kind: str | None, volume: float | None = None):
        """What is heard of a shot's own sound ("speech", "all" or "off"; None: Reelcut's own choice), or how loud."""
        e = self.edit
        if s is None or e is None or s not in e.shots:
            return
        if volume is not None:
            edits.set_volume_by_hand(e, s, volume)
        else:
            edits.choose_sound(e, s, kind)
        self._sound_follows(s)
        self.refresh()

    @staticmethod
    def _loudness(s) -> float:
        """How loud a shot plays when it is clicked: as in the video, but no louder than it was recorded. (One that Reelcut
        leaves silent is heard all the same: that is how one finds out what there is to hear.)"""
        return 1.0 if s.volume is None else min(1.0, s.volume)

    def _sound_follows(self, s):
        if self._playing is s:
            self.player.set_volume(self._loudness(s))

    def _sounds_to_choose(self, s) -> QMenu:
        menu = QMenu(self)
        menu.addSection("Sound of this shot")
        now, v, _ = edits.own_sound(self.edit, s)
        for kind, name in OWN_SOUND.items():
            a = menu.addAction(name)
            a.setCheckable(True)
            a.setChecked(kind == now)
            a.triggered.connect(lambda _=False, kind=kind: self._choose_sound(s, kind))
        menu.addSection("How loud")
        named = {0.5: "Quieter: 50 %", 1.0: "As loud as the others", 2.0: "Louder: 200 %"}
        for x in sorted({*named, *([v] if now != "off" else [])}):
            a = menu.addAction(named.get(x) or f"{x * 100:.0f} % (now)")
            a.setCheckable(True)
            a.setChecked(now != "off" and x == v)
            a.triggered.connect(lambda _=False, x=x: self._choose_sound(s, None, volume=x))
        menu.addSeparator()
        a = menu.addAction("Let Reelcut choose")
        a.setEnabled((s.sound, s.volume) != (None, None))
        a.triggered.connect(lambda: self._choose_sound(s, None))
        return menu

    # ------------------------------------------------------------------ speed
    def _show_speed(self):
        s, e = self.selected, self.edit
        on = s is not None and e is not None and s in e.shots
        self.speed_row.setVisible(on)
        if not on:
            return
        asked = self._speed_asked is not None and self._speed_asked[0] is s
        v = self._speed_asked[1] if asked else s.speed
        typing, self._speed_of = self.speed_box.typing() and self._speed_of is s, s
        for w, value in ((self.speed_slider, min(range(len(speed.BY_HAND)), key=lambda i: abs(speed.BY_HAND[i] - v))),
                         (self.speed_box, v)):
            if w is self.speed_box and typing:
                continue                        # (what is being typed stays)
            w.blockSignals(True)
            w.setValue(value)
            w.blockSignals(False)
        self.speed_auto.setEnabled(s.speed_set is not None or asked)
        why = {"fast": "Reelcut's choice: the picture moves fast",
               "rate": f"Reelcut's choice: filmed at {s.clip.fps:.0f} frames a second",
               "slow": "Reelcut's choice: a slow, steady pass",
               "beat": "Reelcut's choice: keeps its moment on the beat",
               "hand": "set by you"}.get(s.speed_why, "")
        if asked:
            why = "set by you"
        elif s.speed_short:
            why += (f". The shot is shorter for it ({s.length:.1f} s instead of {s.unsped:.1f}): "
                    f"its clip has no more footage")
        elif not why and s.speed_set is None and not s.fixed:
            why = "Reelcut's choice"
        if v < 1 and not speed.smooth_enough(s.clip, v):
            why += (f"; filmed at {s.clip.fps:.0f} frames a second, so it won't be smooth"
                    if s.clip.fps else "; it won't be smooth")
        self.speed_label.setText(speed.describe(v) + (f"  ·  <span style='color:#9aa0a8'>{why}</span>" if why else ""))

    def _ask_speed(self, v: float):
        """The slider or the number box was moved to a speed. If the shot is playing, it plays at that speed at once;
        the edit follows when the slider has come to rest."""
        if self.selected is None:
            return
        self._speed_asked = (self.selected, speed.as_set(v))
        self._show_speed()
        if self._playing is self.selected:
            self.player.set_rate(self._speed_asked[1])
        self.speed_timer.start()

    def _speed_settled(self, play: bool = True):
        if self.speed_slider.isSliderDown() and play:
            return                              # (once it is let go)
        self.speed_timer.stop()
        asked, self._speed_asked = self._speed_asked, None
        if asked is not None:
            self._set_speed(*asked, play=play)

    def _set_speed(self, s, v: float | None, play: bool = True):
        """The user's speed for a shot, or None for Reelcut's own choice."""
        e, p = self.edit, self.player
        self._speed_asked = None
        if s is None or e is None or s not in e.shots:
            return
        on = p.mode == "shot" and self._playing is s and p.media.isPlaying()
        self._by_hand(s, lambda: edits.set_speed_by_hand(e, s, v))
        if not play:
            return
        self._show_shot(s, go_on=on)            # (played from its start, unless it is playing already)

    def _speed_reset(self):
        self._set_speed(self.selected, None)

    def _menu_for(self, s, make):
        """What to choose from, where the mouse is: a mark on a shot's picture was clicked, or the right button. That
        chooses the shot, but it isn't played for it."""
        where = QCursor.pos()

        def show():                             # (once the click itself is over)
            if self.edit is None or s not in self.edit.shots:
                return
            if self.selected is not s:
                self._select(s)
                if self.player.mode in ("shot", None):
                    self._show_shot(s, still="start")
            self.shot_menu = make(s)
            self.shot_menu.popup(where)
        QTimer.singleShot(0, show)

    def _shot_menu(self, s) -> QMenu:
        menu = self._speeds_to_choose(s)
        if self._any_sound():
            menu.addSeparator()
            more = self._sounds_to_choose(s)
            more.setTitle("Sound of this shot")
            more.setEnabled(bool(s.clip.audio))
            menu.addMenu(more)
        return menu

    def _speeds_to_choose(self, s) -> QMenu:
        menu = QMenu(self)
        menu.addSection("Speed of this shot")
        listed = s.speed in speed.QUICK
        for v in sorted({*speed.QUICK, s.speed}):
            name = speed.describe(v)
            a = menu.addAction(name[0].upper() + name[1:])
            a.setCheckable(True)
            a.setChecked(v == s.speed)
            if v == s.speed and not listed:
                a.setText(f"{speed.number(v)} (now)")
            a.triggered.connect(lambda _=False, v=v: self._set_speed(s, speed.as_set(v)))
        menu.addAction("Another speed…").triggered.connect(lambda: self._another_speed(s))
        menu.addSeparator()
        a = menu.addAction("Let Reelcut choose")
        a.setEnabled(s.speed_set is not None)
        a.triggered.connect(lambda: self._set_speed(s, None))
        return menu

    def _another_speed(self, s):
        v, ok = QInputDialog.getDouble(
            self, "The speed of this shot", f"How fast shall it play, from {speed.LEAST:g} to {speed.MOST:g}?\n"
            "1 is as filmed, 0.5 is half speed, 2 is twice as fast.", s.speed, speed.LEAST, speed.MOST, 2, step=0.05)
        if ok:
            self._set_speed(s, speed.as_set(v))

    def _speed_note(self):
        e = self.edit
        if e is None:
            return
        act = e.active()
        groups: dict[str, list[int]] = {}
        for i, s in enumerate(act):
            if s.speed_why and abs(s.speed - 1) > 1e-3:
                groups.setdefault(s.speed_why, []).append(i + 1)
        n = len(groups.get("beat", []))
        self.beat_speed_box.setText("Up to 10 % faster, rather than trim a shot" +
                                    (f": {n} shot{'s' if n > 1 else ''}" if n else ""))
        motions = self.motions
        high = [s for s in e.shots if speed.high_rate(s.clip)]
        self.rate_box.setVisible(bool(high))
        speech = {edits.speaks(e, s) for s in high}      # (None: not listened to yet, or it can't be: a damaged clip)
        self.rate_talk_box.setVisible(e.slow_high_rate and e.clip_sound != "off" and
                                      (True in speech or None in speech and not self._listening or
                                       bool(high) and e.slow_speech))

        def rates(ns):
            return " or ".join(f"{r:.0f}" for r in sorted({round(act[k - 1].clip.fps) for k in ns})) + " fps"

        def could(slow_motion, speed_up):
            """Shots Reelcut would play at another speed with that option on."""
            return [i + 1 for i, s in enumerate(act) if not s.fixed and s.speed_set is None
                    and edits.speaks(e, s) is False and not (e.clip_sound == "all" and s.clip.audio)
                    and not (e.slow_high_rate and speed.high_rate(s.clip))
                    and speed.choose(s.clip, motions.get(s.clip.key), s.start, s.end, slow_motion, speed_up)[1]]

        def which(ns):
            return f"Shot{'s' if len(ns) > 1 else ''} {_numbers(ns)}"
        parts = []
        if self.motion_progress and any(s.clip.key not in motions for s in act):
            done, total = self.motion_progress
            parts.append(f"Checking how the picture moves: {done} of {total}…")
        if "rate" in groups:
            ns = groups["rate"]
            parts.append(f"{which(ns)} {'were' if len(ns) > 1 else 'was'} filmed at {rates(ns)}, so "
                         f"{'they play' if len(ns) > 1 else 'it plays'} at half speed.")
        # (Not slowed, though perhaps a few percent faster to end on a beat.)
        talking = [i + 1 for i, s in enumerate(act) if speed.high_rate(s.clip) and s.speed >= 1
                   and not s.fixed and s.speed_set is None and edits.speaks(e, s) is not False]
        if e.slow_high_rate and talking:
            if self._listening:
                parts.append("Listening for speech in the clips…")
            else:
                heard = [n for n in talking if edits.speaks(e, act[n - 1])]
                unheard = [n for n in talking if n not in heard]
                for ns, why in ((heard, "someone speaks in"), (unheard, "Reelcut could not listen to")):
                    if ns:
                        it, isnt = ("them", "they aren't") if len(ns) > 1 else ("it", "it isn't")
                        parts.append(f"{which(ns)} {'were' if len(ns) > 1 else 'was'} filmed at {rates(ns)}, but {why} {it}, "
                                     f"so {isnt} slowed down.")
                parts.append(f"Tick “also where someone speaks” to slow {'them' if len(talking) > 1 else 'it'} too.")
        elif not e.slow_high_rate and (ns := [i + 1 for i, s in enumerate(act) if speed.high_rate(s.clip)
                                              and not s.fixed and s.speed_set is None]):
            parts.append(f"{which(ns)} {'were' if len(ns) > 1 else 'was'} filmed at {rates(ns)}: tick “Half speed "
                         f"for clips…” to play {'them' if len(ns) > 1 else 'it'} at half speed.")
        if "fast" in groups:
            ns = groups["fast"]
            parts.append(f"{which(ns)} move{'s' if len(ns) == 1 else ''} fast, so "
                         f"{'they play' if len(ns) > 1 else 'it plays'} at half speed.")
        elif not e.slow_motion and (ns := could(True, False)):
            parts.append(f"{which(ns)} move{'s' if len(ns) == 1 else ''} fast: tick “Slow motion” to "
                         f"play {'them' if len(ns) > 1 else 'it'} at half speed.")
        if "slow" in groups:
            ns = groups["slow"]
            rates = " or ".join(sorted({f"{act[k - 1].speed:g}" for k in ns}))
            parts.append(f"{which(ns)} {'are slow, steady passes' if len(ns) > 1 else 'is a slow, steady pass'}, "
                         f"so {'they play' if len(ns) > 1 else 'it plays'} {rates} times as fast.")
        elif not e.speed_up and (ns := could(False, True)):
            parts.append(f"{which(ns)} {'are slow, steady passes' if len(ns) > 1 else 'is a slow, steady pass'}: "
                         f"tick “Speed up slow parts” to play {'them' if len(ns) > 1 else 'it'} faster.")
        if "hand" in groups:
            parts.append(f"{which(groups['hand'])}: the speed you set.")
        if not parts and act and (e.slow_motion or e.speed_up) and not self.motion_progress:
            if e.slow_motion and not any(speed.smooth_enough(s.clip, speed.SLOW) for s in act):
                parts.append("Slow motion needs clips filmed at 50 frames a second or more.")
            else:
                parts.append("Every shot plays as filmed.")
        if e.clip_sound == "all" and any(s.clip.audio for s in act) and (e.slow_motion or e.speed_up):
            parts.append(("Other shots" if "rate" in groups else "Shots") + " whose own sound is heard keep their speed.")
        elif (e.slow_motion or e.speed_up) and not talking and not e.slow_speech and any(edits.speaks(e, s) for s in act):
            parts.append("Shots in which someone speaks keep their speed.")
        if e.clip_sound != "off" and e.slow_speech and any(act[k - 1].clip.audio for k in groups.get("rate", [])):
            parts.append("In Reelcut's slow motion a shot's own sound isn't heard, but you can turn it on for each shot.")
        self.speed_note.setText(" ".join(parts))

    # ------------------------------------------------------------------ the looks
    def _offer_cube(self, lut: str, name: str):
        """The user's own .cube file as the last of the looks ("" = there is none)."""
        self._cube = (lut, name)
        box, slider, value, about = self.look_rows[looks.OWN]
        box.setText(box.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 104))
        box.setToolTip(f"Your own .cube file, {name}")
        box.setVisible(bool(lut))
        about.setVisible(bool(lut))
        if not lut:
            slider.hide()
            value.hide()

    def _look_ticked(self, key: str, on: bool):
        much = (self.look_rows[key][1].value() or 100) / 100 if on else None       # as much as before
        grade = self.grade.with_look(key, much)
        if key == looks.OWN:
            lut, name = self._cube if on else ("", "")
            grade = replace(grade, lut=lut, lut_name=name)
        self._set_grade(grade, show=True)

    def _choose_cube(self):
        start = self.settings.value("look_folder", "")
        path, _ = QFileDialog.getOpenFileName(self, "Choose a .cube colour file", start, "Colour look-up tables (*.cube)")
        if path:
            self.use_cube(Path(path))

    def use_cube(self, path: Path):
        """The user's own .cube file as a look. A copy is kept, so reopened edits still find it."""
        try:
            lut = looks.add_cube(path)
        except (looks.BadCube, OSError) as ex:
            self.problem(f"“{path.name}” can't be used as a look: {ex}.")
            return
        self.settings.setValue("look_folder", str(path.parent))
        self.settings.setValue("look_file", lut)
        self.settings.setValue("look_file_name", path.stem)
        much = self.grade.strength(looks.OWN) or 1.0
        self._set_grade(replace(self.grade.with_look(looks.OWN, much), lut=lut, lut_name=path.stem), show=True)

    def _film_ticked(self, on: bool):
        """Film's texture on (as it was before it was turned off, or a pleasant amount), or off."""
        if not on and film.used(self.grade):
            self._film_last = {k: getattr(self.grade, k) for k in film.USUAL}
        self._show_film(on)
        self._set_grade(replace(self.grade, **(self._film_last if on else dict.fromkeys(film.USUAL, 0.0))), show=True)

    def _show_film(self, on: bool):
        self.film_rows.setVisible(on)
        self.film_about.setVisible(not on)

    def _grade_moved(self, *_):
        self._set_grade(replace(self.grade, **{k: s.value() / per for k, (s, _, per) in self.grade_sliders.items()}),
                        show=True)

    def _set_grade(self, grade: looks.Grade, show: bool = False):
        """Puts looks and slider settings in the controls and the edit. `show`: the user changed them,
        so show what that does."""
        self.grade = grade
        if grade.strength(looks.OWN) is not None and self._cube[0] != grade.lut:
            self._offer_cube(grade.lut, grade.lut_name or "Your own .cube file")
        controls = [self.film_box] + [w for box, slider, *_ in self.look_rows.values() for w in (box, slider)] + \
            [slider for slider, _, _ in self.grade_sliders.values()]
        for w in controls:
            w.blockSignals(True)
        for key, (box, slider, value, about) in self.look_rows.items():
            much = grade.strength(key)
            box.setChecked(much is not None)
            slider.setVisible(much is not None)
            value.setVisible(much is not None)
            about.setVisible(much is None and (key != looks.OWN or bool(self._cube[0])))
            if much is not None:
                slider.setValue(int(round(much * 100)))
                value.setText(f"{much:.0%}")
        if film.used(grade) or not show:           # (all three pulled down to nothing: they stay in view)
            self.film_box.setChecked(film.used(grade))
            self._show_film(film.used(grade))
        for key, (slider, value, per) in self.grade_sliders.items():
            v = getattr(grade, key)
            slider.setValue(int(round(v * per)))
            value.setText(f"{v:.0%}" if key in film.USUAL else "0" if abs(v) < 0.005 else
                          f"{v:+.1f} stop{'s' if abs(v) > 1.05 else ''}" if key == "exposure" else f"{v * 100:+.0f}")
        for w in controls:
            w.blockSignals(False)
        self.grade_reset.setEnabled(grade.sliders or abs(grade.exposure) > 1e-4)
        if self.edit is not None:
            self.edit.grade = grade
            if show:
                self.settle_timer.start()
                self.change_timer.start()

    def _show_change(self):
        """Shows at once what was changed in how the picture looks. A shot in the player gets it as it is. The Preview has to
        be made again for it: unless it is playing, the shot is shown before and after meanwhile."""
        p, e = self.player, self.edit
        if e is None or not e.shots:
            return
        if p.stands_in and self._waits is not None:
            self._stand_in(*self._waits)
        elif p.mode == "shot":
            self._as_in_video()
        elif not p.preview_playing:
            p.set_comparing(True)
            self._compare(self._compared_shot())

    def _compared_shot(self) -> edits.EditShot | None:
        """The shot to show before and after: the one selected, or the one the Preview is at."""
        e = self.edit
        if e is None or not e.shots:
            return None
        if self.selected is not None and self.selected in e.shots:
            return self.selected
        x = edits.span_at(self._line[0] or 0.0, self._spans)
        return x.shot if x is not None else e.shots[0]

    def _still_of(self, s: edits.EditShot, at: float | None = None):
        """A still from the middle of the shot (or the one nearest to `at` in its clip), in normal colour as filmed."""
        try:
            st = self.analysis.stills_for(s.clip)
            file = st.files[st.nearest((s.start + s.end) / 2 if at is None else at)]
        except (KeyError, ValueError, IndexError, AttributeError):
            file = s.still
        if self._picture is None or self._picture[0] != file:
            with Image.open(file) as im:
                self._picture = (file, im.convert("RGB"))
        return self._picture[1]

    def _kept_of(self, im: Image.Image, s: edits.EditShot) -> Image.Image:
        """The part of a shot's picture that is in the video: for a tall or square one, its window."""
        crop = self._crop(s.clip)
        if crop is None:
            return im
        share, axis = crop
        w, h = (im.width * share, im.height) if axis == "x" else (im.width, im.height * share)
        at = self.window_at(s)
        x, y = ((im.width - w) * at, 0) if axis == "x" else (0, (im.height - h) * at)
        return im.crop((round(x), round(y), round(x + w), round(y + h)))

    def _as_set(self, im: Image.Image, s: edits.EditShot, t: float) -> Image.Image:
        """A picture from `t` seconds into the shot, as filmed, the way it will be in the video."""
        stops, black = s.correction(self.edit.even_light)
        hold = self._video_hold(s)
        if hold is not None:
            stops += float(hold.at(np.array([t]))[0])
        return looks.picture(im, s.clip.colour, self.grade, stops, black, s.warmth, hold is not None, s.blacks)

    def _look_of(self, s: edits.EditShot) -> tuple:
        """What each of a shot's pictures gets while it plays, to be as it will be in the video; and what tells that from
        what other shots get."""
        stops, black = s.correction(self.edit.even_light)
        hold = self._video_hold(s)
        return (looks.playing(s.clip.colour, self.grade, stops, black, s.warmth, hold, s.blacks, s.start),
                (s.clip.key, self.grade, stops, black, s.warmth, s.blacks, None if hold is None else (id(hold), s.start)))

    def _look_failed(self, why: str):
        log.warning("a shot as it is set: %s", why)
        self._say(f"The shot is shown as it was filmed: what is set for it can't be shown ({why})", 8)

    def _measure_pressed(self, on: bool):
        self.settings.setValue("histogram", on)
        if on:
            self.levels_timer.start()
            self._measure()
        else:
            self.levels_timer.stop()
            self._measured = None
            self.player.histogram.hide()

    def _measure(self):
        """The histogram of the picture that is shown, which is as it will be in the video."""
        p = self.player
        shown = p.shown() if p.isVisible() and self.edit is not None else None
        if shown is None:
            self._measured = None
            p.histogram.show_levels(None, QRectF())
            return
        what, _, picture, place = shown
        s = None if p.mode == "preview" or p.comparing else self._waits[0] if p.stands_in and self._waits else self._playing
        if s is not None:                       # (of a tall video's shot, the window that is kept)
            what = what, self.window_at(s)
        if self._measured == (what, place):
            return                              # (nothing has changed since the last look)
        im = _small(picture())
        if im is None:
            return
        self._measured = what, place
        p.histogram.show_levels(looks.levels(im if s is None else self._kept_of(im, s)), place)

    def _compare(self, shot: edits.EditShot | None = None):
        """Shows a shot before and after: the one in the player just goes on so. Instead of the Preview, which has everything
        in it already, its `shot` is shown (None: the one it is at), standing still, until the button is let go."""
        p, e = self.player, self.edit
        if p.mode != "shot" and not p.stands_in:
            x = edits.span_at(self._line[0] or 0.0, self._spans) if p.mode == "preview" else None
            s = shot or (x.shot if x is not None else self._compared_shot())
            if s is None:
                p.set_comparing(False)
                return
            self._over_preview = p.mode == "preview"
            if s is not self.selected:
                self._select(s)
            if x is not None and x.shot is s:   # (at the moment the Preview is at)
                self._show_shot(s, still="there", at=x.clip_from + (self._line[0] - x.start) * x.speed)
            else:
                self._show_shot(s, still="middle", at=(s.start + s.end) / 2)
        if p.mode == "shot" and self._captioned and self._playing in e.shots:
            p.caption.setText(self._caption(self._playing))

    def _compare_pressed(self, on: bool):
        p = self.player
        if on and (self.edit is None or not self.edit.shots):
            p.set_comparing(False)
            return
        p.set_comparing(on)
        made = self.preview_ready or self._shown
        if not on and self._over_preview and made is not None:
            self._show_made(made, play=p.media.isPlaying(), here=True)
            return
        self._compare() if on else p.mode == "shot" and self._captioned and self._playing is not None and \
            p.caption.setText(self._caption(self._playing))

    def _step(self, d: int):
        """The buttons for the shot before (-1) or after (1), beside a shot played alone."""
        act = self.edit.active() if self.edit is not None else []
        s = self._compared_shot()
        if act:
            i = next((i for i, x in enumerate(act) if x is s), -d)
            self._select(act[min(len(act) - 1, max(0, i + d))], play=True)

    def _even_changed(self, on):
        self.settings.setValue("even_light", on)
        if self.edit is not None:
            self._sync_edit()
            self._relight()

    def _light_note(self):
        e = self.edit
        if e is None:
            return
        if self.light_progress and self.light_progress[0] < self.light_progress[1]:
            done, total = self.light_progress
            self.light_note.setText(f"Measuring the light in the clips: {done} of {total}…")
            return
        if not e.even_light:
            self.light_note.setText("Each shot as it was filmed.")
            return
        changes = [s.correction(True)[0] for s in e.active() if s.exposure is None]
        up, down = max([c for c in changes if c > 0.05], default=0), min([c for c in changes if c < -0.05], default=0)
        if not up and not down:
            self.light_note.setText("The shots are already even.")
            return
        parts = []
        if up:
            parts.append(f"dark shots brightened by up to {up:.1f} stop")
        if down:
            parts.append(f"bright ones darkened by up to {-down:.1f}")
        self.light_note.setText(f"{', '.join(parts).capitalize()}. Click a shot to change its own brightness.")

    # ------------------------------------------------------------------ holding the exposure
    def hold_of(self, s: edits.EditShot) -> light.Hold | None:
        """How a shot's exposure is held steady (None: the camera hardly changed it, the picture
        didn't follow, or the clip has no record of its exposure)."""
        cam, lit = self.cameras.get(s.clip.key), self.lights.get(s.clip.key)
        if cam is None or lit is None or self.edit is None:
            return None
        stops = s.correction(self.edit.even_light)[0] + self.grade.exposure
        k = (s.clip.key, round(s.start, 3), round(s.end, 3), round(stops, 2))
        if k not in self._holds:
            if len(self._holds) > 2000:
                self._holds.clear()
            self._holds[k] = light.hold(cam, lit, s.start, s.end, s.clip.colour, stops)
        return self._holds[k]

    def _video_hold(self, s: edits.EditShot) -> light.Hold | None:
        """The hold a shot gets in the video: only when the option is on."""
        return self.hold_of(s) if self.edit is not None and self.edit.hold_exposure else None

    def _hold_changed(self, on):
        self.settings.setValue("hold_exposure", on)
        if self.edit is not None:
            self.edit.hold_exposure = on
        self.refresh()

    def _hold_line(self, s: edits.EditShot) -> str:
        h = self.hold_of(s)
        if h is None:
            return ""
        if self.edit.hold_exposure:
            return (f"<br><span style='color:#7fc8a9'>The camera changed its exposure by {h.swing:.1f} stops "
                    f"during this shot; that is evened out (by up to {h.range:.1f}).</span>")
        return (f"<br><span style='color:#e0a35f'>The camera changed its exposure by {h.swing:.1f} stops during "
                f"this shot. Tick “Hold the exposure steady within shots” to even it out.</span>")

    def _hold_note(self):
        e = self.edit
        if e is None:
            return
        if self.light_progress and self.light_progress[0] < self.light_progress[1]:
            self.hold_note.setText("")                  # (the note above says the light is being measured)
            return
        if not any(self.cameras.get(s.clip.key) is not None for s in e.active()):
            self.hold_note.setText("For clips from DJI drones, which record the exposure of every frame. "
                                   "These clips don't.")
            return
        held = [(i + 1, h) for i, s in enumerate(e.active()) if (h := self.hold_of(s)) is not None]
        if not held:
            self.hold_note.setText("None of the shots needs it: the camera kept the exposure steady in them.")
            return
        which = f"Shot{'s' if len(held) > 1 else ''} {_numbers([n for n, _ in held])}"
        if e.hold_exposure:
            most = max(h.range for _, h in held)
            self.hold_note.setText(f"{which}: the camera changed its exposure during the shot, so that is "
                                   f"evened out, by up to {most:.1f} stops.")
        else:
            self.hold_note.setText(f"{which}: the camera changed its exposure during the shot. Tick the box to "
                                   f"even it out.")

    # ------------------------------------------------------------------ steadying
    def steady_of(self, s: edits.EditShot) -> steady.Steady | None:
        """How much a shot shakes and the steadying it gets (None: its clip isn't followed yet)."""
        m = self.motions.get(s.clip.key)
        if m is None:
            return None
        k = (s.clip.key, round(s.start, 3), round(s.end, 3))
        if k not in self._steadies:
            if len(self._steadies) > 2000:
                self._steadies.clear()
            self._steadies[k] = steady.for_shot(m, s.start, s.end)
        return self._steadies[k]

    def _video_steady(self, s: edits.EditShot) -> steady.Steady | None:
        """The steadying a shot gets in the video: as set by hand, else only when the option is on and it shakes."""
        if s.steadied is None:
            st = self.steady_of(s) if self.edit is not None and self.edit.steady else None
        elif not s.steadied or self.middles.get(s.clip.key, True) is None:      # (None: it can't be followed)
            st = None
        else:
            m = self.middles.get(s.clip.key)
            k = (s.clip.key, round(s.start, 3), round(s.end, 3), s.steadied, m is not None)
            if k not in self._steadies:
                self._steadies[k] = (steady.waiting(s.steadied) if m is None else
                                     steady.by_hand(m, s.start, s.end, s.steadied))
            st = self._steadies[k]
        return st if st is not None and st.steadied else None

    def _follow(self):
        """Follows the picture in the clips of the shots that are steadied by hand, one after the other: a second or two
        for a short clip. (A Preview or a video that is made meanwhile waits for it: steady.settled.)"""
        e = self.edit
        if e is None or self.is_busy("follow"):
            return
        for s in e.shots:
            if s.steadied and s.clip.key not in self.middles and proxies.ready(s.clip):
                clip = s.clip
                break
        else:
            return

        def done(m):
            self.middles[clip.key] = m
            self.refresh()                      # (and the next one)
        self.run_job("follow", lambda job: steady.follow(clip, cancel=job.cancelled), done=done,
                     failed=lambda msg: (log.warning("steady: %s: %s", clip.name, msg), done(None)) if msg else None)

    def _as_in_video(self):
        """The shot in the player looks and moves as it will in the video."""
        p, s = self.player, self._playing
        if p.mode != "shot" or self.edit is None:
            p.video.set_steadied(None)
            return
        if s is None:                           # (something said in a clip, not in the video: only the looks of all of it)
            clip = self._playing_clip
            p.video.set_steadied(None)
            if clip is not None:                # (else another part of a clip is being drawn: see _part_drawn)
                p.set_look(looks.playing(clip.colour, self.grade), (clip.key, self.grade), "no shot")
            return
        p.set_look(*self._look_of(s), id(s))
        st = self._video_steady(s)
        if st is None or st.pending:
            p.video.set_steadied(None)
            return
        start, when = s.start, steady.pictures(s.clip, s.start, copy=True)[1]
        p.video.set_steadied(lambda t: (st.zoom, *st.at(float(when(np.array([t - start]))[0]))))

    def _steady_ticked(self, on: bool):
        s = self.selected
        if s is None:
            return
        st = self.steady_of(s)
        by_itself = st is not None and st.steadied and self.edit.steady
        s.steadied = None if on == by_itself else steady.BY_HAND if on else 0.0
        self.refresh()

    def _steady_moved(self, v: int):
        s = self.selected
        if s is None:
            return
        s.steadied = v / 100
        self._show_steadied()
        self._trim_text(s, s.start, s.end)
        self._as_in_video()
        self._follow()
        self.settle_timer.start()

    def _show_steadied(self):
        s, e = self.selected, self.edit
        on = s is not None and e is not None and s in e.shots
        self.steady_part.setVisible(on)
        if not on:
            return
        st = self._video_steady(s)
        most = round(100 * (s.steadied or (st.zoom - 1 if st is not None else steady.BY_HAND)))
        for w, put in ((self.steady_tick, lambda: self.steady_tick.setChecked(st is not None)),
                       (self.steady_zoom, lambda: self.steady_zoom.setValue(max(1, most)))):
            w.blockSignals(True)
            put()
            w.blockSignals(False)
        self.steady_label.setText("" if st is None else f"up to {most} %" if s.steadied else f"{most} %")

    def _steady_changed(self, on):
        self.settings.setValue("steady", on)
        if self.edit is not None:
            self.edit.steady = on
        self.refresh()

    def _steady_line(self, s: edits.EditShot) -> str:
        if s.steadied:
            st = self._video_steady(s)
            if st is None:
                return "<br><span style='color:#e0a35f'>There is too little in the picture to steady it by.</span>"
            if st.pending:
                return "<br><span style='color:#9aa0a8'>Following the picture, to steady it…</span>"
            less = round((st.zoom - 1) * 100) < round(s.steadied * 100)
            return (f"<br><span style='color:#7fc8a9'>Steadied as you set it, zoomed in {round((st.zoom - 1) * 100)} %"
                    f"{': it needs no more' if less else ''}.</span>")
        if s.steadied is not None:
            return "<br><span style='color:#9aa0a8'>Not steadied: set by you.</span>"
        st = self.steady_of(s)
        if st is None:
            if self.motion_progress:
                return "<br><span style='color:#9aa0a8'>Checking this clip for shake…</span>"
            return ""
        if not st.steadied:
            return ""
        if self.edit.steady:
            return (f"<br><span style='color:#7fc8a9'>It shakes, so it is steadied "
                    f"(enlarged {round((st.zoom - 1) * 100)} %).</span>")
        return "<br><span style='color:#e0a35f'>It shakes. Tick “Steady this shot” to steady it.</span>"

    def _steady_note(self):
        e = self.edit
        if e is None:
            return
        shaky, unknown, by_hand = [], 0, []
        for i, s in enumerate(e.active()):
            st = self.steady_of(s)
            if s.steadied is not None:
                by_hand.append(i + 1)
            elif st is None:
                unknown += 1
            elif st.steadied:
                shaky.append((i + 1, st))
        if self.motion_progress and unknown:
            done, total = self.motion_progress
            text = f"Checking the clips for shake: {done} of {total}…"
            if shaky:
                text += f" So far, shot{'s' if len(shaky) > 1 else ''} {_numbers([n for n, _ in shaky])} shake."
            self.steady_note.setText(text)
            return
        which = (f"Shot{'s' if len(shaky) > 1 else ''} {_numbers([n for n, _ in shaky])} "
                 f"shake{'s' if len(shaky) == 1 else ''}") if shaky else ""
        if not shaky:
            text = ("The clips couldn't be checked for shake." if unknown else
                    "None of the other shots shake." if by_hand else "None of the shots shake.")
        elif e.steady:
            most = max(st.zoom for _, st in shaky)
            text = (f"{which}, so {'they are' if len(shaky) > 1 else 'it is'} steadied: "
                    f"held still and enlarged by up to {round((most - 1) * 100)} %.")
        else:
            text = f"{which}. Tick the box to steady {'them' if len(shaky) > 1 else 'it'}."
        if by_hand:
            text += f" For shot{'s' if len(by_hand) > 1 else ''} {_numbers(by_hand)} you set it yourself."
        self.steady_note.setText(text)          # (at one go: each other text has the whole tab laid out anew)

    def _crop(self, clip: media.Clip) -> tuple[float, str] | None:
        """For the video's shape: the share of this clip's picture its window keeps, and which way
        the window moves ("x" across, "y" up and down); None when the clip already has that shape."""
        w, h = self._video_size()
        axis = shape.cuts(clip.width, clip.height, w, h)
        if axis is None:
            return None
        cw, ch, _, _ = shape.window(clip.width, clip.height, w, h)
        return (cw / clip.width if axis == "x" else ch / clip.height), axis

    def window_at(self, s: edits.EditShot) -> float:
        """Where the shot's window sits: set by hand, or where what stands out is (standout.py)."""
        if s.window_at is not None:
            return s.window_at
        crop = self._crop(s.clip)
        if crop is None:
            return 0.5
        return standout.place(self.standouts.get(s.clip.key), s.start, s.end, *crop)

    def _show_window(self, s: edits.EditShot | None):
        crop = self._crop(s.clip) if s is not None else None
        self._as_in_video()
        if crop is None:
            self.player.video.set_window(None)
        else:
            self.player.video.set_window(crop[0], self.window_at(s), crop[1])

    def _show_place(self):
        s, e = self.selected, self.edit
        crop = self._crop(s.clip) if s is not None and e is not None and s in e.shots else None
        self.place_row.setVisible(crop is not None)
        if crop is None:
            return
        axis = crop[1]
        kind = {"wide": "wide", "tall": "tall", "square": "square"}[self._video_shape()]
        self.shot_rows.call(self.place_row, f"Window of the {kind} video:   {'left' if axis == 'x' else 'top'}")
        self.place_more.setText("right" if axis == "x" else "bottom")
        at = self.window_at(s)
        self.place.blockSignals(True)
        self.place.setValue(int(round(at * 100)))
        self.place.blockSignals(False)
        where = ("in the middle" if abs(at - 0.5) < 0.02 else
                 f"{round(abs(at - 0.5) * 200)} % of the way to the {'left' if at < 0.5 else 'right'}"
                 if axis == "x" else
                 f"{round(abs(at - 0.5) * 200)} % of the way to the {'top' if at < 0.5 else 'bottom'}")
        who = ("set by you" if s.window_at is not None else
               "measuring the clip…" if s.clip.key not in self.standouts else "Reelcut's choice")
        self.place_label.setText(f"{where}  ·  <span style='color:#9aa0a8'>{who}</span>")
        self.place_auto.setEnabled(s.window_at is not None)

    def _window_dragged(self, at: float):
        s = self.selected
        if s is None or self.player.mode != "shot":
            return
        s.window_at = at
        self._show_place()

    def _place_moved(self, v):
        s = self.selected
        if s is None:
            return
        s.window_at = v / 100
        if self.player.mode == "shot":
            self._show_window(s)
        self._show_place()
        if not self.place.isSliderDown():
            self.refresh()

    def _place_released(self):
        self.refresh()          # the Preview follows

    def _place_reset(self):
        if self.selected is not None:
            self.selected.window_at = None
            if self.player.mode == "shot":
                self._show_window(self.selected)
            self.refresh()

    def _set_titles(self, t: titles.Titles):
        for box, text in ((self.title_edit, t.title), (self.subtitle_edit, t.subtitle), (self.end_edit, t.end)):
            box.blockSignals(True)
            box.setText(text)
            box.blockSignals(False)

    def _titles(self) -> titles.Titles:
        return titles.Titles(self.title_edit.text(), self.subtitle_edit.text(), self.end_edit.text())

    def _titles_changed(self, *_):
        if self.edit is not None and (self.player.mode == "preview" or self.preview_wanted):
            self.preview_timer.start(1200)      # once the typing stops
        self._note()

    def _pulled(self, bar, a, b):
        """A yellow bar is being pulled (or the stretch between them): shows the shot's first picture, or
        its last one, as it would be. The shot itself changes when the bar is let go (_trimmed)."""
        s = self.selected
        if s is None:
            return
        self._trim_text(s, a, b)
        last = bar == "end"
        if not proxies.ready(s.clip):
            self._stand_in(s, b if last else a)
            return
        self._playing_clip, self._playing, self._captioned = s.clip, s, False
        self.player.show_still(proxies.proxy_path(s.clip), a, b, max(a, b - LAST_PICTURE) if last else a,
                               f"The shot {'ends' if last else 'starts'} here, {mmss(b if last else a, True)} into "
                               f"{short_name(s.clip)}  ·  press play to watch it", rate=s.speed, volume=self._loudness(s))
        self._show_window(s)

    def _trimmed(self, a, b):
        """A yellow bar was let go. (The player stays on the picture there: _pulled.)"""
        s = self.selected
        if s is None:
            return
        self._by_hand(s, lambda: edits.pull(s, a, b))

    def _untrim(self):
        s = self.selected
        if s:
            if s.note in (project.KEPT_NOTE, project.LEFT_NOTE):   # a reopened shot: now Reelcut's to trim
                s.note = ""
            self._by_hand(s, lambda: edits.let_go(s), afresh=True)

    def _play_shot(self, shot):
        self._over_preview = False              # (a shot was asked for, before and after or not)
        self._show_shot(shot)

    def _caption(self, shot) -> str:
        """What a shot in the player is."""
        if self.player.comparing:
            n = next((i for i, x in enumerate(self.edit.active(), 1) if x is shot), None)
            return (f"{f'Shot {n}' if n else 'A shot'} from {short_name(shot.clip)}: on the left of the line as filmed, on the "
                    f"right as in the video  ·  drag the line to compare")
        state = "in the video" if shot.enabled else "not in the video"
        drag = (f"  ·  the {self._video_shape()} video keeps the bright window: drag it to move it"
                if self._crop(shot.clip) is not None else "")
        played = "" if abs(shot.speed - 1) < 1e-3 else f", {speed.describe(shot.speed)}"
        return (f"Shot from {short_name(shot.clip)}, {mmss(shot.start, True)} – {mmss(shot.end, True)} "
                f"({state}{played}){drag}")

    def _show_shot(self, shot, still: str = "", at: float | None = None, go_on: bool = False):
        """Plays the shot from its clip's preview copy (from `at` seconds into the clip on, or with `go_on` from where it
        is playing already), or shows one picture of it: its first or last (`still`: "start" or "end"), from which the
        play button plays all of it (or the one at `at`, in its "middle"), or the one "there", from which it plays on."""
        if not proxies.ready(shot.clip):
            self._stand_in(shot, shot.start if at is None else at)
            return
        if self.player.mode == "preview":
            self.player.media.pause()
        file, a, b = proxies.proxy_path(shot.clip), shot.start, shot.end
        self._playing_clip, self._playing, self._captioned = shot.clip, shot, True
        if still:
            last = max(a, b - LAST_PICTURE)
            at = {"start": a, "end": last}.get(still, min(max(a, at or 0.0), last))
            self.player.show_still(file, a, b, at, self._caption(shot), rate=shot.speed, on=still == "there",
                                   volume=self._loudness(shot))
            self._clip_says(at)
        else:
            self.player.show_shot(file, a, b, self._caption(shot), rate=shot.speed, at=at, go_on=go_on,
                                  volume=self._loudness(shot))
        self._show_window(shot)
        self._show_line()

    def _stand_in(self, shot, at: float):
        """The small copy of the shot's clip isn't made yet, so it can't be played: the still nearest to that moment is
        shown instead, and the shot itself as soon as there is a copy."""
        try:
            still = self._still_of(shot, at)
            try:
                as_set = self._as_set(still, shot, min(max(at - shot.start, 0.0), shot.end - shot.start))
            except (OSError, looks.BadCube) as ex:
                as_set = still
                self._look_failed(f"{ex}")
            picture, sides = _pixmap(as_set), tuple(_pixmap(self._kept_of(x, shot)) for x in (still, as_set))
        except OSError as ex:
            log.warning("still: %s", ex)
            picture, sides = QPixmap(), None
        self._playing_clip = self._playing = None
        self._waits = (shot, at)
        self.player.show_picture(picture, f"A still from {short_name(shot.clip)}. The small copy it is played from is "
                                          "still being made…", sides)
        x = next((x for x in self._spans if x.shot is shot), None)
        if x is not None:
            self._line = (min(max(x.start + (at - x.clip_from) / x.speed, x.start), x.end), self._spans)
        self._show_line()

    def _copy_made(self):
        """Another small copy may be ready: the shot that is waited for is shown (it doesn't start to play by itself)."""
        if self.player.stands_in and self._waits is not None and proxies.ready(self._waits[0].clip):
            (shot, at), self._waits = self._waits, None
            if self.edit is not None and shot in self.edit.shots:
                self._show_shot(shot, still="there", at=at)

    # ------------------------------------------------------------------ music
    def _choose_music(self):
        start = self.settings.value("music", "") or str(Path.home() / "Music")
        f, _ = QFileDialog.getOpenFileName(self, "Choose a music file", str(Path(start).parent if start else ""),
                                           "Music (*.mp3 *.wav *.m4a *.flac *.aac *.ogg)")
        if f:
            self._load_song(Path(f), switch_to_song=self.song is None)

    def _load_song(self, path: Path, switch_to_song=False, by_itself=False):
        """`by_itself`: the song of last time, for a new edit (nothing to undo), if it is still there."""
        self.music_label.setText(f"Reading {path.name}…")

        def work(job):
            return None if by_itself and not path.is_file() else music.load(path, with_beats=True)

        def done(song):
            if song is None:
                self._show_song(self.song)
            elif by_itself:
                with self._by_itself():
                    self.history.everywhere({"song": song}, {"song": song.path})
                    self._set_song(song)
            else:
                with self._one_step():
                    self._set_song(song)
                    # (Not once a shot was changed by hand: that would choose all the others anew.)
                    if switch_to_song and not self.len_target.isChecked() and not (self.edit is not None and self.edit.held):
                        self.len_song.setChecked(True)
        self.run_job("music", work, done=done,
                     failed=lambda msg: (self._show_song(self.song), msg and self.problem(msg)))

    def _find_music(self):
        """Asks the AI the video's mood (a few seconds), then shows the songs that suit it."""
        e, a = self.edit, self.analysis
        if e is None or a is None or self.is_busy("render") or self.is_busy("findmusic"):
            return
        shots = e.active() or e.visible()
        if not shots:
            return
        stills = [shots[0], shots[len(shots) // 2], shots[-1]] if len(shots) >= 3 else shots
        stills = [s.still for s in stills if s.still and Path(s.still).is_file()]
        descriptions = [s.description for s in shots]
        pace = library.pace_of(self.style)
        wanted = library.Wanted([], pace, e.wanted_length() if e.length_mode != "song" else None,
                                edits.picks_length(e))
        if e.length_mode == "picks":
            wanted.length = e.total()
        model = a.model.model
        self.find_music_btn.setText("Finding music…")
        self.find_music_btn.setEnabled(False)

        def work(job):
            tracks, missing = library.free_catalogue() + library.credited_catalogue(), ""
            try:
                tracks += library.catalogue()
            except library.LibraryError as ex:      # the songs whose lists come with Reelcut are still offered
                if not tracks:
                    raise
                missing = str(ex)
            try:
                self.server.start()
                images = [a.scorer._image(Path(p)) for p in stills]
                feels, why = library.ask_mood(self.server, model, images, descriptions, pace, styles.NAMES[pace])
                note = ""
            except Exception as ex:          # the music is still found, from the style alone
                log.warning("asking the mood: %s", ex)
                feels, why, note = [], "", "the AI couldn't be asked"
            return tracks, missing, feels, why, note

        def done(result):
            self._found_music()
            tracks, missing, feels, why, note = result
            wanted.feels = list(feels) or library.style_feels(pace)
            box = finder.MusicFinder(self, tracks, wanted, feels, why, note,
                                     source=str(self.settings.value("music_source", library.FREE)), missing=missing)
            chose = box.exec()
            self.settings.setValue("music_source", box.source)
            if chose and box.chosen is not None:
                self._get_song(box.chosen)

        def failed(msg):
            self._found_music()
            if msg:
                self.problem(msg)
        self.run_job("findmusic", work, done=done, failed=failed)

    def _found_music(self):
        self.find_music_btn.setText("Find free music…")
        self.find_music_btn.setEnabled(True)

    def _get_song(self, track):
        """Downloads a song from the library (once; a few MB) and uses it."""
        self.music_label.setText(f"Downloading {track.title}…")

        def work(job):
            return library.download(track, progress=lambda f: job.progress.emit(f), cancel=job.cancelled)

        def progress(f):
            self.music_label.setText(f"Downloading {track.title}… {f:.0%}")

        def done(path):
            self._load_song(path, switch_to_song=self.song is None)

        def failed(msg):
            self._show_song(self.song)
            if msg:
                self.problem(msg)
        self.run_job("music", work, progress, done, failed)

    def _set_song(self, song):
        if (song.path if song else None) != (self.song.path if self.song else None):
            self._set_nudge(0, 0)                   # a nudge belongs to the song it was made for
        self._show_song(song)
        self.settings.setValue("music", str(song.path) if song else "")
        if song is None and self.len_song.isChecked():
            self.len_group.blockSignals(True)   # (the shots are chosen anew below, unless one was changed by hand)
            self.len_picks.setChecked(True)
            self.len_group.blockSignals(False)
            self.settings.setValue("length_mode", self._length_mode())
        if self._length_mode() == "song" and self._pinned():
            self.recut()                       # as long as this song now
        else:
            self.refit()

    def _show_song(self, song):
        self.song = song
        text = f"<b>{song.name}</b>  ·  {mmss(song.duration)}" if song else "No music"
        if song and library.credit_for(song.path):
            by = html.escape(str(library._note(song.path).get("composer") or library.COMPOSER))
            text += (f"<br><span style='color:#9aa0a8'>Free music by {by}: the credit it needs "
                     "is saved next to the video.</span>")
        elif song and library.needs_no_credit(song.path):
            origin = library._note(song.path).get("from") or library.FREEPD_NAME
            text += f"<br><span style='color:#9aa0a8'>Public-domain music from {origin}: it needs no credit.</span>"
        self.music_label.setText(text)

    def _set_nudge(self, offset_ms: int, bar_shift: int):
        self.beat_offset_box.blockSignals(True)
        self.beat_offset_box.setValue(int(offset_ms))
        self.beat_offset_box.blockSignals(False)
        self.bar_shift = int(bar_shift) % 4

    def _shift_bars(self):
        self.bar_shift = (self.bar_shift + 1) % 4
        if self.style.cut_on == "beat":
            self.refit()
        else:
            self.recut()                       # the cuts move to the new bars

    def _on_beat_changed(self, on):
        self.settings.setValue("on_beat", on)
        self.refit()

    def _song_beats(self):
        """The song's beats, moved as the user nudged them; None without music or beats."""
        b = self.song.beats if self.song is not None else None
        if b is None or len(b.times) < 8:
            return None
        return b.moved(self.beat_offset_box.value() / 1000.0, self.bar_shift)

    def _beat_state(self):
        e = self.edit
        b = self._song_beats()
        on = self.beat_box.isChecked()
        self.beat_box.setEnabled(b is not None)
        self.nudge.setVisible(b is not None and on)
        self.beat_speed_row.setVisible(b is not None and on)
        if self.song is None:
            text = ""
        elif b is None:
            text = "No steady beat found in this song."
        else:
            text = f"{b.tempo:.0f} beats a minute"
            if on and e is not None and e.order == "music":
                text += (f"; big moment at {mmss(b.drop)}" if b.drop is not None else
                         "; no big moment found in it, so the shots stay in the order they were filmed")
        self.beat_info.setText(text)

    def _sound_mode(self) -> str:
        return self.sound_box.currentData()

    def _sound_changed(self, *_):
        self.settings.setValue("clip_sound", self._sound_mode())
        if self.edit is not None and any(s.clip.audio for s in self.edit.active()):
            self.refit()                    # a shot whose sound is heard keeps about its own speed
        else:
            self.refresh()

    def _sound_state(self):
        a, e = self.analysis, self.edit
        with_sound = [c for c in a.clips if c.audio] if a else []
        on = bool(with_sound)
        # Drones record no sound: with drone clips alone there is nothing to choose, so the
        # choice only shows when some clip has sound of its own.
        for wdg in (self.sound_label, self.sound_box):
            wdg.setVisible(on)
        mode = self._sound_mode()
        if not on:
            text = ""
        elif e is not None and not any(s.clip.audio for s in e.active()):
            text = "None of the shots in the video has sound of its own."
        elif mode == "speech":
            text = "Speech is kept and the noise between left out; the music goes down gently where someone speaks."
        elif mode == "all":
            text = ("The clips' sound plays under the music, louder in shots in which someone speaks. There the music "
                    "goes down gently.")
        elif e is not None and (heard := self._heard()):
            text = f"Only the music is heard, and shot{'s' * (len(heard) > 1)} {_numbers(heard)}, as you chose."
        else:
            text = "Only the music is heard."
            if e is not None and any(s.talk is not None for s in e.active()):
                text = "Only the music is heard: nobody hears what is said to the camera."
        if on and mode != "off" and len(with_sound) < len(a.clips):
            names = ", ".join(short_name(c) for c in with_sound[:4]) + (" …" if len(with_sound) > 4 else "")
            text += f" Clips with sound: {names}."
        if mode != "off" and e is not None and (
                own := [i for i, s in enumerate(e.active(), 1) if (s.sound, s.volume) != (None, None)]):
            text += f" Shot{'s' * (len(own) > 1)} {_numbers(own)}: as you set {'them' if len(own) > 1 else 'it'}."
        self.sound_note.setText(text)
        self.sound_note.setVisible(bool(text))

    def _soundtrack(self, job, shots, opts):
        """Finds speech and mixes the clips' own sound with the music, when it's wanted. Done in
        the job (seconds; speech is looked for once per clip)."""
        def progress(p):
            job.progress.emit(p)
        track = sound.soundtrack(shots, opts, self._sound_mode(), progress=progress, cancel=job.cancelled)
        if track:
            opts.soundtrack = track
        return track

    def _music_options(self) -> dict:
        e = self.edit
        if not self.song:
            return {"music": None}
        if e.length_mode == "song" and not (e.shortfall or e.unfit):
            return {"music": self.song.path, "music_fade_in": 0.0, "music_fade_out": 0.0}
        cut = e.music_end == "cut" and self.song.duration > e.total()
        return {"music": self.song.path, "music_fade_in": 0.5, "music_fade_out": 0.15 if cut else 3.0}

    # ------------------------------------------------------------------ preview and the real video
    def _busy(self, text, stop=True):
        on = text is not None
        self.busy_label.setText(text or "")
        self.busy_label.setVisible(on)
        self.busy_bar.setVisible(on)
        self.busy_bar.setValue(0)
        self.busy_stop.setVisible(on and stop)
        if not on and self.edit is not None and (self.player.mode == "preview" or self.preview_wanted):
            self.preview_timer.start()          # (it waited, if something was changed meanwhile)
        self.make_btn.setEnabled(not on)
        self.premiere_btn.setEnabled(not on)
        for w in (self.preset_box, self.details):
            w.setEnabled(not on)

    def _stop_busy(self):
        for name in ("render", "repick"):
            j = self.jobs.get(name)
            if j and j.isRunning():
                j.cancel()

    def _video_shots(self) -> list[render.Shot]:
        e = self.edit
        return [render.Shot(s.clip, s.start, s.end, *s.correction(e.even_light), steady=self._video_steady(s),
                            hold=self._video_hold(s), warmth=s.warmth, blacks=s.blacks, at=self.window_at(s), speed=s.speed,
                            own_speed=s.speed_set is not None, sound=s.sound, volume=s.volume)
                for s in e.active()]

    def _drop_preview(self):
        """There is another edit: the Preview was of the old one."""
        self.preview_timer.stop()
        if self.is_busy("preview"):
            self.jobs["preview"].cancel()
        self.preview_wanted = self._preview_due = False
        self._found_over()
        self.preview_ready = self._shown = self._making = None
        self._over_preview = False
        self._spans, self._line = [], (None, [])
        self.preview_btn.setText("Preview")

    def _show_made(self, made: Made, play: bool | None = None, here: bool = False):
        """Shows a Preview from the place where one is: where the one before it was, at the beginning of the shot that was
        being looked at, or where the line on the timeline stands (`here`: there in any case). `play`: whether to play it
        (None: go on as before)."""
        p = self.player
        over, x = False, None
        if p.mode == "preview" and self._shown is not None:
            at, over = edits.same_place(p.place, self._shown.spans, made.spans), p.over
            play = p.preview_playing if play is None else play
        elif self._line[0] is not None:         # (a place looked for on the timeline is where one wants to be)
            x = next((x for x in made.spans if x.shot is self._playing), None) \
                if p.mode == "shot" and not p.looked and not here else None
            at = x.start if x is not None else edits.same_place(self._line[0], self._line[1], made.spans)
        else:
            at = 0.0
        if over and play:
            at, over = 0.0, False               # (it had come to its end: from the beginning)
        self._over_preview = False
        if self._shown is made and p.mode == "preview":
            if play and not p.preview_playing:
                p.toggle()
            return
        self._shown, self._playing, self._playing_clip = made, None, None
        p.show_preview(made.path, made.marks, at=at, play=bool(play), over=over)
        self._show_line()
        self._video_says(p.place)

    def _in_player(self) -> tuple:
        """What is being looked at: which shot (a still can stand in for it), and whether it plays or is compared."""
        p = self.player
        shot = self._waits[0] if p.stands_in and self._waits is not None else self._playing
        return id(shot), p.comparing or p.media.isPlaying()

    def _found_over(self):
        """The Preview isn't to play by itself any more (or it does by now)."""
        self._found = None
        self.found_timer.stop()
        self.player.hint.setText(self.player.HINT)

    def _preview_of_found(self):
        """The moments have been found: the Preview is made and played by itself, so that one who does something else
        meanwhile hears that all is ready. It waits for the song and for all that is measured in the clips, as each
        of them can change the shots."""
        if self._found is None or self.edit is None or not self.edit.active() or self.pages.currentIndex() != 2:
            self._found_over()
        elif not any(map(self.is_busy, ("analysis", "music", "light", "proxies", "repick", "render"))):
            self.found_timer.stop()
            self.make_preview(autoplay=True, found=True)

    def _show_newest(self):
        """Shows the newest Preview: in the place of the one that is showing, or because the button was pressed for one
        and none has come since. That one is always of the video as it is now, whatever was changed meanwhile. It waits
        while something is being pulled (it would take the picture away from under the mouse) or a box is open, and
        nothing starts to play once one has left this page."""
        p, made = self.player, self.preview_ready
        if self.pages.currentIndex() != 2:
            self._preview_due = False
        if self._found is not None and not self.found_timer.isActive() and \
                (not self._preview_due or self._found != self._in_player()):
            self._preview_due = False           # (a shot was looked at meanwhile: that isn't taken away)
            self._found_over()
        if made is None:
            return
        if self._preview_due:
            if self.preview_timer.isActive() or self._making is not None and self.is_busy("preview"):
                return                          # (something was changed since: the next one comes)
            if QApplication.mouseButtons() != Qt.MouseButton.NoButton or QApplication.activeModalWidget() is not None:
                self.show_timer.start()
                return
        due, self._preview_due = self._preview_due, False
        if due:
            self._found_over()
        if due or p.mode == "preview" and self._shown is not made:
            self._show_made(made, play=True if due else None)

    def make_preview(self, autoplay=True, found=False):
        """Makes the Preview, unless there is one of just this already. `autoplay`: the button was pressed, so it is shown
        and played when it is ready; else it only takes the place of the one that is showing. `found`: nobody pressed it,
        the moments have just been found."""
        self.preview_timer.stop()               # (what it was to do is done now)
        if autoplay and not found:
            self._found_over()
        e = self.edit
        if e is None or not e.active():
            return
        self.preview_wanted = True
        shots, mode = self._video_shots(), self._sound_mode()
        opts = render.preview_options(self._video_shape(), joins=e.joins(), titles=self._titles(), grade=self.grade,
                                      **self._music_options())
        if "picture" in self._subtitles():      # (as far as it has been written down: more comes when it is)
            opts.subtitles = self._cues(shots, opts, mode)
        ready = self.preview_ready
        if ready is not None and ready.same(shots, opts, mode):
            if self.is_busy("preview"):         # (of something that was taken back meanwhile)
                self.jobs["preview"].cancel()
                self.preview_btn.setText("Preview")
            self._making = None
            self._preview_due |= autoplay
            self._show_newest()
            return
        if self.is_busy("render"):
            if autoplay:
                self._say("The Preview is made as soon as the video is ready.")
            return
        self._preview_due |= autoplay
        self.preview_n += 1
        out = self.preview_dir / f"preview-{self.preview_n}.mp4"
        made = Made(out, e.starts(), list(self._spans), shots, replace(opts), mode)
        if self._making is not None and self.is_busy("preview") and self._making.same(shots, opts, mode, there=False):
            return                              # (just this one is being made)
        self._making = made
        like = ready if ready is not None and ready.looks_same(shots, opts) else None
        self.preview_btn.setText("Making the preview…")

        def work(job):
            need = list({s.clip.key: s.clip for s in shots}.values())
            missing = [c for c in need if not proxies.ready(c)]
            for i, c in enumerate(missing):
                job.progress.emit(("copies", i, len(missing)))
                proxies.make(c, cancel=job.cancelled)
            track = self._soundtrack(job, shots, opts)
            try:
                if like is not None:            # (only the sound is another)
                    try:
                        return render.sound_anew(like.path, shots, out, opts, cancel=job.cancelled)
                    except render.Failed as ex:
                        log.warning("a new sound for the Preview: %s", ex)
                render.render(shots, out, opts, progress=lambda f: job.progress.emit(("render", f)),
                              cancel=job.cancelled)
            finally:
                if track:
                    track.unlink(missing_ok=True)
            return out

        def progress(p):
            if p[0] == "copies":
                self.preview_btn.setText(f"Making preview copies {p[1] + 1}/{p[2]}…")
            elif p[0] == "speech":
                self.preview_btn.setText(f"Listening for speech {p[1] + 1}/{p[2]}…")
            elif p[0] == "mix":
                self.preview_btn.setText("Mixing the sound…")
            else:
                self.preview_btn.setText(f"Making the preview… {p[1]:.0%}")

        def done(path):
            if job.cancelled():
                return
            self.preview_btn.setText("Preview")
            self.preview_ready, self._making = made, None
            self._show_newest()
            for old in self.preview_dir.glob("preview-*.mp4"):
                if old != path and old != self.player.source:
                    try:
                        old.unlink()
                    except OSError:
                        pass

        def failed(msg):
            self.preview_btn.setText("Preview")
            self._found_over()
            if msg:
                self.problem(f"The Preview could not be made.\n\n{msg}", job.log)
        job = self.run_job("preview", work, progress, done, failed)

    def make_video(self):
        e = self.edit
        if e is None or not e.active():
            QMessageBox.information(self, "Reelcut", "There are no shots ticked.")
            return
        w, h = self._video_size()
        out = render.output_path(self.analysis.folder)
        shots = self._video_shots()
        hdr = self._hdr()
        opts = render.RenderOptions(width=w, height=h, joins=e.joins(), codec=self.codec_box.currentData(),
                                    hdr=hdr, titles=self._titles(), grade=self.grade, **self._music_options())
        length = render.video_length(shots, opts)
        self.player.media.pause()
        kind = {"wide": "", "tall": "tall ", "square": "square "}[self._video_shape()]
        name = kind + ("4K" if self.size_box.currentData() else "1080p") + (" HDR" if hdr else "")
        credit = library.credit_for(self.song.path) if self.song and opts.music else ""
        about_music = library.credit_file_text(self.song.path) if self.song and opts.music else ""
        saved = self._snapshot(out, shots, credit)
        said, mode = self._subtitles(), self._sound_mode()
        self._busy(f"Making the {name} video from the original clips…")
        t0 = time.time()
        cues: list[subtitles.Cue] = []

        def work(job):
            self.server.stop()     # all of the graphics card for the video
            if said:
                self._await_words(job, shots)
                cues[:] = self._cues(shots, opts, mode)
                if "picture" in said:
                    opts.subtitles = cues
            track = self._soundtrack(job, shots, opts)
            try:
                render.render(shots, out, opts, progress=job.progress.emit, cancel=job.cancelled)
            finally:
                if track:
                    track.unlink(missing_ok=True)
            return out

        def progress(f):
            if f == ("said",):
                self.busy_label.setText("Waiting for what is said to be written down, for the subtitles…")
                return
            if isinstance(f, tuple):
                self.busy_label.setText(f"Listening for speech in the clips ({f[1] + 1} of {f[2]})…"
                                        if f[0] == "speech" else "Mixing the sound…")
                return
            self.busy_bar.setValue(int(f * 1000))
            spent = time.time() - t0
            left = f" · about {pipeline.minutes(spent / f * (1 - f))} left" if f > 0.03 else ""
            self.busy_label.setText(f"Making the {name} video ({mmss(length)}): {f:.0%}{left}")

        def done(path):
            self._busy(None)
            spent = time.time() - t0
            size = path.stat().st_size / 1e6
            try:
                project.save(saved, project.edit_file(path))
                kept = "<br><br>Its edit is saved next to it, so you can reopen it in Reelcut and change it."
            except OSError as ex:
                log.warning("saving the edit: %s", ex)
                kept = ""
            kept += self._subtitle_note(cues, shots, path, said, mode)
            kept += self._music_note(path, credit, about_music)
            box = QMessageBox(self)
            box.setWindowTitle("Reelcut")
            box.setText(f"<b>The video is ready.</b><br><br>{path.name}<br>{mmss(length)} · {size:,.0f} MB · "
                        f"made in {pipeline.minutes(spent)}<br><br>Saved in {path.parent}{kept}")
            play = box.addButton("Play it", QMessageBox.ButtonRole.AcceptRole)
            show = box.addButton("Show in folder", QMessageBox.ButtonRole.ActionRole)
            copy = box.addButton("Copy the music credit", QMessageBox.ButtonRole.ActionRole) if credit else None
            box.addButton("Close", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if copy is not None and box.clickedButton() is copy:
                QApplication.clipboard().setText(credit)
                self._say("The music credit is copied: paste it in the video's description.", 10)
            elif box.clickedButton() is play:
                os.startfile(path)
            elif box.clickedButton() is show:
                subprocess.Popen(["explorer", "/select,", str(path)])

        def failed(msg):
            self._busy(None)
            if msg:
                self.problem(f"The video could not be made. Your edit is still open, and nothing in it is lost.\n\n{msg}",
                             job.log)
            else:
                self._say("Stopped. Nothing was saved.", 8)
        job = self.run_job("render", work, progress, done, failed)

    def _music_note(self, path, credit: str, about: str) -> str:
        """Saves where the music came from beside a video or a timeline, with the credit it may need. What to say of it."""
        if credit:
            note = path.with_name(f"{path.stem} - music credit.txt")
            shown = credit.replace(chr(10), "<br>")
            try:
                note.write_text(about or credit + "\n", encoding="utf-8")
                return (f"<br><br>The music is free with a credit: put this in the video's description "
                        f"(it is also in “{note.name}”):<br><i>{shown}</i>")
            except OSError as ex:
                log.warning("saving the music credit: %s", ex)
                return f"<br><br>The music needs this credit in the video's description:<br><i>{shown}</i>"
        if about:
            note = path.with_name(f"{path.stem} - music.txt")
            try:
                note.write_text(about, encoding="utf-8")
                return (f"<br><br>The music needs no credit. Where it came from is noted in “{note.name}”, "
                        f"in case YouTube ever asks.")
            except OSError as ex:
                log.warning("saving the music note: %s", ex)
        return ""

    def make_timeline(self):
        """The edit as a timeline for Premiere Pro (cutlist.py), saved where a video would be."""
        e = self.edit
        if e is None or not e.active():
            QMessageBox.information(self, "Reelcut", "There are no shots ticked.")
            return
        w, h = self._video_size()
        out = render.output_path(self.analysis.folder, end=" (Premiere).xml")
        shots, mode, song = self._video_shots(), self._sound_mode(), self.song.duration if self.song else None
        opts = render.RenderOptions(width=w, height=h, joins=e.joins(), titles=self._titles(), grade=self.grade,
                                    **self._music_options())
        credit = library.credit_for(self.song.path) if self.song and opts.music else ""
        about_music = library.credit_file_text(self.song.path) if self.song and opts.music else ""
        self.player.media.pause()
        self._busy("Saving the timeline for Premiere Pro…")
        said, cues = self._subtitles(), []

        def work(job):
            if sound.wanted(shots, mode):
                sound.listen(shots, mode, job.progress.emit, job.cancelled)
            if said:
                self._await_words(job, shots)
                cues[:] = self._cues(shots, opts, mode)
            return cutlist.write(out, shots, opts, mode, song)

        def progress(p):
            self.busy_label.setText("Waiting for what is said to be written down, for the subtitles…" if p[0] == "said" else
                                    f"Listening for speech in the clips ({p[1] + 1} of {p[2]})…")

        def done(path):
            self._busy(None)
            text = (f"<b>The timeline for Premiere Pro is ready.</b><br><br>{path.name}<br>{len(shots)} "
                    f"shot{'s' * (len(shots) != 1)} · {mmss(render.video_length(shots, opts))}<br><br>Saved in {path.parent}"
                    f"<br><br>In Premiere Pro, choose <b>File &gt; Import</b> and pick this file. The timeline uses your "
                    f"original clips, so leave them where they are.")
            if left := cutlist.left_out(shots, opts):
                text += f"<br><br>Not in it: {listed(left)}. The shots are as they were filmed, for you to finish there."
            if others := cutlist.other_transitions(shots, opts):
                text += (f"<br><br>Premiere Pro can't read {listed(others, 'or')} from such a file: they are dissolves "
                         f"there, just as long.")
            if cutlist.off_pitch(shots, opts, mode):
                text += ("<br><br>Shots that play at another speed sound higher or lower there. To put that right, select them "
                         "on the timeline, choose <b>Clip &gt; Speed/Duration</b> and tick “Maintain Audio Pitch”.")
            if any(j.xfade == "fadeblack" for j in opts.joins):
                text += ("<br><br>It may show a “Translation Report” about “Dip To Color” when you import. That is the "
                         "fade through black, and it is as it should be.")
            if said:                            # (Premiere Pro takes them as a file, whichever way was ticked)
                text += self._subtitle_note(cues, shots, path, ("file",), mode)
                if cues:
                    text += " Import that file as well, and drag it onto the timeline."
            box = QMessageBox(self)
            box.setWindowTitle("Reelcut")
            box.setText(text + self._music_note(path, credit, about_music))
            show = box.addButton("Show in folder", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Close", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is show:
                subprocess.Popen(["explorer", "/select,", str(path)])

        def failed(msg):
            self._busy(None)
            if msg:
                self.problem(f"The timeline could not be saved. Your edit is still open, and nothing in it is lost.\n\n{msg}",
                             job.log)
            else:
                self._say("Stopped. Nothing was saved.", 8)
        job = self.run_job("render", work, progress, done, failed)

    # ------------------------------------------------------------------ misc
    def _space(self):
        if self.pages.currentIndex() == 2:
            self.player.toggle()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.LayoutRequest:       # (a tab of the options: a row more or less, or other words)
            self.fit_timer.start()
        return super().eventFilter(obj, event)

    def _fit_options(self):
        """The options as wide as their tabs need, so that nothing is cut off at the right. (How wide that is
        depends on Windows' font: known once the page shows.)"""
        tabs = self.option_tabs
        need = tabs.tabBar().sizeHint().width()
        for i in range(tabs.count()):
            area = tabs.widget(i)
            need = max(need, area.widget().minimumSizeHint().width() + area.verticalScrollBar().sizeHint().width())
        need = min(max(380, need + 4), 600)
        self.options_part.setMaximumWidth(max(520, need))
        self.options_part.setMinimumWidth(need)

    def _show_parts(self):
        """What is on this page beside the picture: everything, less of it ("Bigger"), or nothing."""
        big, full = self.player.bigger_btn.isChecked(), self.player.full_btn.isChecked()
        self.shots_part.setVisible(not big and not full)
        self.shot_part.setVisible(not big and not full)
        for w in (self.top_part, self.picture_split.area, self.options_part):
            w.setVisible(not full)
        self.picture_split.whole = big
        self.picture_split.fit()
        self.player.bigger_btn.setVisible(not full)

    def _full_screen(self, on: bool):
        if on:
            self._was_shown = self.windowState()
            self._remember_window()             # (it doesn't open on the whole screen the next time)
        self._show_parts()
        self.setWindowState(self._was_shown | Qt.WindowState.WindowFullScreen if on else self._was_shown)
        self.player.full_btn.setText("Leave full screen" if on else "Full screen")

    def _leave_full_screen(self):
        if self.player.full_btn.isChecked():
            self.player.full_btn.setChecked(False)

    def _back(self):
        self._leave_full_screen()
        self.player.release()
        self._keep_edit()
        self._show_last()
        self.pages.setCurrentIndex(0)

    def closeEvent(self, ev):
        if self.is_busy("render"):
            r = QMessageBox.question(self, "Reelcut", "The video is still being made. Stop and close?")
            if r != QMessageBox.StandardButton.Yes:
                self._reopen = False
                ev.ignore()
                return
        if self._one is not None:
            self._one.closing()                # started again meanwhile, Reelcut waits for this one to end
        self._remember_window()
        self.keep_timer.stop()
        self.found_timer.stop()
        self._keep_edit()                      # what was changed in the last seconds
        for j in list(self._running):
            j.cancel()
        self._closing.set()
        if self._update_stop is not None:
            self._update_stop.set()            # a download carries on next time from where it was
        for j in list(self._running):
            j.wait(5000)
        self.player.release()
        self.server.stop()
        if update.wanted():
            try:
                update.note_ok()               # (this version started and closed properly)
                ready = update.pending()
                # (Not while Windows is shutting down: that would only cut the installing off half-way.)
                if ready and (self.auto_update_box.isChecked() or self._update_asked) \
                        and time.monotonic() - self._ends_at > 60:
                    if update.apply(ready) and self._reopen:   # installs once Reelcut has closed
                        update.open_afterwards()               # ...and then opens it again
            except Exception:
                log.exception("could not start installing the update")
        super().closeEvent(ev)

    # ------------------------------------------------------------------ updates
    def _update_news(self, text: str):
        self.update_label.setText(text)
        self.update_label.setVisible(bool(text))
        self.update_now_btn.hide()
        self.news.setVisible(bool(text))

    def _place_news(self, page: int):
        """The news about an update is on the page that is open: under the buttons of the first one, or beside the edit."""
        row = self.news_rows.get(page)
        if row is None:
            return                             # (while the clips are looked at it waits)
        for other in self.news_rows.values():
            other.removeWidget(self.news)
        row.addWidget(self.news)
        side = Qt.AlignmentFlag.AlignRight if page == 0 else Qt.AlignmentFlag.AlignLeft
        self.update_label.setAlignment(side | Qt.AlignmentFlag.AlignVCenter)
        self.news.setVisible(bool(self.update_label.text()))

    def _show_ready(self, ver: str):
        """A new version is downloaded and checked: says so, with "Update now"."""
        short = update.missing_room()
        if short:
            self._update_news(f"Reelcut {ver} needs {short / 1e9:.1f} GB more free space on drive "
                              f"{paths.data_dir().drive} to install")
            return
        if self.auto_update_box.isChecked() or self._update_asked:
            self._update_news(f"Reelcut {ver} is ready: it installs when you close Reelcut")
        else:
            self._update_news(f"Reelcut {ver} is downloaded")
        self.update_now_btn.show()

    def _show_pending(self):
        try:
            ready = update.pending()
        except Exception:
            log.exception("could not look for a downloaded update")
            ready = None
        if ready:
            self._show_ready(ready["version"])
        else:
            self._update_news("")

    def _auto_update_changed(self, on: bool):
        self.settings.setValue("auto_update", on)
        if on:
            self._start_updates()
        elif self._update_stop is not None:
            self._update_stop.set()
            self._update_stop = None
        if not self._checking:
            self._show_pending()

    def _check_updates(self):
        """The "Check for updates" button: looks for a new version now and downloads it, whether or not
        Reelcut updates automatically."""
        if self._checking:
            return
        self._checking = True
        self.check_btn.setEnabled(False)
        self._update_news("Looking for a new version of Reelcut…")
        news, checked, closing = self.update_news, self.update_checked, self._closing
        shown = [-1]

        def progress(ver, got, size):
            pc = int(got * 100 / size)
            if pc != shown[0]:
                shown[0] = pc
                news.emit(f"Downloading Reelcut {ver}: {pc} %")

        def work():
            try:
                ver, note = update.check(progress, closing.is_set)
            except update.Cancelled:
                return
            except Exception as ex:
                log.info("update check failed: %s", ex)
                ver, note = None, ("Could not reach GitHub to look for a new version. Check the internet "
                                   "connection and try again.")
            checked.emit(ver, note)

        threading.Thread(target=work, name="update check", daemon=True).start()

    def _update_checked(self, ver, note: str):
        self._checking = False
        self.check_btn.setEnabled(True)
        if ver:
            self._update_asked = True          # asked for, so it is installed even if not updating automatically
            self._show_ready(ver)
            return
        self._update_news(note)
        # The answer stays a while; then back to what was there (an update downloaded earlier, or nothing).
        QTimer.singleShot(15000, lambda: self._show_pending()
                          if not self._checking and self.update_label.text() == note else None)

    def _update_now(self):
        """Closes Reelcut; the update is installed and Reelcut opens again (closeEvent, update.apply)."""
        if update.missing_room():
            self._show_pending()               # (it says how much is missing)
            return
        self._update_asked = True
        self._reopen = True
        self.close()

    def _start_updates(self):
        """Looks for a new version a minute after starting, then twice a day, away from the window."""
        if self._update_stop is not None:
            return
        stop = self._update_stop = threading.Event()
        news, ready_news = self.update_news, self.update_ready
        shown = [-1]

        def progress(ver, got, size):
            pc = int(got * 100 / size)
            if pc != shown[0]:
                shown[0] = pc
                news.emit(f"Downloading Reelcut {ver}: {pc} %")

        def loop():
            wait = 3.0 if os.environ.get("REELCUT_UPDATE_URL") else update.FIRST_CHECK
            while not stop.wait(wait):
                wait = update.EVERY
                try:
                    ver = update.check_and_download(progress, stop.is_set)
                except update.Cancelled:
                    return
                except Exception as ex:          # offline, or GitHub busy: tried again later
                    log.info("update check failed: %s", ex)
                    ready = update.pending()
                    ver = ready and ready["version"]
                if stop.is_set():
                    pass
                elif ver:
                    ready_news.emit(ver)
                else:
                    news.emit("")

        threading.Thread(target=loop, name="updates", daemon=True).start()


def dark(app: QApplication):
    app.setStyle("Fusion")
    p = QPalette()
    bg, base, text = QColor(32, 34, 37), QColor(24, 26, 28), QColor(230, 230, 230)
    for role, colour in ((QPalette.ColorRole.Window, bg), (QPalette.ColorRole.WindowText, text),
                         (QPalette.ColorRole.Base, base), (QPalette.ColorRole.AlternateBase, bg),
                         (QPalette.ColorRole.ToolTipBase, base), (QPalette.ColorRole.ToolTipText, text),
                         (QPalette.ColorRole.Text, text), (QPalette.ColorRole.Button, QColor(48, 51, 57)),
                         (QPalette.ColorRole.ButtonText, text), (QPalette.ColorRole.Highlight, ACCENT),
                         (QPalette.ColorRole.HighlightedText, QColor(17, 17, 17)),
                         (QPalette.ColorRole.PlaceholderText, QColor(139, 142, 148)),       # (or black, with Windows in light colours)
                         (QPalette.ColorRole.Link, ACCENT)):
        p.setColor(role, colour)
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(110, 113, 118))
    app.setPalette(p)
    app.setStyleSheet(f"""
        QWidget {{ font-size: 13px; }}
        QPushButton {{ padding: 7px 14px; border-radius: 5px; background: #30333a; border: 1px solid #44474e; }}
        QPushButton:hover {{ background: #3a3e46; }}
        QPushButton:disabled {{ color: #6e7176; }}
        QPushButton:checked {{ background: #4a3f1c; border-color: {ACCENT.name()}; color: {ACCENT.name()}; }}
        QPushButton:checked:hover {{ background: #5a4c20; }}
        QPushButton#primary {{ background: {ACCENT.name()}; color: #111; font-weight: bold; border: none;
                               padding: 10px 20px; font-size: 14px; }}
        QPushButton#primary:hover {{ background: #f7cf55; }}
        QPushButton#primary:disabled {{ background: #6b5a24; color: #333; }}
        QProgressBar {{ background: #1b1d20; border: none; border-radius: 5px; }}
        QProgressBar::chunk {{ background: {ACCENT.name()}; border-radius: 5px; }}
        QListWidget {{ background: #1b1d20; border: none; }}
        QComboBox, QLineEdit, QPlainTextEdit {{ padding: 4px; }}
        QPushButton#link {{ background: none; border: none; color: {ACCENT.name()}; padding: 4px 2px; }}
        QPushButton#link:hover {{ text-decoration: underline; }}
        QFrame#details {{ background: #282a2e; border-radius: 6px; }}
        QTabBar::tab {{ padding: 6px 8px; margin-right: 2px; background: #2a2d32; color: #b9bdc4;
                        border-top-left-radius: 4px; border-top-right-radius: 4px; border-bottom: 2px solid #2a2d32; }}
        QTabBar::tab:hover {{ background: #343841; }}
        QTabBar::tab:selected {{ background: #3a3e46; color: #fff; border-bottom-color: {ACCENT.name()}; }}
        QScrollBar:vertical {{ background: #1b1d20; width: 12px; margin: 0; }}
        QScrollBar:horizontal {{ background: #1b1d20; height: 12px; margin: 0; }}
        QScrollBar::handle {{ background: #5c6068; border-radius: 5px; margin: 2px; }}
        QScrollBar::handle:vertical {{ min-height: 40px; }}
        QScrollBar::handle:horizontal {{ min-width: 40px; }}
        QScrollBar::handle:hover {{ background: #80848c; }}
        QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
        QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
        QRadioButton::indicator, QCheckBox::indicator {{ width: 14px; height: 14px; background: #1b1d20;
                                                         border: 2px solid #8a8e96; }}
        QRadioButton::indicator {{ border-radius: 9px; }}
        QCheckBox::indicator {{ border-radius: 3px; }}
        QRadioButton::indicator:hover, QCheckBox::indicator:hover {{ border-color: {ACCENT.name()}; }}
        QRadioButton::indicator:checked {{ border-color: {ACCENT.name()};
            background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
                                        stop:0 {ACCENT.name()}, stop:0.55 {ACCENT.name()},
                                        stop:0.6 #1b1d20, stop:1 #1b1d20); }}
        QCheckBox::indicator:checked {{ border-color: {ACCENT.name()}; background: {ACCENT.name()}; }}
        QRadioButton::indicator:disabled, QCheckBox::indicator:disabled {{ border-color: #4a4d52; }}
        QRadioButton::indicator:checked:disabled {{ border-color: #6b5a24;
            background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
                                        stop:0 #6b5a24, stop:0.55 #6b5a24, stop:0.6 #1b1d20, stop:1 #1b1d20); }}
        QCheckBox::indicator:checked:disabled {{ border-color: #6b5a24; background: #6b5a24; }}
    """)


def main(one=None) -> int:
    """The window. start.py comes first, and gives `one` (see win.OnlyOne)."""
    app = QApplication(sys.argv)
    app.setApplicationName("Reelcut")
    app.setApplicationVersion(VERSION)
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("reelcut.ico"))))
    dark(app)
    win = MainWindow()
    win.as_it_was()
    if one is not None:
        win.only_one(one)
    win.show()
    QTimer.singleShot(5000, _started_properly)
    return app.exec()


def _started_properly():
    if update.wanted():
        try:
            update.note_ok()
            threading.Thread(target=update.drop_backup, name="old version", daemon=True).start()
        except Exception:
            log.exception("could not note the start")
