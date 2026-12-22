"""What Reelcut asks of Windows itself: a plain message, one window at a time, whether a program still
runs, and that the AI engine ends when Reelcut does. Needs nothing but Python, so it works even when
the rest of Reelcut can't be loaded (see start.py)."""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import threading
import time
from ctypes import wintypes as w
from pathlib import Path

log = logging.getLogger(__name__)

_k = ctypes.WinDLL("kernel32", use_last_error=True)
_u = ctypes.WinDLL("user32", use_last_error=True)
for _name, _result, *_args in (
        ("CreateMutexW", w.HANDLE, w.LPVOID, w.BOOL, w.LPCWSTR),
        ("CreateEventW", w.HANDLE, w.LPVOID, w.BOOL, w.BOOL, w.LPCWSTR),
        ("SetEvent", w.BOOL, w.HANDLE),
        ("ResetEvent", w.BOOL, w.HANDLE),
        ("WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD),
        ("WaitForMultipleObjects", w.DWORD, w.DWORD, ctypes.POINTER(w.HANDLE), w.BOOL, w.DWORD),
        ("OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD),
        ("GetExitCodeProcess", w.BOOL, w.HANDLE, ctypes.POINTER(w.DWORD)),
        ("GetProcessTimes", w.BOOL, w.HANDLE, *[ctypes.POINTER(w.FILETIME)] * 4),
        ("CloseHandle", w.BOOL, w.HANDLE),
        ("CreateJobObjectW", w.HANDLE, w.LPVOID, w.LPCWSTR),
        ("SetInformationJobObject", w.BOOL, w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD),
        ("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)):
    getattr(_k, _name).restype = _result
    getattr(_k, _name).argtypes = _args
_u.AllowSetForegroundWindow.argtypes = (w.DWORD,)
_u.MessageBoxW.argtypes = (w.HWND, w.LPCWSTR, w.LPCWSTR, w.UINT)


def say(text: str) -> None:
    """A plain message box; returns when it is closed."""
    _u.MessageBoxW(None, text, "Reelcut", 0x40 | 0x10000)       # an "i", in front of other windows


class OnlyOne:
    """One Reelcut at a time for each data folder. Two would delete each other's Previews, stop each
    other's AI engine and save over each other's edits.

    The first one holds a lock for as long as it runs; Windows frees it however the program ends. One
    started after it asks the first to show its window, and closes. If the first is just closing, the
    new one waits for it to end and then opens as usual."""

    def __init__(self, folder: Path):
        name = "Reelcut-" + hashlib.sha1(os.path.normcase(str(folder.resolve())).encode()).hexdigest()[:16]
        self._lock = _k.CreateMutexW(None, False, name)
        self._show = _k.CreateEventW(None, False, False, name + "-show")      # "show your window"
        self._shown = _k.CreateEventW(None, False, False, name + "-shown")    # "it is shown"
        self._closing = False

    def first(self, patience: float = 30.0) -> bool | None:
        """True when this is the only one, and it stays that until it ends. False when another one is
        open and has shown its window; None when that one doesn't answer."""
        end = time.monotonic() + patience
        both = (w.HANDLE * 2)(self._lock, self._shown)
        wait = 0                                         # (the first look doesn't wait)
        while True:
            got = _k.WaitForMultipleObjects(2, both, False, wait)
            if got in (0, 0x80):                         # the lock is ours (0x80: the one before was killed)
                _k.ResetEvent(self._show)
                _k.ResetEvent(self._shown)
                return True
            if got == 1 and wait:                        # (an answer before asking was for someone else)
                return False
            if got == 0xFFFFFFFF:                        # Windows gave no lock: better two windows than none
                log.warning("can't tell whether Reelcut is open: %s", ctypes.WinError(ctypes.get_last_error()))
                return True
            if time.monotonic() > end:
                return None
            _u.AllowSetForegroundWindow(0xFFFFFFFF)      # the open one may come in front of this one
            _k.SetEvent(self._show)
            wait = 1000

    def listen(self, ask) -> None:
        """Calls ask() (from another thread) when another start wants this one to show its window."""
        def run():
            while _k.WaitForSingleObject(self._show, 0xFFFFFFFF) == 0 and not self._closing:
                ask()
        threading.Thread(target=run, name="one window", daemon=True).start()

    def answer(self) -> None:
        """The window is shown: the other start can close."""
        _k.SetEvent(self._shown)

    def closing(self) -> None:
        """This Reelcut is about to end: one started from now on waits for that, and then opens."""
        self._closing = True
        _k.SetEvent(self._show)                          # (lets the listening thread end)


def started_at(pid: int) -> int | None:
    """When a running program started (Windows' own number, so a later program with the same process
    number is told apart), or None when it no longer runs."""
    h = _k.OpenProcess(0x1000, False, pid)               # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        code = w.DWORD()
        times = [w.FILETIME() for _ in range(4)]
        if not _k.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != 259:      # STILL_ACTIVE
            return None
        if not _k.GetProcessTimes(h, *map(ctypes.byref, times)):
            return None
        return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    finally:
        _k.CloseHandle(h)


class _JobLimits(ctypes.Structure):          # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("times", ctypes.c_int64 * 2), ("flags", w.DWORD), ("sizes", ctypes.c_size_t * 2), ("processes", w.DWORD),
                ("affinity", ctypes.c_size_t), ("classes", w.DWORD * 2), ("io", ctypes.c_uint64 * 6),
                ("memory", ctypes.c_size_t * 4)]


_job = None


def ends_with_us(proc: subprocess.Popen) -> bool:
    """Makes Windows end `proc` (and what it starts) when Reelcut ends, also when Reelcut crashes: an AI
    engine left behind would keep most of the graphics card's memory."""
    global _job
    if _job is None:
        _job = _k.CreateJobObjectW(None, None)           # (closed by Windows when Reelcut ends, and that ends proc)
        limits = _JobLimits(flags=0x2000)                # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _k.SetInformationJobObject(_job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            log.warning("no job for the AI engine: %s", ctypes.WinError(ctypes.get_last_error()))
    if not _k.AssignProcessToJobObject(_job, int(proc._handle)):
        log.warning("the AI engine could not be tied to Reelcut: %s", ctypes.WinError(ctypes.get_last_error()))
        return False
    return True
