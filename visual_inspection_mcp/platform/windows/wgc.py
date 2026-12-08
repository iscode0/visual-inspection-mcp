"""Capture through Windows Graphics Capture (the optional ``windows-capture`` package).

The best backend: it captures one window even when other windows cover it, delivers a frame each time
the window redraws, and stamps it with the compositor's frame time. Needs Windows 10 1903 or later.
"""
from __future__ import annotations

import ctypes
import importlib.util

from ... import config
from ...errors import ClipError, MissingDependency
from ..base import CaptureSession

INSTALL = "pip install windows-capture"
INFO = {"backend": "wgc", "name": "Windows Graphics Capture (windows-capture)", "change_driven": True,
        "frame_time_source": "WGC SystemRelativeTime (compositor frame time, QPC)", "lost": []}


def _hold_com_apartment() -> bool:
    """Keep the process's COM multithreaded apartment alive for as long as the process runs.

    windows-capture sets up WinRT on whichever thread calls it and keeps WinRT objects for later
    captures. An MCP server runs tool calls on pool threads, and the pool retires a thread after 10 s
    idle. When the retired thread was the last one holding the apartment, COM shut down and unloaded
    WinTypes.dll; the next capture then read through a pointer into the unloaded DLL and the server
    died with an access violation (0xC0000005) when a recording started. Reproduced: two recordings, one
    analysis, 12 s idle, a third recording. CoIncrementMTAUsage holds the apartment whatever threads exit.
    """
    if config.flag("NO_COM_FIX"):      # diagnosis only: restores the crash
        return False
    try:
        cookie = ctypes.c_void_p()
        return ctypes.WinDLL("ole32").CoIncrementMTAUsage(ctypes.byref(cookie)) == 0
    except Exception:  # pragma: no cover - not Windows 8+
        return False


COM_HELD = _hold_com_apartment()


def state() -> dict:
    """Whether this backend can be used, for status.features."""
    if importlib.util.find_spec("windows_capture") is None:
        return {**INFO, "available": False, "reason": "the windows-capture package is not installed",
                "install": INSTALL}
    return {**INFO, "available": True}


class Session(CaptureSession):
    info = INFO

    def __init__(self, hwnd: int, on_frame, on_closed=None):
        try:
            from windows_capture import WindowsCapture
        except ImportError as e:
            raise MissingDependency("capturing a window through Windows Graphics Capture needs the windows-capture "
                                    f"package, and it is not installed: {INSTALL}", "capture_wgc") from e
        # WGC caps delivery at 60 fps unless a smaller interval is asked for: ask for every compositor
        # frame; whoever receives them paces them
        try:
            cap = WindowsCapture(cursor_capture=False, draw_border=False, window_hwnd=int(hwnd),
                                 minimum_update_interval=1)
        except Exception as e:
            raise ClipError(f"Windows Graphics Capture could not open the window: {e}") from e

        closed = on_closed

        def on_frame_arrived(frame, _ctl):          # windows-capture finds its two handlers by these names
            on_frame(frame.frame_buffer, int(frame.timespan))

        def on_closed():
            if closed is not None:
                closed()

        cap.event(on_frame_arrived)
        cap.event(on_closed)
        self._ctl = cap.start_free_threaded()

    def stop(self) -> None:
        ctl, self._ctl = self._ctl, None
        if ctl is not None:
            try:
                ctl.stop()
                ctl.wait()
            except Exception:
                pass
