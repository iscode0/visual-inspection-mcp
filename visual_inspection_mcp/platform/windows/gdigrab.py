"""Fallback capture through FFmpeg's ``gdigrab`` device, for when ``windows-capture`` is not installed.

FFmpeg grabs the part of the desktop where the window is, at a fixed rate, and writes raw frames to a
pipe that is read here. It needs nothing but FFmpeg, and it loses what LOST lists: it sees the screen,
not the window.
"""
from __future__ import annotations

import subprocess
import threading
import time

import numpy as np

from ... import ffmpeg
from ...errors import ClipError
from ..base import CaptureSession
from . import windows

LOST = ["covered windows: it grabs the screen where the window is, so whatever lies on top of the window is in "
        "the picture; keep the window uncovered and fully on screen",
        "per-frame timing: frames are sampled at a fixed rate and stamped when they arrive, not when the "
        "compositor showed them, so event times are good to about one sampling interval plus a few ms",
        "redraw-driven frames: a frame arrives every interval whether or not the window changed (expect "
        "duplicate frames), and the rate is limited to about 30-60 fps",
        "following the window: the grabbed rectangle is fixed when the capture starts; a window that moves or "
        "resizes afterwards is cut off"]
INFO = {"backend": "gdigrab", "name": "FFmpeg gdigrab (screen region; fallback)", "change_driven": False,
        "frame_time_source": "arrival time of the frame from FFmpeg (fixed-rate sampling)", "lost": LOST}
DEFAULT_FPS, MAX_FPS = 30.0, 60.0


def state() -> dict:
    """Whether this backend can be used, for status.features."""
    if ffmpeg.tool_path("ffmpeg") is None:
        return {**INFO, "available": False, "reason": "ffmpeg was not found on PATH", "install": ffmpeg.INSTALL_HINT}
    return {**INFO, "available": True}


def grab_rect(hwnd: int) -> tuple[int, int, int, int]:
    """The window's frame cut to the virtual desktop (gdigrab refuses a rectangle that leaves it), with
    even sides."""
    x, y, w, h = windows.frame_rect(hwnd)
    vx, vy, vw, vh = windows.virtual_screen()
    x0, y0 = max(x, vx), max(y, vy)
    x1, y1 = min(x + w, vx + vw), min(y + h, vy + vh)
    w, h = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    if w < 2 or h < 2:
        raise ClipError("the window is not on screen, and without the windows-capture package only what is on "
                        "screen can be captured (pip install windows-capture captures the window itself)")
    return x0, y0, w, h


class Session(CaptureSession):
    info = INFO

    def __init__(self, hwnd: int, on_frame, on_closed=None, fps: float | None = None):
        self.hwnd, self._on_frame, self._on_closed = int(hwnd), on_frame, on_closed
        self.fps = min(MAX_FPS, max(1.0, float(fps or DEFAULT_FPS)))
        x, y, w, h = grab_rect(hwnd)
        self.size = (w, h)
        cmd = [ffmpeg.need_tool("ffmpeg", "capturing without windows-capture"), "-hide_banner", "-loglevel", "error",
               "-f", "gdigrab", "-draw_mouse", "0", "-framerate", f"{self.fps:g}", "-offset_x", str(x),
               "-offset_y", str(y), "-video_size", f"{w}x{h}", "-i", "desktop", "-an", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-"]
        self._proc = ffmpeg.run_tool(cmd, "capturing the screen", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=0)
        self._stopped = False
        self._thread = threading.Thread(target=self._read, name="visual-inspection-gdigrab", daemon=True)
        self._thread.start()

    def _read(self) -> None:
        w, h = self.size
        n = w * h * 3
        out = self._proc.stdout
        checked = time.monotonic()
        while not self._stopped:
            buf = bytearray()
            while len(buf) < n:
                part = out.read(n - len(buf))
                if not part:
                    break
                buf += part
            if len(buf) < n:
                break                                   # FFmpeg ended (stopped, or the screen went away)
            self._on_frame(np.frombuffer(bytes(buf), np.uint8).reshape(h, w, 3), windows.qpc_100ns())
            if time.monotonic() - checked > 0.5:        # the screen is still there when the window is gone
                checked = time.monotonic()
                if not windows.user32.IsWindow(self.hwnd):
                    break
        if not self._stopped and self._on_closed is not None and not windows.user32.IsWindow(self.hwnd):
            self._on_closed()

    def stop(self) -> None:
        self._stopped = True
        proc = self._proc
        if proc is not None:
            for step in (proc.kill, lambda: proc.wait(5), proc.stdout.close):
                try:
                    step()
                except Exception:
                    pass
        if threading.current_thread() is not self._thread:
            self._thread.join(2.0)
