"""The operating-system backend and headless browser pages. ``plat`` is the one object the rest of the
package talks to.

Windows has a native backend (``platform/windows``). Other systems get ``platform/posix``: processes and
the capture clock, no native windows (its window methods raise ``UnsupportedPlatform``; the server still
starts and ``status`` says what is missing). On every system ``plat`` also serves headless browser pages
(``platform/headless``): ``routing.py`` sends each window call to the page provider or to the OS backend by
the window's id. See ``base.py`` for the interface and PORTING.md for how to add a system.
"""
from __future__ import annotations

import sys

from .base import CaptureSession, NOT_SUPPORTED, Platform
from .routing import routed


def load(system: str | None = None) -> Platform:
    """The backend for ``system`` (default: the running one), able to serve headless pages too."""
    system = system or sys.platform
    if system == "win32":
        from .windows import WindowsPlatform as backend
    else:
        from .posix import PosixPlatform as backend
    return routed(backend)()


plat: Platform = load()
plat.headless.set_clock(plat.clock_100ns)      # headless frame times go onto the OS backend's capture clock

__all__ = ["CaptureSession", "NOT_SUPPORTED", "Platform", "load", "plat"]
