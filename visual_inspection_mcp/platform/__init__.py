"""The operating-system backend. ``plat`` is the one object the rest of the package talks to.

Windows has a backend (``platform/windows``). On any other system ``plat`` is a ``Platform`` whose
methods raise ``UnsupportedPlatform``: the server still starts, ``status`` says what is missing, and the
tools that work on files (importing and analysing a video, measuring an image file) still run.
See ``base.py`` for the interface and PORTING.md for how to add a system.
"""
from __future__ import annotations

import sys

from .base import CaptureSession, NOT_SUPPORTED, Platform


def load(system: str | None = None) -> Platform:
    """The backend for ``system`` (default: the running one)."""
    system = system or sys.platform
    if system == "win32":
        from .windows import WindowsPlatform
        return WindowsPlatform()
    return Platform()


plat: Platform = load()

__all__ = ["CaptureSession", "NOT_SUPPORTED", "Platform", "load", "plat"]
