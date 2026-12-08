"""FFmpeg and ffprobe: found at use, never bundled.

Both are separate installs that must be on the PATH of the server's environment. Recording, importing
and reading videos need them; screenshots of windows and image files do not. A missing program gives an
error that names it and how to get it, and a later call looks again, so installing it needs no restart
when the PATH already covers it.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from .errors import ClipError, MissingDependency

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_HOW = {"win32": "`winget install Gyan.FFmpeg`", "darwin": "`brew install ffmpeg`"}
INSTALL_HINT = ("FFmpeg is installed separately and must be on the PATH of the server's environment: "
                + _HOW.get(sys.platform, "your package manager's ffmpeg package")
                + " (or https://ffmpeg.org/download.html), then restart the MCP server")
_found: dict[str, str] = {}
_passthrough: list = []


def tool_path(name: str) -> str | None:
    """Full path of ``ffmpeg`` or ``ffprobe``, or None. A hit is remembered; a miss is looked up again, so
    installing it needs no restart when the PATH already covers it."""
    if name not in _found:
        hit = shutil.which(name)
        if not hit:
            return None
        _found[name] = hit
    return _found[name]


def need_tool(name: str, what: str = "") -> str:
    """Path of ffmpeg / ffprobe, or an error that names the missing program and how to get it."""
    hit = tool_path(name)
    if hit is None:
        raise MissingDependency(f"{name} was not found on PATH{' (' + what + ' needs it)' if what else ''}. "
                                f"{INSTALL_HINT}", name)
    return hit


def run_tool(cmd: list, what: str, **kw):
    """subprocess.Popen for an FFmpeg program, with "not found" and "cannot start" turned into a ClipError."""
    try:
        return subprocess.Popen(cmd, creationflags=NO_WINDOW, **kw)
    except FileNotFoundError as e:
        _found.clear()
        raise MissingDependency(f"{Path(str(cmd[0])).name} could not be started ({what} needs it). {INSTALL_HINT}",
                                Path(str(cmd[0])).stem) from e
    except OSError as e:
        raise ClipError(f"{Path(str(cmd[0])).name} could not be started for {what}: {e}") from e

def passthrough_args() -> tuple[str, str]:
    """The option that keeps every frame's own timestamp: ``-fps_mode`` (FFmpeg 5.1 and later) or the older
    ``-vsync``. Asked of the installed FFmpeg once."""
    if not _passthrough:
        exe = need_tool("ffmpeg")
        try:
            out = subprocess.run([exe, "-hide_banner", "-h", "full"], capture_output=True, stdin=subprocess.DEVNULL,
                                 creationflags=NO_WINDOW, timeout=30).stdout
            _passthrough.append(("-fps_mode", "passthrough") if b"-fps_mode" in out or not out
                                else ("-vsync", "passthrough"))
        except (OSError, subprocess.SubprocessError):
            _passthrough.append(("-fps_mode", "passthrough"))
    return _passthrough[0]


def state() -> dict:
    """For status.features: whether FFmpeg and ffprobe are there."""
    out = {}
    for n in ("ffmpeg", "ffprobe"):
        hit = tool_path(n)
        out[n] = {"available": True, "path": hit} if hit else {
            "available": False, "reason": f"{n} was not found on PATH", "install": INSTALL_HINT}
    return out


def last_line(err: bytes | str, limit: int = 300) -> str:
    text = err.decode("utf-8", errors="replace") if isinstance(err, bytes) else str(err or "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:limit] if lines else ""


