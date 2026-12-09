"""Linux, macOS and other POSIX systems without a native window backend yet.

What is portable without a desktop is here: processes (``psutil`` when it is installed, else ``/proc``,
else ``ps``), a detached start for the clip reaper, and the capture clock. That is enough for headless
browser pages (``platform/headless``), launching and closing them, the clip reaper and every tool that works
on files. Every method about native windows keeps raising ``UnsupportedPlatform`` (see PORTING.md for
what a native backend needs).
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

from ..base import Platform

NATIVE = ("native windows aren't supported on {system} yet: headless browser pages work (launch(url=..., "
          "headless=true), or VISUAL_INSPECTION_HEADLESS=auto, the default, opens every URL headless here), and so "
          "do image and video files. Native windows: potentially coming soon; PORTING.md in the repository lists "
          "what a backend needs.")

MAC_BROWSERS = (("chrome", "Google Chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
                ("chromium", "Chromium", "/Applications/Chromium.app/Contents/MacOS/Chromium"),
                ("brave", "Brave", "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
                ("vivaldi", "Vivaldi", "/Applications/Vivaldi.app/Contents/MacOS/Vivaldi"),
                ("edge", "Microsoft Edge", "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"))


def _system() -> str:
    return {"darwin": "macOS", "linux": "Linux"}.get(sys.platform, sys.platform)


def _psutil():
    try:
        import psutil
        return psutil
    except ImportError:
        return None


def _parents() -> dict[int, int]:
    """pid -> parent pid of every process: from /proc, else from ps."""
    out: dict[int, int] = {}
    if os.path.isdir("/proc"):
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat", "rb") as f:
                    stat = f.read().decode("utf-8", "replace")
                out[int(d)] = int(stat.rsplit(")", 1)[1].split()[1])      # the name may hold spaces or ")"
            except (OSError, ValueError, IndexError):
                continue
        if out:
            return out
    try:
        text = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return out
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            out[int(parts[0])] = int(parts[1])
    return out


def _boot_time() -> float | None:
    try:
        with open("/proc/stat", encoding="ascii") as f:
            for line in f:
                if line.startswith("btime "):
                    return float(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


class PosixPlatform(Platform):
    """Processes and the clock on a POSIX system; no native windows."""

    name = sys.platform
    supported = False               # native windows: no. Headless pages: yes (status.features.headless)

    def _no(self, what: str = ""):
        from ...errors import UnsupportedPlatform
        return UnsupportedPlatform(NATIVE.format(system=_system()))

    # ---- processes and launching
    def process_tree(self, pid):
        ps = _psutil()
        if ps is not None:
            try:
                p = ps.Process(int(pid))
                return {int(pid)} | {c.pid for c in p.children(recursive=True)}
            except ps.Error:
                return {int(pid)}
        kids: dict[int, list[int]] = {}
        for child, parent in _parents().items():
            kids.setdefault(parent, []).append(child)
        out, todo = {int(pid)}, [int(pid)]
        while todo:
            for c in kids.get(todo.pop(), ()):
                if c not in out:
                    out.add(c)
                    todo.append(c)
        return out

    def process_name(self, pid):
        ps = _psutil()
        if ps is not None:
            try:
                return ps.Process(int(pid)).name()
            except ps.Error:
                return ""
        try:
            with open(f"/proc/{int(pid)}/comm", encoding="utf-8", errors="replace") as f:
                return f.read().strip()
        except OSError:
            pass
        try:
            out = subprocess.run(["ps", "-p", str(int(pid)), "-o", "comm="], capture_output=True, text=True,
                                 timeout=5).stdout.strip()
            return os.path.basename(out)
        except (OSError, subprocess.SubprocessError, ValueError):
            return ""

    def process_started(self, pid):
        ps = _psutil()
        if ps is not None:
            try:
                return float(ps.Process(int(pid)).create_time())
            except ps.Error:
                return None
        boot = _boot_time()
        try:
            with open(f"/proc/{int(pid)}/stat", "rb") as f:
                ticks = int(f.read().decode("utf-8", "replace").rsplit(")", 1)[1].split()[19])
            return None if boot is None else boot + ticks / os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, IndexError):
            return None

    def kill(self, pid):
        try:
            os.kill(int(pid), getattr(signal, "SIGKILL", signal.SIGTERM))
        except (OSError, ValueError):
            pass

    def start_detached(self, cmd, cwd=None):
        try:
            subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, close_fds=True, start_new_session=True)
            return True
        except OSError:
            return False

    def browser_candidates(self):
        if sys.platform != "darwin":
            return []                        # browsers.py searches the PATH
        return [{"family": f, "name": n, "path": p, "source": "Applications folder"}
                for f, n, p in MAC_BROWSERS if os.path.isfile(p)]

    def is_chromium(self, window_class):
        return False                         # no native windows here; a headless page's class is routed

    # ---- the capture clock
    def clock_100ns(self):
        return time.monotonic_ns() // 100

    # ---- what works here
    def features(self):
        return {"platform": {"available": False, "name": sys.platform, "native_windows": False,
                             "headless_pages": True, "reason": NATIVE.format(system=_system())}}
