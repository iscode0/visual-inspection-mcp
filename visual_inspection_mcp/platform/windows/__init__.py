"""The Windows backend: the ``Platform`` interface on Win32, Windows Graphics Capture, UI Automation and WMI.

Needs Windows 10 1903 or later for capture. The recommended packages (``windows-capture``, ``comtypes``,
``pywin32``) are imported when the feature that uses them is called; ``features`` says which are there.
"""
from __future__ import annotations

from ... import config
from ...errors import ClipError, MissingDependency
from ..base import CaptureSession, Platform
from . import browsers, gdigrab, package, process, uia, wgc, windows

BACKENDS = {"wgc": wgc, "gdigrab": gdigrab}
CAPTURE_ENV = config.name("CAPTURE")


class WindowsPlatform(Platform):
    name = "windows"
    supported = True
    _package: list | None = None

    # ---- windows: finding and describing
    def list_windows(self, query=None):
        return windows.list_windows(query)

    def describe(self, window):
        return windows.describe(window)

    def resolve_target(self, target):
        return windows.resolve_target(target)

    def window_exists(self, window):
        return bool(window) and bool(windows.user32.IsWindow(window))

    def is_minimized(self, window):
        return bool(windows.user32.IsIconic(window))

    def window_title(self, window):
        return windows.window_title(window)

    def window_class(self, window):
        return windows.window_class(window)

    def restored_size(self, window):
        return windows.restored_size(window)

    def is_console_window(self, window):
        return windows.window_class(window) in windows.CONSOLE_CLASSES

    def window_pid(self, window):
        return windows.window_pid(window)

    def window_state(self, window):
        return windows.window_state(window)

    def foreground_window(self):
        return windows.user32.GetForegroundWindow() or None

    def all_windows(self):
        return windows._enum_handles()

    def new_windows(self, before):
        return windows.new_windows(before)

    def covering_windows(self):
        return windows.covering_windows()

    def is_chromium(self, window_class):
        return windows.is_chromium(window_class)

    def out_of_reach(self, window):
        return windows.out_of_reach(window)

    def reach_note(self, what):
        return windows.ELEVATED_NOTE.format(what=what)

    # ---- windows: geometry
    def frame_rect(self, window):
        return windows.frame_rect(window)

    def client_screen_rect(self, window):
        return windows.client_screen_rect(window)

    def content_screen_rect(self, window):
        return windows.content_screen_rect(window)

    def offscreen_fraction(self, window):
        return windows.offscreen_fraction(window)

    # ---- windows: explicit changes
    def restore_no_focus(self, window):
        return windows.restore_no_focus(window)

    def send_to_back(self, window):
        return windows.send_to_back(window)

    def park_offscreen(self, window):
        return windows.park_offscreen(window)

    def unpark(self, window):
        return windows.unpark(window)

    def move_window(self, window, rect, behind=None):
        return windows.move_window(window, rect, behind)

    def show_no_focus(self, window):
        windows.show_no_focus(window)

    def close_windows_of(self, pids):
        return windows.close_windows_of(pids)

    # ---- screens
    def monitors(self):
        return windows.monitors()

    def monitor_of(self, window):
        return windows.monitor_of(window)

    def display_refresh_hz(self, window=None):
        return windows.display_refresh_hz(window)

    def compositor_hz(self):
        return windows.compositor_hz()

    def dpi_awareness(self):
        return windows.dpi_awareness()

    # ---- input
    def key_code(self, key):
        return windows.key_code(key)

    def post_key(self, window, key, hold_ms=30):
        windows.post_key(window, key, hold_ms)

    # ---- capture
    def capture_backends(self):
        return [wgc.state(), gdigrab.state()]

    def capture_backend(self) -> dict:
        """The backend a capture would use now: the one the setting names, else the first that is available."""
        states = {s["backend"]: s for s in self.capture_backends()}
        asked = (config.env("CAPTURE") or "auto").strip().lower()
        if asked not in ("auto", *states):
            raise ClipError(f"{CAPTURE_ENV} must be auto, {' or '.join(states)}, not {asked!r}")
        order = [asked] if asked != "auto" else list(states)
        for key in order:
            if states[key]["available"]:
                return states[key]
        missing = "; ".join(f"{states[k]['name']}: {states[k]['reason']} ({states[k]['install']})" for k in order)
        raise MissingDependency("no way to capture a window is installed. " + missing + ". Install either and call "
                                "again. Image and video files can still be measured without one.", "capture")

    def open_capture(self, window, on_frame, on_closed=None, fps=None) -> CaptureSession:
        if windows.user32.IsIconic(window):
            raise ClipError("target window is minimized, so Windows does not render it and nothing can be "
                            'captured. Call list_windows with action "restore_no_focus" and this target first; '
                            "nothing was changed.")
        if self.capture_backend()["backend"] == "wgc":
            return wgc.Session(window, on_frame, on_closed)
        return gdigrab.Session(window, on_frame, on_closed, fps)

    def clock_100ns(self):
        return windows.qpc_100ns()

    # ---- accessibility
    def elements(self, window, limit=uia.LIMIT, spec=None):
        return uia.elements(window, limit, spec)

    def find_elements(self, window, spec):
        return uia.find(window, spec)

    # ---- processes and launching
    def pid_alive(self, pid):
        return process.pid_alive(pid)

    def process_tree(self, pid):
        return process.process_tree(pid)

    def process_name(self, pid):
        return process.process_name(pid)

    def process_started(self, pid):
        return process.process_started(pid)

    def kill(self, pid):
        process.kill(pid)

    def start_unfocused(self, cmd, cwd=None):
        return process.start_unfocused(cmd, cwd)

    def start_detached(self, cmd, cwd=None):
        return process.start_detached(cmd, cwd)

    def lock_focus(self, foreground):
        return windows.lock_focus(foreground)

    def unlock_focus(self):
        windows.unlock_focus()

    def give_focus_back(self, window, fast=False):
        return windows.give_focus_back(window, fast)

    def browser_candidates(self):
        return browsers.candidates()

    def app_package(self):
        if self._package is None:       # asked once: it cannot change while the process lives
            self._package = [package.app_package()]
        return self._package[0]

    # ---- what works here
    def features(self):
        backends = self.capture_backends()
        try:
            using = self.capture_backend()
            capture = {"available": True, "using": using["backend"], "name": using["name"]}
            if using["lost"]:
                capture["lost"] = using["lost"]
                capture["install"] = f"{wgc.INSTALL} restores them"
        except ClipError as e:
            capture = {"available": False, "reason": str(e), "install": f"{wgc.INSTALL} (or FFmpeg, as a fallback)"}
        capture["backends"] = [{k: b[k] for k in ("backend", "name", "available", "reason", "install") if k in b}
                               for b in backends]
        capture["env"] = f"{CAPTURE_ENV} = auto | wgc | gdigrab"
        wmi = process.wmi_state()
        if not wmi["available"]:
            wmi["lost"] = ["a launched program is started as a child process: it may take the focus for a moment "
                           "before it is handed back", "the helper that deletes expired captures after the server "
                           "has gone may end with the MCP client; the next server start deletes them instead"]
        return {"platform": {"available": True, "name": "windows"}, "capture": capture,
                "ui_automation": uia.state(), "wmi_start": wmi}
