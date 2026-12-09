"""The one interface to everything that depends on the operating system.

The rest of the package (recording, analysis, stills, pins, launching, the tools) calls only these
methods, through ``platform.plat``. A backend for another system subclasses ``Platform`` and overrides
them; ``PORTING.md`` says what each one is used for and what to build it on. A method that is not
overridden raises ``UnsupportedPlatform``, so a tool that needs it answers with a plain error instead
of crashing.

Conventions
    window      an opaque integer id of a top-level window (an HWND on Windows)
    rect        (x, y, w, h) in physical pixels of the virtual desktop
    frame       an image array as the capture delivers it: BGR or BGRA, uint8, rows top to bottom
    time        capture clock ticks of 100 ns (``clock_100ns``); frame times are on the same clock
"""
from __future__ import annotations

import os
import sys
from typing import Callable

from ..errors import UnsupportedPlatform

NOT_SUPPORTED = ("native windows aren't supported on this platform ({system}) yet: visual-inspection-mcp captures and "
                 "inspects native windows on Windows 10 (1903 or later) and Windows 11. Headless browser pages "
                 "(launch(url=..., headless=true)) and image and video files work everywhere. macOS and Linux "
                 "backends for native windows may come later; PORTING.md in the repository lists what one needs.")


class CaptureSession:
    """A running capture of one window, as returned by ``Platform.open_capture``.

    ``info`` describes the backend that delivers the frames:
        backend             short name ("wgc", "gdigrab")
        name                the name for people
        change_driven       True: a frame arrives only when the window redraws; False: at a fixed rate
        frame_time_source   what a frame's time is (the compositor's time, or the time it arrived)
        lost                what this backend cannot do compared with the best one (empty for the best)
    """

    info: dict = {}

    def stop(self) -> None:
        """End the capture and wait until no further frame will be delivered."""
        raise NotImplementedError


class Platform:
    """Every operating-system service the server uses. See the module text."""

    name = "unsupported"
    supported = False

    def _no(self, what: str = ""):
        return UnsupportedPlatform(NOT_SUPPORTED.format(system=sys.platform))

    # ------------------------------------------------------------------ windows: finding and describing

    def list_windows(self, query: str | None = None) -> list[dict]:
        """Capturable top-level windows, front first; ``query`` filters by title or process (substring).
        Each is what ``describe`` returns."""
        raise self._no()

    def describe(self, window: int) -> dict:
        """One window: handle, title, process, pid, class, minimized, foreground, rect, client_rect_in_frame
        (fractions of the frame), occluded_fraction, offscreen_fraction, capturable_now, display_refresh_hz,
        and notes (elevated, hdr, a throttling warning) when they apply."""
        raise self._no()

    def resolve_target(self, target: dict) -> int:
        """{"handle"} | {"title"} | {"process"} to one window, or TargetError with the candidates."""
        raise self._no()

    def window_exists(self, window: int) -> bool:
        raise self._no()

    def is_minimized(self, window: int) -> bool:
        raise self._no()

    def window_title(self, window: int) -> str:
        raise self._no()

    def window_class(self, window: int) -> str:
        """The toolkit's class name of the window ("" where the system has none). Used to tell a
        window of one program from another's after a handle was reused."""
        raise self._no()

    def window_pid(self, window: int) -> int:
        raise self._no()

    def window_state(self, window: int) -> dict:
        """A cheap sample taken while recording: {exists, minimized, occluded, offscreen} (shares 0-1)."""
        raise self._no()

    def foreground_window(self) -> int | None:
        """The window that has the keyboard focus."""
        raise self._no()

    def all_windows(self) -> list[int]:
        """Every top-level window, front first (to tell which ones a launch made)."""
        raise self._no()

    def new_windows(self, before: set[int]) -> list[int]:
        """Visible application windows that are not in ``before``."""
        raise self._no()

    def covering_windows(self) -> list[int]:
        """Visible, un-minimized windows that take up desktop space, front first (for free-space placement)."""
        raise self._no()

    def is_chromium(self, window_class: str) -> bool:
        """The window belongs to a Chromium-based program (which throttles itself when covered)."""
        raise self._no()

    def out_of_reach(self, window: int) -> bool:
        """The window's process has more rights than this server, so it cannot be moved or sent keys."""
        raise self._no()

    def reach_note(self, what: str) -> str:
        """The sentence that explains ``out_of_reach`` to the caller; ``what`` is what was attempted."""
        raise self._no()

    # ------------------------------------------------------------------ windows: geometry

    def frame_rect(self, window: int) -> tuple[int, int, int, int]:
        """The visible window frame, as captured (title bar and border included, no invisible border)."""
        raise self._no()

    def restored_size(self, window: int) -> tuple[int, int]:
        """(w, h) of the frame the window has when it is not minimized. A minimized window's ``frame_rect``
        may be only a title bar or nothing at all; a launch judges a new window by this instead. A system
        whose minimized windows keep their frame can leave this as it is."""
        return tuple(self.frame_rect(window)[2:])

    def is_console_window(self, window: int) -> bool:
        """Whether the window is the text console the system opens for a command-line program, rather
        than a window the program made (a launch does not adopt it). False where there is no such thing."""
        return False

    def client_screen_rect(self, window: int) -> tuple[int, int, int, int]:
        """The window's content area (inside title bar and border)."""
        raise self._no()

    def content_screen_rect(self, window: int) -> tuple[int, int, int, int] | None:
        """The web page area of a browser window, or None for any other window."""
        raise self._no()

    def offscreen_fraction(self, window: int) -> float:
        """Share of the frame outside every monitor."""
        raise self._no()

    # ------------------------------------------------------------------ windows: explicit changes

    def restore_no_focus(self, window: int) -> dict:
        """Un-minimize without activating. Returns ``describe``."""
        raise self._no()

    def send_to_back(self, window: int) -> dict:
        """Push to the bottom of the z-order without activating. Returns ``describe``."""
        raise self._no()

    def park_offscreen(self, window: int) -> dict:
        """Move past the edge of the desktop, remembering where it was. Returns ``describe``."""
        raise self._no()

    def unpark(self, window: int) -> dict:
        """Undo ``park_offscreen``. Returns ``describe``."""
        raise self._no()

    def move_window(self, window: int, rect, behind: int | None = None) -> bool:
        """Put the visible frame at rect without activating it; with ``behind``, directly under that
        window. False when the system refused."""
        raise self._no()

    def show_no_focus(self, window: int) -> None:
        """Show a window that started minimized, without activating it (one attempt, no waiting)."""
        raise self._no()

    def close_windows_of(self, pids: set[int]) -> int:
        """Ask every visible window of these processes to close. Returns how many were asked."""
        raise self._no()

    # ------------------------------------------------------------------ screens

    def monitors(self) -> list[dict]:
        """Every monitor: index, handle, device, primary, rect, work_rect, refresh_hz, dpi, scale, hdr
        (True / False, or None when the system does not say)."""
        raise self._no()

    def monitor_of(self, window: int) -> dict | None:
        """The monitor that shows most of the window."""
        raise self._no()

    def display_refresh_hz(self, window: int | None = None) -> int:
        """Refresh rate of the window's monitor (the primary one without a window)."""
        raise self._no()

    def compositor_hz(self) -> int:
        """The fastest rate at which frames can be presented: the ceiling for a capture rate."""
        raise self._no()

    def dpi_awareness(self) -> dict:
        """{awareness, physical_px, set_by_this_server, warning?}: whether coordinates are physical pixels."""
        raise self._no()

    # ------------------------------------------------------------------ input

    def key_code(self, key: str) -> int:
        """Check a key name or character and return the system's code for it. Sends nothing."""
        raise self._no()

    def post_key(self, window: int, key: str, hold_ms: int = 30) -> None:
        """Send a key press to the window without moving the focus."""
        raise self._no()

    # ------------------------------------------------------------------ capture

    def capture_backends(self) -> list[dict]:
        """The ways a window can be captured here, best first: [{backend, name, available, reason?,
        install?, lost: [..]}]. The first available one is used unless a setting names another."""
        raise self._no()

    def capture_backend(self) -> dict:
        """The backend a capture would use now: one entry of ``capture_backends``. Raises
        MissingDependency, naming what to install, when none is available."""
        raise self._no()

    def open_capture(self, window: int, on_frame: Callable, on_closed: Callable | None = None,
                     fps: float | None = None) -> CaptureSession:
        """Start capturing a window. ``on_frame(frame, time_100ns)`` is called on a capture thread for
        every frame; ``on_closed()`` when the window goes away. ``fps`` is a hint for backends that
        sample at a fixed rate. Raises MissingDependency when no backend is available. (The router also
        takes ``exact=True``, which asks a headless page for lossless frames; an OS backend's are.)"""
        raise self._no()

    def clock_100ns(self) -> int:
        """Now, on the clock that frame times use."""
        raise self._no()

    # ------------------------------------------------------------------ accessibility

    def elements(self, window: int, limit: int = 400, spec: dict | None = None) -> list:
        """Controls of a desktop app from its accessibility tree: [{name, control_type, automation_id,
        class, screen_rect}], with ``truncated`` and ``total`` on the list. Read only."""
        raise self._no()

    def find_elements(self, window: int, spec: dict) -> list:
        """``elements`` filtered by spec, exact name matches first."""
        raise self._no()

    # ------------------------------------------------------------------ processes and launching

    def pid_alive(self, pid: int) -> bool:
        """Whether a process is running. The clip store needs it on every system (to tell whose folder a
        half-made recording is), so the base class answers the POSIX way."""
        try:
            os.kill(int(pid), 0)
            return True
        except PermissionError:
            return True
        except (OSError, ValueError, OverflowError):
            return False

    def process_tree(self, pid: int) -> set[int]:
        """pid and all its descendants."""
        raise self._no()

    def process_name(self, pid: int) -> str:
        """The program's file name ("chrome.exe"), or ""."""
        raise self._no()

    def process_started(self, pid: int) -> float | None:
        """When the process was created (epoch seconds), to tell it from a later one with the same id."""
        raise self._no()

    def kill(self, pid: int) -> None:
        raise self._no()

    def start_unfocused(self, cmd: list[str], cwd: str | None = None):
        """Start a program so that its window appears without taking the focus. Returns (process, how):
        a Popen-like object (pid, poll, wait, returncode) and a word for the way it was started."""
        raise self._no()

    def start_detached(self, cmd: list[str], cwd: str | None = None) -> bool:
        """Start a helper that outlives this process and the client's session (the clip reaper)."""
        raise self._no()

    def lock_focus(self, foreground: int | None) -> bool:
        """Ask the system to refuse focus changes by programs until ``unlock_focus``."""
        raise self._no()

    def unlock_focus(self) -> None:
        raise self._no()

    def give_focus_back(self, window: int, fast: bool = False) -> bool:
        """Make ``window`` the foreground window again after a launched program took the focus."""
        raise self._no()

    def browser_candidates(self) -> list[dict]:
        """Installed Chromium-family browsers, as [{name, path, source}] in order of preference, from
        wherever the system records them. PATH and the user's setting are looked at by the caller."""
        raise self._no()

    def app_package(self) -> dict | None:
        """Whether the server runs inside an application package that redirects its files: on Windows an
        MSIX / AppX packaged app (and whatever it starts) has its writes under the per-user AppData folders
        sent to the package's own folder, so the usual data folder is not where it says it is. Returns
        {"name": the package's name or None, "found_by": how it was told, "app_data": where those writes
        really go}, or None when nothing is redirected, which is the answer of a system without such
        packages. ``config.default_data_dir`` then picks a
        folder that is one real place for every process; status.folders reports it."""
        return None

    # ------------------------------------------------------------------ what works here

    def features(self) -> dict:
        """The recommended pieces this backend can use: {key: {available, reason?, install?, ...}}."""
        return {"platform": {"available": False, "reason": NOT_SUPPORTED.format(system=sys.platform)}}
