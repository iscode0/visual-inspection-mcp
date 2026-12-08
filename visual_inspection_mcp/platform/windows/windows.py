"""Windows, monitors, keys and focus through the Win32 API (ctypes).

Nothing here changes a window unless a caller asks for it by name (``restore_no_focus``,
``park_offscreen``, ``unpark``, ``move_window``, ``post_key``, ``give_focus_back``).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import time

from ...chromium import OCCLUDED_ENOUGH, THROTTLE_FLAGS, UNTHROTTLED
from ...errors import ClipError, TargetError
from . import display, process

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")


def _set_dpi_awareness() -> bool:
    """Ask for per-monitor-v2 DPI awareness: physical pixels everywhere, so rects match what the capture
    APIs deliver. False when Windows refused, which it does when the host process had already chosen an
    awareness (dpi_awareness() then says which one is in force)."""
    try:
        fn = user32.SetProcessDpiAwarenessContext
        fn.argtypes, fn.restype = [ctypes.c_void_p], wt.BOOL
        return bool(fn(ctypes.c_void_p(-4)))
    except Exception:  # pragma: no cover - Windows older than 10 1703
        return False


DPI_SET_HERE = _set_dpi_awareness()
_DPI_NAMES = {0: "unaware", 1: "system", 2: "per_monitor"}


def dpi_awareness() -> dict:
    """The DPI awareness actually in force (read back, not assumed), for status and list_windows.

    {"awareness": "per_monitor_v2" | "per_monitor" | "system" | "unaware" | "unknown", "physical_px": bool,
    "set_by_this_server": bool, "warning"?}. Only the per-monitor kinds give physical pixels on every
    monitor; under the others Windows scales the coordinates it reports, so window rectangles, screen
    positions and click points can be wrong on a scaled monitor.
    """
    name = "unknown"
    try:
        get = user32.GetThreadDpiAwarenessContext
        get.restype = ctypes.c_void_p
        ctx = get()
        user32.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        name = _DPI_NAMES.get(int(user32.GetAwarenessFromDpiAwarenessContext(ctypes.c_void_p(ctx))), "unknown")
        user32.AreDpiAwarenessContextsEqual.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        if name == "per_monitor" and user32.AreDpiAwarenessContextsEqual(ctypes.c_void_p(ctx), ctypes.c_void_p(-4)):
            name = "per_monitor_v2"
    except Exception:  # pragma: no cover - old Windows
        pass
    out = {"awareness": name, "physical_px": name.startswith("per_monitor"), "set_by_this_server": DPI_SET_HERE}
    if not out["physical_px"]:
        out["warning"] = (f"this process is DPI {name}, not per-monitor aware (the host process chose that before the "
                          "server could): on a monitor scaled above 100% Windows reports scaled coordinates, so "
                          "window rectangles, screen positions and click points may be wrong there")
    return out



def _restore_environment() -> None:
    """Put back standard Windows variables that an MCP client's minimal environment leaves out.

    MCP stdio clients start servers with a short allow-list of variables, without ProgramData. The
    NVIDIA user-mode driver builds its log folder from %ProgramData%; with the variable missing the
    path turns relative and an empty "NVIDIA Corporation\\umdlogs" folder appears in the working
    directory as soon as a capture creates a Direct3D device (reproduced, and gone with this fix).
    """
    buf = ctypes.create_unicode_buffer(260)
    for name, csidl in (("ProgramData", 0x23), ("ALLUSERSPROFILE", 0x23)):
        if not os.environ.get(name):
            try:
                if ctypes.WinDLL("shell32").SHGetFolderPathW(None, csidl, None, 0, buf) == 0 and buf.value:
                    os.environ[name] = buf.value
            except Exception:  # pragma: no cover
                pass
    root = os.environ.get("SystemRoot") or os.environ.get("windir")
    if root:
        os.environ.setdefault("windir", root)
        os.environ.setdefault("SystemRoot", root)
    if os.environ.get("TEMP"):
        os.environ.setdefault("TMP", os.environ["TEMP"])


_restore_environment()

WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
user32.EnumWindows.argtypes = [WNDENUMPROC, wt.LPARAM]
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.IsWindowVisible.argtypes = [wt.HWND]
user32.IsIconic.argtypes = [wt.HWND]
user32.IsWindow.argtypes = [wt.HWND]
user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
user32.GetForegroundWindow.restype = wt.HWND
user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, wt.UINT]
user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.PostMessageW.restype = wt.BOOL
user32.SetWindowPos.restype = wt.BOOL
user32.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
user32.MapVirtualKeyW.restype = wt.UINT
user32.VkKeyScanW.argtypes = [wt.WCHAR]
user32.VkKeyScanW.restype = ctypes.c_short
user32.GetLayeredWindowAttributes.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD), ctypes.POINTER(ctypes.c_ubyte),
                                              ctypes.POINTER(wt.DWORD)]
user32.GetLayeredWindowAttributes.restype = wt.BOOL
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.MonitorFromWindow.argtypes = [wt.HWND, wt.DWORD]
user32.MonitorFromWindow.restype = wt.HANDLE
dwmapi.DwmGetWindowAttribute.argtypes = [wt.HWND, wt.DWORD, ctypes.c_void_p, wt.DWORD]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.GetCurrentThreadId.restype = wt.DWORD
user32.SetForegroundWindow.argtypes = [wt.HWND]
user32.LockSetForegroundWindow.argtypes = [wt.UINT]
user32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
user32.BringWindowToTop.argtypes = [wt.HWND]
user32.SwitchToThisWindow.argtypes = [wt.HWND, wt.BOOL]
kernel32.QueryPerformanceCounter.argtypes = [ctypes.POINTER(ctypes.c_int64)]
kernel32.QueryPerformanceFrequency.argtypes = [ctypes.POINTER(ctypes.c_int64)]

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x20
WS_EX_LAYERED = 0x80000
WS_EX_TOOLWINDOW = 0x80
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
SW_SHOWNOACTIVATE = 4
SWP_NOSIZE, SWP_NOZORDER, SWP_NOACTIVATE = 0x1, 0x4, 0x10
WM_KEYDOWN, WM_KEYUP = 0x100, 0x101

_qpf = ctypes.c_int64()
kernel32.QueryPerformanceFrequency(ctypes.byref(_qpf))
QPC_FREQ = _qpf.value


def qpc_100ns() -> int:
    """QueryPerformanceCounter in 100 ns units (the unit WGC frame times use)."""
    v = ctypes.c_int64()
    kernel32.QueryPerformanceCounter(ctypes.byref(v))
    return v.value * 10_000_000 // QPC_FREQ


def _text(fn, hwnd) -> str:
    buf = ctypes.create_unicode_buffer(512)
    fn(hwnd, buf, 512)
    return buf.value


class _TOKEN_ELEVATION(ctypes.Structure):
    _fields_ = [("TokenIsElevated", wt.DWORD)]


def _process_elevated(pid: int | None) -> bool | None:
    """True / False when the process (None: this one) runs elevated; None when Windows will not say, which
    for another user's or a protected process means "more rights than this server"."""
    try:
        adv = ctypes.WinDLL("advapi32", use_last_error=True)
        adv.OpenProcessToken.argtypes = [wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE)]
        adv.GetTokenInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD)]
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        h = kernel32.GetCurrentProcess() if pid is None else kernel32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return None
        try:
            tok = wt.HANDLE()
            if not adv.OpenProcessToken(h, 0x0008, ctypes.byref(tok)):      # TOKEN_QUERY
                return None
            try:
                te, n = _TOKEN_ELEVATION(), wt.DWORD()
                if not adv.GetTokenInformation(tok, 20, ctypes.byref(te), ctypes.sizeof(te), ctypes.byref(n)):
                    return None
                return bool(te.TokenIsElevated)
            finally:
                kernel32.CloseHandle(tok)
        finally:
            if pid is not None:
                kernel32.CloseHandle(h)
    except Exception:  # pragma: no cover
        return None


_SELF_ELEVATED: list = []


def out_of_reach(hwnd) -> bool:
    """The window belongs to a process with more rights than this server (it runs elevated, "as
    administrator", and the server does not). Windows then drops key presses posted to it and refuses to
    move, resize or restore it, mostly without an error. Capturing it still works."""
    if not _SELF_ELEVATED:
        _SELF_ELEVATED.append(_process_elevated(None))
    if _SELF_ELEVATED[0]:
        return False
    pid = window_pid(hwnd)
    if not pid or pid == os.getpid():
        return False
    return _process_elevated(pid) is not False


ELEVATED_NOTE = ("the window belongs to an elevated process (run as administrator) and this server is not "
                 "elevated, so Windows does not let it {what}. Capturing still works; to act on the window, "
                 "start the app without elevation or run the MCP server elevated")


def _refused(hwnd, what: str, error: int = 0) -> ClipError:
    """The error for a window call that Windows refused: says when elevation is the reason."""
    if not user32.IsWindow(hwnd):
        return ClipError(f"cannot {what}: the window has closed")
    if error == 5 or out_of_reach(hwnd):
        return ClipError("cannot " + what + ": " + ELEVATED_NOTE.format(what=what))
    return ClipError(f"Windows refused to {what}" + (f" (error {error})" if error else ""))


def window_pid(hwnd) -> int:
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def _cloaked(hwnd) -> bool:
    v = wt.DWORD(0)
    dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(v), 4)
    return bool(v.value)


def frame_rect(hwnd) -> tuple[int, int, int, int]:
    """Visible window bounds (x, y, w, h) in screen pixels, without the invisible resize border."""
    r = wt.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)) != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right - r.left, r.bottom - r.top


class _WINDOWPLACEMENT(ctypes.Structure):
    _fields_ = [("length", wt.UINT), ("flags", wt.UINT), ("showCmd", wt.UINT), ("ptMinPosition", wt.POINT),
                ("ptMaxPosition", wt.POINT), ("rcNormalPosition", wt.RECT)]


user32.GetWindowPlacement.argtypes = [wt.HWND, ctypes.POINTER(_WINDOWPLACEMENT)]
CONSOLE_CLASSES = {"ConsoleWindowClass", "PseudoConsoleWindow"}       # the console host's window, not the program's


def restored_size(hwnd) -> tuple[int, int]:
    """(w, h) of the window when it is not minimized. A minimized window's frame is only its title bar
    (about 160 x 28 px, parked at -32000), which says nothing about the window it will be restored to."""
    if user32.IsIconic(hwnd):
        p = _WINDOWPLACEMENT()
        p.length = ctypes.sizeof(p)
        if user32.GetWindowPlacement(hwnd, ctypes.byref(p)):
            r = p.rcNormalPosition
            return r.right - r.left, r.bottom - r.top
    return tuple(frame_rect(hwnd)[2:])


def client_rect_in_frame(hwnd) -> list[float]:
    """Client area as [x, y, w, h] fractions of the visible window frame."""
    fx, fy, fw, fh = frame_rect(hwnd)
    cr = wt.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(cr))
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    if fw <= 0 or fh <= 0:
        return [0.0, 0.0, 1.0, 1.0]
    return [round((pt.x - fx) / fw, 5), round((pt.y - fy) / fh, 5),
            round(cr.right / fw, 5), round(cr.bottom / fh, 5)]


def _enum_handles() -> list[int]:
    out: list[int] = []

    def cb(hwnd, _):
        out.append(hwnd)
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    return out  # top of the z-order first


def _is_candidate(hwnd) -> bool:
    if not user32.IsWindowVisible(hwnd) or _cloaked(hwnd):
        return False
    return bool(_text(user32.GetWindowTextW, hwnd))


def covers(hwnd) -> bool:
    """Whether a window in front hides what is under it. Click-through windows and layered windows that
    are not fully opaque do not: overlays of GPU tools, screen annotators and the like span the whole
    screen, carry a title and show almost nothing. The rule is the one Chromium uses to decide that a
    window is covered: a layered window counts only when it has a plain alpha of 255 and no colour key."""
    ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    if ex & WS_EX_TRANSPARENT:
        return False
    if ex & WS_EX_LAYERED:
        key, alpha, flags = wt.DWORD(), ctypes.c_ubyte(), wt.DWORD()
        if not user32.GetLayeredWindowAttributes(hwnd, ctypes.byref(key), ctypes.byref(alpha), ctypes.byref(flags)):
            return False                                  # drawn with per-pixel alpha (UpdateLayeredWindow)
        if flags.value & 0x1 or (flags.value & 0x2 and alpha.value < 255):      # LWA_COLORKEY, LWA_ALPHA
            return False
    return True


def virtual_screen() -> tuple[int, int, int, int]:
    g = user32.GetSystemMetrics
    return g(76), g(77), g(78), g(79)


def occluded_fraction(hwnd, handles: list[int] | None = None) -> float:
    """Share of the window's frame covered by windows above it or lying off-screen (approximate, 48x48 grid)."""
    import numpy as np
    x, y, w, h = frame_rect(hwnd)
    if w <= 0 or h <= 0:
        return 1.0
    n = 48
    cx = (x + (np.arange(n) + 0.5) * w / n)[None, :]
    cy = (y + (np.arange(n) + 0.5) * h / n)[:, None]

    def inside(rx, ry, rw, rh):
        return (cx >= rx) & (cx < rx + rw) & (cy >= ry) & (cy < ry + rh)

    on_screen = np.zeros((n, n), bool)
    for m in monitor_rects():
        on_screen |= inside(*m)
    hidden = ~on_screen
    for other in handles or _enum_handles():
        if other == hwnd:
            break
        if not _is_candidate(other) or user32.IsIconic(other):
            continue
        if not covers(other):
            continue
        hidden |= inside(*frame_rect(other))
    return round(float(hidden.mean()), 3)


def offscreen_fraction(hwnd) -> float:
    """Share of the window's frame that lies outside every monitor."""
    import numpy as np
    x, y, w, h = frame_rect(hwnd)
    if w <= 0 or h <= 0:
        return 1.0
    n = 48
    cx = (x + (np.arange(n) + 0.5) * w / n)[None, :]
    cy = (y + (np.arange(n) + 0.5) * h / n)[:, None]
    on = np.zeros((n, n), bool)
    for rx, ry, rw, rh in monitor_rects():
        on |= (cx >= rx) & (cx < rx + rw) & (cy >= ry) & (cy < ry + rh)
    return round(float(1 - on.mean()), 3)


def monitor_rects() -> list[tuple[int, int, int, int]]:
    out = []

    def cb(_m, _dc, r, _l):
        out.append((r.contents.left, r.contents.top, r.contents.right - r.contents.left,
                    r.contents.bottom - r.contents.top))
        return True

    user32.EnumDisplayMonitors(None, None, _MONITORENUMPROC(cb), 0)
    return out


def window_state(hwnd) -> dict:
    """Cheap state sample used while recording."""
    if not user32.IsWindow(hwnd):
        return {"exists": False, "minimized": False, "occluded": 0.0}
    mini = bool(user32.IsIconic(hwnd))
    return {"exists": True, "minimized": mini,
            "occluded": 0.0 if mini else occluded_fraction(hwnd),
            "offscreen": 0.0 if mini else offscreen_fraction(hwnd)}


def describe(hwnd) -> dict:
    pid = window_pid(hwnd)
    mini = bool(user32.IsIconic(hwnd))
    x, y, w, h = frame_rect(hwnd)
    d = {
        "handle": int(hwnd),
        "title": _text(user32.GetWindowTextW, hwnd),
        "process": process.process_name(pid),
        "pid": pid,
        "class": _text(user32.GetClassNameW, hwnd),
        "minimized": mini,
        "foreground": user32.GetForegroundWindow() == hwnd,
        "rect": None if mini else [x, y, w, h],
        "client_rect_in_frame": None if mini else client_rect_in_frame(hwnd),
        "occluded_fraction": None if mini else occluded_fraction(hwnd),
        "offscreen_fraction": None if mini else offscreen_fraction(hwnd),
        "capturable_now": not mini,
        "display_refresh_hz": display_refresh_hz(hwnd),
    }
    if out_of_reach(hwnd):
        d["elevated"] = True
        d["elevated_note"] = ELEVATED_NOTE.format(what="send it keys, move, resize or restore it")
    if mini:
        d["note"] = ("Minimized: Windows does not render it, so it cannot be captured. "
                     'Call list_windows with action "restore_no_focus" and this target first.')
    else:
        warn = throttle_warning(d["class"], d["occluded_fraction"], int(hwnd))
        if warn:
            d["note"] = warn
        if on_hdr_monitor(hwnd):
            d["hdr"] = True
            d["hdr_note"] = display.HDR_NOTE
    return d




def is_chromium(window_class: str) -> bool:
    """Chromium-based window (Chrome, other Chromium browsers, Electron, WebView2 hosts)."""
    return (window_class or "").startswith("Chrome_WidgetWin")


def throttle_warning(window_class: str, occluded: float | None, hwnd: int | None = None) -> str | None:
    """Text to show when a covered Chromium window is likely slowing its own timers and rendering."""
    if not is_chromium(window_class) or occluded is None or occluded < OCCLUDED_ENOUGH:
        return None
    if hwnd in UNTHROTTLED:
        return None
    return (f"This is a Chromium window and it is {occluded * 100:.0f}% covered. Chromium treats a fully covered "
            "window as hidden: requestAnimationFrame stops and timers are throttled to about once a second "
            "(in one measurement a 700 ms timer took about 1000 ms, and frames arrived at 19 fps instead of 240), so "
            "the page itself runs slower than it would in view. The capture cannot see that from pixels. "
            "Uncover the window, or start the browser with " + " ".join(THROTTLE_FLAGS)
            + " (the launch tool does this).")


def list_windows(query: str | None = None) -> list[dict]:
    """Visible, titled, non-cloaked top-level windows; ``query`` filters by title or process substring."""
    out = []
    q = (query or "").lower()
    for hwnd in _enum_handles():
        if not _is_candidate(hwnd):
            continue
        if user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW:
            continue
        d = describe(hwnd)
        if q and q not in d["title"].lower() and q not in d["process"].lower():
            continue
        out.append(d)
    return out


def resolve_target(target: dict) -> int:
    """Resolve {"handle": int} | {"title": str} | {"process": str} (may combine title+process) to one HWND."""
    if not isinstance(target, dict) or not target:
        raise TargetError('target must be {"handle": int} or {"title": str} and/or {"process": str}')
    if target.get("handle"):
        hwnd = int(target["handle"])
        if not user32.IsWindow(hwnd):
            raise TargetError(f"no window with handle {hwnd}")
        return hwnd
    title = (target.get("title") or "").lower()
    proc = (target.get("process") or "").lower()
    if not title and not proc:
        raise TargetError("target needs handle, title or process")
    hits = [w for w in list_windows()
            if (not title or title in w["title"].lower())
            and (not proc or proc in w["process"].lower())]
    exact = [w for w in hits if title and w["title"].lower() == title]
    if len(exact) == 1:
        hits = exact
    if not hits:
        raise TargetError(f"no window matches {target}")
    if len(hits) > 1:
        raise TargetError(f"{len(hits)} windows match {target}; pass a handle", hits)
    return hits[0]["handle"]


_parked: dict[int, tuple[int, int, int]] = {}      # handle -> (x, y, pid of the window when it was parked)


def _forget_closed_parked() -> None:
    """Drop parked positions of windows that have gone, so a handle Windows gives to a new window is not
    'unparked' to where another window once stood."""
    for h in [h for h, (_x, _y, pid) in _parked.items() if not user32.IsWindow(h) or window_pid(h) != pid]:
        del _parked[h]


def _set_pos(hwnd, after, x: int, y: int, flags: int, what: str) -> None:
    ctypes.set_last_error(0)
    if not user32.SetWindowPos(hwnd, after, x, y, 0, 0, flags):
        raise _refused(hwnd, what, ctypes.get_last_error())


def restore_no_focus(hwnd) -> dict:
    user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)       # its return value is the old visibility, not success
    t_end = time.monotonic() + 0.5
    while user32.IsIconic(hwnd) and time.monotonic() < t_end:
        time.sleep(0.02)
    if user32.IsIconic(hwnd):
        raise _refused(hwnd, "restore the window")
    return describe(hwnd)


def park_offscreen(hwnd) -> dict:
    """Move the window just past the right edge of the virtual screen, without activating or resizing it."""
    if user32.IsIconic(hwnd):
        raise TargetError("window is minimized; restore_no_focus first")
    _forget_closed_parked()
    r = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    vx, vy, vw, vh = virtual_screen()
    _set_pos(hwnd, None, vx + vw + 64, vy + 64, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE, "move the window")
    _parked.setdefault(int(hwnd), (r.left, r.top, window_pid(hwnd)))
    d = describe(hwnd)
    d["parked_from"] = list(_parked[int(hwnd)][:2])
    d["warning"] = ("Windows throttles windows that are entirely off-screen (0-6 fps was measured instead of "
                    "the display rate). Prefer send_to_back, which keeps full-rate capture.")
    return d


def send_to_back(hwnd) -> dict:
    """Push the window to the bottom of the z-order without activating it (it stays rendered)."""
    _set_pos(hwnd, wt.HWND(1), 0, 0, SWP_NOSIZE | 0x2 | SWP_NOACTIVATE, "send the window to the back")
    return describe(hwnd)


def unpark(hwnd) -> dict:
    _forget_closed_parked()
    pos = _parked.get(int(hwnd))
    if pos is None:
        raise TargetError("window was not parked by this server")
    _set_pos(hwnd, None, pos[0], pos[1], SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE, "move the window")
    _parked.pop(int(hwnd), None)
    return describe(hwnd)


VK = {"space": 0x20, "enter": 0x0D, "tab": 0x09, "escape": 0x1B, "left": 0x25, "up": 0x26,
      "right": 0x27, "down": 0x28, "shift": 0x10, "ctrl": 0x11,
      **{f"f{i}": 0x6F + i for i in range(1, 13)}}
KEY_HELP = ('a key is a name ("space", "enter", "tab", "escape", "left", "up", "right", "down", "shift", "ctrl", '
            '"f1".."f12") or one character that the keyboard layout types with a single key and no modifier')


def key_code(key) -> int:
    """The virtual-key code for a key name or a single character. Sends nothing.

    A character is looked up in the active keyboard layout (VkKeyScanW), never taken from its character
    code: "." has code 0x2E, which as a virtual key is Delete. Characters that need Shift, AltGr or a
    dead key, or that the layout does not have, are refused, because a posted key press carries no
    modifier state and would arrive as another key.
    """
    if not isinstance(key, str) or not key:
        raise ClipError(f"unknown key {key!r}: {KEY_HELP}")
    name = key.strip().lower() if len(key) > 1 else key
    if name in VK:
        return VK[name]
    if len(key) != 1 or ord(key) > 0xFFFF:
        raise ClipError(f"unknown key {key!r}: {KEY_HELP}")
    ch = key.lower() if len(key.lower()) == 1 else key        # "A" means the A key, as before
    res = int(user32.VkKeyScanW(ch))
    vk, mods = res & 0xFF, (res >> 8) & 0xFF
    if res == -1 or vk == 0xFF:
        raise ClipError(f"the key {key!r} is not on the active keyboard layout, so it cannot be posted; {KEY_HELP}")
    if mods:
        need = "+".join(n for bit, n in ((1, "Shift"), (2, "Ctrl"), (4, "Alt")) if mods & bit) or "a modifier"
        raise ClipError(f"the character {key!r} needs {need} on the active keyboard layout; a posted key press "
                        f"carries no modifier, so it would arrive as another key. {KEY_HELP}")
    return vk


def post_key(hwnd, key: str, hold_ms: int = 30) -> None:
    """Post WM_KEYDOWN/WM_KEYUP to the window's message queue. Does not move focus.

    Works for apps that read keys from window messages; apps that poll raw input or
    GetAsyncKeyState (many games) will not see it. Raises ClipError for a key that cannot be posted
    (see key_code) and when Windows refuses the message (a closed window, an elevated process).
    """
    vk = key_code(key)
    if out_of_reach(hwnd):       # Windows drops a message posted to a higher-integrity window, often silently
        raise _refused(hwnd, "post a key to the window", 5)
    scan = user32.MapVirtualKeyW(vk, 0)
    for msg, lparam in ((WM_KEYDOWN, 1 | (scan << 16)), (WM_KEYUP, 1 | (scan << 16) | (0xC0 << 24))):
        ctypes.set_last_error(0)
        if not user32.PostMessageW(hwnd, msg, vk, lparam):
            raise _refused(hwnd, "post a key to the window", ctypes.get_last_error())
        if msg == WM_KEYDOWN:
            time.sleep(hold_ms / 1000)


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT),
                ("dwFlags", wt.DWORD), ("szDevice", wt.WCHAR * 32)]


class _DEVMODEW(ctypes.Structure):
    _fields_ = [("dmDeviceName", wt.WCHAR * 32), ("dmSpecVersion", wt.WORD),
                ("dmDriverVersion", wt.WORD), ("dmSize", wt.WORD), ("dmDriverExtra", wt.WORD),
                ("dmFields", wt.DWORD), ("pad", ctypes.c_byte * 16), ("dmColor", ctypes.c_short),
                ("dmDuplex", ctypes.c_short), ("dmYResolution", ctypes.c_short),
                ("dmTTOption", ctypes.c_short), ("dmCollate", ctypes.c_short),
                ("dmFormName", wt.WCHAR * 32), ("dmLogPixels", wt.WORD),
                ("dmBitsPerPel", wt.DWORD), ("dmPelsWidth", wt.DWORD),
                ("dmPelsHeight", wt.DWORD), ("dmDisplayFlags", wt.DWORD),
                ("dmDisplayFrequency", wt.DWORD), ("tail", ctypes.c_byte * 32)]


user32.GetMonitorInfoW.argtypes = [wt.HANDLE, ctypes.c_void_p]
user32.EnumDisplaySettingsW.argtypes = [wt.LPCWSTR, wt.DWORD, ctypes.c_void_p]
_MONITORENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HANDLE, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM)
user32.EnumDisplayMonitors.argtypes = [wt.HDC, ctypes.c_void_p, _MONITORENUMPROC, wt.LPARAM]


def _monitor_info(hmon, hdr: dict | None = None) -> dict | None:
    mi = _MONITORINFOEXW()
    mi.cbSize = ctypes.sizeof(mi)
    if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
        return None
    dm = _DEVMODEW()
    dm.dmSize = ctypes.sizeof(dm)
    hz = 0
    if user32.EnumDisplaySettingsW(mi.szDevice, 0xFFFFFFFF, ctypes.byref(dm)) and dm.dmDisplayFrequency > 1:
        hz = int(dm.dmDisplayFrequency)
    dpi = 96
    try:
        dx, dy = wt.UINT(), wt.UINT()
        if ctypes.WinDLL("shcore").GetDpiForMonitor(wt.HANDLE(hmon), 0, ctypes.byref(dx), ctypes.byref(dy)) == 0:
            dpi = int(dx.value)
    except Exception:  # pragma: no cover - Windows older than 8.1
        pass
    r, w = mi.rcMonitor, mi.rcWork
    return {"handle": int(hmon), "device": mi.szDevice, "primary": bool(mi.dwFlags & 1),
            "rect": [r.left, r.top, r.right - r.left, r.bottom - r.top],
            "work_rect": [w.left, w.top, w.right - w.left, w.bottom - w.top],
            "refresh_hz": hz or None, "dpi": dpi, "scale": round(dpi / 96, 2),
            "hdr": (hdr if hdr is not None else display.hdr_by_device()).get(mi.szDevice)}


def monitors() -> list[dict]:
    """Every monitor: device, rect and work_rect [x, y, w, h] in physical px, refresh_hz, dpi, scale, and
    hdr (True when the output is in HDR mode, None when Windows does not say)."""
    handles: list[int] = []

    def cb(m, _dc, _r, _l):
        handles.append(m)
        return True

    user32.EnumDisplayMonitors(None, None, _MONITORENUMPROC(cb), 0)
    hdr = display.hdr_by_device()
    out = [m for m in (_monitor_info(h, hdr) for h in handles) if m]
    out.sort(key=lambda m: (not m["primary"], m["rect"][0], m["rect"][1]))
    for i, m in enumerate(out):
        m["index"] = i
    return out


def display_refresh_hz(hwnd=None) -> int:
    """Refresh rate of the monitor showing the window (primary monitor if hwnd is None).

    This is NOT the fastest rate a window can redraw at: see compositor_hz().
    """
    hmon = user32.MonitorFromWindow(hwnd, 2) if hwnd else None
    if hmon:
        m = _monitor_info(hmon)
        if m and m["refresh_hz"]:
            return m["refresh_hz"]
    for m in monitors():
        if m["primary"] and m["refresh_hz"]:
            return m["refresh_hz"]
    return 60


def compositor_hz() -> int:
    """The fastest refresh rate among all monitors.

    The desktop compositor runs at the fastest display's rate, and apps can redraw (and Windows
    Graphics Capture delivers frames) at that rate even for a window that sits on a slower monitor.
    Measured: Chrome on a 60 Hz monitor next to a 240 Hz one rendered 240 frames per second and WGC
    delivered 238. So this, not the window's own monitor, is the ceiling for a capture rate.
    """
    return max([m["refresh_hz"] or 0 for m in monitors()] + [0]) or 60


user32.EnumChildWindows.argtypes = [wt.HWND, WNDENUMPROC, wt.LPARAM]


CHROME_VIEW = "Chrome_RenderWidgetHostHWND"


def content_screen_rect(hwnd) -> tuple[int, int, int, int] | None:
    """The web page area of a Chromium window, or None for any other window."""
    return child_screen_rect(hwnd, CHROME_VIEW) if is_chromium(window_class(hwnd)) else None


def child_screen_rect(hwnd, class_name: str) -> tuple[int, int, int, int] | None:
    """Screen rectangle (x, y, w, h) of the largest visible child window of that class, or None.

    A Chromium window has one child of class Chrome_RenderWidgetHostHWND that covers exactly the web
    page (the viewport), which is how page coordinates are placed in the captured window image.
    """
    best = None

    def cb(child, _):
        nonlocal best
        if user32.IsWindowVisible(child) and _text(user32.GetClassNameW, child) == class_name:
            r = wt.RECT()
            user32.GetWindowRect(child, ctypes.byref(r))
            w, h = r.right - r.left, r.bottom - r.top
            if w > 0 and h > 0 and (best is None or w * h > best[2] * best[3]):
                best = (r.left, r.top, w, h)
        return True

    user32.EnumChildWindows(hwnd, WNDENUMPROC(cb), 0)
    return best


def client_screen_rect(hwnd) -> tuple[int, int, int, int]:
    cr = wt.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(cr))
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, cr.right, cr.bottom


def monitor_of(hwnd) -> dict | None:
    """The monitor that shows most of the window."""
    hmon = user32.MonitorFromWindow(hwnd, 2)
    return _monitor_info(hmon) if hmon else None


def on_hdr_monitor(hwnd) -> bool:
    m = monitor_of(hwnd)
    return bool(m and m.get("hdr"))


# --------------------------------------------------------------------------- windows of other programs

SHELL_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
WM_CLOSE = 0x0010
user32.GetWindow.argtypes = [wt.HWND, wt.UINT]
user32.GetWindow.restype = wt.HWND


def window_title(hwnd) -> str:
    return _text(user32.GetWindowTextW, hwnd)


def window_class(hwnd) -> str:
    return _text(user32.GetClassNameW, hwnd)


def new_windows(before: set[int]) -> list[int]:
    """Visible application windows that were not there ``before`` (tool windows and cloaked ones left out)."""
    return [h for h in _enum_handles()
            if h not in before and user32.IsWindowVisible(h) and not _cloaked(h)
            and not user32.GetWindowLongW(h, GWL_EXSTYLE) & WS_EX_TOOLWINDOW]


def covering_windows() -> list[int]:
    """Visible, un-cloaked, not minimized top-level windows that actually cover screen space, top first."""
    out = []
    for h in _enum_handles():
        if not user32.IsWindowVisible(h) or _cloaked(h) or user32.IsIconic(h):
            continue
        if user32.GetWindowLongW(h, GWL_EXSTYLE) & WS_EX_TRANSPARENT:
            continue
        if window_class(h) in SHELL_CLASSES:
            continue
        out.append(h)
    return out


def close_windows_of(pids: set[int]) -> int:
    """Ask every visible window of these processes to close (WM_CLOSE). Returns how many were asked."""
    asked = 0
    for h in _enum_handles():
        if pids and window_pid(h) in pids and user32.IsWindowVisible(h):
            user32.PostMessageW(h, WM_CLOSE, 0, 0)
            asked += 1
    return asked


def move_window(hwnd: int, rect, behind: int | None = None) -> bool:
    """Put the window's visible frame at rect (x, y, w, h) without activating it; with ``behind`` it also
    goes directly under that window in the z-order. False when Windows refused (the window has closed, or
    it belongs to an elevated process: out_of_reach says which)."""
    x, y, w, h = rect
    r = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    fx, fy, fw, fh = frame_rect(hwnd)
    # SetWindowPos speaks in window rectangles, which include the invisible resize border
    left, top = fx - r.left, fy - r.top
    right, bottom = r.right - (fx + fw), r.bottom - (fy + fh)
    flags = SWP_NOACTIVATE | (0 if behind else SWP_NOZORDER)
    return bool(user32.SetWindowPos(hwnd, wt.HWND(behind) if behind else None, x - left, y - top, w + left + right,
                                    h + top + bottom, flags))


def show_no_focus(hwnd) -> None:
    user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)


# --------------------------------------------------------------------------- keeping the user's focus

def _is_foreground(hwnd: int, wait_s: float = 0.25) -> bool:
    t_end = time.monotonic() + wait_s
    while True:
        if user32.GetForegroundWindow() == hwnd:
            return True
        if time.monotonic() >= t_end:
            return False
        time.sleep(0.02)


def give_focus_back(to_hwnd: int, fast: bool = False) -> bool:
    """Make ``to_hwnd`` the foreground window again after something else took the focus.

    Windows only lets the foreground process hand the focus on. Three ways are tried in turn: a plain
    request; the same with this thread attached to the input queues of the thread that holds the
    foreground and of the target window's thread; and SwitchToThisWindow, which the shell itself uses.
    """
    if not to_hwnd or not user32.IsWindow(to_hwnd):
        return False
    if user32.GetForegroundWindow() == to_hwnd:
        return True
    if not fast:
        user32.SetForegroundWindow(to_hwnd)
        if _is_foreground(to_hwnd, 0.1):
            return True
    me = kernel32.GetCurrentThreadId()
    cur = user32.GetForegroundWindow()
    threads = {user32.GetWindowThreadProcessId(h, None) for h in (cur, to_hwnd) if h} - {0, me}
    attached = [t for t in threads if user32.AttachThreadInput(me, t, True)]
    try:
        user32.BringWindowToTop(to_hwnd)
        user32.SetForegroundWindow(to_hwnd)
    finally:
        for t in attached:
            user32.AttachThreadInput(me, t, False)
    if _is_foreground(to_hwnd):
        return True
    user32.SwitchToThisWindow(to_hwnd, True)
    return _is_foreground(to_hwnd)


def lock_focus(fg: int | None) -> bool:
    """Ask Windows to refuse focus changes by programs until the lock is released.

    Only a process with a claim on the foreground may take the lock. When the plain call is refused,
    this thread is attached to the input queue of the foreground window's thread for the call, which
    gives it that claim.
    """
    if user32.LockSetForegroundWindow(1):
        return True
    me = kernel32.GetCurrentThreadId()
    other = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    if not other or other == me or not user32.AttachThreadInput(me, other, True):
        return False
    try:
        return bool(user32.LockSetForegroundWindow(1))
    finally:
        user32.AttachThreadInput(me, other, False)


def unlock_focus() -> None:
    user32.LockSetForegroundWindow(2)
