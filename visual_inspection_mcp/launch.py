"""Open a window to inspect, politely: no focus steal, out of the user's way, and cleaned up afterwards.

A URL or file opens in a Chromium-family browser (see browsers.py for how one is found) with a throwaway
profile and the flags that stop Chromium from slowing a covered window. A program is started as given.
The new window is placed on a monitor the user is not working on when there is one, otherwise behind the
foreground window; it is never activated and never left minimized (a minimized window cannot be captured).

What a launch started is closed by ``close``, by the server's shutdown, or, when the server was killed,
by the next server that starts (``sweep_leftovers``).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import browsers, config, policy, validate
from .chromium import DEVTOOLS_FLAGS, THROTTLE_FLAGS, UNTHROTTLED
from .clips import ClipError
from .errors import UsageError
from .ffmpeg import NO_WINDOW
from .platform import plat
from .platform.headless import DEFAULT_VIEWPORT, no_sandbox_needed, small_shm

PROFILES = config.profiles_dir()       # throwaway browser profiles, one folder for each launch
LAUNCHES = config.launches_dir()       # one small record for each program started, until it is closed
DEFAULT_SIZE = (1100, 820)             # physical pixels of the visible window frame
MARGIN = 8
OFFSCREEN = (-30000, -30000)       # where a browser window is first created, so its first paint is not seen
MAX_TIMEOUT_S = 120.0                  # longest wait for a launched program's window
HANDOVER_WAIT_S = 3.0                  # after the program exited cleanly with no window of its own
SETTLE_S = 1.0                         # how long a new window is watched for taking the focus late
KEEP_LEFTOVERS_ENV = config.name("KEEP_LEFTOVERS")
HEADLESS_ENV = config.name("HEADLESS")
HEADLESS_MODES = ("auto", "always", "never")


# --------------------------------------------------------------------------- free desktop space

def free_rectangles(skip: set[int] | None = None) -> list[dict]:
    """For every monitor, the largest rectangles of its work area that no visible window covers.

    Returns [{"monitor": index, "rect": [x, y, w, h], "area": px}] sorted by area, largest first.
    Coordinates are physical pixels of the virtual desktop.
    """
    rects = []
    for h in plat.covering_windows():
        if skip and h in skip:
            continue
        x, y, w, hh = plat.frame_rect(h)
        if w > 0 and hh > 0:
            rects.append((x, y, x + w, y + hh))
    out = []
    for m in plat.monitors():
        mx, my, mw, mh = m["work_rect"]
        clipped = [(max(mx, a), max(my, b), min(mx + mw, c), min(my + mh, d)) for a, b, c, d in rects]
        clipped = [r for r in clipped if r[2] > r[0] and r[3] > r[1]]
        xs = sorted({mx, mx + mw, *[v for r in clipped for v in (r[0], r[2])]})
        ys = sorted({my, my + mh, *[v for r in clipped for v in (r[1], r[3])]})
        nx, ny = len(xs) - 1, len(ys) - 1
        free = [[True] * nx for _ in range(ny)]
        for a, b, c, d in clipped:
            for j in range(ny):
                if ys[j] >= b and ys[j + 1] <= d:
                    for i in range(nx):
                        if xs[i] >= a and xs[i + 1] <= c:
                            free[j][i] = False
        found = set()
        for j0 in range(ny):
            cols = [True] * nx
            for j1 in range(j0, ny):
                cols = [c and f for c, f in zip(cols, free[j1])]
                if not any(cols):
                    break
                i = 0
                while i < nx:
                    if cols[i]:
                        k = i
                        while k + 1 < nx and cols[k + 1]:
                            k += 1
                        found.add((xs[i], ys[j0], xs[k + 1] - xs[i], ys[j1 + 1] - ys[j0]))
                        i = k + 1
                    else:
                        i += 1
        # keep only rectangles that are not inside a larger one
        best = sorted(found, key=lambda r: -r[2] * r[3])
        kept: list[tuple] = []
        for r in best:
            if not any(r[0] >= q[0] and r[1] >= q[1] and r[0] + r[2] <= q[0] + q[2] and r[1] + r[3] <= q[1] + q[3]
                       for q in kept):
                kept.append(r)
        out += [{"monitor": m["index"], "rect": list(r), "area": r[2] * r[3]} for r in kept[:6]]
    return sorted(out, key=lambda r: -r["area"])


def _fit(free: list[dict], size: tuple[int, int]) -> dict | None:
    w, h = size
    for f in free:                                    # largest first
        if f["rect"][2] >= w + 2 * MARGIN and f["rect"][3] >= h + 2 * MARGIN:
            return f
    return None


def check_placement(placement) -> None:
    """Refuse a placement that has the wrong form, without looking at the monitors (a headless launch has
    none to look at, and a wrong value must not be ignored silently there)."""
    if placement in (None, ""):
        return
    if isinstance(placement, (list, tuple)) or (isinstance(placement, str) and placement.count(",") == 3):
        parts = placement.split(",") if isinstance(placement, str) else list(placement)
        if len(parts) != 4:
            raise UsageError.about("launch", f'placement "x,y,w,h" needs four numbers, not {placement!r}')
        for name, v, lo, hi in zip(("x", "y", "width", "height"), parts,
                                   (-100000, -100000, 120, 120), (100000, 100000, 32768, 32768)):
            try:
                v = float(v) if isinstance(v, str) else v
            except ValueError:
                raise UsageError.about("launch", f'placement "x,y,w,h" needs four numbers, not {placement!r}') from None
            validate.number(v, f"placement {name}", lo, hi)
        return
    p = str(placement).lower()
    if p.startswith("monitor:"):
        if not p.split(":", 1)[1].isdigit():
            raise UsageError.about("launch", f"placement {placement!r}: monitor:N takes a monitor index")
        return
    if p not in ("auto", "free_space", "background"):
        raise UsageError.about("launch", 'placement must be "auto", "background", "free_space", "monitor:N" or "x,y,w,h"')


def choose_placement(placement, size: tuple[int, int]) -> dict:
    """Decide where the new window goes. Returns {"mode": other_monitor | background | free_space | monitor | explicit,
    "rect": [x, y, w, h], "behind_foreground": bool, "why": str}."""
    mons = plat.monitors()
    if not mons:
        raise ClipError("the system reports no monitor, so there is nowhere to place a window")
    w, h = int(size[0]), int(size[1])
    if isinstance(placement, (list, tuple)) or (isinstance(placement, str) and placement.count(",") == 3):
        parts = placement.split(",") if isinstance(placement, str) else list(placement)
        try:
            parts = [float(t) if isinstance(t, str) else t for t in parts]
        except ValueError:
            raise UsageError.about("launch", f'placement "x,y,w,h" needs four numbers, not {placement!r}') from None
        if len(parts) != 4:
            raise UsageError.about("launch", f'placement "x,y,w,h" needs four numbers, not {placement!r}')
        v = [int(validate.number(parts[0], "placement x", -100000, 100000)),
             int(validate.number(parts[1], "placement y", -100000, 100000)),
             int(validate.number(parts[2], "placement width", 120, 32768)),
             int(validate.number(parts[3], "placement height", 120, 32768))]
        return {"mode": "explicit", "rect": v, "behind_foreground": True, "why": "rectangle given by the caller"}
    p = str(placement or "auto").lower()
    if p.startswith("monitor:"):
        try:
            m = mons[int(p.split(":", 1)[1])]
        except (ValueError, IndexError):
            raise ClipError(f"no monitor {p!r}; monitors: {[mm['index'] for mm in mons]}") from None
        return {"mode": "monitor", "rect": _centred(m, w, h), "behind_foreground": True,
                "why": f"centred on monitor {m['index']}"}
    if p not in ("auto", "free_space", "background"):
        raise UsageError.about("launch", 'placement must be "auto", "background", "free_space", "monitor:N" or "x,y,w,h"')
    fg = plat.foreground_window()
    fg_mon = None
    if fg:
        fx, fy, fw, fh = plat.frame_rect(fg)
        cx, cy = fx + fw // 2, fy + fh // 2
        fg_mon = next((mm for mm in mons if mm["rect"][0] <= cx < mm["rect"][0] + mm["rect"][2]
                       and mm["rect"][1] <= cy < mm["rect"][1] + mm["rect"][3]), None)
    fg_mon = fg_mon or next((mm for mm in mons if mm["primary"]), mons[0])
    if p == "auto":
        # first choice: a monitor the user is not working on; there, free space if the window fits in some
        others = [mm for mm in mons if mm["index"] != fg_mon["index"]]
        if others:
            free = [f for f in free_rectangles() if f["monitor"] != fg_mon["index"]]
            f = _fit(free, (w, h))
            if f is not None:
                fx, fy, fw, fh = f["rect"]
                return {"mode": "other_monitor", "rect": [fx + (fw - w) // 2, fy + (fh - h) // 2, w, h],
                        "behind_foreground": False,
                        "why": f"monitor {f['monitor']}, away from the foreground window's monitor {fg_mon['index']}, "
                               f"in free space of {fw}x{fh} px"}
            m = max(others, key=lambda mm: mm["work_rect"][2] * mm["work_rect"][3])
            return {"mode": "other_monitor", "rect": _centred(m, w, h), "behind_foreground": False,
                    "why": f"monitor {m['index']}, away from the foreground window's monitor {fg_mon['index']} "
                           "(no free space there fits, so it may cover windows on that monitor)"}
    if p == "free_space":
        free = free_rectangles()
        f = _fit(free, (w, h))
        if f is None:
            biggest = free[0]["rect"][2:] if free else [0, 0]
            raise ClipError(f"no free desktop space fits {w}x{h} px (largest free rectangle: {biggest[0]}x{biggest[1]}); "
                            "ask for a smaller size, or use placement 'auto' or 'background'")
        fx, fy, fw, fh = f["rect"]
        return {"mode": "free_space", "rect": [fx + (fw - w) // 2, fy + (fh - h) // 2, w, h], "behind_foreground": True,
                "why": f"free space of {fw}x{fh} px on monitor {f['monitor']}, covered by no window"}
    return {"mode": "background", "rect": _centred(fg_mon, w, h), "behind_foreground": True,
            "why": ("there is only one monitor" if p == "auto" else "asked for")
                   + f"; placed beneath the foreground window on monitor {fg_mon['index']}"}


def _centred(m: dict, w: int, h: int) -> list[int]:
    mx, my, mw, mh = m["work_rect"]
    # the margin is given up on a work area too small for it, so a size is never zero or negative
    w = max(1, min(w, mw - 2 * MARGIN if mw > 4 * MARGIN else mw))
    h = max(1, min(h, mh - 2 * MARGIN if mh > 4 * MARGIN else mh))
    return [mx + (mw - w) // 2, my + (mh - h) // 2, w, h]


# --------------------------------------------------------------------------- launching

class Launch:
    """One thing the launch tool started. kind: "browser" (a URL or file, with a throwaway profile) or "exe"."""

    def __init__(self, lid: str, proc, kind: str, profile: Path | None, command: list[str]):
        self.id, self.proc, self.kind, self.profile, self.command = lid, proc, kind, profile, command
        self.browser: dict | None = None
        self.hwnd: int | None = None
        self.placement: dict = {}
        self.started = time.time()
        self.devtools = False
        self.headless = False

    def devtools_port(self) -> int:
        """The DevTools port of a browser this tool launched (raises when it has none)."""
        from . import cdp
        if not (self.devtools and self.profile):
            raise cdp.CdpError(f"launch {self.id} has no DevTools port (not a browser, or launched with devtools=false)")
        return cdp.port_of_profile(self.profile)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def info(self) -> dict:
        d = {"launch_id": self.id, "kind": self.kind, "pid": self.proc.pid, "running": self.alive(),
             "handle": self.hwnd, "placement": self.placement.get("mode"),
             "profile_dir": str(self.profile) if self.profile else None}
        if self.browser:
            d["browser"] = self.browser["name"]
        if self.headless:
            d["headless"] = True
        if self.hwnd and plat.window_exists(self.hwnd):
            w = plat.describe(self.hwnd)
            d.update(title=w["title"], rect=w["rect"], minimized=w["minimized"],
                     occluded_fraction=w["occluded_fraction"])
        return d


def _new_window(proc, before: set[int], title: str | None, timeout_s: float) -> int:
    """The first window of the launched process tree that was not there before.

    Polled often, so that a window that takes the focus is caught at once; the process list is read only
    when a new window has appeared. A program that exits cleanly without a window of its own has handed
    over to an instance that was already running (Notepad on Windows 11, VS Code, Explorer): that is
    reported after HANDOVER_WAIT_S with the windows that appeared meanwhile, instead of waiting out the
    timeout. Such a window is not adopted: nothing proves this launch opened it, and close would have to
    close a window of a program the user was already running.

    The program is started minimized and inactive, and one that honours that (directly, or because its
    launcher passes the request on to the real program it starts as a child) shows its window minimized.
    A minimized window's frame is a title bar, so a window is judged by the size it has when restored.
    The text console the system opens for a command-line program is not adopted: it is the console
    host's window, and the launcher of many programs (a virtual environment's python.exe, a .cmd
    wrapper) has one beside the real window.
    """
    t0 = time.monotonic()
    t_end = t0 + timeout_s
    gone_at = None
    seen: dict[int, str] = {}
    console = False
    while True:
        now = time.monotonic()
        if now >= t_end:
            break
        exited = proc.poll() is not None
        if exited and proc.returncode not in (0, None):
            raise ClipError(f"the launched program exited at once with code {proc.returncode}")
        fresh = plat.new_windows(before)
        tree = plat.process_tree(proc.pid) if fresh or exited else set()
        for h in fresh:
            text = plat.window_title(h)
            w, hh = plat.restored_size(h)
            if w < 80 or hh < 60:
                continue
            if plat.window_pid(h) not in tree:
                if text:
                    seen[int(h)] = text
                continue
            if plat.is_console_window(h):
                console = True
                continue
            if title and title.lower() not in text.lower():
                continue
            return h
        if exited and not any(plat.pid_alive(p) for p in tree):
            gone_at = gone_at if gone_at is not None else now
            if now - gone_at >= HANDOVER_WAIT_S:
                others = [f"handle {h} {t[:60]!r}" for h, t in seen.items() if plat.window_exists(h)][:5]
                raise ClipError(
                    "the program exited without showing a window of its own. It probably handed over to an "
                    "instance that was already running, which this tool cannot follow. "
                    + ("Windows that appeared meanwhile, in other programs: " + "; ".join(others) + ". If one is "
                       'what you wanted, use it with target {"handle": n}; it is not tracked and close will '
                       "not close it." if others else "No new window appeared meanwhile.")
                    + " To get a window this tool owns, start the program so that it makes a new instance "
                      "(many have a switch for that), or open the file or URL another way.")
        else:
            gone_at = None
        time.sleep(0.01 if now - t0 < 3 else 0.03)
    raise ClipError(f"no window appeared within {timeout_s:g} s of starting the program"
                    + (f" (waiting for a title containing {title!r})" if title else "")
                    + (". Only its text console appeared, which is not a window of the program itself"
                       if console else ""))


def headless_setting() -> str:
    """VISUAL_INSPECTION_HEADLESS: "auto" (the default), "always" or "never"."""
    v = (config.env("HEADLESS") or "auto").strip().lower()
    if v not in HEADLESS_MODES:
        raise ClipError(f"{HEADLESS_ENV} is set to {v!r} in the server's environment; it must be auto, always or never")
    return v


def no_desktop() -> str:
    """Why no window could be shown here ("" when one can): no native backend, or no display to show it on."""
    if not plat.supported:
        return "this system has no native window backend"
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return "there is no display (neither DISPLAY nor WAYLAND_DISPLAY is set)"
    return ""


def choose_headless(asked, exe: bool) -> tuple[bool, str]:
    """Whether a launch opens a headless page, and why. ``asked`` is the call's headless (None: not given).
    The setting is the default; "always" also refuses a visible browser window (its owner wants none)."""
    mode = headless_setting()
    if exe:
        if asked:
            raise UsageError.about("launch", "headless is for a url or file: a program (exe) opens its own windows")
        return False, ""
    if asked is not None and not isinstance(asked, bool):
        raise UsageError.about("launch", f"headless is true or false, not {asked!r}")
    if asked is True:
        return True, "asked for (headless=true)"
    if asked is None and not policy.allowed("visible_launch"):
        return True, "visible browser windows are off (" + ("the remote profile" if policy.remote() else
                                                           "visible_launch is denied") + ")"
    if asked is False:
        policy.require("visible_launch")
        if mode == "always":
            raise ClipError(f"this server opens every page headless ({HEADLESS_ENV}=always in its environment, set by "
                            "whoever runs it): a visible browser window is not allowed. Leave headless out, or ask the "
                            "user to change the setting")
        why = no_desktop()
        if why:
            raise ClipError(f"a visible browser window cannot be opened here: {why}. Leave headless out (or set it to "
                            "true) to open the page headless")
        return False, ""
    if mode == "always":
        return True, f"{HEADLESS_ENV}=always"
    if mode == "auto":
        why = no_desktop()
        if why:
            return True, f"{why} ({HEADLESS_ENV}=auto)"
    return False, ""


def launch(spec: dict, registry: dict) -> dict:
    """Start a program or open a URL / file in a browser, place its window, and register it for clean-up."""
    url, file, exe = spec.get("url"), spec.get("file"), spec.get("exe")
    if sum(v is not None for v in (url, file, exe)) != 1:
        raise UsageError.about("launch", 'give exactly one of "url", "file" or "exe"')
    headless, why_headless = choose_headless(spec.get("headless"), exe is not None)
    if spec.get("dpr") and not headless:
        raise UsageError.about("launch", "dpr (the device pixel ratio) is for a headless page; a visible window has its "
                               "monitor's")
    own_size = exe is not None and not spec.get("size")      # a program keeps the size it gives its window
    size = spec.get("size") or (DEFAULT_VIEWPORT if headless else DEFAULT_SIZE)
    if isinstance(size, (str, bytes)) or not hasattr(size, "__len__") or len(size) != 2:
        raise UsageError.about("launch", "size is [width, height] in pixels, at least 120 each")
    least, most = (16, 16384) if headless else (120, 32768)
    size = (validate.integer(size[0], "size width", least, most), validate.integer(size[1], "size height", least, most))
    timeout_s = validate.number(spec.get("timeout_s"), "timeout_s", 1, MAX_TIMEOUT_S, default=20.0, clamp=True)
    args = spec.get("args")
    if args is not None and (isinstance(args, (str, bytes)) or not hasattr(args, "__iter__")):
        raise UsageError.about("launch", "args is a list of strings")
    devtools = bool(spec.get("devtools", True)) and policy.allowed("devtools")
    if exe is not None:
        policy.require("exe")
        if not isinstance(exe, str) or not exe.strip():
            raise UsageError.about("launch", "exe is the path or name of a program")
    elif file is not None:
        p = policy.path(file, "open")
        if not p.exists():
            raise ClipError(f"no such file: {file}")
        url = browsers.check_url(p.as_uri() + str(spec.get("query") or ""))
    else:
        url = browsers.check_url(url)
    browser_args = browsers.check_browser_args(args) if exe is None else []
    browser = browsers.find_browser() if exe is None else None      # before anything is placed or made
    if headless:
        placement = spec.get("placement")
        check_placement(placement)          # a wrong value is refused here too, before a browser starts
        out = _launch_headless(spec, registry, url, browser, browser_args, size, timeout_s, why_headless)
        if placement not in (None, "", "auto"):
            out["placement_ignored"] = "a headless page is not on the desktop, so placement does not apply"
        return out
    place = choose_placement(spec.get("placement") or "auto", size)
    lid = "l_" + uuid.uuid4().hex[:6]
    profile = None
    if exe is not None:
        cmd = [str(exe), *[str(a) for a in args or []]]
        if not os.path.isabs(cmd[0]) and shutil.which(cmd[0]):
            cmd[0] = shutil.which(cmd[0])
        kind = "exe"
    else:
        PROFILES.mkdir(parents=True, exist_ok=True)
        profile = PROFILES / f"p_{lid[2:]}"
        profile.mkdir()
        scale = next((m["scale"] for m in plat.monitors()
                      if m["rect"][0] <= place["rect"][0] < m["rect"][0] + m["rect"][2]
                      and m["rect"][1] <= place["rect"][1] < m["rect"][1] + m["rect"][3]), 1.0)
        x, y, w, h = place["rect"]
        cmd = [browser["path"], f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
               "--new-window", *THROTTLE_FLAGS, *(DEVTOOLS_FLAGS if devtools else ()),
               f"--window-position={OFFSCREEN[0]},{OFFSCREEN[1]}",
               f"--window-size={int(w / scale)},{int(h / scale)}",
               *browser_args,
               f"--app={url}" if spec.get("app_mode", True) else str(url)]
        kind = "browser"
    fg_before = plat.foreground_window()
    before = set(plat.all_windows())
    # A program started by the foreground process is allowed to take the focus, and browsers do. While
    # this lock is held the system refuses such requests; it is released as soon as the window is found.
    locked = plat.lock_focus(fg_before)
    entry = None
    try:
        proc, started_by = plat.start_unfocused(cmd)
    except OSError as e:
        if locked:
            plat.unlock_focus()
        if profile:
            shutil.rmtree(profile, ignore_errors=True)
        raise ClipError(f"could not start {cmd[0]!r}: {e}") from e
    # From here the process exists. It is registered before anything else that can fail, and whatever goes
    # wrong before its window is found (a full disk under the record included) releases the focus lock
    # and closes it again: a failed launch leaves neither a lock nor a program that nothing tracks.
    try:
        entry = Launch(lid, proc, kind, profile, cmd)
        entry.placement = place
        entry.browser = browser
        entry.devtools = kind == "browser" and devtools
        registry[lid] = entry
        _record(entry)
        hwnd = _new_window(proc, before, spec.get("wait_title"), timeout_s)
    except BaseException as e:
        if locked:
            plat.unlock_focus()
        try:
            close(entry if entry is not None else Launch(lid, proc, kind, profile, cmd))
        except Exception:
            pass
        registry.pop(lid, None)
        if isinstance(e, OSError):
            raise ClipError(f"the launch could not be recorded ({e}); what it started was closed again") from e
        raise
    entry.hwnd = hwnd
    t_found = time.perf_counter()
    took_at_start = plat.foreground_window() == hwnd
    if locked:
        plat.unlock_focus()               # the lock would also stop us handing the focus back
    held_ms = None
    if took_at_start and fg_before and plat.window_exists(fg_before):
        plat.give_focus_back(fg_before, fast=True)
        held_ms = round((time.perf_counter() - t_found) * 1000, 1)

    if kind == "browser":
        UNTHROTTLED.add(int(hwnd))
    for _ in range(40):                                 # never leave it minimized: it could not be captured
        if not plat.is_minimized(hwnd):
            break
        plat.show_no_focus(hwnd)
        time.sleep(0.05)
    if own_size:
        _, _, fw, fh = plat.frame_rect(hwnd)
        place = choose_placement(spec.get("placement") or "auto", (fw, fh))
        entry.placement = place
    behind = None
    if place["behind_foreground"] and fg_before and fg_before != hwnd and plat.window_exists(fg_before):
        behind = fg_before
    moved = plat.move_window(hwnd, place["rect"], behind)
    time.sleep(0.15)
    if tuple(plat.frame_rect(hwnd)) != tuple(place["rect"]):   # a first move across monitors can be re-scaled
        moved = plat.move_window(hwnd, place["rect"], behind)
    # the window may activate itself a little after it appears (when the page loads): watch for a moment
    stole = took_at_start
    t_end = time.monotonic() + SETTLE_S
    while True:
        fg_now = plat.foreground_window()
        if fg_now and fg_now != fg_before and (fg_now == hwnd or plat.window_pid(fg_now) in plat.process_tree(proc.pid)):
            stole = True
            back = fg_before if fg_before and plat.window_exists(fg_before) else None
            if back is None:                            # the old foreground window is gone: next one down
                tree = plat.process_tree(proc.pid)
                back = next((h for h in plat.covering_windows() if plat.window_pid(h) not in tree
                             and plat.window_title(h)), None)
            if back:
                plat.give_focus_back(back)
                if place["behind_foreground"]:
                    plat.move_window(hwnd, place["rect"], back)     # and back underneath it
        if time.monotonic() >= t_end:
            break
        time.sleep(0.05)
    fg_end = plat.foreground_window()
    ours = bool(fg_end and (fg_end == hwnd or plat.window_pid(fg_end) in plat.process_tree(proc.pid)))
    w = plat.describe(hwnd)
    out = {
        "launch_id": lid, "target": {"launch": lid}, "handle": int(hwnd), "pid": proc.pid, "kind": kind,
        "started_by": started_by, "foreground_lock_held": bool(locked),
        "focus_held_after_window_found_ms": held_ms,
        "title": w["title"], "rect": w["rect"], "requested_rect": place["rect"],
        "placement": place["mode"], "placement_reason": place["why"],
        "behind_foreground_window": bool(behind),
        "foreground_unchanged": bool(fg_end == fg_before),
        "launched_window_has_focus": ours,
        "focus_was_taken_and_returned": bool(stole and not ours),
        "minimized": w["minimized"], "occluded_fraction": w["occluded_fraction"],
        "display_refresh_hz": w["display_refresh_hz"],
        "profile_dir": str(profile) if profile else None,
        "note": "use it with target {\"launch\": \"%s\"}; close it with manage(action=\"close\") when done (the "
                "server also closes it when the session ends)." % lid,
    }
    if w.get("hdr"):
        out["hdr"], out["hdr_note"] = True, w["hdr_note"]
    if kind == "browser":
        out["browser"] = {"name": browser["name"], "path": browser["path"], "found_by": browser["source"]}
        out["chromium_flags"] = list(THROTTLE_FLAGS)
        out["devtools"] = entry.devtools
        out["throttling"] = "off: these flags keep timers and rendering at full rate while the window is covered"
        if bool(spec.get("devtools", True)) and not devtools:
            out["devtools_note"] = ("the DevTools port is off: 'devtools' is denied in the server's environment "
                                    f"({policy.DENY_ENV}), so page elements, js hooks and viewport checks are unavailable")
    elif w.get("note"):
        out["warning"] = w["note"]
    if not moved:
        why = (plat.reach_note("move or resize it") if plat.out_of_reach(hwnd) else "the system refused to move it")
        out["placement_failed"] = f"the window was not placed where asked (it is at rect): {why}"
    if fg_end != fg_before and not ours:
        out["foreground_note"] = ("the foreground window changed during the launch, but not to the launched "
                                  "window: " + ((plat.window_title(fg_end) if fg_end else "")[:60] or "none")
                                  + " (the user switched windows, or the previous foreground window closed)")
    return out


def headless_flags() -> dict[str, str]:
    """Switches a headless browser gets here besides the usual ones, with the reason for each."""
    out = {}
    if no_sandbox_needed():
        out["--no-sandbox"] = ("the server runs as root (usual in a container), and Chromium does not start as root "
                               "with its sandbox on")
    if small_shm():
        out["--disable-dev-shm-usage"] = "/dev/shm is smaller than 512 MB (a container's default), too small for Chromium"
    return out


def _start_plain(cmd: list[str]):
    """Start a headless browser: no window, nothing to keep from taking the focus."""
    if sys.platform == "win32":
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=NO_WINDOW)
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def _launch_headless(spec: dict, registry: dict, url: str, browser: dict, browser_args: list[str],
                     size: tuple[int, int], timeout_s: float, why: str) -> dict:
    """Open a URL as a headless page: a browser with no window, a throwaway profile and a DevTools port, which
    is how everything about the page (pictures, geometry, keys, clicks, elements) is reached."""
    if spec.get("devtools") is False:
        raise UsageError.about("launch", "a headless page is reached only through its DevTools port: devtools=false "
                               "does not go with headless")
    if not policy.allowed("devtools"):
        raise ClipError("a headless page is driven through the browser's DevTools port, and 'devtools' is denied in the "
                        f"server's environment ({policy.DENY_ENV}); open the page in a visible window (headless=false) "
                        "or ask the user to allow devtools")
    dpr = validate.number(spec.get("dpr") or 1.0, "dpr", 0.25, 8)
    w, h = size
    lid = "l_" + uuid.uuid4().hex[:6]
    PROFILES.mkdir(parents=True, exist_ok=True)
    profile = PROFILES / f"p_{lid[2:]}"
    profile.mkdir()
    extra = headless_flags()
    cmd = [browser["path"], "--headless=new", f"--user-data-dir={profile}", "--no-first-run",
           "--no-default-browser-check", *THROTTLE_FLAGS, *DEVTOOLS_FLAGS, f"--window-size={w},{h}", *extra,
           *browser_args, str(url)]
    try:
        proc = _start_plain(cmd)
    except OSError as e:
        shutil.rmtree(profile, ignore_errors=True)
        raise ClipError(f"could not start {cmd[0]!r}: {e}") from e
    entry = None
    try:
        entry = Launch(lid, proc, "browser", profile, cmd)
        entry.browser, entry.devtools, entry.headless = browser, True, True
        registry[lid] = entry
        _record(entry)
        t_end = time.monotonic() + timeout_s
        from . import cdp
        port = cdp.port_of_profile(profile, timeout_s)
        entry.hwnd = plat.headless.open(port, proc.pid, browser["name"], os.path.basename(browser["path"]), (w, h), dpr,
                                        max(1.0, t_end - time.monotonic()))
    except BaseException as e:
        try:
            close(entry if entry is not None else Launch(lid, proc, "browser", profile, cmd))
        except Exception:
            pass
        registry.pop(lid, None)
        if proc.poll() not in (None, 0):
            raise ClipError(f"the headless browser exited at once with code {proc.returncode}"
                            + ("" if extra or sys.platform == "win32" else
                               " (in a container, Chromium may need more shared memory or to run without its sandbox: "
                               "see status.features.headless)")) from e
        if isinstance(e, OSError):
            raise ClipError(f"the launch could not be recorded ({e}); what it started was closed again") from e
        raise
    d = plat.describe(entry.hwnd)
    out = {"launch_id": lid, "target": {"launch": lid}, "handle": int(entry.hwnd), "pid": proc.pid, "kind": "browser",
           "headless": True, "headless_reason": why, "title": d["title"], "url": d["url"], "viewport": d["viewport"],
           "rect": d["rect"], "browser": {"name": browser["name"], "path": browser["path"], "found_by": browser["source"]},
           "devtools": True, "profile_dir": str(profile),
           "note": ("a headless page: nothing is shown on the desktop. Use it with target {\"launch\": \"%s\"}; rect is the "
                    "viewport in page px (CSS px x dpr), and there are no screen coordinates. Close it with "
                    "manage(action=\"close\") when done (the server also closes it when the session ends)." % lid)}
    if extra:
        out["browser_flags_added"] = extra
    return out


def _record(entry: Launch) -> None:
    """Write down what was started, so that a server that starts after this one was killed can close it.
    A browser's record lives in its throwaway profile; any other program's in the launches folder."""
    owner = {"server_pid": os.getpid(), "pid": entry.proc.pid, "exe": os.path.basename(entry.command[0]),
             "started": entry.started, "kind": entry.kind}
    if entry.profile:
        (entry.profile / "owner.json").write_text(json.dumps(owner), encoding="utf-8")
    else:
        LAUNCHES.mkdir(parents=True, exist_ok=True)
        (LAUNCHES / f"{entry.id}.json").write_text(json.dumps(owner), encoding="utf-8")


def close(entry: Launch, timeout_s: float = 4.0) -> dict:
    """Close what a launch opened: ask its windows to close (a headless browser: Browser.close), then end the
    process tree, then delete the throwaway profile."""
    tree = plat.process_tree(entry.proc.pid) if entry.alive() else set()
    if entry.headless:
        asked = int(bool(entry.hwnd and plat.headless.close(entry.hwnd)))
    else:
        asked = plat.close_windows_of(tree)
    t_end = time.monotonic() + timeout_s
    while entry.alive() and time.monotonic() < t_end:
        time.sleep(0.05)
    forced = False
    left = [p for p in tree if plat.pid_alive(p)]
    if left:
        time.sleep(0.3)
        left = [p for p in tree if plat.pid_alive(p)]
    if left:
        forced = True
        for p in left:
            plat.kill(p)
        time.sleep(0.2)
    try:
        entry.proc.wait(2)
    except Exception:
        pass
    gone = True
    try:
        (LAUNCHES / f"{entry.id}.json").unlink(missing_ok=True)
        LAUNCHES.rmdir()                                # only when it is empty
    except OSError:
        pass
    if entry.profile:
        for _ in range(20):
            shutil.rmtree(entry.profile, ignore_errors=True)
            if not entry.profile.exists():
                break
            time.sleep(0.25)
        gone = not entry.profile.exists()
        try:
            PROFILES.rmdir()                            # only when it is empty
        except OSError:
            pass
    return {"launch_id": entry.id, "closed": not entry.alive(), "windows_asked_to_close": asked,
            "forced": forced, "profile_deleted": gone}


def close_all(registry: dict) -> list[dict]:
    out = []
    for lid in list(registry):
        try:
            out.append(close(registry.pop(lid)))
        except Exception as e:  # pragma: no cover
            out.append({"launch_id": lid, "error": str(e)})
    return out


def _still_the_launched_program(owner: dict) -> bool:
    """The process recorded for a launch is still the program that was launched.

    The system gives the ids of ended processes to new ones, so a live process with the recorded id may
    be anything, the user's own browser included. It is touched only when its program name is the one
    that was launched and it was created when the launch was (the record is written within moments of
    the start); when the creation time cannot be read, it is left alone.
    """
    pid = int(owner.get("pid", 0))
    name = str(owner.get("exe") or "").lower()
    if not pid or not name or not plat.pid_alive(pid):
        return False
    if plat.process_name(pid).lower() != name:
        return False
    made, started = plat.process_started(pid), float(owner.get("started", 0))
    return made is not None and started - 120 <= made <= started + 5


def sweep_stale_profiles() -> list[str]:
    """Delete throwaway profiles left by a server that is gone (and end the browser that used them)."""
    removed = []
    if not PROFILES.is_dir():
        return removed
    for d in PROFILES.iterdir():
        if not d.is_dir() or not d.name.startswith("p_"):
            continue
        try:
            o = json.loads((d / "owner.json").read_text(encoding="utf-8"))
        except Exception:
            o = None
        try:
            if o and plat.pid_alive(int(o.get("server_pid", 0))):
                continue                                # its server is still running
            if o is None and time.time() - d.stat().st_mtime < 60:
                continue
            if o and _still_the_launched_program(o):
                for p in plat.process_tree(int(o["pid"])):
                    plat.kill(p)
                time.sleep(0.3)
        except (OSError, TypeError, ValueError):        # a broken owner file: the folder still goes
            pass
        shutil.rmtree(d, ignore_errors=True)
        if not d.exists():
            removed.append(d.name)
    try:
        PROFILES.rmdir()                                # only when empty
    except OSError:
        pass
    return removed


def sweep_leftovers(wait_s: float = 4.0) -> list[dict]:
    """Close the programs that a server which is gone left running (it was killed before it could close them).

    A browser with a throwaway profile is dealt with by sweep_stale_profiles. Any other program holds
    whatever the user may have done in it since, so it is only asked to close, the way clicking its close
    button would: a program with unsaved work can still ask what to do with it, and is never ended by
    force. Only a process that is provably the one that was launched is touched (same id, same program
    name, created at the time of the launch). VISUAL_INSPECTION_KEEP_LEFTOVERS=1 leaves them running.

    Returns [{launch_id, exe, pid, outcome: "closed" | "asked_to_close" | "already_gone" | "kept" |
    "not_the_launched_program"}].
    """
    out = []
    if not LAUNCHES.is_dir():
        return out
    keep = config.flag("KEEP_LEFTOVERS")
    asked = []
    for f in sorted(LAUNCHES.glob("l_*.json")):
        try:
            o = json.loads(f.read_text(encoding="utf-8"))
            if plat.pid_alive(int(o.get("server_pid", 0))):
                continue                                # its server is still running and will close it
        except (OSError, ValueError, TypeError):
            o = None
        row = {"launch_id": f.stem, "exe": (o or {}).get("exe"), "pid": (o or {}).get("pid")}
        try:
            if o is None or not plat.pid_alive(int(o.get("pid", 0))):
                row["outcome"] = "already_gone"
            elif not _still_the_launched_program(o):
                row["outcome"] = "not_the_launched_program"
            elif keep:
                row["outcome"] = "kept"
            else:
                plat.close_windows_of(plat.process_tree(int(o["pid"])))
                row["outcome"] = "asked_to_close"
                asked.append((row, int(o["pid"])))
        except (OSError, TypeError, ValueError):
            row["outcome"] = "already_gone"
        f.unlink(missing_ok=True)                       # one attempt for each leftover: the record goes either way
        out.append(row)
    t_end = time.monotonic() + wait_s
    while asked and time.monotonic() < t_end and any(plat.pid_alive(pid) for _row, pid in asked):
        time.sleep(0.1)
    for row, pid in asked:
        if not plat.pid_alive(pid):
            row["outcome"] = "closed"
    try:
        LAUNCHES.rmdir()                                # only when it is empty
    except OSError:
        pass
    return out
