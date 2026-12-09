"""Headless browser pages: each page is a "window" that no desktop ever shows.

A headless page is a Chromium-family browser started with ``--headless=new`` and a throwaway profile
(``launch.py`` starts it, with ``headless`` on). This provider keeps one DevTools connection to each page
for the page's whole life and answers the window methods of ``Platform`` for it: its geometry is its
viewport, its frames come from the DevTools screencast (``Page.startScreencast``) or, for a still, from
``Page.captureScreenshot``, and keys and clicks go in with ``Input.dispatch*Event``.

Window ids come from a range no operating system uses (``ID_BASE`` and up, below ``ID_LIMIT``), so the
router (``platform/routing.py``) can send each call to this provider or to the OS backend by its id alone.

Coordinates: a page's "frame" is its viewport in device pixels (CSS px x device pixel ratio), with the
origin at the viewport's top-left. There is no title bar, no border and no screen around it: the rect a
headless page reports is (0, 0, width x dpr, height x dpr) on a desktop of its own, and screen coordinates
for a clicking tool do not exist (pins give page and CSS px instead).
"""
from __future__ import annotations

import base64
import itertools
import os
import statistics
import threading
import time

import numpy as np

from ...errors import ClipError, TargetError, UsageError
from ..base import CaptureSession

ID_BASE = 1 << 40                   # the first headless page id; OS window handles stay far below it
ID_LIMIT = 1 << 41
CLASS = "HeadlessChromium"          # the "window class" of a headless page
DEFAULT_VIEWPORT = (1280, 800)      # CSS px
REFRESH_HZ = 60                     # the rate a headless browser runs its animation frames at
CLOCK_FIT_FRAMES = 30               # frames whose arrival times fit the screencast clock's offset
NO_DESKTOP = ("a headless page has no window on the desktop, so there is nothing to {what}; nothing was changed")
SCREEN_NOTE = ("a headless page is not on any screen: screen coordinates do not exist. page_px are px of the "
               "captured page (CSS px x device pixel ratio); page_css are CSS px of the viewport, which is what "
               "a recording or sequence step {\"click\": [x, y]} takes after multiplying by the ratio")
MAX_SIDE = 16384                    # CSS px of a viewport side
KEY_HELP = ('a key is a name ("space", "enter", "tab", "escape", "backspace", "delete", "left", "up", "right", '
            '"down", "home", "end", "pageup", "pagedown", "shift", "ctrl", "f1".."f12") or one character, which '
            "is typed as given")

# name -> (key, code, windowsVirtualKeyCode, text)
KEYS = {"space": (" ", "Space", 32, " "), "enter": ("Enter", "Enter", 13, "\r"), "tab": ("Tab", "Tab", 9, ""),
        "escape": ("Escape", "Escape", 27, ""), "backspace": ("Backspace", "Backspace", 8, ""),
        "delete": ("Delete", "Delete", 46, ""), "left": ("ArrowLeft", "ArrowLeft", 37, ""),
        "up": ("ArrowUp", "ArrowUp", 38, ""), "right": ("ArrowRight", "ArrowRight", 39, ""),
        "down": ("ArrowDown", "ArrowDown", 40, ""), "home": ("Home", "Home", 36, ""), "end": ("End", "End", 35, ""),
        "pageup": ("PageUp", "PageUp", 33, ""), "pagedown": ("PageDown", "PageDown", 34, ""),
        "shift": ("Shift", "ShiftLeft", 16, ""), "ctrl": ("Control", "ControlLeft", 17, ""),
        **{f"f{i}": (f"F{i}", f"F{i}", 111 + i, "") for i in range(1, 13)}}


def key_event(key) -> tuple[str, str, int, str]:
    """(key, code, windowsVirtualKeyCode, text) of a key name or one character. Sends nothing."""
    if not isinstance(key, str) or not key:
        raise ClipError(f"unknown key {key!r}: {KEY_HELP}")
    name = key.strip().lower() if len(key) > 1 else key
    if name in KEYS:
        return KEYS[name]
    if len(key) != 1 or not key.isprintable():
        raise ClipError(f"unknown key {key!r}: {KEY_HELP}")
    if key.isascii() and key.isalpha():
        return key, "Key" + key.upper(), ord(key.upper()), key
    if key.isascii() and key.isdigit():
        return key, "Digit" + key, ord(key), key
    return key, "", 0, key


class ClockFit:
    """Maps a browser frame timestamp (seconds on the browser's clock) onto the capture clock (100 ns ticks).

    The offset between the two clocks is fitted on the first ``frames`` frames: each frame's arrival time
    minus its timestamp is that offset plus the time the frame took to arrive, so the smallest difference is
    the best estimate. A later frame that arrives sooner than any of those lowers the offset (it is counted),
    so a mapped time is never later than the frame's arrival. ``state`` reports the offset and how much the
    differences spread (an upper bound on the error of the fit)."""

    def __init__(self, frames: int = CLOCK_FIT_FRAMES, source: str = ""):
        self.frames, self.source = frames, source
        self.samples: list[int] = []
        self.offset: int | None = None
        self.lowered, self.lowered_by = 0, 0

    def map(self, ts_s: float, arrival_100ns: int) -> int:
        t = int(round(float(ts_s) * 1e7))
        d = arrival_100ns - t
        if len(self.samples) < self.frames:
            self.samples.append(d)
            self.offset = min(self.samples)
        elif d < self.offset:            # it would be stamped after it arrived: the fit was high by that much
            self.lowered += 1
            self.lowered_by += self.offset - d
            self.offset = d
        return t + int(self.offset)

    def state(self) -> dict:
        if not self.samples:
            return {"fitted": False, "source": self.source}
        spread = statistics.median(self.samples) - min(self.samples)
        out = {"fitted": True, "source": self.source, "offset_ms": round(self.offset / 1e4, 3),
               "frames_used": len(self.samples), "arrival_spread_ms": round(spread / 1e4, 3),
               "note": "frame time = browser timestamp + offset; the offset is the smallest arrival-minus-timestamp "
                       "difference of the first frames, so a frame time can be early by at most the delivery time "
                       "of the fastest of those frames (arrival_spread_ms is the median beyond it)"}
        if self.lowered:
            out["lowered_after_fit"] = self.lowered
            out["lowered_by_ms"] = round(self.lowered_by / 1e4, 3)
        return out


class PageRecord:
    """One headless page and the DevTools connection that holds its settings."""

    def __init__(self, wid: int, port: int, target: dict, conn, pid: int | None, browser: str, process: str):
        self.id, self.port, self.target_id, self.conn, self.pid = wid, port, target["id"], conn, pid
        self.browser, self.process = browser, process
        self.url, self.title = target.get("url") or "", target.get("title") or ""
        self.width, self.height = DEFAULT_VIEWPORT
        self.dpr, self.mobile = 1.0, False
        self.closed = False
        self.opened = time.time()
        self._title_at = 0.0
        self.lock = threading.Lock()


class Screencast(CaptureSession):
    """Frames of a headless page from the DevTools screencast, on a DevTools connection of its own (a
    screencast belongs to the connection that started it, so a recording and a screenshot sequence can
    run on one page at once)."""

    def __init__(self, provider: "HeadlessPages", rec: PageRecord, on_frame, on_closed, clock, exact: bool):
        from ... import cdp
        import cv2
        self._cv2, self.rec, self.on_frame, self.on_closed, self.clock = cv2, rec, on_frame, on_closed, clock
        self.exact = exact
        self.stopped = False
        self.fit = ClockFit(source="the screencast frame's metadata.monotonicTimestamp (metadata.timestamp where the "
                                   "browser gives no monotonic one)")
        self.decode_ms: list[float] = []
        self.arrivals: list[int] = []
        self.frames = 0
        fmt = "png" if exact else "jpeg"
        self.info = {
            "backend": "cdp_screencast", "name": "DevTools screencast of a headless page", "headless": True,
            "change_driven": True, "fallback": False,
            "frame_time_source": "the browser's own frame timestamp, mapped onto the capture clock (see clock_fit)",
            "format": fmt,
            "lost": ([] if exact else ["recorded frames are JPEG at quality 100 from the screencast: near-lossless, "
                                       "not exact (screenshots and sequence shots of a headless page are exact PNG)"])
                    + ["the frame rate is bounded by the screencast's acknowledgement round trip, not by a display: "
                       "screencast.fastest_interval_ms is the quickest the browser delivered"],
        }
        self.conn = cdp.Connection(rec.port, provider._ws_path(rec))
        try:
            self.conn.on("Page.screencastFrame", self._frame)
            self.conn.on("__closed__", self._gone)
            self.conn.on("Inspector.detached", self._gone)
            self.conn.on("Inspector.targetCrashed", self._gone)
            self.conn.call("Page.enable")
            w, h = round(rec.width * rec.dpr), round(rec.height * rec.dpr)
            self.conn.call("Page.startScreencast", {"format": fmt, "quality": 100, "everyNthFrame": 1,
                                                    "maxWidth": w, "maxHeight": h})
        except BaseException:
            self.conn.close()
            raise

    def _frame(self, p: dict) -> None:
        arrival = self.clock()
        try:                         # acknowledged first: the browser makes the next frame while this one is decoded
            self.conn.send("Page.screencastFrameAck", {"sessionId": p.get("sessionId")})
        except Exception:
            pass
        if self.stopped:
            return
        meta = p.get("metadata") or {}
        ts = meta.get("monotonicTimestamp") or meta.get("timestamp")
        t0 = time.perf_counter()
        img = self._cv2.imdecode(np.frombuffer(base64.b64decode(p.get("data") or ""), np.uint8), self._cv2.IMREAD_COLOR)
        if img is None:
            return
        self.decode_ms.append((time.perf_counter() - t0) * 1000)
        self.arrivals.append(arrival)
        self.frames += 1
        t = self.fit.map(ts, arrival) if ts else arrival
        self.info["clock_fit"] = self.fit.state()
        self.on_frame(img, t)

    def _gone(self, _p=None) -> None:
        if not self.stopped and self.on_closed:
            self.stopped = True
            try:
                self.on_closed()
            except Exception:
                pass

    def stats(self) -> dict:
        d = np.diff(np.array(self.arrivals, np.int64)) / 1e4 if len(self.arrivals) > 1 else np.array([])
        return {"frames": self.frames,
                "decode_ms_median": round(float(np.median(self.decode_ms)), 2) if self.decode_ms else None,
                "fastest_interval_ms": round(float(d.min()), 2) if len(d) else None,
                "median_interval_ms": round(float(np.median(d)), 2) if len(d) else None}

    def stop(self) -> None:
        self.stopped = True
        self.info["screencast"] = self.stats()
        self.info["clock_fit"] = self.fit.state()
        try:
            self.conn.call("Page.stopScreencast", timeout=3)
        except Exception:
            pass
        self.conn.close()


class HeadlessPages:
    """Every headless page this server opened, by window id."""

    def __init__(self, clock=None):
        self.pages: dict[int, PageRecord] = {}
        self._ids = itertools.count(ID_BASE + 1)
        self._lock = threading.Lock()
        self._clock = clock or (lambda: time.monotonic_ns() // 100)

    def set_clock(self, clock) -> None:
        """The capture clock frame times are mapped onto (the OS backend's ``clock_100ns``)."""
        self._clock = clock

    # ---------------------------------------------------------------- ids and records
    @staticmethod
    def owns(window) -> bool:
        try:
            return not isinstance(window, bool) and ID_BASE <= int(window) < ID_LIMIT
        except (TypeError, ValueError):
            return False

    def get(self, window) -> PageRecord:
        rec = self.pages.get(int(window))
        if rec is None:
            raise TargetError(f"no headless page with handle {int(window)}")
        return rec

    def live(self, window) -> PageRecord:
        rec = self.get(window)
        if rec.closed or rec.conn.closed:
            rec.closed = True
            raise ClipError(f"the headless page {int(window)} has closed")
        return rec

    def _ws_path(self, rec: PageRecord) -> str:
        return f"ws://127.0.0.1:{rec.port}/devtools/page/{rec.target_id}"

    # ---------------------------------------------------------------- opening and closing
    def open(self, port: int, pid: int | None, browser: str, process: str, viewport=DEFAULT_VIEWPORT,
             dpr: float = 1.0, timeout_s: float = 20.0) -> int:
        """Attach to the page a headless browser on ``port`` opened, size its viewport, and wait (up to
        timeout_s) until it has loaded. Returns its window id."""
        from ... import cdp
        t_end = time.monotonic() + timeout_s
        target = None
        while target is None:
            pages = [t for t in cdp.targets(port) if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
            target = pages[0] if pages else None
            if target is None:
                if time.monotonic() >= t_end:
                    raise ClipError(f"the headless browser opened no page within {timeout_s:g} s")
                time.sleep(0.05)
        conn = cdp.Connection(port, target["webSocketDebuggerUrl"])
        with self._lock:
            wid = next(self._ids)
        rec = PageRecord(wid, port, target, conn, pid, browser, process)

        def gone(_p=None):
            rec.closed = True
        conn.on("__closed__", gone)
        conn.on("Inspector.detached", gone)
        conn.on("Inspector.targetCrashed", gone)
        try:
            conn.call("Page.enable")
            self._metrics(rec, viewport[0], viewport[1], dpr, False)
            while time.monotonic() < t_end:
                try:
                    if conn.evaluate("document.readyState", 5) == "complete":
                        break
                except cdp.CdpError:
                    pass
                time.sleep(0.05)
            self._refresh_title(rec, force=True)
        except BaseException:
            conn.close()
            raise
        self.pages[wid] = rec
        return wid

    def close(self, window, timeout_s: float = 3.0) -> bool:
        """Ask the page's browser to close (Browser.close) and forget the page. True when it was asked."""
        rec = self.pages.pop(int(window), None)
        if rec is None:
            return False
        asked = False
        if not rec.conn.closed:
            try:
                rec.conn.call("Browser.close", timeout=timeout_s)
                asked = True
            except Exception:
                pass
        rec.closed = True
        rec.conn.close()
        return asked

    def close_all(self) -> None:
        for wid in list(self.pages):
            self.close(wid)

    # ---------------------------------------------------------------- viewport
    def _metrics(self, rec: PageRecord, width, height, dpr, mobile) -> None:
        rec.conn.call("Emulation.setDeviceMetricsOverride",
                      {"width": int(width), "height": int(height), "deviceScaleFactor": float(dpr), "mobile": bool(mobile)})
        rec.width, rec.height, rec.dpr, rec.mobile = int(width), int(height), float(dpr), bool(mobile)

    def viewport(self, window) -> dict:
        rec = self.get(window)
        return {"width": rec.width, "height": rec.height, "dpr": rec.dpr, "mobile": rec.mobile}

    def set_viewport(self, window, width: int, height: int, dpr: float | None = None, mobile: bool | None = None) -> dict:
        """Set the page's viewport (CSS px), device pixel ratio and mobile flag, and wait until it has laid out
        and drawn at that size. Returns what the page reports."""
        rec = self.live(window)
        for v, name in ((width, "width"), (height, "height")):
            if not 16 <= int(v) <= MAX_SIDE:
                raise UsageError.about("screenshot", f"viewport {name} is 16 to {MAX_SIDE} CSS px, not {v!r}")
        d = rec.dpr if dpr is None else float(dpr)
        if not 0.25 <= d <= 8:
            raise UsageError.about("launch", f"a device pixel ratio is 0.25 to 8, not {dpr!r}")
        with rec.lock:
            self._metrics(rec, width, height, d, rec.mobile if mobile is None else mobile)
        m = rec.conn.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => "
                              "r([innerWidth, innerHeight, devicePixelRatio]))))", 10)
        return {"css": [m[0], m[1]], "dpr": m[2], "px": [round(rec.width * rec.dpr), round(rec.height * rec.dpr)]}

    # ---------------------------------------------------------------- describing
    def _refresh_title(self, rec: PageRecord, force: bool = False) -> None:
        if rec.closed or (not force and time.monotonic() - rec._title_at < 0.5):
            return
        try:
            info = rec.conn.evaluate("[document.title, location.href]", 3)
            rec.title, rec.url = str(info[0] or ""), str(info[1] or rec.url)
            rec._title_at = time.monotonic()
        except Exception:
            pass

    def describe(self, window) -> dict:
        rec = self.get(window)
        self._refresh_title(rec)
        w, h = round(rec.width * rec.dpr), round(rec.height * rec.dpr)
        alive = not (rec.closed or rec.conn.closed)
        d = {"handle": rec.id, "title": rec.title or rec.url, "process": rec.process, "pid": rec.pid, "class": CLASS,
             "minimized": False, "foreground": False, "rect": [0, 0, w, h], "client_rect_in_frame": [0.0, 0.0, 1.0, 1.0],
             "occluded_fraction": 0.0, "offscreen_fraction": 0.0, "capturable_now": alive,
             "display_refresh_hz": REFRESH_HZ, "headless": True, "url": rec.url,
             "viewport": {"width": rec.width, "height": rec.height, "dpr": rec.dpr, "mobile": rec.mobile},
             "browser": rec.browser}
        if not alive:
            d["note"] = "the headless page has closed"
        return d

    def list_windows(self, query: str | None = None) -> list[dict]:
        q = (query or "").lower()
        out = []
        for wid in list(self.pages):
            try:
                d = self.describe(wid)
            except TargetError:
                continue
            if d["capturable_now"] and (not q or q in d["title"].lower() or q in d["process"].lower()
                                        or q in d["url"].lower()):
                out.append(d)
        return out

    def window_exists(self, window) -> bool:
        rec = self.pages.get(int(window))
        return bool(rec) and not (rec.closed or rec.conn.closed)

    def is_minimized(self, window) -> bool:
        return False

    def window_title(self, window) -> str:
        return self.describe(window)["title"]

    def window_class(self, window) -> str:
        self.get(window)
        return CLASS

    def window_pid(self, window) -> int:
        return int(self.get(window).pid or 0)

    def window_state(self, window) -> dict:
        return {"exists": self.window_exists(window), "minimized": False, "occluded": 0.0, "offscreen": 0.0}

    def out_of_reach(self, window) -> bool:
        return False

    def frame_rect(self, window) -> tuple[int, int, int, int]:
        rec = self.get(window)
        return 0, 0, round(rec.width * rec.dpr), round(rec.height * rec.dpr)

    def restored_size(self, window) -> tuple[int, int]:
        return tuple(self.frame_rect(window)[2:])

    def is_console_window(self, window) -> bool:
        return False

    client_screen_rect = content_screen_rect = frame_rect

    def offscreen_fraction(self, window) -> float:
        return 0.0

    def monitor_of(self, window) -> None:
        return None

    def display_refresh_hz(self, window=None) -> int:
        return REFRESH_HZ

    # ---------------------------------------------------------------- what a page has no use for
    def _unchanged(self, window, what: str) -> dict:
        d = self.describe(window)
        d["note"] = NO_DESKTOP.format(what=what)
        return d

    def restore_no_focus(self, window) -> dict:
        return self._unchanged(window, "restore")

    def send_to_back(self, window) -> dict:
        return self._unchanged(window, "send to the back")

    def park_offscreen(self, window) -> dict:
        return self._unchanged(window, "park")

    def unpark(self, window) -> dict:
        return self._unchanged(window, "unpark")

    def move_window(self, window, rect, behind=None) -> bool:
        return False

    def show_no_focus(self, window) -> None:
        return None

    def elements(self, window, limit=400, spec=None):
        """None: a headless page has no desktop controls (UI Automation); its elements come from the page."""
        self.get(window)
        return []

    def find_elements(self, window, spec):
        return self.elements(window)

    # ---------------------------------------------------------------- pictures
    def screenshot(self, window, full_page: bool = False) -> np.ndarray:
        """The page as it is now, from Page.captureScreenshot (PNG: exact pixels), BGR. full_page: the whole
        document, past the bottom and right of the viewport."""
        import cv2
        rec = self.live(window)
        params = {"format": "png", "fromSurface": True}
        if full_page:
            m = rec.conn.call("Page.getLayoutMetrics")
            size = m.get("cssContentSize") or m.get("contentSize") or {}
            w = max(1, min(MAX_SIDE, int(np.ceil(size.get("width") or rec.width))))
            h = max(1, min(MAX_SIDE, int(np.ceil(size.get("height") or rec.height))))
            params.update(captureBeyondViewport=True, clip={"x": 0, "y": 0, "width": w, "height": h, "scale": 1})
        r = rec.conn.call("Page.captureScreenshot", params, timeout=30)
        img = cv2.imdecode(np.frombuffer(base64.b64decode(r.get("data") or ""), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ClipError("the headless browser returned no picture")
        return img

    def presented(self, window, frames: int = 2, timeout: float = 5.0) -> None:
        """Wait until the page has run ``frames`` animation frames (what it was told has been drawn)."""
        rec = self.live(window)
        rec.conn.evaluate("new Promise(r => { let n = %d; const f = () => (--n <= 0 ? r(0) : requestAnimationFrame(f));"
                          " requestAnimationFrame(f); })" % max(1, frames), timeout)

    def open_capture(self, window, on_frame, on_closed=None, fps=None, exact: bool = False) -> Screencast:
        return Screencast(self, self.live(window), on_frame, on_closed, self._clock, exact)

    # ---------------------------------------------------------------- input
    def key_code(self, key) -> int:
        return key_event(key)[2]

    def post_key(self, window, key, hold_ms: int = 30) -> None:
        """A key press dispatched to the page (no focus needed)."""
        k, code, vk, text = key_event(key)
        rec = self.live(window)
        down = {"type": "keyDown" if text else "rawKeyDown", "key": k, "code": code, "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk}
        if text:
            down.update(text=text, unmodifiedText=text)
        rec.conn.call("Input.dispatchKeyEvent", down)
        if hold_ms:
            time.sleep(min(1.0, hold_ms / 1000.0))
        rec.conn.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": k, "code": code, "windowsVirtualKeyCode": vk,
                                                 "nativeVirtualKeyCode": vk})

    def click(self, window, x: float, y: float, button: str = "left", count: int = 1) -> dict:
        """A mouse click at (x, y) in page px (px of the captured page), dispatched to the page."""
        rec = self.live(window)
        if button not in ("left", "middle", "right"):
            raise UsageError.about("hooks", f'a click\'s button is "left", "middle" or "right", not {button!r}')
        w, h = rec.width * rec.dpr, rec.height * rec.dpr
        if not (0 <= x < w and 0 <= y < h):
            raise UsageError.about("hooks", f"a click is in page px inside the viewport (0-{w:g} x 0-{h:g}), not "
                                   f"[{x:g}, {y:g}]")
        cx, cy = x / rec.dpr, y / rec.dpr
        base = {"x": cx, "y": cy}
        rec.conn.call("Input.dispatchMouseEvent", {**base, "type": "mouseMoved"})
        for n in range(1, max(1, int(count)) + 1):
            rec.conn.call("Input.dispatchMouseEvent", {**base, "type": "mousePressed", "button": button, "clickCount": n})
            rec.conn.call("Input.dispatchMouseEvent", {**base, "type": "mouseReleased", "button": button, "clickCount": n})
        return {"page_px": [x, y], "page_css": [round(cx, 2), round(cy, 2)], "button": button}

    # ---------------------------------------------------------------- finding pages
    def matches(self, target: dict) -> list[dict]:
        """Pages a {"title"} / {"process"} target names, with the same rules as for windows."""
        title = (target.get("title") or "").lower()
        proc = (target.get("process") or "").lower()
        if not title and not proc:
            return []
        return [w for w in self.list_windows()
                if (not title or title in w["title"].lower()) and (not proc or proc in w["process"].lower())]


def no_sandbox_needed() -> bool:
    """Chromium refuses to start as root with its sandbox on (a container usually runs as root)."""
    return hasattr(os, "geteuid") and os.geteuid() == 0


def small_shm() -> bool:
    """/dev/shm is small (a container's default is 64 MB), where Chromium's shared memory runs out."""
    try:
        st = os.statvfs("/dev/shm")
        return st.f_frsize * st.f_blocks < 512 * 2 ** 20
    except (AttributeError, OSError):
        return False


pages = HeadlessPages()
