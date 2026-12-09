"""Chrome DevTools Protocol, just enough: evaluate JavaScript in a page and read element positions.

Standard library only (a small WebSocket client over a socket). It talks to a Chrome that was started
with --remote-debugging-port, which the launch tool does for the browsers it opens; the port is local
and the profile is a throwaway one. Every connection goes to 127.0.0.1 and the port that was asked for,
whatever the endpoint itself answers, and the whole thing is off when the "devtools" capability is denied.
"""
from __future__ import annotations

import base64
import json
import os
import socket
import struct
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from . import policy
from .clips import ClipError

MAX_MESSAGE_BYTES = 64 * 1024 * 1024      # one DevTools message; more than that is refused, not buffered


class CdpError(ClipError):
    pass


def port_of_profile(profile: Path, wait_s: float = 5.0) -> int:
    """The debugging port Chrome chose, which it writes to DevToolsActivePort in its profile folder."""
    f = Path(profile) / "DevToolsActivePort"
    t_end = time.monotonic() + wait_s
    while True:
        try:
            return int(f.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            if time.monotonic() >= t_end:
                raise CdpError("this browser has no DevTools port (it was not started with --remote-debugging-port; "
                               "open it with the launch tool, devtools=true)") from None
            time.sleep(0.05)


def _port(port) -> int:
    try:
        n = int(port)
    except (TypeError, ValueError):
        n = 0
    if isinstance(port, bool) or not 1 <= n <= 65535:
        raise CdpError(f"a DevTools port is a number from 1 to 65535, not {port!r}")
    return n


def targets(port: int) -> list[dict]:
    port = _port(port)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # never through a proxy
        with opener.open(f"http://127.0.0.1:{port}/json/list", timeout=3) as r:
            return json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError) as e:
        raise CdpError(f"no DevTools endpoint on 127.0.0.1:{port}: {e}") from e


class _WebSocket:
    def __init__(self, url: str, timeout: float = 10.0, port: int | None = None):
        """Only the path of ``url`` is used. The connection always goes to the loopback address, and to
        ``port`` when given: the URL comes from whatever answered on the port, and must not be able to
        send this client to another host."""
        u = urlparse(url)
        host, port = "127.0.0.1", _port(port or u.port or 80)
        path = u.path if u.path.startswith("/") and "\r" not in u.path and "\n" not in u.path and " " not in u.path else None
        if path is None:
            raise CdpError("DevTools gave a WebSocket address this client will not use")
        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        # no Origin header: Chrome refuses DevTools connections that carry one it was not told to allow
        self.sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise CdpError("DevTools closed the connection during the handshake")
            head += chunk
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise CdpError("DevTools refused the WebSocket: " + head.split(b"\r\n", 1)[0].decode(errors="replace"))
        self.buf = head.split(b"\r\n\r\n", 1)[1]

    def _read(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise CdpError("DevTools closed the connection")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send(self, text: str, opcode: int = 1) -> None:
        data = text.encode("utf-8") if isinstance(text, str) else text
        n = len(data)
        head = bytes([0x80 | opcode]) + (bytes([0x80 | n]) if n < 126 else
                                         bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else
                                         bytes([0x80 | 127]) + struct.pack(">Q", n))
        mask = os.urandom(4)
        body = bytes(b ^ mask[i % 4] for i, b in enumerate(data)) if n < 4096 else _mask(data, mask)
        self.sock.sendall(head + mask + body)

    def recv(self) -> str:
        parts, total = [], 0
        while True:
            b0, b1 = self._read(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            total += n
            if total > MAX_MESSAGE_BYTES:       # the length is the peer's word: never buffer on its say-so
                self.close()
                raise CdpError(f"DevTools sent a message of more than {MAX_MESSAGE_BYTES // 2 ** 20} MB; the connection "
                               "was closed (return less from the page, e.g. not a whole data URL)")
            mask = self._read(4) if b1 & 0x80 else None
            data = self._read(n)
            if mask:
                data = _mask(data, mask)
            op = b0 & 0x0F
            if op == 8:
                raise CdpError("DevTools closed the connection")
            if op == 9:
                self.send(data, 10)
                continue
            if op == 10:
                continue
            parts.append(data)
            if b0 & 0x80:
                return b"".join(parts).decode("utf-8", errors="replace")

    def close(self) -> None:
        try:
            self.send(b"", 8)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def _mask(data: bytes, mask: bytes) -> bytes:
    import numpy as np
    a = np.frombuffer(data, np.uint8)
    return (a ^ np.resize(np.frombuffer(mask, np.uint8), len(a))).tobytes()


def pick_page(pages: list[dict], window_title: str | None) -> dict:
    """Of several page targets, the one the window shows. A browser window's title is its page's title
    (app mode) or "<page title> - <browser name>"; a page without a title shows its URL. Falls back to the
    first target, which is the one opened last, when the title settles nothing."""
    if len(pages) == 1 or not window_title:
        return pages[0]
    wt_ = window_title.strip().lower()

    def score(t):
        title, url = (t.get("title") or "").strip().lower(), (t.get("url") or "").strip().lower()
        if title and title == wt_:
            return 3
        if title and wt_.startswith(title + " - "):
            return 2
        for u in filter(None, (url, url.split("://", 1)[-1])):     # an untitled page shows its address
            if wt_ == u or wt_.startswith(u + " - "):
                return 1
        return 0
    best = max(pages, key=score)                         # max keeps the first of equals
    return best if score(best) else pages[0]


class Connection:
    """A DevTools connection to one target that stays open and takes events as well as answers.

    A reader thread reads every message: an answer wakes the call that waits for it, an event goes to the
    handlers registered with ``on`` (called on the reader thread, so they must be quick or hand the work
    on). Used by the headless page provider, which keeps one per page for the page's whole life: the
    device metrics it sets last only as long as the connection that set them.
    """

    def __init__(self, port: int, ws_path: str, timeout: float = 15.0):
        policy.require("devtools")
        self.port = _port(port)
        self.ws = _WebSocket(ws_path, timeout, self.port)
        self.ws.sock.settimeout(None)               # the reader blocks; calls time out on their own events
        self._send_lock = threading.Lock()
        self._lock = threading.Lock()
        self._n = 0
        self._waiting: dict[int, list] = {}         # id -> [Event, message]
        self._handlers: dict[str, list] = {}
        self.closed = False
        self.close_reason = ""
        self._reader = threading.Thread(target=self._read_loop, daemon=True, name="cdp-reader")
        self._reader.start()

    def on(self, event: str, handler) -> None:
        with self._lock:
            self._handlers.setdefault(event, []).append(handler)

    def off(self, event: str, handler) -> None:
        with self._lock:
            hs = self._handlers.get(event) or []
            if handler in hs:
                hs.remove(handler)

    def send(self, method: str, params: dict | None = None) -> int:
        """Send without waiting for the answer (an acknowledgement nobody reads). Returns the message id."""
        if self.closed:
            raise CdpError(f"{method}: the DevTools connection is closed ({self.close_reason or 'closed'})")
        with self._lock:
            self._n += 1
            n = self._n
        with self._send_lock:
            try:
                self.ws.send(json.dumps({"id": n, "method": method, "params": params or {}}))
            except OSError as e:
                raise CdpError(f"{method}: the DevTools connection failed: {e}") from e
        return n

    def call(self, method: str, params: dict | None = None, timeout: float = 15.0) -> dict:
        if self.closed:
            raise CdpError(f"{method}: the DevTools connection is closed ({self.close_reason or 'closed'})")
        ev = threading.Event()
        with self._lock:
            self._n += 1
            n = self._n
            slot = self._waiting[n] = [ev, None]
        try:
            with self._send_lock:
                self.ws.send(json.dumps({"id": n, "method": method, "params": params or {}}))
        except OSError as e:
            with self._lock:
                self._waiting.pop(n, None)
            raise CdpError(f"{method}: the DevTools connection failed: {e}") from e
        if not ev.wait(timeout):
            with self._lock:
                self._waiting.pop(n, None)
            raise CdpError(f"{method} did not answer in {timeout:g} s")
        m = slot[1]
        if m is None:
            raise CdpError(f"{method}: the DevTools connection closed ({self.close_reason or 'closed'})")
        if "error" in m:
            raise CdpError(f"{method}: {m['error'].get('message')}")
        return m.get("result", {})

    def evaluate(self, expression: str, timeout: float = 15.0):
        r = self.call("Runtime.evaluate", {"expression": expression, "awaitPromise": True, "returnByValue": True},
                      timeout)
        if r.get("exceptionDetails"):
            d = r["exceptionDetails"]
            text = (d.get("exception") or {}).get("description") or d.get("text") or "exception"
            raise CdpError("JavaScript failed in the page: " + text.splitlines()[0][:300])
        return (r.get("result") or {}).get("value")

    def _read_loop(self) -> None:
        try:
            while True:
                m = json.loads(self.ws.recv())
                if "id" in m:
                    with self._lock:
                        slot = self._waiting.pop(m["id"], None)
                    if slot is not None:
                        slot[1] = m
                        slot[0].set()
                    continue
                with self._lock:
                    hs = list(self._handlers.get(m.get("method"), ()))
                for h in hs:
                    try:
                        h(m.get("params") or {})
                    except Exception:       # one bad handler must not end the connection
                        pass
        except (CdpError, OSError, ValueError) as e:
            self.close_reason = self.close_reason or str(e)
        finally:
            self.closed = True
            with self._lock:
                waiting, self._waiting = list(self._waiting.values()), {}
                hs = list(self._handlers.get("__closed__", ()))
            for ev, _m in waiting:
                ev.set()
            for h in hs:
                try:
                    h({})
                except Exception:
                    pass

    def close(self) -> None:
        if not self.closed:
            self.close_reason = "closed by this server"
        self.closed = True
        self.ws.close()


class Page:
    """One page of a Chrome with a DevTools port. Use as a context manager, or call close()."""

    def __init__(self, port: int, match: str | None = None, timeout: float = 15.0, window_title: str | None = None,
                 target_id: str | None = None):
        """match: substring of the page's URL or title. window_title: the title of the browser window the
        caller is looking at; with several pages open (a second tab, a pop-up) the page whose title that
        window shows is chosen, and ``candidates`` says how many pages there were to choose from.
        target_id: exactly this page (a headless page knows its own)."""
        policy.require("devtools")
        port = _port(port)
        pages = [t for t in targets(port) if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
        if target_id:
            pages = [t for t in pages if t.get("id") == target_id]
        if match:
            pages = [t for t in pages if match.lower() in (t.get("url", "") + " " + t.get("title", "")).lower()]
        if not pages:
            raise CdpError(f"no page found on DevTools port {port}" + (f" matching {match!r}" if match else ""))
        self.candidates = len(pages)
        self.port, self.target = port, pick_page(pages, window_title)
        self.ws = _WebSocket(self.target["webSocketDebuggerUrl"], timeout, port)
        self.n = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self.ws.close()

    def call(self, method: str, params: dict | None = None, timeout: float | None = None) -> dict:
        self.n += 1
        if timeout:
            self.ws.sock.settimeout(timeout)
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params or {}}))
        try:
            while True:
                m = json.loads(self.ws.recv())
                if m.get("id") == self.n:
                    if "error" in m:
                        raise CdpError(f"{method}: {m['error'].get('message')}")
                    return m.get("result", {})
        except socket.timeout:
            raise CdpError(f"{method} did not answer in time") from None

    def evaluate(self, expression: str, timeout: float = 15.0):
        """Run JavaScript in the page and return its value (a promise is awaited)."""
        r = self.call("Runtime.evaluate", {"expression": expression, "awaitPromise": True, "returnByValue": True,
                                           "userGesture": False}, timeout)
        if r.get("exceptionDetails"):
            d = r["exceptionDetails"]
            text = (d.get("exception") or {}).get("description") or d.get("text") or "exception"
            raise CdpError("JavaScript failed in the page: " + text.splitlines()[0][:300])
        return (r.get("result") or {}).get("value")

    def frame_presented(self, frames: int = 2, timeout: float = 5.0) -> float:
        """Wait until the page has run that many animation frames from now; returns the wait in ms. After
        two, the frame that held the page's state at the time of the call has been handed to the compositor."""
        return self.evaluate("new Promise(r => { const t = performance.now(); let n = %d;"
                             "const f = () => (--n <= 0 ? r(performance.now() - t) : requestAnimationFrame(f));"
                             "requestAnimationFrame(f); })" % max(1, frames), timeout)

    def metrics(self) -> dict:
        return self.evaluate("({dpr: window.devicePixelRatio, width: window.innerWidth, height: window.innerHeight,"
                             "scroll: [window.scrollX, window.scrollY], url: location.href, title: document.title})")


_FIND_JS = r"""
(() => {
  const q = %s;
  const vis = e => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  let els;
  if (q.selector) { try { els = [...document.querySelectorAll(q.selector)]; }
                    catch (e) { return {error: 'bad selector: ' + e.message}; } }
  else els = [...document.querySelectorAll(q.all ? '*' :
    'a,button,input,select,textarea,img,canvas,svg,video,h1,h2,h3,h4,h5,h6,label,li,[role],[id]')];
  if (q.text) {
    const t = String(q.text).toLowerCase();
    els = els.filter(e => (e.innerText || e.value || e.getAttribute('aria-label') || '').toLowerCase().includes(t));
    els = els.filter(e => !els.some(o => o !== e && e.contains(o)));       // the innermost matches
  }
  if (!q.hidden) els = els.filter(vis);
  const total = els.length;
  if (q.scroll && els[q.index || 0]) els[q.index || 0].scrollIntoView({block: 'center', inline: 'center'});
  const out = els.slice(0, q.limit || 60).map((e, i) => { const r = e.getBoundingClientRect();
    const o = {i, tag: e.tagName.toLowerCase(), rect: [r.left, r.top, r.width, r.height]};
    if (e.id) o.id = e.id;
    if (typeof e.className === 'string' && e.className) o.class = e.className.slice(0, 60);
    const role = e.getAttribute('role'); if (role) o.role = role;
    const text = (e.innerText || e.value || e.getAttribute('aria-label') || e.alt || '').trim();
    if (text) o.text = text.slice(0, 60);
    return o; });
  return {total, elements: out, dpr: window.devicePixelRatio, viewport: [window.innerWidth, window.innerHeight]};
})()
"""


def find_elements(page: Page, spec: dict) -> dict:
    """Elements of the page with their boxes in CSS pixels of the viewport.

    spec: {"selector": css} and/or {"text": substring}; "index", "limit", "hidden" (include invisible),
    "all" (every element, not only the usual interesting ones), "scroll" (bring the indexed one into view).
    """
    res = page.evaluate(_FIND_JS % json.dumps(spec))
    if res is None or res.get("error"):
        raise CdpError((res or {}).get("error") or "the page returned nothing")
    if spec.get("scroll"):
        page.frame_presented(2)
        res = page.evaluate(_FIND_JS % json.dumps({**spec, "scroll": False}))
    return res
