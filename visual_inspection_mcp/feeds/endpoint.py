"""The loopback endpoint: where a sender pushes samples. Off unless the server's owner allows ``feeds``.

One port serves both ways in:
  - TCP JSON lines: the first line is ``{"feed": capture_id, "token": ...}``; then one sample a line, binary
    blocks after their descriptor line. The endpoint answers the hello, pings and refusals on the same socket.
  - HTTP POST ``/feed/<capture_id>`` with header ``X-Feed-Token`` (or a hello line first in the body): the body
    is the same stream as on TCP. The answer is JSON: accepted, refused, pongs.

Safety:
  - It listens on 127.0.0.1 only, never on another interface.
  - Each feed has its own random token, compared in constant time; anything without it is refused and logged.
  - HTTP requests must name a loopback host (``Host``), which stops DNS-rebinding pages. A browser request
    from another origin is refused; CORS preflight is answered only for loopback origins (http or https on
    localhost, 127.0.0.1 or [::1], any port) and for ``null``, the origin a page opened from a file has. The
    token is still required, so a sandboxed page elsewhere that also sends ``null`` gets nowhere without it.
  - At most MAX_CONNECTIONS connections per port; every feed has caps on rate and size (store.py).

The port is random unless the feed is opened with ``port`` or the server's environment sets
VISUAL_INSPECTION_FEED_PORT. Feeds opened without a port share the listener of the first; a listener
closes when its last feed closes, expires or is released, and at server stop.
"""
from __future__ import annotations

import hmac
import json
import logging
import re
import socket
import threading
import time
from urllib.parse import urlsplit

from .. import config
from ..clips import ClipError, iso
from .store import MAX_BLOCK, MAX_LINE, Feed, LimitHit, SampleError

log = logging.getLogger("visual_inspection_mcp")

HOST = "127.0.0.1"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1", "[::1]")
MAX_CONNECTIONS = 32
MAX_HEADERS = 16 * 1024
MAX_BODY_JSON = 8 * 1024 * 1024
IDLE_S = 900.0                 # a connection that sends nothing this long is closed
POLL_S = 0.25                  # how often a blocked read looks whether the endpoint is closing
JOIN_S = 3.0
LINGER_S = 1.0                 # after a refusal, what the sender still sends is read and dropped this long
_HTTP = re.compile(rb"^(GET|POST|PUT|OPTIONS|HEAD|DELETE|PATCH|CONNECT|TRACE) (\S+) HTTP/(1\.[01])\r?$")
REASONS = {200: "OK", 204: "No Content", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden",
           404: "Not Found", 405: "Method Not Allowed", 410: "Gone", 411: "Length Required",
           413: "Payload Too Large", 429: "Too Many Requests", 431: "Request Header Fields Too Large"}

_lock = threading.Lock()
_listeners: dict[int, "Listener"] = {}
_default: list = [None]          # the port feeds opened without one share


class Closed(Exception):
    """The connection or the endpoint is closing."""


def env_port() -> int | None:
    raw = config.env("FEED_PORT")
    if not raw:
        return None
    try:
        p = int(raw)
    except ValueError:
        raise ClipError(f"{config.name('FEED_PORT')}={raw!r} is not a port number") from None
    if not 1 <= p <= 65535:
        raise ClipError(f"{config.name('FEED_PORT')}={p} is not a port number (1-65535)")
    return p


def origin_allowed(origin: str | None) -> bool:
    """A browser's Origin that may post: none (not a browser), "null" (a page opened from a file), or http(s)
    on a loopback host."""
    if origin is None:
        return True
    o = origin.strip()
    if o == "null":
        return True
    try:
        u = urlsplit(o)
    except ValueError:
        return False
    return u.scheme in ("http", "https") and (u.hostname or "") in ("localhost", "127.0.0.1", "::1") and not u.path.strip("/")


def host_allowed(host: str | None) -> bool:
    if not host:
        return False
    h = host.strip().lower()
    if h.startswith("["):
        name = h.split("]")[0] + "]"
    else:
        name = h.rsplit(":", 1)[0] if h.count(":") == 1 else h
    return name in LOOPBACK_HOSTS


class Listener:
    def __init__(self, port: int):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):       # no other program may bind the same port beside it
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            s.bind((HOST, port))
        except OSError as e:
            s.close()
            raise ClipError(f"cannot listen on {HOST}:{port} ({e.strerror or e}): another program may use that port; "
                            "leave port out for a random free one") from None
        s.listen(16)
        s.settimeout(POLL_S)
        self.sock, self.port = s, s.getsockname()[1]
        self.feeds: dict[str, Feed] = {}
        self.conns: set[Conn] = set()
        self.since = time.time()
        self.stopped = False
        self.refused = 0
        self.thread = threading.Thread(target=self._accept, daemon=True, name=f"feed-endpoint-{self.port}")
        self.thread.start()
        log.info("feed endpoint opened on %s:%d", HOST, self.port)

    def _accept(self) -> None:
        while not self.stopped:
            try:
                c, addr = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if self.stopped:
                c.close()
                break
            try:   # replies (pongs) are tiny; without this, Nagle plus delayed ACK holds them for ms on Linux,
                c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # which skews round-trip sync points
            except OSError:
                pass
            with _lock:
                full = len(self.conns) >= MAX_CONNECTIONS
            if full or addr[0] != HOST:
                self.refused += 1
                log.warning("feed endpoint %s:%d refused a connection from port %s: %s", HOST, self.port, addr[1],
                            "too many connections" if full else "not loopback")
                c.close()
                continue
            conn = Conn(self, c, addr)
            with _lock:
                self.conns.add(conn)
            conn.thread.start()

    def find(self, key) -> Feed | None:
        with _lock:
            f = self.feeds.get(str(key))
            if f is None:
                f = next((x for x in self.feeds.values() if x.name == key), None)
        return f

    def reject(self, conn: "Conn", why: str) -> None:
        self.refused += 1
        log.warning("feed endpoint %s:%d refused %s from port %s: %s", HOST, self.port,
                    "an HTTP request" if conn.http else "a connection", conn.addr[1], why)

    def close(self) -> None:
        self.stopped = True
        try:
            self.sock.close()
        except OSError:
            pass
        with _lock:
            conns = list(self.conns)
        for c in conns:
            c.close()
        if self.thread is not threading.current_thread():
            self.thread.join(JOIN_S)
        for c in conns:
            if c.thread is not threading.current_thread():
                c.thread.join(JOIN_S)
        log.info("feed endpoint %s:%d closed", HOST, self.port)

    def info(self) -> dict:
        with _lock:
            return {"host": HOST, "port": self.port, "feeds": sorted(self.feeds), "connections": len(self.conns),
                    "refused": self.refused, "since": iso(self.since)}


class Conn:
    """One connection: TCP JSON lines, or HTTP requests (kept alive)."""

    def __init__(self, lst: Listener, sock: socket.socket, addr):
        self.lst, self.sock, self.addr = lst, sock, addr
        sock.settimeout(POLL_S)
        self.buf = bytearray()
        self.feed: Feed | None = None
        self.http = False
        self.closed = False
        self.last_data = time.monotonic()
        self.thread = threading.Thread(target=self.run, daemon=True, name=f"feed-conn-{lst.port}-{addr[1]}")

    # ---- reading
    def _more(self) -> None:
        while True:
            if self.closed or self.lst.stopped:
                raise Closed()
            if self.feed is not None and not self.feed.is_open:
                raise Closed()
            try:
                got = self.sock.recv(65536)
            except socket.timeout:
                if time.monotonic() - self.last_data > IDLE_S:
                    raise Closed()
                continue
            except OSError:
                raise Closed() from None
            if not got:
                raise Closed()
            self.last_data = time.monotonic()
            self.buf += got
            return

    def readline(self, limit: int) -> bytes:
        while True:
            k = self.buf.find(b"\n")
            if k >= 0:
                line = bytes(self.buf[:k])
                del self.buf[:k + 1]
                return line[:-1] if line.endswith(b"\r") else line
            if len(self.buf) > limit:
                raise SampleError(f"a line longer than {limit} bytes")
            self._more()

    def read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            self._more()
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def send(self, data: bytes) -> None:
        try:
            self.sock.sendall(data)
        except OSError:          # a sender that does not read its socket loses the replies, not the server
            pass

    def say(self, obj: dict) -> None:
        self.send((json.dumps(obj) + "\n").encode())

    def close(self) -> None:
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    # ---- the two ways in
    def run(self) -> None:
        try:
            first = self.readline(MAX_HEADERS)
            if _HTTP.match(first):
                self.http = True
                self._http(first)
            else:
                self._tcp(first)
        except Closed:
            pass
        except SampleError as e:        # a line over the size limit: the stream cannot be followed further
            if self.http:
                self._respond(413 if "longer than" in str(e) else 400, {"error": str(e)}, keep=False)
            else:
                self.say({"error": str(e)})
        except Exception as e:      # a connection's failure must not touch the server
            log.warning("feed endpoint %s:%d: a connection failed: %r", HOST, self.lst.port, e)
        finally:
            if not (self.closed or self.lst.stopped):
                self._linger()
            self.close()
            with _lock:
                self.lst.conns.discard(self)

    def _linger(self) -> None:
        """End a connection this side decided to end (a refusal, a cap) without a reset: stop sending, then
        read and drop what the sender still sends for a moment, so it can read the last reply first."""
        try:
            self.sock.shutdown(socket.SHUT_WR)
        except OSError:
            return
        end = time.monotonic() + LINGER_S
        while time.monotonic() < end and not (self.closed or self.lst.stopped):
            try:
                if not self.sock.recv(65536):
                    return
            except socket.timeout:
                continue
            except OSError:
                return

    def _auth(self, key, token) -> tuple[Feed | None, str, int]:
        """The feed a sender names, if its token is right: (feed, "", 200) or (None, why, HTTP status)."""
        f = self.lst.find(key) if isinstance(key, str) and key else None
        if f is None:
            return None, f"no open feed {str(key)[:40]!r} on this port", 404
        if not isinstance(token, str) or not f.token or not hmac.compare_digest(token.encode(), f.token.encode()):
            return None, f"wrong or missing token for feed {f.id}", 401
        if not f.is_open:
            return None, f"feed {f.id} is {f.state}", 410
        return f, "", 200

    def _tcp(self, first: bytes) -> None:
        try:
            hello = json.loads(first)
        except ValueError:
            hello = None
        if not isinstance(hello, dict):
            self.lst.reject(self, "the first line is not a JSON hello")
            self.say({"error": 'the first line must be {"feed": capture_id, "token": ...}; see help("feeds.protocol")'})
            return
        f, why, _ = self._auth(hello.get("feed"), hello.get("token"))
        if f is None:
            self.lst.reject(self, why)
            self.say({"error": "refused: " + why})
            return
        if hello.get("kind") not in (None, f.kind):
            self.lst.reject(self, f"hello says kind {hello.get('kind')!r}, feed {f.id} is {f.kind}")
            self.say({"error": f"feed {f.id} is a {f.kind} feed, not {hello.get('kind')!r}"})
            return
        self.feed = f
        f.counts["connections"] += 1
        self.say({"ok": True, "feed": f.id, "kind": f.kind, "clock": f.clock["mode"], "wall": round(time.time() * 1000, 3)})
        last_err = 0.0
        while True:
            line = self.readline(MAX_LINE)
            ta = time.time()
            if not line.strip():
                continue
            out, errors, final = self._lines(f, line, ta)
            for o in out:
                self.say(o)
            now = time.monotonic()
            if errors and (final or now - last_err > 1.0):      # at most one complaint a second
                last_err = now
                self.say({"error": errors[0], **({"refused": len(errors)} if len(errors) > 1 else {})})
            if final:
                return

    def _lines(self, f: Feed, line: bytes, ta: float, read_block=None) -> tuple[list, list, bool]:
        """One line of the protocol: replies, refusals, and whether the feed takes no more."""
        try:
            obj = json.loads(line)
        except ValueError:
            f.counts["rejected"] += 1
            return [], [f"not JSON: {line[:60]!r}"], False
        objs = obj if isinstance(obj, list) else [obj]
        out, errors = [], []
        for o in objs:
            try:
                r = f.handle(o, ta, len(line) // max(1, len(objs)), read_block or self.read_exact)
                if r:
                    out.append(r)
            except LimitHit as e:
                errors.append(str(e))
                if e.final:
                    return out, errors, True
            except SampleError as e:
                f.counts["rejected"] += 1
                errors.append(str(e))
            except ClipError as e:         # a number out of range in a descriptor
                f.counts["rejected"] += 1
                errors.append(str(e))
        return out, errors, False

    # ---- HTTP
    def _respond(self, code: int, body: dict | None, origin_ok: str | None = None, keep: bool = True,
                 extra: dict | None = None) -> None:
        data = b"" if body is None else json.dumps(body).encode()
        head = [f"HTTP/1.1 {code} {REASONS.get(code, 'OK')}", "Cache-Control: no-store",
                f"Content-Length: {len(data)}", f"Connection: {'keep-alive' if keep else 'close'}"]
        if body is not None:
            head.append("Content-Type: application/json")
        if origin_ok:
            head += [f"Access-Control-Allow-Origin: {origin_ok}", "Vary: Origin"]
        head += [f"{k}: {v}" for k, v in (extra or {}).items()]
        self.send(("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + data)

    def _http(self, first: bytes) -> None:
        line = first
        while True:
            m = _HTTP.match(line)
            if not m:
                self._respond(400, {"error": "not an HTTP request line"}, keep=False)
                return
            method, target, version = m.group(1).decode(), m.group(2).decode("latin-1"), m.group(3).decode()
            headers, size = {}, 0
            while True:
                h = self.readline(MAX_HEADERS)
                size += len(h) + 2
                if size > MAX_HEADERS or len(headers) > 100:
                    self._respond(431, {"error": "headers too large"}, keep=False)
                    return
                if not h:
                    break
                k, _, v = h.decode("latin-1").partition(":")
                headers[k.strip().lower()] = v.strip()
            keep = version == "1.1" and headers.get("connection", "").lower() != "close"
            if not self._request(method, target, headers, keep):
                return
            if not keep:
                return
            line = self.readline(MAX_HEADERS)
            while not line:                # blank lines between requests are allowed
                line = self.readline(MAX_HEADERS)

    def _request(self, method: str, target: str, headers: dict, keep: bool) -> bool:
        """Answer one request. False: the connection is to be closed."""
        origin = headers.get("origin")
        allow = origin.strip() if origin is not None and origin_allowed(origin) else None
        if not host_allowed(headers.get("host")):
            self._drain_body(headers)
            self.lst.reject(self, f"Host {headers.get('host')!r} is not a loopback name")
            self._respond(403, {"error": "the Host must be 127.0.0.1, localhost or [::1]"}, keep=False)
            return False
        if origin is not None and allow is None:
            self._drain_body(headers)
            self.lst.reject(self, f"origin {origin[:60]!r} is not a loopback origin")
            self._respond(403, {"error": "only pages on a loopback origin (localhost, 127.0.0.1, [::1]) or opened "
                                         "from a file may post to a feed"}, keep=False)
            return False
        path = urlsplit(target).path
        if method == "OPTIONS":
            extra = {"Access-Control-Allow-Methods": "POST, OPTIONS",
                     "Access-Control-Allow-Headers": "Content-Type, X-Feed-Token, Authorization",
                     "Access-Control-Max-Age": "600"}
            if headers.get("access-control-request-private-network", "").lower() == "true" and allow:
                extra["Access-Control-Allow-Private-Network"] = "true"
            self._respond(204, None, allow, keep, extra)
            return True
        if method != "POST":
            self._drain_body(headers)
            self._respond(405, {"error": "POST samples to /feed/<capture_id>; see help(\"feeds.protocol\")"}, allow, keep,
                          {"Allow": "POST, OPTIONS"})
            return True
        if "chunked" in headers.get("transfer-encoding", "").lower():
            self._respond(411, {"error": "send a Content-Length (a whole body), not chunked encoding"}, allow, keep=False)
            return False
        try:
            n = int(headers.get("content-length", ""))
        except ValueError:
            self._respond(411, {"error": "Content-Length is required"}, allow, keep=False)
            return False
        key = path.rstrip("/").split("/")[-1] if path.startswith("/feed/") else None
        token = headers.get("x-feed-token") or (headers.get("authorization", "")[7:]
                                                if headers.get("authorization", "").lower().startswith("bearer ") else None)
        f = self.lst.find(key) if key else None
        cap = MAX_BODY_JSON + (MAX_BLOCK.get(f.kind, 0) if f is not None else max(MAX_BLOCK.values()))
        if n < 0 or n > cap:
            self._respond(413, {"error": f"a request body may be at most {cap} bytes"}, allow, keep=False)
            return False
        body = self.read_exact(n)
        ta = time.time()
        reader = _Body(body)
        if key is None or token is None:         # a hello line first in the body
            try:
                hello = json.loads(reader.readline(MAX_LINE) or b"null")
            except (ValueError, SampleError):
                hello = None
            if not isinstance(hello, dict):
                self.lst.reject(self, "no token")
                self._respond(401, {"error": "give the token: header X-Feed-Token, or a first body line "
                                             '{"feed": capture_id, "token": ...}'}, allow, keep)
                return True
            key, token = key or hello.get("feed"), token or hello.get("token")
        f, why, code = self._auth(key, token)
        if f is None:
            self.lst.reject(self, why)
            self._respond(code, {"error": "refused: " + why}, allow, keep)
            return True
        self.feed = f
        accepted0 = f.counts["accepted"]
        pongs, errors, final = [], [], False
        while not final:
            line = reader.readline(MAX_LINE)
            if line is None:
                break
            if not line.strip():
                continue
            out, errs, final = self._lines(f, line, ta, reader.read_exact)
            pongs += out
            errors += errs
        accepted = f.counts["accepted"] - accepted0
        code = 200 if accepted or not errors else (410 if final else 429 if any(e.startswith("rate limit") for e in errors) else 400)
        body = {"ok": code == 200, "accepted": accepted, "refused": len(errors), "wall": round(time.time() * 1000, 3)}
        if pongs:
            body["pongs"] = pongs
        if errors:
            body["errors"] = errors[:3]
        self._respond(code, body, allow, keep)
        return True

    def _drain_body(self, headers: dict) -> None:
        try:
            n = int(headers.get("content-length", "0") or 0)
        except ValueError:
            n = 0
        if 0 < n <= MAX_BODY_JSON:
            self.read_exact(n)


class _Body:
    """A request body read like the TCP stream."""

    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def readline(self, limit: int) -> bytes | None:
        if self.pos >= len(self.data):
            return None
        k = self.data.find(b"\n", self.pos)
        end = len(self.data) if k < 0 else k
        if end - self.pos > limit:
            raise SampleError(f"a line longer than {limit} bytes")
        line = self.data[self.pos:end]
        self.pos = end + 1
        return line[:-1] if line.endswith(b"\r") else line

    def read_exact(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise SampleError(f"the body ends {self.pos + n - len(self.data)} bytes short of a block")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out


# ------------------------------------------------------------------ the registry

def attach(f: Feed, port: int | None) -> Listener:
    """Put a feed on a listener: the one on ``port`` (or VISUAL_INSPECTION_FEED_PORT), or the shared random one."""
    want = port or env_port()
    with _lock:
        lst = _listeners.get(want) if want else _default[0]
        if lst is not None and lst.stopped:
            lst = None
    if lst is None:
        lst = Listener(want or 0)
        with _lock:
            _listeners[lst.port] = lst
            if not want:
                _default[0] = lst
    with _lock:
        lst.feeds[f.id] = f
    f.listener, f.port = lst, lst.port
    return lst


def detach(f: Feed, why: str = "") -> None:
    """Take a feed off its listener, close its connections, and close the listener when it was the last."""
    lst = f.listener
    f.listener = None
    if lst is None:
        return
    with _lock:
        lst.feeds.pop(f.id, None)
        mine = [c for c in lst.conns if c.feed is f]
        last = not lst.feeds
        if last:
            _listeners.pop(lst.port, None)
            if _default[0] is lst:
                _default[0] = None
    for c in mine:
        c.close()
    for c in mine:
        if c.thread is not threading.current_thread():
            c.thread.join(JOIN_S)
    if last:
        lst.close()


def open_endpoints() -> list[dict]:
    with _lock:
        lsts = [x for x in _listeners.values() if not x.stopped]
    return [x.info() for x in lsts]


def close_all() -> None:
    with _lock:
        lsts = list(_listeners.values())
        _listeners.clear()
        _default[0] = None
    for x in lsts:
        x.close()


def threads_alive() -> list[str]:
    """Names of endpoint threads still running (for tests: nothing may be left after a close)."""
    return [t.name for t in threading.enumerate() if t.name.startswith(("feed-endpoint-", "feed-conn-")) and t.is_alive()]
