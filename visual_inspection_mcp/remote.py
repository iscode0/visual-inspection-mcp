"""Remote mode: the tools over MCP Streamable HTTP, for an agent that runs somewhere else.

    python -m visual_inspection_mcp --transport http [--port N]      (or VISUAL_INSPECTION_TRANSPORT=http)
    python -m visual_inspection_mcp --new-token                       (rotate the bearer token)

What it does and what it refuses:
  - It binds 127.0.0.1 only. Reaching it from outside is the owner's tunnel or reverse proxy; this server never
    binds a public address. The port is random unless --port or VISUAL_INSPECTION_REMOTE_PORT fixes it.
  - Every request needs ``Authorization: Bearer <token>``, compared in constant time (both sides hashed first, so
    not even the length is told); anything else is a 401. There is no switch to turn this off. The token comes
    from VISUAL_INSPECTION_REMOTE_TOKEN, or from the token file in the data folder, made on the first start (32
    random bytes) and printed once to stderr. It is never written to the log.
  - Host: loopback names, plus the names in VISUAL_INSPECTION_REMOTE_HOSTS (the tunnel's host name) and the host
    of VISUAL_INSPECTION_REMOTE_BASE_URL. Any other Host is a 421, checked before the token. A browser Origin must
    be one of those hosts too (403 otherwise; "null" is refused).
  - The policy switches to the remote profile (policy.py): headless pages on, the desktop off.
  - ``GET /files/<capture_id>/<file>`` serves a picture of a stored capture, with the same token. The capture must
    be in the store and the name one of the files its folder holds (a plain file: no link, no junction, nothing
    reached through one), with a picture's extension. The URL may carry no other segment, and an encoded "/" or
    "\\" is refused. Each pull renews the capture's time to live. ``capture://<capture_id>/<file>`` resources
    serve the same PNG files over MCP itself.
  - In this mode a tool result's picture paths each get a URL beside them ("path" -> "url", "crop_path" ->
    "crop_url"), from VISUAL_INSPECTION_REMOTE_BASE_URL (the public address of the tunnel); without it the URL is
    a path on this server ("/files/...") and the result says how to make it whole.
  - Limits, per token over a sliding minute: VISUAL_INSPECTION_REMOTE_REQUESTS_PER_MIN (300) requests and
    VISUAL_INSPECTION_REMOTE_FILE_MB_PER_MIN (64) MB of pictures, then 429 with Retry-After; also 30 failed
    tokens a minute from one address. VISUAL_INSPECTION_REMOTE_MAX_SESSIONS (8) open MCP sessions (the SDK
    answers 503 beyond it), idle sessions closed after 30 minutes, and VISUAL_INSPECTION_REMOTE_MAX_BODY_KB (1024)
    per request body (413).
  - One log line per request: the remote address (X-Forwarded-For only with VISUAL_INSPECTION_REMOTE_TRUST_PROXY=1,
    its last entry: the one the owner's own proxy added), method, route (the MCP method and tool, or the file),
    status, duration and bytes sent. Never a header, a query string or picture contents. 401, 403, 421, 413 and 429
    are warnings; so are policy refusals (policy.refused).

Why an ASGI gate of its own instead of the SDK's AuthSettings / TokenVerifier: those are the OAuth resource-server
pieces (they need an issuer URL and a resource server URL, and add OAuth metadata routes), and the SDK's custom
routes are not covered by them, so the files route would need a second check anyway. One gate in front of the
whole app checks the host, the token, the rate and the body size for every route the same way. The SDK's own
TransportSecuritySettings is still passed (the same hosts), so the MCP route checks the Host twice.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import socket
import stat
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, urlsplit

from . import config, files, policy
from .clips import CLIP_NAME

log = logging.getLogger("visual_inspection_mcp")

ENDPOINT = "/mcp"
FILES = "/files/"
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
               ".gif": "image/gif"}
FILE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}")
MAX_FILE_BYTES = 64 * 1024 * 1024
LOOPBACK = ("127.0.0.1", "localhost", "::1")
TOKEN_FILE_NAME = "remote_token"
SESSION_IDLE_S = 30 * 60
FAILED_AUTH_PER_MIN = 30
DEFAULTS = {"REQUESTS_PER_MIN": 300, "FILE_MB_PER_MIN": 64, "MAX_SESSIONS": 8, "MAX_BODY_KB": 1024}
INSTRUCTIONS_LINE = "Pictures: fetch `url` (bearer token) or the `capture://` resource."

ENV = {k: config.name("REMOTE_" + k) for k in ("TOKEN", "PORT", "HOSTS", "BASE_URL", "TRUST_PROXY",
                                               *DEFAULTS)}
TRANSPORT_ENV = config.name("TRANSPORT")

STATE: dict = {"on": False}
_rejects: deque = deque(maxlen=50)         # (epoch, status, route) of requests refused at the gate
_lock = threading.Lock()


# ------------------------------------------------------------------ the token

def token_file() -> Path:
    return config.data_dir() / TOKEN_FILE_NAME


def write_token(path: Path | None = None) -> str:
    """A new token (32 random bytes, URL-safe) written to the token file, readable by its owner only where the
    system has such modes. Returns it."""
    path = Path(path or token_file())
    tok = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = os.umask(0o077) if os.name == "posix" else None      # never readable by others, not even for a moment
    try:
        files.write_atomic(path, tok + "\n", encoding="ascii")
    finally:
        if old is not None:
            os.umask(old)
    try:
        os.chmod(path, 0o600)       # POSIX: its owner only. Windows: the data folder's own access rules apply
    except OSError:
        pass
    return tok


def load_token() -> tuple[str, str, bool]:
    """(token, where it came from: "env" | "file", whether it was made just now)."""
    env = (os.environ.get(ENV["TOKEN"]) or "").strip()
    if env:
        if len(env) < 16:
            raise ValueError(f"{ENV['TOKEN']} is too short to be a token (16 characters at least; leave it unset and "
                             "a random one is made)")
        return env, "env", False
    p = token_file()
    try:
        tok = p.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        tok = ""
    if tok:
        return tok, "file", False
    return write_token(p), "file", True


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8", "replace")).digest()


def token_matches(header: str | None, token: str) -> bool:
    """The Authorization header carries this bearer token. Constant time: both sides are hashed, then compared."""
    if not header or not token:
        return False
    scheme, _, given = header.strip().partition(" ")
    if scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(_digest(given.strip()), _digest(token))


# ------------------------------------------------------------------ settings

def _int(key: str, least: int = 1) -> int:
    raw = (os.environ.get(ENV[key]) or "").strip()
    try:
        v = int(raw) if raw else DEFAULTS[key]
    except ValueError:
        raise ValueError(f"{ENV[key]}={raw!r} is not a whole number") from None
    if v < least:
        raise ValueError(f"{ENV[key]}={v} is below {least}")
    return v


def _host_name(value: str) -> str:
    """A host name as configured: a bare name, name:port or a URL, reduced to the lower-case name."""
    v = value.strip().lower()
    if "//" in v:
        v = urlsplit(v).hostname or ""
    elif v.startswith("["):
        v = v[1:].split("]")[0]
    elif v.count(":") == 1:
        v = v.split(":")[0]
    return v.strip().rstrip(".")


@dataclass
class Settings:
    port: int = 0
    hosts: list[str] = field(default_factory=list)
    base_url: str = ""
    trust_proxy: bool = False
    requests_per_min: int = DEFAULTS["REQUESTS_PER_MIN"]
    file_bytes_per_min: int = DEFAULTS["FILE_MB_PER_MIN"] * 1024 * 1024
    max_sessions: int = DEFAULTS["MAX_SESSIONS"]
    max_body: int = DEFAULTS["MAX_BODY_KB"] * 1024

    @classmethod
    def from_env(cls, port: int | None = None) -> "Settings":
        if port is None:
            raw = (os.environ.get(ENV["PORT"]) or "").strip()
            try:
                port = int(raw) if raw else 0
            except ValueError:
                raise ValueError(f"{ENV['PORT']}={raw!r} is not a port number") from None
        if not 0 <= int(port) <= 65535:
            raise ValueError(f"port {port} is not a port number (0 = random, or 1-65535)")
        base = (os.environ.get(ENV["BASE_URL"]) or "").strip().rstrip("/")
        if base.endswith(ENDPOINT):
            base = base[:-len(ENDPOINT)]
        if base and urlsplit(base).scheme not in ("http", "https"):
            raise ValueError(f"{ENV['BASE_URL']} must start with https:// (or http://), not {base!r}")
        hosts = [_host_name(h) for h in (os.environ.get(ENV["HOSTS"]) or "").replace(";", ",").split(",")]
        if base:
            hosts.append(_host_name(base))
        hosts = sorted({h for h in hosts if h and h not in LOOPBACK})
        return cls(port=int(port), hosts=hosts, base_url=base, trust_proxy=config.flag("REMOTE_TRUST_PROXY"),
                   requests_per_min=_int("REQUESTS_PER_MIN"), file_bytes_per_min=_int("FILE_MB_PER_MIN") * 1024 * 1024,
                   max_sessions=_int("MAX_SESSIONS"), max_body=_int("MAX_BODY_KB") * 1024)


def host_ok(header: str | None, hosts: list[str]) -> bool:
    if not header:
        return False
    name = _host_name(header)
    return bool(name) and (name in LOOPBACK or name in hosts)


def origin_ok(origin: str | None, hosts: list[str]) -> bool:
    """A browser's Origin: none (not a browser), or http(s) on a loopback name or an allowed host."""
    if origin is None:
        return True
    try:
        u = urlsplit(origin.strip())
    except ValueError:
        return False
    name = (u.hostname or "").lower()
    return u.scheme in ("http", "https") and bool(name) and (name in LOOPBACK or name in hosts) \
        and not u.path.strip("/")


def transport_security(settings: Settings):
    """The SDK's own Host / Origin check, with the same names as the gate."""
    from mcp.server.transport_security import TransportSecuritySettings
    hosts = ["127.0.0.1", "localhost", "[::1]"] + settings.hosts
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[h for n in hosts for h in (n, n + ":*")],
        allowed_origins=[f"{s}://{n}{p}" for n in hosts for s in ("http", "https") for p in ("", ":*")])


# ------------------------------------------------------------------ limits

class Window:
    """Amounts taken per key over a sliding span. Something larger than the whole limit still passes when
    nothing else was taken in the span (one large picture is not refused for ever)."""

    def __init__(self, span_s: float = 60.0):
        self.span, self.taken, self.lock = span_s, {}, threading.Lock()

    def take(self, key: str, amount: int, limit: int) -> float:
        """0 when taken; otherwise the seconds until it would fit."""
        now = time.monotonic()
        with self.lock:
            q = self.taken.setdefault(key, deque())
            while q and now - q[0][0] >= self.span:
                q.popleft()
            if q and sum(n for _, n in q) + amount > limit:
                return max(1.0, self.span - (now - q[0][0]))
            q.append((now, amount))
            return 0.0


# ------------------------------------------------------------------ pictures of the store

class Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _reparse(st) -> bool:
    return bool(getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def locate(store, capture_id: str, name: str) -> tuple[object, Path, int, str]:
    """A picture of a stored capture, checked: (record, path, size, content type). Refused: 404 when the capture
    or the name is unknown, 400 for a name that cannot be one of the store's files."""
    if not isinstance(capture_id, str) or not CLIP_NAME.fullmatch(capture_id):
        raise Refused(400, "not a capture_id")
    if not isinstance(name, str) or not FILE_NAME.fullmatch(name) or ".." in name:
        raise Refused(400, "not a file name of a capture")
    kind = IMAGE_TYPES.get(os.path.splitext(name)[1].lower())
    if kind is None:
        raise Refused(404, "only pictures are served (" + ", ".join(sorted(IMAGE_TYPES)) + ")")
    store.sweep()
    with store.lock:
        rec = store.clips.get(capture_id)
    if rec is None:
        raise Refused(404, f"unknown or expired capture {capture_id}")
    folder = Path(rec.folder)
    home = os.path.normcase(os.path.realpath(store.home))
    if folder.name != capture_id or os.path.normcase(os.path.realpath(folder)) != os.path.join(home, os.path.normcase(capture_id)):
        raise Refused(404, f"capture {capture_id} has no folder of its own in the store")
    try:
        listed = {e.name: e for e in os.scandir(folder)}          # the store's own list of the capture's files
    except OSError:
        raise Refused(404, f"capture {capture_id} has no files") from None
    entry = listed.get(name)
    if entry is None:
        raise Refused(404, f"capture {capture_id} has no file {name}")
    try:
        st = os.lstat(entry.path)
    except OSError:
        raise Refused(404, f"capture {capture_id} has no file {name}") from None
    real = os.path.normcase(os.path.realpath(entry.path))
    if (stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or _reparse(st)
            or os.path.dirname(real) != os.path.join(home, os.path.normcase(capture_id))):
        raise Refused(404, f"{name} is not a plain file of capture {capture_id}")
    if st.st_size > MAX_FILE_BYTES:
        raise Refused(413, f"{name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    return rec, Path(entry.path), int(st.st_size), kind


def read_picture(store, rec, path: Path) -> bytes:
    data = path.read_bytes()
    try:
        store.touch(rec)                 # a pull is a use: the capture lives another ttl_s
    except Exception:
        pass
    return data


# ------------------------------------------------------------------ URLs in results

def url_for(path: str, home) -> str | None:
    """The URL of a picture path inside the store, or None for any other path."""
    if not isinstance(path, str) or not path:
        return None
    p = Path(path)
    if p.suffix.lower() not in IMAGE_TYPES or not CLIP_NAME.fullmatch(p.parent.name) or not FILE_NAME.fullmatch(p.name):
        return None
    if os.path.normcase(os.path.abspath(p.parent.parent)) != os.path.normcase(os.path.abspath(home)):
        return None
    base = (STATE.get("settings").base_url if STATE.get("settings") else "")
    return f"{base}{FILES}{p.parent.name}/{quote(p.name)}"


def add_urls(result, home):
    """A tool result with a URL beside each picture path ("path" -> "url", "crop_path" -> "crop_url"; "file_url"
    where the object already has a "url", such as a page's). Paths stay, for local clients."""
    found = [False]

    def walk(o):
        if isinstance(o, dict):
            out = {k: walk(v) for k, v in o.items()}
            for k, v in o.items():
                if k == "path" or (isinstance(k, str) and k.endswith("_path")):
                    u = url_for(v, home)
                    if u:
                        name = "url" if k == "path" else k[:-len("_path")] + "_url"
                        if name in out:
                            name = "file_url" if k == "path" else name.replace("_url", "_file_url")
                        out[name] = u
                        found[0] = True
            return out
        if isinstance(o, list):
            return [walk(v) for v in o]
        return o

    out = walk(result)
    if found[0] and isinstance(out, dict) and not (STATE.get("settings") and STATE["settings"].base_url):
        out["url_hint"] = ("the url values are paths on this server: fetch them from the address the MCP endpoint is "
                           "on, without its /mcp, with the same bearer token. The server's owner can set "
                           f"{ENV['BASE_URL']} to have whole URLs here")
    return out


# ------------------------------------------------------------------ the gate

def client_address(scope: dict, headers: dict, trust_proxy: bool) -> str:
    addr = (scope.get("client") or ("?", 0))[0]
    if trust_proxy and headers.get("x-forwarded-for"):
        last = headers["x-forwarded-for"].split(",")[-1].strip()
        if last and len(last) <= 64 and re.fullmatch(r"[0-9A-Fa-f:.\[\]]+", last):
            addr = last
    return str(addr)


def describe_body(body: bytes) -> str:
    """The MCP method of a request body, and the tool or resource it names: for the log line."""
    try:
        msg = json.loads(body)
    except ValueError:
        return "(not JSON)"
    msgs = msg if isinstance(msg, list) else [msg]
    parts = []
    for m in msgs[:3]:
        if not isinstance(m, dict):
            continue
        method = str(m.get("method") or ("response" if "result" in m or "error" in m else "?"))[:40]
        params = m.get("params") if isinstance(m.get("params"), dict) else {}
        if method == "tools/call":
            method += " " + str(params.get("name"))[:40]
        elif method == "resources/read":
            method += " " + str(params.get("uri"))[:80]
        parts.append(method)
    return ", ".join(parts) or "(empty)"


async def _respond(send, status: int, message: str, extra: dict | None = None) -> None:
    body = json.dumps({"error": message}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
               (b"cache-control", b"no-store")]
    headers += [(k.encode(), str(v).encode()) for k, v in (extra or {}).items()]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


WARN_STATUS = (400, 401, 403, 405, 413, 421, 429, 503)


class Gate:
    """ASGI app in front of the SDK's: Host, Origin, token, rate and body size for every route, the files
    route, and one log line per request."""

    def __init__(self, app, settings: Settings, token: str, store):
        self.app, self.s, self.token, self.store = app, settings, token, store
        self.key = "t_" + hashlib.sha256(token.encode()).hexdigest()[:12]      # per token, never the token
        self.window = Window()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":            # websockets: nothing here speaks them
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        t0 = time.perf_counter()
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
        addr = client_address(scope, headers, self.s.trust_proxy)
        method, path = scope.get("method", "?"), scope.get("path", "")
        seen = {"status": 0, "bytes": 0, "route": path[:120]}

        async def watched(msg):
            if msg["type"] == "http.response.start":
                seen["status"] = msg["status"]
            elif msg["type"] == "http.response.body":
                seen["bytes"] += len(msg.get("body") or b"")
            await send(msg)

        try:
            await self._handle(scope, receive, watched, headers, method, path, seen)
        finally:
            ms = (time.perf_counter() - t0) * 1000
            code = seen["status"]
            line = f"http {addr} {method} {seen['route']} -> {code} in {ms:.0f} ms, {seen['bytes']} bytes"
            if code in WARN_STATUS:
                with _lock:
                    _rejects.append((time.time(), code, seen["route"]))
                log.warning(line)
            else:
                log.info(line)

    async def _handle(self, scope, receive, send, headers, method, path, seen):
        if not host_ok(headers.get("host"), self.s.hosts):
            seen["route"] = f"{path[:80]} (Host {headers.get('host', '')[:60]!r} not allowed)"
            return await _respond(send, 421, f"Invalid Host header: add the host name to {ENV['HOSTS']} in the "
                                             "server's environment")
        if not origin_ok(headers.get("origin"), self.s.hosts):
            seen["route"] = f"{path[:80]} (Origin not allowed)"
            return await _respond(send, 403, "this Origin may not use the server")
        if not token_matches(headers.get("authorization"), self.token):
            addr = client_address(scope, headers, self.s.trust_proxy)
            seen["route"] = f"{path[:80]} (no valid token)"
            if self.window.take("fail_" + addr, 1, FAILED_AUTH_PER_MIN):
                return await _respond(send, 429, "too many requests without a valid token", {"retry-after": 60})
            return await _respond(send, 401, "a bearer token is required: send the header Authorization: Bearer "
                                             "<token>", {"www-authenticate": 'Bearer realm="visual-inspection-mcp"'})
        wait = self.window.take("req_" + self.key, 1, self.s.requests_per_min)
        if wait:
            seen["route"] = f"{path[:80]} (request rate)"
            return await _respond(send, 429, f"more than {self.s.requests_per_min} requests a minute; retry later",
                                  {"retry-after": int(wait + 0.999)})
        if path.startswith(FILES):
            return await self._file(scope, send, method, path, seen)
        if path != ENDPOINT and not path.startswith(ENDPOINT + "/"):
            return await _respond(send, 404, f"nothing here: the MCP endpoint is {ENDPOINT}, pictures are under {FILES}")
        if method == "GET":
            seen["route"] = f"{path} stream"
        elif method == "DELETE":
            seen["route"] = f"{path} end session"
        if method in ("POST", "PUT", "PATCH"):
            declared = headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > self.s.max_body:
                seen["route"] = f"{path} (body too large)"
                return await _respond(send, 413, f"the request body is larger than {self.s.max_body // 1024} KB")
            body, trailing, ok = bytearray(), None, True
            while True:
                msg = await receive()
                if msg["type"] != "http.request":
                    trailing = msg
                    break
                body += msg.get("body") or b""
                if len(body) > self.s.max_body:
                    ok = False
                    break
                if not msg.get("more_body"):
                    break
            if not ok:
                seen["route"] = f"{path} (body too large)"
                return await _respond(send, 413, f"the request body is larger than {self.s.max_body // 1024} KB")
            seen["route"] = f"{path} {describe_body(bytes(body))}"
            queued = deque([{"type": "http.request", "body": bytes(body), "more_body": False}]
                           + ([trailing] if trailing else []))

            async def replay():
                return queued.popleft() if queued else await receive()
            return await self.app(scope, replay, send)
        return await self.app(scope, receive, send)

    async def _file(self, scope, send, method, path, seen):
        raw = bytes(scope.get("raw_path") or b"").lower()
        parts = path[len(FILES):].split("/")
        seen["route"] = f"files {path[len(FILES):][:120]}"
        if method not in ("GET", "HEAD"):
            return await _respond(send, 405, "pictures are read with GET", {"allow": "GET, HEAD"})
        if b"%2f" in raw or b"%5c" in raw or b"%00" in raw or len(parts) != 2:
            return await _respond(send, 400, f"a picture's address is {FILES}<capture_id>/<file name>, nothing else")
        import anyio
        try:
            rec, p, size, kind = await anyio.to_thread.run_sync(locate, self.store, parts[0], parts[1])
        except Refused as e:
            return await _respond(send, e.status, str(e))
        wait = self.window.take("bytes_" + self.key, size, self.s.file_bytes_per_min)
        if wait:
            seen["route"] += " (byte rate)"
            return await _respond(send, 429, f"more than {self.s.file_bytes_per_min // (1024 * 1024)} MB of pictures a "
                                             "minute; retry later", {"retry-after": int(wait + 0.999)})
        try:
            data = await anyio.to_thread.run_sync(read_picture, self.store, rec, p)
        except OSError:
            return await _respond(send, 404, f"{parts[1]} could not be read (it was deleted a moment ago?)")
        hdrs = [(b"content-type", kind.encode()), (b"content-length", str(len(data)).encode()),
                (b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff"),
                (b"content-disposition", b"inline")]
        await send({"type": "http.response.start", "status": 200, "headers": hdrs})
        await send({"type": "http.response.body", "body": b"" if method == "HEAD" else data})


# ------------------------------------------------------------------ status

def sessions() -> int | None:
    mcp = STATE.get("mcp")
    try:
        return len(mcp.session_manager._server_instances)
    except Exception:
        return None


def status() -> dict:
    if not STATE.get("on"):
        return {"on": False, "how": "python -m visual_inspection_mcp --transport http; see help(\"remote\")"}
    s: Settings = STATE["settings"]
    now = time.time()
    with _lock:
        rejects = [{"seconds_ago": round(now - t, 1), "status": c, "route": r} for t, c, r in _rejects
                   if now - t <= policy.REFUSALS_KEPT_S][-10:]
    return {"on": True, "port": STATE["port"], "url": f"http://127.0.0.1:{STATE['port']}{ENDPOINT}",
            "hosts": ["127.0.0.1", "localhost", "[::1]"] + s.hosts, "base_url": s.base_url or None,
            "token_set": True, "token_from": STATE["token_from"], "token_file": str(token_file()),
            "sessions": sessions(), "max_sessions": s.max_sessions, "trust_proxy": s.trust_proxy,
            "limits": {"requests_per_min": s.requests_per_min, "file_mb_per_min": s.file_bytes_per_min // (1024 * 1024),
                       "max_body_kb": s.max_body // 1024, "session_idle_s": SESSION_IDLE_S,
                       "failed_tokens_per_min_per_address": FAILED_AUTH_PER_MIN},
            "refused_recently": {"policy": policy.recent_refusals(), "http": rejects}}


def running() -> bool:
    return bool(STATE.get("on"))


# ------------------------------------------------------------------ start

def bind(port: int) -> socket.socket:
    """A listening socket on 127.0.0.1 only. No other program may bind the same port beside it."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        s.bind(("127.0.0.1", int(port)))
        s.listen(128)
    except OSError:
        s.close()
        raise
    s.setblocking(False)
    return s


def install(mcp, store) -> None:
    """What remote mode adds to the MCP server itself: the instructions line and the capture:// resources."""
    low = mcp._lowlevel_server
    if INSTRUCTIONS_LINE not in (low.instructions or ""):
        lines = (low.instructions or "").split("\n")
        lines.insert(max(0, len(lines) - 1), INSTRUCTIONS_LINE)
        low.instructions = "\n".join(lines)
    from mcp.server.mcpserver.exceptions import ResourceError

    gate_state = STATE

    def capture_picture(capture_id: str, name: str) -> bytes:
        """A PNG picture of a stored capture, by its file name (the last part of a result's path)."""
        if not name.lower().endswith(".png"):
            raise ResourceError("capture:// serves PNG pictures; use the url for other files")
        try:
            rec, p, size, _ = locate(store, capture_id, name)
        except Refused as e:
            raise ResourceError(str(e)) from None
        g = gate_state.get("gate")
        if g is not None and g.window.take("bytes_" + g.key, size, g.s.file_bytes_per_min):
            raise ResourceError("more pictures than the byte rate allows this minute; retry later")
        return read_picture(store, rec, p)

    mcp.resource("capture://{capture_id}/{name}", name="capture picture", mime_type="image/png",
                 description="A PNG picture of a stored capture: capture://<capture_id>/<file name of its path>")(
        capture_picture)


def build(mcp, store, settings: Settings, token: str):
    """The ASGI app: the gate in front of the SDK's Streamable HTTP app."""
    app = mcp.streamable_http_app(streamable_http_path=ENDPOINT, max_request_body_size=settings.max_body,
                                  max_sessions=settings.max_sessions, session_idle_timeout=SESSION_IDLE_S,
                                  transport_security=transport_security(settings), host="127.0.0.1")
    gate = Gate(app, settings, token, store)
    STATE["gate"] = gate
    return gate


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def serve(mcp, store, port: int | None = None) -> None:
    """Run the server over HTTP until it is stopped (Ctrl+C, or the process is ended)."""
    import uvicorn
    settings = Settings.from_env(port)
    token, source, made = load_token()
    policy.set_mode("remote")
    install(mcp, store)
    app = build(mcp, store, settings, token)
    sock = bind(settings.port)
    real_port = sock.getsockname()[1]
    STATE.update(on=True, settings=settings, port=real_port, token_from=source, mcp=mcp, started=time.time())
    url = f"http://127.0.0.1:{real_port}{ENDPOINT}"
    log.info("remote mode: %s, hosts %s, base_url %s, token from %s, limits %s req/min, %s MB/min, %s sessions",
             url, ["loopback"] + settings.hosts, settings.base_url or "-", source, settings.requests_per_min,
             settings.file_bytes_per_min // (1024 * 1024), settings.max_sessions)
    say(f"visual-inspection-mcp remote mode: {url}")
    say(f"  bound to 127.0.0.1 only; allowed hosts: loopback{', ' + ', '.join(settings.hosts) if settings.hosts else ''}")
    say(f"  bearer token: set (from {'the environment' if source == 'env' else token_file()})")
    if made:
        say("  A new token was generated. It is shown this once; read it again from the file above:")
        say(f"  {token}")
    say("  remote profile: headless pages on; desktop windows, programs, keys to desktop windows and window moves off "
        "(help(\"remote\"))")
    ulog = logging.getLogger("uvicorn")
    if not ulog.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setLevel(logging.WARNING)
        ulog.addHandler(h)
    cfg = uvicorn.Config(app, log_config=None, access_log=False, lifespan="on", log_level="warning",
                         timeout_graceful_shutdown=3)
    try:
        uvicorn.Server(cfg).run(sockets=[sock])
    finally:
        STATE["on"] = False
        try:
            sock.close()
        except OSError:
            pass
        log.info("remote mode stopped (%s)", url)


def rotate_token() -> str:
    tok = write_token()
    say(f"A new remote token was written to {token_file()}. The old one stops working when the server next starts.")
    if os.environ.get(ENV["TOKEN"]):
        say(f"Note: {ENV['TOKEN']} is set in this environment, and it wins over the file.")
    say(tok)
    return tok
