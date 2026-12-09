"""Hooks: the actions a batch sequence runs before a shot.

A hook changes the app so that the next shot shows a new state: a shell command, an HTTP request,
JavaScript in a launched browser page, a resize of the real window, a key press, or a click in a headless
page. Shell and HTTP hooks are off unless the server's owner allows them (policy.py). Step fields are put
into a hook's template as they are, not quoted.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

from . import camera, policy, stills, validate
from .clips import ClipError
from .errors import UsageError
from .ffmpeg import NO_WINDOW
from .platform import plat

_PLACE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*)\}")


def fill(template: str, pose: dict, as_json: bool = False) -> str:
    """Put a pose into a command: {name} becomes the pose's field (lists and objects as JSON, {x.0} an
    item), {json} the whole pose as JSON. Braces that name no field are left alone, so JavaScript object
    literals survive."""
    def sub(m):
        key = m.group(1)
        if key == "json":
            return json.dumps(pose)
        v = pose
        for part in key.split("."):
            if isinstance(v, dict) and part in v:
                v = v[part]
            elif isinstance(v, (list, tuple)) and part.isdigit() and int(part) < len(v):
                v = v[int(part)]
            else:
                return m.group(0)
        return json.dumps(v) if as_json or isinstance(v, (dict, list, tuple, bool)) or v is None else str(v)
    return _PLACE.sub(sub, template)


class Hook:
    """Runs one step's action. ``confirmed`` is true when the hook itself knows the app has drawn the result."""
    kind = "none"
    confirmed = False

    def set(self, pose: dict) -> dict:
        return {}

    def bounds(self) -> dict | None:
        return None

    def close(self) -> None:
        pass


class ShellHook(Hook):
    kind = "shell"

    def __init__(self, spec: dict):
        policy.require("shell_hooks")
        if not isinstance(spec.get("command"), str) or not spec["command"].strip():
            raise UsageError.about("hooks", 'a shell hook needs "command" (a string)')
        self.command, self.cwd = spec["command"], spec.get("cwd")
        self.timeout = validate.number(spec.get("timeout_s"), "timeout_s", 0.1, 600, default=30.0)

    def set(self, pose: dict) -> dict:
        policy.require("shell_hooks")
        # the step's fields are put into the command as they are, unquoted: the caller writes the quoting
        cmd = fill(self.command, pose)
        try:
            p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=self.cwd,
                                 stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
                                 start_new_session=sys.platform != "win32")    # its own group, to end it whole
        except OSError as e:
            raise ClipError(f"the step's command could not be started: {e}") from e
        try:
            out, err = p.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            kill_tree(p)                       # the shell and everything it started, so the pipes close
            try:
                p.communicate(timeout=5)
            except Exception:
                pass
            raise ClipError(f"the step's command did not finish in {self.timeout:g} s and was stopped, with the "
                            f"processes it started: {cmd[:120]}") from None
        out, err = (b.decode("utf-8", errors="replace").strip() for b in (out or b"", err or b""))
        if p.returncode != 0:
            raise ClipError(f"the step's command failed with code {p.returncode}: {(err or out)[:200]}")
        return {"returned": out[:200]} if out else {}


def kill_tree(p: subprocess.Popen) -> None:
    """End a process and every process it started (a shell's children outlive the shell otherwise)."""
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, stdin=subprocess.DEVNULL,
                           creationflags=NO_WINDOW, timeout=10)
        else:                                  # started in a session of its own: its group is the whole tree
            os.killpg(p.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        p.kill()
    except OSError:
        pass


def _http_url(url) -> str:
    """Only http and https: the standard opener would also read file: and ftp: addresses."""
    scheme = urllib.parse.urlsplit(str(url)).scheme.lower()
    if scheme not in ("http", "https"):
        raise UsageError.about("hooks", f"an http hook's url must start with http:// or https://, not {str(url)[:80]!r}")
    return str(url)


class _HttpOnlyRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _http_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _http_opener() -> urllib.request.OpenerDirector:
    """An opener that speaks http and https only (no file:, ftp: or data: handlers) and uses no proxy."""
    o = urllib.request.OpenerDirector()
    for h in (urllib.request.ProxyHandler({}), urllib.request.UnknownHandler(), urllib.request.HTTPHandler(),
              urllib.request.HTTPSHandler(), urllib.request.HTTPDefaultErrorHandler(), _HttpOnlyRedirects(),
              urllib.request.HTTPErrorProcessor()):
        o.add_handler(h)
    return o


class HttpHook(Hook):
    kind = "http"

    def __init__(self, spec: dict):
        policy.require("http_hooks")
        if not isinstance(spec.get("url"), str):
            raise UsageError.about("hooks", 'an http hook needs "url" (http:// or https://)')
        self.url, self.body = spec["url"], spec.get("body")
        if not self.url.lstrip().startswith("{"):       # a scheme that comes from a step's field is checked when filled
            _http_url(self.url)
        self.method = str(spec.get("method") or ("POST" if self.body is not None else "GET")).upper()
        self.headers = dict(spec.get("headers") or {})
        self.timeout = validate.number(spec.get("timeout_s"), "timeout_s", 0.1, 600, default=15.0)
        self.opener = _http_opener()

    def set(self, pose: dict) -> dict:
        policy.require("http_hooks")
        data = None
        if self.body is not None:
            body = json.dumps(pose) if self.body == "json" else (
                fill(self.body, pose, as_json=True) if isinstance(self.body, str) else fill(json.dumps(self.body), pose, as_json=True))
            data = body.encode("utf-8")
            self.headers.setdefault("Content-Type", "application/json")
        try:
            req = urllib.request.Request(_http_url(fill(self.url, pose)), data=data, method=self.method,
                                         headers=self.headers)
            with self.opener.open(req, timeout=self.timeout) as r:
                text = r.read(2000).decode("utf-8", errors="replace").strip()
                return {"status": r.status, **({"returned": text[:200]} if text else {})}
        except (OSError, ValueError) as e:
            raise ClipError(f"the step's request failed: {e}") from e


class JsHook(Hook):
    """JavaScript evaluated in a browser page through the DevTools protocol. A returned promise is awaited;
    then two animation frames are awaited, after which the page has drawn (frame callback)."""
    kind = "js"

    def __init__(self, ctx, hwnd: int, spec: dict):
        policy.require("js")
        self.expression = spec.get("expression") or spec.get("set")
        if not self.expression or not isinstance(self.expression, str):
            raise UsageError.about("hooks", 'a js hook needs "expression", e.g. "showState({json})"')
        self.timeout = validate.number(spec.get("timeout_s"), "timeout_s", 0.1, 600, default=15.0)
        self.frame_callback = bool(spec.get("frame_callback", True))
        self.confirmed = self.frame_callback
        self.page = ctx.page(hwnd, spec.get("cdp_port"), spec.get("match"))

    def set(self, pose: dict) -> dict:
        policy.require("js")
        v = self.page.evaluate(fill(self.expression, pose, as_json=True), self.timeout)
        out = {} if v is None else {"returned": v}
        if self.frame_callback:
            out["page_frames_ms"] = round(float(self.page.frame_presented(2, self.timeout)), 1)
        return out

    def close(self) -> None:
        self.page.close()


class BrowserAdapter(JsHook):
    """The camera helper's hook: a page that follows this convention:

        window.__capture.getBounds()        -> {min: [x, y, z], max: [x, y, z]}  (may add aspect, up, front)
        window.__capture.setCamera(pose)    pose = {position, target, up, fov_deg, yaw_deg, pitch_deg, name, ...};
                                            may return a promise that resolves when the pose is drawn

    Other entry points can be named with "set_camera" and "get_bounds" (JavaScript expressions).
    """
    kind = "browser"

    def __init__(self, ctx, hwnd: int, spec: dict):
        super().__init__(ctx, hwnd, {**spec, "expression": spec.get("set_camera") or "window.__capture.setCamera({json})"})
        self.get_bounds = spec.get("get_bounds") or "window.__capture.getBounds()"

    def bounds(self) -> dict:
        b = self.page.evaluate(self.get_bounds, self.timeout)
        if not isinstance(b, dict) or not ({"min", "max"} <= set(b) or {"center", "radius"} <= set(b)):
            raise ClipError(f"the page's {self.get_bounds} did not return {{min, max}}: {str(b)[:120]}")
        return b


class ViewportHook(Hook):
    """The action is a viewport size: {"type": "viewport", "size": "mobile" | [w, h] | "16:9"}, or without
    "size" the step's own "viewport" (or its label). The real window is resized, and put back at the end."""
    kind = "viewport"

    def __init__(self, ctx, hwnd: int, spec: dict):
        self.ctx, self.hwnd, self.first, self.size = ctx, hwnd, None, spec.get("size")

    def set(self, pose: dict) -> dict:
        info = stills.viewport.set_viewport(self.ctx, self.hwnd, self.size or pose.get("viewport") or pose.get("label"))
        self.first = self.first or info
        return {"viewport": {k: info[k] for k in ("requested", "reached", "exact", "unit")}}

    def close(self) -> None:
        if self.first:
            stills.viewport.restore_viewport(self.hwnd, self.first)


class KeyHook(Hook):
    """The action is a key press: {"type": "key", "key": "space"} (or {"key": "space"}). "key" may be a
    {field} of the step. Posted to a desktop window without moving the focus, or dispatched to a headless
    page, which then counts as drawn after two of its animation frames."""
    kind = "key"

    def __init__(self, ctx, hwnd: int, spec: dict):
        policy.require("keys")
        policy.require_desktop("desktop_keys", hwnd)
        self.hwnd, self.key = hwnd, spec.get("key")
        if not isinstance(self.key, str) or not self.key:
            raise UsageError.about("hooks", 'a key hook needs "key": a key name ("space", "enter", "left", ...) or one '
                                   'character, or "{field}" of the step')
        if not _PLACE.search(self.key):
            plat.key_code(self.key, window=hwnd)          # an unknown key is refused before anything runs
        self.confirmed = plat.is_headless(hwnd)

    def set(self, pose: dict) -> dict:
        policy.require("keys")
        policy.require_desktop("desktop_keys", self.hwnd)
        key = fill(self.key, pose)
        plat.post_key(self.hwnd, key)
        if self.confirmed:
            plat.headless.presented(self.hwnd, 2)
        return {"key": key}


class ClickHook(Hook):
    """The action is a click in a headless page: {"type": "click", "at": [x, y]} (or {"click": [x, y]}) in
    page px, the px of the page's captures; "button": "left" | "middle" | "right", "count": 2 for a double
    click. "at" may be "{field}" of the step. A desktop window is not clicked: use a clicking tool with the
    screen coordinates pins gives."""
    kind = "click"

    def __init__(self, ctx, hwnd: int, spec: dict):
        policy.require("keys")
        if not plat.is_headless(hwnd):
            raise UsageError.about("hooks", "a click hook is for a headless page only; for a desktop window, click with "
                                   "your own tool at the screen coordinates that pins gives")
        self.hwnd, self.at = hwnd, spec.get("at")
        self.button = str(spec.get("button") or "left")
        self.count = validate.integer(spec.get("count"), "count", 1, 3, default=1)
        if not isinstance(self.at, str):
            self._point(self.at)
        self.confirmed = True

    @staticmethod
    def _point(at) -> tuple[float, float]:
        if not isinstance(at, (list, tuple)) or len(at) != 2:
            raise UsageError.about("hooks", f'a click is at [x, y] in page px, not {at!r}')
        return validate.number(at[0], "click x"), validate.number(at[1], "click y")

    def set(self, pose: dict) -> dict:
        policy.require("keys")
        at = self.at
        if isinstance(at, str):
            try:
                at = json.loads(fill(at, pose, as_json=True))
            except ValueError:
                raise UsageError.about("hooks", f"the click position {at!r} did not become [x, y]") from None
        x, y = self._point(at)
        done = plat.headless.click(self.hwnd, x, y, self.button, self.count)
        plat.headless.presented(self.hwnd, 2)
        return {"click": done}


ADAPTERS = {"browser": BrowserAdapter}
KINDS = ("shell", "http", "js", "viewport", "key", "click")


def normal(action):
    """An action written the short way, {"key": "space"} or {"click": [x, y]}, as {"type": ...}."""
    if isinstance(action, dict) and not action.get("type"):
        if "click" in action:
            return {**{k: v for k, v in action.items() if k != "click"}, "type": "click", "at": action["click"]}
        if "key" in action:
            return {**action, "type": "key"}
    return action


def make_hook(ctx, hwnd: int, hook: dict | None, adapter) -> Hook:
    if adapter:
        spec = {"type": adapter} if isinstance(adapter, str) else dict(adapter)
        kind = str(spec.get("type", "browser")).lower()
        if kind not in ADAPTERS:
            raise UsageError.about("hooks", f'no camera adapter {kind!r}: the camera helper only drives a browser page ("browser"). '
                            "For any other app, move the camera with your own tools and take each view with "
                            "screenshot_sequence, or pass a hook that does it")
        return ADAPTERS[kind](ctx, hwnd, spec)
    if not hook:
        return Hook()
    if not isinstance(hook, dict):
        raise UsageError.about("hooks", _ACTION)
    hook = normal(hook)
    kind = str(hook.get("type", "")).lower()
    if kind == "shell":
        return ShellHook(hook)
    if kind == "http":
        return HttpHook(hook)
    if kind == "js":
        return JsHook(ctx, hwnd, hook)
    if kind == "viewport":
        return ViewportHook(ctx, hwnd, hook)
    if kind == "key":
        return KeyHook(ctx, hwnd, hook)
    if kind == "click":
        return ClickHook(ctx, hwnd, hook)
    raise UsageError.about("hooks", _ACTION)


_ACTION = ('an action is {"type": "shell", "command"} | {"type": "http", "url"} | {"type": "js", "expression"} | '
           '{"type": "viewport", "size"} | {"type": "key", "key"} | {"type": "click", "at": [x, y]} (a headless page)')
_NEEDS = {"shell": "shell_hooks", "http": "http_hooks", "js": "js", "key": "keys", "click": "keys"}


def check_actions(spec: dict) -> None:
    """Refuse a call whose hooks this server does not allow, or that are malformed, before a window is
    captured or anything is run: the default hook, the start hook, every step's action and the camera
    helper (which runs JavaScript in the page)."""
    actions = [spec.get("hook"), spec.get("start")]
    for st in spec.get("steps") or spec.get("poses") or []:
        if isinstance(st, dict):
            actions.append(st.get("action"))
    for a in actions:
        if a in (None, {}, ""):
            continue
        if not isinstance(a, dict):
            raise UsageError.about("hooks", _ACTION)
        a = normal(a)
        kind = str(a.get("type", "")).lower()
        if kind not in KINDS:
            raise UsageError.about("hooks", _ACTION)
        if kind in _NEEDS:
            policy.require(_NEEDS[kind])
        if kind == "http" and not str(a.get("url") or "").lstrip().startswith("{"):
            _http_url(a.get("url"))
    cam = camera.spec_of(spec)
    if cam and not spec.get("hook") and not (spec.get("steps") or spec.get("poses")):
        policy.require("js")
