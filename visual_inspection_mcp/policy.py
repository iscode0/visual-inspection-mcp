"""What a client may ask this server to do: the switches behind the README's "Security and trust" section.

The server acts with the rights of the user who started it, for whoever drives the MCP client. Each thing
that reaches outside "look at a window" is a named capability that the server's environment can turn on
or off; a tool that needs a capability that is off answers with an error saying which switch allows it.

    VISUAL_INSPECTION_ALLOW   comma-separated capabilities to turn on  (or "all")
    VISUAL_INSPECTION_DENY    comma-separated capabilities to turn off (or "all"); wins over ALLOW
    VISUAL_INSPECTION_PATHS   extra folders (separated by ";" on Windows) that callers' file paths may point into
    VISUAL_INSPECTION_REMOTE_WINDOWS   remote mode only: desktop windows a remote client may see, as patterns
                              separated by ";" ("title:*Notepad", "process:notepad.exe", or a bare pattern for
                              either); see window_listed

Off unless allowed:
    shell_hooks   screenshot_batch hooks {"type": "shell"}: any command, through the shell
    http_hooks    screenshot_batch hooks {"type": "http"}: a request to any host
    any_path      file paths outside the allowed folders (the folder the server was started in, the clip
                  folder and VISUAL_INSPECTION_PATHS)
    feeds         the feed endpoint: a listener on 127.0.0.1 that takes samples pushed by other programs
                  (feed transport "endpoint"; one random token per feed). File feeds follow the path rules,
                  FFmpeg feeds count as exe.

On unless denied (locally; see the remote profile below):
    exe           launch(exe=...): start any program
    js            JavaScript in a page of a browser the launch tool opened ("js" hooks, the camera helper)
    keys          key presses posted to a window (recording action "key", record_video keys, key hooks), and
                  clicks dispatched to a headless page (recording action "click", click hooks)
    devtools      the DevTools port of a browser the launch tool opens (page elements, js, viewport checks)
    save          writing a pins layout file (pins save)
    visible_launch  launch(url | file) in a visible browser window (a headless page needs no switch)
    desktop_windows existing desktop windows: list them, capture them, read their controls
    desktop_keys  key presses posted to a desktop window (keys to a headless page need only "keys")
    window_moves  moving, resizing, restoring or hiding a desktop window (list_windows actions, viewport sizes)

The remote profile. When the server serves MCP over HTTP (remote.py), the policy starts from REMOTE instead
of DEFAULTS: headless pages stay usable, everything that reaches the desktop is off (visible_launch, exe,
desktop_windows, desktop_keys, window_moves, save), and the folder the server was started in is not an
allowed folder. The owner widens it with the same VISUAL_INSPECTION_ALLOW, and lets chosen desktop windows
through with VISUAL_INSPECTION_REMOTE_WINDOWS. Refusals then say it is the remote profile, are logged as
warnings, and are counted for status.remote.

The environment is read at each check, so a test can change it; a running server's own environment
does not change.
"""
from __future__ import annotations

import fnmatch
import logging
import os
import threading
import time
from collections import deque
from pathlib import Path

from .clips import ClipError, HOME, START_DIR, user_path

DEFAULTS = {"shell_hooks": False, "http_hooks": False, "any_path": False, "feeds": False,
            "exe": True, "js": True, "keys": True, "devtools": True, "save": True,
            "visible_launch": True, "desktop_windows": True, "desktop_keys": True, "window_moves": True}
REMOTE = {**DEFAULTS, "exe": False, "save": False, "visible_launch": False, "desktop_windows": False,
          "desktop_keys": False, "window_moves": False}
WHAT = {"shell_hooks": "shell hooks (running a command)", "http_hooks": "HTTP hooks (sending a request)",
        "any_path": "file paths outside the allowed folders",
        "feeds": "a feed endpoint (a listener on 127.0.0.1 for samples pushed by other programs)",
        "exe": "starting a program with launch(exe=...) or an FFmpeg feed input",
        "js": "running JavaScript in a launched page",
        "keys": "posting key presses to a window, or clicks to a headless page",
        "devtools": "the DevTools port of a launched browser", "save": "writing a pins layout file",
        "visible_launch": "opening a page in a visible browser window (a headless page is allowed: launch with "
                          "headless=true)",
        "desktop_windows": "seeing desktop windows that it did not open",
        "desktop_keys": "posting key presses to a desktop window (keys to a headless page are allowed)",
        "window_moves": "moving, resizing, restoring or hiding a desktop window"}
ALLOW_ENV, DENY_ENV, PATHS_ENV = "VISUAL_INSPECTION_ALLOW", "VISUAL_INSPECTION_DENY", "VISUAL_INSPECTION_PATHS"
WINDOWS_ENV = "VISUAL_INSPECTION_REMOTE_WINDOWS"
REFUSALS_KEPT_S = 15 * 60

_mode = ["local"]
_refusals: deque = deque(maxlen=50)          # (epoch, capability or what) of refusals in remote mode
_lock = threading.Lock()
log = logging.getLogger("visual_inspection_mcp")


def set_mode(mode: str) -> None:
    """ "local" (stdio, the default) or "remote" (HTTP: the remote profile)."""
    if mode not in ("local", "remote"):
        raise ValueError(mode)
    _mode[0] = mode


def mode() -> str:
    return _mode[0]


def remote() -> bool:
    return _mode[0] == "remote"


def _names(env: str) -> set[str]:
    raw = {s.strip().lower() for s in (os.environ.get(env) or "").replace(";", ",").split(",") if s.strip()}
    return set(DEFAULTS) if "all" in raw else raw


def allowed(capability: str) -> bool:
    if capability not in DEFAULTS:
        raise KeyError(capability)
    if capability in _names(DENY_ENV):
        return False
    return (REMOTE if remote() else DEFAULTS)[capability] or capability in _names(ALLOW_ENV)


def refused(what: str, message: str) -> None:
    """Note a refusal: in remote mode it is logged at warning level and counted for status.remote."""
    if not remote():
        return
    with _lock:
        _refusals.append((time.time(), what))
    log.warning("remote refusal: %s", message)


def recent_refusals() -> list[dict]:
    now = time.time()
    with _lock:
        rows = [(t, w) for t, w in _refusals if now - t <= REFUSALS_KEPT_S]
    return [{"seconds_ago": round(now - t, 1), "what": w} for t, w in rows[-10:]]


def require(capability: str) -> None:
    """Raise a ClipError that names the switch when the capability is off."""
    if allowed(capability):
        return
    if capability in _names(DENY_ENV):
        how = f"it is listed in {DENY_ENV} in the server's environment"
    elif remote() and not DEFAULTS[capability]:
        how = (f"it is off by default, and the server runs in remote mode (the remote profile); whoever runs the "
               f"server can turn it on by adding {capability!r} to {ALLOW_ENV} in the server's environment (see "
               "help(\"remote\"))")
    elif remote():
        how = (f"it is off in the remote profile (the server runs in remote mode, reachable over HTTP); whoever runs "
               f"the server can turn it on by adding {capability!r} to {ALLOW_ENV} in the server's environment (see "
               "help(\"remote\"))")
    else:
        how = (f"it is off by default; whoever runs the server can turn it on by adding {capability!r} to "
               f"{ALLOW_ENV} in the server's environment (see \"Security and trust\" in the README)")
    message = f"this server does not allow {WHAT[capability]}: {how}"
    refused(capability, message)
    raise ClipError(message)


def require_desktop(capability: str, window) -> None:
    """``require`` for an action on a desktop window; a headless page needs no desktop capability."""
    from .platform import plat
    if not plat.is_headless(window):
        require(capability)


# ------------------------------------------------------------------ desktop windows in the remote profile

def window_patterns() -> list[tuple[str, str]]:
    """VISUAL_INSPECTION_REMOTE_WINDOWS as (field, pattern): field "title", "process" or "" (either)."""
    out = []
    for raw in (os.environ.get(WINDOWS_ENV) or "").split(";"):
        s = raw.strip()
        if not s:
            continue
        field, _, rest = s.partition(":")
        if field.strip().lower() in ("title", "process") and rest.strip():
            out.append((field.strip().lower(), rest.strip().lower()))
        else:
            out.append(("", s.lower()))
    return out


def window_listed(title: str | None, process: str | None) -> bool:
    """The window matches one of the owner's VISUAL_INSPECTION_REMOTE_WINDOWS patterns. Patterns are shell
    wildcards (* and ?), matched case-insensitively against the whole title or process name."""
    t, p = (title or "").lower(), (process or "").lower()
    for field, pat in window_patterns():
        if field in ("", "title") and t and fnmatch.fnmatchcase(t, pat):
            return True
        if field in ("", "process") and p and fnmatch.fnmatchcase(p, pat):
            return True
    return False


def window_visible(info: dict) -> bool:
    """A window (a list_windows entry, or describe) may be shown to the client: always locally; in the remote
    profile a headless page, or a desktop window that desktop_windows or the owner's patterns let through."""
    if info.get("headless") or allowed("desktop_windows"):
        return True
    return window_listed(info.get("title"), info.get("process"))


def desktop_refusal(target) -> ClipError:
    message = (f"no window that this server shows a remote client matches {target!r}: in remote mode (the remote "
               f"profile) desktop windows are not shown, only headless pages and what launch opened. Use "
               f"launch(url, headless=true) for a page. Whoever runs the server can "
               f"let chosen windows through with {WINDOWS_ENV} (for example \"process:notepad.exe\") or all of them by "
               f"adding 'desktop_windows' to {ALLOW_ENV} (see help(\"remote\"))")
    refused("desktop_windows", message)
    return ClipError(message)


# ------------------------------------------------------------------ files

def roots() -> list[Path]:
    """The folders callers' file paths may point into while any_path is off. In remote mode the folder the
    server was started in is not one of them: only the clip folder and VISUAL_INSPECTION_PATHS."""
    out = [HOME] if remote() else [START_DIR, HOME]
    out += [Path(p) for p in (os.environ.get(PATHS_ENV) or "").split(os.pathsep) if p.strip()]
    done = []
    for p in out:
        try:
            done.append(Path(p).expanduser().resolve())
        except OSError:
            continue
    return done


def _inside(p: Path, root: Path) -> bool:
    a, b = os.path.normcase(str(p)), os.path.normcase(str(root))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def path(value, purpose: str = "read") -> Path:
    """A caller's file path, made absolute (relative paths start at the server's start folder), with "..",
    links and an app package's redirection resolved, and checked against the allowed folders unless any_path
    is on. Both sides of the check are real paths (``roots`` resolves the folders the same way), so a folder
    that has two names, as the data folder of a server inside a packaged app can, is one folder here."""
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ClipError(f"a file path is needed to {purpose}, not {value!r}")
    try:
        p = user_path(value).resolve()
    except (OSError, ValueError) as e:
        raise ClipError(f"cannot use the path {str(value)!r}: {e}") from e
    if allowed("any_path") or any(_inside(p, r) for r in roots()):
        return p
    message = (f"this server may only {purpose} files inside its allowed folders ({', '.join(str(r) for r in roots())})"
               + ("; in remote mode the folder it was started in is not one of them" if remote() else "")
               + f"; {str(value)!r} is outside them. To allow its folder, whoever runs the server sets "
               f"{PATHS_ENV}={p.parent} in the server's environment (where the MCP client registers the "
               f"server; several folders are separated by {os.pathsep!r}) and restarts the server. Adding "
               f"'any_path' to {ALLOW_ENV} allows every path. An agent cannot change either: ask the user, or "
               'copy the file into an allowed folder. See help("security")')
    refused("any_path", message)
    raise ClipError(message)


def state() -> dict:
    """For status: which capabilities are on, and where files may be."""
    out = {"mode": mode(), "capabilities": {k: allowed(k) for k in DEFAULTS},
           "allowed_folders": "any" if allowed("any_path") else [str(r) for r in roots()],
           "env": f"{ALLOW_ENV} / {DENY_ENV} = comma-separated capability names or 'all'; "
                  f"{PATHS_ENV} = extra folders separated by {os.pathsep!r}"}
    if remote():
        out["remote_windows"] = [f"{f}:{p}" if f else p for f, p in window_patterns()]
        out["profile"] = ("remote: headless pages are on; visible launches, programs, desktop windows (except "
                          f"{WINDOWS_ENV}), desktop keys, window moves and pins save are off; {ALLOW_ENV} widens it")
    return out
