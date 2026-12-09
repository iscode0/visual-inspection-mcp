"""What a client may ask this server to do: the switches behind the README's "Security and trust" section.

The server acts with the rights of the user who started it, for whoever drives the MCP client. Each thing
that reaches outside "look at a window" is a named capability that the server's environment can turn on
or off; a tool that needs a capability that is off answers with an error saying which switch allows it.

    VISUAL_INSPECTION_ALLOW   comma-separated capabilities to turn on  (or "all")
    VISUAL_INSPECTION_DENY    comma-separated capabilities to turn off (or "all"); wins over ALLOW
    VISUAL_INSPECTION_PATHS   extra folders (separated by ";" on Windows) that callers' file paths may point into

Off unless allowed:
    shell_hooks   screenshot_batch hooks {"type": "shell"}: any command, through the shell
    http_hooks    screenshot_batch hooks {"type": "http"}: a request to any host
    any_path      file paths outside the allowed folders (the folder the server was started in, the clip
                  folder and VISUAL_INSPECTION_PATHS)
    feeds         the feed endpoint: a listener on 127.0.0.1 that takes samples pushed by other programs
                  (feed transport "endpoint"; one random token per feed). File feeds follow the path rules,
                  FFmpeg feeds count as exe.

On unless denied:
    exe           launch(exe=...): start any program
    js            JavaScript in a page of a browser the launch tool opened ("js" hooks, the camera helper)
    keys          key presses posted to a window (recording action "key", record_video keys)
    devtools      the DevTools port of a browser the launch tool opens (page elements, js, viewport checks)
    save          writing a pins layout file (pins save)

The environment is read at each check, so a test can change it; a running server's own environment
does not change.
"""
from __future__ import annotations

import os
from pathlib import Path

from .clips import ClipError, HOME, START_DIR, user_path

DEFAULTS = {"shell_hooks": False, "http_hooks": False, "any_path": False, "feeds": False,
            "exe": True, "js": True, "keys": True, "devtools": True, "save": True}
WHAT = {"shell_hooks": "shell hooks (running a command)", "http_hooks": "HTTP hooks (sending a request)",
        "any_path": "file paths outside the allowed folders",
        "feeds": "a feed endpoint (a listener on 127.0.0.1 for samples pushed by other programs)",
        "exe": "starting a program with launch(exe=...) or an FFmpeg feed input",
        "js": "running JavaScript in a launched page", "keys": "posting key presses to a window",
        "devtools": "the DevTools port of a launched browser", "save": "writing a pins layout file"}
ALLOW_ENV, DENY_ENV, PATHS_ENV = "VISUAL_INSPECTION_ALLOW", "VISUAL_INSPECTION_DENY", "VISUAL_INSPECTION_PATHS"


def _names(env: str) -> set[str]:
    raw = {s.strip().lower() for s in (os.environ.get(env) or "").replace(";", ",").split(",") if s.strip()}
    return set(DEFAULTS) if "all" in raw else raw


def allowed(capability: str) -> bool:
    if capability not in DEFAULTS:
        raise KeyError(capability)
    if capability in _names(DENY_ENV):
        return False
    return DEFAULTS[capability] or capability in _names(ALLOW_ENV)


def require(capability: str) -> None:
    """Raise a ClipError that names the switch when the capability is off."""
    if allowed(capability):
        return
    if capability in _names(DENY_ENV):
        how = f"it is listed in {DENY_ENV} in the server's environment"
    else:
        how = (f"it is off by default; whoever runs the server can turn it on by adding {capability!r} to "
               f"{ALLOW_ENV} in the server's environment (see \"Security and trust\" in the README)")
    raise ClipError(f"this server does not allow {WHAT[capability]}: {how}")


def roots() -> list[Path]:
    """The folders callers' file paths may point into while any_path is off."""
    out = [START_DIR, HOME]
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
    raise ClipError(f"this server may only {purpose} files inside its allowed folders ({', '.join(str(r) for r in roots())}); "
                    f"{str(value)!r} is outside them. To allow its folder, whoever runs the server sets "
                    f"{PATHS_ENV}={p.parent} in the server's environment (where the MCP client registers the "
                    f"server; several folders are separated by {os.pathsep!r}) and restarts the server. Adding "
                    f"'any_path' to {ALLOW_ENV} allows every path. An agent cannot change either: ask the user, or "
                    'copy the file into an allowed folder. See help("security")')


def state() -> dict:
    """For status: which capabilities are on, and where files may be."""
    return {"capabilities": {k: allowed(k) for k in DEFAULTS},
            "allowed_folders": "any" if allowed("any_path") else [str(r) for r in roots()],
            "env": f"{ALLOW_ENV} / {DENY_ENV} = comma-separated capability names or 'all'; "
                   f"{PATHS_ENV} = extra folders separated by {os.pathsep!r}"}
