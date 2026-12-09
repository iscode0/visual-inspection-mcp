"""Settings read from the environment, and the folders the server writes to.

Every variable starts with VISUAL_INSPECTION_. Nothing here is specific to one MCP client or one machine.

    VISUAL_INSPECTION_DATA_DIR          the per-user data folder (default below); holds clips, profiles and logs
    VISUAL_INSPECTION_CLIPS_DIR         stored captures and recordings        (default <data>/clips)
    VISUAL_INSPECTION_PROFILES_DIR      throwaway browser profiles            (default <data>/profiles)
    VISUAL_INSPECTION_LOG_DIR           the rolling log                       (default <data>/logs)
    VISUAL_INSPECTION_PIXELS_PER_TOKEN  the image-token estimate: width x height / this (default 750)
    VISUAL_INSPECTION_MAX_IMAGE_SIDE    the longest picture side the model keeps (default 1568); pictures are
                                        never made larger, and a larger one is costed at this size
    VISUAL_INSPECTION_BROWSER           path of the Chromium-family browser to use for launch
    VISUAL_INSPECTION_CAPTURE           "auto" (default) | "wgc" | "gdigrab": the capture backend
    VISUAL_INSPECTION_HEADLESS          "auto" (default) | "always" | "never": whether a URL or file opens as a
                                        headless page (auto: only where there is no desktop); see launch.py
    VISUAL_INSPECTION_KEEP_LEFTOVERS    1 = do not close programs a killed server left running

Others are documented where they are used: _LOG (log.py), _ALLOW / _DENY / _PATHS (policy.py), _ENCODER
(capture.py), _NO_WMI and _NO_COM_FIX (the Windows backend).

Default data folder: the folder "visual-inspection-mcp" under %LOCALAPPDATA% on Windows, under ~/Library/Application Support
on macOS, and under $XDG_DATA_HOME (~/.local/share) elsewhere.

Inside a packaged app (a server started by an MSIX-packaged MCP client on Windows) the default is
"<home>/.visual-inspection-mcp" instead. Windows redirects such a process's writes under AppData into the
package's own folder, which may be on another drive: the folder then has two paths, programs outside the
package (a browser that was already running, the user's file manager, another client's server) do not find
the files under the one the server reports, and a rename inside it can be refused. The home folder is not
redirected, so it is one real place for every process. The package's folder was not chosen instead: it is
deleted with the package, its path differs for each client and each machine, and only that client's
processes are sure to reach it. VISUAL_INSPECTION_DATA_DIR overrides the default either way.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

APP = "visual-inspection-mcp"
PREFIX = "VISUAL_INSPECTION_"
# The defaults are Claude's published figures: an image costs about width x height / 750 tokens, and one with
# a side over 1568 px is scaled down first. Other models differ, so both are settings and every count that
# comes from them is an estimate.
DEFAULT_PIXELS_PER_TOKEN = 750.0
DEFAULT_MAX_IMAGE_SIDE = 1568


def name(key: str) -> str:
    """The full name of a setting's environment variable."""
    return PREFIX + key


def env(key: str, default: str | None = None) -> str | None:
    """A setting's value, or the default when it is unset or empty."""
    return os.environ.get(PREFIX + key) or default


def flag(key: str) -> bool:
    return (env(key) or "").strip().lower() not in ("", "0", "false", "no", "off")


def app_package() -> dict | None:
    """The application package the server runs inside, when its files are redirected (see the module text
    and Platform.app_package); None otherwise, and when the question cannot be asked."""
    try:
        from .platform import plat      # here, not at the top: the backend reads its settings from this module
        return plat.app_package()
    except Exception:
        return None


def default_data_dir() -> Path:
    if sys.platform == "win32":
        if app_package():
            return Path.home() / ("." + APP)
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP


def data_dir() -> Path:
    return Path(env("DATA_DIR") or default_data_dir()).expanduser()


def clips_dir() -> Path:
    return Path(env("CLIPS_DIR") or data_dir() / "clips").expanduser()


def profiles_dir() -> Path:
    return Path(env("PROFILES_DIR") or data_dir() / "profiles").expanduser()


def log_dir() -> Path:
    return Path(env("LOG_DIR") or data_dir() / "logs").expanduser()


def launches_dir() -> Path:
    """Records of the programs the launch tool started, so that a later server can close what a killed one left."""
    return data_dir() / "launches"


def _real(p: Path) -> str:
    """The path as the system really keeps it: links, short names and an app package's redirection resolved.
    The part of it that does not exist yet is kept as given."""
    try:
        return os.path.realpath(p)
    except (OSError, ValueError):
        return str(p)


def folders() -> dict:
    """For status: where the server keeps its files (the real paths), and the variables that move them.
    ``given`` lists the folders whose configured path is another one, and ``app_package`` is there when
    the server runs inside a package that redirects its files."""
    asked = {"data": data_dir(), "clips": clips_dir(), "profiles": profiles_dir(), "logs": log_dir()}
    out: dict = {k: _real(p) for k, p in asked.items()}
    out["env"] = (f"{name('DATA_DIR')} moves all of them; {name('CLIPS_DIR')}, {name('PROFILES_DIR')} and "
                  f"{name('LOG_DIR')} move one each")
    given = {k: str(p) for k, p in asked.items() if os.path.normcase(os.path.abspath(p)) != os.path.normcase(out[k])}
    if given:
        out["given"] = {**given, "note": "these are the paths as configured; the system keeps the files at the paths "
                                         "above (a link, or a folder that an app package redirects)"}
    pkg = app_package()
    if pkg:
        default = not env("DATA_DIR")
        out["app_package"] = {
            **pkg,
            "note": (f"the server runs inside a packaged app ({pkg.get('name') or 'name unknown'}): Windows redirects "
                     "its writes under AppData into the package's own folder, so the usual data folder would not be "
                     "where it says. "
                     + (f"The data folder therefore defaults to {Path.home() / ('.' + APP)}, which is one real place "
                        f"for every program; {name('DATA_DIR')} moves it." if default else
                        f"{name('DATA_DIR')} is set and is used as given: keep it outside AppData."))}
    return out


def _positive(key: str, default: float, least: float) -> float:
    raw = env(key)
    try:
        v = float(raw) if raw else default
    except ValueError:
        return default
    return v if math.isfinite(v) and v >= least else default


def pixels_per_token() -> float:
    return _positive("PIXELS_PER_TOKEN", DEFAULT_PIXELS_PER_TOKEN, 1)


def max_image_side() -> int:
    return int(_positive("MAX_IMAGE_SIDE", DEFAULT_MAX_IMAGE_SIDE, 64))


def tokens(width: int, height: int) -> int:
    """About how many tokens a picture of this size costs the model that reads it. An estimate, not a
    count: models differ, so the divisor and the size limit are settings (Claude's are the defaults)."""
    s = min(1.0, max_image_side() / max(1, width, height))
    return int(width * s * height * s / pixels_per_token())


def token_state() -> dict:
    """For status: how picture token costs are estimated."""
    return {"formula": f"width x height / {pixels_per_token():g}, after a side over {max_image_side()} px is scaled down",
            "approximate": True, "default": "width x height / 750 and 1568 px (Claude's published figures)",
            "env": f"{name('PIXELS_PER_TOKEN')} and {name('MAX_IMAGE_SIDE')}: set them for the model in use"}
