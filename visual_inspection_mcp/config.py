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
    VISUAL_INSPECTION_KEEP_LEFTOVERS    1 = do not close programs a killed server left running

Others are documented where they are used: _LOG (log.py), _ALLOW / _DENY / _PATHS (policy.py), _ENCODER
(capture.py), _NO_WMI and _NO_COM_FIX (the Windows backend).

Default data folder: the folder "visual-inspection-mcp" under %LOCALAPPDATA% on Windows, under ~/Library/Application Support
on macOS, and under $XDG_DATA_HOME (~/.local/share) elsewhere.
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


def default_data_dir() -> Path:
    if sys.platform == "win32":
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


def folders() -> dict:
    """For status: where the server keeps its files, and the variables that move them."""
    return {"data": str(data_dir()), "clips": str(clips_dir()), "profiles": str(profiles_dir()), "logs": str(log_dir()),
            "env": f"{name('DATA_DIR')} moves all of them; {name('CLIPS_DIR')}, {name('PROFILES_DIR')} and "
                   f"{name('LOG_DIR')} move one each"}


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
