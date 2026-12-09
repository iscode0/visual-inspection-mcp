"""Hints in results, shown only when a call pattern shows that a cheaper way exists.

A hint is one short sentence in a result's ``hint`` field. It appears when a pattern shows (the third
single-frame look at one video within a few minutes, the third full-size screenshot of one window), at
most once per pattern for the life of the server process, and never after the caller has used the option
it suggests. Nothing else is counted or kept: a few call times in memory, gone when the server stops.
"""
from __future__ import annotations

import threading
import time

WINDOW_S = 300.0         # calls further apart than this do not make a pattern
REPEATS = 3              # the call that completes the pattern carries the hint
BIG_PICTURE_TOKENS = 300  # a picture smaller than this costs too little to be worth a hint

TEXT = {
    "frames": ('several frames? video_frame with keyframes: [...] (or inspect_views items) puts them on one '
               'labelled sheet, at one call and fewer tokens'),
    "overview": ('look at an overview first: out {"scale": 0.25} costs about a sixteenth; then crop closer with '
                 '{"capture_id", "region"} from the same stored capture'),
}

_lock = threading.Lock()
_calls: dict[tuple[str, str], list[float]] = {}     # (pattern, subject) -> times of the calls that count
_shown: set[str] = set()                            # patterns whose hint was given
_used: set[str] = set()                             # patterns whose suggested option the caller has used
clock = time.monotonic


def reset() -> None:
    """Forget everything (tests)."""
    with _lock:
        _calls.clear()
        _shown.clear()
        _used.clear()


def used(pattern: str) -> None:
    """The caller used the option this pattern's hint suggests: its hint is never shown from now on."""
    with _lock:
        _used.add(pattern)
        for key in [k for k in _calls if k[0] == pattern]:
            del _calls[key]


def seen(pattern: str, subject) -> str | None:
    """One call that belongs to the pattern, about ``subject`` (a capture, a window). Returns the hint when
    this call completes the pattern and the hint was neither shown nor made pointless before."""
    now = clock()
    with _lock:
        if pattern in _shown or pattern in _used:
            return None
        times = [t for t in _calls.get((pattern, str(subject)), []) if now - t <= WINDOW_S] + [now]
        _calls[(pattern, str(subject))] = times
        if len(times) < REPEATS:
            return None
        _shown.add(pattern)
        for key in [k for k in _calls if k[0] == pattern]:
            del _calls[key]
        return TEXT[pattern]


def add(result, pattern: str, subject) -> None:
    """Count the call and put the hint into ``result`` when it is due (a result with an error is not counted)."""
    if not isinstance(result, dict) or "error" in result:
        return
    text = seen(pattern, subject)
    if text and "hint" not in result:
        result["hint"] = text


# ------------------------------------------------------------------ the patterns, as the tools see them

def after_video_frame(result: dict, capture_id: str, keyframes) -> None:
    """video_frame: one frame of a stored video counts toward "frames"; a sheet of keyframes is the option."""
    if keyframes:
        used("frames")
    elif capture_id:
        add(result, "frames", capture_id)


def after_sheet() -> None:
    """inspect_views items: one sheet of several pictures, the other option the "frames" hint names."""
    used("frames")


def after_screenshot(result: dict, image, out) -> None:
    """screenshot: a full-size picture of a live window counts toward "overview"; out.scale or max_side is
    the option. A frame of a stored video (keyframe or frame) counts toward "frames"."""
    if isinstance(out, dict) and (out.get("scale") or out.get("max_side")):
        used("overview")
    if not isinstance(image, dict) or not isinstance(result, dict) or "error" in result:
        return
    if image.get("capture_id") and (image.get("keyframe") is not None or image.get("frame") is not None):
        add(result, "frames", image["capture_id"])
        return
    if not image.get("target"):
        return
    pic = result.get("image") or {}
    if pic.get("scale") or (pic.get("tokens") or 0) < BIG_PICTURE_TOKENS:
        return
    win = result.get("window") or {}
    add(result, "overview", win.get("handle") or repr(sorted(image["target"].items())))
