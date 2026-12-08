"""What works here: each recommended piece, found or missing, with the reason and the fix.

The core (numpy, OpenCV, the MCP SDK) is always there. Everything else is a separate install that is
looked for when it is used: FFmpeg and ffprobe, a capture backend, a Chromium-family browser, UI
Automation, WMI process start. ``state()`` is what ``status.features`` shows; a tool that needs a missing
piece answers with an error that says the same thing.
"""
from __future__ import annotations

from . import browsers, ffmpeg, policy
from .platform import plat


def _needs(parts: dict, *keys: str) -> dict:
    """A feature that needs several pieces: available when all are, else the reasons of the missing ones."""
    missing = [k for k in keys if not parts[k]["available"]]
    if not missing:
        return {"available": True}
    out = {"available": False, "reason": "; ".join(f"{k}: {parts[k].get('reason', 'missing')}" for k in missing)}
    how = list(dict.fromkeys(parts[k]["install"] for k in missing if parts[k].get("install")))
    if how:
        out["install"] = "; ".join(how)
    return out


def state() -> dict:
    """{feature: {available, reason?, install?, lost?, ...}}. The first entries are the pieces; the
    last four are what the tools need, each derived from the pieces."""
    parts = {**plat.features(), **ffmpeg.state(), "browser": browsers.state()}
    for key in ("capture", "ui_automation", "wmi_start"):        # a system without a backend has none of them
        parts.setdefault(key, {"available": False, "reason": parts["platform"].get("reason", "not supported here")})
    out = dict(parts)
    out["screenshots"] = _needs(parts, "platform", "capture")
    out["record_video"] = _needs(parts, "platform", "capture", "ffmpeg")
    out["video_files"] = _needs(parts, "ffmpeg", "ffprobe")
    out["page_elements"] = _needs(parts, "platform", "browser")
    if out["page_elements"]["available"] and not policy.allowed("devtools"):
        out["page_elements"] = {"available": False,
                                "reason": f"the DevTools port is switched off ({policy.DENY_ENV} lists devtools)"}
    return out
