"""What works here: each recommended piece, found or missing, with the reason and the fix.

The core (numpy, OpenCV, the MCP SDK) is always there. Everything else is a separate install that is
looked for when it is used: FFmpeg and ffprobe, a capture backend, a Chromium-family browser, UI
Automation, WMI process start. ``state()`` is what ``status.features`` shows; a tool that needs a missing
piece answers with an error that says the same thing.
"""
from __future__ import annotations

from . import browsers, ffmpeg, policy
from .errors import ClipError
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


def headless_state(browser: dict) -> dict:
    """Headless browser pages: they need a Chromium-family browser and the DevTools port."""
    from . import launch
    if not browser["available"]:
        return {"available": False, "reason": "no Chromium-family browser was found", "install": browser.get("install")}
    if not policy.allowed("devtools"):
        return {"available": False, "reason": f"the DevTools port is switched off ({policy.DENY_ENV} lists devtools), "
                                              "and a headless page is reached only through it"}
    out = {"available": True, "using": browser["using"], "how": "launch(url=..., headless=true)"}
    try:
        mode = launch.headless_setting()
    except ClipError as e:
        return {"available": False, "reason": str(e)}
    why = launch.no_desktop()
    out["default"] = ("headless" if mode == "always" or (mode == "auto" and why) else "windowed")
    out["setting"] = f"{launch.HEADLESS_ENV} = {mode} (auto | always | never)"
    if why and mode == "auto":
        out["why_default"] = why
    flags = launch.headless_flags()
    if flags:
        out["browser_flags_added"] = flags
    return out


def _either(native: dict, headless: dict, what: str) -> dict:
    """A feature that works on native windows, on headless pages, or both."""
    out = {"available": native["available"] or headless["available"], "native_windows": native["available"],
           "headless_pages": headless["available"]}
    if not out["available"]:
        out["reason"] = f"{what}: native windows: {native.get('reason', 'missing')}; headless pages: "                         f"{headless.get('reason', 'missing')}"
        how = [x.get("install") for x in (native, headless) if x.get("install")]
        if how:
            out["install"] = "; ".join(dict.fromkeys(how))
    return out


def state() -> dict:
    """{feature: {available, reason?, install?, lost?, ...}}. The first entries are the pieces; the
    last four are what the tools need, each derived from the pieces."""
    parts = {**plat.features(), **ffmpeg.state(), "browser": browsers.state()}
    for key in ("capture", "ui_automation", "wmi_start"):        # a system without a backend has none of them
        parts.setdefault(key, {"available": False, "reason": parts["platform"].get("reason", "not supported here")})
    parts["headless"] = headless_state(parts["browser"])
    out = dict(parts)
    out["screenshots"] = _either(_needs(parts, "platform", "capture"), _needs(parts, "headless"), "screenshots")
    out["record_video"] = _either(_needs(parts, "platform", "capture", "ffmpeg"), _needs(parts, "headless", "ffmpeg"),
                                  "recording")
    out["video_files"] = _needs(parts, "ffmpeg", "ffprobe")
    out["page_elements"] = _either(_needs(parts, "platform", "browser"), _needs(parts, "headless"), "page elements")
    if out["page_elements"]["available"] and not policy.allowed("devtools"):
        out["page_elements"] = {"available": False,
                                "reason": f"the DevTools port is switched off ({policy.DENY_ENV} lists devtools)"}
    return out
