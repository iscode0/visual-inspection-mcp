"""Viewport sizes: resizing the real window so that its page or client area has a wanted size, and
putting it back. Nothing is emulated.
"""
from __future__ import annotations

import time

from . import core
from .. import cdp, policy, validate
from ..clips import ClipError
from ..errors import UsageError
from ..platform import plat


def parse_viewport(spec, current: tuple[int, int]) -> tuple[int, int, str]:
    """A viewport request -> (width, height, label). Sizes are CSS pixels for a browser page and physical
    pixels of the client area for any other window."""
    usage = ("viewport is a preset name, [width, height], \"WxH\", an aspect such as \"16:9\", or "
             "{\"width\", \"height\"} / {\"aspect\", \"width\"}")

    def side(v, name):
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise UsageError.about("screenshot", f"viewport {name} must be a number, not {v!r}. {usage}") from None
        return validate.integer(round(v) if v == v and abs(v) != float("inf") else v, f"viewport {name}", 16, 16384)

    def aspect(text, width):
        parts = str(text).replace("/", ":").split(":")
        if len(parts) != 2:
            raise UsageError.about("screenshot", f"an aspect is \"W:H\" such as \"16:9\", not {text!r}")
        try:
            a, b = (float(v) for v in parts)
        except ValueError:
            raise UsageError.about("screenshot", f"an aspect is \"W:H\" such as \"16:9\", not {text!r}") from None
        a, b = validate.number(a, "viewport aspect width", 0.01, 1000), validate.number(b, "viewport aspect height", 0.01, 1000)
        return side(width, "width"), side(width * b / a, "height"), f"{a:g}:{b:g}"

    if isinstance(spec, str):
        s = spec.strip().lower()
        if s in core.VIEWPORTS:
            return (*core.VIEWPORTS[s], s)
        if ":" in s or "/" in s:
            return aspect(s, current[0])
        if "x" in s:
            parts = s.split("x")
            if len(parts) != 2:
                raise UsageError.about("screenshot", f"unknown viewport {spec!r}; {usage}")
            a, b = side(parts[0], "width"), side(parts[1], "height")
            return a, b, f"{a}x{b}"
        raise UsageError.about("screenshot", f"unknown viewport {spec!r}; presets: {sorted(core.VIEWPORTS)}, or \"WxH\", [w, h], \"16:9\"")
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        a, b = side(spec[0], "width"), side(spec[1], "height")
        return a, b, f"{a}x{b}"
    if isinstance(spec, dict):
        odd = sorted(set(spec) - {"aspect", "width", "height", "preset", "dpr", "mobile"})
        if odd:
            raise UsageError.about("screenshot", f"viewport has no {odd[0]!r}; {usage}")
        if spec.get("aspect"):
            return aspect(spec["aspect"], spec.get("width") or current[0])
        if spec.get("preset"):
            return parse_viewport(spec["preset"], current)
        if "width" in spec and "height" in spec:
            a, b = side(spec["width"], "width"), side(spec["height"], "height")
            return a, b, f"{a}x{b}"
    raise UsageError.about("screenshot", usage)


def _place(rect: list[int], hwnd: int) -> list[int]:
    """Where a window of this size can go without covering another monitor: on its own monitor when it
    fits, otherwise hanging over a desktop edge that has no monitor beyond it."""
    x, y, w, h = rect
    mons = plat.monitors()
    fx, fy, fw, fh = plat.frame_rect(hwnd)
    cx, cy = fx + fw // 2, fy + fh // 2
    m = next((mm for mm in mons if mm["rect"][0] <= cx < mm["rect"][0] + mm["rect"][2]
              and mm["rect"][1] <= cy < mm["rect"][1] + mm["rect"][3]), mons[0])
    mx, my, mw, mh = m["work_rect"]
    others = [mm["rect"] for mm in mons if mm["index"] != m["index"]]

    def axis(pos, size, lo, span, horizontal):
        if size <= span:
            return min(max(pos, lo), lo + span - size)
        for cand in (lo + span - size, lo):            # hang over the near edge, or over the far edge
            r = [cand, my, size, mh] if horizontal else [mx, cand, mw, size]
            if not any(r[0] < o[0] + o[2] and r[0] + r[2] > o[0] and r[1] < o[1] + o[3] and r[1] + r[3] > o[1]
                       for o in others):
                return cand
        raise ClipError(f"a window of {w}x{h} px does not fit monitor {m['index']} (work area {mw}x{mh}) and would "
                        "cover another monitor; ask for a smaller viewport")
    return [axis(x, w, mx, mw, True), axis(y, h, my, mh, False), w, h]


def _headless_viewport(hwnd: int, spec) -> dict:
    """A headless page has no window to resize: its viewport is set directly (Emulation.setDeviceMetricsOverride),
    with a device pixel ratio ("dpr") and the mobile flag when the request is an object that names them."""
    was = plat.headless.viewport(hwnd)
    want_w, want_h, label = parse_viewport(spec, (was["width"], was["height"]))
    dpr = mobile = None
    if isinstance(spec, dict):
        if spec.get("dpr") is not None:
            dpr = validate.number(spec["dpr"], "viewport dpr", 0.25, 8)
        if spec.get("mobile") is not None:
            mobile = bool(spec["mobile"])
    got = plat.headless.set_viewport(hwnd, want_w, want_h, dpr, mobile)
    now = plat.headless.viewport(hwnd)
    out = {"requested": [want_w, want_h], "label": label, "unit": "css px", "reached": got["css"],
           "reached_px": got["px"], "device_pixel_ratio": got["dpr"], "mobile": now["mobile"], "headless": True,
           "window_rect": list(plat.frame_rect(hwnd)), "restore_viewport": was, "offscreen_fraction": 0.0,
           "how": "the page's viewport was set directly (Emulation.setDeviceMetricsOverride); there is no window"}
    out["exact"] = out["reached"] == [want_w, want_h]
    if not out["exact"]:
        out["note"] = f"the page reports a {got['css'][0]}x{got['css'][1]} viewport, not the {want_w}x{want_h} asked for"
    return out


def set_viewport(ctx: core.Context, hwnd: int, spec) -> dict:
    """Resize the real window until its page (browser) or client area (other apps) has the asked size.
    Nothing is scaled or emulated. Returns what was reached and the rectangle to restore. A headless page's
    viewport is set directly instead."""
    if plat.is_headless(hwnd):
        return _headless_viewport(hwnd, spec)
    policy.require("window_moves")          # the real window is resized
    if isinstance(spec, dict) and (spec.get("dpr") is not None or spec.get("mobile") is not None):
        raise UsageError.about("screenshot", "viewport dpr and mobile are for a headless page; a visible window keeps its "
                               "monitor's pixel ratio")
    if plat.is_minimized(hwnd):
        raise ClipError("target window is minimized; call list_windows(target, action='restore_no_focus') first")
    cls = plat.window_class(hwnd)
    browser = plat.is_chromium(cls)

    def view_px():
        v = plat.content_screen_rect(hwnd) if browser else None
        return (v or plat.client_screen_rect(hwnd))[2:]

    dpr, page = 1.0, None
    if browser:
        try:
            page = ctx.page(hwnd)
            dpr = float(page.metrics()["dpr"])
        except cdp.CdpError:
            page = None
            dpr = (plat.monitor_of(hwnd) or {}).get("scale", 1.0)
    try:
        cur = view_px()
        want_w, want_h, label = parse_viewport(spec, (round(cur[0] / dpr), round(cur[1] / dpr)))
        want = (round(want_w * dpr), round(want_h * dpr))
        original = list(plat.frame_rect(hwnd))
        placed = None
        try:
            for _ in range(5):
                cur = view_px()
                fx, fy, fw, fh = plat.frame_rect(hwnd)
                if tuple(cur) == want and (placed is None or [fx, fy] == placed[:2]):
                    break
                # the window's own frame may change as it is resized (a browser adds its border), so the
                # size is corrected by what the page area still lacks, and the place is checked again
                placed = _place([original[0], original[1], fw + want[0] - cur[0], fh + want[1] - cur[1]], hwnd)
                _move_exact(hwnd, placed)
            got = view_px()
            css = None
            if page is not None:
                page.frame_presented(2)
                m = page.metrics()
                css = [m["width"], m["height"]]
        except BaseException:
            # the window may already have been moved or resized: the caller gets no restore rectangle
            # from a call that failed, so it is put back here
            if placed is not None and plat.window_exists(hwnd):
                try:
                    _move_exact(hwnd, original)
                except Exception:
                    pass
            raise
        out = {"requested": [want_w, want_h], "label": label, "unit": "css px" if browser else "px",
               "reached": css or [round(got[0] / dpr), round(got[1] / dpr)], "reached_px": list(got),
               "device_pixel_ratio": dpr, "window_rect": list(plat.frame_rect(hwnd)), "restore_rect": original,
               "offscreen_fraction": plat.offscreen_fraction(hwnd)}
        out["exact"] = out["reached"] == [want_w, want_h]
        if not out["exact"]:
            out["note"] = (f"the window could not take a {want_w}x{want_h} viewport (the app or Windows limits its "
                           f"size); it has {out['reached'][0]}x{out['reached'][1]}. Nothing was scaled to make up for it.")
        return out
    finally:
        if page is not None:
            page.close()


def _move_exact(hwnd: int, rect: list[int], tries: int = 4) -> bool:
    """Move and resize without activating, and check the result: a window's invisible border can change
    as it is resized, which throws a single move off by its width."""
    for _ in range(tries):
        plat.move_window(hwnd, rect)
        time.sleep(0.1)
        if list(plat.frame_rect(hwnd)) == list(rect):
            return True
    return False


def restore_viewport(hwnd: int, info: dict) -> None:
    if info and info.get("restore_viewport") and plat.window_exists(hwnd):
        v = info["restore_viewport"]
        plat.headless.set_viewport(hwnd, v["width"], v["height"], v["dpr"], v["mobile"])
        return
    if info and plat.window_exists(hwnd):
        _move_exact(hwnd, info["restore_rect"])
