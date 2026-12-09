"""Where a captured window was on screen: its client and page areas in the captured image, its monitor,
and the map from picture px to physical screen px.
"""
from __future__ import annotations

from .. import pins as pinning
from ..platform import plat
from ..platform.headless import SCREEN_NOTE as HEADLESS_NOTE


def _headless_info(hwnd: int, frame_shape) -> dict:
    """A headless page: the whole picture is the page (a full-page capture may run past the viewport), and
    there is no screen around it."""
    ih, iw = frame_shape[:2]
    d = plat.describe(hwnd)
    whole = [0, 0, iw, ih]
    info = {"handle": int(hwnd), "title": d["title"], "process": d["process"], "class": d["class"],
            "headless": True, "dpr": d["viewport"]["dpr"], "url": d.get("url"),
            "screen_rect": list(d["rect"]), "frame_size": [iw, ih], "client_px": list(whole), "viewport_px": list(whole),
            "client_screen_rect": list(d["rect"]), "monitor": None}

    def to_frame(r):
        return [int(v) for v in r]
    info["_to_frame"] = to_frame
    return info


def window_info(hwnd: int, frame_shape) -> dict:
    """Where things are in the captured window image: the client area and, for a browser, the page."""
    if plat.is_headless(hwnd):
        return _headless_info(hwnd, frame_shape)
    ih, iw = frame_shape[:2]
    fx, fy, fw, fh = plat.frame_rect(hwnd)
    sx, sy = iw / max(1, fw), ih / max(1, fh)

    def to_frame(r):
        x, y, w, h = r
        x0, y0 = round((x - fx) * sx), round((y - fy) * sy)
        return [x0, y0, round((x + w - fx) * sx) - x0, round((y + h - fy) * sy) - y0]

    d = plat.describe(hwnd)
    info = {"handle": int(hwnd), "title": d["title"], "process": d["process"], "class": d["class"],
            "screen_rect": [fx, fy, fw, fh], "frame_size": [iw, ih],
            "client_px": to_frame(plat.client_screen_rect(hwnd))}
    if plat.is_chromium(d["class"]):
        v = plat.content_screen_rect(hwnd)
        if v:
            info["viewport_px"] = to_frame(v)
    info["client_screen_rect"] = list(plat.client_screen_rect(hwnd))
    info["monitor"] = monitor_of([fx, fy, fw, fh])
    if d.get("hdr"):            # captured colours are not reliable on a monitor in HDR mode: every result says so
        info["hdr"], info["hdr_note"] = True, d["hdr_note"]
    info["_to_frame"] = to_frame
    return info


def monitor_of(rect: list[int]) -> dict:
    """The monitor a screen rectangle belongs to, as Windows decides it: the one holding the largest part
    of it (else the nearest to its centre): index, rect, scale."""
    mons = plat.monitors()
    cx, cy = rect[0] + rect[2] / 2, rect[1] + rect[3] / 2

    def shared(m):
        x, y, w, h = m["rect"]
        return (max(0, min(x + w, rect[0] + rect[2]) - max(x, rect[0]))
                * max(0, min(y + h, rect[1] + rect[3]) - max(y, rect[1])))

    def off(m):
        x, y, w, h = m["rect"]
        return max(x - cx, 0, cx - (x + w)) + max(y - cy, 0, cy - (y + h))
    m = min(mons, key=lambda m: (-shared(m), off(m))) if mons else {"index": 0, "rect": [0, 0, 0, 0], "scale": 1.0}
    return {"index": m["index"], "rect": list(m["rect"]), "scale": m["scale"]}


SCREEN_NOTE = ("physical px of the virtual desktop (what SetCursorPos / SendInput and this server use). A computer-use "
               "tool takes coordinates in the px of its own screenshot: use in_monitor (px from that monitor's "
               "top-left), times screenshot size / monitor size if its screenshot is scaled (for a screenshot in "
               "logical px that is in_monitor / dpi_scale)")


def screen_map(win: dict | None, base=(0, 0)) -> dict | None:
    """How px of a stored picture become screen px: screen = origin + px * factor (physical px). ``base``
    is the picture's top-left in the captured window image. None when the picture has no window."""
    if not win or not win.get("screen_rect") or not win.get("frame_size"):
        return None
    if win.get("headless"):
        return {"headless": True, "screen": None, "origin": [pinning.tidy(base[0]), pinning.tidy(base[1])],
                "dpr": win.get("dpr") or 1.0, "note": HEADLESS_NOTE}
    sx, sy, sw, sh = win["screen_rect"]
    fw, fh = win["frame_size"]
    fx, fy = sw / max(1, fw), sh / max(1, fh)
    mon = win.get("monitor") or monitor_of(win["screen_rect"])
    out = {"origin": [pinning.tidy(sx + base[0] * fx), pinning.tidy(sy + base[1] * fy)]}
    if abs(fx - 1) > 1e-6 or abs(fy - 1) > 1e-6:
        out["factor"] = [round(fx, 6), round(fy, 6)]
    out.update(dpi_scale=mon["scale"], monitor=mon["index"], monitor_origin=mon["rect"][:2],
               window_rect=list(win["screen_rect"]))
    if win.get("client_screen_rect"):
        out["client_rect"] = list(win["client_screen_rect"])
    return out


def screen_point(m: dict | None, x: float, y: float) -> dict:
    if not m:
        return {"screen": None}
    if m.get("headless"):              # no screen: where it is in the page instead
        px, py = m["origin"][0] + x, m["origin"][1] + y
        return {"screen": None, "page_px": [pinning.tidy(px), pinning.tidy(py)],
                "page_css": [pinning.tidy(px / m["dpr"]), pinning.tidy(py / m["dpr"])]}
    fx, fy = m.get("factor") or (1.0, 1.0)
    px, py = m["origin"][0] + x * fx, m["origin"][1] + y * fy
    # no "logical" (physical / dpi_scale of the whole desktop): that is right only on a primary monitor at
    # 0,0 and matches no coordinate system on any other. in_monitor with the monitor's dpi_scale is exact.
    return {"screen": [pinning.tidy(px), pinning.tidy(py)],
            "in_monitor": [pinning.tidy(px - m["monitor_origin"][0]), pinning.tidy(py - m["monitor_origin"][1])]}


def screen_box(m: dict | None, box) -> list | None:
    if not m or m.get("headless"):
        return None
    fx, fy = m.get("factor") or (1.0, 1.0)
    return [pinning.tidy(m["origin"][0] + box[0] * fx), pinning.tidy(m["origin"][1] + box[1] * fy), pinning.tidy(box[2] * fx), pinning.tidy(box[3] * fy)]
