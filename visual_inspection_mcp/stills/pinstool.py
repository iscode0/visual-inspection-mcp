"""The pins tool: named pins and regions, the working scope, the 3 x 3 drill-down grid, and positions
in every coordinate space. The arithmetic and the store are in ``pins.py``.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import core, screen, source
from .. import config, imaging, pins as pinning
from ..clips import ClipError
from ..errors import UsageError
from ..platform import plat


def _live_win(hwnd, like: dict | None = None) -> dict | None:
    """The window as it is now, or None when it is closed or minimized. ``like`` (a capture's source
    record) is what the handle showed when it was stored: Windows reuses handles, so a handle that now
    belongs to another program or another kind of window is not that window any more."""
    if not hwnd or not plat.window_exists(hwnd) or plat.is_minimized(hwnd):
        return None
    fx, fy, fw, fh = plat.frame_rect(hwnd)
    if fw < 1 or fh < 1:
        return None
    info = screen.window_info(hwnd, (fh, fw))
    if like:
        was = (str(like.get("process") or "").lower(), like.get("class") or "")
        now = (str(info.get("process") or "").lower(), info.get("class") or "")
        if (was[0] and was[0] != now[0]) or (was[1] and was[1] != now[1]):
            return None
    return info


def _draw_grid(pic: np.ndarray, box, view) -> None:
    """The nine cells of ``box`` (px of the source crop) drawn on a picture of it; view = (x0, y0, zoom):
    the picture shows the source from (x0, y0) at that zoom."""
    x0, y0, z = view
    zx, zy = z if isinstance(z, (tuple, list)) else (z, z)      # the picture's zoom along x and along y
    x, y, w, h = box

    def at(px, py):
        return int(round((px - x0) * zx)), int(round((py - y0) * zy))
    for k in range(4):
        for a, b in ((at(x + k * w / 3, y), at(x + k * w / 3, y + h)), (at(x, y + k * h / 3), at(x + w, y + k * h / 3))):
            cv2.line(pic, a, b, (0, 0, 0), 3)
            cv2.line(pic, a, b, (0, 255, 255), 1)
    cw, chh = w / 3 * zx, h / 3 * zy
    fs = 0.9 if min(cw, chh) >= 60 else 0.55 if min(cw, chh) >= 26 else 0.36
    for k in range(9):
        cx, cy = at(x + (k % 3 + 0.5) * w / 3, y + (k // 3 + 0.5) * h / 3)
        (tw, th), _ = cv2.getTextSize(str(k + 1), imaging.base.FONT, fs, 2)
        org = (cx - tw // 2, cy + th // 2)
        cv2.putText(pic, str(k + 1), org, imaging.base.FONT, fs, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(pic, str(k + 1), org, imaging.base.FONT, fs, (0, 255, 255), 1 if fs < 0.5 else 2, cv2.LINE_AA)


def _box_spaces(box, ld: source.Loaded, win_now: dict | None) -> dict:
    """A box given in px of a crop, in every space: the stored image, the window, the screen."""
    x, y, w, h = box
    out = {"px": [pinning.tidy(x + ld.origin[0]), pinning.tidy(y + ld.origin[1]), pinning.tidy(w), pinning.tidy(h)],
           "uv": [round(x / ld.img.shape[1], 5), round(y / ld.img.shape[0], 5), round(w / ld.img.shape[1], 5),
                  round(h / ld.img.shape[0], 5)]}
    if ld.base is not None and ld.win:
        fx, fy = ld.base[0] + ld.origin[0] + x, ld.base[1] + ld.origin[1] + y
        fw, fh = ld.win["frame_size"]
        out["frame_px"] = [pinning.tidy(fx), pinning.tidy(fy), pinning.tidy(w), pinning.tidy(h)]
        out["window_uv"] = [round(fx / fw, 5), round(fy / fh, 5), round(w / fw, 5), round(h / fh, 5)]
        c = ld.win.get("client_px")
        if c:
            out["client_px"] = [pinning.tidy(fx - c[0]), pinning.tidy(fy - c[1]), pinning.tidy(w), pinning.tidy(h)]
        same_size = bool(win_now) and list(win_now["frame_size"]) == [fw, fh]
        m = screen.screen_map(win_now if same_size else ld.win, (0, 0))
        out["screen"] = screen.screen_box(m, [fx, fy, w, h])
        if m and m.get("headless"):         # no screen: the page's own px, which a click step takes
            d = m["dpr"]
            out["page_css"] = [pinning.tidy(fx / d), pinning.tidy(fy / d), pinning.tidy(w / d), pinning.tidy(h / d)]
            out["click_page_px"] = [pinning.tidy(fx + w / 2), pinning.tidy(fy + h / 2)]
            out["screen_note"] = m["note"]
            return out
        if same_size:                       # a point to click is given only where the window is known to be
            out["click"] = screen.screen_point(m, fx + w / 2, fy + h / 2)["screen"]
            if list(win_now["screen_rect"]) != list(ld.win["screen_rect"]):
                out["window"] = {"rect_at_capture": list(ld.win["screen_rect"]), "rect_now": list(win_now["screen_rect"])}
                out["warning"] = "the window has moved since the capture; screen coordinates are for where it is now"
        elif win_now:
            out["window"] = {"rect_at_capture": list(ld.win["screen_rect"]), "rect_now": list(win_now["screen_rect"])}
            out["warning"] = ("the window has changed size since the capture: screen is where this cell was then, and no "
                              "click point is given. Capture the window again")
        else:
            out["warning"] = ("the window is closed, minimized or no longer the same window: screen is where this cell "
                              "was at the capture, and no click point is given")
    return out


def grid_view(ctx: core.Context, ref, path: str = "", budget: dict | None = None, scale=None, max_side=None) -> dict:
    """One step of the recursive 3 x 3 grid: the cell a path names, as a small picture with its nine
    sub-cells numbered, and its box in every space. The root is the picture the reference names."""
    ld = source.open_image(ctx, {"capture_id": ref} if isinstance(ref, str) else ref)
    img = imaging.colour.bgr(ld.img)
    H, W = img.shape[:2]
    g = pinning.grid_path(path, [0, 0, W, H])
    x, y, w, h = g["box"]
    if x >= W or y >= H or x + w <= 0 or y + h <= 0:
        raise ClipError(f"grid cell {g['path']!r} lies outside the picture")
    mx, my = max(0.0, (40 - w) / 2), max(0.0, (40 - h) / 2)        # a small cell is shown with what is round it
    x0, y0 = min(W - 1, max(0, int(np.floor(x - mx + 1e-6)))), min(H - 1, max(0, int(np.floor(y - my + 1e-6))))
    x1 = max(x0 + 1, min(W, int(np.ceil(x + w + mx - 1e-6))))
    y1 = max(y0 + 1, min(H, int(np.ceil(y + h + my - 1e-6))))
    crop = img[y0:y1, x0:x1]
    o = core.Out(ld.clip, budget, "grid", scale, max_side)
    side = float(max_side or 512)
    ch, cw = crop.shape[:2]
    if max(cw, ch) > side or scale:
        s = min(o.asked(cw, ch), side / max(cw, ch), imaging.sheets.fit_scale(cw, ch, o.left))
        pic = imaging.sheets.shrink(crop, s).copy()
        z = (pic.shape[1] / cw, pic.shape[0] / ch)       # the two differ by rounding, more so for a thin crop
    else:
        f = max(1, min(32, int(side // max(cw, ch))))
        while f > 1 and (cw * f) * (ch * f) / config.pixels_per_token() > o.left:
            f -= 1
        pic, z = cv2.resize(crop, (cw * f, ch * f), interpolation=cv2.INTER_NEAREST), float(f)
    _draw_grid(pic, g["box"], (x0, y0, z))
    e = o.add("cell", pic, f"grid cell {g['path'] or '(the whole picture)'} with its nine sub-cells numbered 1-9", exact=True)
    if e:
        e["to_native"] = core.mapping((x1 - x0, y1 - y0), e["size"], (ld.origin[0] + x0, ld.origin[1] + y0))
    hwnd = int(ld.clip.source.get("handle") or 0)
    cell = _box_spaces(g["box"], ld, _live_win(hwnd, ld.clip.source))
    out = {"capture_id": ld.clip.id, "path": g["path"], "depth": g["depth"], "cell": cell,
           "cell_px": g["cell_px"], "levels_left": g["levels_left"],
           "next": (f"append .1 to .9 to step into a sub-cell ({g['levels_left']} more levels reach 1 px); .c recentres "
                    "(a box 1.5x this cell about its centre, or c(u,v) about a point of it) when the target sits on a "
                    "boundary; a final @u,v names a point inside a cell"),
           "cells": "cells keep the proportions of the picture they divide (not square unless it is)",
           "image": e, "budget": o.budget()}
    if ld.facts:
        out["new_capture"] = True
    if cell.get("warning"):
        out["warning"] = cell.pop("warning")
        if "window" in cell:
            out["window"] = cell.pop("window")
    return out


def _xy(value, what: str) -> tuple[float, float]:
    """Two finite numbers a caller gave as a position."""
    try:
        x, y = (float(v) for v in value)
    except (TypeError, ValueError):
        raise UsageError(f"{what} is two numbers [x, y], not {value!r}") from None
    if not (np.isfinite(x) and np.isfinite(y)):
        raise UsageError(f"{what} is two finite numbers, not {value!r}")
    return x, y


def _to_frame_xy(spec, ld: source.Loaded | None, win: dict, scope, view=None) -> tuple[float, float]:
    """A position the caller gave, as px of the window frame. spec: a grid path, [x, y] px, or {"at": [x, y] |
    path, "uv": [u, v], "frame_px": [x, y]}; px, uv and paths refer to the image given (its crop), or
    without an image to the scope, else the window."""
    if isinstance(spec, (str, list, tuple)):
        spec = {"at": spec}
    if not isinstance(spec, dict):
        raise UsageError('a position is a grid path ("5.3.7"), [x, y] px, or {"at": [x, y] | path} | {"uv": [u, v]} | '
                        '{"frame_px": [x, y]}')
    if ld is not None:
        ox, oy = ld.base[0] + ld.origin[0], ld.base[1] + ld.origin[1]
        w, h = ld.img.shape[1], ld.img.shape[0]
    elif scope:
        ox, oy, w, h = scope[1]
    else:
        ox, oy, (w, h) = 0.0, 0.0, win["frame_size"]
    if spec.get("frame_px") is not None:
        return _xy(spec["frame_px"], "frame_px")
    if spec.get("uv") is not None:
        u, v = _xy(spec["uv"], "uv")
        return ox + u * w, oy + v * h
    at = spec.get("at")
    if isinstance(at, str):
        px, py = pinning.grid_path(at, [0, 0, w, h])["point"]
        return ox + px, oy + py
    if at is None or len(at) != 2:
        raise UsageError('a position is a grid path ("5.3.7"), [x, y] px, or {"at": [x, y] | path} | {"uv": [u, v]} | '
                        '{"frame_px": [x, y]}')
    x, y = _xy(at, "a position")
    if view is not None and ld is not None:
        b = core.from_view([x, y, 0, 0], view, w, h)
        if isinstance(view, dict):               # to_native: px of the stored image
            return ld.base[0] + b[0], ld.base[1] + b[1]
        x, y = b[0], b[1]
    return ox + x, oy + y


def pins_tool(ctx: core.Context, action: str = "get", target: dict | None = None, image=None, pins: dict | None = None,
              regions: dict | None = None, names: list | None = None, scope=None, settings: dict | None = None,
              cell: str = "", file: str = "", view=None, picture: bool = False, budget: dict | None = None,
              scale=None, max_side=None) -> dict:
    """Pins, regions, scope, the 3 x 3 grid, and saving them: see the pins module. One entry point.
    ``cell`` is a grid path ("5.3.7") for the grid action; ``file`` is the layout file for save and load."""
    action = (action or "get").lower()
    if action == "load":
        return pinning.load(ctx.marks, file)
    ld = None
    hwnd = None
    if action == "grid":
        if not image and not target:
            raise UsageError("grid needs an image (a capture) or a target")
        return grid_view(ctx, image or {"target": target}, cell, budget, scale, max_side)
    if image:
        ld = source.open_image(ctx, {"capture_id": image} if isinstance(image, str) else image)
        if ld.base is None or not ld.win:
            raise ClipError("this picture has no window position: it was not captured from a window by this server "
                            "(an image file, a video clip, or a capture made before positions were recorded)")
        hwnd = int(ld.clip.source.get("handle") or 0)
    if target:
        hwnd = ctx.resolve(target)
    # a handle named by the caller is the caller's choice; one read from a stored capture must still be that window
    now = _live_win(hwnd, None if target or ld is None else ld.clip.source)
    win = now or (ld.win if ld else None)
    if win is not None and "process" not in win:     # a shot's window record carries no identity: its capture does
        win = {**win, **{k: ld.clip.source.get(k) for k in ("process", "class", "title")}}
    if action == "save":
        e = ctx.marks.entry(win) if win else None
        if win and e is None:
            raise ClipError("this app has no pins, regions or settings to save")
        return pinning.save(ctx.marks, file, e)
    if win is None:
        raise UsageError("give a target (a window) or an image (a capture of one)")
    place_win = ld.win if ld else win            # the window as it was where the positions were read
    if min(win["frame_size"]) < 1 or min(place_win["frame_size"]) < 1:
        raise ClipError(f"the window has no size ({list(win['frame_size'])}): nothing can be placed in it")
    e = ctx.marks.entry(win)
    fresh = e is None                            # a new app's entry joins the session only when a set succeeds
    if fresh:
        a = pinning.app_of(win)
        e = {"process": a["process"], "class": a["class"], "title": None, "pins": {}, "regions": {}, "scope": None,
             "settings": {}}
    out: dict = {"action": action}
    if action in ("set", "get"):
        # every change is made on a copy and taken over at the end, so a set that fails half way stores nothing
        work = {**e, "pins": dict(e["pins"]), "regions": dict(e["regions"]), "settings": dict(e["settings"])}
        sc = ctx.marks.scope(win) if ld is None else None
        size0 = place_win["frame_size"]
        made = []
        for kind, given in (("pins", pins), ("regions", regions)):
            if given is not None and not isinstance(given, dict):
                raise UsageError(f"{kind} is an object {{name: ...}}, not {type(given).__name__}")
        for name, spec in (pins or {}).items():
            name = pinning.check_name(name, "pin")
            mode = spec.get("anchor", "uv") if isinstance(spec, dict) else "uv"
            x, y = _to_frame_xy(spec, ld, place_win, sc, view)
            work["pins"][name] = pinning.place(x, y, size0, mode)
            made.append(name)
        for name, spec in (regions or {}).items():
            name = pinning.check_name(name, "region")
            if not isinstance(spec, (str, list, dict)):
                raise UsageError(f"region {name!r}: give a grid path, a box [x, y, w, h] or an object")
            spec = {"cell": spec} if isinstance(spec, str) else {"box": spec} if isinstance(spec, list) else dict(spec)
            mode = spec.get("anchor", "uv")
            if spec.get("pins"):
                if not isinstance(spec["pins"], list):
                    raise UsageError(f"region {name!r}: pins is a list of pin names")
                miss = [p for p in spec["pins"] if p not in work["pins"]]
                if miss or len(spec["pins"]) < 2:
                    raise UsageError(f"region {name!r} needs two or more known pins; unknown: {miss}")
                work["regions"][name] = {"pins": [str(p) for p in spec["pins"]]}
            else:
                if spec.get("corners"):
                    pts = [_to_frame_xy(c, ld, place_win, sc, view) for c in spec["corners"]]
                elif spec.get("cell", spec.get("path")) is not None:      # a grid cell ("path" is the older name)
                    if ld is not None:
                        root = [ld.base[0] + ld.origin[0], ld.base[1] + ld.origin[1], ld.img.shape[1], ld.img.shape[0]]
                    else:
                        root = list(sc[1]) if sc else [0, 0, *size0]
                    b = pinning.grid_path(spec.get("cell", spec.get("path")), root)["box"]
                    pts = [(b[0], b[1]), (b[0] + b[2], b[1] + b[3])]
                elif spec.get("region_id") is not None:
                    if ld is None:
                        raise UsageError("region_id needs the image (capture) whose layout map it is from")
                    rr, _ = source.region_ref(ld.clip, {"region_id": spec["region_id"]})
                    b = rr["region"]
                    pts = [(ld.base[0] + b[0], ld.base[1] + b[1]), (ld.base[0] + b[0] + b[2], ld.base[1] + b[1] + b[3])]
                elif spec.get("box") is not None or spec.get("uv") is not None:
                    try:
                        b = [float(v) for v in (spec.get("box") or spec.get("uv"))]
                    except (TypeError, ValueError):
                        b = []
                    if len(b) != 4 or not all(np.isfinite(v) for v in b):
                        raise UsageError("a region's box is four finite numbers [x, y, w, h]")
                    key = "at" if spec.get("box") is not None else "uv"
                    pts = [_to_frame_xy({key: b[:2]}, ld, place_win, sc, view),
                           _to_frame_xy({key: [b[0] + b[2], b[1] + b[3]]}, ld, place_win, sc, view)]
                else:
                    raise UsageError(f'region {name!r}: give "pins": [names], "box": [x, y, w, h], "uv": [u, v, w, h], '
                                    '"corners": [position, position], "cell": grid path, or "region_id"')
                if len(pts) < 2:
                    raise UsageError(f"region {name!r} needs two or more corners")
                ids = []
                for k, (x, y) in enumerate(pts):
                    pn = f"{name}:{'ab'[k] if k < 2 else k}"
                    work["pins"][pn] = pinning.place(x, y, size0, mode)
                    ids.append(pn)
                work["regions"][name] = {"pins": ids}
            made.append(name)
        if action == "set":
            if settings:
                checked = pinning.check_settings(settings)
                for k, v in checked.items():
                    if k == "title":
                        work["title"] = v or None
                    elif v is None:
                        work["settings"].pop(k, None)
                    else:
                        work["settings"][k] = v
            if scope:
                if scope not in work["regions"]:
                    raise UsageError(f"scope names a region; known: {sorted(work['regions'])}")
                work["scope"] = scope
            for name in work["regions"]:                 # every region must still resolve before anything is kept
                pinning.box_of(work, name, size0)
            e.update(work)                               # all of it was valid: take it over
            if fresh:
                ctx.marks.apps.append(e)
            work = e
            out["stored"] = made
            out["note"] = ("held for this session only. Saving (action save, with a path) is never automatic: ask the "
                           "user first, and follow the project's and the user's rules about where files go")
        m = screen.screen_map(win, (0, 0))
        im = None
        if ld is not None:
            im = {"offset": (ld.base[0], ld.base[1]), "size": (ld.img.shape[1] + ld.origin[0], ld.img.shape[0] + ld.origin[1]),
                  "frame_size": ld.win["frame_size"]}
        want = [str(n) for n in names] if names else (made if (pins or regions) else None)
        out.update(pinning.table(work, win, lambda x, y: screen.screen_point(m, x, y), want, im))
        out["app"] = {"process": win.get("process"), "class": win.get("class"), "title_pattern": e.get("title")}
        out["spaces"] = ("frame_px: px of the captured window image; window_uv: fractions of it; client_px: px of the "
                         "client area; screen: " + screen.SCREEN_NOTE + "; image_px: native px of the capture given; region_uv: "
                         "fractions of the scope")
        if win.get("headless"):
            out["spaces"] = ("frame_px: px of the captured page (CSS px x its device pixel ratio); window_uv: fractions "
                             "of it; page_css: CSS px of the viewport; screen: null, " + screen.HEADLESS_NOTE
                             + "; image_px: native px of the capture given; region_uv: fractions of the scope")
        if now is None:
            out["warning"] = "the window is closed or minimized: positions are those of the capture"
        elif ld is not None and list(now["screen_rect"]) != list(ld.win["screen_rect"]):
            was, cur = ld.win["screen_rect"], now["screen_rect"]
            out["window"] = {"rect_at_capture": list(was), "rect_now": list(cur)}
            out["warning"] = ("the window has moved since the capture; screen coordinates are for where it is now"
                              if list(was[2:]) == list(cur[2:]) else
                              "the window has changed size since the capture: positions were mapped to the new size by "
                              "each pin's anchor mode (see resized); check them with picture true")
        if e.get("settings") and action == "get":
            out["settings"] = e["settings"]
        if picture:
            out["image"], out["budget"] = _pin_overlay(ctx, work, target, ld, win, budget, scale, max_side)
        return out
    if action == "remove":
        gone = []
        every = names in (None, ["*"], "*")
        for n in (list(e["regions"]) + [k for k in e["pins"] if ":" not in k] if every else names):
            n = str(n)
            if n in e["regions"]:
                for p in e["regions"].pop(n)["pins"]:
                    if p.startswith(n + ":"):
                        e["pins"].pop(p, None)
                if e.get("scope") == n:
                    e["scope"] = None
                gone.append(n)
            elif n in e["pins"]:
                used = [r for r, v in e["regions"].items() if n in v["pins"]]
                if used:
                    raise ClipError(f"pin {n!r} is a corner of region(s) {used}; remove them first")
                del e["pins"][n]
                gone.append(n)
        return {"action": "remove", "removed": gone, "pins": sorted(k for k in e["pins"] if ":" not in k),
                "regions": sorted(e["regions"]), "scope": e.get("scope")}
    if action == "scope":
        if scope:
            if scope not in e["regions"]:
                raise UsageError(f"scope names a region; known: {sorted(e['regions'])}")
            e["scope"] = scope
            b = pinning.box_of(e, scope, win["frame_size"])
            return {"action": "scope", "scope": scope, "frame_px": [pinning.tidy(v) for v in b],
                    "effect": "live captures of this window (screenshot, inspect_layout, the grid, sequences) now show this "
                              "region unless they name another; fractions are fractions of it. Results still report "
                              'window and screen coordinates. "anchor": "window" | "client" | "viewport" still reach '
                              'outside; clear with scope ""'}
        e["scope"] = None
        return {"action": "scope", "scope": None, "effect": "cleared: live captures show the whole window again"}
    raise UsageError('action is "set", "get", "grid", "scope", "remove", "save" or "load"')


def _pin_overlay(ctx: core.Context, e: dict, target, ld: source.Loaded | None, win: dict, budget, scale, max_side):
    """A small picture of the window (or of the capture given) with every pin and region drawn on it: the
    way to check that they still land in the right place, since nothing is matched by appearance."""
    if ld is None:
        clip, _ = source.capture_still(ctx, {"target": target, "anchor": "window"})
        img, off, size = imaging.colour.bgr(core.read_image(clip.video)), (0.0, 0.0), win["frame_size"]
    else:
        clip, img = ld.clip, imaging.colour.bgr(ld.img)
        off, size = (ld.base[0] + ld.origin[0], ld.base[1] + ld.origin[1]), ld.win["frame_size"]
    H, W = img.shape[:2]
    o = core.Out(clip, budget, "pins", scale, max_side or (None if scale else 640))
    s = min(o.asked(W, H), imaging.sheets.fit_scale(W, H, o.left))
    pic = imaging.sheets.shrink(img, s).copy()
    f = pic.shape[1] / W

    def at(x, y):
        return int(round((x - off[0]) * f)), int(round((y - off[1]) * f))

    def text(t, org, col):
        cv2.putText(pic, t, org, imaging.base.FONT, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(pic, t, org, imaging.base.FONT, 0.4, col, 1, cv2.LINE_AA)
    for name in e["regions"]:
        b = pinning.box_of(e, name, size)
        col = (255, 255, 0) if e.get("scope") == name else (0, 220, 255)
        a, z = at(b[0], b[1]), at(b[0] + b[2], b[1] + b[3])
        cv2.rectangle(pic, a, z, (0, 0, 0), 3)
        cv2.rectangle(pic, a, z, col, 1)
        text(name + (" (scope)" if e.get("scope") == name else ""), (a[0] + 3, a[1] + 13), col)
    for name, p in e["pins"].items():
        if ":" in name:
            continue
        x, y, _ = pinning.resolve(p, size)
        c = at(x, y)
        cv2.drawMarker(pic, c, (0, 0, 0), cv2.MARKER_CROSS, 13, 3)
        cv2.drawMarker(pic, c, (255, 0, 255), cv2.MARKER_CROSS, 13, 1)
        text(name, (c[0] + 6, c[1] - 5), (255, 0, 255))
    entry = o.add("pins", pic, "pins (magenta crosses) and regions (boxes; the scope in cyan) where they are now", exact=True)
    if entry:
        entry["scale"] = round(s, 4)
        entry["to_native"] = core.mapping((W, H), entry["size"], (0, 0) if ld is None else ld.origin)
        entry["capture_id"] = clip.id
    return entry, o.budget()
