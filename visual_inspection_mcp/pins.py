"""Pins, named regions and scope: ways for the caller to point at places in a window and keep them.

The caller decides what matters; this module only converts and remembers.

A pin is a named position relative to the window (its captured frame, title bar included). It never
looks for anything by appearance. When the window has another size than when the pin was placed, the
pin is mapped by its anchor mode:
  "uv" (default)   proportional: the same fraction of the window's width and height
  a corner         "top-left" | "top-right" | "bottom-left" | "bottom-right": a fixed px offset from it
  an edge          "top" | "bottom" | "left" | "right": a fixed px offset from that edge, proportional
                   along it
A region is named and is the bounding box of two or more pins (a box given directly becomes two pins).
One region per app can be the scope: live captures of that window then show only it.

State is per app (process name and window class, optionally a title pattern), held in memory for the
session. Nothing is written to disk unless save() is called with a path.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from pathlib import Path

from . import files, policy
from .clips import ClipError
from .errors import UsageError

ANCHORS = ("uv", "top-left", "top-right", "bottom-left", "bottom-right", "top", "bottom", "left", "right")
FILE_NAME = ".visual-inspection-layout.json"
SETTINGS = ("scale", "max_side", "budget", "title")
FORMAT = "visual-inspection-layout"          # the marker of a file this tool wrote: only such a file is ever replaced
_OLD_WHAT = "pins, regions and settings for the video-analysis MCP server"      # files saved before the marker
# names the capture tools already give a meaning to; a region of that name could never be reached, or
# would hide the built-in one
RESERVED = frozenset({"window", "client", "viewport", "titlebar", "full", "top_left", "top", "top_right", "left",
                      "centre", "center", "right", "bottom_left", "bottom", "bottom_right", "top_half", "bottom_half",
                      "left_half", "right_half"})
MAX_NAME = 80
MAX_GRID_STEPS = 40                  # 7 steps reach 1 px of a 1920 px side; "c" steps widen the box again
MAX_GRID_TEXT = 600


def _finite(values, n: int) -> list[float] | None:
    """n finite numbers, or None."""
    try:
        v = [float(x) for x in values]
    except (TypeError, ValueError):
        return None
    if len(v) != n or any(isinstance(x, bool) for x in values) or not all(math.isfinite(x) for x in v):
        return None
    return v


def check_name(name, what: str = "pin") -> str:
    """A pin or region name the caller chose: short text, no ":" (used for a region's corner pins), and
    for a region not one of the built-in anchor names."""
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME or any(ord(c) < 32 for c in name):
        raise UsageError(f"a {what} name is 1-{MAX_NAME} characters of text, not {name!r}")
    if ":" in name:
        raise UsageError(f'a {what} name may not contain ":"')
    if what == "region" and name.lower() in RESERVED:
        raise UsageError(f"{name!r} is a built-in anchor name ({sorted(RESERVED)}); give the region another name")
    return name


def check_settings(settings) -> dict:
    """The per-app defaults a caller may store, checked, so that a bad value fails here and not in every
    later capture of that app."""
    if not isinstance(settings, dict):
        raise UsageError(f"settings is an object with any of {list(SETTINGS)}")
    bad = [k for k in settings if k not in SETTINGS]
    if bad:
        raise UsageError(f"settings takes {list(SETTINGS)}; unknown: {bad}")
    out = {}
    for k, v in settings.items():
        if v is None:
            out[k] = None                             # clears the default
        elif k == "scale":
            f = _finite([v], 1)
            if f is None or not 0 < f[0] <= 1:
                raise UsageError(f"settings.scale is a number above 0 and at most 1, not {v!r}")
            out[k] = f[0]
        elif k == "max_side":
            f = _finite([v], 1)
            if f is None or f[0] != int(f[0]) or not 16 <= f[0] <= 16384:
                raise UsageError(f"settings.max_side is a whole number of px from 16 to 16384, not {v!r}")
            out[k] = int(f[0])
        elif k == "budget":
            if not isinstance(v, dict) or [b for b in v if b not in ("max_tokens", "max_images")]:
                raise UsageError('settings.budget is {"max_tokens", "max_images"}')
            for b, n in v.items():
                f = _finite([n], 1)
                if f is None or f[0] <= 0:
                    raise UsageError(f"settings.budget.{b} is a positive number, not {n!r}")
            out[k] = dict(v)
        elif k == "title":
            if not isinstance(v, str) or len(v) > 200:
                raise UsageError("settings.title is a short piece of text (part of the window title)")
            out[k] = v
    return out


def place(x: float, y: float, size, anchor: str = "uv") -> dict:
    """A pin at frame px (x, y) of a window whose frame is ``size`` [w, h]."""
    anchor = (anchor or "uv").lower().replace("_", "-")
    if anchor not in ANCHORS:
        raise UsageError(f"a pin's anchor is one of {list(ANCHORS)}")
    sz, at = _finite(size, 2), _finite([x, y], 2)
    if sz is None or sz[0] < 1 or sz[1] < 1:
        raise ClipError(f"the window has no size ({list(size)}): nothing can be placed in it")
    if at is None:
        raise UsageError(f"a position is two finite numbers, not {[x, y]!r}")
    (w, h), (x, y) = sz, at
    return {"anchor": anchor, "uv": [round(x / w, 6), round(y / h, 6)], "px": [round(x, 2), round(y, 2)],
            "size": [int(w), int(h)]}


def resolve(pin: dict, size) -> tuple[float, float, str]:
    """Where a pin is in a window of this frame size, and how it was mapped."""
    w, h = float(size[0]), float(size[1])
    w0, h0 = pin["size"]
    u, v = pin["uv"]
    x0, y0 = pin["px"]
    a = pin.get("anchor", "uv")
    if a == "uv":
        return u * w, v * h, "uv: the same fraction of the window"
    x = x0 if "left" in a else w - (w0 - x0) if "right" in a else u * w
    y = y0 if "top" in a else h - (h0 - y0) if "bottom" in a else v * h
    kind = "corner" if "-" in a else "edge"
    return x, y, f"fixed px offset from the {a} {kind}" + ("" if kind == "corner" else ", proportional along it")


def app_of(win: dict) -> dict:
    return {"process": (win.get("process") or "").lower(), "class": win.get("class") or "", "title": win.get("title") or ""}


class Marks:
    """The pins, regions, scope and settings of each app, for this session."""

    def __init__(self):
        self.apps: list[dict] = []

    def entry(self, win: dict, create: bool = False) -> dict | None:
        a = app_of(win)
        hits = [e for e in self.apps if e["process"] == a["process"] and e["class"] == a["class"]
                and (not e.get("title") or e["title"].lower() in a["title"].lower())]
        if hits:
            return max(hits, key=lambda e: len(e.get("title") or ""))
        if not create:
            return None
        e = {"process": a["process"], "class": a["class"], "title": None, "pins": {}, "regions": {}, "scope": None,
             "settings": {}}
        self.apps.append(e)
        return e

    # ---- lookups used by the capture tools

    def regions(self, win: dict) -> dict:
        e = self.entry(win)
        return {n: {"frame_px": box_of(e, n, win["frame_size"])} for n in (e["regions"] if e else {})}

    def scope(self, win: dict) -> tuple[str, list[float]] | None:
        e = self.entry(win)
        if not e or not e.get("scope") or e["scope"] not in e["regions"]:
            return None
        return e["scope"], box_of(e, e["scope"], win["frame_size"])

    def settings(self, win: dict) -> dict:
        e = self.entry(win)
        return dict(e["settings"]) if e else {}


def box_of(e: dict, name: str, size) -> list[float]:
    pts = [resolve(e["pins"][p], size)[:2] for p in e["regions"][name]["pins"] if p in e["pins"]]
    if len(pts) < 2:
        raise ClipError(f"region {name!r} has lost its pins")
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def tidy(v: float):
    """A coordinate for a result: a whole number when it is one to within rounding, else two decimals."""
    return int(round(v)) if abs(v - round(v)) < 5e-3 else round(v, 2)


def spaces(x: float, y: float, win: dict, screen_point, image=None, rel: dict | None = None) -> dict:
    """One frame position in every space: frame px, window UV, client px, screen (physical px, and px in
    its monitor), px of a given stored image, and UV inside named boxes (the scope, a region)."""
    fw, fh = win["frame_size"]
    if fw < 1 or fh < 1:
        raise ClipError(f"the window has no size ({[fw, fh]})")
    out = {"frame_px": [tidy(x), tidy(y)], "window_uv": [round(x / fw, 5), round(y / fh, 5)]}
    c = win.get("client_px")
    if c:
        out["client_px"] = [tidy(x - c[0]), tidy(y - c[1])]
    out.update(screen_point(x, y))
    if image is not None:
        ix, iy, iw, ih = image                     # the position in the given image, and that image's size
        out["image_px"] = [tidy(ix), tidy(iy)]
        if not (0 <= ix <= iw and 0 <= iy <= ih):
            out["outside_image"] = True
    for name, b in (rel or {}).items():
        if b[2] > 0 and b[3] > 0:
            out.setdefault("region_uv", {})[name] = [round((x - b[0]) / b[2], 5), round((y - b[1]) / b[3], 5)]
    return out


def table(e: dict, win: dict, screen_point, names=None, image=None, relative_to: str | None = None) -> dict:
    """Every pin and region of an app, resolved for a window as it is now. image: {"offset": the stored
    image's top-left in its window frame, "size", "frame_size": that window's size at capture}: adds each
    pin's px in that image."""
    size = win["frame_size"]

    def img(pin_xy_fn):
        if image is None:
            return None
        x, y = pin_xy_fn(image["frame_size"])
        return [x - image["offset"][0], y - image["offset"][1], image["size"][0], image["size"][1]]
    rel = {}
    for n in dict.fromkeys([e.get("scope"), relative_to]):
        if n and n in e["regions"]:
            rel[n] = box_of(e, n, size)
    pins, regions, resized = {}, {}, {}
    for name, p in e["pins"].items():
        if names and name not in names and not any(name in e["regions"].get(r, {}).get("pins", []) for r in names):
            continue
        x, y, how = resolve(p, size)
        row = spaces(x, y, win, screen_point, img(lambda sz, p=p: resolve(p, sz)[:2]), rel)
        row["anchor"] = p.get("anchor", "uv")
        if list(p["size"]) != list(size):
            row["mapped"] = how
            resized[name] = {"placed_at_size": p["size"], "size_now": list(size), "mapped": how}
        if ":" not in name or (names and name in names):
            pins[name] = row
    for name, r in e["regions"].items():
        if names and name not in names:
            continue
        b = box_of(e, name, size)
        a = spaces(b[0], b[1], win, screen_point, img(lambda sz, n=name: box_of(e, n, sz)[:2]), None)
        z = spaces(b[0] + b[2], b[1] + b[3], win, screen_point, None, None)
        row = {"frame_px": [tidy(b[0]), tidy(b[1]), tidy(b[2]), tidy(b[3])],
               "window_uv": a["window_uv"] + [round(b[2] / size[0], 5), round(b[3] / size[1], 5)],
               "screen": None if a["screen"] is None else
               a["screen"] + [tidy(z["screen"][0] - a["screen"][0]), tidy(z["screen"][1] - a["screen"][1])],
               "pins": [p for p in r["pins"]]}
        if "page_css" in a:               # a headless page: no screen, CSS px of the page instead
            row["page_css"] = a["page_css"] + [tidy(z["page_css"][0] - a["page_css"][0]),
                                               tidy(z["page_css"][1] - a["page_css"][1])]
        if "client_px" in a:
            row["client_px"] = a["client_px"] + [tidy(b[2]), tidy(b[3])]
        if "image_px" in a:
            ib = box_of(e, name, image["frame_size"])
            row["image_px"] = a["image_px"] + [tidy(ib[2]), tidy(ib[3])]
        if e.get("scope") == name:
            row["scope"] = True
        regions[name] = row
    out = {"pins": pins, "regions": regions, "scope": e.get("scope"), "window_size": list(size)}
    if resized:
        first = next(iter(resized.values()))
        out["resized"] = {"placed_at_size": first["placed_at_size"], "size_now": first["size_now"],
                          "pins": {n: v["mapped"] for n, v in resized.items()}}
    return out


# --------------------------------------------------------------------------- files

def _file(path) -> Path:
    if not path:
        raise UsageError("save and load need a path: a file, or a project folder (the file is then "
                        f"{FILE_NAME} in it). Nothing is ever saved without one")
    p = Path(str(path)).expanduser()
    if p.is_dir() or (not p.suffix and not p.exists()):
        p = p / FILE_NAME
    return p


def _ours(data) -> bool:
    """A parsed JSON file that this tool wrote (now, or before it carried the format marker)."""
    return (isinstance(data, dict) and isinstance(data.get("apps"), list)
            and (data.get("format") == FORMAT or str(data.get("what", "")).startswith(_OLD_WHAT)))


def _key(e: dict) -> tuple:
    return e["process"], e["class"], e.get("title") or ""


def save(marks: Marks, path, only: dict | None = None) -> dict:
    """Write the session's pins, regions, scope and settings to a file the caller named (merged with what
    the file holds for other apps). Only ever called on an explicit request."""
    policy.require("save")
    p = policy.path(_file(path), "write")
    if p.suffix.lower() != ".json":
        raise UsageError(f"a layout file's name ends in .json (or give a folder: the file is then {FILE_NAME} in it); "
                        f"{p.name!r} does not")
    mine = [e for e in ([only] if only else marks.apps) if e["pins"] or e["regions"] or e["settings"]]
    if not mine:
        raise ClipError("there is nothing to save: no pins, regions or settings have been set in this session")
    data = {"format": FORMAT, "what": _OLD_WHAT + "; safe to edit or delete", "version": 1, "apps": []}
    if p.exists():
        if not p.is_file():
            raise ClipError(f"{p} is not a file")
        try:
            old = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as err:
            raise ClipError(f"{p} exists and is not a layout file ({err}); it was left alone. Choose another path") from err
        if not _ours(old):       # never replace a file this tool did not write (a package.json, a settings file)
            raise ClipError(f"{p} exists and is not a layout file written by this tool; it was left alone. "
                            "Choose another path")
        data["apps"] = [a for a in old["apps"] if isinstance(a, dict) and "process" in a]
    for e in mine:
        row = {**e, "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "window_size": next((v["size"] for v in e["pins"].values()), None)}
        data["apps"] = [a for a in data["apps"] if _key(a) != _key(e)] + [row]
    if not p.parent.is_dir():
        raise ClipError(f"the folder {p.parent} does not exist")
    try:
        files.write_atomic(p, json.dumps(data, indent=1))      # written whole, then swapped in
    except OSError as err:
        raise ClipError(f"could not write {p}: {err}") from err
    return {"saved": str(p), "apps": [{"process": a["process"], "class": a["class"], "title": a.get("title"),
                                       "pins": len([n for n in a["pins"] if ":" not in n]), "regions": len(a["regions"]),
                                       "window_size": a.get("window_size")} for a in data["apps"]]}


def load(marks: Marks, path) -> dict:
    p = policy.path(_file(path), "read")
    if not p.is_file():
        raise ClipError(f"no layout file at {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        apps = [a for a in data["apps"] if isinstance(a, dict)]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise ClipError(f"{p} is not a layout file ({type(err).__name__})") from err
    done, loaded, skipped = [], [], []
    for a in apps:
        e = {"process": str(a.get("process", "")).lower(), "class": str(a.get("class") or ""),
             "title": str(a["title"]) if a.get("title") else None, "pins": {}, "regions": {}, "scope": None, "settings": {}}
        pins = a.get("pins") if isinstance(a.get("pins"), dict) else {}
        for n, pin in pins.items():
            n = str(n)
            ok = isinstance(pin, dict) and pin.get("anchor", "uv") in ANCHORS and 0 < len(n) <= 2 * MAX_NAME + 4
            uv, px, size = (_finite(pin.get(k), 2) for k in ("uv", "px", "size")) if ok else (None, None, None)
            if not ok or uv is None or px is None or size is None or size[0] < 1 or size[1] < 1:
                skipped.append(f"pin {n!r}")          # a value that is not a number would break every later capture
                continue
            e["pins"][n] = {"anchor": pin.get("anchor", "uv"), "uv": uv, "px": px, "size": [int(size[0]), int(size[1])]}
        regions = a.get("regions") if isinstance(a.get("regions"), dict) else {}
        for n, r in regions.items():
            n = str(n)
            ps = [x for x in (r.get("pins") or []) if isinstance(x, str) and x in e["pins"]] \
                if isinstance(r, dict) and isinstance(r.get("pins"), list) else []
            if len(ps) < 2 or ":" in n or n.lower() in RESERVED or not 0 < len(n) <= MAX_NAME:
                skipped.append(f"region {n!r}")
                continue
            e["regions"][n] = {"pins": ps}
        if isinstance(a.get("scope"), str) and a["scope"] in e["regions"]:
            e["scope"] = a["scope"]
        try:
            e["settings"] = {k: v for k, v in check_settings({k: v for k, v in (a.get("settings") or {}).items()
                                                              if k in SETTINGS and k != "title"}).items() if v is not None}
        except (ClipError, AttributeError):
            skipped.append(f"settings of {e['process']!r}")
        loaded.append(e)
        done.append({"process": e["process"], "class": e["class"], "title": e["title"],
                     "pins": sorted(n for n in e["pins"] if ":" not in n), "regions": sorted(e["regions"]),
                     "scope": e["scope"], "settings": e["settings"], "window_size": a.get("window_size")})
    for e in loaded:                                  # nothing is taken over until the whole file has been read
        marks.apps = [x for x in marks.apps if _key(x) != _key(e)] + [e]
    out = {"loaded": str(p), "apps": done,
           "note": "pins are positions relative to the window, mapped by their anchor mode if its size differs; "
                   "check them with action get, picture true"}
    if skipped:
        out["skipped"] = skipped[:40]
        out["warning"] = (f"{len(skipped)} entr{'y was' if len(skipped) == 1 else 'ies were'} left out: not valid "
                          "(numbers missing or not finite, a reserved or malformed name)")
    return out


# --------------------------------------------------------------------------- the recursive 3 x 3 grid

_STEP = re.compile(r"([1-9])|c(?:\((-?\d*\.?\d+),(-?\d*\.?\d+)\))?")
_END = re.compile(r"@(-?\d*\.?\d+),(-?\d*\.?\d+)$")


def grid_path(path, root) -> dict:
    """A grid address as a box and a point, in the px of ``root`` [x, y, w, h].

    The root is cut into 3 x 3 cells numbered 1-9 in reading order from the top-left; each cell is cut
    the same way, so "5.3.7" is cell 7 of cell 3 of cell 5. Cells keep the root's proportions (they are
    not square unless it is). Steps are separated by dots:
      1-9        that cell of the current box
      c          recentre: a box 1.5 times the current cell, centred on its centre, so the cell's edges run
                 through the middles of the new outer cells (for a target on a cell boundary). c(u,v) centres
                 it on the point (u, v) of the current cell instead (0-1 across and down)
    and the address may end "@u,v": that point of the last cell (default: its centre, @0.5,0.5).
    "" is the root itself.
    """
    box = _finite(root, 4)
    if box is None or box[2] <= 0 or box[3] <= 0:
        raise ClipError(f"a grid needs a box with a size, not {list(root)!r}")
    x, y, w, h = box
    if path is not None and not isinstance(path, str):
        raise UsageError.about("pins.grid", f'a grid path is text such as "5.3.7", not {path!r}')
    text = "" if path is None else path.strip().strip(".")
    if len(text) > MAX_GRID_TEXT:
        raise UsageError.about("pins.grid", f"grid path too long ({len(text)} characters): at most {MAX_GRID_STEPS} steps are needed")
    u, v = 0.5, 0.5
    m = _END.search(text)
    if m:
        u, v = float(m.group(1)), float(m.group(2))
        text = text[:m.start()].rstrip(".")
    steps, pos = [], 0
    while pos < len(text):
        m = _STEP.match(text, pos)
        if not m:
            raise UsageError.about("pins.grid", f"grid path {path!r}: steps are 1-9 or c (c(u,v)), separated by dots, with an optional "
                            'final "@u,v", e.g. "5.3.7" or "5.3.7@0.2,0.8"')
        if m.group(1):
            k = int(m.group(1)) - 1
            x, y, w, h = x + (k % 3) * w / 3, y + (k // 3) * h / 3, w / 3, h / 3
            steps.append(m.group(1))
        else:
            cu, cv = (float(m.group(2)), float(m.group(3))) if m.group(2) else (0.5, 0.5)
            cx, cy = x + cu * w, y + cv * h
            w, h = 1.5 * w, 1.5 * h
            x, y = cx - w / 2, cy - h / 2
            steps.append("c" if not m.group(2) else f"c({m.group(2)},{m.group(3)})")
        pos = m.end()
        if len(steps) > MAX_GRID_STEPS:
            raise UsageError.about("pins.grid", f"grid path has more than {MAX_GRID_STEPS} steps; 7 reach one pixel of a 1920 px picture")
        if pos < len(text):
            if text[pos] != ".":
                raise UsageError.about("pins.grid", f"grid path {path!r}: separate the steps with dots")
            pos += 1
    if _finite([x, y, w, h, u, v], 6) is None or max(w, h) > 1e7 * max(box[2], box[3], 1.0):
        raise ClipError(f"grid path {path!r} leaves the picture far behind (the cell is no longer a usable box)")
    side = max(w, h)
    left = max(0, math.ceil(math.log(side, 3) - 1e-9)) if side > 1.0 + 1e-9 else 0
    return {"path": ".".join(steps), "box": [x, y, w, h], "point": [x + u * w, y + v * h], "depth": len(steps),
            "cell_px": [round(w, 3), round(h, 3)], "levels_left": left}


def path_of(px: float, py: float, root, depth: int | None = None) -> str:
    """The grid address of the cell that holds a point, to ``depth`` levels (default: until the cell lies
    inside one pixel, which is a level or two past the point where cells are 1 px)."""
    box = _finite(list(root) + [px, py], 6)
    if box is None or box[2] <= 0 or box[3] <= 0:
        raise ClipError("a grid needs a box with a size and a finite point")
    x, y, w, h, px, py = box
    depth = None if depth is None else max(0, min(MAX_GRID_STEPS, int(depth)))
    out = []

    def one_px():
        return (max(w, h) <= 1.0 + 1e-9 and int(x) == int(x + w - 1e-9) and int(y) == int(y + h - 1e-9)) or len(out) >= 24
    while (not one_px()) if depth is None else (len(out) < depth):
        c = min(2, max(0, int((px - x) / (w / 3))))
        r = min(2, max(0, int((py - y) / (h / 3))))
        out.append(str(r * 3 + c + 1))
        x, y, w, h = x + c * w / 3, y + r * h / 3, w / 3, h / 3
    return ".".join(out)
