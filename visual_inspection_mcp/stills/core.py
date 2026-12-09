"""What every screenshot tool shares: the session's context, reading and writing pictures, token costs,
and the pictures of one call held to its budget (``Out``).
"""
from __future__ import annotations

import itertools
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from .. import cdp, imaging, pins as pinning, policy, render, validate
from ..clips import Clip, ClipError, DEFAULT_TTL_S
from ..errors import UsageError
from ..platform import plat


# What automatic results say about themselves. Every box or verdict the tool derives carries "source":
# "structure" (the app's own element tree), "pixels" (found in the picture) or "change" (found by comparing
# frames). Those found from pixels or change are best-effort and add "verify": what to check, or the
# manual way to get the same thing. No confidence number is given, because none is measured.
VERIFY_DETECT = ("found from pixels, which can pick the wrong thing: check px against the picture, or give \"region\", "
                 "a pins region or an \"element\" instead")
VERIFY_CHANGED = ("the box of every pixel that differed between two frames: an unrelated change (a cursor, a clock, an "
                  "animation) widens it and a change below the threshold is missed. Check it against the picture")
VERIFY_TRIM = ("trimmed against the border's colour: on a background that is not one colour the box may keep background "
               "or cut the subject. Check it, or give \"region\"")
VERIFY_LAYOUT = ("regions with source image or changed are cut from pixels and may split, merge or miss areas: check the "
                 "numbered picture; where one is wrong use a structure region (window, cdp, uia), pins, a grid path or "
                 "an explicit \"region\"")
VERIFY_BOXES = ("boxes are whatever differs from the background colour: touching parts merge and faint ones drop out. "
                "Look at picture: true, or pass \"boxes\" yourself (from inspect_layout, for example)")
VERIFY_KEY = ("blobs are pixels near the key colour: lighting, shadows and antialiasing can split a part or join two. "
              "Look at picture: true, sample the key as captured, or pass \"boxes\" yourself")
VERIFY_SEAMS = ("seams are found from pixel contrast: a thin drawn line (a border, a rule) is reported as one, and a "
                "low-contrast gap is missed. Look at picture: true, or zoom in on each box")
VERIFY_FLICKER = ("a verdict over the frames that were compared: anything that really moves or animates counts as "
                  "flicker, and a window that did not redraw shows none. Check frames_presented_new and the heat map")
VERIFY_DIFF = ("changed_box and regions come from a pixel difference above the threshold: antialiasing, a cursor or "
               "an animation count as change. Ask for the heatmap output when the numbers look off")
VERIFY_CONTRAST = ("text and background were picked from the pixels (most common colour = background): on a busy crop "
                   "they may be the wrong pair. Check text and background, or name them with fg / bg")
VERIFY_SHADES = ("pairs are palette colours that are close but not equal: gradients and antialiasing produce such "
                 "pairs too. Check the places with points, or name the places to compare")
VERIFY_SILHOUETTE = "the subject is what differs from the border's colour; on a busy background give bg or crop tighter"
MAX_WATCH_MS = 10_000.0      # the longest any still tool watches or waits
MAX_DERIVED = 120            # pictures a capture's folder keeps besides the capture itself; the oldest go first
_DERIVED = re.compile(r"^[a-z_]+_\d{8}[0-9a-f]{3}_.+\.png$")
_serial = itertools.count()

DEFAULT_BUDGET = {"max_tokens": 2000, "max_images": 6}
GRID_ANCHORS = {"full": (0, 0, 1, 1), "top_left": (0, 0, 1 / 3, 1 / 3), "top": (1 / 3, 0, 1 / 3, 1 / 3),
                "top_right": (2 / 3, 0, 1 / 3, 1 / 3), "left": (0, 1 / 3, 1 / 3, 1 / 3),
                "centre": (1 / 3, 1 / 3, 1 / 3, 1 / 3), "center": (1 / 3, 1 / 3, 1 / 3, 1 / 3),
                "right": (2 / 3, 1 / 3, 1 / 3, 1 / 3), "bottom_left": (0, 2 / 3, 1 / 3, 1 / 3),
                "bottom": (1 / 3, 2 / 3, 1 / 3, 1 / 3), "bottom_right": (2 / 3, 2 / 3, 1 / 3, 1 / 3),
                "top_half": (0, 0, 1, 0.5), "bottom_half": (0, 0.5, 1, 0.5), "left_half": (0, 0, 0.5, 1),
                "right_half": (0.5, 0, 0.5, 1)}
WINDOW_ANCHORS = ("window", "client", "viewport", "titlebar")
VIEWPORTS = {"mobile": (390, 844), "mobile_small": (360, 640), "mobile_landscape": (844, 390),
             "tablet": (768, 1024), "tablet_landscape": (1024, 768), "laptop": (1366, 768), "hd": (1280, 720),
             "desktop": (1920, 1080), "square": (800, 800)}
VIEW_NAMES = ("value", "deuteranopia", "protanopia", "tritanopia", "mirror", "squint", "silhouette", "enhance")


class Context:
    """What the still tools share with the server: the clip store, the launch registry and how a target
    becomes a window handle."""

    def __init__(self, store, launches: dict, resolve):
        self.store, self.launches, self.resolve = store, launches, resolve
        self.last_frame: dict[int, np.ndarray] = {}     # hwnd -> the last full frame captured (for "changed")
        self.files: dict[tuple, str] = {}               # (path, mtime) -> capture id of an image file
        self.sequence_frames: dict[str, np.ndarray] = {}  # caller-driven sequence -> its newest whole frame
        self.last_frame_at: dict[int, float] = {}       # hwnd -> when that frame was taken (monotonic)
        self.marks = pinning.Marks()                    # pins, regions, scope and settings of each app (session only)

    def aim(self, win: dict | None) -> tuple[dict, tuple | None]:
        """What a live capture of this window may be aimed with: the app's named regions (pins), usable
        as anchors, and the app's scope (name, box in frame px) when one is set."""
        if not win:
            return {}, None
        return self.marks.regions(win), self.marks.scope(win)

    def launch_of(self, hwnd: int):
        return next((e for e in self.launches.values() if e.hwnd == hwnd), None)

    def page(self, hwnd: int, port: int | None = None, match: str | None = None) -> cdp.Page:
        if port:        # a browser this server did not open: in the remote profile, a desktop app like any other
            policy.require("desktop_windows")
        if not port and hwnd and plat.is_headless(hwnd):        # a headless page knows its own target
            rec = plat.headless.live(hwnd)
            return cdp.Page(rec.port, match, target_id=rec.target_id)
        if not port:
            e = self.launch_of(hwnd)
            if e is None:
                raise cdp.CdpError("page structure is only available for a browser opened with the launch tool, "
                                   'or with "cdp_port" for a Chrome started with --remote-debugging-port')
            port = e.devtools_port()
        title = plat.window_title(hwnd) if hwnd else None      # which tab the window shows
        return cdp.Page(port, match, window_title=title)

    def remember_frame(self, hwnd: int, frame: np.ndarray) -> None:
        """Keep a window's newest whole frame (for "changed") and let go of what is no longer of use."""
        self.last_frame.pop(hwnd, None)                 # newest last
        self.last_frame[hwnd] = frame
        self.last_frame_at[hwnd] = time.monotonic()
        self.prune()

    def prune(self) -> None:
        """Drop what nothing will ask for again: frames of windows that have closed or were last captured
        longer ago than a capture lives, all but the 4 newest, the last frames of sequences whose capture
        is gone, and the records of image files whose capture is gone."""
        now = time.monotonic()
        for h in list(self.last_frame):
            if now - self.last_frame_at.get(h, now) > DEFAULT_TTL_S or not plat.window_exists(h):
                self.last_frame.pop(h, None)
        while len(self.last_frame) > 4:
            self.last_frame.pop(next(iter(self.last_frame)))
        for h in [h for h in self.last_frame_at if h not in self.last_frame]:
            del self.last_frame_at[h]
        known = self.store.clips
        for k in [k for k in self.sequence_frames if k not in known]:
            del self.sequence_frames[k]
        for k in [k for k, cid in self.files.items() if cid not in known]:
            del self.files[k]


def read_image(path) -> np.ndarray:
    data = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if len(data) else None
    if img is None:
        raise ClipError(f"cannot read {path} as an image")
    if img.dtype != np.uint8:
        img = (img / 257).astype(np.uint8) if img.dtype == np.uint16 else np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


write_png = render.save      # one PNG writer for the whole package (checked, safe for any path)


def tokens(img_or_w, h: int | None = None) -> int:
    if h is None:
        h, w = img_or_w.shape[:2]
        return render.approx_tokens(w, h)
    return render.approx_tokens(img_or_w, h)


def asked_scale(w: int, h: int, scale=None, max_side=None) -> float:
    """The scale a caller asked for with ``scale`` (0-1) and / or ``max_side`` (px): the smaller of the two."""
    s = 1.0
    if scale:
        s = validate.number(scale, "scale")
        if not 0 < s <= 1:
            raise UsageError.about("out", "scale is above 0 and at most 1: it only makes a picture smaller (inspect_zoom enlarges)")
    if max_side:
        if validate.number(max_side, "max_side") < 1:
            raise UsageError.about("out", "max_side is a length in pixels")
        s = min(s, float(max_side) / max(w, h))
    return s


def mapping(src: tuple, out: tuple, origin=(0, 0), at=None) -> dict:
    """How a picture's pixels map to the stored image it shows: stored px = offset + (picture px - at) * factor.
    ``at`` (where the picture sits on a sheet) is left out when it is [0, 0]."""
    m = {"factor": [round(src[0] / max(1, out[0]), 6), round(src[1] / max(1, out[1]), 6)],
         "offset": [int(origin[0]), int(origin[1])]}
    if at and tuple(at) != (0, 0):
        m["at"] = [int(at[0]), int(at[1])]
    return m


def from_view(box: list, view, w: int, h: int) -> list[float]:
    """A rectangle read off a scaled picture, as pixels of the stored image. ``view`` is the picture's
    to_native object, or just its scale when it showed the whole stored image."""
    if isinstance(view, dict):
        f = view.get("factor", 1)
        fx, fy = (f if isinstance(f, (list, tuple)) else (f, f))
        ox, oy = view.get("offset") or (0, 0)
        ax, ay = view.get("at") or (0, 0)
    else:
        sc = float(view)
        if not 0 < sc <= 1:
            raise UsageError.about("image", "region_view is the scale (0-1) of the picture the region was read from, or its to_native")
        fx, fy = w / max(1, int(w * sc)), h / max(1, int(h * sc))      # the size shrink() gave that picture
        ox = oy = ax = ay = 0
    return [ox + (box[0] - ax) * float(fx), oy + (box[1] - ay) * float(fy), box[2] * float(fx), box[3] * float(fy)]


class Out:
    """The pictures of one call, written into a capture's folder and held to the call's token budget.
    ``scale`` / ``max_side`` are what the caller asked for: pictures are made that much smaller."""

    def __init__(self, clip: Clip, budget: dict | None, op: str, scale=None, max_side=None):
        if budget is not None and not isinstance(budget, dict):
            raise UsageError.about("out", 'budget is {"max_tokens": N, "max_images": N}')
        b = {**DEFAULT_BUDGET, **(budget or {})}
        self.folder, self.op = clip.folder, op
        self.scale, self.max_side = scale or None, max_side or None
        asked_scale(1, 1, scale, max_side)        # refuse a bad scale before any work is done
        # a budget that is not a number (NaN, a string) must not turn the limit off
        self.max_tokens = validate.number(b["max_tokens"], "budget.max_tokens", 1)
        self.max_images = validate.integer(b["max_images"], "budget.max_images", 0)
        self.used, self.images, self.degraded = 0, [], []
        # milliseconds plus a serial number: two calls in one millisecond, or 27.7 hours apart, get two names
        self.stamp = f"{int(time.time() * 1000) % 10 ** 8:08d}{next(_serial) % 4096:03x}"

    @property
    def left(self) -> float:
        return self.max_tokens - self.used

    def asked(self, w: int, h: int) -> float:
        return min(1.0, asked_scale(w, h, self.scale, self.max_side))

    def add(self, name: str, img: np.ndarray, what: str, exact: bool = False, origin=None,
            src: tuple | None = None) -> dict | None:
        """Write one picture. It is shrunk (area filter) to the scale the caller asked for, and further when
        it would not fit what is left of the budget; ``exact`` pictures (zooms, packed sheets) are never
        resampled and are left out instead. ``origin`` is the picture's top-left in the stored image it
        shows (``src``: how many stored pixels it shows, when not its own size): with it, a picture that is
        scaled or cut out reports ``to_native``."""
        if len(self.images) >= self.max_images or self.left < 25:
            self.degraded.append(f"{name}: left out, the budget of {self.max_tokens:g} tokens / {self.max_images} "
                                 "images is spent")
            return None
        h, w = img.shape[:2]
        want = 1.0 if exact else self.asked(w, h)
        fit = imaging.sheets.fit_scale(w, h, self.left)
        s = min(want, fit)
        if fit < 1 and exact:
            self.degraded.append(f"{name}: left out, {tokens(w, h)} tokens do not fit the {self.left:.0f} left; "
                                 "crop tighter or raise budget.max_tokens")
            return None
        if s < 1:
            img = imaging.sheets.shrink(img, s)
            if fit < want:
                self.degraded.append(f"{name}: shrunk to {s:.2f} of its size to fit the budget")
        path = self.folder / f"{self.op}_{self.stamp}_{name}.png"
        size = write_png(path, img)
        _cap_derived(self.folder, path)
        entry = {"what": what, "path": str(path), "size": size, "tokens": tokens(*size)}
        if s < 1:
            entry["scale"] = round(s, 4)
        if origin is not None and (s < 1 or src or tuple(origin) != (0, 0)):
            entry["to_native"] = mapping(src or (w, h), size, origin)
        self.used += entry["tokens"]
        self.images.append(entry)
        return entry

    def sheet(self, name: str, tiles: list[dict], what: str, origins: list | None = None) -> tuple[dict | None, dict]:
        """Pack tiles ({"img", "label", "fixed"?}) into one sheet inside the budget, at the asked scale or
        smaller. Returns the picture's entry and the layout; with ``origins`` (each tile's top-left in its
        stored image, or None) every item of the layout reports its own ``to_native``."""
        want = min([1.0] + [self.asked(t["img"].shape[1], t["img"].shape[0]) for t in tiles if not t.get("fixed")])
        pic, lay = imaging.sheets.pack(tiles, self.left, max_scale=want)
        for k, (t, it) in enumerate(zip(tiles, lay["items"])):
            if origins and origins[k] is not None:
                it["to_native"] = mapping(t.get("src") or (t["img"].shape[1], t["img"].shape[0]), it["size"],
                                          origins[k], it["at"])
        if lay["scale"] < want:
            self.degraded.append(f"{name}: shown at {lay['scale']:.2f} to fit the budget")
        entry = self.add(name, pic, what + (f", at scale {lay['scale']}" if lay["scale"] < 1 else ""), exact=True)
        if entry and lay["scale"] < 1:
            entry["scale"] = lay["scale"]
        if lay.get("fits") is False:                 # fixed-size tiles and labels alone are over the budget
            self.degraded.append(f"{name}: {lay['over_budget']}")
            if entry:
                entry["fits"] = False
        return entry, lay

    def budget(self) -> dict:
        return {"max_tokens": self.max_tokens, "max_images": self.max_images, "image_tokens": self.used,
                "degraded": self.degraded}


def _cap_derived(folder: Path, newest: Path) -> None:
    """Keep at most MAX_DERIVED of the pictures the tools wrote into a capture's folder (views, zooms,
    sheets, heat maps), deleting the oldest. The capture itself, a sequence's shots and the layout map
    are never touched."""
    try:
        made = [e for e in os.scandir(folder) if _DERIVED.match(e.name) and e.name != newest.name]
        if len(made) < MAX_DERIVED:
            return
        made.sort(key=lambda e: e.stat().st_mtime)
        for e in made[:len(made) - MAX_DERIVED + 1]:
            os.unlink(e.path)
    except OSError:
        pass
