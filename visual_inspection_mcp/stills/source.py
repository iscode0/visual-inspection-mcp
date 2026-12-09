"""Where a picture comes from: a new capture of a live window, an image file or a video frame, and
opening what an image reference points at (``open_image``).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import aim, core, screen, viewport
from .. import capture, policy, validate
from ..clips import Clip, ClipError, DEFAULT_TTL_S, MIN_TTL_S, resolve_keyframe
from ..errors import UsageError
from ..platform import plat


def new_capture(ctx: core.Context, primary: np.ndarray, source: dict, keep: bool = False,
                ttl_s: float = DEFAULT_TTL_S, extra: dict | None = None, video: Path | None = None) -> Clip:
    """Store a still as a one-frame clip: frame.png in its own folder (plus any extra pictures)."""
    cid, folder = ctx.store.new_folder(recording=True)
    try:
        h, w = primary.shape[:2]
        if video is None:
            core.write_png(folder / "frame.png", primary)
        for name, img in (extra or {}).items():
            core.write_png(folder / name, img)
        clip = Clip(cid, folder, video or folder / "frame.png", video is None, w, h, np.array([0.0]),
                    np.array([time.time()]), {"kind": "still", "fps": 0, "change_driven": False, **source},
                    {"backend": "still"}, keep=keep, ttl_s=max(MIN_TTL_S, float(ttl_s or DEFAULT_TTL_S)))
        return ctx.store.add(clip)
    except BaseException:
        ctx.store.discard_folder(folder)
        raise


def grab_window(ctx: core.Context, target: dict, ref: dict) -> dict:
    """One live frame of a window with everything a region may refer to resolved against it."""
    hwnd = ctx.resolve(target)
    vp = None
    try:
        if ref.get("viewport"):
            vp = viewport.set_viewport(ctx, hwnd, ref["viewport"])
        fx, fy, fw, fh = plat.frame_rect(hwnd)
        el_box = el_info = None
        if ref.get("element") is not None:
            el_box, el_info = aim.element_box(ctx, hwnd, ref["element"], screen.window_info(hwnd, (fh, fw)))
        settle = vp is not None or (isinstance(ref.get("element"), dict) and ref["element"].get("scroll"))
        full_page = bool(ref.get("full_page"))
        if full_page and not plat.is_headless(hwnd):
            raise UsageError.about("screenshot", "full_page is for a headless page (launch with headless=true); a "
                                   "window shows only what fits in it")
        frame = (capture.grab_settled(hwnd, full_page=full_page) if settle else
                 capture.grab_frame(hwnd, full_page=full_page))
        win = screen.window_info(hwnd, frame.shape)
        anchors, scope = ctx.aim(win)
        box, info = aim.pick_region(frame, ref, win, anchors, el_box, ctx.last_frame.get(hwnd), scope)
        if el_info:
            info["element"] = el_info
        ctx.remember_frame(hwnd, frame)
    finally:
        if vp and not ref.get("keep_viewport"):
            viewport.restore_viewport(hwnd, vp)
    return {"hwnd": hwnd, "frame": frame, "win": win, "box": box, "region": info, "viewport": vp}


def normal_ref(ref):
    """An image reference with the older spellings of two keys turned into today's: "clip_id" for
    "capture_id", and "image" (a shot's label) for "shot"."""
    if isinstance(ref, dict) and ("clip_id" in ref or isinstance(ref.get("image"), str)):
        ref = dict(ref)
        if "clip_id" in ref:
            ref.setdefault("capture_id", ref.pop("clip_id"))
        if isinstance(ref.get("image"), str):
            ref.setdefault("shot", ref.pop("image"))
    return ref


def capture_still(ctx: core.Context, ref: dict) -> tuple[Clip, dict]:
    """Make a new capture from a live window, a frame of a clip, or an image file. Returns the clip and
    the facts about it (region, window, element, viewport)."""
    ref = normal_ref(ref)
    keep, ttl = bool(ref.get("keep")), ref.get("ttl_s") or DEFAULT_TTL_S
    if ref.get("target"):
        g = grab_window(ctx, ref["target"], ref)
        x, y, w, h = g["box"]
        frame = g["frame"]
        crop = np.ascontiguousarray(frame[y:y + h, x:x + w])
        win = {k: v for k, v in g["win"].items() if not k.startswith("_")}
        whole = (w, h) == (frame.shape[1], frame.shape[0])
        clip = new_capture(ctx, crop, {"handle": g["hwnd"], "title": win["title"], "process": win["process"],
                                       "class": win["class"], "window": win, "origin": [x, y],
                                       "native_size": [frame.shape[1], frame.shape[0]], "region": g["region"],
                                       "full": None if whole else "full.png", "images": {}},
                           keep, ttl, None if whole else {"full.png": frame})
        facts = {"region": {**g["region"], "frame_size": win["frame_size"]}, "window": win,
                 "screen": screen.screen_map(win, (x, y)), **capture.backend_note(g["hwnd"])}
        if g["viewport"]:
            kept = bool(ref.get("keep_viewport"))
            # a viewport that is kept has not been put back: the caller needs the rectangle to do that
            facts["viewport"] = {k: v for k, v in g["viewport"].items()
                                 if kept or k not in ("restore_rect", "restore_viewport")}
            facts["viewport"]["restored"] = not kept
            if kept:
                facts["viewport"]["note"] = ("the page keeps this viewport; restore_viewport is what it had" if
                                             g["viewport"].get("headless") else
                                             "the window keeps this size; restore_rect [x, y, w, h] is where it was "
                                             "(physical px)")
        return clip, facts
    if ref.get("path"):
        p = policy.path(ref["path"], "read")
        if not p.is_file():
            raise ClipError(f"no such file: {ref['path']}")
        img = core.read_image(p)
        box, info = aim.pick_region(img, ref)
        x, y, w, h = box
        whole = (w, h) == (img.shape[1], img.shape[0])
        src = {"path": str(p), "origin": [x, y], "native_size": [img.shape[1], img.shape[0]], "region": info,
               "has_alpha": bool(img.ndim == 3 and img.shape[2] == 4), "images": {}}
        if whole:              # the file itself is the capture's picture; it is referenced, never deleted
            # what the file looked like on disk now: a later look refuses a file that has changed since,
            # because the capture would no longer show the moment it was made
            src["file_stamp"] = _file_stamp(p)
            clip = new_capture(ctx, img, src, keep, ttl, video=p)
        else:
            clip = new_capture(ctx, np.ascontiguousarray(img[y:y + h, x:x + w]), src, keep, ttl)
        return clip, {"region": info, "file": str(p)}
    cid = ref.get("capture_id")
    if cid:
        ld = open_image(ctx, {k: v for k, v in ref.items() if k not in ("keep", "ttl_s")})
        src = {"from": {"capture_id": cid, **({"shot": ref["shot"]} if ref.get("shot") else {}),
                        **({"frame": ld.frame} if ld.frame is not None else {})},
               "origin": ld.origin, "region": ld.region, "images": {}}
        return new_capture(ctx, ld.img, src, keep, ttl), {"region": ld.region, "from": src["from"]}
    raise UsageError.about("image", "give a target (a window), a capture_id (with an optional keyframe for a video), or a path")


def _file_stamp(p: Path) -> list | None:
    try:
        st = p.stat()
        return [st.st_mtime_ns, st.st_size]
    except OSError:
        return None


@dataclass
class Loaded:
    img: np.ndarray           # the crop asked for (BGR, or BGRA for a file with transparency)
    clip: Clip                # the capture its pictures go to
    origin: list              # the crop's top-left in the stored image
    region: dict
    frame: int | None = None  # frame number, for a video clip
    facts: dict | None = None # set when the reference made a new capture
    file: Path | None = None  # the stored file the crop was cut from (None for a decoded video frame)
    base: list | None = None  # the stored image's top-left in the captured window image (None: no window)
    win: dict | None = None   # the window as it was when the stored image was captured
    shot: str | None = None   # the shot of a sequence that was named
    space: str = "the stored image"

    def screen(self) -> dict | None:
        """The map from this crop's px to the screen, as it was at capture time."""
        if self.base is None:
            return None
        return screen.screen_map(self.win, (self.base[0] + self.origin[0], self.base[1] + self.origin[1]))


def open_image(ctx: core.Context, ref) -> Loaded:
    """The picture a reference points at.

    {"capture_id": id}                      a still capture, or a frame of a video clip with "keyframe"
                                            ({"video_s"} | {"mark"} | ...) or "frame": n; "shot": label picks
                                            one picture of a capture sequence; "full": true the whole window
                                            frame the still was cropped from
    {"target": {...}}                       a live frame of a window (makes a new capture)
    {"path": file}                          an image file (makes a capture that points at it)
    plus "region" | "anchor" | "element" (live only) | "detect" | "trim" | "pad" to crop. A region is in
    pixels of the stored image (always native resolution); "region_view" says it was read off a scaled
    picture instead (that picture's scale, or its to_native).
    """
    if isinstance(ref, str):
        ref = {"capture_id": ref}
    if not isinstance(ref, dict):
        raise UsageError.about("image", 'an image is {"capture_id": id} | {"target": {...}} | {"path": file}, with an optional region')
    ref = normal_ref(ref)
    if ref.get("target"):
        clip, facts = capture_still(ctx, ref)
        return Loaded(core.read_image(clip.video), clip, [0, 0], facts["region"], None, {"capture_id": clip.id, **facts},
                      clip.video, list(clip.source.get("origin") or [0, 0]), clip.source.get("window"), None,
                      "the new capture")
    if ref.get("path"):
        p = policy.path(ref["path"], "read")
        try:
            st = p.stat()
            key = (str(p), st.st_mtime_ns, st.st_size)
        except OSError:
            key = (str(p), 0, 0)
        cid = ctx.files.get(key)
        if cid not in ctx.store.clips:
            clip, _ = capture_still(ctx, {"path": ref["path"]})
            for old in [k for k in ctx.files if k[0] == str(p)]:      # the file changed: its old record goes
                del ctx.files[old]
            ctx.files[key] = cid = clip.id
            ctx.prune()
        ref = {**{k: v for k, v in ref.items() if k != "path"}, "capture_id": cid}
    cid = ref.get("capture_id")
    if not cid:
        raise UsageError.about("image", 'an image needs "capture_id", "target" or "path"')
    if ref.get("element") is not None:
        raise UsageError.about("image", '"element" needs a live window: capture it with screenshot (target and element) and use the '
                        "capture_id it returns")
    clip = ctx.store.get(cid)
    frame = file = None
    by_id = None
    if ref.get("region_id") is not None:
        ref, by_id = region_ref(clip, ref)
    images = clip.source.get("images") or {}
    if ref.get("shot"):
        if ref["shot"] not in images:
            raise ClipError(f"capture {cid} has no image {ref['shot']!r}; it has: {sorted(images)}")
        file = clip.folder / images[ref["shot"]]
        img = core.read_image(file)
    elif clip.source.get("kind") == "still":
        full = clip.source.get("full")
        file = clip.folder / full if ref.get("full") and full else clip.video
        stamp = clip.source.get("file_stamp")
        if stamp and not clip.owned_video and _file_stamp(file) != list(stamp):
            raise ClipError(f"the image file {file} has changed (or gone) since capture {cid} was made from it, so the "
                            'capture no longer shows that moment. Capture it again with {"path": ...}')
        img = core.read_image(file)
    else:
        if ref.get("frame") is not None:
            frame = min(max(0, validate.integer(ref["frame"], "frame")), clip.n - 1)
        elif ref.get("keyframe"):
            frame = resolve_keyframe(clip, ref["keyframe"])["frame"]
        else:
            frame = 0
        got = [f for _, f in clip.decode([frame])]
        if not got:
            raise ClipError(f"could not decode frame {frame} of {cid}")
        img = got[0].copy()
    win = clip.source.get("window")          # window anchors work on a stored picture of the whole window
    src = clip.source
    if not (win and win.get("frame_size") == [img.shape[1], img.shape[0]]):
        win = None
    box, info = aim.pick_region(img, ref, win)
    if by_id is not None:
        info.update(by="region_id", region_id=by_id)
    x, y, w, h = box
    ld = Loaded(np.ascontiguousarray(img[y:y + h, x:x + w]), clip, [x, y], info, frame, None, file)
    if ref.get("shot"):
        place = (src.get("places") or {}).get(ref["shot"]) or {}
        ld.shot, ld.space = ref["shot"], f"shot {ref['shot']!r}"
        ld.win = place.get("window") or src.get("window")
        ld.base = list(place.get("origin") or src.get("origin") or [0, 0]) if ld.win else None
    elif src.get("kind") == "still" and src.get("window"):
        whole = bool(ref.get("full") and src.get("full")) or not src.get("full")
        ld.win = src["window"]
        ld.base = [0, 0] if (ref.get("full") and src.get("full")) else list(src.get("origin") or [0, 0])
        ld.space = "the whole window frame" if (ref.get("full") and src.get("full")) else \
            ("the stored capture" if whole and ld.base == [0, 0] else "the stored crop")
    return ld


LAYOUT_FILE = "layout.json"


def read_layout(clip: Clip) -> dict | None:
    try:
        return json.loads((clip.folder / LAYOUT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def region_ref(clip: Clip, ref: dict) -> tuple[dict, int]:
    """A reference by region_id, rewritten as the box that inspect_layout stored for that id (in the picture
    it mapped: the capture, its full frame or one shot)."""
    lay = read_layout(clip)
    if not lay:
        raise ClipError(f"capture {clip.id} has no layout map; call inspect_layout on it first")
    try:
        rid = int(ref["region_id"])
    except (TypeError, ValueError):
        raise UsageError.about("image", "region_id is a number from inspect_layout") from None
    reg = next((r for r in lay["regions"] if r["id"] == rid), None)
    if reg is None:
        raise ClipError(f"no region {rid} in the layout map of {clip.id}; it has: {sorted(r['id'] for r in lay['regions'])}")
    if ref.get("region") is not None:
        raise UsageError.about("image", 'give "region" or "region_id", not both ("pad", "trim" and "detect" work with region_id)')
    of = lay.get("of") or {}
    out = {k: v for k, v in ref.items() if k not in ("region_id", "region_view", "anchor")}
    for k in ("shot", "full"):
        if of.get(k):
            if ref.get(k) not in (None, of[k]):
                raise ClipError(f"the layout map of {clip.id} is of {k} {of[k]!r}, not {ref[k]!r}")
            out[k] = of[k]
    out["region"] = [float(v) for v in reg["px"]]
    return out, rid


def hdr_warning(win: dict | None) -> dict:
    """{"hdr_warning": ...} when the picture was captured from a window on a monitor in HDR mode, else {}."""
    return {"hdr_warning": win["hdr_note"]} if win and win.get("hdr") else {}


def _head(ld: Loaded) -> dict:
    """What every result starts with: which capture, how big the crop is, what it would cost to look at."""
    h, w = ld.img.shape[:2]
    out = {"capture_id": ld.clip.id, "size": [w, h], "tokens_if_viewed": core.tokens(w, h), **hdr_warning(ld.win)}
    if ld.frame is not None:
        out["frame"] = ld.frame
    if ld.origin != [0, 0] or ld.region.get("by") != "full":
        out["region"] = {k: v for k, v in ld.region.items() if k in ("by", "px", "anchor", "detect", "trim", "source",
                                                                     "verify")}
    if ld.facts:
        out["new_capture"] = {k: v for k, v in ld.facts.items() if k in ("region", "viewport")}
    return out
