"""The layout map (inspect_layout): a window split into numbered regions from the app's structure,
from the picture's own edges, and from what changed between frames.
"""
from __future__ import annotations

import json
import time

import cv2
import numpy as np

from . import core, measure, screen, source
from .. import capture, cdp, imaging, validate
from ..clips import ClipError
from ..errors import UsageError
from ..platform import plat


def _watch(hwnd: int, ms: float, every_ms: float = 40, most: int = 16) -> list[np.ndarray]:
    """Frames of a window over a stretch of time (as they are presented), to see what changes by itself."""
    frames, last = [], None
    with capture.FrameTap(hwnd) as tap:
        t_end = time.monotonic() + max(0.05, min(core.MAX_WATCH_MS, ms) / 1000.0)
        while True:
            seq, _, img = tap.latest()
            if seq != last:
                last = seq
                frames.append(img)
            if time.monotonic() >= t_end or len(frames) >= most:
                break
            time.sleep(every_ms / 1000.0)
    return frames


def _changed_boxes(mask: np.ndarray, min_size: int, join_px: int = 25) -> list[dict]:
    """Areas of a change mask as boxes; changes closer than join_px are one area."""
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((join_px, join_px), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h = [int(v) for v in stats[k, :4]]
        sub = mask[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == k)
        ys, xs = np.flatnonzero(sub.any(1)), np.flatnonzero(sub.any(0))
        x, y, w, h = x + int(xs[0]), y + int(ys[0]), int(xs[-1] - xs[0]) + 1, int(ys[-1] - ys[0]) + 1
        if w >= min_size and h >= min_size:
            out.append({"px": [x, y, w, h], "source": "changed"})
    return out


def layout_map(ctx: core.Context, ref, spec: dict | None = None, budget: dict | None = None, scale=None, max_side=None) -> dict:
    """Split a window (or a part of a stored capture) into numbered regions from every source at once, store
    the map with the capture and draw the numbers on a small picture. Facts only: which region matters
    is the caller's call."""
    from .. import layout as lay
    spec = dict(spec or {})
    ref = {"capture_id": ref} if isinstance(ref, str) else dict(ref)
    budget, scale, max_side = measure.app_defaults(ctx, ref, budget, scale, max_side)
    min_size = max(8, validate.integer(spec.get("min_size") or 24, "min_size", 1, 100000))
    max_regions = validate.integer(spec.get("max_regions") or 40, "max_regions", 1, 400)
    watch_ms = None
    if isinstance(spec.get("changed"), dict) and spec["changed"].get("watch_ms"):
        watch_ms = validate.number(spec["changed"]["watch_ms"], "changed.watch_ms", 1, core.MAX_WATCH_MS)
    live = bool(ref.get("target"))
    ch = spec.get("changed")
    hwnd = before = watched = None
    if live:
        hwnd = ctx.resolve(ref["target"])
        before = ctx.last_frame.get(hwnd)
        if watch_ms:
            watched = _watch(hwnd, watch_ms)
    ld = source.open_image(ctx, ref)
    img = imaging.colour.bgr(ld.img)
    H, W = img.shape[:2]
    off = [0, 0] if ld.base is None else [ld.base[0] + ld.origin[0], ld.base[1] + ld.origin[1]]   # crop -> window frame

    def local(px):
        return [px[0] - off[0], px[1] - off[1], px[2], px[3]]

    notes = []
    win = ld.win
    whole = bool(win) and off == [0, 0] and [W, H] == list(win.get("frame_size") or [])
    cands = [{"px": [0, 0, W, H], "source": "window", "name": "window" if whole else "the area mapped"}]
    if win:
        for name, key in (("client", "client_px"), ("viewport", "viewport_px")):
            if win.get(key):
                cands.append({"px": local(win[key]), "source": "window", "name": name})
        top = (win.get("viewport_px") or win["client_px"])[1]
        if top >= 8:
            cands.append({"px": local([0, 0, win["frame_size"][0], top]), "source": "window", "name": "titlebar"})
    structure = None
    if live and spec.get("structure", True):
        now = screen.window_info(hwnd, (win["frame_size"][1], win["frame_size"][0]))
        if list(now["screen_rect"]) != list(win["screen_rect"]):
            notes.append("the window moved while it was being read: structure boxes may be off")
        if plat.is_chromium(win["class"]):
            try:
                with ctx.page(hwnd) as page:
                    res = lay.page_structure(page, max(8.0, min_size / 2))
                cands += [{**c, "px": local(c["px"])} for c in lay.cdp_candidates(res, win.get("viewport_px") or win["client_px"])]
                structure = "cdp"
            except cdp.CdpError as e:
                notes.append(f"page structure unavailable ({e}); pixels only inside the page")
        if structure is None:
            try:
                els = plat.elements(hwnd)
                cands += [{**c, "px": local(c["px"])} for c in lay.uia_candidates(els, now["_to_frame"])]
                structure = "uia" if els else None
            except ClipError as e:
                notes.append(f"UI Automation unavailable ({e})")
    elif not live:
        notes.append("a stored capture: regions come from its pixels (the app's structure is read only with a live target)")
    if spec.get("pixels", True):
        cands += [{**c, "source": "image"} for c in lay.segment(img, min_size)]
    mask = None
    if ch:
        frames = None
        if watched is not None:
            frames = [f[off[1]:off[1] + H, off[0]:off[0] + W] for f in watched if f.shape[:2] == tuple(win["frame_size"][::-1])]
            frames.append(img)
        elif isinstance(ch, dict) and (ch.get("capture_id") or ch.get("path")):
            other = imaging.colour.bgr(source.open_image(ctx, {k: v for k, v in ch.items() if k != "watch_ms"}).img)
            if other.shape != img.shape:
                raise ClipError(f"changed: the other picture is {other.shape[1]}x{other.shape[0]}, this one {W}x{H}; give "
                                "both the same region")
            frames = [other, img]
        elif live:
            if before is None:
                notes.append('changed: no earlier capture of this window in this session; use {"watch_ms": 400} to watch '
                             "it now, or capture again after the app has changed")
            elif before.shape[:2] == tuple(win["frame_size"][::-1]):
                frames = [before[off[1]:off[1] + H, off[0]:off[0] + W], img]
        else:
            raise UsageError('changed on a stored capture needs the other picture: {"capture_id": id, ...}')
        if frames and len(frames) >= 2:
            mask = np.zeros((H, W), bool)
            for a, b in zip(frames, frames[1:]):
                if a.shape == b.shape:
                    mask |= cv2.absdiff(a, b).max(2) > 8
            if mask.any():
                cands += _changed_boxes(mask, min_size, max(25, int(0.08 * max(W, H))))
            else:
                notes.append("changed: nothing differed between the frames")
    regs, info = lay.merge(cands, W, H, min_size, max_regions, changed=mask)
    for r in regs:
        r["_sig"] = lay.signature(img, r["px"])
    prev = None
    if spec.get("previous"):
        old = source.read_layout(ctx.store.get(str(spec["previous"])))
        if not old:
            raise ClipError(f"capture {spec['previous']} has no layout map to match against")
        prev = lay.match_previous(regs, [{**o, "px": [o["px"][0] - ld.origin[0], o["px"][1] - ld.origin[1],
                                                       o["px"][2], o["px"][3]]} for o in old["regions"]])
        prev["matched_against"] = str(spec["previous"])
    sm = ld.screen()
    stored, rows = [], []
    for r in regs:
        px = [r["px"][0] + ld.origin[0], r["px"][1] + ld.origin[1], r["px"][2], r["px"][3]]      # px of the stored image
        row = {"id": r["id"], "px": px, "source": "+".join(r["sources"])}
        for k in ("name", "role", "parent", "change_share", "moved"):
            if r.get(k) is not None:
                row[k] = r[k]
        if spec.get("screen") and sm:
            row["screen"] = screen.screen_box(sm, r["px"])
        rows.append(row)
        stored.append({"id": r["id"], "px": px, "source": r["sources"][0], "key": lay.region_key(r), "sig": r["_sig"],
                       **{k: r[k] for k in ("name", "role") if r.get(k)}})
    rows.sort(key=lambda r: r["id"])
    of = {"shot": ld.shot, "full": bool(ref.get("full") and ld.clip.source.get("full"))}
    (ld.clip.folder / source.LAYOUT_FILE).write_text(json.dumps({"of": of, "regions": stored}), encoding="utf-8")
    counts: dict = {}
    for r in regs:
        for s_ in r["sources"]:
            counts[s_.split(":")[0]] = counts.get(s_.split(":")[0], 0) + 1
    where = f"px are [x, y, w, h] in native px of {ld.space}"
    if ld.base is not None:
        where += (f"; add {off} for px of the window frame (what a live region or a sequence's capture takes)"
                  if off != [0, 0] else "; the same px aim a live still or a sequence's capture")
    out = {"capture_id": ld.clip.id, "size": [W, H], **({"shot": ld.shot} if ld.shot else {}),
           "regions": rows, "region_count": len(rows), "sources": counts, "structure": structure,
           "coordinates": where + '. {"capture_id", "region_id"} cuts a region from this same capture in still and the '
                                  "inspect tools"}
    if mask is not None:
        out["change_share"] = "the share of each region's px that changed between the frames compared"
    out["source_kinds"] = {"structure": "window, cdp, uia (read from the app)", "pixels": "image (cut from the picture)",
                           "change": "changed (differed between frames)"}
    if any(k in counts for k in ("image", "changed")):
        out["verify"] = core.VERIFY_LAYOUT
    if info["dropped"]:
        out["dropped"] = f"{info['dropped']} smaller regions left out (max_regions, min_size)"
    if prev:
        out["previous"] = prev
    if notes:
        out["notes"] = notes
    if sm:
        out["screen"] = sm
    if ld.facts:
        out["new_capture"] = True
    if spec.get("image", True):
        o = core.Out(ld.clip, budget, "layout", scale, max_side or (None if scale else 800))
        s = min(o.asked(W, H), imaging.sheets.fit_scale(W, H, o.left))
        e = o.add("marks", lay.draw_marks(img, regs, s), "the picture with each region outlined and numbered", exact=True)
        if e:
            e["scale"] = round(s, 4)
            e["to_native"] = core.mapping((W, H), e["size"], ld.origin)
        out["image"] = e
        out["budget"] = o.budget()
    return out
