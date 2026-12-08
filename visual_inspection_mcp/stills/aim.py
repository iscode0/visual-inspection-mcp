"""Choosing the part of a picture a reference asks for: a rectangle, an anchor, an element read from the
app's structure, a region found from pixels, a trim.
"""
from __future__ import annotations

import numpy as np

from . import core, screen
from .. import cdp, imaging, validate
from ..clips import ClipError
from ..errors import UsageError
from ..platform import plat


def _int(spec: dict, key: str, default: int, lo: int | None = None, hi: int | None = None, prefix: str = "") -> int:
    """A whole-number option of a spec, checked (a string, NaN or a value out of range is a ClipError)."""
    return validate.integer(spec.get(key), prefix + key, lo, hi, default=default)


def _num(spec: dict, key: str, default: float, lo: float | None = None, hi: float | None = None, prefix: str = "") -> float:
    return validate.number(spec.get(key), prefix + key, lo, hi, default=float(default))


def _clamp(box, w: int, h: int) -> list[int]:
    x, y, bw, bh = [int(round(v)) for v in validate.numbers(box, "region", 4, -1e7, 1e7)]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
    if x1 <= x0 or y1 <= y0:
        raise UsageError.about("image", f"region {[x, y, bw, bh]} lies outside the {w}x{h} image")
    return [x0, y0, x1 - x0, y1 - y0]


def _rect_of(value, w: int, h: int) -> list[float]:
    """[x, y, w, h]: fractions of the image when every value is at most 1, otherwise pixels."""
    v = validate.numbers(value, "region [x, y, w, h]", 4, -1e7, 1e7)
    return [v[0] * w, v[1] * h, v[2] * w, v[3] * h] if max(v) <= 1.0 else v


def pick_region(img: np.ndarray, ref: dict, win: dict | None = None, anchors: dict | None = None,
                element_px: list | None = None, before: np.ndarray | None = None,
                scope: tuple | None = None) -> tuple[list[int], dict]:
    """The crop a reference asks for, as [x, y, w, h] pixels of ``img``, and how it was found.

    Order: an element's box, else "region", else "anchor", else the scope (a live window whose app has
    one), else the whole image; then "pad"; then "detect" inside that; then "trim". With a scope,
    fractions and the ninths are fractions of the scope; "window", "client" and "viewport" still mean
    the window. ``anchors`` are the app's named regions (pins), each with its box in frame px.
    """
    h, w = img.shape[:2]
    info: dict = {"by": "full"}
    box = [0, 0, w, h]
    sb = None
    if not isinstance(ref, dict):
        raise UsageError.about("image", "an image reference is an object")
    if ref.get("region") is not None:
        ref = {**ref, "region": validate.numbers(ref["region"], "region [x, y, w, h]", 4, -1e7, 1e7)}
    if scope:
        sb = [max(0.0, scope[1][0]), max(0.0, scope[1][1]), scope[1][2], scope[1][3]]
    if element_px is not None:
        box, info = list(element_px), {"by": "element", "source": "structure"}
    elif ref.get("region") is not None and sb and max(float(t) for t in ref["region"]) <= 1.0:
        u, v, fw_, fh_ = [float(t) for t in ref["region"]]
        box, info = [sb[0] + u * sb[2], sb[1] + v * sb[3], fw_ * sb[2], fh_ * sb[3]], {"by": "rect", "scope": scope[0]}
    elif ref.get("region") is not None:
        box, info = _rect_of(ref["region"], w, h), {"by": "rect"}
        if ref.get("region_view") is not None and max(float(t) for t in ref["region"]) > 1.0:
            box = core.from_view(box, ref["region_view"], w, h)        # read off a scaled picture: back to stored pixels
            info["from_view"] = True
    elif ref.get("anchor"):
        name = str(ref["anchor"])
        saved = (anchors or {}).get(name)
        if name in core.WINDOW_ANCHORS:
            if not win:
                raise UsageError.about("image", f'anchor "{name}" needs a window: use it with a target, not a stored image')
            if name == "window":
                box = [0, 0, w, h]
            elif name == "client":
                box = win["client_px"]
            elif name == "viewport":
                box = win.get("viewport_px") or win["client_px"]
            else:
                top = (win.get("viewport_px") or win["client_px"])[1]
                box = [0, 0, w, max(1, top)]
        elif saved and saved.get("frame_px"):                 # a named region of this app (pins)
            box = list(saved["frame_px"])
        elif name in core.GRID_ANCHORS:
            base = sb or ((win.get("viewport_px") or win["client_px"]) if win else [0, 0, w, h])
            fx, fy, fw, fh = core.GRID_ANCHORS[name]
            box = [base[0] + fx * base[2], base[1] + fy * base[3], fw * base[2], fh * base[3]]
        else:
            raise UsageError.about("image", f"unknown anchor {name!r}; built in: {sorted(core.GRID_ANCHORS) + list(core.WINDOW_ANCHORS)}; "
                            f"regions named with pins: {sorted(anchors or {})}")
        info = {"by": "anchor", "anchor": name}
    elif sb:
        box, info = list(sb), {"by": "scope", "scope": scope[0]}
    pad = validate.integer(ref.get("pad") or 0, "pad", -10000, 10000)
    if pad:
        box = [box[0] - pad, box[1] - pad, box[2] + 2 * pad, box[3] + 2 * pad]
    box = _clamp(box, w, h)
    det = ref.get("detect")
    if det:
        if not isinstance(det, (str, dict)):
            raise UsageError.about("image", 'detect is "regions", "changed" or {"mode", "index", "tol", "min_size", "merge_gap"}')
        det = {"mode": det} if isinstance(det, str) else dict(det)
        mode = det.get("mode", "regions")
        if mode not in ("regions", "changed"):
            raise UsageError.about("image", f'detect mode is "regions" or "changed", not {mode!r}')
        x, y, bw, bh = box
        sub = img[y:y + bh, x:x + bw]
        if mode == "changed":
            if before is None:
                raise ClipError('detect "changed" needs an earlier capture of the same window in this session')
            c = imaging.geometry.changed_box(before[y:y + bh, x:x + bw] if before.shape == img.shape else before, sub,
                                    _int(det, "threshold", 8, 0, 255, "detect."), _int(det, "pad", 0, 0, 10000, "detect."))
            if not c.get("changed"):
                raise ClipError("nothing changed since the last capture" if c.get("changed") is False else c["reason"])
            box = [x + c["box"][0], y + c["box"][1], c["box"][2], c["box"][3]]
            info.update(detect="changed", changed_share=c["changed_share"], source="change", verify=core.VERIFY_CHANGED)
        else:
            k = _int(det, "index", 0, 0, 10 ** 6, "detect.")           # checked before the search: -1 is not "the smallest"
            boxes, found = imaging.geometry.find_boxes(sub, _int(det, "tol", 12, 0, 255, "detect."),
                                              _int(det, "min_size", 8, 1, 100000, "detect."),
                                              _int(det, "merge_gap", 0, 0, 10000, "detect."), det.get("bg"))
            if not boxes:
                raise ClipError("no region stands out from the background here; give a rectangle instead")
            order = sorted(range(len(boxes)), key=lambda i: -boxes[i][2] * boxes[i][3])
            if k >= len(order):
                raise ClipError(f"detect index {k} but only {len(order)} regions were found")
            b = boxes[order[k]]
            box = [x + b[0], y + b[1], b[2], b[3]]
            info.update(detect="regions", regions_found=len(boxes), index=k, background=found.get("background"),
                        source="pixels", verify=core.VERIFY_DETECT)
    trim = ref.get("trim")
    if trim:
        if trim is not True and not isinstance(trim, dict):
            raise UsageError.about("image", 'trim is true or {"tol", "pad", "bg"}')
        t = {} if trim is True else dict(trim)
        x, y, bw, bh = box
        res = imaging.geometry.trim_box(img[y:y + bh, x:x + bw], _int(t, "tol", 8, 0, 255, "trim."),
                               _int(t, "pad", 0, 0, 10000, "trim."), t.get("bg"))
        tb = res["box"]
        box = [x + tb[0], y + tb[1], tb[2], tb[3]]
        info["trim"] = {**{k: v for k, v in res.items() if k != "box"}, "source": "pixels", "verify": core.VERIFY_TRIM}
    info["px"] = box
    info["share_of_image"] = round(box[2] * box[3] / (w * h), 4)
    return box, info


def element_box(ctx: core.Context, hwnd: int, spec, win: dict) -> tuple[list[int], dict]:
    """An element's box in pixels of the captured window image: through the page structure of a browser
    (Chrome DevTools Protocol) or through Windows UI Automation for a desktop app."""
    spec = {"selector": spec} if isinstance(spec, str) else dict(spec)
    via = spec.get("via", "auto")
    index = int(spec.get("index", 0))
    chromium = plat.is_chromium(win["class"])
    errors = []
    if via in ("auto", "cdp") and (chromium or spec.get("cdp_port") or via == "cdp"):
        try:
            with ctx.page(hwnd, spec.get("cdp_port")) as page:
                q = {k: spec[k] for k in ("selector", "text", "hidden", "all") if k in spec}
                res = cdp.find_elements(page, {**q, "index": index, "limit": index + 1,
                                               "scroll": bool(spec.get("scroll"))})
            if res["total"] <= index:
                raise ClipError(f"{res['total']} element(s) match {q} in the page; index {index} does not exist")
            e = res["elements"][index]
            vp = win.get("viewport_px") or win["client_px"]
            dpr = float(res["dpr"])
            l, t, ew, eh = e["rect"]
            x0, y0 = round(vp[0] + l * dpr), round(vp[1] + t * dpr)
            box = [x0, y0, round(vp[0] + (l + ew) * dpr) - x0, round(vp[1] + (t + eh) * dpr) - y0]
            info = {"via": "cdp", "matched": res["total"], "index": index, "css_rect": [round(v, 2) for v in e["rect"]],
                    "device_pixel_ratio": dpr, **{k: e[k] for k in ("tag", "id", "class", "role", "text") if k in e}}
            off = [abs(res["viewport"][0] * dpr - vp[2]), abs(res["viewport"][1] * dpr - vp[3])]
            if max(off) > 2:
                info["warning"] = (f"the page's viewport ({res['viewport'][0]}x{res['viewport'][1]} CSS px at {dpr}x) and "
                                   f"the window's page area ({vp[2]}x{vp[3]} px) differ by {max(off):.0f} px: positions may be off")
            return box, info
        except cdp.CdpError as e:
            if via == "cdp":
                raise
            errors.append(str(e))
    if via in ("auto", "uia"):
        hits = plat.find_elements(hwnd, spec if any(k in spec for k in ("name", "text", "control_type", "automation_id", "class"))
                        else {"name": spec.get("selector", "")})
        if len(hits) > index:
            e = hits[index]
            return win["_to_frame"](e["screen_rect"]), {"via": "uia", "matched": len(hits), "index": index,
                                                        **{k: e[k] for k in ("name", "control_type", "automation_id", "class")}}
        errors.append(f"UI Automation: {len(hits)} element(s) match"
                      + (" (the list was cut short: narrow the filter)" if getattr(hits, "truncated", False) else ""))
    raise ClipError("element not found (" + "; ".join(errors) + '). Use inspect_layout with elements to list what is there, or '
                    '"detect" / "region" to aim by pixels')


def list_elements(ctx: core.Context, target: dict, spec: dict | None = None) -> dict:
    spec = dict(spec or {})
    hwnd = ctx.resolve(target)
    fx, fy, fw, fh = plat.frame_rect(hwnd)
    win = screen.window_info(hwnd, (fh, fw))
    via = spec.get("via", "auto")
    limit = int(spec.get("limit", 60))
    out: dict = {}
    if via in ("auto", "cdp") and (plat.is_chromium(win["class"]) or spec.get("cdp_port")):
        try:
            with ctx.page(hwnd, spec.get("cdp_port")) as page:
                res = cdp.find_elements(page, {**{k: spec[k] for k in ("selector", "text", "hidden", "all") if k in spec},
                                               "limit": limit})
            vp = win.get("viewport_px") or win["client_px"]
            dpr = float(res["dpr"])
            els = []
            for e in res["elements"]:
                l, t, ew, eh = e["rect"]
                x0, y0 = round(vp[0] + l * dpr), round(vp[1] + t * dpr)
                els.append({"i": e["i"], "px": [x0, y0, round(vp[0] + (l + ew) * dpr) - x0, round(vp[1] + (t + eh) * dpr) - y0],
                            **{k: e[k] for k in ("tag", "id", "class", "role", "text") if k in e}})
            out = {"via": "cdp", "count": res["total"], "listed": len(els), "device_pixel_ratio": dpr,
                   "viewport_css": res["viewport"], "viewport_px": vp, "elements": els}
        except cdp.CdpError as e:
            if via == "cdp":
                raise
            out = {"cdp_unavailable": str(e)}
    if "elements" not in out:
        hits = plat.find_elements(hwnd, spec)
        out.update(via="uia", count=len(hits), listed=min(limit, len(hits)),
                   elements=[{"i": i, "px": win["_to_frame"](e["screen_rect"]),
                              **{k: e[k] for k in ("name", "control_type", "automation_id", "class") if e[k]}}
                             for i, e in enumerate(hits[:limit])])
        if getattr(hits, "truncated", False):       # more matched than UI Automation was asked to return
            out["truncated"] = True
            out["count"] = max(len(hits), int(getattr(hits, "total", 0)))
            out["warning"] = (f"the window has more matching elements than the {len(hits)} read: narrow the filter "
                              "(name, control_type) to reach the rest")
    out["frame_size"] = win["frame_size"]
    out["note"] = ("px are [x, y, w, h] in the captured window image; pass one as \"region\", or aim by "
                   "{\"element\": {\"selector\" | \"text\" | \"name\" ...}}")
    return out
