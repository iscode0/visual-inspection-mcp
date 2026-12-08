"""Contact sheets: fitting pictures to a token budget, packing labelled tiles into one picture, and the
backdrops an image with transparency is shown on.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import base, colour
from .. import config, render


def fit_scale(w: int, h: int, max_tokens: float | None, max_side: int = base.MAX_SIDE) -> float:
    """The largest scale (at most 1) at which a w x h image costs at most max_tokens and fits max_side."""
    s = min(1.0, max_side / max(w, h))
    if max_tokens:
        s = min(s, math.sqrt(max_tokens * config.pixels_per_token() / (w * h)))
    return s


def shrink(img: np.ndarray, s: float) -> np.ndarray:
    if s >= 1:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def _label(width: int, text: str, height: int, colour=(235, 235, 235), bg=(36, 36, 36)) -> np.ndarray:
    """A sheet's label bar: render.label_bar in the small type that sheets use, cut short when it cannot fit."""
    return render.label_bar(width, text, height, colour, bg, scale=0.4, min_scale=0.28, step=0.03, margin=2, cut=True)


def _shelves(sizes: list[tuple[int, int]], width: int, pad: int) -> tuple[list[tuple[int, int]], int, int]:
    """Place boxes left to right in rows no wider than width, in the given order. Returns positions, W, H."""
    pos, x, y, row_h, W = [], pad, pad, 0, 0
    for w, h in sizes:
        if x > pad and x + w + pad > width:
            x, y, row_h = pad, y + row_h + pad, 0
        pos.append((x, y))
        x += w + pad
        row_h = max(row_h, h)
        W = max(W, x)
    return pos, W, y + row_h + pad


def pack(items: list[dict], max_tokens: float = 1500, pad: int = 4, label_h: int = 15, bg: int = 20,
         max_side: int = base.MAX_SIDE, max_scale: float = 1.0) -> tuple[np.ndarray, dict]:
    """One image holding several, with a label above each, sized to a token budget.

    items: [{"img", "label", "fixed"?: true}]. Every image is shrunk by the same factor (area filter), so
    relative sizes stay true; labels keep their size. "fixed" images (a 64 px thumbnail, a zoomed crop)
    are never resized. Rows are filled left to right in the order given. max_scale (at most 1) is a
    scale the caller asked for: the pictures are shown at that scale, or smaller if the budget needs it.
    Each placed item reports where it is ("at"), its size and its scale.
    """
    if not items:
        raise base.ImageError("nothing to pack")
    sources = [colour.bgr(it["img"]) for it in items]

    def arrange(scale: float):
        sizes = []
        for src, it in zip(sources, items):
            h, w = src.shape[:2]
            if not it.get("fixed") and scale < 1:
                w, h = max(1, int(w * scale)), max(1, int(h * scale))
            sizes.append((max(w, 24), h + (label_h if it.get("label") else 0)))
        best = None
        widest = max(s[0] for s in sizes) + 2 * pad
        total = sum(s[0] + pad for s in sizes) + pad
        for width in sorted({widest, total, *[int(widest + (total - widest) * k / 16) for k in range(1, 16)]}):
            pos, W, H = _shelves(sizes, min(width, max_side), pad)
            fits = W * H / config.pixels_per_token() <= max_tokens and max(W, H) <= max_side
            score = W * H * (1.0 + 0.15 * abs(math.log((W / H) / 1.4)))    # prefer a sheet near 1.4:1
            if best is None or (fits, -score) > (best[0], -best[1]):
                best = (fits, score, pos, W, H)
        return best

    top = min(1.0, float(max_scale))
    scale, best = top, arrange(top)
    if not best[0]:                                   # the largest common scale at which everything fits
        lo, hi = 0.0, top
        for _ in range(14):
            mid = (lo + hi) / 2
            got = arrange(mid)
            if got[0]:
                lo, best = mid, got
            else:
                hi = mid
        scale = lo
        if not best[0]:
            best = arrange(0.0)
    _, _, pos, W, H = best
    tiles = [src if it.get("fixed") else shrink(src, scale) for src, it in zip(sources, items)]
    sheet = np.full((H, W, 3), bg, np.uint8)
    placed = []
    for it, t, (x, y) in zip(items, tiles, pos):
        th, tw = t.shape[:2]
        ly = 0
        if it.get("label"):
            ly = label_h
            sheet[y:y + label_h, x:x + max(tw, 24)] = _label(max(tw, 24), str(it["label"]), label_h,
                                                              bg=it.get("label_bg", (36, 36, 36)))
        sheet[y + ly:y + ly + th, x:x + tw] = t
        placed.append({"label": it.get("label"), "at": [x, y + ly], "size": [tw, th],
                       "scale": 1.0 if it.get("fixed") else round(min(1.0, scale), 4)})
    info = {"size": [W, H], "tokens": render.approx_tokens(W, H), "scale": round(min(1.0, scale), 4), "items": placed}
    if not best[0]:      # pictures that are never resized (a zoomed crop, a thumbnail) and labels set a floor
        info["fits"] = False
        info["over_budget"] = (f"the sheet is {W}x{H} px, about {info['tokens']} tokens, over the limit of {max_tokens:g} "
                               f"tokens / {max_side} px: fixed-size items and labels cannot be made smaller")
    return sheet, info


BACKDROPS = ("light", "dark", "busy")


def backdrop(kind: str, w: int, h: int) -> np.ndarray:
    """A background to judge an image with transparency against: light, dark, or busy (saturated blocks and
    stripes, where a halo of any colour shows somewhere)."""
    if kind == "light":
        return np.full((h, w, 3), 244, np.uint8)
    if kind == "dark":
        return np.full((h, w, 3), 18, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    cols = np.array([[40, 40, 220], [40, 200, 40], [220, 120, 30], [30, 210, 230], [200, 40, 200], [245, 245, 245],
                     [20, 20, 20], [120, 120, 120]], np.uint8)
    cell = max(8, min(w, h) // 6)
    out = cols[((xx // cell) * 3 + (yy // cell) * 5) % len(cols)]
    stripe = ((xx + yy) // max(2, cell // 4)) % 2 == 0
    out = np.where(stripe[..., None], out, (out * 0.6).astype(np.uint8))
    return out.astype(np.uint8)


def composite(img_bgra: np.ndarray, back: np.ndarray) -> np.ndarray:
    a = img_bgra[..., 3:4].astype(np.float32) / 255.0
    return np.round(img_bgra[..., :3] * a + back * (1 - a)).astype(np.uint8)


def alpha_stats(img_bgra: np.ndarray) -> dict:
    a = img_bgra[..., 3]
    partial = (a > 0) & (a < 255)
    out = {"transparent_share": round(float((a == 0).mean()), 4), "opaque_share": round(float((a == 255).mean()), 4),
           "partial_share": round(float(partial.mean()), 4)}
    if partial.any() and (a == 255).any():
        edge = img_bgra[..., :3][partial].reshape(-1, 3).mean(0)[::-1]
        solid = img_bgra[..., :3][a == 255].reshape(-1, 3).mean(0)[::-1]
        out["mean_colour_of_partial_pixels"] = colour.to_hex(edge)
        out["mean_colour_of_opaque_pixels"] = colour.to_hex(solid)
        out["partial_vs_opaque_lightness"] = round(float(colour.rgb_to_lab(edge)[0] - colour.rgb_to_lab(solid)[0]), 1)
    return out
