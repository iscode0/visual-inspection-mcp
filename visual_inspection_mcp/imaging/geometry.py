"""Shapes in a picture: the background and the subject, boxes that stand out from it, alignment and
spacing of boxes, straight edges, and thin seams between parts.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import base, colour


def background_colour(img: np.ndarray, tol: int = 8) -> tuple[np.ndarray, float]:
    """The most common colour on the image's outer ring (BGR) and the share of the ring within ``tol`` of it."""
    b = colour.bgr(img)
    ring = np.concatenate([b[0], b[-1], b[1:-1, 0], b[1:-1, -1]]) if min(b.shape[:2]) > 2 else b.reshape(-1, 3)
    key = (ring[:, 0].astype(np.int64) << 16) | (ring[:, 1].astype(np.int64) << 8) | ring[:, 2]
    uniq, counts = np.unique(key, return_counts=True)
    k = int(uniq[np.argmax(counts)])
    col = np.array([(k >> 16) & 255, (k >> 8) & 255, k & 255], np.int16)
    share = float((np.abs(ring.astype(np.int16) - col).max(1) <= tol).mean())
    return col.astype(np.uint8), share


def subject_mask(img: np.ndarray, tol: int = 8, bg=None) -> tuple[np.ndarray, dict]:
    """Pixels that are not background: alpha above 8 when the image has alpha that is used, otherwise
    pixels more than ``tol`` from the background colour (given as RGB, or taken from the outer ring)."""
    if img.ndim == 3 and img.shape[2] == 4 and int(img[..., 3].min()) < 250:
        return img[..., 3] > 8, {"by": "alpha"}
    b = colour.bgr(img)
    if bg is None:
        col, share = background_colour(b, tol)
    else:
        col, share = np.array(colour.parse_colour(bg)[::-1], np.uint8), None
    mask = np.abs(b.astype(np.int16) - col.astype(np.int16)).max(2) > tol
    info = {"by": "background", "background": colour.to_hex(col[::-1]), "tolerance": tol}
    if share is not None:
        info["border_uniform_share"] = round(share, 3)
    return mask, info


def trim_box(img: np.ndarray, tol: int = 8, pad: int = 0, bg=None) -> dict:
    """Bounding box of the subject against a uniform background (or of the non-transparent pixels)."""
    h, w = img.shape[:2]
    mask, info = subject_mask(img, tol, bg)
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if len(xs) == 0:
        return {"trimmed": False, "box": [0, 0, w, h], "reason": "nothing differs from the background", **info}
    x0, x1 = max(0, int(xs[0]) - pad), min(w, int(xs[-1]) + 1 + pad)
    y0, y1 = max(0, int(ys[0]) - pad), min(h, int(ys[-1]) + 1 + pad)
    out = {"trimmed": (x1 - x0, y1 - y0) != (w, h), "box": [x0, y0, x1 - x0, y1 - y0], "pad": pad,
           "kept_share": round((x1 - x0) * (y1 - y0) / (w * h), 4), **info}
    if info.get("border_uniform_share", 1.0) < 0.6:
        out["warning"] = ("the border is not one colour (under 60% of it matches), so the box may hold "
                          "background; give a region instead")
    return out


MAX_BOX_DEPTH = 3


def find_boxes(img: np.ndarray, tol: int = 12, min_size: int = 3, merge_gap: int = 0, bg=None,
               depth: int = 1, max_boxes: int = 200) -> tuple[list[list[int]], dict]:
    """Connected regions that differ from the background, as [x, y, w, h] in reading order.

    merge_gap joins regions closer than that many pixels (letters into a word). depth 2 also looks inside
    each region for shapes that differ from the region's own main colour.
    """
    depth = int(base._num(depth, "depth", 1, MAX_BOX_DEPTH, clamp=True))      # each level recurses: 3 is plenty
    merge_gap = int(base._num(merge_gap, "merge_gap", 0, 200, clamp=True))
    min_size = int(base._num(min_size, "min_size", 1, 100000, clamp=True))
    tol = int(base._num(tol, "tol", 0, 255, clamp=True))
    mask, info = subject_mask(img, tol, bg)
    m8 = mask.astype(np.uint8)
    grown = cv2.dilate(m8, np.ones((merge_gap + 1,) * 2, np.uint8)) if merge_gap > 0 else m8
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    boxes = []
    for k in range(1, n):
        x, y, w, h = [int(v) for v in stats[k, :4]]
        if merge_gap > 0:                           # shrink back to the real pixels
            sub = (labels[y:y + h, x:x + w] == k) & mask[y:y + h, x:x + w]
            ys, xs = np.flatnonzero(sub.any(1)), np.flatnonzero(sub.any(0))
            if len(xs) == 0:
                continue
            x, y, w, h = x + int(xs[0]), y + int(ys[0]), int(xs[-1] - xs[0]) + 1, int(ys[-1] - ys[0]) + 1
        if w >= min_size and h >= min_size:
            boxes.append([x, y, w, h])
    info["regions_found"] = len(boxes)
    if depth > 1:
        b = colour.bgr(img)
        inner = []
        for x, y, w, h in boxes:
            if w < 12 or h < 12:
                continue
            sub = b[y:y + h, x:x + w]
            rgb, _ = colour._unique_colours(sub)
            kids, _ = find_boxes(sub, tol, min_size, merge_gap, bg=rgb[0], depth=depth - 1)
            inner += [[x + kx, y + ky, kw, kh] for kx, ky, kw, kh in kids if (kw, kh) != (w, h)]
        boxes += inner
    boxes.sort(key=lambda r: (r[1], r[0]))
    if len(boxes) > max_boxes:
        info["truncated_from"] = len(boxes)
        boxes = sorted(sorted(boxes, key=lambda r: -r[2] * r[3])[:max_boxes], key=lambda r: (r[1], r[0]))
    return boxes, info


def changed_box(before: np.ndarray, after: np.ndarray, threshold: int = 8, pad: int = 0) -> dict:
    """Bounding box of what differs between two frames of the same size."""
    a, b = colour.bgr(before), colour.bgr(after)
    if a.shape != b.shape:
        return {"changed": None, "reason": f"sizes differ: {a.shape[1]}x{a.shape[0]} and {b.shape[1]}x{b.shape[0]}"}
    mask = cv2.absdiff(a, b).max(2) > threshold
    if not mask.any():
        return {"changed": False, "box": None, "changed_share": 0.0}
    h, w = mask.shape
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    x0, x1 = max(0, int(xs[0]) - pad), min(w, int(xs[-1]) + 1 + pad)
    y0, y1 = max(0, int(ys[0]) - pad), min(h, int(ys[-1]) + 1 + pad)
    return {"changed": True, "box": [x0, y0, x1 - x0, y1 - y0], "changed_share": round(float(mask.mean()), 5)}


def edge_lines(img: np.ndarray, threshold: int = 16, min_share: float = 0.25, limit: int = 40) -> dict:
    """Straight vertical and horizontal edges: the pixel columns (rows) across which the colour steps.

    An edge at x means the step lies between column x-1 and column x. ``share`` is how much of the
    crop's height (width) the edge runs for.
    """
    b = colour.bgr(img).astype(np.int16)
    out = {}
    for name, axis in (("vertical", 1), ("horizontal", 0)):
        step = np.abs(np.diff(b, axis=axis)).max(2) > threshold        # (h, w-1) or (h-1, w)
        share = step.mean(0 if axis == 1 else 1)
        lines = []
        for i in np.flatnonzero(share >= min_share):
            run = np.flatnonzero(step[:, i] if axis == 1 else step[i, :])
            lines.append({"at": int(i) + 1, "share": round(float(share[i]), 3),
                          "from": int(run[0]), "to": int(run[-1]) + 1})
        lines.sort(key=lambda e: -e["share"])
        out[name] = sorted(lines[:limit], key=lambda e: e["at"])
    return out


def _mode(values: list[float]) -> float:
    vals, counts = np.unique(np.asarray(values, float), return_counts=True)
    return float(vals[np.argmax(counts)])


def _near_groups(values: list[float], near_px: float) -> list[list[int]]:
    """Indices grouped so that neighbours in value are within near_px; only groups holding more than one
    distinct value (a near-miss) are returned."""
    order = np.argsort(values, kind="stable")
    groups, cur = [], [int(order[0])] if len(order) else []
    for i in order[1:]:
        if values[i] - values[cur[-1]] <= near_px:
            cur.append(int(i))
        else:
            groups.append(cur)
            cur = [int(i)]
    if cur:
        groups.append(cur)
    return [g for g in groups if len({values[i] for i in g}) > 1]


def _lanes(boxes: list[list[int]], axis: int) -> list[list[int]]:
    """Rows (axis 0) or columns (axis 1): boxes that overlap by at least half of the smaller one's extent
    across the lane, ordered along it."""
    a, s = (1, 3) if axis == 0 else (0, 2)
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][a])
    lanes: list[list[int]] = []
    for i in order:
        lo, hi = boxes[i][a], boxes[i][a] + boxes[i][s]
        for lane in lanes:
            j = lane[0]
            ov = min(hi, boxes[j][a] + boxes[j][s]) - max(lo, boxes[j][a])
            if ov >= 0.5 * min(boxes[i][s], boxes[j][s]):
                lane.append(i)
                break
        else:
            lanes.append([i])
    along = 0 if axis == 0 else 1
    return [sorted(lane, key=lambda i: boxes[i][along]) for lane in lanes if len(lane) > 1]


def layout(boxes: list[list[int]], near_px: int = 2, gap_tol: int = 0, grid: dict | None = None) -> dict:
    """Positions, gaps and sizes of boxes, and what is slightly off.

    near_px: two edges (or sizes) that differ by 1..near_px pixels are a near-miss. gap_tol: gaps in one
    row or column may differ by this much before the spacing counts as uneven. grid: {"step": 8,
    "origin": [0, 0]}: edges not on a multiple of step from the origin are listed.
    """
    n = len(boxes)
    out: dict = {"boxes": [{"i": i, "x": b[0], "y": b[1], "w": b[2], "h": b[3], "right": b[0] + b[2],
                            "bottom": b[1] + b[3]} for i, b in enumerate(boxes)]}
    if n < 2:
        out.update(alignment_near_misses=[], size_near_misses=[], rows=[], columns=[], uneven_spacing=[])
    else:
        edges = {"left": [b[0] for b in boxes], "right": [b[0] + b[2] for b in boxes],
                 "top": [b[1] for b in boxes], "bottom": [b[1] + b[3] for b in boxes],
                 "centre_x": [b[0] + b[2] / 2 for b in boxes], "centre_y": [b[1] + b[3] / 2 for b in boxes]}
        misses = []
        for kind, vals in edges.items():
            for g in _near_groups(vals, near_px):
                want = _mode([vals[i] for i in g])
                off = [{"box": i, "at": vals[i], "off_px": round(vals[i] - want, 1)} for i in g if vals[i] != want]
                misses.append({"edge": kind, "boxes": sorted(g), "consensus": want, "outliers": off,
                               "max_off_px": max(abs(o["off_px"]) for o in off)})
        # a centre that is off only because an edge is off says nothing new
        edge_pairs = {(m["edge"][0], tuple(m["boxes"])) for m in misses if not m["edge"].startswith("centre")}
        out["alignment_near_misses"] = [m for m in misses if not (
            m["edge"].startswith("centre") and any(
                set(m["boxes"]) <= set(bx) for e, bx in edge_pairs
                if e in (("l", "r") if m["edge"] == "centre_x" else ("t", "b"))))]
        sizes = []
        for kind, k in (("width", 2), ("height", 3)):
            vals = [b[k] for b in boxes]
            for g in _near_groups(vals, near_px):
                want = _mode([vals[i] for i in g])
                sizes.append({"size": kind, "boxes": sorted(g), "consensus": want,
                              "outliers": [{"box": i, "is": vals[i], "off_px": vals[i] - want}
                                           for i in g if vals[i] != want]})
        out["size_near_misses"] = sizes
        uneven = []
        for name, axis in (("rows", 0), ("columns", 1)):
            lanes = []
            p, s = (0, 2) if axis == 0 else (1, 3)
            for lane in _lanes(boxes, axis):
                gaps = [boxes[b][p] - (boxes[a][p] + boxes[a][s]) for a, b in zip(lane, lane[1:])]
                row = {"boxes": lane, "gaps": gaps}
                if len(gaps) > 1:
                    want = _mode(gaps) if len(set(gaps)) < len(gaps) else float(np.median(gaps))
                    row["consensus_gap"] = want
                    row["even"] = max(gaps) - min(gaps) <= gap_tol
                    if not row["even"]:
                        bad = [{"between": [lane[k], lane[k + 1]], "gap": g, "off_px": round(g - want, 1)}
                               for k, g in enumerate(gaps) if abs(g - want) > gap_tol]
                        row["outliers"] = bad
                        uneven.append({"in": name[:-1], "boxes": lane, "gaps": gaps, "consensus_gap": want,
                                       "outliers": bad, "spread_px": max(gaps) - min(gaps)})
                lanes.append(row)
            out[name] = lanes
        out["uneven_spacing"] = uneven
    if grid:
        step = float(grid.get("step") or 0)
        if step <= 0:
            raise base.ImageError('grid needs a positive "step"')
        ox, oy = [float(v) for v in (grid.get("origin") or [0, 0])]
        off = []
        for i, b in enumerate(boxes):
            for kind, v, o in (("left", b[0], ox), ("right", b[0] + b[2], ox), ("top", b[1], oy),
                               ("bottom", b[1] + b[3], oy)):
                near = round((v - o) / step) * step + o
                if abs(v - near) > 1e-6:
                    off.append({"box": i, "edge": kind, "at": v, "nearest_grid_line": near, "off_px": round(v - near, 2)})
        out["grid"] = {"step": step, "origin": [ox, oy], "edges_checked": 4 * n, "off_grid": off,
                       "on_grid_share": round(1 - len(off) / max(1, 4 * n), 3)}
    return out


def _open_runs(mask: np.ndarray, n: int, vertical: bool) -> np.ndarray:
    """Keep the pixels of a 0/1 mask that lie in a run of at least n set pixels along a column (vertical)
    or a row. (An opening with an even-sized element shifts by a pixel in OpenCV; this does not.)"""
    m = mask.astype(np.int32)
    ax = 0 if vertical else 1
    c = np.cumsum(m, ax)
    z = np.zeros_like(np.take(c, [0], ax))
    c = np.concatenate([z, c], ax)                                       # c[i] = set pixels before i
    size = m.shape[ax]
    if size < n:
        return np.zeros_like(mask, dtype=np.uint8)
    full = (np.take(c, range(n, size + 1), ax) - np.take(c, range(0, size - n + 1), ax)) == n   # runs starting at i
    out = np.zeros(m.shape, np.int32)
    d = np.zeros((m.shape[0] + 1, m.shape[1]) if vertical else (m.shape[0], m.shape[1] + 1), np.int32)
    if vertical:
        d[:size - n + 1] += full
        d[n:size + 1] -= full
        out = np.cumsum(d, 0)[:size]
    else:
        d[:, :size - n + 1] += full
        d[:, n:size + 1] -= full
        out = np.cumsum(d, 1)[:, :size]
    return (out > 0).astype(np.uint8)


def find_seams(img: np.ndarray, max_width: int = 3, min_length: int = 12, min_contrast: int = 12,
               polarity: str = "both", diagonal: bool = True, limit: int = 40) -> list[dict]:
    """Thin lines and slits: 1 to ``max_width`` px wide, at least ``min_length`` px long, standing out from
    both sides by ``min_contrast`` (0-255, largest channel).

    A black-hat (dark line on lighter ground) or top-hat (light line on darker ground) with a line-shaped
    element across the seam keeps only what is narrower than max_width; an opening along the seam keeps
    only what runs for min_length. Rows and columns are measured exactly; other directions are found
    with a Hough transform on what is left, and are approximate. A step between two areas is not a seam.
    Each: {orientation, box [x, y, w, h] (px the seam covers), length, width, contrast, polarity, colour,
    beside (the colour on its two sides), drift_px}.
    """
    b = colour.bgr(img)
    h, w = b.shape[:2]
    mw, ml = max(1, int(max_width)), max(2, int(min_length))
    k = mw + 2
    kinds = [p for p in ("dark", "light") if polarity in ("both", p)]
    if not kinds:
        raise base.ImageError('polarity is "dark", "light" or "both"')
    out, taken = [], np.zeros((h, w), np.uint8)
    for pol in kinds:
        op = cv2.MORPH_BLACKHAT if pol == "dark" else cv2.MORPH_TOPHAT
        for orient in ("vertical", "horizontal"):
            vert = orient == "vertical"
            se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1) if vert else (1, k))
            resp = cv2.morphologyEx(b, op, se).max(2)
            mask = (resp >= min_contrast).astype(np.uint8)
            run = _open_runs(mask, ml, vert)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(run, connectivity=8)
            for c in range(1, n):
                x, y, cw, ch = [int(v) for v in stats[c, :4]]
                sub = labels[y:y + ch, x:x + cw] == c
                across = sub.sum(1 if vert else 0)                    # px across the seam, per step along it
                across = across[across > 0]
                width = int(np.median(across))
                if width > mw:
                    continue
                idx = np.arange(cw if vert else ch)
                cen = (sub * (idx[None, :] if vert else idx[:, None])).sum(1 if vert else 0) / np.maximum(1, sub.sum(1 if vert else 0))
                cen = cen[sub.sum(1 if vert else 0) > 0]
                col = b[y:y + ch, x:x + cw][sub]
                d = mw + 1
                if vert:
                    sides = np.concatenate([b[y:y + ch, max(0, x - d):x].reshape(-1, 3),
                                            b[y:y + ch, x + cw:min(w, x + cw + d)].reshape(-1, 3)])
                else:
                    sides = np.concatenate([b[max(0, y - d):y, x:x + cw].reshape(-1, 3),
                                            b[y + ch:min(h, y + ch + d), x:x + cw].reshape(-1, 3)])
                seam_rgb = np.median(col, 0)[::-1]
                side_rgb = np.median(sides, 0)[::-1] if len(sides) else seam_rgb
                out.append({"orientation": orient, "box": [x, y, cw, ch], "length": ch if vert else cw, "width": width,
                            "contrast": int(np.median(resp[y:y + ch, x:x + cw][sub])), "polarity": pol,
                            "colour": colour.to_hex(seam_rgb), "beside": colour.to_hex(side_rgb),
                            "delta_e": round(colour.delta_e_rgb(seam_rgb, side_rgb), 1),
                            "drift_px": round(float(cen.max() - cen.min()), 1)})
                taken[y:y + ch, x:x + cw] |= sub.astype(np.uint8)
        if diagonal:
            sq = cv2.morphologyEx(b, op, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))).max(2)
            left = ((sq >= min_contrast) & (cv2.dilate(taken, np.ones((3, 3), np.uint8)) == 0)).astype(np.uint8)
            dl = max(ml, 20)
            lines = cv2.HoughLinesP(left * 255, 1, np.pi / 180, threshold=int(dl * 0.8), minLineLength=dl, maxLineGap=2)
            kept = []
            for x0, y0, x1, y1 in (lines.reshape(-1, 4) if lines is not None else []):
                ang = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180
                if min(ang, 180 - ang) < 8 or abs(ang - 90) < 8:
                    continue                                          # rows and columns were measured above
                length = math.hypot(x1 - x0, y1 - y0)
                mid = ((x0 + x1) / 2, (y0 + y1) / 2)
                if any(abs(ang - a) < 6 and math.hypot(mid[0] - m[0], mid[1] - m[1]) < max(length, l2) / 2
                       for a, m, l2 in kept):
                    continue
                kept.append((ang, mid, length))
                line = np.zeros((h, w), np.uint8)
                cv2.line(line, (int(x0), int(y0)), (int(x1), int(y1)), 1, 1)
                band = cv2.dilate(line, np.ones((2 * mw + 1,) * 2, np.uint8)) & left
                on = band.astype(bool)
                if not on.any():
                    continue
                bx, by = min(x0, x1), min(y0, y1)
                out.append({"orientation": "diagonal", "angle_deg": round(ang, 1), "from": [int(x0), int(y0)],
                            "to": [int(x1), int(y1)], "box": [int(bx), int(by), int(abs(x1 - x0)) + 1, int(abs(y1 - y0)) + 1],
                            "length": round(length, 1), "width": max(1, round(float(on.sum()) / max(1.0, length))),
                            "contrast": int(np.median(sq[on])), "polarity": pol,
                            "colour": colour.to_hex(np.median(b[on], 0)[::-1]), "approximate": True})
    out.sort(key=lambda s: -(s["length"] * s["contrast"]))
    out = out[:limit]
    out.sort(key=lambda s: (s["box"][1], s["box"][0]))
    return out
