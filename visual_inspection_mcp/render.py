"""Filmstrips and previews: cropped frames with frame number and milliseconds burned in."""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import config
from .clips import ClipError
from .errors import UsageError

MAX_SIDE = config.max_image_side()      # pictures are kept within this side (a setting; see config.py)
LABEL_H = 22
FONT = cv2.FONT_HERSHEY_SIMPLEX


def approx_tokens(w: int, h: int) -> int:
    """About how many tokens a picture costs (an estimate; the formula is a setting, see config.py)."""
    return config.tokens(w, h)


def label_bar(width: int, text: str, height: int = LABEL_H, colour=(255, 255, 255), bg=(32, 32, 32), scale: float = 0.5,
          min_scale: float = 0.3, step: float = 0.05, margin: int = 3, cut: bool = False) -> np.ndarray:
    """A bar of text, made smaller until it fits the width; with ``cut`` it is then shortened as well.
    Filmstrips and contact sheets draw their labels with this."""
    bar = np.full((height, width, 3), bg, np.uint8)
    while scale > min_scale and cv2.getTextSize(text, FONT, scale, 1)[0][0] > width - 2 * margin:
        scale -= step
    while cut and len(text) > 3 and cv2.getTextSize(text, FONT, scale, 1)[0][0] > width - 2 * margin:
        text = text[:-2]
    cv2.putText(bar, text, (margin, height - 2 * margin), FONT, scale, colour, 1, cv2.LINE_AA)
    return bar


def _scale(img: np.ndarray, w: int, h: int) -> np.ndarray:
    up = w > img.shape[1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST if up else cv2.INTER_AREA)


def filmstrip(tiles: list[dict], zoom: float | None = None, cols: int | None = None,
              max_pixels: int | None = None) -> np.ndarray:
    """Grid of tiles. Each tile: {"img": BGR crop, "label": str, "border": None|"event"|"keyframe"}.

    ``zoom`` scales the crop (None = fit tiles to about 320 px wide). The sheet is shrunk to
    stay within MAX_SIDE and, when given, ``max_pixels``.
    """
    if not tiles:
        raise ClipError("a filmstrip needs at least one frame")
    n = len(tiles)
    cols = cols or (4 if n > 4 else n)
    rows = -(-n // cols)
    ch, cw = tiles[0]["img"].shape[:2]
    if ch < 1 or cw < 1:
        raise ClipError("a filmstrip tile is empty (the crop has no pixels)")
    if zoom is not None and zoom is not False and zoom != 0:
        if isinstance(zoom, bool) or not isinstance(zoom, (int, float)) or not math.isfinite(zoom) or zoom <= 0:
            raise UsageError(f"zoom must be a positive finite number, not {zoom!r}")
    z = min(float(zoom), MAX_SIDE / max(cw, ch)) if zoom else 320 / cw
    pad = 4
    # The crop is scaled evenly (one factor for both axes) and centred in its cell; a cell is at least
    # 48 x 24 px so that the label fits, and the rest of a larger cell stays dark (letterbox).
    cell_w, cell_h = max(48.0, cw * z), max(24.0, ch * z)
    fit = min(1.0, (MAX_SIDE - pad) / (cols * (cell_w + pad)), (MAX_SIDE - pad) / (rows * (cell_h + LABEL_H + pad)))
    if max_pixels and max_pixels > 0:
        total = (cols * (cell_w + pad)) * (rows * (cell_h + LABEL_H + pad))
        fit = min(fit, (max_pixels / total) ** 0.5)
    z *= min(1.0, fit)
    iw, ih = max(1, int(cw * z)), max(1, int(ch * z))        # the picture inside the cell
    tw, th = max(48, iw), max(24, ih)                        # the cell
    ox, oy = (tw - iw) // 2, (th - ih) // 2
    sheet = np.full((rows * (th + LABEL_H + pad) + pad, cols * (tw + pad) + pad, 3), 16, np.uint8)
    colors = {"event": (0, 0, 255), "keyframe": (0, 220, 255), "both": (255, 0, 255)}
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        x, y = pad + c * (tw + pad), pad + r * (th + LABEL_H + pad)
        sheet[y:y + LABEL_H, x:x + tw] = label_bar(tw, t["label"])
        sheet[y + LABEL_H + oy:y + LABEL_H + oy + ih, x + ox:x + ox + iw] = _scale(t["img"], iw, ih)
        if t.get("border"):
            cv2.rectangle(sheet, (x - 2, y - 2), (x + tw + 1, y + LABEL_H + th + 1), colors[t["border"]], 2)
    return sheet


def preview(frame: np.ndarray, label: str, region_px: tuple[int, int, int, int] | None) -> np.ndarray:
    """Whole frame with the region outlined and a header line."""
    img = frame.copy()
    if region_px:
        x, y, w, h = region_px
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (0, 220, 255), 2)
    s = min(1.0, 1280 / img.shape[1], 1280 / img.shape[0])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return np.vstack([label_bar(img.shape[1], label), img])


def save(path, img: np.ndarray, fast: bool = False) -> list[int]:
    """Write a PNG and return [width, height]: the one place pictures are written. The write is checked:
    a result never names a file that is not there. Encoding in memory and writing the bytes works for
    any path (cv2.imwrite cannot write to a path with non-ASCII characters on Windows, and reports
    nothing when it fails). ``fast`` trades file size for speed (frames that are only kept for a moment)."""
    try:
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1] if fast else [])
    except cv2.error as e:
        raise ClipError(f"could not encode the picture {getattr(path, 'name', path)}: {e}") from e
    if not ok:
        raise ClipError(f"could not encode the picture {getattr(path, 'name', path)}")
    try:
        buf.tofile(str(path))
    except OSError as e:
        raise ClipError(f"could not write the picture to {path}: {e} (disk full, or the folder is gone?)") from e
    return [int(img.shape[1]), int(img.shape[0])]


# --------------------------------------------------------------------------- plots, kymographs, onion skins

PALETTE = [(80, 200, 255), (255, 170, 60), (120, 230, 120), (220, 120, 255), (120, 120, 255), (200, 200, 200)]


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return [lo]
    raw = (hi - lo) / max(1, n)
    mag = 10 ** np.floor(np.log10(raw))
    step = min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * mag - raw)) * mag
    first = np.ceil(lo / step) * step
    return [float(v) for v in np.arange(first, hi + step * 1e-6, step)]


def _fmt(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 100 or float(v).is_integer() else (f"{v:.1f}" if abs(v) >= 1 else f"{v:.2f}")


PLOT_SIZE = (640, 280)


def plot(series: list[dict], markers: list[dict] | None = None, title: str = "", y_label: str = "px") -> np.ndarray:
    """Line plot drawn with OpenCV. series: [{"label", "t" (x values), "v", "dots"?}]; markers: [{"ms", "label"}]
    (vertical lines). Small on purpose: 640x280 is about 240 image tokens."""
    w, h = PLOT_SIZE
    img = np.full((h, w, 3), 20, np.uint8)
    ml, mr, mt, mb = 56, 12, 24, 30
    xs = np.concatenate([np.asarray(s["t"], float) for s in series if len(s["t"])] or [np.array([0.0, 1.0])])
    ys = np.concatenate([np.asarray(s["v"], float)[np.isfinite(np.asarray(s["v"], float))] for s in series] or [np.array([0.0])])
    if len(ys) == 0:
        ys = np.array([0.0, 1.0])
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    if x1 <= x0:
        x1 = x0 + 1
    pad = (y1 - y0) * 0.08 or 1.0
    y0, y1 = y0 - pad, y1 + pad

    def X(v):
        return ml + (np.asarray(v, float) - x0) / (x1 - x0) * (w - ml - mr)

    def Y(v):
        return h - mb - (np.asarray(v, float) - y0) / (y1 - y0) * (h - mt - mb)

    for tv in _nice_ticks(y0, y1, 4):
        y = int(Y(tv))
        cv2.line(img, (ml, y), (w - mr, y), (48, 48, 48), 1)
        cv2.putText(img, _fmt(tv), (4, y + 4), FONT, 0.38, (190, 190, 190), 1, cv2.LINE_AA)
    for tv in _nice_ticks(x0, x1, 6):
        x = int(X(tv))
        cv2.line(img, (x, mt), (x, h - mb), (40, 40, 40), 1)
        cv2.putText(img, _fmt(tv), (x - 12, h - mb + 14), FONT, 0.38, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.rectangle(img, (ml, mt), (w - mr, h - mb), (90, 90, 90), 1)
    for k, m in enumerate(markers or []):
        if np.isfinite(m["ms"]) and x0 <= m["ms"] <= x1:
            x = int(X(m["ms"]))
            cv2.line(img, (x, mt), (x, h - mb), (0, 200, 255), 1)
            cv2.putText(img, str(m.get("label", ""))[:14], (min(x + 3, w - 90), mt + 12 + 11 * (k % 4)), FONT, 0.36,
                        (0, 200, 255), 1, cv2.LINE_AA)
    lx = ml + 6
    for k, s in enumerate(series):
        col = PALETTE[k % len(PALETTE)]
        t = np.asarray(s["t"], float)
        v = np.asarray(s["v"], float)
        ok = np.isfinite(v)
        pts = np.stack([X(t[ok]), Y(v[ok])], 1).astype(np.int32)
        if s.get("dots"):
            for p in pts:
                cv2.circle(img, (int(p[0]), int(p[1])), 2, col, -1, cv2.LINE_AA)
        elif len(pts) > 1:
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
        label = str(s.get("label", ""))
        cv2.putText(img, label, (lx, h - 8), FONT, 0.4, col, 1, cv2.LINE_AA)
        lx += cv2.getTextSize(label, FONT, 0.4, 1)[0][0] + 14
    cv2.putText(img, f"{title}   [{y_label} against ms]"[:100], (6, 15), FONT, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return img


def kymograph(rows: np.ndarray, t_ms: np.ndarray, markers: list[dict] | None = None, title: str = "",
              max_size: tuple[int, int] = (520, 520)) -> tuple[np.ndarray, dict]:
    """Slit-scan picture: ``rows[i]`` is the line sampled on frame i (L x 3, BGR). Time runs downwards on a
    linear scale (each frame fills the rows until the next frame arrives), position along the line runs
    left to right. markers: [{"ms", "label"}] are drawn as horizontal lines."""
    n, L = rows.shape[:2]
    t0, t1 = float(t_ms[0]), float(t_ms[-1])
    span = max(t1 - t0, 1e-6)
    H = int(min(max_size[1], max(200, n * 3)))
    Wd = int(min(max_size[0], L * max(1, -(-300 // L))))       # short lines are enlarged by a whole factor
    tt = t0 + np.arange(H) / max(1, H - 1) * span
    fi = np.clip(np.searchsorted(t_ms, tt + 1e-6, side="right") - 1, 0, n - 1)
    body = cv2.resize(rows[fi], (Wd, H), interpolation=cv2.INTER_AREA if L > Wd else cv2.INTER_NEAREST)
    ml, mt = 58, 22
    img = np.full((H + mt + 4, Wd + ml + 4, 3), 20, np.uint8)
    img[mt:mt + H, ml:ml + Wd] = body
    for tv in _nice_ticks(t0, t1, 6):
        y = mt + int((tv - t0) / span * (H - 1))
        cv2.line(img, (ml - 4, y), (ml, y), (200, 200, 200), 1)
        cv2.putText(img, _fmt(tv), (4, y + 4), FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
    for m in markers or []:
        if t0 <= m["ms"] <= t1:
            y = mt + int((m["ms"] - t0) / span * (H - 1))
            cv2.line(img, (ml, y), (ml + Wd - 1, y), (0, 200, 255), 1)
            cv2.putText(img, str(m.get("label", ""))[:16], (ml + 4, max(mt + 10, y - 3)), FONT, 0.38, (0, 200, 255), 1,
                        cv2.LINE_AA)
    cv2.putText(img, ("ms v  " + (title or "kymograph"))[:max(20, (Wd + ml) // 7)], (4, 14), FONT, 0.38,
                (235, 235, 235), 1, cv2.LINE_AA)
    return img, {"ms_per_row": round(span / max(1, H - 1), 3), "px_per_column": round(L / Wd, 3),
                 "rows": H, "columns": Wd}


def onion(frames: list[np.ndarray], max_side: int = 640) -> np.ndarray:
    """Onion-skin trail: the still background (per-pixel median) with every frame's moving parts laid on
    top, the earliest faintest and the latest solid."""
    if not frames:
        raise ClipError("an onion skin needs at least one frame")
    s0 = min(1.0, max_side / max(frames[0].shape[:2]))
    if s0 < 1:        # shrink first: the composite never holds more than the output's pixels per frame
        frames = [cv2.resize(f, None, fx=s0, fy=s0, interpolation=cv2.INTER_AREA) for f in frames]
    stack = np.stack(frames).astype(np.int16)
    bg = np.median(stack, axis=0).astype(np.int16)
    out = bg.astype(np.float32)
    n = len(frames)
    for k, f in enumerate(stack):
        diff = (np.abs(f - bg).max(axis=2) > 24).astype(np.uint8)
        diff = cv2.dilate(diff, np.ones((3, 3), np.uint8)).astype(bool)
        a = 0.3 + 0.7 * (k / max(1, n - 1))
        out[diff] = (1 - a) * out[diff] + a * f[diff]
    img = np.clip(out, 0, 255).astype(np.uint8)
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    elif max(img.shape[:2]) < 240:                            # a small crop is enlarged so it can be seen
        z = -(-240 // max(img.shape[:2]))
        img = cv2.resize(img, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    return img
