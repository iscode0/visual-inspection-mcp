"""The same picture seen differently: lightness only, colour-blind simulations, squint, silhouette,
enhanced levels, the pixel zoom with grid and rulers.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import base, colour, compare, geometry


CVD = {      # Machado, Oliveira and Fernandes (2009), severity 1.0, applied to linear RGB
    "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}
_LIN = colour.srgb_to_linear(np.arange(256) / 255.0)


def simulate_cvd_rgb(rgb, kind: str) -> np.ndarray:
    """Colours (RGB 0-255) as seen with a colour-vision deficiency."""
    lin = colour.srgb_to_linear(np.asarray(rgb, np.float64) / 255.0)
    return colour.linear_to_srgb(lin @ np.array(CVD[kind]).T) * 255.0


def view_cvd(img: np.ndarray, kind: str) -> np.ndarray:
    b = colour.bgr(img)
    out = np.empty_like(b)
    m = np.array(CVD[kind]).T
    rows = max(1, base.CHUNK_PX // max(1, b.shape[1]))          # a band at a time: the float copies stay small
    for y in range(0, b.shape[0], rows):
        part = colour.linear_to_srgb(_LIN[b[y:y + rows, :, ::-1]] @ m) * 255.0
        out[y:y + rows] = np.round(part[..., ::-1]).astype(np.uint8)
    return out


def lightness(img: np.ndarray) -> np.ndarray:
    """CIE L* (0-100) of every pixel."""
    b = colour.bgr(img)
    out = np.empty(b.shape[:2], np.float64)
    w = np.array([0.2126729, 0.7151522, 0.0721750])
    rows = max(1, base.CHUNK_PX // max(1, b.shape[1]))
    for r in range(0, b.shape[0], rows):
        y = _LIN[b[r:r + rows, :, ::-1]] @ w
        out[r:r + rows] = np.where(y > 216 / 24389, 116 * np.cbrt(y) - 16, 24389 / 27 * y)
    return out


def view_value(img: np.ndarray) -> tuple[np.ndarray, dict]:
    L = lightness(img)
    g = np.round(L * 2.55).astype(np.uint8)
    stats = {"lightness_min": round(float(L.min()), 1), "lightness_max": round(float(L.max()), 1),
             "lightness_mean": round(float(L.mean()), 1), "lightness_median": round(float(np.median(L)), 1),
             "share_dark_mid_light": [round(float((L < 33.3).mean()), 3),
                                      round(float(((L >= 33.3) & (L < 66.7)).mean()), 3),
                                      round(float((L >= 66.7).mean()), 3)],
             "range": round(float(L.max() - L.min()), 1)}
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), stats


SQUINT_MIN, SQUINT_MAX = 0.1, 8.0


def view_squint(img: np.ndarray, strength: float = 1.0, max_side: int = 320) -> tuple[np.ndarray, dict]:
    """Blurred and small: only the big shapes and the value masses are left."""
    b = colour.bgr(img)
    asked = base._num(strength, "squint_strength", 0, 1e12)
    strength = min(SQUINT_MAX, max(SQUINT_MIN, asked))
    sigma = max(1.0, max(b.shape[:2]) / 50.0 * strength)
    s = min(1.0, max_side / max(b.shape[:2]))
    # made small first, then blurred by the same amount in the small picture's px: the same result as
    # blurring the full picture (the area filter is a blur too), at a cost that does not grow with it
    small = cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else b
    blur = cv2.GaussianBlur(small, (0, 0), max(0.5, sigma * s))
    out = {"blur_sigma_px": round(sigma, 1), "scale": round(s, 3)}
    if strength != asked:
        out["strength_clamped"] = f"squint_strength {asked:g} is outside {SQUINT_MIN:g}-{SQUINT_MAX:g}; {strength:g} was used"
    return blur, out


def view_silhouette(img: np.ndarray, tol: int = 8, bg=None) -> tuple[np.ndarray, dict]:
    mask, info = geometry.subject_mask(img, tol, bg)
    out = np.full((*mask.shape, 3), 255, np.uint8)
    out[mask] = 0
    m8 = mask.astype(np.uint8)
    contours, hier = cv2.findContours(m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    parts = sum(1 for h in (hier[0] if hier is not None else []) if h[3] < 0)
    holes = sum(1 for h in (hier[0] if hier is not None else []) if h[3] >= 0)
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    box = [int(xs[0]), int(ys[0]), int(xs[-1] - xs[0]) + 1, int(ys[-1] - ys[0]) + 1] if len(xs) else None
    return out, {**info, "coverage": round(float(mask.mean()), 4), "box": box, "parts": parts, "holes": holes,
                 "fill_of_box": round(float(mask.sum() / (box[2] * box[3])), 3) if box else None}


def view_enhance(img: np.ndarray, method: str = "levels", low_pct: float = 0.5, high_pct: float = 99.5,
                 gamma: float = 1.0) -> tuple[np.ndarray, dict]:
    """Stretch the levels (or equalise locally) so faint detail shows. The result is not the real picture:
    the real value range is returned next to it."""
    b = colour.bgr(img)
    if method not in ("levels", "clahe"):
        raise base.ImageError('enhance is "levels" or "clahe"')
    gamma = base._num(gamma, "gamma", 0.05, 20)
    low_pct, high_pct = base._num(low_pct, "low_pct", 0, 100), base._num(high_pct, "high_pct", 0, 100)
    if low_pct >= high_pct:
        raise base.ImageError(f"low_pct ({low_pct:g}) must be below high_pct ({high_pct:g})")
    L = lightness(b)
    real = {"real_lightness_range": [round(float(L.min()), 1), round(float(L.max()), 1)],
            "real_rgb_min": [int(v) for v in b.reshape(-1, 3).min(0)[::-1]],
            "real_rgb_max": [int(v) for v in b.reshape(-1, 3).max(0)[::-1]],
            "real_mean": colour.describe_colour(b.reshape(-1, 3).mean(0)[::-1])["hex"]}
    if method == "clahe":
        lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), {"method": "clahe", "mapping": "local histogram equalisation "
                                                      "of lightness (clip 3.0, 8x8 tiles)", **real}
    grey = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    lo, hi = [float(v) for v in np.percentile(grey, [low_pct, high_pct])]
    if hi - lo < 1:
        hi = lo + 1
    x = np.clip((np.arange(256) - lo) / (hi - lo), 0, 1) ** (1.0 / gamma)
    lut = np.round(x * 255).astype(np.uint8)
    return lut[b], {"method": "levels", "mapping": f"input {lo:.0f}..{hi:.0f} of 255 stretched to 0..255"
                    + (f", gamma {gamma:g}" if gamma != 1 else ""), "input_low": lo, "input_high": hi,
                    "gain": round(255 / (hi - lo), 2), **real}


def mirror_symmetry(img: np.ndarray) -> float:
    b = colour.bgr(img)
    return round(compare.ssim(b, b[:, ::-1])["ssim"], 4)


def confusable_pairs(colours: list[dict], min_normal: float = 10.0, max_seen: float = 5.0) -> dict:
    """Pairs of palette colours that are clearly different normally but nearly the same under a
    colour-vision deficiency."""
    rgb = np.array([c["rgb"] for c in colours], np.float64).reshape(-1, 3)
    lab = colour.rgb_to_lab(rgb)
    out = {}
    for kind in CVD:
        sim = colour.rgb_to_lab(simulate_cvd_rgb(rgb, kind))
        pairs = []
        for i in range(len(rgb)):
            for j in range(i + 1, len(rgb)):
                d0 = float(colour.delta_e2000(lab[i], lab[j]))
                d1 = float(colour.delta_e2000(sim[i], sim[j]))
                if d0 >= min_normal and d1 <= max_seen:
                    pairs.append({"a": colours[i]["hex"], "b": colours[j]["hex"], "delta_e_normal": round(d0, 1),
                                  "delta_e_simulated": round(d1, 1)})
        out[kind] = pairs
    return out


def zoom(img: np.ndarray, factor: int, grid: bool = True, rulers: bool = True, origin: tuple[int, int] = (0, 0),
         ) -> tuple[np.ndarray, dict]:
    """Nearest-neighbour enlargement by a whole factor. grid draws a line between source pixels (factor 6
    and up; below that, every 10th pixel). rulers label the source pixel coordinates, counted from origin."""
    b = colour.bgr(img)
    h, w = b.shape[:2]
    f = max(1, int(factor))
    out = cv2.resize(b, (w * f, h * f), interpolation=cv2.INTER_NEAREST)
    every = 0
    if grid:
        every = 1 if f >= 6 else (5 if f >= 3 else 10)
        if f >= 2:
            for x in range(every, w, every):
                strong = (origin[0] + x) % 10 == 0
                out[:, x * f] = (out[:, x * f] * (0.35 if strong else 0.65) + (90 if strong else 45)).astype(np.uint8)
            for y in range(every, h, every):
                strong = (origin[1] + y) % 10 == 0
                out[y * f] = (out[y * f] * (0.35 if strong else 0.65) + (90 if strong else 45)).astype(np.uint8)
    info = {"factor": f, "source_px": [w, h], "grid_every_px": every if (grid and f >= 2) else 0}
    if rulers:
        ml, mt = 34, 16
        canvas = np.full((h * f + mt, w * f + ml, 3), 28, np.uint8)
        canvas[mt:, ml:] = out
        span = max(w, h)
        step = next((s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if s * f >= 34 or s >= span), 1000)
        for x in range((-origin[0]) % step, w, step):
            cv2.line(canvas, (ml + x * f, mt - 5), (ml + x * f, mt - 1), (220, 220, 220), 1)
            cv2.putText(canvas, str(origin[0] + x), (ml + x * f + 2, mt - 5), base.FONT, 0.32, (220, 220, 220), 1, cv2.LINE_AA)
        for y in range((-origin[1]) % step, h, step):
            cv2.line(canvas, (ml - 5, mt + y * f), (ml - 1, mt + y * f), (220, 220, 220), 1)
            cv2.putText(canvas, str(origin[1] + y), (1, mt + y * f + 10), base.FONT, 0.32, (220, 220, 220), 1, cv2.LINE_AA)
        out = canvas
        info.update(ruler_step_px=step, image_offset_px=[ml, mt])
    return out, info
