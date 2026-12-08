"""Colour: sRGB, Lab and OKLab conversions, CIEDE2000, WCAG contrast, the eyedropper and the palette,
and colour keys and shades for lit 3D views.
"""
from __future__ import annotations

import colorsys
import re

import cv2
import numpy as np

from . import base


_M_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])          # D65


def srgb_to_linear(c) -> np.ndarray:
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def rgb_to_lab(rgb) -> np.ndarray:
    """sRGB 0-255 (..., 3) -> CIE L*a*b* (D65)."""
    lin = srgb_to_linear(np.asarray(rgb, np.float64) / 255.0)
    xyz = lin @ _M_XYZ.T / _WHITE
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def rgb_to_oklab(rgb) -> np.ndarray:
    lin = srgb_to_linear(np.asarray(rgb, np.float64) / 255.0)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack([0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
                     1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
                     0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_], -1)


def delta_e2000(lab1, lab2) -> np.ndarray:
    """CIEDE2000 colour difference between L*a*b* arrays (broadcast)."""
    lab1, lab2 = np.asarray(lab1, np.float64), np.asarray(lab2, np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    Cm = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    zero = (C1p * C2p) == 0
    dh = np.where(zero, 0.0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh) / 2)
    Lm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hm = np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2))
    hm = np.where(zero, hs, hm)
    T = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm))
         + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63)))
    dth = 30 * np.exp(-(((hm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    Sc = 1 + 0.045 * Cpm
    Sh = 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def delta_e_rgb(rgb1, rgb2) -> float:
    return float(delta_e2000(rgb_to_lab(rgb1), rgb_to_lab(rgb2)))


def luminance(rgb) -> np.ndarray:
    """WCAG relative luminance of sRGB 0-255."""
    return srgb_to_linear(np.asarray(rgb, np.float64) / 255.0) @ np.array([0.2126, 0.7152, 0.0722])


def contrast_ratio(rgb1, rgb2) -> float:
    a, b = float(luminance(rgb1)), float(luminance(rgb2))
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


_HEX = re.compile(r"#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})")


def parse_colour(c) -> tuple[int, int, int]:
    """'#rrggbb', '#rgb' or [r, g, b] -> (r, g, b)."""
    if isinstance(c, str):
        m = _HEX.fullmatch(c.strip())
        if not m:
            raise base.ImageError(f"colour {c!r} is not #rrggbb or #rgb")
        s = m.group(1)
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    try:
        vals = list(c)
    except TypeError:
        raise base.ImageError(f"colour {c!r} is not #rrggbb or [r, g, b]") from None
    if len(vals) not in (3, 4):
        raise base.ImageError(f"colour {c!r} is not [r, g, b]")
    r, g, b = [int(round(base._num(v, "a colour channel", 0, 255))) for v in vals[:3]]
    return r, g, b


def to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(np.clip(round(float(v)), 0, 255)) for v in rgb)


def describe_colour(rgb) -> dict:
    """hex, rgb, hsl [deg, %, %] and oklch [L 0-1, C, h deg] of one sRGB colour."""
    rgb = [float(v) for v in rgb]
    h, l, s = colorsys.rgb_to_hls(*[v / 255 for v in rgb])
    ok = rgb_to_oklab(rgb)
    C = float(np.hypot(ok[1], ok[2]))
    return {"hex": to_hex(rgb), "rgb": [int(round(v)) for v in rgb],
            "hsl": [round(h * 360, 1), round(s * 100, 1), round(l * 100, 1)],
            "oklch": [round(float(ok[0]), 4), round(C, 4),
                      round(float(np.degrees(np.arctan2(ok[2], ok[1])) % 360), 1) if C > 1e-4 else 0.0]}


def bgr(img: np.ndarray) -> np.ndarray:
    """Drop alpha, widen grey, narrow 16-bit: always 3-channel uint8."""
    if img.dtype != np.uint8:
        img = (img / 257).astype(np.uint8) if img.dtype == np.uint16 else np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim != 3 or img.shape[2] not in (1, 2, 3, 4):
        raise base.ImageError(f"not a picture: an array of shape {img.shape}")
    if img.shape[2] <= 2:                           # grey, or grey with alpha
        return cv2.cvtColor(np.ascontiguousarray(img[..., 0]), cv2.COLOR_GRAY2BGR)
    return img[..., :3] if img.shape[2] == 4 else img


def eyedropper(img: np.ndarray, x: float, y: float, patch: int = 5) -> dict:
    """Mean colour of a patch x patch square centred on pixel (x, y), with how uniform the patch is."""
    h, w = img.shape[:2]
    x, y, r = int(round(x)), int(round(y)), max(0, int(patch) // 2)
    if not (0 <= x < w and 0 <= y < h):
        raise base.ImageError(f"point ({x}, {y}) is outside the {w}x{h} image")
    p = bgr(img)[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3)[:, ::-1].astype(np.float64)
    mean = p.mean(0)
    spread = float(delta_e2000(rgb_to_lab(p), rgb_to_lab(mean)).max())
    out = {"at_px": [x, y], "patch_px": 2 * r + 1, **describe_colour(mean),
           "patch_max_delta_e": round(spread, 2), "uniform": spread < 1.0}
    if not out["uniform"]:
        out["note"] = "the patch is not one flat colour: the mean mixes several; use a smaller patch"
    return out


def _unique_colours(img: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Distinct colours (RGB, most frequent first) and their pixel counts. Very varied images are binned
    to 5 bits a channel first, each bin standing in with its mean colour."""
    px = bgr(img).reshape(-1, 3)
    if mask is not None:
        px = px[mask.reshape(-1)]
    if len(px) == 0:
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    key = (px[:, 2].astype(np.int64) << 16) | (px[:, 1].astype(np.int64) << 8) | px[:, 0]
    uniq, counts = np.unique(key, return_counts=True)
    if len(uniq) > 20000:
        q = ((px[:, 2] >> 3).astype(np.int64) << 10) | ((px[:, 1] >> 3).astype(np.int64) << 5) | (px[:, 0] >> 3)
        uq, inv, counts = np.unique(q, return_inverse=True, return_counts=True)
        rgb = np.stack([np.bincount(inv, px[:, c], len(uq)) / counts for c in (2, 1, 0)], 1)
    else:
        rgb = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], 1).astype(np.float64)
    order = np.argsort(-counts, kind="stable")
    return rgb[order], counts[order]


def palette(img: np.ndarray, max_colours: int = 8, merge_de: float = 4.0, min_share: float = 0.002,
            mask: np.ndarray | None = None) -> dict:
    """Dominant colours and their share of the pixels.

    The most frequent exact colour starts a cluster and takes every colour within ``merge_de`` (CIEDE2000)
    of it; then the most frequent colour left starts the next. A cluster is reported with its seed, so a
    flat colour comes back exactly and antialiasing does not shift it.
    """
    rgb, counts = _unique_colours(img, mask)
    total = int(counts.sum())
    if total == 0:
        return {"colours": [], "distinct_colours": 0, "other_share": 0.0}
    lab = rgb_to_lab(rgb)
    free = np.ones(len(rgb), bool)
    out = []
    while free.any() and len(out) < max_colours:
        i = int(np.argmax(free))                     # counts are sorted, so this is the most frequent left
        near = free & (delta_e2000(lab, lab[i]) <= merge_de)
        share = counts[near].sum() / total
        free &= ~near
        if share < min_share:
            if counts[i] / total < min_share / 20:   # nothing left can reach the minimum
                break
            continue
        out.append({**describe_colour(rgb[i]), "share": round(float(share), 4), "pixels": int(counts[near].sum())})
    out.sort(key=lambda c: -c["share"])
    return {"colours": out, "distinct_colours": int(len(rgb)),
            "other_share": round(max(0.0, 1.0 - sum(c["share"] for c in out)), 4)}


def match_palette(colours: list[dict], targets: dict, tolerance: float = 2.0) -> dict:
    """CIEDE2000 distance of each found colour to its nearest target, and of each target to what was found.

    colours: [{"hex" or "rgb", "share"?, "label"?}]; targets: {name: '#hex' | [r, g, b]}.
    """
    names = list(targets)
    t_rgb = np.array([parse_colour(targets[n]) for n in names], np.float64)
    t_lab = rgb_to_lab(t_rgb)
    found = []
    for c in colours:
        rgb = c["rgb"] if "rgb" in c else parse_colour(c["hex"])
        d = delta_e2000(rgb_to_lab(rgb), t_lab)
        k = int(np.argmin(d))
        row = {"hex": to_hex(rgb), "nearest_target": names[k], "target_hex": to_hex(t_rgb[k]),
               "delta_e": round(float(d[k]), 2), "on_palette": bool(d[k] <= tolerance)}
        for key in ("share", "label", "at_px"):
            if key in c:
                row[key] = c[key]
        found.append(row)
    per_target = []
    for k, n in enumerate(names):
        hits = [f for f in found if f["nearest_target"] == n]
        best = min(hits, key=lambda f: f["delta_e"]) if hits else None
        per_target.append({"target": n, "hex": to_hex(t_rgb[k]),
                           "closest_found": best["hex"] if best else None,
                           "delta_e": best["delta_e"] if best else None,
                           "present": bool(best and best["on_palette"]),
                           "share": round(sum(f.get("share", 0) for f in hits if f["on_palette"]), 4)})
    off = [f for f in found if not f["on_palette"]]
    return {"tolerance_delta_e": tolerance, "colours": found, "targets": per_target,
            "off_palette": [{k: f[k] for k in ("hex", "nearest_target", "delta_e", "share", "label") if k in f}
                            for f in off],
            "off_palette_share": round(sum(f.get("share", 0) for f in off), 4),
            "max_delta_e": max([f["delta_e"] for f in found], default=None)}


def wcag(ratio: float) -> dict:
    return {"aa_normal": ratio >= 4.5, "aa_large": ratio >= 3.0, "aaa_normal": ratio >= 7.0,
            "aaa_large": ratio >= 4.5, "ui_component": ratio >= 3.0}


def text_contrast(img: np.ndarray, fg=None, bg=None) -> dict:
    """WCAG 2 contrast of the text in a crop against its background.

    The background is the most common colour. The text colour is the most common colour among those at
    least 80% as far from the background as the farthest one, which is the solid core of the strokes and
    not their antialiased edges. Give ``fg`` and ``bg`` to skip the detection.
    """
    rgb, counts = _unique_colours(img)
    total = int(counts.sum())
    lab = rgb_to_lab(rgb)
    auto = {}
    if bg is None:
        near = delta_e2000(lab, lab[0]) <= 2.0
        bg_rgb, auto["background_share"] = rgb[0], round(float(counts[near].sum() / total), 4)
    else:
        bg_rgb = np.array(parse_colour(bg), np.float64)
    d = delta_e2000(lab, rgb_to_lab(bg_rgb))
    if fg is None:
        enough = counts >= max(2, int(total * 0.0002))
        cand = enough & (d > 2.0)
        if not cand.any():
            return {"verdict": "no_text_found", "background": describe_colour(bg_rgb),
                    "reason": "the crop is one flat colour within delta E 2; nothing stands out from it"}
        core = cand & (d >= 0.8 * d[cand].max())
        i = int(np.argmax(core))                     # most frequent colour of the core
        fg_rgb = rgb[i]
        fg_px = int(counts[core & (delta_e2000(lab, lab[i]) <= 2.0)].sum())
        ink = int(counts[d > 2.0].sum())
        auto.update(text_share=round(ink / total, 4), solid_core_share_of_text=round(fg_px / max(1, ink), 3))
        if fg_px / max(1, ink) < 0.25:
            auto["note"] = ("under a quarter of the text's pixels reach the full text colour: the strokes are "
                            "thin and mostly antialiased, so the contrast seen is lower than this ratio")
    else:
        fg_rgb = np.array(parse_colour(fg), np.float64)
    ratio = contrast_ratio(fg_rgb, bg_rgb)
    return {"verdict": "measured", "ratio": round(ratio, 2), "wcag": wcag(round(ratio, 2)),
            "text": describe_colour(fg_rgb), "background": describe_colour(bg_rgb), **auto}


def _oklch(rgb) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ok = rgb_to_oklab(rgb)
    return ok[..., 0], np.hypot(ok[..., 1], ok[..., 2]), np.degrees(np.arctan2(ok[..., 2], ok[..., 1])) % 360


def colour_key_mask(img: np.ndarray, key, hue_deg: float = 20.0, chroma: float = 0.5,
                    lightness: float | None = None) -> tuple[np.ndarray, dict]:
    """Pixels near a key colour, matched so that shading does not split a part.

    Light falling on a surface scales its linear RGB, which leaves the OKLCH hue alone and scales chroma
    with lightness. So a pixel matches when its hue is within ``hue_deg`` of the key's, its chroma /
    lightness ratio is within ``chroma`` (a share, 0.5 = half as much to half as much again) of the key's,
    and its lightness is within ``lightness`` (0-1; default 0.35) of the key's. A key without colour
    (grey, white, black) matches pixels without colour, by lightness alone (default 0.12).
    """
    b = bgr(img)
    kr, kg, kb = parse_colour(key)
    kL, kC, kh = [float(v) for v in _oklch(np.array([kr, kg, kb], np.float64))]
    ksat = kC / max(kL, 1e-3)
    px = b.reshape(-1, 3)
    packed = (px[:, 2].astype(np.int64) << 16) | (px[:, 1].astype(np.int64) << 8) | px[:, 0]
    uniq, inv = np.unique(packed, return_inverse=True)
    rgb = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], 1).astype(np.float64)
    L, C, h = _oklch(rgb)
    sat = C / np.maximum(L, 1e-3)
    grey = ksat < 0.04
    if grey:
        tolL = 0.12 if lightness is None else float(lightness)
        match = (sat < 0.05) & (np.abs(L - kL) <= tolL)
    else:
        tolL = 0.35 if lightness is None else float(lightness)
        dh = np.abs((h - kh + 180.0) % 360.0 - 180.0)
        match = ((dh <= hue_deg) & (np.abs(sat - ksat) <= chroma * ksat) & (np.abs(L - kL) <= tolL)
                 & (C >= 0.015))
    mask = match[inv.reshape(-1)].reshape(b.shape[:2])
    return mask, {"by": "colour_key", "key": to_hex((kr, kg, kb)), "key_oklch": [round(kL, 4), round(kC, 4), round(kh, 1)],
                  "matched_on": "lightness (the key has no hue)" if grey else "hue and chroma / lightness",
                  "tolerance": {"hue_deg": hue_deg, "chroma": chroma, "lightness": tolL},
                  "matched_share": round(float(mask.mean()), 4)}


def mask_blobs(mask: np.ndarray, min_size: int = 3, merge_gap: int = 0, img: np.ndarray | None = None,
               max_blobs: int = 200) -> list[dict]:
    """Connected parts of a mask in reading order: box [x, y, w, h], pixel count, centroid (px, of the
    mask's pixels) and, with ``img``, the mean colour. merge_gap joins parts closer than that."""
    m8 = mask.astype(np.uint8)
    grown = cv2.dilate(m8, np.ones((merge_gap + 1,) * 2, np.uint8)) if merge_gap > 0 else m8
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h = [int(v) for v in stats[k, :4]]
        sub = (labels[y:y + h, x:x + w] == k) & mask[y:y + h, x:x + w]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            continue
        bx, by = x + int(xs.min()), y + int(ys.min())
        bw, bh = int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1
        if bw < min_size or bh < min_size:
            continue
        blob = {"box": [bx, by, bw, bh], "pixels": int(len(xs)),
                "centroid": [round(x + float(xs.mean()) + 0.5, 2), round(y + float(ys.mean()) + 0.5, 2)],
                "fill": round(len(xs) / (bw * bh), 3)}
        if img is not None:
            blob["mean_hex"] = to_hex(bgr(img)[y:y + h, x:x + w][sub].mean(0)[::-1])
        out.append(blob)
    out.sort(key=lambda r: (r["box"][1], r["box"][0]))
    if len(out) > max_blobs:
        out = sorted(sorted(out, key=lambda r: -r["pixels"])[:max_blobs], key=lambda r: (r["box"][1], r["box"][0]))
    return out


def region_colour(img: np.ndarray) -> list[int]:
    """One colour for a region that is meant to be one colour: the median of each channel (RGB), which
    edges, small marks and a highlight do not move."""
    return [int(v) for v in np.median(bgr(img).reshape(-1, 3), 0)[::-1]]


def compare_shades(members: list[dict], tolerance: float = 3.0) -> dict:
    """How far colours that are meant to be the same differ from each other (CIEDE2000).

    members: [{"rgb": [r, g, b], ...}]. The reference is the member closest to all the others. Each
    member gets its distance to it, and the distance with lightness left out (hue and chroma only):
    lighting moves lightness most, so a member that is off in hue or chroma is a different colour
    ("second_shade"), and one that is off in lightness only may be the light ("lightness_only").
    """
    rgb = np.array([m["rgb"] for m in members], np.float64).reshape(-1, 3)
    lab = rgb_to_lab(rgb)
    n = len(rgb)
    pair = np.array([[float(delta_e2000(lab[i], lab[j])) for j in range(n)] for i in range(n)])
    ref = int(np.argmin(pair.sum(1)))
    rows, off = [], []
    for i, m in enumerate(members):
        flat = lab[i].copy()
        flat[0] = lab[ref][0]
        de, dc = float(pair[i, ref]), float(delta_e2000(flat, lab[ref]))
        row = {**{k: v for k, v in m.items() if k != "rgb"}, "hex": to_hex(rgb[i]), "delta_e": round(de, 2),
               "delta_e_hue_chroma": round(dc, 2), "lightness_diff": round(float(lab[i][0] - lab[ref][0]), 1)}
        row["verdict"] = "reference" if i == ref else "same" if de <= tolerance else \
            "second_shade" if dc > tolerance else "lightness_only"
        if row["verdict"] in ("second_shade", "lightness_only"):
            off.append(i)
        rows.append(row)
    return {"members": rows, "reference": ref, "max_delta_e": round(float(pair.max()), 2) if n > 1 else 0.0,
            "tolerance_delta_e": tolerance, "match": not off,
            "second_shades": [i for i in off if rows[i]["verdict"] == "second_shade"],
            "lightness_only": [i for i in off if rows[i]["verdict"] == "lightness_only"]}


def near_shades(img: np.ndarray, tolerance: float = 1.0, near: float = 8.0, max_colours: int = 16,
                min_share: float = 0.002) -> dict:
    """Colours of a picture that are nearly, but not quite, the same: likely one intended colour used in
    two shades. Palette colours (kept apart down to ``tolerance``) are grouped when a chain of steps of
    at most ``near`` (CIEDE2000) joins them."""
    pal = palette(img, max_colours, tolerance, min_share)["colours"]
    lab = rgb_to_lab(np.array([c["rgb"] for c in pal], np.float64).reshape(-1, 3))
    parent = list(range(len(pal)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(pal)):
        for j in range(i + 1, len(pal)):
            if float(delta_e2000(lab[i], lab[j])) <= near:
                parent[root(j)] = root(i)
    groups = {}
    for i in range(len(pal)):
        groups.setdefault(root(i), []).append(i)
    out = []
    for g in groups.values():
        if len(g) < 2:
            continue
        res = compare_shades([{"rgb": pal[i]["rgb"], "share": pal[i]["share"]} for i in g], tolerance)
        out.append({"colours": res["members"], "max_delta_e": res["max_delta_e"],
                    "share": round(sum(pal[i]["share"] for i in g), 4)})
    out.sort(key=lambda r: -r["share"])
    return {"groups": out, "colours_looked_at": len(pal), "kept_apart_above_delta_e": tolerance, "near_delta_e": near}
