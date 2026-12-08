"""Two pictures against each other: SSIM, the changed area, the heat map, alignment of a reference
by shift or search, and flicker across a run of frames.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import base, colour


def ssim(a: np.ndarray, b: np.ndarray) -> dict:
    """Structural similarity (Wang et al. 2004: 11x11 Gaussian window, sigma 1.5) on the grey images."""
    ga, gb = cv2.cvtColor(colour.bgr(a), cv2.COLOR_BGR2GRAY), cv2.cvtColor(colour.bgr(b), cv2.COLOR_BGR2GRAY)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    H, W = ga.shape

    def blur(v):
        return cv2.GaussianBlur(v, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    def band(x, y):
        mx, my = blur(x), blur(y)
        sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
        return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))

    rows = max(64, base.CHUNK_PX // max(1, W))
    if H <= rows + 10:
        m = band(ga.astype(np.float64), gb.astype(np.float64)).astype(np.float32)
    else:
        # in bands, each with the 5 rows either side that the 11 px window reaches: the same numbers as the
        # whole picture at once, without float64 copies of all of it
        m = np.empty((H, W), np.float32)
        for r in range(0, H, rows):
            lo, hi = max(0, r - 5), min(H, r + rows + 5)
            part = band(ga[lo:hi].astype(np.float64), gb[lo:hi].astype(np.float64))
            m[r:min(H, r + rows)] = part[r - lo:r - lo + min(H, r + rows) - r]
    core = m[5:-5, 5:-5] if min(m.shape) > 22 else m
    return {"ssim": float(core.mean(dtype=np.float64)), "ssim_min": float(core.min()), "map": m}


def difference(a: np.ndarray, b: np.ndarray, threshold: int = 4, max_regions: int = 12) -> dict:
    """What differs between two images of the same size: how much, and where."""
    a, b = colour.bgr(a), colour.bgr(b)
    if a.shape != b.shape:
        raise base.ImageError(f"sizes differ: {a.shape[1]}x{a.shape[0]} and {b.shape[1]}x{b.shape[0]}")
    d = cv2.absdiff(a, b).max(2)
    mask = d > threshold
    s = ssim(a, b)
    out = {"identical": bool(d.max() == 0), "ssim": round(s["ssim"], 5), "ssim_min_local": round(s["ssim_min"], 4),
           "changed_share": round(float(mask.mean()), 6), "changed_pixels": int(mask.sum()),
           "max_channel_difference": int(d.max()), "mean_channel_difference": round(float(d.mean()), 3),
           "threshold": threshold, "regions": []}
    if mask.any():
        pa, pb = a[mask], b[mask]                     # uint8 rows; the float work goes a block at a time
        total, worst = 0.0, 0.0
        for i in range(0, len(pa), base.CHUNK_PX):
            de = colour.delta_e2000(colour.rgb_to_lab(pa[i:i + base.CHUNK_PX, ::-1]), colour.rgb_to_lab(pb[i:i + base.CHUNK_PX, ::-1]))
            total, worst = total + float(de.sum()), max(worst, float(de.max()))
        del pa, pb
        out["delta_e_of_changed"] = {"mean": round(total / int(mask.sum()), 2), "max": round(worst, 2)}
        grown = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
        regs = []
        for k in range(1, n):
            x, y, w, h = [int(v) for v in stats[k, :4]]
            sub = mask[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == k)
            ys, xs = np.flatnonzero(sub.any(1)), np.flatnonzero(sub.any(0))
            x, y, w, h = x + int(xs[0]), y + int(ys[0]), int(xs[-1] - xs[0]) + 1, int(ys[-1] - ys[0]) + 1
            regs.append({"box": [x, y, w, h], "changed_pixels": int(sub.sum()),
                         "max_difference": int(d[y:y + h, x:x + w].max())})
        regs.sort(key=lambda r: -r["changed_pixels"])
        out["region_count"] = len(regs)
        out["regions"] = regs[:max_regions]
        ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        out["changed_box"] = [int(xs[0]), int(ys[0]), int(xs[-1] - xs[0]) + 1, int(ys[-1] - ys[0]) + 1]
    out["_mask"], out["_diff"] = mask, d
    return out


def heatmap(a: np.ndarray, diff: np.ndarray, regions: list[dict] | None = None) -> np.ndarray:
    """The first image in dim grey with the size of the difference laid on top: blue (small) to red (large)."""
    grey = cv2.cvtColor(cv2.cvtColor(colour.bgr(a), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    base = (grey * 0.35 + 20).astype(np.uint8)
    peak = max(1, int(diff.max()))
    heat = cv2.applyColorMap((diff.astype(np.float32) / peak * 255).astype(np.uint8), cv2.COLORMAP_JET)
    on = diff > 0
    base[on] = heat[on]
    for r in regions or []:
        x, y, w, h = r["box"]
        cv2.rectangle(base, (max(0, x - 3), max(0, y - 3)), (x + w + 2, y + h + 2), (255, 255, 255), 1)
    return base


def estimate_shift(ref: np.ndarray, img: np.ndarray) -> dict:
    """How far the content of ``img`` sits from the same content in ``ref`` (same size): +x is right, +y down.

    Phase correlation gives the shift to a fraction of a pixel; the whole-pixel shift used for overlays is
    the one around it with the smallest mean difference over the overlap.
    """
    a = cv2.cvtColor(colour.bgr(ref), cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(colour.bgr(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if a.shape != b.shape:
        raise base.ImageError(f"sizes differ: {a.shape[1]}x{a.shape[0]} and {b.shape[1]}x{b.shape[0]}")
    if min(a.shape) < 2:                            # phase correlation needs two rows and two columns
        zero = float(np.abs(a - b).mean())
        return {"shift_px": [0, 0], "shift_subpixel": [0.0, 0.0], "response": 0.0, "mean_difference_at_shift": round(zero, 3),
                "mean_difference_unshifted": round(zero, 3), "note": "too small to estimate a shift (under 2 px on a side)"}
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (sx, sy), response = cv2.phaseCorrelate(a, b, win)
    best = None
    for dy in range(int(round(sy)) - 2, int(round(sy)) + 3):
        for dx in range(int(round(sx)) - 2, int(round(sx)) + 3):
            ra, rb = _overlap(a, b, dx, dy)
            if ra.size < 0.2 * a.size:
                continue
            err = float(np.abs(ra - rb).mean())
            if best is None or err < best[0] - 1e-9:
                best = (err, dx, dy)
    zero = float(np.abs(a - b).mean())
    if best is None or zero <= best[0]:            # no shift explains the pictures better than none
        best = (zero, 0, 0)
    return {"shift_px": [best[1], best[2]], "shift_subpixel": [round(float(sx), 2), round(float(sy), 2)],
            "response": round(float(response), 3), "mean_difference_at_shift": round(best[0], 3),
            "mean_difference_unshifted": round(zero, 3)}


def _overlap(a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> tuple[np.ndarray, np.ndarray]:
    """The parts of a and b that show the same content when b's content is shifted by (dx, dy) from a's."""
    h, w = a.shape[:2]
    ax0, ax1 = max(0, -dx), min(w, w - dx)
    ay0, ay1 = max(0, -dy), min(h, h - dy)
    if ax1 <= ax0 or ay1 <= ay0:
        return a[:0, :0], b[:0, :0]
    return a[ay0:ay1, ax0:ax1], b[ay0 + dy:ay1 + dy, ax0 + dx:ax1 + dx]


def locate(ref: np.ndarray, img: np.ndarray) -> dict:
    """Where a smaller reference sits inside a larger image (normalised cross-correlation)."""
    a = cv2.cvtColor(colour.bgr(ref), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(colour.bgr(img), cv2.COLOR_BGR2GRAY)
    if float(a.std()) < 1e-6:
        raise base.ImageError("the reference is one flat colour and cannot be located")
    res = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return {"at_px": [int(x), int(y)], "score": round(float(score), 4)}


def align_reference(ref: np.ndarray, img: np.ndarray, scale: float | None = None, align: str = "auto") -> dict:
    """Bring a reference (mockup) and a capture onto the same pixels.

    Returns {"ref", "img" (same size, same content position), "alignment": {...}}. A reference with the
    capture's aspect but another size is resized to it; a smaller reference of another aspect is searched
    for inside the capture; images of one size are aligned by their shift.
    """
    ref, img = colour.bgr(ref), colour.bgr(img)
    rh, rw = ref.shape[:2]
    ih, iw = img.shape[:2]
    info: dict = {"reference_size": [rw, rh], "image_size": [iw, ih]}
    if scale is None and (rw, rh) != (iw, ih) and abs(rw / rh - iw / ih) < 0.01 * (iw / ih):
        scale = iw / rw
        info["scale_from"] = "same aspect ratio, different size"
    if scale and abs(scale - 1) > 1e-6:
        size = (max(1, round(rw * scale)), max(1, round(rh * scale)))
        if abs(size[0] - iw) <= 1 and abs(size[1] - ih) <= 1:
            size = (iw, ih)
        ref = cv2.resize(ref, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
        rh, rw = ref.shape[:2]
    info["reference_scale"] = round(float(scale or 1.0), 4)
    if (rw, rh) == (iw, ih):
        if align == "none":
            info.update(method="none", shift_px=[0, 0])
            return {"ref": ref, "img": img, "alignment": info}
        s = estimate_shift(ref, img)
        dx, dy = s["shift_px"]
        ra, rb = _overlap(ref, img, dx, dy)
        info.update(method="phase correlation", **s, overlap_px=[int(ra.shape[1]), int(ra.shape[0])],
                    overlap_origin_in_image=[max(0, dx), max(0, dy)])
        return {"ref": np.ascontiguousarray(ra), "img": np.ascontiguousarray(rb), "alignment": info}
    if rw <= iw and rh <= ih:
        loc = locate(ref, img)
        x, y = loc["at_px"]
        info.update(method="template search", reference_found_at_px=[x, y], score=loc["score"], shift_px=[x, y],
                    overlap_px=[rw, rh], overlap_origin_in_image=[x, y])
        if loc["score"] < 0.5:
            info["warning"] = "weak match (score under 0.5): the reference may not be in the image at this scale"
        return {"ref": ref, "img": np.ascontiguousarray(img[y:y + rh, x:x + rw]), "alignment": info}
    raise base.ImageError(f"cannot align a {rw}x{rh} reference with a {iw}x{ih} image: the aspect ratios differ and the "
                     'reference is not smaller; give "scale" (reference pixels to image pixels) or crop one of them')


def overlay(a: np.ndarray, b: np.ndarray, opacity: float = 0.5) -> np.ndarray:
    return cv2.addWeighted(colour.bgr(a), 1 - opacity, colour.bgr(b), opacity, 0)


def flicker(frames: list[np.ndarray], threshold: int = 8, min_flips: int = 2, max_regions: int = 12) -> dict:
    """Pixels that change between frames of a scene in which nothing should move.

    A pixel flickers when it changes (by more than ``threshold`` in any channel) between consecutive
    frames at least ``min_flips`` times and at least one of those changes went back the way an earlier
    one came (a channel that rose then fell, or fell then rose): it went and came back, as two surfaces
    in the same plane do. A pixel that only ever moved one way (0, 100, 200: a fade, something sliding
    past) or changed once is listed apart ("changed_once": something moved or appeared). Returns the
    verdict, the shares, the regions (box, pixels, flips, range) and the per-pixel range for a heat map.
    """
    threshold = int(base._num(threshold, "threshold", 0, 255, clamp=True))
    min_flips = int(base._num(min_flips, "min_flips", 1, 10000, clamp=True))
    fr = [colour.bgr(f) for f in frames]
    if len(fr) < 2:
        raise base.ImageError("flicker needs at least 2 frames")
    if len({f.shape for f in fr}) != 1:
        raise base.ImageError("the frames differ in size")
    lo, hi = fr[0].copy(), fr[0].copy()
    flips = np.zeros(fr[0].shape[:2], np.uint16)
    back = np.zeros(fr[0].shape[:2], bool)           # a change reversed an earlier one
    way = np.zeros(fr[0].shape, np.int8)             # per channel: the direction of its last change
    new = 0
    for a, b in zip(fr, fr[1:]):
        step = b.astype(np.int16) - a
        big = np.abs(step) > threshold
        d = big.any(2)
        new += bool(d.any())
        flips += d
        sign = np.sign(step).astype(np.int8)
        back |= (big & (way == -sign) & (way != 0)).any(2)
        way[big] = sign[big]
        lo, hi = np.minimum(lo, b), np.maximum(hi, b)
    del way
    rng = (hi - lo).max(2)
    changed = flips > 0
    fl = (flips >= min_flips) & back
    regions = []
    if changed.any():
        grown = cv2.dilate(changed.astype(np.uint8), np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
        for k in range(1, n):
            x, y, w, h = [int(v) for v in stats[k, :4]]
            sub = changed[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == k)
            ys, xs = np.nonzero(sub)
            x, y, w, h = x + int(xs.min()), y + int(ys.min()), int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1
            sub = changed[y:y + h, x:x + w]
            f = flips[y:y + h, x:x + w][sub]
            n_fl = int(fl[y:y + h, x:x + w][sub].sum())
            regions.append({"box": [x, y, w, h], "pixels": int(sub.sum()),
                            "kind": "flicker" if n_fl else "changed_once",
                            "flickering_pixels": n_fl, "flips_max": int(f.max()),
                            "flips_median": float(np.median(f)), "range_max": int(rng[y:y + h, x:x + w].max())})
        regions.sort(key=lambda r: (r["kind"] != "flicker", -r["pixels"]))
    out = {"verdict": "flicker" if fl.any() else "changed" if changed.any() else "stable",
           "frames": len(fr), "frames_that_differ_from_the_one_before": new, "threshold": threshold,
           "flicker_share": round(float(fl.mean()), 6), "flicker_pixels": int(fl.sum()),
           "changed_share": round(float(changed.mean()), 6), "region_count": len(regions),
           "regions": regions[:max_regions]}
    if fl.any():
        ys, xs = np.flatnonzero(fl.any(1)), np.flatnonzero(fl.any(0))
        out["flicker_box"] = [int(xs[0]), int(ys[0]), int(xs[-1] - xs[0]) + 1, int(ys[-1] - ys[0]) + 1]
    out["_range"], out["_flips"] = rng, flips
    return out
