"""Motion measurement: cadence of frame changes, region tracking, derived motion, spring fits, spectra.

Everything here is plain numpy / OpenCV arithmetic on decoded frames and frame timestamps.
"""
from __future__ import annotations

import numpy as np

from .clips import ClipError, IDLE_GAP_MS
from .errors import UsageError


class NoDetail(ValueError):
    """The region has nothing a tracker can hold on to (a flat colour, or a box outside the frame)."""


def cadence(changed: np.ndarray, t: np.ndarray) -> dict | None:
    """Is there a repeating pattern of changed / unchanged frames?

    ``changed[i]`` says whether frame i differs visibly from frame i-1. Only frames inside active
    stretches are used (intervals up to IDLE_GAP_MS). A capture running faster than the app's own
    update rate shows up here: "1 of every 4 frames changes" means the content updates at a quarter
    of the captured rate. Returns None when there is no clear pattern.
    """
    changed = np.asarray(changed, bool)
    t = np.asarray(t, float)
    if len(t) < 24:
        return None
    dt = np.diff(t)
    act = np.concatenate([[False], dt <= IDLE_GAP_MS / 1000])
    # longest run of active frames, so the lags below never straddle an idle gap
    cur_start, runs = None, []
    for i, a in enumerate(act):
        if a and cur_start is None:
            cur_start = i
        if (not a or i == len(act) - 1) and cur_start is not None:
            runs.append((cur_start, i if not a else i + 1))
            cur_start = None
    if not runs:
        return None
    share_all = float(np.mean([changed[a:b].mean() for a, b in runs if b - a >= 8] or [1.0]))
    num = np.zeros(17)
    den = 0.0
    total = 0
    for a, b in runs:
        x = changed[a:b].astype(float)
        if len(x) < 24:
            continue
        x = x - x.mean()
        v = float((x * x).sum())
        if v <= 0:
            continue
        den += v
        total += len(x)
        for lag in range(1, 17):
            num[lag] += float((x[:-lag] * x[lag:]).sum())
    if den <= 0 or total < 24:
        return None
    r = num / den
    lag = int(np.argmax(r[2:]) + 2)
    # a repeating pattern peaks at its period and is low just before it; one long stretch of change
    # followed by stillness is high at every small lag and must not be read as a rhythm
    if r[lag] < 0.45 or r[lag] < r[lag - 1] + 0.2 or not (0.08 <= share_all <= 0.92):
        return None
    step = dt[(dt > 0) & (dt <= IDLE_GAP_MS / 1000)]
    if len(step) == 0:
        return None
    fps = 1.0 / float(np.median(step))
    per = share_all * lag
    return {"period_frames": lag, "changed_frames_per_period": round(per, 2), "strength": round(float(r[lag]), 2),
            "frames_used": int(total), "captured_fps": round(fps, 1), "content_fps": round(fps * share_all, 1),
            "reading": f"about {per:.1f} of every {lag} captured frames change visibly: the content updates at "
                       f"about {fps * share_all:.0f} fps while frames arrive at {fps:.0f} fps. The frames in "
                       "between are real frames from the app (identical or nearly so), not capture duplicates."}


# =========================================================================== tracking
import cv2  # noqa: E402

LOST_SCORE = 0.45        # normalised correlation below this means the track is lost on that frame


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _parabola(res: np.ndarray, x: int, y: int) -> tuple[float, float]:
    """Sub-pixel peak of a correlation surface from the 3x3 neighbourhood of its integer maximum."""
    dx = dy = 0.0
    if 0 < x < res.shape[1] - 1:
        l, c, r = float(res[y, x - 1]), float(res[y, x]), float(res[y, x + 1])
        den = l - 2 * c + r
        if den < 0:
            dx = 0.5 * (l - r) / den
    if 0 < y < res.shape[0] - 1:
        u, c, d = float(res[y - 1, x]), float(res[y, x]), float(res[y + 1, x])
        den = u - 2 * c + d
        if den < 0:
            dy = 0.5 * (u - d) / den
    return dx, dy


class Tracker:
    """Follow the content of ``box`` (x, y, w, h in px on the first frame fed in) frame by frame.

    template: normalised cross-correlation against the reference patch inside a search window around
      the predicted position, refined to sub-pixel by ECC image alignment (a parabola through the
      correlation peak is the fallback when ECC does not converge). With ``rotation`` the alignment
      also solves for the patch's in-plane angle.
    flow: DIS dense optical flow between consecutive frames, median over the moving box. It follows
      content that changes shape, but it adds up steps, so it drifts; confidence is the share of flow
      vectors that agree with the median.
    After feeding frames with step(), result() gives arrays index, x, y (centre of the patch, px, frame
    coordinates), angle (degrees, clockwise on screen, 0 on the reference frame), conf (0-1), lost.
    """

    def __init__(self, box: tuple[int, int, int, int], rotation: bool = False, method: str = "template",
                 search_px: int | None = None):
        self.box, self.rotation, self.method = box, rotation, method
        _, _, w, h = box
        self.c_loc = np.array([(w - 1) / 2, (h - 1) / 2])
        self.search = int(search_px or max(24, 0.75 * max(w, h)))
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if method == "flow" else None
        self.crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
        self.tpl = self.prev_gray = None
        self.cx = self.cy = self.vx = self.vy = self.ang = 0.0
        self.idx, self.xs, self.ys, self.angs, self.conf = [], [], [], [], []

    def _put(self, i, score):
        self.idx.append(i), self.xs.append(self.cx), self.ys.append(self.cy)
        self.angs.append(self.ang), self.conf.append(float(score))

    def step(self, i: int, img: np.ndarray, gray: np.ndarray | None = None) -> None:
        g = to_gray(img) if gray is None else gray
        H, W = g.shape
        x0, y0, w, h = self.box
        c_loc = self.c_loc
        if self.tpl is None:
            tpl = g[y0:y0 + h, x0:x0 + w].copy()
            if tpl.shape != (h, w) or float(tpl.std()) < 1.0:
                raise NoDetail("the region has no detail to follow on the reference frame (contrast "
                                 f"{float(tpl.std()) if tpl.size else 0:.1f} of 255); choose a region that "
                                 "contains the moving thing's edges or texture")
            self.tpl = tpl
            self.cx, self.cy = x0 + c_loc[0], y0 + c_loc[1]
            self._put(i, 1.0)
            self.prev_gray = g
            return
        if self.method == "flow":
            m = 16
            bx0, by0 = int(max(0, self.cx - c_loc[0] - m)), int(max(0, self.cy - c_loc[1] - m))
            bx1, by1 = int(min(W, self.cx + c_loc[0] + m + 1)), int(min(H, self.cy + c_loc[1] + m + 1))
            a8 = cv2.convertScaleAbs(self.prev_gray[by0:by1, bx0:bx1])
            b8 = cv2.convertScaleAbs(g[by0:by1, bx0:bx1])
            score = 0.0
            if a8.shape[0] > 16 and a8.shape[1] > 16:
                fl = self.dis.calc(a8, b8, None)
                ix0, iy0 = int(self.cx - c_loc[0] - bx0), int(self.cy - c_loc[1] - by0)
                inner = fl[max(0, iy0):iy0 + h, max(0, ix0):ix0 + w].reshape(-1, 2)
                if len(inner):
                    med = np.median(inner, axis=0)
                    score = float((np.abs(inner - med).max(axis=1) < 1.0).mean())
                    self.cx, self.cy = self.cx + float(med[0]), self.cy + float(med[1])
            self._put(i, score)
            self.prev_gray = g
            return
        if self.rotation:
            self._step_rotating(i, g)
            self.prev_gray = g
            return
        t_use = self.tpl
        px, py = self.cx + self.vx, self.cy + self.vy          # predicted centre
        score, loc = -1.0, None
        # near the prediction first, then three times as far. Never the whole frame: a look-alike elsewhere
        # (the next toggle in a list) would capture the track. A wider match must be clearly better.
        for rad in (self.search, 3 * self.search):
            sx0, sy0 = int(max(0, px - c_loc[0] - rad)), int(max(0, py - c_loc[1] - rad))
            sx1, sy1 = int(min(W, px + c_loc[0] + rad + 1)), int(min(H, py + c_loc[1] + rad + 1))
            win = g[sy0:sy1, sx0:sx1]
            if win.shape[0] < h or win.shape[1] < w:
                continue
            res = cv2.matchTemplate(win, t_use, cv2.TM_CCOEFF_NORMED)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, sc_r, _, mx = cv2.minMaxLoc(res)
            if loc is None or sc_r > score + 0.2:
                dx, dy = _parabola(res, mx[0], mx[1])
                score, loc = sc_r, (sx0 + mx[0], sy0 + mx[1], dx, dy)
            if score >= LOST_SCORE + 0.15:
                break
        if loc is None or score < LOST_SCORE:
            self.vx = self.vy = 0.0
            self._put(i, max(0.0, float(score)))
            return
        ix, iy, dx, dy = loc
        nx, ny, sc = ix + dx + c_loc[0], iy + dy + c_loc[1], float(score)
        m = 6                                                   # refine on a slightly larger patch
        qx0, qy0 = max(0, ix - m), max(0, iy - m)
        patch = g[qy0:min(H, iy + h + m), qx0:min(W, ix + w + m)]
        try:
            warp = np.float32([[1, 0, ix - qx0], [0, 1, iy - qy0]])
            cc, warp = cv2.findTransformECC(self.tpl, patch, warp, cv2.MOTION_TRANSLATION, self.crit, None, 3)
            c_in = warp[:, :2] @ c_loc + warp[:, 2]
            ex, ey = qx0 + float(c_in[0]), qy0 + float(c_in[1])
            if abs(ex - nx) < 2.5 and abs(ey - ny) < 2.5:       # ECC agrees with the correlation peak
                nx, ny, sc = ex, ey, max(sc, float(cc))
        except cv2.error:
            pass
        self.vx, self.vy = nx - self.cx, ny - self.cy
        self.cx, self.cy = nx, ny
        self._put(i, sc)
        self.prev_gray = g

    def _step_rotating(self, i: int, g: np.ndarray) -> None:
        """Position and angle. The frame is first turned back by the angle found so far (an upright view
        around the predicted centre), so the alignment only ever has to find a small extra turn; OpenCV's
        ECC cannot follow a rotation past 90 degrees by itself."""
        _, _, w, h = self.box
        c_loc = self.c_loc
        px, py = self.cx + self.vx, self.cy + self.vy
        score, best = -1.0, None
        for rad in (self.search, 3 * self.search):
            S = int(max(w, h) + 2 * rad)
            cS = (S - 1) / 2
            th = np.deg2rad(self.ang)
            rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            A = np.hstack([rot, (np.array([px, py]) - rot @ np.array([cS, cS]))[:, None]]).astype(np.float32)
            view = cv2.warpAffine(g, A, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
            res = np.nan_to_num(cv2.matchTemplate(view, self.tpl, cv2.TM_CCOEFF_NORMED), nan=-1.0)
            _, sc_r, _, mx = cv2.minMaxLoc(res)
            if best is None or sc_r > score + 0.2:
                score, best = sc_r, (view, mx, rot, cS, _parabola(res, mx[0], mx[1]))
            if score >= LOST_SCORE + 0.15:
                break
        if best is None or score < LOST_SCORE:
            self.vx = self.vy = 0.0
            self._put(i, max(0.0, float(score)))
            return
        view, (ux, uy), rot, cS, (dx, dy) = best
        uc = np.array([ux + dx + c_loc[0], uy + dy + c_loc[1]])        # template centre in the upright view
        dang, sc = 0.0, float(score)
        m = 6
        qx0, qy0 = max(0, ux - m), max(0, uy - m)
        patch = view[qy0:uy + h + m, qx0:ux + w + m]
        try:
            warp = np.float32([[1, 0, ux - qx0], [0, 1, uy - qy0]])
            cc, warp = cv2.findTransformECC(self.tpl, patch, warp, cv2.MOTION_EUCLIDEAN, self.crit, None, 3)
            ec = warp[:, :2] @ c_loc + warp[:, 2] + np.array([qx0, qy0])
            if np.abs(ec - uc).max() < 2.5:
                uc, sc = ec, max(sc, float(cc))
                dang = float(np.rad2deg(np.arctan2(warp[1, 0], warp[0, 0])))
        except cv2.error:
            pass
        n = rot @ (uc - np.array([cS, cS])) + np.array([px, py])
        self.vx, self.vy = float(n[0]) - self.cx, float(n[1]) - self.cy
        self.cx, self.cy, self.ang = float(n[0]), float(n[1]), self.ang + dang
        self._put(i, sc)

    def result(self) -> dict:
        conf = np.array(self.conf)
        return {"index": np.array(self.idx, int), "x": np.array(self.xs), "y": np.array(self.ys),
                "angle": np.array(self.angs), "conf": conf, "lost": conf < LOST_SCORE}


class Pan:
    """Whole-picture shift between consecutive frames (camera pan or shake).

    Background corner features are followed with Lucas-Kanade and the median step is taken; the tracked
    subject's box is left out so that it cannot pull the estimate. result() gives cumulative x, y (px:
    how far the picture has moved since the first frame) and the response (share of features that agree
    with the median to half a pixel).
    """

    def __init__(self, mask_box: tuple[int, int, int, int] | None = None, follow: "Tracker | None" = None):
        self.mask_box, self.follow = mask_box, follow          # follow: mask moves with that tracker
        self.prev_box = None
        self.xs, self.ys, self.resp, self.idx = [], [], [], []
        self.prev = None
        self.wins: dict = {}
        self.scale = 1.0

    def _box(self):
        if self.follow is not None and self.follow.tpl is not None:
            _, _, w, h = self.follow.box
            m = 0.35 * max(w, h) + 4              # generous: a turning or blurred subject spills over its box
            return (int(self.follow.cx - w / 2 - m), int(self.follow.cy - h / 2 - m), int(w + 2 * m), int(h + 2 * m))
        return self.mask_box

    def step(self, i: int, img: np.ndarray, gray: np.ndarray | None = None) -> None:
        raw = to_gray(img) if gray is None else gray
        if raw.shape[1] > 640:
            self.scale = 640 / raw.shape[1]
            raw = cv2.resize(raw, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        box = self._box()
        self.idx.append(i)
        H, W = raw.shape
        if self.prev is None:
            self.xs.append(0.0), self.ys.append(0.0), self.resp.append(1.0)
        else:
            # corner features outside the subject (where it is now and where it was) are followed from
            # the previous frame to this one with pyramidal Lucas-Kanade; the median step is the picture's
            # shift. With too few features the whole frame is phase-correlated instead.
            mask = np.full((H, W), 255, np.uint8)
            for bx in (box, self.prev_box):
                if bx is not None:
                    x, y, w, h = [int(round(v * self.scale)) for v in bx]
                    mask[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 0
            a8, b8 = cv2.convertScaleAbs(self.prev), cv2.convertScaleAbs(raw)
            pts = cv2.goodFeaturesToTrack(a8, 300, 0.01, 6, mask=mask)
            dx = dy = 0.0
            rr = 0.0
            if pts is not None and len(pts) >= 12:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(a8, b8, pts, None, winSize=(21, 21), maxLevel=3)
                d = (nxt - pts).reshape(-1, 2)[st.ravel() == 1]
                if len(d) >= 8:
                    med = np.median(d, axis=0)
                    dx, dy = float(med[0]), float(med[1])
                    rr = float((np.abs(d - med).max(axis=1) < 0.5).mean())
            if rr == 0.0:
                if (W, H) not in self.wins:
                    self.wins[(W, H)] = cv2.createHanningWindow((W, H), cv2.CV_32F)
                (dx, dy), rr = cv2.phaseCorrelate(self.prev, raw, self.wins[(W, H)])
            self.xs.append(self.xs[-1] + dx / self.scale), self.ys.append(self.ys[-1] + dy / self.scale)
            self.resp.append(float(rr))
        self.prev, self.prev_box = raw, box

    def result(self) -> dict:
        return {"index": np.array(self.idx, int), "x": np.array(self.xs), "y": np.array(self.ys),
                "response": np.array(self.resp)}


# =========================================================================== derived motion

def _poly_derivs(t: np.ndarray, x: np.ndarray, half: int, order: int, deriv: int) -> np.ndarray:
    """deriv-th derivative from a local polynomial fit over 2*half+1 samples (works on uneven time steps)."""
    n = len(t)
    out = np.zeros(n)
    fact = [1, 1, 2, 6][deriv]
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        if b - a <= order:
            a, b = max(0, min(a, n - order - 1)), min(n, max(b, order + 1))
        if b - a <= deriv:
            continue
        tt = t[a:b] - t[i]
        c = np.polyfit(tt, x[a:b], min(order, b - a - 1))
        k = len(c) - 1 - deriv
        out[i] = c[k] * fact if k >= 0 else 0.0
    return out


def derivatives(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict:
    """Velocity (px/s), acceleration (px/s^2) and jerk (px/s^3) along x and y, plus speed.

    Local polynomial fits: 5 samples / quadratic for velocity, 7 / cubic for acceleration,
    9 / quartic for jerk. Higher derivatives amplify tracking noise; treat jerk as indicative.
    """
    out = {}
    for name, v in (("x", x), ("y", y)):
        out["v" + name] = _poly_derivs(t, v, 2, 2, 1)
        out["a" + name] = _poly_derivs(t, v, 3, 3, 2)
        out["j" + name] = _poly_derivs(t, v, 4, 4, 3)
    out["speed"] = np.hypot(out["vx"], out["vy"])
    out["accel"] = np.hypot(out["ax"], out["ay"])
    out["jerk"] = np.hypot(out["jx"], out["jy"])
    return out


def principal_axis(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed position along the direction of greatest travel, and that unit direction."""
    p = np.stack([x - x[0], y - y[0]], 1)
    if len(p) < 2 or not np.isfinite(p).all() or float(np.abs(p).max()) < 1e-9:
        return np.zeros(len(x)), np.array([1.0, 0.0])
    q = p - p.mean(0)
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    u = vt[0]
    end = p[-max(1, len(p) // 10):].mean(0)
    if float(end @ u) < 0 or (abs(float(end @ u)) < 1e-6 and u[np.argmax(np.abs(u))] < 0):
        u = -u
    return p @ u, u


# =========================================================================== damped oscillator fit

def _osc_basis(tau: np.ndarray, w0: float, zeta: float) -> np.ndarray:
    """Columns [1, c(tau), s(tau)]: every free response of a damped oscillator is a mix of them."""
    if zeta < 0.999:
        wd = w0 * np.sqrt(1 - zeta * zeta)
        e = np.exp(-zeta * w0 * tau)
        return np.stack([np.ones_like(tau), e * np.cos(wd * tau), e * np.sin(wd * tau)], 1)
    if zeta <= 1.001:
        e = np.exp(-w0 * tau)
        return np.stack([np.ones_like(tau), e, tau * w0 * e], 1)
    k = np.sqrt(zeta * zeta - 1)
    return np.stack([np.ones_like(tau), np.exp(-(zeta - k) * w0 * tau), np.exp(-(zeta + k) * w0 * tau)], 1)


def _osc_cost(tau, s, w0, zeta):
    A = _osc_basis(tau, w0, zeta)
    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    r = A @ coef - s
    return float(r @ r), coef


def fit_spring(t: np.ndarray, s: np.ndarray, tolerance: float = 0.02) -> dict:
    """Fit a damped oscillator to a position curve s(t) (px along the travel direction, t in seconds).

    Model, from the onset on:  s = target + exp(-zeta*w0*tau) * (A cos(wd tau) + B sin(wd tau)),
    wd = w0*sqrt(1 - zeta^2)  (the matching exponentials when zeta >= 1). It covers a step response and
    a retarget in mid-flight alike. target, A and B are solved linearly for each (w0, zeta); the pair
    is found by a coarse grid and three rounds of zooming, and the onset is tried one sample either side.
    ``tolerance`` is the settling band as a share of the travel (0.02 = 2%).
    """
    t = np.asarray(t, float)
    s = np.asarray(s, float)
    n = len(t)
    out = {"applicable": False}
    if n < 12:
        return {**out, "reason": f"only {n} samples; a fit needs at least 12"}
    start = float(np.median(s[:3]))
    span = float(s.max() - s.min())
    if span < 0.5:
        return {**out, "reason": f"the region moved only {span:.2f} px; nothing to fit"}
    moving = np.flatnonzero(np.abs(s - start) > max(0.25, 0.02 * span))
    if len(moving) == 0:
        return {**out, "reason": "no movement away from the starting position"}
    onset = max(0, int(moving[0]) - 1)
    steps = np.diff(t)
    steps = steps[steps > 0]              # frames that share a timestamp carry no time step
    if len(steps) == 0:
        return {**out, "reason": "every frame has the same timestamp; nothing to fit"}
    dt = float(np.median(steps))
    dur = float(t[-1] - t[onset])
    late = "the motion starts at the very end of the window; widen post_ms"
    if dur <= 4 * dt:
        return {**out, "reason": late}
    best = None
    for o in (onset - 1, onset, onset + 1):
        if o < 0 or o > n - 8:
            continue
        tau = t[o:] - t[o]
        ss = s[o:]
        f_lo, f_hi = max(0.15, 0.25 / dur), min(60.0, 0.4 / dt)
        fs = np.geomspace(f_lo, f_hi, 56)
        zs = np.concatenate([np.linspace(0.02, 1.0, 34), [1.15, 1.4, 1.8, 2.5]])
        for _round in range(4):
            cand = None
            for f in fs:
                for z in zs:
                    c, coef = _osc_cost(tau, ss, 2 * np.pi * f, z)
                    if cand is None or c < cand[0]:
                        cand = (c, f, z, coef)
            c, f, z, coef = cand
            fr = (fs[1] / fs[0]) if len(fs) > 1 else 1.1
            fs = np.geomspace(f / fr, f * fr, 15)
            zw = max(0.004, (zs[1] - zs[0]))
            zs = np.clip(np.linspace(z - zw, z + zw, 15), 0.005, 3.0)
        if best is None or c < best[0]:
            best = (c, f, z, coef, o)
    if best is None:                      # fewer than 8 samples after every candidate onset
        return {**out, "reason": late}
    c, f, z, coef, o = best
    tau = t[o:] - t[o]
    model = _osc_basis(tau, 2 * np.pi * f, z) @ coef
    resid = model - s[o:]
    rms = float(np.sqrt(np.mean(resid ** 2)))
    target = float(coef[0])
    travel_fit = target - start
    amp = abs(travel_fit) if abs(travel_fit) > 0.25 * span else span      # a ring-down has no net travel
    tol_px = max(0.25, tolerance * amp)
    d = (s[o:] - target) * (np.sign(travel_fit) if abs(travel_fit) > 1e-9 else 1.0)   # > 0 = past the target
    # extrema of the measured curve outside the settling band, after it first reaches the target
    reached = np.flatnonzero(d >= -tol_px)
    extrema = []
    if len(reached):
        a = int(reached[0])
        sign, peak, peak_i = 0, 0.0, a
        for j in range(a, len(d)):
            sg = 1 if d[j] > tol_px else (-1 if d[j] < -tol_px else 0)
            if sg != 0 and sg == sign:
                if abs(d[j]) > abs(peak):
                    peak, peak_i = d[j], j
            elif sg != 0:
                if sign != 0:
                    extrema.append((peak_i, peak))
                sign, peak, peak_i = sg, d[j], j
        if sign != 0:
            extrema.append((peak_i, peak))
    outside = np.flatnonzero(np.abs(d) > tol_px)
    settle = float(t[o + min(int(outside[-1]) + 1, len(d) - 1)] - t[o]) if len(outside) else 0.0
    settled_in_window = bool(len(outside) == 0 or outside[-1] < len(d) - 1)
    over = max([p for _, p in extrema if p > 0], default=0.0)
    under = max([-p for _, p in extrema if p < 0], default=0.0)
    quality = "good" if rms <= max(0.35, 0.03 * amp) else ("fair" if rms <= max(0.8, 0.08 * amp) else "poor")
    theory = float(np.exp(-z * np.pi / np.sqrt(1 - z * z)) * 100) if z < 1 else 0.0
    return {
        "applicable": True, "model": "damped oscillator, free response from the onset",
        "natural_frequency_hz": round(float(f), 3),
        "damped_frequency_hz": round(float(f * np.sqrt(1 - z * z)), 3) if z < 0.95 else None,
        "damping_ratio": round(float(z), 3),
        "regime": "under-damped" if z < 0.98 else ("critically damped" if z <= 1.05 else "over-damped"),
        "onset_index": int(o), "start_px": round(start, 2), "target_px": round(target, 2),
        "travel_px": round(float(travel_fit), 2),
        "overshoot_px": round(float(over), 2),
        "overshoot_pct": round(float(over / amp * 100), 1),
        "overshoot_pct_of_ideal_step": round(theory, 1),
        "undershoot_px": round(float(under), 2),
        "overshoots": int(sum(1 for _, p in extrema if p > 0)),
        "extrema_outside_band": int(len(extrema)),
        "extrema": [{"index": int(o + i), "offset_px": round(float(p), 2)} for i, p in extrema[:8]],
        "settle_time_ms": round(settle * 1000, 1), "settled_inside_window": settled_in_window,
        "settle_tolerance": {"share_of_travel": tolerance, "px": round(float(tol_px), 2)},
        "residual_rms_px": round(rms, 3), "residual_max_px": round(float(np.abs(resid).max()), 3),
        "fit_quality": quality,
        "note": "overshoot_pct is measured on the curve; overshoot_pct_of_ideal_step is what a step from "
                "rest would show for this damping ratio. They differ when the motion began with a velocity.",
        "_model": model, "_onset": int(o),
    }


# =========================================================================== step evenness

def step_evenness(t: np.ndarray, s: np.ndarray, min_step_px: float = 0.3) -> dict:
    """How even are the steps between displayed frames while the region moves?

    A constant frame rate with uneven steps (a frame repeated, then a double step) reads as microstutter.
    Each step is compared with the median of its neighbours (4 either side), so a smooth acceleration is
    not counted as uneven. cv_local is the spread of those ratios; cv_steps is the plain coefficient of
    variation of the step sizes; cv_intervals is the same for the frame intervals.
    """
    d = np.abs(np.diff(s))
    dt = np.diff(t)
    if len(d) < 8:
        return {"applicable": False, "reason": "fewer than 9 frames"}
    local = np.array([np.median(d[max(0, i - 4):i + 5]) for i in range(len(d))])
    moving = local >= min_step_px
    if moving.sum() < 8:
        return {"applicable": False, "reason": f"the region moves less than {min_step_px} px per frame; "
                                                "nothing to measure"}
    a, b = int(np.flatnonzero(moving)[0]), int(np.flatnonzero(moving)[-1]) + 1
    dm, lm, dtm = d[a:b], np.maximum(local[a:b], 1e-9), dt[a:b]
    ratio = dm / lm
    order = np.argsort(-np.abs(ratio - 1))
    worst = [{"step_index": int(a + k), "step_px": round(float(dm[k]), 2), "expected_px": round(float(lm[k]), 2),
              "ratio": round(float(ratio[k]), 2), "interval_ms": round(float(dtm[k]) * 1000, 2)}
             for k in order[:6] if abs(ratio[k] - 1) > 0.25]
    zero = ratio < 0.2
    cad = None
    if 0.05 < zero.mean() < 0.6 and len(zero) >= 16:
        x = zero.astype(float) - zero.mean()
        r = [float((x[:-k] * x[k:]).sum() / max((x * x).sum(), 1e-12)) for k in range(2, 13)]
        k = int(np.argmax(r)) + 2
        if r[k - 2] > 0.45:
            cad = k
    cv_local = float(np.std(ratio))
    return {
        "applicable": True, "steps": int(len(dm)), "first_step_index": a,
        "mean_step_px": round(float(dm.mean()), 3),
        "cv_steps": round(float(dm.std() / max(dm.mean(), 1e-9)), 3),
        "cv_local": round(cv_local, 3),
        "cv_intervals": round(float(dtm.std() / max(dtm.mean(), 1e-9)), 3),
        "stalled_steps": int(zero.sum()), "stalled_share": round(float(zero.mean()), 3),
        "double_steps": int((ratio > 1.6).sum()),
        "stall_period_frames": cad,
        "worst": worst,
        "verdict": ("even" if cv_local < 0.12 else "slightly uneven" if cv_local < 0.25 else "uneven"),
        "note": "meant for travel at a steady or smoothly changing speed (a scroll, a pan, a ride). Where the "
                "motion turns round or comes to rest the steps shrink to nothing and read as uneven; compare "
                "cv_intervals to see whether the frame times themselves were uneven.",
        "reading": (f"a step stalls about every {cad} frames while the frame intervals stay even: the content "
                    "is repeated and then catches up (microstutter)" if cad and float(dtm.std() / dtm.mean()) < 0.2
                    else None),
    }


# =========================================================================== spectra

def _uniform(t: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    steps = np.diff(t)
    steps = steps[steps > 0]              # frames that share a timestamp carry no time step
    if len(steps) == 0 or (t[-1] - t[0]) / float(np.median(steps)) > 4e6:
        raise ZeroDivisionError("no usable time step")
    dt = float(np.median(steps))
    tu = np.arange(t[0], t[-1] + dt / 2, dt)
    return tu, np.interp(tu, t, v), dt


def spectrum(t: np.ndarray, v: np.ndarray, detrend_s: float = 0.5, max_peaks: int = 4,
             min_amp: float = 0.15, unit: str = "px") -> dict:
    """Dominant oscillations in v(t): frequency, amplitude, and how sustained each one is.

    The slow part of the motion (a moving average over ``detrend_s`` seconds) is removed first, then a
    Hann-windowed spectrum is taken. For each peak the signal is also cut into four pieces and the
    amplitude at that frequency is measured in each: ``sustained`` is the smallest piece amplitude over
    the largest (1 = constant for the whole window, near 0 = a burst that died away). A narrow peak that
    is sustained is reported as hunting / wobble.
    """
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    if len(t) < 32:
        return {"applicable": False, "reason": "fewer than 32 samples"}
    if not (np.isfinite(detrend_s) and detrend_s > 0):
        raise UsageError(f"spectrum.detrend_s must be a positive number, not {detrend_s!r}")
    try:
        tu, vu, dt = _uniform(t, v)
    except ZeroDivisionError:
        return {"applicable": False, "reason": "the frames' timestamps do not advance; no spectrum can be taken"}
    n = len(vu)
    k = int(max(3, min(n // 2, round(detrend_s / dt)))) | 1
    pad = np.pad(vu, k // 2, mode="edge")
    trend = np.convolve(pad, np.ones(k) / k, mode="valid")
    x = vu - trend
    win = np.hanning(n)
    nfft = int(2 ** np.ceil(np.log2(n * 4)))
    spec = np.abs(np.fft.rfft(x * win, nfft)) * 2 / win.sum()         # amplitude of a sinusoid at each bin
    freqs = np.fft.rfftfreq(nfft, dt)
    f_min = max(1.5 / (n * dt), 1.0 / max(detrend_s, 1e-6) * 0.5)
    ok = freqs >= f_min
    peaks = []
    sp = spec.copy()
    sp[~ok] = 0
    for _ in range(max_peaks):
        j = int(np.argmax(sp))
        a = float(sp[j])
        if a < min_amp:
            break
        f = float(freqs[j])
        half = a / np.sqrt(2)                                           # -3 dB width
        lo = j
        while lo > 0 and spec[lo] > half:
            lo -= 1
        hi = j
        while hi < len(spec) - 1 and spec[hi] > half:
            hi += 1
        bw = float(freqs[hi] - freqs[lo])
        seg = []
        for q in range(4):
            a0, b0 = q * n // 4, (q + 1) * n // 4
            if b0 - a0 < 8:
                continue
            tt = tu[a0:b0] - tu[a0]
            w = np.hanning(b0 - a0)
            ref = np.exp(-2j * np.pi * f * tt)
            seg.append(float(np.abs((x[a0:b0] * w * ref).sum()) * 2 / w.sum()))
        cycles = f * n * dt
        sustained = float(min(seg) / max(max(seg), 1e-12)) if len(seg) == 4 and cycles >= 8 else None
        resolution = 2.0 / (n * dt)                                    # main-lobe width of the window
        narrow = bw <= 1.6 * resolution
        # undo what removing the moving average did to this frequency's amplitude
        hk = np.sin(np.pi * f * k * dt) / (k * np.sin(np.pi * f * dt)) if f * dt % 1 else 1.0
        gain = abs(1 - hk)
        if gain > 0.3:
            a, seg = a / gain, [v_ / gain for v_ in seg]
        peaks.append({"frequency_hz": round(f, 2), "amplitude": round(a, 3), "unit": unit,
                      "bandwidth_hz": round(bw, 2), "cycles_in_window": round(float(cycles), 1),
                      "sustained": None if sustained is None else round(sustained, 2),
                      "amplitude_by_quarter": [round(s_, 3) for s_ in seg],
                      "hunting": bool(narrow and sustained is not None and sustained >= 0.5)})
        lobe = 2.5 / (n * dt)                                          # Hann main lobe and first sidelobes
        sp[(freqs >= min(freqs[lo], f - lobe)) & (freqs <= max(freqs[hi], f + lobe))] = 0
    return {"applicable": True, "sample_rate_hz": round(1 / dt, 1), "samples": n,
            "frequency_resolution_hz": round(1.0 / (n * dt), 2), "detrend_s": detrend_s,
            "peaks": peaks, "hunting": any(p["hunting"] for p in peaks),
            "_freqs": freqs, "_spec": spec}


# =========================================================================== app trace against the screen

MAX_LAG_S = 2.0          # the longest shift of the log that compare_trace tries


def compare_trace(t: np.ndarray, x: np.ndarray, y: np.ndarray, conf_ok: np.ndarray,
                  tt: np.ndarray, tx: np.ndarray, ty: np.ndarray, max_lag_s: float = 0.25) -> dict:
    """Compare tracked screen positions (t, x, y) with logged positions (tt, tx, ty) already in screen px
    and on the clip's time base. Reports the residual, and the time shift of the log that fits best
    (positive = the screen shows a state later than the log says)."""
    inside = (t >= tt[0]) & (t <= tt[-1]) & conf_ok
    if inside.sum() < 5:
        return {"applicable": False, "reason": "the trace and the tracked frames overlap on fewer than 5 frames"}

    def resid(lag):
        m = (t - lag >= tt[0]) & (t - lag <= tt[-1]) & conf_ok
        if m.sum() < 5:
            return None, m
        ex = np.interp(t[m] - lag, tt, tx) - x[m]
        ey = np.interp(t[m] - lag, tt, ty) - y[m]
        return np.hypot(ex, ey), m

    r0, m0 = resid(0.0)
    dts = np.diff(t)
    dts = dts[dts > 0]
    step = (float(np.median(dts)) if len(dts) else 1 / 60) / 4
    max_lag_s = float(min(max(max_lag_s, 0.0), MAX_LAG_S))
    step = max(step, max_lag_s / 400)     # at most 800 shifts are tried, however long the lag
    lags = np.arange(-max_lag_s, max_lag_s + step / 2, step)
    best = (float(np.sqrt(np.mean(r0 ** 2))), 0.0)
    moving = float(np.hypot(np.ptp(tx), np.ptp(ty))) > 2.0
    if moving:
        for lag in lags:
            r, _ = resid(float(lag))
            if r is not None:
                c = float(np.sqrt(np.mean(r ** 2)))
                if c < best[0] - 1e-9:
                    best = (c, float(lag))
    rl, ml = resid(best[1])
    ex = np.interp(t[m0], tt, tx) - x[m0]
    ey = np.interp(t[m0], tt, ty) - y[m0]
    worst = int(np.argmax(r0))
    return {
        "applicable": True, "frames_compared": int(m0.sum()),
        "residual_px": {"mean": round(float(r0.mean()), 2), "rms": round(float(np.sqrt(np.mean(r0 ** 2))), 2),
                        "p95": round(float(np.percentile(r0, 95)), 2), "max": round(float(r0.max()), 2)},
        "mean_offset_px": [round(float(-ex.mean()), 2), round(float(-ey.mean()), 2)],
        "best_lag_ms": round(best[1] * 1000, 1) if moving else None,
        "residual_rms_at_best_lag_px": round(best[0], 2),
        "worst_local": worst,
        "_resid": r0, "_mask": m0,
    }
