"""A feed's clock, mapped onto this tool's wall clock: the one video frames and screenshots are stamped with
(``time.time()``, read beside the capture's own frame clock; see capture.py).

Two kinds of feed clock:

``arrival``  the endpoint stamps each sample when it arrives. Ordering is exact; absolute timing is late by
             the transport's latency, which is not measured. When samples also carry the sender's own time,
             the spread of arrival against it is the jitter, and it is reported.
``sender``   samples carry the sender's own time ``t``. Sync points tie that clock to the wall clock:
               - ``{"sync": {"t", "wall"}}``: the sender read its clock and the local wall clock
                 together (a page's ``performance.now()`` and ``Date.now()``);
               - a ping the endpoint answers: ``{"ping": n, "t": t0}`` -> ``{"pong": n, "wall": w}``, then
                 ``{"pong": n, "t": t1}``: the midpoint (t0 + t1) / 2 was wall time w, within (t1 - t0) / 2;
               - with neither, the lower edge of (arrival - t): the samples that came fastest.
             Offset and drift are fitted (weighted least squares) and the residual reported.
             ``epoch``: the sender's t is the local wall clock already (``Date.now()``, ``time.time()``).

Every mapping states ``error_ms``: how far a mapped time may be from the true one. Results that mix a feed
with a capture report it, and compare_feeds labels a difference that lies inside it.
"""
from __future__ import annotations

import math

import numpy as np

ENVELOPE_LATENCY_S = 0.001     # loopback latency allowed for when the arrival envelope is all there is
MIN_ERROR_S = 0.00005          # no mapping claims better than 0.05 ms
ENVELOPE_BINS = 10


def _ms(v: float | None, nd: int = 3):
    return None if v is None or not math.isfinite(v) else round(v * 1000, nd)


class Mapping:
    """wall = t + offset + drift * (t - t_ref), with its stated error. ``identity`` maps t to itself."""

    def __init__(self, method: str, offset: float = 0.0, drift: float = 0.0, t_ref: float = 0.0,
                 error_s: float | None = None, points: int = 0, residual_rms_s: float | None = None,
                 note: str = "", **extra):
        self.method, self.offset, self.drift, self.t_ref = method, float(offset), float(drift), float(t_ref)
        self.error_s, self.points, self.residual_rms_s, self.note = error_s, points, residual_rms_s, note
        self.extra = extra

    def wall(self, t):
        t = np.asarray(t, float)
        return t + self.offset + self.drift * (t - self.t_ref)

    def describe(self) -> dict:
        out = {"method": self.method, "error_ms": _ms(self.error_s), "sync_points": self.points}
        if self.method not in ("arrival", "epoch"):
            # drift_ppm: how much faster the sender's clock runs than the wall clock (negative: slower)
            out.update(offset_ms=_ms(self.offset), drift_ppm=round(-self.drift / (1 + self.drift) * 1e6, 2),
                       residual_rms_ms=_ms(self.residual_rms_s))
        out.update({k: v for k, v in self.extra.items() if v is not None})
        if self.note:
            out["note"] = self.note
        return out


def fit(points: list[tuple[float, float, float]]) -> Mapping | None:
    """A mapping from sync points [(sender t s, wall s, uncertainty s)]; None without points.

    One point gives the offset alone. Two or more spanning at least a second give offset and drift. A point
    whose uncertainty is over three times the median is left out when three or more remain (a ping that
    waited in a queue)."""
    pts = [(float(t), float(w), max(float(e), MIN_ERROR_S)) for t, w, e in points
           if all(math.isfinite(float(v)) for v in (t, w, e))]
    if not pts:
        return None
    errs = np.array([p[2] for p in pts])
    med = float(np.median(errs))
    keep = [p for p in pts if p[2] <= 3 * med]
    if len(keep) >= 3:
        pts = keep
    t = np.array([p[0] for p in pts])
    y = np.array([p[1] - p[0] for p in pts])        # wall - t: offset, plus drift * t
    e = np.array([p[2] for p in pts])
    med = float(np.median(e))
    # A point's uncertainty is a bound (a round-trip midpoint is off by at most half the round trip), not a
    # Gaussian spread, and the delay can be lopsided. Weighting by 1/e^2 alone let one lucky fast ping
    # outweigh the rest hundreds of times and tilt the line (seen on Linux: 3000 ppm fitted as ~1500).
    wts = 1.0 / np.maximum(e, 0.5 * med) ** 2
    t_ref = float(np.average(t, weights=wts))
    if len(pts) == 1 or float(t.max() - t.min()) < 1.0:
        off = float(np.average(y, weights=wts))
        resid = y - off
        rms = float(np.sqrt(np.average(resid ** 2, weights=wts))) if len(pts) > 1 else 0.0
        return Mapping("sync_offset", off, 0.0, t_ref, _bound(resid, e, rms, med), len(pts), rms,
                       "offset only: sync points span under a second, so drift is not fitted")
    x = t - t_ref
    A = np.stack([np.ones_like(x), x], 1) * np.sqrt(wts)[:, None]
    (off, drift), *_ = np.linalg.lstsq(A, y * np.sqrt(wts), rcond=None)
    resid = y - (off + drift * x)
    rms = float(np.sqrt(np.average(resid ** 2, weights=wts)))
    return Mapping("sync_fit", float(off), float(drift), t_ref, _bound(resid, e, rms, med), len(pts), rms)


def _bound(resid: np.ndarray, e: np.ndarray, rms: float, med: float) -> float:
    """The stated error of a mapping: at each sync point the truth lies within that point's own uncertainty
    of the measured value, so the line can be off by up to |residual| + uncertainty there. The largest of
    those (and never less than the scatter combined with the typical uncertainty) is the bound."""
    worst = float(np.max(np.abs(resid) + e)) if len(e) else 0.0
    return max(worst, math.hypot(rms, med)) + MIN_ERROR_S


def envelope(ta: np.ndarray, ts: np.ndarray) -> Mapping | None:
    """A sender clock mapped from arrivals alone: in each of up to ten stretches of time the fastest sample
    (smallest arrival - t) is taken as having had no delay, and a line through those gives offset and drift.
    The stated error allows the loopback latency that the fastest samples still had."""
    ok = np.isfinite(ta) & np.isfinite(ts)
    ta, ts = ta[ok], ts[ok]
    if len(ta) == 0:
        return None
    lag = ta - ts
    span = float(ts.max() - ts.min())
    if len(ta) < 20 or span < 1.0:
        k = int(np.argmin(lag))
        return Mapping("arrival_envelope", float(lag[k]), 0.0, float(ts[k]), ENVELOPE_LATENCY_S + MIN_ERROR_S, 0, None,
                       "no sync points: the fastest sample was taken as instant; send sync or ping for a stated "
                       "fit", samples=int(len(ta)))
    edges = np.linspace(ts.min(), ts.max() + 1e-9, ENVELOPE_BINS + 1)
    bt, bl = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ts >= a) & (ts < b)
        if m.any():
            k = int(np.argmin(np.where(m, lag, np.inf)))
            bt.append(ts[k])
            bl.append(lag[k])
    bt, bl = np.array(bt), np.array(bl)
    t_ref = float(bt.mean())
    if len(bt) >= 3:
        drift, off = np.polyfit(bt - t_ref, bl, 1)
    else:
        drift, off = 0.0, float(bl.min())
    resid = bl - (off + drift * (bt - t_ref))
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return Mapping("arrival_envelope", float(off), float(drift), t_ref, math.hypot(rms, ENVELOPE_LATENCY_S) + MIN_ERROR_S,
                   0, rms, "no sync points: fitted to the fastest arrivals; send sync or ping for a stated fit",
                   samples=int(len(ta)))


def jitter(ta: np.ndarray, ts: np.ndarray | None = None) -> dict:
    """How unevenly samples arrived. With the sender's own times: the scatter of arrival - t after offset and
    drift are taken out (what arrival stamping adds). Without them: the scatter of arrival intervals round
    their median, which includes the sender's own unevenness."""
    ta = np.asarray(ta, float)
    out: dict = {"samples": int(len(ta))}
    if len(ta) < 3:
        out["note"] = "fewer than 3 samples: no jitter measured"
        return out
    if ts is not None:
        ts = np.asarray(ts, float)
        ok = np.isfinite(ts)
        if ok.sum() >= 3:
            x, y = ts[ok] - ts[ok].mean(), ta[ok] - ts[ok]
            d, o = np.polyfit(x, y, 1) if np.ptp(x) > 0 else (0.0, float(y.mean()))
            r = y - (o + d * x)
            out.update(basis="arrival minus the sender's own time, offset and drift removed",
                       std_ms=_ms(float(r.std())), p95_abs_ms=_ms(float(np.percentile(np.abs(r), 95))),
                       max_late_ms=_ms(float(r.max())), max_early_ms=_ms(float(-r.min())),
                       error_ms=_ms(float(np.percentile(np.abs(r), 95))))
            return out
    dt = np.diff(ta)
    med = float(np.median(dt))
    dev = np.abs(dt - med)
    out.update(basis="arrival intervals round their median (the sender sent no times of its own, so its own "
                     "unevenness is included)",
               median_interval_ms=_ms(med), std_ms=_ms(float(dt.std())), p95_abs_ms=_ms(float(np.percentile(dev, 95))),
               max_gap_ms=_ms(float(dt.max())), error_ms=_ms(float(np.percentile(dev, 95))))
    return out
