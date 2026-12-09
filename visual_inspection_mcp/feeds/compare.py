"""compare_feeds: two streams on the shared wall clock, and how they differ over time.

A stream is one of:
    {"feed": id, "field": "x"}                 a values feed: one numeric field
    {"feed": id, "event": "jump"}              an events feed: the times of one event (or all, without "event")
    {"track": {"capture_id", "window"}, "field": "x" | "y" | "along"}   a thing tracked on screen (track_motion)
    {"changes": {"capture_id", "region"}}      the moments the picture starts to change in a region of a video
    {"frames": capture_id, "region": [...]}    how much a video's picture changes frame to frame (a frames
                                               feed once closed, or any recording): for two frame sources

Two series give a residual series (b - a on a common time grid), its bias, rms, the lag that lines them up
best (normalised cross-correlation) and the worst moments with their times. Two event streams are matched
one to one and give the time differences. Facts only: nothing here says which stream is right. Every result
states the clock-mapping error of each stream, and a difference that the clock error alone could make is
labelled so.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .. import analysis, files, render, tracking, validate
from ..clips import Clip, ClipError, iso
from ..errors import UsageError
from . import store as fs

MAX_GRID = 200_000
MAX_POINTS = 120
DEFAULT_MAX_LAG_MS = 500.0
DEFAULT_GAP_MS = 500.0
OPTION_KEYS = ("scale", "offset", "fit", "max_lag_ms", "step_ms", "worst", "max_gap_ms", "span")
CHANGE_SHARE = 0.002              # a frame "changes" in a region when this share of its pixels moved
CHANGE_GAP_MS = 100.0


def _r(v, nd=3):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _clip_error_ms(clip: Clip) -> float | None:
    """How well a capture's frame times sit on the wall clock."""
    if getattr(clip, "feed", None):
        return clip.feed.get("clock_error_ms")
    c = (clip.health or {}).get("clock") or {}
    v = c.get("offset_uncertainty_ms")
    return float(v) if isinstance(v, (int, float)) else round(clip.nominal_interval * 1000, 3)


def _video(cid) -> Clip:
    if not isinstance(cid, str) or not cid:
        raise UsageError("a stream's capture_id is required")
    clip = fs.get(cid)
    if not isinstance(clip, Clip):
        raise ClipError(clip.not_a_video())
    if not clip.has_wall:
        raise ClipError(f"capture {cid} has no wall-clock times (imported without wall_start): it cannot be placed "
                        "against another stream")
    return clip


def _shape(ref, label: str) -> str:
    """The kind of a stream reference, checked before anything is read."""
    if not isinstance(ref, dict):
        raise UsageError(f'{label} is a stream: {{"feed": id, "field"}} | {{"feed": id, "event"}} | {{"track": {{...}}}} | '
                         '{"changes": {...}} | {"frames": capture_id}')
    keys = [k for k in ("feed", "track", "changes", "frames") if k in ref]
    if len(keys) != 1:
        raise UsageError(f'{label} needs exactly one of "feed", "track", "changes" or "frames"')
    return keys[0]


def stream(ref, label: str) -> dict:
    """A stream reference -> {"kind": "series" | "events", "t" (wall s), "v"?, "error_ms", "about", "folder"}."""
    k = _shape(ref, label)
    if k == "feed":
        rec = fs.get(str(ref["feed"]))
        if isinstance(rec, Clip):
            raise UsageError(f"{label}: {ref['feed']} is a video capture; compare its picture with "
                             f'{{"frames": "{ref["feed"]}"}}, {{"changes": ...}} or {{"track": ...}}')
        if rec.kind == "values":
            field = ref.get("field")
            if not field:
                fields = rec.info(full=True).get("fields") or []
                if len(fields) != 1:
                    raise UsageError(f"{label} needs \"field\": one of {', '.join(fields[:20]) or '(no samples yet)'}")
                field = fields[0]
            s = fs.values_series(rec.id, [str(field)])
            ok = np.isfinite(s["wall"]) & np.isfinite(s[field])
            return {"kind": "series", "t": s["wall"][ok], "v": s[field][ok], "error_ms": s["clock_error_ms"],
                    "about": {"feed": rec.id, "field": field, "clock": s["clock_method"]}, "folder": rec.folder}
        if rec.kind == "events":
            s = fs.events_list(rec.id, ref.get("event"))
            return {"kind": "events", "t": s["wall"], "error_ms": s["clock_error_ms"],
                    "about": {"feed": rec.id, "event": ref.get("event") or "(all)", "clock": s["clock_method"]},
                    "folder": rec.folder}
        raise UsageError(f"{label}: {rec.kind} feeds are not compared yet; close a frames feed and compare it with "
                         '{"frames": id}')
    if k == "track":
        tr = ref["track"]
        if not isinstance(tr, dict) or not isinstance(tr.get("window"), dict):
            raise UsageError(f'{label}.track is {{"capture_id": id, "window": a track_motion window with "region"}}')
        clip = _video(tr.get("capture_id"))
        res = tracking.track(clip, {**tr["window"], "plot": False, "filmstrip": False})
        if res.get("verdict") not in ("tracked", "no_motion"):
            raise ClipError(f"{label}: tracking did not follow the region ({res.get('verdict')}: {res.get('reason')})")
        table = np.loadtxt(res["series"]["full_table_csv"], delimiter=",", skiprows=1, ndmin=2)
        cols = res["series"]["csv_columns"]
        field = ref.get("field", "x")
        col = {"x": "x_px", "y": "y_px", "along": "along_px"}.get(field)
        if col is None:
            raise UsageError(f'{label}.field for a track is "x", "y" or "along", not {field!r}')
        lost = table[:, cols.index("lost")] > 0
        t = float(clip.t_wall[0]) + table[:, cols.index("video_ms")] / 1000
        v = table[:, cols.index(col)]
        ok = ~lost & np.isfinite(v)
        return {"kind": "series", "t": t[ok], "v": v[ok], "error_ms": _clip_error_ms(clip),
                "about": {"track": clip.id, "field": field, "frames": int(ok.sum()), "verdict": res.get("verdict")},
                "folder": clip.folder}
    if k == "changes":
        ch = ref["changes"]
        if not isinstance(ch, dict):
            raise UsageError(f'{label}.changes is {{"capture_id": id, "region": [x, y, w, h] fractions}}')
        clip = _video(ch.get("capture_id"))
        share, _ = _activity(clip, ch.get("region"))
        thr = validate.number(ch.get("min_share"), f"{label}.changes.min_share", 0, 1, default=CHANGE_SHARE)
        on = share > thr
        starts, last = [], -1e9
        for i in range(1, clip.n):
            if on[i] and not on[i - 1]:
                t = float(clip.t_wall[i])
                if (t - last) * 1000 > CHANGE_GAP_MS:
                    starts.append(t)
                last = t
            elif on[i]:
                last = float(clip.t_wall[i])
        return {"kind": "events", "t": np.array(starts), "error_ms": _clip_error_ms(clip),
                "about": {"changes": clip.id, "region": ch.get("region"), "onsets": len(starts),
                          "rule": f"a change starts where over {thr:g} of the region's pixels move after a still frame"},
                "folder": clip.folder}
    clip = _video(ref["frames"])
    share, _ = _activity(clip, ref.get("region"))
    return {"kind": "series", "t": clip.t_wall.copy(), "v": share, "error_ms": _clip_error_ms(clip),
            "about": {"frames": clip.id, "region": ref.get("region"), "value": "share of the region's pixels that "
                      "changed since the frame before"}, "folder": clip.folder}


def _activity(clip: Clip, region) -> tuple[np.ndarray, tuple]:
    box = analysis.region_to_px(clip, region)
    x, y, w, h = box
    out = np.zeros(clip.n)
    prev = None
    for i, frame in clip.decode():
        part = frame[y:y + h, x:x + w]
        if prev is not None:
            d = cv2.absdiff(part, prev)
            out[i] = float((d.max(axis=2) > analysis.PIX_THR).mean())
        prev = part
    return out, box


# ------------------------------------------------------------------ comparing

def _options(options) -> dict:
    if not isinstance(options or {}, dict):
        raise UsageError("options is an object: " + ", ".join(OPTION_KEYS))
    o = dict(options or {})
    odd = sorted(set(o) - set(OPTION_KEYS))
    if odd:
        raise UsageError(f"options has no {odd[0]!r}; it takes: {', '.join(OPTION_KEYS)}")
    fit = o.get("fit", "none")
    if fit not in ("none", "offset", "linear"):
        raise UsageError('options.fit is "none", "offset" or "linear"')
    return {"scale": validate.number(o.get("scale"), "options.scale", default=1.0),
            "offset": validate.number(o.get("offset"), "options.offset", default=0.0), "fit": fit,
            "max_lag_ms": validate.number(o.get("max_lag_ms"), "options.max_lag_ms", 0, 10_000, default=DEFAULT_MAX_LAG_MS),
            "step_ms": validate.number(o.get("step_ms"), "options.step_ms", 0, 1000, default=0) or None,
            "worst": validate.integer(o.get("worst"), "options.worst", 1, 20, default=5),
            "max_gap_ms": validate.number(o.get("max_gap_ms"), "options.max_gap_ms", 1, 60_000, default=DEFAULT_GAP_MS),
            "span": o.get("span")}


def _combined(ea, eb) -> float | None:
    if ea is None or eb is None:
        return None
    return math.hypot(float(ea), float(eb))


def _grid(a: dict, b: dict, opt: dict) -> np.ndarray:
    t0, t1 = max(a["t"][0], b["t"][0]), min(a["t"][-1], b["t"][-1])
    if opt["span"] is not None:
        from ..clips import parse_wall
        lo, hi = (opt["span"] if isinstance(opt["span"], (list, tuple)) and len(opt["span"]) == 2 else (None, None))
        if lo is None:
            raise UsageError('options.span is [from, to]: wall times (ISO, H:MM:SS or epoch)')
        t0, t1 = max(t0, parse_wall(lo, t0)), min(t1, parse_wall(hi, t0))
    if not t1 - t0 >= 0.1:
        raise ClipError("the two streams overlap by less than 0.1 s on the wall clock "
                        f"(a: {iso(a['t'][0])} to {iso(a['t'][-1])}; b: {iso(b['t'][0])} to {iso(b['t'][-1])})")
    if opt["step_ms"]:
        step = opt["step_ms"] / 1000
    else:
        med = min(float(np.median(np.diff(a["t"]))), float(np.median(np.diff(b["t"]))))
        step = min(0.05, max(0.001, med))
    n = int((t1 - t0) / step) + 1
    if n > MAX_GRID:
        step = (t1 - t0) / (MAX_GRID - 1)
        n = MAX_GRID
    return t0 + np.arange(n) * step


def _on_grid(s: dict, g: np.ndarray) -> np.ndarray:
    """A series interpolated onto the grid; NaN inside gaps longer than four median intervals."""
    t, v = s["t"], s["v"]
    out = np.interp(g, t, v)
    dt = np.diff(t)
    if len(dt):
        big = np.flatnonzero(dt > 4 * max(float(np.median(dt)), 1e-6))
        for k in big:
            out[(g > t[k]) & (g < t[k + 1])] = np.nan
    return out


def _lag(a: np.ndarray, b: np.ndarray, step: float, max_lag_s: float) -> tuple[float | None, float | None]:
    """The shift of b against a with the highest normalised correlation (b(t) ~ a(t - lag): lag > 0 means b
    is later), refined between grid steps by a parabola; and that correlation."""
    K = int(max_lag_s / step)
    if K < 1:
        return 0.0, None
    best = (-2.0, 0)
    cs = {}
    for k in range(-K, K + 1):
        if k >= 0:
            x, y = a[:len(a) - k], b[k:]
        else:
            x, y = a[-k:], b[:len(b) + k]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 8:
            continue
        x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
        den = math.sqrt(float((x * x).sum() * (y * y).sum()))
        c = float((x * y).sum() / den) if den > 0 else 0.0
        cs[k] = c
        if c > best[0]:
            best = (c, k)
    if best[0] <= -2:
        return None, None
    c0, k = best
    frac = 0.0
    if k - 1 in cs and k + 1 in cs:
        cm, cp = cs[k - 1], cs[k + 1]
        den = cm - 2 * c0 + cp
        if den < 0:
            frac = max(-0.5, min(0.5, 0.5 * (cm - cp) / den))
    return (k + frac) * step, c0


def _worst(t: np.ndarray, r: np.ndarray, n: int, sep: float) -> list[int]:
    order = np.argsort(-np.abs(np.nan_to_num(r, nan=0.0)))
    picked: list[int] = []
    for i in order:
        if not np.isfinite(r[i]) or len(picked) >= n:
            break
        if all(abs(t[i] - t[j]) >= sep for j in picked):
            picked.append(int(i))
    return picked


def compare_series(a: dict, b: dict, opt: dict) -> dict:
    g = _grid(a, b, opt)
    step = float(g[1] - g[0]) if len(g) > 1 else 0.001
    va, vb = _on_grid(a, g), _on_grid(b, g)
    vb = vb * opt["scale"] + opt["offset"]
    ok = np.isfinite(va) & np.isfinite(vb)
    if ok.sum() < 8:
        raise ClipError("fewer than 8 moments where both streams have a value")
    fitted = None
    if opt["fit"] == "offset":
        c = float(np.mean(vb[ok] - va[ok]))
        vb = vb - c
        fitted = {"rule": "b - offset", "offset": _r(c, 6)}
    elif opt["fit"] == "linear":
        gain, c = np.polyfit(vb[ok], va[ok], 1)
        vb = vb * gain + c
        fitted = {"rule": "b * gain + offset", "gain": _r(gain, 6), "offset": _r(c, 6)}
    lag, corr = _lag(va, vb, step, opt["max_lag_ms"] / 1000)
    r = vb - va
    rr = r[ok]
    err = _combined(a["error_ms"], b["error_ms"])
    slope = np.gradient(np.where(np.isfinite(va), va, np.nan), g) if len(g) > 2 else np.zeros_like(g)
    explain = np.abs(slope) * (err / 1000) if err is not None else np.full_like(g, np.nan)
    within = (np.abs(r) <= explain + 1e-12) & ok if err is not None else None
    at_lag = None
    if lag is not None and abs(lag) >= step / 2:
        shifted = np.interp(g, g - lag, np.where(np.isfinite(vb), vb, np.nan), left=np.nan, right=np.nan)
        m = ok & np.isfinite(shifted)
        if m.sum() >= 8:
            at_lag = float(np.sqrt(np.mean((shifted[m] - va[m]) ** 2)))
    sep = max(5 * step, 0.05)
    worst = []
    for i in _worst(g, np.where(ok, r, np.nan), opt["worst"], sep):
        w = {"wall": iso(float(g[i])), "t_ms": round((g[i] - g[0]) * 1000, 1), "residual": _r(r[i], 4),
             "a": _r(va[i], 4), "b": _r(vb[i], 4), "a_slope_per_s": _r(slope[i], 4)}
        if err is not None:
            w["clock_error_could_explain"] = _r(explain[i], 4)
            w["within_clock_error"] = bool(abs(r[i]) <= explain[i] + 1e-12)
        worst.append(w)
    summary = {"moments": int(ok.sum()), "bias": _r(float(rr.mean()), 4), "rms": _r(float(np.sqrt(np.mean(rr ** 2))), 4),
               "std": _r(float(rr.std()), 4), "p95_abs": _r(float(np.percentile(np.abs(rr), 95)), 4),
               "max_abs": _r(float(np.abs(rr).max()), 4),
               "lag_ms": _r(None if lag is None else lag * 1000, 2),
               "lag_rule": "b(t) matches a(t - lag): a positive lag means b shows each change later than a",
               "lag_correlation": _r(corr, 4), "rms_at_lag": _r(at_lag, 4)}
    if err is not None:
        summary["lag_within_clock_error"] = bool(lag is not None and abs(lag * 1000) <= err)
        summary["share_within_clock_error"] = _r(float(within[ok].mean()), 3)
    if corr is not None and corr < 0.5:
        summary["lag_note"] = "the best correlation is weak (under 0.5): the lag is not well defined for these streams"
    pick = np.linspace(0, len(g) - 1, min(len(g), MAX_POINTS)).round().astype(int)
    out = {"type": "series", "grid": {"from": iso(float(g[0])), "to": iso(float(g[-1])), "duration_s": round(float(g[-1] - g[0]), 3),
                                       "step_ms": round(step * 1000, 3), "points": int(len(g))},
           "summary": summary, "worst": worst,
           "residual": {"columns": ["t_ms", "a", "b", "residual"],
                        "rows": [[round((g[i] - g[0]) * 1000, 1), _r(va[i], 4), _r(vb[i], 4), _r(r[i], 4)] for i in pick],
                        "sampled": bool(len(pick) < len(g))}}
    if fitted:
        out["fitted"] = fitted
    if opt["scale"] != 1 or opt["offset"] != 0:
        out["b_mapped"] = {"rule": "b * scale + offset", "scale": opt["scale"], "offset": opt["offset"]}
    out["_plot"] = (g, va, vb, r, worst)
    return out


def compare_events(a: dict, b: dict, opt: dict) -> dict:
    ta, tb = np.sort(a["t"]), np.sort(b["t"])
    if len(ta) == 0 or len(tb) == 0:
        raise ClipError("one of the event streams holds no events")
    gap = opt["max_gap_ms"] / 1000
    pairs = []                      # every a-b pair within the gap, nearest first, then matched one to one
    for i, x in enumerate(ta):
        for j in range(int(np.searchsorted(tb, x - gap)), int(np.searchsorted(tb, x + gap, "right"))):
            pairs.append((abs(tb[j] - x), i, j))
    pairs.sort()
    used_a, used_b, match = set(), set(), []
    for _, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            match.append((i, j))
    match.sort()
    err = _combined(a["error_ms"], b["error_ms"])
    summary = {"events_a": int(len(ta)), "events_b": int(len(tb)), "matched": len(match),
               "unmatched_a": int(len(ta) - len(match)), "unmatched_b": int(len(tb) - len(match)),
               "max_gap_ms": opt["max_gap_ms"]}
    rows, worst = [], []
    if match:
        d = np.array([(tb[j] - ta[i]) * 1000 for i, j in match])
        summary.update(bias_ms=_r(d.mean(), 3), median_ms=_r(float(np.median(d)), 3), rms_ms=_r(float(np.sqrt(np.mean(d ** 2))), 3),
                       std_ms=_r(d.std(), 3), max_abs_ms=_r(float(np.abs(d).max()), 3), lag_ms=_r(float(np.median(d)), 3),
                       lag_rule="the median of b - a over matched pairs: positive means b comes later")
        if err is not None:
            summary["lag_within_clock_error"] = bool(abs(float(np.median(d))) <= err)
            summary["share_within_clock_error"] = _r(float((np.abs(d) <= err).mean()), 3)
        t0 = ta[match[0][0]]
        rows = [[round((ta[i] - t0) * 1000, 1), round(float(dd), 3)] for (i, j), dd in zip(match, d)]
        for k in np.argsort(-np.abs(d))[:opt["worst"]]:
            i, j = match[int(k)]
            w = {"wall_a": iso(float(ta[i])), "wall_b": iso(float(tb[j])), "b_minus_a_ms": _r(d[k], 3)}
            if err is not None:
                w["within_clock_error"] = bool(abs(d[k]) <= err)
            worst.append(w)
        pick = np.linspace(0, len(rows) - 1, min(len(rows), MAX_POINTS)).round().astype(int)
        rows = [rows[i] for i in pick]
    out = {"type": "events", "summary": summary, "worst": worst,
           "residual": {"columns": ["t_ms (of a)", "b_minus_a_ms"], "rows": rows}}
    out["_plot"] = None if not match else (np.array([ta[i] for i, _ in match]),
                                           np.array([(tb[j] - ta[i]) * 1000 for i, j in match]))
    return out


def _plot(res: dict, folder, a: dict, b: dict) -> dict:
    stamp = int(time.time() * 1000) % 10 ** 9
    p = res["_plot"]
    if p is None:
        return {}
    if res["type"] == "series":
        g, va, vb, r, worst = p
        ms = (g - g[0]) * 1000
        marks = [{"ms": w["t_ms"], "label": f"worst {k + 1}"} for k, w in enumerate(worst[:3])]
        top = render.plot([{"label": "a", "t": ms, "v": va}, {"label": "b", "t": ms, "v": vb}], marks,
                          title="a and b on the shared clock", y_label="value")
        bot = render.plot([{"label": "b - a", "t": ms, "v": r}], marks, title="residual (b - a)", y_label="residual")
        img = np.vstack([top, bot])
    else:
        t, d = p
        img = render.plot([{"label": "b - a (ms)", "t": (t - t[0]) * 1000, "v": d, "dots": True}], None,
                          title="event time difference, b - a", y_label="ms")
    path = folder / f"compare_feeds_{stamp}.png"
    size = render.save(path, img)
    return {"path": str(path), "size": size, "tokens": render.approx_tokens(*size),
            "legend": "x axis: ms from the start of the overlap" if res["type"] == "series" else
                      "x axis: ms from the first matched event of a"}


def compare(a_ref, b_ref, options=None, plot: bool = False) -> dict:
    opt = _options(options)
    _shape(a_ref, "a")
    _shape(b_ref, "b")
    a, b = stream(a_ref, "a"), stream(b_ref, "b")
    if a["kind"] != b["kind"]:
        raise UsageError(f"a is {'a series' if a['kind'] == 'series' else 'events'} and b is "
                         f"{'a series' if b['kind'] == 'series' else 'events'}: compare a series with a series "
                         "(values, track, frames) or events with events (an events feed, changes)")
    for s, name in ((a, "a"), (b, "b")):
        if s["kind"] == "series":
            order = np.argsort(s["t"], kind="stable")
            s["t"], s["v"] = s["t"][order], s["v"][order]
            if len(s["t"]) < 3:
                raise ClipError(f"stream {name} has fewer than 3 samples")
    res = compare_series(a, b, opt) if a["kind"] == "series" else compare_events(a, b, opt)
    err = _combined(a["error_ms"], b["error_ms"])
    out = {"a": {**a["about"], "samples": int(len(a["t"])), "clock_error_ms": a["error_ms"]},
           "b": {**b["about"], "samples": int(len(b["t"])), "clock_error_ms": b["error_ms"]},
           "clock_mapping_error_ms": {"a": a["error_ms"], "b": b["error_ms"], "combined": _r(err, 3),
                                      "meaning": "how far either stream's times may sit from the shared wall clock; "
                                                 "a difference this small in time can come from the mapping alone"
                                      if err is not None else "unknown for at least one stream: differences in time "
                                                              "cannot be told from mapping error"}}
    out.update({k: v for k, v in res.items() if not k.startswith("_")})
    if plot:
        out["plot"] = _plot(res, a["folder"], a, b)
    full = a["folder"] / f"compare_feeds_{int(time.time() * 1000) % 10 ** 9}.csv"
    if res["type"] == "series" and res["_plot"] is not None:
        g, va, vb, r, _ = res["_plot"]
        lines = ["wall_s,a,b,residual"] + [f"{g[i]:.6f},{va[i]:.6g},{vb[i]:.6g},{r[i]:.6g}" for i in range(len(g))]
        files.write_atomic(full, "\n".join(lines) + "\n")
        out["residual"]["full_table_csv"] = str(full)
    out["note"] = ("facts, not a verdict: where and by how much the streams differ on the shared clock. Neither "
                   "is taken as right.")
    return out
