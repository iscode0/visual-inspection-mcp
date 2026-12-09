"""Tracking tools: follow a region through a time window and measure its motion; kymographs and onion skins.

Windows are resolved exactly as in ``analysis`` (keyframe, offset_ms, pre_ms / post_ms, region), so the
same spec can be given to analyze and to track.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from . import analysis, config, inputs, motion, render, validate
from .clips import Clip, ClipError, resolve_keyframe
from .errors import UsageError

MAX_POINTS = 120           # samples of each series returned inline; the full table goes to a CSV file
MAX_BACK_BYTES = 1.2e9     # frames kept in memory to track backwards from a reference in mid-window
MAX_LINE_SAMPLES = 4096    # kymograph: samples along the line
MAX_LINE_THICKNESS = 64    # kymograph: px averaged across the line
MAX_KYMO_FRAMES = 1040     # kymograph: frames sampled (twice the picture's rows at most)


def _window(clip: Clip, spec: dict, app: dict | None, k: int = 0) -> dict:
    if not isinstance(spec, dict):
        raise UsageError("window must be an object: {region, keyframe, pre_ms, post_ms, ...}")
    if spec.get("region") is None:
        raise UsageError("track needs a region [x, y, w, h] (fractions of the frame) around the thing to follow")
    return analysis.normalize_window(clip, {**spec, "expected": "any"}, k, app)


def _reference_frame(clip: Clip, w: dict, spec: dict, app: dict | None) -> int:
    ref = spec.get("reference")
    if isinstance(ref, dict):
        f = resolve_keyframe(clip, ref, app)["frame"]
    elif ref == "start" or (ref is None and w["keyframe"] is None):
        f = w["i0"]
    elif ref in (None, "keyframe"):
        f = w["keyframe"]["frame"]
    else:
        raise UsageError('reference must be "keyframe", "start" or a keyframe object such as {"video_s": 1.2}')
    return int(min(max(f, w["i0"]), w["i1"]))


def _run_trackers(clip: Clip, i0: int, i1: int, ref: int, make) -> tuple[list, list[str]]:
    """Feed frames ref..i1 forwards and ref..i0 backwards to fresh sets of trackers; returns merged results."""
    notes: list[str] = []
    back_frames: list = []
    fwd = make()
    back = make() if ref > i0 else None
    budget = max(2, int(MAX_BACK_BYTES // (clip.width * clip.height * 3)))
    lo = i0
    if back is not None and ref - i0 + 1 > budget:
        lo = ref - budget + 1
        notes.append(f"tracking backwards from the reference frame was limited to {budget} frames (memory); "
                     f"the track starts at f{lo} instead of f{i0}")
    for i, img in clip.decode(list(range(lo, i1 + 1))):
        if i <= ref and back is not None:
            back_frames.append((i, img.copy()))
        if i >= ref:
            g = motion.to_gray(img)
            for tr in fwd:
                tr.step(i, img, g)
    if back is not None:
        for i, img in reversed(back_frames):
            g = motion.to_gray(img)
            for tr in back:
                tr.step(i, img, g)
        back_frames.clear()
    if not fwd[0].idx:                    # nothing was decoded: the video file is gone or unreadable
        raise analysis.no_frames(clip)
    out = []
    for k, tr in enumerate(fwd):
        r = tr.result()
        if back is not None:
            b = back[k].result()
            # the backward pass starts on the reference frame too: drop that one, reverse the rest
            r = {key: np.concatenate([b[key][::-1][:-1], r[key]]) for key in r}
        out.append(r)
    return out, notes


def _down(n: int, limit: int = MAX_POINTS) -> np.ndarray:
    limit = max(2, int(limit))
    return np.arange(n) if n <= limit else np.unique(np.round(np.linspace(0, n - 1, limit)).astype(int))


def _fill(v: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Positions on lost frames are interpolated between the good frames around them."""
    v = np.asarray(v, float).copy()
    if ok.all() or not ok.any():
        return v
    good = np.flatnonzero(ok)
    return np.interp(np.arange(len(v)), good, v[good])


def _markers(clip: Clip, w: dict) -> list[dict]:
    out = []
    if w["t_key"] is not None:
        out.append({"ms": round(w["t_key"] * 1000, 1), "label": "keyframe"})
    for name, wall in clip.marks.items():
        if clip.has_wall and w["t0"] <= clip.video_of_wall(wall) <= w["t1"]:
            out.append({"ms": round(clip.video_of_wall(wall) * 1000, 1), "label": name})
    return out


def _trace_to_clip(clip: Clip, tr: dict, spec: dict, app: dict | None) -> np.ndarray:
    """Trace times -> clip video seconds."""
    field = tr["time_field"]
    clock = spec.get("clock") or ("frame" if field == "frame" else "wall" if field == "wall" else "video")
    t = tr["t"].astype(float)
    unit = spec.get("unit")
    if clock == "frame":
        return clip.t_video[np.clip(np.round(t).astype(int), 0, clip.n - 1)]
    if clock == "wall":
        if unit == "ms" or (unit is None and t[0] > 1e11):
            t = t / 1000
        if not clip.has_wall:
            raise ClipError("this clip has no wall-clock times, so a wall-clock trace cannot be placed on it")
        return t - float(clip.t_wall[0])
    if unit == "ms":
        t = t / 1000
    if clock == "video":
        return t + float(spec.get("offset_s", 0.0))
    if clock == "app":
        if "offset_s" in spec:                       # app time + offset_s = video seconds
            return t + float(spec["offset_s"])
        sync = spec.get("sync")
        if not sync or "at" not in sync or "keyframe" not in sync:
            raise UsageError('trace clock "app" needs offset_s (app time + offset_s = video seconds) or '
                            'sync: {"at": <app time>, "keyframe": {...}} naming one moment on both clocks')
        at = float(sync["at"]) / (1000 if unit == "ms" else 1)
        return t + (resolve_keyframe(clip, sync["keyframe"], app)["video_s"] - at)
    raise UsageError('trace.clock must be "video", "wall", "app" or "frame"')


def _trace_from_feed(clip: Clip, tspec: dict) -> tuple[dict, np.ndarray, dict]:
    """A values feed as a trace: its samples are on the wall clock already, so they go straight onto the
    clip's video time. Returns the trace, its video times and how well the two clocks agree."""
    from .feeds.store import values_series
    if not clip.has_wall:
        raise ClipError(f"capture {clip.id} has no wall-clock times, so a feed cannot be placed on it")
    xf, yf = tspec.get("x_field", "x"), tspec.get("y_field", "y")
    s = values_series(str(tspec["feed"]), [xf])
    try:
        y = values_series(str(tspec["feed"]), [yf])[yf]
    except ClipError:
        y = np.zeros_like(s[xf])
    good = np.isfinite(s["wall"]) & np.isfinite(s[xf])
    y = np.where(np.isfinite(y), y, 0.0)
    tr = {"t": s["wall"][good], "x": s[xf][good], "y": y[good], "rows": int(good.sum()), "time_field": "wall"}
    return tr, tr["t"] - float(clip.t_wall[0]), {"feed": s["feed"], "clock": s["clock_method"],
                                                 "clock_error_ms": s["clock_error_ms"]}


def _trace(clip: Clip, tspec: dict, app, t, x, y, ok, idx):
    if not isinstance(tspec, dict) or not (tspec.get("path") or tspec.get("feed")):
        raise UsageError('trace needs {"path": file} (JSON lines or a JSON list, one row per app frame) or '
                         '{"feed": id} (a values feed)')
    feed = None
    if tspec.get("feed"):
        tr, tt, feed = _trace_from_feed(clip, tspec)
    else:
        try:
            tr = inputs.load_trace(tspec["path"], tspec)
        except (KeyError, ValueError, TypeError, OSError) as e:
            raise ClipError(f"trace: {e}") from e
        tt = _trace_to_clip(clip, tr, tspec, app)
    sc = tspec.get("scale", 1.0)
    sx, sy = validate.numbers(sc if isinstance(sc, (list, tuple)) else (sc, sc), "trace.scale", 2)
    ox, oy = validate.numbers(tspec.get("offset", (0.0, 0.0)), "trace.offset", 2)
    if tspec.get("units") == "fraction":            # the app reports fractions of the frame
        sx, sy, ox, oy = sx * clip.width, sy * clip.height, ox * clip.width, oy * clip.height
    tx, ty = tr["x"] * float(sx) + float(ox), tr["y"] * float(sy) + float(oy)
    order = np.argsort(tt, kind="stable")
    tt, tx, ty = tt[order], tx[order], ty[order]
    lag_ms = validate.number(tspec.get("max_lag_ms"), "trace.max_lag_ms", 0, motion.MAX_LAG_S * 1000, default=250.0,
                             clamp=True)
    res = motion.compare_trace(t, x, y, ok, tt, tx, ty, lag_ms / 1000)
    res.update(rows=tr["rows"],
               mapping={"rule": "screen px = app value * scale + offset", "scale": [float(sx), float(sy)],
                        "offset": [float(ox), float(oy)]},
               trace_span_video_ms=[round(float(tt[0]) * 1000, 1), round(float(tt[-1]) * 1000, 1)])
    if feed:
        res["feed"] = feed
        res["clock_error_ms"] = feed["clock_error_ms"]
    if res.get("applicable"):
        r0, m0 = res.pop("_resid"), res.pop("_mask")
        gi = np.flatnonzero(m0)
        k = int(gi[res.pop("worst_local")])
        res["worst"] = {"frame": int(idx[k]), "video_ms": round(float(t[k]) * 1000, 1),
                        "residual_px": round(float(r0.max()), 2)}
        tol = validate.number(tspec.get("tolerance_px"), "trace.tolerance_px", 0, default=3.0)
        res["tolerance_px"] = tol
        res["over_tolerance_share"] = round(float((r0 > tol).mean()), 3)
        res["over_tolerance_spans"] = [
            {"frames": [int(idx[gi[a]]), int(idx[gi[b]])],
             "ms": [round(float(t[gi[a]]) * 1000, 1), round(float(t[gi[b]]) * 1000, 1)],
             "max_px": round(float(r0[a:b + 1].max()), 2)} for a, b in analysis.group_runs(r0 > tol, 0)[:6]]
        lag = res["best_lag_ms"]
        res["agrees"] = bool(res["residual_px"]["p95"] <= tol)
        text = (f"screen and log agree within {tol:g} px on {100 - res['over_tolerance_share'] * 100:.0f}% of frames"
                if res["agrees"] else
                f"the screen departs from the log by up to {res['residual_px']['max']} px "
                f"(over {tol:g} px on {res['over_tolerance_share'] * 100:.0f}% of frames)")
        if lag is not None and abs(lag) >= 2:
            text += (f"; shifting the log by {lag:+.0f} ms fits best (rms {res['residual_rms_at_best_lag_px']} px): "
                     + ("the screen shows each state later than it was logged" if lag > 0
                        else "the log trails the screen"))
        res["reading"] = text
    return res, (np.interp(t, tt, tx), np.interp(t, tt, ty), tt, tx, ty)


def track(clip: Clip, spec: dict, event_log: dict | None = None) -> dict:
    """Follow ``spec["region"]`` through the window and measure the motion. See the tool docstring."""
    t_start = time.perf_counter()
    app = analysis.load_event_log(clip, event_log) if event_log else None
    w = _window(clip, spec, app)
    base = {"id": w["id"], "question": w["question"]}
    win_desc = {"video_ms": [round(w["t0"] * 1000, 1), round(w["t1"] * 1000, 1)],
                "frames": [w["i0"], w["i1"]] if w["i1"] >= w["i0"] else None,
                "pre_ms": w["pre_ms"], "post_ms": w["post_ms"], "clamped": w["clamped"]}
    if w["problems"] or w["i1"] - w["i0"] < 2:
        reason = "; ".join(p["problem"] for p in w["problems"]) or (
            f"only {max(0, w['i1'] - w['i0'] + 1)} frame(s) between {win_desc['video_ms'][0]} and "
            f"{win_desc['video_ms'][1]} ms: the window did not redraw, so there is nothing to follow")
        return {**base, "verdict": "capture_problem" if w["problems"] else "no_motion", "reason": reason,
                "advice": [p["advice"] for p in w["problems"]] or [
                    {"action": "widen_window", "detail": "widen pre_ms / post_ms, or move the keyframe to when it moves"}],
                "window": win_desc, "capture_health": clip.health}
    i0, i1 = w["i0"], w["i1"]
    ref = _reference_frame(clip, w, spec, app)
    box = w["region_px"]
    method = spec.get("method", "template")
    if method not in ("template", "flow"):
        raise UsageError('method must be "template" or "flow"')
    rotation = bool(spec.get("rotation", False))
    if rotation and method == "flow":
        raise UsageError('rotation: true needs method "template": optical flow ("flow") does not measure the '
                        "region's angle. Drop rotation, or use the template method")
    search_px = spec.get("search_px")
    if search_px is not None:
        search_px = validate.integer(search_px, "search_px", 1, 4096)
    # every number is checked before a frame is decoded
    max_points = validate.integer(spec.get("max_points"), "max_points", 2, 5000, default=MAX_POINTS, clamp=True)
    strip_frames = validate.integer(spec.get("strip_frames"), "strip_frames", 4, 12, default=8, clamp=True)
    strip_tokens = validate.number(spec.get("strip_tokens"), "strip_tokens", 200, 8000, default=1600, clamp=True)
    onion_frames = validate.integer(spec.get("onion_frames"), "onion_frames", 3, 16, default=8, clamp=True)
    for name in ("spring", "spectrum", "evenness"):
        if spec.get(name) is not None and not isinstance(spec[name], dict):
            raise UsageError(f'{name} must be an object of options, not {spec[name]!r}')
    spring_tol = validate.number((spec.get("spring") or {}).get("tolerance"), "spring.tolerance", 0.0001, 1, default=0.02)
    min_step = validate.number((spec.get("evenness") or {}).get("min_step_px"), "evenness.min_step_px", 0.001, 1000,
                               default=0.3)
    detrend_s = validate.number((spec.get("spectrum") or {}).get("detrend_s"), "spectrum.detrend_s", 0.001, 600, default=0.5)
    min_amp = validate.number((spec.get("spectrum") or {}).get("min_amp_px"), "spectrum.min_amp_px", 0, default=0.15)
    zoom = validate.number(spec["zoom"], "zoom", 0.01, analysis.MAX_ZOOM) if spec.get("zoom") else None
    opts = {"strip_frames": strip_frames, "strip_tokens": strip_tokens, "zoom": zoom}
    rel = spec.get("relative_to")
    rel_box = None
    if isinstance(rel, dict) and rel.get("region") is not None:
        rel_box = analysis.region_to_px(clip, rel["region"])
    elif rel not in (None, "background"):
        raise UsageError('relative_to must be "background" or {"region": [x, y, w, h]}')

    def make():
        trs = [motion.Tracker(box, rotation, method, search_px)]
        if rel_box is not None:
            trs.append(motion.Tracker(rel_box, False, method, search_px))
        elif rel == "background":
            trs.append(motion.Pan(box, follow=trs[0]))
        return trs

    try:
        results, notes = _run_trackers(clip, i0, i1, ref, make)
    except motion.NoDetail as e:          # only this: a bad argument or a decode failure is an error, not a verdict
        return {**base, "verdict": "not_trackable", "reason": str(e),
                "advice": [{"action": "move_region", "detail": "use preview to place the region on the object's "
                                                              "edges or texture; a flat colour cannot be followed"}],
                "window": win_desc, "capture_health": clip.health}
    tr = results[0]
    idx = tr["index"]
    t = clip.t_video[idx]
    ms = t * 1000
    x, y, ang, conf, lost = tr["x"].copy(), tr["y"].copy(), tr["angle"], tr["conf"].copy(), tr["lost"].copy()
    out = {**base, "window": win_desc, "keyframe": w["keyframe"],
           "region": {"rel": w["region"], "px": list(box)}, "reference_frame": ref, "method": method}
    relative = None
    if len(results) > 1:
        other = results[1]
        screen = [round(float(x[-1] - x[0]), 2), round(float(y[-1] - y[0]), 2)]
        if rel == "background":
            # other.x / .y: how far the whole picture has shifted relative to the reference frame
            px_, py_ = other["x"], other["y"]
            x, y = x - px_, y - py_
            shake = motion.spectrum(t, px_, unit="px") if len(t) >= 32 else {"peaks": []}
            shake_y = motion.spectrum(t, py_, unit="px") if len(t) >= 32 else {"peaks": []}
            relative = {"mode": "background",
                        "explanation": "positions are in world space: the picture's own shift (background "
                                       "features, subject left out) has been subtracted",
                        "pan_total_px": [round(float(px_[-1] - px_[0]), 2), round(float(py_[-1] - py_[0]), 2)],
                        "pan_response_median": round(float(np.median(other["response"])), 3),
                        "pan_oscillation_x": [{k: v for k, v in p.items() if k != "amplitude_by_quarter"}
                                              for p in shake.get("peaks", [])][:3],
                        "pan_oscillation_y": [{k: v for k, v in p.items() if k != "amplitude_by_quarter"}
                                              for p in shake_y.get("peaks", [])][:3],
                        "screen_displacement_px": screen}
        else:
            ox, oy = other["x"], other["y"]
            x, y = x - (ox - ox[0]), y - (oy - oy[0])
            lost = lost | other["lost"]
            conf = np.minimum(conf, other["conf"])
            relative = {"mode": "region",
                        "explanation": "positions are relative to the second region: its own movement has "
                                       "been subtracted",
                        "reference_region_px": list(rel_box),
                        "reference_displacement_px": [round(float(ox[-1] - ox[0]), 2), round(float(oy[-1] - oy[0]), 2)],
                        "reference_range_px": [round(float(np.ptp(ox)), 2), round(float(np.ptp(oy)), 2)],
                        "reference_lost_frames": int(other["lost"].sum()),
                        "screen_displacement_px": screen}
    ok = ~lost
    n = len(idx)
    xf, yf = _fill(x, ok), _fill(y, ok)
    s, u = motion.principal_axis(xf, yf)
    der = motion.derivatives(t, xf, yf)
    out["track"] = {
        "frames": int(n), "lost_frames": int(lost.sum()),
        "lost_spans": [{"frames": [int(idx[a]), int(idx[b])], "ms": [round(float(ms[a]), 1), round(float(ms[b]), 1)]}
                       for a, b in analysis.group_runs(lost, 0)[:6]],
        "confidence": {"min": round(float(conf.min()), 3), "median": round(float(np.median(conf)), 3),
                       "lost_below": motion.LOST_SCORE},
        "start_px": [round(float(xf[0]), 2), round(float(yf[0]), 2)],
        "end_px": [round(float(xf[-1]), 2), round(float(yf[-1]), 2)],
        "displacement_px": [round(float(xf[-1] - xf[0]), 2), round(float(yf[-1] - yf[0]), 2)],
        "range_px": [round(float(np.ptp(xf)), 2), round(float(np.ptp(yf)), 2)],
        "path_px": round(float(np.hypot(np.diff(xf), np.diff(yf)).sum()), 2),
        "travel_axis": [round(float(u[0]), 3), round(float(u[1]), 3)],
        "position_is": "centre of the region, px in the captured frame"
                       + (", minus the reference's movement" if relative else ""),
    }
    if rotation:
        out["track"]["angle_deg"] = {
            "end": round(float(ang[-1] - ang[0]), 2), "range": round(float(np.ptp(ang)), 2),
            "mean_rate_deg_s": round(float((ang[-1] - ang[0]) / max(t[-1] - t[0], 1e-9)), 2),
            "positive_is": "clockwise on screen"}
    if relative:
        out["relative"] = relative
    k_v, k_a = int(np.argmax(der["speed"])), int(np.argmax(der["accel"]))
    out["motion"] = {
        "max_speed_px_s": round(float(der["speed"][k_v]), 1), "max_speed_at_ms": round(float(ms[k_v]), 1),
        "max_accel_px_s2": round(float(der["accel"][k_a]), 0), "max_accel_at_ms": round(float(ms[k_a]), 1),
        "max_jerk_px_s3": round(float(der["jerk"].max()), 0),
        "note": "velocity, acceleration and jerk come from local polynomial fits over 5, 7 and 9 frames; "
                "jerk amplifies tracking noise and is indicative only",
    }
    moved = float(np.ptp(s))
    turned = float(np.ptp(ang)) if rotation else 0.0
    if float(lost.mean()) > 0.3:
        verdict = "lost"
        reason = (f"the region was lost on {int(lost.sum())} of {n} frames (match below {motion.LOST_SCORE}); "
                  "positions there are interpolated")
        advice = [{"action": "move_region", "detail": "make the region tight around a part that keeps its look; "
                   "for content that changes shape use method 'flow'; if it turns, set rotation true"}]
    elif moved < 0.5 and turned < 1.0:
        verdict, reason = "no_motion", f"the region stayed within {moved:.2f} px for the whole window"
        advice = [{"action": "shift_window", "detail": "find when it moves with analyze (expected 'motion') and "
                   "put the keyframe there"}]
    else:
        verdict = "tracked"
        reason = (f"followed on {n - int(lost.sum())} of {n} frames; moved {moved:.1f} px along "
                  f"[{u[0]:+.2f}, {u[1]:+.2f}], top speed {der['speed'][k_v]:.0f} px/s"
                  + (f", turned {ang[-1] - ang[0]:+.1f} deg" if rotation else ""))
        advice = []
        if lost.any():
            advice.append({"action": "check_lost_spans",
                           "detail": "see track.lost_spans: the curve is interpolated across them"})
    out.update(verdict=verdict, reason=reason, advice=advice)

    # ---- analyses on the position along the travel axis, s(t)
    wanted = spec.get("analyses")
    wanted = ["spring", "evenness", "spectrum"] if wanted is None else list(wanted)
    markers = _markers(clip, w)
    series = [{"label": "position along travel", "t": ms, "v": s}]
    if verdict == "tracked" and "spring" in wanted:
        opt = spec.get("spring") or {}
        sig = {"x": xf - xf[0], "y": yf - yf[0]}.get(opt.get("axis", "auto"), s)
        fit = motion.fit_spring(t, sig, spring_tol)
        if fit.get("applicable"):
            model, o = fit.pop("_model"), fit.pop("_onset")
            fit.pop("onset_index", None)
            fit["onset_frame"] = int(idx[o])
            fit["onset_video_ms"] = round(float(ms[o]), 1)
            for e in fit["extrema"]:
                e["frame"] = int(idx[e.pop("index")])
                e["video_ms"] = round(float(clip.t_video[e["frame"]]) * 1000, 1)
            series.append({"label": "spring fit", "t": ms[o:], "v": model})
            markers.append({"ms": fit["onset_video_ms"], "label": "onset"})
            if fit["settled_inside_window"]:
                markers.append({"ms": round(fit["onset_video_ms"] + fit["settle_time_ms"], 1), "label": "settled"})
        out["spring"] = fit
    if verdict == "tracked" and "evenness" in wanted:
        ev = motion.step_evenness(t, s, min_step)
        if ev.get("applicable"):
            ev.pop("first_step_index")
            for wst in ev["worst"]:
                k = wst.pop("step_index")
                wst["frame"] = int(idx[k + 1])
                wst["video_ms"] = round(float(ms[k + 1]), 1)
        out["evenness"] = ev
    if verdict == "tracked" and "spectrum" in wanted:
        sp = motion.spectrum(t, s, detrend_s, min_amp=min_amp)
        sp.pop("_freqs", None), sp.pop("_spec", None)
        out["spectrum"] = sp
    tr_xy = None
    if spec.get("trace"):
        res, tr_all = _trace(clip, spec["trace"], app, t, xf, yf, ok, idx)
        out["trace"] = res
        if res.get("applicable"):
            tr_xy = tr_all
            sel = (tr_all[2] >= t[0]) & (tr_all[2] <= t[-1])
            along = np.stack([tr_all[3][sel] - xf[0], tr_all[4][sel] - yf[0]], 1) @ u
            series.append({"label": "app trace", "t": tr_all[2][sel] * 1000, "v": along, "dots": int(sel.sum()) < 150})

    # ---- outputs: series (a sample inline, the full table as CSV), plot, filmstrip, onion
    stamp = int(time.time() * 1000) % 10 ** 9
    csv = clip.folder / f"track_{w['file_id']}_{stamp}.csv"
    cols = ["frame", "video_ms", "x_px", "y_px", "along_px", "angle_deg", "confidence", "lost",
            "vx_px_s", "vy_px_s", "speed_px_s", "accel_px_s2"]
    np.savetxt(csv, np.stack([idx, ms, xf, yf, s, ang, conf, lost.astype(float), der["vx"], der["vy"],
                              der["speed"], der["accel"]], 1),
               delimiter=",", header=",".join(cols), comments="", fmt="%.4f")
    pick = _down(n, max_points)
    out["series"] = {"columns": ["frame", "video_ms", "x_px", "y_px", "along_px", "speed_px_s", "confidence"],
                     "rows": [[int(idx[k]), round(float(ms[k]), 1), round(float(xf[k]), 2), round(float(yf[k]), 2),
                               round(float(s[k]), 2), round(float(der["speed"][k]), 1), round(float(conf[k]), 2)]
                              for k in pick],
                     "sampled": bool(len(pick) < n), "full_table_csv": str(csv), "csv_columns": cols}
    if spec.get("plot", True):
        img = render.plot(series, markers, title=f"{w['id']}: {w['question'][:48]}", y_label="px along travel")
        path = clip.folder / f"track_{w['file_id']}_{stamp}.png"
        size = render.save(path, img)
        out["plot"] = {"path": str(path), "size": size, "tokens": render.approx_tokens(*size),
                       "legend": "x axis: video ms; orange vertical lines: keyframe, marks, fitted onset and settle"}
    if spec.get("filmstrip", True):
        out["filmstrip"] = _track_strip(clip, w, idx, xf, yf, ok, box, out.get("trace"), opts, stamp, tr_xy)
    if spec.get("onion"):
        out["onion"] = _onion(clip, w, box, idx, xf, yf, stamp, onion_frames)
    if notes:
        out["notes"] = notes
    out["capture_health"] = clip.health
    out["analysis_time_s"] = round(time.perf_counter() - t_start, 3)
    clip.save()
    return out


def _track_strip(clip, w, idx, x, y, ok, box, trace_res, spec, stamp, tr_xy):
    """Filmstrip of the area the region moves through, with the tracked box drawn in (green; red when lost)
    and, when a trace was given, the logged position as a magenta cross."""
    n = len(idx)
    nmax = int(spec["strip_frames"])
    pick = _down(n, nmax)
    if trace_res and trace_res.get("applicable") and trace_res.get("worst"):
        k = int(np.flatnonzero(idx == trace_res["worst"]["frame"])[0])
        pick = np.unique(np.concatenate([pick[:nmax - 1], [k]]))
    bw, bh = box[2], box[3]
    # the crop covers the track and the logged positions that lie inside the frame; a logged position far
    # off screen (or not a number) does not stretch it and is not drawn
    tx = np.clip(tr_xy[0][np.isfinite(tr_xy[0])], 0, clip.width) if tr_xy else np.array([])
    ty = np.clip(tr_xy[1][np.isfinite(tr_xy[1])], 0, clip.height) if tr_xy else np.array([])
    px = [x.min(), x.max()] + ([tx.min(), tx.max()] if len(tx) else [])
    py = [y.min(), y.max()] + ([ty.min(), ty.max()] if len(ty) else [])
    m = 12
    cx0 = int(min(max(0, min(px) - bw / 2 - m), clip.width - 1))
    cy0 = int(min(max(0, min(py) - bh / 2 - m), clip.height - 1))
    cx1 = int(max(cx0 + 1, min(clip.width, max(px) + bw / 2 + m)))
    cy1 = int(max(cy0 + 1, min(clip.height, max(py) + bh / 2 + m)))
    frames = analysis.decode_frames(clip, [int(idx[k]) for k in pick], (cx0, cy0, cx1 - cx0, cy1 - cy0))
    tiles = []
    for k in pick:
        f = int(idx[k])
        img = frames[f].copy()
        p0 = (int(round(x[k] - bw / 2 - cx0)), int(round(y[k] - bh / 2 - cy0)))
        cv2.rectangle(img, p0, (p0[0] + bw, p0[1] + bh), (0, 220, 0) if ok[k] else (0, 0, 255), 1)
        if tr_xy and np.isfinite(tr_xy[0][k]) and np.isfinite(tr_xy[1][k]):
            qx, qy = float(tr_xy[0][k]) - cx0, float(tr_xy[1][k]) - cy0
            if -16 <= qx <= img.shape[1] + 16 and -16 <= qy <= img.shape[0] + 16:
                cv2.drawMarker(img, (int(round(qx)), int(round(qy))), (255, 0, 255), cv2.MARKER_CROSS, 13, 1)
        label = f"f{f} {clip.t_video[f] * 1000:.0f}ms"
        if w["t_key"] is not None:
            label += f" {(clip.t_video[f] - w['t_key']) * 1000:+.0f}"
        tiles.append({"img": img, "label": label, "border": None})
    sheet = render.filmstrip(tiles, zoom=spec.get("zoom"), max_pixels=int(spec["strip_tokens"] * config.pixels_per_token()))
    path = clip.folder / f"trackstrip_{w['file_id']}_{stamp}.png"
    size = render.save(path, sheet)
    return {"path": str(path), "frames": [int(idx[k]) for k in pick], "size": size,
            "tokens": render.approx_tokens(*size), "crop_px": [cx0, cy0, cx1 - cx0, cy1 - cy0],
            "legend": "green box = tracked region (red = lost on that frame)"
                      + ("; magenta cross = position from the app trace" if tr_xy else "")}


def _onion(clip, w, box, idx, x, y, stamp, count):
    pick = _down(len(idx), int(min(16, max(3, count))))
    m = 12
    cx0 = int(min(max(0, x.min() - box[2] / 2 - m), clip.width - 1))
    cy0 = int(min(max(0, y.min() - box[3] / 2 - m), clip.height - 1))
    cx1 = int(max(cx0 + 1, min(clip.width, x.max() + box[2] / 2 + m)))
    cy1 = int(max(cy0 + 1, min(clip.height, y.max() + box[3] / 2 + m)))
    got = analysis.decode_frames(clip, [int(idx[k]) for k in pick], (cx0, cy0, cx1 - cx0, cy1 - cy0))
    frames = [got[f] for f in sorted(got)]
    img = render.onion(frames, max_side=560)
    path = clip.folder / f"onion_{w['file_id']}_{stamp}.png"
    size = render.save(path, img)
    return {"path": str(path), "frames": [int(idx[k]) for k in pick], "size": size,
            "tokens": render.approx_tokens(*size), "crop_px": [cx0, cy0, cx1 - cx0, cy1 - cy0],
            "legend": "still background with each sampled frame's moving parts on top: earliest faint, latest solid"}


# --------------------------------------------------------------------------- pictures without tracking

def picture(clip: Clip, spec: dict, event_log: dict | None = None) -> dict:
    """kind "kymograph": sample a line on every frame of the window and stack the samples over time.
    kind "onion": composite N frames of a region with fading. See the tool docstring."""
    if not isinstance(spec, dict):
        raise UsageError('spec must be an object: {"kind": "kymograph" | "onion", ...}')
    app = analysis.load_event_log(clip, event_log) if event_log else None
    kind = spec.get("kind", "kymograph")
    if kind not in ("kymograph", "onion"):
        raise UsageError('kind must be "kymograph" or "onion"')
    if not clip.n:
        raise analysis.no_frames(clip)
    w = analysis.normalize_window(clip, {**spec, "expected": "any"}, 0, app)
    if w["problems"]:
        return {"verdict": "capture_problem", "reason": "; ".join(p["problem"] for p in w["problems"]),
                "advice": [p["advice"] for p in w["problems"]]}
    i0, i1 = w["i0"], w["i1"]
    if i1 < i0:
        return {"verdict": "no_frames", "reason": "no frame in that time window (the window did not redraw)"}
    stamp = int(time.time() * 1000) % 10 ** 9
    markers = _markers(clip, w)
    for m in spec.get("markers") or []:
        if not isinstance(m, dict):
            raise UsageError('each marker is {"ms": n, "label"} or {"keyframe": {...}, "label"}')
        if "ms" in m:
            markers.append({"ms": validate.number(m["ms"], "markers.ms"), "label": m.get("label", "")})
        elif "keyframe" in m:
            markers.append({"ms": resolve_keyframe(clip, m["keyframe"], app)["video_s"] * 1000,
                            "label": m.get("label", "")})
    if kind == "kymograph":
        line = spec.get("line")
        if not isinstance(line, (list, tuple)) or len(line) != 4:
            raise UsageError("kymograph needs line [x0, y0, x1, y1] as fractions of the frame (one end to the other)")
        line = validate.numbers(line, "line", 4, 0, 1)      # fractions: the line lies inside the frame
        p0 = np.array([line[0] * clip.width, line[1] * clip.height], float)
        p1 = np.array([line[2] * clip.width, line[3] * clip.height], float)
        length = float(np.hypot(*(p1 - p0)))
        L = int(min(MAX_LINE_SAMPLES, max(8, round(length))))
        thick = validate.integer(spec.get("thickness_px"), "thickness_px", 1, MAX_LINE_THICKNESS, default=3, clamp=True)
        d = (p1 - p0) / max(length, 1e-9)
        nrm = np.array([-d[1], d[0]])
        u = np.linspace(0, 1, L)
        rows, idx = [], []
        # the picture has a few hundred rows: a long window is sampled evenly, never held whole in memory
        take = list(range(i0, i1 + 1))
        if len(take) > MAX_KYMO_FRAMES:
            take = [int(v) for v in np.unique(np.round(np.linspace(i0, i1, MAX_KYMO_FRAMES)).astype(int))]
        for i, img in clip.decode(take):
            acc = np.zeros((L, 3), np.float32)
            for k in range(thick):
                off = (k - (thick - 1) / 2) * nrm
                mx = (p0[0] + u * (p1[0] - p0[0]) + off[0]).astype(np.float32)[None, :]
                my = (p0[1] + u * (p1[1] - p0[1]) + off[1]).astype(np.float32)[None, :]
                acc += cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
            rows.append((acc / thick).astype(np.uint8))
            idx.append(i)
        if not rows:
            raise analysis.no_frames(clip)
        t_ms = clip.t_video[idx] * 1000
        img, scale = render.kymograph(np.stack(rows), t_ms, markers, title=str(spec.get("question") or w["id"]))
        path = clip.folder / f"kymo_{w['file_id']}_{stamp}.png"
        size = render.save(path, img)
        return {"verdict": "ok", "kind": "kymograph", "path": str(path), "size": size,
                "tokens": render.approx_tokens(*size), "frames": [i0, i1], "frames_sampled": len(idx),
                "video_ms": [round(float(t_ms[0]), 1), round(float(t_ms[-1]), 1)],
                "line_px": [round(float(v), 1) for v in (*p0, *p1)], "line_length_px": L, **scale,
                "markers": markers,
                "how_to_read": "each row is one moment, top = start of the window. A thing moving along the line "
                               "draws a slanted streak (steeper = slower), a still thing a vertical band, a "
                               "repeated frame a flat step in the streak, an oscillation a wavy streak."}
    if kind == "onion":
        if spec.get("region") is None:
            raise UsageError("onion needs a region [x, y, w, h] that covers the whole path of the moving thing")
        x, y, rw, rh = w["region_px"]
        count = validate.integer(spec.get("frames"), "frames", 3, 16, default=8, clamp=True)
        max_side = validate.integer(spec.get("max_side"), "max_side", 64, render.MAX_SIDE, default=560, clamp=True)
        pick = [int(v) for v in np.unique(np.round(np.linspace(i0, i1, count)).astype(int))]
        got = analysis.decode_frames(clip, pick, (x, y, rw, rh))
        frames = [got[f] for f in pick]
        img = render.onion(frames, max_side=max_side)
        path = clip.folder / f"onion_{w['file_id']}_{stamp}.png"
        size = render.save(path, img)
        return {"verdict": "ok", "kind": "onion", "path": str(path), "size": size,
                "tokens": render.approx_tokens(*size), "frames": pick,
                "video_ms": [round(float(clip.t_video[f]) * 1000, 1) for f in pick],
                "how_to_read": "the still background with each sampled frame's moving parts on top: earliest "
                               "faint, latest solid. Even spacing between ghosts means even speed."}
    raise UsageError('kind must be "kymograph" or "onion"')
