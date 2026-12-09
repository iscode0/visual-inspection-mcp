"""Question-driven analysis: per-frame signals, event detection, verdicts with advice, assertions, compare.

No model is involved. Every time reported comes from a frame's timestamp; every event is found
by per-frame measurements inside the caller's region:

  S[i]  share of region pixels that differ from the previous frame   (frame-to-frame change)
  B[i]  share of region pixels that differ from the window's reference frame (the frame on screen
        just before the window opens)                                 (state deviation)
  M[i]  share of region pixels matching an expected colour            (only when a colour is given)
"""
from __future__ import annotations

import json
import re
import time

import cv2
import numpy as np

from . import capture, config, inputs, motion, policy, render, validate
from .clips import Clip, ClipError, DEFAULT_TTL_S, activity, iso, resolve_keyframe
from .errors import UsageError
from .platform import plat

PIX_THR = 24                 # a pixel "differs" when any channel moves by more than this (0-255)
DEFAULT_PRE_MS = 500.0       # recommended pre-roll / post-roll around a keyframe
DEFAULT_POST_MS = 500.0
MIN_PRE_MS = 100.0           # enforced minimums (also at least 2 frame intervals)
MIN_POST_MS = 100.0
STRIP_FRAMES = (8, 16, 12)   # min, max, default frames per filmstrip
MAX_FILMSTRIPS = 3           # hard cap per call
DEFAULT_BUDGET = {"max_filmstrips": 3, "max_frames": 36, "max_tokens": 8000}
TIMELINE_ROWS = 24
GRID = (16, 12)              # whole-frame activity grid (columns, rows)
MERGE_GAP_MS = 100.0         # changing frames closer together than this belong to one motion / transition
IDENTICAL_TOL = 6            # channel differences up to this are encoder noise (measured: identical source
IDENTICAL_SHARE = 0.0003     # frames decode with up to 0.025% of pixels off by more than 6 of 255)
TYPES = ("flash", "change", "appear", "disappear", "motion", "any", "freeze")


MAX_ZOOM = 64.0              # filmstrip tile scale
MAX_WINDOW_MS = 600_000.0    # pre_ms / post_ms / offset_ms


# --------------------------------------------------------------------------- helpers shared with tracking

def file_id(window_id, index: int) -> str:
    """A window id as it goes into a file name: its position in the call, then the id reduced to
    letters, digits, "_" and "-" (40 at most). The caller's id never reaches the file system as given
    (no "..", no ":" stream names, no over-long names), and two windows never share a file."""
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", str(window_id)).strip("_")[:40]
    return f"{int(index) + 1}_{safe}" if safe else str(int(index) + 1)


def no_frames(clip: Clip) -> ClipError:
    """Why a clip's frames could not be decoded, as an error the caller can act on."""
    if not clip.n:
        return ClipError(f"clip {clip.id} has no frames")
    if not clip.video.is_file():
        return ClipError(f"the video of clip {clip.id} is no longer at {clip.video} (moved or deleted); "
                         "import it again from where it is now")
    return ClipError(f"the frames of clip {clip.id} could not be decoded from {clip.video}: the file is "
                     "damaged or not readable by FFmpeg")


def decode_frames(clip: Clip, indices, crop=None) -> dict:
    """{frame index: BGR image} for the frames asked for; every one of them, or a ClipError that says why not.
    ``crop`` (x, y, w, h) keeps only that part of each frame."""
    want = sorted({int(i) for i in indices})
    out = {}
    try:
        for i, img in clip.decode(want):
            out[i] = (img if crop is None else img[crop[1]:crop[1] + crop[3], crop[0]:crop[0] + crop[2]]).copy()
    except (StopIteration, IndexError, ValueError) as e:
        raise no_frames(clip) from e
    if len(out) != len(want):
        raise no_frames(clip)
    return out


def _budget(budget) -> tuple[dict, list[str]]:
    """The call's budget with every number checked, and what was clamped."""
    if budget is not None and not isinstance(budget, dict):
        raise UsageError('budget must be an object such as {"max_tokens": 8000}')
    bud = {**DEFAULT_BUDGET, **(budget or {})}
    degraded = []
    bud["max_filmstrips"] = validate.integer(bud["max_filmstrips"], "budget.max_filmstrips", 0)
    bud["max_frames"] = validate.integer(bud["max_frames"], "budget.max_frames", 0)
    bud["max_tokens"] = validate.number(bud["max_tokens"], "budget.max_tokens", 1)
    if bud["max_filmstrips"] > MAX_FILMSTRIPS:
        degraded.append(f"max_filmstrips {bud['max_filmstrips']} clamped to {MAX_FILMSTRIPS}")
        bud["max_filmstrips"] = MAX_FILMSTRIPS
    return bud, degraded


# --------------------------------------------------------------------------- windows

def region_to_px(clip: Clip, region) -> tuple[int, int, int, int]:
    if region is None:
        return 0, 0, clip.width, clip.height
    try:
        x, y, w, h = [float(v) for v in region]
    except Exception as e:
        raise UsageError("region must be [x, y, w, h] as fractions (0-1) of the captured frame") from e
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w < float("inf") and 0 < h < float("inf")):
        raise UsageError(f"region {region} is outside the frame; use fractions 0-1 as [x, y, w, h]")
    # a region at the far edge keeps at least its last pixel: the origin never rounds onto the frame's size
    x0 = min(clip.width - 1, int(round(x * clip.width)))
    y0 = min(clip.height - 1, int(round(y * clip.height)))
    x1 = min(clip.width, max(x0 + 1, int(round(min(x + w, 1.0) * clip.width))))
    y1 = min(clip.height, max(y0 + 1, int(round(min(y + h, 1.0) * clip.height))))
    return x0, y0, x1 - x0, y1 - y0


def normalize_window(clip: Clip, spec: dict, k: int, app_events: dict | None, default_pick: str = "only") -> dict:
    if not isinstance(spec, dict):
        raise UsageError("each window must be an object")
    exp = spec.get("expected", "any")
    exp = {"type": exp} if isinstance(exp, str) else dict(exp or {})
    typ = exp.get("type", "any")
    if typ not in TYPES:
        raise UsageError(f"expected.type must be one of {TYPES}, got {typ!r}")
    color = exp.get("colour", exp.get("color"))        # "colour" is accepted too
    if color is not None:
        if typ in ("motion", "any", "freeze") or isinstance(color, (str, bytes, dict)):
            raise UsageError("expected.colour is [r, g, b] (0-255 each) and applies to flash, change, appear, disappear")
        color = [int(round(v)) for v in validate.numbers(color, "expected.colour", 3, 0, 255)]
    wid = str(spec.get("id") or f"w{k + 1}")
    w = {
        "id": wid, "file_id": file_id(wid, k),
        "question": str(spec.get("question") or ""),
        "expected": {"type": typ, "colour": color,
                     "colour_tol": validate.integer(exp.get("colour_tol", exp.get("color_tol")), "expected.colour_tol", 0, 255, default=60),
                     "min_duration_ms": validate.number(exp.get("min_duration_ms"), "expected.min_duration_ms", 0,
                                                        MAX_WINDOW_MS, default=100.0),
                     "merge_gap_ms": validate.number(exp.get("merge_gap_ms"), "expected.merge_gap_ms", 0, MAX_WINDOW_MS,
                                                     default=MERGE_GAP_MS, clamp=True),
                     "pick": exp.get("pick", default_pick)},
        "every_nth": validate.integer(spec.get("every_nth") or None, "every_nth", 1, 10_000, default=1, clamp=True),
        "zoom": validate.number(spec["zoom"], "zoom", 0.01, MAX_ZOOM) if spec.get("zoom") else None,
        "filmstrip": bool(spec.get("filmstrip", True)),
        "cadence": bool(spec.get("cadence", False)),
        "clamped": [], "problems": [],
    }
    if w["expected"]["pick"] not in ("only", "first", "last", "nearest"):
        raise UsageError("expected.pick must be only, first, last or nearest")
    if w["expected"]["pick"] == "nearest" and spec.get("keyframe") is None:
        w["clamped"].append('expected.pick "nearest" needs a keyframe to be near to; without one the first '
                            "candidate is used")
    if not w["question"]:
        w["clamped"].append("no question given: state what you are looking for so the verdict can be judged")
    sf = validate.integer(spec.get("strip_frames") or None, "strip_frames", default=STRIP_FRAMES[2])
    w["strip_frames"] = min(STRIP_FRAMES[1], max(STRIP_FRAMES[0], sf))
    if w["strip_frames"] != sf:
        w["clamped"].append(f"strip_frames {sf} clamped to {w['strip_frames']} (allowed {STRIP_FRAMES[0]}-{STRIP_FRAMES[1]})")
    w["region_px"] = region_to_px(clip, spec.get("region"))
    w["region"] = [round(w["region_px"][0] / clip.width, 4), round(w["region_px"][1] / clip.height, 4),
                   round(w["region_px"][2] / clip.width, 4), round(w["region_px"][3] / clip.height, 4)]

    key = spec.get("keyframe")
    if key is None:
        w.update(keyframe=None, pre_ms=None, post_ms=None, t0=0.0, t1=clip.duration, t_key=None)
    else:
        kf = resolve_keyframe(clip, key, app_events)
        off = validate.number(spec.get("offset_ms") or None, "offset_ms", -MAX_WINDOW_MS, MAX_WINDOW_MS, default=0.0)
        if off:
            kf["video_s"] = round(kf["video_s"] + off / 1000, 4)
            kf["offset_ms_applied"] = off
            kf["frame"] = clip.frame_at(kf["video_s"])
            kf["wall"] = iso(clip.wall_of_video(kf["video_s"]))
            kf["inside_clip"] = bool(0 <= kf["video_s"] <= clip.duration + clip.nominal_interval)
        hw = spec.get("half_width_ms")
        hw = validate.number(hw, "half_width_ms", 0, MAX_WINDOW_MS) if hw is not None else None
        pre = validate.number(spec.get("pre_ms"), "pre_ms", None, MAX_WINDOW_MS, default=hw if hw is not None else DEFAULT_PRE_MS)
        post = validate.number(spec.get("post_ms"), "post_ms", None, MAX_WINDOW_MS, default=hw if hw is not None else DEFAULT_POST_MS)
        floor = 2000 * clip.nominal_interval
        for name, val, mn in (("pre_ms", pre, max(MIN_PRE_MS, floor)), ("post_ms", post, max(MIN_POST_MS, floor))):
            if val < mn:
                w["clamped"].append(f"{name} {val:g} raised to the minimum {mn:g} "
                                    f"(at least {MIN_PRE_MS:g} ms and 2 frame intervals)")
                val = mn
            w[name] = round(val, 1)
        w.update(keyframe=kf, t_key=kf["video_s"],
                 t0=kf["video_s"] - w["pre_ms"] / 1000, t1=kf["video_s"] + w["post_ms"] / 1000)
        if not kf["inside_clip"]:
            w["problems"].append({
                "problem": f"keyframe at video {kf['video_s']:.3f} s is outside the clip (0-{clip.duration:.3f} s)",
                "advice": {"action": "fix_capture",
                           "detail": "pick a keyframe inside the clip, or record again so that the moment "
                                     "is covered (a replay buffer saves the seconds before a trigger)"}})
        elif w["t0"] < -1e-6 or w["t1"] > clip.duration + clip.nominal_interval:
            w["clamped"].append("window extends past the clip and was cut at the clip edge: "
                                "part of the pre-roll or post-roll was not recorded")
    t = clip.t_video
    w["i0"] = int(np.searchsorted(t, w["t0"] - 1e-9, side="left"))
    w["i1"] = int(np.searchsorted(t, w["t1"] + 1e-9, side="right")) - 1
    w["ref"] = max(w["i0"] - 1, 0)
    return w


# --------------------------------------------------------------------------- scan (one decode pass)

def scan(clip: Clip, wins: list[dict]) -> dict:
    """Decode every frame once and measure S (per region), B (per window), M (per region+colour), grid."""
    n = clip.n
    if n == 0:
        raise no_frames(clip)
    regs = {w["region_px"] for w in wins}
    S = {r: np.zeros(n) for r in regs}
    cols = {}
    for w in wins:
        c = w["expected"]["colour"]
        if c is not None:
            cols[(w["region_px"], tuple(c), w["expected"]["colour_tol"])] = np.zeros(n)
    B = [np.full(n, np.nan) for _ in wins]
    refs: list = [None] * len(wins)
    G = np.zeros((n, GRID[1], GRID[0]), np.float32)
    luma = np.zeros(n)
    kind = np.full(n, 2, np.int8)     # per frame vs the previous one: 0 identical, 1 changed only slightly, 2 changed
    prev = None
    count = 0
    for i, frame in clip.decode():
        if i >= n:
            break
        count += 1
        luma[i] = float(frame[::4, ::4].mean())
        if prev is not None:
            d = cv2.absdiff(frame, prev)
            ch = cv2.inRange(d, (0, 0, 0), (PIX_THR,) * 3) == 0       # True where the pixel changed
            if not ch.any():
                off = cv2.countNonZero(cv2.inRange(d, (0, 0, 0), (IDENTICAL_TOL,) * 3)) < d.shape[0] * d.shape[1] * (1 - IDENTICAL_SHARE)
                kind[i] = 1 if off else 0
            else:
                G[i] = cv2.resize(ch.astype(np.float32), GRID, interpolation=cv2.INTER_AREA)
                for (x, y, rw, rh) in regs:
                    S[(x, y, rw, rh)][i] = ch[y:y + rh, x:x + rw].mean()
        for (r, c, tol), arr in cols.items():
            x, y, rw, rh = r
            bgr = np.array(c[::-1], int)
            m = cv2.inRange(frame[y:y + rh, x:x + rw], np.clip(bgr - tol, 0, 255).astype(np.uint8),
                            np.clip(bgr + tol, 0, 255).astype(np.uint8))
            arr[i] = m.mean() / 255.0
        for k, w in enumerate(wins):
            x, y, rw, rh = w["region_px"]
            if i == w["ref"]:
                refs[k] = frame[y:y + rh, x:x + rw].copy()
                B[k][i] = 0.0
            elif w["i0"] <= i <= w["i1"] and refs[k] is not None:
                d = cv2.absdiff(frame[y:y + rh, x:x + rw], refs[k])
                B[k][i] = 1.0 - cv2.inRange(d, (0, 0, 0), (PIX_THR,) * 3).mean() / 255.0
        prev = frame
    if count == 0:
        raise no_frames(clip)
    if count != n:
        raise ClipError(f"decoded {count} frames but the time table has {n}; the clip is damaged")
    kind[0] = 2
    clip.health["duplicate_frames"] = int((kind == 0).sum())
    clip.health["low_change_frames"] = int((kind == 1).sum())
    clip.health["frame_change_note"] = (
        "duplicate_frames: frames with no visible difference from the one before (at most "
        f"{IDENTICAL_SHARE * 100:.2f}% of pixels off by more than {IDENTICAL_TOL}/255, the encoder's noise). The "
        "app presented the same picture again; the capture never repeats a frame by itself. "
        "low_change_frames: frames that did change, but nowhere by more than "
        f"{PIX_THR}/255, e.g. a slow fade or a sub-pixel move; event detection ignores them.")
    clip.health["change_cadence"] = motion.cadence(kind == 2, clip.t_video)
    clip.health["black_frame_share"] = round(float((luma < 3).mean()), 3)
    return {"S": S, "B": B, "M": cols, "G": G, "luma": luma, "kind": kind}


# --------------------------------------------------------------------------- detection

def group_runs(mask: np.ndarray, base: int, merge_gap: int = 0) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for j in np.flatnonzero(mask):
        g = int(j) + base
        if out and g - out[-1][1] <= merge_gap + 1:
            out[-1][1] = g
        else:
            out.append([g, g])
    return [(a, b) for a, b in out]


def _runs_by_time(mask: np.ndarray, base: int, t: np.ndarray, gap_s: float) -> list[list[int]]:
    """Group the True frames into runs: a frame joins the run before it when it follows the run's last
    True frame directly or within ``gap_s`` seconds. Returns each run as the list of its True frames."""
    out: list[list[int]] = []
    for j in np.flatnonzero(mask):
        g = int(j) + base
        if out and (g - out[-1][-1] == 1 or t[g] - t[out[-1][-1]] <= gap_s + 1e-9):
            out[-1].append(g)
        else:
            out.append([g])
    return out


def _window_health(clip: Clip, w: dict) -> dict:
    i0, i1 = w["i0"], w["i1"]
    t = clip.t_video
    nf = max(0, i1 - i0 + 1)
    h = {"frames": nf, "fps_in_window": None, "longest_gap_ms": None,
         "minimized_share": 0.0, "occluded_share": 0.0}
    if nf > 1:
        act = activity(t, i0, i1)
        h["fps_in_window"] = round((nf - 1) / max(t[i1] - t[i0], 1e-9), 1)
        h["fps_active"], h["idle_share"] = act["fps_active"], act["idle_share"]
        h["longest_gap_ms"] = round(float(np.diff(t[i0:i1 + 1]).max() * 1000), 1)
    if clip.states and clip.has_wall:
        st = np.array(clip.states, float)
        w0 = clip.t_wall[0]
        sel = st[(st[:, 0] >= w0 + w["t0"] - 0.25) & (st[:, 0] <= w0 + w["t1"] + 0.25)]
        if len(sel):
            h["minimized_share"] = round(float(sel[:, 1].mean()), 3)
            h["occluded_share"] = round(float(sel[:, 2].mean()), 3)
            if (sel[:, 3] == 0).any():
                h["window_closed"] = True
    return h


def detect(clip: Clip, w: dict, k: int, sig: dict) -> dict:
    """Judge one window against its expected event. Returns the window's result object."""
    t = clip.t_video
    n = clip.n
    i0, i1, ref = w["i0"], w["i1"], w["ref"]
    exp = w["expected"]
    typ = exp["type"]
    x, y, rw, rh = w["region_px"]
    area = rw * rh
    S = sig["S"][w["region_px"]]
    base = max(12.0 / area, 0.0005)
    noise = float(np.median(S[1:])) if n > 1 else 0.0
    thr_s = base                       # frame-to-frame change: fixed floor, so steady motion still counts
    thr_b = max(base, 3 * noise)       # deviation from the reference: raised when the region is busy
    busy = noise > 4 * base
    nominal = clip.nominal_interval
    change_driven = bool(clip.source.get("change_driven"))
    t_key = w["t_key"]
    wh = _window_health(clip, w)
    problems = list(w["problems"])

    if wh["minimized_share"] > 0.05:
        problems.append({"problem": f"the window was minimized for {wh['minimized_share'] * 100:.0f}% of this "
                                    "time window, and Windows does not render minimized windows",
                         "advice": {"action": "fix_capture",
                                    "detail": "restore it with list_windows(target, action='restore_no_focus') "
                                              "and record again"}})
    if wh.get("window_closed") and w["keyframe"] is not None:   # whole-clip searches just end there
        problems.append({"problem": "the target window closed during this time window",
                         "advice": {"action": "fix_capture", "detail": "record again with the window open"}})
    if clip.health.get("black_frame_share", 0) > 0.95:
        problems.append({"problem": "almost every frame is black: the window's surface was not capturable "
                                    "(protected content, exclusive fullscreen, or minimized)",
                         "advice": {"action": "fix_capture", "detail": "check the window with preview first"}})

    gap_s = exp["merge_gap_ms"] / 1000

    def ev(kind: str, a: int, b: int, peak: float, thr: float, frames: list[int] | None = None) -> dict:
        gap_prev = (t[a] - t[a - 1]) * 1000 if a > 0 else None
        unc = None if gap_prev is None else (min(gap_prev, nominal * 1000) if change_driven else gap_prev)
        e = {
            "kind": kind, "onset_frame": int(a), "onset_video_ms": round(t[a] * 1000, 1),
            "onset_wall": iso(clip.wall_of_video(t[a])),
        }
        if kind == "change":
            # A lasting change is still there when the window ends, so it has no duration of its own.
            # What can be measured is how long the region kept changing after the onset.
            run = [a]
            for j in range(a + 1, i1 + 1):
                if S[j] > thr_s:
                    if j - run[-1] == 1 or t[j] - t[run[-1]] <= gap_s + 1e-9:
                        run.append(j)
                    else:
                        break
            e.update(transition_ms=round(float(t[run[-1]] - t[a]) * 1000, 1), transition_frames=len(run),
                     settled_frame=int(run[-1]), settled_video_ms=round(float(t[run[-1]]) * 1000, 1),
                     still_present_at_window_end=True,
                     window_end_after_onset_ms=round(float(w["t1"] - t[a]) * 1000, 1))
        elif kind in ("motion", "change_blip"):
            # motion runs from its first changing frame to its last one; the next frame may arrive much
            # later (the window stops redrawing), so the end is the last changing frame itself
            fr = frames or list(range(a, b + 1))
            e.update(last_frame=int(b), end_video_ms=round(float(t[b]) * 1000, 1),
                     duration_ms=round(float(t[b] - t[a]) * 1000, 1), duration_frames=int(b - a + 1),
                     changing_frames=len(fr))
            pauses = [{"after_frame": int(p), "video_ms": round(float(t[p]) * 1000, 1),
                       "duration_ms": round(float(t[q] - t[p]) * 1000, 1)}
                      for p, q in zip(fr, fr[1:]) if (t[q] - t[p]) > max(2.5 * nominal, 0.03)]
            if pauses:
                e["pauses"] = pauses[:8]
                e["pause_note"] = ("the region stopped changing briefly inside this motion; that is typical of "
                                   "a turning point such as a spring's overshoot peak. Use the track tool for "
                                   "the position curve and the overshoot.")
        else:
            end_t = t[b + 1] if b + 1 < n else None     # shown until the next frame replaces it
            e.update(last_frame=int(b), end_video_ms=None if end_t is None else round(end_t * 1000, 1),
                     duration_ms=None if end_t is None else round((end_t - t[a]) * 1000, 1),
                     duration_frames=int(b - a + 1))
        e.update({
            "offset_from_keyframe_ms": None if t_key is None else round((t[a] - t_key) * 1000, 1),
            "offset_from_keyframe_frames": None if t_key is None else int(a - w["keyframe"]["frame"]),
            "onset_uncertainty_ms": None if unc is None else round(unc, 1),
            "strength": round(float(peak), 5), "threshold": round(float(thr), 5),
            "strong": bool(peak >= 2 * thr),
        })
        return e

    cands: list[dict] = []
    others: list[dict] = []
    level = None
    thr_x = thr_s
    precondition = None
    have = i1 >= i0
    if have and typ in ("flash", "change", "appear", "disappear"):
        if exp["colour"] is not None:
            M = sig["M"][(w["region_px"], tuple(exp["colour"]), exp["colour_tol"])]
            thr_x = max(12.0 / area, 0.002)
            level = M
            present_at_start = M[ref] > thr_x
            if typ == "disappear":
                if not present_at_start:
                    precondition = f"the colour {exp['colour']} is not in the region when the window opens (f{ref})"
                on = M[i0:i1 + 1] <= thr_x
                peak_of = lambda a, b: float(M[ref] - M[a:b + 1].min())  # noqa: E731
            else:
                if present_at_start:
                    precondition = f"the colour {exp['colour']} is already in the region when the window opens (f{ref})"
                on = M[i0:i1 + 1] > thr_x
                peak_of = lambda a, b: float(M[a:b + 1].max())  # noqa: E731
        else:
            level = sig["B"][k]
            thr_x = thr_b
            on = np.nan_to_num(level[i0:i1 + 1]) > thr_x
            peak_of = lambda a, b: float(np.nanmax(level[a:b + 1]))  # noqa: E731
        if precondition is None:
            for a, b in group_runs(on, i0):
                kind = "flash" if b < i1 else "change"
                e = ev(kind, a, b, peak_of(a, b), thr_x)
                (cands if (kind == "flash") == (typ == "flash") else others).append(e)
    elif have and typ in ("motion", "any"):
        for fr in _runs_by_time(S[i0:i1 + 1] > thr_s, i0, t, gap_s):
            a, b = fr[0], fr[-1]
            e = ev("motion" if len(fr) >= 3 else "change_blip", a, b, float(S[a:b + 1].max()), thr_s, fr)
            (cands if typ == "any" or e["kind"] == "motion" else others).append(e)
    elif have and typ == "freeze":
        ch = [int(j) + i0 for j in np.flatnonzero(S[i0:i1 + 1] > thr_s)]
        still = [round((t[b] - t[a]) * 1000, 1) for a, b in zip(ch, ch[1:])]
        for a, b in zip(ch, ch[1:]):
            if (t[b] - t[a]) * 1000 >= exp["min_duration_ms"]:
                e = ev("freeze", a, b - 1, 1.0, 0.5)
                e["note"] = "content did not change from onset_frame until end_video_ms"
                cands.append(e)

    # ---- verdict
    advice: list[dict] = []
    primary = None
    if problems:
        verdict = "capture_problem"
        reason = "; ".join(p["problem"] for p in problems)
        advice = [p["advice"] for p in problems]
    elif precondition:
        verdict, reason = "ambiguous", precondition
        advice.append({"action": "widen_window", "pre_ms": round((w["pre_ms"] or 0) * 2 + 200),
                       "detail": "open the window earlier so it starts before the event"})
    elif cands:
        pick = exp["pick"]
        if pick == "only" and len(cands) > 1:
            verdict = "ambiguous"
            reason = (f"{len(cands)} candidate {typ} events in the window at frames "
                      f"{[c['onset_frame'] for c in cands]}; cannot tell which one the question means")
            advice.append({"action": "narrow_window",
                           "detail": "use a smaller half_width_ms around the intended one, crop the region "
                                     "tighter, or set expected.pick to first, last or nearest"})
        else:
            if pick == "last":
                primary = cands[-1]
            elif pick == "nearest" and t_key is not None:
                primary = min(cands, key=lambda c: abs(c["offset_from_keyframe_ms"]))
            else:
                primary = cands[0]
            a = primary["onset_frame"]
            edge = t_key is not None and a > 0 and (
                (t[a] - w["t0"]) < 1.5 * nominal
                or (a <= i0 + 1 and S[ref] > thr_s and w["t0"] - t[ref] < 2 * nominal))
            if edge:
                verdict = "ambiguous"
                reason = (f"a {primary['kind']} begins right as the window opens (f{a}), so the "
                          "build-up before it is not covered")
                advice.append({"action": "widen_window", "pre_ms": round(w["pre_ms"] * 2 + 200),
                               "detail": "raise pre_ms so the window opens before the event"})
            elif not primary["strong"]:
                verdict = "ambiguous"
                reason = (f"a weak {primary['kind']} at f{a}: {primary['strength'] * 100:.2f}% of the region's "
                          f"pixels, close to the detection threshold {primary['threshold'] * 100:.2f}%")
                advice.append({"action": "crop_tighter",
                               "detail": f"the region is {rw}x{rh} px; crop it to the part that changes"})
            else:
                verdict = "found"
                reason = (f"{primary['kind']} at f{a} ({primary['onset_video_ms']} ms"
                          + (f", {primary['offset_from_keyframe_ms']:+} ms from the keyframe" if t_key is not None else "")
                          + (f", lasting {primary['duration_ms']} ms / {primary['duration_frames']} frames"
                             if primary["kind"] in ("flash", "motion", "freeze") and primary.get("duration_ms") is not None else "")
                          + (f", with {len(primary['pauses'])} brief pause(s) inside it" if primary.get("pauses") else "")
                          + (f", settled after {primary['transition_ms']} ms" if primary["kind"] == "change" else "")
                          + ")")
    elif others:
        verdict = "ambiguous"
        o = others[0]
        if typ == "flash":
            reason = (f"expected a flash, but a change began at f{o['onset_frame']} ({o['onset_video_ms']} ms) "
                      "and is still there on the last frame of the window")
            advice.append({"action": "widen_window", "post_ms": round((w["post_ms"] or 0) * 2 + 200),
                           "detail": "raise post_ms if the flash outlasts the window, or expect 'change'"})
        elif typ == "motion":
            reason = (f"expected motion (3+ changing frames in a row), found only {len(others)} short change(s) "
                      f"at frames {[e['onset_frame'] for e in others]}")
            advice.append({"action": "raise_fps", "detail": "short motion needs more frames; raise capture fps, "
                                                            "or expect 'flash' or 'any'"})
        else:
            reason = (f"expected a lasting change, but the region returned to its starting state after "
                      f"a {o['duration_ms']} ms flash at f{o['onset_frame']}")
            advice.append({"action": "change_expected", "detail": "expect 'flash', or widen post_ms if the "
                                                                  "lasting change comes later"})
    elif typ == "freeze":
        lo, hi = (round(w["t0"] * 1000), round(w["t1"] * 1000))
        if not have or len(ch) < 2:
            verdict = "ambiguous"
            reason = (f"the region is still for all of {lo}-{hi} ms" + (" except one change" if have and ch else "")
                      + ", so a freeze cannot be bounded: it may simply be idle, or frozen for longer than the window")
            advice.append({"action": "widen_window", "pre_ms": round((w["pre_ms"] or 0) * 2 + 500),
                           "post_ms": round((w["post_ms"] or 0) * 2 + 500),
                           "detail": "widen until the window holds a change before and after the still span"})
        else:
            verdict = "not_found"
            reason = (f"no still span of {exp['min_duration_ms']:g} ms or more between {lo} and {hi} ms; "
                      f"the longest gap between changes is {max(still)} ms")
            advice.append({"action": "change_expected",
                           "detail": "lower expected.min_duration_ms if a shorter hitch counts as a freeze"})
    else:
        verdict = "not_found"
        lo, hi = (round(w["t0"] * 1000), round(w["t1"] * 1000))
        if not have:
            reason = (f"no frame was delivered between {lo} and {hi} ms: the window did not redraw, "
                      "so nothing changed on screen in that time")
        else:
            reason = f"no {typ} in the region between {lo} and {hi} ms ({wh['frames']} frames checked)"
        outside = np.flatnonzero(S > thr_s)
        outside = outside[(outside < i0) | (outside > i1)]
        if len(outside):
            centre = t_key if t_key is not None else (w["t0"] + w["t1"]) / 2
            j = int(outside[np.argmin(np.abs(t[outside] - centre))])
            by = round((t[j] - centre) * 1000)
            reason += f"; the nearest change in the region is at f{j} ({t[j] * 1000:.0f} ms), {by:+} ms away"
            advice.append({"action": "shift_window", "by_ms": by, "keyframe": {"video_s": round(float(t[j]), 4)},
                           "detail": "move the keyframe there, or widen the window to include it"})
        if have:
            act = sig["G"][i0:i1 + 1].max(axis=0) > 0.02
            if act.any():
                ys, xs = np.nonzero(act)
                bx = [xs.min() / GRID[0], ys.min() / GRID[1],
                      (xs.max() + 1 - xs.min()) / GRID[0], (ys.max() + 1 - ys.min()) / GRID[1]]
                r = w["region"]
                ix = max(0, min(bx[0] + bx[2], r[0] + r[2]) - max(bx[0], r[0]))
                iy = max(0, min(bx[1] + bx[3], r[1] + r[3]) - max(bx[1], r[1]))
                if ix * iy < 0.5 * bx[2] * bx[3]:
                    advice.append({"action": "move_region", "region": [round(float(v), 3) for v in bx],
                                   "detail": "the frame did change during this window, but mostly outside "
                                             "your region; this box bounds the change"})
            peak = float(np.nanmax(level[i0:i1 + 1])) if level is not None else float(S[i0:i1 + 1].max())
            if peak >= 0.25 * thr_x and area / (clip.width * clip.height) > 0.02:
                advice.append({"action": "crop_tighter",
                               "detail": f"a faint change touched {peak * 100:.3f}% of the region "
                                         f"({area / (clip.width * clip.height) * 100:.0f}% of the frame); "
                                         "crop the region to where the event should be"})
        if busy and level is not None and exp["colour"] is None:
            advice.append({"action": "crop_tighter",
                           "detail": f"the region changes on most frames (typically {noise * 100:.2f}% of its pixels), "
                                     f"which raises the detection threshold to {thr_b * 100:.2f}%; crop to a calmer "
                                     "area or give expected.colour"})
        if min(rw, rh) < 24:
            advice.append({"action": "raise_resolution",
                           "detail": f"the region is only {rw}x{rh} px; record at a higher resolution "
                                     "(larger max_width or a bigger window)"})
        refresh = clip.health.get("display_refresh_hz")
        if typ == "flash" and refresh and clip.source.get("fps", 0) < refresh:
            advice.append({"action": "raise_fps",
                           "detail": f"recorded at {clip.source['fps']:g} fps on a {refresh} Hz display: a flash "
                                     f"shorter than {nominal * 1000:.1f} ms can fall between frames"})
        if not advice:
            advice.append({"action": "widen_window",
                           "detail": "the region never changes anywhere in this clip: check the region with "
                                     "preview, or the event did not happen while recording"})

    # ---- compact timeline of the window (runs of equal state)
    timeline = []
    if have:
        dev = (np.nan_to_num(level[i0:i1 + 1]) > thr_x) if level is not None else np.zeros(i1 - i0 + 1, bool)
        chg = S[i0:i1 + 1] > thr_s
        state = dev.astype(int) * 2 + chg.astype(int)
        a = 0
        for j in range(1, len(state) + 1):
            if j == len(state) or state[j] != state[a]:
                row = {"frames": [i0 + a, i0 + j - 1],
                       "ms": [round(t[i0 + a] * 1000, 1), round(t[i0 + j - 1] * 1000, 1)],
                       "changing": bool(chg[a])}
                if level is not None:
                    row["deviates_from_start"] = bool(dev[a])
                    row["level"] = round(float(np.nanmean(level[i0 + a:i0 + j])), 4)
                timeline.append(row)
                a = j
    truncated = len(timeline) > TIMELINE_ROWS
    extra = {}
    if w["cadence"] and have:
        # rhythm of the region's frame-to-frame change: periodic repeats and their frequency
        seg_t, seg_s = t[i0:i1 + 1], S[i0:i1 + 1]
        sp = motion.spectrum(seg_t, seg_s * 100, detrend_s=0.25, min_amp=0.0, unit="% of region px", max_peaks=3)
        sp.pop("_freqs", None), sp.pop("_spec", None)
        peaks = [p for p in sp.get("peaks", []) if p["amplitude"] > 0][:3]
        extra["cadence"] = {
            "pattern": motion.cadence(seg_s > thr_s, seg_t),
            "changed_share": round(float((seg_s > thr_s).mean()), 3),
            "change_spectrum": {"applicable": sp.get("applicable", False), "peaks": peaks,
                                "sample_rate_hz": sp.get("sample_rate_hz"),
                                "note": "spectrum of the share of region pixels that change from frame to frame; "
                                        "a peak at f Hz means the amount of change rises and falls f times a second"},
        }
    return {
        **extra,
        "id": w["id"], "question": w["question"],
        "expected": {kk: v for kk, v in exp.items() if v is not None},
        "verdict": verdict, "reason": reason, "advice": advice,
        "keyframe": w["keyframe"],
        "window": {"video_ms": [round(w["t0"] * 1000, 1), round(w["t1"] * 1000, 1)],
                   "wall": [iso(clip.wall_of_video(w["t0"])), iso(clip.wall_of_video(w["t1"]))],
                   "frames": [i0, i1] if have else None, "pre_ms": w["pre_ms"], "post_ms": w["post_ms"],
                   "clamped": w["clamped"]},
        "region": {"rel": w["region"], "px": list(w["region_px"]),
                   "share_of_frame": round(area / (clip.width * clip.height), 4)},
        "event": primary, "candidates": cands if len(cands) > 1 else [], "other_activity": others[:6],
        "timeline": timeline[:TIMELINE_ROWS], "timeline_truncated": truncated,
        "window_health": wh, "filmstrip": None,
    }


# --------------------------------------------------------------------------- event log (app time)

def load_event_log(clip: Clip, spec: dict) -> dict:
    """Map an app event log onto wall-clock time.

    spec = {"path": str, "clock": "wall"|"app", "time_field": "t_wall", "name_field": "name",
            "unit": "s"|"ms" (default: guessed), "sync": {"event": name, "region": [...], "expected": {...}}}
    clock "wall": the log's times are epoch wall-clock times (e.g. Date.now() in a page).
    clock "app":  the log's times are on the app's own clock; ``sync`` names a log event that is visible
                  in the video (a one-frame flash is ideal). The tool finds it and derives the offset.
    """
    if isinstance(spec, dict) and spec.get("feed"):      # an events feed (feed tool): already on the wall clock
        from .feeds.store import events_by_name
        if not clip.has_wall:
            raise ClipError(f"capture {clip.id} has no wall-clock times, so events of a feed cannot be placed on it")
        return events_by_name(str(spec["feed"]))
    if not isinstance(spec, dict) or not spec.get("path"):
        raise UsageError('event_log needs {"path": file} (a JSON list, {"events": [...]} or JSON lines) or {"feed": id} '
                         "(an events feed)")
    rows = inputs.read_rows(spec["path"], "event log", ("events",))
    tf, nf = spec.get("time_field", "t_wall"), spec.get("name_field", "name")
    clock = spec.get("clock", "wall")
    if clock not in ("wall", "app"):
        raise UsageError('event_log.clock must be "wall" or "app"')
    ev = []
    for r in rows:
        if not isinstance(r, dict) or tf not in r or nf not in r:
            raise ClipError(f"event log rows need fields {nf!r} and {tf!r}; "
                            f"got {sorted(map(str, r))[:12] if isinstance(r, dict) else type(r).__name__}")
        try:
            v = float(r[tf])
        except (TypeError, ValueError):
            v = float("nan")
        if not np.isfinite(v):
            raise ClipError(f"event log field {tf!r} must be a number, got {r[tf]!r} (event {str(r[nf])[:40]!r})")
        unit = spec.get("unit") or ("ms" if clock == "wall" and v > 1e11 else "s")
        ev.append((str(r[nf]), v / 1000 if unit == "ms" else v))
    mapping = {"method": "shared_wall_clock", "offset_s": 0.0}
    if clock == "app":
        sync = spec.get("sync")
        if not sync or "event" not in sync:
            raise UsageError('clock "app" needs sync: {"event": <name of a log event visible in the video>}')
        app_t = next((tt for nm, tt in ev if nm == sync["event"]), None)
        if app_t is None:
            raise ClipError(f"sync event {sync['event']!r} is not in the log")
        w = normalize_window(clip, {"id": "sync", "question": "sync marker", "region": sync.get("region"),
                                    "expected": sync.get("expected", {"type": "flash", "pick": "first"})}, 0, None,
                             default_pick="first")
        res = detect(clip, w, 0, scan(clip, [w]))
        if res["verdict"] != "found":
            raise ClipError(f"sync marker not found in the video ({res['verdict']}: {res['reason']})")
        e = res["event"]
        wall_sync = float(clip.t_wall[e["onset_frame"]]) if clip.has_wall else e["onset_video_ms"] / 1000
        off = wall_sync - app_t
        mapping = {"method": "sync_marker", "sync_event": sync["event"], "sync_frame": e["onset_frame"],
                   "sync_video_ms": e["onset_video_ms"], "offset_s": round(off, 6),
                   "uncertainty_ms": e["onset_uncertainty_ms"]}
        ev = [(nm, tt + off) for nm, tt in ev]
    by: dict[str, list[float]] = {}
    for nm, tt in ev:
        by.setdefault(nm, []).append(tt)
    return {"by_name": by, "mapping": {**mapping, "events": len(ev), "path": str(policy.path(spec["path"], "read"))}}


# --------------------------------------------------------------------------- filmstrips + budget

def _strip_frames(clip: Clip, w: dict, res: dict) -> list[int]:
    i0, i1 = w["i0"], w["i1"]
    nmax = w["strip_frames"]
    if i1 < i0:
        lo = max(0, w["ref"] - nmax // 2)
        return list(range(lo, min(clip.n, lo + nmax)))
    lo_all = max(0, i0 - 1)
    step = w["every_nth"]
    e = res["event"]
    if e is None and step == 1:
        if i1 - lo_all + 1 <= nmax:
            return list(range(lo_all, i1 + 1))
        return sorted({int(round(v)) for v in np.linspace(lo_all, i1, nmax)})
    anchor = e["onset_frame"] if e else (w["keyframe"]["frame"] if w["keyframe"] else (i0 + i1) // 2)
    start = max(lo_all, anchor - step * min(3, nmax // 4))
    frames = list(range(start, i1 + 1, step))[:nmax]
    if len(frames) < nmax:   # pull the start back to fill the strip
        more = list(range(start - step, lo_all - 1, -step))[:nmax - len(frames)]
        frames = sorted(more) + frames
    return frames


def _tiles(clip: Clip, w: dict, res: dict, frames: list[int], imgs: dict, prefix: str = "") -> list[dict]:
    """Labelled tiles for a filmstrip. ``imgs``: {frame: the window's region of that frame} (already cropped)."""
    e = res["event"]
    kf = w["keyframe"]["frame"] if w["keyframe"] else None
    out = []
    for f in frames:
        ms = clip.t_video[f] * 1000
        label = f"{prefix}f{f} {ms:.0f}ms"
        if w["t_key"] is not None:
            label += f" {ms - w['t_key'] * 1000:+.0f}"
        is_e = e is not None and f == e["onset_frame"]
        is_k = kf is not None and f == kf
        out.append({"img": imgs[f], "label": label,
                    "border": "both" if is_e and is_k else "event" if is_e else "keyframe" if is_k else None})
    return out


def _json_tokens(obj) -> int:
    return int(len(json.dumps(obj)) / 3.5)


def analyze(clip: Clip, windows: list[dict], event_log: dict | None = None, budget: dict | None = None,
            default_pick: str = "only") -> dict:
    t_start = time.perf_counter()
    if not windows or not isinstance(windows, (list, tuple)):
        raise UsageError("give at least one window: {question, expected, region, keyframe, ...}")
    if not clip.n:
        raise no_frames(clip)
    bud, degraded = _budget(budget)
    app = load_event_log(clip, event_log) if event_log else None
    wins = [normalize_window(clip, s, k, app, default_pick) for k, s in enumerate(windows)]
    sig = scan(clip, wins)
    results = [detect(clip, w, k, sig) for k, w in enumerate(wins)]

    plans = []
    order = sorted(range(len(wins)), key=lambda k: results[k]["verdict"] == "capture_problem")
    frames_left = int(bud["max_frames"])
    for k in order:
        w = wins[k]
        if not w["filmstrip"] or results[k]["verdict"] == "capture_problem" and not clip.n:
            continue
        if len(plans) >= bud["max_filmstrips"]:
            degraded.append(f"window {w['id']}: no filmstrip (limit of {bud['max_filmstrips']} per call)")
            continue
        fr = _strip_frames(clip, w, results[k])
        if len(fr) > frames_left:
            if frames_left < 4:
                degraded.append(f"window {w['id']}: no filmstrip (max_frames budget used up)")
                continue
            degraded.append(f"window {w['id']}: filmstrip cut from {len(fr)} to {frames_left} frames (max_frames)")
            fr = fr[:frames_left]
        frames_left -= len(fr)
        plans.append((k, fr))
    if plans:
        # only each strip's own crop of each frame is kept, never whole frames
        crops: dict = {k: {} for k, _ in plans}
        need = sorted({f for _, fr in plans for f in fr})
        got = 0
        for i, img in clip.decode(need):
            got += 1
            for k, fr in plans:
                if i in fr:
                    x, y, rw, rh = wins[k]["region_px"]
                    crops[k][i] = img[y:y + rh, x:x + rw].copy()
        if got != len(need):
            raise no_frames(clip)
        text_tokens = _json_tokens(results)
        img_budget = max(600 * len(plans), bud["max_tokens"] - text_tokens)
        per_strip_px = int(img_budget / len(plans) * config.pixels_per_token())
        stamp = int(time.time() * 1000) % 10 ** 9
        for k, fr in plans:
            w = wins[k]
            sheet = render.filmstrip(_tiles(clip, w, results[k], fr, crops[k]), zoom=w["zoom"], max_pixels=per_strip_px)
            path = clip.folder / f"strip_{w['file_id']}_{stamp}.png"
            size = render.save(path, sheet)
            stride = (fr[1] - fr[0]) if len(fr) > 1 else 1
            results[k]["filmstrip"] = {
                "path": str(path), "frames": fr, "consecutive": all(b - a == 1 for a, b in zip(fr, fr[1:])),
                "stride": stride, "size": size, "tokens": render.approx_tokens(*size),
                "legend": "label = frame, video ms, offset from keyframe ms; red border = detected onset, "
                          "yellow = keyframe frame, magenta = both"}
    report = {
        "clip": {"capture_id": clip.id, "frames": clip.n, "duration_s": round(clip.duration, 3),
                 "size": [clip.width, clip.height], "wall_start": iso(clip.t_wall[0]) if clip.has_wall else None,
                 "expires_in_s": None if clip.keep else round(clip.expires - time.time())},
        "capture_health": clip.health,
        "clock": app["mapping"] if app else None,
        "windows": results,
    }
    tokens = _json_tokens(report) + sum(r["filmstrip"]["tokens"] for r in results if r["filmstrip"])
    if tokens > bud["max_tokens"]:
        for r in results:
            if r["timeline"]:
                r["timeline"], r["timeline_truncated"] = [], True
        degraded.append("timelines dropped to fit max_tokens")
        tokens = _json_tokens(report) + sum(r["filmstrip"]["tokens"] for r in results if r["filmstrip"])
    report["budget"] = {"limits": bud, "tokens": tokens, "degraded": degraded}
    report["analysis_time_s"] = round(time.perf_counter() - t_start, 3)
    clip.save()
    return report


# --------------------------------------------------------------------------- assertions

def assert_order(clip: Clip, a: dict, b: dict, max_gap_ms: float, min_gap_ms: float = 0.0,
                 event_log: dict | None = None) -> dict:
    """Check "A happens before B, and B follows within max_gap_ms"."""
    max_gap_ms = validate.number(max_gap_ms, "max_gap_ms")
    min_gap_ms = validate.number(min_gap_ms, "min_gap_ms", default=0.0)
    if not isinstance(a, dict) or not isinstance(b, dict):
        raise UsageError("a and b must be analysis windows (objects)")
    rep = analyze(clip, [{**a, "id": a.get("id", "A")}, {**b, "id": b.get("id", "B")}], event_log,
                  default_pick="first")
    ra, rb = rep["windows"]
    out = {"assertion": f"A before B, gap between {min_gap_ms:g} and {max_gap_ms:g} ms",
           "result": "inconclusive", "gap_ms": None, "gap_frames": None, "marginal": False}
    if ra["verdict"] == "found" and rb["verdict"] == "found":
        ea, eb = ra["event"], rb["event"]
        gap = round(eb["onset_video_ms"] - ea["onset_video_ms"], 1)
        unc = (ea["onset_uncertainty_ms"] or 0) + (eb["onset_uncertainty_ms"] or 0)
        ok = min_gap_ms <= gap <= max_gap_ms and gap >= 0
        out.update(result="pass" if ok else "fail", gap_ms=gap,
                   gap_frames=eb["onset_frame"] - ea["onset_frame"], gap_uncertainty_ms=round(unc, 1),
                   marginal=bool(min(abs(gap - min_gap_ms), abs(gap - max_gap_ms)) < unc))
        out["statement"] = (f"A at f{ea['onset_frame']} ({ea['onset_video_ms']} ms), B at f{eb['onset_frame']} "
                            f"({eb['onset_video_ms']} ms): B is {gap:+} ms ({out['gap_frames']:+} frames) after A; "
                            f"required {min_gap_ms:g} to {max_gap_ms:g} ms: {out['result'].upper()}"
                            + (" (within timing uncertainty of a limit)" if out["marginal"] else ""))
    else:
        out["statement"] = (f"cannot decide: A is {ra['verdict']} ({ra['reason']}); "
                            f"B is {rb['verdict']} ({rb['reason']})")
    out.update(a=ra, b=rb, capture_health=rep["capture_health"], clock=rep["clock"], budget=rep["budget"],
               analysis_time_s=rep["analysis_time_s"])
    return out


# --------------------------------------------------------------------------- compare

def compare(clip_a: Clip, clip_b: Clip, windows: list[dict], event_log_a: dict | None = None,
            event_log_b: dict | None = None, budget: dict | None = None) -> dict:
    """Run the same windows on two clips, aligned on each clip's own keyframe, and report the differences."""
    t_start = time.perf_counter()
    if not windows or not isinstance(windows, (list, tuple)):
        raise UsageError("give at least one window: {question, expected, region, keyframe, ...}")
    for c in (clip_a, clip_b):
        if not c.n:
            raise no_frames(c)
    bud, degraded = _budget(budget)
    frames_left = bud["max_frames"]
    strips = 0

    def side(clip, log, which):
        specs = []
        for s in windows:
            if not isinstance(s, dict):
                raise UsageError("each window must be an object")
            s = dict(s)
            if f"keyframe_{which}" in s:
                s["keyframe"] = s[f"keyframe_{which}"]
            specs.append(s)
        app = load_event_log(clip, log) if log else None
        wins = [normalize_window(clip, s, k, app, "first") for k, s in enumerate(specs)]
        sig = scan(clip, wins)
        return wins, [detect(clip, w, k, sig) for k, w in enumerate(wins)]

    wa, ra = side(clip_a, event_log_a, "a")
    wb, rb = side(clip_b, event_log_b, "b")
    out = []
    for k in range(len(windows)):
        A, B = ra[k], rb[k]
        ea, eb = A["event"], B["event"]

        def rel(e, w):
            if e is None:
                return None
            return e["offset_from_keyframe_ms"] if w["t_key"] is not None else e["onset_video_ms"]

        def dur(e):      # a lasting change has a transition time instead of a duration
            return None if e is None else e.get("duration_ms", e.get("transition_ms"))

        oa, ob = rel(ea, wa[k]), rel(eb, wb[k])
        diff = {"verdicts": [A["verdict"], B["verdict"]], "verdict_changed": A["verdict"] != B["verdict"],
                "aligned_on": "keyframe" if wa[k]["t_key"] is not None else "clip start",
                "onset_ms": [oa, ob],
                "onset_shift_ms": None if oa is None or ob is None else round(ob - oa, 1),
                "duration_ms": [dur(ea), dur(eb)],
                "duration_change_ms": (round(dur(eb) - dur(ea), 1)
                                       if dur(ea) is not None and dur(eb) is not None else None)}
        if diff["onset_shift_ms"] is not None:
            unc = (ea["onset_uncertainty_ms"] or 0) + (eb["onset_uncertainty_ms"] or 0)
            diff["shift_uncertainty_ms"] = round(unc, 1)
            diff["summary"] = (f"in B the event starts {diff['onset_shift_ms']:+} ms relative to A "
                               f"(±{unc:.1f} ms)" + ("; within timing uncertainty" if abs(diff["onset_shift_ms"]) <= unc else ""))
        else:
            diff["summary"] = f"A: {A['verdict']} ({A['reason']}); B: {B['verdict']} ({B['reason']})"
        strip = None
        ncol = min(8, frames_left // 2)        # a compare strip shows up to 8 frames of each clip
        if not wa[k]["filmstrip"]:
            pass
        elif strips >= bud["max_filmstrips"]:
            degraded.append(f"window {wa[k]['id']}: no filmstrip (limit of {bud['max_filmstrips']} per call)")
        elif ncol < 2:
            degraded.append(f"window {wa[k]['id']}: no filmstrip (max_frames budget used up)")
        else:
            if ncol < 8:
                degraded.append(f"window {wa[k]['id']}: filmstrip cut from 8 to {ncol} frames per clip (max_frames)")
            strips += 1
            frames_left -= 2 * ncol
            rows = []
            for clip, w, r, tag in ((clip_a, wa[k], A, "A "), (clip_b, wb[k], B, "B ")):
                fr = _strip_frames(clip, {**w, "strip_frames": ncol}, r)[:ncol]
                imgs = decode_frames(clip, fr, w["region_px"])
                tiles = _tiles(clip, w, r, fr, imgs, tag)
                while len(tiles) < ncol:
                    tiles.append({"img": np.zeros_like(tiles[0]["img"]), "label": tag + "-", "border": None})
                rows.append((fr, tiles))
            if rows[0][1][0]["img"].shape != rows[1][1][0]["img"].shape:
                h, w_ = rows[0][1][0]["img"].shape[:2]
                for tl in rows[1][1]:
                    tl["img"] = cv2.resize(tl["img"], (w_, h))
            sheet = render.filmstrip(rows[0][1] + rows[1][1], zoom=wa[k]["zoom"], cols=ncol,
                                     max_pixels=int(bud["max_tokens"] * config.pixels_per_token() / 2 / max(1, bud["max_filmstrips"])))
            path = clip_a.folder / f"compare_{wa[k]['file_id']}_{clip_b.id}_{int(time.time() * 1000) % 10 ** 9}.png"
            size = render.save(path, sheet)
            strip = {"path": str(path), "frames_a": rows[0][0], "frames_b": rows[1][0], "size": size,
                     "tokens": render.approx_tokens(*size),
                     "legend": "top row = clip A, bottom row = clip B; each row starts 2-3 frames before that "
                               "clip's detected onset (red border); labels give frame, ms, offset from keyframe"}
        for r in (A, B):
            r.pop("timeline", None)
            r.pop("filmstrip", None)
        out.append({"id": A["id"], "question": A["question"], "difference": diff, "filmstrip": strip, "a": A, "b": B})
    report = {"clip_a": clip_a.id, "clip_b": clip_b.id, "windows": out,
              "capture_health": {"a": clip_a.health, "b": clip_b.health}}
    tokens = _json_tokens(report) + sum(r["filmstrip"]["tokens"] for r in out if r["filmstrip"])
    report["budget"] = {"limits": bud, "tokens": tokens, "degraded": degraded}
    report["analysis_time_s"] = round(time.perf_counter() - t_start, 3)
    for c in (clip_a, clip_b):      # the scan filled in the clip's health (duplicate frames, cadence): keep it
        c.save()
    return report


def preview_live(hwnd: int, region, folder) -> dict:
    """One live frame of a window with the region outlined, written into ``folder`` (not stored as a capture)."""
    from types import SimpleNamespace
    img = capture.grab_frame(hwnd)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        try:
            if time.time() - old.stat().st_mtime > DEFAULT_TTL_S:
                old.unlink(missing_ok=True)
        except OSError:
            pass
    h, w = img.shape[:2]
    win = plat.describe(hwnd)
    # the same check and the same rounding as a clip's preview, so the same fractions outline the same px
    rp = region_to_px(SimpleNamespace(width=w, height=h), region) if region is not None else None
    path = folder / f"live_{hwnd}_{int(time.time() * 1000) % 10 ** 9}.png"
    size = render.save(path, render.preview(img, f"live frame of '{win['title']}'  {w}x{h}", rp))
    out = {"path": str(path), "size": size, "tokens": render.approx_tokens(*size), "frame_size": [w, h],
           "window": win, "note": "live previews are deleted after 10 minutes", **capture.backend_note(hwnd)}
    if rp:
        z = max(1, min(8, 400 // rp[2]))
        crop = cv2.resize(img[rp[1]:rp[1] + rp[3], rp[0]:rp[0] + rp[2]], None, fx=z, fy=z,
                          interpolation=cv2.INTER_NEAREST)
        cpath = folder / (path.stem + "_region.png")
        out["region"] = {"px": list(rp), "share_of_frame": round(rp[2] * rp[3] / (w * h), 4),
                         "crop_path": str(cpath), "crop_zoom": z, "crop_size": render.save(cpath, crop)}
    return out


MAX_SHEET_FRAMES = 36


def frame_sheet(clip: Clip, keyframes, region, event_log: dict | None = None, budget: dict | None = None,
                scale=None, max_side=None) -> dict:
    """Several frames of a video on one labelled contact sheet, packed as inspect_views items packs pictures
    (the same scale for all, inside the budget). keyframes: [keyframe, ...], each in any keyframe form with an
    optional "label"; region (fractions of the frame) crops every frame the same way."""
    from .stills import core as still_core       # the still tools' picture budget and packing (imported late: no cycle)
    if not isinstance(keyframes, (list, tuple)) or not keyframes:
        raise UsageError.about("video_frame", 'keyframes is a list such as [{"video_s": 1.0}, {"mark": "open", '
                                              '"label": "open"}]')
    if len(keyframes) > MAX_SHEET_FRAMES:
        raise UsageError.about("video_frame", f"keyframes has {len(keyframes)} entries; at most {MAX_SHEET_FRAMES} "
                                              "fit on one sheet (use analyze_video's filmstrip for a dense run)")
    if not clip.n:
        raise no_frames(clip)
    app = load_event_log(clip, event_log) if event_log else None
    rows = []
    for k, kf in enumerate(keyframes):
        if not isinstance(kf, dict):
            raise UsageError.about("keyframes", f"keyframes[{k}] must be an object such as {{\"video_s\": 1.5}}")
        label = kf.get("label")
        if label is not None and not isinstance(label, (str, int, float)):
            raise UsageError.about("video_frame", f"keyframes[{k}].label must be a short text")
        res = resolve_keyframe(clip, {key: v for key, v in kf.items() if key != "label"}, app)
        rows.append((None if label is None else str(label), res))
    rp = region_to_px(clip, region)
    imgs = decode_frames(clip, [r["frame"] for _, r in rows], rp)
    tiles, frames = [], []
    for label, kf in rows:
        f = kf["frame"]
        ms = float(clip.t_video[f]) * 1000
        tiles.append({"img": imgs[f], "label": f"{label}  f{f} {ms:.0f} ms" if label else f"f{f}  {ms:.0f} ms"})
        row = {"label": label, "frame": f, "frame_video_ms": round(ms, 1)}
        if kf.get("clock_error_ms") is not None:
            row["clock_error_ms"] = kf["clock_error_ms"]
        if not kf["inside_clip"]:
            row["note"] = "keyframe is outside the clip; showing the nearest frame"
        frames.append(row)
    o = still_core.Out(clip, budget, "frames", scale, max_side)
    entry, lay = o.sheet("frames", tiles, f"{len(tiles)} frames of {clip.id} on one sheet, all at the same scale",
                         [rp[:2]] * len(tiles))
    for row, p in zip(frames, lay["items"]):
        row.update(at=p["at"], shown_size=p["size"], to_native=p.get("to_native"))
    out = {"capture_id": clip.id, "frames": frames,
           "path": entry["path"] if entry else None, "size": entry["size"] if entry else None,
           "tokens": entry["tokens"] if entry else 0, "scale": lay["scale"],
           "tokens_if_viewed_separately": sum(render.approx_tokens(t["img"].shape[1], t["img"].shape[0]) for t in tiles),
           "budget": o.budget()}
    if region is not None:
        out["region"] = {"px": list(rp), "share_of_frame": round(rp[2] * rp[3] / (clip.width * clip.height), 4)}
    return out


def make_preview(clip: Clip, keyframe: dict | None, region, event_log: dict | None = None) -> dict:
    app = load_event_log(clip, event_log) if event_log else None
    kf = resolve_keyframe(clip, keyframe, app) if keyframe else {"frame": 0, "video_s": 0.0, "time_base": "video",
                                                                 "wall": iso(clip.wall_of_video(0.0)),
                                                                 "inside_clip": True}
    if not clip.n:
        raise no_frames(clip)
    f = kf["frame"]
    rp = region_to_px(clip, region) if region is not None else None
    img = decode_frames(clip, [f])[f]
    label = f"f{f}  {clip.t_video[f] * 1000:.0f} ms  (keyframe {kf['video_s'] * 1000:.0f} ms)"
    path = clip.folder / f"preview_f{f}_{int(time.time() * 1000) % 10 ** 9}.png"
    size = render.save(path, render.preview(img, label, rp))
    out = {"path": str(path), "size": size, "tokens": render.approx_tokens(*size), "keyframe": kf,
           "frame": f, "frame_video_ms": round(float(clip.t_video[f]) * 1000, 1),
           "frame_wall": iso(clip.wall_of_video(float(clip.t_video[f]))),
           "note": None if kf["inside_clip"] else "keyframe is outside the clip; showing the nearest frame"}
    if rp:
        x, y, w, h = rp
        z = max(1, min(8, 400 // max(w, 1)))
        crop = cv2.resize(img[y:y + h, x:x + w], None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        cpath = clip.folder / (path.stem + "_region.png")
        out["region"] = {"px": list(rp), "share_of_frame": round(w * h / (clip.width * clip.height), 4),
                         "crop_path": str(cpath), "crop_zoom": z, "crop_size": render.save(cpath, crop)}
    return out
