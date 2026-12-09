"""Capture sequences: an ordered list of shots of one window, each taken once the window shows its state.

The tool captures and measures what an app shows. It does not know what is inside the app: a shot may
show another model, another scene, other lighting, another screen. Three ways to run one:

Caller-driven (the screenshot_sequence tool: start / shot / end): the caller changes the app with whatever
  tools it has, then asks for a shot; the tool waits until the window shows something new since the
  previous shot and has stopped changing, and captures it. Nothing is run by the tool.
Lockstep batch (the screenshot_batch tool): the same wait, but each step carries its own action (a hook: a shell
  command, an HTTP call, JavaScript in a browser page, a viewport size), so one call takes every shot.
Timed (screenshot_batch with `timed`): pull frames at given times from a recording of the window.

A step is {label, action?, wait?, capture?, scale?, ...}; anything else in it is data for the hook.
view_poses is an optional helper that writes camera steps (standard sides, a turntable) for a page
that follows the browser camera convention; nothing else in this module knows about cameras.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time

import cv2
import numpy as np

from . import camera, capture, config, hooks, imaging, stills, validate
from .clips import ClipError, DEFAULT_TTL_S, iso
from .errors import UsageError
from .platform import plat

MAX_WAIT_MS = 10_000.0       # a fixed wait ({"ms"}) and settle_ms
MAX_TIMEOUT_MS = 30_000.0    # how long a shot may wait for a change
VERIFY_WAIT = ("the wait judges by pixels: a change elsewhere in the watched area can pass for the awaited one, and a "
               "state that looks the same as the last cannot be told from no change. Look at the shot")

# --------------------------------------------------------------------------- steps

STEP_KEYS = ("action", "wait", "capture", "scale", "max_side")       # the rest of a step is data for the hook
AIM_KEYS = ("region", "region_view", "anchor", "element", "detect", "pad", "trim")
MAX_STEPS = 72


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))[:40] or "shot"


def _defaults(spec: dict) -> dict:
    """What holds for every shot of a sequence unless a step says otherwise."""
    cap = dict(spec.get("capture") or {})
    for k in ("region", "anchor", "element", "detect", "pad"):
        if spec.get(k) is not None:
            cap.setdefault(k, spec[k])
    bad = [k for k in cap if k not in AIM_KEYS]
    if bad:
        raise UsageError(f"capture takes {list(AIM_KEYS)}; unknown: {bad}")
    return {"capture": cap, "wait": spec.get("wait"), "scale": spec.get("scale") or None,
            "max_side": spec.get("max_side") or None,
            "settle_ms": validate.number(spec.get("settle_ms"), "settle_ms", 0, MAX_WAIT_MS, default=80.0),
            "timeout_ms": validate.number(spec.get("timeout_ms"), "timeout_ms", 0, MAX_TIMEOUT_MS, default=3000.0)}


def _wait(w, acted: bool, d: dict) -> dict:
    """A step's wait: "change" (a new picture since the action, or since the previous shot, that then
    holds still), {"ms": N} (a fixed time), or "none" (the frame on screen now)."""
    out = {"kind": "change" if acted else "none", "settle_ms": d["settle_ms"], "timeout_ms": d["timeout_ms"],
           "watch": "region"}
    w = d.get("wait") if w is None else w
    if w is None:
        return out
    if isinstance(w, str) and w in ("change", "none"):
        out["kind"] = w
    elif isinstance(w, dict) and "ms" in w:
        out.update(kind="ms", ms=validate.number(w["ms"], "wait.ms", 0, MAX_WAIT_MS))
    elif isinstance(w, dict):
        out["kind"] = "change"
        if w.get("change") in ("window", "region"):
            out["watch"] = w["change"]
        for k, most in (("settle_ms", MAX_WAIT_MS), ("timeout_ms", MAX_TIMEOUT_MS)):
            if w.get(k) is not None:
                out[k] = validate.number(w[k], "wait." + k, 0, most)
    else:
        raise UsageError('wait is "change", {"ms": N} or "none" (or {"change": "window" | "region", "timeout_ms", '
                        '"settle_ms"})')
    return out


def _aim(cap: dict | None, d: dict, win: dict, scoped: bool = False) -> dict:
    ref = dict(cap or d["capture"])
    if not scoped and not any(ref.get(k) is not None for k in ("region", "anchor", "element", "detect")):
        ref["anchor"] = "viewport" if win.get("viewport_px") else "client"      # with a scope, the scope
    return ref


def _take(ctx, hwnd: int, tap, step: dict, hook: hooks.Hook | None, prev: np.ndarray, d: dict) -> tuple:
    """One shot: run the step's action (if it has one), wait as the step says, and cut the step's region
    out of the frame. Returns (what happened, the crop, the whole frame, the region)."""
    acted = hook is not None and hook.kind != "none"
    wait = _wait(step.get("wait"), acted or hook is None, d)       # hook None: the caller acted with its own tools
    box = None
    if wait["kind"] == "change" and wait["watch"] == "region":
        w0 = stills.screen.window_info(hwnd, prev.shape)
        anchors, scope = ctx.aim(w0)
        ref = _aim(step.get("capture"), d, w0, scope is not None)
        if not any(ref.get(k) for k in ("element", "detect", "trim")):       # a place that does not move
            try:
                box, _ = stills.aim.pick_region(prev, ref, w0, anchors, scope=scope)
            except ClipError:
                box = None
    t_cmd = plat.clock_100ns() if acted else 0
    said, hook_ms = {}, None
    if acted:
        t0 = time.perf_counter()
        said = hook.set({k: v for k, v in step.items() if k not in STEP_KEYS})
        hook_ms = round((time.perf_counter() - t0) * 1000, 1)
    if wait["kind"] == "change":
        frame, ev = capture.wait_presented(tap, t_cmd, prev, acted and hook.confirmed, wait["settle_ms"],
                                           wait["timeout_ms"], box=box)
        ev = {"wait": "change", "presented": ev["presented"], "evidence": ev["evidence"], "wait_ms": ev["wait_ms"],
              "frames_seen": ev["frames_after_command"],
              "source": "structure" if ev["evidence"] == "confirmed_unchanged" else "change"}
        if not ev["presented"]:
            ev["timed_out_after_ms"] = wait["timeout_ms"]
        if ev["evidence"] != "confirmed_unchanged":
            ev["verify"] = VERIFY_WAIT
    else:
        if wait["kind"] == "ms":
            time.sleep(wait["ms"] / 1000.0)
        frame = tap.latest()[2]
        ev = {"wait": wait["kind"], "evidence": "waited" if wait["kind"] == "ms" else "not_waited",
              "wait_ms": wait.get("ms", 0)}
    win = stills.screen.window_info(hwnd, frame.shape)
    anchors, scope = ctx.aim(win)
    ref = _aim(step.get("capture"), d, win, scope is not None)
    el_box = el_info = None
    if ref.get("element") is not None:
        el_box, el_info = stills.aim.element_box(ctx, hwnd, ref["element"], win)
    (x, y, w, h), region = stills.aim.pick_region(frame, ref, win, anchors, el_box, prev, scope)
    if el_info:
        region["element"] = el_info
    crop = np.ascontiguousarray(frame[y:y + h, x:x + w])
    shot = {"index": step["index"], "label": step["label"],
            **{k: step[k] for k in ("yaw_deg", "pitch_deg", "viewport") if k in step}, **ev}
    if hook_ms is not None:
        shot["hook_ms"] = hook_ms
    shot.update(said)
    shot["px"] = [x, y, w, h]
    return shot, crop, frame, region, win


def _changed(a: np.ndarray | None, b: np.ndarray):
    """The share of pixels that differ between two shots of the same size (None when the sizes differ)."""
    if a is None or a.shape != b.shape:
        return None
    return round(float((cv2.absdiff(a, b).max(2) > 3).mean()), 4)


def _steps(spec: dict, hook: hooks.Hook, aspect: float) -> tuple[list[dict], dict | None]:
    """The steps of a batch: the caller's own list, or camera steps written by the helper."""
    given = spec.get("steps") or spec.get("poses")
    framing = None
    if given:
        steps = []
        for p in given:
            steps.append({"viewport": p} if isinstance(p, (str, list, tuple)) else dict(p))
    else:
        cam = camera.spec_of(spec)
        if cam is None:
            raise UsageError('give "steps": [{"label", "action"?, "wait"?, "capture"?, "scale"?}, ...] (or "camera" for the '
                            "camera helper's view sets)")
        fr = dict(cam.get("framing") or {})
        b = fr.get("bounds")
        if b in (None, "auto"):
            b = hook.bounds()
            if b is None:
                raise UsageError('the camera helper needs the bounding box of what it frames: give framing.bounds '
                                '{"min", "max"}, or let the browser adapter ask the page')
        framing = {"bounds": {k: b[k] for k in ("min", "max", "center", "radius") if k in b},
                   "fov_deg": float(fr.get("fov_deg", 35.0)), "margin": float(fr.get("margin", 1.1)),
                   "aspect": float(fr.get("aspect") or b.get("aspect") or aspect),
                   "up": fr.get("up") or b.get("up") or "y", "front": fr.get("front") or b.get("front") or "+z"}
        steps = camera.view_poses(cam.get("views", "standard"), framing["bounds"], framing["fov_deg"], framing["margin"],
                           framing["aspect"], framing["up"], framing["front"], float(fr.get("elevation_deg", 10.0)))
        framing["distance"], framing["radius"] = steps[0]["distance"], steps[0]["radius"]
    for k, p in enumerate(steps):
        p.setdefault("index", k)
        if not p.get("label"):
            v = p.get("viewport")
            p["label"] = str(p.get("name") or (v if isinstance(v, str) else None) or f"step_{k}")
    if not 1 <= len(steps) <= MAX_STEPS:
        raise UsageError(f"a sequence takes 1 to {MAX_STEPS} steps")
    return steps, framing


# --------------------------------------------------------------------------- lockstep batch

def capture_sequence(ctx, spec: dict) -> dict:
    mode = str(spec.get("mode", "lockstep")).lower()
    if mode == "timed":
        return _timed(ctx, spec)
    if mode != "lockstep":
        raise UsageError('mode is "lockstep" (for each step: act, wait for its frame, capture) or "timed" (record, then '
                        "pull frames at given times)")
    hooks.check_actions(spec)                           # before a window is touched or a hook is made
    d = _defaults(spec)
    _wait(spec.get("wait"), True, d)
    hwnd = ctx.resolve(spec["target"])
    cam = camera.spec_of(spec)
    made: dict[str, hooks.Hook] = {}        # one hook object for each distinct action

    def hook_of(action) -> hooks.Hook:
        key = json.dumps(action, sort_keys=True, default=str)
        if key not in made:
            made[key] = hooks.make_hook(ctx, hwnd, action, None)
        return made[key]

    shots, images = [], []
    t_start = time.perf_counter()
    try:
        # the default action: the caller's hook; for camera steps without one, the browser camera adapter
        default = hooks.Hook()
        if spec.get("hook"):
            default = hooks.make_hook(ctx, hwnd, spec["hook"], None)
        elif cam:
            default = hooks.make_hook(ctx, hwnd, None, cam.get("adapter") or "browser")
        made["default"] = default
        with capture.FrameTap(hwnd) as tap:
            first = tap.latest()[2]
            win = stills.screen.window_info(hwnd, first.shape)
            el_box = None
            anchors, scope = ctx.aim(win)             # the app's pins regions and its scope
            ref0 = _aim(None, d, win, scope is not None)
            if ref0.get("element") is not None:
                el_box, _ = stills.aim.element_box(ctx, hwnd, ref0["element"], win)
            box, region0 = stills.aim.pick_region(first, ref0, win, anchors, el_box, scope=scope)
            steps, framing = _steps(spec, default, box[2] / max(1, box[3]))
            prev = first
            for step in steps:
                hook = hook_of(step["action"]) if step.get("action") else default
                shot, crop, frame, region, win = _take(ctx, hwnd, tap, step, hook, prev, d)
                if not shots:
                    region0 = region
                shot["changed_from_previous"] = _changed(images[-1] if images else None, crop)
                for k in ("scale", "max_side"):
                    if step.get(k):
                        shot["_" + k] = step[k]
                shots.append(shot)
                images.append(crop)
                prev = frame
    finally:
        for h in reversed(list(made.values())):      # newest first: each puts back what it found
            h.close()
    return _finish(ctx, spec, hwnd, win, region0, framing, shots, images,
                   {"mode": "lockstep", "hook": default.kind, "frame_callback": default.confirmed,
                    "settle_ms": d["settle_ms"], "timeout_ms": d["timeout_ms"],
                    "total_ms": round((time.perf_counter() - t_start) * 1000)})


def _views_of(clip, shots: list[dict], images: list[np.ndarray]) -> None:
    """A smaller picture of each shot that asked for one (scale / max_side); the stored shot stays native."""
    o = None
    for s, im in zip(shots, images):
        sc, ms = s.pop("_scale", None), s.pop("_max_side", None)
        if not (sc or ms):
            continue
        o = o or stills.core.Out(clip, {"max_tokens": 1e9, "max_images": 10 ** 6}, "view")
        o.scale, o.max_side = sc, ms
        e = o.add(s["shot"], im, "the shot made smaller (area filter); the stored shot is native", origin=(0, 0))
        if e and "scale" in e:
            s["view"] = {k: e[k] for k in ("path", "size", "tokens", "scale", "to_native")}


_CELL = 16


def _signature(img: np.ndarray):
    """The sums of 16 x 16 px blocks of a picture: enough to tell most different pictures apart without
    comparing every pixel of every pair."""
    h, w = img.shape[:2]
    hh, ww = h - h % _CELL, w - w % _CELL
    if not hh or not ww:
        return None
    return img[:hh, :ww].reshape(hh // _CELL, _CELL, ww // _CELL, _CELL, -1).sum(axis=(1, 3, 4), dtype=np.int64)


def identical_pairs(images) -> list[tuple[int, int]]:
    """(earlier, later) for each picture that shows the same as an earlier one (capture.differs: fewer than
    3 px differ by more than 3). Each picture is reduced once; a full comparison is made only for a pair
    whose reductions are close enough to be the same picture, so distinct shots cost one pass each."""
    channels = 3
    # two pictures that do not "differ" have block sums at most this far apart: every px by 3, two px by 255
    bound = 3 * _CELL * _CELL * channels + 2 * 255 * channels
    seen: list[tuple[int, tuple, object]] = []          # (index, shape, signature) of each distinct picture
    out = []
    for i in range(len(images)):
        img = images[i]
        sig = _signature(img)
        match = None
        for j, shape, other in seen:
            if shape != img.shape:
                continue
            if sig is not None and int(np.abs(sig - other).max()) > bound:
                continue
            if not capture.differs(img, images[j]):
                match = j
                break
        if match is None:
            seen.append((i, img.shape, sig))
        else:
            out.append((match, i))
    return out


def _report(ctx, clip, shots: list[dict], images: list[np.ndarray], how: dict, region, framing, sheet: bool,
            budget, scale=None, max_side=None) -> dict:
    """The result of a sequence: the numbers first, then one labelled sheet of every shot inside the budget."""
    dup = [[shots[j]["label"], shots[i]["label"]] for j, i in identical_pairs(images)]
    checked = [s for s in shots if "presented" in s]
    out = {"capture_id": clip.id, **how, **stills.source.hdr_warning(clip.source.get("window")), "shots_taken": len(shots),
           "all_presented": all(s["presented"] for s in checked),
           "not_presented": [s["label"] for s in checked if not s["presented"]],
           "identical_shots": dup}
    if region is not None:
        out["region"] = region
    if framing:
        out["framing"] = framing
    out["shots"] = shots
    out["tokens_if_viewed_separately"] = sum(s["tokens"] for s in shots)
    if any("subject_px" in s for s in shots):
        out["subject_boxes"] = {"source": "pixels", "verify": stills.core.VERIFY_TRIM}
    if sheet and shots:
        o = stills.core.Out(clip, budget, "sequence", scale, max_side)
        # the budget bounds the scale the sheet can have; each shot is made about that small as it is
        # loaded (twice the bound, so the final area filter still has pixels to work with), which keeps a
        # long sequence of large shots out of memory
        area = sum(s["size"][0] * s["size"][1] for s in shots)
        pre = min(1.0, 2 * math.sqrt(max(1.0, o.left) * config.pixels_per_token() / max(1, area)))
        if pre > 0.7:
            pre = 1.0
        asked_native = min(o.asked(s["size"][0], s["size"][1]) for s in shots)
        tiles = []
        for k, s in enumerate(shots):
            im = images[k]
            tiles.append({"img": imaging.sheets.shrink(im, pre), "label": s["label"], "src": (im.shape[1], im.shape[0])})
        if pre < 1 and o.scale:
            o.scale = min(1.0, float(o.scale) / pre)
        entry, lay = o.sheet("sheet", tiles, f"all {len(shots)} shots on one sheet", [(0, 0)] * len(tiles))
        shown = round(lay["scale"] * pre, 4)
        if pre < 1:
            lay["scale"] = shown
            if shown < asked_native and not any(d.startswith("sheet: shown") for d in o.degraded):
                o.degraded.append(f"sheet: shown at {shown:.2f} to fit the budget")
        if entry:
            if shown < 1:
                entry["scale"] = shown
                entry["what"] = f"all {len(shots)} shots on one sheet, at scale {shown}"
            entry["items"] = [{"label": it["label"], "at": it["at"], "size": it["size"],
                               **({"to_native": it["to_native"]} if lay["scale"] < 1 else {})} for it in lay["items"]]
        out["sheet"] = entry
        out["budget"] = o.budget()
    out["use"] = ('each shot is {"capture_id": "%s", "shot": label} for screenshot and the inspect tools (stored at native '
                  'resolution; add "region" to look closer)' % clip.id)
    out["expires_in_s"] = None if clip.keep else round(clip.expires - time.time(), 1)
    return out


def _finish(ctx, spec, hwnd, win, region, framing, shots, images, how: dict, clip=None) -> dict:
    """Trim, store the pictures in one capture, and build the result."""
    sizes = {im.shape[:2] for im in images}
    trim = spec.get("trim")
    if trim and len(sizes) == 1:
        t = {} if trim in (True, "union") else dict(trim)
        boxes = [imaging.geometry.trim_box(im, int(t.get("tol", 8)), 0, t.get("bg"))["box"] for im in images]
        pad = int(t.get("pad", 4))
        h, w = images[0].shape[:2]
        x0, y0 = max(0, min(b[0] for b in boxes) - pad), max(0, min(b[1] for b in boxes) - pad)
        x1, y1 = min(w, max(b[0] + b[2] for b in boxes) + pad), min(h, max(b[1] + b[3] for b in boxes) + pad)
        images = [np.ascontiguousarray(im[y0:y1, x0:x1]) for im in images]
        region = {**region, "trimmed_to_union_px": [x0, y0, x1 - x0, y1 - y0],
                  "trim": {"source": "pixels", "verify": stills.core.VERIFY_TRIM}}
        for s in shots:
            if "px" in s:
                s["px"] = [s["px"][0] + x0, s["px"][1] + y0, x1 - x0, y1 - y0]
    names, files = [], {}
    for s in shots:
        n = _safe(s["label"])
        while n in files:
            n += "_"
        names.append(n)
        files[n] = f"shot_{s['index']:02d}_{n}.png"
    wininfo = {k: v for k, v in win.items() if not k.startswith("_")}
    if clip is None:
        clip = stills.source.new_capture(ctx, images[0], {"handle": hwnd, "title": wininfo["title"], "process": wininfo["process"],
                                                   "class": wininfo["class"], "window": wininfo, "sequence": how,
                                                   "region": region, "images": files, "origin": region["px"][:2]},
                                  bool(spec.get("keep")), spec.get("ttl_s") or DEFAULT_TTL_S,
                                  {f: im for f, im in zip(files.values(), images)})
    else:
        for f, im in zip(files.values(), images):
            stills.core.write_png(clip.folder / f, im)
        clip.source["images"] = {**(clip.source.get("images") or {}), **files}
        clip.save()
    places = {n: {"origin": s["px"][:2], "window": _lite(wininfo)} for s, n in zip(shots, names) if "px" in s}
    if places:
        clip.source["places"] = {**(clip.source.get("places") or {}), **places}
        clip.save()
    same_place = len({tuple(s["px"]) for s in shots if "px" in s}) <= 1
    for s, n, im in zip(shots, names, images):
        s.update(shot=n, path=str(clip.folder / files[n]), size=[im.shape[1], im.shape[0]],
                 tokens=stills.core.tokens(im))
        if same_place:
            s.pop("px", None)                     # every shot was cut at the place given under "region"
        if spec.get("subject", True):
            tb = imaging.geometry.trim_box(im)
            if tb.get("trimmed"):
                s["subject_px"] = tb["box"]
                s["subject_share"] = tb["kept_share"]
    _views_of(clip, shots, images)
    return _report(ctx, clip, shots, images, how, region, framing, spec.get("sheet", True), spec.get("budget"),
                   spec.get("scale"), spec.get("max_side"))


# --------------------------------------------------------------------------- caller-driven

LAST = "last.png"            # the whole window frame of the newest shot: what the next shot is compared with
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_of(sequence_id: str) -> threading.Lock:
    """One lock for each sequence: a shot that waits holds up only its own sequence."""
    with _locks_guard:
        return _locks.setdefault(str(sequence_id), threading.Lock())


class _Stored:
    """The shots of a sequence read from disk one at a time (two are kept), so that ending a long sequence
    of large shots does not hold them all in memory."""

    def __init__(self, paths: list):
        self.paths, self._kept = paths, {}

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:
        if i not in self._kept:
            if len(self._kept) >= 2:
                self._kept.pop(next(iter(self._kept)))
            self._kept[i] = imaging.colour.bgr(stills.core.read_image(self.paths[i]))
        return self._kept[i]


def _window_gone(hwnd: int) -> bool:
    return not plat.window_exists(hwnd)


def _open(ctx, sequence_id: str, ended_ok: bool = False):
    clip = ctx.store.get(sequence_id)             # like any use of a capture, this renews its time to live
    seq = clip.source.get("sequence") or {}
    if seq.get("mode") != "caller":
        raise ClipError(f"{sequence_id} is not a sequence opened with screenshot_sequence(action=\"start\")")
    if seq.get("state") != "open" and not ended_ok:
        raise ClipError(f"sequence {sequence_id} has ended; its shots are still {{\"capture_id\": \"{sequence_id}\", "
                        '"shot": label}. Open a new one with screenshot_sequence(action="start")')
    return clip, seq


def _lite(win: dict) -> dict:
    """What is kept of a window for each shot: enough to turn the shot's px into screen px later."""
    return {k: win[k] for k in ("screen_rect", "frame_size", "client_px", "viewport_px", "client_screen_rect", "monitor",
                                "title", "hdr", "hdr_note", "headless", "dpr") if k in win}


def sequence_start(ctx, target: dict, defaults: dict | None = None, first_shot: dict | None = None) -> dict:
    """Open a caller-driven sequence on a window and take the baseline frame the first shot is compared with.
    With first_shot, the state on screen now is also stored as the first shot, in the same call."""
    if first_shot is not None:
        first_shot = {"label": first_shot} if isinstance(first_shot, str) else dict(first_shot)
        bad = [k for k in first_shot if k not in ("label", "wait", "capture", "scale", "max_side")]
        if bad:
            raise UsageError(f"first_shot takes label, wait, capture, scale, max_side; unknown: {bad}")
    spec = dict(defaults or {})
    bad = [k for k in spec if k not in ("wait", "capture", "scale", "max_side", "settle_ms", "timeout_ms", "keep", "ttl_s")]
    if bad:
        raise UsageError(f"defaults takes wait, capture, scale, max_side, settle_ms, timeout_ms, keep, ttl_s; unknown: {bad}")
    hwnd = ctx.resolve(target)
    d = _defaults(spec)
    _wait(None, True, d)                          # refuse a bad default before anything is stored
    stills.core.asked_scale(1, 1, d["scale"], None)
    with capture.FrameTap(hwnd) as tap:
        frame = tap.latest()[2]
    win = stills.screen.window_info(hwnd, frame.shape)
    anchors, scope = ctx.aim(win)
    ref = _aim(None, d, win, scope is not None)
    el_box = None
    if ref.get("element") is not None:
        el_box, _ = stills.aim.element_box(ctx, hwnd, ref["element"], win)
    (x, y, w, h), region = stills.aim.pick_region(frame, ref, win, anchors, el_box, scope=scope)
    crop = np.ascontiguousarray(frame[y:y + h, x:x + w])
    wininfo = {k: v for k, v in win.items() if not k.startswith("_")}
    seq = {"mode": "caller", "state": "open", "defaults": d, "shots": [], "started": time.time()}
    clip = stills.source.new_capture(ctx, crop, {"handle": hwnd, "title": wininfo["title"], "process": wininfo["process"],
                                          "class": wininfo["class"], "window": wininfo, "sequence": seq,
                                          "region": region, "images": {}, "origin": [x, y]},
                              bool(spec.get("keep")), spec.get("ttl_s") or DEFAULT_TTL_S)
    stills.core.write_png(clip.folder / LAST, frame, fast=True)
    ctx.sequence_frames[clip.id] = frame
    ctx.prune()                                   # frames of sequences whose capture has gone
    first = None
    if first_shot is not None:
        first = sequence_shot(ctx, clip.id, first_shot.get("label") or "", first_shot.get("wait") or "none",
                              first_shot.get("capture"), first_shot.get("scale"), first_shot.get("max_side"))
        first.pop("sequence_id", None)
    return {"sequence_id": clip.id, "window": {k: wininfo[k] for k in ("title", "process", "frame_size")},
            **stills.source.hdr_warning(wininfo), **capture.backend_note(hwnd), "region": region,
            "screen": stills.screen.screen_map(wininfo, (x, y)),
            **({"first_shot": first} if first else {}),
            "baseline": {"what": "the window before the first shot (stored native); the first shot waits for a change "
                                 "from this", "path": str(clip.video), "size": [w, h], "tokens": stills.core.tokens(crop)},
            "defaults": {k: v for k, v in d.items() if v not in (None, {})},
            "next": "change the app with your own tools, then action \"shot\" (sequence_id, label); action \"end\" when done. "
                    "Take a shot only after this call has returned, never in the same batch of parallel calls",
            "expires_in_s": None if clip.keep else round(clip.expires - time.time(), 1),
            "note": "each shot renews the time to live; a sequence that is left alone is deleted when it runs out"}


def sequence_shot(ctx, sequence_id: str, label: str = "", wait=None, capture_: dict | None = None, scale=None,
                  max_side=None, hook: dict | None = None) -> dict:
    """Take the next shot: wait until the window shows something new since the previous shot (or the
    baseline) and holds still, then store it at native resolution in the sequence's capture. ``hook``: an
    action the tool runs first (a key, a click in a headless page, js, ...), as in a batch step; without one
    the caller has changed the app with its own tools."""
    if hook:
        hooks.check_actions({"hook": hook})       # refused before anything is captured or run
    with _lock_of(sequence_id):
        clip, seq = _open(ctx, sequence_id)
        hwnd = int(clip.source["handle"])
        if _window_gone(hwnd):
            raise ClipError("the window of this sequence has closed; action \"end\" returns the shots taken so far")
        d = seq["defaults"]
        k = len(seq["shots"])
        if k >= MAX_STEPS:
            raise ClipError(f"a sequence holds at most {MAX_STEPS} shots and this one has {k}: end it (action \"end\"), then "
                            "open a new sequence (action \"start\")")
        step = {"index": k, "label": str(label or f"shot_{k + 1}")}
        if wait is not None:
            step["wait"] = wait
        if capture_:
            bad = [a for a in capture_ if a not in AIM_KEYS]
            if bad:
                raise UsageError(f"capture takes {list(AIM_KEYS)}; unknown: {bad}")
            step["capture"] = capture_
        w = _wait(step.get("wait"), True, d)                  # a bad wait is refused before anything is captured
        stills.core.asked_scale(1, 1, scale or d.get("scale"), max_side or d.get("max_side"))
        prev = ctx.sequence_frames.get(clip.id)
        if prev is None:                          # another server started this sequence: its last frame is on disk
            prev = imaging.colour.bgr(stills.core.read_image(clip.folder / LAST))
        # the wait may outlast a short time to live: keep the capture alive until the shot is stored
        longest = (w.get("ms", 0) if w["kind"] == "ms" else w["timeout_ms"] + w["settle_ms"]) / 1000.0
        if not clip.keep and clip.expires < time.time() + longest + 30:
            clip.expires = time.time() + longest + 30
            clip.save()
        made = hooks.make_hook(ctx, hwnd, hook, None) if hook else None
        try:
            with capture.FrameTap(hwnd) as tap:
                shot, crop, frame, region, win = _take(ctx, hwnd, tap, step, made, prev, d)
        finally:
            if made is not None:
                made.close()
        clip, seq = _open(ctx, sequence_id)       # renews the time to live after the wait
        images = clip.source.setdefault("images", {})
        places = clip.source.setdefault("places", {})
        n = _safe(step["label"])
        while n in images:
            n += "_"
        name = f"shot_{k:02d}_{n}.png"
        before = None
        if seq["shots"]:
            try:
                before = stills.core.read_image(clip.folder / images[seq["shots"][-1]["shot"]])
            except (ClipError, KeyError, OSError):
                before = None
        shot["changed_from_previous"] = _changed(before, crop)
        shot.update(shot=n, size=[crop.shape[1], crop.shape[0]], tokens=stills.core.tokens(crop))
        if region.get("by") != "anchor" or step.get("capture"):
            shot["region"] = {a: region[a] for a in ("by", "anchor", "detect", "trim", "element", "source", "verify")
                              if a in region}
        # the picture goes to disk first; the shot is recorded only once it is there, and taken back if the
        # record cannot be saved. A failed call therefore leaves no shot behind, and a retry adds one, not two
        stills.core.write_png(clip.folder / name, crop)
        images[n] = name
        places[n] = {"origin": shot["px"][:2], "window": _lite(win)}
        seq["shots"].append(dict(shot))
        try:
            clip.save()
        except BaseException:
            seq["shots"].pop()
            images.pop(n, None)
            places.pop(n, None)
            try:
                (clip.folder / name).unlink(missing_ok=True)
            except OSError:
                pass
            raise
        ctx.sequence_frames[clip.id] = frame
        out = {"sequence_id": clip.id, **shot, "path": str(clip.folder / name)}
        try:                                      # from here on the shot is stored: nothing may fail the call
            stills.core.write_png(clip.folder / LAST, frame, fast=True)
            out["screen"] = stills.screen.screen_map(_lite(win), shot["px"][:2])
            out["_scale"], out["_max_side"] = scale or d.get("scale"), max_side or d.get("max_side")
            _views_of(clip, [out], [crop])
        except Exception as e:
            out.pop("_scale", None)
            out.pop("_max_side", None)
            out["warning"] = f"the shot is stored, but its smaller view or screen position could not be made: {e}"
        if out.get("presented") is False:
            out["note"] = ("nothing in the watched area changed since the previous shot within "
                           f"{out['timed_out_after_ms']:g} ms; the frame on screen was stored anyway")
        out["use"] = {"capture_id": clip.id, "shot": n}
        out["shots_so_far"] = k + 1
        out["expires_in_s"] = None if clip.keep else round(clip.expires - time.time(), 1)
        return out


def sequence_end(ctx, sequence_id: str, sheet: bool = True, budget: dict | None = None, scale=None,
                 max_side=None) -> dict:
    """Close a caller-driven sequence: every shot's evidence and one labelled sheet inside the budget. The
    capture stays, under its time to live, so shots can still be looked at closely; release deletes it."""
    with _lock_of(sequence_id):
        clip, seq = _open(ctx, sequence_id, ended_ok=True)
        files = clip.source.get("images") or {}
        shots = [dict(s) for s in seq["shots"]]
        missing = [s["label"] for s in shots if not (clip.folder / files.get(s["shot"], "?")).is_file()]
        if missing:
            raise ClipError(f"the pictures of shots {missing} are missing from {clip.folder}; the other shots are still "
                            f'{{"capture_id": "{clip.id}", "shot": label}}')
        images = _Stored([clip.folder / files[s["shot"]] for s in shots])
        for s in shots:
            s["path"] = str(clip.folder / files[s["shot"]])
        out = _report(ctx, clip, shots, images, {"mode": "caller"}, None, None, sheet, budget, scale, max_side)
        if seq.get("state") == "open":
            seq["state"], seq["ended"] = "ended", time.time()
            clip.save()
        ctx.sequence_frames.pop(clip.id, None)
    with _locks_guard:
        _locks.pop(str(sequence_id), None)
    return {"sequence_id": clip.id, **out}


def open_sequences(ctx) -> list[dict]:
    """Caller-driven sequences that were started and not ended (for status)."""
    out = []
    for c in list(ctx.store.clips.values()):
        seq = (getattr(c, "source", None) or {}).get("sequence") or {}      # a feed has no source
        if seq.get("mode") == "caller" and seq.get("state") == "open":
            out.append({"sequence_id": c.id, "shots": len(seq["shots"]), "window": c.source.get("title"),
                        "expires_in_s": None if c.keep else round(c.expires - time.time(), 1)})
    for k in [k for k in ctx.sequence_frames if k not in ctx.store.clips]:
        del ctx.sequence_frames[k]
    return out


# --------------------------------------------------------------------------- timed

def _timed(ctx, spec: dict) -> dict:
    """Record the window, then pull the frames nearest the asked times out of the recording. A start hook
    (optional) sets the app going on the same clock. "angles" is a convenience for content that turns at
    a known rate: it turns angles into times."""
    hooks.check_actions(spec)                           # before a window is touched or a recording is started
    ang = spec.get("angles")
    times: list[tuple[str, float, float | None]] = []
    if ang:
        if not isinstance(ang, dict):
            raise UsageError('angles is {"rate_deg_s", "start_deg", "at_deg": [...] | "turntable": N}')
        rate = validate.number(ang.get("rate_deg_s"), "angles.rate_deg_s")
        if rate == 0:
            raise UsageError("angles.rate_deg_s must not be 0")
        s0 = validate.number(ang.get("start_deg"), "angles.start_deg", default=0.0)
        if ang.get("turntable"):
            n = validate.integer(ang["turntable"], "angles.turntable", 2, MAX_STEPS)      # before the list is built
            degs = [s0 + math.copysign(k * 360.0 / n, rate) for k in range(n)]
        else:
            degs = validate.numbers(ang.get("at_deg") or [], "angles.at_deg")
        times = [(f"deg_{d:g}", (d - s0) / rate, d) for d in degs]
    else:
        times = [(f"t_{t:g}s", t, None) for t in validate.numbers(spec.get("at_s") or [], "at_s")]
    if not times or len(times) > MAX_STEPS or min(t for _, t, _ in times) < 0:
        raise UsageError('timed mode needs 1 to 72 times at or after the start: "at_s": [seconds after the start] (or, '
                        'for content turning at a known rate, "angles": {"rate_deg_s", "start_deg", "at_deg": [...] | '
                        '"turntable": N})')
    lead = validate.number(spec.get("lead_s"), "lead_s", 0, 5, default=0.25)
    duration = validate.number(spec.get("duration_s") or (max(t for _, t, _ in times) + 0.5), "duration_s", 0.05)
    if duration + lead > capture.MAX_RECORD_S:
        raise ClipError(f"the times span {duration:g} s; recordings are at most {capture.MAX_RECORD_S:g} s")
    d0 = _defaults(spec)
    hwnd = ctx.resolve(spec["target"])
    hook = hooks.make_hook(ctx, hwnd, spec.get("start") or spec.get("hook"), None)
    try:
        rec = capture.Recorder(ctx.store, hwnd, spec.get("fps") or None, None, "file", 0, bool(spec.get("keep")),
                               spec.get("ttl_s") or DEFAULT_TTL_S, duration + lead + 5).start()
    except BaseException:
        hook.close()
        raise
    try:
        time.sleep(lead)
        t_a, m_a = time.time(), time.monotonic()      # wall clock for the frame times, monotonic for the waiting
        said = hook.set({"index": 0, "label": "start"})
        t_b = time.time()
        ret = said.get("returned")
        if isinstance(ret, (int, float)) and ret > 1e11:        # the app's own start time, epoch ms
            start_wall, unc, source = ret / 1000.0, 0.0, "returned by the start hook (the app's own clock reading)"
        elif hook.kind == "none":
            start_wall, unc, source = t_a, 0.0, "the moment the recording was ready (no start hook)"
        else:
            start_wall, unc, source = (t_a + t_b) / 2, (t_b - t_a) * 500, "the middle of the start hook's call"
        rec.mark("motion_start", start_wall)
        rest = (start_wall - t_a) + duration - (time.monotonic() - m_a)
        if rest > 0:
            time.sleep(rest)
    except BaseException:
        try:
            ctx.store.release(rec.stop().id)
        except Exception:
            pass
        raise
    finally:
        hook.close()
    clip = rec.stop()
    t0 = clip.video_of_wall(start_wall)
    shots, want = [], []
    for k, (name, t, deg) in enumerate(times):
        tv = t0 + t
        i = clip.frame_at(tv)
        if i + 1 < clip.n and abs(clip.t_video[i + 1] - tv) < abs(clip.t_video[i] - tv):
            i += 1
        err = float(clip.t_video[i] - tv) * 1000
        s = {"index": k, "label": name, "asked_s": round(t, 4), "frame": int(i),
             "frame_video_ms": round(float(clip.t_video[i]) * 1000, 2), "frame_minus_asked_ms": round(err, 2),
             "inside_clip": bool(0 <= tv <= clip.duration)}
        if deg is not None:
            s.update(asked_deg=deg, deg_at_frame=round(deg + rate * err / 1000, 3), deg_error=round(rate * err / 1000, 3))
        shots.append(s)
        want.append(int(i))
    frames = {i: f.copy() for i, f in clip.decode(sorted(set(want)))}
    first = frames[want[0]]
    win = stills.screen.window_info(hwnd, first.shape) if plat.window_exists(hwnd) else {
        "title": clip.source["title"], "process": clip.source["process"], "class": clip.source.get("class"),
        "frame_size": [clip.width, clip.height], "client_px": [0, 0, clip.width, clip.height]}
    try:                                          # saved anchors, the app's pins regions and its scope
        anchors, scope = ctx.aim(win) if win.get("frame_size") else ({}, None)
    except (ClipError, KeyError):
        anchors, scope = {}, None
    ref = _aim(None, d0, win, scope is not None)
    ref.pop("element", None)                      # a recorded frame has no live page to ask
    box, region = stills.aim.pick_region(first, ref, win, anchors, None, scope=scope)
    x, y, w, h = box
    images = [np.ascontiguousarray(frames[i][y:y + h, x:x + w]) for i in want]
    interval = 1000.0 / max(1e-6, clip.health.get("fps_active") or clip.source.get("fps") or 60)
    how = {"mode": "timed", "video_capture_id": clip.id, "start": {"wall": iso(start_wall), "video_s": round(t0, 4),
                                                          "source": source, "uncertainty_ms": round(unc, 1)},
           "recorded": {"frames": clip.n, "duration_s": round(clip.duration, 3), "fps_active": clip.health.get("fps_active"),
                        "frame_interval_ms": round(interval, 2)},
           "max_abs_frame_minus_asked_ms": round(max(abs(s["frame_minus_asked_ms"]) for s in shots), 2),
           "note": "pictures are lossless PNGs of frames decoded from the recording (H.264 4:4:4, CRF 8): good for "
                   "shape and placement, not for exact colour; use lockstep for colour work"}
    out = _finish(ctx, spec, hwnd, win, region, None, shots, images, how, clip)
    out["outside_clip"] = [s["label"] for s in shots if not s["inside_clip"]]
    return out
