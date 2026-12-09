"""The MCP tools (stdio): screenshots, measurements, recordings and timing analysis of app windows.

This module is the tool definitions and the state they share (the clip store, running recordings, what
was launched). The work is in the modules each tool calls; start-up and shutdown are in app.py.
Everything runs locally. No model is called and nothing leaves the machine.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import threading
import time
import traceback

import anyio
import numpy as np
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from . import analysis, camera, capture, config, features, launch as launcher, log as logs, policy, sequences
from . import __version__, helpdocs, remote, stills, tracking, validate
from .clips import ClipError, ClipStore, DEFAULT_TTL_S, HOME, clamp_ttl, iso
from .clips import import_video as import_video_file
from .errors import MissingDependency, TargetError, UsageError
from .feeds import compare as feed_compare, endpoint as feed_endpoint, store as feeds
from .platform import plat

INSTRUCTIONS = """Use this when you need to see or check what an app shows, still or moving: take a
screenshot of an app window, measure it (colours, sizes, gaps, alignment, contrast, what changed), record
video of it and answer timing and motion questions frame by frame. Works on any window, an image file or
a video file. No AI model inside: results are measurements plus small pictures (PNG paths) that you read.

Target: launch (opens a URL, file or program without taking focus) or list_windows gives one:
{"launch": id} | {"handle": n} | {"title": "..."} | {"process": "..."}. launch(url, headless=true) opens a
page no desktop shows (the default where there is no desktop): same tools, exact pixels, keys and clicks.
Screenshots: screenshot stores the window at native resolution and returns a small overview; look closer
with {"capture_id", "region"}, which is cut from the stored capture and never captured again, so it shows
the same moment. The inspect_* tools measure first and write a picture only when asked or when the picture
is the point. inspect_layout numbers a window's regions; pins names places, drills down a 3x3 grid and
gives screen px for clicking. screenshot_sequence takes a shot after each change you make;
screenshot_batch does it in one call when every step is a hook.
Video: record_video (or recording: start / stop, a replay buffer, marks, keys) -> video_frame to check
the aim -> analyze_video, one window per question (when did it happen?) -> track_motion (how does it
move?) and motion_image (kymograph, onion skin) -> compare_videos for before / after.
Everything stored has a capture_id, is deleted 10 minutes after its last use unless kept, and survives a
server restart inside that time. manage keeps or deletes captures and closes what launch opened.
Pictures report size and tokens (about width x height / 750: an estimate, status.tokens has the formula).
`out` on a tool bounds them: {"scale", "max_side", "picture", "budget": {"max_tokens", "max_images"}}.
Regions: [x, y, w, h]. Video tools take fractions of the captured window image (title bar and border
included); screenshot tools take native px of the stored image, or fractions when every value is <= 1.
Keyframes: {"video_s": 1.5} | {"wall": "13:10:31.8"} (or ISO 8601, epoch) | {"mark": name} |
{"app_event": name} (with "feed": id, an events feed, or event_log).
Feeds (feed, compare_feeds) put an app's own events and values, or a device's frames, on the same clock.
Frames arrive only when the window redraws: judge capture rate by capture_health.fps_active and
idle_share. A covered Chromium window slows its own timers and rendering; capture_health says when that
was possible.
Automatic results are best-effort: boxes and verdicts found from pixels or from change (layout regions,
detect, trim, seams, flicker, colour keys, change waits) carry `source` and a `verify` hint. If one looks
off, use a manual method (pins, an explicit region, a grid path, app-structure sources) or look at the
picture.
Recommended pieces are separate installs (the intended setup is the [recommended] extra plus FFmpeg and a Chromium browser), found when used: status.features says which are there (FFmpeg, the
capture backend, a browser, UI Automation) and how to install a missing one; a tool that needs one says so.
The server's owner can switch capabilities off (shell and HTTP hooks and file paths outside its folders
are off by default); a refused call says which setting applies, and status.policy lists them.
Call help(topic) for details and worked examples; help() lists topics."""

mcp = MCPServer("visual_inspection", instructions=INSTRUCTIONS, version=__version__)
store = ClipStore()
feeds.bind(store)
recorders: dict[str, capture.Recorder] = {}
launches: dict[str, launcher.Launch] = {}
_seq = [0]
_seq_lock = threading.Lock()
LIVE_ROOT = HOME / "_live"
LIVE = LIVE_ROOT / str(os.getpid())      # live previews of this server only: another server's are not ours to delete


def _fail(e: Exception) -> dict:
    out = {"error": str(e)}
    if isinstance(e, TargetError) and e.candidates:
        out["candidates"] = e.candidates
    if isinstance(e, MissingDependency) and e.feature:
        out["missing"] = e.feature          # its key in status.features
    if isinstance(e, UsageError):
        out["help"] = e.topic               # the call itself was wrong: _logged names the topic and points to it
    if not isinstance(e, (ClipError, TargetError)):
        out["trace"] = traceback.format_exc(limit=3)
    return out


def _clean(o):
    """Plain JSON types only (numpy scalars and arrays creep in from the analysis)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


async def _run(fn, *a, **k):
    def call():
        try:
            out = _clean(fn(*a, **k))
            return remote.add_urls(out, store.home) if remote.running() else out
        except Exception as e:  # tools answer with {"error": ...} instead of a protocol error
            return _fail(e)
    return await anyio.to_thread.run_sync(call)


def _new_id(prefix: str) -> str:
    with _seq_lock:
        _seq[0] += 1
        return f"{prefix}_{_seq[0]}"


def _clip_result(clip, extra: dict | None = None) -> dict:
    return {**clip.summary(), "capture_health": clip.health, **(extra or {})}


def _resolve(target) -> int:
    """A target is a window ({"handle"} / {"title"} / {"process"}) or something the launch tool opened
    ({"launch": id})."""
    if isinstance(target, dict) and target.get("launch"):
        e = launches.get(str(target["launch"]))
        if e is None:
            raise ClipError(f"unknown launch {target['launch']!r}; open: {sorted(launches)}")
        if not e.hwnd or not plat.window_exists(e.hwnd):
            raise ClipError(f"the window opened by {e.id} has closed")
        return int(e.hwnd)       # what launch opened is the client's own, visible window or headless page
    if policy.allowed("desktop_windows"):
        return plat.resolve_target(target)
    # the remote profile: headless pages, windows launch opened, and the owner's VISUAL_INSPECTION_REMOTE_WINDOWS
    try:
        hwnd = plat.resolve_target(target)
    except TargetError as e:      # never name a window the client may not see
        seen = [c for c in (e.candidates or []) if isinstance(c, dict) and _window_shown(c)]
        if e.candidates and not seen:
            raise policy.desktop_refusal(target) from None
        if len(seen) == 1:
            return int(seen[0]["handle"])
        if seen:
            raise TargetError(f"{len(seen)} windows match {target}; pass a handle", seen) from None
        raise
    if _window_shown({"handle": hwnd}):
        return hwnd
    raise policy.desktop_refusal(target)


def _window_shown(w: dict) -> bool:
    """A window the client may see: a headless page, a window launch opened, or one the policy lets through."""
    hwnd = w.get("handle")
    if w.get("headless") or (hwnd and plat.is_headless(hwnd)):
        return True
    if hwnd and any(e.hwnd and int(e.hwnd) == int(hwnd) for e in launches.values()):
        return True
    if policy.allowed("desktop_windows"):
        return True
    if "title" not in w or "process" not in w:
        try:
            w = {**w, **plat.describe(hwnd)}
        except Exception:
            return False
    return policy.window_listed(w.get("title"), w.get("process"))


def _start(target, fps, max_width, mode, ring_s, keep, ttl_s, max_duration_s=capture.MAX_RECORD_S):
    """target: a target, or a window id it was already resolved to."""
    # every number is checked before anything is started
    fps = validate.number(fps, "fps", 0, 1000, default=0) or None
    max_width = validate.integer(max_width, "max_width", 0, 32768, default=0) or None
    ring_s = validate.number(ring_s, "seconds", 0, default=0)
    max_duration_s = validate.number(max_duration_s, "max_duration_s", 0, default=capture.MAX_RECORD_S)
    ttl_s = validate.number(ttl_s, "ttl_s", 0, default=DEFAULT_TTL_S) or DEFAULT_TTL_S
    hwnd = target if isinstance(target, int) and not isinstance(target, bool) else _resolve(target)
    return capture.Recorder(store, hwnd, fps, max_width, mode, ring_s, keep, ttl_s, max_duration_s).start()


def _headless_target(target) -> bool:
    """The target names a headless page, as far as can be told without looking for it: a headless launch or
    handle; anything else is a desktop window, except where there are no desktop windows."""
    if not isinstance(target, dict):
        return False
    if target.get("launch"):
        e = launches.get(str(target["launch"]))
        return bool(e and e.headless)
    if target.get("handle"):
        return plat.is_headless(target["handle"])
    return not plat.supported


def _check_keys(keys, duration_s: float, headless: bool = False) -> list[dict]:
    """record_video's `keys`, checked whole before the recording starts: [{"key", "at_s", "mark"}] in time order.
    headless: they go to a headless page, which takes keys a desktop window would refuse."""
    if not keys:
        return []
    policy.require("keys")
    if not isinstance(keys, (list, tuple)):
        raise UsageError('keys must be a list such as [{"key": "space", "at_s": 1.0, "mark": "jump"}]')
    out = []
    for i, k in enumerate(keys):
        if not isinstance(k, dict) or not isinstance(k.get("key"), str) or not k["key"]:
            raise UsageError(f'keys[{i}] must be an object with a "key" (a key name), not {k!r}')
        at = validate.number(k.get("at_s"), f"keys[{i}].at_s", 0, default=0.0)
        if at > duration_s:
            raise UsageError(f"keys[{i}].at_s is {at:g} s, after the recording ends ({duration_s:g} s)")
        # an unknown or untypable key is refused here, before anything starts
        plat.headless.key_code(k["key"]) if headless else plat.key_code(k["key"])
        mark_name = k.get("mark") or f"key_{k['key']}"
        if not isinstance(mark_name, str):
            raise UsageError(f"keys[{i}].mark must be a name, not {mark_name!r}")
        out.append({"key": k["key"], "at_s": at, "mark": mark_name})
    return sorted(out, key=lambda k: k["at_s"])


def _rec(recording_id: str) -> capture.Recorder:
    r = recorders.get(recording_id)
    if r is None:
        raise ClipError(f"unknown recording or buffer {recording_id!r}; active: {sorted(recorders)}")
    return r


OUT_KEYS = ("scale", "max_side", "picture", "budget", "max_tokens", "max_images")


def _out(out) -> tuple:
    """A tool's `out` object as (budget, scale, max_side, picture). picture is None when not given."""
    if out is None:
        return None, None, None, None
    if not isinstance(out, dict):
        raise UsageError.about("out", 'out is an object: {"scale", "max_side", "picture", "budget": {"max_tokens", '
                               '"max_images"}}')
    odd = sorted(set(out) - set(OUT_KEYS))
    if odd:
        raise UsageError.about("out", f"out has no {odd[0]!r}; it takes: scale, max_side, picture, budget")
    budget = out.get("budget")
    flat = {k: out[k] for k in ("max_tokens", "max_images") if out.get(k) is not None}
    if flat:
        budget = {**(budget or {}), **flat}
    return budget, out.get("scale") or None, out.get("max_side") or None, out.get("picture")


def _need(value, name: str, action: str):
    if value in (None, "", {}):
        raise UsageError(f'action "{action}" needs {name}')
    return value


def _switch(tool: str, value):
    """The argument that picks what `tool` does (its action, find or mode), checked against the values that
    have a help topic: helpdocs.SWITCHES is the one list of them."""
    if value not in helpdocs.SWITCHES[tool][1]:
        raise UsageError(helpdocs.one_of(tool))
    return value


# ------------------------------------------------------------------ windows

@mcp.tool()
async def list_windows(query: str = "", target: dict | None = None, action: str = "") -> dict:
    """List the open app windows that can be captured, to choose a target. Optionally change one window.

    query: case-insensitive substring of the title or process name. Headless pages the server opened are
    listed too, with "headless": true, their url and viewport.
    Each window: handle, title, process, rect (physical px), minimized, occluded_fraction, capturable_now,
    display_refresh_hz, and notes (a covered Chromium window throttles itself; elevated; HDR monitor). Also
    monitors and display_refresh_hz (the fastest monitor: the ceiling for a capture rate). A covered window
    can still be captured; a minimized one cannot. Nothing is changed unless you give
    target + action: "restore_no_focus" (un-minimize without activating), "send_to_back" (behind other
    windows; it keeps rendering at full rate), "park_offscreen" (rarely useful: off-screen windows are
    throttled to a few fps), "unpark". Returns {action, window}.
    """
    def go():
        if action or target:
            if not action:
                raise UsageError(helpdocs.one_of("list_windows") + " (to list windows, give neither target nor action)")
            _switch("list_windows", action)
            hwnd = _resolve(_need(target, "target", action))
            policy.require_desktop("window_moves", hwnd)
            return {"action": action, "window": getattr(plat, action)(hwnd)}
        if not plat.supported:          # no native windows here: headless pages only
            return {"windows": plat.headless.list_windows(query or None), "display_refresh_hz": plat.compositor_hz(),
                    "monitors": [], "note": plat.features()["platform"]["reason"]}
        shown = plat.list_windows(query or None)
        hidden = {}
        if not policy.allowed("desktop_windows"):       # the remote profile: only what the client may see
            shown = [w for w in shown if _window_shown(w)]
            hidden = {"remote_profile": "desktop windows are not listed in remote mode, except those the server's "
                                        "owner lets through (help(\"remote\"))"}
        return {"windows": shown, **hidden, "display_refresh_hz": plat.compositor_hz(),
                "monitors": [{k: m.get(k) for k in ("index", "primary", "rect", "refresh_hz", "scale", "hdr")}
                             for m in plat.monitors()],
                # only when this process is not per-monitor DPI aware: coordinates are then scaled
                **({"dpi_warning": w} if (w := plat.dpi_awareness().get("warning")) else {})}
    return await _run(go)


@mcp.tool()
async def launch(url: str = "", file: str = "", exe: str = "", args: list[str] | None = None,
                 placement: str = "auto", size: list[int] | None = None, app_mode: bool = True,
                 query: str = "", wait_title: str = "", timeout_s: float = 20, devtools: bool = True,
                 headless: bool | None = None, dpr: float = 0) -> dict:
    """Open an app, a file or a web page in a window to inspect, without disturbing the user: the window
    never takes the focus and is placed out of the way.

    One of: url (http, https, file, about or data), file (opened in the browser; `query` is appended,
    e.g. "?demo"), exe (any program, with args).
    A url or file opens in a Chromium-family browser found on the computer (Chrome, Chromium, Brave,
    Vivaldi, Edge; status.features.browser says which, and how to choose) with a throwaway profile and
    the flags that keep a covered page at full speed. args for it must be switches; those that expose the
    DevTools port, change the profile or start programs are refused.
    placement: "auto" (a monitor other than the foreground window's; with one monitor, beneath the
      foreground window) | "background" | "free_space" | "monitor:N" | "x,y,w,h" (physical px).
    size: [width, height] px (default 1100 x 820 for a page; a program keeps its own).
    app_mode: no tabs or address bar. devtools: a DevTools port on 127.0.0.1 for element lookup, js hooks
    and viewport checks (any local process can reach it while the browser is open); false = off.
    headless: true = a page no desktop shows (no window, nothing to place, focus untouched); size is then
      its viewport in CSS px (default 1280 x 800) and dpr its device pixel ratio (default 1). Omitted: the
      server's VISUAL_INSPECTION_HEADLESS decides (auto: headless only where there is no desktop; always
      headless in remote mode).
    Returns {launch_id, target (pass it to any tool), handle, rect, placement, foreground_unchanged,
    focus_was_taken_and_returned, browser, ...}; a headless page {launch_id, target, handle, headless,
    viewport, rect, url, ...}. Close it with manage(action="close"); the server closes what it launched
    when the session ends, or at its next start if it was killed.
    """
    def go():
        spec = {"args": args, "placement": placement, "size": size, "app_mode": app_mode, "query": query,
                "wait_title": wait_title or None, "timeout_s": timeout_s, "devtools": devtools,
                "headless": headless, "dpr": dpr or None}
        for k, v in (("url", url), ("file", file), ("exe", exe)):
            if v:
                spec[k] = v
        out = launcher.launch(spec, launches)
        what = {k: v for k, v in (("url", url), ("file", file), ("exe", exe), ("args", args)) if v}
        logs.log.info("launch %s %s -> handle %s at %s (%s)", out.get("launch_id"),
                      json.dumps(logs.brief(what), separators=(",", ":")), out.get("handle"), out.get("rect"),
                      out.get("placement"))
        return out
    return await _run(go)


@mcp.tool()
async def manage(action: str, id: str = "", everything: bool = False, include_kept: bool = False,
                 keep: bool | None = None, ttl_s: float | None = None) -> dict:
    """Close windows this server opened, delete stored captures, or keep them longer.

    action "close": close what launch opened (id = launch_id, or everything=true): its windows, then its
      processes, and the throwaway browser profile. Windows that launch did not open are never touched.
    action "release": delete a capture now (id = capture_id: a screenshot, sequence or video with all its
      pictures), or all with everything=true; kept ones only when named or with include_kept. An imported
      file is never deleted.
    action "keep": change a capture's retention (id = capture_id): keep=true stops auto-deletion, false
      re-enables it; ttl_s = seconds it lives after its last use (30 s to 24 h).
    """
    def go():
        _switch("manage", action)
        if action == "close":
            if everything:
                done = launcher.close_all(launches)
            else:
                e = launches.pop(_need(id, "id (a launch_id) or everything=true", action), None)
                if e is None:
                    raise ClipError(f"unknown launch {id!r}; open: {sorted(launches)}")
                done = [launcher.close(e)]
            for c in done:
                logs.log.info("close %s: closed %s, forced %s, profile deleted %s", c.get("launch_id"),
                              c.get("closed"), c.get("forced"), c.get("profile_deleted"))
            return {"closed": done}
        if action == "release":
            if everything:
                shutil.rmtree(LIVE, ignore_errors=True)       # this server's live previews only
                return {"released": store.release_all(include_kept)}
            _need(id, "id (a capture_id) or everything=true", action)
            return {"released": [id] if store.release(id) else [],
                    "note": None if id not in store.clips else "still present"}
        return store.retain(_need(id, "id (a capture_id)", action), keep, ttl_s).summary()
    return await _run(go)


@mcp.tool()
async def status(errors: int = 5, since: str = "", export: str = "") -> dict:
    """What is running and stored, what is installed, and the log.

    Returns recordings, launches, captures (with time left), defaults and limits, monitors,
    features (each recommended piece, available or missing, with the reason and how to install it: FFmpeg,
      ffprobe, the capture backend and what a fallback loses, the browser, UI Automation),
    tokens (how picture costs are estimated), folders (where captures, profiles and logs are kept),
    policy (capabilities the server's owner switched on or off, and the folders file paths may be in),
    remote (remote mode over HTTP: port, hosts, base_url, sessions, recent refusals),
    log {path, recent}: the last `errors` errors and warnings; every error a tool returns carries its
      error_id. since: only later ones (seconds ago, ISO time or HH:MM:SS).
    export: "hash" | "truncate" | "keep" writes a redacted copy of the log for a bug report (log.export).
    """
    def go():
        try:
            recent = logs.recent(errors, since or None)
            shared = logs.export_redacted(None, export) if export else None
        except ValueError as e:
            raise ClipError(str(e)) from e
        store.sweep()
        for k, r in list(recorders.items()):       # a recording that ended by itself and whose clip has gone
            done = r._finished
            if done is not None and (done[0] == "error" or done[1].id not in store.clips) \
                    and time.monotonic() - (r.finished_at or 0) > DEFAULT_TTL_S:
                recorders.pop(k, None)
        feats = features.state()
        out = {
            "recordings": {k: r.status() for k, r in recorders.items()},
            "launches": [e.info() for e in launches.values()],
            "captures": [c.summary() for c in store.clips.values()],
            "restored_at_start": store.restored, "orphan_folders_removed": store.orphans_removed,
            "defaults": {"pre_ms": analysis.DEFAULT_PRE_MS, "post_ms": analysis.DEFAULT_POST_MS,
                         "min_pre_ms": analysis.MIN_PRE_MS, "min_post_ms": analysis.MIN_POST_MS,
                         "strip_frames": analysis.STRIP_FRAMES[2], "ttl_s": DEFAULT_TTL_S,
                         "budget": analysis.DEFAULT_BUDGET, "fps": "min(60, fastest display refresh)"},
            "limits": {"max_filmstrips": analysis.MAX_FILMSTRIPS, "strip_frames": list(analysis.STRIP_FRAMES[:2]),
                       "max_record_s": capture.MAX_RECORD_S, "max_replay_buffer_s": capture.MAX_RING_S,
                       "min_ttl_s": 30},
            "screenshots": {"budget": stills.core.DEFAULT_BUDGET, "viewport_presets": stills.core.VIEWPORTS,
                            "anchors": sorted(stills.core.GRID_ANCHORS) + list(stills.core.WINDOW_ANCHORS),
                            "views": list(stills.core.VIEW_NAMES) + ["scales", "backgrounds"],
                            "open_sequences": sequences.open_sequences(sctx),
                            "camera_helper": {"views": list(camera.STANDARD_VIEWS), "adapter": "browser"}},
            "platform": {"name": plat.name, "supported": plat.supported},
            "features": feats,
            "tokens": config.token_state(),
            "folders": config.folders(),
            "policy": {**policy.state(), "open_endpoints": feed_endpoint.open_endpoints()},
            "remote": remote.status(),
            "log": {**logs.state(), "recent": recent, **({"export": shared} if shared else {})},
        }
        if plat.supported:
            out["display_refresh_hz"] = plat.compositor_hz()
            out["monitors"] = [{k: m.get(k) for k in ("index", "primary", "rect", "refresh_hz", "scale", "hdr")}
                               for m in plat.monitors()]
            if any(m.get("hdr") for m in plat.monitors()):
                out["hdr_note"] = ("a monitor is in HDR mode: colours captured from a window on it are not reliable "
                                   "(each such capture says so)")
        else:
            out["platform"]["note"] = feats["platform"].get("reason")
        if launcher_leftovers:
            out["leftovers_closed_at_start"] = launcher_leftovers
        out["encoder"] = _encoder_name() if feats["ffmpeg"]["available"] else "unavailable: " + feats["ffmpeg"]["reason"]
        if policy.mode() == "remote":
            _redact_for_remote(out)
        return out
    if export and policy.mode() == "remote":
        return _fail(UsageError.about("status", "export writes a log copy for the owner of this computer; it is not "
                                                "offered to a remote client"))
    return await _run(go)


def _redact_for_remote(out: dict) -> None:
    """A remote client sees status without what this computer's own log and folders would tell it: the log
    can hold titles of desktop windows from earlier local use, and folder paths hold the user's name. The
    folders get the same redaction as the shareable log export. Log rows keep only time, level, tool and
    error id: a title written in free text can't be found reliably, and a remote client already got the
    text of its own errors in the replies, with the same error_id. The owner reads the full log locally."""
    import json as _json
    rows = [{k: r[k] for k in ("time", "level", "tool", "id") if k in r} for r in out["log"].get("recent", [])]
    out["log"] = {"recent": rows, "note": "remote: log rows show time, level, tool and error_id only; the owner "
                  "of this computer has the full log"}
    # every path in the answer (folders, program paths, allowed folders, a package's folder) becomes a
    # placeholder and the user name goes; titles are kept: what a remote client can see is its own pages
    redacted = _json.loads(logs.redact(_json.dumps(out), titles="keep"))
    out.clear()
    out.update(redacted)
    out["folders"]["note"] = "remote: paths on this computer are shown as placeholders"


launcher_leftovers: list[dict] = []     # what the start-up sweep did with programs a killed server left running


def _encoder_name() -> str:
    try:
        return capture.encoder_args()[1]
    except ClipError as e:        # FFmpeg cannot encode: status still answers, and says why
        return f"unavailable: {e}"


# ------------------------------------------------------------------ screenshots

sctx = stills.core.Context(store, launches, _resolve)


@mcp.tool()
async def screenshot(image: dict, viewport: str | dict = "", out: dict | None = None, keep: bool = False,
                     ttl_s: float = DEFAULT_TTL_S) -> dict:
    """Capture a screenshot of an app window (or open an image file, or take a frame of a video), whole or
    cropped. Stored as lossless PNG at native resolution; returns a capture_id and a picture to read.

    image: an image reference, the same object in every screenshot and inspect tool. A source:
      {"target": {"handle"} | {"title"} | {"process"} | {"launch": id}}: a live frame of that window;
      {"path": "file.png"}: an image file (transparency is kept);
      {"capture_id": id}: something stored. It is not captured again: a crop is cut from its native pixels,
        so it shows the same moment (overview first, then look closer). "shot": label picks one shot of a
        sequence; "full": true the whole window a crop came from; for a video, "keyframe" or "frame": n.
    plus an optional crop (the first given wins; then pad, detect and trim apply inside it):
      "region": [x, y, w, h] native px of the source, or fractions when every value is <= 1;
        "region_view": the px were read off a smaller picture (its scale, or its to_native);
      "region_id": n from inspect_layout;
      "anchor": a region named with pins | "window" | "client" | "viewport" (a browser's page area) |
        "titlebar" | a ninth ("top_left", "top", ..., "centre", ..., "bottom_right") | "top_half" ...;
      "element" (live target only), from the app's structure: {"selector": css, "text", "index", "scroll"}
        in a launched browser page, or {"name", "control_type", "automation_id", "class"} in a desktop app;
      "detect": "regions" | "changed" | {"mode", "index", "tol", "min_size", "merge_gap"}: by pixels;
      "trim": true: crop to the subject on a uniform background; "pad": px.
      detect and trim are best-effort (region.source, region.verify): look before relying on them.
    viewport: resize the real window first so its page or client area has this size, capture, put it
      back: "mobile", "tablet", "laptop", "hd", "desktop", "WxH" or an aspect "16:9" (status lists them).
      A headless page's viewport is set directly; image may then also say "full_page": true (the whole
      document), and viewport may be {"width", "height", "dpr", "mobile"}.
    out: {"scale": 0-1, "max_side": px}: a smaller picture for a cheap first look (the stored capture stays
      native; to_native maps its px back); "budget": {"max_tokens": 2000, "max_images": 6}.
    Returns {capture_id, size, tokens, region, window, screen (where the picture was on screen, physical
    px), image {path, size, tokens, scale?, to_native?}, ...}. Read image.path to look.
    """
    def go():
        if not isinstance(image, dict):
            raise UsageError.about("image", 'image is an object: {"target": {...}} | {"path": file} | '
                                   '{"capture_id": id}, plus a crop')
        budget, scale, max_side, _ = _out(out)
        ref = {**image, **({"viewport": viewport} if viewport else {}), **({"keep": True} if keep else {}),
               "ttl_s": ttl_s}
        return stills.measure.still(sctx, ref, budget, scale, max_side)
    return await _run(go)


@mcp.tool()
async def inspect_layout(image: dict, elements: dict | bool | None = None, changed: dict | bool | None = None,
                         previous: str = "", min_size: int = 24, max_regions: int = 40, screen: bool = False,
                         out: dict | None = None) -> dict:
    """Map a window's layout: split it (or a region of a stored capture) into numbered regions in one call,
    or list its page elements / desktop controls with their boxes. Facts only: you choose the region.

    image: an image reference (see screenshot). {"target": ...} captures the window and reads the app's
      structure too; a stored capture is mapped from its pixels.
    Regions come from: window (frame, client, page area, title bar); cdp (page elements) or uia (desktop
      controls), with name and role; image (separators and edges cut the picture into panels and blocks);
      changed. image and changed regions are best-effort guesses from pixels (`verify`); the others are
      read from the app.
    changed: true (against the last capture of this window) | {"watch_ms": 400} | {"capture_id": id}: each
      region gets change_share, so an animating view stands out.
    previous: capture_id of an earlier map: the same things keep their ids and report moved [dx, dy].
    min_size: smallest region side, px. screen: add each region's screen box. out.picture (default true):
      the capture with the ids drawn on it, at out.scale / max_side (default 800).
    elements: instead of a map, only list elements (numbers only; `image` must be {"target": ...}): true,
      or {"selector": css, "text"} for a launched browser page, {"name", "control_type"} for a desktop
      app, "via": "auto" | "cdp" | "uia", "limit": 60.
    Returns {capture_id, regions [{id, px, source, name?, role?, parent?, change_share?}], image, ...} |
    {via, count, elements [{i, px, ...}]}. Then {"capture_id", "region_id"} in any tool cuts that region
    from this same capture.
    """
    def go():
        budget, scale, max_side, picture = _out(out)
        if elements:
            target = image.get("target") if isinstance(image, dict) else None
            if not target:
                raise UsageError('elements needs a live window: image = {"target": {...}}')
            return stills.aim.list_elements(sctx, target, {} if elements is True else dict(elements))
        spec = {"changed": changed, "previous": previous or None, "min_size": min_size, "max_regions": max_regions,
                "screen": screen, "image": True if picture is None else bool(picture)}
        return stills.layoutmap.layout_map(sctx, image, spec, budget, scale, max_side)
    return await _run(go)


@mcp.tool()
async def pins(action: str = "get", target: dict | None = None, image: dict | None = None, pins: dict | None = None,
               regions: dict | None = None, names: list[str] | None = None, scope: str = "", cell: str = "",
               file: str = "", settings: dict | None = None, view: dict | float | None = None,
               out: dict | None = None) -> dict:
    """Point at places in a window and keep them: named pins and regions, a working scope, a 3x3 drill-down
    grid, and any position as screen px for clicking. Pins are positions relative to the window; nothing
    is re-found by appearance.

    target: the window. image: a capture of it (an image reference); positions are then in its px.
    A position: [x, y] px (`view`: read off a smaller picture, its to_native or scale) | {"uv": [u, v]} |
      {"frame_px": [x, y]} | a grid cell "5.3.7".
    action:
      "set": store pins {name: position | {"at" | "uv", "anchor"}} and regions {name: {"pins": [names]} |
        {"box": [x, y, w, h]} | {"uv": [u, v, w, h]} | {"corners": [position, position]} | {"cell": "5.3"}
        | {"region_id": n}}. anchor: how it follows a resize: "uv" (default) or a fixed offset from
        "top-left" | "top-right" | "bottom-left" | "bottom-right" | "top" | "bottom" | "left" | "right".
        Also scope, and settings {"scale", "max_side", "budget", "title"} (defaults for this app).
      "get": pins and regions (all, or names) in every space: frame_px, window_uv, client_px, screen
        (physical px), image_px. out.picture: true draws them on a small overview, the only check that
        they sit right. pins / regions passed here are converted, not stored.
      "grid": the cell at `cell` ("" = the whole image or scope) as a small picture with its 9 sub-cells
        numbered 1-9 from the top-left, and its box in every space. Add a digit to go deeper; ".c"
        recentres; a final "@u,v" is a point in the cell.
      "scope": region `scope` becomes this window's working area ("" clears).
      "remove": names (none = all).
      "save" / "load": `file` (a .json file, or a folder). Nothing is saved unless you call save: ASK THE
        USER FIRST, and follow the project's rules on where files go.
    """
    def go():
        budget, scale, max_side, picture = _out(out)
        _switch("pins", (action or "get").lower() if isinstance(action, str) else action)
        return stills.pinstool.pins_tool(sctx, action, target, image, pins, regions, names, scope or None, settings, cell,
                                file, view, bool(picture), budget, scale, max_side)
    return await _run(go)


@mcp.tool()
async def inspect_zoom(image: dict, factor: int = 0, grid: bool = True, rulers: bool = True,
                       out: dict | None = None) -> dict:
    """Zoom into a small crop pixel for pixel (nearest neighbour, nothing smoothed), with a pixel grid and
    rulers: for judging single pixels (borders, antialiasing, 1 px offsets).

    image: an image reference (see screenshot); crop to what you want enlarged.
    factor: whole number up to 32; 0 = the largest that keeps the picture within about 640 px and the
    budget (out.budget). Returns {capture_id, zoom, to_native, distinct_colours, pixels_hex (rows of hex,
    for crops up to 144 px), image}. A crop too large to show pixel for pixel is refused with the size
    that fits.
    """
    return await _run(lambda: stills.measure.zoom(sctx, image, factor, grid, rulers, _out(out)[0]))


@mcp.tool()
async def inspect_colour(image: dict, points: list | None = None, palette: int = 0, targets: dict | None = None,
                         contrast: dict | bool | None = None, same: list | str | None = None,
                         tolerance: float = 2.0, merge_delta_e: float = 0, out: dict | None = None) -> dict:
    """Measure colour (color) in a screenshot: eyedropper, dominant palette, distance to the palette you
    meant (CIEDE2000), WCAG text contrast.

    image: an image reference (see screenshot).
    points: eyedropper positions in the crop: [x, y] (fractions when both <= 1) or {"at", "patch": 5,
      "label"}.
    palette: N = the N dominant colours and their share. merge_delta_e: colours closer than this count
      as one.
    targets: {"name": "#rrggbb"}: each found colour gets its nearest target and delta E; beyond
      `tolerance` it is off_palette. Unreliable in a lit 3D view: use same.
    same: [{"name", "at": [[x, y, w, h] | [x, y], ...]}]: places meant to be one colour, compared with
      each other; or "auto": palette colours that are nearly, not quite, the same.
    contrast: true = WCAG contrast of the text in the crop against its background, or {"fg", "bg": "#hex"
      | [x, y]}. Colours picked automatically are a guess (contrast.verify): name them to be sure.
    out.picture: also a swatch sheet. Returns hex, rgb, hsl, oklch per point; palette; *_against_targets;
    contrast {ratio, wcag}; same {groups, all_match}.
    """
    def go():
        budget, scale, max_side, picture = _out(out)
        spec = {"points": points, "palette": palette, "targets": targets, "contrast": contrast, "same": same,
                "tolerance": tolerance, "merge_delta_e": merge_delta_e or None, "image": bool(picture)}
        return stills.measure.colour(sctx, image, spec, budget, scale, max_side)
    return await _run(go)


@mcp.tool()
async def inspect_geometry(image: dict, find: str = "boxes", boxes: list | None = None, options: dict | None = None,
                           grid: dict | None = None, colour: dict | str | None = None, seams: dict | None = None,
                           flicker: dict | bool | None = None, out: dict | None = None) -> dict:
    """Measure layout in px: positions, sizes, gaps and alignment ("is this aligned?"), thin seams and
    gaps between parts, and flicker (pixels that change while nothing should move).

    image: an image reference (see screenshot).
    find "boxes" (default): boxes are connected regions that differ from the background, or `boxes`
      [[x, y, w, h], ...] you give (e.g. from inspect_layout), or with colour ("#rrggbb" or {"hex",
      "hue_deg", "chroma", "lightness"}) the blobs near that colour, for lit 3D views.
      options: {"tol": 12, "min_size": 3, "merge_gap": 0 (joins letters into words), "depth": 1, "bg":
      "#hex", "near_px": 2 (edges or sizes that differ by 1..near_px are near-misses), "gap_tol": 0}.
      grid: {"step": 8, "origin": [0, 0]} lists edges off the grid.
      Returns boxes, alignment_near_misses, size_near_misses, rows / columns with gaps, uneven_spacing,
      grid, edges. Boxes found from pixels or a colour key are best-effort (found.source, found.verify).
    find "seams": lines 1 to max_width px wide. seams: {"max_width": 3, "min_length": 12, "min_contrast":
      12, "polarity": "dark" | "light" | "both"}. Returns seams [{orientation, box, length, width, ...}].
    find "flicker" (or flicker given): true or {"frames": 8, "interval_ms": 0, "threshold": 8,
      "min_flips": 2}: frames of a live target, the shots of a sequence, or a video. Returns verdict
      (stable | flicker | changed), flicker_share, regions.
    Seams and flicker are best-effort pixel findings (source, verify): confirm with the picture.
    out.picture: the crop with the findings marked. Coordinates are px of the crop.
    """
    def go():
        budget, scale, max_side, picture = _out(out)
        what = "flicker" if flicker and find == "boxes" else _switch("inspect_geometry", find)
        if what in ("seams", "flicker"):
            spec = {**(seams or {}), "flicker": (flicker or True) if what == "flicker" else None,
                    "image": bool(picture)}
            return stills.measure.seams(sctx, image, spec, budget, scale, max_side)
        spec = {**(options or {}), "boxes": boxes, "grid": grid, "colour": colour, "image": bool(picture)}
        return stills.measure.geometry(sctx, image, spec, budget, scale, max_side)
    return await _run(go)


CONTEXT_VIEWS = ("scales", "backgrounds")


@mcp.tool()
async def inspect_views(image: dict | None = None, views: list[str] | None = None, items: list | None = None,
                        options: dict | None = None, separate: bool = False, include_original: bool = True,
                        out: dict | None = None) -> dict:
    """See a screenshot differently, or several side by side, on one labelled sheet (a contact sheet),
    with the numbers each view stands for.

    image: an image reference (see screenshot), with views: any of "value" (lightness only), "deuteranopia",
      "protanopia", "tritanopia" (or "cvd" for all three colour-blind views), "mirror", "squint" (blurred
      and small: only the big shapes), "silhouette", "enhance" (levels stretched; labelled ENHANCED).
      options: {"squint_strength", "enhance": "levels" | "clahe", "low_pct", "high_pct", "gamma", "tol",
      "bg"}. separate: one file per view.
    views ["scales"]: the crop at 1x, 0.5x, 0.25x and as a 64 px thumbnail, with how much survives
      (ssim_against_full): does it still read small?
    views ["backgrounds"]: an image file with transparency on light, dark and busy backgrounds, with alpha
      statistics (fringes and halos).
    items: instead of image, pack several image references into one sheet inside the budget; each may
      carry "label" and "zoom": n. All get the same scale, so relative sizes stay true.
    Returns {capture_id, numbers | scales | alpha | items, image {path, size, tokens}, sheet, budget}.
    """
    def go():
        budget, scale, max_side, _ = _out(out)
        if items is not None:
            if image or views:
                raise UsageError("give items (a sheet of several pictures) or image + views, not both")
            return stills.measure.sheet(sctx, items, budget, scale, max_side)
        _need(image, "image (or items)", "inspect_views")
        which = list(views or [])
        special = [v for v in which if v in CONTEXT_VIEWS]
        if special:
            if len(which) != 1:
                raise UsageError(f'"{special[0]}" is a sheet of its own: ask for it alone, views: ["{special[0]}"]')
            return stills.measure.context(sctx, image, special[0], budget, scale, max_side)
        return stills.measure.views(sctx, image, which, options, budget, separate, include_original, scale, max_side)
    return await _run(go)


@mcp.tool()
async def compare_screenshots(a: dict, b: dict, mode: str = "before_after", outputs: list[str] | None = None,
                              threshold: int = 4, align: str = "auto", reference_scale: float = 0,
                              opacity: float = 0.5, out: dict | None = None) -> dict:
    """Compare two screenshots: what changed between before and after, or how a capture differs from a
    mockup or reference image. Numbers by default; pictures only for the outputs you name.

    a, b: image references (see screenshot).
    mode "before_after": the same framing at two moments (sizes must match). The changed area is found
      from pixels above `threshold` (0-255): best-effort (difference.source, difference.verify).
    mode "reference": a is the mockup, b the capture; they are aligned first (resized when the aspect
      matches, searched for when a is smaller, shifted to a fraction of a pixel when sizes are equal).
      reference_scale: reference px to image px. align "none" skips the shift.
    outputs: any of "heatmap", "blink" (a and b as two files with identical framing), "overlay" (b at
      `opacity` over a), "side_by_side"; cropped to the changed area plus a margin.
    Returns {alignment, difference {identical, ssim, changed_share, changed_box, regions, delta_e_of_changed,
    ...}, images, budget}.
    """
    def go():
        budget, scale, max_side, _ = _out(out)
        _switch("compare_screenshots", mode)
        spec = {"mode": mode, "outputs": outputs, "threshold": threshold, "align": align,
                "scale": reference_scale or None, "opacity": opacity}
        return stills.measure.compare(sctx, a, b, spec, budget, scale, max_side)
    return await _run(go)


@mcp.tool()
async def screenshot_sequence(action: str, target: dict | None = None, sequence_id: str = "", label: str = "",
                              wait: dict | str | None = None, capture: dict | None = None,
                              defaults: dict | None = None, first_shot: dict | str | None = None,
                              sheet: bool = True, out: dict | None = None, hook: dict | None = None) -> dict:
    """Take a series of screenshots of one window while YOU change the app between shots; ends with one
    labelled contact sheet. The usual way to capture several states.

    action "start" (target): opens a sequence, stores a baseline frame, returns sequence_id. defaults for
      every shot: {"wait", "capture", "scale", "max_side", "settle_ms": 80, "timeout_ms": 3000, "keep",
      "ttl_s"}. first_shot: a label: also store what is on screen now. Nothing is run in the app.
    action "shot" (sequence_id, label): after you changed the app with your own tools, waits until the
      window shows something new since the previous shot and holds still, then stores that frame.
      wait: "change" (default) | {"change": "window" | "region", "timeout_ms", "settle_ms"} | {"ms": N} |
        "none". After timeout_ms without a change the frame is stored with evidence "timeout".
      hook: an action this tool runs first, as in screenshot_batch: {"key": "space"}, {"click": [x, y]}
        (page px of a headless page), {"type": "js", "expression"}, ...
      capture: this shot's crop, {"region" | "anchor" | "element" | "detect", "pad", "trim"} as in
        screenshot (default: a browser's page area, else the client area; a pins scope applies).
      A change wait is best-effort (source, verify): it cannot tell your change from another one.
      Call shots one after another, never in parallel.
    action "end" (sequence_id): every shot's evidence and, unless sheet=false, one sheet of all shots.
    out: {"scale", "max_side"}: also a smaller view of the shot / a smaller sheet; "budget" for the sheet.
    Each shot is {"capture_id", "shot": label} for screenshot and the inspect tools. The sequence is a
    capture: each shot renews its 10 minutes.
    """
    def go():
        budget, scale, max_side, _ = _out(out)
        _switch("screenshot_sequence", action)
        if action == "start":
            return sequences.sequence_start(sctx, _need(target, "target", action), defaults, first_shot)
        _need(sequence_id, "sequence_id", action)
        if action == "shot":
            return sequences.sequence_shot(sctx, sequence_id, label, wait, capture, scale, max_side, hook)
        if hook:
            raise UsageError('hook goes with action "shot" only')
        return sequences.sequence_end(sctx, sequence_id, sheet, budget, scale, max_side)
    return await _run(go)


@mcp.tool()
async def screenshot_batch(target: dict, steps: list | None = None, hook: dict | None = None,
                           capture: dict | None = None, wait: dict | str | None = None, trim: bool = False,
                           settle_ms: float = 80, timeout_ms: float = 3000, camera: dict | None = None,
                           timed: dict | None = None, sheet: bool = True, out: dict | None = None,
                           keep: bool = False, ttl_s: float = DEFAULT_TTL_S) -> dict:
    """Take a whole series of screenshots in one call, when each step's change can be written as a hook
    (cheaper than screenshot_sequence). Nothing is run unless you pass a hook.

    steps: [{"label", "action"?, "wait"?, "capture"?}], in order.
      action: a hook run before the shot: {"type": "js", "expression"} (a launched browser page; a promise
        is awaited) | {"type": "viewport", "size": "mobile" | [w, h]} | {"type": "key", "key"} |
        {"type": "click", "at": [x, y]} (page px of a headless page) | {"type": "shell", "command"} |
        {"type": "http", "url", "method", "body"}. A step without one gets `hook`, with {field} replaced
        by that field of the step ({label}, {json}): written as JSON in a js hook, inserted as is (not
        quoted) in shell and http. Those two are off unless the server's owner allows them; the error
        says how.
      wait: "change" (default after an action) | "none" | {"ms": N} | {"change": "window", "timeout_ms",
        "settle_ms"}. capture: the crop, as in screenshot_sequence.
    Each shot reports evidence ("changed", "confirmed_unchanged", "changed_not_settled", "timeout",
      "waited", "not_waited"). Change waits are best-effort (each shot's source, verify).
    trim: crop every shot to the union of the subjects' boxes.
    camera: helper that writes the steps for a 3D page exposing window.__capture.setCamera / getBounds:
      {"views": "standard" | [names] | {"turntable": N}, "framing", "adapter"} (details in the README).
    timed: pull frames at set times from a recording instead: {"at_s": [...], "start": hook, "angles",
      "duration_s", "fps"} (details in the README).
    sheet: all shots on one labelled picture inside out.budget.
    Returns {capture_id, shots [{label, presented, evidence, shot, path, ...}], sheet, ...}. Each shot is
    {"capture_id", "shot": label} for screenshot and the inspect tools.
    """
    def go():
        budget, scale, max_side, _ = _out(out)
        if timed is not None and not isinstance(timed, dict):
            raise UsageError('timed is an object: {"at_s": [...], "start": hook, "angles", "duration_s", "fps"}')
        t = timed or {}
        spec = {"target": target, "steps": steps, "hook": hook, "camera": camera, "capture": capture, "wait": wait,
                "trim": trim, "settle_ms": settle_ms, "timeout_ms": timeout_ms,
                "mode": "timed" if timed is not None else "lockstep", "start": t.get("start"),
                "at_s": t.get("at_s"), "angles": t.get("angles"), "duration_s": t.get("duration_s") or None,
                "fps": t.get("fps") or None, "sheet": sheet, "scale": scale, "max_side": max_side, "keep": keep,
                "ttl_s": ttl_s, "budget": budget}
        return sequences.capture_sequence(sctx, {k: v for k, v in spec.items() if v is not None})
    return await _run(go)


# ------------------------------------------------------------------ video

@mcp.tool()
async def record_video(target: dict, duration_s: float, fps: float = 0, max_width: int = 0,
                       keys: list[dict] | None = None, keep: bool = False, ttl_s: float = DEFAULT_TTL_S) -> dict:
    """Record video of one app window for a fixed time (blocks until done) and return it as a capture to
    analyze. Only that window is captured, even when other windows cover it.

    target: {"handle"} | {"title"} | {"process"} | {"launch": id}. A minimized window is refused.
    duration_s: 0.2-120. fps: 0 = min(60, fastest display refresh); higher values are clamped to it.
      Frames arrive only when the window redraws: read capture_health.fps_active and idle_share, not
      frames / duration.
    max_width: downscale to this width in px; 0 = native.
    keys: [{"key": "space", "at_s": 1.0, "mark": "jump"}]: the key is posted to the window at that offset
      (no focus change) and a mark with the send time is stored. Apps that poll raw input ignore it.
    keep: never auto-delete. ttl_s: seconds it lives after its last use (default 600).
    Returns {capture_id, frames, duration_s, size, marks, expires_in_s, capture_health}.
    """
    def go():
        d = validate.number(duration_s, "duration_s", 0.2, capture.MAX_RECORD_S, clamp=True)
        todo = _check_keys(keys, d, _headless_target(target))
        hwnd = target
        if todo and not policy.allowed("desktop_keys"):    # keys to a desktop window: refused before anything starts
            hwnd = _resolve(target)
            policy.require_desktop("desktop_keys", hwnd)
        r = _start(hwnd, fps, max_width, "file", 0, keep, ttl_s, d + 5)
        try:        # whatever goes wrong from here on, the capture, the encoder and the folder must not stay
            t0 = time.perf_counter()
            sent = []
            for k in todo:
                wait = k["at_s"] - (time.perf_counter() - t0)
                if wait > 0:
                    time.sleep(wait)
                policy.require_desktop("desktop_keys", r.hwnd)
                wall = time.time()
                plat.post_key(r.hwnd, k["key"])
                r.mark(k["mark"], wall)
                sent.append({"key": k["key"], "mark": k["mark"]})
            rest = d - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)
            clip = r.stop()
        except BaseException:
            r.abort()
            raise
        return _clip_result(clip, {"keys_sent": sent} if sent else None)
    return await _run(go)


@mcp.tool()
async def recording(action: str, target: dict | None = None, id: str = "", fps: float = 0, max_width: int = 0,
                    seconds: float = 15, max_duration_s: float = capture.MAX_RECORD_S, last_s: float = 0,
                    stop: bool = False, name: str = "", key: str = "", at: list[float] | None = None,
                    keep: bool = False, ttl_s: float = DEFAULT_TTL_S) -> dict:
    """Start and stop a video recording of a window yourself, keep a rolling replay buffer to catch
    something after it happened, and set marks or send keys while it runs.

    action "start" (target; fps, max_width, keep, ttl_s as in record_video): returns recording_id at once.
      It stops by itself after max_duration_s (default and cap 120) or when the window closes.
    action "stop" (id): returns the capture, as record_video does. A buffer id: stops and discards it.
    action "buffer_start" (target, seconds 1-60): keep the last `seconds` in memory, rolling (at most 1 GB;
      it ends by itself after 30 minutes). Returns buffer_id.
    action "buffer_save" (id; last_s: 0 = everything buffered): save it as a capture. The buffer keeps
      rolling unless stop=true.
    action "mark" (id, name): store a named mark at the current time; use it as keyframe {"mark": name}.
    action "key" (id, key; name = the mark's name): post a key press to the window (no focus change) and
      store a mark at the send time, to measure input-to-screen latency. key: "space", "enter", "tab",
      "escape", arrows, "f1".."f12", or one character the keyboard types with a single key. Apps that
      read raw input (many games) will not react. A headless page gets the key directly.
    action "click" (id, at: [x, y] page px; name = the mark's name): a click in a headless page, with a
      mark at the send time. Headless pages only.
    """
    def go():
        _switch("recording", action)
        if action == "start":
            r = _start(_need(target, "target", action), fps, max_width, "file", 0, keep, ttl_s, max_duration_s)
            rid = _new_id("r")
            recorders[rid] = r
            out = {"recording_id": rid, "target": r.info, "fps": r.fps, "display_refresh_hz": r.refresh,
                   "fastest_display_hz": r.max_hz, "backend": r.backend.get("backend")}
            if r.fps_clamped:
                out["note"] = r.fps_clamped
            return out
        if action == "buffer_start":
            r = _start(_need(target, "target", action), fps, max_width, "ring", seconds, False, DEFAULT_TTL_S)
            bid = _new_id("b")
            recorders[bid] = r
            return {"buffer_id": bid, "target": r.info, "fps": r.fps, "seconds": r.ring_s,
                    "display_refresh_hz": r.refresh, "backend": r.backend.get("backend")}
        if action in ("key", "click"):
            policy.require("keys")
        r = _rec(_need(id, "id (a recording_id or buffer_id)", action))
        if action == "stop":
            recorders.pop(id, None)
            clip = r.stop()
            if clip is None:
                return {"stopped": True, "buffer_id": id}
            if r.auto_stopped or r.closed:      # it ended by itself and was finished then: the clip may have expired since
                store.sweep()
                if clip.id not in store.clips:
                    raise ClipError(f"recording {id} ended by itself ("
                                    + ("the window closed" if r.closed else "max_duration_s was reached")
                                    + f") and its capture {clip.id} has expired since (ttl_s {clip.ttl_s:g})")
            return _clip_result(clip)
        if action == "buffer_save":
            if r.mode != "ring":
                raise UsageError.about("recording.stop", f'{id} is a recording, not a replay buffer; use action "stop"')
            r.keep, r.ttl_s = keep, clamp_ttl(validate.number(ttl_s, "ttl_s", 0, default=DEFAULT_TTL_S))
            clip = r.save_ring(validate.number(last_s, "last_s", 0, default=0) or None)
            if stop:
                recorders.pop(id, None)
                r.stop()
            return _clip_result(clip, {"buffer_still_running": not stop})
        if action == "mark":
            return {"mark": _need(name, "name", action), "wall": iso(r.mark(name))}
        if action == "click":
            if not plat.is_headless(r.hwnd):
                raise UsageError("click goes to a headless page only; for a desktop window, click with your own tool "
                                 "and set a mark (action \"mark\") at the same moment")
            if not isinstance(at, (list, tuple)) or len(at) != 2:
                raise UsageError("click needs at: [x, y] in page px (px of the page's captures)")
            x, y = validate.number(at[0], "at x"), validate.number(at[1], "at y")
            wall = time.time()
            done = plat.headless.click(r.hwnd, x, y)
            mark_name = name or "click"
            r.mark(mark_name, wall)
            return {"mark": mark_name, "wall": iso(wall), "click": done,
                    "note": "dispatched to the page; check the recording to confirm it reacted"}
        _need(key, "key", action)
        policy.require_desktop("desktop_keys", r.hwnd)
        wall = time.time()
        plat.post_key(r.hwnd, key)
        mark_name = name or f"key_{key}"
        r.mark(mark_name, wall)
        return {"mark": mark_name, "wall": iso(wall), "key": key,
                "note": ("dispatched to the headless page" if plat.is_headless(r.hwnd) else
                         "posted to the window's message queue") + "; check the recording to confirm the app reacted"}
    return await _run(go)


@mcp.tool()
async def import_video(path: str, wall_start: str = "", keep: bool = False) -> dict:
    """Open an existing video file as a capture so it can be analyzed (the file is not copied or deleted).

    Frame times come from the file's own timestamps (ffprobe). wall_start: wall-clock time of the first
    frame (epoch or ISO 8601); without it wall-clock keyframes are unavailable. Returns a capture as
    record_video does.
    """
    return await _run(lambda: _clip_result(import_video_file(store, path, wall_start or None, keep)))


@mcp.tool()
async def video_frame(capture_id: str = "", target: dict | None = None, keyframe: dict | None = None,
                      region: list[float] | None = None, event_log: dict | None = None) -> dict:
    """Show one frame of a video, or one live frame of a window, to check the aim before analyzing. Cheap.

    capture_id (+ keyframe; default the first frame), or target for a live frame (not stored).
    region [x, y, w, h] (fractions of the frame) is outlined and also saved as a zoomed crop.
    Returns {path, size, tokens, frame, frame_video_ms, region {px, share_of_frame, crop_path}}.
    """
    def go():
        if capture_id:
            return analysis.make_preview(store.get(capture_id), keyframe, region, event_log)
        if not target:
            raise UsageError("give capture_id or target")
        return analysis.preview_live(_resolve(target), region, LIVE)
    return await _run(go)


@mcp.tool()
async def analyze_video(capture_id: str, windows: list[dict] | None = None, order: dict | None = None,
                        event_log: dict | None = None, budget: dict | None = None) -> dict:
    """Answer timing questions about a recorded video: when did something appear, flash, change, move or
    freeze, and how long did it take? One window per question; every frame is measured.

    windows: list of
      {"id", "question": "does the red hit flash appear after the key press?",
       "expected": {"type": "flash" (appears, then goes away) | "change" | "appear" | "disappear" (lasting)
           | "motion" (3+ changing frames) | "any" | "freeze" (no change for min_duration_ms),
         "colour": [255, 0, 0], "colour_tol": 60 (RGB the event must show; for flash / change / appear /
           disappear), "min_duration_ms", "merge_gap_ms",
         "pick": "only" (default: several candidates => ambiguous) | "first" | "last" | "nearest"},
       "keyframe": {"video_s"} | {"wall"} | {"mark"} | {"app_event", "occurrence"}; omit = the whole video,
       "offset_ms", "pre_ms": 500, "post_ms": 500 ("half_width_ms" sets both),
       "region": [x, y, w, h] fractions of the frame (omit = whole frame),
       "filmstrip": true, "every_nth": 1, "zoom", "strip_frames": 12, "cadence": false}
    order: instead of windows, an assertion "A happens before B, and B starts min_gap_ms to max_gap_ms
      after A": {"a": window, "b": window, "max_gap_ms", "min_gap_ms": 0}. Returns result: pass | fail |
      inconclusive, gap_ms, gap_uncertainty_ms, marginal, a, b. Reusable as a regression check.
    event_log: the app's own event log for {"app_event"} keyframes: {"path" (JSON list, {"events": [...]}
      or JSON lines), "name_field", "time_field", "unit": "s" | "ms", "clock": "wall" | "app" (needs
      "sync": {"event", "region", "expected"})}.
    budget: {"max_filmstrips": 3, "max_frames": 36, "max_tokens": 8000}; cuts are in budget.degraded.
    Returns {windows: [{verdict: found | not_found | ambiguous | capture_problem, reason, advice, event
    {kind, onset_video_ms, offset_from_keyframe_ms, onset_uncertainty_ms, duration_ms, ...}, candidates,
    timeline, filmstrip {path}}], capture_health, budget}. Unless found, advice lists concrete changes
    (shift_window, widen_window, crop_tighter, move_region, raise_fps, change_expected, ...). Read
    filmstrip.path to judge the content yourself.
    """
    def go():
        clip = store.get(capture_id)
        if order is not None:
            if not isinstance(order, dict) or not order.get("a") or not order.get("b"):
                raise UsageError('order is {"a": window, "b": window, "max_gap_ms": N, "min_gap_ms": 0}')
            return analysis.assert_order(clip, order["a"], order["b"], order.get("max_gap_ms"),
                                         order.get("min_gap_ms") or 0, event_log)
        return analysis.analyze(clip, _need(windows, "windows (or order)", "analyze_video"), event_log, budget)
    return await _run(go)


@mcp.tool()
async def compare_videos(a: str, b: str, windows: list[dict], event_log_a: dict | None = None,
                         event_log_b: dict | None = None, budget: dict | None = None) -> dict:
    """Compare two videos (before and after a change) on the same timing questions, each aligned on its
    own keyframe.

    a, b: capture_ids. windows: as in analyze_video. A window's "keyframe" is resolved in each video (use
    a mark or app_event present in both); "keyframe_a" / "keyframe_b" override it. Without one the videos
    are aligned on their starts.
    Returns {windows: [{difference {verdicts, verdict_changed, onset_ms [a, b], onset_shift_ms,
    duration_change_ms, shift_uncertainty_ms, summary}, filmstrip (top row a, bottom row b), a, b}]}.
    """
    return await _run(lambda: analysis.compare(store.get(a), store.get(b), windows, event_log_a, event_log_b, budget))


@mcp.tool()
async def track_motion(capture_id: str, window: dict, event_log: dict | None = None) -> dict:
    """Track how something moves in a video: follow one region through a time window and measure its path,
    speed, spring (overshoot, settle time, damping), evenness of steps (stutter) and wobble.
    analyze_video answers WHEN; this answers HOW.

    window: the time fields of an analyze_video window (keyframe, offset_ms, pre_ms, post_ms), plus
      "region": [x, y, w, h] REQUIRED: a tight box round the thing to follow, on the reference frame; it
        needs visible edges or texture.
      "reference": "keyframe" | "start" | {keyframe}: the frame the region is drawn on.
      "method": "template" (default; sub-pixel) | "flow" (things that change shape; drifts).
      "rotation": true also follows the in-plane angle (template only).
      "relative_to": {"region": [...]} (a second tracked region) | "background" (subtract the pan).
      "analyses": ["spring", "evenness", "spectrum"] (default all); "spring": {"tolerance", "axis"};
        "spectrum": {"detrend_s", "min_amp_px"}.
      "trace": compare the app's own positions with the pixels: {"path", "time_field", "x_field",
        "y_field", "clock", "unit", "offset_s" | "sync", "scale", "offset", "tolerance_px", "max_lag_ms"}.
      "plot": true, "filmstrip": true, "onion": false, "strip_frames": 8, "max_points": 120.
    Returns {verdict: tracked | lost | no_motion | not_trackable | capture_problem, reason, advice, track,
    motion, spring, evenness, spectrum, relative, trace, series, plot {path}, filmstrip {path}}. Positions
    are the region's centre in px of the frame.
    """
    return await _run(lambda: tracking.track(store.get(capture_id), window, event_log))


@mcp.tool()
async def motion_image(capture_id: str, spec: dict, event_log: dict | None = None) -> dict:
    """Make one small picture that shows motion over time in a video: a kymograph or an onion skin.
    Cheap to look at (a few hundred tokens).

    spec: {"kind": "kymograph" | "onion", plus the time fields of an analyze_video window,
      kymograph: "line": [x0, y0, x1, y1] fractions of the frame (lay it along the motion),
        "thickness_px": 3, "markers": [{"ms", "label"} | {"keyframe", "label"}]. The line is sampled on
        every frame and stacked, time running down: motion is a slanted streak, a repeated frame a flat
        step, an oscillation a wave.
      onion: "region": [x, y, w, h] covering the whole path, "frames": 8: frames laid over the still
        background, earliest faint.}
    Returns {verdict, kind, path, size, tokens, frames, ms_per_row, how_to_read}.
    """
    return await _run(lambda: tracking.picture(store.get(capture_id), spec, event_log))


# ------------------------------------------------------------------ feeds

@mcp.tool()
async def feed(action: str, id: str = "", kind: str = "", transport: dict | str = "",
               clock: dict | str = "", limits: dict | None = None, port: int = 0, last: int = 5,
               name: str = "", keep: bool = False, ttl_s: float = DEFAULT_TTL_S) -> dict:
    """Bring an app's own events or values, or a device's frames, in as a feed: timestamped samples on this tool's
    clock, lined up with captures.

    action "open": kind "frames" | "audio" | "events" | "values"; transport "endpoint" (127.0.0.1; the owner must
      allow "feeds") | {"file": path} | {"ffmpeg": [args]}; clock "arrival" | "sender"; limits, port, name, keep,
      ttl_s. "status", "sample", "close" (frames become a video).
    Use in keyframes {"app_event", "feed"}, track_motion trace {"feed"}, compare_feeds. help("feeds.protocol").
    """
    def go():
        _switch("feed", action)
        if action == "open":
            return feeds.open_feed(_need(kind, "kind", action), _need(transport, "transport", action), clock, limits,
                                   port, name, keep, ttl_s)
        if action == "status":
            return feeds.status(id)
        _need(id, "id (a feed's capture_id)", action)
        if action == "sample":
            return feeds.sample(id, last)
        return feeds.close_feed(id)
    return await _run(go)


@mcp.tool()
async def compare_feeds(a: dict, b: dict, options: dict | None = None, plot: bool = False) -> dict:
    """Line two streams up on the shared clock: how they differ over time (bias, lag, rms, worst moments), e.g. an
    app's values against a tracked position, events against detected changes. Facts, no verdict.

    a, b: {"feed": id, "field" | "event"} | {"track": {"capture_id", "window"}, "field"} | {"changes": {"capture_id",
      "region"}} | {"frames": id}. options: {"scale", "offset", "fit", "max_lag_ms"}; plot. Differences inside the
      clock error are flagged.
    """
    return await _run(lambda: feed_compare.compare(a, b, options, plot))


@mcp.tool(name="help", structured_output=False)
async def help_topic(topic: str = "") -> str:
    """Explain a tool, one of its actions or a workflow: which options go together, defaults and good
    values, a worked example, common mistakes.

    topic: "recording", "recording.start", "pins.grid", "workflows.coarse_to_fine", "coordinates", ...
    Without one: the list of topics.
    """
    return helpdocs.render(topic)


def _slim(o):
    """A tool's input schema without what carries no meaning: the generated titles (the parameter's own
    name again) and "additionalProperties": true (the default)."""
    if isinstance(o, dict):
        return {k: _slim(v) for k, v in o.items()
                if not (k == "title" and isinstance(v, str)) and not (k == "additionalProperties" and v is True)}
    return [_slim(v) for v in o] if isinstance(o, list) else o


def _logged(name: str, fn):
    """The tool with one log line for each call (arguments in brief, duration, result size, error). An
    error that says the call itself was wrong ends with the help topic for that tool and action."""
    @functools.wraps(fn)
    async def call(*a, **k):
        t0 = time.perf_counter()
        out = await fn(*a, **k)
        if isinstance(out, dict) and "error" in out and "help" in out:
            out["help"] = out["help"] or helpdocs.topic_for(name, k)
            out["error"] = f'{str(out["error"]).rstrip(". ")}; see help("{out["help"]}")'
        logs.tool_call(name, k, out, t0)
        return out
    return call


def _pointed(tool):
    """tool.run, with the help topic added to the error for arguments that do not fit the schema (a
    missing or misspelt argument, a wrong type): those are refused before the tool's own code runs."""
    run = tool.run

    async def call(arguments, *a, **k):
        try:
            return await run(arguments, *a, **k)
        except ToolError as e:
            if not isinstance(e.__cause__, ValidationError):
                raise
            raise ToolError(f'{e}\nsee help("{helpdocs.topic_for(tool.name, arguments)}")') from e.__cause__
    return call


try:      # the schemas are sent to the client with every session: keep them small
    for _t in mcp._tool_manager.list_tools():
        _t.parameters = _slim(_t.parameters)
        _t.fn = _logged(_t.name, _t.fn)
        object.__setattr__(_t, "run", _pointed(_t))
    WRAPPED = True
except Exception as _e:      # the SDK's internals changed: the tools still work, but calls are not logged
    WRAPPED = False
    logs.log.warning("the per-call log and error ids could not be installed (%r): the MCP SDK's tool registry "
                     "has changed. Tools still work; tool calls are not logged.", _e)
