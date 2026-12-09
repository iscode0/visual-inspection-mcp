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
from . import __version__, helpdocs, hints, remote, stills, tracking, validate
from .clips import ClipError, ClipStore, DEFAULT_TTL_S, HOME, clamp_ttl, iso
from .clips import import_video as import_video_file
from .errors import MissingDependency, TargetError, UsageError
from .feeds import compare as feed_compare, endpoint as feed_endpoint, store as feeds
from .platform import plat

INSTRUCTIONS = """Use this when you need to see or check what an app shows, still or moving: take a screenshot of an app
window, measure it (colours, sizes, gaps, alignment, contrast, what changed), record video of it and
answer timing and motion questions. Works on any window, a headless page, an image file or a video file.
No AI model inside: results are measurements plus small pictures (PNG paths) that you read.

Cheapest way to look:
- an overview first (out {"scale": 0.25}), then crops cut from the same stored capture ({"capture_id", "region"});
- many pictures on one contact sheet (a collage or grid of frames or screenshots): inspect_views items,
  video_frame keyframes, screenshot_sequence / screenshot_batch sheets, analyze_video filmstrips;
- motion as one picture: motion_image (kymograph, onion skin), not many frames;
- numbers before pictures: the inspect_* tools measure first and draw only when asked.

Target: launch (a URL, file or program, without taking focus; headless=true: a page no desktop shows) or
list_windows gives one: {"launch": id} | {"handle": n} | {"title": "..."} | {"process": "..."}.
Stills: screenshot stores the window at native resolution; inspect_layout numbers its regions; pins names
places and gives screen px for clicking; screenshot_sequence takes a shot after each change you make,
screenshot_batch all in one call when every step is a hook.
Video: record_video or recording -> video_frame to check the aim -> analyze_video (when did it happen?)
-> track_motion (how does it move?) -> compare_videos (before / after). feed puts an app's own events and
values on the same clock.
Everything stored has a capture_id, is deleted 10 minutes after its last use unless kept (manage), and
survives a server restart inside that time. Picture tokens are an estimate (about width x height / 750).
`out` bounds pictures: {"scale", "max_side", "picture", "budget": {"max_tokens", "max_images"}}.
Regions: [x, y, w, h]. Video tools take fractions of the captured window image (title bar and border
included); screenshot tools take native px of the stored image, or fractions when every value is <= 1.
Keyframes: {"video_s": 1.5} | {"wall": "13:10:31.8"} | {"mark": name} | {"app_event": name}.
Frames arrive only when the window redraws: judge capture rate by capture_health.fps_active and
idle_share; capture_health also says when a covered Chromium window may have slowed itself.
Automatic results are best-effort: boxes and verdicts found from pixels or from change carry `source` and
a `verify` hint. If one looks off, use a manual method (pins, an explicit region, a grid path,
app-structure sources) or look at the picture.
Recommended pieces (FFmpeg, a Chromium browser, UI Automation; the [recommended] extra) are separate
installs: status.features says which are there and how to add one. The server's owner can switch
capabilities off (shell and HTTP hooks and file paths outside its folders are off by default); a refused
call names the setting, and status.policy lists them.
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
    """List the open app windows that can be captured, to pick a target. Optionally change one window.

    query: part of a title or process name. Headless pages the server opened are listed too.
    target + action ("restore_no_focus", "send_to_back", ...) changes one window without activating it; a
    minimized window can't be captured until restored. To open something new, use launch. help("list_windows").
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
    """Open an app, a file or a web page in a window to inspect, without taking the focus or getting in
    the user's way. Returns a target to pass to any tool.

    One of: url, file, exe (+ args). headless=true: a page no desktop shows (exact pixels, keys and clicks).
    placement ("auto" | "background" | "monitor:N" | ...) and size [w, h]: where and how big.
    Close it with manage(action="close"). help("launch") for the browser, devtools and the rest.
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

    action "close" (id: a launch_id, or everything=true) | "release" (id: a capture_id, or everything=true) |
    "keep" (id; keep, ttl_s). Windows launch did not open are never touched. help("manage").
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
    """What is running and stored, what is installed (features: FFmpeg, the capture backend, a browser),
    the settings in force (policy) and recent errors from the log.

    errors / since: which log errors to show. export: a redacted copy of the log for a bug report. help("status").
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
    """Take a screenshot of an app window (or open an image file, or a frame of a video), whole or
    cropped. Stored at native resolution under a capture_id; read image.path to look.

    image: {"target": {...}} (a live window) | {"path": file} | {"capture_id": id} (stored: never captured
    again, so a crop shows the same moment), plus an optional crop: "region": [x, y, w, h] (native px, or
    fractions when all <= 1), "anchor", "element", "region_id", or "detect" / "trim" (best-effort: verify).
    Cheapest: out {"scale": 0.25} for an overview first, then crops of the same capture_id.
    viewport: "mobile", "1280x720", ... for the shot. Several states: screenshot_sequence.
    help("screenshot"), help("image").
    """
    def go():
        if not isinstance(image, dict):
            raise UsageError.about("image", 'image is an object: {"target": {...}} | {"path": file} | '
                                   '{"capture_id": id}, plus a crop')
        budget, scale, max_side, _ = _out(out)
        ref = {**image, **({"viewport": viewport} if viewport else {}), **({"keep": True} if keep else {}),
               "ttl_s": ttl_s}
        res = stills.measure.still(sctx, ref, budget, scale, max_side)
        hints.after_screenshot(res, image, out)
        return res
    return await _run(go)


@mcp.tool()
async def inspect_layout(image: dict, elements: dict | bool | None = None, changed: dict | bool | None = None,
                         previous: str = "", min_size: int = 24, max_regions: int = 40, screen: bool = False,
                         out: dict | None = None) -> dict:
    """Map a window's layout: number its regions (panels, page elements, desktop controls) on one
    small picture, or list elements with their boxes. Facts only: you choose the region.

    image: an image reference (see screenshot); {"target"} also reads the app's structure. Then
    {"capture_id", "region_id": n} in any tool cuts that region from the same capture. Regions found from
    pixels or change are best-effort (verify). elements: true lists elements only. help("inspect_layout").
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
    """Point at places in a window and keep them: named pins and regions, a working scope, a 3x3
    drill-down grid, and any position as screen px for clicking. Pins are positions relative to the
    window; nothing is re-found by appearance.

    action "set" (pins, regions) | "get" (every coordinate space; out.picture draws them) | "grid" (cell
    "5.3": one cell with its nine sub-cells numbered) | "scope" | "remove" | "save" / "load" (a file: ASK
    THE USER FIRST). target: the window; image: a capture of it. help("pins").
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
    """Zoom into a small crop pixel for pixel (no smoothing), with a pixel grid and rulers: for single
    pixels (borders, antialiasing, 1 px offsets).

    image: an image reference cropped to what to enlarge (see screenshot). factor: up to 32; 0 = the largest
    that fits. help("inspect_zoom").
    """
    return await _run(lambda: stills.measure.zoom(sctx, image, factor, grid, rulers, _out(out)[0]))


@mcp.tool()
async def inspect_colour(image: dict, points: list | None = None, palette: int = 0, targets: dict | None = None,
                         contrast: dict | bool | None = None, same: list | str | None = None,
                         tolerance: float = 2.0, merge_delta_e: float = 0, out: dict | None = None) -> dict:
    """Measure colour (color) in a screenshot: eyedropper, dominant palette, distance to the palette you
    meant (CIEDE2000), WCAG text contrast.

    image: an image reference (see screenshot). points [[x, y], ...]; palette: N; targets {"name": "#hex"};
    same: places meant to be one colour; contrast: true. Colours it picks itself are a guess (contrast.verify):
    name fg / bg to be sure. Numbers only unless out.picture. help("inspect_colour").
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
    """Measure layout in px: positions, sizes, gaps and alignment ("is this aligned?"), thin seams
    between parts, and flicker (pixels that change while nothing should move).

    image: an image reference (see screenshot). find "boxes" (default; or give boxes [[x, y, w, h], ...]) |
    "seams" | "flicker". Findings from pixels are best-effort (source, verify); out.picture marks them.
    help("inspect_geometry").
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
    """Put several screenshots or video frames side by side on one labelled contact sheet (a collage or
    grid of pictures), or see one screenshot differently: greyscale, colour-blind, mirrored, squint, small.

    items: [image reference + "label"?, ...]: all at one scale inside out.budget, many pictures for about the
    tokens of one. image + views: ["value", "cvd", "squint", ...], or ["scales"] / ["backgrounds"] alone.
    help("inspect_views").
    """
    def go():
        budget, scale, max_side, _ = _out(out)
        if items is not None:
            if image or views:
                raise UsageError("give items (a sheet of several pictures) or image + views, not both")
            res = stills.measure.sheet(sctx, items, budget, scale, max_side)
            hints.after_sheet()
            return res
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
    mockup or reference image. Numbers by default.

    a, b: image references (see screenshot). mode "before_after" (same framing) | "reference" (a is the
    mockup; aligned first). outputs ["heatmap", "overlay", ...]: pictures. The changed area is best-effort
    (difference.verify). help("compare_screenshots").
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

    action "start" (target) -> sequence_id | "shot" (sequence_id, label) after each change: waits for a new,
    settled frame (best-effort: verify) | "end": the sheet. One shot at a time. When every change can be a
    hook (js, key, click), screenshot_batch does it in one call. help("screenshot_sequence").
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
    """Take a whole series of screenshots in one call, when each step's change can be written as a
    hook; ends with one labelled contact sheet. Nothing is run unless you pass a hook.

    steps: [{"label", "action": hook}]. A hook: {"type": "js", "expression"} | {"key": "space"} | {"click":
    [x, y]} | {"type": "viewport", "size"} | shell / http (off by default). hook: for every step without
    one ({label} filled in). Change waits are best-effort (verify). help("hooks"); for the camera and timed
    helpers, help("screenshot_batch.camera") and help("screenshot_batch.timed").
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
    """Record video of one app window for a fixed time (blocks until done) and store it as a capture to
    analyze. Only that window is captured, even when other windows cover it.

    target, duration_s (0.2-120); fps: 0 = the display's rate; keys: [{"key", "at_s", "mark"}].
    Then analyze_video (when?) or motion_image (the motion in one picture) before pulling frames;
    video_frame keyframes puts several frames on one sheet. help("record_video").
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

    action "start" (target) -> recording_id | "stop" (id) -> a capture | "buffer_start" (target, seconds) |
    "buffer_save" (id) | "mark" (id, name) | "key" (id, key) | "click" (id, at; headless pages).
    Then analyze_video or motion_image before pulling frames one by one. help("recording").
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
    """Open an existing video file as a capture to analyze (not copied or deleted). wall_start: the
    wall-clock time of its first frame, for {"wall"} keyframes. help("import_video").
    """
    return await _run(lambda: _clip_result(import_video_file(store, path, wall_start or None, keep)))


@mcp.tool()
async def video_frame(capture_id: str = "", target: dict | None = None, keyframe: dict | None = None,
                      keyframes: list[dict] | None = None, region: list[float] | None = None,
                      event_log: dict | None = None, out: dict | None = None) -> dict:
    """Show one frame of a video, or one live frame of a window, to check the aim before analyzing; or
    several frames on one labelled contact sheet.

    capture_id + keyframe ({"video_s": 1.5} | {"mark": name} | ...; default the first frame), or target for
    a live frame. region [x, y, w, h] (fractions of the frame): outlined, plus a zoomed crop.
    keyframes [{"video_s": 1, "label": "before"}, ...]: one sheet of those frames (region crops each), much
    cheaper than a call per frame. Motion in one picture: motion_image. help("video_frame").
    """
    def go():
        if keyframes is not None:
            if keyframe is not None:
                raise UsageError("give keyframe (one frame) or keyframes (a sheet of several), not both")
            if not capture_id:
                raise UsageError("keyframes needs capture_id: a sheet is made from a stored video")
            budget, scale, max_side, _ = _out(out)
            res = analysis.frame_sheet(store.get(capture_id), keyframes, region, event_log, budget, scale, max_side)
        elif capture_id:
            res = analysis.make_preview(store.get(capture_id), keyframe, region, event_log)
        elif not target:
            raise UsageError("give capture_id or target")
        else:
            return analysis.preview_live(_resolve(target), region, LIVE)
        hints.after_video_frame(res, capture_id, keyframes)
        return res
    return await _run(go)


@mcp.tool()
async def analyze_video(capture_id: str, windows: list[dict] | None = None, order: dict | None = None,
                        event_log: dict | None = None, budget: dict | None = None) -> dict:
    """Answer timing questions about a recorded video: when did something appear, flash, change, move or
    freeze, and how long did it take? One window per question; every frame is measured.

    windows: [{"question", "expected": {"type": "flash" | "change" | "appear" | "motion" | "freeze" | ...},
    "keyframe", "pre_ms" / "post_ms" (500 each), "region" (fractions)}]; order: assert A before B instead.
    Unless found, advice says what to change; read filmstrip.path to judge. HOW it moves: track_motion.
    help("analyze_video.windows").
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

    a, b: capture_ids. windows: as in analyze_video; keyframe_a / keyframe_b override a window's keyframe.
    help("compare_videos").
    """
    return await _run(lambda: analysis.compare(store.get(a), store.get(b), windows, event_log_a, event_log_b, budget))


@mcp.tool()
async def track_motion(capture_id: str, window: dict, event_log: dict | None = None) -> dict:
    """Track how something moves in a video: follow one region through a time window and measure its path,
    speed, spring (overshoot, settle time), evenness of steps (stutter) and wobble. analyze_video answers
    WHEN; this answers HOW.

    window: the time fields of an analyze_video window plus "region": [x, y, w, h] (REQUIRED, fractions: a
    tight box round something with visible edges, drawn on the reference frame: the keyframe unless
    "reference" says otherwise). Methods, analyses, app traces: help("track_motion").
    """
    return await _run(lambda: tracking.track(store.get(capture_id), window, event_log))


@mcp.tool()
async def motion_image(capture_id: str, spec: dict, event_log: dict | None = None) -> dict:
    """Make one small picture that shows motion over time in a video: a kymograph or an onion skin.
    Cheaper than many frames (a few hundred tokens).

    spec: {"kind": "kymograph", "line": [x0, y0, x1, y1] (fractions, along the motion)} | {"kind": "onion",
    "region": [x, y, w, h]}, plus the time fields of an analyze_video window. help("motion_image").
    """
    return await _run(lambda: tracking.picture(store.get(capture_id), spec, event_log))


# ------------------------------------------------------------------ feeds

@mcp.tool()
async def feed(action: str, id: str = "", kind: str = "", transport: dict | str = "",
               clock: dict | str = "", limits: dict | None = None, port: int = 0, last: int = 5,
               name: str = "", keep: bool = False, ttl_s: float = DEFAULT_TTL_S) -> dict:
    """Bring an app's own events or values, or a device's frames, in as a feed: timestamped samples on this
    tool's clock, lined up with captures.

    action "open" (kind "events" | "values" | "frames" | "audio"; transport "endpoint" | {"file"} |
    {"ffmpeg"}) | "status" | "sample" | "close" (frames become a video). Use in keyframes {"app_event",
    "feed"} and compare_feeds. help("feed"), help("feeds.protocol").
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
    """Line two streams up on the shared clock: how they differ over time (bias, lag, rms, worst moments),
    e.g. an app's values against a tracked position. Facts, no verdict.

    a, b: {"feed": id, "field" | "event"} | {"track": {...}, "field"} | {"changes": {...}} | {"frames": id}.
    help("compare_feeds").
    """
    return await _run(lambda: feed_compare.compare(a, b, options, plot))


@mcp.tool(name="help", structured_output=False)
async def help_topic(topic: str = "") -> str:
    """Explain a tool, one of its actions or a workflow: which options go together, defaults and good
    values, a worked example, common mistakes.

    topic: "recording", "pins.grid", "workflows.coarse_to_fine", ...; without one, the list of topics.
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
