"""The text behind the `help` tool, and the one source the README's tool table and examples are checked
against.

Every topic is an entry of TOPICS: a tool ("recording"), one action or variant of a tool
("recording.start", "screenshot_batch.timed"), a workflow ("workflows.coarse_to_fine") or a subject that
runs through several tools ("image", "out", "coordinates"). An entry holds:

    summary    one line (also the row of the README's tool table, for a tool)
    about      a few sentences, when the summary is not enough
    options    [(name, text)]: the arguments that go with this topic. A name is an argument of the tool,
               or "argument.key" for a key inside an object argument
    example    the arguments of one call that runs (a workflow has `steps`: [(tool, arguments, note)])
    mistakes   what goes wrong in practice
    related    other topics

RESULTS holds a short excerpt of what each example returned when it was run (tests/test_live_help.py
runs them again and compares the keys). SWITCHES and topic_for() say which topic a call belongs to; the
server uses them to check an action and to end a usage error with `see help("<topic>")`.

Nothing here is sent to a client until it calls help. The tests in tests/test_help.py fail when a topic
names an option the live schema does not have, when an action has no topic, when an example does not
validate against its tool's schema, and when the README no longer says what this module says.

    python -m visual_inspection_mcp.helpdocs README.md      check a README against this module
"""
from __future__ import annotations

import difflib
import json
import re

# the ids the examples use, so that every example reads as part of one session
LAUNCH, STILL, LAYOUT, SEQUENCE, VIDEO, VIDEO_B, RECORDING, BUFFER = (
    "l_806f9c", "c_ad0de1f1", "c_e65c8b60", "c_74066dff", "c_dc0f4feb", "c_5b1e77a2", "r_1", "b_1")
FEED, FEED_B = "c_f3ed0a11", "c_f3ed0b22"      # two values feeds
HEADLESS, HEADLESS_REC = "l_4e7a2b", "r_2"     # a headless page, and a recording of it
WIN = {"launch": LAUNCH}
PAGE = {"launch": HEADLESS}

# A tool whose one argument picks what it does: {tool: (argument, values)}. The server refuses any other
# value, and each value has a topic "tool.value".
SWITCHES: dict[str, tuple[str, tuple[str, ...]]] = {
    "list_windows": ("action", ("restore_no_focus", "send_to_back", "park_offscreen", "unpark")),
    "manage": ("action", ("close", "release", "keep")),
    "pins": ("action", ("set", "get", "grid", "scope", "remove", "save", "load")),
    "inspect_geometry": ("find", ("boxes", "seams", "flicker")),
    "compare_screenshots": ("mode", ("before_after", "reference")),
    "screenshot_sequence": ("action", ("start", "shot", "end")),
    "recording": ("action", ("start", "stop", "buffer_start", "buffer_save", "mark", "key", "click")),
    "feed": ("action", ("open", "status", "sample", "close")),
}

# what a call means when it leaves that argument out
DEFAULTS = {"pins": "get", "inspect_geometry": "boxes", "compare_screenshots": "before_after"}

# A tool that does different things depending on which argument is given: {tool: (variants, chooser)}.
VARIANTS: dict[str, tuple[tuple[str, ...], object]] = {
    "inspect_layout": (("map", "elements"), lambda a: "elements" if a.get("elements") else "map"),
    "inspect_views": (("views", "scales", "backgrounds", "items"),
                      lambda a: "items" if a.get("items") is not None
                      else a["views"][0] if a.get("views") in (["scales"], ["backgrounds"]) else "views"),
    "screenshot_batch": (("steps", "camera", "timed"),
                         lambda a: "timed" if a.get("timed") is not None else "camera" if a.get("camera") else "steps"),
    "analyze_video": (("windows", "order"), lambda a: "order" if a.get("order") is not None else "windows"),
    "motion_image": (("kymograph", "onion"),
                     lambda a: a["spec"]["kind"] if isinstance(a.get("spec"), dict)
                     and a["spec"].get("kind") in ("kymograph", "onion") else ""),
}


def one_of(tool: str) -> str:
    """'action must be "a", "b" or "c"' for a tool of SWITCHES."""
    name, values = SWITCHES[tool]
    quoted = [f'"{v}"' for v in values]
    return f"{name} must be " + ", ".join(quoted[:-1]) + " or " + quoted[-1]


def topic_for(tool: str, args: dict | None) -> str:
    """The most specific topic for a call of `tool` with `args`: "tool.action" when the call names one."""
    args = args if isinstance(args, dict) else {}
    try:
        if tool in SWITCHES:
            name, values = SWITCHES[tool]
            v = args.get(name, DEFAULTS.get(tool))
            if tool == "inspect_geometry" and args.get("flicker") and v == "boxes":
                v = "flicker"
            if tool == "pins" and isinstance(v, str):
                v = v.lower() or "get"
            if v in values:
                return f"{tool}.{v}"
        elif tool in VARIANTS:
            v = VARIANTS[tool][1](args)
            if v:
                return f"{tool}.{v}"
    except Exception:       # arguments of any shape arrive here: the tool's own topic is always right
        pass
    return tool if tool in TOPICS else ""


TOPICS: dict[str, dict] = {}


def _t(name: str, summary: str, about: str = "", options=(), example=None, mistakes=(), related=(), steps=(),
       within: tuple[str, str] | None = None, verbatim: str = "") -> None:
    """``verbatim``: text shown as written, line by line (code a sender runs), after ``about``."""
    assert name not in TOPICS, name
    TOPICS[name] = {"summary": summary, "about": " ".join(about.split()), "options": list(options), "example": example,
                    "mistakes": list(mistakes), "related": list(related), "steps": list(steps), "within": within,
                    "verbatim": verbatim.strip("\n")}


# ------------------------------------------------------------------ subjects that run through several tools

_t("target", "How to name a window: {\"launch\": id}, {\"handle\": n}, {\"title\": \"...\"} or {\"process\": \"...\"}",
   """Every tool that looks at a live window takes a target. launch returns one ready to pass on;
   list_windows gives handles, titles and process names of windows that are already open.""",
   within=("record_video", "target"),
   options=[
       ("launch", "the launch_id that launch returned. The surest: it cannot match another window."),
       ("handle", "a window handle from list_windows. Exact, but it dies with the window."),
       ("title", "a case-insensitive part of the title. Give enough of it to match one window only."),
       ("process", "part of the process name, e.g. \"notepad\". May be combined with title."),
   ],
   example=("screenshot", {"image": {"target": {"title": "Help demo"}}, "out": {"scale": 0.25}}),
   mistakes=[
       "A title or process that matches several windows fails and returns them as `candidates`: pick one by handle.",
       "A minimized window cannot be captured: list_windows(target, action=\"restore_no_focus\") first.",
       "After manage(action=\"close\") the launch id is gone; a stored capture_id still works.",
   ],
   related=["launch", "list_windows", "image"])

_t("image", "The image reference of screenshot and the inspect tools: a source (target, path or capture_id) plus an optional crop",
   """One object says what to look at. Give exactly one source, then at most one way of cropping. A
   capture_id is never captured again: a crop is cut from its stored native pixels, so an overview and
   every closer look show the same moment.""",
   within=("screenshot", "image"),
   options=[
       ("target", "a live frame of that window (see help(\"target\")). Captured now, stored, given a capture_id."),
       ("path", "an image file inside the server's allowed folders. Transparency is kept."),
       ("capture_id", "something stored: a screenshot, a sequence, a batch or a video."),
       ("shot", "with capture_id: the label of one shot of a sequence or batch."),
       ("keyframe", "with a video's capture_id: the moment, e.g. {\"video_s\": 1.5}. \"frame\": n picks by number."),
       ("full", "true: the whole window a cropped capture came from."),
       ("region", "[x, y, w, h] in native px of the source; fractions when every value is <= 1."),
       ("region_view", "the region's px were read off a smaller picture: that picture's scale (0.25) or its to_native."),
       ("region_id", "a region number from inspect_layout on the same capture."),
       ("anchor", "a region named with pins, or \"window\", \"client\", \"viewport\", \"titlebar\", a ninth such as "
                  "\"top_left\" or \"centre\", or \"top_half\" and its siblings. Needs a window."),
       ("element", "live target only. A page of a launched browser: {\"selector\": css, \"text\", \"index\", \"scroll\"}. "
                   "A desktop app: {\"name\", \"control_type\", \"automation_id\", \"class\"}."),
       ("detect", "\"regions\" (the largest thing that differs from the background), \"changed\" (what changed since "
                  "the last capture of this window), or {\"mode\", \"index\", \"tol\", \"min_size\", \"merge_gap\"}. Best-effort."),
       ("trim", "true: crop to the subject on a uniform background."),
       ("pad", "px added round the crop."),
       ("full_page", "live target, headless page only: true captures the whole document, past the viewport."),
   ],
   example=("inspect_zoom", {"image": {"capture_id": STILL, "region": [870, 34, 28, 30]}, "factor": 12}),
   mistakes=[
       "A region read off a scaled overview and passed as native px lands in the wrong place: multiply by "
       "to_native.factor, or pass region_view.",
       "[1, 1, 1, 1] is read as fractions (the whole image), because every value is <= 1.",
       "region and region_id together are refused; element needs a live target, not a capture_id.",
       "Video tools take regions as fractions of the frame; screenshot tools take native px. See help(\"coordinates\").",
   ],
   related=["target", "out", "coordinates", "screenshot", "inspect_layout.map", "pins.set"])

_t("out", "The `out` object: how large the returned pictures are, whether one is drawn, and the token budget",
   """The stored capture always stays at native resolution; out only bounds what is written for you
   to read. A scaled picture reports to_native, which maps its px back. Token counts are an estimate
   (about width x height / 750); status.tokens has the formula in use.""",
   within=("screenshot", "out"),
   options=[
       ("out.scale", "above 0, at most 1. 0.2 to 0.3 gives an overview that costs a sixteenth or less of the tokens."),
       ("out.max_side", "the longer side in px, e.g. 800. With scale too, the smaller result wins."),
       ("out.picture", "true / false: draw the findings (inspect_geometry, inspect_colour, pins get) or leave the "
                       "picture out (inspect_layout draws one by default)."),
       ("out.budget", "{\"max_tokens\": 2000, \"max_images\": 6}: a sheet or a set of pictures is made smaller or "
                      "cut to fit; the result's budget.degraded says what was cut."),
   ],
   example=("screenshot", {"image": {"target": WIN}, "out": {"scale": 0.25}}),
   mistakes=[
       "scale above 1 is refused: out only makes pictures smaller. inspect_zoom enlarges.",
       "Keys outside scale, max_side, picture and budget are refused, so a misspelt key does not pass silently.",
       "A picture costs about width x height / 750 tokens; numbers cost none. Ask for a picture when the "
       "question is visual.",
   ],
   related=["image", "workflows.coarse_to_fine", "status"])

_t("keyframes", "The moment a video question is aimed at: {\"video_s\"} | {\"wall\"} | {\"mark\"} | {\"app_event\"}",
   """A window of analyze_video, track_motion and motion_image looks from pre_ms before a keyframe to
   post_ms after it (500 each by default). Without a keyframe the whole video is searched.""",
   within=("analyze_video", "windows"),
   options=[
       ("video_s", "seconds from the first frame. Always available."),
       ("wall", "wall-clock time: \"13:10:31.8\", ISO 8601 or epoch. Not for a video imported without wall_start."),
       ("mark", "a mark stored while recording: recording(action=\"mark\"), recording(action=\"key\") or "
                "record_video(keys=...). The best choice: set it just before you trigger the thing."),
       ("app_event", "an event of the app's own: with \"feed\": id it is read from an events feed (see help(\"feed\")), "
                     "otherwise from event_log. \"occurrence\": n picks the n-th (from 0)."),
   ],
   example=("video_frame", {"capture_id": VIDEO, "keyframe": {"mark": "open"}}),
   mistakes=[
       "A mark is set when the call arrives, a little before the app reacts: use pre_ms 100 to 200 and a "
       "post_ms long enough for the whole event.",
       "An unknown mark fails and lists the marks the video has.",
       "{\"video_s\": 1500} is 25 minutes, not 1.5 s: the unit is seconds.",
   ],
   related=["recording.mark", "analyze_video.windows", "track_motion", "motion_image"])

_t("hooks", "The hooks of screenshot_batch: what is run before each shot (js, viewport, key, click, shell, http)",
   """A hook is the `action` of a step, or the call's `hook`, used by every step that has no action of
   its own (screenshot_sequence's shot takes one too, as `hook`). In the call's hook, {field} is replaced
   by that field of the step and {json} by the whole step. Nothing is run unless you pass a hook.""",
   within=("screenshot_batch", "steps"),
   options=[
       ("type", "\"js\" | \"viewport\" | \"key\" | \"click\" | \"shell\" | \"http\". {\"key\": \"space\"} and "
                "{\"click\": [x, y]} need no type."),
       ("key", "key: a key name (\"space\", \"enter\", \"left\", \"f1\", ...) or one character. Posted to a desktop "
               "window without the focus, or dispatched to a headless page, which then counts as drawn after two "
               "animation frames."),
       ("at", "click: [x, y] in page px of a headless page (the px of its captures). Headless pages only; "
              "\"button\": \"left\" | \"middle\" | \"right\", \"count\": 2 for a double click."),
       ("expression", "js: JavaScript evaluated in the page of a browser that launch opened. A returned promise "
                      "is awaited, then two animation frames. {field} values are written as JSON, so a string "
                      "arrives quoted."),
       ("size", "viewport: \"mobile\", \"tablet\", \"laptop\", \"hd\", \"desktop\", \"WxH\" or [w, h]. The real window "
                "is resized and put back at the end."),
       ("command", "shell: a command line. {field} values are inserted as they are, not quoted. Off by default."),
       ("url", "http: http:// or https://, with \"method\" and \"body\". Off by default."),
   ],
   example=("screenshot_batch", {"target": WIN, "hook": {"type": "js", "expression": "show({state})"},
                                 "steps": [{"label": "list", "state": "list"}, {"label": "error", "state": "error"}]}),
   mistakes=[
       "shell and http hooks are refused unless the server's owner allows them (help(\"security\")); the error "
       "names the setting.",
       "A js hook needs a browser page opened by launch with devtools on (the default).",
       "A click hook on a desktop window is refused: use your own clicking tool at the screen px pins gives.",
       "Writing \"show('{state}')\" in a js hook quotes twice: {state} already arrives as \"list\".",
   ],
   related=["screenshot_batch.steps", "security", "screenshot_sequence"])

_t("coordinates", "Which numbers mean what: native px, fractions, smaller pictures, and screen px for clicking",
   """Screenshot tools take regions as [x, y, w, h] in native px of the stored image (fractions when
   every value is <= 1). Video tools take fractions of the captured window image, title bar and border
   included. A picture made smaller reports `scale` and `to_native`: native px = offset + picture px x
   factor. Every capture of a window also reports `screen`: physical screen px = screen.origin + native
   px. pins(action="get") does that arithmetic and returns each position as `screen` (for SetCursorPos
   or SendInput) and `in_monitor` (for a tool that clicks in the px of its own screenshot of that
   monitor). A headless page has no screen: its `screen` is null, and pins gives page_css (CSS px of the
   viewport) beside the page px, which is what a click step takes.""",
   example=("pins", {"action": "get", "image": {"capture_id": STILL}, "pins": {"p": [906, 59]}}),
   mistakes=[
       "Clicking at px read off a scale 0.25 overview misses by a factor of 4: convert first (to_native, "
       "region_view or pins `view`).",
       "Screen px were checked at 100% display scale; at 125% or 150% an element's edge can be 1 px off.",
       "If the window moved or was resized after the capture, pins get says so in `warning` / `resized`: "
       "capture again before clicking anything that is not pinned.",
       "A region in a video tool given in px is refused: divide by the frame size.",
   ],
   related=["image", "out", "pins.get", "pins.grid", "inspect_layout.map"])

_t("security", "What a client can do through this server, what is off by default, and which setting changes it",
   """The server acts with the rights of the person who runs it. Off by default: shell hooks and http
   hooks in screenshot_batch, and file paths outside the allowed folders (the folder the server was
   started in, the captures folder, and VISUAL_INSPECTION_PATHS). On by default: starting programs
   (launch exe), JavaScript in a launched page (js hooks, the camera helper), posted keys and clicks in a
   headless page, the DevTools port of a launched browser (127.0.0.1 only; a headless page has one too,
   and needs it), and saving a pins layout file. The owner changes these
   with VISUAL_INSPECTION_ALLOW and VISUAL_INSPECTION_DENY (shell_hooks, http_hooks, any_path, feeds, exe,
   js, keys, devtools, save, and for the desktop visible_launch, desktop_windows, desktop_keys,
   window_moves, which remote mode turns off: see help("remote")). feeds (off by default) is the feed endpoint: a listener on 127.0.0.1 that
   other programs push samples to, with one token per feed; status.policy.open_endpoints lists the
   listeners that are open. A file feed follows the folder rules; an FFmpeg feed input counts as exe. A refused call says which setting applies; status.policy lists what is in
   force. An agent cannot change them: ask the user.
   To let file paths point into another folder, the owner sets VISUAL_INSPECTION_PATHS=<folder> (several
   separated by ";" on Windows) where the client registers the server, and restarts it. No client's own
   folder is allowed by default: a screenshot saved by another tool is wherever that tool's client keeps
   its files, so add that folder, or copy the file into an allowed one.""",
   example=("status", {"errors": 0}),
   mistakes=[
       "\"this server may only read files inside its allowed folders\": copy the file there, or ask the user to "
       "set VISUAL_INSPECTION_PATHS=<the file's folder> in the server's environment and restart the server.",
       "pins(action=\"save\") writes a file in the user's project: ask the user first.",
       "launch(devtools=false) closes the port for one launch, and with it elements, js hooks and viewport checks.",
   ],
   related=["status", "hooks", "pins.save", "launch", "remote"])

_t("remote", "Remote mode: the tools over HTTP for an agent elsewhere, with a bearer token and a narrow profile",
   """For the server's owner. python -m visual_inspection_mcp --transport http [--port N] serves MCP
   Streamable HTTP on 127.0.0.1 only (a tunnel such as Cloudflare Tunnel or Tailscale Funnel makes it
   reachable; set VISUAL_INSPECTION_REMOTE_HOSTS to the tunnel's host name, else a 421). Every request needs
   Authorization: Bearer <token>: VISUAL_INSPECTION_REMOTE_TOKEN, or the remote_token file in the data
   folder, made and printed once on the first start; --new-token rotates it. The remote profile: headless
   pages are on (launch opens pages headless by default); off are visible_launch, exe, desktop_windows
   (list_windows shows no desktop window), desktop_keys, window_moves, save, shell and HTTP hooks, and file
   paths outside the clip folder and VISUAL_INSPECTION_PATHS (not the start folder). The owner widens it with
   VISUAL_INSPECTION_ALLOW, and lets chosen windows through with VISUAL_INSPECTION_REMOTE_WINDOWS
   ("process:notepad.exe;title:*My App*": wildcards, whole title or process name). Limits per token and
   minute: 300 requests, 64 MB of pictures (429), 8 sessions (503), 1 MB bodies (413), each a
   VISUAL_INSPECTION_REMOTE_* setting. status.remote shows the port, hosts, sessions, limits and recent
   refusals; status.policy.mode is "remote". An agent cannot change any of it: ask the user.""",
   example=("status", {"errors": 0}),
   mistakes=[
       "A refusal that says \"remote profile\" is a setting of the server's owner, not an error in the call: use "
       "a headless page (launch(url, headless=true)), or ask the user to widen the profile.",
       "A desktop window target fails with \"no window that this server shows a remote client matches\": the "
       "profile hides it; it may well be open.",
       "A file path in the server's start folder is refused in remote mode: put the file into a folder in "
       "VISUAL_INSPECTION_PATHS.",
   ],
   related=["remote.pictures", "security", "status", "headless", "launch"])

_t("remote.pictures", "In remote mode: fetch a result's pictures by their url (bearer token) or as capture:// resources",
   """Replies carry no pictures. Every picture path in a result also has a url ("path" -> "url",
   "crop_path" -> "crop_url"): GET it with the same Authorization: Bearer <token> header the MCP client
   uses. It is whole when the owner set VISUAL_INSPECTION_REMOTE_BASE_URL; otherwise it is /files/<capture_id>/<file>
   on the server's address (the MCP endpoint without /mcp), and the result's url_hint says so. A client that
   reads MCP resources can read capture://<capture_id>/<file name> instead (PNG). The picture is the file as
   stored: ask for a smaller one with `out` ({"scale": 0.25}) when it is made. Each pull keeps the capture
   another ttl_s.""",
   example=("screenshot", {"image": {"target": PAGE}, "out": {"scale": 0.5}}),
   mistakes=[
       "Fetching the url without the token gets a 401; the server never serves pictures without it.",
       "A url of a capture that has expired (10 minutes after its last use) is a 404: keep=true, or capture again.",
       "Asking for a full-size picture you will not look at closely: use out.scale for the overview, then crop "
       "the same capture_id.",
   ],
   related=["remote", "out", "workflows.coarse_to_fine", "screenshot"])

_t("troubleshooting", "When a result looks wrong or a call fails: what to check first",
   """Start with status: features says which recommended pieces are missing (FFmpeg, the capture backend,
   a browser, UI Automation) and how to install each, and log.recent lists the last errors with their
   error_id. Then: (1) Low frame rate. Frames arrive only when the window redraws, so judge a
   recording by capture_health.fps_active and idle_share, not frames / duration. (2) A covered Chromium
   window that launch did not open slows itself down; open pages with launch. (3) Verdict not_found or
   ambiguous: apply the `advice` of that window (shift_window, widen_window, crop_tighter, raise_fps,
   change_expected) and call again on the same capture. (4) "unknown or expired": captures are deleted 10
   minutes after their last use; pass keep=true or manage(action="keep"). (5) A sequence shot with
   evidence "timeout": nothing changed in the captured area; check that your change reached the app, or
   use wait {"ms": N}. (6) An automatic result that looks off (layout regions from pixels, detect, trim,
   seams, flicker, change waits): it carries `source` and `verify`; use a manual method instead (an
   explicit region, pins, a grid path, an element). (7) "Connection closed": start a new session and call
   status first; stored captures survive.""",
   example=("status", {"errors": 5}),
   mistakes=[
       "Recording again when the capture was fine and only the question was aimed wrong: check with video_frame first.",
       "Reading a usage error and guessing: it ends with see help(\"<topic>\"), which lists the options that go together.",
   ],
   related=["status", "video_frame", "analyze_video.windows", "screenshot_sequence.shot", "security"])

# ------------------------------------------------------------------ workflows

_t("workflows.coarse_to_fine", "Look at a cheap overview first, then cut closer looks from the same stored capture",
   """One capture, stored at native resolution, serves every later look: a quarter-size overview costs a
   sixteenth of the tokens, a crop costs only its own pixels, and a measurement costs no image tokens.
   inspect_layout saves working out rectangles: it numbers the regions it finds, and region_id then
   stands for one.""",
   steps=[
       ("launch", {"file": "C:/work/demo/index.html", "size": [960, 680]}, "returns launch_id and a target"),
       ("screenshot", {"image": {"target": WIN}, "out": {"scale": 0.25}}, "stored at native size; a small picture comes back"),
       ("screenshot", {"image": {"capture_id": STILL, "region": [24, 111, 520, 160]}}, "native px of the stored image"),
       ("inspect_zoom", {"image": {"capture_id": STILL, "region": [870, 34, 28, 30]}, "factor": 12}, "single pixels"),
       ("inspect_colour", {"image": {"capture_id": STILL, "region": [201, 111, 185, 39]}, "contrast": True}, "numbers, no picture"),
       ("inspect_layout", {"image": {"target": WIN}}, "numbered regions"),
       ("screenshot", {"image": {"capture_id": LAYOUT, "region_id": 9}}, "one region, by its number"),
   ],
   mistakes=[
       "Capturing the window again for each closer look: the page may have changed, and it costs a capture. "
       "Reuse the capture_id.",
       "Passing overview px as native px. Multiply by to_native.factor, or add region_view.",
       "Reading a full-size picture to answer a question a number answers (a colour, a gap, a contrast ratio).",
   ],
   related=["image", "out", "screenshot", "inspect_layout.map", "inspect_zoom", "coordinates"])

_t("workflows.caller_driven_sequence", "One screenshot after each change you make to the app, ending in one labelled sheet",
   """Open a sequence, change the app with your own tools, take a shot, and repeat. Each shot waits
   until the window shows something new since the previous shot and holds still, so it cannot be taken
   too early. When every change can be written as a hook, screenshot_batch does the same in one call.""",
   steps=[
       ("screenshot_sequence", {"action": "start", "target": WIN, "first_shot": "list"}, "returns sequence_id; stores what is on screen as \"list\""),
       ("screenshot_sequence", {"action": "shot", "sequence_id": SEQUENCE, "label": "detail"}, "after you changed the app"),
       ("screenshot_sequence", {"action": "shot", "sequence_id": SEQUENCE, "label": "error"}, "after the next change"),
       ("screenshot_sequence", {"action": "end", "sequence_id": SEQUENCE}, "every shot's evidence and one sheet"),
       ("inspect_colour", {"image": {"capture_id": SEQUENCE, "shot": "error"}, "palette": 4}, "any shot can be measured later"),
   ],
   mistakes=[
       "Sending start and shot, or two shots, in one batch of parallel calls: a shot needs the sequence_id and the "
       "previous shot as its baseline.",
       "Taking the shot before changing the app: it waits timeout_ms (3000) and stores the old state with "
       "evidence \"timeout\".",
       "Content that animates by itself counts as a change: aim the shots with defaults.capture, or use wait {\"ms\": N}.",
   ],
   related=["screenshot_sequence.start", "screenshot_sequence.shot", "screenshot_sequence.end", "screenshot_batch.steps"])

_t("workflows.pins_scope_grid", "Point at a place nothing names: divide the window into ninths, pin it, scope to it, get screen px",
   """The grid needs no coordinates: each call shows one cell with its nine sub-cells numbered, and a
   path such as "3.3" is cell 3 of cell 3. A path is a position, so it can become a pin or the corner of
   a region. A region can be the scope: live captures of the window then show only it. get returns
   everything as screen px for a clicking tool.""",
   steps=[
       ("pins", {"action": "grid", "target": WIN, "image": {"capture_id": STILL}}, "the whole capture, cells 1-9"),
       ("pins", {"action": "grid", "target": WIN, "image": {"capture_id": STILL}, "cell": "3.3"}, "cell 3 of cell 3"),
       ("pins", {"action": "set", "target": WIN, "image": {"capture_id": STILL},
                 "pins": {"save": "3.3.8"}, "regions": {"table": {"box": [24, 111, 520, 160]}}}, "a pin from a path, a region from a box"),
       ("pins", {"action": "get", "target": WIN, "names": ["save", "table"], "out": {"picture": True}}, "every space, and a picture to check"),
       ("pins", {"action": "scope", "target": WIN, "scope": "table"}, "the window's working area is now the table"),
       ("screenshot", {"image": {"target": WIN}}, "shows the scope only"),
       ("pins", {"action": "scope", "target": WIN, "scope": ""}, "clear it"),
   ],
   mistakes=[
       "Expecting a pin to follow content: it is a position in the window. It follows a resize (by its anchor "
       "mode), not a layout that moves.",
       "Forgetting to clear the scope: later screenshots of that window stay cut to it.",
       "Skipping the picture of get: it is the only check that pins sit where you meant.",
   ],
   related=["pins.grid", "pins.set", "pins.get", "pins.scope", "coordinates"])

_t("workflows.record_and_analyse", "Record a window, mark the moment, then ask when it happened and how it moved",
   """Set the mark just before you trigger the thing you want to time, and stop once it has finished.
   Check the aim with video_frame before analysing. analyze_video answers when; track_motion answers
   how; motion_image draws it. record_video does start, wait and stop in one call for a fixed time.""",
   steps=[
       ("recording", {"action": "start", "target": WIN}, "returns recording_id at once"),
       ("recording", {"action": "mark", "id": RECORDING, "name": "open"}, "then trigger the thing"),
       ("recording", {"action": "stop", "id": RECORDING}, "returns the capture"),
       ("video_frame", {"capture_id": VIDEO, "keyframe": {"video_s": 2.5}, "region": [0.67, 0.65, 0.18, 0.09]}, "is the region on the thing?"),
       ("analyze_video", {"capture_id": VIDEO,
                          "windows": [{"id": "open", "question": "when does the drawer start to move?",
                                       "expected": {"type": "motion", "pick": "first"},
                                       "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1500,
                                       "region": [0.5, 0.1, 0.5, 0.85]}]}, "when"),
       ("track_motion", {"capture_id": VIDEO,
                         "window": {"keyframe": {"mark": "open"}, "pre_ms": 0, "post_ms": 1800,
                                    "region": [0.67, 0.65, 0.18, 0.09], "reference": {"video_s": 2.5}}}, "how"),
       ("motion_image", {"capture_id": VIDEO,
                         "spec": {"kind": "kymograph", "line": [0.5, 0.3, 1.0, 0.3],
                                  "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1600}}, "one small picture of the motion"),
   ],
   mistakes=[
       "Regions in px: video tools take fractions of the frame.",
       "A window too short for the event (post_ms 500 for a 1.2 s spring): the verdict comes with advice widen_window.",
       "Drawing the track_motion region where the thing is not at the reference frame: set reference to a "
       "moment at which it is there.",
       "Judging the capture by frames / duration: read capture_health.fps_active and idle_share.",
   ],
   related=["recording", "record_video", "keyframes", "video_frame", "analyze_video.windows", "track_motion",
            "motion_image.kymograph", "compare_videos"])

# ------------------------------------------------------------------ windows

_t("list_windows", "Lists the windows that can be captured. Can restore one or send it behind the others without activating it",
   """With no arguments (or a query) it only lists. target + action changes one window and returns
   {action, window}. Each window: handle, title, process, rect (physical px), minimized,
   occluded_fraction, capturable_now, display_refresh_hz and notes (a covered Chromium window throttles
   itself; elevated; HDR monitor); also monitors, and display_refresh_hz of the fastest monitor (the
   ceiling for a capture rate). A covered window can still be captured; a minimized one cannot.""",
   options=[
       ("query", "case-insensitive part of the title or process name. \"\" lists everything."),
       ("target", "the window to change (with action)."),
       ("action", "\"restore_no_focus\" | \"send_to_back\" | \"park_offscreen\" | \"unpark\"."),
   ],
   example={"query": "help demo"},
   mistakes=[
       "A window with minimized: true cannot be captured: restore_no_focus first.",
       "occluded_fraction near 1 on a Chromium window you did not launch means it throttles itself (see notes).",
   ],
   related=["target", "launch", "troubleshooting"])

_t("list_windows.restore_no_focus", "Un-minimize a window without activating it, so that it can be captured",
   options=[("target", "required."), ("action", "\"restore_no_focus\".")],
   example={"target": WIN, "action": "restore_no_focus"},
   mistakes=["It does not bring the window to the front; a covered window can still be captured."],
   related=["list_windows", "list_windows.send_to_back"])

_t("list_windows.send_to_back", "Put a window behind the others; it keeps rendering at full rate",
   options=[("target", "required."), ("action", "\"send_to_back\".")],
   example={"target": WIN, "action": "send_to_back"},
   mistakes=["Prefer this to park_offscreen for getting a window out of the user's way."],
   related=["list_windows", "list_windows.park_offscreen"])

_t("list_windows.park_offscreen", "Move a window off screen. Rarely useful: Windows throttles off-screen windows to a few fps",
   options=[("target", "required."), ("action", "\"park_offscreen\".")],
   example={"target": WIN, "action": "park_offscreen"},
   mistakes=["Recording a parked window gives a few frames a second. Call unpark, or use send_to_back instead."],
   related=["list_windows.unpark", "list_windows.send_to_back"])

_t("list_windows.unpark", "Bring a parked window back to where it was",
   options=[("target", "required."), ("action", "\"unpark\".")],
   example={"target": WIN, "action": "unpark"},
   mistakes=["Only for a window parked with park_offscreen in this session."],
   related=["list_windows.park_offscreen"])

_t("launch", "Opens a URL, a file or a program in a window, out of the way and without taking the focus",
   """Give exactly one of url, file and exe. A url or file opens in a Chromium-family browser with a
   throwaway profile and the flags that keep a covered page at full speed, or with headless=true as a
   page no desktop shows (help("headless")). The result's `target` goes straight into any other tool.
   The browser is the first Chromium-family one found (Chrome, Chromium, Brave, Vivaldi, then Edge);
   status.features.browser says which, and VISUAL_INSPECTION_BROWSER chooses. Browser args that expose
   the DevTools port, change the profile or start programs are refused. The DevTools port is on
   127.0.0.1 only, but any local process can reach it while the browser is open (devtools=false turns it
   off). Returns {launch_id, target, handle, rect, placement, foreground_unchanged,
   focus_was_taken_and_returned, browser, ...}; a headless page {launch_id, target, handle, headless,
   viewport, rect, url, ...}. The server closes what it launched when the session ends, or at its next
   start if it was killed.""",
   options=[
       ("url", "http, https, file, about or data."),
       ("file", "a local file, opened in the browser. query is appended, e.g. \"?demo\"."),
       ("exe", "any program; args are its arguments."),
       ("args", "for a browser: switches only (\"--name\" or \"--name=value\")."),
       ("placement", "\"auto\" (default: a monitor other than the one in use; with one monitor, beneath the "
                     "foreground window) | \"background\" | \"free_space\" | \"monitor:N\" | \"x,y,w,h\". Leave it at auto."),
       ("size", "[width, height] px. Default 1100 x 820 for a page; a program keeps its own size."),
       ("app_mode", "true (default): no tabs or address bar, so the page fills the window."),
       ("devtools", "true (default): elements, js hooks and viewport checks work. false closes the port."),
       ("wait_title", "wait for a window whose title contains this (a program that opens a splash screen first)."),
       ("timeout_s", "how long to wait for the window (default 20)."),
       ("query", "appended to a file's URL."),
       ("headless", "true: a headless page (no window; size is its viewport in CSS px, default 1280 x 800). "
                    "Omitted: VISUAL_INSPECTION_HEADLESS decides (auto: headless only without a desktop)."),
       ("dpr", "a headless page's device pixel ratio (default 1); captures are CSS px x dpr."),
   ],
   example={"file": "C:/work/demo/index.html", "size": [960, 680]},
   mistakes=[
       "Giving url and file together: exactly one of url, file, exe.",
       "A file outside the allowed folders is refused (help(\"security\")).",
       "Forgetting manage(action=\"close\"): the window stays open until the session ends.",
       "Opening a page by hand instead: a covered browser window then throttles itself.",
       "headless with exe, or dpr on a visible window: both are refused.",
   ],
   related=["target", "headless", "manage.close", "security", "list_windows"])

_t("headless", "Headless pages: a web page no desktop shows, with the same tools, exact pixels, keys and clicks",
   """launch(url or file, headless=true) opens the page in a browser with no window: nothing appears,
   nothing is placed, the focus is never touched, and a server with no desktop (a container, CI) works
   too. VISUAL_INSPECTION_HEADLESS in the server's environment sets the default: auto (headless only where
   there is no desktop), always (every page, and a visible one is refused) or never. Every tool works on
   it: screenshots are exact PNG (image "full_page": true takes the whole document), viewport sizes are set
   directly ({"width", "height", "dpr", "mobile"}), recordings come from the browser's screencast (JPEG at
   quality 100, change-driven, frame times from the browser's own timestamps; capture_health.clock.fit),
   keys reach the page without the focus, and a click goes in with {"click": [x, y]} in page px (a
   sequence or batch hook, or recording action "click"). Nothing covers or throttles it. Its rect is
   (0, 0, width x dpr, height x dpr) and there are no screen coordinates.""",
   example=("launch", {"file": "C:/work/demo/index.html", "headless": True, "size": [960, 680]}),
   mistakes=[
       "Looking for it on the desktop or clicking it with a desktop tool: it is not on any screen. Use hooks "
       "{\"click\": [x, y]} and {\"key\": ...}.",
       "Reading a recording's frames as exact: they are JPEG; take a screenshot for exact pixels.",
       "devtools=false or a denied DevTools port: a headless page is reached only through it, so it is refused.",
   ],
   related=["launch", "hooks", "recording.click", "coordinates", "security"])

_t("manage", "Closes what `launch` opened, deletes stored captures, or keeps them longer",
   options=[
       ("action", "\"close\" | \"release\" | \"keep\"."),
       ("id", "a launch_id (close) or a capture_id (release, keep)."),
       ("everything", "close / release: all of them."),
   ],
   example={"action": "close", "id": LAUNCH},
   mistakes=["Windows that launch did not open are never closed by this server."],
   related=["launch", "status"])

_t("manage.close", "Close a window that launch opened: its windows, its processes and the throwaway profile",
   options=[("action", "\"close\"."), ("id", "the launch_id."), ("everything", "true: every launch of this session.")],
   example={"action": "close", "id": LAUNCH},
   mistakes=["Passing a capture_id: close takes a launch_id. release deletes captures."],
   related=["launch", "manage.release"])

_t("manage.release", "Delete a stored capture now, with all its pictures",
   options=[("action", "\"release\"."), ("id", "the capture_id."), ("everything", "true: all captures."),
            ("include_kept", "with everything: also the kept ones.")],
   example={"action": "release", "everything": True},
   mistakes=["Captures expire by themselves 10 minutes after their last use: releasing is optional.",
             "An imported video file is never deleted, only its record."],
   related=["manage.keep", "status"])

_t("manage.keep", "Stop a capture from expiring, or change how long it lives after its last use",
   options=[("action", "\"keep\"."), ("id", "the capture_id."), ("keep", "true: never auto-delete; false: expire again."),
            ("ttl_s", "seconds it lives after its last use, 30 to 86400 (default 600).")],
   example={"action": "keep", "id": STILL, "keep": True},
   mistakes=["Keeping everything fills the disk: release kept captures when done."],
   related=["manage.release", "status"])

_t("status", "What is running and stored, which recommended pieces are installed, the settings in force, recent errors, and the redacted log export",
   """Returns recordings, launches, captures (with time left), defaults and limits, monitors, features
   (each recommended piece: available or missing, the reason and how to install it), tokens (how picture
   costs are estimated), folders, policy (capabilities switched on or off, and the folders file paths may
   be in), remote, and log {path, recent}: every error a tool returns carries an error_id found here.""",
   options=[
       ("errors", "how many recent errors and warnings to list (default 5)."),
       ("since", "only later ones: seconds ago, an ISO time or HH:MM:SS."),
       ("export", "\"hash\" | \"truncate\" | \"keep\": write a redacted copy of the log for a bug report."),
   ],
   example={"errors": 5},
   mistakes=["The result is long. Read the part you need: features, policy, captures, log.recent."],
   related=["troubleshooting", "security", "manage"])

# ------------------------------------------------------------------ screenshots

_t("screenshot", "Captures a window, opens an image file or takes a video frame, whole or cropped",
   """Stores the source as lossless PNG at native resolution and returns a capture_id and one picture to
   read. Called again with that capture_id it cuts a crop from the stored pixels and captures nothing.
   Returns {capture_id, size, tokens, region, window, screen (where the picture was on screen, physical
   px), image {path, size, tokens, scale?, to_native?}, ...}: read image.path to look.""",
   options=[
       ("image", "the image reference: source and crop. See help(\"image\")."),
       ("viewport", "resize the real window first so its page or client area has this size, capture, put it back: "
                    "\"mobile\", \"tablet\", \"laptop\", \"hd\", \"desktop\", \"WxH\" or \"16:9\". A headless page's "
                    "viewport is set directly, and may be {\"width\", \"height\", \"dpr\", \"mobile\"}."),
       ("out", "{\"scale\": 0.25} for a cheap first look. See help(\"out\")."),
       ("keep", "true: never auto-delete."),
       ("ttl_s", "seconds it lives after its last use (default 600)."),
   ],
   example={"image": {"target": WIN}, "out": {"scale": 0.25}},
   mistakes=[
       "Reading the native picture of a large window when an overview would do: start with out.scale 0.25.",
       "Capturing again instead of cropping the stored capture.",
       "viewport acts on a live target only: with a capture_id nothing is resized.",
       "image \"full_page\": true works on a headless page only; a window shows only what fits in it.",
   ],
   related=["image", "out", "workflows.coarse_to_fine", "inspect_layout", "screenshot_sequence", "headless"])

_t("inspect_layout", "Splits a window into numbered regions, or lists page elements and desktop controls with their boxes",
   "Two uses: a map of everything (the default), or only a list of elements (`elements`).",
   options=[("image", "what to map. A live target also reads the app's structure."),
            ("elements", "list elements only, no map.")],
   example={"image": {"target": WIN}},
   mistakes=["It reports facts only: which region matters is yours to decide."],
   related=["inspect_layout.map", "inspect_layout.elements", "image"])

_t("inspect_layout.map", "Number every region of a window or stored capture, on one small picture",
   """Regions come from the window itself, from the app's structure (page elements through DevTools,
   desktop controls through UI Automation; live target only) and from pixels. Each has an id, px
   [x, y, w, h], source, and name and role where the app gives them.""",
   options=[
       ("image", "{\"target\": ...} reads the app's structure too; a capture_id is mapped from pixels only."),
       ("changed", "true (against the last capture of this window) | {\"watch_ms\": 400} | {\"capture_id\": id}: "
                   "each region gets change_share, so an animating view stands out."),
       ("previous", "the capture_id of an earlier map: the same things keep their ids and report moved [dx, dy]."),
       ("min_size", "smallest region side in px (default 24)."),
       ("max_regions", "default 40; the smallest are dropped first."),
       ("screen", "true: add each region's box in screen px."),
       ("out", "out.picture false leaves the picture out; out.max_side sets its size (default 800)."),
   ],
   example={"image": {"target": WIN}},
   mistakes=[
       "Regions with source image:* are guesses from pixels (see `verify`); those from cdp, uia and window are "
       "read from the app.",
       "region_id only works with the capture_id of the map it came from.",
       "After the layout moves, the ids are stale: map again with `previous`.",
   ],
   related=["image", "inspect_layout.elements", "pins.set", "workflows.coarse_to_fine"])

_t("inspect_layout.elements", "List page elements or desktop controls with their boxes, without a map or a picture",
   options=[
       ("image", "must be {\"target\": ...}: a live window."),
       ("elements", "true, or a filter. A launched browser page: {\"selector\": css, \"text\"}. A desktop app: "
                    "{\"name\", \"control_type\"}. Also \"via\": \"auto\" | \"cdp\" | \"uia\" and \"limit\" (default 60)."),
   ],
   example={"image": {"target": WIN}, "elements": {"selector": "button"}},
   mistakes=[
       "A stored capture has no elements: the structure is read from the live app.",
       "Page elements need a browser opened by launch; elements inside iframes and shadow roots are not found.",
       "Custom-drawn desktop controls often have no name, and games expose nothing: use pins or the grid.",
   ],
   related=["inspect_layout.map", "image"])

_t("pins", "Named pins and regions, a working scope, the 3×3 grid, and screen coordinates",
   """Pins are positions relative to the window; nothing is found again by appearance. A position is
   [x, y] px of the capture given as `image`, {"uv": [u, v]} (0-1 of the window), {"frame_px": [x, y]}
   or a grid path such as "5.3.7". They last for the session unless saved.""",
   options=[
       ("action", "\"get\" (default) | \"set\" | \"grid\" | \"scope\" | \"remove\" | \"save\" | \"load\"."),
       ("target", "the window."),
       ("image", "a capture of it; px positions are then px of this capture."),
       ("view", "the px were read off a smaller picture: its scale or its to_native."),
       ("out", "out.picture true (get) draws the pins on an overview."),
   ],
   example={"action": "get", "target": WIN, "out": {"picture": True}},
   mistakes=["A pin does not follow content that moves inside the window."],
   related=["workflows.pins_scope_grid", "coordinates", "image"])

_t("pins.set", "Store named pins and regions for this window's app",
   options=[
       ("target", "the window (or `image`, a capture of it)."),
       ("image", "the capture the px positions were read from."),
       ("pins", "{name: position}, or {name: {\"at\": position, \"anchor\": mode}}. anchor says how it follows a "
                "resize: \"uv\" (default: the same fraction) or a fixed px offset from \"top-left\", \"top-right\", "
                "\"bottom-left\", \"bottom-right\", \"top\", \"bottom\", \"left\", \"right\" (for docked panels)."),
       ("regions", "{name: {\"box\": [x, y, w, h]} | {\"uv\": [u, v, w, h]} | {\"corners\": [position, position]} | "
                   "{\"pins\": [names]} | {\"cell\": \"5.3\"} | {\"region_id\": n}}."),
       ("scope", "also make this region the working area."),
       ("settings", "{\"scale\", \"max_side\", \"budget\", \"title\"}: defaults for overviews of this app."),
       ("view", "the px were read off a smaller picture."),
   ],
   example={"action": "set", "target": WIN, "image": {"capture_id": STILL},
            "pins": {"save": "3.3.8"}, "regions": {"table": {"box": [24, 111, 520, 160]}}},
   mistakes=[
       "px without `image`: say which capture the px were read from.",
       "Names such as \"window\", \"client\", \"top_left\" are built-in anchors and refused as region names.",
       "region_id needs the capture whose layout map it is from as `image`.",
   ],
   related=["pins.get", "pins.grid", "pins.scope", "image"])

_t("pins.get", "Return pins and regions in every coordinate space, or convert positions without storing them",
   options=[
       ("target", "the window (or `image`)."),
       ("names", "only these; none = all."),
       ("pins", "positions to convert only: they are not stored."),
       ("regions", "boxes to convert only."),
       ("image", "the capture the positions refer to; adds image_px."),
       ("view", "the px were read off a smaller picture."),
       ("out", "out.picture true: draw them on a small overview (about 400 tokens), the only check that they sit right."),
   ],
   example={"action": "get", "target": WIN, "names": ["save", "table"], "out": {"picture": True}},
   mistakes=[
       "Using frame_px for clicking: `screen` is the physical screen px, `in_monitor` the px within that monitor.",
       "Ignoring `warning` or `resized` in the result: the window moved or changed size since the capture.",
   ],
   related=["coordinates", "pins.set", "pins.grid"])

_t("pins.grid", "One step of the 3×3 drill-down: a picture of one cell with its nine sub-cells numbered",
   """Cells are numbered 1-9 from the top-left, in reading order. Add a digit to the path to go deeper:
   "5.3.7" is cell 7 of cell 3 of cell 5. Seven levels reach one pixel of a 1920 px window. The result
   has the cell's box in every space and `click`, its centre on screen.""",
   options=[
       ("target", "the window (or `image`). With both, the picture comes from the capture."),
       ("image", "a stored capture: every level then shows the same moment."),
       ("cell", "the path. \"\" = the whole image or scope. A final \".c\" recentres on the current cell (for a "
                "thing on a cell boundary); a final \"@u,v\" is a point inside the cell (\"5.3@0.2,0.8\")."),
       ("out", "out.max_side for a smaller picture."),
   ],
   example={"action": "grid", "target": WIN, "image": {"capture_id": STILL}, "cell": "3.3"},
   mistakes=[
       "Steps are separated by dots: \"537\" is refused, \"5.3.7\" is right.",
       "Numbering runs across, then down: 3 is the top-right cell, 7 the bottom-left.",
       "Cells keep the window's proportions; they are not square.",
       "Using a live target for each level while the page changes: pass a capture as `image`.",
   ],
   related=["workflows.pins_scope_grid", "pins.set", "coordinates"])

_t("pins.scope", "Make a named region the window's working area, or clear it",
   """With a scope, live captures of that window (screenshot, inspect_layout, the grid, sequence shots)
   show only that region unless they name another area, and fractions are fractions of it. Stored
   captures are not affected.""",
   options=[("target", "the window."), ("scope", "a region's name; \"\" clears the scope.")],
   example={"action": "scope", "target": WIN, "scope": "table"},
   mistakes=[
       "The scope stays until cleared: later screenshots of the window are cut to it.",
       "\"anchor\": \"window\", \"client\" or \"viewport\" still reach outside it.",
   ],
   related=["pins.set", "workflows.pins_scope_grid"])

_t("pins.remove", "Remove pins and regions by name, or all of them",
   options=[("target", "the window."), ("names", "what to remove; none = everything.")],
   example={"action": "remove", "target": WIN, "names": ["save"]},
   mistakes=["A pin that is a corner of a region cannot be removed before the region."],
   related=["pins.set", "pins.get"])

_t("pins.save", "Write this app's pins, regions, scope and settings to a layout file",
   "Nothing is saved unless you call this. ASK THE USER FIRST, and follow the project's rules on where files go.",
   options=[("target", "the window whose app is saved."),
            ("file", "a .json file, or a folder (the file is then .visual-inspection-layout.json in it), inside "
                     "the allowed folders.")],
   example={"action": "save", "target": WIN, "file": "layout.json"},
   mistakes=[
       "Saving without asking the user.",
       "A path outside the allowed folders, or an existing file that is not a layout file, is refused.",
   ],
   related=["pins.load", "security"])

_t("pins.load", "Read pins, regions, scope and settings from a layout file",
   options=[("file", "the .json file, or the folder it is in.")],
   example={"action": "load", "file": "layout.json"},
   mistakes=["After a load, look at pins(action=\"get\", out={\"picture\": true}) once: the window may differ."],
   related=["pins.save", "pins.get"])

_t("inspect_zoom", "Enlarges a small crop pixel for pixel, with a pixel grid and rulers",
   "Nearest neighbour, nothing smoothed: for borders, antialiasing and 1 px offsets.",
   options=[
       ("image", "crop to what you want enlarged: about 10 to 40 px a side."),
       ("factor", "whole number up to 32. 0 (default) = the largest that keeps the picture within about 640 px."),
       ("grid", "true (default): lines between pixels."),
       ("rulers", "true (default): px coordinates along the edges."),
       ("out", "out.budget bounds the picture."),
   ],
   example={"image": {"capture_id": STILL, "region": [870, 34, 28, 30]}, "factor": 12},
   mistakes=[
       "A crop too large to show pixel for pixel is refused, with the size that fits: crop tighter.",
       "pixels_hex (the colours as text) is returned for crops up to 144 px, and often answers without the picture.",
   ],
   related=["image", "inspect_colour", "workflows.coarse_to_fine"])

_t("inspect_colour", "Eyedropper, dominant palette, distance to an intended palette, WCAG text contrast",
   """Ask for at least one of points, palette, targets, contrast and same. Numbers only unless
   out.picture. Returns hex, rgb, hsl and oklch for each point; palette; *_against_targets; contrast
   {ratio, wcag}; same {groups, all_match}.""",
   options=[
       ("image", "crop to the part you mean; the palette and contrast are of the crop."),
       ("points", "[[x, y], ...] in px of the crop (fractions when both <= 1), or {\"at\", \"patch\": 5, \"label\"}."),
       ("palette", "N: the N dominant colours and their share. 4 to 8 is usual."),
       ("merge_delta_e", "palette colours closer than this count as one."),
       ("targets", "{\"name\": \"#rrggbb\"}: each found colour gets its nearest target and delta E."),
       ("tolerance", "delta E beyond which a colour is off_palette (default 2.0)."),
       ("contrast", "true: WCAG contrast of the text in the crop against its background (colours guessed, see "
                    "contrast.verify), or {\"fg\", \"bg\": \"#hex\" | [x, y]} to name them."),
       ("same", "[{\"name\", \"at\": [[x, y, w, h] | [x, y], ...]}]: places meant to be one colour, compared with "
                "each other; or \"auto\"."),
       ("out", "out.picture true: also a swatch sheet."),
   ],
   example={"image": {"capture_id": STILL, "region": [201, 111, 185, 39]}, "contrast": True},
   mistakes=[
       "contrast on a crop with several texts or a picture in it: crop to one label on its background.",
       "targets in a lit 3D view: lighting shifts every colour. Use same.",
       "Calling it with only an image: ask for something.",
   ],
   related=["image", "inspect_zoom", "inspect_views.views"])

_t("inspect_geometry", "Positions, sizes, gaps and alignment of boxes, thin seams, and flicker",
   options=[
       ("image", "crop to the part you mean; coordinates in the result are px of the crop."),
       ("find", "\"boxes\" (default) | \"seams\" | \"flicker\"."),
       ("out", "out.picture true: the crop with the findings marked."),
   ],
   example={"image": {"capture_id": STILL, "region": [14, 338, 540, 60]}, "options": {"min_size": 8}},
   mistakes=["Options of one mode given with another are ignored: options and grid go with boxes, seams with "
             "seams, flicker with flicker."],
   related=["inspect_geometry.boxes", "inspect_geometry.seams", "inspect_geometry.flicker"])

_t("inspect_geometry.boxes", "Find boxes and report their alignment, sizes, gaps and near-misses (\"is this aligned?\")",
   """Boxes are connected regions that differ from the background, or the boxes you give, or with
   `colour` the blobs near one colour. Edges, centres and sizes that differ by 1 to near_px are reported
   as near-misses with the consensus value.""",
   options=[
       ("image", "the crop."),
       ("boxes", "[[x, y, w, h], ...] to measure instead of finding them, e.g. from inspect_layout."),
       ("colour", "\"#rrggbb\" or {\"hex\", \"hue_deg\": 20, \"chroma\": 0.5, \"lightness\": 0.35}: for parts in a lit "
                  "3D view."),
       ("options", "{\"tol\": 12 (difference from the background), \"min_size\": 3, \"merge_gap\": 0 (a few px joins "
                   "letters into words), \"depth\": 1, \"bg\": \"#hex\", \"near_px\": 2, \"gap_tol\": 0}."),
       ("grid", "{\"step\": 8, \"origin\": [0, 0]}: list edges that are off the grid."),
       ("out", "out.picture true: the boxes drawn on the crop."),
   ],
   example={"image": {"capture_id": STILL, "region": [14, 338, 540, 60]}, "options": {"min_size": 8}},
   mistakes=[
       "Text comes back as one box a letter: set options.merge_gap to 4 to 8.",
       "Boxes found from pixels are best-effort (found.verify): for exact boxes pass `boxes` or measure elements.",
       "The crop's border is taken as the background: include some of it.",
   ],
   related=["inspect_geometry", "inspect_layout.elements", "inspect_zoom"])

_t("inspect_geometry.seams", "Find thin lines and gaps between parts: background showing through, a crack 1 to 3 px wide",
   options=[
       ("image", "crop to the joint: thin borders in a UI are lines too and are listed."),
       ("find", "\"seams\"."),
       ("seams", "{\"max_width\": 3, \"min_length\": 12, \"min_contrast\": 12 (of 255), \"polarity\": \"dark\" | "
                 "\"light\" | \"both\"}."),
       ("out", "out.picture true: each seam outlined and numbered."),
   ],
   example={"image": {"capture_id": STILL, "region": [24, 111, 520, 160]}, "find": "seams", "seams": {"min_length": 40}},
   mistakes=[
       "Running it on a whole UI: every 1 px border is reported. Crop, or raise min_length.",
       "A bar wider than max_width is not a seam; nor is an antialiased edge.",
       "Best-effort (source, verify): confirm with inspect_zoom.",
   ],
   related=["inspect_geometry", "inspect_zoom"])

_t("inspect_geometry.flicker", "Find pixels that change back and forth while nothing should move (z-fighting, shimmer)",
   """Compares several frames: of a live target (each newly presented frame), of a sequence (its shots)
   or of a video. Verdict: stable, flicker (pixels flip back and forth) or changed (something moved once).""",
   options=[
       ("image", "{\"target\": ...}, a sequence's or batch's capture_id, or a video's. Not one stored still."),
       ("find", "\"flicker\" (or just give `flicker`)."),
       ("flicker", "true, or {\"frames\": 8, \"interval_ms\": 0, \"threshold\": 8 (of 255), \"min_flips\": 2}."),
       ("out", "out.picture true: a heat map of how far each pixel ranged."),
   ],
   example={"image": {"target": WIN}, "find": "flicker", "flicker": {"frames": 6}},
   mistakes=[
       "One still has nothing to flicker against: give a live target, a sequence or a video.",
       "A window that presents no new frame reads stable, with a note: the scene has to redraw.",
       "An animation is reported as changed or flicker: hold the scene still first.",
   ],
   related=["inspect_geometry", "screenshot_sequence", "record_video"])

_t("inspect_views", "Greyscale, colour-blind, mirrored, blurred and small-size views, or several captures on one sheet",
   options=[
       ("image", "what to look at (not with items)."),
       ("views", "filter views, or [\"scales\"] or [\"backgrounds\"] alone."),
       ("items", "several image references on one sheet, instead of image."),
       ("out", "out.budget bounds the sheet."),
   ],
   example={"image": {"capture_id": STILL, "region": [24, 111, 520, 160]}, "views": ["value", "squint"]},
   mistakes=["items together with image or views is refused: one or the other."],
   related=["inspect_views.views", "inspect_views.scales", "inspect_views.backgrounds", "inspect_views.items"])

_t("inspect_views.views", "See a screenshot through filters, side by side on one labelled sheet, with a number for each",
   options=[
       ("image", "the crop."),
       ("views", "any of \"value\" (lightness only), \"deuteranopia\", \"protanopia\", \"tritanopia\" (\"cvd\" = all "
                 "three), \"mirror\", \"squint\" (blurred and small: only the big shapes), \"silhouette\", \"enhance\" "
                 "(levels stretched; labelled ENHANCED)."),
       ("options", "{\"squint_strength\", \"enhance\": \"levels\" | \"clahe\", \"low_pct\", \"high_pct\", \"gamma\", "
                   "\"tol\", \"bg\"}."),
       ("separate", "true: one file a view, not one sheet."),
       ("include_original", "true (default): the unfiltered picture is on the sheet too."),
       ("out", "out.budget, out.max_side."),
   ],
   example={"image": {"capture_id": STILL, "region": [24, 111, 520, 160]}, "views": ["value", "squint"]},
   mistakes=[
       "\"scales\" or \"backgrounds\" mixed with filter views: each is a sheet of its own, asked for alone.",
       "Measuring colours on an \"enhance\" view: it is altered. Measure the original.",
   ],
   related=["inspect_views", "inspect_colour"])

_t("inspect_views.scales", "The crop at 1x, 0.5x, 0.25x and as a 64 px thumbnail: does it still read small?",
   options=[("image", "the crop, e.g. an icon or a card."), ("views", "[\"scales\"], alone."), ("out", "out.budget.")],
   example={"image": {"capture_id": STILL, "region": [24, 111, 520, 160]}, "views": ["scales"]},
   mistakes=["ssim_against_full says how much survives at each size; look at the sheet for what is lost."],
   related=["inspect_views", "inspect_views.views"])

_t("inspect_views.backgrounds", "An image with transparency on light, dark and busy backgrounds, with alpha statistics",
   options=[("image", "{\"path\": file}: a PNG or WebP with an alpha channel."), ("views", "[\"backgrounds\"], alone."),
            ("out", "out.budget.")],
   example={"image": {"path": "icon.png"}, "views": ["backgrounds"]},
   mistakes=["A window capture has no transparency and is refused: give the image file by path."],
   related=["inspect_views", "image"])

_t("inspect_views.items", "Pack several captures, crops or video frames into one labelled contact sheet (a collage), all at one scale",
   """Many pictures for about the tokens of one: any image references, mixed (stills, shots of a
   sequence, frames of a video with "keyframe"). For frames of one video, video_frame with keyframes
   does the same in one call. Returns items [{label, capture_id, at, shown_size, scale, to_native}],
   tokens_if_viewed_separately, and image {path, size, tokens}.""",
   options=[
       ("items", "[image reference, ...]; each may carry \"label\" and \"zoom\": n."),
       ("out", "out.budget {\"max_tokens\", \"max_images\"} bounds the sheet; out.max_side its size."),
   ],
   example={"items": [{"capture_id": STILL, "region": [24, 111, 520, 160], "label": "table"},
                      {"capture_id": STILL, "region": [877, 40, 59, 38], "label": "save", "zoom": 2}]},
   mistakes=["Giving image or views as well: items replaces them.",
             "All items share one scale so relative sizes stay true: one very large item makes the others small."],
   related=["inspect_views", "image", "out", "video_frame"])

_t("compare_screenshots", "What changed between two screenshots, or how a capture differs from a mockup",
   options=[
       ("a", "an image reference: before, or the mockup."),
       ("b", "an image reference: after, or the capture."),
       ("mode", "\"before_after\" (default) | \"reference\"."),
       ("outputs", "pictures to write: any of \"heatmap\", \"blink\", \"overlay\", \"side_by_side\". None by default."),
       ("out", "bounds those pictures."),
   ],
   example={"a": {"capture_id": STILL}, "b": {"target": WIN}},
   about="""Returns {alignment, difference {identical, ssim, changed_share, changed_box, regions,
   delta_e_of_changed, source, verify, ...}, images, budget}. The changed area is best-effort.""",
   mistakes=["Numbers come first; name `outputs` only when you need to see the difference."],
   related=["compare_screenshots.before_after", "compare_screenshots.reference", "image"])

_t("compare_screenshots.before_after", "The same framing at two moments: what changed, where, and by how much",
   options=[
       ("a", "before."), ("b", "after: the same window and region, so that the sizes match."),
       ("threshold", "0-255: how far a pixel must differ to count (default 4)."),
       ("outputs", "\"heatmap\", \"blink\" (two files with identical framing), \"overlay\", \"side_by_side\"."),
       ("opacity", "of b in the overlay (default 0.5)."),
       ("out", "bounds the pictures."),
   ],
   example={"a": {"capture_id": STILL}, "b": {"target": WIN}, "outputs": ["heatmap"]},
   mistakes=[
       "Images of different sizes are refused: give both the same region, or use mode \"reference\".",
       "A window that was resized between the two shots differs everywhere.",
   ],
   related=["compare_screenshots", "screenshot_sequence", "inspect_layout.map"])

_t("compare_screenshots.reference", "A capture against a mockup or reference image, aligned first",
   """a is the mockup, b the capture. They are aligned before comparing: resized when the aspect
   matches, searched for when a is smaller than b, shifted to a fraction of a pixel when the sizes are
   equal.""",
   options=[
       ("a", "the mockup: usually {\"path\": file}."), ("b", "the capture."), ("mode", "\"reference\"."),
       ("reference_scale", "reference px to image px, when you know it (a 2x mockup: 0.5). 0 = work it out."),
       ("align", "\"auto\" (default) | \"none\" to skip the shift."),
       ("threshold", "0-255 (default 4); raise it to 12 to 20 to ignore antialiasing differences."),
       ("outputs", "\"overlay\" and \"blink\" show a mockup difference best."),
       ("opacity", "of b in the overlay."),
       ("out", "bounds the pictures."),
   ],
   example={"a": {"path": "mockup.png"}, "b": {"capture_id": STILL}, "mode": "reference", "outputs": ["overlay"]},
   mistakes=[
       "Swapping a and b: a is the reference.",
       "Comparing a whole window with a mockup of one component: crop b to the component, or let a be searched "
       "for (a smaller than b).",
   ],
   related=["compare_screenshots", "image"])

_t("screenshot_sequence", "A screenshot after each change you make, ending in a contact sheet",
   "start, then shot after each change you make with your own tools, then end. One at a time, never in parallel.",
   options=[
       ("action", "\"start\" | \"shot\" | \"end\"."),
       ("target", "start: the window."),
       ("sequence_id", "shot, end: what start returned. It is also a capture_id."),
       ("out", "shot: also a smaller view of the shot. end: the sheet's size and budget."),
   ],
   example={"action": "start", "target": WIN, "first_shot": "list"},
   mistakes=["Calling shot before start has returned."],
   related=["workflows.caller_driven_sequence", "screenshot_batch", "screenshot_sequence.start",
            "screenshot_sequence.shot", "screenshot_sequence.end"])

_t("screenshot_sequence.start", "Open a sequence on a window and store a baseline frame",
   options=[
       ("target", "required: the window."),
       ("first_shot", "a label: also store what is on screen now as the first shot. Or {\"label\", \"capture\", ...}."),
       ("defaults", "for every shot: {\"wait\", \"capture\", \"scale\", \"max_side\", \"settle_ms\": 80, "
                    "\"timeout_ms\": 3000, \"keep\", \"ttl_s\"}. defaults.capture {\"anchor\": name} or {\"region\": [...]} "
                    "aims every shot at one area."),
   ],
   example={"action": "start", "target": WIN, "first_shot": "list"},
   mistakes=[
       "Unknown keys in defaults or first_shot are refused.",
       "Nothing is run in the app unless a shot has a hook: you change it yourself between shots.",
       "An abandoned sequence expires like any capture; status lists the open ones.",
   ],
   related=["screenshot_sequence.shot", "workflows.caller_driven_sequence"])

_t("screenshot_sequence.shot", "Wait until the window shows something new and holds still, then store that frame",
   options=[
       ("sequence_id", "required."),
       ("label", "names the shot: on the sheet, and as {\"capture_id\", \"shot\": label} afterwards."),
       ("wait", "\"change\" (default) | {\"change\": \"window\" | \"region\", \"timeout_ms\", \"settle_ms\"} | {\"ms\": N} "
                "| \"none\"."),
       ("capture", "this shot's crop: {\"region\" | \"anchor\" | \"element\" | \"detect\", \"pad\", \"trim\"}. Default: a "
                   "browser's page area, else the client area; a pins scope applies."),
       ("out", "{\"scale\", \"max_side\"}: also return a smaller view of the shot."),
       ("hook", "an action run first, as in screenshot_batch: {\"key\": \"space\"}, {\"click\": [x, y]} (page px "
                "of a headless page), {\"type\": \"js\", \"expression\"}. Without one you change the app yourself."),
   ],
   example={"action": "shot", "sequence_id": SEQUENCE, "label": "detail"},
   mistakes=[
       "evidence \"timeout\" (presented: false): nothing changed within timeout_ms, and the old state was stored.",
       "It cannot tell your change from another one: a clock or an animation in the captured area counts. Aim "
       "`capture` away from it, or use {\"ms\": N}.",
       "A state that holds still half-drawn for longer than settle_ms is captured as it is: raise settle_ms.",
   ],
   related=["screenshot_sequence.start", "screenshot_sequence.end", "image"])

_t("screenshot_sequence.end", "Close the sequence: every shot's evidence and one labelled sheet of all shots",
   options=[
       ("sequence_id", "required."),
       ("sheet", "false: no sheet, only the list."),
       ("out", "{\"max_side\", \"budget\": {\"max_tokens\": 1000}} for the sheet."),
   ],
   example={"action": "end", "sequence_id": SEQUENCE},
   mistakes=["The shots stay after end, until the capture expires: {\"capture_id\": sequence_id, \"shot\": label}."],
   related=["screenshot_sequence.shot", "inspect_views.items"])

_t("screenshot_batch", "A series of screenshots in one call, when each change can be written as a hook",
   """Three ways to say what the shots are: steps (each with a hook), camera (a helper that writes the
   steps for a 3D page) or timed (frames pulled from a recording at set times). Nothing is run unless you
   pass a hook.""",
   options=[
       ("target", "required: the window."),
       ("steps", "[{\"label\", ...}], in order."),
       ("camera", "the camera helper, instead of steps."),
       ("timed", "frames at set times, instead of steps."),
       ("sheet", "true (default): all shots on one labelled picture."),
       ("out", "out.budget {\"max_tokens\": 1000} bounds the sheet."),
       ("keep", "true: never auto-delete."),
       ("ttl_s", "seconds it lives after its last use."),
   ],
   example={"target": WIN, "hook": {"type": "js", "expression": "show({state})"},
            "steps": [{"label": "list", "state": "list"}, {"label": "detail", "state": "detail"},
                      {"label": "empty", "state": "empty"}, {"label": "error", "state": "error"}],
            "out": {"budget": {"max_tokens": 1000}}},
   mistakes=["If a change cannot be written as a hook, use screenshot_sequence."],
   related=["screenshot_batch.steps", "screenshot_batch.camera", "screenshot_batch.timed", "hooks",
            "screenshot_sequence"])

_t("screenshot_batch.steps", "For each step: run its hook, wait for the new frame, capture",
   options=[
       ("target", "required."),
       ("steps", "[{\"label\", \"action\"?, \"wait\"?, \"capture\"?}]. Any other field is data for the hook. 1 to 72 steps."),
       ("hook", "the hook for steps without an action of their own; {field} is replaced by that field of the step. "
                "See help(\"hooks\")."),
       ("wait", "default for every step: \"change\" (the default after an action) | \"none\" | {\"ms\": N} | "
                "{\"change\": \"window\", \"timeout_ms\", \"settle_ms\"}."),
       ("capture", "the crop of every shot, as in screenshot_sequence."),
       ("trim", "true: crop every shot to the union of the subjects' boxes."),
       ("settle_ms", "how long the picture must hold still (default 80)."),
       ("timeout_ms", "how long to wait for a change (default 3000)."),
       ("sheet", "true (default)."), ("out", "out.budget for the sheet."),
   ],
   example={"target": WIN, "hook": {"type": "js", "expression": "show({state})"},
            "steps": [{"label": "list", "state": "list"}, {"label": "detail", "state": "detail"},
                      {"label": "empty", "state": "empty"}, {"label": "error", "state": "error"}],
            "out": {"budget": {"max_tokens": 1000}}},
   mistakes=[
       "Steps without a hook only take pictures of whatever is on screen.",
       "A shot with evidence \"timeout\" shows a state nothing vouches for: check the hook really changed the page.",
       "Two steps that look the same are listed in identical_shots: often a hook that did nothing.",
   ],
   related=["hooks", "screenshot_batch", "screenshot_sequence"])

_t("screenshot_batch.camera", "Standard views or a turntable of a 3D object in a browser page, all framed at the same scale",
   """Writes the steps for a page that offers window.__capture.setCamera(pose) and
   window.__capture.getBounds() -> {min, max}. For any other app, move the camera with your own tools and
   use screenshot_sequence.""",
   options=[
       ("target", "a browser page opened by launch."),
       ("camera", "{\"views\": \"standard\" (front, back, left, right, top, three_quarter) | [names] | "
                  "{\"turntable\": N}, \"framing\": {\"fov_deg\": 35, \"margin\": 1.1, \"bounds\"}, \"adapter\": "
                  "{\"set_camera\", \"get_bounds\"}}."),
       ("capture", "the crop of every shot, e.g. {\"element\": {\"selector\": \"canvas\"}}."),
       ("hook", "with camera.framing.bounds: the poses go to this hook, not to the page."),
       ("sheet", "true (default)."), ("out", "out.budget for the sheet."),
   ],
   example={"target": WIN, "camera": {"views": {"turntable": 4}}, "capture": {"element": {"selector": "#view"}}},
   mistakes=[
       "The page does not offer window.__capture: name its own functions in camera.adapter, or use a hook.",
       "A turntable takes 2 to 72 angles.",
       "Views are named for where the camera stands: \"right\" is the camera on the +x side.",
   ],
   related=["screenshot_batch", "hooks", "screenshot_sequence"])

_t("screenshot_batch.timed", "Record the window and pull the frames nearest to set times",
   """For things that run by themselves (an animation, a transition): the window is recorded, `start`
   (a hook, optional) sets things going, and the frames nearest at_s are stored as shots. The recording
   stays as a video capture for analyze_video.""",
   options=[
       ("target", "required."),
       ("timed", "{\"at_s\": [seconds after the start, 1 to 72 of them], \"start\": hook, \"duration_s\", \"fps\", "
                 "\"angles\": {\"rate_deg_s\", \"start_deg\", \"at_deg\": [...] | \"turntable\": N}}."),
       ("capture", "the crop of every shot."),
       ("sheet", "true (default)."), ("out", "out.budget for the sheet."),
   ],
   example={"target": WIN, "timed": {"at_s": [0.1, 0.3, 0.6, 1.5], "start": {"type": "js", "expression": "openDrawer()"}}},
   mistakes=[
       "The pictures are video frames: for exact colour use steps or screenshot_sequence.",
       "A start hook that returns the wall-clock time of the start in epoch ms (Date.now()) ties the clocks "
       "together; without it the times carry the hook's duration as uncertainty.",
       "Times must be at or after the start and span at most 120 s.",
   ],
   related=["screenshot_batch", "hooks", "record_video", "analyze_video"])

# ------------------------------------------------------------------ video

_t("record_video", "Records one window for a fixed time",
   """Blocks until done and returns the capture: {capture_id, frames, duration_s, size, marks,
   expires_in_s, capture_health, keys_sent?}. Only that window is recorded, even when others cover it.
   Then analyze_video (when?) or motion_image (the motion in one picture); video_frame with keyframes
   puts several frames on one sheet.""",
   options=[
       ("target", "required. A minimized window is refused."),
       ("duration_s", "required: 0.2 to 120. Leave a second after the thing you want to see."),
       ("fps", "0 (default) = min(60, the fastest display's refresh rate). Higher values are clamped to it."),
       ("max_width", "downscale to this width in px; 0 = native. 960 makes the filmstrips of a large window cheaper."),
       ("keys", "[{\"key\": \"space\", \"at_s\": 1.0, \"mark\": \"jump\"}]: post a key at that offset and store a mark "
                "(a headless page gets it directly)."),
       ("keep", "true: never auto-delete."),
       ("ttl_s", "seconds it lives after its last use (default 600)."),
   ],
   example={"target": WIN, "duration_s": 2},
   mistakes=[
       "Judging by frames / duration: frames arrive only when the window redraws. Read capture_health.fps_active "
       "and idle_share.",
       "You cannot act while it records (the call blocks): use recording(action=\"start\"), or `keys`.",
       "Posted keys reach only apps that read window messages; many games and unfocused pages ignore them.",
   ],
   related=["recording", "workflows.record_and_analyse", "video_frame", "analyze_video"])

_t("recording", "Start and stop a recording yourself, keep a rolling replay buffer, set marks, post keys",
   """Two kinds: a recording (start ... stop) writes everything; a replay buffer (buffer_start ...
   buffer_save) keeps only the last seconds in memory, to save something after it happened. mark, key
   and click (headless pages) work on both.""",
   options=[
       ("action", "\"start\" | \"stop\" | \"buffer_start\" | \"buffer_save\" | \"mark\" | \"key\" | \"click\"."),
       ("target", "start, buffer_start: the window."),
       ("id", "the others: the recording_id or buffer_id."),
   ],
   example={"action": "start", "target": WIN},
   mistakes=["Recordings and buffers end with the session; stored captures do not."],
   related=["workflows.record_and_analyse", "record_video", "keyframes"])

_t("recording.start", "Start recording a window and return at once with a recording_id",
   options=[
       ("target", "required. A minimized window is refused."),
       ("fps", "0 (default) = min(60, the fastest display's refresh rate)."),
       ("max_width", "downscale to this width; 0 = native."),
       ("max_duration_s", "it stops by itself after this (default and cap 120)."),
       ("keep", "true: the capture is never auto-deleted."),
       ("ttl_s", "seconds the capture lives after its last use (default 600)."),
   ],
   example={"action": "start", "target": WIN},
   mistakes=[
       "Forgetting to stop: it ends by itself at max_duration_s, and the capture then expires ttl_s later.",
       "seconds, last_s and stop belong to the buffer actions and are ignored here.",
   ],
   related=["recording.mark", "recording.stop", "record_video"])

_t("recording.stop", "Stop a recording and return it as a capture (a buffer id: stop and discard the buffer)",
   options=[("id", "required: the recording_id (or a buffer_id, which is discarded).")],
   example={"action": "stop", "id": RECORDING},
   mistakes=[
       "To save a replay buffer use buffer_save: stop discards it.",
       "Stopping right after the trigger cuts the event off: wait until it has finished.",
       "A window that did not redraw while it was recorded presents no frames, and stop fails with \"no frames arrived\".",
   ],
   related=["recording.start", "video_frame", "analyze_video"])

_t("recording.buffer_start", "Keep the last seconds of a window in memory, rolling, to save after something happened",
   options=[
       ("target", "required."),
       ("seconds", "how much to keep: 1 to 60 (default 15)."),
       ("fps", "0 = min(60, the fastest display's refresh rate)."),
       ("max_width", "downscale: a buffer holds raw frames (at most 1 GB), so 960 makes it last longer."),
   ],
   example={"action": "buffer_start", "target": WIN, "seconds": 10},
   mistakes=[
       "It ends by itself after 30 minutes.",
       "keep and ttl_s go with buffer_save, where the capture is made.",
   ],
   related=["recording.buffer_save", "recording.mark"])

_t("recording.buffer_save", "Save what the replay buffer holds as a capture",
   "Returns the capture, as record_video does, plus buffer_still_running.",
   options=[
       ("id", "required: the buffer_id."),
       ("last_s", "only the last N seconds; 0 (default) = everything buffered."),
       ("stop", "true: also end the buffer. Default false: it keeps rolling."),
       ("keep", "true: the capture is never auto-deleted."),
       ("ttl_s", "seconds the capture lives after its last use."),
   ],
   example={"action": "buffer_save", "id": BUFFER, "last_s": 5, "stop": True},
   mistakes=[
       "Passing a recording_id: that is stopped with action \"stop\".",
       "Saving before anything arrived: an idle window presents no frames and the buffer is empty.",
   ],
   related=["recording.buffer_start", "analyze_video"])

_t("recording.mark", "Store a named mark at the current time, to aim a keyframe at later",
   options=[("id", "required: the recording_id or buffer_id."), ("name", "required: the mark's name.")],
   example={"action": "mark", "id": RECORDING, "name": "open"},
   mistakes=[
       "Marking after the trigger: set the mark just before, so the event falls after the keyframe.",
       "Reusing a name moves the mark: give each moment its own.",
       "A recording begins with its first frame, a moment after start returns: a mark set in the same instant "
       "falls before it, and the keyframe is then outside the video.",
   ],
   related=["keyframes", "recording.key", "analyze_video.windows"])

_t("recording.key", "Post a key press to the recorded window and store a mark at the send time (input-to-screen latency)",
   options=[
       ("id", "required: the recording_id or buffer_id."),
       ("key", "required: \"space\", \"enter\", \"tab\", \"escape\", an arrow (\"left\"), \"f1\"..\"f12\", or one character."),
       ("name", "the mark's name (default \"key_<key>\")."),
   ],
   example={"action": "key", "id": RECORDING, "key": "space", "name": "jump"},
   mistakes=[
       "Apps that read raw input (many games) and browser pages without the focus do not react: check the "
       "recording, or trigger a page with a js hook. A headless page gets the key directly.",
       "The server's owner can switch posted keys off (help(\"security\")).",
   ],
   related=["recording.mark", "keyframes", "record_video"])

_t("recording.click", "Click a headless page that is being recorded and store a mark at the send time",
   options=[
       ("id", "required: the recording_id or buffer_id of a headless page."),
       ("at", "required: [x, y] in page px (the px of the page's captures, CSS px x dpr)."),
       ("name", "the mark's name (default \"click\")."),
   ],
   example={"action": "click", "id": HEADLESS_REC, "at": [480, 340], "name": "press"},
   mistakes=[
       "A desktop window is refused: click it with your own tool and set a mark (action \"mark\") at that moment.",
       "Reading the position off a smaller picture: convert with its to_native first.",
       "The server's owner can switch input off with the keys setting (help(\"security\")).",
   ],
   related=["headless", "recording.key", "recording.mark", "keyframes"])

_t("import_video", "Opens an existing video file as a capture",
   options=[
       ("path", "required: a video file inside the allowed folders. It is not copied or deleted."),
       ("wall_start", "wall-clock time of the first frame (epoch or ISO 8601); without it {\"wall\"} keyframes "
                      "are unavailable."),
       ("keep", "true: the record never expires."),
   ],
   example={"path": "session.mkv"},
   mistakes=["Needs ffprobe (FFmpeg). A file with variable or missing timestamps may be refused, with the reason."],
   related=["analyze_video", "keyframes", "security"])

_t("video_frame", "Shows one frame of a video or a live window to check the aim, or several frames on one contact sheet",
   """Cheap. Use it before analyze_video or track_motion to see that a region is on the thing. One
   keyframe returns the whole frame with the region outlined (path) and a zoomed crop of the region
   (region.crop_path). keyframes returns one labelled sheet of several frames, packed like inspect_views
   items (all at the same scale, inside out.budget): one picture instead of one call and one picture per
   frame. It works on recordings, imported videos and closed frames feeds. Each frame of the sheet
   reports frame, frame_video_ms, its place on the sheet (at, shown_size) and to_native (sheet px back
   to frame px); the sheet reports path, size and tokens. To see motion rather than moments,
   motion_image makes one picture of it; to find when something happened, analyze_video.""",
   options=[
       ("capture_id", "a video (with keyframe; default the first frame)."),
       ("target", "instead: one live frame of a window, not stored (one frame only)."),
       ("keyframe", "the moment: see help(\"keyframes\")."),
       ("keyframes", "instead of keyframe: a list of moments, each any keyframe form plus an optional \"label\", "
                     "e.g. [{\"video_s\": 0.5, \"label\": \"before\"}, {\"mark\": \"open\"}]. Up to 36. Returns one "
                     "sheet: path, size, tokens, and frames [{label, frame, frame_video_ms, at, shown_size, to_native}]."),
       ("region", "[x, y, w, h] as fractions of the frame. One frame: outlined, and also saved as a zoomed crop. "
                  "keyframes: every frame is cropped to it, the same way."),
       ("event_log", "for {\"app_event\"} keyframes."),
       ("out", "with keyframes: {\"budget\": {\"max_tokens\": 2000}} (the default) bounds the sheet; \"scale\" or "
               "\"max_side\" make the frames smaller still. Ignored for one frame."),
   ],
   example={"capture_id": VIDEO, "keyframes": [{"mark": "open", "label": "start"}, {"video_s": 1.0, "label": "moving"},
                                               {"video_s": 2.5, "label": "end"}],
            "region": [0.5, 0.4, 0.5, 0.6]},
   mistakes=[
       "A region in px: this is a video tool, so fractions of the frame (title bar and border included).",
       "Giving neither capture_id nor target; keyframes with target (a sheet needs a stored video).",
       "Calling video_frame once per frame to compare moments: keyframes puts them on one sheet, in one call "
       "and inside one budget.",
       "keyframe and keyframes together are refused: one frame, or a sheet.",
   ],
   related=["keyframes", "inspect_views.items", "motion_image", "analyze_video.windows", "track_motion", "coordinates"])

_t("analyze_video", "When something appeared, flashed, changed, moved or froze, and for how long. Can assert an order",
   options=[
       ("capture_id", "required: a video."),
       ("windows", "one window a question."),
       ("order", "instead of windows: assert that A happens before B."),
       ("event_log", "the app's own event log, for {\"app_event\"} keyframes."),
       ("budget", "{\"max_filmstrips\": 3, \"max_frames\": 36, \"max_tokens\": 8000}."),
   ],
   example={"capture_id": VIDEO, "windows": [{"id": "open", "question": "when does the drawer start to move?",
                                              "expected": {"type": "motion", "pick": "first"},
                                              "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1500,
                                              "region": [0.5, 0.1, 0.5, 0.85]}]},
   mistakes=["Asking several things in one window: one window, one question."],
   related=["analyze_video.windows", "analyze_video.order", "workflows.record_and_analyse"])

_t("analyze_video.windows", "Ask timing questions: each window is a time span, a region and what to expect in it",
   """Every frame in the window is measured. The verdict is found, not_found, ambiguous or
   capture_problem; unless found, `advice` lists concrete changes. Read filmstrip.path to judge the
   content yourself.""",
   options=[
       ("capture_id", "required."),
       ("windows", "[{\"id\", \"question\" (your own words, returned with the answer), "
                   "\"expected\": {\"type\": \"flash\" (appears, then goes) | \"change\" | \"appear\" | \"disappear\" | "
                   "\"motion\" (3+ changing frames) | \"freeze\" | \"any\", \"colour\": [r, g, b], \"colour_tol\": 60, "
                   "\"min_duration_ms\", \"merge_gap_ms\", \"pick\": \"only\" (default) | \"first\" | \"last\" | \"nearest\"}, "
                   "\"keyframe\" (omit = the whole video), \"offset_ms\", \"pre_ms\": 500, \"post_ms\": 500 "
                   "(\"half_width_ms\" sets both), "
                   "\"region\": [x, y, w, h] fractions, \"filmstrip\": true, \"every_nth\": 1, \"zoom\", "
                   "\"strip_frames\": 12, \"cadence\": false}]."),
       ("event_log", "{\"path\" (a JSON list, {\"events\": [...]} or JSON lines), \"name_field\", \"time_field\", "
                     "\"unit\": \"s\" | \"ms\", \"clock\": \"wall\" | \"app\" (needs \"sync\": {\"event\", \"region\", "
                     "\"expected\"})}; or {\"feed\": id}, an events feed."),
       ("budget", "cuts are listed in budget.degraded."),
   ],
   example={"capture_id": VIDEO, "windows": [{"id": "open", "question": "when does the drawer start to move?",
                                              "expected": {"type": "motion", "pick": "first"},
                                              "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1500,
                                              "region": [0.5, 0.1, 0.5, 0.85]}]},
   mistakes=[
       "Verdict ambiguous with pick \"only\": several things happened. Crop the region tighter, narrow the window, "
       "or set pick.",
       "A region over the whole frame picks up every change: crop to the thing.",
       "A one-frame event can be missed when the capture rate is at or below the app's redraw rate (advice raise_fps).",
       "\"filmstrip\": false saves tokens once you trust the aim.",
   ],
   related=["keyframes", "video_frame", "analyze_video.order", "track_motion", "troubleshooting"])

_t("analyze_video.order", "Assert that A happens before B, optionally within a gap: a reusable regression check",
   options=[
       ("capture_id", "required."),
       ("order", "{\"a\": window, \"b\": window, \"max_gap_ms\", \"min_gap_ms\": 0}; a and b are windows as in "
                 "analyze_video.windows."),
       ("event_log", "for {\"app_event\"} keyframes."),
   ],
   example={"capture_id": VIDEO, "order": {
       "a": {"question": "the drawer starts to move", "expected": {"type": "motion", "pick": "first"},
             "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1500, "region": [0.5, 0.1, 0.5, 0.85]},
       "b": {"question": "the handle arrives", "expected": {"type": "motion", "pick": "first"},
             "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1500, "region": [0.67, 0.65, 0.18, 0.09]},
       "max_gap_ms": 500}},
   mistakes=[
       "result inconclusive means one of the two events was not found: analyse that window by itself.",
       "`marginal` says the gap is within its own uncertainty of a limit.",
   ],
   related=["analyze_video.windows", "compare_videos"])

_t("compare_videos", "The same timing questions on two recordings, before and after a change",
   """Returns {windows: [{difference {verdicts, verdict_changed, onset_ms [a, b], onset_shift_ms,
   duration_change_ms, shift_uncertainty_ms, summary}, filmstrip (top row a, bottom row b), a, b}]}.""",
   options=[
       ("a", "capture_id of the first video."), ("b", "capture_id of the second."),
       ("windows", "as in analyze_video.windows. \"keyframe\" is resolved in each video (use a mark present in "
                   "both); \"keyframe_a\" / \"keyframe_b\" override it. Without one the videos are aligned on their starts."),
       ("event_log_a", "event log of a."), ("event_log_b", "event log of b."),
       ("budget", "as in analyze_video."),
   ],
   example={"a": VIDEO, "b": VIDEO_B, "windows": [{"id": "open", "question": "does the drawer open sooner?",
                                                 "expected": {"type": "motion", "pick": "first"},
                                                 "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1500,
                                                 "region": [0.5, 0.1, 0.5, 0.85]}]},
   mistakes=[
       "Aligning on the starts of two recordings that were started by hand: use the same mark in both.",
       "onset_shift_ms smaller than shift_uncertainty_ms is no difference.",
   ],
   related=["analyze_video.windows", "keyframes", "recording.mark"])

_t("track_motion", "Follows a region through a recording: path, speed, spring fit, step evenness, wobble",
   "analyze_video answers when; this answers how.",
   options=[
       ("capture_id", "required."),
       ("window", "{the time fields of an analyze_video window (\"keyframe\", \"offset_ms\", \"pre_ms\", \"post_ms\"), "
                  "\"region\": [x, y, w, h] fractions, REQUIRED: a tight box round the thing, on the reference "
                  "frame, with visible edges or texture; \"reference\": \"keyframe\" (default) | \"start\" | {keyframe}; "
                  "\"method\": \"template\" (default, sub-pixel) | \"flow\" (things that change shape); "
                  "\"rotation\": true; \"relative_to\": {\"region\": [...]} | \"background\"; "
                  "\"analyses\": [\"spring\", \"evenness\", \"spectrum\"] (default all), \"spring\": {\"tolerance\", "
                  "\"axis\"}, \"spectrum\": {\"detrend_s\", \"min_amp_px\"}; \"trace\": the app's own positions, "
                  "{\"path\", \"time_field\", \"x_field\", \"y_field\", \"clock\", \"unit\", \"offset_s\" | \"sync\", "
                  "\"scale\", \"offset\", \"tolerance_px\", \"max_lag_ms\"} or "
                  "{\"feed\": id, \"x_field\", \"y_field\"} (a values feed, already on the shared clock); "
                  "\"plot\": true, \"filmstrip\": true, \"onion\": false, \"strip_frames\": 8, \"max_points\": 120}."),
       ("event_log", "for {\"app_event\"} keyframes."),
   ],
   example={"capture_id": VIDEO, "window": {"keyframe": {"mark": "open"}, "pre_ms": 0, "post_ms": 1800,
                                            "region": [0.67, 0.65, 0.18, 0.09], "reference": {"video_s": 2.5}}},
   mistakes=[
       "The region is drawn on the reference frame: if the thing is elsewhere at the keyframe, set reference to a "
       "moment at which it is inside the region.",
       "A flat region (no edges, no texture) is refused as not_trackable: include an edge or a label.",
       "The spring fit assumes one oscillator and needs the whole settle inside the window.",
       "\"rotation\": true works with method \"template\" only.",
   ],
   related=["workflows.record_and_analyse", "video_frame", "motion_image", "keyframes"])

_t("motion_image", "A kymograph or an onion skin of a recording",
   "One small picture (a few hundred tokens) that shows motion over time.",
   options=[
       ("capture_id", "required."),
       ("spec", "{\"kind\": \"kymograph\" | \"onion\", the time fields of an analyze_video window, ...}."),
       ("event_log", "for {\"app_event\"} keyframes."),
   ],
   example={"capture_id": VIDEO, "spec": {"kind": "kymograph", "line": [0.5, 0.3, 1.0, 0.3],
                                          "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1600}},
   mistakes=["spec.kind is required."],
   related=["motion_image.kymograph", "motion_image.onion", "track_motion"])

_t("motion_image.kymograph", "One line of the frame sampled on every frame and stacked, time running down",
   "Motion is a slanted streak, a repeated frame a flat step, an oscillation a wave.",
   options=[
       ("capture_id", "required."),
       ("spec", "{\"kind\": \"kymograph\", \"line\": [x0, y0, x1, y1] fractions of the frame, laid along the motion; "
                "\"thickness_px\": 3; \"markers\": [{\"ms\", \"label\"} | {\"keyframe\", \"label\"}]; \"keyframe\", "
                "\"pre_ms\", \"post_ms\"}."),
   ],
   example={"capture_id": VIDEO, "spec": {"kind": "kymograph", "line": [0.5, 0.3, 1.0, 0.3],
                                          "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1600}},
   mistakes=[
       "A line across the motion shows nothing: lay it along the path, through the moving thing.",
       "ms_per_row in the result gives the time scale; how_to_read explains the picture.",
   ],
   related=["motion_image", "motion_image.onion", "track_motion"])

_t("motion_image.onion", "Several frames laid over the still background, the earliest faint: the path in one picture",
   options=[
       ("capture_id", "required."),
       ("spec", "{\"kind\": \"onion\", \"region\": [x, y, w, h] fractions covering the whole path, \"frames\": 8, "
                "\"keyframe\", \"pre_ms\", \"post_ms\"}."),
   ],
   example={"capture_id": VIDEO, "spec": {"kind": "onion", "region": [0.5, 0.1, 0.5, 0.85], "frames": 6,
                                          "keyframe": {"mark": "open"}, "pre_ms": 0, "post_ms": 600}},
   mistakes=["A region that covers only the start: the thing leaves it. Cover the whole path."],
   related=["motion_image", "motion_image.kymograph"])

# ------------------------------------------------------------------ feeds

_t("feed", "Brings outside data in as a feed: an app's events or values, or frames and audio, on the tool's own clock",
   """A feed is a stream of timestamped samples of one kind (frames, audio, events, values), stored like a
   capture: a capture_id, ten minutes after its last use unless kept, restart-safe. It comes from a file,
   an FFmpeg input (camera, capture card, stream, test source) or the loopback endpoint that another
   program posts to. Every sample is placed on the wall clock recordings use, with a stated error
   (clock.error_ms), so a feed lines up with captures: keyframes {"app_event", "feed"}, track_motion
   trace {"feed"}, compare_feeds. A frames feed becomes a video capture when closed.""",
   options=[
       ("action", "\"open\" | \"status\" | \"sample\" | \"close\"."),
       ("id", "status, sample, close: the feed's capture_id."),
   ],
   example={"action": "open", "kind": "values", "transport": "endpoint", "clock": "sender", "name": "camera"},
   mistakes=[
       "The endpoint is off unless the server's owner adds feeds to VISUAL_INSPECTION_ALLOW: the refusal says so. "
       "A file feed works without it.",
       "A sender that sends no times of its own is stamped on arrival: order is exact, absolute time is late by the "
       "transport. Send \"t\" and sync points (help(\"feeds.protocol\")) when milliseconds matter.",
   ],
   related=["feed.open", "feeds.protocol", "compare_feeds", "keyframes", "security"])

_t("feed.open", "Opens a feed of one kind over a file, an FFmpeg input or the loopback endpoint",
   """The endpoint answers with a port and a token: give both to the sender. Feeds opened without a port
   share one random port; port (or VISUAL_INSPECTION_FEED_PORT) fixes it. Caps per feed: rate (samples a
   second), bytes_per_s, total_bytes and duration_s; a sample over a cap is refused with an error that
   names it, and is counted.""",
   options=[
       ("kind", "required: \"frames\" | \"audio\" | \"events\" | \"values\"."),
       ("transport", "required: \"endpoint\" | {\"file\": path, \"time_field\": \"t\", \"sync\": [{\"t\", \"wall\"}], "
                     "\"wall_start\", \"fps\"} (JSON lines, JSON, CSV; a video, an image sequence img_%04d.png, or audio) "
                     "| {\"ffmpeg\": [input args], \"size\": [w, h], \"rate\", \"channels\"} (frames or audio)."),
       ("clock", "\"arrival\" (default for the endpoint and FFmpeg: stamped on arrival) | \"sender\" (default for a "
                 "file: the samples' \"t\", mapped by sync points) | {\"mode\": \"sender\", \"unit\": \"ms\", "
                 "\"epoch\": true} when t is the local wall clock (Date.now(), time.time())."),
       ("limits", "{\"rate\", \"bytes_per_s\", \"total_bytes\", \"duration_s\"}; feed(action=\"status\") lists the "
                  "defaults and the ceilings."),
       ("port", "endpoint only: a fixed port on 127.0.0.1 (default 0: random)."),
       ("name", "a label for status and the log."),
       ("keep", "true: never deleted automatically."),
       ("ttl_s", "seconds it lives after its last use or its last sample (default 600)."),
   ],
   example={"action": "open", "kind": "values", "transport": "endpoint", "clock": "sender", "name": "camera"},
   mistakes=[
       "A file's times on its own clock need transport.sync (or sync rows), or clock epoch true when they are wall times.",
       "An FFmpeg input counts as starting a program (exe). FFmpeg's -re may send the first half second at once: "
       "frames stamped on arrival then bunch up at the start.",
       "The token is shown here and in status only: it is never logged. Each feed has its own.",
   ],
   related=["feeds.protocol", "feed.status", "feed.close", "security"])

_t("feed.status", "A feed's counts, clock mapping (method, error_ms, drift, jitter), caps and endpoint; without id, every feed",
   options=[("id", "a feed's capture_id; \"\" lists all feeds and the open endpoints with the default caps.")],
   example={"action": "status", "id": FEED},
   mistakes=[
       "clock.error_ms is what a mapped time may be off by: a difference between a feed and a capture smaller than "
       "that is not a finding.",
       "received.rate_limited and limit_hit say samples were refused: raise limits or send less often.",
   ],
   related=["feed.sample", "feeds.protocol", "compare_feeds"])

_t("feed.sample", "The latest samples of a feed, on the wall clock (frames as small pictures)",
   options=[("id", "required: the feed's capture_id."), ("last", "how many, 1 to 200 (default 5).")],
   example={"action": "sample", "id": FEED, "last": 3},
   mistakes=["A peek, not an analysis: compare_feeds, keyframes and track_motion work on the whole feed."],
   related=["feed.status", "feed"])

_t("feed.close", "Stops a feed (listener, FFmpeg input) and keeps its samples; a frames feed becomes a video capture",
   options=[("id", "required: the feed's capture_id.")],
   example={"action": "close", "id": FEED},
   mistakes=[
       "Video tools refuse a frames feed until it is closed: closing makes the video under the same capture_id.",
       "Closing does not delete: manage(action=\"release\") does, or the time to live.",
   ],
   related=["feed.open", "video_frame", "analyze_video"])

_t("compare_feeds", "Lines two streams up on the shared clock and reports how they differ over time: bias, lag, rms, worst moments",
   """Two series (a values feed, a tracked screen position, frame-to-frame change of a video) give a
   residual series b - a on a common time grid, its summary and the lag at which they match best
   (normalised cross-correlation; positive = b later). Two event streams (an events feed, the onsets of
   change in a video) are matched one to one. Facts, no verdict: neither stream is taken as right. Each
   stream's clock-mapping error is stated, and a difference the mapping alone could make is labelled
   within_clock_error.""",
   options=[
       ("a", "the first stream: {\"feed\": id, \"field\"} (values) | {\"feed\": id, \"event\"} (events; all without "
             "event) | {\"track\": {\"capture_id\", \"window\"}, \"field\": \"x\" | \"y\" | \"along\"} (a track_motion window) | "
             "{\"changes\": {\"capture_id\", \"region\"}} | {\"frames\": capture_id, \"region\"}."),
       ("b", "the second stream, the same way. Series go with series, events with events."),
       ("options", "{\"scale\", \"offset\" (b * scale + offset, e.g. app units to px), \"fit\": \"none\" | \"offset\" "
                   "| \"linear\", \"max_lag_ms\": 500, \"step_ms\", \"worst\": 5, \"max_gap_ms\": 500 (events), "
                   "\"span\": [from, to] wall times}."),
       ("plot", "true: a small PNG of both streams and the residual."),
   ],
   example={"a": {"feed": FEED, "field": "x"}, "b": {"feed": FEED_B, "field": "x"}, "options": {"max_lag_ms": 200}},
   mistakes=[
       "Different units (app units against px) give a large bias: pass scale and offset, or fit \"linear\".",
       "A lag on a signal that never changes direction is poorly defined: lag_correlation says how clear the match is.",
       "A residual or lag inside clock_mapping_error_ms.combined says nothing about either stream.",
   ],
   related=["feed", "track_motion", "feeds.protocol", "analyze_video"])

_t("feeds.protocol", "How a program sends samples to a feed endpoint: TCP JSON lines or HTTP POST, with sender examples",
   """Open the feed first (feed action open, transport "endpoint"): it returns port and token. One JSON
   object a line. TCP: the first line is {"feed": capture_id, "token": ...}; the endpoint answers
   {"ok": true, ...}, then pongs and refusals. HTTP: POST /feed/<capture_id> with header X-Feed-Token
   (or the hello as the body's first line); the body holds sample lines or one JSON array; the answer
   says accepted, refused and pongs. Samples: values {"t", "x": 1.5, ...} (numbers), events {"t",
   "name", ...any fields}. "t" is the sender's own time (seconds; clock unit "ms" for milliseconds),
   needed with clock "sender". Clock sync, either: {"sync": {"t", "wall"}} with the local wall clock
   read at the same moment, or a ping {"ping": n, "t"}, answered {"pong": n, "wall"}, then sent back as
   {"pong": n, "t": time it came back}. Binary: a descriptor line {"frame": {"t", "format": "png" |
   "jpeg" | "bgr24" | "rgb24" | "rgba" | "bgra" | "gray8", "width", "height", "bytes": N}} or
   {"audio": {"t", "rate", "channels", "format": "s16le" | "f32le", "bytes": N}}, then exactly N bytes.
   Only 127.0.0.1 listens. A browser page may post from a loopback origin (localhost, 127.0.0.1, [::1])
   or from a file (origin null); the token is needed either way.""",
   verbatim="""
Python, TCP JSON lines (clock {"mode": "sender", "epoch": true}):
  import json, socket, time
  PORT, FEED, TOKEN = 50123, "c_...", "..."            # from feed(action="open")
  s = socket.create_connection(("127.0.0.1", PORT))
  send = lambda o: s.sendall((json.dumps(o) + "\\n").encode())
  send({"feed": FEED, "token": TOKEN})
  print(s.makefile().readline())                       # {"ok": true, ...}
  for i in range(600):                                 # ten seconds at 60 a second
      send({"t": time.time(), "x": 100 + i})
      time.sleep(1 / 60)
  s.close()

A web page, fetch POST of an element's position each animation frame (clock {"mode": "sender",
"unit": "ms", "epoch": true}; CSS px: compare_feeds options.scale = devicePixelRatio):
  <script>
  const URL = "http://127.0.0.1:PORT/feed/FEED", TOKEN = "...";
  const box = document.getElementById("box");
  let batch = [];
  function tick() {
    const r = box.getBoundingClientRect();
    batch.push({t: performance.timeOrigin + performance.now(), x: r.x + r.width / 2, y: r.y + r.height / 2});
    if (batch.length >= 6) {                           // about ten requests a second at 60 fps
      fetch(URL, {method: "POST", headers: {"X-Feed-Token": TOKEN}, body: JSON.stringify(batch)});
      batch = [];
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
  </script>

curl, one event (clock "arrival"):
  curl -X POST http://127.0.0.1:PORT/feed/FEED -H "X-Feed-Token: TOKEN" -d '{"name": "level_loaded"}'
""",
   example=("feed", {"action": "open", "kind": "events", "transport": "endpoint", "clock": "arrival"}),
   mistakes=[
       "No token, a wrong one, or another feed's: refused and logged (TCP: an error line, then the socket closes; "
       "HTTP: 401).",
       "A page served from another host name is refused, token or not: serve it from localhost or open it as a file.",
       "Binary data with the wrong byte count throws the stream out of step: \"bytes\" must be exact.",
       "Over a cap: the reply says which one (limits.rate, bytes_per_s, total_bytes, duration_s).",
   ],
   related=["feed.open", "feed.status", "compare_feeds", "security"])

_t("help", "Explains a tool, one of its actions or a workflow: options, defaults, a worked example and common mistakes",
   """help() lists the topics. A topic is a tool ("recording"), a tool and an action
   ("recording.start", "pins.grid"), a workflow ("workflows.coarse_to_fine") or a subject ("image", "out",
   "coordinates", "security", "troubleshooting"). An unknown topic returns the closest matches. A result
   may also carry a one-sentence `hint` when a run of calls shows a cheaper way (the third single
   video frame of one capture within five minutes: a sheet of keyframes; the third full-size screenshot
   of one window: an overview first). Each hint is given once per server process, and never after its
   option has been used.""",
   options=[("topic", "the topic's name; \"\" lists them all.")],
   example={"topic": "pins.grid"},
   mistakes=["Usage errors end with see help(\"<topic>\"): that topic lists the options that go with the call."],
   related=["troubleshooting", "status"])


# ------------------------------------------------------------------ results of the examples (excerpts)

# What each example returned when it was run against tests/fixtures/help_demo.html, cut down to the
# fields worth knowing, with ids, paths and times made neutral. tests/test_live_help.py records the
# results and tests/help_excerpts.py cuts them down; the live test fails when an example no longer
# returns a field shown here.
# --- RESULTS: generated, do not edit by hand ---
RESULTS: dict[str, dict] = {'target': {'capture_id': 'c_ad0de1f1',
            'size': [960, 680],
            'tokens': 870,
            'image': {'size': [240, 170],
                      'tokens': 54,
                      'scale': 0.25,
                      'to_native': {'factor': [4.0, 4.0], 'offset': [0, 0]}}},
 'image': {'capture_id': 'c_ad0de1f1',
           'zoom': {'factor': 12},
           'distinct_colours': 24,
           'image': {'size': [370, 376], 'tokens': 185},
           'to_native': {'factor': [0.083, 0.083], 'offset': [870, 34], 'at': [34, 16]}},
 'out': {'capture_id': 'c_ad0de1f1',
         'size': [960, 680],
         'tokens': 870,
         'image': {'size': [240, 170],
                   'tokens': 54,
                   'scale': 0.25,
                   'to_native': {'factor': [4.0, 4.0], 'offset': [0, 0]}}},
 'keyframes': {'keyframe': {'time_base': 'mark', 'video_s': 0.492, 'inside_clip': True},
               'frame': 0,
               'frame_video_ms': 0.0,
               'tokens': 898},
 'hooks': {'capture_id': 'c_13dc0d49',
           'shots_taken': 2,
           'all_presented': True,
           'shots': [{'label': 'list', 'evidence': 'confirmed_unchanged', 'presented': True}],
           'sheet': {'size': [968, 1340], 'tokens': 1729}},
 'coordinates': {'pins': {'p': {'frame_px': [906, 59],
                                'window_uv': [0.944, 0.087],
                                'screen': [-114, 679],
                                'in_monitor': [966, 679]}}},
 'security': {'policy': {'capabilities': {'shell_hooks': False,
                                          'http_hooks': False,
                                          'any_path': False,
                                          'feeds': False,
                                          'exe': True,
                                          'js': True,
                                          'keys': True,
                                          'devtools': True,
                                          'save': True,
                                          'visible_launch': True,
                                          'desktop_windows': True,
                                          'desktop_keys': True,
                                          'window_moves': True}}},
 'troubleshooting': {'features': {'ffmpeg': {'available': True}, 'browser': {'available': True}},
                     'log': {'recent': []}},
 'list_windows': {'windows': [{'handle': 2033868,
                               'title': 'Help demo',
                               'process': 'chrome.exe',
                               'rect': [-1020, 620, 960, 680],
                               'minimized': False,
                               'occluded_fraction': 0.0,
                               'capturable_now': True}]},
 'list_windows.restore_no_focus': {'action': 'restore_no_focus',
                                   'window': {'minimized': False,
                                              'rect': [-1020, 620, 960, 680],
                                              'capturable_now': True}},
 'list_windows.send_to_back': {'action': 'send_to_back',
                               'window': {'minimized': False,
                                          'rect': [-1020, 620, 960, 680],
                                          'capturable_now': True}},
 'list_windows.park_offscreen': {'action': 'park_offscreen',
                                 'window': {'rect': [2624, 64, 960, 680],
                                            'parked_from': [-1020, 620],
                                            'warning': 'Windows throttles windows that are entirely off-screen '
                                                       '(0-6 fps was measured instead of the display rate). Prefer '
                                                       'send_to_back, which keeps full-ra...'}},
 'list_windows.unpark': {'action': 'unpark',
                         'window': {'minimized': False, 'rect': [-1020, 620, 960, 680], 'capturable_now': True}},
 'launch': {'launch_id': 'l_806f9c',
            'target': {'launch': 'l_806f9c'},
            'rect': [-1020, 620, 960, 680],
            'placement': 'other_monitor',
            'foreground_unchanged': True,
            'launched_window_has_focus': False,
            'browser': {'name': 'Google Chrome'}},
 'headless': {'launch_id': 'l_4e7a2b',
              'target': {'launch': 'l_4e7a2b'},
              'headless': True,
              'viewport': {'width': 960, 'height': 680, 'dpr': 1.0, 'mobile': False},
              'rect': [0, 0, 960, 680]},
 'manage': {'closed': [{'launch_id': 'l_806f9c',
                        'closed': True,
                        'windows_asked_to_close': 1,
                        'forced': False,
                        'profile_deleted': True}]},
 'manage.close': {'closed': [{'launch_id': 'l_806f9c',
                              'closed': True,
                              'windows_asked_to_close': 1,
                              'forced': False,
                              'profile_deleted': True}]},
 'manage.release': {'released': ['c_5fb33a45', 'c_88c9c124']},
 'manage.keep': {'capture_id': 'c_ad0de1f1', 'keep': True, 'expires_in_s': None},
 'status': {'features': {'capture': {'using': 'wgc'}, 'ffmpeg': {'available': True}},
            'tokens': {'formula': 'width x height / 750, after a side over 1568 px is scaled down'}},
 'screenshot': {'capture_id': 'c_ad0de1f1',
                'size': [960, 680],
                'tokens': 870,
                'image': {'size': [240, 170],
                          'tokens': 54,
                          'scale': 0.25,
                          'to_native': {'factor': [4.0, 4.0], 'offset': [0, 0]}}},
 'inspect_layout': {'capture_id': 'c_e65c8b60',
                    'region_count': 31,
                    'regions': [{'id': 9,
                                 'px': [24, 111, 520, 160],
                                 'source': 'cdp+image:block',
                                 'name': '#table'}],
                    'image': {'size': [800, 566], 'tokens': 603}},
 'inspect_layout.map': {'capture_id': 'c_e65c8b60',
                        'region_count': 31,
                        'regions': [{'id': 9,
                                     'px': [24, 111, 520, 160],
                                     'source': 'cdp+image:block',
                                     'name': '#table'}],
                        'image': {'size': [800, 566], 'tokens': 603}},
 'inspect_layout.elements': {'via': 'cdp',
                             'count': 2,
                             'elements': [{'i': 0,
                                           'px': [758, 40, 103, 38],
                                           'tag': 'button',
                                           'id': 'add',
                                           'text': 'Add packet'}]},
 'pins': {'pins': {'save': {'frame_px': [906.67, 62.96],
                            'screen': [-113.33, 682.96],
                            'in_monitor': [966.67, 682.96]}},
          'image': {'size': [640, 453], 'tokens': 386}},
 'pins.set': {'stored': ['save', 'table'],
              'pins': {'save': {'frame_px': [906.67, 62.96], 'window_uv': [0.944, 0.093]}},
              'note': 'held for this session only. Saving (action save, with a path) is never automatic: ask the '
                      "user first, and follow the project's and the user's rules..."},
 'pins.get': {'pins': {'save': {'frame_px': [906.67, 62.96],
                                'screen': [-113.33, 682.96],
                                'in_monitor': [966.67, 682.96]}},
              'image': {'size': [640, 453], 'tokens': 386}},
 'pins.grid': {'path': '3.3',
               'depth': 2,
               'cell': {'px': [853.33, 0, 106.67, 75.56],
                        'screen': [-166.67, 620, 106.67, 75.56],
                        'click': [-113.33, 657.78]},
               'levels_left': 5,
               'image': {'size': [428, 304], 'tokens': 173}},
 'pins.scope': {'action': 'scope',
                'scope': 'table',
                'frame_px': [24, 111, 520, 160],
                'effect': 'live captures of this window (screenshot, inspect_layout, the grid, sequences) now show '
                          'this region unless they name another; fractions are fractio...'},
 'pins.remove': {'removed': ['save'], 'scope': None},
 'pins.save': {'saved': '.../layout.json'},
 'pins.load': {'loaded': '.../layout.json',
               'note': 'pins are positions relative to the window, mapped by their anchor mode if its size '
                       'differs; check them with action get, picture true'},
 'inspect_zoom': {'capture_id': 'c_ad0de1f1',
                  'zoom': {'factor': 12},
                  'distinct_colours': 24,
                  'image': {'size': [370, 376], 'tokens': 185},
                  'to_native': {'factor': [0.083, 0.083], 'offset': [870, 34], 'at': [34, 16]}},
 'inspect_colour': {'contrast': {'ratio': 13.0,
                                 'wcag': {'aa_normal': True,
                                          'aa_large': True,
                                          'aaa_normal': True,
                                          'aaa_large': True,
                                          'ui_component': True},
                                 'text': {'hex': '#1d2433'},
                                 'background': {'hex': '#e8ebf1'},
                                 'verify': 'text and background were picked from the pixels (most common colour = '
                                           'background): on a busy crop they may be the wrong pair. Check text and '
                                           'backgr...'}},
 'inspect_geometry': {'summary': {'boxes': 3,
                                  'alignment_near_misses': 0,
                                  'size_near_misses': 0,
                                  'uneven_spacing': 0},
                      'found': {'source': 'pixels',
                                'verify': 'boxes are whatever differs from the background colour: touching parts '
                                          'merge and faint ones drop out. Look at picture: true, or pass "boxes" '
                                          'yoursel...'},
                      'boxes': [{'i': 0, 'x': 10, 'y': 10, 'w': 56, 'h': 40, 'right': 66, 'bottom': 50}]},
 'inspect_geometry.boxes': {'summary': {'boxes': 3,
                                        'alignment_near_misses': 0,
                                        'size_near_misses': 0,
                                        'uneven_spacing': 0},
                            'found': {'source': 'pixels',
                                      'verify': 'boxes are whatever differs from the background colour: touching '
                                                'parts merge and faint ones drop out. Look at picture: true, or '
                                                'pass "boxes" yoursel...'},
                            'boxes': [{'i': 0, 'x': 10, 'y': 10, 'w': 56, 'h': 40, 'right': 66, 'bottom': 50}]},
 'inspect_geometry.seams': {'seam_count': 4,
                            'seams': [{'orientation': 'horizontal',
                                       'box': [0, 39, 520, 1],
                                       'length': 520,
                                       'width': 1,
                                       'contrast': 15,
                                       'polarity': 'dark',
                                       'colour': '#d9dde5',
                                       'beside': '#f4f5f8',
                                       'delta_e': 5.7,
                                       'drift_px': 0.0}],
                            'verify': 'seams are found from pixel contrast: a thin drawn line (a border, a rule) '
                                      'is reported as one, and a low-contrast gap is missed. Look at picture: '
                                      'tr...'},
 'inspect_geometry.flicker': {'verdict': 'stable',
                              'frames': 2,
                              'flicker_share': 0.0,
                              'changed_share': 0.0,
                              'frames_presented_new': 1},
 'inspect_views': {'numbers': {'value': {'lightness_min': 14.2,
                                         'lightness_max': 100.0,
                                         'lightness_mean': 96.8,
                                         'lightness_median': 100.0,
                                         'share_dark_mid_light': [0.009, 0.007, 0.984],
                                         'range': 85.8}},
                   'image': {'size': [528, 479], 'tokens': 337}},
 'inspect_views.views': {'numbers': {'value': {'lightness_min': 14.2,
                                               'lightness_max': 100.0,
                                               'lightness_mean': 96.8,
                                               'lightness_median': 100.0,
                                               'share_dark_mid_light': [0.009, 0.007, 0.984],
                                               'range': 85.8}},
                         'image': {'size': [528, 479], 'tokens': 337}},
 'inspect_views.scales': {'scales': [{'scale': '0.25x',
                                      'size': [130, 40],
                                      'tokens': 6,
                                      'ssim_against_full': 0.836}],
                          'image': {'size': [528, 282], 'tokens': 198}},
 'inspect_views.backgrounds': {'alpha': {'transparent_share': 0.506,
                                         'opaque_share': 0.445,
                                         'partial_share': 0.05,
                                         'mean_colour_of_partial_pixels': '#142e63',
                                         'mean_colour_of_opaque_pixels': '#2f6fed',
                                         'partial_vs_opaque_lightness': -29.6},
                               'image': {'size': [208, 87], 'tokens': 24}},
 'inspect_views.items': {'items': [{'label': 'table',
                                    'capture_id': 'c_ad0de1f1',
                                    'source_size': [520, 160],
                                    'tokens_alone': 110,
                                    'at': [4, 19],
                                    'shown_size': [520, 160],
                                    'scale': 1.0,
                                    'to_native': {'factor': [1.0, 1.0], 'offset': [24, 111], 'at': [4, 19]}}],
                         'scale': 1.0,
                         'image': {'size': [650, 183], 'tokens': 158}},
 'compare_screenshots': {'mode': 'before_after',
                         'difference': {'identical': True, 'ssim': 1.0, 'changed_share': 0.0}},
 'compare_screenshots.before_after': {'difference': {'identical': True, 'ssim': 1.0, 'changed_share': 0.0},
                                      'images': [{'what': 'size of the difference on a dim copy of a: blue small, '
                                                          'red = 0 of 255; white boxes are the changed regions',
                                                  'path': '.../compare_41836362013_heatmap.png',
                                                  'size': [960, 680],
                                                  'tokens': 870}]},
 'compare_screenshots.reference': {'alignment': {'method': 'phase correlation',
                                                 'shift_px': [0, 0],
                                                 'reference_scale': 1.0},
                                   'difference': {'ssim': 1.0, 'changed_share': 0.0},
                                   'images': [{'what': 'b at 50% opacity over a, after alignment',
                                               'path': '.../compare_41836508015_overlay.png',
                                               'size': [960, 680],
                                               'tokens': 870}]},
 'screenshot_sequence': {'sequence_id': 'c_74066dff',
                         'first_shot': {'label': 'list', 'evidence': 'not_waited'},
                         'region': {'anchor': 'viewport'},
                         'next': 'change the app with your own tools, then action "shot" (sequence_id, label); '
                                 'action "end" when done. Take a shot only after this call has returned,...'},
 'screenshot_sequence.start': {'sequence_id': 'c_74066dff',
                               'first_shot': {'label': 'list', 'evidence': 'not_waited'},
                               'region': {'anchor': 'viewport'},
                               'next': 'change the app with your own tools, then action "shot" (sequence_id, '
                                       'label); action "end" when done. Take a shot only after this call has '
                                       'returned,...'},
 'screenshot_sequence.shot': {'label': 'detail',
                              'presented': True,
                              'evidence': 'changed',
                              'wait_ms': 81.9,
                              'size': [960, 649],
                              'tokens': 830,
                              'use': {'capture_id': 'c_74066dff', 'shot': 'detail'},
                              'shots_so_far': 2},
 'screenshot_sequence.end': {'shots_taken': 2,
                             'all_presented': True,
                             'shots': [{'label': 'list', 'evidence': 'not_waited'}],
                             'sheet': {'size': [968, 1340], 'tokens': 1729}},
 'screenshot_batch': {'capture_id': 'c_e3776e9d',
                      'shots_taken': 4,
                      'all_presented': True,
                      'identical_shots': [],
                      'shots': [{'label': 'list', 'evidence': 'changed', 'wait_ms': 82.2}],
                      'sheet': {'size': [1028, 728], 'tokens': 997}},
 'screenshot_batch.steps': {'capture_id': 'c_b8368fc1',
                            'shots_taken': 4,
                            'all_presented': True,
                            'identical_shots': [],
                            'shots': [{'label': 'list', 'evidence': 'confirmed_unchanged', 'wait_ms': 81.6}],
                            'sheet': {'size': [1028, 728], 'tokens': 997}},
 'screenshot_batch.camera': {'shots_taken': 4,
                             'framing': {'fov_deg': 35.0, 'distance': 6.336},
                             'shots': [{'label': 'turn_000', 'evidence': 'changed'}],
                             'sheet': {'size': [612, 342], 'tokens': 279}},
 'screenshot_batch.timed': {'capture_id': 'c_c897dc17',
                            'video_capture_id': 'c_c897dc17',
                            'start': {'source': "returned by the start hook (the app's own clock reading)",
                                      'uncertainty_ms': 0.0},
                            'recorded': {'fps_active': 64.1},
                            'max_abs_frame_minus_asked_ms': 6.39,
                            'shots': [{'label': 't_0.1s'}],
                            'sheet': {'tokens': 1998}},
 'record_video': {'capture_id': 'c_dc0f4feb',
                  'frames': 29,
                  'duration_s': 0.992,
                  'size': [960, 680],
                  'marks': {},
                  'expires_in_s': 600.0,
                  'capture_health': {'fps_active': 37.14, 'idle_share': 0.294}},
 'recording': {'recording_id': 'r_1', 'fps': 60.0, 'display_refresh_hz': 60, 'backend': 'wgc'},
 'recording.start': {'recording_id': 'r_1', 'fps': 60.0, 'display_refresh_hz': 60, 'backend': 'wgc'},
 'recording.stop': {'capture_id': 'c_dc0f4feb',
                    'frames': 69,
                    'duration_s': 1.167,
                    'size': [960, 680],
                    'marks': {},
                    'expires_in_s': 600.0,
                    'capture_health': {'fps_active': 63.81, 'idle_share': 0.1}},
 'recording.buffer_start': {'buffer_id': 'b_1', 'fps': 60.0, 'seconds': 10.0},
 'recording.buffer_save': {'capture_id': 'c_dc0f4feb',
                           'frames': 74,
                           'duration_s': 1.146,
                           'size': [960, 680],
                           'marks': {},
                           'expires_in_s': 600.0,
                           'capture_health': {'fps_active': 63.71, 'idle_share': 0.0}},
 'recording.mark': {'mark': 'open', 'wall': '2026-01-15T13:44:09.133+00:00'},
 'recording.key': {'mark': 'jump',
                   'wall': '2026-01-15T13:44:09.135+00:00',
                   'key': 'space',
                   'note': "posted to the window's message queue; check the recording to confirm the app reacted"},
 'recording.click': {'mark': 'press',
                     'wall': '2026-01-15T13:44:10.132+00:00',
                     'click': {'page_px': [480.0, 340.0], 'page_css': [480.0, 340.0], 'button': 'left'},
                     'note': 'dispatched to the page; check the recording to confirm it reacted'},
 'import_video': {'capture_id': 'c_dc0f4feb',
                  'frames': 300,
                  'duration_s': 4.983,
                  'size': [640, 480],
                  'source': {'kind': 'file'}},
 'video_frame': {'size': [1456, 431],
                 'tokens': 836,
                 'scale': 1.0,
                 'frames': [{'label': 'moving',
                             'frame': 25,
                             'frame_video_ms': 991.7,
                             'at': [488, 19],
                             'shown_size': [480, 408],
                             'to_native': {'factor': [1.0, 1.0], 'offset': [480, 272], 'at': [488, 19]}}],
                 'region': {'px': [480, 272, 480, 408], 'share_of_frame': 0.3}},
 'analyze_video': {'windows': [{'verdict': 'found',
                                'reason': 'motion at f1 (616.7 ms, +121.6 ms from the keyframe, lasting 1370.9 ms '
                                          '/ 88 frames)',
                                'event': {'kind': 'motion',
                                          'onset_video_ms': 616.7,
                                          'offset_from_keyframe_ms': 121.6,
                                          'onset_uncertainty_ms': 16.7,
                                          'duration_ms': 1370.9},
                                'filmstrip': {'path': '.../strip_1_open_841855648.png'}}]},
 'analyze_video.windows': {'windows': [{'verdict': 'found',
                                        'reason': 'motion at f1 (616.7 ms, +121.6 ms from the keyframe, lasting '
                                                  '1370.9 ms / 88 frames)',
                                        'event': {'kind': 'motion',
                                                  'onset_video_ms': 616.7,
                                                  'offset_from_keyframe_ms': 121.6,
                                                  'onset_uncertainty_ms': 16.7,
                                                  'duration_ms': 1370.9},
                                        'filmstrip': {'path': '.../strip_1_open_841856479.png'}}]},
 'analyze_video.order': {'result': 'pass',
                         'gap_ms': 62.5,
                         'gap_uncertainty_ms': 33.4,
                         'marginal': False,
                         'statement': 'A at f1 (616.7 ms), B at f5 (679.2 ms): B is +62.5 ms (+4 frames) after A; '
                                      'required 0 to 500 ms: PASS'},
 'compare_videos': {'windows': [{'difference': {'verdicts': ['found', 'found'],
                                                'onset_ms': [121.6, 133.9],
                                                'onset_shift_ms': 12.3,
                                                'shift_uncertainty_ms': 33.4,
                                                'summary': 'in B the event starts +12.3 ms relative to A (±33.4 '
                                                           'ms); within timing uncertainty'}}]},
 'track_motion': {'verdict': 'tracked',
                  'track': {'displacement_px': [-144.0, 0.01]},
                  'motion': {'max_speed_px_s': 3487.3},
                  'spring': {'natural_frequency_hz': 2.2,
                             'damping_ratio': 0.25,
                             'regime': 'under-damped',
                             'overshoots': 3,
                             'settle_time_ms': 1337.5,
                             'fit_quality': 'good'}},
 'motion_image': {'verdict': 'ok',
                  'kind': 'kymograph',
                  'size': [542, 308],
                  'tokens': 222,
                  'ms_per_row': 5.205,
                  'how_to_read': 'each row is one moment, top = start of the window. A thing moving along the line '
                                 'draws a slanted streak (steeper = slower), a still thing a vertica...'},
 'motion_image.kymograph': {'verdict': 'ok',
                            'kind': 'kymograph',
                            'size': [542, 308],
                            'tokens': 222,
                            'ms_per_row': 5.205,
                            'how_to_read': 'each row is one moment, top = start of the window. A thing moving '
                                           'along the line draws a slanted streak (steeper = slower), a still '
                                           'thing a vertica...'},
 'motion_image.onion': {'verdict': 'ok',
                        'kind': 'onion',
                        'size': [465, 560],
                        'tokens': 347,
                        'frames': [1, 7, 13, 19, 25, 31]},
 'feed': {'capture_id': 'c_f3ed0a11',
          'kind': 'values',
          'state': 'open',
          'transport': {'type': 'endpoint'},
          'clock': {'mode': 'sender', 'method': 'none'},
          'limits': {'rate': 2000},
          'endpoint': {'host': '127.0.0.1'}},
 'feed.open': {'capture_id': 'c_f3ed0a11',
               'kind': 'values',
               'state': 'open',
               'transport': {'type': 'endpoint'},
               'clock': {'mode': 'sender', 'method': 'none'},
               'limits': {'rate': 2000},
               'endpoint': {'host': '127.0.0.1'}},
 'feed.status': {'capture_id': 'c_f3ed0a11',
                 'kind': 'values',
                 'state': 'closed',
                 'samples': 720,
                 'clock': {'mode': 'sender', 'method': 'epoch', 'error_ms': 0.15}},
 'feed.sample': {'of': 720,
                 'samples': [{'wall': '2026-01-15T13:44:10.730+00:00',
                              't_ms': 5975.0,
                              'sender_t': 1796841850.73,
                              'x': 252.123}]},
 'feed.close': {'capture_id': 'c_f3ed0a11',
                'state': 'closed',
                'samples': 720,
                'closed': {'reason': 'file read whole'}},
 'compare_feeds': {'type': 'series',
                   'summary': {'lag_ms': 40.0,
                               'lag_correlation': 1.0,
                               'rms': 13.753,
                               'lag_within_clock_error': False},
                   'clock_mapping_error_ms': {'combined': 0.212},
                   'worst': [{'t_ms': 5683.4}]},
 'feeds.protocol': {'kind': 'events',
                    'state': 'open',
                    'transport': {'type': 'endpoint'},
                    'clock': {'mode': 'arrival'},
                    'endpoint': {'host': '127.0.0.1'}}}
# --- /RESULTS ---


# ------------------------------------------------------------------ reading the topics

GROUPS = (("Subjects", lambda n: n in ("target", "image", "out", "keyframes", "hooks", "coordinates", "security",
                                       "troubleshooting", "headless", "remote") or n.startswith(("feeds.", "remote."))),
          ("Workflows", lambda n: n.startswith("workflows.")))


def tool_of(name: str) -> str:
    """The tool a topic documents ("" for a subject or a workflow)."""
    head = name.split(".")[0]
    return "" if head == "workflows" or any(pick(name) for _, pick in GROUPS) else head


def tools() -> list[str]:
    """The tools that have a topic, in the order they are documented."""
    return [n for n in TOPICS if "." not in n and tool_of(n)]


def children(name: str) -> list[str]:
    return [n for n in TOPICS if n.startswith(name + ".")]


def example_calls(name: str) -> list[tuple[str, dict]]:
    """Every call a topic shows: [(tool, arguments)]."""
    t = TOPICS[name]
    calls = [(tool, args) for tool, args, _ in t["steps"]]
    ex = t["example"]
    if ex is not None:
        calls.append(ex if isinstance(ex, tuple) else (tool_of(name), ex))
    return calls


def _call(tool: str, args: dict) -> str:
    return f"{tool} {json.dumps(args, ensure_ascii=False)}"


def index() -> str:
    """help(): every topic with one line."""
    out = ["visual_inspection help. Call help(topic) with one of the names below.", "", "Tools (indented: actions)"]
    for name in tools():
        out.append(f"  {name}: {TOPICS[name]['summary']}")
        out += [f"    {c}: {TOPICS[c]['summary']}" for c in children(name)]
    for title, pick in GROUPS[::-1]:
        out += ["", title] + [f"  {n}: {t['summary']}" for n, t in TOPICS.items() if pick(n)]
    return "\n".join(out)


def find(topic: str) -> tuple[str, list[str]]:
    """(the topic's name, []) or ("", the closest names) for what a caller typed."""
    q = re.sub(r"[\s/:>]+", ".", str(topic or "").strip().strip("\"'`").lower()).strip(".")
    q = re.sub(r"\(.*$", "", q)                          # recording(action="start") -> recording
    if q in TOPICS:
        return q, []
    ends = [n for n in TOPICS if n.endswith("." + q)]
    if len(ends) == 1:                                    # "coarse_to_fine", "buffer_save"
        return ends[0], []
    near = ends + [n for n in TOPICS if q and (q in n or n in q) and n not in ends]
    near += [n for n in difflib.get_close_matches(q, list(TOPICS), n=5, cutoff=0.5) if n not in near]
    last = q.split(".")[-1]
    like = difflib.get_close_matches(last, [m.split(".")[-1] for m in TOPICS], n=3, cutoff=0.7)
    near += [n for n in TOPICS if n.split(".")[-1] in like and n not in near]
    return "", near[:6]


def render(topic: str = "") -> str:
    """The text help(topic) returns."""
    if not str(topic or "").strip():
        return index()
    name, near = find(topic)
    if not name:
        return (f"No help topic {str(topic)[:60]!r}. "
                + ("Closest: " + ", ".join(near) + ". " if near else "")
                + "help() lists every topic.")
    t = TOPICS[name]
    out = [f"{name}: {t['summary']}"]
    if t["about"]:
        out += ["", t["about"]]
    if t.get("verbatim"):
        out += ["", t["verbatim"]]
    kids = children(name)
    if t["options"]:
        out += ["", "Options" + (" (shared; each action lists its own below)" if kids else "")]
        out += [f"  {o}: {text}" for o, text in t["options"]]
    if kids:
        out += ["", "Actions and the options that go with each (help(\"<name>\") for the details)"]
        for c in kids:
            names = ", ".join(o for o, _ in TOPICS[c]["options"] if o not in ("action", "find", "mode"))
            out.append(f"  {c} ({names}): {TOPICS[c]['summary']}")
    if t["steps"]:
        out += ["", "Steps"]
        out += [f"  {i}. {_call(tool, args)}" + (f"\n       ({note})" if note else "")
                for i, (tool, args, note) in enumerate(t["steps"], 1)]
    if t["example"] is not None:
        tool, args = example_calls(name)[-1]
        out += ["", "Example", "  " + _call(tool, args)]
    if name in RESULTS:
        out.append("  -> " + json.dumps(RESULTS[name], ensure_ascii=False) + "   (excerpt)")
    if t["mistakes"]:
        out += ["", "Common mistakes"] + [f"  - {m}" for m in t["mistakes"]]
    if t["related"]:
        out += ["", "Related: " + ", ".join(t["related"])]
    return "\n".join(out)


# ------------------------------------------------------------------ the README

TABLE_START, TABLE_END = "<!-- tools: generated from helpdocs.py -->", "<!-- /tools -->"


def readme_table() -> str:
    """The README's tool table: one row a tool, its summary."""
    rows = ["| Tool | What it does |", "|---|---|"] + [f"| `{n}` | {TOPICS[n]['summary']} |" for n in tools()]
    return "\n".join(rows)


def readme_calls(text: str) -> list[tuple[str, dict]]:
    """The calls written in a README's Examples section: lines of ```text blocks, `tool  {json}`, where
    the JSON may run over several lines."""
    m = re.search(r"^## Examples\n(.*?)(?=^## )", text, re.S | re.M)
    calls = []
    for block in re.findall(r"```text\n(.*?)```", m.group(1) if m else "", re.S):
        tool, buf = "", ""
        for line in block.splitlines():
            if not buf:
                tool, _, buf = line.strip().partition(" ")
            else:
                buf += " " + line.strip()
            try:
                args = json.loads(buf)
            except ValueError:
                continue
            calls.append((tool, args))
            buf = ""
        if buf.strip():
            raise ValueError(f"an example in the README is not `tool {{json}}`: {tool} {buf[:80]}")
    return calls


def check_readme(text: str) -> list[str]:
    """What in a README no longer agrees with this module ([] when all is well):
    the tool table must be the generated one, every call in its Examples must be a call some topic
    shows, and every step of every workflow must be in its Examples."""
    text = text.replace("\r\n", "\n")
    problems = []
    m = re.search(re.escape(TABLE_START) + r"\n(.*?)\n" + re.escape(TABLE_END), text, re.S)
    if not m:
        problems.append(f"no tool table between {TABLE_START} and {TABLE_END}")
    elif m.group(1).strip() != readme_table():
        problems.append("the tool table differs from helpdocs.readme_table()")
    known = [c for n in TOPICS for c in example_calls(n)]
    try:
        written = readme_calls(text)
    except ValueError as e:
        return problems + [str(e)]
    for call in written:
        if call not in known:
            problems.append("an example is not in helpdocs: " + _call(*call)[:140])
    for n, t in TOPICS.items():
        for tool, args, _ in t["steps"]:
            if (tool, args) not in written:
                problems.append(f"a step of {n} is not in the README: " + _call(tool, args)[:140])
    return problems


def main(argv: list[str] | None = None) -> int:
    import sys
    from pathlib import Path
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(index())
        return 0
    if args[0] == "--table":
        print(readme_table())
        return 0
    problems = check_readme(Path(args[0]).read_text(encoding="utf-8"))
    print("\n".join(problems) if problems else f"{args[0]} agrees with helpdocs")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
