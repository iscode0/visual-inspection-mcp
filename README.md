# visual-inspection-mcp

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Platform: Windows](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-lightgrey.svg)
![MCP server](https://img.shields.io/badge/MCP-server-green.svg)

**An MCP server that gives AI coding agents eyes on your app: screenshots, screen recording, and measured visual checks of any application window.** It works with Claude Code, Cursor, and any other MCP client, and runs entirely on your machine.

An agent that changes a user interface usually can't see the result. With this server it can take a screenshot of one window, measure colours, sizes, gaps and alignment in it, record the window, and find out when something happened in the recording and how it moved. There is no AI model inside: results are measurements, plus small pictures the agent reads itself. Everything runs on your computer and nothing is uploaded.

("Visual inspection" here means an agent looking at app windows. It has nothing to do with factory defect detection.)

![A window with its regions numbered](docs/images/layout-overview.png)

## What it does

- **Screenshots of one window**, stored at native resolution. The agent gets a small overview first and cuts closer looks from the same stored capture, so every crop shows the same moment.
- **Measurements of a screenshot:** a numbered layout map, an eyedropper and palette, WCAG text contrast, box positions and gaps, thin seams, flicker, a pixel-for-pixel zoom, colour-blind and greyscale views, and a comparison of two screenshots or of a screenshot with a mockup.
- **Sequences:** one screenshot after each change to the app, returned as a labelled contact sheet.
- **Video of one window**, with frame times from the compositor. `analyze_video` answers when something appeared, flashed, moved or froze. `track_motion` follows a region and fits a spring to it (overshoot, settle time, damping). `motion_image` draws a kymograph or an onion skin.
- **Polite launching:** `launch` opens a URL, a file or a program on a monitor you aren't using, without taking the focus, and `manage` closes it again.
- **Places you can name:** pins, regions and a 3×3 drill-down grid, each convertible to screen coordinates for a clicking tool.
- **Feeds:** your app's own data (events, values such as a camera position, rendered frames, audio) streamed in from a file, FFmpeg, or a local endpoint, on the same clock as the recordings. `compare_feeds` shows where two streams disagree, by how much and when, for example a camera position the engine reports against where the object moved on screen.

## Use cases

- **UI and front-end work:** check alignment, spacing, colour and contrast after a change, or compare a page with its mockup.
- **Animation and game feel:** measure timing, overshoot, stutter and hitches frame by frame.
- **Visual regression checks:** compare before and after screenshots or recordings of the same window.
- **3D and art assets:** contact sheets of several views, zooms on seams and z-fighting, and lighting-safe colour checks.
- **Internals against the screen:** an app's or engine's own state (events, positions, physics values) lined up with what was actually drawn, to find lag, judder or logs that say all is well while the screen says otherwise.
- **Computer use:** numbered layout maps, pins and a drill-down grid that convert to screen coordinates for clicking.

## Requirements

- **Windows 10 (version 1903 or later) or Windows 11.** See [Platform support](#platform-support).
- **Python 3.11 or later.** Tested on 3.11, 3.12 and 3.13.
- **An MCP client** that runs stdio servers.

## Install

Clone the repository, then install it into a virtual environment:

```powershell
git clone https://github.com/iscode0/visual-inspection-mcp.git
cd visual-inspection-mcp
python -m venv .venv
.venv\Scripts\python.exe -m pip install ".[recommended]"
```

**`.[recommended]` is the intended install:** the core plus the recommended packages below. Add FFmpeg and a Chromium-family browser (see [System dependencies](#system-dependencies)) for the full feature set. `pip install .` gives a minimal core that falls back where it has to. (`.[all]` is another name for `.[recommended]`.)

### Core packages

Installed every time: `numpy`, `opencv-python`, and `mcp` (the MCP Python SDK).

### Recommended Python packages

Installed by `.[recommended]`. Each one still has a fallback if you leave it out:

| Extra | Package | Used for | Without it |
|---|---|---|---|
| `capture` | `windows-capture` | Windows Graphics Capture: one window, even when covered, with the compositor's frame times | Capture falls back to FFmpeg `gdigrab`, which grabs the screen where the window is. Whatever covers the window is in the picture, and frames are stamped on arrival |
| `uia` | `comtypes` | UI Automation: names and positions of controls in desktop apps | Aim by region, pin, grid cell or pixels |
| `wmi` | `pywin32` | Starting programs through WMI, so a launched window can't take the focus. The MCP SDK already installs `pywin32` on Windows, so this extra only states the need | A launched window may hold the focus for a moment before it is handed back |

Install one with `pip install ".[capture]"`, or several with `".[capture,uia]"`.

### System dependencies

Both are recommended. They are separate programs: pip does not install them, and this project does not bundle them.

| Program | Used for | Without it |
|---|---|---|
| **FFmpeg and ffprobe**, 5.1 or later, on `PATH` (for example `winget install Gyan.FFmpeg`) | Recording, importing and reading video | Screenshots and image files still work |
| **A Chromium-family browser:** Chrome, Chromium, Brave, Vivaldi or Edge | `launch` with a `url` or `file`, page elements, `js` hooks | `launch(exe=...)` and windows that are already open still work |

FFmpeg builds that include `libx264` are GPL. The server only runs FFmpeg as a separate program. A build without `libx264` records lossless FFV1, which makes larger files.

Each recommended piece is looked for when a tool needs it. A missing one gives an error that names it and says how to install it, and `status` lists every piece under `features`.

## Register it with an MCP client

Read [Security and trust](#security-and-trust) first.

The install puts a `visual-inspection-mcp` program in the environment's `Scripts` folder. `python -m visual_inspection_mcp` starts the same server.

**Claude Code:**

```powershell
claude mcp add visual_inspection -- C:\path\to\.venv\Scripts\visual-inspection-mcp.exe
```

Add `--scope user` to make it available in every project, and `--env NAME=value` before the `--` for each setting from [Configuration](#configuration).

**Any other client** that takes a JSON configuration:

```json
{
  "mcpServers": {
    "visual_inspection": {
      "command": "C:\\path\\to\\.venv\\Scripts\\python.exe",
      "args": ["-m", "visual_inspection_mcp"],
      "env": { "VISUAL_INSPECTION_BROWSER": "chrome" }
    }
  }
}
```

The `env` block is optional. File paths a client passes must be inside the folder the server is started in, unless you allow more (see [Configuration](#configuration)).

## Tools

<!-- tools: generated from helpdocs.py -->
| Tool | What it does |
|---|---|
| `list_windows` | Lists the windows that can be captured. Can restore one or send it behind the others without activating it |
| `launch` | Opens a URL, a file or a program in a window, out of the way and without taking the focus |
| `manage` | Closes what `launch` opened, deletes stored captures, or keeps them longer |
| `status` | What is running and stored, which recommended pieces are installed, the settings in force, recent errors, and the redacted log export |
| `screenshot` | Captures a window, opens an image file or takes a video frame, whole or cropped |
| `inspect_layout` | Splits a window into numbered regions, or lists page elements and desktop controls with their boxes |
| `pins` | Named pins and regions, a working scope, the 3×3 grid, and screen coordinates |
| `inspect_zoom` | Enlarges a small crop pixel for pixel, with a pixel grid and rulers |
| `inspect_colour` | Eyedropper, dominant palette, distance to an intended palette, WCAG text contrast |
| `inspect_geometry` | Positions, sizes, gaps and alignment of boxes, thin seams, and flicker |
| `inspect_views` | Greyscale, colour-blind, mirrored, blurred and small-size views, or several captures on one sheet |
| `compare_screenshots` | What changed between two screenshots, or how a capture differs from a mockup |
| `screenshot_sequence` | A screenshot after each change you make, ending in a contact sheet |
| `screenshot_batch` | A series of screenshots in one call, when each change can be written as a hook |
| `record_video` | Records one window for a fixed time |
| `recording` | Start and stop a recording yourself, keep a rolling replay buffer, set marks, post keys |
| `import_video` | Opens an existing video file as a capture |
| `video_frame` | Shows one frame of a video, or one live frame, to check the aim |
| `analyze_video` | When something appeared, flashed, changed, moved or froze, and for how long. Can assert an order |
| `compare_videos` | The same timing questions on two recordings, before and after a change |
| `track_motion` | Follows a region through a recording: path, speed, spring fit, step evenness, wobble |
| `motion_image` | A kymograph or an onion skin of a recording |
| `feed` | Brings outside data in as a feed: an app's events or values, or frames and audio, on the tool's own clock |
| `compare_feeds` | Lines two streams up on the shared clock and reports how they differ over time: bias, lag, rms, worst moments |
| `help` | Explains a tool, one of its actions or a workflow: options, defaults, a worked example and common mistakes |
<!-- /tools -->

The descriptions the server sends to the client hold every argument. `help` adds the detail on request: which options go with which action, good values, a worked example and common mistakes. `help()` lists the topics, and `help("pins.grid")` returns one. Three conventions run through all of them:

- **A target** names a window: `{"launch": id}`, `{"handle": n}`, `{"title": "..."}` or `{"process": "..."}`.
- **An image reference** names what to look at, and optionally a crop of it: `{"target": ...}` for a live frame, `{"path": "file.png"}`, or `{"capture_id": id}` for something stored.
- **`out`** bounds the pictures a call returns: `{"scale", "max_side", "picture", "budget": {"max_tokens", "max_images"}}`.

Every stored capture has a `capture_id`. It is deleted 10 minutes after its last use unless you keep it.

## Examples

Each line below is a tool name and its arguments. They were run as written against a small demo page; the ids are examples. `help("workflows.coarse_to_fine")` and the other workflow topics return the same steps.

### Coarse to fine

Take a cheap overview, then look closer without capturing again.

```text
launch          {"file": "C:/work/demo/index.html", "size": [960, 680]}
screenshot      {"image": {"target": {"launch": "l_806f9c"}}, "out": {"scale": 0.25}}
screenshot      {"image": {"capture_id": "c_ad0de1f1", "region": [24, 111, 520, 160]}}
inspect_zoom    {"image": {"capture_id": "c_ad0de1f1", "region": [870, 34, 28, 30]}, "factor": 12}
inspect_colour  {"image": {"capture_id": "c_ad0de1f1", "region": [201, 111, 185, 39]}, "contrast": true}
```

The first `screenshot` stores the window at native size and returns a quarter-size picture that costs about 54 tokens. Regions are native pixels of the stored image, `[x, y, w, h]`. `inspect_zoom` shows single pixels:

![A 28 by 30 pixel crop enlarged twelve times](docs/images/zoom.png)

`inspect_layout` saves working out coordinates. It numbers the regions it finds (the picture at the top of this page), and a number then stands for its region:

```text
inspect_layout  {"image": {"target": {"launch": "l_806f9c"}}}
screenshot      {"image": {"capture_id": "c_e65c8b60", "region_id": 9}}
```

### A sequence you drive

Change the app with your own tools between shots. Each shot waits until the window shows something new and holds still.

```text
screenshot_sequence  {"action": "start", "target": {"launch": "l_806f9c"}, "first_shot": "list"}
screenshot_sequence  {"action": "shot", "sequence_id": "c_74066dff", "label": "detail"}
screenshot_sequence  {"action": "shot", "sequence_id": "c_74066dff", "label": "error"}
screenshot_sequence  {"action": "end", "sequence_id": "c_74066dff"}
inspect_colour       {"image": {"capture_id": "c_74066dff", "shot": "error"}, "palette": 4}
```

Call the shots one after another, never in parallel. When every change can be written as a hook, `screenshot_batch` takes the whole series in one call:

```text
screenshot_batch  {"target": {"launch": "l_806f9c"},
                   "hook": {"type": "js", "expression": "show({state})"},
                   "steps": [{"label": "list", "state": "list"}, {"label": "detail", "state": "detail"},
                             {"label": "empty", "state": "empty"}, {"label": "error", "state": "error"}],
                   "out": {"budget": {"max_tokens": 1000}}}
```

![Four states of a page on one labelled sheet](docs/images/contact-sheet.png)

`{state}` is replaced by that field of each step. In a `js` hook the value is written as JSON, so a string arrives quoted. In `shell` and `http` hooks it is inserted as it is. Those two kinds are off by default (see [Security and trust](#security-and-trust)).

`screenshot_batch` has two helpers for special cases:

- **`camera`** writes the steps for a browser page that shows a 3D object and offers `window.__capture.setCamera(pose)` and `window.__capture.getBounds()`. `views` is `"standard"` (front, back, left, right, top, three-quarter), a list of names, or `{"turntable": N}`. Every view is framed at the same scale.
- **`timed`** records the window and pulls the frames nearest the times in `at_s` (seconds after the optional `start` hook). The pictures are video frames, so use the other ways for exact colour.

### Record a window and analyse it

```text
recording      {"action": "start", "target": {"launch": "l_806f9c"}}
recording      {"action": "mark", "id": "r_1", "name": "open"}
recording      {"action": "stop", "id": "r_1"}
video_frame    {"capture_id": "c_dc0f4feb", "keyframe": {"video_s": 2.5}, "region": [0.67, 0.65, 0.18, 0.09]}
analyze_video  {"capture_id": "c_dc0f4feb",
                "windows": [{"id": "open", "question": "when does the drawer start to move?",
                             "expected": {"type": "motion", "pick": "first"},
                             "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1500,
                             "region": [0.5, 0.1, 0.5, 0.85]}]}
track_motion   {"capture_id": "c_dc0f4feb",
                "window": {"keyframe": {"mark": "open"}, "pre_ms": 0, "post_ms": 1800,
                           "region": [0.67, 0.65, 0.18, 0.09], "reference": {"video_s": 2.5}}}
motion_image   {"capture_id": "c_dc0f4feb",
                "spec": {"kind": "kymograph", "line": [0.5, 0.3, 1.0, 0.3],
                         "keyframe": {"mark": "open"}, "pre_ms": 200, "post_ms": 1600}}
```

Set the mark just before you trigger the thing you want to time, and stop the recording once it has finished. `record_video` does the same for a fixed `duration_s` in one call. In the video tools a region is given as fractions of the frame.

The demo page opens a drawer on a spring of 2.2 Hz with a damping ratio of 0.25. This is part of what `track_motion` returned:

```json
{
  "verdict": "tracked",
  "spring": {
    "natural_frequency_hz": 2.2,
    "damping_ratio": 0.25,
    "regime": "under-damped",
    "overshoots": 3,
    "settle_time_ms": 1341.7,
    "residual_rms_px": 0.043,
    "fit_quality": "good"
  }
}
```

![The drawer's position over time, with the fitted spring](docs/images/spring-plot.png)

The kymograph samples one line of the window on every frame and stacks the rows, with time running down. The drawer's striped panel slides in from the right and swings before it settles:

![A kymograph of the drawer opening](docs/images/kymograph.png)

### Pins and the 3×3 grid

When nothing in the app's structure names a place, find it by dividing the window into ninths, then a ninth into ninths.

```text
pins        {"action": "grid", "target": {"launch": "l_806f9c"}, "image": {"capture_id": "c_ad0de1f1"}}
pins        {"action": "grid", "target": {"launch": "l_806f9c"}, "image": {"capture_id": "c_ad0de1f1"}, "cell": "3.3"}
pins        {"action": "set", "target": {"launch": "l_806f9c"}, "image": {"capture_id": "c_ad0de1f1"},
             "pins": {"save": "3.3.8"}, "regions": {"table": {"box": [24, 111, 520, 160]}}}
pins        {"action": "get", "target": {"launch": "l_806f9c"}, "names": ["save", "table"], "out": {"picture": true}}
pins        {"action": "scope", "target": {"launch": "l_806f9c"}, "scope": "table"}
screenshot  {"image": {"target": {"launch": "l_806f9c"}}}
pins        {"action": "scope", "target": {"launch": "l_806f9c"}, "scope": ""}
```

![A window divided into nine numbered cells](docs/images/grid.png)

Each `grid` call returns a picture of one cell with its nine sub-cells numbered, so `"3.3.8"` is cell 8 of cell 3 of cell 3. `get` returns every pin and region as window pixels and as `screen` pixels, which a clicking tool can use. With a region as the `scope`, live captures of the window show only that region until the scope is cleared. A pin is a position in the window. It follows a resize, but it doesn't follow content that moves. Pins last for the session unless you save them with `action: "save"`.

### Feeds: bring in your app's own data

A feed is a stream of timestamped samples from outside the tool. An app, a test harness or a script sends them, and the tool places every sample on its own clock and states the error of that mapping in ms.

```text
feed           {"action": "open", "kind": "values", "transport": "endpoint", "clock": "sender", "name": "camera"}
feed           {"action": "sample", "id": "c_f3ed0a11", "last": 3}
compare_feeds  {"a": {"feed": "c_f3ed0a11", "field": "x"}, "b": {"feed": "c_f3ed0b22", "field": "x"}, "options": {"max_lag_ms": 200}}
feed           {"action": "close", "id": "c_f3ed0a11"}
```

`open` returns the feed's `capture_id`, a port and a token. The endpoint listens on `127.0.0.1` only and is off until the server's owner adds `feeds` to `VISUAL_INSPECTION_ALLOW`. A sender is a few lines in any language, one JSON object a line:

```python
import json, socket, time
PORT, FEED, TOKEN = 50123, "c_...", "..."            # from feed(action="open")
s = socket.create_connection(("127.0.0.1", PORT))
send = lambda o: s.sendall((json.dumps(o) + "\n").encode())
send({"feed": FEED, "token": TOKEN})
for i in range(600):                                 # ten seconds at 60 a second
    send({"t": time.time(), "x": 100 + i})
    time.sleep(1 / 60)
s.close()
```

A web page can `fetch` POST to `http://127.0.0.1:PORT/feed/FEED` with an `X-Feed-Token` header, and a one-off event is a `curl` call. `help("feeds.protocol")` has both, plus the clock options, binary frames and audio.

- **Other sources:** a file (JSON lines or CSV of events or values, a video, an image sequence, an audio file) or any FFmpeg input (a camera, a capture card, a stream).
- **Where feeds go:** an events feed gives keyframes (`{"app_event": "jump", "feed": "<id>"}`), a values feed is a `track_motion` trace, and a frames feed becomes a normal video capture when it closes.
- **`compare_feeds`** takes values, a tracked screen position, events or a video's changes. It returns bias, lag, rms, the worst moments with their times and an optional plot. It never says which stream is right, and marks a difference smaller than the clock error as such.

### Clean up

```text
manage  {"action": "close", "id": "l_806f9c"}
manage  {"action": "release", "everything": true}
```

The server also closes what it launched when the session ends, and captures expire by themselves.

## Configuration

All settings are environment variables of the server, set where the client registers it. None is required.

| Variable | Effect |
|---|---|
| `VISUAL_INSPECTION_DATA_DIR` | Moves the data folder |
| `VISUAL_INSPECTION_CLIPS_DIR`, `VISUAL_INSPECTION_PROFILES_DIR`, `VISUAL_INSPECTION_LOG_DIR` | Move one folder each |
| `VISUAL_INSPECTION_BROWSER` | The browser `launch` uses: the path of a browser program, or family names in order of preference (`chrome`, `chromium`, `brave`, `vivaldi`, `edge`). Unset: the first one found, in that order |
| `VISUAL_INSPECTION_CAPTURE` | `auto` (default), `wgc` or `gdigrab` |
| `VISUAL_INSPECTION_ENCODER` | `nvenc` encodes with NVENC, `ffv1` forces lossless. Unset: `libx264` when FFmpeg has it |
| `VISUAL_INSPECTION_PIXELS_PER_TOKEN`, `VISUAL_INSPECTION_MAX_IMAGE_SIDE` | How picture token costs are estimated: width × height / 750, after a side over 1568 px is scaled down. Those are Claude's published figures, so set them for another model. Every token count is an estimate |
| `VISUAL_INSPECTION_LOG` | `info` (default), `debug` or `off` |
| `VISUAL_INSPECTION_ALLOW`, `VISUAL_INSPECTION_DENY` | Capabilities to switch on or off (see [Security and trust](#security-and-trust)) |
| `VISUAL_INSPECTION_PATHS` | Extra folders that file paths may point into, separated by `;` |
| `VISUAL_INSPECTION_KEEP_LEFTOVERS=1` | Programs that a killed server left running are not closed at the next start |
| `VISUAL_INSPECTION_FEED_PORT` | A fixed port for feed endpoints. Unset: a random free port |
| `VISUAL_INSPECTION_NO_WMI=1` | Starts programs as ordinary child processes, for machines that block process creation through WMI |

**Data folder.** Captures, throwaway browser profiles, launch records and the log are kept in `%LOCALAPPDATA%\visual-inspection-mcp`, in the folders `clips`, `profiles`, `launches` and `logs`. Nothing is written into the package folder. `status` reports the real paths under `folders`.

**Started by a packaged app.** When an MSIX-packaged MCP client starts the server, Windows redirects that app's `AppData` into the package's own folder, which other programs don't see under the same path. The data folder then defaults to `%USERPROFILE%\.visual-inspection-mcp`, and `status.folders.app_package` says so. `VISUAL_INSPECTION_DATA_DIR` still overrides it.

## Security and trust

**The server acts with your rights, for whoever drives the MCP client.** It has no accounts and no sandbox. Anything the client's model is told to do, by you or by text it has read on a web page or in a file, it can ask this server to do. Register it only with a client you trust, and use the client's per-tool approval.

| A client can | Through | Default | Switch |
|---|---|---|---|
| Run a shell command | `shell` hooks in `screenshot_batch` | Off | `shell_hooks` in `VISUAL_INSPECTION_ALLOW` |
| Send an HTTP request to any host | `http` hooks in `screenshot_batch` | Off | `http_hooks` in `VISUAL_INSPECTION_ALLOW` |
| Read or write files outside the allowed folders | `import_video`, image paths, event logs, `launch(file=...)`, `pins` save and load | Off | `any_path` in `VISUAL_INSPECTION_ALLOW`, or add folders to `VISUAL_INSPECTION_PATHS` |
| Start any program | `launch(exe=...)` | On | `VISUAL_INSPECTION_DENY=exe` |
| Open any URL in a browser | `launch(url=...)`, with a throwaway profile | On | Deny `launch` in the client |
| Run JavaScript in a page it launched | `js` hooks and the camera helper | On | `VISUAL_INSPECTION_DENY=js` |
| Post key presses to a window | `recording(action="key")`, `keys` in `record_video` | On | `VISUAL_INSPECTION_DENY=keys` |
| Write a layout file | `pins` save, a `.json` file inside the allowed folders | On | `VISUAL_INSPECTION_DENY=save` |
| Receive data from programs on this computer | `feed` endpoints, on `127.0.0.1` with a token per feed | Off | `feeds` in `VISUAL_INSPECTION_ALLOW` |
| See any window and its title | Every capture tool and `list_windows` | On | Deny the tools in the client |
| Move, restore or hide a window | `list_windows(action=...)`, viewport sizes | On | Deny the tool in the client |

- **The switches** take capability names separated by commas (`shell_hooks`, `http_hooks`, `any_path`, `feeds`, `exe`, `js`, `keys`, `devtools`, `save`) or `all`. `DENY` wins over `ALLOW`. A refused call says which switch applies, and `status` lists the settings in force under `policy`.
- **Allowed folders** are the folder the server was started in, the captures folder, and the folders in `VISUAL_INSPECTION_PATHS`. No client's own folder is allowed by default: a screenshot saved by another tool is wherever that tool's client keeps its files, so add that folder (`VISUAL_INSPECTION_PATHS=C:\path\to\folder`, then restart the server) to inspect it.
- **Hooks are off by default** because a hook is a command inside a nested argument, where an approval prompt is easy to skim past. `launch(exe=...)` stays on because starting a program is what `launch` is for. It is still command execution, so deny `exe` if the client shouldn't have it.
- **The DevTools port.** A browser opened by `launch` listens for the DevTools protocol on `127.0.0.1`, on a port the browser picks, until it closes. The port has no password: any process of any user on the computer can drive that browser while it is open. Nothing outside the computer can reach it. `launch(devtools=false)` leaves it off for one launch and `VISUAL_INSPECTION_DENY=devtools` for all of them; page elements, `js` hooks and viewport checks then don't work.
- **Feed endpoints** accept only loopback connections, check the feed's token on every request, refuse a non-loopback `Host` header (DNS rebinding), and answer browser CORS only for loopback origins and pages opened from a file. Each feed has caps on rate, bytes and duration. The log records opens, closes and refusals, never tokens or sample contents.
- **Nothing is uploaded.** Captures are PNG and video files in the data folder, deleted when they expire. The log holds window titles, paths and URLs.
- **If the client kills the server outright,** windows opened by `launch` stay open. At its next start the server closes a leftover browser and deletes its profile. A program started with `exe` is asked to close, as its close button would, and is never ended by force.

## Limitations

- **Automatic detection can fail.** Layout regions found from pixels, `detect`, `trim`, seams, flicker, colour keys, change detection and the wait for a new frame are best-effort. Each such result says where it came from (`source`) and what to check (`verify`). When one looks off, use a manual method: pins, an explicit region, a grid path, or the app's own structure (page elements, UI Automation). Or look at the picture.
- **It measures pixels and doesn't understand them.** It finds that something changed, when, and in which colour. What the change means is for the agent to judge from the picture.
- **Windows only.** One window per recording, and at most 120 s a recording (60 s for the replay buffer). Recordings have no audio. Audio feeds are stored and placed on the clock, but not analysed.
- **Feeds:** a feed's clock can't yet be synced from a flash on screen (`event_log` with `clock: "app"` still does this for log files). A frames feed reaches the video tools only once it is closed. FFmpeg inputs are stamped on arrival.
- **Frames arrive only when the window redraws.** Judge a recording by `capture_health.fps_active` and `idle_share`. An event that lasts one frame can be missed when the capture rate is at or below the app's redraw rate.
- **A covered Chromium window slows itself down** unless `launch` started it. The server warns about this but can't measure it.
- **Minimized windows can't be captured,** and Windows throttles windows that are fully off screen.
- **Page elements need a browser that `launch` opened.** Elements inside iframes and shadow roots aren't found.
- **UI Automation gives what the app exposes.** Custom-drawn controls often have no name, and games expose nothing.
- **Posted keys reach only apps that read window messages.** Many games ignore them, and so did a browser page that didn't have the focus when we tried it. Use a `js` hook for pages.
- **A sequence shot can tell that the picture changed. It can't tell whose change it was.** Content that animates by itself counts. A state that holds still half-drawn for longer than `settle_ms` is captured as it is.
- **Tracking needs detail.** A flat region is refused, and a look-alike nearby lowers the confidence. The spring fit assumes one oscillator.
- **Screen coordinates are physical pixels.** They were checked against the real screen at 100% display scale only. At 125% or 150% a page element's edge can land 1 px off.
- **Colours on an HDR monitor aren't corrected.** Results carry a warning there. Protected (DRM) and exclusive-fullscreen surfaces were not tested.
- **`launch` can't keep a program from taking the focus later,** for example when a page calls `window.focus()`.
- **Lower version bounds are untested.** Only the newest release of each dependency was run.

## Reporting a problem

The server writes a rolling log, `server.log`, in the `logs` folder of the data folder (1 MB a file, 3 backups). It holds one line for each tool call, and never image data. Every error a tool returns carries an `error_id` that is also on its line in the log, and `status` lists recent errors.

The log can hold window titles, file paths and URLs. Share a redacted copy instead:

1. Call `status` with `{"export": "hash"}`, or run `python -m visual_inspection_mcp.log` in the server's environment. Either writes `server.redacted.log` beside the log and returns its path.
2. Read the copy once before you post it. Paths become placeholders, the user name becomes `<USER>`, and titles, URLs, labels and file names become short hashes, but an error message can still quote something personal.
3. Open an issue with the `error_id`, what you called and what you expected, the redacted log, the output of `status`, your Windows version, and the browser version for a browser target.

## Platform support

Windows 10 (1903 or later) and Windows 11 are supported now. macOS and Linux are potentially coming soon.

On another system the server still starts. `status.features.platform` says the system isn't supported, and the tools that work on files (`import_video`, `analyze_video`, `screenshot` of an image file) run as usual. Everything that depends on the operating system sits behind one class, and [PORTING.md](PORTING.md) lists what a backend for another system has to provide.

## Licence

MIT, see [LICENSE](LICENSE). The dependencies keep their own licences: `numpy` (BSD-3-Clause), `opencv-python` (Apache-2.0; its wheels bundle FFmpeg libraries under the LGPL), `mcp`, `windows-capture` and `comtypes` (MIT), `pywin32` (PSF).
