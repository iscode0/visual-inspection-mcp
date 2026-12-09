# Changelog

## 0.4.0

### Cheaper to look, and easier to find out how

- **`video_frame` with `keyframes`:** several moments of a video on one labelled contact sheet, within the picture budget, instead of one picture each. Each keyframe may carry a `label`, and `region` crops every frame the same way.
- **Hints in results, only when they apply.** The third single frame from the same video within a few minutes, or the third full-size screenshot of the same window, gets a one-line `hint` pointing to the sheet or to a cheap overview first. Each hint is shown once, and never after the suggested option has been used.
- **Shorter tool descriptions, with the same information reachable:**
  - Each description now says what the tool does, when to use it rather than a neighbouring tool, the options a first call needs, and the cheaper path. `help("tool")` has everything else (every option is still covered there).
  - The tool list costs about 6,500 tokens a session instead of about 11,300.
  - The server instructions open with a short "cheapest way to look" list.
- **Checked with agents:** in ten runs on test pages with known answers, the new descriptions used about 7% fewer tokens per task with the same accuracy, and agents found the contact sheet without being told.

### Fixed

- `screenshot_batch` pointed agents to the README for its `camera` and `timed` helpers. It now points to `help` topics, which an agent can read.

## 0.3.0

### Headless web pages, on any system

- **`launch(url=... or file=..., headless=true)`** opens a page in a headless Chromium-family browser.
  - No window appears, and every tool works on it: screenshots (exact PNG, `full_page`), the layout map, pins, sequences, recording, analysis and feeds.
  - `size` and `dpr` set the viewport.
  - Keys and clicks reach the page without the focus: `recording(action="click", at=[x, y])`, and `{"key"}` / `{"click"}` hooks.
- **`VISUAL_INSPECTION_HEADLESS`** (`auto`, `always`, `never`) chooses the default. `auto` opens pages headless where there is no desktop.
- **Linux and macOS:**
  - The server now runs there and checks headless pages and image and video files. Native app windows there aren't supported yet.
  - Linux was tested in a container. macOS uses the same code but hasn't been tested on a Mac.
  - Installing there needs no Windows-only packages (OpenCV is the headless build off Windows).
  - Data folders follow each system's convention.
  - As root in a container, the browser gets `--no-sandbox` and, with a small `/dev/shm`, `--disable-dev-shm-usage`; `status` says so.

### Remote use (optional)

- **`python -m visual_inspection_mcp --transport http`** serves the same tools over MCP Streamable HTTP, on `127.0.0.1` only, for agents in the cloud reached through your own tunnel.
  - A bearer token is required on every request. It is made on the first start; `--new-token` replaces it.
  - The Host is checked, so set `VISUAL_INSPECTION_REMOTE_HOSTS` to the tunnel's public name.
- **A narrow remote profile by default:** headless pages only. Desktop windows, visible browsers, programs, window moves, saving, hooks and outside paths are off. `VISUAL_INSPECTION_ALLOW` and `VISUAL_INSPECTION_REMOTE_WINDOWS` widen it.
- **Pictures are fetched by the agent:** each picture path gets a `url` (`/files/<capture_id>/<file>`, same token), and `capture://` MCP resources are offered too.
- **Limits:** rate limits per token, a session cap, and a body size cap.
- **Logging and status:** one log line per request, never the token. Remote `status` shows no log text or local paths.

### Fixed

- **Linux:** recordings, the replay buffer and frames feeds closed FFmpeg's input before waiting for it. That works on Windows, but on Linux every recording was discarded.
- **Feed clock:**
  - The endpoint sends replies without delay (`TCP_NODELAY`).
  - The fit no longer lets one fast round trip tilt the line.
  - The stated clock error is now a true bound (worst residual plus that point's uncertainty). Before, it could understate the error.
- **A headless launch with a malformed `placement`** is refused instead of ignored.

### Docs

- **README:** a plain-language section, "Where it runs, and what it can see". The server checks what the machine it runs on shows; what you're building doesn't matter.

## 0.2.0

### Feeds

- **A `feed` tool** (`open`, `status`, `sample`, `close`) brings outside data in as a stream of timestamped samples: `events`, `values` (numbers such as a camera position), `frames` or `audio`. A feed is stored like a capture, with a `capture_id`, the same expiry and `keep`.
- **Three transports:**
  - a file: JSON lines, a JSON list or CSV of events or values, or a video, image sequence or audio file;
  - any FFmpeg input (a camera, a capture card, a stream); it counts as starting a program (`exe`);
  - a local endpoint on `127.0.0.1`: TCP JSON lines and HTTP POST on one port. The port is random unless `port` or `VISUAL_INSPECTION_FEED_PORT` fixes it.
- **One clock:** every sample is placed on the clock recordings and screenshots use. A feed is stamped on arrival (jitter reported), or by the sender, with offset and drift fitted from sync messages or round-trip pings. Every mapping states its error in ms.
- **Feeds in the existing tools:**
  - keyframes from an events feed: `{"app_event": name, "feed": id}`, and `event_log: {"feed": id}` (`event_log` with a file still works);
  - a values feed as a `track_motion` trace;
  - a frames feed becomes an ordinary video capture when it is closed.
- **A `compare_feeds` tool** lines two streams up and reports how they differ over time: bias, lag (cross-correlation), rms, the worst moments with their times, a residual series and an optional plot. Its inputs are values, a tracked screen position, events, or a video's changes. It gives no verdict about which stream is right, and marks differences smaller than the clock error.
- **Off by default:** the endpoint needs `feeds` in `VISUAL_INSPECTION_ALLOW`.
  - It accepts loopback only, with a random token per feed checked on every request.
  - A non-loopback `Host` header is refused (DNS rebinding).
  - CORS is answered only for loopback origins and pages opened from a file.
  - Each feed has caps on rate, bytes per second, total bytes and duration.
  - `status.policy` lists open endpoints. The log records opens, closes and refusals, never tokens or sample contents.
- **Help:** `help("feed")`, its actions, `help("compare_feeds")`, and `help("feeds.protocol")` with general senders: Python over TCP, a web page with `fetch`, and `curl`.

### Other changes

- The intended install is now named: `pip install ".[recommended]"` (`[all]` still works). The README, `status` and the server instructions call the extra packages and programs "recommended" rather than "optional".
- README: a clearer opening, badges and a use-cases list.
- **Fixed: every `screenshot` failed with `WinError 17` ("cannot move the file to a different disk drive") when a packaged MCP client started the server.** An MSIX-packaged app, and whatever it starts, has its writes under `AppData` redirected to the package's own folder, which can be on another drive; Windows then refuses a rename inside the data folder by the path the program was given. Every file that is written whole and swapped in now goes through one helper (`files.py`): the temp file is made in the destination's own folder, a refused rename is repeated by the real paths (still atomic), and failing that the content is copied and flushed to disk.
- **The data folder leaves `AppData` when the server runs inside a packaged app:** it defaults to `%USERPROFILE%\.visual-inspection-mcp`, one real place for every program. Captures that a packaged client's server kept before this change stay in the package's folder. `VISUAL_INSPECTION_DATA_DIR` still overrides the default. `status.folders` reports real paths, and `app_package` with a note when a package was detected. Detection is a new backend method, `app_package` (see `PORTING.md`).
- A file path outside the allowed folders is refused with the exact setting that allows it (`VISUAL_INSPECTION_PATHS=<the file's folder>`) and a pointer to `help("security")`. No client's own folder is allowed by default.

## 0.1.0

First public release.

- 22 tools over stdio, and `help` (below): screenshots and measurements of a window (layout, colour, geometry, zoom, views, comparison), sequences of screenshots, video recording, and frame-by-frame timing and motion analysis.
- `launch` opens a URL, a file or a program without taking the focus, and `manage` closes it again.
- Pins, named regions and a 3×3 drill-down grid, with screen coordinates for clicking.
- Windows 10 (1903 or later) and Windows 11. Other systems start the server and run the tools that work on files; `PORTING.md` describes a backend.
- Optional pieces (`windows-capture`, `comtypes`, `pywin32`, FFmpeg, a Chromium-family browser) are found when used, and `status.features` reports them.
- Shell hooks, HTTP hooks and file paths outside the allowed folders are off by default.
- A rolling log with error ids, and a redacted export for bug reports.

Changed before the release:

- **Python 3.11, 3.12 and 3.13** are supported; the whole test suite, the tests that open windows included, passes on each. The package asked for 3.13 before.
- **OpenCV is the standard `opencv-python` build**, not `opencv-python-headless`. `windows-capture` (the `capture` extra) requires `opencv-python`, and two OpenCV builds installed together overwrite each other's `cv2` folder. An install with the extras now has one OpenCV and a clean `pip check`.
- **A `help` tool.** `help()` lists the topics and `help("recording.start")`, `help("pins.grid")` or `help("workflows.coarse_to_fine")` returns one: which options go with which action, defaults and good values, an example that was run, with part of its result, and common mistakes. The text is sent only when asked for; the tool's own schema costs about 100 tokens. An error about the call itself (a missing or unknown option, an option that doesn't go with the action) now ends with `see help("<topic>")`. An unknown `action`, `find` or `mode` is refused before anything else is checked.
- **Closing a launch can't reach a process that isn't its own.** The set of processes a launch owns was built from recorded parent ids, and Windows reuses process ids. A program whose own launcher had exited could be counted as a child of a launched browser when one of the browser's processes was given the launcher's old id. `launch` then reported `launched_window_has_focus: true` for it, and `manage(action="close")` would have asked its windows to close and ended it. A process older than its supposed parent is now left out.
- **`launch` finds a window that first appears minimized.** `launch` starts every program minimized and inactive. A program that honours that showed a minimized window, a title bar about 40 px high, which was skipped as too small to be the program's window, and the launch ended with "no window appeared". It happened when a launcher handed the request on to the real program it starts as a child, as the `python.exe` of some virtual environments does (seen with a uv-managed CPython 3.12). A new window is now judged by the size it has when restored. The text console of a command-line launcher is never taken for the program's window.
