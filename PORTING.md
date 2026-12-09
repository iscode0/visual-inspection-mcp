# Porting to macOS or Linux

Everything that depends on the operating system sits behind one class, `Platform`, in `visual_inspection_mcp/platform/base.py`. Windows has the only native backend today (`platform/windows/`).

## Two providers behind one `plat`

`platform.plat` serves two kinds of window, and `platform/routing.py` sends each call to one of them by the window's id:

- **The OS backend** (`platform/windows/`, or `platform/posix/` elsewhere): real windows on the desktop.
- **The headless page provider** (`platform/headless/`): pages of a Chromium-family browser started with `--headless=new` by `launch(..., headless=true)`, reached through the DevTools protocol (`cdp.py`). Its ids start at 2^40, a range no system handle reaches.

`routed(Backend)` subclasses the OS backend: a method whose first argument is a window goes to the page provider when the id is a headless one, and to the backend otherwise. Methods without a window (monitors, focus, processes, the capture clock) are the backend's; listing windows and resolving a target ask both. A native backend therefore needs nothing for headless pages: they work on every system that has a browser.

On a system without a native backend, `platform/posix/` gives what is portable without a desktop: processes (`psutil` when it is installed, else `/proc`, else `ps`), `start_detached` (for the clip reaper) and `clock_100ns` (`time.monotonic_ns`). Its window methods raise `UnsupportedPlatform`, which `status.features.platform` reports as "native windows aren't supported yet; headless pages and files work". Headless pages, recordings of them, and the tools that work on files (`import_video`, `analyze_video`, `screenshot` of an image file) run as usual, and a URL launch is headless by default (`VISUAL_INSPECTION_HEADLESS=auto`).

## Adding a native backend

1. Create `platform/<system>/` with a class that subclasses `Platform` (or `PosixPlatform`, to keep its process methods) and overrides its methods.
2. Return it from `load()` in `platform/__init__.py` for your `sys.platform`; `load()` wraps it with `routed()`.
3. Report your optional pieces from `features()`, the way `platform/windows/__init__.py` does, and set `supported = True`.

Nothing outside `platform/` imports an OS API, so no other module should need to change. A method you leave out keeps raising `UnsupportedPlatform`, and only the tools that call it are affected. You can port in the order below and ship after step 2. Once `supported` is true, `VISUAL_INSPECTION_HEADLESS=auto` opens URLs in visible windows wherever a display exists.

## Conventions

- **Window:** an opaque integer id. Use whatever the system gives you (a `CGWindowID`, an X11 window id), as long as it stays valid while the window exists.
- **Rectangles:** `(x, y, w, h)` in physical pixels of the whole desktop, with the origin at the top-left of the primary monitor. Convert from points on macOS.
- **Frames:** numpy arrays, BGR or BGRA, `uint8`, rows from the top. The caller converts BGRA.
- **Time:** `clock_100ns()` is a monotonic clock in 100 ns ticks. Frame times passed to `on_frame` must be on that clock.

## The methods, in porting order

### 1. Enough for `list_windows` and `screenshot`

| Method | What it does | macOS | Linux |
|---|---|---|---|
| `list_windows`, `describe`, `resolve_target` | Enumerate top-level windows with title, process, pid, rectangle and state | `CGWindowListCopyWindowInfo` | X11: EWMH `_NET_CLIENT_LIST` through `python-xlib`. Wayland: no general API (see obstacles) |
| `window_exists`, `is_minimized`, `window_title`, `window_class`, `window_pid`, `foreground_window` | Single facts about a window | `CGWindowList`, `NSWorkspace.frontmostApplication` | `_NET_WM_NAME`, `WM_CLASS`, `_NET_WM_PID`, `_NET_ACTIVE_WINDOW` |
| `frame_rect`, `client_screen_rect`, `content_screen_rect`, `offscreen_fraction` | Where the window, its content area and (for a browser) its page are on screen | `kCGWindowBounds`; the content area needs the AX API | `XGetGeometry` plus `_NET_FRAME_EXTENTS` |
| `monitors`, `monitor_of`, `display_refresh_hz`, `compositor_hz`, `dpi_awareness` | Screen geometry, scale, refresh rate, HDR state | `NSScreen`, `CGDisplayModeGetRefreshRate` | XRandR, or the compositor's own protocol |
| `capture_backends`, `capture_backend`, `open_capture`, `clock_100ns` | Deliver frames of one window to a callback | **ScreenCaptureKit** (`SCStream` with a window filter; macOS 12.3+). It captures covered windows and stamps frames, like Windows Graphics Capture | **PipeWire** through the `xdg-desktop-portal` ScreenCast interface (Wayland and X11), or X11 `XComposite` + `XShm` |

`open_capture` returns a `CaptureSession` with `stop()` and an `info` dict. Set `change_driven` and `frame_time_source` honestly, and list in `lost` whatever your backend cannot do: clips and results repeat it to the caller. `platform/windows/gdigrab.py` is a small example of a second, weaker backend built on FFmpeg; `avfoundation` (macOS) and `x11grab` or `kmsgrab` (Linux) can play the same role.

### 2. Enough for recording and analysis

Recording needs only step 1 plus FFmpeg. Also implement:

| Method | What it does |
|---|---|
| `window_state` | A cheap sample (exists, minimized, covered share, off-screen share) taken four times a second while recording |
| `is_chromium`, `covering_windows` | Used to warn that a covered Chromium window throttles itself |

### 3. `launch`, clean-up and focus

| Method | What it does | Pointers |
|---|---|---|
| `start_unfocused` | Start a program whose window must not take the focus | macOS: `open -g`, or `NSWorkspace` with `activates = false`. Linux: no standard way; start it and hand the focus back |
| `all_windows`, `new_windows`, `restored_size`, `is_console_window` | Tell which window a launch created. A program started minimized shows a minimized window, so its size is read as restored (the default returns the frame size); the system's text console of a command-line program is not adopted (the default says no window is one) | Compare window lists before and after |
| `move_window`, `show_no_focus`, `restore_no_focus`, `send_to_back`, `park_offscreen`, `unpark` | Place a window without activating it | macOS: the AX API (`AXPosition`, `AXSize`). X11: `_NET_MOVERESIZE_WINDOW`, `_NET_RESTACK_WINDOW` |
| `lock_focus`, `unlock_focus`, `give_focus_back` | Keep the user's window in front while something launches | May be no-ops that return `False` where the system has no such thing |
| `process_tree`, `process_name`, `process_started`, `kill`, `pid_alive`, `close_windows_of` | Close what a launch started, and only that | `PosixPlatform` has all but `close_windows_of` (`psutil`, `/proc` or `ps`); `pid_alive` has a POSIX default |
| `start_detached` | Start the helper that deletes expired captures after the server has gone | `PosixPlatform` has it: `subprocess.Popen(..., start_new_session=True)` |
| `browser_candidates` | Installed Chromium-family browsers | macOS: `/Applications/*.app/Contents/MacOS/*`, or `mdfind` by bundle id. Linux: nothing to do, `browsers.py` already searches the PATH |
| `app_package` | Say when the server runs inside an application package that redirects its files, so the data folder can be put where every program finds it. Windows: an MSIX-packaged client, and whatever it starts, has its writes under `AppData` sent to the package's own folder; the backend makes a folder there and looks at its real path, because a child of a packaged app often has no package identity of its own | Optional: the default answers `None` (nothing is redirected). A sandboxed macOS app (a container under `~/Library/Containers`), or a Flatpak or Snap on Linux, is the same kind of thing: return a dict with `name`, `found_by` and `app_data` if the default data folder isn't one real place there |

### 4. Input and accessibility

| Method | What it does | macOS | Linux |
|---|---|---|---|
| `key_code`, `post_key` | Send a key press to one window without focusing it | `CGEventPostToPid` | X11: `XSendEvent` (many apps ignore synthetic events). Wayland: not possible for another app's window |
| `elements`, `find_elements` | Read control names, roles and rectangles | **AX API** (`AXUIElementCreateApplication`, `AXChildren`, `AXFrame`) | **AT-SPI 2** through `pyatspi` or `gi.repository.Atspi` |
| `out_of_reach`, `reach_note` | Say when a window cannot be acted on and why | Return `False` unless you can tell | Same |

## Known obstacles

- **macOS permissions.** Capture needs the Screen Recording permission, and the AX API and synthetic keys need Accessibility. Both are granted per application in System Settings, to the process that hosts Python (often the terminal or the MCP client), and the first call only shows the prompt. Detect the missing permission (`CGPreflightScreenCaptureAccess`, `AXIsProcessTrusted`) and report it from `features()` with the fix, so `status` can say it.
- **Wayland.** There is no API to list other apps' windows, read their positions, move them or send them input; that is by design. Capture goes through the desktop portal, which asks the user to pick a window each time (a restore token can skip the prompt on later runs). A Wayland backend can realistically offer "capture the window the user picks" and little else. Report the rest as unavailable instead of guessing. On X11, and for XWayland windows, everything above works.
- **Window ids.** Windows gives one handle for everything. On macOS the window list (`CGWindowID`) and the AX tree (`AXUIElement`) are separate worlds, matched by pid and frame.
- **Coordinates.** macOS mixes points and pixels, with a bottom-left origin in AppKit. Convert once, inside the backend, and return physical pixels only.
- **Frame times.** ScreenCaptureKit and PipeWire both stamp frames with presentation times. Convert them to the `clock_100ns` clock. If your backend cannot, stamp frames on arrival and say so in `info["frame_time_source"]`.
- **HDR and colour.** Frames are expected as 8-bit sRGB. Where the system converts an HDR or wide-gamut picture for capture, set `hdr` on the monitor so results carry the warning.

## Checking a backend

`tests/test_platform.py` has a test that the Windows backend overrides every method of `Platform`. Copy it for your class. `tests/test_headless.py` checks the routing and the POSIX pieces, and `tests/test_live_headless.py` runs headless pages through the real server on any system with a Chromium-family browser. The live tests (`tests/test_live*.py`, run with `VISUAL_INSPECTION_LIVE=1`) drive the real server over MCP against real windows. Their helpers for making test windows are Windows-only today; with those replaced, they are the acceptance test for a new backend.
