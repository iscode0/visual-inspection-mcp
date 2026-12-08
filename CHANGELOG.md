# Changelog

## Unreleased

- The intended install is now named: `pip install ".[recommended]"` (`[all]` still works). The README, `status` and the server instructions call the extra packages and programs "recommended" rather than "optional".
- README: a clearer opening, badges and a use-cases list.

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
