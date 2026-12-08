# Changelog

## 0.1.0

First public release.

- 22 tools over stdio: screenshots and measurements of a window (layout, colour, geometry, zoom, views, comparison), sequences of screenshots, video recording, and frame-by-frame timing and motion analysis.
- `launch` opens a URL, a file or a program without taking the focus, and `manage` closes it again.
- Pins, named regions and a 3×3 drill-down grid, with screen coordinates for clicking.
- Windows 10 (1903 or later) and Windows 11. Other systems start the server and run the tools that work on files; `PORTING.md` describes a backend.
- Optional pieces (`windows-capture`, `comtypes`, `pywin32`, FFmpeg, a Chromium-family browser) are found when used, and `status.features` reports them.
- Shell hooks, HTTP hooks and file paths outside the allowed folders are off by default.
- A rolling log with error ids, and a redacted export for bug reports.
