"""Command-line switches of Chromium-family browsers that the server sets or refuses (constants only)."""
from __future__ import annotations

# Chromium treats a covered window as hidden and slows its timers and rendering; these switches stop that
THROTTLE_FLAGS = ("--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding",
                  "--disable-background-timer-throttling")
# A DevTools port chosen by the browser (written to DevToolsActivePort in the profile), on the loopback
# address only. It is what element positions, JavaScript hooks and viewport sizes are read through.
DEVTOOLS_FLAGS = ("--remote-debugging-port=0", "--remote-debugging-address=127.0.0.1")
URL_SCHEMES = ("http", "https", "file", "about", "data")
# Browser switches a caller may not pass. They would open the DevTools port to the network or to any web
# page, swap the throwaway profile for a real one, start another program, or write a file at any path.
BLOCKED_SWITCHES = ("--remote-debugging-", "--remote-allow-origins", "--user-data-dir", "--renderer-cmd-prefix",
                    "--gpu-launcher", "--utility-cmd-prefix", "--ppapi-plugin-launcher", "--browser-subprocess-path",
                    "--plugin-launcher", "--no-sandbox", "--disable-gpu-sandbox", "--log-file", "--log-net-log",
                    "--trace-startup-file", "--crash-dumps-dir", "--disk-cache-dir", "--load-extension",
                    "--disable-extensions-except")
OCCLUDED_ENOUGH = 0.95            # share of the window covered at which Chromium may treat it as hidden
UNTHROTTLED: set[int] = set()     # windows the launch tool opened with THROTTLE_FLAGS: no throttling warning needed
