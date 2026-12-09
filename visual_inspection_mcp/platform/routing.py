"""One ``plat`` for two kinds of window: the OS backend's real windows and headless browser pages.

``routed(OSBackend)`` makes a subclass of the OS backend whose window methods look at the window id first:
an id in the headless range (``headless.ID_BASE`` and up) goes to the headless page provider, anything
else to the OS backend as before. Methods without a window (monitors, focus, processes, the capture
clock) stay the OS backend's, and the few that span both (listing windows, resolving a target) ask both.
"""
from __future__ import annotations

from ..errors import ClipError, TargetError, UnsupportedPlatform
from .base import Platform
from .headless import CLASS, REFRESH_HZ, pages

# methods whose first argument is a window: (name, the provider's method)
WINDOW_METHODS = ("describe", "window_exists", "is_minimized", "window_title", "window_class", "window_pid",
                  "window_state", "out_of_reach", "frame_rect", "restored_size", "is_console_window",
                  "client_screen_rect", "content_screen_rect", "offscreen_fraction", "restore_no_focus",
                  "send_to_back", "park_offscreen", "unpark", "move_window", "show_no_focus", "monitor_of",
                  "post_key", "open_capture", "elements", "find_elements")


def _route(os_cls: type, name: str):
    def method(self, window, *a, **k):
        if pages.owns(window):
            return getattr(pages, name)(window, *a, **k)
        if name == "open_capture":
            k.pop("exact", None)            # every OS backend frame is exact already
        return getattr(os_cls, name)(self, window, *a, **k)      # looked up now: a test may have replaced it
    method.__name__ = name
    method.__doc__ = getattr(os_cls, name).__doc__
    return method


def routed(os_cls: type) -> type:
    """A subclass of the OS backend ``os_cls`` that also serves headless pages."""

    class Routed(os_cls):
        headless = pages

        def is_headless(self, window) -> bool:
            """The window is a headless browser page (served by ``headless``)."""
            return pages.owns(window)

        def display_refresh_hz(self, window=None):
            if window is not None and pages.owns(window):
                return pages.display_refresh_hz(window)
            return os_cls.display_refresh_hz(self, window)

        def compositor_hz(self):
            try:
                return os_cls.compositor_hz(self)
            except UnsupportedPlatform:      # no desktop: headless pages run at their own rate
                return REFRESH_HZ

        def key_code(self, key, window=None):
            """The key's code; with ``window``, as that window takes keys (a headless page takes any character)."""
            if window is not None and pages.owns(window):
                return pages.key_code(key)
            return os_cls.key_code(self, key)

        def is_chromium(self, window_class):
            if window_class == CLASS:
                return True
            try:
                return os_cls.is_chromium(self, window_class)
            except UnsupportedPlatform:
                return False

        def list_windows(self, query=None):
            try:
                native = os_cls.list_windows(self, query)
            except UnsupportedPlatform:
                if not pages.pages:
                    raise
                native = []
            return native + pages.list_windows(query)

        def resolve_target(self, target):
            if isinstance(target, dict) and target.get("handle") and pages.owns(target["handle"]):
                wid = int(target["handle"])
                if not pages.window_exists(wid):
                    raise TargetError(f"no headless page with handle {wid} (it has closed, or was never opened)")
                return wid
            hits = pages.matches(target) if isinstance(target, dict) and not target.get("handle") else []
            if not hits:
                return os_cls.resolve_target(self, target)
            try:
                native = [w for w in os_cls.list_windows(self)
                          if all((target.get(k) or "").lower() in w[k].lower() for k in ("title", "process"))]
            except ClipError:
                native = []
            hits = native + hits
            title = (target.get("title") or "").lower()
            exact = [w for w in hits if title and w["title"].lower() == title]
            if len(exact) == 1:
                hits = exact
            if len(hits) > 1:
                raise TargetError(f"{len(hits)} windows match {target}; pass a handle", hits)
            return hits[0]["handle"]

    for name in WINDOW_METHODS:
        setattr(Routed, name, _route(os_cls, name))
    Routed.__name__ = Routed.__qualname__ = "Routed" + os_cls.__name__
    Routed.__doc__ = os_cls.__doc__
    return Routed


assert all(hasattr(Platform, n) for n in WINDOW_METHODS)
