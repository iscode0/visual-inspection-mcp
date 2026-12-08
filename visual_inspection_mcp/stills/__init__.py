"""Stills: capture one frame (or a crop of it) and measure it.

A still capture is a clip with one frame: it lives in its own folder in the clip store, so the
retention rules, restart survival, ``manage`` and ``status`` apply to it unchanged. Every
picture a tool makes is written into the folder of the capture it was made from.

Measure first, look second: each tool returns its numbers first and writes a picture only when one
was asked for or is the point of the call. Pictures are PNG; overviews are shrunk with an area filter
and zooms use nearest-neighbour. Every picture reports its size and token cost.

Coarse to fine: a capture is always stored at native resolution. ``scale`` / ``max_side`` only make the
picture that is handed back smaller (area filter), and that picture says how its pixels map to the stored
ones (``to_native``). A closer look is cut from the stored capture by its id, never captured again, so
it shows the same moment.
"""
from . import core, screen, aim, viewport, source, measure, layoutmap, pinstool
from .core import (asked_scale, Context, DEFAULT_BUDGET, from_view, GRID_ANCHORS, mapping, MAX_DERIVED, MAX_WATCH_MS,
                   Out, read_image, tokens, VERIFY_BOXES, VERIFY_CHANGED, VERIFY_CONTRAST, VERIFY_DETECT,
                   VERIFY_DIFF, VERIFY_FLICKER, VERIFY_KEY, VERIFY_LAYOUT, VERIFY_SEAMS, VERIFY_SHADES,
                   VERIFY_SILHOUETTE, VERIFY_TRIM, VIEW_NAMES, VIEWPORTS, WINDOW_ANCHORS, write_png)
from .screen import monitor_of, screen_box, screen_map, SCREEN_NOTE, screen_point, window_info
from .aim import element_box, list_elements, pick_region
from .viewport import parse_viewport, restore_viewport, set_viewport
from .source import (capture_still, grab_window, hdr_warning, LAYOUT_FILE, Loaded, new_capture, normal_ref,
                     open_image, read_layout, region_ref)
from .measure import app_defaults, colour, compare, context, geometry, REFINE, seams, sheet, still, views, zoom
from .layoutmap import layout_map
from .pinstool import grid_view, pins_tool

__all__ = ["aim", "core", "layoutmap", "measure", "pinstool", "screen", "source", "viewport", "app_defaults",
            "asked_scale", "capture_still", "colour", "compare", "Context", "context", "DEFAULT_BUDGET",
            "element_box", "from_view", "geometry", "grab_window", "GRID_ANCHORS", "grid_view", "hdr_warning",
            "LAYOUT_FILE", "layout_map", "list_elements", "Loaded", "mapping", "MAX_DERIVED", "MAX_WATCH_MS",
            "monitor_of", "new_capture", "normal_ref", "open_image", "Out", "parse_viewport", "pick_region",
            "pins_tool", "read_image", "read_layout", "REFINE", "region_ref", "restore_viewport", "screen_box",
            "screen_map", "SCREEN_NOTE", "screen_point", "seams", "set_viewport", "sheet", "still", "tokens",
            "VERIFY_BOXES", "VERIFY_CHANGED", "VERIFY_CONTRAST", "VERIFY_DETECT", "VERIFY_DIFF", "VERIFY_FLICKER",
            "VERIFY_KEY", "VERIFY_LAYOUT", "VERIFY_SEAMS", "VERIFY_SHADES", "VERIFY_SILHOUETTE", "VERIFY_TRIM",
            "VIEW_NAMES", "VIEWPORTS", "views", "WINDOW_ANCHORS", "window_info", "write_png", "zoom"]
