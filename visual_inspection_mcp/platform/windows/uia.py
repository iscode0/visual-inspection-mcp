"""Element positions in desktop apps through Windows UI Automation (read only).

Used to aim a screenshot at a control by name or type. Needs the optional ``comtypes`` package, which is
looked for when a read is asked for; nothing is clicked, focused or changed.

COM: every read runs on a short-lived thread of its own, which enters COM, reads and ends. The thread
that called (a pool thread of the server) is never initialised for COM and is handed back the way it
was found; the launcher enters COM its own way on whichever thread its next call lands. ``comtypes``
initialises COM on the thread that first imports it, and writes generated modules for the UI Automation
type library on first use: both happen on such a thread too, one at a time (a lock), so that two first
calls cannot generate the modules at once.
"""
from __future__ import annotations

import gc
import importlib.util
import threading

from ...errors import ClipError, MissingDependency

INSTALL = "pip install comtypes"

CONTROL_TYPES = {50000: "Button", 50001: "Calendar", 50002: "CheckBox", 50003: "ComboBox", 50004: "Edit",
                 50005: "Hyperlink", 50006: "Image", 50007: "ListItem", 50008: "List", 50009: "Menu",
                 50010: "MenuBar", 50011: "MenuItem", 50012: "ProgressBar", 50013: "RadioButton",
                 50014: "ScrollBar", 50015: "Slider", 50016: "Spinner", 50017: "StatusBar", 50018: "Tab",
                 50019: "TabItem", 50020: "Text", 50021: "ToolBar", 50022: "ToolTip", 50023: "Tree",
                 50024: "TreeItem", 50025: "Custom", 50026: "Group", 50027: "Thumb", 50028: "DataGrid",
                 50029: "DataItem", 50030: "Document", 50031: "SplitButton", 50032: "Window", 50033: "Pane",
                 50034: "Header", 50035: "HeaderItem", 50036: "Table", 50037: "TitleBar", 50038: "Separator"}
_TYPE_IDS = {v.lower(): k for k, v in CONTROL_TYPES.items()}
_TREE_DESCENDANTS = 4
# UI Automation property ids
_P_RECT, _P_TYPE, _P_NAME, _P_AID, _P_CLASS = 30001, 30003, 30005, 30011, 30012
LIMIT = 400               # elements returned by one call
MAX_SCAN = 20000          # elements looked at by one call (each is read from the cache, in this process)
CONNECT_MS, TRANSACTION_MS = 2000, 5000      # how long UI Automation waits for the app itself
CALL_TIMEOUT_S = 15.0     # how long a caller waits for the whole read
_load_lock = threading.Lock()


class Found(list):
    """The elements of one read. ``truncated`` is set when the window has more matching elements than
    were returned (``total`` of them were seen), so that "not found" is never reported for a control
    that was simply beyond the limit."""
    truncated = False
    total = 0


def _matches(e: dict, name: str, ctype: str, aid, cls) -> bool:
    return ((not name or name in e["name"].lower()) and (not ctype or e["control_type"].lower() == ctype)
            and (aid is None or e["automation_id"] == str(aid)) and (cls is None or e["class"] == cls))


def _filter(spec: dict | None) -> tuple:
    spec = spec or {}
    name = str(spec.get("name") or spec.get("text") or "").lower()
    ctype = str(spec.get("control_type") or "").lower()
    aid = spec.get("automation_id")
    cls = spec.get("class")
    return name, ctype, (None if aid is None else str(aid)), (None if cls is None else str(cls))


def _read(hwnd: int, spec: dict | None, limit: int) -> Found:
    """The read itself. Runs on a thread of its own (see the module text)."""
    try:
        with _load_lock:
            import comtypes
            import comtypes.client
            comtypes.client.GetModule("UIAutomationCore.dll")
            from comtypes.gen import UIAutomationClient as U
    except ImportError as e:
        raise MissingDependency("reading the controls of a desktop app uses UI Automation, which needs the comtypes "
                                f"package, and it is not installed. Install it ({INSTALL}) and call again; no restart "
                                "is needed. Without it, aim with a region, a pin, a grid cell or inspect_layout's "
                                "pixel regions.", "ui_automation") from e
    except OSError as e:
        raise ClipError(f"UI Automation is not available on this system: {e}") from e
    entered = False
    try:
        comtypes.CoInitialize()
        entered = True
    except OSError:
        pass                                    # this thread already belongs to an apartment (comtypes' import)
    name, ctype, aid, cls = _filter(spec)
    auto = root = found = e = r = cond = cache = None
    try:
        try:
            auto = comtypes.CoCreateInstance(U.CUIAutomation._reg_clsid_, interface=U.IUIAutomation,
                                             clsctx=comtypes.CLSCTX_INPROC_SERVER)
            try:        # an app that does not answer must not hold the call for ever (Windows 8 and later)
                a2 = auto.QueryInterface(U.IUIAutomation2)
                a2.ConnectionTimeout, a2.TransactionTimeout = CONNECT_MS, TRANSACTION_MS
            except Exception:
                pass
            # what the app's side can filter exactly is asked for there, so that a control far down a large
            # tree is found; a name is matched as a substring here, on what comes back
            cond = auto.CreateTrueCondition()
            for pid, value in ((_P_TYPE, _TYPE_IDS.get(ctype)), (_P_AID, aid), (_P_CLASS, cls)):
                if value is not None:
                    cond = auto.CreateAndCondition(cond, auto.CreatePropertyCondition(pid, value))
            cache = auto.CreateCacheRequest()   # every property of every element comes back in the one call
            for pid in (_P_RECT, _P_TYPE, _P_NAME, _P_AID, _P_CLASS):
                cache.AddProperty(pid)
            root = auto.ElementFromHandle(hwnd)
            found = root.FindAllBuildCache(_TREE_DESCENDANTS, cond, cache)
            count = int(found.Length)
        except Exception as err:
            raise ClipError(f"UI Automation could not read the window: {err}") from err
        out = Found()
        seen = 0
        for i in range(min(count, MAX_SCAN)):
            try:
                e = found.GetElement(i)
                r = e.CachedBoundingRectangle
                w, h = int(r.right - r.left), int(r.bottom - r.top)
                if w <= 0 or h <= 0:
                    continue
                row = {"name": e.CachedName or "",
                       "control_type": CONTROL_TYPES.get(int(e.CachedControlType), "Other"),
                       "automation_id": e.CachedAutomationId or "", "class": e.CachedClassName or "",
                       "screen_rect": [int(r.left), int(r.top), w, h]}
            except Exception:                   # an element whose properties could not be read
                continue
            if not _matches(row, name, ctype, aid, cls):
                continue
            seen += 1
            if len(out) < limit:
                out.append(row)
        out.total = seen
        out.truncated = seen > len(out) or count > MAX_SCAN
        return out
    finally:
        del auto, root, found, e, r, cond, cache    # release the COM objects before leaving COM
        gc.collect()
        if entered:
            comtypes.CoUninitialize()


def state() -> dict:
    """Whether UI Automation can be used, for status.features."""
    if importlib.util.find_spec("comtypes") is None:
        return {"available": False, "reason": "the comtypes package is not installed", "install": INSTALL}
    return {"available": True}


def _on_own_thread(fn, *args, timeout_s: float = CALL_TIMEOUT_S):
    box: dict = {}

    def run():
        try:
            box["value"] = fn(*args)
        except BaseException as e:              # handed to the caller's thread
            box["error"] = e

    t = threading.Thread(target=run, name="visual-inspection-uia", daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise ClipError(f"UI Automation did not answer within {timeout_s:g} s (the app may be busy or not responding)")
    if "error" in box:
        raise box["error"]
    return box["value"]


def elements(hwnd: int, limit: int = LIMIT, spec: dict | None = None) -> Found:
    """The UI Automation elements under a window: name, control_type, automation_id, class and the
    rectangle on screen [x, y, w, h] in physical pixels. Elements without size are left out.

    spec filters ("name" or "text": substring, case-insensitive; "control_type", "automation_id",
    "class": exact) before the limit applies. The result is a list with ``truncated`` (more matched than
    were returned) and ``total``.
    """
    limit = max(1, min(MAX_SCAN, int(limit)))
    return _on_own_thread(_read, int(hwnd), spec, limit)


def find(hwnd: int, spec: dict) -> Found:
    """Elements matching spec: "name" (substring, case-insensitive; exact matches first), "control_type",
    "automation_id", "class"."""
    hits = elements(hwnd, LIMIT, spec)
    name = _filter(spec)[0]
    if name:
        out = Found(sorted(hits, key=lambda e: e["name"].lower() != name))
        out.truncated, out.total = hits.truncated, hits.total
        return out
    return hits
