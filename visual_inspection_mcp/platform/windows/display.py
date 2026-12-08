"""Which monitors are in HDR mode ("advanced colour"), through the display-configuration API.

Windows Graphics Capture hands over 8-bit SDR frames. On a monitor in HDR mode Windows converts the
picture for it, so captured colours are not the ones an SDR screen would show and colour measurements
are unreliable. The server cannot fix that; it says so wherever such a window is captured.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]


class _PATH_SOURCE(ctypes.Structure):
    _fields_ = [("adapterId", _LUID), ("id", wt.UINT), ("modeInfoIdx", wt.UINT), ("statusFlags", wt.UINT)]


class _PATH_TARGET(ctypes.Structure):
    _fields_ = [("adapterId", _LUID), ("id", wt.UINT), ("modeInfoIdx", wt.UINT), ("outputTechnology", wt.UINT),
                ("rotation", wt.UINT), ("scaling", wt.UINT), ("refreshNumerator", wt.UINT),
                ("refreshDenominator", wt.UINT), ("scanLineOrdering", wt.UINT), ("targetAvailable", wt.BOOL),
                ("statusFlags", wt.UINT)]


class _PATH_INFO(ctypes.Structure):
    _fields_ = [("sourceInfo", _PATH_SOURCE), ("targetInfo", _PATH_TARGET), ("flags", wt.UINT)]


class _MODE_INFO(ctypes.Structure):
    _fields_ = [("infoType", wt.UINT), ("id", wt.UINT), ("adapterId", _LUID), ("body", ctypes.c_byte * 48)]


class _HEADER(ctypes.Structure):
    _fields_ = [("type", wt.UINT), ("size", wt.UINT), ("adapterId", _LUID), ("id", wt.UINT)]


class _SOURCE_NAME(ctypes.Structure):
    _fields_ = [("header", _HEADER), ("viewGdiDeviceName", wt.WCHAR * 32)]


class _ADVANCED_COLOR(ctypes.Structure):
    _fields_ = [("header", _HEADER), ("value", wt.UINT), ("colorEncoding", wt.UINT), ("bitsPerColorChannel", wt.UINT)]


QDC_ONLY_ACTIVE_PATHS = 2
GET_SOURCE_NAME, GET_ADVANCED_COLOR_INFO = 1, 9
ADVANCED_COLOR_ENABLED = 0x2


def hdr_by_device() -> dict[str, bool]:
    """{GDI device name (r"\\\\.\\DISPLAY1"): True when that output is in HDR mode}. Empty when Windows
    will not say (before Windows 10 1709, or a failed call): callers then report "unknown", not "off"."""
    try:
        user32 = ctypes.WinDLL("user32")
        n_paths, n_modes = wt.UINT(), wt.UINT()
        if user32.GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, ctypes.byref(n_paths), ctypes.byref(n_modes)) != 0:
            return {}
        paths = (_PATH_INFO * n_paths.value)()
        modes = (_MODE_INFO * n_modes.value)()
        if user32.QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, ctypes.byref(n_paths), paths, ctypes.byref(n_modes),
                                     modes, None) != 0:
            return {}
        out: dict[str, bool] = {}
        for p in paths[:n_paths.value]:
            name = _SOURCE_NAME()
            name.header.type, name.header.size = GET_SOURCE_NAME, ctypes.sizeof(name)
            name.header.adapterId, name.header.id = p.sourceInfo.adapterId, p.sourceInfo.id
            colour = _ADVANCED_COLOR()
            colour.header.type, colour.header.size = GET_ADVANCED_COLOR_INFO, ctypes.sizeof(colour)
            colour.header.adapterId, colour.header.id = p.targetInfo.adapterId, p.targetInfo.id
            if user32.DisplayConfigGetDeviceInfo(ctypes.byref(name)) != 0:
                continue
            if user32.DisplayConfigGetDeviceInfo(ctypes.byref(colour)) != 0:
                continue
            out[name.viewGdiDeviceName] = out.get(name.viewGdiDeviceName, False) or bool(colour.value & ADVANCED_COLOR_ENABLED)
        return out
    except Exception:  # pragma: no cover - the API is missing or changed
        return {}


HDR_NOTE = ("the window is on a monitor in HDR mode. Frames are captured as 8-bit SDR and Windows converts the "
            "picture for an HDR output, so captured colours may be dimmer, washed out or clipped compared with what "
            "an SDR screen shows: do not trust colour or contrast measurements here. Turn HDR off for that monitor "
            "(Settings > System > Display) or move the window to an SDR monitor for colour work; positions, sizes "
            "and timing are not affected.")
