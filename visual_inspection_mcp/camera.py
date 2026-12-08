"""Camera poses for sequences of a 3D view: standard views and turntables round a bounding box.

Pure arithmetic: given the bounds of what is shown, where to put a camera of a fixed lens so that the
whole thing fits, for each named view or turntable step. The poses go to a hook that sets the camera
(hooks.BrowserAdapter for a page that offers window.__capture, or the caller's own hook).
"""
from __future__ import annotations

import math

import numpy as np

from .clips import ClipError
from .errors import UsageError

STANDARD_VIEWS = {"front": (0, 0), "back": (180, 0), "left": (-90, 0), "right": (90, 0), "top": (0, 90),
                  "bottom": (0, -90), "three_quarter": (45, 30)}
STANDARD_SET = ("front", "back", "left", "right", "top", "three_quarter")
AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}



def _axis(v, default: str):
    if v is None:
        v = default
    if isinstance(v, str):
        v = v.lower().strip()
        v = AXES.get(v if v[0] in "+-" else "+" + v)
        if v is None:
            raise UsageError.about("screenshot_batch.camera", 'an axis is "x", "y", "z" with an optional sign, or [x, y, z]')
    a = np.asarray(v, float)
    return a / np.linalg.norm(a)


def camera_distance(radius: float, fov_deg: float, aspect: float = 1.0, margin: float = 1.1) -> float:
    """How far a camera with this vertical field of view must stand for a sphere of this radius to fit
    the frame (the narrower of the two fields of view decides), with a margin."""
    v = math.radians(fov_deg)
    hfov = 2 * math.atan(aspect * math.tan(v / 2))
    return margin * radius / math.sin(min(v, hfov) / 2)


def view_poses(views, bounds: dict, fov_deg: float = 35.0, margin: float = 1.1, aspect: float = 1.0,
               up="y", front="+z", elevation_deg: float = 10.0) -> list[dict]:
    """Camera poses that frame a bounding box from standard sides.

    views: "standard" (front, back, left, right, top, three_quarter) | a list of names from STANDARD_VIEWS
           and/or {"name", "yaw_deg", "pitch_deg"} | {"turntable": N, "elevation_deg": 10, "start_deg": 0}.
    bounds: {"min": [x, y, z], "max": [x, y, z]} or {"center": [...], "radius": r}.
    The camera stands on a sphere round the box's centre. The lens (fov_deg) is fixed and the distance is
    the one at which the box's bounding sphere fits, so every view of one object has the same scale and
    different objects fill the frame alike. yaw 0 is the front (the camera on the ``front`` side of the
    object), positive yaw moves the camera towards +x for a y-up scene; pitch 90 looks straight down.
    """
    if "radius" in bounds:
        c, r = np.asarray(bounds["center"], float), float(bounds["radius"])
    else:
        lo, hi = np.asarray(bounds["min"], float), np.asarray(bounds["max"], float)
        c, r = (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2)
    if r <= 0:
        raise ClipError("the bounding box is empty")
    U, F = _axis(up, "y"), _axis(front, "+z")
    if abs(float(U @ F)) > 1e-6:
        raise UsageError.about("screenshot_batch.camera", "up and front must be at right angles")
    R = np.cross(U, F)
    d = camera_distance(r, fov_deg, aspect, margin)
    wanted: list[tuple[str, float, float]] = []
    if isinstance(views, dict) and "turntable" in views:
        n = int(views["turntable"])
        if not 2 <= n <= 72:
            raise UsageError.about("screenshot_batch.camera", "a turntable takes 2 to 72 angles")
        el = float(views.get("elevation_deg", elevation_deg))
        s0 = float(views.get("start_deg", 0))
        wanted = [(f"turn_{round(s0 + k * 360 / n):03d}", s0 + k * 360.0 / n, el) for k in range(n)]
    else:
        if views in (None, "standard"):
            views = list(STANDARD_SET)
        for v in ([views] if isinstance(views, (str, dict)) else views):
            if isinstance(v, str):
                if v not in STANDARD_VIEWS:
                    raise UsageError.about("screenshot_batch.camera", f"unknown view {v!r}; standard views: {list(STANDARD_VIEWS)}")
                wanted.append((v, *STANDARD_VIEWS[v]))
            else:
                wanted.append((str(v.get("name") or f"yaw{v.get('yaw_deg', 0):g}_pitch{v.get('pitch_deg', 0):g}"),
                               float(v.get("yaw_deg", 0)), float(v.get("pitch_deg", 0))))
    poses = []
    for k, (name, yaw, pitch) in enumerate(wanted):
        y, p = math.radians(yaw), math.radians(pitch)
        direction = math.cos(p) * (math.cos(y) * F + math.sin(y) * R) + math.sin(p) * U
        # looking straight down or up, "up" on screen is away from (towards) the front
        cam_up = U if abs(pitch) < 89.9 else (-(math.cos(y) * F + math.sin(y) * R) * math.copysign(1, pitch))
        poses.append({"index": k, "name": name, "yaw_deg": round(yaw, 4), "pitch_deg": round(pitch, 4),
                      "position": [round(float(v), 6) for v in c + d * direction],
                      "target": [round(float(v), 6) for v in c], "up": [round(float(v), 6) for v in cam_up],
                      "fov_deg": fov_deg, "distance": round(d, 6), "radius": round(r, 6)})
    return poses


def spec_of(spec: dict) -> dict | None:
    """The camera helper's arguments in a sequence's spec: {"views", "framing", "adapter"}."""
    cam = spec.get("camera")
    if cam is True or isinstance(cam, str):
        cam = {"views": "standard" if cam is True else cam}
    cam = dict(cam or {})
    for k in ("views", "framing", "adapter"):
        if spec.get(k) is not None:
            cam.setdefault(k, spec[k])
    return cam or None
