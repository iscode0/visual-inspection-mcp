"""Files a caller hands in: the app's event log and its per-frame position trace.

Both come as a JSON list of rows, an object that holds the list under a known key, or JSON lines (one
row a line). The path is checked against the folders the server may read (policy.py), and a byte-order
mark is skipped (PowerShell writes one).
"""
from __future__ import annotations

import json

import numpy as np

from . import policy
from .clips import ClipError


def read_rows(path, what: str, keys: tuple[str, ...]) -> list:
    """The rows of a JSON list, of {"<key>": [...]} for one of ``keys``, or of a JSON-lines file.
    ``what`` names the file in errors ("event log", "trace")."""
    p = policy.path(path, "read")
    shapes = "a JSON list, " + " or ".join('{"%s": [...]}' % k for k in keys) + " or JSON lines"
    try:
        text = p.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise ClipError(f"cannot read the {what} {str(path)!r}: {e}") from e
    try:
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                key = next((k for k in keys if k in data), None)
                if key is None:
                    raise KeyError(keys[0])
                data = data[key]
            rows = data
        except json.JSONDecodeError:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    except (json.JSONDecodeError, KeyError) as e:
        raise ClipError(f"the {what} is not {shapes} ({type(e).__name__}: {e})") from e
    if not isinstance(rows, list):
        raise ClipError(f"the {what} must be {shapes}")
    return rows


def load_trace(path, spec: dict) -> dict:
    """Read a per-frame app trace: JSON lines, a JSON list, or {"samples": [...]}.

    Each row needs a time (``time_field``; or ``frame_field`` for clip frame numbers) and the fields
    named in ``x_field`` / ``y_field``. Returns {"t": times as given, "x", "y", "rows": n}.
    """
    rows = read_rows(path, "trace", ("samples", "events"))
    if not all(isinstance(r, dict) for r in rows):
        raise ValueError('the trace must be JSON lines, a JSON list of rows or {"samples": [...]}')
    tf = spec.get("time_field") or next((k for k in ("t", "wall", "frame", "time") if rows and k in rows[0]), None)
    xf, yf = spec.get("x_field", "x"), spec.get("y_field", "y")
    if not rows or tf is None or xf not in rows[0]:
        raise ValueError(f"trace rows need a time field (t, wall or frame) and {xf!r}; "
                         f"got {sorted(map(str, rows[0]))[:12] if rows else 'no rows'}")
    t = np.array([float(r[tf]) for r in rows])
    x = np.array([float(r[xf]) for r in rows])
    y = np.array([float(r.get(yf, 0.0)) for r in rows])
    good = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
    if not good.all():                    # a row without a usable time or position cannot be placed
        if not good.any():
            raise ValueError("no trace row has a finite time and position")
        t, x, y = t[good], x[good], y[good]
    order = np.argsort(t, kind="stable")
    return {"t": t[order], "x": x[order], "y": y[order], "rows": len(rows), "time_field": tf}
