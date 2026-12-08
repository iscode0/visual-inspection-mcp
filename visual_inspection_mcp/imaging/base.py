"""What the image modules share: the error a bad argument raises, the number check, and the limits
and font pictures are drawn with.
"""
from __future__ import annotations

import math

from .. import render
from ..clips import ClipError


class ImageError(ClipError, ValueError):
    """A value this module cannot work with. A ClipError, so a tool answers {"error": ...} without a
    traceback; also a ValueError, which is what callers of this module have always caught."""


def _num(value, name: str, lo: float, hi: float, clamp: bool = False) -> float:
    try:
        v = float("x" if isinstance(value, (str, bytes)) else value)
    except (TypeError, ValueError):
        raise ImageError(f"{name} must be a number, not {value!r}") from None
    if isinstance(value, bool) or not math.isfinite(v):
        raise ImageError(f"{name} must be a finite number, not {value!r}")
    if clamp:
        return min(hi, max(lo, v))
    if not lo <= v <= hi:
        raise ImageError(f"{name} must be between {lo:g} and {hi:g}, not {value!r}")
    return v


MAX_SIDE = render.MAX_SIDE
FONT = render.FONT
CHUNK_PX = 1 << 18       # pixels handled at once where a float copy of the whole picture would be large
