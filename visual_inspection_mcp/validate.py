"""One place that checks the numbers a caller passes: finite, of the right kind, inside a range.

A bad value becomes a ClipError that names the argument, so the tool answers {"error": ...} without a
traceback. Tools call these at their boundary, before anything is started or written.
"""
from __future__ import annotations

import math

from .clips import ClipError
from .errors import UsageError


def number(value, name: str, lo: float | None = None, hi: float | None = None, *, default=None,
           clamp: bool = False, integer: bool = False):
    """``value`` as a finite float (or int with ``integer``) between lo and hi.

    None gives ``default`` (an error when there is none). Outside the range is an error, or with
    ``clamp`` the nearest limit. Strings, booleans, NaN and infinity are always errors.
    """
    if value is None:
        if default is None:
            raise UsageError(f"{name} is required")
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) and not _numpy_number(value):
        raise UsageError(f"{name} must be a number, not {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise UsageError(f"{name} must be a finite number, not {value!r}")
    if integer:
        if v != int(v):
            raise UsageError(f"{name} must be a whole number, not {value!r}")
        v = int(v)
    if lo is not None and v < lo:
        if not clamp:
            raise UsageError(f"{name} must be at least {lo:g}, not {value!r}")
        v = type(v)(lo)
    if hi is not None and v > hi:
        if not clamp:
            raise UsageError(f"{name} must be at most {hi:g}, not {value!r}")
        v = type(v)(hi)
    return v


def integer(value, name: str, lo: int | None = None, hi: int | None = None, *, default=None, clamp: bool = False) -> int:
    return number(value, name, lo, hi, default=default, clamp=clamp, integer=True)


def numbers(values, name: str, count: int | None = None, lo: float | None = None, hi: float | None = None) -> list[float]:
    """A list of finite numbers (``count`` of them when given), each checked like number()."""
    if isinstance(values, (str, bytes, dict)) or not hasattr(values, "__iter__"):
        raise UsageError(f"{name} must be a list of numbers, not {values!r}")
    out = [number(v, f"{name}[{i}]", lo, hi) for i, v in enumerate(values)]
    if count is not None and len(out) != count:
        raise UsageError(f"{name} must hold {count} numbers, not {len(out)}")
    return out


def _numpy_number(value) -> bool:
    try:
        import numpy as np
        return isinstance(value, (np.integer, np.floating))
    except Exception:  # pragma: no cover
        return False
