"""The errors a tool answers with. Each becomes {"error": "..."} in the tool's result, without a traceback."""
from __future__ import annotations


class ClipError(Exception):
    """A request that cannot be carried out, worded for the caller."""


class TargetError(Exception):
    """No window, or more than one, matches a target. ``candidates`` lists the windows that matched."""

    def __init__(self, message: str, candidates: list[dict] | None = None):
        super().__init__(message)
        self.candidates = candidates or []


class MissingDependency(ClipError):
    """A feature was used without the separately installed piece it needs. The message names the piece
    and how to install it; ``feature`` is its key in status.features."""

    def __init__(self, message: str, feature: str = ""):
        super().__init__(message)
        self.feature = feature


class UnsupportedPlatform(ClipError):
    """The operating system has no backend yet (see PORTING.md)."""


class UsageError(ClipError):
    """The call itself is wrong: an option is missing, unknown or of the wrong shape, or does not go with
    the action. The tool's answer ends with ``see help("<topic>")``; ``topic`` names the help topic when
    it is not simply the tool (and action) that was called."""

    topic = ""

    @classmethod
    def about(cls, topic: str, message: str) -> "UsageError":
        e = cls(message)
        e.topic = topic
        return e
