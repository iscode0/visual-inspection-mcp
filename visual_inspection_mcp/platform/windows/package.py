"""Whether this process runs inside a packaged app (MSIX / AppX) whose file system is virtualised.

A packaged desktop app's writes under the user's AppData folders (Local and Roaming, not Temp) are sent
to the package's own folder, ``...\\Packages\\<family>\\LocalCache``, which can be on another drive. The
processes it starts inherit that, and so does an MCP server started by a packaged MCP client. To such a
server ``%LOCALAPPDATA%\\x`` and the place the bytes are kept are two different paths: a process outside
the package does not see the files there, and a rename inside the folder can be refused as cross-device.

What decides is the folder itself: a folder made under %LOCALAPPDATA% is really somewhere else. A
package identity alone does not: a program started from a packaged terminal descends from a package
and is not redirected, and a package can be declared unvirtualised. The identity only gives the name:
    process     the process itself has one (GetCurrentPackageFullName; Python from the Store, say)
    ancestor    a process it descends from has one (GetPackageFullName). The children of a packaged app
                usually have no identity of their own and are redirected all the same (seen with an
                MCP server started by a packaged client), so the first call alone misses them.
    folder      no identity was found; the redirection is all that is known
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import uuid

from . import process

kernel32 = process.kernel32
_UINT32P = ctypes.POINTER(ctypes.c_uint32)
kernel32.GetCurrentPackageFullName.restype = wt.LONG
kernel32.GetCurrentPackageFullName.argtypes = [_UINT32P, wt.LPWSTR]
kernel32.GetPackageFullName.restype = wt.LONG
kernel32.GetPackageFullName.argtypes = [wt.HANDLE, _UINT32P, wt.LPWSTR]

ERROR_INSUFFICIENT_BUFFER = 122      # what a packaged process answers when asked for the name's length
MAX_ANCESTORS = 32


def _name(ask) -> str | None:
    """The package full name from one of the two calls, or None when there is no package."""
    n = ctypes.c_uint32(0)
    if ask(ctypes.byref(n), None) != ERROR_INSUFFICIENT_BUFFER or not n.value:
        return None
    buf = ctypes.create_unicode_buffer(n.value)
    return (buf.value or None) if ask(ctypes.byref(n), buf) == 0 else None


def own_package() -> str | None:
    try:
        return _name(kernel32.GetCurrentPackageFullName)
    except (AttributeError, OSError):       # before Windows 8
        return None


def package_of(pid: int) -> str | None:
    h = kernel32.OpenProcess(process.QUERY_LIMITED, False, int(pid))
    if not h:
        return None
    try:
        return _name(lambda n, buf: kernel32.GetPackageFullName(h, n, buf))
    except (AttributeError, OSError):
        return None
    finally:
        kernel32.CloseHandle(h)


def ancestors(pid: int | None = None) -> list[int]:
    """The processes pid descends from, nearest first. A recorded parent that is younger than its child
    is a later process that was given the parent's id, and ends the list."""
    parent = {k: p for p, kids in process._children().items() for k in kids}
    out, at = [], int(pid or os.getpid())
    born = process.process_started(at)
    while len(out) < MAX_ANCESTORS:
        up = parent.get(at)
        if not up or up in out or up == at:
            break
        started = process.process_started(up)
        if born is not None and started is not None and started > born:
            break
        out.append(up)
        at, born = up, (started if started is not None else born)
    return out


def redirected(base: str | None = None) -> str | None:
    """Where a folder made under ``base`` (default %LOCALAPPDATA%) really is when that is not under
    ``base``: the real path of ``base`` as this process gets it. None when nothing is redirected or it
    cannot be tried. Makes one empty folder and removes it."""
    base = base or os.environ.get("LOCALAPPDATA") or ""
    if not base or not os.path.isdir(base):
        return None
    probe = os.path.join(base, f".visual-inspection-mcp-probe-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        os.mkdir(probe)
    except OSError:
        return None
    try:
        real = os.path.dirname(os.path.realpath(probe))
    except OSError:
        return None
    finally:
        try:
            os.rmdir(probe)
        except OSError:
            pass
    same = os.path.normcase(real) == os.path.normcase(os.path.realpath(base))
    return None if same else real


def app_package() -> dict | None:
    """{"name": the package's full name or None, "found_by": "process" | "ancestor" | "folder",
    "app_data": where AppData\\Local really is for this process}; None when nothing is redirected."""
    real = redirected()
    if not real:
        return None
    name, how = own_package(), "process"
    if not name:
        how = "folder"
        try:
            for pid in ancestors():
                name = package_of(pid)
                if name:
                    how = "ancestor"
                    break
        except OSError:
            pass
    return {"name": name, "found_by": how, "app_data": real}
