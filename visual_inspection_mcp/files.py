"""Writing a file whole, and moving one, where a plain rename may be refused.

``write_atomic`` is the one way this package replaces a file other threads or servers may be reading:
the new content is written under a name of its own in the destination's own folder and then swapped in
with ``replace``, so a reader sees the old file or the new one and never half of either.

``replace`` is ``os.replace`` with two additions:

- On Windows the swap fails while another thread or server has the destination open for the instant of
  a read. It is tried again for a few seconds.
- The system can refuse the rename as "cross-device" (EXDEV, WinError 17) even when both names are in
  one folder. That happens when the folder is redirected: a server started by a packaged Windows app
  (MSIX) has its writes under AppData sent to the package's own folder, which may be on another drive,
  and a rename by the names the program was given is then refused. The same happens across a mount
  point or a link to another volume. ``replace`` then
    1. renames by the resolved, real paths of both names, which is still one atomic step when they are
       on one volume after all (the redirected case);
    2. failing that, copies: into a new file beside the destination, flushed to disk and renamed over
       it when the source came from another folder, and otherwise straight over the destination,
       flushed to disk. Only this last step is not atomic: a reader can see the file while it is being
       written. It is the best the folder allows, and the caller's write does not fail.
  The source is deleted once its content is in place.

Nothing here depends on the rest of the package (the log uses it too).
"""
from __future__ import annotations

import errno
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Callable

WAIT_TRIES = 40          # tries at a destination that a reader holds open: about four seconds in all
_NOT_SAME_DEVICE = 17    # ERROR_NOT_SAME_DEVICE


def cross_device(err: BaseException) -> bool:
    """The system refused a rename because the two names are on different volumes."""
    return isinstance(err, OSError) and (err.errno == errno.EXDEV or getattr(err, "winerror", None) == _NOT_SAME_DEVICE)


def _rename(src: str, dest: str, wait: bool) -> None:
    """os.replace that waits out a reader of the destination."""
    tries = WAIT_TRIES if wait else 1
    for k in range(tries):
        try:
            os.replace(src, dest)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(0.005 * (k + 1))


def _real(path: str) -> str:
    """The path with links and redirections resolved: the folder is resolved, the file name kept, so a
    destination that does not exist yet resolves to where it would be made."""
    folder, name = os.path.split(os.path.abspath(path))
    return os.path.join(os.path.realpath(folder), name)


def _copy(src: str, dest: str) -> None:
    with open(src, "rb") as a, open(dest, "wb") as b:
        shutil.copyfileobj(a, b, 1024 * 1024)
        b.flush()
        os.fsync(b.fileno())


def _copy_over(src: str, dest: str, wait: bool) -> None:
    """Put the content of src at dest without renaming src: through a new file beside dest when src is in
    another folder (a rename inside dest's folder may still work), else straight over dest."""
    same_folder = os.path.normcase(os.path.dirname(_real(src))) == os.path.normcase(os.path.dirname(_real(dest)))
    if not same_folder:
        part = os.path.join(os.path.dirname(dest), f"{os.path.basename(dest)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
        try:
            _copy(src, part)
            _rename(part, dest, wait)
            return
        except OSError as err:
            try:
                os.unlink(part)
            except OSError:
                pass
            if not cross_device(err):
                raise
    _copy(src, dest)


def replace(src, dest, wait: bool = True) -> str:
    """Move src over dest, as os.replace does, and say how: "renamed" (the usual, atomic step),
    "renamed_resolved" (atomic, by the real paths) or "copied" (see the module text).

    ``wait`` False gives up at once when the destination is held open, for a caller that uses the
    refusal as its answer (the log's rollover). On failure src is left where it was.
    """
    src, dest = os.fspath(src), os.fspath(dest)
    try:
        _rename(src, dest, wait)
        return "renamed"
    except OSError as err:
        if not cross_device(err):
            raise
    real_src, real_dest = os.path.realpath(src), _real(dest)
    if (os.path.normcase(real_src), os.path.normcase(real_dest)) != (os.path.normcase(src), os.path.normcase(dest)):
        try:
            _rename(real_src, real_dest, wait)
            return "renamed_resolved"
        except OSError:
            pass         # the real folder may be out of reach by its own name: copy instead
    new = not os.path.lexists(dest)
    _copy_over(src, dest, wait)
    try:
        os.unlink(src)
    except OSError:
        if new:      # the move did not happen: do not leave the content in two places
            try:
                os.unlink(dest)
            except OSError:
                pass
        raise
    return "copied"


def write_atomic(dest, data: bytes | str | Callable, encoding: str = "utf-8") -> str:
    """Write a file whole and swap it in. ``data`` is the bytes, the text, or a function that is given the
    open binary file and writes to it (numpy.save, json.dump through a wrapper, ...). Returns what
    ``replace`` returns. On failure the destination is as it was and nothing is left beside it."""
    dest = Path(dest)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        if isinstance(data, str):
            tmp.write_text(data, encoding=encoding)
        else:
            with open(tmp, "wb") as fh:
                data(fh) if callable(data) else fh.write(data)
        return replace(tmp, dest)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
