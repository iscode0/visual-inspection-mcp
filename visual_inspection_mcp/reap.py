"""Delete expired clips after the server has gone.

Clips outlive the server for the rest of their time to live, so a restarted server finds them. This
small detached process makes sure they do not stay on disk when no server comes back: it waits for
each clip's expiry, deletes what has expired and exits when nothing is left. A time to live is at most
clips.MAX_TTL_S (a day), so the reaper lives until the last expiry and never longer than that plus a
margin. It works only on a folder that a ClipStore has marked as a clip folder, and deletes only folders
this tool made (see clips.py).

It is started detached from the server (``plat.start_detached``), so that it is outside whatever an MCP
client holds its server in. Where that is not possible the reaper may end with the client; expired clips
are then deleted by the next server that starts.

    python -m visual_inspection_mcp.reap <clip folder> [<log folder>]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

MARGIN_S = 600


def spawn(home: Path) -> bool:
    """Start the reaper so that it outlives this process. False when it could not be started."""
    from .platform import plat
    root = Path(__file__).resolve().parent.parent
    exe = Path(sys.executable)
    pyw = exe.with_name("pythonw.exe")                 # Windows: no console window
    from . import log as logs
    # the log folder goes along as an argument: a detached start does not inherit this process's environment.
    # Both go as real paths: a detached helper is outside an app package the server may be inside, and a
    # folder the package redirects is somewhere else under the name the server knows it by.
    cmd = [str(pyw if pyw.exists() else exe), "-m", "visual_inspection_mcp.reap",
           os.path.realpath(home), os.path.realpath(logs.LOG_DIR)]
    try:
        return bool(plat.start_detached(cmd, str(root)))
    except Exception:
        return False


def run(home: Path, log_dir: Path | None = None) -> None:
    from .clips import ClipStore, HOME_TAG, MAX_TTL_S
    home = Path(home)
    if not (home / HOME_TAG).is_file():               # not a clip folder a store has used: touch nothing
        return
    lock = home / ".reaper"
    try:      # one reaper per folder is enough
        if lock.exists() and time.time() - lock.stat().st_mtime < 60:
            return
    except OSError:
        pass
    from . import log as logs
    if log_dir:                                       # write where the server that started this one writes
        logs.LOG_DIR, logs.LOG_FILE = Path(log_dir), Path(log_dir) / "server.log"
    logs.setup("reaper")
    logs.log.info("reaper start for %s", home)
    t_end = time.monotonic() + MAX_TTL_S + MARGIN_S
    while time.monotonic() < t_end:
        if not home.is_dir():                         # the folder itself was removed: nothing to look after
            return
        try:
            lock.write_text(str(os.getpid()))
        except OSError:
            pass
        store = ClipStore(home, janitor=False)        # the constructor sweeps: expired clips and orphans go
        pending = [c.expires for c in store.clips.values() if not c.keep]
        if not pending:
            break
        time.sleep(min(30.0, max(1.0, min(pending) - time.time() + 0.5)))
    lock.unlink(missing_ok=True)
    logs.log.info("reaper exit: nothing left to delete in %s", home)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
