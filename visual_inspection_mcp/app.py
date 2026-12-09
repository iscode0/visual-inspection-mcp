"""Starting and stopping the server: what is cleaned up at start, what is closed at the end."""
from __future__ import annotations

import argparse
import atexit
import os
import shutil
import sys
import time

from . import launch as launcher, log as logs, reap, remote, server
from .clips import DEFAULT_TTL_S, HOME
from .platform import plat

_done: list = []


def shutdown() -> None:
    """Stop what is running. Clips stay on disk for the rest of their time to live, so a client that
    lost its server (or restarted it) finds them again; the next start, any running server's sweep, or
    the reaper started here deletes them when they expire."""
    if _done:                              # runs from main()'s finally and again from atexit
        return
    _done.append(True)
    logs.log.info("server stop: %d recording(s) running, %d launch(es) open, %d clip(s) stored", len(server.recorders),
                  len(server.launches), len(server.store.clips))
    for r in list(server.recorders.values()):
        try:
            r.stop()
        except Exception:
            pass
    server.recorders.clear()
    try:
        closed = server.feeds.close_all("server stop")     # listeners, FFmpeg readers; frames become captures
        if closed:
            logs.log.info("closed %d feed(s) at server stop", len(closed))
    except Exception as e:
        logs.log.warning("closing feeds at server stop failed: %r", e)
    try:
        launcher.close_all(server.launches)      # close what the launch tool opened and delete its profiles
    except Exception:
        pass
    shutil.rmtree(server.LIVE, ignore_errors=True)
    try:
        server.LIVE_ROOT.rmdir()                 # only when no other server has previews there
    except OSError:
        pass
    try:
        server.store.sweep()
        if any(not c.keep for c in server.store.clips.values()):
            ok = reap.spawn(HOME)
            logs.log.info("reaper %s for %d clip(s) that outlive the server", "started" if ok else "could not be started",
                          sum(1 for c in server.store.clips.values() if not c.keep))
    except Exception:
        pass


def sweep_live_previews() -> None:
    """Remove the live-preview folders of servers that are gone (each server has its own, named by its pid)."""
    try:
        for d in server.LIVE_ROOT.iterdir():
            if d.is_dir() and d.name.isdigit() and int(d.name) != os.getpid() and not plat.pid_alive(int(d.name)):
                shutil.rmtree(d, ignore_errors=True)
            elif d.is_file() and d.name.startswith("live_") and time.time() - d.stat().st_mtime > DEFAULT_TTL_S:
                d.unlink(missing_ok=True)        # left by a version that kept them in one shared folder
    except OSError:
        pass


def clean_up_after_a_killed_server() -> None:
    """Browser profiles and programs that a server which was killed could not close itself. Without a native
    backend only the profiles are swept (headless browsers have one each); there are no other programs."""
    try:
        stale = launcher.sweep_stale_profiles()
        if stale:
            logs.log.info("removed %d stale browser profile(s) left by a server that was killed", len(stale))
    except Exception as e:
        logs.log.warning("the stale browser profiles could not be swept: %r", e)
    if not plat.supported:
        return
    try:
        left = launcher.sweep_leftovers()
        server.launcher_leftovers[:] = left
        for row in left:
            logs.log.info("program left running by a server that was killed: %s (pid %s): %s", row.get("exe"),
                          row.get("pid"), row.get("outcome"))
    except Exception as e:
        logs.log.warning("the programs left by a killed server could not be swept: %r", e)


def parse_args(argv=None):
    """--transport stdio (default) | http, --port N (http; 0 = random), --new-token (rotate the remote token)."""
    p = argparse.ArgumentParser(prog="python -m visual_inspection_mcp",
                                description="visual-inspection MCP server (stdio by default; --transport http for remote "
                                            "mode, see help(\"remote\"))")
    p.add_argument("--transport", choices=("stdio", "http"), default=None,
                   help=f"stdio (default) or http (remote mode); also {remote.TRANSPORT_ENV}")
    p.add_argument("--port", type=int, default=None, help=f"http: the port on 127.0.0.1 (default random; also "
                                                         f"{remote.ENV['PORT']})")
    p.add_argument("--new-token", action="store_true", help="write a new remote bearer token to the data folder and exit")
    args, unknown = p.parse_known_args(argv)
    args.unknown = unknown
    transport = (args.transport or os.environ.get(remote.TRANSPORT_ENV) or "stdio").strip().lower()
    if transport in ("streamable-http", "streamable_http"):
        transport = "http"
    if transport not in ("stdio", "http"):
        p.error(f"{remote.TRANSPORT_ENV}={transport!r}: the transport is stdio or http")
    args.transport = transport
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.new_token:
        remote.rotate_token()
        return
    logs.setup("server")
    if args.unknown:
        logs.log.warning("ignored unknown command-line arguments: %s", args.unknown)
    tools = server.mcp._tool_manager.list_tools()
    logs.log.info("server start: %d tools, platform %s, clip folder %s, log level %s", len(tools), plat.name, HOME,
                  logs.state()["level"])
    if not plat.supported:
        logs.log.warning("this platform has no native window backend: headless browser pages and files work; native "
                         "windows, their capture and input are unavailable (status.features says so)")
    if not server.WRAPPED:
        logs.log.warning("tool calls are not logged: the per-call wrapper could not be installed at import")
    sweep_live_previews()
    store = server.store
    if store.restored or store.orphans_removed:
        logs.log.info("restart: found %d clip(s) left by an earlier server %s; removed %d orphan folder(s)",
                      len(store.restored), store.restored, len(store.orphans_removed))
    clean_up_after_a_killed_server()
    atexit.register(shutdown)
    try:
        if args.transport == "http":
            try:
                remote.serve(server.mcp, store, args.port)
            except (ValueError, OSError) as e:      # a setting or the port: say so plainly, and stop
                logs.log.error("remote mode could not start: %s", e)
                print(f"visual-inspection-mcp: remote mode could not start: {e}", file=sys.stderr)
                raise SystemExit(2) from None
        else:
            server.mcp.run("stdio")
    finally:
        shutdown()


if __name__ == "__main__":
    main()
