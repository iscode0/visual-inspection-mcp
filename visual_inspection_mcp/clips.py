"""Clip store: per-clip folders, frame time tables, TTL cleanup, keyframe time bases, decoding.

The folders on disk are the index. A clip is a folder ``c_<id>`` holding ``meta.json``; a folder that
is still being recorded holds ``.recording`` (the owner's process id) instead. Any server that starts,
and every running server's sweep, adopts clips that are still inside their time to live, deletes
expired ones, and deletes folders that no live process owns.

Only this tool's own folders are ever deleted: the name must be ``c_`` and 8 hex digits, and the folder
must hold something this tool wrote (the ``.visual-inspection`` tag every new folder gets, a ``.recording``
marker, or a ``meta.json`` whose id is the folder's name). Anything else in the clip folder is left alone.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from . import config, files
from .errors import ClipError
from .errors import UsageError
from .ffmpeg import last_line, need_tool, passthrough_args, run_tool
from .platform import plat

HOME = config.clips_dir()    # stored captures and recordings (see config.py for the settings that move it)
START_DIR = Path.cwd()       # relative paths given by callers are resolved against this
MARKER = ".recording"
OWNED = ".visual-inspection"         # written into every folder this tool makes: only such folders are ever deleted
HOME_TAG = ".visual-inspection-clips"   # written into the clip folder itself; the reaper refuses a folder without it
CLIP_NAME = re.compile(r"c_[0-9a-f]{8}")
ORPHAN_GRACE_S = 120.0       # a folder with neither meta.json nor a marker is left alone this long
MAX_IMPORT_FRAMES = 200_000  # an imported video's frame table is read whole: longer files are refused
PROBE_TIMEOUT_S = 120.0


def user_path(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else START_DIR / p


DEFAULT_TTL_S = 600.0
MIN_TTL_S = 30.0
MAX_TTL_S = 24 * 3600.0      # the reaper waits for the last expiry, so a time to live has an upper limit


def clamp_ttl(ttl_s) -> float:
    """A caller's time to live as a number inside MIN_TTL_S..MAX_TTL_S (None, 0 or nonsense: the default)."""
    try:
        v = float(ttl_s)
    except (TypeError, ValueError):
        return DEFAULT_TTL_S
    if not np.isfinite(v) or v <= 0:
        return DEFAULT_TTL_S
    return min(MAX_TTL_S, max(MIN_TTL_S, v))


IDLE_GAP_MS = 100.0      # a gap between frames longer than this counts as idle (the window did not redraw)


def activity(t_video, i0: int = 0, i1: int | None = None) -> dict:
    """Frame-rate facts for frames i0..i1 of a time table, with idle time kept apart.

    Windows Graphics Capture delivers a frame only when the window redraws, so frames divided by
    seconds mostly measures how long the window sat still. Intervals longer than IDLE_GAP_MS are
    counted as idle; the rest are "active", and fps_active is the frame rate inside them.
    """
    t = np.asarray(t_video, float)[i0:(None if i1 is None else i1 + 1)]
    out = {"fps_active": None, "fps_overall": None, "active_s": 0.0, "idle_s": 0.0, "idle_share": None,
           "idle_gaps": 0, "longest_idle_ms": None, "idle_gap_threshold_ms": IDLE_GAP_MS}
    if len(t) < 2:
        return out
    dt = np.diff(t)
    span = float(t[-1] - t[0])
    idle = dt > IDLE_GAP_MS / 1000
    act = float(dt[~idle].sum())
    out.update(fps_overall=round((len(t) - 1) / span, 2) if span > 0 else None,
               fps_active=round(float((~idle).sum()) / act, 2) if act > 0 else None,
               active_s=round(act, 3), idle_s=round(span - act, 3),
               idle_share=round((span - act) / span, 3) if span > 0 else None,
               idle_gaps=int(idle.sum()),
               longest_idle_ms=round(float(dt[idle].max()) * 1000, 1) if idle.any() else None)
    return out


def iso(wall: float | None) -> str | None:
    """Epoch seconds -> local ISO 8601 with milliseconds and UTC offset."""
    if wall is None or not np.isfinite(wall):
        return None
    return dt.datetime.fromtimestamp(float(wall)).astimezone().isoformat(timespec="milliseconds")


def parse_wall(value, day_of: float | None = None) -> float:
    """Wall-clock value -> epoch seconds.

    Accepts epoch seconds or milliseconds (number), ISO 8601 (naive = local time),
    or a local time of day "H:MM:SS(.fff)" on the day the clip was recorded.
    """
    if isinstance(value, (int, float)):
        return float(value) / 1000.0 if value > 1e11 else float(value)
    s = str(value).strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return parse_wall(float(s))
    m = re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)", s)
    if m:
        if day_of is None:
            raise ClipError("a time of day needs a clip with wall-clock times")
        # the day that puts this time of day nearest the clip: a clip that starts at 23:59:50 has its
        # "00:00:05" on the next day
        base = dt.datetime.fromtimestamp(day_of).replace(hour=0, minute=0, second=0, microsecond=0)
        of_day = dt.timedelta(hours=int(m[1]), minutes=int(m[2]), seconds=float(m[3]))
        days = [(base + dt.timedelta(days=k) + of_day).timestamp() for k in (-1, 0, 1)]
        return min(days, key=lambda t: abs(t - day_of))
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError as e:
        raise UsageError.about("keyframes", f"cannot parse wall-clock time {value!r}: use epoch, ISO 8601 or H:MM:SS.fff") from e


class Clip:
    """A recording: a video file whose frame i has time ``t_video[i]`` (s) and ``t_wall[i]`` (epoch s or NaN)."""

    def __init__(self, clip_id: str, folder: Path, video: Path, owned_video: bool, width: int, height: int,
                 t_video: np.ndarray, t_wall: np.ndarray, source: dict, health: dict,
                 marks: dict | None = None, states: list | None = None, keep: bool = False,
                 ttl_s: float = DEFAULT_TTL_S, created: float | None = None):
        self.id, self.folder, self.video, self.owned_video = clip_id, Path(folder), Path(video), owned_video
        self.width, self.height = width, height
        self.t_video = np.asarray(t_video, float)
        self.t_wall = np.asarray(t_wall, float)
        self.source, self.health = source, health
        self.marks = marks or {}       # name -> epoch seconds
        self.states = states or []     # [wall, minimized(0/1), occluded 0..1, exists(0/1)]
        self.keep, self.ttl_s = keep, ttl_s
        self.created = created or time.time()
        self.expires = time.time() + ttl_s      # wall clock: it is stored on disk and shared between servers
        self.feed: dict | None = None           # a frames feed this clip was made from (feeds/): its name and clock
        self._save_lock = threading.Lock()

    # ---- basic facts
    @property
    def n(self) -> int:
        return len(self.t_video)

    @property
    def duration(self) -> float:
        return float(self.t_video[-1]) if self.n else 0.0

    @property
    def has_wall(self) -> bool:
        return self.n > 0 and bool(np.isfinite(self.t_wall[0]))

    @property
    def nominal_interval(self) -> float:
        fps = self.source.get("fps") or 0
        if fps:
            return 1.0 / fps
        return float(np.median(np.diff(self.t_video))) if self.n > 1 else 1 / 60

    def frame_at(self, t_video: float) -> int:
        """Index of the frame on screen at ``t_video``: the last frame at or before it (clamped)."""
        i = int(np.searchsorted(self.t_video, t_video + 1e-9, side="right")) - 1
        return min(max(i, 0), self.n - 1)

    def wall_of_video(self, t_video: float) -> float | None:
        return float(self.t_wall[0] + t_video) if self.has_wall else None

    def video_of_wall(self, wall: float) -> float:
        if not self.has_wall:
            raise ClipError("this clip has no wall-clock times (imported without wall_start)")
        return wall - float(self.t_wall[0])

    def summary(self) -> dict:
        return {
            "capture_id": self.id, "frames": self.n, "duration_s": round(self.duration, 3),
            "size": [self.width, self.height],
            "wall_start": iso(self.t_wall[0]) if self.has_wall else None,
            "wall_end": iso(self.t_wall[-1]) if self.has_wall else None,
            "marks": {k: {"wall": iso(v), "video_s": round(v - float(self.t_wall[0]), 4) if self.has_wall else None}
                      for k, v in self.marks.items()},
            "source": self.source, "keep": self.keep,
            "expires_in_s": None if self.keep else round(self.expires - time.time(), 1),
            "folder": str(self.folder),
            **({"feed": self.feed} if self.feed else {}),
        }

    # ---- persistence
    def save(self) -> None:
        """Write the clip's record. Safe to call from several threads and beside another server's reads:
        each file is written whole under a name of its own and then swapped in (files.write_atomic), and the frame table, which
        never changes, is written once."""
        with self._save_lock:
            frames = self.folder / "frames.npy"
            if not getattr(self, "_frames_written", False) or not frames.exists():
                files.write_atomic(frames, lambda fh: np.save(fh, np.stack([self.t_video, self.t_wall], 1)))
                self._frames_written = True
            meta = {"id": self.id, "video": str(self.video), "owned_video": self.owned_video,
                    "width": self.width, "height": self.height, "source": self.source, "health": self.health,
                    "marks": self.marks, "states": self.states, "keep": self.keep, "ttl_s": self.ttl_s,
                    "created": self.created, "expires": self.expires}
            if self.feed:
                meta["feed"] = self.feed
            files.write_atomic(self.folder / "meta.json", json.dumps(meta))
            (self.folder / MARKER).unlink(missing_ok=True)
            self._written = (self.keep, self.expires)      # what this process last put on disk

    @classmethod
    def load(cls, folder: Path) -> "Clip":
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        fr = np.load(folder / "frames.npy")
        c = cls(meta["id"], folder, Path(meta["video"]), meta["owned_video"], meta["width"], meta["height"],
                fr[:, 0], fr[:, 1], meta["source"], meta["health"], meta["marks"], meta["states"],
                meta["keep"], meta["ttl_s"], meta["created"])
        if meta["id"] != Path(folder).name:
            raise ClipError(f"{folder} holds the record of another clip ({meta['id']!r})")
        c.expires = meta["expires"]
        c.feed = meta.get("feed")
        c._written = (c.keep, c.expires)
        c._frames_written = True
        return c


    # ---- decoding
    def decode(self, indices: list[int] | None = None):
        """Yield (frame_index, BGR ndarray) in order; ``indices`` limits output to those frames."""
        if not self.video.is_file():
            raise ClipError(f"the video file of clip {self.id} is gone ({self.video}): it was moved or deleted "
                            "after the clip was made. Import or record it again.")
        # -noautorotate: frames come in the stream's own size, which is the size this clip recorded
        cmd = [need_tool("ffmpeg", "reading a clip's frames"), "-hide_banner", "-loglevel", "error", "-noautorotate",
               "-i", str(self.video), "-an"]
        wanted = None
        if indices is not None:
            wanted = sorted(set(int(i) for i in indices if 0 <= i < self.n))
            if not wanted:
                return
            lo, hi = wanted[0], wanted[-1]
            cmd += ["-vf", f"select=between(n\\,{lo}\\,{hi})"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", *passthrough_args(), "-"]
        size = self.width * self.height * 3
        err = tempfile.TemporaryFile()             # a file, not a pipe: nothing to fill up and block on
        try:
            p = run_tool(cmd, "reading a clip's frames", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
        except BaseException:
            err.close()
            raise
        want = set(wanted) if wanted is not None else None
        i = wanted[0] if wanted is not None else 0
        given, ended = 0, False
        try:
            while True:
                buf = p.stdout.read(size)
                if len(buf) < size:
                    ended = True
                    break
                if want is None or i in want:
                    given += 1
                    yield i, np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3)
                i += 1
                if wanted is not None and i > wanted[-1]:
                    ended = True
                    break
        finally:
            p.stdout.close()
            p.kill()
            p.wait()
            try:
                err.seek(0)
                said = last_line(err.read())
            finally:
                err.close()
        # only when the reader ran to the end (a caller that stopped early asked for no more)
        asked = len(wanted) if wanted is not None else (1 if self.n else 0)
        if ended and given < asked:
            raise ClipError(f"FFmpeg gave {given} of the {asked if wanted is not None else self.n} frame(s) asked of clip "
                            f"{self.id} ({self.video.name})" + (f": {said}" if said else
                                                                ": the file is shorter than its frame table, or unreadable"))


def load_record(folder: Path):
    """What a clip folder holds: a Clip, or an open or finished feed of events, values or audio (feeds/)."""
    try:
        meta = json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8"))
    except ValueError as e:
        raise ClipError(f"{folder} holds an unreadable record") from e
    if isinstance(meta, dict) and meta.get("record") == "feed":
        from .feeds.store import Feed
        return Feed.load(Path(folder), meta)
    return Clip.load(Path(folder))


def _dropped(record) -> None:
    """A record leaves the store (released, expired or deleted by hand): let it stop what it runs first (a
    feed's listener, its FFmpeg process, its encoder), so that nothing keeps its folder open."""
    stop = getattr(record, "on_drop", None)
    if stop is not None:
        try:
            stop()
        except Exception as e:      # a record that cannot stop cleanly must not stop the sweep
            logging.getLogger("visual_inspection_mcp").warning("closing %s on its removal failed: %r",
                                                               getattr(record, "id", "?"), e)

def resolve_keyframe(clip: Clip, key: dict, app_events: dict | None = None) -> dict:
    """Resolve a keyframe spec to video time. Exactly one key:

    {"video_s": 1.5} | {"wall": "13:10:31.8" | ISO | epoch} | {"mark": "name"} |
    {"app_event": "name", "occurrence": 0}  (needs an event log; see analysis.load_event_log)
    """
    if not isinstance(key, dict):
        raise UsageError.about("keyframes", "keyframe must be an object such as {\"video_s\": 1.5}")
    base = None
    if "video_s" in key:
        t, base = float(key["video_s"]), "video"
    elif "wall" in key:
        t, base = clip.video_of_wall(parse_wall(key["wall"], clip.t_wall[0] if clip.has_wall else None)), "wall"
    elif "mark" in key:
        if key["mark"] not in clip.marks:
            raise ClipError(f"no mark {key['mark']!r}; marks: {sorted(clip.marks)}")
        t, base = clip.video_of_wall(clip.marks[key["mark"]]), "mark"
    elif "app_event" in key:
        if key.get("feed"):          # an events feed: its times are on this tool's wall clock already
            from .feeds.store import events_by_name
            app_events = events_by_name(key["feed"])
            if not clip.has_wall:
                raise ClipError(f"capture {clip.id} has no wall-clock times (a file imported without wall_start), so "
                                "events of a feed cannot be placed on it")
        if not app_events:
            raise UsageError.about("keyframes", 'keyframe uses app_event but names no events feed ("feed": id) and no '
                                   "event_log was given")
        hits = app_events["by_name"].get(key["app_event"], [])
        k = int(key.get("occurrence", 0))
        if k >= len(hits):
            raise ClipError(f"event {key['app_event']!r} occurrence {k} not in the event log "
                            f"(names: {sorted(app_events['by_name'])[:20]})")
        # without wall-clock times the event log was mapped straight onto video time
        t, base = (clip.video_of_wall(hits[k]) if clip.has_wall else hits[k]), "app_event"
    else:
        raise UsageError.about("keyframes", "keyframe needs one of: video_s, wall, mark, app_event")
    f = clip.frame_at(t)
    out = {"time_base": base, "video_s": round(t, 4), "wall": iso(clip.wall_of_video(t)),
           "frame": f, "inside_clip": bool(-1e-6 <= t <= clip.duration + clip.nominal_interval)}
    mapping = (app_events or {}).get("mapping") or {} if base == "app_event" else {}
    if mapping.get("feed"):          # a feed's time against the capture's: say how well the two clocks agree
        out["feed"] = mapping["feed"]
        out["clock_error_ms"] = mapping.get("clock_error_ms")
    return out


class ClipStore:
    def __init__(self, home: Path = HOME, janitor: bool = True):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        try:
            (self.home / HOME_TAG).touch(exist_ok=True)
        except OSError:
            pass
        self.clips: dict[str, Clip] = {}
        self.lock = threading.RLock()
        self.restored: list[str] = []      # clips found on disk at start (left by an earlier server)
        self.orphans_removed: list[str] = []
        self.sweep()
        self.restored = sorted(self.clips)
        if janitor:
            threading.Thread(target=self._janitor, daemon=True).start()

    # ---- folders
    def new_folder(self, recording: bool = False) -> tuple[str, Path]:
        cid = "c_" + uuid.uuid4().hex[:8]
        folder = self.home / cid
        folder.mkdir(parents=True)
        (folder / OWNED).write_text(json.dumps({"pid": os.getpid(), "made": time.time()}), encoding="utf-8")
        if recording:      # owned by this process until the clip is saved
            (folder / MARKER).write_text(json.dumps({"pid": os.getpid(), "started": time.time()}), encoding="utf-8")
        return cid, folder

    def discard_folder(self, folder: Path) -> None:
        shutil.rmtree(folder, ignore_errors=True)

    @staticmethod
    def _ours(d: Path) -> bool:
        """The folder holds something this tool wrote. Without it the folder is never deleted, whatever
        its name: the clip folder may be one the user also keeps other things in."""
        return (d / OWNED).is_file() or (d / MARKER).is_file()

    def _is_orphan(self, d: Path, now: float) -> bool:
        """A clip folder of ours without meta.json that no live process is recording into."""
        if not self._ours(d):
            return False
        try:
            m = json.loads((d / MARKER).read_text(encoding="utf-8"))
            return not plat.pid_alive(int(m["pid"]))
        except FileNotFoundError:
            pass
        except Exception:
            return True
        try:        # no marker: a folder from an older version, or one caught between two steps
            return now - d.stat().st_mtime > ORPHAN_GRACE_S
        except OSError:
            return False

    # ---- clips
    def add(self, clip: Clip) -> Clip:
        with self.lock:
            clip.save()
            self.clips[clip.id] = clip
        return clip

    def get(self, clip_id: str, feed_ok: bool = False) -> Clip:
        """Fetch a clip and refresh its TTL (each use keeps it alive for another ttl_s). A feed that is not
        (yet) a video is refused unless ``feed_ok``: the tools that take a capture need frames."""
        self.sweep()
        with self.lock:
            c = self.clips.get(clip_id)
            if c is None:
                raise ClipError(f"unknown or expired clip {clip_id!r}; known: {sorted(self.clips)}")
            if not feed_ok and not isinstance(c, Clip):
                raise ClipError(c.not_a_video())
            c.expires = time.time() + c.ttl_s
            c.save()
            return c

    def touch(self, clip: Clip) -> None:
        """Renew a clip's time to live and write its record, under the store's lock."""
        with self.lock:
            clip.expires = time.time() + clip.ttl_s
            clip.save()

    def retain(self, clip_id: str, keep: bool | None, ttl_s: float | None) -> Clip:
        c = self.get(clip_id, feed_ok=True)
        with self.lock:
            if keep is not None:
                c.keep = bool(keep)
            if ttl_s is not None:
                c.ttl_s = clamp_ttl(ttl_s)
            c.expires = time.time() + c.ttl_s
            c.save()
        return c

    def release(self, clip_id: str) -> bool:
        with self.lock:
            c = self.clips.pop(clip_id, None)
        if c is None:
            return False
        _dropped(c)
        shutil.rmtree(c.folder, ignore_errors=True)
        return True

    def sweep(self) -> list[str]:
        """Bring memory in line with the disk, then delete what has expired or is owned by nobody.

        Returns the ids of expired clips that were deleted. Several servers may share one folder
        (two agent sessions, or a client that restarted its server), so the disk is re-read before
        anything is deleted: a clip another server used a moment ago carries a later expiry there.
        """
        now = time.time()
        removed: list[str] = []
        orphans = len(self.orphans_removed)
        with self.lock:
            try:
                dirs = [d for d in self.home.iterdir() if CLIP_NAME.fullmatch(d.name) and d.is_dir()]
            except OSError:
                dirs = []
            on_disk = set()
            for d in dirs:
                on_disk.add(d.name)
                if not (d / "meta.json").exists():
                    if d.name not in self.clips and self._is_orphan(d, now):
                        shutil.rmtree(d, ignore_errors=True)
                        self.orphans_removed.append(d.name)
                    continue
                mem = self.clips.get(d.name)
                if mem is not None and (mem.keep or mem.expires > now):
                    continue
                try:
                    disk = load_record(d)
                except Exception:
                    # Unreadable. It may be another server in the middle of a write, so it is left for a
                    # later sweep; only a folder of ours whose record has stayed unreadable goes.
                    try:
                        stale = now - (d / "meta.json").stat().st_mtime > ORPHAN_GRACE_S
                    except OSError:
                        stale = False
                    if mem is None and stale and self._ours(d):
                        shutil.rmtree(d, ignore_errors=True)
                        self.orphans_removed.append(d.name)
                    continue
                if mem is None and (disk.keep or disk.expires > now):
                    self.clips[d.name] = disk                     # left by an earlier or another server
                    continue
                if (mem is not None and (disk.keep, disk.expires) != getattr(mem, "_written", None)
                        and (disk.keep or disk.expires > now)):
                    # another server used this clip after we last wrote it: its later expiry stands
                    mem.keep, mem.ttl_s, mem.expires = disk.keep, disk.ttl_s, disk.expires
                    mem._written = (disk.keep, disk.expires)
                    continue
                gone = self.clips.pop(d.name, None)
                if gone is not None:
                    _dropped(gone)
                shutil.rmtree(d, ignore_errors=True)
                removed.append(d.name)
            for k in [k for k in self.clips if k not in on_disk]:  # deleted by another server or by hand
                _dropped(self.clips.pop(k))
        if removed or len(self.orphans_removed) > orphans:
            logging.getLogger("visual_inspection_mcp").info("sweep: deleted expired %s; orphan folders %s", removed,
                                                self.orphans_removed[orphans:])
        return removed

    def release_all(self, include_kept: bool = False) -> list[str]:
        self.sweep()
        with self.lock:
            ids = [k for k, c in self.clips.items() if include_kept or not c.keep]
        return [k for k in ids if self.release(k)]

    def _janitor(self) -> None:
        while True:
            time.sleep(15)
            try:
                self.sweep()
            except Exception:
                pass


def import_video(store: ClipStore, path: str, wall_start=None, keep: bool = False,
                 ttl_s: float = DEFAULT_TTL_S, into: tuple[str, Path] | None = None) -> Clip:
    """Register an existing video file as a clip. The file is referenced, never copied or deleted.
    ``into``: an id and folder made already (a feed's); a file inside that folder then belongs to the clip."""
    from . import policy
    src = policy.path(path, "read")
    if not src.is_file():
        raise ClipError(f"no such file: {path}")
    cmd = [need_tool("ffprobe", "importing a video"), "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time", "-of", "json", str(src)]
    # bytes, decoded here as UTF-8: ffprobe writes UTF-8 whatever the console code page is
    p = run_tool(cmd, "importing a video", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        raw, err = p.communicate(timeout=PROBE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        raise ClipError(f"ffprobe did not finish reading {src.name} within {PROBE_TIMEOUT_S:g} s: the file is too "
                        "long to import whole; cut the part you need first (ffmpeg -ss START -t SECONDS -c copy)") from None
    if p.returncode != 0:
        raise ClipError(f"ffprobe could not read {src.name}: {last_line(err) or 'no message'}")
    try:
        info = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError as e:
        raise ClipError(f"ffprobe gave no usable description of {src.name}") from e
    streams, frames = info.get("streams") or [], info.get("frames") or []
    if not streams or not streams[0].get("width") or not streams[0].get("height"):
        raise ClipError(f"{src.name} has no video stream (an audio-only or unknown file)")
    st = streams[0]
    if len(frames) == 0:
        raise ClipError("video has no frames")
    if len(frames) > MAX_IMPORT_FRAMES:
        raise ClipError(f"{src.name} has {len(frames)} frames; at most {MAX_IMPORT_FRAMES} can be imported. Cut the "
                        "part you need first (ffmpeg -ss START -t SECONDS -c copy)")
    num, _, den = (st.get("avg_frame_rate") or "0/1").partition("/")
    try:
        fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    except ValueError:
        fps = 0.0
    pts = np.full(len(frames), np.nan)
    for k, f in enumerate(frames):
        try:
            pts[k] = float(f.get("best_effort_timestamp_time"))
        except (TypeError, ValueError):       # "N/A" or missing
            pass
    missing = ~np.isfinite(pts)
    if missing.any():
        if fps <= 0:
            raise ClipError(f"{int(missing.sum())} frame(s) of {src.name} carry no timestamp and the file states no "
                            "frame rate, so frame times cannot be told; re-mux it (ffmpeg -i IN -c copy OUT.mkv)")
        if missing.all():
            pts = np.arange(len(frames)) / fps
        else:       # fill each gap from the last known time at the nominal rate
            first = int(np.flatnonzero(~missing)[0])
            for k in range(first - 1, -1, -1):
                pts[k] = pts[k + 1] - 1 / fps
            for k in range(first + 1, len(pts)):
                if missing[k]:
                    pts[k] = pts[k - 1] + 1 / fps
    t_video = pts - pts[0]
    w0 = parse_wall(wall_start) if wall_start is not None else float("nan")
    cid, folder = into or store.new_folder()
    owned = into is not None and os.path.normcase(str(src.parent)) == os.path.normcase(str(Path(folder).resolve()))
    try:
        clip = Clip(cid, folder, src, owned, int(st["width"]), int(st["height"]), t_video, w0 + t_video,
                    {"kind": "file", "path": str(src), "fps": round(fps, 3), "change_driven": False},
                    {"backend": "file", "fps_requested": None}, keep=keep, ttl_s=clamp_ttl(ttl_s))
        return store.add(clip)
    except BaseException:
        if into is None:
            store.discard_folder(folder)
        raise
