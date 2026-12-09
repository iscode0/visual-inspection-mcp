"""The Feed record and the feed tool's actions (open, close, status, sample).

A feed lives in a clip folder of its own (``c_<id>``) beside the captures. meta.json says what it is;
its samples are written in chunks (``s_00001.jsonl``: one ``[arrival, sender_t, payload]`` a line) as
they come, each chunk whole (files.write_atomic), so a restarted server finds them. Audio blocks are
kept as raw PCM chunks beside them; frames go to a video file through the same encoder recordings use,
and a frames feed becomes an ordinary video capture when it is closed, under the same capture_id.

The sample protocol (help("feeds.protocol")) is the same for every transport: one JSON object a line.

    {"t": 1.25, "x": 120.5, "y": 40}             values: numbers; t in the sender's clock (optional on arrival)
    {"t": 1.25, "name": "jump", "any": "field"}   events: a name, any other fields
    {"frame": {"t", "format", "width", "height", "bytes": N}} + N bytes      one picture
    {"audio": {"t", "rate", "channels", "format": "s16le" | "f32le", "bytes": N}} + N bytes   PCM
    {"sync": {"t": 1.25, "wall": 1765300000123}}  the sender's t and the local wall clock, read together
    {"ping": 7, "t": 1.25} -> {"pong": 7, "wall": ...}; then {"pong": 7, "t": 1.27}   a round trip
"""
from __future__ import annotations

import collections
import json
import logging
import math
import os
import secrets
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .. import files, policy, render, validate
from ..clips import Clip, ClipError, ClipStore, DEFAULT_TTL_S, activity, clamp_ttl, iso
from ..errors import UsageError
from ..platform import plat
from . import clock as clk

log = logging.getLogger("visual_inspection_mcp")

KINDS = ("frames", "audio", "events", "values")
TRANSPORTS = ("endpoint", "file", "ffmpeg")
CLOCKS = ("arrival", "sender")
LIMIT_KEYS = ("rate", "bytes_per_s", "total_bytes", "duration_s")
MB = 1 << 20
DEFAULT_LIMITS = {
    "events": {"rate": 2000, "bytes_per_s": 2 * MB, "total_bytes": 64 * MB, "duration_s": 1800},
    "values": {"rate": 2000, "bytes_per_s": 2 * MB, "total_bytes": 64 * MB, "duration_s": 1800},
    "frames": {"rate": 240, "bytes_per_s": 256 * MB, "total_bytes": 4096 * MB, "duration_s": 1800},
    "audio": {"rate": 1000, "bytes_per_s": 4 * MB, "total_bytes": 512 * MB, "duration_s": 1800},
}
MAX_LIMITS = {"rate": 20000, "bytes_per_s": 1024 * MB, "total_bytes": 16384 * MB, "duration_s": 4 * 3600}
MAX_LINE = 1 * MB                 # one JSON line (a sample, a descriptor, a batch)
MAX_BLOCK = {"frames": 64 * MB, "audio": 16 * MB}
MAX_SIDE = 8192
MAX_NAME = 200
FLUSH_EVERY_S = 1.0
FLUSH_SAMPLES = 2000
TOUCH_EVERY_S = 5.0               # traffic renews the time to live; meta.json is rewritten at most this often
PEEK_FRAMES = 4
STORE: ClipStore | None = None    # the server's store (bind)
FRAME_FORMATS = {"png": 0, "jpeg": 0, "jpg": 0, "bgr24": 3, "rgb24": 3, "bgra": 4, "rgba": 4, "gray8": 1}
_feeds_lock = threading.Lock()


def bind(store: ClipStore) -> None:
    global STORE
    STORE = store


def _store() -> ClipStore:
    if STORE is None:
        raise ClipError("feeds are not set up in this process (no capture store bound)")
    return STORE


class LimitHit(ClipError):
    """A sample refused by a cap. ``final``: the feed takes no more samples (total bytes, duration)."""

    def __init__(self, message: str, final: bool = False):
        super().__init__(message)
        self.final = final


class SampleError(ClipError):
    """One sample that is malformed; the connection carries on."""


def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------ the record

class Feed:
    record = "feed"

    def __init__(self, cid: str, folder: Path, name: str, kind: str, transport: dict, clock: dict, limits: dict,
                 keep: bool = False, ttl_s: float = DEFAULT_TTL_S, created: float | None = None):
        self.id, self.folder = cid, Path(folder)
        self.name, self.kind, self.transport, self.clock, self.limits = name, kind, transport, clock, limits
        self.keep, self.ttl_s = keep, ttl_s
        self.created = created or time.time()
        self.expires = time.time() + ttl_s
        self.opened = time.time()
        self.closed_at: float | None = None
        self.close_reason = ""
        self.stored_state = "open"
        self.owner = os.getpid()
        self.limit_hit = ""
        self.source_ended = ""
        self.counts = collections.Counter()
        self.token = ""                       # endpoint only; never written to disk or the log
        self.port: int | None = None
        self.sync: list[list[float]] = []     # [sender t s, wall s, uncertainty s]
        self.pings: dict = {}                 # ping id -> (sender t0, wall at arrival)
        self.samples: list = []               # [arrival wall, sender t s | None, payload]
        self.chunks = 0
        self.audio_fmt: dict | None = None
        self.frame_size: list[int] | None = None
        self.lock = threading.RLock()
        self._save_lock = threading.Lock()
        self._loaded = True
        self._unflushed = 0
        self._last_flush = time.monotonic()
        self._last_touch = 0.0
        self._pcm: list[bytes] = []
        self._peek: collections.deque = collections.deque(maxlen=PEEK_FRAMES)
        self._enc: subprocess.Popen | None = None
        self._enc_error = ""
        self._win = [0.0, 0, 0]              # rate window: start (monotonic), samples, bytes
        self._last_limit_log = 0.0
        self._mapping = None
        self._mapping_n = -1
        self.reader = None                   # an FFmpeg reader (sources.py)
        self.listener = None                 # the endpoint listener (endpoint.py)
        self.dropped = False
        self.file_mode = False
        self._written = (keep, self.expires)

    # ---- the store's side of a record
    @property
    def state(self) -> str:
        if self.stored_state == "open" and self.owner != os.getpid():
            return "open_in_another_server" if plat.pid_alive(self.owner) else "interrupted"
        return self.stored_state

    @property
    def is_open(self) -> bool:
        return self.stored_state == "open" and self.owner == os.getpid()

    def meta(self) -> dict:
        return {"record": "feed", "id": self.id, "name": self.name, "kind": self.kind, "transport": self.transport,
                "clock": self.clock, "limits": self.limits, "keep": self.keep, "ttl_s": self.ttl_s,
                "created": self.created, "expires": self.expires, "opened": self.opened, "closed_at": self.closed_at,
                "close_reason": self.close_reason, "state": self.stored_state, "owner": self.owner,
                "limit_hit": self.limit_hit, "source_ended": self.source_ended, "counts": dict(self.counts),
                "sync": self.sync, "chunks": self.chunks, "audio_fmt": self.audio_fmt, "frame_size": self.frame_size,
                "port": self.port}

    def save(self) -> None:
        if self.dropped:
            return
        with self._save_lock:
            files.write_atomic(self.folder / "meta.json", json.dumps(self.meta()))
            self._written = (self.keep, self.expires)

    @classmethod
    def load(cls, folder: Path, meta: dict) -> "Feed":
        if meta.get("id") != Path(folder).name:
            raise ClipError(f"{folder} holds the record of another feed ({meta.get('id')!r})")
        f = cls(meta["id"], folder, meta["name"], meta["kind"], meta["transport"], meta["clock"], meta["limits"],
                meta["keep"], meta["ttl_s"], meta["created"])
        f.expires, f.opened, f.closed_at = meta["expires"], meta["opened"], meta.get("closed_at")
        f.close_reason, f.stored_state, f.owner = meta.get("close_reason", ""), meta["state"], meta["owner"]
        f.limit_hit, f.source_ended = meta.get("limit_hit", ""), meta.get("source_ended", "")
        f.counts.update(meta.get("counts") or {})
        f.sync, f.chunks = meta.get("sync") or [], meta.get("chunks", 0)
        f.audio_fmt, f.frame_size, f.port = meta.get("audio_fmt"), meta.get("frame_size"), meta.get("port")
        f._loaded = False                    # the samples are read when first needed
        f._written = (f.keep, f.expires)
        return f

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self.lock:
            if self._loaded:
                return
            rows = []
            for k in range(1, self.chunks + 1):
                p = self.folder / f"s_{k:05d}.jsonl"
                try:
                    rows += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
                except (OSError, ValueError):
                    continue
            self.samples = rows
            self._loaded = True

    def summary(self) -> dict:
        out = {"capture_id": self.id, "feed": {"name": self.name, "kind": self.kind, "state": self.state,
                                               "transport": self.transport.get("type")},
               "keep": self.keep, "expires_in_s": None if self.keep else round(self.expires - time.time(), 1),
               "folder": str(self.folder)}
        if self.is_open and self.port:
            out["feed"]["port"] = self.port
        return out

    def not_a_video(self) -> str:
        if self.kind == "frames" and self.is_open:
            return (f"{self.id} is a frames feed that is still open: feed(action=\"close\", id=\"{self.id}\") makes it "
                    "a video capture that every video and screenshot tool accepts (same capture_id)")
        return (f"{self.id} is {('an' if self.kind[0] in 'ae' else 'a')} {self.kind} feed, not a video. Use it in "
                f"compare_feeds, as keyframes {{\"app_event\": name, \"feed\": \"{self.id}\"}} (events), as track_motion "
                f"trace {{\"feed\": \"{self.id}\"}} (values), or look with feed(action=\"sample\")")

    def touch(self) -> None:
        """Traffic renews the time to live, as a tool's use does; the record is rewritten now and then."""
        self.expires = time.time() + self.ttl_s
        now = time.monotonic()
        if now - self._last_touch > TOUCH_EVERY_S:
            self._last_touch = now
            try:
                self.save()
            except OSError:
                pass

    def on_drop(self) -> None:
        """The store lets go of this feed (expired, released, or its folder deleted): stop what runs."""
        was_open = self.is_open
        self.dropped = True                  # nothing is written into the folder from here on
        if was_open:
            self._stop_inputs(f"the feed was removed from the store ({'released' if self.keep else 'expired or released'})")
            self._end_encoder(kill=True)
            self.stored_state, self.closed_at = "closed", time.time()
            self.close_reason = self.close_reason or "removed from the store"
            log.info("feed %s (%s) closed: removed from the store (expired or released)", self.id, self.name)

    # ---- clock
    def mapping(self) -> clk.Mapping:
        """The current mapping of this feed's clock onto the wall clock (recomputed as samples arrive)."""
        self._ensure_loaded()
        with self.lock:
            key = (len(self.samples), len(self.sync))
            if self._mapping is not None and self._mapping_n == key:
                return self._mapping
            ta = np.array([s[0] for s in self.samples], float)
            ts = np.array([np.nan if s[1] is None else s[1] for s in self.samples], float)
            if self.clock["mode"] == "arrival":
                j = clk.jitter(ta, ts if np.isfinite(ts).sum() >= 3 else None)
                err = j.get("error_ms")
                m = clk.Mapping("arrival", 0.0, 0.0, 0.0, None if err is None else err / 1000, 0, None,
                                "stamped on arrival: ordering is exact, absolute time is late by the transport's "
                                "latency (not measured)", jitter=j)
            elif self.clock.get("epoch"):
                lat = ta - ts
                ok = np.isfinite(lat) & (self.transport.get("type") != "file")      # a file has no arrival times
                res = 0.001 if self.clock.get("unit") == "ms" else 0.0001
                m = clk.Mapping("epoch", 0.0, 0.0, 0.0, res + clk.MIN_ERROR_S, 0, None,
                                "the sender's t is the local wall clock",
                                arrival_minus_t_ms=None if not ok.any() else
                                {"median": round(float(np.median(lat[ok])) * 1000, 3),
                                 "min": round(float(lat[ok].min()) * 1000, 3)})
                if ok.any() and float(np.median(lat[ok])) < -0.002:
                    m.note += ("; WARNING: samples arrive before their own time stamps, so t is not the local "
                               "wall clock: open the feed with a sender clock and sync points instead")
            else:
                m = clk.fit(self.sync) or clk.envelope(ta, ts) or clk.Mapping(
                    "none", 0.0, 0.0, 0.0, None, 0, None, "no samples and no sync points yet")
            self._mapping, self._mapping_n = m, key
            return m

    def walls(self) -> np.ndarray:
        """Each sample's time on the wall clock (epoch s)."""
        m = self.mapping()
        with self.lock:
            if self.clock["mode"] == "arrival":
                return np.array([s[0] for s in self.samples], float)
            ts = np.array([np.nan if s[1] is None else s[1] for s in self.samples], float)
        return m.wall(ts)

    def clock_info(self) -> dict:
        m = self.mapping()
        return {"mode": self.clock["mode"], **({"unit": self.clock.get("unit", "s")} if self.clock["mode"] == "sender" else {}),
                **({"epoch": True} if self.clock.get("epoch") else {}), **m.describe()}

    # ---- limits
    def _admit(self, nbytes: int) -> None:
        """Count one sample of ``nbytes`` against the caps, or refuse it."""
        with self.lock:                      # several connections may feed one feed
            self._admit_locked(nbytes)

    def _admit_locked(self, nbytes: int) -> None:
        if not self.is_open:
            raise LimitHit(f"feed {self.id} is {self.state}: it takes no samples", final=True)
        if self.limit_hit:
            raise LimitHit(self.limit_hit, final=True)
        lim = self.limits
        if time.time() - self.opened > lim["duration_s"]:
            self._hit(f"feed {self.id} reached its duration cap (limits.duration_s {lim['duration_s']:g} s): it takes no "
                      "more samples. Close it and open a new feed (a larger limits.duration_s is allowed up to "
                      f"{MAX_LIMITS['duration_s']:g} s)")
        if self.counts["bytes"] + nbytes > lim["total_bytes"]:
            self._hit(f"feed {self.id} reached its total size cap (limits.total_bytes {lim['total_bytes']} bytes): it "
                      "takes no more samples. Close it and open a new feed (a larger limits.total_bytes is allowed "
                      f"up to {MAX_LIMITS['total_bytes']})")
        if self.file_mode:                   # a file is read at once: only its size counts
            self.counts["bytes"] += nbytes
            return
        now = time.monotonic()
        w = self._win
        if now - w[0] >= 1.0:
            w[0], w[1], w[2] = now, 0, 0
        if w[1] + 1 > lim["rate"] or w[2] + nbytes > lim["bytes_per_s"]:
            self.counts["rate_limited"] += 1
            what = (f"limits.rate {lim['rate']:g} samples/s" if w[1] + 1 > lim["rate"]
                    else f"limits.bytes_per_s {lim['bytes_per_s']} bytes/s")
            if now - self._last_limit_log > 5.0:
                self._last_limit_log = now
                log.warning("feed %s (%s): rate limit hit (%s); %d sample(s) refused so far", self.id, self.name, what,
                            self.counts["rate_limited"])
            raise LimitHit(f"rate limit: feed {self.id} takes at most {what}; this sample was dropped")
        w[1] += 1
        w[2] += nbytes
        self.counts["bytes"] += nbytes

    def _hit(self, message: str) -> None:
        self.limit_hit = message
        log.warning("feed %s (%s): %s", self.id, self.name, message.split(":")[0])
        try:
            self.save()
        except OSError:
            pass
        raise LimitHit(message, final=True)

    # ---- samples
    def _sender_t(self, obj: dict, required: bool) -> float | None:
        t = obj.get("t")
        if t is None:
            if required:
                raise SampleError('a sample needs "t" (the sender\'s time) on a feed with clock "sender"')
            return None
        v = _num(t)
        if v is None:
            raise SampleError(f'"t" must be a finite number, not {t!r}')
        return v / 1000.0 if self.clock.get("unit") == "ms" else v

    def handle(self, obj, ta: float, nbytes: int, read_block=None) -> dict | None:
        """One JSON object of the protocol, which arrived at wall time ``ta``. Returns a reply for the sender
        (pongs) or None. Raises SampleError / LimitHit for a sample that is refused."""
        if not isinstance(obj, dict):
            raise SampleError(f"each sample is a JSON object, not {type(obj).__name__}")
        if "ping" in obj:
            t0 = self._sender_t(obj, False)
            with self.lock:
                if len(self.pings) > 1000:
                    self.pings.pop(next(iter(self.pings)))
                self.pings[str(obj["ping"])] = (t0, ta)
            return {"pong": obj["ping"], "wall": round(ta * 1000, 3)}
        if "pong" in obj:
            t1 = self._sender_t(obj, True)
            with self.lock:
                got = self.pings.pop(str(obj["pong"]), None)
                if got is None or got[0] is None:
                    raise SampleError(f"pong {obj['pong']!r} answers no ping with a \"t\" that this feed saw")
                t0, w = got
                if t1 < t0:
                    raise SampleError("pong t is before its ping's t")
                self.sync.append([(t0 + t1) / 2, w, (t1 - t0) / 2])
                self.counts["sync"] += 1
            return None
        if "sync" in obj:
            s = obj["sync"]
            if not isinstance(s, dict):
                raise SampleError('sync is {"t": sender time, "wall": epoch ms or s, "err_ms": 1}')
            t = self._sender_t(s, True)
            w = _num(s.get("wall"))
            if w is None:
                raise SampleError('sync needs "wall": the same computer\'s wall clock (epoch, ms or s) when t was read')
            w = w / 1000.0 if w > 1e11 else w
            e = _num(s.get("err_ms"))
            e = (1.0 if e is None else max(e, 0.0)) / 1000.0
            with self.lock:
                self.sync.append([t, w, e])
                self.counts["sync"] += 1
            return None
        need_t = self.clock["mode"] == "sender"
        if "frame" in obj or "audio" in obj:
            what = "frame" if "frame" in obj else "audio"
            d = obj[what]
            if not isinstance(d, dict):
                raise SampleError(f'{what} is a descriptor object: {{"t", ..., "bytes": N}}')
            n = validate.integer(d.get("bytes"), f"{what}.bytes", 1, MAX_BLOCK["frames" if what == "frame" else "audio"])
            if read_block is None:
                raise SampleError(f"a {what} needs its {n} bytes after the descriptor line")
            data = read_block(n)            # read before anything is refused: the stream stays in step
            if self.kind != ("frames" if what == "frame" else "audio"):
                raise SampleError(f"feed {self.id} is a {self.kind} feed; it takes no {what} blocks")
            t = self._sender_t(d, need_t)
            self._admit(n + nbytes)
            if what == "frame":
                self._frame(d, data, ta, t)
            else:
                self._audio(d, data, ta, t)
            self.counts["accepted"] += 1
            self.touch()
            return None
        if self.kind in ("frames", "audio"):
            raise SampleError(f'feed {self.id} is a {self.kind} feed: send {{"{self.kind[:-1] if self.kind == "frames" else "audio"}": '
                              '{..., "bytes": N}} followed by the bytes')
        t = self._sender_t(obj, need_t)
        if self.kind == "events":
            name = obj.get("name")
            if not isinstance(name, str) or not name or len(name) > MAX_NAME:
                raise SampleError(f'an event needs "name": a string of 1 to {MAX_NAME} characters')
            payload = {k: v for k, v in obj.items() if k != "t"}
        else:
            payload = {}
            for k, v in obj.items():
                if k == "t":
                    continue
                x = _num(v)
                if x is None:
                    self.counts["ignored_fields"] += 1
                else:
                    payload[str(k)[:MAX_NAME]] = x
            if not payload:
                raise SampleError('a values sample needs at least one number besides "t", e.g. {"t": 1.2, "x": 40}')
        self._admit(nbytes)
        self._add([round(ta, 6), t, payload])
        self.counts["accepted"] += 1
        self.touch()
        return None

    def _add(self, row: list) -> None:
        self._ensure_loaded()
        with self.lock:
            self.samples.append(row)
            self._unflushed += 1
            if self._unflushed >= FLUSH_SAMPLES or time.monotonic() - self._last_flush > FLUSH_EVERY_S:
                self._flush()

    def _flush(self) -> None:
        """Write the samples (and PCM) that came since the last flush, as new chunk files."""
        with self.lock:
            if self.dropped or not self._unflushed:
                self._last_flush = time.monotonic()
                return
            rows = self.samples[len(self.samples) - self._unflushed:]
            k = self.chunks + 1
            try:
                files.write_atomic(self.folder / f"s_{k:05d}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
                if self._pcm:
                    files.write_atomic(self.folder / f"a_{k:05d}.pcm", b"".join(self._pcm))
            except OSError as e:
                log.warning("feed %s: writing samples failed: %r", self.id, e)
                return
            self._pcm = []
            self.chunks = k
            self._unflushed = 0
            self._last_flush = time.monotonic()
            try:
                self.save()
            except OSError:
                pass

    # ---- frames and audio
    def _frame(self, d: dict, data: bytes, ta: float, t: float | None) -> None:
        fmt = str(d.get("format", "png")).lower()
        if fmt not in FRAME_FORMATS:
            raise SampleError(f"frame.format must be one of {', '.join(FRAME_FORMATS)}, not {fmt!r}")
        ch = FRAME_FORMATS[fmt]
        if ch == 0:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise SampleError(f"the frame's {len(data)} bytes are not a readable {fmt.upper()} image")
        else:
            w = validate.integer(d.get("width"), "frame.width", 1, MAX_SIDE)
            h = validate.integer(d.get("height"), "frame.height", 1, MAX_SIDE)
            if len(data) != w * h * ch:
                raise SampleError(f"a {fmt} frame of {w}x{h} is {w * h * ch} bytes, not {len(data)}")
            a = np.frombuffer(data, np.uint8).reshape(h, w, ch) if ch > 1 else np.frombuffer(data, np.uint8).reshape(h, w)
            img = {"bgr24": lambda: a, "rgb24": lambda: cv2.cvtColor(a, cv2.COLOR_RGB2BGR),
                   "bgra": lambda: cv2.cvtColor(a, cv2.COLOR_BGRA2BGR), "rgba": lambda: cv2.cvtColor(a, cv2.COLOR_RGBA2BGR),
                   "gray8": lambda: cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)}[fmt]()
        self.put_frame(img, ta, t)

    def put_frame(self, img: np.ndarray, ta: float, t: float | None) -> None:
        """One BGR picture into the feed's video, in arrival order."""
        if img.shape[0] > MAX_SIDE or img.shape[1] > MAX_SIDE:
            raise SampleError(f"a frame may be at most {MAX_SIDE} px on a side")
        with self.lock:
            if self._enc_error:
                raise LimitHit(f"feed {self.id} cannot store frames: {self._enc_error}", final=True)
            if self.frame_size is None:
                h, w = img.shape[:2]
                self.frame_size = [max(2, w // 2 * 2), max(2, h // 2 * 2)]
            w, h = self.frame_size
            if (img.shape[1], img.shape[0]) != (w, h):
                if (img.shape[1] // 2 * 2, img.shape[0] // 2 * 2) == (w, h):
                    img = img[:h, :w]
                else:
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                    self.counts["resized_frames"] += 1
            img = np.ascontiguousarray(img)
            try:
                if self._enc is None:
                    from ..capture import _start_encoder
                    self._enc = _start_encoder(self.folder / "feed.mkv", w, h, 30.0)
                self._enc.stdin.write(img.data)
            except (OSError, ValueError, ClipError) as e:
                self._enc_error = str(e) if isinstance(e, ClipError) else f"the encoder stopped ({e!r})"
                raise LimitHit(f"feed {self.id} cannot store frames: {self._enc_error}", final=True) from e
            self._peek.append((ta, t, img))       # the latest few, for feed(action="sample")
            self._add([round(ta, 6), t, {"i": self.counts["frames"]}])
            self.counts["frames"] += 1

    def ingest(self, put, nbytes: int, *args) -> bool:
        """A frame or an audio block from a reader of this process (sources.py), counted against the caps
        like one from the endpoint. False when it was refused; a final refusal stops the reader."""
        try:
            self._admit(nbytes)
            put(*args)
        except LimitHit as e:
            if e.final:
                raise
            return False
        self.counts["accepted"] += 1
        self.touch()
        return True

    def _audio(self, d: dict, data: bytes, ta: float, t: float | None) -> None:
        fmt = str(d.get("format", "s16le")).lower()
        if fmt not in ("s16le", "f32le"):
            raise SampleError(f'audio.format must be "s16le" or "f32le", not {fmt!r}')
        rate = validate.integer(d.get("rate"), "audio.rate", 1000, 384000)
        chans = validate.integer(d.get("channels"), "audio.channels", 1, 16, default=1)
        width = 2 if fmt == "s16le" else 4
        if len(data) % (width * chans):
            raise SampleError(f"audio of {chans} channel(s) in {fmt} comes in whole frames of {width * chans} bytes; "
                              f"{len(data)} bytes is not")
        if fmt == "f32le":
            data = (np.clip(np.frombuffer(data, "<f4"), -1, 1) * 32767).astype("<i2").tobytes()
        self.put_audio(data, rate, chans, ta, t)

    def put_audio(self, pcm16: bytes, rate: int, chans: int, ta: float, t: float | None) -> None:
        with self.lock:
            if self.audio_fmt is None:
                self.audio_fmt = {"rate": rate, "channels": chans, "format": "s16le"}
            elif (self.audio_fmt["rate"], self.audio_fmt["channels"]) != (rate, chans):
                raise SampleError(f"feed {self.id} carries {self.audio_fmt['channels']} channel(s) at {self.audio_fmt['rate']} Hz; "
                                  f"a block of {chans} at {rate} Hz cannot join it")
            n = len(pcm16) // (2 * chans)
            self._pcm.append(pcm16)
            a = np.frombuffer(pcm16, "<i2").astype(np.float32) / 32768.0
            peak = float(np.abs(a).max()) if len(a) else 0.0
            rms = float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0
            self._add([round(ta, 6), t, {"n": n, "peak": round(peak, 4), "rms": round(rms, 5)}])
            self.counts["audio_frames"] += n

    # ---- ending
    def _stop_inputs(self, why: str) -> None:
        src, self.reader = self.reader, None
        if src is not None:
            src.stop()
        if self.listener is not None:
            from . import endpoint
            endpoint.detach(self, why)

    def _end_encoder(self, kill: bool = False) -> None:
        enc, self._enc = self._enc, None
        if enc is None:
            return
        try:
            if kill:
                enc.kill()
            # communicate() closes stdin itself; closing it first makes POSIX communicate() raise ValueError
            # on the closed pipe before waiting, so the file was never finished there.
            err = enc.communicate(timeout=30)[1]
            if enc.returncode != 0 and not kill:
                from ..ffmpeg import last_line
                self._enc_error = self._enc_error or (last_line(err) or f"FFmpeg ended with code {enc.returncode}")
        except (OSError, ValueError, subprocess.TimeoutExpired):
            try:
                enc.kill()
                enc.communicate(timeout=5)
            except Exception:
                pass

    def close(self, reason: str = "closed by the caller"):
        """Stop the inputs, write what is left, and (frames) make the video capture. Returns the record that
        stands under this capture_id afterwards: this feed, or the Clip a frames feed became."""
        if not self.is_open:
            if self.state == "open_in_another_server":
                raise ClipError(f"feed {self.id} belongs to another running server (process {self.owner}); close it there")
            return self
        self._stop_inputs(reason)
        with self.lock:
            self._flush()
            self.stored_state, self.closed_at, self.close_reason = "closed", time.time(), reason
            self.pings.clear()
        log.info("feed %s (%s, %s over %s) closed: %s; %d sample(s), %d byte(s), %d refused by rate limit", self.id,
                 self.name, self.kind, self.transport.get("type"), reason, self.counts["accepted"], self.counts["bytes"],
                 self.counts["rate_limited"])
        if self.kind == "frames":
            return self._to_clip()
        if self.kind == "audio":
            self._write_wav()
        self.save()
        return self

    def _write_wav(self) -> None:
        import wave
        if not self.audio_fmt:
            return
        parts = sorted(self.folder.glob("a_*.pcm"))

        def write(fh):
            with wave.open(fh, "wb") as w:
                w.setnchannels(self.audio_fmt["channels"])
                w.setsampwidth(2)
                w.setframerate(self.audio_fmt["rate"])
                for p in parts:
                    w.writeframes(p.read_bytes())
        files.write_atomic(self.folder / "audio.wav", write)

    def _to_clip(self) -> Clip:
        self._end_encoder()
        store = _store()
        if not self.counts["frames"] or self._enc_error or not (self.folder / "feed.mkv").is_file():
            self.stored_state = "closed"
            self.save()
            raise ClipError(f"frames feed {self.id} closed without a video: "
                            + (self._enc_error or "no frame arrived"))
        walls = self.walls()
        ta = np.array([s[0] for s in self.samples], float)
        walls = np.where(np.isfinite(walls), walls, ta)
        # the video holds the frames in arrival order: times that go backwards are held at the last time
        reordered = int((np.diff(walls) < 0).sum()) if len(walls) > 1 else 0
        walls = np.maximum.accumulate(walls)
        t_video = walls - walls[0]
        act = activity(t_video)
        m = self.mapping()
        dts = np.diff(t_video) * 1000 if len(walls) > 1 else np.array([0.0])
        health = {"backend": "feed", "encoder": "ffmpeg", "fps_requested": None,
                  "fps_active": act["fps_active"], "idle_share": act["idle_share"], "active_s": act["active_s"],
                  "idle_gaps": act["idle_gaps"], "longest_idle_ms": act["longest_idle_ms"],
                  "fps_overall": act["fps_overall"], "frames": int(len(walls)), "duration_s": round(float(t_video[-1]), 3),
                  "frame_interval_ms": {"median": round(float(np.median(dts)), 2),
                                        "p99": round(float(np.percentile(dts, 99)), 2), "max": round(float(dts.max()), 2)},
                  "resized_frames": self.counts["resized_frames"], "out_of_order_frames": reordered,
                  "duplicate_frames": None, "low_change_frames": None, "change_cadence": None,
                  "clock": {"frame_time_source": f"feed clock ({self.clock['mode']}: {m.method})",
                            "wall_clock_source": "this tool's wall clock, as recordings use",
                            "offset_uncertainty_ms": None if m.error_s is None else round(m.error_s * 1000, 3)}}
        source = {"kind": "feed", "feed": self.name, "transport": self.transport, "fps": None, "change_driven": False}
        clip = Clip(self.id, self.folder, self.folder / "feed.mkv", True, self.frame_size[0], self.frame_size[1],
                    t_video, walls, source, health, keep=self.keep, ttl_s=self.ttl_s, created=self.created)
        clip.feed = {"name": self.name, "kind": "frames", "transport": self.transport.get("type"),
                     "clock": self.clock_info(), "clock_error_ms": None if m.error_s is None else round(m.error_s * 1000, 3),
                     "counts": dict(self.counts)}
        self.dropped = True                  # the clip owns the folder and its meta.json from here on
        with store.lock:
            store.add(clip)
        for p in self.folder.glob("s_*.jsonl"):
            p.unlink(missing_ok=True)
        return clip

    # ---- reading
    def info(self, full: bool = True) -> dict:
        self._ensure_loaded()
        with self.lock:
            n = len(self.samples)
            first = self.samples[0][0] if n else None
            last = self.samples[-1][0] if n else None
        out = {"capture_id": self.id, "name": self.name, "kind": self.kind, "state": self.state,
               "transport": self.transport, "samples": n,
               "received": {k: v for k, v in sorted(self.counts.items()) if v},
               "first_arrival": iso(first), "last_arrival": iso(last),
               "last_sample_age_s": None if last is None else round(time.time() - last, 2),
               "clock": self.clock_info(), "limits": self.limits,
               "keep": self.keep, "expires_in_s": None if self.keep else round(self.expires - time.time(), 1)}
        if self.is_open and self.listener is not None:
            out["endpoint"] = endpoint_info(self)
        if self.limit_hit:
            out["limit_hit"] = self.limit_hit
        if self.source_ended:
            out["source_ended"] = self.source_ended
        if self.close_reason:
            out["closed"] = {"at": iso(self.closed_at), "reason": self.close_reason}
        if self.kind == "events" and full:
            names = collections.Counter(s[2].get("name") for s in self.samples)
            out["event_names"] = dict(names.most_common(30))
        if self.kind == "values" and full:
            keys = collections.Counter(k for s in self.samples[-2000:] for k in s[2])
            out["fields"] = sorted(keys)
        if self.kind == "audio" and self.audio_fmt:
            out["audio"] = {**self.audio_fmt, "seconds": round(self.counts["audio_frames"] / self.audio_fmt["rate"], 3)}
            if (self.folder / "audio.wav").is_file():
                out["audio"]["wav"] = str(self.folder / "audio.wav")
        if self.kind == "frames" and self.frame_size:
            out["frame_size"] = self.frame_size
        return out


def endpoint_info(f: Feed) -> dict:
    return {"host": "127.0.0.1", "port": f.port, "token": f.token,
            "tcp": f"127.0.0.1:{f.port} (first line {{\"feed\": \"{f.id}\", \"token\": ...}})",
            "http": f"POST http://127.0.0.1:{f.port}/feed/{f.id} with header X-Feed-Token",
            "protocol": 'help("feeds.protocol")'}


# ------------------------------------------------------------------ opening

def _limits(kind: str, given) -> dict:
    lim = dict(DEFAULT_LIMITS[kind])
    if given is None:
        return lim
    if not isinstance(given, dict):
        raise UsageError('limits is an object: {"rate", "bytes_per_s", "total_bytes", "duration_s"}')
    odd = sorted(set(given) - set(LIMIT_KEYS))
    if odd:
        raise UsageError(f"limits has no {odd[0]!r}; it takes: {', '.join(LIMIT_KEYS)}")
    for k, v in given.items():
        if v is not None:
            lim[k] = validate.number(v, f"limits.{k}", 1, MAX_LIMITS[k])
    return lim


def _clock(clock) -> dict:
    if clock in (None, ""):
        clock = "arrival"
    if isinstance(clock, str):
        clock = {"mode": clock}
    if not isinstance(clock, dict):
        raise UsageError('clock is "arrival", "sender" or {"mode": "sender", "unit": "s" | "ms", "epoch": false}')
    mode = clock.get("mode", "sender")
    if mode not in CLOCKS:
        raise UsageError(f'clock must be "arrival" or "sender", not {mode!r}')
    unit = clock.get("unit", "s")
    if unit not in ("s", "ms"):
        raise UsageError('clock.unit must be "s" or "ms"')
    odd = sorted(set(clock) - {"mode", "unit", "epoch"})
    if odd:
        raise UsageError(f"clock has no {odd[0]!r}; it takes: mode, unit, epoch")
    out = {"mode": mode}
    if mode == "sender":
        out["unit"] = unit
        if clock.get("epoch"):
            out["epoch"] = True
    return out


def _transport(transport) -> dict:
    if isinstance(transport, str) and transport == "endpoint":
        return {"type": "endpoint"}
    if not isinstance(transport, dict) or not transport:
        raise UsageError('transport is "endpoint", {"file": path, ...} or {"ffmpeg": [input args]}')
    kinds = [k for k in TRANSPORTS if k in transport]
    if len(kinds) != 1:
        raise UsageError('transport needs exactly one of "endpoint", "file" or "ffmpeg"')
    return {"type": kinds[0], **{k: v for k, v in transport.items() if k != kinds[0]},
            **({kinds[0]: transport[kinds[0]]} if kinds[0] != "endpoint" else {})}


def open_feed(kind: str, transport, clock=None, limits=None, port: int = 0, name: str = "", keep: bool = False,
              ttl_s: float = DEFAULT_TTL_S) -> dict:
    store = _store()
    if kind not in KINDS:
        raise UsageError(f'kind must be "frames", "audio", "events" or "values", not {kind!r}')
    tr = _transport(transport)
    ck = _clock(clock or ("sender" if tr["type"] == "file" else "arrival"))
    lim = _limits(kind, limits)
    ttl = clamp_ttl(validate.number(ttl_s, "ttl_s", 0, default=DEFAULT_TTL_S) or DEFAULT_TTL_S)
    port = validate.integer(port, "port", 0, 65535, default=0)
    if name and (not isinstance(name, str) or len(name) > MAX_NAME):
        raise UsageError(f"name is a short label, at most {MAX_NAME} characters")
    if port and tr["type"] != "endpoint":
        raise UsageError("port goes with transport \"endpoint\" only")
    # every switch is checked before anything is made
    if tr["type"] == "endpoint":
        policy.require("feeds")
    elif tr["type"] == "ffmpeg":
        policy.require("exe")
        if kind not in ("frames", "audio"):
            raise UsageError('transport "ffmpeg" brings frames or audio; events and values come from a file or the endpoint')
        if ck["mode"] != "arrival":
            raise UsageError('an FFmpeg input is stamped on arrival: open it with clock "arrival"')
    else:
        tr["file"] = str(policy.path(tr.get("file"), "read"))
    cid, folder = store.new_folder()
    f = Feed(cid, folder, name or f"{kind}_{cid[2:6]}", kind, tr, ck, lim, keep=bool(keep), ttl_s=ttl)
    try:
        if tr["type"] == "file":
            from . import sources
            got = sources.load_file(f, tr, store)
            if isinstance(got, Clip):         # a video file: an imported capture, ready now
                return {**got.summary(), "kind": kind, "state": "closed", "capture_health": got.health}
            f = got
            store.add(f)
            return f.info()
        f.save()
        store.add(f)
        if tr["type"] == "endpoint":
            from . import endpoint
            f.token = secrets.token_urlsafe(24)
            endpoint.attach(f, port or None)
            f.transport["port"] = f.port
            f.save()
        else:
            from . import sources
            sources.FfmpegSource(f, tr).start()
        log.info("feed %s (%s, %s over %s%s, clock %s) opened", f.id, f.name, kind, tr["type"],
                 f" on 127.0.0.1:{f.port}" if f.port else "", ck["mode"])
        return f.info()
    except BaseException:
        try:
            f._stop_inputs("opening failed")
            f._end_encoder(kill=True)
        finally:
            with store.lock:
                store.clips.pop(cid, None)
            f.dropped = True
            store.discard_folder(folder)
        raise


# ------------------------------------------------------------------ the other actions

def get(feed_id: str):
    """The record under ``feed_id``: a Feed, or a Clip made from a frames feed. Renews its time to live."""
    rec = _store().get(feed_id, feed_ok=True)
    return rec


def _feed(feed_id: str, kinds=KINDS) -> Feed:
    rec = get(feed_id)
    if not isinstance(rec, Feed):
        raise ClipError(f"{feed_id} is a video capture" + (" made from a frames feed" if getattr(rec, "feed", None) else "")
                        + f", not a feed of {' or '.join(kinds)}")
    if rec.kind not in kinds:
        raise ClipError(f"{feed_id} is a {rec.kind} feed; this needs a feed of {' or '.join(kinds)}")
    return rec


def close_feed(feed_id: str) -> dict:
    rec = get(feed_id)
    if isinstance(rec, Clip):
        return {**rec.summary(), "state": "closed", "note": "already closed: a video capture"}
    got = rec.close()
    if isinstance(got, Clip):
        return {**got.summary(), "kind": "frames", "state": "closed", "capture_health": got.health,
                "note": "the frames are now a video capture under the same capture_id: analyze_video, video_frame, "
                        "track_motion, motion_image, screenshot and the inspect tools take it"}
    return got.info()


def status(feed_id: str = "") -> dict:
    store = _store()
    if feed_id:
        rec = get(feed_id)
        if isinstance(rec, Clip):
            return {**rec.summary(), "state": "closed", "capture_health": rec.health}
        return rec.info()
    store.sweep()
    from . import endpoint
    with store.lock:
        feeds = [c for c in store.clips.values() if isinstance(c, Feed) or getattr(c, "feed", None)]
    return {"feeds": [c.summary() for c in feeds], "endpoints": endpoint.open_endpoints(),
            "endpoint_allowed": policy.allowed("feeds"), "defaults": {"limits": DEFAULT_LIMITS, "max_limits": MAX_LIMITS}}


def sample(feed_id: str, last: int = 5) -> dict:
    n = validate.integer(last, "last", 1, 200, default=5)
    rec = get(feed_id)
    if isinstance(rec, Clip):
        return _clip_frames(rec, n)
    f: Feed = rec
    walls = f.walls()
    with f.lock:
        rows = f.samples[-n:]
        peek = list(f._peek)[-n:]
    w = walls[-len(rows):] if rows else []
    known = walls[np.isfinite(walls)] if len(walls) else walls
    base = float(known.min()) if len(known) else None          # t_ms counts from the feed's first sample
    out = {"capture_id": f.id, "kind": f.kind, "state": f.state, "of": len(f.samples), "clock": f.clock_info()}
    if f.kind == "frames":
        pics = []
        stamp = int(time.time() * 1000) % 10 ** 9
        for k, (ta, t, img) in enumerate(peek):
            p = f.folder / f"sample_{stamp}_{k}.png"
            size = render.save(p, _small(img))
            pics.append({"path": str(p), "size": size, "tokens": render.approx_tokens(*size), "arrival": iso(ta)})
        out["frames"] = pics
        return out
    out["samples"] = [{"wall": iso(float(wv)) if np.isfinite(wv) else None,
                       "t_ms": None if base is None or not np.isfinite(wv) else round((float(wv) - base) * 1000, 3),
                       **({"sender_t": r[1]} if r[1] is not None else {}), **r[2]} for r, wv in zip(rows, w)]
    return out


def _small(img: np.ndarray, side: int = 480) -> np.ndarray:
    s = min(1.0, side / max(img.shape[:2]))
    return img if s >= 1 else cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def _clip_frames(clip: Clip, n: int) -> dict:
    idx = list(range(max(0, clip.n - min(n, 8)), clip.n))
    stamp = int(time.time() * 1000) % 10 ** 9
    pics = []
    for i, img in clip.decode(idx):
        p = clip.folder / f"sample_{stamp}_{i}.png"
        size = render.save(p, _small(img))
        pics.append({"path": str(p), "size": size, "tokens": render.approx_tokens(*size), "frame": i,
                     "wall": iso(float(clip.t_wall[i])) if clip.has_wall else None})
    return {"capture_id": clip.id, "kind": "frames", "state": "closed", "of": clip.n, "frames": pics}


def close_all(reason: str = "server stop") -> list[str]:
    """Close every feed this server has open (at shutdown): listeners, FFmpeg readers and encoders."""
    if STORE is None:
        return []
    with STORE.lock:
        mine = [c for c in STORE.clips.values() if isinstance(c, Feed) and c.is_open]
    done = []
    for f in mine:
        try:
            f.close(reason)
            done.append(f.id)
        except Exception as e:
            log.warning("feed %s could not be closed cleanly at %s: %r", f.id, reason, e)
            f._stop_inputs(reason)
            f._end_encoder(kill=True)
    from . import endpoint
    endpoint.close_all()
    return done


# ------------------------------------------------------------------ for the other tools

def events_by_name(feed_id: str) -> dict:
    """An events feed in the shape keyframes use: {"by_name": {name: [wall s]}, "mapping": {...}}."""
    f = _feed(feed_id, ("events",))
    walls = f.walls()
    with f.lock:
        names = [s[2].get("name") for s in f.samples]
    by: dict[str, list[float]] = {}
    for nm, w in sorted(zip(names, walls), key=lambda p: p[1]):
        if np.isfinite(w):
            by.setdefault(str(nm), []).append(float(w))
    m = f.mapping()
    return {"by_name": by, "mapping": {"method": f"feed ({m.method})", "feed": f.id, "events": len(names),
                                       "clock_error_ms": None if m.error_s is None else round(m.error_s * 1000, 3)}}


def values_series(feed_id: str, fields: list[str]) -> dict:
    """A values feed as arrays on the wall clock: {"wall", field: values, "clock_error_ms", "feed"}."""
    f = _feed(feed_id, ("values",))
    walls = f.walls()
    with f.lock:
        rows = [s[2] for s in f.samples]
    if not rows:
        raise ClipError(f"values feed {f.id} holds no samples yet")
    out = {"wall": walls}
    for fld in fields:
        v = np.array([r.get(fld, np.nan) for r in rows], float)
        if not np.isfinite(v).any():
            have = sorted({k for r in rows[-500:] for k in r})
            raise ClipError(f"values feed {f.id} has no field {fld!r}; it has: {', '.join(have[:20])}")
        out[fld] = v
    order = np.argsort(walls, kind="stable")
    out = {k: v[order] for k, v in out.items()}
    m = f.mapping()
    out["clock_error_ms"] = None if m.error_s is None else round(m.error_s * 1000, 3)
    out["feed"] = f.id
    out["clock_method"] = m.method
    return out


def events_list(feed_id: str, name: str | None = None) -> dict:
    """An events feed's times on the wall clock (all events, or one name's)."""
    f = _feed(feed_id, ("events",))
    walls = f.walls()
    with f.lock:
        names = [s[2].get("name") for s in f.samples]
    sel = np.array([name is None or nm == name for nm in names], bool)
    if not sel.any():
        raise ClipError(f"events feed {f.id} has no event {name!r}; names: {sorted(set(map(str, names)))[:20]}")
    m = f.mapping()
    w = np.sort(walls[sel])
    return {"wall": w[np.isfinite(w)], "clock_error_ms": None if m.error_s is None else round(m.error_s * 1000, 3),
            "feed": f.id, "clock_method": m.method}


