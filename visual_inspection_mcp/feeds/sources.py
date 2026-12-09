"""Feed inputs that this process reads itself: a file, read whole when the feed is opened, and an FFmpeg
input (a camera, a capture card, a stream, a test source), read as it comes.

File feeds follow the file-path policy. An FFmpeg input can name any device or program-like source, so it
counts as starting a program: it needs the ``exe`` capability (policy.py).
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .. import inputs, policy, validate
from ..clips import ClipError, ClipStore, import_video
from ..errors import UsageError
from ..ffmpeg import last_line, need_tool, run_tool
from .store import Feed, LimitHit, SampleError

log = logging.getLogger("visual_inspection_mcp")

MAX_ARGS = 64
SIZE_WAIT_S = 20.0
AUDIO_BLOCK_S = 0.02
_SIZE = re.compile(r"Video: .*?(\d{2,5})x(\d{2,5})")
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".ts", ".gif"}


# ------------------------------------------------------------------ files

def _rows(path: Path, kind: str, time_field: str) -> list[dict]:
    """The rows of a JSON-lines, JSON or CSV file, with the time column renamed to "t"."""
    if path.suffix.lower() == ".csv":
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as e:
            raise ClipError(f"cannot read {path.name}: {e}") from e
        rows = []
        for r in csv.DictReader(io.StringIO(text)):
            row = {}
            for k, v in r.items():
                if k is None or v is None or v == "":
                    continue
                try:
                    row[k] = float(v)
                except ValueError:
                    row[k] = v
            rows.append(row)
    else:
        rows = inputs.read_rows(path, f"{kind} file", ("events", "samples", "values"))
    if time_field != "t":
        rows = [{**{k: v for k, v in r.items() if k != time_field}, "t": r[time_field]}
                if isinstance(r, dict) and time_field in r else r for r in rows]
    return rows


def load_file(f: Feed, tr: dict, store: ClipStore):
    """Read a file feed whole. Returns the Feed (events, values, audio) or the Clip (a video or an image
    sequence, which becomes a video capture under the feed's id at once)."""
    path = Path(tr["file"])
    if f.kind in ("events", "values"):
        if f.clock["mode"] != "sender":
            raise UsageError('a file has no arrival times: open it with clock "sender" (its "t" column), with '
                             '"epoch": true when t is the same computer\'s wall clock, or with sync points')
        if not path.is_file():
            raise ClipError(f"no such file: {path}")
        tf = tr.get("time_field") or "t"
        if not isinstance(tf, str):
            raise UsageError("transport.time_field is the name of the time column")
        for k, p in enumerate(tr.get("sync") or []):
            if not isinstance(p, dict):
                raise UsageError('transport.sync is a list of {"t": file time, "wall": epoch or ISO}')
            f.handle({"sync": {"t": p.get("t"), "wall": _wall(p.get("wall"), f"transport.sync[{k}].wall"),
                               "err_ms": p.get("err_ms", 1.0)}}, time.time(), 0)
        f.file_mode = True
        now = time.time()
        bad = 0
        first_error = ""
        for r in _rows(path, f.kind, tf):
            try:
                f.handle(r, now, len(json.dumps(r)))
            except SampleError as e:
                bad += 1
                first_error = first_error or str(e)
            except LimitHit as e:
                raise ClipError(f"{path.name} does not fit the feed's caps: {e}") from e
        if not f.samples:
            raise ClipError(f"{path.name} holds no usable {f.kind} sample" + (f" ({first_error})" if first_error else ""))
        if not f.clock.get("epoch") and not f.sync:
            raise UsageError(f'the times in {path.name} are on the file\'s own clock: give clock {{"mode": "sender", '
                             '"epoch": true}} when they are the same computer\'s wall clock, or transport.sync '
                             '[{"t": file time, "wall": wall time}] (sync rows in the file count too)')
        f.counts["rejected"] += bad
        if first_error:
            f.source_ended = f"{bad} row(s) skipped, the first because: {first_error}"
        f._flush()
        f.stored_state, f.closed_at, f.close_reason = "closed", time.time(), "file read whole"
        f.save()
        log.info("feed %s (%s, %s from a file) read: %d sample(s), %d skipped", f.id, f.name, f.kind, len(f.samples), bad)
        return f
    if f.kind == "frames":
        wall0 = _wall(tr.get("wall_start"), "transport.wall_start") if tr.get("wall_start") is not None else None
        video = path
        if "%" in path.name:                 # an image sequence: img_%04d.png
            fps = validate.number(tr.get("fps"), "transport.fps", 0.1, 1000, default=30.0)
            video = f.folder / "feed.mkv"
            cmd = [need_tool("ffmpeg", "reading an image sequence"), "-hide_banner", "-loglevel", "error", "-y",
                   "-framerate", f"{fps:g}", "-i", str(path), "-c:v", "ffv1", "-pix_fmt", "bgr0", str(video)]
            p = run_tool(cmd, "reading an image sequence", stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE)
            err = p.communicate(timeout=600)[1]
            if p.returncode != 0 or not video.is_file():
                raise ClipError(f"FFmpeg could not read the image sequence {path.name}: {last_line(err) or 'no message'}")
        elif not path.is_file():
            raise ClipError(f"no such file: {path}")
        clip = import_video(store, str(video), wall0, f.keep, f.ttl_s, into=(f.id, f.folder))
        clip.feed = {"name": f.name, "kind": "frames", "transport": "file",
                     "clock": {"mode": "file", "method": "wall_start" if wall0 else "none",
                               "note": "frame times from the file; wall_start as given" if wall0 else
                               "no wall_start: the frames have video times only, and cannot be placed against other feeds"},
                     "clock_error_ms": None}
        clip.save()
        return clip
    # audio: decoded to 16-bit PCM; t is seconds from the file's start
    rate = validate.integer(tr.get("rate"), "transport.rate", 8000, 192000, default=48000)
    chans = validate.integer(tr.get("channels"), "transport.channels", 1, 8, default=2)
    if not path.is_file():
        raise ClipError(f"no such file: {path}")
    if tr.get("wall_start") is not None:
        f.sync.append([0.0, _wall(tr["wall_start"], "transport.wall_start"), 0.001])
    f.clock = {"mode": "sender", "unit": "s"}
    cmd = [need_tool("ffmpeg", "reading an audio file"), "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path),
           "-vn", "-ac", str(chans), "-ar", str(rate), "-f", "s16le", "-"]
    p = run_tool(cmd, "reading an audio file", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw, err = p.communicate(timeout=600)
    if p.returncode != 0:
        raise ClipError(f"FFmpeg could not read {path.name}: {last_line(err) or 'no message'}")
    f.file_mode = True
    block = int(rate * AUDIO_BLOCK_S * 50) * chans * 2          # one second a block
    now = time.time()
    for k in range(0, len(raw), block):
        part = raw[k:k + block]
        part = part[:len(part) // (2 * chans) * 2 * chans]
        if part:
            f.ingest(f.put_audio, len(part), part, rate, chans, now, k / (2 * chans) / rate)
    f._flush()
    f.stored_state, f.closed_at, f.close_reason = "closed", time.time(), "file read whole"
    f._write_wav()
    f.save()
    return f


def _wall(value, name: str) -> float:
    from ..clips import parse_wall
    if value is None:
        raise UsageError(f"{name} is required")
    try:
        return parse_wall(value)
    except ClipError as e:
        raise UsageError(f"{name}: {e}") from e


# ------------------------------------------------------------------ FFmpeg inputs

def input_args(value) -> list[str]:
    """The caller's FFmpeg input options: a list of strings (or one string, split like a shell would)."""
    if isinstance(value, str):
        try:
            value = shlex.split(value)
        except ValueError as e:
            raise UsageError(f"transport.ffmpeg could not be split into arguments: {e}") from e
    if not isinstance(value, list) or not value or not all(isinstance(a, str) and a for a in value):
        raise UsageError('transport.ffmpeg is the input part of an FFmpeg command as a list, e.g. '
                         '["-f", "dshow", "-i", "video=My Camera"] or ["-re", "-f", "lavfi", "-i", "testsrc=rate=30"]')
    if len(value) > MAX_ARGS or any(len(a) > 4096 for a in value):
        raise UsageError(f"transport.ffmpeg takes at most {MAX_ARGS} arguments of up to 4096 characters")
    if "-i" not in value:
        raise UsageError('transport.ffmpeg needs an input: "-i", followed by the device, URL or file')
    if value[-1] == "-i":
        raise UsageError('"-i" must be followed by the input')
    return value


class FfmpegSource:
    """FFmpeg reads the input and writes raw frames (BGR) or 16-bit PCM to a pipe; each is stamped as it
    arrives and goes into the feed."""

    def __init__(self, feed: Feed, tr: dict):
        self.f = feed
        self.args = input_args(tr.get("ffmpeg"))
        self.size = tr.get("size")
        if self.size is not None:
            self.size = validate.numbers(self.size, "transport.size", 2, 2, 8192)
        self.rate = validate.integer(tr.get("rate"), "transport.rate", 8000, 192000, default=48000)
        self.chans = validate.integer(tr.get("channels"), "transport.channels", 1, 8, default=2)
        self.p: subprocess.Popen | None = None
        self.stopping = False
        self.wh: tuple[int, int] | None = None
        self.have_size = threading.Event()
        self.err_tail: list[str] = []
        self.threads: list[threading.Thread] = []

    def start(self) -> "FfmpegSource":
        out = (["-map", "0:v:0", *(["-vf", f"scale={int(self.size[0])}:{int(self.size[1])}"] if self.size else []),
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"] if self.f.kind == "frames" else
               ["-map", "0:a:0", "-ac", str(self.chans), "-ar", str(self.rate), "-f", "s16le", "-"])
        cmd = [need_tool("ffmpeg", "an FFmpeg feed"), "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info",
               *self.args, *out]
        self.p = run_tool(cmd, "an FFmpeg feed", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.f.reader = self
        for fn in (self._stderr, self._stdout):
            t = threading.Thread(target=fn, daemon=True, name=f"feed-{self.f.id}-{fn.__name__}")
            t.start()
            self.threads.append(t)
        return self

    def _stderr(self) -> None:
        seen_output = False
        try:
            for raw in iter(self.p.stderr.readline, b""):
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                self.err_tail = (self.err_tail + [line])[-12:]
                if line.startswith("Output #0"):
                    seen_output = True
                elif seen_output and self.wh is None and "Video:" in line:
                    m = _SIZE.search(line)
                    if m:
                        self.wh = (int(m.group(1)), int(m.group(2)))
                        self.have_size.set()
        except (OSError, ValueError):
            pass

    def _stdout(self) -> None:
        f = self.f
        why = "the input ended"
        try:
            if f.kind == "frames":
                if not self.have_size.wait(SIZE_WAIT_S) and self.wh is None:
                    why = ("FFmpeg did not report the frame size within "
                           f"{SIZE_WAIT_S:g} s: {self._said() or 'no message'}")
                    return
                w, h = self.wh
                size = w * h * 3
                while not self.stopping:
                    buf = self.p.stdout.read(size)
                    if len(buf) < size:
                        break
                    ta = time.time()
                    img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                    f.ingest(f.put_frame, size, img, ta, None)
            else:
                block = int(self.rate * AUDIO_BLOCK_S) * self.chans * 2
                while not self.stopping:
                    buf = self.p.stdout.read(block)
                    if not buf:
                        break
                    buf = buf[:len(buf) // (2 * self.chans) * 2 * self.chans]
                    if buf:
                        f.ingest(f.put_audio, len(buf), buf, self.rate, self.chans, time.time(), None)
        except LimitHit as e:
            why = str(e)
        except Exception as e:      # a reader that fails says why in the feed's status
            why = f"reading FFmpeg's output failed: {e!r}"
        finally:
            if not self.stopping:
                try:
                    self.p.wait(timeout=5)
                except (subprocess.TimeoutExpired, OSError):
                    self.p.kill()
                said = self._said()
                f.source_ended = why + (f" (FFmpeg: {said})" if said and self.p.returncode not in (0, None) else "")
                log.info("feed %s (%s): the FFmpeg input stopped: %s", f.id, f.name, f.source_ended)
                try:
                    f.save()
                except OSError:
                    pass

    def _said(self) -> str:
        bad = [line for line in self.err_tail if any(w in line.lower() for w in ("error", "invalid", "no such", "cannot",
                                                                                   "could not", "failed"))]
        return last_line((bad or self.err_tail[-1:] or [""])[-1])

    def stop(self) -> None:
        self.stopping = True
        p = self.p
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except OSError:
                pass
        for t in self.threads:
            if t is not threading.current_thread():
                t.join(timeout=5)
        if p is not None:
            for s in (p.stdout, p.stderr):
                try:
                    s.close()
                except Exception:
                    pass
            try:
                p.wait(timeout=5)
            except Exception:
                pass
