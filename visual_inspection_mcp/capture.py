"""Recording one window: frames from the platform's capture backend, encoded by FFmpeg.

One Recorder captures one window. Each frame is stamped in the capture callback with the time the
backend gives it (with Windows Graphics Capture, the compositor's frame time) converted to wall-clock
time. ``file`` mode streams frames to an FFmpeg encoder; ``ring`` mode keeps the last N seconds as
JPEGs in memory (replay buffer) and encodes only when saved. FrameTap and grab_frame give single live
frames for screenshots.

Which backend delivers the frames is the platform's business (``plat.open_capture``); a clip's
capture_health says which one it was and, for a fallback backend, what it cannot do.
"""
from __future__ import annotations

import collections
import functools
import logging
import queue
import subprocess
import threading
import time

import cv2
import numpy as np

from . import config
from .chromium import OCCLUDED_ENOUGH, THROTTLE_FLAGS, UNTHROTTLED
from .clips import Clip, ClipError, ClipStore, DEFAULT_TTL_S, activity, clamp_ttl
from .ffmpeg import NO_WINDOW, last_line, need_tool, passthrough_args, run_tool
from .platform import plat

MAX_RECORD_S = 120.0     # hard stop for start/stop recordings left running
MAX_RING_S = 60.0
MAX_RING_LIFE_S = 1800.0          # a replay buffer nobody saves or stops ends by itself after this long
STATE_PERIOD_S = 0.25
QUEUE_MAX_FRAMES = 512
QUEUE_MAX_BYTES = 1 << 30         # raw frames waiting for the encoder: beyond this they are dropped and counted
RING_MAX_BYTES = 1 << 30          # JPEGs held by a replay buffer: beyond this the oldest go, whatever `seconds` says
STOP_WAIT_S = 30.0                # how long stop() lets the encoder work through what is queued
STOP_GRACE_S = 5.0                # ... and how long the writer then gets to let go before the encoder is killed

X264 = ("-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-g", "30", "-bf", "0", "-pix_fmt", "yuv444p")
NVENC = ("-c:v", "h264_nvenc", "-preset", "p1", "-rc", "constqp", "-qp", "12", "-g", "30", "-bf", "0",
         "-pix_fmt", "yuv444p")
FFV1 = ("-c:v", "ffv1", "-level", "3", "-g", "30", "-pix_fmt", "bgr0")      # lossless, in every FFmpeg build; large files


def _encoder_works(args: tuple) -> tuple[bool, str]:
    """Encode a fifth of a second of a test picture with these arguments."""
    try:
        test = subprocess.run([need_tool("ffmpeg", "recording"), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                               "-i", "color=size=320x240:rate=30:duration=0.2", *args, "-f", "null", "-"],
                              capture_output=True, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        return False, str(e)
    return test.returncode == 0, last_line(test.stderr)


@functools.cache
def encoder_args() -> tuple[str, ...]:
    """4:4:4, near-lossless H.264 without B-frames; lossless FFV1 when this FFmpeg build has no libx264.

    Default is libx264 ultrafast on the CPU. In a measurement while capturing a 240 Hz window, NVENC cost
    about 15% of the frames (182 fps against 217 fps for libx264): the GPU encoder competes with the
    compositor. Set VISUAL_INSPECTION_ENCODER=nvenc to use it anyway, or =ffv1 for the lossless fallback.

    libx264 is in the GPL builds of FFmpeg only. An LGPL build is asked once (a test encode); if it has no
    libx264, recordings use FFV1, which every build has: lossless but several times larger on disk.
    """
    asked = (config.env("ENCODER") or "").lower()
    if asked == "ffv1":
        return FFV1
    if asked == "nvenc" and _encoder_works(NVENC)[0]:
        return NVENC
    ok, why = _encoder_works(X264)
    if ok:
        return X264
    ok2, why2 = _encoder_works(FFV1)
    if ok2:
        logging.getLogger("visual_inspection_mcp").warning(
            "this FFmpeg build cannot encode with libx264 (%s): recordings use lossless FFV1 instead, which makes "
            "larger files. A full (GPL) build of FFmpeg 5.1 or later has libx264.", why or "no message")
        return FFV1
    raise ClipError("this FFmpeg cannot encode a recording: libx264 failed (" + (why or "no message") + ") and so did "
                    "the FFV1 fallback (" + (why2 or "no message") + "). Recording needs FFmpeg 5.1 or later; a full "
                    "(GPL) build includes libx264.")


def _start_encoder(path, w: int, h: int, fps: float) -> subprocess.Popen:
    cmd = [need_tool("ffmpeg", "recording"), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-framerate", f"{fps:g}", "-i", "-", "-an", *encoder_args(),
           *passthrough_args(), str(path)]
    return run_tool(cmd, "recording", stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


class Recorder:
    def __init__(self, store: ClipStore, hwnd: int, fps: float | None = None, max_width: int | None = None,
                 mode: str = "file", ring_s: float = 15.0, keep: bool = False, ttl_s: float = DEFAULT_TTL_S,
                 max_duration_s: float = MAX_RECORD_S):
        self.store, self.hwnd, self.mode = store, hwnd, mode
        self.refresh = plat.display_refresh_hz(hwnd)     # the monitor the window is on
        # The ceiling is the fastest monitor, not the window's own: the compositor runs at the fastest
        # display's rate and delivers frames at that rate for windows on slower monitors too.
        # A headless page has no display: its ceiling is the rate the browser runs its animation frames at.
        self.max_hz = self.refresh if plat.is_headless(hwnd) else max(self.refresh, plat.compositor_hz())
        self.fps_clamped = None
        fps = float(fps or min(60, self.max_hz))
        if fps > self.max_hz:
            self.fps_clamped = (f"fps {fps:g} clamped to the rate a headless page draws at, {self.max_hz} Hz"
                                if plat.is_headless(hwnd) else
                                f"fps {fps:g} clamped to the fastest display refresh rate, {self.max_hz} Hz")
            fps = float(self.max_hz)
        self.fps = max(1.0, fps)
        self.max_width = max_width
        self.ring_s = min(MAX_RING_S, max(1.0, ring_s))
        self.keep, self.ttl_s = keep, clamp_ttl(ttl_s)
        self.max_duration_s = min(MAX_RECORD_S, max(0.2, max_duration_s))
        self.info = plat.describe(hwnd)
        self.backend: dict = {}     # the capture backend's own description, once the capture has started
        self.marks: dict[str, float] = {}
        self.states: collections.deque = collections.deque()
        self.stamps: list[tuple[int, float, float]] = []   # (frame time 100ns, wall, arrival - frame time ms)
        self.ring: collections.deque = collections.deque()  # (stamp, jpeg bytes)
        self.q: queue.Queue = queue.Queue(maxsize=QUEUE_MAX_FRAMES)
        self.size = None            # (w, h) of stored frames
        self.native_size = None
        self.counts = {"dropped_queue": 0, "throttled": 0, "resized": 0}
        self.closed = self.auto_stopped = self.stopped = False
        self.error = None
        self.t_start = time.monotonic()
        self._enc = self._clip_dir = self._clip_id = self._session = None
        self._lock = threading.Lock()
        self._halt_lock = threading.Lock()
        self._finish_lock = threading.Lock()
        self._q_bytes = 0               # raw frame bytes waiting in the queue
        self._ring_bytes = 0            # JPEG bytes held by the replay buffer
        self._ring_trimmed = 0          # frames a full replay buffer gave up before their time
        self._dropped_at_stop = 0
        self._discard = False           # stop() ran out of patience: the writer drops what is still queued
        self._writer_done = False
        self._finished = None           # ("clip", Clip) or ("error", ClipError) once a file recording is finished
        self.finished_at = None

    # ---- lifecycle
    def start(self) -> "Recorder":
        if self.info["minimized"]:
            raise ClipError("target window is minimized, so it is not rendered and nothing can be captured. Call "
                            'list_windows with action "restore_no_focus" and this target first; nothing was changed.')
        if self.mode == "file":
            self._clip_id, self._clip_dir = self.store.new_folder(recording=True)
        try:
            self._session = plat.open_capture(self.hwnd, self._on_frame(), self._on_closed, self.fps)
        except BaseException:
            if self._clip_dir is not None:      # never leave a folder nobody owns
                self.store.discard_folder(self._clip_dir)
            raise
        self.backend = dict(self._session.info)
        threading.Thread(target=self._writer, daemon=True).start()
        threading.Thread(target=self._monitor, daemon=True).start()
        return self

    def _on_frame(self):
        # Pace to self.fps: a frame is kept when the last k kept frames span at least k intervals,
        # less one refresh interval of slack, for k = 1..4. The slack keeps a redraw that lands one
        # vsync early; the 4-frame rule holds the average rate within about 7% of self.fps.
        interval = int(1e7 / self.fps)
        slack = int(1.02e7 / self.max_hz) if self.fps < self.max_hz else interval
        kept: collections.deque = collections.deque(maxlen=4)

        def on_frame(buf, ts):
            now = plat.clock_100ns()
            wall_now = time.time()
            lead = ts - now
            if abs(lead) > 5_000_000:      # frame time unusable: fall back to arrival time
                ts, lead = now, 0
            if any(ts - kept[-k] < k * interval - slack for k in range(1, len(kept) + 1)):
                self.counts["throttled"] += 1
                return
            kept.append(ts)
            if self.size is None:
                h, w = buf.shape[:2]
                self.native_size = (w, h)
                s = min(1.0, self.max_width / w) if self.max_width else 1.0
                self.size = (max(2, int(w * s) // 2 * 2), max(2, int(h * s) // 2 * 2))
            w, h = self.size
            bh, bw = buf.shape[:2]
            if (bw, bh) != self.native_size:
                self.counts["resized"] += 1
            if (bw // 2 * 2, bh // 2 * 2) == (w, h):
                # cvtColor is about 5x faster than a numpy slice copy here (0.46 ms against 2.1 ms for a
                # 900x700 frame), which matters inside a 4.2 ms frame interval at 240 Hz
                img = to_bgr(buf[:h, :w])
            else:
                img = cv2.resize(to_bgr(buf), (w, h), interpolation=cv2.INTER_AREA)
            if self.stopped or self._q_bytes + img.nbytes > QUEUE_MAX_BYTES:
                self.counts["dropped_queue"] += 0 if self.stopped else 1
                return
            try:
                self.q.put_nowait(((ts, wall_now + lead / 1e7, -lead / 1e4), img))
                with self._lock:
                    self._q_bytes += img.nbytes
            except queue.Full:
                self.counts["dropped_queue"] += 1

        return on_frame

    def _on_closed(self) -> None:
        self.closed = True

    def _writer(self) -> None:
        try:
            while True:
                try:
                    item = self.q.get(timeout=0.2)
                except queue.Empty:
                    if self.stopped:        # the end mark did not fit into a full queue; it is empty now
                        break
                    continue
                if item is None:
                    break
                stamp, img = item
                with self._lock:
                    self._q_bytes -= img.nbytes
                if self._discard:
                    self._dropped_at_stop += 1
                    continue
                try:
                    if self.mode == "file":
                        if self._enc is None:
                            self._enc = _start_encoder(self._clip_dir / "clip.mkv", *self.size, self.fps)
                        self._enc.stdin.write(img.data)
                        self.stamps.append(stamp)
                    else:
                        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        with self._lock:
                            self.ring.append((stamp, jpg))
                            self._ring_bytes += jpg.nbytes
                            horizon = stamp[0] - int(self.ring_s * 1e7)
                            while self.ring and self.ring[0][0][0] < horizon:
                                self._ring_bytes -= self.ring.popleft()[1].nbytes
                            while len(self.ring) > 1 and self._ring_bytes > RING_MAX_BYTES:
                                self._ring_bytes -= self.ring.popleft()[1].nbytes
                                self._ring_trimmed += 1
                except Exception as e:  # the encoder died (FFmpeg missing, disk full, a crash)
                    self.error = str(e) if isinstance(e, ClipError) else repr(e)
                    break
        finally:
            self._writer_done = True
            if self.error:
                # Nothing takes frames any more: stop the capture now and free what is queued, or the
                # queue fills up and whoever stops the recording waits on it for ever.
                self._halt()
                self._drain()

    def _drain(self) -> None:
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            self._q_bytes = 0

    def _monitor(self) -> None:
        while not self.stopped:
            st = plat.window_state(self.hwnd)
            self.states.append([time.time(), int(st["minimized"]), st["occluded"], int(st["exists"]),
                                st.get("offscreen", 0.0)])
            ran = time.monotonic() - self.t_start
            if self.mode == "ring":
                while self.states and self.states[0][0] < time.time() - self.ring_s - 1:
                    self.states.popleft()
                if ran > MAX_RING_LIFE_S:
                    self.auto_stopped = True
                    self._halt()
                    with self._lock:        # nobody came for it: give the memory back
                        self.ring.clear()
                        self._ring_bytes = 0
                    return
            elif ran > self.max_duration_s:
                self.auto_stopped = True
                self._halt()
                self._finish_quietly()
                return
            if not st["exists"]:
                self.closed = True
                self._halt()
                self._finish_quietly()
                return
            time.sleep(STATE_PERIOD_S)

    def _finish_quietly(self) -> None:
        """A file recording that ended by itself is made into its clip at once, so that no encoder process,
        open file or recording marker waits for a stop that may never come."""
        if self.mode != "file":
            return
        try:
            self.stop()
        except Exception:       # kept in self._finished; the stop reports it
            pass

    def _halt(self) -> None:
        """Stop the capture and tell the writer to end. Never blocks on a full queue."""
        with self._halt_lock:
            if self.stopped:
                return
            self.stopped = True
        try:
            if self._session is not None:
                self._session.stop()
        except Exception:
            pass
        try:
            self.q.put_nowait(None)
        except queue.Full:          # the writer ends when it finds the queue empty and `stopped` set
            pass

    def mark(self, name: str, wall: float | None = None) -> float:
        self.marks[name] = wall if wall is not None else time.time()
        return self.marks[name]

    # ---- finishing
    def _wait_writer(self, seconds: float) -> bool:
        t_end = time.monotonic() + seconds
        while not self._writer_done and time.monotonic() < t_end:
            time.sleep(0.01)
        return self._writer_done

    def _end_writer(self) -> None:
        """Let the writer finish what is queued, inside a time limit. Past it the rest of the queue is
        dropped (and counted); a writer that still hangs in a write is freed by killing the encoder."""
        if self._wait_writer(STOP_WAIT_S):
            return
        self._discard = True
        if self._wait_writer(STOP_GRACE_S):
            return
        if self._enc is not None:
            try:
                self._enc.kill()
            except OSError:
                pass
        self.error = self.error or f"the encoder did not take the queued frames within {STOP_WAIT_S + STOP_GRACE_S:g} s"
        self._wait_writer(2.0)

    def stop(self) -> Clip:
        """Stop a file recording and return its clip (the same clip on every later call). Always returns
        or raises within about STOP_WAIT_S + STOP_GRACE_S seconds, whatever the encoder does."""
        self._halt()
        if self.mode != "file":
            self._wait_writer(5.0)
            with self._lock:
                self.ring.clear()
                self._ring_bytes = 0
            self._drain()
            return None
        with self._finish_lock:
            if self._finished is None:
                try:
                    self._finished = ("clip", self._finish())
                except ClipError as e:
                    self._finished = ("error", e)
                except Exception as e:
                    self._finished = ("error", ClipError(f"finishing the recording failed: {e!r}"))
                self.finished_at = time.monotonic()
            kind, value = self._finished
        if kind == "error":
            raise value
        return value

    def _finish(self) -> Clip:
        self._end_writer()
        self._drain()
        if self._enc is not None:
            # communicate() flushes and closes stdin itself. Closing it first works on Windows, but on POSIX
            # communicate() then flushes the closed pipe, raises ValueError and never waits for FFmpeg.
            try:
                err = self._enc.communicate(timeout=30)[1]
            except subprocess.TimeoutExpired:
                self._enc.kill()
                err = self._enc.communicate()[1]
                self.error = self.error or "the encoder did not finish the file within 30 s"
            except (OSError, ValueError):
                err = b""
            if self._enc.returncode != 0:
                self.error = last_line(err) or self.error or f"FFmpeg ended with code {self._enc.returncode}"
        if not self.stamps or self.error:
            self.store.discard_folder(self._clip_dir)
            raise ClipError(f"recording produced no usable clip ({self.error or 'no frames arrived'})")
        if self._dropped_at_stop:
            self.counts["dropped_queue"] += self._dropped_at_stop
        return self._make_clip(self._clip_id, self._clip_dir, self.stamps, list(self.states))

    def abort(self) -> None:
        """Stop without making a clip: the capture ends, the encoder is killed and the folder is removed.
        For a call that failed after the recording had started."""
        self._discard = True
        self._halt()
        if self.mode == "file":
            with self._finish_lock:
                if self._finished is None:
                    self._wait_writer(2.0)
                    if self._enc is not None:
                        for step in (lambda: self._enc.stdin.close(), self._enc.kill, lambda: self._enc.wait(10)):
                            try:
                                step()
                            except Exception:
                                pass
                        try:
                            self._enc.stderr.close()
                        except Exception:
                            pass
                    self._wait_writer(2.0)
                    self.store.discard_folder(self._clip_dir)
                    self._finished = ("error", ClipError("the recording was abandoned"))
                    self.finished_at = time.monotonic()
        else:
            with self._lock:
                self.ring.clear()
                self._ring_bytes = 0
        self._drain()

    def save_ring(self, last_s: float | None = None) -> Clip:
        """Save the last ``last_s`` seconds of the replay buffer as a clip. The buffer keeps running."""
        with self._lock:
            items = list(self.ring)
        if not items:
            raise ClipError("replay buffer is empty ("
                            + (f"it ran for {MAX_RING_LIFE_S / 60:g} minutes unsaved and ended itself" if self.auto_stopped
                               else self.error or "no frame has arrived yet") + ")")
        if last_s:
            horizon = items[-1][0][0] - int(float(last_s) * 1e7)
            items = [it for it in items if it[0][0] >= horizon]
        cid, folder = self.store.new_folder(recording=True)
        try:
            enc = _start_encoder(folder / "clip.mkv", *self.size, self.fps)
            try:
                for _, jpg in items:
                    enc.stdin.write(cv2.imdecode(jpg, cv2.IMREAD_COLOR).data)
                err = enc.communicate(timeout=120)[1]      # closes stdin itself (see _finish)
            except (OSError, subprocess.TimeoutExpired) as e:      # the encoder died or hangs (disk full)
                enc.kill()
                err = enc.communicate()[1] or repr(e).encode()
            if enc.returncode != 0:
                raise ClipError("encoding the replay buffer failed: " + (last_line(err) or "no message from FFmpeg"))
        except BaseException:
            self.store.discard_folder(folder)
            raise
        w0 = items[0][0][1]
        return self._make_clip(cid, folder, [it[0] for it in items],
                               [s for s in list(self.states) if s[0] >= w0 - 0.5])

    def _make_clip(self, cid, folder, stamps, states) -> Clip:
        ts = np.array([s[0] for s in stamps], np.int64)
        t_video = (ts - ts[0]) / 1e7
        t_wall = np.array([s[1] for s in stamps])
        lat = np.array([s[2] for s in stamps])
        dts = np.diff(t_video) * 1000 if len(ts) > 1 else np.array([0.0])
        nominal = 1000 / self.fps
        st = np.array(states, float) if states else np.zeros((0, 5))
        dur = float(t_video[-1])
        drift = float(((t_wall - t_wall[0]) - t_video)[-1] * 1000) if len(ts) > 1 else 0.0
        act = activity(t_video)
        covered = float((st[:, 2] >= OCCLUDED_ENOUGH).mean()) if len(st) else 0.0
        if self._session is not None:           # what the backend measured while it ran (a headless page's clock fit)
            self.backend = {**self.backend, **dict(self._session.info)}
        backend = self.backend or {"backend": "unknown", "change_driven": True, "frame_time_source": "unknown", "lost": []}
        headless = bool(backend.get("headless"))
        health = {
            "backend": backend["backend"], "encoder": encoder_args()[1],
            "fps_requested": self.fps,
            "display_refresh_hz": self.refresh, "fastest_display_hz": self.max_hz,
            # frame rate while the window was redrawing, and how much of the clip it sat still
            "fps_active": act["fps_active"], "idle_share": act["idle_share"],
            "active_s": act["active_s"], "idle_gaps": act["idle_gaps"], "longest_idle_ms": act["longest_idle_ms"],
            "fps_overall": act["fps_overall"],
            "fps_note": f"fps_active counts only frame intervals up to {act['idle_gap_threshold_ms']:g} ms; longer "
                        "gaps are idle time (the window did not redraw). fps_overall is frames / duration "
                        "and is dominated by idle time for interactive content.",
            "frames": int(len(ts)), "duration_s": round(dur, 3),
            "frame_interval_ms": {"nominal": round(nominal, 2), "median": round(float(np.median(dts)), 2),
                                  "p99": round(float(np.percentile(dts, 99)), 2),
                                  "max": round(float(dts.max()), 2)},
            "gaps_over_2x_nominal": int((dts > 2 * nominal + 1).sum()),
            "gap_note": ("a frame arrives only when the window redraws, so a gap means either no redraw or a "
                         "missed frame; the capture cannot tell the two apart." if backend["change_driven"] else
                         "frames are sampled at a fixed rate, so a gap is a late or missed sample; a window "
                         "that did not redraw shows as duplicate frames instead."),
            "dropped_in_queue": self.counts["dropped_queue"],
            "skipped_by_fps_limit": self.counts["throttled"],
            "resized_frames": self.counts["resized"],
            "duplicate_frames": None,   # these three are filled by the first analysis pass
            "low_change_frames": None,
            "change_cadence": None,
            "minimized_share": round(float(st[:, 1].mean()), 3) if len(st) else 0.0,
            "occluded_share": round(float(st[:, 2].mean()), 3) if len(st) else 0.0,
            "fully_covered_share": round(covered, 3),
            "offscreen_share": round(float(st[:, 4].mean()), 3) if len(st) else 0.0,
            "window_closed": bool(self.closed), "auto_stopped_at_max_duration": bool(self.auto_stopped),
            "clock": {
                "frame_time_source": backend["frame_time_source"],
                "wall_clock_source": "time.time() read in the capture callback",
                "arrival_minus_frame_time_ms_median": round(float(np.median(lat)), 2),
                "wall_vs_frame_clock_drift_ms": round(drift, 3),
                "offset_uncertainty_ms": round(1000 / self.max_hz, 2),
                "note": "Frame times mark when the compositor showed the frame. An app that logs when it "
                        "issued a draw call will read earlier by its render plus compositor latency "
                        "(typically 1-3 refresh intervals).",
            },
        }
        notes = []
        if headless:
            health["headless"] = True
            health["clock"]["note"] = ("Frame times are the browser's own timestamps of each screencast frame, mapped "
                                       "onto the capture clock by an offset fitted on the first frames (clock.fit). "
                                       "There is no display: nothing covers, throttles or minimizes a headless page.")
            if backend.get("clock_fit"):
                health["clock"]["fit"] = backend["clock_fit"]
                if backend["clock_fit"].get("arrival_spread_ms") is not None:
                    health["clock"]["offset_uncertainty_ms"] = backend["clock_fit"]["arrival_spread_ms"]
            if backend.get("screencast"):
                health["screencast"] = backend["screencast"]
            health["backend_limits"] = list(backend.get("lost") or [])
        elif backend["lost"]:
            health["backend_limits"] = backend["lost"]
            notes.append(f"captured with the fallback backend {backend.get('name', backend['backend'])}; see "
                         "backend_limits for what it cannot do (status.features.capture says how to get the full one)")
        if self.info.get("hdr"):
            health["hdr_monitor"] = True
            notes.append(self.info["hdr_note"])
        if self._dropped_at_stop:
            health["dropped_at_stop"] = self._dropped_at_stop
            notes.append(f"{self._dropped_at_stop} frame(s) at the end were dropped: the encoder had not caught up "
                         f"{STOP_WAIT_S:g} s after the recording stopped (lower fps or max_width)")
        if self._ring_trimmed:
            health["replay_buffer_trimmed_frames"] = self._ring_trimmed
            notes.append(f"the replay buffer reached its memory limit ({RING_MAX_BYTES >> 20} MB) and gave up "
                         f"{self._ring_trimmed} older frame(s): it holds less than the seconds asked for "
                         "(lower fps or max_width)")
        if self.fps_clamped:
            notes.append(self.fps_clamped)
        if self.refresh != self.max_hz and not headless:
            notes.append(f"the window is on a {self.refresh} Hz monitor but another monitor runs at {self.max_hz} Hz: "
                         f"apps may redraw, and frames are delivered, at up to {self.max_hz} per second")
        if health["offscreen_share"] > 0.5:
            notes.append("window was mostly off-screen: the system throttles such windows to a few fps")
        if (covered > 0.2 and plat.is_chromium(self.info.get("class", ""))
                and self.hwnd not in UNTHROTTLED):
            health["possible_app_throttling"] = True
            notes.append(f"Chromium window, fully covered for {covered * 100:.0f}% of the recording: Chromium treats "
                         "a covered window as hidden, stops requestAnimationFrame and slows timers to about once "
                         "a second, so the page itself may have run slower than normal. Pixels cannot show that. "
                         "Uncover the window or start the browser with " + " ".join(THROTTLE_FLAGS)
                         + " (the launch tool does).")
        if notes:
            health["notes"] = notes
        source = {"kind": "window", "handle": self.hwnd, "title": self.info["title"],
                  "process": self.info["process"], "class": self.info.get("class"), "fps": self.fps, "native_size": list(self.native_size),
                  "client_rect_in_frame": self.info["client_rect_in_frame"],
                  "mode": self.mode, "change_driven": bool(backend["change_driven"])}
        clip = Clip(cid, folder, folder / "clip.mkv", True, self.size[0], self.size[1], t_video, t_wall,
                    source, health, {k: v for k, v in self.marks.items()},
                    [[round(s[0], 3), int(s[1]), s[2], int(s[3])] for s in states],
                    keep=self.keep, ttl_s=self.ttl_s)
        return self.store.add(clip)

    def status(self) -> dict:
        with self._lock:
            n = len(self.ring) if self.mode == "ring" else len(self.stamps)
            span = (self.ring[-1][0][0] - self.ring[0][0][0]) / 1e7 if self.mode == "ring" and self.ring else None
            mem = self._q_bytes + self._ring_bytes
        out = {"mode": self.mode, "target": {"handle": self.hwnd, "title": self.info["title"]},
               "fps": self.fps, "frames": n, "buffered_s": round(span, 2) if span is not None else None,
               "running_s": round((self.finished_at or time.monotonic()) - self.t_start, 1), "stopped": self.stopped,
               "window_closed": self.closed, "auto_stopped": self.auto_stopped,
               "memory_mb": round(mem / 2 ** 20, 1), "marks": sorted(self.marks), **self.counts}
        if self._ring_trimmed:
            out["replay_buffer_trimmed_frames"] = self._ring_trimmed
        if self.error:
            out["error"] = self.error
        if self._finished is not None:
            out["finished"] = self._finished[1].id if self._finished[0] == "clip" else f"failed: {self._finished[1]}"
        return out


def backend_note(hwnd: int | None = None) -> dict:
    """{"capture_backend": {...}} when live frames come from a fallback backend, saying what it cannot
    do; {} with the full backend, and for a headless page (its stills are exact). Goes into the result of
    anything that captures a live window."""
    if hwnd is not None and plat.is_headless(hwnd):
        return {}
    b = plat.capture_backend()
    if not b.get("lost"):
        return {}
    return {"capture_backend": {"backend": b["backend"], "name": b["name"], "limits": b["lost"],
                                "note": "a fallback: status.features.capture says how to get the full backend"}}


def to_bgr(buf: np.ndarray) -> np.ndarray:
    """A frame as the backend delivers it (BGRA or BGR) as a BGR array of its own."""
    if buf.ndim == 3 and buf.shape[2] == 4:
        return cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(buf)


def grab_frame(hwnd: int, timeout_s: float = 2.0, full_page: bool = False) -> np.ndarray:
    """One live frame of a window (BGR). A headless page is captured with Page.captureScreenshot (exact
    pixels); full_page: its whole document, not only the viewport."""
    if plat.is_headless(hwnd):
        return plat.headless.screenshot(hwnd, full_page)
    with FrameTap(hwnd, timeout_s) as tap:
        return tap.latest()[2]


class FrameTap:
    """A running capture of one window that keeps only its newest frame.

    For screenshots that must show something that has just happened (a pose that was just set, a window
    that was just resized): the caller notes the time, acts, and then asks for frames presented after
    that time. With a redraw-driven backend frames arrive only when the window redraws, as in a recording.
    """

    def __init__(self, hwnd: int, timeout_s: float = 2.0):
        self.hwnd, self.timeout_s = hwnd, timeout_s
        self._lock = threading.Lock()
        self._latest = None           # (sequence number, frame time in 100 ns of the capture clock, BGR image)
        self._seq = 0
        self.closed = False
        self.backend: dict = {}
        self._session = None

    def __enter__(self) -> "FrameTap":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _on_frame(self, buf, ts) -> None:
        now = plat.clock_100ns()
        if abs(ts - now) > 5_000_000:          # frame time unusable: fall back to arrival time
            ts = now
        img = to_bgr(buf)
        with self._lock:
            self._seq += 1
            self._latest = (self._seq, ts, img)

    def _on_closed(self) -> None:
        self.closed = True

    def start(self) -> "FrameTap":
        self._session = plat.open_capture(self.hwnd, self._on_frame, self._on_closed, exact=True)
        self.backend = dict(self._session.info)
        t_end = time.monotonic() + self.timeout_s
        while self._latest is None and time.monotonic() < t_end:
            time.sleep(0.005)
        if self._latest is None:
            self.stop()
            raise ClipError("no frame arrived (window hidden or not capturable)")
        return self

    def latest(self) -> tuple[int, int, np.ndarray]:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            try:
                session.stop()
            except Exception:
                pass


def differs(a: np.ndarray | None, b: np.ndarray | None, level: int = 3, pixels: int = 3) -> bool:
    """Two frames show different pictures: at least ``pixels`` pixels differ by more than ``level``."""
    if a is None or b is None or a.shape != b.shape:
        return True
    d = cv2.absdiff(a, b)
    return int(np.count_nonzero(d.max(2) > level)) >= pixels


def _part(img, other, box):
    """The watched part of a frame: the box, when both frames have the same size and the box lies inside."""
    if box is None or img is None or other is None or img.shape != other.shape:
        return img
    x, y, w, h = box
    if x < 0 or y < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
        return img
    return img[y:y + h, x:x + w]


def wait_presented(tap, t_cmd: int, before: np.ndarray | None, confirmed: bool = False, settle_ms: float = 80,
                   timeout_ms: float = 3000, clock=time.perf_counter, sleep=time.sleep,
                   box: list | None = None) -> tuple[np.ndarray, dict]:
    """After something was told to change at capture-clock time ``t_cmd`` (100 ns units), return the frame that shows it.

    t_cmd 0 means "since ``before`` was taken": every frame counts, including the one already on screen
    (for a change the caller made with its own tools before this call). ``box`` [x, y, w, h] limits the
    comparison to that part of the window, so a change elsewhere (a log panel, a clock) is not taken for
    the awaited one; frames of another size are always a change.

    A frame counts when the compositor presented it after t_cmd. The wait ends when
      - such a frame differs from ``before`` and no further change arrived for settle_ms ("changed"); or
      - ``confirmed`` is set (the app itself reported that it drew, e.g. two animation frames in a page)
        and what it presented equals ``before`` ("confirmed_unchanged": the new state looks the same); or
      - timeout_ms passed. Without a change that is "timeout" (presented false); with changes still
        arriving it is "changed_not_settled" (the content animates by itself).
    """
    t0 = clock()
    last_seq = None
    shown = before
    first_new = changed_at = None
    changes = frames = 0
    while True:
        seq, ts, img = tap.latest()
        el = (clock() - t0) * 1000
        if seq != last_seq:
            last_seq = seq
            if ts > t_cmd:
                frames += 1
                if first_new is None:
                    first_new = el
                if differs(_part(img, shown, box), _part(shown, img, box)):
                    shown, changed_at, changes = img, el, changes + 1
        info = None
        if changed_at is not None:
            if el - changed_at >= settle_ms:
                info = {"presented": True, "evidence": "changed"}
            elif el >= timeout_ms:
                info = {"presented": True, "evidence": "changed_not_settled"}
        elif confirmed and ((first_new is not None and el - first_new >= settle_ms) or el >= max(250.0, 3 * settle_ms)):
            info = {"presented": True, "evidence": "confirmed_unchanged"}
        elif el >= timeout_ms:
            info = {"presented": False, "evidence": "timeout"}
        if getattr(tap, "closed", False) and info is None:
            info = {"presented": False, "evidence": "window_closed"}
        if info:
            info.update(wait_ms=round(el, 1), first_change_ms=None if changed_at is None else round(changed_at, 1),
                        frames_after_command=frames, changes=changes)
            return shown, info
        sleep(0.002)


def grab_settled(hwnd: int, settle_ms: float = 120, timeout_ms: float = 1500, full_page: bool = False) -> np.ndarray:
    """One frame of a window, taken once it has stopped changing (after a resize or a scroll). A headless
    page has drawn what it was told once two animation frames have run."""
    if plat.is_headless(hwnd):
        plat.headless.presented(hwnd, 2)
        return plat.headless.screenshot(hwnd, full_page)
    with FrameTap(hwnd) as tap:
        _, ts, first = tap.latest()
        img, _ = wait_presented(tap, ts, first, confirmed=True, settle_ms=settle_ms, timeout_ms=timeout_ms)
        return img
