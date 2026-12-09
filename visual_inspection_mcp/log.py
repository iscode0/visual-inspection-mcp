"""The server's log: one rolling text file, light by default, written so that it can be shared.

    <data folder>/logs/server.log, 1 MB a file, 3 backups (server.log.1 .. .3)
    (the per-user data folder: see config.py; status reports the path)

Several servers may write the one file. The file is opened for each line and closed again, so that
whichever server reaches the size limit can rename it; a rollover that still cannot rename (some other
program holds the file) changes nothing and is tried again later, and a file that has grown to twice the
limit is cut back to empty rather than left to grow.

One line per tool call (tool, key arguments, duration, result size, error), plus server start and stop,
what the sweep and the reaper deleted, and launch / close events. Never image data or the contents of a
capture: only sizes, token counts and file paths.

Errors: every tool result that is an error gets an id ("e_3fa9c1"), which is in the result (with the
log's path) and on its log line, so the two can be matched. recent() lists the last errors and warnings.

Never written, at any level: the values of "headers", "command" and "body" (hook commands, tokens).

Sharing: personal text can only enter the log as a value of a few named keys (window titles, paths,
URLs, free text such as questions and labels) or inside an error message. export_redacted() writes a copy
with home and user folders replaced by placeholders, other paths (drive, network share or relative, when
they are the value of a path key) cut to a placeholder and their file name, and titles, URLs and free
text hashed with a salt that is new for every export (or cut short).

Environment:
    VISUAL_INSPECTION_LOG       "info" (default) | "debug" (full arguments and results, capture internals) | "off"
    VISUAL_INSPECTION_LOG_DIR   another folder for the log

    python -m visual_inspection_mcp.log [--titles hash|truncate|keep] [out_file]     writes the redacted copy
"""
from __future__ import annotations

import collections
import datetime as dt
import getpass
import hashlib
import json
import logging
import os
import re
import secrets
import sys
import tempfile
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import config, files

ROOT = Path(__file__).resolve().parent.parent      # where the package is installed: "<TOOL>" in a redacted copy
LOG_DIR = config.log_dir()
LOG_FILE = LOG_DIR / "server.log"
MAX_BYTES, BACKUPS = 1_000_000, 3
HEADER = ("# visual-inspection MCP server log. One line per tool call, plus start, stop, sweep, reaper,\n"
          "# launch and close events. No image data. Rolls over at 1 MB, 3 backups. Safe to delete at any time.\n"
          "# It may hold window titles, file paths and URLs: to share it, make a redacted copy with\n"
          "#   status(export=\"hash\")   or   python -m visual_inspection_mcp.log\n"
          "# Verbose: set VISUAL_INSPECTION_LOG=debug in the server's environment. Off: VISUAL_INSPECTION_LOG=off.\n")
# values of these keys are hashed on export: titles, URLs, and free text a caller typed
TITLE_KEYS = ("title", "wait_title", "url", "query", "text", "name", "window", "expression", "command",
              "question", "label", "mark", "mark_name", "selector", "key", "scope", "anchor", "names",
              "automation_id", "body")
# values of these keys are paths on export, whatever they look like (relative, UNC, drive): folder -> placeholder
PATH_KEYS = ("path", "file", "exe", "folder", "profile_dir", "args", "crop_path", "redacted_log", "full_table_csv",
             "stored_in", "cwd")
MASKED_KEYS = ("headers", "command", "body", "token", "samples")   # never written to the log, at any level
SAFE_HEADS = ("<TOOL>", "<TEMP>", "<DATA>")                  # a file name under these was made by the tool: it stays readable

log = logging.getLogger("visual_inspection_mcp")
log.addHandler(logging.NullHandler())
log.propagate = False
_recent: collections.deque = collections.deque(maxlen=100)      # errors and warnings of this process


class _Rolling(RotatingFileHandler):
    """A rotating file that starts every new file with the header, and never lets a failed rollover
    (another server holds the file open) stop the server."""

    def _open(self):
        stream = super()._open()
        try:
            if stream.tell() == 0:
                stream.write(HEADER)
                stream.flush()
        except OSError:
            pass
        return stream

    _retry_at = 0.0

    def emit(self, record):
        """Write one line, then let go of the file: a server that holds it open stops every other server
        from rolling it over (Windows cannot rename an open file)."""
        try:
            super().emit(record)
        finally:
            self._release()

    def _release(self) -> None:
        if self.stream is not None:
            try:
                self.stream.close()
            except OSError:
                pass
            self.stream = None

    def shouldRollover(self, record):
        if time.monotonic() < self._retry_at:       # the last rename failed: only the hard size limit counts for now
            try:
                return self.maxBytes > 0 and os.path.getsize(self.baseFilename) > 2 * self.maxBytes
            except OSError:
                return False
        return super().shouldRollover(record)

    def doRollover(self):
        """Roll over only when the current file can really be renamed. The stock handler shifts the backups
        first and renames second; when the rename then fails (another server has the file open) every later
        line shifts the backups again and destroys one."""
        self._release()
        base = self.baseFilename
        aside = f"{base}.{os.getpid()}.rolling"
        try:
            files.replace(base, aside, wait=False)
        except FileNotFoundError:
            return
        except OSError:
            # Somebody holds the file. Leave the backups alone and try again later; a file that has
            # reached twice the limit is emptied, so it cannot grow without end.
            self._retry_at = time.monotonic() + 30
            try:
                if os.path.getsize(base) > 2 * max(1, self.maxBytes):
                    with open(base, "w", encoding="utf-8") as fh:
                        fh.write(HEADER + "# (emptied: it had grown to twice its size limit while another "
                                          "program kept it from rolling over)\n")
            except OSError:
                pass
            return
        try:
            for k in range(self.backupCount - 1, 0, -1):
                src, dst = f"{base}.{k}", f"{base}.{k + 1}"
                if os.path.exists(src):
                    files.replace(src, dst, wait=False)
            if self.backupCount > 0:
                files.replace(aside, f"{base}.1", wait=False)
            else:
                os.remove(aside)
        except OSError:
            try:        # a backup is held open: keep the lines by putting them back in front
                files.replace(aside, f"{base}.1", wait=False)
            except OSError:
                pass

    def handleError(self, record):       # a log line that cannot be written is dropped
        pass


class _Memory(logging.Handler):
    """Keeps the warnings and errors of this process, so status can list them even with the file off."""

    def emit(self, record):
        try:
            _recent.append({"time": dt.datetime.fromtimestamp(record.created).isoformat(timespec="milliseconds"),
                            "level": record.levelname, **getattr(record, "fields", {"message": record.getMessage()})})
        except Exception:
            pass


_memory = _Memory(level=logging.WARNING)
log.addHandler(_memory)
if log.level == logging.NOTSET:
    log.setLevel(logging.INFO)


def setup(role: str = "server") -> str | None:
    """Start writing the log. Returns its path, or None when logging is off or the file cannot be opened."""
    level = (os.environ.get("VISUAL_INSPECTION_LOG") or "info").strip().lower()
    if level in ("off", "0", "none", "false"):
        return None
    if any(isinstance(h, _Rolling) for h in log.handlers):
        return str(LOG_FILE)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        h = _Rolling(LOG_FILE, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8", delay=False)
    except OSError:
        return None
    h.setFormatter(logging.Formatter(f"%(asctime)s.%(msecs)03d %(levelname)-5s {role}[{os.getpid()}] %(message)s",
                                     "%Y-%m-%d %H:%M:%S"))
    log.addHandler(h)
    log.setLevel(logging.DEBUG if level in ("debug", "verbose", "1") else logging.INFO)
    return str(LOG_FILE)


def state() -> dict:
    on = any(isinstance(h, _Rolling) for h in log.handlers)
    return {"path": str(LOG_FILE), "enabled": on, "level": logging.getLevelName(log.level) if on else "OFF",
            "max_bytes": MAX_BYTES, "backups": BACKUPS,
            "env": "VISUAL_INSPECTION_LOG=info|debug|off, VISUAL_INSPECTION_LOG_DIR=folder", "safe_to_delete": True,
            "share": 'it may hold window titles, paths and URLs: status(export="hash") writes a redacted copy'}


def brief(v, limit: int = 70):
    """An argument as it goes into the log: short, never a blob, and still valid JSON with its keys kept (so
    that personal values can be found by their key when the log is redacted)."""
    if isinstance(v, str):
        return v if len(v) <= limit else v[:limit - 3] + "..."
    if isinstance(v, (int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): brief(x, limit) for k, x in list(v.items())[:12]}
    if isinstance(v, (list, tuple)):
        return [brief(x, limit) for x in v[:8]] + ([f"... {len(v) - 8} more"] if len(v) > 8 else [])
    return brief(str(v), limit)


def masked(v):
    """Arguments or a result with the values that must never be logged taken out: hook commands, HTTP
    headers (tokens) and request bodies, wherever they are nested."""
    if isinstance(v, dict):
        return {k: ("<not logged>" if str(k) in MASKED_KEYS and x not in (None, "", {}, []) else masked(x))
                for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [masked(x) for x in v]
    return v


def _image_tokens(o) -> int:
    """The image tokens a result reports (each picture entry has path, size and tokens)."""
    if isinstance(o, dict):
        own = int(o["tokens"]) if isinstance(o.get("tokens"), (int, float)) and "path" in o and "size" in o else 0
        return own + sum(_image_tokens(v) for k, v in o.items() if k != "native")
    if isinstance(o, list):
        return sum(_image_tokens(v) for v in o)
    return 0


def tool_call(name: str, args: dict, result, t0: float) -> None:
    """One line for a finished tool call. An error result is given an id, which is put into the result
    together with the log's path, so the caller can quote both."""
    try:
        ms = (time.perf_counter() - t0) * 1000
        failed = isinstance(result, dict) and "error" in result
        if failed:
            result["error_id"] = "e_" + uuid.uuid4().hex[:6]
            if any(isinstance(h, _Rolling) for h in log.handlers):
                result["log"] = str(LOG_FILE)
        if not failed and not log.isEnabledFor(logging.INFO):
            return
        args = masked(args)
        text = json.dumps(masked(result), default=str, separators=(",", ":"))
        given = {k: brief(v) for k, v in args.items() if v not in (None, "", False, 0, [], {})}
        line = (f"call {name} {json.dumps(given, default=str, separators=(',', ':'))} -> {ms:.0f} ms, {len(text)} chars "
                f"(~{len(text) // 4} tokens)")
        img = _image_tokens(result)
        if img:
            line += f", pictures ~{img} tokens"
        if failed:
            trace = " / ".join(t.strip() for t in str(result.get("trace") or "").strip().splitlines()[-6:])
            line += f" ERROR [{result['error_id']}] {brief(str(result['error']), 300)}" + (f" | {trace}" if trace else "")
            log.error(line, extra={"fields": {"id": result["error_id"], "tool": name, "message": brief(str(result["error"]), 300),
                                              **({"trace": trace} if trace else {})}})
        else:
            log.info(line)
            warn = result.get("warning") if isinstance(result, dict) else None
            if warn:
                log.warning(f"warn {name}: {brief(str(warn), 300)}",
                            extra={"fields": {"tool": name, "message": brief(str(warn), 300)}})
        if log.isEnabledFor(logging.DEBUG):
            log.debug(f"  args {json.dumps(args, default=str)[:4000]}")
            log.debug(f"  result {text[:4000]}")
    except Exception:       # logging never breaks a tool
        pass


_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) (WARNING|ERROR|CRITICAL)\s+\S+ (.*)$")
_ERR = re.compile(r"^call (\S+) .*? ERROR \[(e_[0-9a-f]+)\] (.*?)(?: \| (.*))?$")
_WARN = re.compile(r"^warn (\S+): (.*)$")


def _when(since) -> float | None:
    """since: seconds ago (a number), an epoch time, or an ISO / "HH:MM:SS" time."""
    if since in (None, "", 0):
        return None
    try:
        v = float(since)
        return v if v > 1e9 else time.time() - v
    except (TypeError, ValueError):
        pass
    s = str(since).strip()
    try:
        if re.fullmatch(r"\d\d:\d\d(:\d\d(\.\d+)?)?", s):
            s = dt.date.today().isoformat() + "T" + s
        return dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        raise ValueError(f"since {since!r}: give seconds ago, an epoch time, an ISO time or HH:MM:SS") from None


def recent(n: int = 5, since=None) -> list[dict]:
    """The last n errors and warnings, newest last: from the log file (so those of an earlier server are
    there too) and from this process's memory (so they are there with the file off)."""
    t_min = _when(since)
    rows: dict[str, dict] = {}
    files = [LOG_FILE.with_name(LOG_FILE.name + ".1"), LOG_FILE]
    for f in files:
        try:
            with open(f, "rb") as fh:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 400_000))
                text = fh.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        for ln in text.splitlines():
            m = _LINE.match(ln)
            if not m:
                continue
            row = {"time": m.group(1).replace(" ", "T"), "level": m.group(2)}
            e, w = _ERR.match(m.group(3)), _WARN.match(m.group(3))
            if e:
                row.update(id=e.group(2), tool=e.group(1), message=e.group(3), **({"trace": e.group(4)} if e.group(4) else {}))
            elif w:
                row.update(tool=w.group(1), message=w.group(2))
            else:
                row["message"] = m.group(3)[:300]
            rows[row.get("id") or row["time"] + row["message"][:40]] = row
    for r in list(_recent):
        rows.setdefault(r.get("id") or r["time"] + str(r.get("message"))[:40], r)
    out = sorted(rows.values(), key=lambda r: r["time"])
    if t_min is not None:
        out = [r for r in out if dt.datetime.fromisoformat(r["time"]).timestamp() >= t_min]
    return out[-max(0, int(n)):] if n else []


# --------------------------------------------------------------------------- a copy that can be shared

def _places() -> list[tuple[str, str]]:
    """Folders that say who the user is, longest first, with the placeholder that replaces each."""
    out = []
    for p, name in ((str(ROOT), "<TOOL>"), (str(config.data_dir()), "<DATA>"), (str(config.clips_dir()), "<DATA>"),
                    (tempfile.gettempdir(), "<TEMP>"), (os.environ.get("LOCALAPPDATA"), "<LOCALAPPDATA>"),
                    (os.environ.get("APPDATA"), "<APPDATA>"), (str(Path.home()), "<HOME>")):
        if p:
            out.append((str(p).rstrip("\\/"), name))
    return sorted(set(out), key=lambda t: -len(t[0]))


def _mask_title(v: str, titles: str, salt: str = "") -> str:
    if titles == "keep" or not v:
        return v
    if titles.startswith("truncate"):
        n = int(titles.split(":")[1]) if ":" in titles else 4
        return v[:n] + "..." if len(v) > n else v
    return "#" + hashlib.sha256((salt + v).encode("utf-8")).hexdigest()[:8]


_STR = r'"((?:[^"\\]|\\.)*)"'
_HEADS = "<HOME>|<TEMP>|<TOOL>|<DATA>|<LOCALAPPDATA>|<APPDATA>|<UNC>|<PATH>"


def _unjson(raw: str) -> str:
    try:
        return json.loads('"' + raw + '"')
    except ValueError:
        return raw


def redact(text: str, titles: str = "hash", user: str | None = None, salt: str | None = None) -> str:
    """Log text with what is personal taken out.

    - The user's folders become placeholders (<HOME>, <TEMP>, ...). Any other path, on a drive or a network
      share (\\\\server\\share\\...), keeps a placeholder (<PATH>, <UNC>); the folders, server and share go.
    - A file name keeps its extension and has its stem hashed, except under the tool's own folder and the
      temp folder, where the tool made the name.
    - A value of a path key (PATH_KEYS) is treated as a path whatever it looks like, so a relative path
      loses its folders too.
    - Values of the title-like and free-text keys (TITLE_KEYS: titles, URLs, questions, labels, marks,
      selectors, keys) are hashed (titles "hash", the default), cut short ("truncate" or "truncate:N") or
      left ("keep"). The same values are replaced inside error messages, and short ones where they stand
      in quotes.
    - The user name is replaced wherever it still stands.

    The hash is salted with ``salt`` (random for each call when not given), so the same value gets the same
    hash inside one export, lines can still be matched up, and a guessed title cannot be confirmed."""
    user = user or getpass.getuser()
    salt = secrets.token_hex(8) if salt is None else salt
    seen: set[str] = set()

    def hide(val: str) -> str:
        if isinstance(val, str) and val:
            seen.add(val)
            return _mask_title(val, titles, salt)
        return val

    def title(m):
        return f'"{m.group(1)}":' + json.dumps(hide(_unjson(m.group(2))))

    def title_list(m):
        return f'"{m.group(1)}":[' + re.sub(_STR, lambda q: json.dumps(hide(_unjson(q.group(1)))), m.group(2)) + "]"
    keys = "|".join(TITLE_KEYS)
    text = re.sub(r'"(%s)":%s' % (keys, _STR), title, text)
    text = re.sub(r'"(%s)":\[([^\]]*)\]' % keys, title_list, text)
    if titles != "keep":                              # the same values inside error messages and launch lines
        for val in sorted((s for s in seen if len(s) >= 2), key=len, reverse=True):
            forms = {val, json.dumps(val)[1:-1]}
            if len(val) >= 4:
                for form in forms:
                    text = text.replace(form, _mask_title(val, titles, salt))
            else:                                     # a short value only where it is quoted: 'ok', "ok"
                for form in forms:
                    for q in ("'", '"', '\\"'):
                        text = text.replace(q + form + q, q + _mask_title(val, titles, salt) + q)
    for folder, name in _places():
        for form in {folder, folder.replace("\\", "\\\\"), folder.replace("\\", "/")}:
            text = re.sub(re.escape(form), lambda _m, n=name: n, text, flags=re.IGNORECASE)

    def tail(parts: list[str], head: str, keyed: bool) -> str:
        """Placeholder + file name. A file name outside the tool's own and the temp folder is the user's: it
        is hashed and keeps only its extension (text after the name, in an error message, stays)."""
        if not parts:
            return head
        name = parts[-1]
        if titles != "keep" and head not in SAFE_HEADS:
            m = re.match(r"^(.+?)(\.[A-Za-z0-9]{1,5})(\s.*)?$", name)
            if m:
                name = _mask_title(m.group(1), titles, salt) + m.group(2) + (m.group(3) or "")
            elif keyed:
                name = _mask_title(name, titles, salt)
        return head + ("/.../" if len(parts) > 1 else "/") + name

    # a network path: \\\\server\\share\\... as written, or with every backslash doubled (JSON, repr)
    def unc(m):
        parts = [x for x in re.split(r"[\\/]+", m.group(0)) if x]
        return tail(parts[2:], "<UNC>", False) if len(parts) > 2 else "<UNC>"
    text = re.sub(r"(?<![\\\w<>/.])(?:\\{4}|\\{2}|//)[A-Za-z0-9._$-]+(?:\\{1,2}|/)[^\"'|;<>*?\n]*", unc, text)

    # every path keeps its placeholder (or <PATH>) and its file name; the folders between go. A path may hold
    # spaces, so it runs to the next quote, bar, semicolon or line end
    def path(m):
        whole = m.group(0)
        head = m.group(1) if m.group(1).startswith("<") else "<PATH>"
        parts = [x for x in re.split(r"[\\/]+", whole[len(m.group(1)):]) if x]
        return tail(parts, head, False)
    text = re.sub(r"((?<![A-Za-z<])[A-Za-z]:|<HOME>|<TEMP>|<TOOL>|<DATA>|<LOCALAPPDATA>|<APPDATA>)[\\/][^\"'|;<>*?\n]*", path, text)

    # values of the path keys: whatever is left of them (a relative path, a bare file name) is a path too
    def keyed_value(raw: str) -> str:
        val = _unjson(raw)
        if not val:
            return raw
        m = re.match(r"(%s)(?:/\.\.\./|/)?(.*)$" % _HEADS, val)
        if m:                                           # already a placeholder path: only its name is left to hide
            head, rest = m.group(1), m.group(2)
            parts = [x for x in re.split(r"[\\/]+", rest) if x and x != "..."]
            many = "/.../" in val or len(parts) > 1
            out = tail(parts[-1:], head, True) if parts else head
            return json.dumps(out.replace(head + "/", head + "/.../", 1) if many and parts else out)[1:-1]
        if val.startswith("-") or re.fullmatch(r"[\w.-]{1,24}", val) and "." not in val:
            return raw                                  # a switch or a bare word (an args entry), not a path
        parts = [x for x in re.split(r"[\\/]+", val) if x]
        return json.dumps(tail(parts, "<PATH>", True))[1:-1]

    def keyed(m):
        return f'"{m.group(1)}":"' + keyed_value(m.group(2)) + '"'

    def keyed_list(m):
        return f'"{m.group(1)}":[' + re.sub(_STR, lambda q: '"' + keyed_value(q.group(1)) + '"', m.group(2)) + "]"
    pkeys = "|".join(PATH_KEYS)
    text = re.sub(r'"(%s)":%s' % (pkeys, _STR), keyed, text)
    text = re.sub(r'"(%s)":\[([^\]]*)\]' % pkeys, keyed_list, text)
    if user and len(user) >= 3:
        text = re.sub(re.escape(user), "<USER>", text, flags=re.IGNORECASE)
    return text


def export_redacted(out: str | os.PathLike | None = None, titles: str = "hash") -> dict:
    """Write a redacted copy of the log (the current file and its backups, oldest first) and return where."""
    if titles not in ("hash", "keep") and not titles.startswith("truncate"):
        raise ValueError('titles is "hash", "truncate", "truncate:N" or "keep"')
    parts = []
    for k in range(BACKUPS, -1, -1):
        f = LOG_FILE.with_name(LOG_FILE.name + (f".{k}" if k else ""))
        try:
            parts.append(f.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    if not parts:
        raise ValueError(f"there is no log at {LOG_FILE} (is VISUAL_INSPECTION_LOG off?)")
    text = redact("".join(parts), titles)
    dest = Path(out) if out else LOG_DIR / "server.redacted.log"
    dest.write_text("# REDACTED COPY for sharing: user folders -> <HOME> / <TEMP> / <TOOL> / <DATA>, other paths -> <PATH>/name or "
                    "<UNC>/name (a caller's own file name hashed), "
                    f"window titles, URLs and free text (questions, labels, marks, selectors, keys) -> {titles}, "
                    "user name -> <USER>. Hashes are salted afresh for every export. "
                    "Read it once before posting it.\n" + text, encoding="utf-8")
    return {"redacted_log": str(dest), "lines": text.count("\n"), "titles": titles,
            "note": "read it once before posting it: an error message can still quote something personal "
                    "(a word of a title, a name inside free text)"}


if __name__ == "__main__":
    a = sys.argv[1:]
    mode = "hash"
    if "--titles" in a:
        i = a.index("--titles")
        mode = a[i + 1]
        del a[i:i + 2]
    print(json.dumps(export_redacted(a[0] if a else None, mode), indent=1))
