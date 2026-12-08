"""Processes on Windows: liveness, the process tree, and starting programs through WMI.

WMI (through ``pywin32``) is optional. A program started by the WMI service is not a child of this
process, which matters twice: it has no right to take the keyboard focus (a child of the foreground
process has), and it is outside the job object an MCP client may hold its server in, so it can outlive
the session. Without pywin32, or with VISUAL_INSPECTION_NO_WMI=1 (for machines whose security rules
block process creation through WMI), programs are started as ordinary child processes instead.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import importlib.util
import os
import subprocess
import time

from ... import config

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
kernel32.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
kernel32.CreateToolhelp32Snapshot.restype = wt.HANDLE
kernel32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
kernel32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
kernel32.GetProcessTimes.argtypes = [wt.HANDLE] + [ctypes.POINTER(wt.FILETIME)] * 4

QUERY_LIMITED, SYNCHRONIZE, TERMINATE = 0x1000, 0x100000, 0x0001
SW_HIDE, SW_SHOWMINNOACTIVE = 0, 7
PYWIN32_HINT = "pip install pywin32"


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
                ("szExeFile", wt.WCHAR * 260)]


kernel32.Process32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
kernel32.Process32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]


def pid_alive(pid: int) -> bool:
    h = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
    if not h:
        return False
    try:
        return kernel32.WaitForSingleObject(h, 0) == 0x102    # WAIT_TIMEOUT: still running
    finally:
        kernel32.CloseHandle(h)


def process_name(pid: int) -> str:
    h = kernel32.OpenProcess(QUERY_LIMITED, False, int(pid))
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        n = wt.DWORD(1024)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            return os.path.basename(buf.value)
        return ""
    finally:
        kernel32.CloseHandle(h)


def _children() -> dict[int, list[int]]:
    """{parent id: [process ids]} as the system records them now."""
    snap = kernel32.CreateToolhelp32Snapshot(0x2, 0)
    kids: dict[int, list[int]] = {}
    e = _PROCESSENTRY32W()
    e.dwSize = ctypes.sizeof(e)
    try:
        ok = kernel32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            kids.setdefault(e.th32ParentProcessID, []).append(e.th32ProcessID)
            ok = kernel32.Process32NextW(snap, ctypes.byref(e))
    finally:
        kernel32.CloseHandle(snap)
    return kids


def process_tree(pid: int) -> set[int]:
    """pid and all its descendants.

    Windows reuses process ids. A process whose parent has exited still records that parent's id, and a
    new process can be given the same id: the old process then looks like its child. A real child is never
    older than its parent, so one that is older is left out. This set decides which windows are asked to
    close and which processes are ended, so a stranger must not get into it.
    """
    kids = _children()
    out, todo = {pid}, [pid]
    while todo:
        parent = todo.pop()
        born = process_started(parent)
        for k in kids.get(parent, []):
            if k in out:
                continue
            started = process_started(k)
            if born is not None and started is not None and started < born:
                continue                    # older than its "parent": the id was reused
            out.add(k)
            todo.append(k)
    return out


def process_started(pid: int) -> float | None:
    """When the process was created, as epoch seconds; None when it cannot be read."""
    h = kernel32.OpenProcess(QUERY_LIMITED, False, int(pid))
    if not h:
        return None
    try:
        made, a, b, c = wt.FILETIME(), wt.FILETIME(), wt.FILETIME(), wt.FILETIME()
        if not kernel32.GetProcessTimes(h, ctypes.byref(made), ctypes.byref(a), ctypes.byref(b), ctypes.byref(c)):
            return None
        return ((made.dwHighDateTime << 32 | made.dwLowDateTime) - 116444736000000000) / 1e7
    finally:
        kernel32.CloseHandle(h)


def kill(pid: int) -> None:
    h = kernel32.OpenProcess(TERMINATE, False, int(pid))
    if h:
        kernel32.TerminateProcess(h, 1)
        kernel32.CloseHandle(h)


class WmiProcess:
    """A process this server did not create itself (the WMI service did), known by its id."""

    def __init__(self, pid: int):
        self.pid, self.returncode = pid, None

    def poll(self):
        if self.returncode is None and not pid_alive(self.pid):
            self.returncode = 0
        return self.returncode

    def wait(self, timeout: float | None = None):
        t_end = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if t_end is not None and time.monotonic() >= t_end:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(0.05)
        return self.returncode


def wmi_state() -> dict:
    """Whether programs can be started through WMI, for status.features."""
    if config.flag("NO_WMI"):
        return {"available": False, "reason": f"turned off with {config.name('NO_WMI')}"}
    if importlib.util.find_spec("win32com") is None:
        return {"available": False, "reason": "the pywin32 package is not installed", "install": PYWIN32_HINT}
    return {"available": True}


def start_via_wmi(cmd: list[str], cwd: str | None, show: int) -> WmiProcess | None:
    """Start the program as a child of the WMI service. None when WMI is off, missing or refused."""
    if not wmi_state()["available"]:
        return None
    try:
        import pythoncom
        import win32com.client
        pythoncom.CoInitialize()
        try:
            wmi = win32com.client.GetObject("winmgmts:")
            startup = wmi.Get("Win32_ProcessStartup").SpawnInstance_()
            startup.ShowWindow = show
            method = wmi.Get("Win32_Process")
            params = method.Methods_("Create").InParameters.SpawnInstance_()
            params.CommandLine = subprocess.list2cmdline(cmd)
            if cwd:
                params.CurrentDirectory = str(cwd)
            params.ProcessStartupInformation = startup
            out = method.ExecMethod_("Create", params)
            code, pid = int(out.ReturnValue), int(out.ProcessId or 0)
            del out, params, method, startup, wmi          # release the COM objects before leaving COM
            if code == 0 and pid:
                return WmiProcess(pid)
        finally:
            pythoncom.CoUninitialize()
    except Exception:
        pass
    return None


def start_unfocused(cmd: list[str], cwd: str | None = None):
    """Start a program whose window must not take the focus. Returns (process, "wmi" | "child process").

    Through WMI the program has no right to the foreground at all. As a child process it is started
    minimized and inactive (what a shortcut set to "Run: Minimized" does; browsers honour it, and they
    ignore SW_SHOWNOACTIVATE); the caller restores the window without activating it.
    """
    proc = start_via_wmi(cmd, cwd, SW_SHOWMINNOACTIVE)
    if proc is not None:
        return proc, "wmi"
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = SW_SHOWMINNOACTIVE
    proc = subprocess.Popen(cmd, startupinfo=si, cwd=cwd or None, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc, "child process"


def start_detached(cmd: list[str], cwd: str | None = None) -> bool:
    """Start a helper so that it outlives this process.

    An MCP client may hold the server in a job object that kills every process in it when the session
    closes, and may forbid leaving the job. A process created through WMI is outside any such job; that
    is tried first. The plain detached start that follows may end with the client.
    """
    if start_via_wmi(cmd, cwd, SW_HIDE) is not None:
        return True
    flags = 0x00000008 | 0x00000200 | 0x08000000      # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    kw = dict(cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    for extra in (0x01000000, 0):                    # CREATE_BREAKAWAY_FROM_JOB first; the job may forbid it
        try:
            subprocess.Popen(cmd, creationflags=flags | extra, **kw)
            return True
        except OSError:
            continue
    return False
