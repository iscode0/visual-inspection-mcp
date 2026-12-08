"""Where Chromium-family browsers are installed on Windows: the registry's App Paths, then the usual folders."""
from __future__ import annotations

import os
import winreg

# family, name for people, program file, folders under Program Files / Program Files (x86) / %LOCALAPPDATA%
KNOWN = (("chrome", "Google Chrome", "chrome.exe", (r"Google\Chrome\Application",)),
         ("chromium", "Chromium", "chrome.exe", (r"Chromium\Application",)),
         ("brave", "Brave", "brave.exe", (r"BraveSoftware\Brave-Browser\Application",)),
         ("vivaldi", "Vivaldi", "vivaldi.exe", (r"Vivaldi\Application",)),
         ("edge", "Microsoft Edge", "msedge.exe", (r"Microsoft\Edge\Application",)))
APP_PATHS = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"


def _registered(exe: str) -> list[str]:
    """Paths the program registered for itself (per user first, then per machine)."""
    out = []
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, APP_PATHS + "\\" + exe) as key:
                value, _kind = winreg.QueryValueEx(key, None)
        except OSError:
            continue
        if isinstance(value, str) and value.strip():
            out.append(os.path.expandvars(value.strip().strip('"')))
    return out


def _roots() -> list[str]:
    drive = os.environ.get("SystemDrive") or "C:"
    roots = [os.environ.get("ProgramFiles") or os.environ.get("ProgramW6432") or drive + r"\Program Files",
             os.environ.get("ProgramFiles(x86)") or drive + r"\Program Files (x86)",
             os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")]
    return list(dict.fromkeys(r for r in roots if r))


def candidates() -> list[dict]:
    """Installed browsers as [{family, name, path, source}], in the order of KNOWN. A program is listed
    once, by the first place it was found. Chromium registers no App Path and shares Chrome's file name,
    so chrome.exe from the registry counts as Chrome and Chromium is found by its folder."""
    out, seen = [], set()
    for family, name, exe, folders in KNOWN:
        places = [] if family == "chromium" else [(p, "registry") for p in _registered(exe)]
        places += [(os.path.join(root, folder, exe), "install folder") for root in _roots() for folder in folders]
        for path, source in places:
            key = os.path.normcase(os.path.normpath(path))
            if key not in seen and os.path.isfile(path):
                seen.add(key)
                out.append({"family": family, "name": name, "path": path, "source": source})
    return out
