"""Finding a Chromium-family browser, and what may be passed to it.

``launch`` opens URLs and files in a browser of its own (a throwaway profile, flags that keep a covered
page at full speed, an optional DevTools port for element lookup). Any Chromium-family browser will do:
Chrome, Chromium, Brave, Vivaldi or Edge. It is looked for when it is needed:

    1. VISUAL_INSPECTION_BROWSER: the path of a browser program, or family names in order of
       preference ("brave", "chrome,edge"), which limits the search to those
    2. the places the operating system records installed browsers (the platform backend)
    3. the PATH

Without one, launching a URL or file gives an error that says so; everything else works.
"""
from __future__ import annotations

import os
import shutil
import urllib.request
from urllib.parse import unquote, urlparse

from . import config, policy
from .chromium import BLOCKED_SWITCHES, URL_SCHEMES
from .errors import ClipError, MissingDependency
from .errors import UsageError

# family -> (name for people, program names to look for on PATH); the order is the order of preference
FAMILIES = {"chrome": ("Google Chrome", ("chrome", "google-chrome", "google-chrome-stable")),
            "chromium": ("Chromium", ("chromium", "chromium-browser")),
            "brave": ("Brave", ("brave", "brave-browser")),
            "vivaldi": ("Vivaldi", ("vivaldi", "vivaldi-stable")),
            "edge": ("Microsoft Edge", ("msedge", "microsoft-edge", "microsoft-edge-stable"))}
BROWSER_ENV = config.name("BROWSER")
INSTALL = ("install a Chromium-family browser (Google Chrome, Chromium, Brave, Vivaldi or Microsoft Edge), or set "
           f"{BROWSER_ENV} in the server's environment to the path of one")

def _setting() -> tuple[str | None, list[str] | None]:
    """The user's setting as (path, None), (None, [families]) or (None, None) when it is unset."""
    raw = (config.env("BROWSER") or "").strip().strip('"')
    if not raw:
        return None, None
    names = [n.strip().lower() for n in raw.replace(";", ",").split(",") if n.strip()]
    if names and all(n in FAMILIES for n in names):
        return None, names
    return raw, None


def _family_of(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    return next((f for f, (_n, programs) in FAMILIES.items() if stem in programs), "other")


def discover() -> list[dict]:
    """Every browser that could be used, best first: [{family, name, path, source}]."""
    from .platform import plat
    path, wanted = _setting()
    if path is not None:
        if not os.path.isfile(path):
            raise ClipError(f"{BROWSER_ENV} is set to {path!r}, which is not a file. Set it to the path of a "
                            "Chromium-family browser program, to a family name (" + ", ".join(FAMILIES) + "), or unset it")
        family = _family_of(path)
        return [{"family": family, "name": FAMILIES.get(family, ("the browser set by the user",))[0], "path": path,
                 "source": BROWSER_ENV}]
    found = []
    try:
        found += plat.browser_candidates()
    except ClipError:                     # a system without a backend still has a PATH
        pass
    seen = {os.path.normcase(os.path.normpath(b["path"])) for b in found}
    for family, (name, programs) in FAMILIES.items():
        for program in programs:
            hit = shutil.which(program)
            if hit and os.path.normcase(os.path.normpath(hit)) not in seen:
                seen.add(os.path.normcase(os.path.normpath(hit)))
                found.append({"family": family, "name": name, "path": hit, "source": "PATH"})
    order = wanted if wanted is not None else list(FAMILIES)
    return sorted((b for b in found if b["family"] in order), key=lambda b: order.index(b["family"]))


def find_browser() -> dict:
    """The browser ``launch`` will use, or an error that says what to install or set."""
    found = discover()
    if found:
        return found[0]
    _path, wanted = _setting()
    limit = f" ({BROWSER_ENV} limits the search to: {', '.join(wanted)})" if wanted else ""
    raise MissingDependency(f"no Chromium-family browser was found{limit}, and launch needs one to open a URL or a "
                            f"file. To fix it, {INSTALL}. Everything else works without a browser: launch(exe=...) "
                            "and any window that is already open.", "browser")


def state() -> dict:
    """For status.features: the browser launch would use, and the others that were found."""
    try:
        found = discover()
    except ClipError as e:
        return {"available": False, "reason": str(e), "install": INSTALL}
    if not found:
        return {"available": False, "reason": "no Chromium-family browser was found", "install": INSTALL}
    return {"available": True, "using": found[0]["name"], "path": found[0]["path"], "found_by": found[0]["source"],
            "others": [b["name"] for b in found[1:]],
            "env": f"{BROWSER_ENV} = a path, or family names in order of preference ({', '.join(FAMILIES)})"}


def check_url(url) -> str:
    """A URL that is safe to hand to the browser: one of URL_SCHEMES, so that it can never be read as a
    command-line switch (anything starting with "-") or as a path, and a file: URL only inside the folders
    the server may read."""
    u = str(url).strip() if isinstance(url, str) else ""
    scheme = u.split(":", 1)[0].lower() if ":" in u else ""
    if not u or u.startswith("-") or scheme not in URL_SCHEMES or any(c in u for c in "\r\n\0"):
        raise UsageError.about("launch", f"url must start with http://, https://, file:, about: or data:, not {str(url)[:80]!r} "
                        "(a local page is http://localhost:PORT/...; a file can also be given as `file`)")
    if scheme == "file":
        parts = urlparse(u)
        local = urllib.request.url2pathname(unquote(parts.path))
        if parts.netloc and parts.netloc.lower() != "localhost":
            local = "\\\\" + parts.netloc + local
        policy.path(local, "open")
    return u


def check_browser_args(args) -> list[str]:
    """Extra switches for the browser, with those refused that would undo what the launch sets up."""
    if args is None:
        return []
    if isinstance(args, (str, bytes)) or not hasattr(args, "__iter__"):
        raise UsageError.about("launch", "args is a list of strings")
    out = []
    for a in args:
        text = str(a).strip()
        name = text.split("=", 1)[0].lower()
        if not text.startswith("-"):
            raise UsageError.about("launch", f"browser args must be switches (\"--name\" or \"--name=value\"), not {text[:60]!r}: "
                            "anything else is opened as another page; give the page as url or file")
        hit = next((b for b in BLOCKED_SWITCHES if name.replace("_", "-").startswith(b)), None)
        if hit:
            raise UsageError.about("launch", f"the browser switch {name!r} is not allowed: it would expose the DevTools port, replace "
                            "the throwaway profile, start another program or write a file. "
                            "The launch tool sets the profile and the DevTools port itself (devtools=false turns the port off)")
        out.append(text)
    return out
