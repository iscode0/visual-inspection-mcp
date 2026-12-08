"""Layout map: split a window picture into its regions, from every source that knows something.

Sources, merged into one numbered list:
  window    the window's own rectangles (frame, client area, a browser's page area, title bar)
  cdp / uia the app's structure: page elements (Chrome DevTools Protocol) or controls (UI Automation)
  image     the pixels: full-span separators and edges (a recursive cut), blocks that stand out from a
            panel's background, lines of text
  changed   what differs between two frames of the same window (an animating or redrawn area)

Facts only: each region has a box, where it came from, what the app's structure calls it (name, role),
the region that holds it, and how much of it changed between frames when two frames were given. Nothing
here judges which region matters or knows any particular app; the caller decides. Pure numpy / OpenCV
except the two readers of app structure.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from . import imaging

_ORDER = {"window": 0, "cdp": 1, "uia": 1, "changed": 2, "image": 3}
MAX_STRUCTURE = 2000        # candidates taken from one structure source (page elements, controls): the largest
MAX_CANDIDATES = 3000       # candidates merged in one call; merging compares each with those already kept
MAX_REGIONS = 400


def largest(cands: list[dict], most: int = MAX_STRUCTURE) -> tuple[list[dict], int]:
    """At most ``most`` candidates, the largest boxes first (a page can have tens of thousands of
    elements; the small ones are dropped by merge anyway). Returns them and how many were left out."""
    if len(cands) <= most:
        return cands, 0
    keep = sorted(cands, key=lambda c: -(max(0, c["px"][2]) * max(0, c["px"][3])))[:most]
    return keep, len(cands) - len(keep)

_LAYOUT_JS = r"""
(() => {
  const q = %s, vw = innerWidth, vh = innerHeight, out = [];
  const SEM = new Set(['nav','header','main','aside','section','article','footer','canvas','img','video','svg','iframe',
    'form','table','dialog','menu','ul','ol','button','input','select','textarea','a','h1','h2','h3','label','summary',
    'fieldset','pre','p']);
  const walk = (e, parent) => {
    const s = getComputedStyle(e);
    if (s.display === 'none') return;
    const r = e.getBoundingClientRect(), tag = e.tagName.toLowerCase();
    const x0 = Math.max(0, r.left), y0 = Math.max(0, r.top), x1 = Math.min(vw, r.right), y1 = Math.min(vh, r.bottom);
    let me = parent;
    if (x1 - x0 >= q.min && y1 - y0 >= q.min && s.visibility !== 'hidden' && tag !== 'html' && tag !== 'body') {
      const role = e.getAttribute('role');
      const painted = (s.backgroundColor !== 'rgba(0, 0, 0, 0)' && s.backgroundColor !== 'transparent') ||
        s.backgroundImage !== 'none' || parseFloat(s.borderTopWidth) + parseFloat(s.borderLeftWidth) +
        parseFloat(s.borderBottomWidth) + parseFloat(s.borderRightWidth) > 0 || s.boxShadow !== 'none' ||
        /auto|scroll/.test(s.overflowX + s.overflowY);
      if (SEM.has(tag) || role || e.id || painted) {
        const p = parent, same = p && Math.abs(p.rect[0] - x0) < 1 && Math.abs(p.rect[1] - y0) < 1 &&
          Math.abs(p.rect[2] - (x1 - x0)) < 1 && Math.abs(p.rect[3] - (y1 - y0)) < 1;
        if (same) { if (/^(canvas|video|img|svg|iframe|main)$/.test(tag)) p.tag = tag; if (!p.id && e.id) p.id = e.id; }
        else {
          const o = {tag, rect: [x0, y0, x1 - x0, y1 - y0]};
          if (e.id) o.id = e.id;
          if (role) o.role = role;
          const text = (e.getAttribute('aria-label') || e.getAttribute('title') || e.alt ||
            ((e.children.length === 0 || /^(button|a|h1|h2|h3|label|summary)$/.test(tag)) ? (e.innerText || e.value || '') : '')).trim();
          if (text) o.text = text.slice(0, 40);
          out.push(o); me = o;
        }
      }
    }
    for (const c of e.children) walk(c, me);
  };
  walk(document.documentElement, null);
  return {elements: out, dpr: devicePixelRatio, viewport: [vw, vh]};
})()
"""


def page_structure(page, min_css: float = 16) -> dict:
    """The page's layout elements (boxes in CSS px of the viewport, clipped to it): semantic elements,
    anything with an id or role, and anything that paints a background, border or scrolls."""
    return page.evaluate(_LAYOUT_JS % json.dumps({"min": float(min_css)}))


def cdp_candidates(res: dict, vp: list[int]) -> list[dict]:
    dpr = float(res["dpr"])
    out = []
    for e in res["elements"][:20 * MAX_STRUCTURE]:
        l, t, w, h = e["rect"]
        x0, y0 = round(vp[0] + l * dpr), round(vp[1] + t * dpr)
        c = {"px": [x0, y0, round(vp[0] + (l + w) * dpr) - x0, round(vp[1] + (t + h) * dpr) - y0], "source": "cdp",
             "role": e.get("role") or e["tag"]}
        name = ("#" + e["id"]) if e.get("id") else e.get("text")
        if name:
            c["name"] = name
        out.append(c)
    return largest(out)[0]


def uia_candidates(elements: list[dict], to_frame) -> list[dict]:
    out = []
    for e in elements:
        c = {"px": list(to_frame(e["screen_rect"])), "source": "uia", "role": e["control_type"]}
        name = e["name"] or e["automation_id"]
        if name:
            c["name"] = name[:40]
        out.append(c)
    return largest(out)[0]


# --------------------------------------------------------------------------- image segmentation

def _cuts(share: np.ndarray, lo: int, hi: int, min_size: int, min_share: float) -> list[tuple[int, int, float]]:
    """Separators along one axis: runs of positions (edge coordinates lo+1 .. hi-1) across which the
    picture steps for at least min_share of the span. Returns (first, last, strength); edges closer than
    4 px are one separator (the two sides of a thin line)."""
    idx = np.flatnonzero(share >= min_share)
    idx = idx[(idx >= lo + 2) & (idx <= hi - 2)]
    out: list[list] = []
    for i in idx:
        if out and i - out[-1][1] <= 4:
            out[-1][1] = int(i)
            out[-1][2] = max(out[-1][2], float(share[i]))
        else:
            out.append([int(i), int(i), float(share[i])])
    return [(a, b, s) for a, b, s in out]


def segment(img: np.ndarray, min_size: int = 24, threshold: int = 4, min_share: float = 0.85, max_depth: int = 5,
            blocks: bool = True, text: bool = True) -> list[dict]:
    """Regions of a picture from its pixels alone: [{"px": [x, y, w, h], "by": "separators" | "block" | "marks"}].

    1. Recursive cut: a region is cut at every separator that runs (nearly) from side to side, a line or
       an edge between two areas, first across one axis, then the pieces across the other, and so on.
       Evenly spaced lines (a grid, ruled rows) are a pattern and are not cut; a thin flat strip between
       two pieces (a gutter) is not a region.
    2. Blocks: inside each piece that has a plain background, connected areas that stand out from it
       (cards, pictures, fields).
    3. Marks: groups of small marks in a line or paragraph (usually text).
    Pieces may be thin (a 20 px bar); merge() drops what is small both ways.
    """
    b = imaging.colour.bgr(img)
    H, W = b.shape[:2]
    s16 = b.astype(np.int16)
    ev = (np.abs(np.diff(s16, axis=1)).max(2) > threshold).astype(np.int32)     # (H, W-1): step between x and x+1
    eh = (np.abs(np.diff(s16, axis=0)).max(2) > threshold).astype(np.int32)     # (H-1, W)
    cv_ = np.concatenate([np.zeros((1, W - 1), np.int32), np.cumsum(ev, 0)], 0) if W > 1 else np.zeros((H + 1, 0), np.int32)
    ch_ = np.concatenate([np.zeros((H - 1, 1), np.int32), np.cumsum(eh, 1)], 1) if H > 1 else np.zeros((0, W + 1), np.int32)
    out: list[dict] = []
    leaves: list[list[int]] = []

    def cut(x, y, w, h, depth):
        if depth < max_depth and w >= min_size and h >= min_size:      # narrower than min_size is never cut again
            # share[i] is for the edge at coordinate i (between pixel i-1 and i)
            vs = np.zeros(x + w + 1)
            hs = np.zeros(y + h + 1)
            if w > 1:
                vs[x + 1:x + w] = (cv_[y + h, x:x + w - 1] - cv_[y, x:x + w - 1]) / h
            if h > 1:
                hs[y + 1:y + h] = (ch_[y:y + h - 1, x + w] - ch_[y:y + h - 1, x]) / w
            vc, hc = _cuts(vs, x, x + w, min_size, min_share), _cuts(hs, y, y + h, min_size, min_share)
            for cuts, vertical in sorted(((vc, True), (hc, False)), key=lambda t: -max([c[2] for c in t[0]] + [0])):
                if not cuts:
                    continue
                lo, size = (x, w) if vertical else (y, h)
                edges = [lo] + [v for a, b_, _ in cuts for v in (a, b_)] + [lo + size]
                pieces = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
                pieces = [(a, e) for a, e in pieces if e - a >= min(min_size, 12)]
                if len(pieces) < 2 and not (pieces and pieces[0][1] - pieces[0][0] < size - 2):
                    continue
                groups: list[list[tuple]] = []          # evenly spaced lines (a grid, ruled rows) are a pattern,
                for pc in pieces:                       # not panels: 4 or more equal pieces in a row become one
                    last = groups[-1][-1] if groups else None
                    if last and abs((pc[1] - pc[0]) - (last[1] - last[0])) <= 3 and pc[0] - last[1] <= 6:
                        groups[-1].append(pc)
                    else:
                        groups.append([pc])
                pieces = [q for g in groups for q in ([(g[0][0], g[-1][1])] if len(g) >= 4 else g)]
                if len(pieces) < 2 and not (pieces and pieces[0][1] - pieces[0][0] < size - 2):
                    continue
                for a, e in pieces:
                    r = [a, y, e - a, h] if vertical else [x, a, w, e - a]
                    part = b[r[1]:r[1] + r[3], r[0]:r[0] + r[2]].reshape(-1, 3)
                    if min(r[2], r[3]) < min_size and int((part.max(0).astype(int) - part.min(0)).max()) <= threshold:
                        continue                        # a thin flat strip: the gap between two panels
                    out.append({"px": r, "by": "separators"})
                    cut(*r, depth + 1)
                return
        leaves.append([x, y, w, h])

    cut(0, 0, W, H, 0)
    if not out:
        leaves[:] = [[0, 0, W, H]]
    if blocks or text:
        for x, y, w, h in leaves:
            if w < min_size or h < 8:
                continue
            sub = b[y:y + h, x:x + w]
            _inner(sub, x, y, min_size, out, blocks, text, 0)
    return out


def _inner(sub: np.ndarray, ox: int, oy: int, min_size: int, out: list, blocks: bool, text: bool, depth: int) -> None:
    """Blocks and text inside one piece with a plain background (skipped when it has none: a picture)."""
    h, w = sub.shape[:2]
    col, share = imaging.geometry.background_colour(sub, 10)
    if share < 0.6:
        return
    mask = np.abs(sub.astype(np.int16) - col.astype(np.int16)).max(2) > 10
    if not mask.any() or mask.mean() > 0.9:
        return
    gap = 7
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((gap, 2 * gap + 1), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    for k in range(1, min(n, 400)):
        x, y, bw, bh = [int(v) for v in stats[k, :4]]
        part = (labels[y:y + bh, x:x + bw] == k) & mask[y:y + bh, x:x + bw]
        ys, xs = np.flatnonzero(part.any(1)), np.flatnonzero(part.any(0))
        if len(xs) == 0:
            continue
        x, y, bw, bh = x + int(xs[0]), y + int(ys[0]), int(xs[-1] - xs[0]) + 1, int(ys[-1] - ys[0]) + 1
        if (bw, bh) == (w, h):
            continue
        part = part[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        m, _, st, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
        heights = st[1:, 3]
        fill = float(part.mean())
        is_text = m - 1 >= 3 and fill < 0.6 and float(np.median(heights)) <= 40
        if is_text:
            if text and bw >= min_size and bh >= 6:
                out.append({"px": [ox + x, oy + y, bw, bh], "by": "marks"})
        elif blocks and bw >= min_size and bh >= min_size:
            out.append({"px": [ox + x, oy + y, bw, bh], "by": "block"})
            if depth < 1 and bw >= 3 * min_size and bh >= 2 * min_size and fill > 0.6:
                _inner(sub[y:y + bh, x:x + bw], ox + x, oy + y, min_size, out, blocks, text, depth + 1)


# --------------------------------------------------------------------------- merge, nest, classify

def _area(p) -> int:
    return p[2] * p[3]


def _same(a, b, tol: int) -> bool:
    return (abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol and abs(a[0] + a[2] - b[0] - b[2]) <= tol
            and abs(a[1] + a[3] - b[1] - b[3]) <= tol)


def _inside(a, b, tol: int = 2) -> bool:
    """a lies inside b."""
    return (a[0] >= b[0] - tol and a[1] >= b[1] - tol and a[0] + a[2] <= b[0] + b[2] + tol
            and a[1] + a[3] <= b[1] + b[3] + tol)


def merge(cands: list[dict], W: int, H: int, min_size: int = 24, max_regions: int = 40, tol: int = 3,
          changed: np.ndarray | None = None) -> tuple[list[dict], dict]:
    """One list of regions from every source's candidates: boxes clipped to the picture, the same box from
    two sources joined (the structure's box and name win), each given the smallest region that holds it
    as its parent, the share of its pixels that changed (when a change mask is given), and an id in
    reading order. Returns the regions and what was dropped."""
    min_size = max(1, int(min_size))
    max_regions = max(1, min(MAX_REGIONS, int(max_regions)))
    regs: list[dict] = []
    ordered = sorted(cands, key=lambda c: (_ORDER.get(c["source"], 9), -_area(c["px"])))
    unmerged = max(0, len(ordered) - MAX_CANDIDATES)       # each candidate is compared with every region kept
    for c in ordered[:MAX_CANDIDATES]:                      # so far: the count is bounded, smallest boxes go first
        x, y, w, h = [int(v) for v in c["px"]]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        small = c.get("by") == "marks" or c["source"] in ("cdp", "uia")
        if min(x1 - x0, y1 - y0) < (6 if small else 8) or max(x1 - x0, y1 - y0) < (8 if small else min_size):
            continue                                    # a strip (a status bar, a row) may be thin, but not short too
        px = [x0, y0, x1 - x0, y1 - y0]
        src = c["source"] + (":" + c["by"] if c.get("by") else "")
        hit = next((r for r in regs if _same(r["px"], px, tol)), None)
        if hit is not None:
            if not any(s_.split(":")[0] == c["source"] for s_ in hit["sources"]):
                hit["sources"].append(src)
            for k in ("name", "role"):
                if c.get(k) and not hit.get(k):
                    hit[k] = c[k]
            continue
        regs.append({"px": px, "sources": [src], **{k: c[k] for k in ("name", "role") if c.get(k) is not None}})
    dropped = unmerged
    if len(regs) > max_regions:
        def rank(r):
            s_ = r["sources"][0]
            return (0 if s_ in ("window", "changed") else 2 if s_ == "image:marks" else 1, -_area(r["px"]))
        keep = sorted(regs, key=rank)[:max_regions]
        dropped += len(regs) - len(keep)
        regs = keep
    regs.sort(key=lambda r: (r["px"][1], r["px"][0], -_area(r["px"])))
    for i, r in enumerate(regs):
        r["id"] = i
    for r in regs:
        holders = [q for q in regs if q is not r and _inside(r["px"], q["px"]) and
                   (_area(q["px"]) > _area(r["px"]) or (_area(q["px"]) == _area(r["px"]) and q["id"] < r["id"]))]
        r["parent"] = min(holders, key=lambda q: _area(q["px"]))["id"] if holders else None
        if changed is not None and changed.shape == (H, W):
            x, y, w, h = r["px"]
            r["change_share"] = round(float(changed[y:y + h, x:x + w].mean()), 4)
    return regs, {"dropped": dropped}


# --------------------------------------------------------------------------- matching an earlier map

def signature(img: np.ndarray, px: list[int]) -> list[int]:
    """What a region looks like, small enough to store: its picture at 6 x 6 (area filter), as a flat list."""
    x, y, w, h = px
    small = cv2.resize(imaging.colour.bgr(img)[y:y + h, x:x + w], (6, 6), interpolation=cv2.INTER_AREA)
    return [int(v) for v in small.reshape(-1)]


def region_key(r: dict) -> str | None:
    if r.get("name") and r["sources"][0] in ("cdp", "uia", "window"):
        return f"{r['sources'][0]}|{r.get('role')}|{r['name']}"
    return None


def match_previous(regs: list[dict], old: list[dict]) -> dict:
    """Give regions the ids they had in an earlier map of the same window, so an id keeps meaning the same
    thing after panels moved. A region is the same one when the app's structure names it the same; or,
    for regions known only from pixels, when it has the same size (within 4 px) and looks the same.
    Regions that are new get ids above the old ones. Returns {moved, new, gone}."""
    pairs = []
    for i, r in enumerate(regs):
        for j, o in enumerate(old):
            kr, ko = region_key(r), o.get("key")
            dist = abs(r["px"][0] - o["px"][0]) + abs(r["px"][1] - o["px"][1])
            if kr and kr == ko:
                pairs.append((0.0 + dist * 1e-6, i, j))
            elif not kr and not ko and abs(r["px"][2] - o["px"][2]) <= 4 and abs(r["px"][3] - o["px"][3]) <= 4 \
                    and r["sources"][0] == o.get("source"):
                d = float(np.abs(np.array(r["_sig"], float) - np.array(o["sig"], float)).mean())
                if d <= 14:
                    pairs.append((1.0 + d / 255 + dist * 1e-6, i, j))
    used_new, used_old, moved = set(), set(), []
    ids: dict[int, int] = {}
    for _, i, j in sorted(pairs):
        if i in used_new or j in used_old:
            continue
        used_new.add(i)
        used_old.add(j)
        ids[i] = old[j]["id"]
        dx, dy = regs[i]["px"][0] - old[j]["px"][0], regs[i]["px"][1] - old[j]["px"][1]
        if dx or dy or regs[i]["px"][2:] != old[j]["px"][2:]:
            regs[i]["moved"] = [dx, dy]
            regs[i]["was_px"] = old[j]["px"]
            moved.append(old[j]["id"])
    nxt = max([o["id"] for o in old] + [-1]) + 1
    new = []
    for i in range(len(regs)):
        if i not in ids:
            ids[i] = nxt
            new.append(nxt)
            nxt += 1
    remap = {r["id"]: ids[i] for i, r in enumerate(regs)}
    for r in regs:
        r["id"] = remap[r["id"]]
        if r["parent"] is not None:
            r["parent"] = remap[r["parent"]]
    return {"kept": len(used_new), "moved": sorted(moved), "new": new,
            "gone": sorted(o["id"] for j, o in enumerate(old) if j not in used_old)}


# --------------------------------------------------------------------------- the marked picture

_COLOURS = [(60, 220, 255), (255, 170, 60), (120, 255, 120), (255, 110, 220), (90, 160, 255), (255, 255, 90)]


def draw_marks(img: np.ndarray, regs: list[dict], scale: float) -> np.ndarray:
    """The picture at ``scale`` with every region outlined and its id written on it (set-of-marks). Labels
    are drawn after scaling, so they stay readable, and are moved off each other where they can be."""
    pic = imaging.sheets.shrink(imaging.colour.bgr(img), scale).copy()
    ph, pw = pic.shape[:2]
    H, W = img.shape[:2]
    fx, fy = pw / W, ph / H
    depth = {}
    by = {r["id"]: r for r in regs}

    def d(r):
        if r["id"] not in depth:
            depth[r["id"]] = 0 if r["parent"] is None or r["parent"] not in by else d(by[r["parent"]]) + 1
        return depth[r["id"]]

    placed: list[tuple[int, int, int, int]] = []
    order = sorted(regs, key=lambda r: -_area(r["px"]))
    boxes = {}
    for r in order:
        x, y, w, h = r["px"]
        x0, y0 = int(round(x * fx)), int(round(y * fy))
        x1, y1 = max(x0 + 1, int(round((x + w) * fx)) - 1), max(y0 + 1, int(round((y + h) * fy)) - 1)
        col = _COLOURS[d(r) % len(_COLOURS)]
        cv2.rectangle(pic, (x0, y0), (x1, y1), col, 1)
        boxes[r["id"]] = (x0, y0, x1, y1, col)
    for r in order:
        x0, y0, x1, y1, col = boxes[r["id"]]
        text = str(r["id"])
        (tw, th), _ = cv2.getTextSize(text, imaging.base.FONT, 0.4, 1)
        lw, lh = tw + 4, th + 5
        spots = [(x0 + 1, y0 + 1), (x1 - lw, y0 + 1), (x0 + 1, y1 - lh), (x1 - lw, y1 - lh),
                 ((x0 + x1 - lw) // 2, (y0 + y1 - lh) // 2), ((x0 + x1 - lw) // 2, y0 + 1), (x0 + 1, (y0 + y1 - lh) // 2)]
        spots = [(min(max(0, a), max(0, pw - lw)), min(max(0, b_), max(0, ph - lh))) for a, b_ in spots]
        spot = next((s for s in spots if not any(s[0] < q[0] + q[2] and s[0] + lw > q[0] and s[1] < q[1] + q[3]
                                                 and s[1] + lh > q[1] for q in placed)), spots[0])
        placed.append((spot[0], spot[1], lw, lh))
        cv2.rectangle(pic, spot, (spot[0] + lw - 1, spot[1] + lh - 1), col, -1)
        cv2.rectangle(pic, spot, (spot[0] + lw - 1, spot[1] + lh - 1), (0, 0, 0), 1)
        cv2.putText(pic, text, (spot[0] + 2, spot[1] + lh - 3), imaging.base.FONT, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return pic
