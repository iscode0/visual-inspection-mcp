"""The screenshot and inspect tools' bodies: screenshot, zoom, colour, geometry, views, context,
compare, sheet, seams and flicker. Each measures first and writes a picture only when asked.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from . import aim, core, screen, source
from .. import capture, config, imaging, validate
from ..clips import ClipError, DEFAULT_TTL_S
from ..errors import UsageError
from ..platform import plat


def app_defaults(ctx: core.Context, ref, budget, scale, max_side) -> tuple:
    """The budget, scale and max_side of a call: what the caller gave, else the app's settings (set with
    the pins tool) when the call looks at a live window."""
    if isinstance(ref, dict) and ref.get("target") and not (budget and scale and max_side):
        try:
            st = ctx.marks.settings(plat.describe(ctx.resolve(ref["target"])))
        except Exception:
            st = {}
        if st:
            budget = budget or st.get("budget")
            if not scale and not max_side:
                scale, max_side = st.get("scale"), st.get("max_side")
    return budget, scale, max_side


def still(ctx: core.Context, ref: dict, budget: dict | None = None, scale=None, max_side=None) -> dict:
    ref = source.normal_ref(ref)
    budget, scale, max_side = app_defaults(ctx, ref, budget, scale, max_side)
    cid = ref.get("capture_id")
    if cid and not ref.get("target") and not ref.get("path"):
        src = ctx.store.get(cid)
        if ref.get("shot") or src.source.get("kind") == "still":
            return _look_again(ctx, ref, budget, scale, max_side)
    clip, facts = source.capture_still(ctx, ref)
    w, h = clip.width, clip.height
    out = {"capture_id": clip.id, "size": [w, h], "tokens": core.tokens(w, h), **facts, **source.hdr_warning(facts.get("window"))}
    o = core.Out(clip, budget, "view", scale, max_side)
    native = {"what": "the capture at native resolution" + (" (lossless PNG)" if clip.owned_video else
                                                             " (the image file itself, not a copy)"),
              "path": str(clip.video), "size": [w, h],
              "tokens": core.tokens(w, h)}
    asked = o.asked(w, h) < 1
    if not asked and native["tokens"] <= o.max_tokens:
        out["image"] = native
        o.used = native["tokens"]
    else:
        out["image"] = o.add("view", core.read_image(clip.video), "the capture made smaller (area filter)", origin=(0, 0))
        out["native"] = {**native, "note": REFINE if asked else
                         "over the budget; crop tighter (region, element, trim) to see native pixels"}
    out["budget"] = o.budget()
    out["expires_in_s"] = None if clip.keep else round(clip.expires - time.time(), 1)
    out["folder"] = str(clip.folder)
    return out


REFINE = ('stored at native resolution; look closer with {"capture_id", "region": [x, y, w, h] in native px} in screenshot '
          "or any inspect tool: it is cut from this capture, not captured again")


def _look_again(ctx: core.Context, ref: dict, budget, scale, max_side) -> dict:
    """A view of a capture that is already stored (a still, or one shot of a sequence): whole or a crop,
    native or made smaller. Nothing is captured again and no new capture is made, so it shows the same
    moment and keeps its capture_id."""
    ld = source.open_image(ctx, {k: v for k, v in ref.items() if k not in ("keep", "ttl_s", "viewport")})
    h, w = ld.img.shape[:2]
    clip = ld.clip
    out = {"capture_id": clip.id, "size": [w, h], "tokens": core.tokens(w, h), "region": ld.region,
           "note": "cut from the stored capture; nothing was captured again", **source.hdr_warning(ld.win)}
    if ld.shot:
        out["shot"] = ld.shot
    sm = ld.screen()
    if sm:
        out["screen"] = sm
    o = core.Out(clip, budget, "crop", scale, max_side)
    whole = ld.file is not None and ld.region.get("share_of_image") == 1.0
    if whole and o.asked(w, h) >= 1 and core.tokens(w, h) <= o.max_tokens:
        out["image"] = {"what": "the stored capture at native resolution", "path": str(ld.file), "size": [w, h],
                        "tokens": core.tokens(w, h)}
        o.used = core.tokens(w, h)
    else:
        e = o.add("crop", ld.img, "native pixels of the stored capture", origin=ld.origin)
        if e and "scale" in e:
            e["what"] = "the stored capture made smaller (area filter)"
        out["image"] = e
    out["budget"] = o.budget()
    out["expires_in_s"] = None if clip.keep else round(clip.expires - time.time(), 1)
    return out


def zoom(ctx: core.Context, ref, factor: int = 0, grid: bool = True, rulers: bool = True, budget: dict | None = None) -> dict:
    factor = validate.integer(factor or 0, "factor", 0, 32)     # refused before anything is captured
    ld = source.open_image(ctx, ref)
    img = imaging.colour.bgr(ld.img)
    h, w = img.shape[:2]
    o = core.Out(ld.clip, budget, "zoom")
    extra = (34, 16) if rulers else (0, 0)

    def fits(f):
        return (max(w * f + extra[0], h * f + extra[1]) <= imaging.base.MAX_SIDE
                and (w * f + extra[0]) * (h * f + extra[1]) / config.pixels_per_token() <= o.max_tokens)

    most = next((f for f in range(32, 0, -1) if fits(f)), 0)
    # by itself it stops at about 640 px on the long side: enough to see every pixel, at a few hundred tokens
    auto = max(1, min(most, 640 // max(w, h))) if most else 0
    out = source._head(ld)
    if not auto:
        raise ClipError(f"a {w}x{h} crop cannot be shown pixel for pixel inside {o.max_tokens:g} tokens; crop tighter "
                        f"(about {int(o.max_tokens * config.pixels_per_token() / 36)} source pixels fit at 6x) or raise budget.max_tokens")
    f = int(factor) if factor else auto
    if f > most:
        o.degraded.append(f"factor {f} lowered to {most} to fit the budget")
        f = most
    origin = (int(ld.origin[0]), int(ld.origin[1]))        # the space the crop was given in: px of the stored image
    pic, info = imaging.views.zoom(img, f, grid, rulers, origin)
    rgb, counts = imaging.colour._unique_colours(img)
    out.update(zoom=info, ruler_origin_px=list(origin), distinct_colours=int(len(rgb)))
    out["ruler_space"] = f"px of {ld.space}, the same px a region is given in"
    if ld.base is not None and ld.base != [0, 0]:
        out["ruler_space"] += f"; add {ld.base} for px of the whole window frame"
    out["to_native"] = core.mapping((1, 1), (f, f), ld.origin, info.get("image_offset_px"))
    if w * h <= 144:
        out["pixels_hex"] = [[imaging.colour.to_hex(px[::-1]) for px in row] for row in img]
    out["image"] = o.add(f"x{f}", pic, f"nearest-neighbour zoom x{f}" + (", grid" if info["grid_every_px"] else "")
                         + (", rulers in source pixels" if rulers else ""), exact=True)
    out["budget"] = o.budget()
    return out


def _point(p, w: int, h: int) -> tuple[float, float, int, str | None]:
    label, patch = None, 5
    if isinstance(p, dict):
        label, patch = p.get("label"), aim._int(p, "patch", 5, 1, 255)
        if "px" in p:
            x, y = validate.numbers(p["px"], "a point's px [x, y]", 2, -1e7, 1e7)
            return x, y, patch, label
        p = p.get("at")
    if p is None:
        raise UsageError('a point is [x, y] or {"at" | "px": [x, y], "patch", "label"}')
    x, y = validate.numbers(p, "a point [x, y]", 2, -1e7, 1e7)
    if max(x, y) <= 1.0:
        x, y = min(w - 1, x * w), min(h - 1, y * h)
    return x, y, patch, label


def colour(ctx: core.Context, ref, spec: dict | None = None, budget: dict | None = None, scale=None, max_side=None) -> dict:
    spec = dict(spec or {})
    ld = source.open_image(ctx, ref)
    img = ld.img
    h, w = img.shape[:2]
    out = source._head(ld)
    pts = []
    for p in spec.get("points") or []:
        x, y, patch, label = _point(p, w, h)
        e = imaging.colour.eyedropper(img, x, y, patch)
        if label:
            e = {"label": label, **e}
        pts.append(e)
    if pts:
        out["points"] = pts
    want_pal = spec.get("palette")
    targets = spec.get("targets")
    if isinstance(targets, list):
        targets = {str(t): t for t in targets}
    pal = None
    if want_pal or (targets and not pts):
        n = 8 if want_pal in (True, None, 0) else validate.integer(want_pal, "palette", 1, 64)
        # against a target palette, colours stay apart unless they are closer than half the tolerance:
        # a near-miss of a brand colour must not be folded into it
        merge = aim._num(spec, "merge_delta_e", 0, 0, 100) or (min(4.0, aim._num(spec, "tolerance", 2.0, 0, 100) / 2) if targets else 4.0)
        pal = imaging.colour.palette(img, n, float(merge), aim._num(spec, "min_share", 0.002, 0, 1))
        pal["merged_within_delta_e"] = float(merge)
        out["palette"] = pal
    if targets:
        tol = aim._num(spec, "tolerance", 2.0, 0, 100)
        if pts:
            out["points_against_targets"] = imaging.colour.match_palette(
                [{"rgb": p["rgb"], "label": p.get("label") or f"point {i}", "at_px": p["at_px"]} for i, p in enumerate(pts)],
                targets, tol)
        if pal:
            out["palette_against_targets"] = imaging.colour.match_palette(pal["colours"], targets, tol)
    con = spec.get("contrast")
    if con:
        c = {} if con is True else dict(con)

        def side(v):
            if v is None or isinstance(v, str):
                return v
            x, y, patch, _ = _point(v, w, h)
            return imaging.colour.eyedropper(img, x, y, patch)["hex"]
        out["contrast"] = imaging.colour.text_contrast(img, side(c.get("fg")), side(c.get("bg")))
        if c.get("fg") is None or c.get("bg") is None:       # text or background picked from the pixels
            out["contrast"].update(source="pixels", verify=core.VERIFY_CONTRAST)
    same = spec.get("same")
    if same:
        tol_s = aim._num(spec, "tolerance", 2.0, 0, 100) or 2.0
        if same == "auto" or same is True:
            out["same"] = {"mode": "auto", **imaging.colour.near_shades(img, min(1.0, tol_s), max(8.0, 2 * tol_s)),
                           "source": "pixels", "verify": core.VERIFY_SHADES}
        else:
            groups = []
            for k, g in enumerate(same):
                g = {"at": g} if isinstance(g, list) else dict(g)
                members = []
                for j, a in enumerate(g.get("at") or []):
                    if len(a) == 2:
                        x, y, patch, _ = _point(a, w, h)
                        e = imaging.colour.eyedropper(img, x, y, patch)
                        members.append({"at": e["at_px"], "rgb": e["rgb"]})
                    else:
                        bx = aim._clamp(aim._rect_of(a, w, h), w, h)
                        members.append({"at": bx, "rgb": imaging.colour.region_colour(img[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]])})
                if len(members) < 2:
                    raise UsageError('each group of "same" needs two or more places: {"name", "at": [[x, y, w, h] | [x, y], ...]}')
                groups.append({"name": g.get("name") or f"group {k}", **imaging.colour.compare_shades(members, tol_s)})
            out["same"] = {"mode": "groups", "groups": groups, "all_match": all(g["match"] for g in groups)}
        out["same"]["note"] = ("relative check: colours as captured, compared with each other. In a lit 3D view an "
                               "absolute check against target hex values is unreliable, because lighting shifts "
                               "every colour; parts meant to match should still match each other where the light "
                               "is alike (lightness_only differences may be shading)")
    if len(out) <= len(source._head(ld)):
        raise UsageError('ask for something: "points", "palette", "targets", "contrast" or "same"')
    if spec.get("image"):
        o = core.Out(ld.clip, budget, "colour", scale, max_side)
        items = []
        if pal:
            sw = np.concatenate([np.full((34, 56, 3), c["rgb"][::-1], np.uint8) for c in pal["colours"]], 1)
            for k, c in enumerate(pal["colours"]):
                dark = imaging.views.lightness(np.array([[c["rgb"][::-1]]], np.uint8))[0, 0] > 55
                cv2.putText(sw, c["hex"][1:], (k * 56 + 3, 14), imaging.base.FONT, 0.33, (0, 0, 0) if dark else (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(sw, f"{c['share'] * 100:.0f}%", (k * 56 + 3, 29), imaging.base.FONT, 0.33, (0, 0, 0) if dark else (255, 255, 255), 1, cv2.LINE_AA)
            items.append({"img": sw, "label": "palette: hex and share", "fixed": True})
        if pts:
            mark = imaging.colour.bgr(img).copy()
            for i, p in enumerate(pts):
                x, y = p["at_px"]
                cv2.drawMarker(mark, (x, y), (255, 0, 255), cv2.MARKER_CROSS, 11, 1)
                cv2.putText(mark, str(i), (x + 5, y - 4), imaging.base.FONT, 0.4, (255, 0, 255), 1, cv2.LINE_AA)
            items.append({"img": mark, "label": "sampled points"})
        if items:
            out["image"], _ = o.sheet("sheet", items, "palette swatches and sampled points")
        out["budget"] = o.budget()
    return out


def geometry(ctx: core.Context, ref, spec: dict | None = None, budget: dict | None = None, scale=None, max_side=None) -> dict:
    spec = dict(spec or {})
    ld = source.open_image(ctx, ref)
    img = ld.img
    out = source._head(ld)
    blobs = None
    if spec.get("boxes"):
        if not isinstance(spec["boxes"], (list, tuple)):
            raise UsageError("boxes is a list of [x, y, w, h]")
        boxes = [[int(round(v)) for v in validate.numbers(b, "a box [x, y, w, h]", 4, -1e7, 1e7)] for b in spec["boxes"]]
        found = {"by": "given"}
    elif spec.get("colour"):
        key = {"hex": spec["colour"]} if isinstance(spec["colour"], (str, list)) else dict(spec["colour"])
        if not key.get("hex"):
            raise UsageError('colour is "#rrggbb" or {"hex", "hue_deg": 20, "chroma": 0.5, "lightness": 0.35}')
        try:
            mask, found = imaging.colour.colour_key_mask(img, key["hex"], aim._num(key, "hue_deg", 20, 0, 180, "colour."),
                                                  aim._num(key, "chroma", 0.5, 0, 10, "colour."),
                                                  None if key.get("lightness") is None else aim._num(key, "lightness", 0.35, 0, 1, "colour."))
        except ValueError as e:
            raise ClipError(str(e)) from e
        blobs = imaging.colour.mask_blobs(mask, aim._int(spec, "min_size", 3, 1, 100000), aim._int(spec, "merge_gap", 0, 0, 10000), img)
        boxes = [b["box"] for b in blobs]
        found["regions_found"] = len(boxes)
        found.update(source="pixels", verify=core.VERIFY_KEY)
        if not boxes:
            found["note"] = ("nothing matches the key: sample the part's colour as captured with inspect_colour points "
                             "(lighting shifts it from the colour set in the app), or widen the tolerances")
    else:
        try:
            boxes, found = imaging.geometry.find_boxes(img, aim._int(spec, "tol", 12, 0, 255), aim._int(spec, "min_size", 3, 1, 100000),
                                              aim._int(spec, "merge_gap", 0, 0, 10000), spec.get("bg"),
                                              aim._int(spec, "depth", 1, 1, 3))
        except ValueError as e:
            raise ClipError(str(e)) from e
        found = {**found, "source": "pixels", "verify": core.VERIFY_BOXES}
    lay = imaging.geometry.layout(boxes, aim._int(spec, "near_px", 2, 0, 1000), aim._int(spec, "gap_tol", 0, 0, 10000), spec.get("grid"))
    if blobs:
        for row, b in zip(lay["boxes"], blobs):
            row.update(centroid=b["centroid"], pixels=b["pixels"], mean_hex=b["mean_hex"])
    out["summary"] = {"boxes": len(boxes), "alignment_near_misses": len(lay["alignment_near_misses"]),
                      "size_near_misses": len(lay["size_near_misses"]), "uneven_spacing": len(lay["uneven_spacing"]),
                      **({"off_grid_edges": len(lay["grid"]["off_grid"])} if "grid" in lay else {})}
    out["found"] = found
    out["coordinates"] = ("pixels of this crop; add %s for pixels of the stored image" % ld.origin) if ld.origin != [0, 0] \
        else "pixels of this image"
    limit = aim._int(spec, "max_boxes", 80, 1, 2000)
    if len(lay["boxes"]) > limit:
        out["boxes_truncated_from"] = len(lay["boxes"])
        lay["boxes"] = lay["boxes"][:limit]
    out.update(lay)
    if spec.get("edges", True):
        out["edges"] = {**imaging.geometry.edge_lines(img, aim._int(spec, "edge_threshold", 16, 1, 255),
                                             aim._num(spec, "edge_min_share", 0.25, 0, 1)), "source": "pixels"}
    if spec.get("image"):
        o = core.Out(ld.clip, budget, "geometry", scale, max_side)
        pic = imaging.colour.bgr(img).copy()
        z = 2 if max(pic.shape[:2]) <= 420 and o.asked(1, 1) >= 1 and not o.max_side else 1
        if z > 1:
            pic = cv2.resize(pic, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        bad = {i for m in lay["alignment_near_misses"] for i in [o_["box"] for o_ in m["outliers"]]}
        for i, b in enumerate(boxes):
            col = (0, 0, 255) if i in bad else (0, 200, 0)
            cv2.rectangle(pic, (b[0] * z, b[1] * z), ((b[0] + b[2]) * z - 1, (b[1] + b[3]) * z - 1), col, 1)
            tw = cv2.getTextSize(str(i), imaging.base.FONT, 0.36, 1)[0][0]
            cv2.rectangle(pic, (b[0] * z, b[1] * z), (b[0] * z + tw + 4, b[1] * z + 13), (20, 20, 20), -1)
            cv2.putText(pic, str(i), (b[0] * z + 2, b[1] * z + 10), imaging.base.FONT, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        out["image"] = o.add("boxes", pic, f"boxes numbered as in the result (red: an edge is 1-{spec.get('near_px', 2)} px "
                             f"off its neighbours'){', enlarged x2' if z > 1 else ''}", origin=ld.origin,
                             src=(img.shape[1], img.shape[0]) if z > 1 else None)
        out["budget"] = o.budget()
    return out


def views(ctx: core.Context, ref, which: list[str], options: dict | None = None, budget: dict | None = None,
          separate: bool = False, include_original: bool = True, scale=None, max_side=None) -> dict:
    opt = dict(options or {})
    names = []
    for v in which or []:
        v = str(v).lower().replace("grey", "value").replace("gray", "value")
        names += list(imaging.views.CVD) if v in ("cvd", "colour_blind", "color_blind") else [v]
    bad = [v for v in names if v not in core.VIEW_NAMES]
    if bad or not names:
        raise UsageError(f"views must be chosen from {list(core.VIEW_NAMES)} (or \"cvd\" for the three simulations)"
                        + (f"; unknown: {bad}" if bad else ""))
    ld = source.open_image(ctx, ref)
    img = ld.img
    base = imaging.colour.bgr(img)
    out = source._head(ld)
    numbers: dict = {}
    tiles = [{"img": base, "label": "original"}] if include_original else []
    pal = None
    for v in dict.fromkeys(names):
        if v == "value":
            pic, numbers[v] = imaging.views.view_value(base)
            tiles.append({"img": pic, "label": "value (lightness L* only)"})
        elif v in imaging.views.CVD:
            pal = pal or imaging.colour.palette(base, 8)
            numbers.setdefault("colour_blind_confusable_pairs", imaging.views.confusable_pairs(pal["colours"]))
            tiles.append({"img": imaging.views.view_cvd(base, v), "label": f"{v} (simulated)"})
        elif v == "mirror":
            numbers[v] = {"symmetry_ssim": imaging.views.mirror_symmetry(base)}
            tiles.append({"img": np.ascontiguousarray(base[:, ::-1]), "label": "mirrored left-right"})
        elif v == "squint":
            pic, numbers[v] = imaging.views.view_squint(base, aim._num(opt, "squint_strength", 1.0, 0.1, 8.0, "options."))
            tiles.append({"img": pic, "label": f"squint (blur {numbers[v]['blur_sigma_px']} px)", "fixed": True})
        elif v == "silhouette":
            pic, numbers[v] = imaging.views.view_silhouette(img, aim._int(opt, "tol", 8, 0, 255, "options."), opt.get("bg"))
            numbers[v] = {**numbers[v], "source": "pixels", "verify": core.VERIFY_SILHOUETTE}
            tiles.append({"img": pic, "label": "silhouette"})
        elif v == "enhance":
            lo_p, hi_p = aim._num(opt, "low_pct", 0.5, 0, 100, "options."), aim._num(opt, "high_pct", 99.5, 0, 100, "options.")
            if lo_p >= hi_p:
                raise UsageError("options.low_pct must be below options.high_pct")
            pic, numbers[v] = imaging.views.view_enhance(base, opt.get("enhance", "levels"), lo_p, hi_p,
                                                   aim._num(opt, "gamma", 1.0, 0.05, 20, "options."))
            tiles.append({"img": pic, "label": "ENHANCED, not real colours: " + numbers[v]["mapping"],
                          "label_bg": (30, 30, 170)})
    out["numbers"] = numbers
    o = core.Out(ld.clip, budget, "views", scale, max_side)
    for t in tiles:                      # every view shows the same stored pixels, whatever its own size
        t["src"] = (base.shape[1], base.shape[0])
    if separate:
        out["images"] = [e for e in (o.add(t["label"].split(" ")[0].strip(",:").lower(), t["img"], t["label"],
                                           origin=ld.origin, src=t["src"] if t["img"].shape[:2] != base.shape[:2] else None)
                                     for t in tiles) if e]
    else:
        out["image"], lay = o.sheet("sheet", tiles, "views side by side: " + "; ".join(t["label"] for t in tiles),
                                    [ld.origin] * len(tiles))
        out["sheet"] = {"scale": lay["scale"], "items": lay["items"]}
    out["budget"] = o.budget()
    return out


def context(ctx: core.Context, ref, kind: str = "scales", budget: dict | None = None, scale=None, max_side=None) -> dict:
    ld = source.open_image(ctx, ref)
    img = ld.img
    out = source._head(ld)
    o = core.Out(ld.clip, budget, "context", scale, max_side)
    if kind == "scales":
        base = imaging.colour.bgr(img)
        h, w = base.shape[:2]
        tiles, rows = [], []
        for label, s in (("1x", 1.0), ("0.5x", 0.5), ("0.25x", 0.25), ("64 px", 64 / max(w, h))):
            if s >= 1 and label != "1x":
                continue
            small = base if s >= 1 else cv2.resize(base, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
            row = {"scale": label, "size": [small.shape[1], small.shape[0]], "tokens": core.tokens(small)}
            if s < 1 and min(small.shape[:2]) >= 2:
                back = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                row["ssim_against_full"] = round(imaging.compare.ssim(base, back)["ssim"], 3)
            rows.append(row)
            tiles.append({"img": small, "label": label, "fixed": True})
        out["scales"] = rows
        full = tiles[0]
        rest = sum(core.tokens(t["img"]) for t in tiles[1:]) + 60
        want = o.asked(w, h)
        fit = 1.0
        if core.tokens(full["img"]) + rest > o.left:          # the 1x tile gives way; the small ones stay exact
            fit = imaging.sheets.fit_scale(w, h, max(50.0, o.left - rest))
        s = min(want, fit)
        if s < 1:
            full["img"], full["label"] = imaging.sheets.shrink(base, s), f"1x shown at {s:.2f}"
            if fit < want:
                o.degraded.append(f"the 1x tile is shown at {s:.2f} to fit the budget; the smaller scales are exact")
        for t in tiles:
            t["src"] = (w, h)
        sheet, lay = imaging.sheets.pack(tiles, max(o.left, 1e9))
        o.scale = o.max_side = None                       # already applied to the 1x tile
        out["image"] = o.add("scales", sheet, "the crop at 1x, 0.5x, 0.25x and as a 64 px thumbnail (area filter)", exact=False)
        out["sheet"] = {"items": [{**it, "to_native": core.mapping((w, h), it["size"], ld.origin, it["at"])} for it in lay["items"]]}
    elif kind == "backgrounds":
        if not (img.ndim == 3 and img.shape[2] == 4):
            raise ClipError("backgrounds needs an image with transparency (a PNG or WebP file given by path); a window "
                            "capture has none")
        out["alpha"] = imaging.sheets.alpha_stats(img)
        h, w = img.shape[:2]
        tiles = [{"img": imaging.sheets.composite(img, imaging.sheets.backdrop(k, w, h)), "label": f"on {k}"} for k in imaging.sheets.BACKDROPS]
        out["image"], lay = o.sheet("backgrounds", tiles, "the image composited on light, dark and busy backgrounds",
                                    [ld.origin] * len(tiles))
        out["sheet"] = {"scale": lay["scale"], "items": lay["items"]}
    else:
        raise UsageError('kind is "scales" or "backgrounds" (viewport presets are the "viewport" argument of still and '
                        "the viewport hook of screenshot_batch)")
    out["budget"] = o.budget()
    return out


def compare(ctx: core.Context, a, b, spec: dict | None = None, budget: dict | None = None, scale=None, max_side=None) -> dict:
    spec = dict(spec or {})
    mode = spec.get("mode", "before_after")
    la, lb = source.open_image(ctx, a), source.open_image(ctx, b)
    ia, ib = imaging.colour.bgr(la.img), imaging.colour.bgr(lb.img)
    out: dict = {"a": source._head(la), "b": source._head(lb), "mode": mode}
    origin = [0, 0]
    if mode == "reference":
        try:
            al = imaging.compare.align_reference(ia, ib, spec.get("scale"), spec.get("align", "auto"))
        except ValueError as e:
            raise ClipError(str(e)) from e
        ia, ib = al["ref"], al["img"]
        out["alignment"] = al["alignment"]
        origin = al["alignment"].get("overlap_origin_in_image", [0, 0])
    elif mode != "before_after":
        raise UsageError('mode is "before_after" (same framing, two moments) or "reference" (a mockup or reference image '
                        "as a, the capture as b)")
    elif ia.shape != ib.shape:
        raise ClipError(f"the two images differ in size ({ia.shape[1]}x{ia.shape[0]} and {ib.shape[1]}x{ib.shape[0]}); "
                        'give both the same region, or use mode "reference", which aligns them')
    d = imaging.compare.difference(ia, ib, aim._int(spec, "threshold", 4, 0, 255))
    d.pop("_mask")
    diff = d.pop("_diff")
    out["difference"] = d
    if d.get("changed_box"):
        d.update(source="change", verify=core.VERIFY_DIFF)
    if origin != [0, 0]:
        out["difference"]["boxes_are_relative_to_px_of_b"] = origin
    wanted = spec.get("outputs") or []
    wanted = [wanted] if isinstance(wanted, str) else list(wanted)
    bad = [w for w in wanted if w not in ("heatmap", "blink", "overlay", "side_by_side")]
    if bad:
        raise UsageError(f'outputs are chosen from "heatmap", "blink", "overlay", "side_by_side"; unknown: {bad}')
    if wanted:
        o = core.Out(lb.clip, budget, "compare", scale, max_side)
        # pictures of two moments with the same framing map back to a's stored pixels (and to b's when
        # both were cut at the same place); after an alignment they do not
        org = la.origin if mode == "before_after" else None
        share = o.max_tokens / max(1, len(wanted) + (1 if "blink" in wanted else 0))
        imgs = []
        h, w = ia.shape[:2]
        if d.get("changed_box") and spec.get("crop_to_change", True):
            x, y, bw, bh = d["changed_box"]
            m = aim._int(spec, "margin", 24, 0, 10000)
            cx0, cy0, cx1, cy1 = max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m)
        else:
            cx0, cy0, cx1, cy1 = 0, 0, w, h
        crop = (slice(cy0, cy1), slice(cx0, cx1))
        out["picture_crop_px"] = [cx0, cy0, cx1 - cx0, cy1 - cy0]

        at = None if org is None else (org[0] + cx0, org[1] + cy0)

        def put(name, pic, what):
            s = min(o.asked(pic.shape[1], pic.shape[0]), imaging.sheets.fit_scale(pic.shape[1], pic.shape[0], min(share, o.left)))
            keep, o.scale, o.max_side = (o.scale, o.max_side), None, None          # s already holds what was asked
            e = o.add(name, imaging.sheets.shrink(pic, s), what + (f" (shown at {s:.2f})" if s < 1 else ""), origin=at,
                      src=(pic.shape[1], pic.shape[0]) if s < 1 else None)
            o.scale, o.max_side = keep
            if e:
                if s < 1:
                    e["scale"] = round(s, 4)
                imgs.append(e)
        for wname in wanted:
            if wname == "heatmap":
                put("heatmap", imaging.compare.heatmap(ia, diff, d["regions"])[crop],
                    f"size of the difference on a dim copy of a: blue small, red = {d['max_channel_difference']} of 255; "
                    "white boxes are the changed regions")
            elif wname == "overlay":
                op = aim._num(spec, "opacity", 0.5, 0, 1)
                put("overlay", imaging.compare.overlay(ia, ib, op)[crop], f"b at {op:.0%} opacity over a, after alignment")
            elif wname == "side_by_side":
                left, o.max_tokens = o.max_tokens, o.used + min(share, o.left)
                e, lay = o.sheet("pair", [{"img": ia[crop], "label": "a"}, {"img": ib[crop], "label": "b"}],
                                 "a and b side by side, same crop", [at, at])
                o.max_tokens = left
                if e:
                    e["items"] = lay["items"]
                    imgs.append(e)
            elif wname == "blink":
                s = min(o.asked(cx1 - cx0, cy1 - cy0), imaging.sheets.fit_scale(cx1 - cx0, cy1 - cy0, min(share, o.left / 2)))
                keep, o.scale, o.max_side = (o.scale, o.max_side), None, None
                for nm, pic in (("blink_a", ia[crop]), ("blink_b", ib[crop])):
                    e = o.add(nm, imaging.sheets.shrink(pic, s), f"blink pair, {nm[-1]}: identical framing, flip between the two",
                              origin=at, src=(pic.shape[1], pic.shape[0]) if s < 1 else None)
                    if e:
                        if s < 1:
                            e["scale"] = round(s, 4)
                        imgs.append(e)
                o.scale, o.max_side = keep
        out["images"] = imgs
        out["budget"] = o.budget()
    return out


def sheet(ctx: core.Context, items: list, budget: dict | None = None, scale=None, max_side=None) -> dict:
    if not items:
        raise UsageError("items is a list of images: {\"capture_id\" | \"target\" | \"path\", optional region, \"label\", \"zoom\"}")
    loaded, tiles, rows = [], [], []
    for k, it in enumerate(items):
        it = {"capture_id": it} if isinstance(it, str) else dict(it)
        label, z = it.pop("label", None), validate.integer(it.pop("zoom", 0) or 0, f"items[{k}].zoom", 0, 32)
        ld = source.open_image(ctx, it)
        loaded.append(ld)
        pic = imaging.colour.bgr(ld.img)
        if z > 1:
            if pic.shape[0] * z > imaging.base.MAX_SIDE or pic.shape[1] * z > imaging.base.MAX_SIDE:
                raise ClipError(f"items[{k}]: a {pic.shape[1]}x{pic.shape[0]} crop at zoom {z} is larger than a picture "
                                f"can be ({imaging.base.MAX_SIDE} px a side); crop tighter or lower zoom")
            pic = cv2.resize(pic, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        label = label or (it.get("shot") or f"{ld.clip.id}" + (f" f{ld.frame}" if ld.frame is not None else ""))
        tiles.append({"img": pic, "label": label + (f" x{z}" if z > 1 else ""), "src": (ld.img.shape[1], ld.img.shape[0])})
        rows.append({"label": label, "capture_id": ld.clip.id, "source_size": [ld.img.shape[1], ld.img.shape[0]],
                     "tokens_alone": core.tokens(pic)})
    o = core.Out(loaded[0].clip, budget, "sheet", scale, max_side)
    entry, lay = o.sheet("sheet", tiles, f"{len(tiles)} pictures on one sheet, all at the same scale",
                         [ld.origin for ld in loaded])
    for r, p in zip(rows, lay["items"]):
        r.update(at=p["at"], shown_size=p["size"], scale=p["scale"], to_native=p["to_native"])
    out = {"items": rows, "tokens_if_viewed_separately": sum(r["tokens_alone"] for r in rows),
           "scale": lay["scale"], "image": entry, "stored_in": loaded[0].clip.id, "budget": o.budget()}
    return out


def _flicker_frames(ctx: core.Context, ref: dict, f: dict) -> tuple:
    """The frames to compare, and the capture their pictures go to: N frames of a live window as they are
    presented, the shots of a sequence, or N consecutive frames of a video clip."""
    n = validate.integer(f.get("frames") or 8, "flicker.frames", 2, 32, clamp=True)
    if ref.get("target"):
        hwnd = ctx.resolve(ref["target"])
        every = validate.number(f.get("interval_ms") or 0, "flicker.interval_ms", 0, 1000)
        wait = validate.number(f.get("timeout_ms") or 1500, "flicker.timeout_ms", 0, core.MAX_WATCH_MS)
        crops, new, last = [], 0, None
        with capture.FrameTap(hwnd) as tap:
            # the region is found on the first frame; every later frame is cut to it as it arrives, so
            # only the crops are held, not up to 32 whole window frames
            first = tap.latest()[2]
            win = screen.window_info(hwnd, first.shape)
            el_box = el_info = None
            if ref.get("element") is not None:
                el_box, el_info = aim.element_box(ctx, hwnd, ref["element"], win)
            anchors, scope = ctx.aim(win)
            (x, y, w, h), region = aim.pick_region(first, ref, win, anchors, el_box, ctx.last_frame.get(hwnd), scope)
            t_end = time.monotonic() + wait / 1000.0 + n * every / 1000.0
            due = 0.0
            while len(crops) < n and time.monotonic() < t_end:
                seq, _, img = tap.latest()
                if (seq != last or every) and time.monotonic() >= due:
                    new += seq != last
                    last = seq
                    if img.shape == first.shape:
                        crops.append(np.ascontiguousarray(img[y:y + h, x:x + w]))
                    due = time.monotonic() + every / 1000.0
                time.sleep(0.002)
        if not crops:
            crops.append(np.ascontiguousarray(first[y:y + h, x:x + w]))
        if len(crops) == 1:                     # the window did not redraw: the same frame again, which is no flicker
            crops.append(crops[0])
        wininfo = {k: v for k, v in win.items() if not k.startswith("_")}
        names = {f"f{k}": f"flicker_f{k:02d}.png" for k in range(len(crops))}
        clip = source.new_capture(ctx, crops[0], {"handle": hwnd, "title": wininfo["title"], "process": wininfo["process"],
                                           "class": wininfo["class"], "window": wininfo, "origin": [x, y],
                                           "native_size": list(win["frame_size"]), "region": region, "images": names},
                           bool(ref.get("keep")), ref.get("ttl_s") or DEFAULT_TTL_S,
                           {names[f"f{k}"]: c for k, c in enumerate(crops)})
        how = {"frames_from": "live window", "frames_presented_new": new,
               "frames_are": f'{{"capture_id": "{clip.id}", "shot": "f0" .. "f{len(crops) - 1}"}}'}
        if new <= 1:
            how["note"] = ("the window presented no new frame while it was watched: an app that does not redraw cannot "
                           "show flicker. Make it redraw (move the view a little, or let it animate) and call again")
        return crops, clip, [x, y], how, screen.screen_map(wininfo, (x, y))
    cid = source.normal_ref(ref).get("capture_id")
    if not cid:
        raise UsageError("flicker needs a live target, a sequence (its shots are the frames) or a video clip")
    clip = ctx.store.get(cid)
    images = clip.source.get("images") or {}
    if images and not ref.get("shot"):
        lds = [source.open_image(ctx, {**ref, "shot": name}) for name in list(images)[:32]]
        if len({ld.img.shape for ld in lds}) != 1:
            raise ClipError("the shots of this sequence differ in size; give a region that lies inside all of them")
        return [imaging.colour.bgr(ld.img) for ld in lds], clip, lds[0].origin, {"frames_from": "the shots of the sequence",
                                                                          "shots": list(images)[:32]}, lds[0].screen()
    if clip.source.get("kind") == "still":
        raise UsageError("one still has nothing to flicker against: give a live target, a sequence or a video clip")
    first = source.open_image(ctx, ref)
    start = first.frame or 0
    got = [fr.copy() for _, fr in clip.decode(list(range(start, min(clip.n, start + n))))]
    x, y = first.origin
    h, w = first.img.shape[:2]
    return [np.ascontiguousarray(g[y:y + h, x:x + w]) for g in got], clip, first.origin, \
        {"frames_from": "video clip", "first_frame": start, "note": "video frames are compressed: raise threshold if noise shows"}, None


def seams(ctx: core.Context, ref, spec: dict | None = None, budget: dict | None = None, scale=None, max_side=None) -> dict:
    """Thin lines and slits in a crop; or, with "flicker", pixels that change across frames of a scene in
    which nothing should move."""
    spec = dict(spec or {})
    ref = {"capture_id": ref} if isinstance(ref, str) else dict(ref)
    fl = spec.get("flicker")
    if fl:
        f = {} if fl is True else {"frames": fl} if isinstance(fl, (int, float)) else dict(fl)
        frames, clip, origin, how, sm = _flicker_frames(ctx, ref, f)
        if len(frames) < 2:
            raise ClipError("fewer than 2 frames to compare")
        try:
            res = imaging.compare.flicker(frames, validate.integer(f.get("threshold") or spec.get("min_contrast") or 8,
                                                           "flicker.threshold", 1, 255),
                                  validate.integer(f.get("min_flips") or 2, "flicker.min_flips", 1, 64))
        except ValueError as e:
            raise ClipError(str(e)) from e
        rng = res.pop("_range")
        res.pop("_flips")
        h, w = frames[0].shape[:2]
        out = {"capture_id": clip.id, "size": [w, h], "mode": "flicker", **how, **res,
               "source": "change", "verify": core.VERIFY_FLICKER,
               "coordinates": "pixels of the crop" + (f"; add {list(origin)} for px of the stored image" if list(origin) != [0, 0] else "")}
        if sm:
            out["screen"] = sm
        if spec.get("image"):
            o = core.Out(clip, budget, "flicker", scale, max_side)
            out["image"] = o.add("heat", imaging.compare.heatmap(frames[0], rng, res["regions"]),
                                 f"how far each pixel ranged across the {len(frames)} frames, on a dim copy of the first: "
                                 f"blue small, red = {int(rng.max())} of 255; white boxes are the regions", origin=origin)
            out["budget"] = o.budget()
        return out
    ld = source.open_image(ctx, ref)
    img = imaging.colour.bgr(ld.img)
    try:
        found = imaging.geometry.find_seams(img, validate.integer(spec.get("max_width") or 3, "max_width", 1, 64),
                                   validate.integer(spec.get("min_length") or 12, "min_length", 1, 100000),
                                   validate.integer(spec.get("min_contrast") or 12, "min_contrast", 1, 255),
                                   spec.get("polarity") or "both")
    except ValueError as e:
        raise ClipError(str(e)) from e
    out = source._head(ld)
    out.update(mode="seams", seam_count=len(found), seams=found, source="pixels", verify=core.VERIFY_SEAMS,
               coordinates=("pixels of this crop; add %s for pixels of the stored image" % ld.origin) if ld.origin != [0, 0]
               else "pixels of this image",
               note="a seam is a line 1 to max_width px wide that differs from both of its sides; a step between two "
                    "areas is not one, and neither is a slit whose colour lies between its neighbours' (it reads as an "
                    "antialiased edge)")
    if spec.get("image"):
        o = core.Out(ld.clip, budget, "seams", scale, max_side)
        pic = img.copy()
        z = 2 if max(pic.shape[:2]) <= 420 and o.asked(1, 1) >= 1 and not o.max_side else 1
        if z > 1:
            pic = cv2.resize(pic, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        for i, s in enumerate(found):
            x, y, w, h = s["box"]
            if s["orientation"] == "diagonal":
                cv2.line(pic, (s["from"][0] * z, s["from"][1] * z), (s["to"][0] * z, s["to"][1] * z), (255, 0, 255), 1)
            else:
                cv2.rectangle(pic, (x * z - 2, y * z - 2), ((x + w) * z + 1, (y + h) * z + 1), (255, 0, 255), 1)
            cv2.putText(pic, str(i), (x * z + 4, y * z + 12), imaging.base.FONT, 0.4, (255, 0, 255), 1, cv2.LINE_AA)
        out["image"] = o.add("seams", pic, "the crop with each seam outlined in magenta and numbered"
                             + (", enlarged x2" if z > 1 else ""), origin=ld.origin,
                             src=(img.shape[1], img.shape[0]) if z > 1 else None)
        out["budget"] = o.budget()
    return out
