"""Still-image measurement and views: colour, geometry, comparison, packing.

Pure numpy and OpenCV on arrays; nothing here captures, reads windows or writes files. Images are BGR
uint8 (OpenCV order) unless a name says otherwise; colours given to or returned from the public
functions are RGB.
"""
from . import base, colour, geometry, views, compare, sheets
from .base import FONT, ImageError, MAX_SIDE
from .colour import (bgr, colour_key_mask, compare_shades, contrast_ratio, delta_e2000, delta_e_rgb, describe_colour,
                     eyedropper, linear_to_srgb, luminance, mask_blobs, match_palette, near_shades, palette,
                     parse_colour, region_colour, rgb_to_lab, rgb_to_oklab, srgb_to_linear, text_contrast, to_hex,
                     wcag)
from .geometry import (background_colour, changed_box, edge_lines, find_boxes, find_seams, layout, MAX_BOX_DEPTH,
                       subject_mask, trim_box)
from .views import (confusable_pairs, CVD, lightness, mirror_symmetry, simulate_cvd_rgb, SQUINT_MAX, SQUINT_MIN,
                    view_cvd, view_enhance, view_silhouette, view_squint, view_value, zoom)
from .compare import align_reference, difference, estimate_shift, flicker, heatmap, locate, overlay, ssim
from .sheets import alpha_stats, backdrop, BACKDROPS, composite, fit_scale, pack, shrink

__all__ = ["base", "colour", "compare", "geometry", "sheets", "views", "align_reference", "alpha_stats", "backdrop",
            "BACKDROPS", "background_colour", "bgr", "changed_box", "colour_key_mask", "compare_shades", "composite",
            "confusable_pairs", "contrast_ratio", "CVD", "delta_e2000", "delta_e_rgb", "describe_colour",
            "difference", "edge_lines", "estimate_shift", "eyedropper", "find_boxes", "find_seams", "fit_scale",
            "flicker", "FONT", "heatmap", "ImageError", "layout", "lightness", "linear_to_srgb", "locate",
            "luminance", "mask_blobs", "match_palette", "MAX_BOX_DEPTH", "MAX_SIDE", "mirror_symmetry",
            "near_shades", "overlay", "pack", "palette", "parse_colour", "region_colour", "rgb_to_lab",
            "rgb_to_oklab", "shrink", "simulate_cvd_rgb", "SQUINT_MAX", "SQUINT_MIN", "srgb_to_linear", "ssim",
            "subject_mask", "text_contrast", "to_hex", "trim_box", "view_cvd", "view_enhance", "view_silhouette",
            "view_squint", "view_value", "wcag", "zoom"]
