"""The comparison of Isaac Sim's renders of the reference frames with the browser's renders of the same poses.

For each record of work/out/isaac/m3/<dataset>/frames.json (paths.frames_json, frame_ref.py), the browser's sem.png,
inst.png and depth.png (load_reference, each file checked against the record's sha256) are compared on the browser's
pixel grid with Isaac Sim's encoded frame D:/isaac/out/m3/<variant>/encoded/<dataset>/<key>/ (load_isaac, encode.py).
Isaac's sem.png and inst.png come from the render of the draw's inset stage; its depth.png and depth_m.npy come from the
render of the inset-free copy, the draw's flat stage. Depths are millimetres from depth.png (cast to int64 before any
difference); z_got is Isaac's depth_m.npy (metres) and z_ref = ref mm / 1000.

categories gives each pixel one code. A pixel is kept when the browser's class is in KEEP (classes 0 to 10 and sky)
and Isaac Sim's is not in SITE, and bad when it is kept and the class or the instance differs. The site content,
material and worker (classes 11 and 12, SITE), is left out wherever either render shows it (M3): the browser's pixels of
it are counted as clutter, Isaac Sim's as site_isaac and those that both show as site content as site_shared.

    0 left out             the browser's class is not in KEEP, or Isaac Sim's is in SITE
    1 kept and equal       kept and not bad
    2 boundary             bad, and boundary_mask(ref inst, ref sem) holds
    3 tie, same tier       bad, not boundary, not a class error, both depths above 0 and not both 65535, both
    4 tie, cross tier      pixels have a tier, |ref mm - got mm| <= tie_mm; cross tier when the tiers differ
    5 offset               as a tie, but ref mm - got mm > tie_mm (Isaac's surface nearer) and the offset rule holds
    6 far                  bad, not boundary, not a class error, both depths 65535 (both 65.535 m or more away)
    7 other, class error   bad, not boundary, the same instance given another class (ref inst = got inst)
    8 other, not a class error: every remaining bad pixel

A pixel's tier and polygon offset (factor, units) follow its class (TIER_OF_CLASS and OFFSET: classes 0 to 5 as in M1,
the formwork, rebar, prop and kicker classes 7 to 10 on the slab's tier 0 without an offset). A panel pixel (class 6)
takes them from its host, the element whose id + 1 is its instance value, by the host's role in the base manifest
(PANEL_RULES: the panel of a column or a wall has tier 2.5 and the offset (1, 4), the deck plywood of a slab or a beam
tier 0 and none); a panel of no known host, like a class outside OFFSET, has no tier and goes to other. Where only one
depth is 65535 it is read as 65.535 m, a lower bound. The offset rule is the browser keeping its own surface because
its polygon offset pushed the nearer Isaac surface back: DEPTH_SCALE x (1/z_got - 1/z_ref) <= o(got pixel) - o(ref
pixel) + DEPTH_SCALE x 0.001 / z_ref^2, with o = factor x m + units x R and m = depth_slope(got depth_m, got inst) at
the pixel.

compare_frame counts the codes ("tie" is codes 3 and 4, "cross_tier" code 4, "class_error" code 7, "other" codes 7
and 8), the agreements over kept pixels, the clutter and site pixels, the frame's width, the alignment count (the
pixels where both classes are in ALIGN, which have neither a tie inset nor a polygon offset, and the class or the
instance differs), the depth statistics on kept pixels of equal inst, both depths in (0, 65535) (_depth_valid) and
outside boundary_mask, the counts per browser class of KEEP and the five most common (ref class, got class) pairs among
other, tie and offset pixels. frame_passes applies LIMITS; from M3 the alignment count may not exceed
LIMITS["alignment"] px at a frame width of ALIGN_WIDTH px, in proportion to the frame's own width (fails_on's integer
test, never rounded; alignment_limit gives the limit in px for the report's text). compare_dataset first checks, for
every draw, that its inset and flat manifests hold the scene_draw of each of its frames.json records, and for every key
where its encoded frame comes from (_enc_record, _look_record, _render_record and _capture_record: the folder's own key
and draw, today's encode.py, the manifests of the draw's stages and of their base as they are on disk, the exposure of
the frames.json record, the sun of the draw's inset manifest (encode.draw_sun) and the look.py that this manifest
records as those that rgb.png used, and the raw render now in ISX_OUT/m3/<variant>/raw/<dataset>/<key>, whose records
name the same stage manifests and the sha256 of the frames.json read, at the record's pose, with one render code and
one Isaac Sim build for both passes and for all keys, and whose meta.json holds the settle and hdr_repeat records of
the inset pass), then compares every frame of a frames.json (nothing is written); load_isaac compares each encoded
file's sha256 with enc.json before it decodes the file, and decodes the raw hdr.npy from the bytes whose sha256
enc.json names. The base manifest is the one that each draw manifest names in its base entry (encode.load_draw),
checked against the sha256 given there; the hosts of the panels come from its elements and from the inset manifest's
deck_hosts (_hosts_of). write_report writes report.md and last report.json, and make_sheet writes a frame's 3 x 2 sheet
of half-size panels, the two renders' rgb side by side on its first row. main() reads frames.json once and writes
work/out/isaac/m3/<dataset>/<variant>/report/; report.json adds the regression against M2's report of the dataset
(regression) and, with --against, the comparison with an earlier report (against); --draws keeps the records of the
named draws. cli() runs main from the command line and ends an expected refusal with the one line "STOP: <reason>" and
exit status 1:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/compare.py --dataset gercekci-v2 [--variant full]
        [--draws c000_d06,c040_d02] [--against <report.json>]

The box check (M3 Task 17, site_frame) judges the site content that the label comparison leaves out, beside it and
deciding none of its passes, as the user approved with M3's plan: each pixel of a site item that the variant shows
(site.json, named by the draw's inset manifest with its sha256; an item's pixels are those of its instance value
id + 1) takes its point from Isaac Sim's depth along the pixel's ray (encode.pixel_directions); a pixel off Isaac
Sim's label edges whose point lies more than BOX_TOL_M outside its item's box counts as outside (one on an edge counts
apart and decides nothing), a pixel of an item with another class than the item's counts as a wrong class, and a site
pixel of no shown item counts as unknown; a frame fails the box check when any of the three counts is above 0
(site_box_fails). The browser's site pixels take the same test with its depth in millimetres, and an item's fill and
presence in each render are reported per kind (site_summary); none of these decides a pass.

rgb_stats (M2 Task 14) compares the two renders' colours, Isaac Sim's rgb.png (encode.post_rgb of its HDR) with the
browser's rgb.jpg, in 8-bit levels of red, green and blue. Its colour pixels are those whose browser class is one of
RGB_CLASSES (ground to kicker), whose two classes agree and that lie at least EDGE_PX from every label edge of both
renders (boundary_mask of each render's inst and sem, width EDGE_PX); over them it gives the mean absolute difference
per channel, its median, the share of pixels whose three channels lie within WITHIN_LEVELS and the per-class mean
colours of both renders. Over the interior sky, the pixels that both renders show as sky at least EDGE_PX from every
label edge of both, it gives the mean absolute difference per channel, which tests the port of the browser's sky and
tone curve and is expected below SKY_BELOW_LEVELS in each channel; report.md names every frame at or above that. A
statistic over an empty set is None, with its pixel count. The colour has no limit and decides no pass; --against
leaves it out, as it compares the label and depth fields and, where the earlier frame holds them, SITE_FIELDS and
the width only.

hdr_sky_lit (M2 Task 14, fix round 1) counts per frame the interior sky pixels of Isaac Sim's own labels (its sem sky,
EDGE_PX from every label edge of its render) whose kept HDR, the raw hdr.npy, exceeds SKY_LIT in red, green or blue:
a kept HDR that shows another view than the labels lights them, while the path tracer's background floor stays below
SKY_LIT. report.json gives each frame's count and their total, and sums up the capture records of the raw meta.json
files: the number of frames whose settle capture's labels equalled the kept capture's, the previous frame's kept
capture's or neither (SETTLE_LABELS), the largest difference of the two compared HDR captures and the largest number of
a frame's pixels where they differed beyond render_frames.py's tolerance (fix round 2). report.md gives these with that
tolerance and the share of a frame's pixels that the inset pass allowed beyond it, the rule that every record's
hdr_repeat holds (HDR_RULE_FIELDS, M3 Task 18), a largest count of 0 as no pixel, and names each frame with a lit
interior sky pixel, or says that no frame had one. None of these decides a pass.

Outputs are never overwritten: main stops with the instruction to rename an existing report folder (paths.rename_text)
before it reads anything, and every file is created new. Every path is passed through paths.check_allowed before it is
read and through paths.check_writable before a folder or file is made; compare.py reads paths.DATASETS_DIR,
paths.OUT_DIR and paths.ISX_OUT at call time and never touches paths.CONFIRMED (frame_ref's confirm_base_dataset fills
it).
"""
from __future__ import annotations

import argparse
import math
import json
import os

import cv2
import numpy as np

import camera
import encode
import frame_ref
import labels
import paths

# compare.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("compare.py", "camera.py", "encode.py", "frame_ref.py", "jsnum.py", "labels.py", "look.py", "paths.py",
              "exceptions.py", "raycast.py", "clutter.py", "meshes.py", "parts.py", "scene_pkg.py", "states.py")
KEEP = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255)   # ground to kicker, and sky
SITE = (11, 12)                                # material and worker, the site content: left out in either render
PANEL = 6
# tie tiers by class code: labels.TIE_TIER, ground with slab, and the part classes 7 to 10 on the slab's tier
TIER_OF_CLASS = {0: 0, 1: 0, 3: 1, 4: 1, 5: 2, 2: 3, 7: 0, 8: 0, 9: 0, 10: 0}
# the browser's polygon offset (factor, units) by class code (sensors.js makeLabelMaterials: columns and walls share
# the attribute material's (0, 16); ground, slab and the part classes 7 to 10 have none)
OFFSET = {0: (0, 0), 1: (0, 0), 2: (2, 6), 3: (0, 16), 4: (0, 16), 5: (1, 2), 7: (0, 0), 8: (0, 0), 9: (0, 0),
          10: (0, 0)}
# a panel's tier and offset (factor, units) by its host's role: column and wall panels between the stair's and the
# beam's, the deck plywood of a slab or a beam on the slab's tier without an offset
PANEL_RULES = {"column": (2.5, (1, 4)), "wall": (2.5, (1, 4)), "slab": (0, (0, 0)), "beam": (0, (0, 0))}
DEPTH_SCALE = camera.NEAR * camera.FAR / (camera.FAR - camera.NEAR)   # window depth = a constant - DEPTH_SCALE / z
R = 2.0 ** -24                                 # the smallest resolvable step of a 24-bit depth buffer
TIE_MM = 1.0
SAT_MM = 65535                                 # depth.png's value from 65.535 m on
WITHIN_MM = 3
# the limits of a frame: other and cross-tier shares of the kept pixels, the share of depth differences within
# WITHIN_MM, and (M3) the alignment count in px at a frame width of ALIGN_WIDTH px, in proportion to the frame's width
LIMITS = {"other": 0.001, "cross_tier": 0.0005, "depth_within_3mm": 0.99, "alignment": 50}
ALIGN_WIDTH = 1920
LIMIT_WORDS = {"other": "other pixels", "cross_tier": "cross-tier ties", "depth_within_3mm": "depth within 3 mm",
               "alignment": "alignment count"}
CATEGORIES = ("left out", "kept and equal", "boundary", "tie, same tier", "tie, cross tier", "offset", "far",
              "other, class error", "other, not a class error")
SEVERITY = (8, 7, 4, 6, 5, 3, 2, 1, 0)         # category codes from the most severe: the sheet's 2 x 2 rule
CATEGORY_COLOURS = ((96, 96, 96), (40, 40, 40), (200, 200, 200), (0, 170, 0), (0, 220, 255), (255, 160, 0),
                    (200, 0, 200), (0, 120, 255), (0, 0, 255))   # BGR by category code
# sensors.js CLASSES colours by class code (ground to worker); sky is black
CLASS_HEX = ("#8b6b4a", "#9aa4b1", "#55657c", "#e0a33b", "#b4532a", "#7c5cbf", "#2a78d6", "#12a1a1", "#e34948",
             "#1baf7a", "#d4c334", "#f08ab5", "#ffffff")
DEPTH_CLIP_MM = 20                             # the depth panel's colours saturate at +-20 mm
GREY = (128, 128, 128)                         # the depth panel where a depth is missing or saturated
CAPTION_MIN_WIDTH = 480                        # captions go on panels at least this wide
REF_FILES = ("sem.png", "inst.png", "depth.png", "rgb.jpg")
ALIGN = (0, 1, 255)                            # ground, slab and sky: no tie inset and no polygon offset
_KINDS = {"sem": (np.uint8, 2), "inst": (np.uint16, 2), "depth": (np.uint16, 2), "rgb": (np.uint8, 3),
          "depth_m": (np.float32, 2), "hdr": (np.float16, 3)}       # dtype and number of axes of each image
_CHANNELS = {"rgb": 3, "hdr": 4}               # the channels of the images with three axes
# a frame's label and depth fields, which --against compares (other fields, such as rgb statistics, are left out)
LABEL_FIELDS = ("pixels", "kept", "clutter", "class_agree", "inst_agree", "boundary", "boundary_share", "tie",
                "cross_tier", "offset", "far", "class_error", "other", "alignment", "other_share", "cross_tier_share",
                "per_class", "pairs")
DEPTH_FIELDS = ("depth_pixels", "depth_median_mm", "depth_p99_mm", "depth_max_mm", "depth_within_3mm")
# M3's site counts, kept out of LABEL_FIELDS as the frame's "width" is: --against compares them (and width) when the
# earlier frame holds them, and the regression against M2 leaves them out
SITE_FIELDS = ("site_isaac", "site_shared")
# the box check of the site items (M3 Task 17): a pixel's point more than BOX_TOL_M outside its item's box counts as
# outside (the same margin lets a ray's entry into a box lie behind a render's surface for the fill); fill and presence
# count from MIN_PIXELS pixels (datagen_post.py:52); the three counts of a frame that decide its box check
BOX_TOL_M = 0.001
MIN_PIXELS = 100
SITE_COUNTS = ("site_outside", "site_class_wrong", "site_unknown")
_SITE_CLASS = {"material": labels.CLASSES.index("material"), "worker": labels.CLASSES.index("worker")}
# the colour statistics (rgb_stats): the classes compared (ground to kicker), the margin from every label edge, the
# levels within which a pixel's three channels count as close, and the levels below which the interior sky's mean
# difference is expected in each channel
RGB_CLASSES = tuple(range(11))
EDGE_PX = 2
WITHIN_LEVELS = 16
SKY_BELOW_LEVELS = 3
RGB_RULES = {"edge_px": EDGE_PX, "within_levels": WITHIN_LEVELS, "sky_below_levels": SKY_BELOW_LEVELS}
# the kept HDR's value above which an interior sky pixel of Isaac Sim's labels counts as lit (hdr_sky_lit): the path
# tracer's denoiser leaves a floor of at most 0.0086 on the black background (M2 Task 12)
SKY_LIT = 0.01
# how the settle capture's labels of the inset pass compared (render_frames.py's meta.json settle.labels)
SETTLE_LABELS = ("kept", "previous", "other")
# the fields of meta.json's hdr_repeat that hold render_frames.py's rule for the two compared HDR captures of the inset
# pass (M3 Task 18, minor 245): numpy.isclose's tolerances over red, green and blue, and the share of a frame's pixels
# that may lie outside them; report.md states the rule that the records hold beside the largest count of a frame's
# pixels outside the tolerance (hdr_repeat.outside)
HDR_RULE_FIELDS = ("rtol", "atol", "allowed_share")


def _lut(values: dict, fill, dtype) -> np.ndarray:
    """A 256-entry lookup table: values[code] at each code of values, fill elsewhere."""
    lut = np.full(256, fill, dtype)
    for code, value in values.items():
        lut[code] = value
    return lut


def _bgr(hex_colour: str) -> tuple[int, int, int]:
    return int(hex_colour[5:7], 16), int(hex_colour[3:5], 16), int(hex_colour[1:3], 16)


_KEPT = _lut(dict.fromkeys(KEEP, True), False, bool)
_COLOURED = _lut(dict.fromkeys(RGB_CLASSES, True), False, bool)
_SITE = _lut(dict.fromkeys(SITE, True), False, bool)
_ALIGNED = _lut(dict.fromkeys(ALIGN, True), False, bool)
_IN_OFFSET = _lut(dict.fromkeys(OFFSET, True), False, bool)
_TIER = _lut(TIER_OF_CLASS, -1.0, np.float64)
_FACTOR = _lut({code: factor for code, (factor, _) in OFFSET.items()}, 0.0, np.float64)
_UNITS = _lut({code: units for code, (_, units) in OFFSET.items()}, 0.0, np.float64)
_HOST_ROLES = tuple(PANEL_RULES)               # panel_hosts' value k (from 1) is the role _HOST_ROLES[k - 1]
# (tier, factor, units) by panel_hosts' value; value 0, no known host, has no tier (_pixel_rules)
_PANEL = np.array([(0.0, 0.0, 0.0)] + [(PANEL_RULES[role][0], *PANEL_RULES[role][1]) for role in _HOST_ROLES])
_RANK = np.zeros(len(CATEGORIES), np.uint8)
_RANK[list(SEVERITY)] = np.arange(len(SEVERITY))[::-1]       # the most severe code gets the highest rank
_CODE_OF_RANK = np.array(SEVERITY[::-1], np.uint8)
_CATEGORY_LUT = np.array(CATEGORY_COLOURS, np.uint8)
_CLASS_LUT = np.full((256, 3), 128, np.uint8)                 # grey for a code that is no class
_CLASS_LUT[:len(CLASS_HEX)] = [_bgr(h) for h in CLASS_HEX]
_CLASS_LUT[labels.SKY] = (0, 0, 0)


def class_name(code: int) -> str:
    """The name of a class code: labels.CLASSES' name, "sky" for labels.SKY, "code N" for any other value."""
    code = int(code)
    if code == labels.SKY:
        return "sky"
    return labels.CLASSES[code] if 0 <= code < len(labels.CLASSES) else f"code {code}"


def panel_hosts(elements: list) -> np.ndarray:
    """The hosts of panel pixels by instance value, from the base manifest's elements: a uint8 lookup of 65536 entries
    holding, at an element's id + 1, k + 1 when its role is the role _HOST_ROLES[k] of PANEL_RULES (column, wall, slab
    or beam), and 0 everywhere else."""
    hosts = np.zeros(65536, np.uint8)
    for element in elements:
        role = element.get("role") if isinstance(element, dict) else None
        value = element.get("id", -1) + 1 if role in PANEL_RULES else 0
        if 0 < value < len(hosts):
            hosts[value] = _HOST_ROLES.index(role) + 1
    return hosts


def _pixel_rules(sem: np.ndarray, inst: np.ndarray, hosts) -> tuple:
    """(tier, factor, units, has a tier) of each pixel of a frame: by its class (TIER_OF_CLASS, OFFSET), and for a
    panel pixel by its host's role (panel_hosts' lookup hosts; None: no host is known)."""
    tier, factor, units, ruled = _TIER[sem], _FACTOR[sem], _UNITS[sem], _IN_OFFSET[sem]
    panel = sem == PANEL
    if panel.any():
        host = hosts[inst[panel]] if hosts is not None else np.zeros(int(np.count_nonzero(panel)), np.uint8)
        tier[panel], factor[panel], units[panel] = _PANEL[host, 0], _PANEL[host, 1], _PANEL[host, 2]
        ruled[panel] = host > 0
    return tier, factor, units, ruled


def _pairs_along(n: int, d: int) -> tuple[slice, slice]:
    """(centre, neighbour) slices of an axis of length n for the offset d: centre index i and neighbour index i + d
    both lie inside the axis (both slices are empty when |d| >= n)."""
    lo = max(0, -d)
    hi = max(lo, min(n, n - d))
    return slice(lo, hi), slice(lo + d, hi + d)


def boundary_mask(inst, sem, width: int = 1) -> np.ndarray:
    """Bool mask, True where some other pixel of the (2 width + 1) x (2 width + 1) neighbourhood has another inst or
    another sem; neighbours outside the image are ignored."""
    inst, sem = np.asarray(inst), np.asarray(sem)
    if inst.ndim != 2 or inst.shape != sem.shape:
        raise ValueError(f"inst {inst.shape} and sem {sem.shape} must be 2-D images of one shape")
    rows, cols = inst.shape
    out = np.zeros(inst.shape, bool)
    for dy in range(-width, width + 1):
        cy, ny = _pairs_along(rows, dy)
        for dx in range(-width, width + 1):
            if dy == 0 and dx == 0:
                continue
            cx, nx = _pairs_along(cols, dx)
            out[cy, cx] |= (inst[cy, cx] != inst[ny, nx]) | (sem[cy, cx] != sem[ny, nx])
    return out


def depth_slope(depth_m, inst) -> np.ndarray:
    """The window-depth slope m per pixel (dimensionless, float64) of the depth image depth_m (metres, 0 where nothing
    was hit): DEPTH_SCALE x max(|d(1/z)/du|, |d(1/z)/dv|). Each derivative uses the pixel's two neighbours along its
    axis that lie inside the image and have the pixel's inst and a finite depth above 0: a central difference with
    both, a one-sided difference with one, 0 with none. A pixel whose own depth is not above 0 gets 0; reciprocals are
    taken only where z > 0."""
    z = np.asarray(depth_m, np.float64)
    inst = np.asarray(inst)
    if z.ndim != 2 or z.shape != inst.shape:
        raise ValueError(f"depth_m {z.shape} and inst {inst.shape} must be 2-D images of one shape")
    ok = np.isfinite(z) & (z > 0)
    w = np.zeros(z.shape)
    np.divide(1.0, z, out=w, where=ok)
    slope = np.zeros(z.shape)
    for axis in (0, 1):
        has, value = {}, {}
        for d in (-1, 1):
            c, o = _pairs_along(z.shape[axis], d)
            ci = (c, slice(None)) if axis == 0 else (slice(None), c)
            oi = (o, slice(None)) if axis == 0 else (slice(None), o)
            has[d], value[d] = np.zeros(z.shape, bool), np.zeros(z.shape)
            has[d][ci] = ok[ci] & ok[oi] & (inst[ci] == inst[oi])
            value[d][ci] = w[oi]
        g = np.zeros(z.shape)
        both = has[1] & has[-1]
        g[both] = (value[1][both] - value[-1][both]) / 2
        after = has[1] & ~has[-1]
        g[after] = value[1][after] - w[after]
        before = has[-1] & ~has[1]
        g[before] = w[before] - value[-1][before]
        np.maximum(slope, np.abs(g), out=slope)
    return DEPTH_SCALE * slope


def _check_pair(ref: dict, got: dict) -> None:
    """ValueError unless ref's sem, inst and depth and got's sem, inst, depth and depth_m are 2-D images of one shape,
    every sem uint8 and every depth uint16."""
    arrays = [(f"ref {k}", np.asarray(ref[k])) for k in ("sem", "inst", "depth")]
    arrays += [(f"got {k}", np.asarray(got[k])) for k in ("sem", "inst", "depth", "depth_m")]
    shapes = {a.shape for _, a in arrays}
    if len(shapes) != 1 or len(arrays[0][1].shape) != 2:
        raise ValueError("the two frames' images differ in shape or are not 2-D: "
                         + ", ".join(f"{name} {a.shape}" for name, a in arrays))
    for name, a in arrays:
        want = {"sem": np.uint8, "depth": np.uint16}.get(name.split()[1])
        if want is not None and a.dtype != want:
            raise ValueError(f"{name} is {a.dtype}; it must be {np.dtype(want)}")


def _classify(ref: dict, got: dict, tie_mm: float, hosts=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the category codes, the kept mask, boundary_mask of the browser's inst and sem) of a frame pair; hosts is
    panel_hosts' lookup (None: no panel pixel has a tier)."""
    _check_pair(ref, got)
    rs, ri, gs, gi = ref["sem"], ref["inst"], got["sem"], got["inst"]
    rd, gd = ref["depth"].astype(np.int64), got["depth"].astype(np.int64)
    kept = _KEPT[rs] & ~_SITE[gs]
    bad = kept & ((rs != gs) | (ri != gi))
    edge = boundary_mask(ri, rs)
    boundary = bad & edge
    class_error = bad & ~edge & (ri == gi)
    rest = bad & ~edge & ~class_error
    deep = (rd > 0) & (gd > 0)
    sat = (rd == SAT_MM) & (gd == SAT_MM)
    far = rest & deep & sat
    ref_tier, ref_factor, ref_units, ref_ruled = _pixel_rules(rs, ri, hosts)
    got_tier, got_factor, got_units, got_ruled = _pixel_rules(gs, gi, hosts)
    open_ = rest & deep & ~sat & ref_ruled & got_ruled        # a pixel without a tier goes to other
    diff = rd - gd
    tie = open_ & (np.abs(diff) <= tie_mm)
    cross = tie & (ref_tier != got_tier)
    offset = _offset_pixels(got, open_ & (diff > tie_mm), rd, (ref_factor, ref_units), (got_factor, got_units))
    other = bad & ~boundary & ~tie & ~offset & ~far
    codes = kept.astype(np.uint8)
    for mask, code in ((boundary, 2), (tie & ~cross, 3), (cross, 4), (offset, 5), (far, 6), (other & class_error, 7),
                       (other & ~class_error, 8)):
        codes[mask] = code
    return codes, kept, edge


def _offset_pixels(got: dict, candidates: np.ndarray, rd: np.ndarray, ref_offset: tuple,
                   got_offset: tuple) -> np.ndarray:
    """The candidates where the offset rule holds; z_got is got's depth_m, used only where it is finite and above 0,
    and z_ref = rd / 1000 (rd, the browser's mm as int64, is above 0 on every candidate); ref_offset and got_offset are
    the (factor, units) images of the two frames' pixels (_pixel_rules)."""
    out = np.zeros(candidates.shape, bool)
    if not candidates.any():
        return out
    z = np.asarray(got["depth_m"], np.float64)
    sel = candidates & np.isfinite(z) & (z > 0)
    if not sel.any():
        return out
    m = depth_slope(z, got["inst"])[sel]
    z_got, z_ref = z[sel], rd[sel] / 1000.0
    o_got = got_offset[0][sel] * m + got_offset[1][sel] * R
    o_ref = ref_offset[0][sel] * m + ref_offset[1][sel] * R
    out[sel] = DEPTH_SCALE * (1.0 / z_got - 1.0 / z_ref) <= o_got - o_ref + DEPTH_SCALE * 0.001 / z_ref ** 2
    return out


def categories(ref: dict, got: dict, tie_mm: float = TIE_MM, hosts=None) -> np.ndarray:
    """The uint8 category code of each pixel (CATEGORIES, the module docstring's table) of the browser's frame ref and
    Isaac's frame got, with panel_hosts' lookup hosts; ValueError when their images differ in shape."""
    return _classify(ref, got, tie_mm, hosts)[0]


def compare_frame(ref: dict, got: dict, tie_mm: float = TIE_MM, hosts=None) -> dict:
    """The statistics of a frame pair, JSON numbers, strings, lists and dicts only, with panel_hosts' lookup hosts
    (None: no panel pixel has a tier): "pixels", "kept", "clutter" (the browser's pixels of SITE), "site_isaac" (Isaac
    Sim's pixels of SITE) and "site_shared" (the pixels that both render as SITE), "width" (the frame's width in px),
    "class_agree" and "inst_agree" (shares of kept pixels with equal sem and with equal inst), the category counts
    "boundary", "tie", "cross_tier", "offset", "far", "class_error" and "other" (taken from categories), "alignment"
    (the pixels where both classes are in ALIGN and the class or the instance differs; fails_on's limit),
    "boundary_share"
    (boundary over the kept pixels where boundary_mask holds, 0.0 when there are none), "other_share" and
    "cross_tier_share" (of kept pixels), the depth statistics "depth_pixels", "depth_median_mm", "depth_p99_mm",
    "depth_max_mm" and "depth_within_3mm" (None, None, None and 0.0 when no pixel qualifies), "per_class" ({class name:
    {"kept", "sem_equal", "inst_equal"}} for each browser class of KEEP, "sky" for 255) and "pairs" ({"other", "tie",
    "offset": up to five [ref class, got class, count], the most common first}). ValueError when the images differ in
    shape and when no pixel is kept."""
    codes, kept, edge = _classify(ref, got, tie_mm, hosts)
    n_kept = int(np.count_nonzero(kept))
    if n_kept == 0:
        raise ValueError("no kept pixel: every pixel of the browser's frame is left out")
    count = np.bincount(codes.ravel(), minlength=len(CATEGORIES)).tolist()
    rs, ri, gs, gi = ref["sem"], ref["inst"], got["sem"], got["inst"]
    same_sem, same_inst = kept & (rs == gs), kept & (ri == gi)
    edge_kept = int(np.count_nonzero(kept & edge))
    site_ref, site_got = _SITE[rs], _SITE[gs]
    stats = {"pixels": int(codes.size), "kept": n_kept, "clutter": int(np.count_nonzero(site_ref)),
             "site_isaac": int(np.count_nonzero(site_got)), "site_shared": int(np.count_nonzero(site_ref & site_got)),
             "width": int(codes.shape[1]), "class_agree": int(np.count_nonzero(same_sem)) / n_kept,
             "inst_agree": int(np.count_nonzero(same_inst)) / n_kept,
             "boundary": count[2], "boundary_share": count[2] / edge_kept if edge_kept else 0.0,
             "tie": count[3] + count[4], "cross_tier": count[4], "offset": count[5], "far": count[6],
             "class_error": count[7], "other": count[7] + count[8],
             "alignment": int(np.count_nonzero(_ALIGNED[rs] & _ALIGNED[gs] & ((rs != gs) | (ri != gi))))}
    stats["other_share"] = stats["other"] / n_kept
    stats["cross_tier_share"] = stats["cross_tier"] / n_kept
    stats.update(_depth_stats(ref["depth"], got["depth"], same_inst & ~edge))
    stats["per_class"] = _per_class(rs, kept, same_sem, same_inst)
    stats["pairs"] = {"other": _top_pairs(rs, gs, codes >= 7), "tie": _top_pairs(rs, gs, (codes == 3) | (codes == 4)),
                      "offset": _top_pairs(rs, gs, codes == 5)}
    return stats


def box_excess_of(points, item: dict) -> np.ndarray:
    """The distance in metres (float64, (n,)) by which each point of points (n, 3) lies outside the item's box
    (site.json's obb {"cx", "cy", "ux", "uy", "a", "b"}, z0 and z1): max(|u| - a, |v| - b, z0 - z, z - z1, 0), with u
    along (ux, uy) and v across it from the obb's centre (data.md section 9); 0 inside."""
    obb = item["obb"]
    p = np.asarray(points, np.float64).reshape(-1, 3)
    dx, dy = p[:, 0] - obb["cx"], p[:, 1] - obb["cy"]
    u, v = dx * obb["ux"] + dy * obb["uy"], -dx * obb["uy"] + dy * obb["ux"]
    return np.maximum.reduce([np.abs(u) - obb["a"], np.abs(v) - obb["b"], item["z0"] - p[:, 2], p[:, 2] - item["z1"],
                              np.zeros(len(p))])


def _box_entry(origin: np.ndarray, dirs: np.ndarray, item: dict) -> np.ndarray:
    """The depth (along the optical axis: dirs, (n, 3), have an optical component of 1, as encode.pixel_directions
    gives them) at which each ray origin + t dirs enters the item's box, 0 when the origin lies inside it, inf when the
    ray misses it (the slab method in the box's u, v and z)."""
    obb = item["obb"]
    du, dv = dirs[:, 0] * obb["ux"] + dirs[:, 1] * obb["uy"], -dirs[:, 0] * obb["uy"] + dirs[:, 1] * obb["ux"]
    ox, oy = origin[0] - obb["cx"], origin[1] - obb["cy"]
    lo, hi = np.zeros(len(dirs)), np.full(len(dirs), np.inf)
    for start, step, low, high in ((ox * obb["ux"] + oy * obb["uy"], du, -obb["a"], obb["a"]),
                                   (-ox * obb["uy"] + oy * obb["ux"], dv, -obb["b"], obb["b"]),
                                   (origin[2], dirs[:, 2], item["z0"], item["z1"])):
        flat = step == 0
        safe = np.where(flat, 1.0, step)
        t1, t2 = (low - start) / safe, (high - start) / safe
        inside = low <= start <= high
        lo = np.maximum(lo, np.where(flat, -np.inf if inside else np.inf, np.minimum(t1, t2)))
        hi = np.minimum(hi, np.where(flat, np.inf if inside else -np.inf, np.maximum(t1, t2)))
    return np.where(lo <= hi, lo, np.inf)


def _box_window(item: dict, pose: dict, shape: tuple) -> tuple:
    """(row slice, column slice) of the pixels of a frame of shape that the item's box can cover: none when all eight
    corners lie behind the camera's plane (no ray enters the box), the whole frame when the near plane cuts the box,
    else the bounds of the corners' projection (camera.project_usd, widened by a pixel)."""
    obb = item["obb"]
    corners = np.array([[obb["cx"] + su * obb["a"] * obb["ux"] - sv * obb["b"] * obb["uy"],
                         obb["cy"] + su * obb["a"] * obb["uy"] + sv * obb["b"] * obb["ux"], z]
                        for su in (-1, 1) for sv in (-1, 1) for z in (item["z0"], item["z1"])])
    matrix = camera.usd_camera_matrix(pose)
    local = np.column_stack([corners, np.ones(8)]) @ np.linalg.inv(matrix)
    if np.all(local[:, 2] > 0):                         # wholly behind the camera: a ray's points have local z <= 0
        return slice(0, 0), slice(0, 0)
    if np.any(local[:, 2] > -camera.NEAR):
        return slice(0, shape[0]), slice(0, shape[1])
    uv = camera.project_usd(matrix, camera.usd_lens(), corners)
    c0, c1 = int(np.floor(uv[:, 0].min())) - 1, int(np.ceil(uv[:, 0].max())) + 1
    r0, r1 = int(np.floor(uv[:, 1].min())) - 1, int(np.ceil(uv[:, 1].max())) + 1

    def bounded(low, high, size):
        start = min(max(low, 0), size)
        return slice(start, max(min(high, size), start))

    return bounded(r0, r1, shape[0]), bounded(c0, c1, shape[1])


def _outside(points: np.ndarray, valid: np.ndarray, edge: np.ndarray, item: dict) -> tuple:
    """(off-edge pixels outside, edge pixels outside, the largest off-edge excess in mm or None) of an item's pixels:
    their points, whether each has a depth (one without counts as outside, with no excess), and whether each lies on a
    label edge of its render."""
    excess = np.full(len(points), np.inf)
    if valid.any():
        excess[valid] = box_excess_of(points[valid], item)
    out = excess > BOX_TOL_M
    finite = valid & ~edge
    largest = float(excess[finite].max()) * 1000 if finite.any() else None
    return int(np.count_nonzero(out & ~edge)), int(np.count_nonzero(out & edge)), largest


def site_frame(ref: dict, got: dict, pose: dict, items: list) -> dict:
    """The box check of a frame pair at pose for items, the site items that the variant shows (site.json's, with "id",
    "group", "kind", "cls", "obb", "z0" and "z1"; an item's pixels are those of its instance value id + 1), decided by
    Isaac Sim's render and reported beside the label comparison: {"items": [{"id", "group", "kind", "cls", "isaac_px",
    "browser_px", "outside" (Isaac pixels off its label edges whose point, the camera's position plus depth_m times
    encode.pixel_directions, lies more than BOX_TOL_M outside the item's box; a pixel without a depth counts too),
    "outside_edge" (such pixels on an edge, which decide nothing), "excess_max_mm" (the largest off-edge excess, None
    without such a pixel), "class_wrong" (pixels whose class is not the item's), "fill_isaac" and "fill_browser" (the
    item's pixels over the pixels whose ray enters its box no farther than the render's surface plus BOX_TOL_M, None
    under MIN_PIXELS such pixels)}] for each item with a pixel in either render or a visible box, "site_outside",
    "site_class_wrong" (sums over the items), "site_unknown" (Isaac's pixels of SITE whose value is no item's),
    "browser_outside" and "browser_excess_max_mm" (the browser's pixels against the same boxes with its depth in
    millimetres, off its own label edges, which decide nothing)}."""
    gs, gi, gd = got["sem"], got["inst"], np.asarray(got["depth_m"], np.float64)
    rs, ri, rd = ref["sem"], ref["inst"], np.asarray(ref["depth"]).astype(np.int64)
    origin = camera.usd_camera_matrix(pose)[3, :3]
    got_edge, ref_edge = boundary_mask(gi, gs), boundary_mask(ri, rs)
    got_surface = np.where(np.isfinite(gd) & (gd > 0), gd, np.inf)
    ref_surface = np.where((rd > 0) & (rd < SAT_MM), rd / 1000.0, np.inf)
    values = {item["id"] + 1: item for item in items}
    known = np.isin(gi, np.array(sorted(values), np.int64)) if values else np.zeros(gi.shape, bool)
    records, browser_outside, browser_largest = [], 0, []
    for value, item in values.items():
        window = _box_window(item, pose, gs.shape)
        rows, cols = np.mgrid[window]
        t = _box_entry(origin, encode.pixel_directions(pose, rows.ravel(), cols.ravel()), item).reshape(rows.shape)
        mine_g, mine_r = gi == value, ri == value
        if not (mine_g.any() or mine_r.any() or np.isfinite(t).any()):
            continue
        fills = []
        for mine, surface in ((mine_g, got_surface), (mine_r, ref_surface)):
            seen = np.isfinite(t) & (t <= surface[window] + BOX_TOL_M)
            n = int(np.count_nonzero(seen))
            fills.append(int(np.count_nonzero(mine[window] & seen)) / n if n >= MIN_PIXELS else None)
        rows_g, cols_g = np.nonzero(mine_g)
        z = gd[rows_g, cols_g]
        valid = np.isfinite(z) & (z > 0)
        points = origin + np.where(valid, z, 0.0)[:, None] * encode.pixel_directions(pose, rows_g, cols_g)
        outside, outside_edge, largest = _outside(points, valid, got_edge[rows_g, cols_g], item)
        rows_r, cols_r = np.nonzero(mine_r)
        z_r = rd[rows_r, cols_r]
        valid_r = (z_r > 0) & (z_r < SAT_MM)
        points_r = (origin + np.where(valid_r, z_r / 1000.0, 0.0)[:, None]
                    * encode.pixel_directions(pose, rows_r, cols_r))
        out_r, _, largest_r = _outside(points_r, valid_r, ref_edge[rows_r, cols_r], item)
        browser_outside += out_r
        if largest_r is not None:
            browser_largest.append(largest_r)
        records.append({"id": item["id"], "group": item["group"], "kind": item["kind"], "cls": item["cls"],
                        "isaac_px": len(rows_g), "browser_px": len(rows_r), "outside": outside,
                        "outside_edge": outside_edge, "excess_max_mm": largest,
                        "class_wrong": int(np.count_nonzero(gs[rows_g, cols_g] != _SITE_CLASS[item["cls"]])),
                        "fill_isaac": fills[0], "fill_browser": fills[1]})
    return {"items": records, "site_outside": sum(r["outside"] for r in records),
            "site_class_wrong": sum(r["class_wrong"] for r in records),
            "site_unknown": int(np.count_nonzero(_SITE[gs] & ~known)), "browser_outside": browser_outside,
            "browser_excess_max_mm": max(browser_largest) if browser_largest else None}


def site_box_fails(stats: dict) -> bool:
    """True when a frame fails the box check: site_outside + site_class_wrong + site_unknown above 0. ValueError naming
    a count that the statistics lack or that is not a whole number."""
    for name in SITE_COUNTS:
        if not isinstance(stats.get(name), int) or isinstance(stats.get(name), bool):
            raise ValueError(f"the frame's statistics hold no {name} (a whole number), which the box check needs")
    return sum(stats[name] for name in SITE_COUNTS) > 0


def _spread(values: list) -> dict:
    """{"median", "smallest", "largest", "pairs"} of values (None for the three without a value)."""
    if not values:
        return {"median": None, "smallest": None, "largest": None, "pairs": 0}
    return {"median": float(np.median(values)), "smallest": float(min(values)), "largest": float(max(values)),
            "pairs": len(values)}


def site_summary(entries: list) -> dict:
    """report.json's "site" from the box check's item records of all frames, entries [(key, record)]: {"kinds": {kind:
    {"items" (item-frame pairs with an Isaac Sim pixel), "items_outside" (with a pixel outside), "excess_max_mm",
    "edge_outside" (edge pixels outside) and "edge_share" (of the kind's Isaac Sim pixels, None without one),
    "presence" ({"browser", "isaac", "both": [pairs with at least 1 pixel, with at least MIN_PIXELS]}), "fill_browser"
    and "fill_isaac" (_spread over the pairs with a fill)}}, "outside": [{"key", "id", "kind", "outside",
    "excess_max_mm"}] for each item outside its box}. Presence and fill decide no pass."""
    kinds = {}
    for _, rec in entries:
        kinds.setdefault(rec["kind"], []).append(rec)
    summary = {}
    for kind, recs in kinds.items():
        pixels = sum(r["isaac_px"] for r in recs)
        edge = sum(r["outside_edge"] for r in recs)
        excesses = [r["excess_max_mm"] for r in recs if r["excess_max_mm"] is not None]

        def present(n):
            return [sum(1 for r in recs if r[n] >= 1), sum(1 for r in recs if r[n] >= MIN_PIXELS)]

        both = [sum(1 for r in recs if min(r["isaac_px"], r["browser_px"]) >= floor) for floor in (1, MIN_PIXELS)]
        summary[kind] = {"items": sum(1 for r in recs if r["isaac_px"]), "items_outside": sum(1 for r in recs
                                                                                              if r["outside"]),
                         "excess_max_mm": max(excesses) if excesses else None, "edge_outside": edge,
                         "edge_share": edge / pixels if pixels else None,
                         "presence": {"browser": present("browser_px"), "isaac": present("isaac_px"), "both": both},
                         "fill_browser": _spread([r["fill_browser"] for r in recs if r["fill_browser"] is not None]),
                         "fill_isaac": _spread([r["fill_isaac"] for r in recs if r["fill_isaac"] is not None])}
    outside = [{"key": key, "id": rec["id"], "kind": rec["kind"], "outside": rec["outside"],
                "excess_max_mm": rec["excess_max_mm"]} for key, rec in entries if rec["outside"]]
    return {"kinds": summary, "outside": outside}


def _site_items(draw: dict) -> list:
    """The site items that the draw's variant shows (encode.load_draw's draw): the items of the site.json that its
    inset manifest names in its site entry, read once and checked against the sha256 given there, whose group and kind
    are on in site.json's groups; [] for a stage without a site entry (M2's). ValueError naming the draw when the file's
    sha256 differs or it holds no items list."""
    entry = draw["inset"]["content"].get("site")
    if entry is None:
        return []
    path = entry.get("manifest") if isinstance(entry, dict) else None
    if not isinstance(path, str):
        raise ValueError(f"{draw['draw']}: the inset manifest's site entry names no site.json")
    data = paths.read_bytes(path)
    if paths.sha256(data) != entry.get("manifest_sha256"):
        raise ValueError(f"{draw['draw']}: the sha256 of {paths.shown(path)} is not the one that its inset manifest "
                         "names; the site.json changed after the stage was drawn")
    site = paths.decode_json(data, paths.shown(path))
    if not (isinstance(site, dict) and isinstance(site.get("items"), list)):
        raise ValueError(f"{draw['draw']}: {paths.shown(path)} holds no list of items")
    groups = site.get("groups") if isinstance(site.get("groups"), dict) else {}

    def shown(item):
        group = groups.get(item.get("group"))
        kind = group.get("kinds", {}).get(item.get("kind")) if isinstance(group, dict) else None
        return bool(group and group.get("on") and isinstance(kind, dict) and kind.get("on"))

    return [item for item in site["items"] if item.get("cls") in _SITE_CLASS and shown(item)]


def _depth_valid(rd: np.ndarray, gd: np.ndarray) -> np.ndarray:
    """True where both depths (mm, int64) lie above 0 and below SAT_MM: the pixels that the depth statistics and the
    depth panel use."""
    return (rd > 0) & (rd < SAT_MM) & (gd > 0) & (gd < SAT_MM)


def _depth_stats(ref_depth: np.ndarray, got_depth: np.ndarray, mask: np.ndarray) -> dict:
    """The depth statistics of |ref mm - got mm| on the pixels of mask where _depth_valid holds."""
    rd, gd = ref_depth.astype(np.int64), got_depth.astype(np.int64)
    q = mask & _depth_valid(rd, gd)
    a = np.abs(rd[q] - gd[q])
    if a.size == 0:
        return {"depth_pixels": 0, "depth_median_mm": None, "depth_p99_mm": None, "depth_max_mm": None,
                "depth_within_3mm": 0.0}
    return {"depth_pixels": int(a.size), "depth_median_mm": float(np.median(a)),
            "depth_p99_mm": float(np.percentile(a, 99)), "depth_max_mm": int(a.max()),
            "depth_within_3mm": int(np.count_nonzero(a <= WITHIN_MM)) / int(a.size)}


def _per_class(rs: np.ndarray, kept: np.ndarray, same_sem: np.ndarray, same_inst: np.ndarray) -> dict:
    """{class name: {"kept", "sem_equal", "inst_equal"}} for each browser class of KEEP."""
    total, sem_eq, inst_eq = (np.bincount(rs[m], minlength=256) for m in (kept, same_sem, same_inst))
    return {class_name(c): {"kept": int(total[c]), "sem_equal": int(sem_eq[c]), "inst_equal": int(inst_eq[c])}
            for c in KEEP}


def _top_pairs(rs: np.ndarray, gs: np.ndarray, mask: np.ndarray, n: int = 5) -> list:
    """The n most common [ref class, got class, count] on mask, by count and then by the class codes."""
    if not mask.any():
        return []
    pair = rs[mask].astype(np.int64) * 256 + gs[mask]
    values, counts = np.unique(pair, return_counts=True)
    order = np.lexsort((values, -counts))[:n]
    return [[class_name(values[i] // 256), class_name(values[i] % 256), int(counts[i])] for i in order]


def alignment_limit(width: int) -> float:
    """The alignment limit in px of a frame of width px: LIMITS["alignment"] x width / ALIGN_WIDTH, for the report's
    text only (fails_on tests the count in integers and never rounds)."""
    return LIMITS["alignment"] * width / ALIGN_WIDTH


def fails_on(stats: dict) -> list[str]:
    """The names of the LIMITS that a frame's statistics break, in this order: other above 0.1 % of kept, cross_tier
    above 0.05 % of kept, depth_within_3mm below 99 %, and (M3) alignment above LIMITS["alignment"] px at a width of
    ALIGN_WIDTH px, in proportion to the frame's width: alignment x ALIGN_WIDTH > LIMITS["alignment"] x width, in
    integers. ValueError naming "width" when the statistics lack it."""
    if not isinstance(stats.get("width"), int) or isinstance(stats.get("width"), bool):
        raise ValueError(f"the frame's statistics hold no width (an int), which the alignment limit needs: "
                         f"{stats.get('width')!r}")
    broken = []
    if stats["other"] / stats["kept"] > LIMITS["other"]:
        broken.append("other")
    if stats["cross_tier"] / stats["kept"] > LIMITS["cross_tier"]:
        broken.append("cross_tier")
    if not stats["depth_within_3mm"] >= LIMITS["depth_within_3mm"]:
        broken.append("depth_within_3mm")
    if stats["alignment"] * ALIGN_WIDTH > LIMITS["alignment"] * stats["width"]:
        broken.append("alignment")
    return broken


def frame_passes(stats: dict) -> bool:
    """True when the frame breaks none of the LIMITS."""
    return not fails_on(stats)


def _channels(values) -> list:
    """Three channel values as a list of floats."""
    return [float(value) for value in values]


def rgb_stats(ref: dict, got: dict) -> dict:
    """The colour statistics of a frame pair (the module docstring), from the browser's rgb and Isaac Sim's (BGR, as
    cv2 decodes rgb.jpg and rgb.png), each per channel as [red, green, blue] in 8-bit levels: over the colour pixels,
    "pixels", "mean_abs" and "median_abs" (the mean and the median of the absolute difference), "within_share" (the
    share whose three channels differ by at most WITHIN_LEVELS) and "per_class" ({class name: {"pixels", "browser",
    "isaac": the mean colour of the class's colour pixels in each render}} for each class of RGB_CLASSES); and "sky"
    ({"pixels", "mean_abs"}) over the interior sky. A statistic over an empty set is None, with its pixel count 0.
    ValueError when the images' shapes do not fit."""
    rs, gs = np.asarray(ref["sem"]), np.asarray(got["sem"])
    images = {"browser": np.asarray(ref["rgb"])[..., ::-1].astype(np.int16),
              "isaac": np.asarray(got["rgb"])[..., ::-1].astype(np.int16)}
    if not (rs.ndim == 2 and gs.shape == rs.shape and all(a.shape == rs.shape + (3,) for a in images.values())):
        raise ValueError(f"the colour statistics need two sem images of one shape (H, W) and two rgb images of shape "
                         f"(H, W, 3); their shapes are {rs.shape}, {gs.shape}, {images['browser'].shape} and "
                         f"{images['isaac'].shape}")
    interior = (rs == gs) & ~boundary_mask(ref["inst"], rs, EDGE_PX) & ~boundary_mask(got["inst"], gs, EDGE_PX)
    colour, sky = interior & _COLOURED[rs], interior & (rs == labels.SKY)
    values = {name: image[colour] for name, image in images.items()}            # (n, 3) per render
    diff = np.abs(values["browser"] - values["isaac"])
    n = len(diff)
    codes = rs[colour]
    count = np.bincount(codes, minlength=len(RGB_CLASSES))
    sums = {name: np.stack([np.bincount(codes, weights=v[:, k], minlength=len(RGB_CLASSES)) for k in range(3)], axis=1)
            for name, v in values.items()}
    sky_diff = np.abs(images["browser"][sky] - images["isaac"][sky])
    return {"pixels": n, "mean_abs": _channels(diff.mean(axis=0)) if n else None,
            "median_abs": _channels(np.median(diff, axis=0)) if n else None,
            "within_share": int(np.count_nonzero((diff <= WITHIN_LEVELS).all(axis=1))) / n if n else None,
            "per_class": {class_name(c): {"pixels": int(count[c]),
                                          **{name: _channels(sums[name][c] / count[c]) if count[c] else None
                                             for name in images}} for c in RGB_CLASSES},
            "sky": {"pixels": len(sky_diff), "mean_abs": _channels(sky_diff.mean(axis=0)) if len(sky_diff) else None}}


def _pooled(entries: list, field: str):
    """The mean of field (a list of channels or a number) over the pixels of entries (dicts with "pixels" and field),
    each entry's value weighted by its pixels; None when the entries hold no pixel."""
    found = [(entry[field], entry["pixels"]) for entry in entries if entry["pixels"]]
    if not found:
        return None
    total = sum(pixels for _, pixels in found)
    if isinstance(found[0][0], list):
        return [sum(value[k] * pixels for value, pixels in found) / total for k in range(3)]
    return sum(value * pixels for value, pixels in found) / total


def rgb_total(frames: list) -> dict:
    """The colour statistics over all frames, from each frame's "rgb" (rgb_stats'), each mean the frames' means
    weighted by their pixels (None over no pixel): {"pixels", "mean_abs", "within_share", "per_class" ({class name:
    {"pixels", "browser", "isaac"}}), "sky" ({"pixels", "mean_abs"})}. The frames' medians do not combine and are
    left out."""
    found = [frame["rgb"] for frame in frames]
    classes = {class_name(c): [entry["per_class"][class_name(c)] for entry in found] for c in RGB_CLASSES}
    skies = [entry["sky"] for entry in found]
    return {"pixels": sum(entry["pixels"] for entry in found), "mean_abs": _pooled(found, "mean_abs"),
            "within_share": _pooled(found, "within_share"),
            "per_class": {name: {"pixels": sum(entry["pixels"] for entry in entries),
                                 "browser": _pooled(entries, "browser"), "isaac": _pooled(entries, "isaac")}
                          for name, entries in classes.items()},
            "sky": {"pixels": sum(entry["pixels"] for entry in skies), "mean_abs": _pooled(skies, "mean_abs")}}


def hdr_sky_lit(got: dict) -> int:
    """The number of interior sky pixels of Isaac Sim's own labels whose kept HDR exceeds SKY_LIT in red, green or
    blue (got: load_isaac's, its "hdr" the raw hdr.npy read as float32): the pixels where got's sem is labels.SKY,
    outside boundary_mask of got's inst and sem with the width EDGE_PX. A kept HDR that shows the labels' view is
    black there, up to the path tracer's floor; alpha is not read. No limit applies to the count."""
    sem = np.asarray(got["sem"])
    sky = (sem == labels.SKY) & ~boundary_mask(got["inst"], sem, EDGE_PX)
    lit = (np.asarray(got["hdr"])[..., :3].astype(np.float32) > SKY_LIT).any(axis=-1)
    return int(np.count_nonzero(sky & lit))


def _check_images(images: dict, where: str) -> None:
    """ValueError naming where unless each image has its _KINDS dtype and axes (rgb with 3 channels, hdr with 4) and
    all have one height and width."""
    problems = []
    for name, a in images.items():
        dtype, ndim = _KINDS[name]
        if a.dtype != dtype or a.ndim != ndim or (name in _CHANNELS and a.shape[2] != _CHANNELS[name]):
            problems.append(f"{name} is {a.dtype} of shape {a.shape}")
    if len({a.shape[:2] for a in images.values()}) > 1:
        problems.append("the images differ in height or width")
    if problems:
        raise ValueError(f"{where}: " + "; ".join(problems))


def load_reference(rec: dict) -> dict:
    """The browser's images of a frames.json record: {"sem", "inst", "depth", "rgb"} (rgb in BGR, as cv2 decodes
    rgb.jpg). All four paths pass paths.check_allowed first; then each file is read with paths.read_bytes, its sha256
    compared with the record's (ValueError naming the file on a mismatch) and decoded with cv2. ValueError unless sem
    is 2-D uint8, inst and depth 2-D uint16, rgb uint8 with 3 channels and all four of one height and width."""
    files = rec["files"]
    for name in REF_FILES:
        paths.check_allowed(files[name][0])
    images = {}
    for name in REF_FILES:
        path, sha = files[name]
        data = paths.read_bytes(path)
        if paths.sha256(data) != sha:
            raise ValueError(f"{paths.shown(path)}: its sha256 differs from the frame record's")
        images[name.split(".")[0]] = encode.decode_png(data, paths.shown(path))
    _check_images(images, f"the browser's frame {rec.get('key')}")
    return images


def _enc_record(folder: str, raw_dir: str, draw: dict) -> tuple[dict, dict, dict, dict]:
    """(enc.json, meta.json, flat.json, {raw file name: bytes} of encode.RAW_FILES) of Isaac's encoded frame folder
    (passed through paths.check_allowed) and of its raw render folder raw_dir, read through paths, once they show where
    the frame comes from, so that every raw byte returned has the sha256 that enc.json names: ValueError naming
    the key (the folder's name) when enc.json is not a JSON object, when its "key" is not the folder's name, its
    "draw" not draw's, its "code" not today's code hashes of encode.CODE_FILES, or its "manifests" not the sha256 of
    draw's base, inset and flat manifests on disk (draw: encode.load_draw's); when a raw file of encode.RAW_FILES is
    missing or its sha256 is not the one in enc.json's "raw" (the frame was encoded from another render); and when
    meta.json or flat.json, decoded from those bytes, is not a JSON object or names another manifest_sha256 than
    enc.json's inset or flat manifest or another usd_sha256 than that manifest's stage."""
    folder = paths.check_allowed(folder)
    key = os.path.basename(folder)
    enc = paths.read_json(os.path.join(folder, "enc.json"))
    if not isinstance(enc, dict):
        raise ValueError(f"{paths.shown(folder)}: enc.json is not a JSON object")
    if enc.get("key") != key:
        raise ValueError(f"{paths.shown(folder)}: enc.json's key {enc.get('key')!r} is not the folder's name; the "
                         "folder holds another frame")
    if enc.get("draw") != draw["draw"]:
        raise ValueError(f"{key}: enc.json's draw {enc.get('draw')!r} is not the frame's draw {draw['draw']}")
    code = paths.code_hashes(*encode.CODE_FILES)
    if enc.get("code") != code:
        raise ValueError(f"{paths.shown(folder)}: enc.json's code {enc.get('code')!r} is not today's {code!r}; the "
                         "frame was encoded by another encode.py")
    manifests = {name: draw[name]["sha256"] for name in ("base", "inset", "flat")}
    if enc.get("manifests") != manifests:
        raise ValueError(f"{key}: enc.json's manifests {enc.get('manifests')!r} are not those on disk {manifests!r}; "
                         "the frame was encoded with other stage or base manifests")
    data = {}
    for name in encode.RAW_FILES:
        path = os.path.join(raw_dir, name)
        try:
            data[name] = paths.read_bytes(path)
        except FileNotFoundError:
            raise ValueError(f"{key}: the raw file {paths.shown(path)} is missing") from None
    recorded = enc.get("raw")
    differ = [name for name in encode.RAW_FILES
              if not isinstance(recorded, dict) or recorded.get(name) != paths.sha256(data[name])]
    if differ:
        raise ValueError(f"{key}: enc.json's sha256 of {', '.join(differ)} is not that of the raw files in "
                         f"{paths.shown(raw_dir)}; the frame was encoded from another render")
    records = []
    for name, flavour in (("meta.json", "inset"), ("flat.json", "flat")):
        record = paths.decode_json(data[name], paths.shown(os.path.join(raw_dir, name)))
        if not isinstance(record, dict):
            raise ValueError(f"{key}: its raw {name} is not a JSON object")
        stage = draw[flavour]["content"].get("usd_sha256")
        if (record.get("manifest_sha256"), record.get("usd_sha256")) != (manifests[flavour], stage):
            raise ValueError(f"{key}: its raw {name} names the manifest sha256 {record.get('manifest_sha256')!r} and "
                             f"the stage usd_sha256 {record.get('usd_sha256')!r}, not those of the {flavour} stage "
                             f"that enc.json names ({manifests[flavour]!r} and {stage!r})")
        records.append(record)
    return enc, records[0], records[1], data


def load_isaac(folder: str, raw_dir: str, draw: dict) -> dict:
    """Isaac Sim's encoded frame in folder and its kept HDR: {"sem", "inst", "depth", "depth_m", "rgb", "hdr"}. Its
    enc.json passes _enc_record first (with the raw render folder raw_dir and the draw's manifests draw,
    encode.load_draw's), before any image is read; then each file of encode.ENCODED_FILES is read with paths.read_bytes
    and its sha256 compared with enc.json's "files" before it is decoded (encode.decode_png, paths.decode_npy),
    ValueError naming the key and the file on a mismatch, and "hdr" is decoded (paths.decode_npy) from the bytes of the
    raw hdr.npy that _enc_record read and found with enc.json's sha256. ValueError unless the images have the browser's
    dtypes, depth_m is 2-D float32, hdr float16 (H, W, 4) and all are of one height and width."""
    folder = paths.check_allowed(folder)
    enc, _, _, raw = _enc_record(folder, raw_dir, draw)
    key, files = os.path.basename(folder), enc.get("files")
    if not (isinstance(files, dict) and sorted(files) == sorted(encode.ENCODED_FILES)):
        raise ValueError(f"{key}: enc.json's files {files!r} do not name the encoded files {encode.ENCODED_FILES}")
    images = {}
    for name in encode.ENCODED_FILES:
        path = os.path.join(folder, name)
        data = paths.read_bytes(path)
        if paths.sha256(data) != files[name]:
            raise ValueError(f"{key}: the sha256 of {paths.shown(path)} is not the one that enc.json gives; the file "
                             "changed after the frame was encoded")
        decode = paths.decode_npy if name.endswith(".npy") else encode.decode_png
        images[name.split(".")[0]] = decode(data, paths.shown(path))
    images["hdr"] = paths.decode_npy(raw["hdr.npy"], paths.shown(os.path.join(raw_dir, "hdr.npy")))
    _check_images(images, f"Isaac Sim's frame {paths.shown(folder)}")
    return images


def _plain(text, what: str) -> str:
    """text when it is a plain name (paths.is_plain), which may name a folder or file; else ValueError."""
    if not paths.is_plain(text):
        raise ValueError(f"{what} {text!r} is not a plain name (letters, digits, '_' and '-')")
    return text


def read_frames_json(path: str) -> tuple[str, dict]:
    """(sha256, content) of the frames.json at path from one read through paths.read_bytes: the sha256 of its bytes
    and the JSON object that the same bytes hold; ValueError naming the file when they hold no JSON object."""
    data = paths.read_bytes(path)
    content = paths.decode_json(data, paths.shown(path))
    if not isinstance(content, dict):
        raise ValueError(f"{paths.shown(path)}: not a JSON object")
    return paths.sha256(data), content


def _look_record(rec: dict, enc: dict, draw: dict) -> None:
    """ValueError naming the key unless enc.json (enc) records as the exposure and the sun of rgb.png the exposure of
    the frames.json record rec and the draw's sun (encode.draw_sun of draw, encode.load_draw's: the scene_draw of the
    draw's inset manifest on disk), and unless its code names as look.py, whose sky, fog and tone curve made rgb.png,
    the look.py that the draw's inset manifest records, whose light the stage holds."""
    key = rec["key"]
    if enc.get("exposure") != rec.get("exposure"):
        raise ValueError(f"{key}: enc.json's exposure {enc.get('exposure')!r} is not the exposure "
                         f"{rec.get('exposure')!r} of its frames.json record")
    sun = encode.draw_sun(draw)
    if enc.get("sun") != sun:
        raise ValueError(f"{key}: enc.json's sun {enc.get('sun')!r} is not the sun {sun!r} of the scene_draw of "
                         f"{paths.shown(draw['inset']['path'])}")
    used, drawn = (code.get("look.py") if isinstance(code, dict) else None
                   for code in (enc.get("code"), draw["inset"]["content"].get("code")))
    if used is None or used != drawn:
        raise ValueError(f"{key}: enc.json's look.py {used!r} is not the look.py {drawn!r} that "
                         f"{paths.shown(draw['inset']['path'])} records; rgb.png and the light of the stage came from "
                         "different look.py code")


def _capture_record(rec: dict, meta: dict) -> tuple[str, float, int, dict]:
    """(settle labels, hdr_repeat max_abs, hdr_repeat outside, the rule {HDR_RULE_FIELDS}) of the raw meta.json meta of
    the frames.json record rec (from _enc_record): how the settle capture's labels compared (SETTLE_LABELS), the
    largest difference of the two compared HDR captures, the number of pixels outside the tolerance between them and
    the rule that render_frames.py applied (M3 Task 18). ValueError naming the key when meta.json records no settle
    whose labels are one of SETTLE_LABELS, or no hdr_repeat whose max_abs is a finite number of at least 0, whose
    outside is a whole number of at least 0 and whose rule's fields are finite numbers of at least 0."""
    key = rec["key"]
    settle, repeat = meta.get("settle"), meta.get("hdr_repeat")
    found = settle.get("labels") if isinstance(settle, dict) else None
    if not (isinstance(found, str) and found in SETTLE_LABELS):
        raise ValueError(f"{key}: its raw meta.json records no settle with the labels "
                         f"{', '.join(map(repr, SETTLE_LABELS[:-1]))} or {SETTLE_LABELS[-1]!r}")
    largest = repeat.get("max_abs") if isinstance(repeat, dict) else None
    if not (isinstance(largest, (int, float)) and not isinstance(largest, bool) and math.isfinite(largest)
            and largest >= 0):
        raise ValueError(f"{key}: its raw meta.json records no hdr_repeat with a max_abs that is a finite number of at "
                         "least 0")
    outside = repeat.get("outside")
    if not (isinstance(outside, int) and not isinstance(outside, bool) and outside >= 0):
        raise ValueError(f"{key}: its raw meta.json records no hdr_repeat with an outside that is a whole number of at "
                         "least 0")
    rule = {name: repeat.get(name) for name in HDR_RULE_FIELDS}
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
               for value in rule.values()):
        raise ValueError(f"{key}: its raw meta.json records no hdr_repeat with the rule of the inset pass "
                         f"({paths.joined(list(HDR_RULE_FIELDS))}, finite numbers of at least 0)")
    return found, largest, outside, rule


def _render_record(rec: dict, meta: dict, flat: dict, frames_sha: str) -> tuple:
    """(render code, Isaac Sim build): meta.json's "code" and "isaac_build" of the raw render of the frames.json record
    rec (meta and flat from _enc_record). The build is read from both passes: meta.json's isaac_build and flat.json's
    versions.isaac_build. ValueError naming the key when meta.json or flat.json records no code (a non-empty object)
    or no build (a non-empty str), when either names another key or draw than the record, when either's
    frames_json_sha256 is not frames_sha, the sha256 of the frames.json read (the pass rendered another frame list),
    when meta.json's pose differs from the record's pose, or when meta.json's and flat.json's code or builds differ
    (the two passes ran different code or in different Isaac Sim builds)."""
    key = rec["key"]
    for name, record in (("meta.json", meta), ("flat.json", flat)):
        if not (isinstance(record.get("code"), dict) and record["code"]):
            raise ValueError(f"{key}: its raw {name} records no code; a raw record must name the code that rendered "
                             "it")
        if (record.get("key"), record.get("draw")) != (key, rec["draw"]):
            raise ValueError(f"{key}: its raw {name} names the key {record.get('key')!r} and the draw "
                             f"{record.get('draw')!r}, not the frame record's {key} and {rec['draw']}")
        if record.get("frames_json_sha256") != frames_sha:
            raise ValueError(f"{key}: its raw {name} names the frames_json_sha256 "
                             f"{record.get('frames_json_sha256')!r}, not {frames_sha!r} of the frames.json read; the "
                             "pass rendered another frame list")
    flat_versions = flat.get("versions")
    builds = (("meta.json", "isaac_build", meta.get("isaac_build")),
              ("flat.json", "versions.isaac_build",
               flat_versions.get("isaac_build") if isinstance(flat_versions, dict) else None))
    for name, field, build in builds:
        if not (isinstance(build, str) and build):
            raise ValueError(f"{key}: its raw {name} records no {field}; a raw record must name the Isaac Sim build "
                             "that rendered it")
    if meta.get("pose") != rec["pose"]:
        raise ValueError(f"{key}: the pose in its raw meta.json is not the pose of its frames.json record")
    if meta["code"] != flat["code"]:
        raise ValueError(f"{key}: the inset pass ran the code {meta['code']} and the flat pass {flat['code']}")
    (_, _, build), (_, _, flat_build) = builds
    if build != flat_build:
        raise ValueError(f"{key}: the inset pass ran in the Isaac Sim build {build!r} and the flat pass in "
                         f"{flat_build!r}")
    return meta["code"], build


def _hosts_of(draw: dict, cache: dict) -> np.ndarray:
    """The hosts of draw's panels (encode.load_draw's draw), made once per (base path, draw): a copy of panel_hosts of
    the elements of its base manifest, with the deck_hosts of its inset manifest ({str(id): role}, the hosts of its
    deck plywood, which may be a split slab's count-0 part that no element of the base names) merged in; a role that
    PANEL_RULES does not hold is left out. Deck hosts differ per draw, and main shares one cache over all draws."""
    key = (draw["base"]["path"], draw["draw"])
    if key not in cache:
        elements = draw["base"]["content"].get("elements")
        hosts = panel_hosts(elements if isinstance(elements, list) else []).copy()
        deck = draw["inset"]["content"].get("deck_hosts")
        for host, role in (deck.items() if isinstance(deck, dict) else ()):
            value = int(host) + 1 if str(host).isdigit() else 0
            if role in PANEL_RULES and 0 < value < len(hosts):
                hosts[value] = _HOST_ROLES.index(role) + 1
        cache[key] = hosts
    return cache[key]


def compare_dataset(frames_json: str, frames_read: tuple | None = None, variant: str = "carryover",
                    explain: bool = False) -> dict:
    """Compare every frame of frames_json with Isaac's encoded folder paths.run_folder("encoded", dataset,
    variant)/<key> and return
    the report; nothing is written. frames_read is (sha256, content) of frames_json from read_frames_json, which main
    passes so that it reads frames.json once; when it is None, frames_json is read here. ValueError when frames.json's
    "scene" is not paths.SCENE_ID; then frame_ref.confirm_base_dataset on the dataset named in frames.json
    (PermissionError for a replay or twin dataset, before any image is read); ValueError naming the key when a key,
    mode or draw is not a plain name or the key's Isaac folder or raw folder paths.run_folder("raw", dataset,
    variant)/<key> is
    missing, which is checked for every key before the first frame is read; the manifests of each draw
    (encode.load_draw: the stage manifests and the base manifest that they name, checked against its sha256), and
    ValueError naming the draw when its inset or flat manifest's scene_draw differs from that of any frames.json record
    of the draw (pipeline-1); then, also for every key before any image is read, _enc_record, _look_record,
    _render_record (with frames.json's sha256) and _capture_record, and ValueError naming the key when its render code
    or Isaac Sim build differs from the first key's; then load_reference, load_isaac, compare_frame (with the panels'
    hosts of the draw, _hosts_of), rgb_stats, hdr_sky_lit and site_frame (with the draw's shown site items,
    _site_items, which are read and checked against their sha256 with the draw's manifests) for each record.

    The report: {"dataset", "scene", "frames_json_sha256", "manifests": {"base": {path: sha256} of the base manifests
    that the draws name, "draws": {draw: {"inset", "flat": the sha256 of its stage manifests}}}, "code"
    (paths.code_hashes of CODE_FILES), "versions" (encode.versions, the tools that compare uses too), "render_code"
    and "isaac_build" (the one render code and Isaac Sim build of the raw records, None without frames), "tie_mm",
    "limits", "alignment_width" (ALIGN_WIDTH, the width at which LIMITS["alignment"] holds), "rgb_rules" (RGB_RULES),
    "frames": [{"key", "mode", the stats of compare_frame with site_frame's site_outside, site_class_wrong,
    site_unknown, browser_outside and browser_excess_max_mm, "rgb" (rgb_stats'), "hdr_sky_lit" (hdr_sky_lit's),
    "passes", "fails_on", "site_box_passes" (not site_box_fails)}], "per_class_total" (per_class summed over the
    frames),
    "rgb_total" (rgb_total of the frames), "hdr_sky_lit_total" (hdr_sky_lit summed over the frames), "captures"
    ({"settle_labels": {each of SETTLE_LABELS: the number of frames whose raw meta.json's settle.labels it is},
    "hdr_repeat_max_abs": the largest hdr_repeat max_abs of the raw meta.json records, "hdr_repeat_max_outside": the
    largest hdr_repeat outside of the raw meta.json records, "hdr_rule": the rule of HDR_RULE_FIELDS that every record
    holds (M3 Task 18; ValueError naming the key of a record that holds another rule than the first one), each None
    without frames}), "passed", "total",
    "site_box" ({"frames", "passed": the frames that passed the box check}) and "site" (site_summary of the items of
    every frame), "variant" and "explain"}. hdr_sky_lit, the capture records and the box check decide no pass.

    With explain (M4 Task 15, exceptions.py), each failing frame also gets "explanation" (_explanation: the reason, the
    hidden-surface pixels set aside, its categories counted again without them and whether it then passes every limit)
    and "explained"; the report adds "explained", the number of such frames. A passing frame is not touched, and an
    explained exception still counts as failing."""
    code = paths.code_hashes(*CODE_FILES)
    frames_sha, content = read_frames_json(frames_json) if frames_read is None else frames_read
    if content.get("scene") != paths.SCENE_ID:
        raise ValueError(f"{paths.shown(frames_json)}: scene {content.get('scene')!r} is not the base scene "
                         f"{paths.SCENE_ID!r}")
    dataset = _plain(content.get("dataset"), "dataset")
    frame_ref.confirm_base_dataset(os.path.join(paths.DATASETS_DIR, dataset))
    records = content["frames"]
    encoded_root = paths.run_folder("encoded", dataset, variant)
    raw_root = paths.run_folder("raw", dataset, variant)
    for rec in records:
        for field in ("key", "mode", "draw"):
            _plain(rec.get(field), field)
        for what, root in (("Isaac Sim's folder", encoded_root), ("the raw folder", raw_root)):
            folder = os.path.join(root, rec["key"])
            if not os.path.isdir(paths.check_allowed(folder)):
                raise ValueError(f"{rec['key']}: {what} {paths.shown(folder)} is missing")
    draws: dict[str, dict] = {}
    site_items: dict[str, list] = {}
    for rec in records:
        if rec["draw"] not in draws:
            draws[rec["draw"]] = encode.load_draw(dataset, rec["draw"], variant)
            site_items[rec["draw"]] = _site_items(draws[rec["draw"]])
        for flavour in encode.FLAVOURS:                 # pipeline-1: the stages drawn for this record's scene draw
            drawn = draws[rec["draw"]][flavour]["content"].get("scene_draw")
            if drawn != rec.get("scene_draw"):
                raise ValueError(f"{rec['draw']}: the {flavour} manifest's scene_draw {drawn!r} is not the scene_draw "
                                 f"{rec.get('scene_draw')!r} of its frames.json record {rec['key']}; the stage was "
                                 "drawn for another scene draw")
    render = first = None
    captured = []
    for rec in records:
        key = rec["key"]
        enc, meta, flat, _ = _enc_record(os.path.join(encoded_root, key), os.path.join(raw_root, key),
                                         draws[rec["draw"]])
        _look_record(rec, enc, draws[rec["draw"]])
        this = _render_record(rec, meta, flat, frames_sha)
        if render is None:
            render, first = this, key
        elif this != render:
            raise ValueError(f"{key}: rendered with the code {this[0]} in the Isaac Sim build {this[1]!r}, while "
                             f"{first} was rendered with {render[0]} in {render[1]!r}")
        captured.append(_capture_record(rec, meta))
        if captured[-1][3] != captured[0][3]:
            raise ValueError(f"{key}: its raw meta.json records the HDR rule {captured[-1][3]}, not that of "
                             f"{records[0]['key']} ({captured[0][3]})")
    frames, hosts, site_entries, meshes = [], {}, [], {}
    for rec in records:
        key, draw = rec["key"], draws[rec["draw"]]
        ref = load_reference(rec)
        got = load_isaac(os.path.join(encoded_root, key), os.path.join(raw_root, key), draw)
        try:
            stats = compare_frame(ref, got, hosts=_hosts_of(draw, hosts))
            colour = rgb_stats(ref, got)
            sky_lit = hdr_sky_lit(got)
            site = site_frame(ref, got, rec["pose"], site_items[rec["draw"]])
        except ValueError as e:
            raise ValueError(f"{key}: {e}") from e
        stats.update({name: site[name] for name in SITE_COUNTS + ("browser_outside", "browser_excess_max_mm")})
        site_entries += [(key, item) for item in site["items"]]
        broken = fails_on(stats)
        frames.append({"key": key, "mode": rec["mode"], **stats, "rgb": colour, "hdr_sky_lit": sky_lit,
                       "passes": not broken, "fails_on": broken, "site_box_passes": not site_box_fails(stats)})
        if explain and broken:                       # a passing frame is not touched
            frames[-1]["explanation"] = _explanation(rec, ref, got, _hosts_of(draw, hosts), meshes)
            frames[-1]["explained"] = frames[-1]["explanation"]["explained"]
    per_class_total = {}
    for frame in frames:
        for name, counts in frame["per_class"].items():
            total = per_class_total.setdefault(name, dict.fromkeys(counts, 0))
            for k, v in counts.items():
                total[k] += v
    manifests = {"base": {draw["base"]["path"]: draw["base"]["sha256"] for draw in draws.values()},
                 "draws": {name: {flavour: draw[flavour]["sha256"] for flavour in encode.FLAVOURS}
                           for name, draw in draws.items()}}
    captures = {"settle_labels": {name: sum(labels_found == name for labels_found, _, _, _ in captured)
                                  for name in SETTLE_LABELS},
                "hdr_repeat_max_abs": max((largest for _, largest, _, _ in captured), default=None),
                "hdr_repeat_max_outside": max((outside for _, _, outside, _ in captured), default=None),
                "hdr_rule": captured[0][3] if captured else None}
    return {"dataset": dataset, "scene": content["scene"], "frames_json_sha256": frames_sha, "manifests": manifests,
            "code": code, "versions": encode.versions(), "render_code": render[0] if render else None,
            "isaac_build": render[1] if render else None, "tie_mm": TIE_MM, "limits": dict(LIMITS),
            "alignment_width": ALIGN_WIDTH, "rgb_rules": dict(RGB_RULES), "frames": frames,
            "per_class_total": per_class_total,
            "rgb_total": rgb_total(frames), "hdr_sky_lit_total": sum(f["hdr_sky_lit"] for f in frames),
            "captures": captures, "passed": sum(f["passes"] for f in frames), "total": len(frames),
            "site_box": {"frames": len(frames), "passed": sum(f["site_box_passes"] for f in frames)},
            "site": site_summary(site_entries), "variant": variant, "explain": bool(explain),
            **({"explained": sum(f.get("explained", False) for f in frames)} if explain else {})}


def _explanation(rec: dict, ref: dict, got: dict, hosts, meshes: dict) -> dict:
    """The explained-exception rule of a failing frame (exceptions.py, M4 Task 15): its hidden-surface pixels from the
    scene geometry of its scene draw (one raycast.SceneMeshes per scene draw, kept in meshes) and the frame judged
    again without them; {"reason", "explained", "set_aside", "categories_after", "passes_after"}."""
    import exceptions as rule
    import raycast
    details = rule.frame_details(ref, got, hosts)
    key = json.dumps(rec["scene_draw"], sort_keys=True)
    if key not in meshes:
        meshes[key] = raycast.SceneMeshes(os.path.join(paths.SCENES_DIR, paths.SCENE_ID), rec["scene_draw"])
    hidden = rule.hidden_pixels(rec["pose"], ref["sem"], ref["inst"], rule.failing_mask(details), meshes[key])
    return {"reason": rule.REASON, **rule.explain(details, hidden)}


def _leaves(value, prefix: str = "") -> dict:
    """The fields of a frame record as {dotted path: value}: dicts are opened (a nested empty dict is a value), lists
    and every other value are leaves."""
    if isinstance(value, dict) and (value or not prefix):
        out = {}
        for key, item in value.items():
            out.update(_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def read_report(path: str, what: str) -> tuple[str, str, dict]:
    """(path as paths.shown gives it, the sha256 of its bytes, its content) of a report.json, read once through
    paths.read_bytes; ValueError naming what when the file is missing, and naming the file when it holds no JSON
    object with a list "frames"."""
    try:
        data = paths.read_bytes(path)
    except FileNotFoundError:
        raise ValueError(f"no {what}: {paths.shown(path)}") from None
    content = paths.decode_json(data, paths.shown(path))
    if not (isinstance(content, dict) and isinstance(content.get("frames"), list)):
        raise ValueError(f"{paths.shown(path)}: not a report.json with a list of frames")
    return paths.shown(path), paths.sha256(data), content


def _draw_records(records: list, draws: str) -> list:
    """The records of the draws named in draws (comma separated), in frames.json's order; ValueError naming a draw
    that no record holds, or an empty name."""
    names = draws.split(",")
    known = {rec.get("draw") for rec in records}
    unknown = [repr(name) for name in names if name not in known]
    if unknown:
        raise ValueError(f"--draws names {paths.joined(unknown)}, which frames.json holds as no record's draw")
    return [rec for rec in records if rec.get("draw") in names]


def _frames_by_key(report: dict) -> dict:
    return {frame["key"]: frame for frame in report["frames"] if isinstance(frame, dict) and "key" in frame}


def regression(frames: list, m2: tuple) -> dict:
    """The regression against M2 (M3): over the keys of M2's report (m2: read_report's) whose M2 frame has clutter 0 and
    whose frame here (among frames) has site_isaac 0, the frames clean of site content in both renders, every field of
    LABEL_FIELDS and DEPTH_FIELDS that M2's frame holds, nested fields included (_leaves), compared with the same field
    here. {"report", "sha256" (M2's report), "frames": [{"key", "fields" (the fields compared), "differences":
    [{"field", "m2", "m3"}, with "m3" None and "missing" True for a field that this report lacks]}] in M2's order,
    "equal" (the compared frames with no difference), "total" (the compared frames), "excluded" (M2's other keys in its
    order: site content in either render, or no frame here)}."""
    shown, digest, content = m2
    here = {frame["key"]: frame for frame in frames}
    compared = LABEL_FIELDS + DEPTH_FIELDS
    rows, excluded = [], []
    for key, old_frame in _frames_by_key(content).items():
        mine_frame = here.get(key)
        if mine_frame is None or old_frame.get("clutter") != 0 or mine_frame.get("site_isaac") != 0:
            excluded.append(key)
            continue
        old = _leaves({name: value for name, value in old_frame.items() if name in compared})
        mine = _leaves({name: value for name, value in mine_frame.items() if name in compared})
        differences = []
        for field, value in old.items():
            if field not in mine:
                differences.append({"field": field, "m2": value, "m3": None, "missing": True})
            elif mine[field] != value:
                differences.append({"field": field, "m2": value, "m3": mine[field]})
        rows.append({"key": key, "fields": len(old), "differences": differences})
    return {"report": shown, "sha256": digest, "frames": rows, "equal": sum(not row["differences"] for row in rows),
            "total": len(rows), "excluded": excluded}


def against(frames: list, other: tuple) -> dict:
    """This report's frames against an earlier report (other: read_report's): for every key that both hold, every
    label and depth field of this report's frame (LABEL_FIELDS and DEPTH_FIELDS, nested fields included), and M3's
    SITE_FIELDS and width where the earlier frame holds them, compared with the same field of the earlier frame.
    {"report", "sha256" (the earlier report), "keys" (the keys of both), "equal" (those of them without a difference),
    "only_here" and "only_there" (the keys of one report only, each in its report's order), "differences": [{"key",
    "field", "here", "there"}, with "there" None and "missing" True for a field that the earlier frame lacks]}."""
    shown, digest, content = other
    theirs = _frames_by_key(content)
    here_keys = [frame["key"] for frame in frames]
    differences, keys, equal = [], 0, 0
    for frame in frames:
        if frame["key"] not in theirs:
            continue
        keys += 1
        compared = LABEL_FIELDS + DEPTH_FIELDS + tuple(name for name in SITE_FIELDS + ("width",)
                                                       if name in theirs[frame["key"]])
        mine = _leaves({name: value for name, value in frame.items() if name in compared})
        there = _leaves({name: value for name, value in theirs[frame["key"]].items() if name in compared})
        found = []
        for field, value in mine.items():
            if field not in there:
                found.append({"key": frame["key"], "field": field, "here": value, "there": None, "missing": True})
            elif there[field] != value:
                found.append({"key": frame["key"], "field": field, "here": value, "there": there[field]})
        equal += not found
        differences += found
    return {"report": shown, "sha256": digest, "keys": keys, "equal": equal,
            "only_here": [key for key in here_keys if key not in theirs],
            "only_there": [key for key in theirs if key not in here_keys], "differences": differences}


def _sheet_plan(frames: list[dict]) -> list[tuple[str, str]]:
    """(key, file name) of each sheet: per mode, in the order of the modes' first frames, the first frame
    (<mode>_first_<key>.jpg) and the frame with the largest other share (<mode>_most_other_<key>.jpg), or, when every
    frame of the mode has other 0, the largest share of bad pixels that are not boundary; then every failing frame
    (<key>_fail.jpg). Ties go to the first frame in frames.json order."""
    plan = []
    for mode in dict.fromkeys(f["mode"] for f in frames):
        group = [f for f in frames if f["mode"] == mode]
        plan.append((group[0]["key"], f"{mode}_first_{group[0]['key']}.jpg"))
        if any(f["other"] for f in group):
            worst = max(group, key=lambda f: f["other"] / f["kept"])
        else:
            worst = max(group, key=lambda f: (f["tie"] + f["offset"] + f["far"] + f["other"]) / f["kept"])
        plan.append((worst["key"], f"{mode}_most_other_{worst['key']}.jpg"))
    plan += [(f["key"], f"{f['key']}_fail.jpg") for f in frames if not f["passes"]]
    return plan


def _worst_blocks(codes: np.ndarray) -> np.ndarray:
    """The most severe category code (SEVERITY) of each 2 x 2 block."""
    h, w = codes.shape[0] // 2, codes.shape[1] // 2
    rank = _RANK[codes[:2 * h, :2 * w]].reshape(h, 2, w, 2).max(axis=(1, 3))
    return _CODE_OF_RANK[rank]


def _depth_colour(t):
    """BGR of t in [-1, 1]: white at 0, blue towards -1 (Isaac Sim's surface farther), red towards +1 (nearer)."""
    t = np.asarray(t, np.float64)
    fade = np.round(255 * (1 - np.abs(t))).astype(np.uint8)
    return np.stack([np.where(t < 0, 255, fade), fade, np.where(t > 0, 255, fade)], axis=-1).astype(np.uint8)


def _depth_panel(ref_depth: np.ndarray, got_depth: np.ndarray) -> np.ndarray:
    """The half-size depth difference panel: ref mm - got mm where _depth_valid holds, each 2 x 2 block keeping its
    difference of largest size, coloured by _depth_colour clipped at +-DEPTH_CLIP_MM; GREY in a block without such a
    pixel."""
    rd, gd = ref_depth.astype(np.int64), got_depth.astype(np.int64)
    h, w = rd.shape[0] // 2, rd.shape[1] // 2
    valid = _depth_valid(rd, gd)
    diff = np.where(valid, rd - gd, 0)
    size = np.where(valid, np.abs(rd - gd), -1)

    def blocks(a):
        return a[:2 * h, :2 * w].reshape(h, 2, w, 2).transpose(0, 2, 1, 3).reshape(h, w, 4)

    pick = blocks(size).argmax(axis=2)[..., None]
    d = np.take_along_axis(blocks(diff), pick, axis=2)[..., 0]
    has = np.take_along_axis(blocks(size), pick, axis=2)[..., 0] >= 0
    panel = _depth_colour(np.clip(d / DEPTH_CLIP_MM, -1.0, 1.0))
    panel[~has] = GREY
    return panel


def _text(img: np.ndarray, text: str, x: int, y: int) -> None:
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def _caption(img: np.ndarray, lines: list[str], legend: list[tuple] = ()) -> None:
    """Draw lines at the top left of a panel and the legend entries (BGR, text) upwards from its bottom left."""
    for i, line in enumerate(lines):
        _text(img, line, 10, 24 + 24 * i)
    bottom = img.shape[0] - 12
    for i, (bgr, text) in enumerate(reversed(legend)):
        y = bottom - 22 * i
        cv2.rectangle(img, (9, y - 15), (26, y + 2), (0, 0, 0), -1)            # a black and a white ring, so that
        cv2.rectangle(img, (10, y - 14), (25, y + 1), (255, 255, 255), -1)     # a swatch shows on any panel
        cv2.rectangle(img, (11, y - 13), (24, y), tuple(int(c) for c in bgr), -1)
        _text(img, text, 32, y)


def _class_legend(sem: np.ndarray) -> list[tuple]:
    return [(_CLASS_LUT[code], class_name(code)) for code in np.unique(sem).tolist()]


def make_sheet(rec: dict, ref: dict, got: dict, stats: dict, out_path: str, hosts=None) -> None:
    """Write the frame's sheet to the new file out_path, a JPEG of quality 90: 3 rows by 2 columns of half-size panels
    (960 x 540 each for the browser's 1920 x 1080 frames). Row 1 holds the browser's rgb and Isaac Sim's rgb
    (cv2.INTER_AREA), row 2 their classes in the browser's colours, sky black (cv2.INTER_NEAREST), row 3 the
    disagreement map (the most severe category of each 2 x 2 block, CATEGORY_COLOURS, with panel_hosts' lookup hosts)
    and the depth difference (_depth_panel). On panels at least CAPTION_MIN_WIDTH wide the captions name the frame, its
    mode and whether it passed (from stats), the panels, and the classes and categories of the legends.
    FileExistsError when out_path exists."""
    codes = categories(ref, got, hosts=hosts)
    h, w = codes.shape[0] // 2, codes.shape[1] // 2
    crop = np.s_[:2 * h, :2 * w]

    def rgb_panel(a):
        return cv2.resize(np.ascontiguousarray(a[crop]), (w, h), interpolation=cv2.INTER_AREA)

    def class_panel(sem):
        return _CLASS_LUT[cv2.resize(np.ascontiguousarray(sem[crop]), (w, h), interpolation=cv2.INTER_NEAREST)]

    panels = [rgb_panel(ref["rgb"]), rgb_panel(got["rgb"]), class_panel(ref["sem"]), class_panel(got["sem"]),
              _CATEGORY_LUT[_worst_blocks(codes)], _depth_panel(ref["depth"], got["depth"])]
    if w >= CAPTION_MIN_WIDTH:
        broken = fails_on(stats)
        verdict = "passed" if not broken else "failed on " + " and ".join(LIMIT_WORDS[b] for b in broken)
        _caption(panels[0], [f"{rec['key']}, {rec['mode']}, {verdict}", "browser rgb"])
        _caption(panels[1], ["Isaac Sim rgb"])
        _caption(panels[2], ["browser classes"], _class_legend(ref["sem"]))
        _caption(panels[3], ["Isaac Sim classes"], _class_legend(got["sem"]))
        _caption(panels[4], ["disagreement"], list(zip(CATEGORY_COLOURS, CATEGORIES)))
        _caption(panels[5], ["depth, browser minus Isaac Sim"],
                 [(_depth_colour(1.0), f"+{DEPTH_CLIP_MM} mm or more, Isaac Sim nearer"), (_depth_colour(0.0), "0"),
                  (_depth_colour(-1.0), f"-{DEPTH_CLIP_MM} mm or less, Isaac Sim farther"),
                  (GREY, "missing or saturated depth")])
    sheet = np.vstack([np.hstack(panels[i:i + 2]) for i in (0, 2, 4)])
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    paths.write_new(out_path, buf.tobytes())


INTRO = (
    "This report compares Isaac Sim's render of each frame with the browser's render of the same pose, pixel by "
    "pixel on the browser's grid. Before the comparison, compare.py checked for every frame that the record of its "
    "encoded files named the frame itself, its scene draw, the current encoder, the manifests of the draw's two stages "
    "and of the base scene as they are on disk, the frame record's exposure and the sun and look.py code of the draw's "
    "inset stage as those of its colours, and the raw render now on disk, that the records of this raw render named "
    "the same stage manifests, had the pose of the frame record and held the capture records of the inset pass, and "
    "that the raw records of all frames named "
    "one render code and one Isaac Sim build for both render passes. Each encoded file was decoded only once its "
    "sha256 was the one that its record named. Kept pixels are the browser's ground, slab, beam, column, wall, stair, "
    "panel, formwork, rebar, prop, kicker and sky pixels, while the pixels where either render shows material or "
    "worker, the site content, are left out; the browser's are counted in the clutter column and Isaac Sim's in the "
    "site columns, and the site section checks those pixels against their items' boxes beside the label comparison. "
    "A kept pixel disagrees when Isaac Sim gives it another class or "
    "another instance. A boundary pixel disagrees next to an edge of the browser's labels. A tie disagrees where the "
    "two depths lie within {tie:g} mm, and a cross-tier tie pairs pixels of different tie tiers. The panels of a "
    "column or a wall have a tie tier and a polygon offset between the stair's and the beam's, and the deck plywood of "
    "a slab or a beam, the formwork, the rebar, the props and the kickers have the slab's tier and no offset. An "
    "offset pixel shows a nearer Isaac Sim surface that the browser's polygon offset pushed behind the surface the "
    "browser shows. A far pixel lies 65.535 m or more away in both renders. A class error gives the same instance "
    "another class. Other pixels are all remaining disagreements, class errors included. The alignment count is the "
    "number of disagreeing pixels where both renders show ground, slab or sky, three classes that have neither a tie "
    "inset nor a polygon offset. The depth columns cover the kept pixels of the same "
    "instance away from the browser's edges whose two depths are above 0 and below the saturated value. A frame passes "
    "when its other pixels are at most {other:g} % of its kept pixels, its cross-tier ties at most {cross:g} %, its "
    "share of depth differences within {within} mm at least {depth:g} % and its alignment count at most {align} px at "
    "a frame width of {align_width} px, in proportion to its own width.")


COLOUR_TEXT = (
    "The colour statistics compared Isaac Sim's rgb.png, the browser's sky, fog and tone curve applied to the linear "
    "light of Isaac Sim's rgb render product, with the browser's rgb.jpg in 8-bit levels of red, green and blue. They "
    "covered the colour pixels, which both renders showed as the same class from ground to kicker, and the interior "
    "sky, which both renders showed as sky. Both sets left out every pixel within {edge} px of a label edge of either "
    "render. The first table of this section gives for each frame the number of colour pixels, "
    "the mean and the median absolute difference in each channel, the share of colour pixels whose three channels "
    "differed by at most {within} levels, the number of interior sky pixels and the sky's mean absolute difference in "
    "each channel. The second table gives each class's mean colour in both renders over all frames. The interior sky "
    "tests the port of the browser's sky and tone curve, and its mean absolute difference was expected below {sky} "
    "levels in each channel. No limit applies to the colour, so it decides no pass, and a statistic over no pixel "
    "reads none.")


SITE_TEXT = (
    "The box check took each pixel of a site item in Isaac Sim's render, a pixel whose instance is that of an item "
    "that the variant shows, and its point from Isaac Sim's depth along the pixel's ray. A pixel off Isaac Sim's label "
    "edges whose point lay more than {tol:g} mm outside its item's box counted as outside, while one on an edge "
    "counted apart and decided nothing. A pixel of an item with another class than the item's, and a material or "
    "worker pixel of no item that the variant shows, counted too. A frame failed the box check when any of these "
    "three counts was above 0; the check is reported beside the label comparison and decides none of its passes. "
    "The browser's site pixels took the same test with their depth in millimetres, which decides nothing either. An "
    "item's fill in a render is its pixels over the pixels whose ray enters its box no farther than that render's "
    "surface plus {tol:g} mm, over the item-frame pairs with at least {min_px} such pixels, and presence counts the "
    "pairs with at least 1 and with at least {min_px} pixels; neither decides a pass.")


def _fill_text(spread: dict) -> str:
    """A fill's median and range as "m (s to l)", "none" without a pair."""
    if not spread["pairs"]:
        return "none"
    return f"{spread['median']:.2f} ({spread['smallest']:.2f} to {spread['largest']:.2f})"


def _site_md(report: dict) -> list[str]:
    """report.md's site section: SITE_TEXT, a row per kind of the box check's summary, each frame that failed the box
    check with its three counts (or that none did), and each item outside its box with its key and excess."""
    box, site = report["site_box"], report["site"]
    lines = ["## Site content", "", SITE_TEXT.format(tol=1000 * BOX_TOL_M, min_px=MIN_PIXELS), "",
             f"{box['passed']} of {_frames(box['frames'])} passed the box check.", "",
             "| kind | items checked | items outside | largest excess (mm) | edge pixels outside (share %) | "
             f"present in the browser (1 px, {MIN_PIXELS} px) | present in Isaac Sim | present in both | fill, "
             "browser | fill, Isaac Sim |",
             "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |"]
    for kind, row in site["kinds"].items():
        share = "none" if row["edge_share"] is None else f"{row['edge_outside']} ({100 * row['edge_share']:.3f})"
        presence = [", ".join(str(n) for n in row["presence"][render]) for render in ("browser", "isaac", "both")]
        fills = f"{_fill_text(row['fill_browser'])} | {_fill_text(row['fill_isaac'])}"
        lines.append(f"| {kind} | {row['items']} | {row['items_outside']} | {_mm(row['excess_max_mm'])} | {share} | "
                     + " | ".join(presence) + f" | {fills} |")
    lines.append("")
    failing = [f for f in report["frames"] if not f["site_box_passes"]]
    lines += [f"- {f['key']} ({f['mode']}) failed the box check with {f['site_outside']} pixels outside their item's "
              f"box, {f['site_class_wrong']} pixels of another class than their item's and {f['site_unknown']} site "
              "pixels of no shown item." for f in failing] or ["Every frame passed the box check."]
    if site["outside"]:
        lines += ["", _outside_sentence(site)]
    return lines + [""]


def _outside_sentence(site: dict) -> str:
    """The report's plain sentence on the items outside their boxes (M3 minor 287): each item with its key, its
    pixels outside and, where those pixels have a depth, by how much at most."""
    parts = []
    for o in site["outside"]:
        by = (f", by at most {_mm(o['excess_max_mm'])} mm" if o.get("excess_max_mm") is not None
              else ", with no depth on those pixels")
        parts.append(f"item {o['id']} ({o['kind']}) in {o['key']} with {o['outside']} pixels{by}")
    return f"Outside their boxes lay {paths.joined(parts)}."


def _mm(value) -> str:
    return "none" if value is None else f"{value:.1f}"


def _levels(values, digits: int = 2, joined: bool = False) -> str:
    """Channel values as "r, g, b" with digits decimals (as "r, g and b" when joined), or "none" for None."""
    if values is None:
        return "none"
    texts = [f"{value:.{digits}f}" for value in values]
    return paths.joined(texts) if joined else ", ".join(texts)


def _colour_md(report: dict) -> list[str]:
    """report.md's lines on the colour statistics: COLOUR_TEXT, a row per frame, the totals over all frames, a row per
    class of RGB_CLASSES, and the frames whose interior sky's mean absolute difference reached SKY_BELOW_LEVELS."""
    rules, frames, total = report["rgb_rules"], report["frames"], report["rgb_total"]
    lines = ["## Colour", "", COLOUR_TEXT.format(edge=rules["edge_px"], within=rules["within_levels"],
                                                 sky=rules["sky_below_levels"]), "",
             "| key | mode | colour pixels | mean absolute difference (red, green, blue) | median absolute "
             f"difference (red, green, blue) | within {rules['within_levels']} levels (%) | interior sky pixels | sky "
             "mean absolute difference (red, green, blue) |",
             "| --- | --- | ---: | --- | --- | ---: | ---: | --- |"]
    for f in frames:
        rgb = f["rgb"]
        share = "none" if rgb["within_share"] is None else f"{100 * rgb['within_share']:.2f}"
        cells = [f["key"], f["mode"], str(rgb["pixels"]), _levels(rgb["mean_abs"]), _levels(rgb["median_abs"], 1),
                 share, str(rgb["sky"]["pixels"]), _levels(rgb["sky"]["mean_abs"])]
        lines.append("| " + " | ".join(cells) + " |")
    if total["pixels"]:
        text = (f"Over all frames the {total['pixels']} colour pixels differed by a mean of "
                f"{_levels(total['mean_abs'], joined=True)} levels in red, green and blue, and "
                f"{100 * total['within_share']:.2f} % of them lay within {rules['within_levels']} levels in all three "
                "channels.")
    else:
        text = "No frame had a colour pixel."
    sky = total["sky"]
    text += (f" The {sky['pixels']} interior sky pixels differed by a mean of {_levels(sky['mean_abs'], joined=True)} "
             "levels." if sky["pixels"] else " No frame had an interior sky pixel.")
    lines += ["", text, "",
              "| class | colour pixels | browser mean colour (red, green, blue) | Isaac Sim mean colour (red, green, "
              "blue) |",
              "| --- | ---: | --- | --- |"]
    for name, entry in total["per_class"].items():
        lines.append(f"| {name} | {entry['pixels']} | {_levels(entry['browser'])} | {_levels(entry['isaac'])} |")
    skies = [f for f in frames if f["rgb"]["sky"]["pixels"]]
    above = [f for f in skies if max(f["rgb"]["sky"]["mean_abs"]) >= rules["sky_below_levels"]]
    if above:
        listed = paths.joined([f"{f['key']} ({_levels(f['rgb']['sky']['mean_abs'], joined=True)} levels)"
                               for f in above])
        text = (f"The interior sky's mean absolute difference reached {rules['sky_below_levels']} levels or more in a "
                f"channel in {_frames(len(above))}, {listed}.")
    else:
        text = (f"The interior sky's mean absolute difference stayed below {rules['sky_below_levels']} levels in "
                "every channel in every frame with interior sky pixels.")
    if len(skies) < len(frames):
        text += f" {_frames(len(frames) - len(skies))} had no interior sky pixel."
    return lines + ["", text, ""]


CAPTURES_TEXT = (
    "After each pose the inset pass took a settle capture of both render products, which it neither kept nor "
    "compared, and then the two captures whose labels had to be equal. The settle capture's labels equalled those of "
    "the kept capture in {kept}, those of the previous frame's kept capture in {previous} and neither in {other}.")


def _captures_md(report: dict) -> list[str]:
    """report.md's lines on the capture records of the inset pass (report["captures"]): how the settle capture's
    labels compared, the largest difference of the two compared HDR captures, the largest number of a frame's pixels
    where they differed beyond the tolerance (the records' rule, captures["hdr_rule"]: atol and rtol) with the share
    that the inset pass allowed (its allowed_share), a largest number of 0 as no pixel (M3 Task 18, minor 245), and
    each frame whose kept HDR lit interior sky pixels of Isaac Sim's own labels (hdr_sky_lit) with its count, or that
    no frame did."""
    captures = report["captures"]
    text = CAPTURES_TEXT.format(**{name: _frames(captures["settle_labels"][name]) for name in SETTLE_LABELS})
    if captures["hdr_repeat_max_abs"] is not None:
        outside, rule = captures["hdr_repeat_max_outside"], captures["hdr_rule"]
        beyond = (f"in red, green or blue by more than {rule['atol']:g} plus {rule['rtol']:g} times the first one's "
                  f"value, which the inset pass allowed on up to a share of {rule['allowed_share']:g} of a frame's "
                  "pixels.")
        text += (" The two compared HDR captures of a frame differed by at most "
                 f"{captures['hdr_repeat_max_abs']:g} in red, green or blue.")
        if outside == 0:
            text += f" On no pixel of a frame did they differ {beyond}"
        else:
            text += f" On at most {outside} pixel{'' if outside == 1 else 's'} of a frame they differed {beyond}"
    where = (" Inside the sky of Isaac Sim's own labels, away from their edges by the colour statistics' margin, the "
             "kept HDR")
    lit = [f for f in report["frames"] if f["hdr_sky_lit"]]
    if lit:
        listed = paths.joined([f"{f['hdr_sky_lit']} pixel{'' if f['hdr_sky_lit'] == 1 else 's'} of {f['key']}"
                               for f in lit])
        text += f"{where} exceeded {SKY_LIT:g} in red, green or blue on {listed}."
    else:
        text += f"{where} stayed at or below {SKY_LIT:g} in red, green and blue in every frame."
    return ["## Capture records", "", text, ""]


def _frames(n: int) -> str:
    """The words "1 frame", or "<n> frames" for any other n."""
    return f"{n} frame" + ("" if n == 1 else "s")


def _broken_text(frame: dict) -> str:
    """How a failing frame broke each of its limits, as a phrase; ValueError for a limit that LIMITS does not name."""
    parts = []
    for limit in frame["fails_on"]:
        if limit == "other":
            parts.append(f"the limit on other pixels with {100 * frame['other_share']:.3f} % of its kept pixels")
        elif limit == "cross_tier":
            parts.append(f"the limit on cross-tier ties with {100 * frame['cross_tier_share']:.3f} % of its kept "
                         "pixels")
        elif limit == "alignment":
            parts.append(f"the limit on the alignment count with {frame['alignment']} px against "
                         f"{alignment_limit(frame['width']):g} px at its width of {frame['width']} px")
        elif limit == "depth_within_3mm":
            parts.append("the depth limit because no pixel qualified for the depth statistics" if
                         frame["depth_pixels"] == 0 else
                         f"the depth limit with a share of {100 * frame['depth_within_3mm']:.2f} %")
        else:
            raise ValueError(f"a frame's fails_on names {limit!r}, which is not a limit of LIMITS")
    return " and ".join(parts)


def _regression_md(found: dict) -> list[str]:
    """report.md's lines on the regression against M2."""
    left_out = len(found["excluded"])
    lines = ["## Regression against M2", "",
             f"The regression compared every label and depth field that M2's report {found['report']} holds for a "
             "frame, nested fields included, with the same field of this report, over the frames that neither render "
             f"showed site content in (M2's clutter and Isaac Sim's site count both 0). {found['equal']} of "
             f"{found['total']} frames equalled M2's label and depth fields; {left_out} key"
             f"{' of' if left_out == 1 else 's of'} M2's report {'was' if left_out == 1 else 'were'} left out, with "
             "site content in either render or no frame in this report.", ""]
    for row in found["frames"]:
        if row["differences"]:
            fields = [f"{d['field']} ({d['m2']!r} in M2, " + ("missing here)" if d.get("missing") else
                                                              f"{d['m3']!r} here)") for d in row["differences"]]
            lines.append(f"- {row['key']} differed in {paths.joined(fields)}.")
    return lines + ([""] if lines[-1] != "" else [])


def _against_md(found: dict) -> list[str]:
    """report.md's lines on the comparison with an earlier report."""
    lines = ["## Against an earlier report", "",
             "The label and depth fields of this report, and its site counts and width where the earlier report "
             f"holds them, were compared with those of {found['report']} for the "
             f"{found['keys']} keys that both reports hold; {found['equal']} of them were equal in every field."]
    if found["only_here"]:
        lines[-1] += f" Only this report holds {paths.joined(found['only_here'])}."
    if found["only_there"]:
        lines[-1] += f" Only the earlier report holds {paths.joined(found['only_there'])}."
    lines.append("")
    if not found["differences"]:
        return lines + ["No compared field differed.", ""]
    for d in found["differences"]:
        there = "missing there" if d.get("missing") else f"{d['there']!r} there"
        lines.append(f"- {d['key']} differed in {d['field']} ({d['here']!r} here, {there}).")
    return lines + [""]


def _report_md(report: dict) -> str:
    """report.md: a short account of the categories and limits, one table row per frame, the failing frames with the
    limits they broke, the site section (_site_md), the colour statistics (_colour_md), the capture records
    (_captures_md), the regression against M2 and, with --against, the comparison with an earlier report, and last the
    line "<passed>/<total> frames pass"."""
    limits = report["limits"]
    lines = [f"# Isaac Sim against the browser on {report['dataset']}", "",
             INTRO.format(tie=report["tie_mm"], other=100 * limits["other"], cross=100 * limits["cross_tier"],
                          within=WITHIN_MM, depth=100 * limits["depth_within_3mm"], align=limits["alignment"],
                          align_width=report["alignment_width"]), "",
             "| key | mode | kept pixels | clutter | site (Isaac Sim) | site (both) | class agreement (%) | instance "
             "agreement (%) | boundary | tie | cross tier | offset | far | class error | other | alignment | depth "
             "median (mm) | depth p99 (mm) | pass |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
             "| ---: | ---: | ---: | --- |"]
    for f in report["frames"]:
        cells = [f["key"], f["mode"], str(f["kept"]), str(f["clutter"]), str(f["site_isaac"]), str(f["site_shared"]),
                 f"{100 * f['class_agree']:.2f}",
                 f"{100 * f['inst_agree']:.2f}", str(f["boundary"]), str(f["tie"]), str(f["cross_tier"]),
                 str(f["offset"]), str(f["far"]), str(f["class_error"]), str(f["other"]), str(f["alignment"]),
                 _mm(f["depth_median_mm"]), _mm(f["depth_p99_mm"]), "yes" if f["passes"] else "no"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Failing frames", ""]
    failing = [f for f in report["frames"] if not f["passes"]]
    lines += [f"- {f['key']} ({f['mode']}) broke {_broken_text(f)}." for f in failing] or ["No frame failed."]
    lines.append("")
    if report.get("explain"):
        explained = [f for f in report["frames"] if f.get("explained")]
        lines += ["## Explained exceptions", ""]
        if explained:
            lines += [f"A frame is an explained exception when it passes every limit once the pixels where "
                      f"{explained[0]['explanation']['reason']} are set aside. Such frames still count as failing.", ""]
            lines += [f"- {f['key']} ({f['mode']}) passes with {f['explanation']['set_aside']} hidden-surface pixels "
                      "set aside." for f in explained]
        else:
            lines += ["No failing frame is an explained exception."]
        lines.append("")
    lines += _site_md(report)
    lines += _colour_md(report)
    lines += _captures_md(report)
    if "regression" in report:
        lines += _regression_md(report["regression"])
    if "against" in report:
        lines += _against_md(report["against"])
    draws = report.get("draws")
    lines += [f"It covers the variant {report.get('variant', 'carryover')} and "
              + (f"the draws {paths.joined(list(draws))}." if draws else "every draw of the frame list.")
              + (" Each failing frame was judged again with its hidden-surface pixels set aside." if
                 report.get("explain") else ""), ""]
    lines += [f"{report['passed']}/{report['total']} frames pass", ""]
    return "\n".join(lines)


def write_report(report: dict, out_dir: str) -> None:
    """Write report.md and then report.json (paths.json_bytes: indent 1, no NaN) into out_dir, made when missing by
    paths.make_folder; each file is created new (FileExistsError when it exists)."""
    paths.make_folder(out_dir)
    paths.write_new(os.path.join(out_dir, "report.md"), _report_md(report).encode("utf-8"))
    paths.write_new(os.path.join(out_dir, "report.json"), paths.json_bytes(report))


def main(argv: list[str] | None = None) -> None:
    """Compare --dataset's frames of --variant (default carryover) and write paths.report_folder(dataset, variant)
    (OUT_DIR/m3/<dataset>/<variant>/report/): the sheets (_sheet_plan) in sheets/, then
    report.md and last report.json (write_report); then print "<passed>/<total> frames pass". It stops with the
    rename instruction when the report folder exists, before anything is read, and with ValueError when frames.json's
    "dataset" differs from --dataset. frames.json is read once (read_frames_json), and its records serve the dataset
    check, the comparison, the regression and the sheets; --draws keeps the records of the named draws (comma
    separated, each a draw of frames.json: ValueError otherwise). The inputs are paths.frames_json(dataset), the encoded
    and raw frames and the stage manifests of the variant in ISX_OUT/m3/<variant>, the base manifests that those name,
    M2's report paths.report_folder(dataset, None, "m2")/report.json (the regression: regression) and, with --against,
    the named report.json (against); a missing report stops the run. Nothing is written before every frame is
    compared. --explain judges each failing frame again with its hidden-surface pixels set aside (compare_dataset's
    explain), and report.json records the --draws selection as "draws" (None for every draw)."""
    ap = argparse.ArgumentParser(description="Compare Isaac Sim's renders of a base dataset's reference frames "
                                             "with the browser's and write "
                                             "work/out/isaac/m3/<dataset>/<variant>/report/.")
    ap.add_argument("--dataset", required=True, type=lambda text: paths.folder_name(text, "dataset"),
                    help="a dataset with a reference frame list in work/out/isaac/m3, e.g. gercekci-v2")
    ap.add_argument("--variant", default=paths.VARIANTS[0], choices=paths.VARIANTS,
                    help="the render variant whose encoded and raw frames are compared")
    ap.add_argument("--draws", help="compare only the records of these draws, comma separated, e.g. c000_d06,c040_d02")
    ap.add_argument("--explain", action="store_true",
                    help="judge each failing frame again with its hidden-surface pixels set aside (M4's rule)")
    ap.add_argument("--against", help="an earlier report.json whose label and depth fields (and site counts and width, "
                                      "where it holds them) this run's are compared with, key by key")
    args = ap.parse_args(argv)
    name = args.dataset
    out_dir = paths.report_folder(name, args.variant)
    if os.path.exists(paths.check_allowed(out_dir)):
        raise SystemExit(paths.rename_text(paths.shown(out_dir)))
    frames_json = paths.frames_json(name)
    frames_read = read_frames_json(frames_json)
    listed = frames_read[1].get("dataset")
    if listed != name:
        raise ValueError(f"{paths.shown(frames_json)} lists the dataset {listed!r}; --dataset is {name!r}")
    if args.draws is not None:
        frames_read = (frames_read[0], {**frames_read[1], "frames": _draw_records(frames_read[1]["frames"],
                                                                                  args.draws)})
    m2 = read_report(os.path.join(paths.report_folder(name, None, "m2"), "report.json"),
                     "M2's report.json, which the regression against M2 needs")
    other = None if args.against is None else read_report(args.against, "report.json of --against")
    report = compare_dataset(frames_json, frames_read, args.variant, explain=args.explain)
    report["draws"] = None if args.draws is None else [d.strip() for d in args.draws.split(",") if d.strip()]
    records = {rec["key"]: rec for rec in frames_read[1]["frames"]}
    report["regression"] = regression(report["frames"], m2)
    if other is not None:
        report["against"] = against(report["frames"], other)
    stats = {f["key"]: f for f in report["frames"]}
    os.makedirs(paths.check_writable(out_dir))     # FileExistsError when the folder appeared meanwhile
    os.mkdir(paths.check_writable(os.path.join(out_dir, "sheets")))
    draws, hosts = {}, {}
    for key, file_name in _sheet_plan(report["frames"]):
        rec = records[key]
        if rec["draw"] not in draws:
            draws[rec["draw"]] = encode.load_draw(name, rec["draw"], args.variant)
        draw = draws[rec["draw"]]
        got = load_isaac(f"{paths.run_folder('encoded', name, args.variant)}/{key}",
                         f"{paths.run_folder('raw', name, args.variant)}/{key}", draw)
        make_sheet(rec, load_reference(rec), got, stats[key], os.path.join(out_dir, "sheets", file_name),
                   hosts=_hosts_of(draw, hosts))
    write_report(report, out_dir)
    print(f"{report['passed']}/{report['total']} frames pass")


def cli(argv: list[str] | None = None) -> None:
    """The command line: main(argv), where an expected refusal (ValueError, PermissionError, FileExistsError or
    FileNotFoundError) ends the run with the one line "STOP: <reason>" and exit status 1 (SystemExit) in place of a
    traceback; main and the functions it calls raise as before."""
    try:
        main(argv)
    except (ValueError, PermissionError, FileExistsError, FileNotFoundError) as refusal:
        raise SystemExit("STOP: " + str(refusal).replace("\n", " ")) from None


if __name__ == "__main__":
    cli()
