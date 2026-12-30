"""Light and sky variety (M5 Task 6): the varied set's sky and sun per draw, from CC0 HDR skies (design 5.6).

Each downloaded sky is prepared once (prepare): its sun disc is found (sun_search, find_sun) and painted out
(paint_out), so that the stage's DistantLight stays the only sun, at the draw's direction, which all three simulators
share; the sky's sun azimuth and elevation and its mean radiance are recorded. A draw then takes (draw_variety),
seeded from its scene seed and the set name: the weather, clear or overcast with OVERCAST_SHARE, drawn on its own so
that it does not follow the sun's height; a sky of that weather (a clear draw takes a clear sky whose sun elevation
lies within ELEVATION_TOL_DEG of the draw's, or the nearest one with the gap recorded when none does; an overcast draw
an overcast sky); a sky factor (SKY_FACTOR, log-uniform); a sun factor (SUN_FACTOR_CLEAR or SUN_FACTOR_OVERCAST,
uniform) and a sun colour shift (COLOUR_SHIFT). write_layer writes the draw's overlay layer and its rolled sky texture.

Lat-long images. A sky is a float RGB image of H rows and W = 2 H columns laid out as look.dome_texture lays out the
dome: row i at the elevation 90 - 180 (i + 0.5) / H, column j at the azimuth A_tex = 180 - 360 (j + 0.5) / W, with
look.sun_direction's azimuths (0 towards -y, 90 towards +x). Isaac's DomeLight shows such a texture at those directions
with look.CALIBRATION's measured orientation, rotateXYZ (90, 0, 0) and columns not reversed; the dome keeps that
orientation, since a dome turned about z was never measured, and the module refuses to work under another one.
Luminance is BT.709's, LUMA. A pixel's solid angle is proportional to the cosine of its row's elevation.

The sun search (sun_search). The background is the median luminance of the pixels above the horizon. A bright spot is
a connected region (8 neighbours, the columns wrapping across the seam between the last column and the first) of
pixels whose luminance reaches SUN_CONTRAST times the background, anywhere in the image. No spot: no sun disc, the
verdict "overcast". One spot centred above the horizon: the sun, whose centre is the mean of the spot's pixel
directions weighted by luminance times solid angle, and whose radius_px is the largest angle from that centre to a
spot pixel's centre, in columns (360 / W degrees). Several spots, or one centred on or below the horizon: the sun is
ambiguous or missing, the verdict "refused" (Review Focus 3: such a sky is never rolled on a guessed azimuth). The
search record says why. SUN_CONTRAST, PAINT_MARGIN_PX and RING_PX are this task's builder values: on the 16 downloaded
skies the 12 clear ones' suns peak 6.4e4 to 3.0e6 times the background and form one spot each at 1000 (extra single
cloud pixels appear from about 300 down), and the 4 overcast skies peak at most 10.2 times it.

paint_out fills every pixel within radius_px + PAINT_MARGIN_PX columns of the sun's centre with the solid-angle mean
colour of the ring RING_PX columns wide around that disc; every ring pixel lies below the spot threshold, so no pixel
of a painted sky reaches it. The prepared image keeps the source's radiance elsewhere (Radiance's RGBE holds a decoded
value exactly) and is not scaled: the per-draw scaling goes into the dome's intensity.

Scaling. A draw's sky is shown at the mean radiance of M3's dome for the draw's sun times the sky factor: the target is
mean_radiance of look.dome_texture(el, az) at DOME_WIDTH (M3's dome.hdr; dome_mean), mean_radiance the solid-angle mean
luminance above the horizon. radiance_scale = target x sky_factor / the sky's mean_radiance turns a texel of the
prepared sky into the radiance the dome shows (an up-facing white plate under the dome alone reads it), and the dome's
intensity is look.CALIBRATION["dome"] x radiance_scale. The sun's intensity is look.sun_intensity(el) x
look.CALIBRATION["sun"] x the sun factor and its colour look.sun_colour(el) x the colour multipliers (1 + t, 1, 1 - t)
times the factor that keeps that colour's luminance, with t uniform in [-COLOUR_SHIFT, COLOUR_SHIFT].

The roll. The dome cannot turn about z, so the texture's columns are rolled (roll, roll_columns): np.roll by
k = round((A_tex - az) W / 360) modulo W, with A_tex the sky's sun azimuth and az the draw's, puts the sky's sun column
on the draw's azimuth within half a column. A sky without a found sun (an overcast sky) is never rolled. sample_sky
reads a rolled sky in given directions by the same rules, bilinearly, the columns wrapping and the rows held at the
first and the last row's centres; the visible sky of the post step multiplies it by the draw's radiance_scale.

Interface:
    OVERCAST_SHARE = 0.3, ELEVATION_TOL_DEG = 10.0, SKY_FACTOR = (0.8, 1.25) (log-uniform), SUN_FACTOR_CLEAR =
        (0.9, 1.1), SUN_FACTOR_OVERCAST = (0.15, 0.35), COLOUR_SHIFT = 0.05: the M5 plan's author values, fixed before
        any render and recorded with every draw (AUTHOR_VALUES).
    SUN_CONTRAST, PAINT_MARGIN_PX, RING_PX, HORIZON_BAND_DEG, LUMA, DOME_WIDTH, SET_NAME, SEED_KEY, CODE_FILES.
    sun_search(img) -> {"sun", "verdict", "reason", "spots", "background", "threshold", "peak_contrast"}.
    find_sun(img) -> {"col", "row", "az_deg", "el_deg", "radius_px", "pixels", "width", "height"} or None.
    paint_out(img, sun) -> ndarray: a painted copy of img (find_sun's sun of an image of img's size).
    roll_columns(sky_az, draw_az, width) -> int; roll(img, sky_az, draw_az) -> ndarray.
    sample_sky(img_rolled, dirs) -> ndarray (..., 3) float64 for directions dirs (..., 3) of any length.
    mean_radiance(img) -> float; horizon_rgb(img) -> [r, g, b]; dome_mean(el, az) -> float.
    hdr_bytes(rgb) -> bytes; decode_hdr(data, name) -> float32 RGB.
    prepare(src_path, name) -> dict: the record of the prepared sky, written with the image under
        m5_paths.m5_folder("assets", "skies", name) as sky.hdr and sky.json; load_record(name) reads it back.
    draw_variety(scene_seed, draw_el, draw_az, records) -> dict: {"sky", "weather", "sky_factor", "sun_factor",
        "colour", ...} (draw_variety's docstring lists every key).
    write_layer(out_path, variety) -> dict: the overlay layer (an .usda without sublayers) and its rolled texture.
    main(argv) -> int: prepares the skies of the download record.

prepare's record holds the format, the name, the kind ("clear" or "overcast"), the sha256 of the written image (also
under "image" with its path, size in bytes, width and height), the source's path, sha256 and size, the sun (find_sun's
fields) or None, the search records before and after the paint-out, the painted disc (its radius in columns, its pixel
count, its fill colour and the share of the luminous flux above the horizon that it removed) or None, the mean radiance
of the written image and of the source, the horizon colour (the solid-angle mean RGB of the rows from 0 to
HORIZON_BAND_DEG degrees, for the fog), the search settings, the code hashes and the tool versions. Outputs are never
overwritten: prepare and write_layer stop with the rename instruction (paths.rename_text) when an output exists, before
they read anything else. Reads pass paths.check_allowed (paths.read_bytes, paths.read_json) and writes
paths.check_writable (paths.write_new, paths.make_folder); the layer is written as text, not saved. The module imports
numpy, cv2, jsnum, look, m5_paths and paths; pxr only inside write_layer, so that importing it loads no USD.
"""
from __future__ import annotations

import argparse
import functools
import math
import os
import platform

import cv2
import numpy as np

import jsnum
import look
import m5_paths
import paths

# sky_var.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("sky_var.py", "jsnum.py", "look.py", "m5_paths.py", "paths.py")

# the M5 plan's author values (docs/superpowers/plans/2026-12-12-isaac-m5.md, Task 6), fixed before any render
OVERCAST_SHARE = 0.3                   # the share of overcast draws, whatever the sun's height
ELEVATION_TOL_DEG = 10.0               # a clear draw's sky: its sun elevation within this of the draw's
SKY_FACTOR = (0.8, 1.25)               # the sky's radiance against M3's dome, log-uniform
SUN_FACTOR_CLEAR = (0.9, 1.1)          # the sun's intensity against M3's sun under a clear sky, uniform
SUN_FACTOR_OVERCAST = (0.15, 0.35)     # and under an overcast sky, uniform
COLOUR_SHIFT = 0.05                    # t of the sun colour multipliers (1 + t, 1, 1 - t), uniform in [-0.05, 0.05]
AUTHOR_VALUES = {"overcast_share": OVERCAST_SHARE, "elevation_tol_deg": ELEVATION_TOL_DEG,
                 "sky_factor": list(SKY_FACTOR), "sky_factor_draw": "log-uniform",
                 "sun_factor_clear": list(SUN_FACTOR_CLEAR), "sun_factor_overcast": list(SUN_FACTOR_OVERCAST),
                 "colour_shift": COLOUR_SHIFT,
                 "source": "author values of the M5 plan (Task 6), fixed before any render; no external source"}

# the sun search and the paint-out (this task's builder values; module docstring)
SUN_CONTRAST = 1000.0                  # a bright spot's pixels reach this times the median luminance above the horizon
PAINT_MARGIN_PX = 1.0                  # columns painted beyond the spot's radius
RING_PX = 2.0                          # the width of the ring whose mean colour fills the disc, in columns
HORIZON_BAND_DEG = 5.0                 # the rows of the horizon colour: elevations above 0 up to this
LUMA = (0.2126, 0.7152, 0.0722)        # BT.709 luminance weights of linear R, G and B
DOME_WIDTH = 1024                      # the width of M3's dome.hdr, look.dome_texture's default
SET_NAME = "varied"                    # the render set whose sky this module draws
SEED_KEY = "sky"                       # its stream: seed_for(seed_for(scene seed, SET_NAME), SEED_KEY)
IMAGE_NAME, RECORD_NAME = "sky.hdr", "sky.json"
FORMAT, LAYER_FORMAT = "m5-sky/1", "m5-sky-layer/1"
VERDICTS = ("sun", "overcast", "refused")


def _check_dome() -> None:
    """ValueError unless look.CALIBRATION holds the dome orientation whose column rule this module uses: rotateXYZ
    (90, 0, 0) and the columns not reversed."""
    rotate = tuple(float(v) for v in look.CALIBRATION["dome_rotate_xyz"])
    if look.CALIBRATION["dome_flip"] or rotate != (90.0, 0.0, 0.0):
        raise ValueError(f"the sky's column rule holds for the measured dome orientation (rotateXYZ (90, 0, 0), "
                         f"columns not reversed), not for rotateXYZ {rotate} with dome_flip "
                         f"{look.CALIBRATION['dome_flip']}")


def _image(img) -> np.ndarray:
    """img as an array once it is a lat-long sky: float, shape (H, 2 H, 3) with H at least 2, every value finite and
    not below 0; ValueError otherwise."""
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] != 3 or a.shape[0] < 2 or a.shape[1] != 2 * a.shape[0]:
        raise ValueError(f"a lat-long sky has the shape (H, 2 H, 3) with H at least 2; this one has {a.shape}")
    if not np.issubdtype(a.dtype, np.floating):
        raise ValueError(f"a sky holds float radiance, not {a.dtype}")
    bad = int(np.count_nonzero(~np.isfinite(a) | (a < 0)))
    if bad:
        raise ValueError(f"a sky's values are finite and not below 0; {bad} values are not")
    return a


def _grid(h: int, w: int) -> tuple:
    """(elevations (h,), azimuths (w,)) of the pixel centres, in degrees, by the row and column rules."""
    return 90.0 - 180.0 * (np.arange(h) + 0.5) / h, 180.0 - 360.0 * (np.arange(w) + 0.5) / w


def _luminance(a: np.ndarray) -> np.ndarray:
    """The BT.709 luminance (LUMA) of RGB values a (..., 3), float64."""
    return np.asarray(a, np.float64) @ np.asarray(LUMA)


def _finite(value, what: str) -> float:
    """value as a float; ValueError naming what unless it is a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{what} must be a number, not {value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{what} must be finite, not {value!r}")
    return float(value)


def _spots(mask: np.ndarray) -> list:
    """The connected regions of the bool image mask (H, W), 8 neighbours, with the columns wrapping (the last column
    touches the first in its own row and the rows beside it), as (rows, cols) arrays of their pixels, the largest
    first and equal sizes in the order of their first pixel."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    parent = list(range(count))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    h, w = mask.shape
    for i in np.nonzero(labels[:, 0])[0]:
        for j in (i - 1, i, i + 1):
            if 0 <= j < h and labels[j, w - 1]:
                a, b = find(int(labels[i, 0])), find(int(labels[j, w - 1]))
                if a != b:
                    parent[max(a, b)] = min(a, b)
    rows, cols = np.nonzero(labels)
    roots = np.array([find(a) for a in range(count)])[labels[rows, cols]]
    found = [(rows[roots == r], cols[roots == r]) for r in np.unique(roots)]
    return sorted(found, key=lambda spot: -len(spot[0]))


def sun_search(img) -> dict:
    """The search for img's sun disc (module docstring): {"sun": find_sun's dict or None, "verdict": "sun", "overcast"
    or "refused", "reason" (why, in words, with the numbers), "spots" (the number of bright spots), "background" (the
    median luminance above the horizon), "threshold" (SUN_CONTRAST x the background), "peak_contrast" (the brightest
    pixel's luminance over the background)}. ValueError for an image that is not a lat-long sky or whose background
    is 0."""
    a = _image(img)
    h, w = a.shape[:2]
    lum = _luminance(a)
    el, az = _grid(h, w)
    background = float(np.median(lum[el > 0]))
    if not background > 0.0:
        raise ValueError("the sky's median luminance above the horizon is 0, so no spot can be measured against it")
    threshold = SUN_CONTRAST * background
    found = _spots(lum >= threshold)
    record = {"sun": None, "spots": len(found), "background": background, "threshold": threshold,
              "peak_contrast": float(lum.max()) / background}
    if not found:
        return {**record, "verdict": "overcast",
                "reason": f"no pixel reaches {SUN_CONTRAST:g} times the median luminance above the horizon "
                          f"({background:.4g}); the brightest reaches {record['peak_contrast']:.3g} times it: no sun "
                          "disc, an overcast sky"}
    if len(found) > 1:
        sizes = ", ".join(str(len(rows)) for rows, _ in found[:5])
        return {**record, "verdict": "refused",
                "reason": f"{len(found)} bright spots reach {SUN_CONTRAST:g} times the median luminance above the "
                          f"horizon ({background:.4g}; spots of {sizes} pixels): the sun is ambiguous, so the sky is "
                          "refused and never rolled on a guessed azimuth"}
    rows, cols = found[0]
    u = look.sun_direction(el[rows], az[cols])
    weight = lum[rows, cols] * np.cos(np.radians(el[rows]))
    centre = (u * weight[:, None]).sum(axis=0)
    centre = centre / np.linalg.norm(centre)
    el_c = math.degrees(math.asin(min(max(float(centre[2]), -1.0), 1.0)))
    az_c = math.degrees(math.atan2(float(centre[0]), -float(centre[1])))
    if not el_c > 0.0:
        return {**record, "verdict": "refused",
                "reason": f"the only bright spot ({len(rows)} pixels) lies below the horizon, at elevation "
                          f"{el_c:.2f} degrees: no sun above it, so the sky is refused"}
    angle = np.degrees(2.0 * np.arcsin(np.minimum(np.linalg.norm(u - centre, axis=1) / 2.0, 1.0)))
    sun = {"col": ((180.0 - az_c) * w / 360.0 - 0.5) % w, "row": (90.0 - el_c) * h / 180.0 - 0.5, "az_deg": az_c,
           "el_deg": el_c, "radius_px": float(angle.max()) / (360.0 / w), "pixels": int(len(rows)), "width": w,
           "height": h}
    return {**record, "sun": sun, "verdict": "sun",
            "reason": f"one bright spot of {len(rows)} pixels at elevation {el_c:.2f} and azimuth {az_c:.2f} degrees, "
                      f"peaking {record['peak_contrast']:.3g} times the median luminance above the horizon: the sun"}


def find_sun(img) -> dict | None:
    """img's sun: {"col", "row" (its centre in fractional columns and rows by the inverse column and row rules),
    "az_deg", "el_deg" (its centre's direction), "radius_px" (the spot's radius in columns), "pixels" (the spot's
    pixel count), "width", "height" (img's size)}; None when sun_search finds no sun (an overcast sky, several bright
    spots, or one below the horizon), whose record then says why."""
    return sun_search(img)["sun"]


def _paint(img, sun: dict) -> tuple:
    """(paint_out's image, {"radius_px" (the painted disc's radius in columns), "ring_px", "pixels", "fill_rgb"})."""
    a = _image(img)
    h, w = a.shape[:2]
    if (sun["width"], sun["height"]) != (w, h):
        raise ValueError(f"the sun was found on a {sun['width']} x {sun['height']} image, not on this {w} x {h} one")
    step = 360.0 / w
    inner = (float(sun["radius_px"]) + PAINT_MARGIN_PX) * step
    outer = inner + RING_PX * step
    el, az = _grid(h, w)
    rows = np.nonzero(np.abs(el - sun["el_deg"]) <= outer)[0]         # no pixel of the ring lies outside these rows
    d = look.sun_direction(el[rows][:, None], az[None, :])
    centre = look.sun_direction(sun["el_deg"], sun["az_deg"])
    angle = np.degrees(2.0 * np.arcsin(np.minimum(np.linalg.norm(d - centre, axis=-1) / 2.0, 1.0)))
    inside, ring = angle <= inner, (angle > inner) & (angle <= outer)
    if not ring.any():
        raise ValueError("the painted disc has no ring of pixels around it")
    weight = np.broadcast_to(np.cos(np.radians(el[rows]))[:, None], angle.shape)[ring]
    fill = (a[rows].astype(np.float64)[ring] * weight[:, None]).sum(axis=0) / weight.sum()
    out = np.array(a, copy=True)
    ri, ci = np.nonzero(inside)
    out[rows[ri], ci] = fill
    return out, {"radius_px": inner / step, "ring_px": RING_PX, "pixels": int(len(ri)),
                 "fill_rgb": [float(v) for v in fill]}


def paint_out(img, sun: dict) -> np.ndarray:
    """A copy of img (its type) whose pixels within sun["radius_px"] + PAINT_MARGIN_PX columns (360 / W degrees each)
    of the sun's centre take the solid-angle mean colour of the ring RING_PX columns wide around them; every other pixel
    keeps its value. sun is find_sun's dict for an image of img's size (ValueError otherwise)."""
    return _paint(img, sun)[0]


def roll_columns(sky_az, draw_az, width) -> int:
    """The columns k, in [0, width), by which np.roll moves a sky whose sun lies at the azimuth sky_az onto the draw's
    azimuth draw_az: k = round((sky_az - draw_az) width / 360) modulo width (Python's round). ValueError for a
    missing or not finite azimuth (a sky without a found sun is never rolled) and a width that is not a positive
    integer."""
    if sky_az is None:
        raise ValueError("a sky without a found sun is never rolled")
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width < 1:
        raise ValueError(f"the width must be a positive integer, not {width!r}")
    k = round((_finite(sky_az, "the sky's sun azimuth") - _finite(draw_az, "the draw's sun azimuth")) * width / 360.0)
    return int(k % width)


def roll(img, sky_az, draw_az) -> np.ndarray:
    """img with its columns rolled by roll_columns(sky_az, draw_az, W), np.roll along the columns, so that the sky's
    sun at sky_az lies on the draw's azimuth draw_az within half a column. ValueError for a sky without a found sun
    (sky_az None), an image that is not a lat-long sky and a dome orientation other than the measured one."""
    _check_dome()
    if sky_az is None:
        raise ValueError("a sky without a found sun is never rolled")
    a = _image(img)
    return np.roll(a, roll_columns(sky_az, draw_az, a.shape[1]), axis=1)


def sample_sky(img_rolled, dirs) -> np.ndarray:
    """The values (..., 3), float64, of the sky img_rolled in the directions dirs (..., 3), in scene axes and of any
    length (encode.pixel_directions' camera rays), by the row and column rules read bilinearly: the fractional column
    (180 - az) W / 360 - 0.5 wraps across the seam, and the fractional row (90 - el) H / 180 - 0.5 is held at the first
    and the last row's centres. ValueError for a direction that is not finite or of length 0, an image that is not a
    lat-long sky and a dome orientation other than the measured one."""
    _check_dome()
    a = _image(img_rolled)
    h, w = a.shape[:2]
    d = np.asarray(dirs, np.float64)
    if d.ndim < 1 or d.shape[-1] != 3:
        raise ValueError(f"directions have three components on their last axis; their shape is {d.shape}")
    length = np.linalg.norm(d, axis=-1)
    if not np.all(np.isfinite(length) & (length > 0.0)):
        raise ValueError("every direction must be finite and of a length above 0")
    el = np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])))
    az = np.degrees(np.arctan2(d[..., 0], -d[..., 1]))
    col = (180.0 - az) * w / 360.0 - 0.5
    row = np.clip((90.0 - el) * h / 180.0 - 0.5, 0.0, h - 1.0)
    c0 = np.floor(col)
    fc = (col - c0)[..., None]
    c0 = c0.astype(np.int64) % w
    c1 = (c0 + 1) % w
    r0 = np.minimum(np.floor(row).astype(np.int64), h - 2)
    fr = (row - r0)[..., None]
    corner = [a[r, c].astype(np.float64) for r in (r0, r0 + 1) for c in (c0, c1)]     # the four texels, float64
    top = corner[0] * (1.0 - fc) + corner[1] * fc
    bottom = corner[2] * (1.0 - fc) + corner[3] * fc
    return top * (1.0 - fr) + bottom * fr


def mean_radiance(img) -> float:
    """The solid-angle mean of the BT.709 luminance over the pixels above the horizon (elevation above 0)."""
    a = _image(img)
    el, _ = _grid(*a.shape[:2])
    up = el > 0
    weight = np.cos(np.radians(el[up]))
    return float((_luminance(a[up]).mean(axis=1) * weight).sum() / weight.sum())


def horizon_rgb(img) -> list:
    """The solid-angle mean RGB of the rows whose elevation lies above 0 and at most HORIZON_BAND_DEG: the sky's colour
    at the horizon, for the fog. ValueError when no row lies in that band."""
    a = _image(img)
    el, _ = _grid(*a.shape[:2])
    band = (el > 0) & (el <= HORIZON_BAND_DEG)
    if not band.any():
        raise ValueError(f"no row of a {a.shape[1]} x {a.shape[0]} sky lies within {HORIZON_BAND_DEG:g} degrees above "
                         "the horizon")
    weight = np.cos(np.radians(el[band]))
    rows = a[band].astype(np.float64).mean(axis=1)
    return [float(v) for v in (rows * weight[:, None]).sum(axis=0) / weight.sum()]


@functools.lru_cache(maxsize=1024)
def _dome_mean(el: float, az: float) -> float:
    return mean_radiance(look.dome_texture(el, az, width=DOME_WIDTH))


def dome_mean(el, az) -> float:
    """The mean radiance (mean_radiance) of M3's dome texture for the sun at elevation el and azimuth az:
    look.dome_texture(el, az) at DOME_WIDTH, which M3's dome shows at look.CALIBRATION["dome"]. Cached per (el, az)."""
    return _dome_mean(_finite(el, "the sun's elevation"), _finite(az, "the sun's azimuth"))


def hdr_bytes(rgb) -> bytes:
    """The Radiance .hdr bytes of a float RGB image (row 0 at the top), as cv2 writes them after cv2.cvtColor from RGB
    to BGR (M3's dome.hdr is written the same way)."""
    ok, buf = cv2.imencode(".hdr", cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("cv2.imencode('.hdr') failed")
    return buf.tobytes()


def decode_hdr(data: bytes, name: str) -> np.ndarray:
    """The float32 RGB image of the Radiance bytes data of the file name (cv2 decodes BGR); ValueError naming the file
    when cv2 cannot decode them as a 3-channel float image."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.float32:
        raise ValueError(f"{name}: not a Radiance image that cv2 decodes as 3-channel float")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _flux(a: np.ndarray) -> float:
    """The luminous flux above the horizon in solid-angle units (the sum of luminance x cos el over those pixels)."""
    el, _ = _grid(*a.shape[:2])
    up = el > 0
    return float((_luminance(a[up]).sum(axis=1) * np.cos(np.radians(el[up]))).sum())


def _search_record(search: dict) -> dict:
    """sun_search's record without its sun (which the prepared record keeps on its own)."""
    return {key: value for key, value in search.items() if key != "sun"}


def _versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__}


def prepare(src_path: str, name: str) -> dict:
    """Prepare the sky at src_path (a Radiance lat-long file) as name: find its sun (sun_search), paint it out
    (paint_out), and write the prepared image as sky.hdr and its record as sky.json (last) into the new folder
    m5_paths.m5_folder("assets", "skies", name); returns the record (module docstring). A sky without a sun disc is
    prepared as an overcast sky, unpainted. ValueError, with nothing written, for a sky that sun_search refuses (its
    reason in the message), a name that m5_paths.check_name refuses and a painted sky that still holds a bright spot;
    FileExistsError with the rename instruction when the folder exists, before anything is read."""
    folder = m5_paths.m5_folder("assets", "skies", name)
    image_path, record_path = os.path.join(folder, IMAGE_NAME), os.path.join(folder, RECORD_NAME)
    for path in (image_path, record_path):
        paths.check_writable(path)
    if os.path.lexists(folder):
        raise FileExistsError(f"{folder} exists; {paths.rename_text(folder)}")
    data = paths.read_bytes(src_path)
    img = decode_hdr(data, src_path)
    search = sun_search(img)
    if search["verdict"] == "refused":
        raise ValueError(f"sky {name} ({src_path}) is refused: {search['reason']}")
    sun = search["sun"]
    painted, info = (img, None) if sun is None else _paint(img, sun)
    image_bytes = hdr_bytes(painted)
    written = decode_hdr(image_bytes, image_path)
    after = sun_search(written)
    if after["spots"]:
        raise ValueError(f"sky {name} ({src_path}): the prepared image still holds {after['spots']} bright spots")
    if info is not None:
        info["removed_share"] = 1.0 - _flux(written) / _flux(img)
    h, w = written.shape[:2]
    digest = paths.sha256(image_bytes)
    record = {
        "format": FORMAT, "name": name, "kind": "clear" if sun is not None else "overcast", "sha256": digest,
        "image": {"path": paths.posix(image_path), "sha256": digest, "bytes": len(image_bytes), "width": w,
                  "height": h},
        "source": {"path": paths.posix(src_path), "sha256": paths.sha256(data), "bytes": len(data)},
        "sun": sun, "search": _search_record(search), "after": _search_record(after), "painted": info,
        "mean_radiance": mean_radiance(written), "source_mean_radiance": mean_radiance(img),
        "horizon_rgb": horizon_rgb(written),
        "settings": {"sun_contrast": SUN_CONTRAST, "paint_margin_px": PAINT_MARGIN_PX, "ring_px": RING_PX,
                     "horizon_band_deg": HORIZON_BAND_DEG, "luma": list(LUMA),
                     "mean_radiance": "the solid-angle mean of the BT.709 luminance above the horizon"},
        "code": paths.code_hashes(*CODE_FILES), "versions": _versions(),
    }
    paths.make_folder(folder)
    paths.write_new(image_path, image_bytes)
    paths.write_new(record_path, m5_paths.record_bytes(record))
    return record


def load_record(name: str) -> dict:
    """The record that prepare wrote for name (sky.json in m5_paths.m5_folder("assets", "skies", name)), read through
    paths.read_json; ValueError when it is not a prepared sky's record of that name."""
    path = os.path.join(m5_paths.m5_folder("assets", "skies", name), RECORD_NAME)
    record = paths.read_json(path)
    if not isinstance(record, dict) or record.get("format") != FORMAT or record.get("name") != name:
        raise ValueError(f"{path} is not the record of the prepared sky {name}")
    return record


def _skies(records) -> dict:
    """{"clear": [...], "overcast": [...]}: prepare's records by kind, each list sorted by name; ValueError for a
    record that is not a prepared sky's, a name given twice, a clear sky without its sun and an overcast one with
    a sun, a mean radiance that is not finite and above 0, and an image without its path, sha256 and size."""
    found, names = {"clear": [], "overcast": []}, set()
    for record in records:
        if not isinstance(record, dict) or record.get("format") != FORMAT:
            raise ValueError(f"not the record of a prepared sky: {record!r:.80}")
        name, kind, sun = record.get("name"), record.get("kind"), record.get("sun")
        if name in names:
            raise ValueError(f"the sky {name} is given twice")
        names.add(name)
        if kind not in found or (kind == "clear") != isinstance(sun, dict):
            raise ValueError(f"the sky {name}: a clear sky has its sun and an overcast one none ({kind}, {sun!r})")
        if kind == "clear":
            _finite(sun.get("az_deg"), f"the sky {name}'s sun azimuth")
            _finite(sun.get("el_deg"), f"the sky {name}'s sun elevation")
        if not _finite(record.get("mean_radiance"), f"the sky {name}'s mean radiance") > 0.0:
            raise ValueError(f"the sky {name}'s mean radiance must lie above 0")
        image = record.get("image")
        if not isinstance(image, dict) or not all(key in image for key in ("path", "sha256", "width", "height")):
            raise ValueError(f"the sky {name}'s record names no image with its path, sha256 and size")
        found[kind].append(record)
    for kind in found:
        found[kind].sort(key=lambda r: r["name"])
    return found


def colour_multipliers(t: float, el: float) -> list:
    """The sun colour multipliers of the shift t at the sun elevation el: (1 + t, 1, 1 - t) times the factor that keeps
    the BT.709 luminance of look.sun_colour(el) when it is multiplied by them."""
    base = look.sun_colour(el)
    raw = (1.0 + t, 1.0, 1.0 - t)
    keep = sum(w * c for w, c in zip(LUMA, base)) / sum(w * c * m for w, c, m in zip(LUMA, base, raw))
    return [m * keep for m in raw]


def _pick(pool: list, u: float) -> dict:
    """The record of pool at the index floor(u len(pool)), held below len(pool)."""
    return pool[min(len(pool) - 1, int(u * len(pool)))]


def draw_variety(scene_seed, draw_el, draw_az, records) -> dict:
    """The varied set's sky and sun for a draw whose scene seed is scene_seed (an int or a str; the plan's
    scene_draw.seeds.geometry) and whose sun lies at elevation draw_el and azimuth draw_az (degrees), from prepare's
    records. The stream is jsnum.mulberry32(seed) with seed = seed_for(seed_for(scene_seed, SET_NAME), SEED_KEY); its
    first five draws, in this order, give the weather, the sky, the sky factor, the sun factor and the colour shift,
    whatever the weather. Returns a plain JSON dict:
        "sky": the chosen sky's name; "weather": "overcast" when the first draw lies below OVERCAST_SHARE, else
        "clear"; "sky_factor" (log-uniform over SKY_FACTOR); "sun_factor" (uniform over SUN_FACTOR_CLEAR or
        SUN_FACTOR_OVERCAST by the weather); "colour" (colour_multipliers of t at draw_el); "colour_t" (t, uniform in
        [-COLOUR_SHIFT, COLOUR_SHIFT]); "seed"; "uniforms" (the five draws by name); "draw" {"scene_seed",
        "elevation", "azimuth"}; "sky_kind"; "sky_image" (the record's image); "sky_mean_radiance";
        "sky_elevation" and "sky_azimuth" (the sky's sun, None for an overcast sky); "elevation_gap" (|the sky's sun
        elevation - draw_el|) and "within_tolerance" (whether it is at most ELEVATION_TOL_DEG), both None for an
        overcast sky; "roll" (roll_columns of the sky's sun azimuth and draw_az at the image's width; 0 for an
        overcast sky, which is never rolled); "target_radiance" (dome_mean(draw_el, draw_az)); "radiance_scale"
        (target x sky_factor / the sky's mean radiance); "dome_intensity" (look.CALIBRATION["dome"] x
        radiance_scale); "horizon_rgb" (the sky's horizon colour x radiance_scale, as the dome shows it);
        "sun_intensity" (look.sun_intensity(draw_el) x look.CALIBRATION["sun"] x sun_factor); "sun_colour"
        (look.sun_colour(draw_el) x colour); "values" (AUTHOR_VALUES).
    A clear draw picks with the second draw among the clear skies (sorted by name) whose sun elevation lies within
    ELEVATION_TOL_DEG of draw_el, or takes the nearest clear sky when none does; an overcast draw picks among the
    overcast skies. ValueError for a weather without a sky of its kind among the records, a record that is not a
    prepared sky's (or a name given twice), a scene seed that is neither an int nor a str and an elevation or azimuth
    that is not finite."""
    if isinstance(scene_seed, bool) or not isinstance(scene_seed, (int, str)):
        raise ValueError(f"the scene seed must be an int or a str, not {scene_seed!r}")
    el, az = _finite(draw_el, "the draw's sun elevation"), _finite(draw_az, "the draw's sun azimuth")
    skies = _skies(records)
    seed = jsnum.seed_for(jsnum.seed_for(scene_seed, SET_NAME), SEED_KEY)
    rng = jsnum.mulberry32(seed)
    u = {name: rng() for name in ("weather", "sky", "sky_factor", "sun_factor", "colour")}
    weather = "overcast" if u["weather"] < OVERCAST_SHARE else "clear"
    if not skies[weather]:
        raise ValueError(f"the draw's weather is {weather}, and no {weather} sky is among the records")
    if weather == "clear":
        gaps = {r["name"]: abs(r["sun"]["el_deg"] - el) for r in skies["clear"]}
        within = [r for r in skies["clear"] if gaps[r["name"]] <= ELEVATION_TOL_DEG]
        chosen = _pick(within, u["sky"]) if within else min(skies["clear"], key=lambda r: (gaps[r["name"]], r["name"]))
        gap, sky_el, sky_az = gaps[chosen["name"]], chosen["sun"]["el_deg"], chosen["sun"]["az_deg"]
        k = roll_columns(sky_az, az, chosen["image"]["width"])
        sun_range = SUN_FACTOR_CLEAR
    else:
        chosen = _pick(skies["overcast"], u["sky"])
        gap = sky_el = sky_az = None
        k = 0
        sun_range = SUN_FACTOR_OVERCAST
    lo, hi = math.log(SKY_FACTOR[0]), math.log(SKY_FACTOR[1])
    sky_factor = math.exp(lo + u["sky_factor"] * (hi - lo))
    sun_factor = sun_range[0] + u["sun_factor"] * (sun_range[1] - sun_range[0])
    t = -COLOUR_SHIFT + 2.0 * COLOUR_SHIFT * u["colour"]
    colour = colour_multipliers(t, el)
    target = dome_mean(el, az)
    scale = target * sky_factor / chosen["mean_radiance"]
    return {
        "sky": chosen["name"], "weather": weather, "sky_factor": sky_factor, "sun_factor": sun_factor,
        "colour": colour, "colour_t": t, "seed": seed, "uniforms": u,
        "draw": {"scene_seed": scene_seed, "elevation": el, "azimuth": az},
        "sky_kind": chosen["kind"], "sky_image": dict(chosen["image"]), "sky_mean_radiance": chosen["mean_radiance"],
        "sky_elevation": sky_el, "sky_azimuth": sky_az, "elevation_gap": gap,
        "within_tolerance": None if gap is None else gap <= ELEVATION_TOL_DEG, "roll": k,
        "target_radiance": target, "radiance_scale": scale, "dome_intensity": look.CALIBRATION["dome"] * scale,
        "horizon_rgb": [v * scale for v in chosen.get("horizon_rgb", [])],
        "sun_intensity": look.sun_intensity(el) * look.CALIBRATION["sun"] * sun_factor,
        "sun_colour": [c * m for c, m in zip(look.sun_colour(el), colour)],
        "values": dict(AUTHOR_VALUES),
    }


def write_layer(out_path: str, variety: dict) -> dict:
    """Write the draw's overlay layer out_path (an .usda, as text, without sublayers) and its rolled sky texture beside
    it (out_path with .hdr for .usda), both new, and return their record. The texture is the prepared sky of
    variety["sky_image"] (read once, its sha256 checked) rolled by variety["roll"] columns (np.roll; an overcast sky
    is not rolled). The layer holds overs only, of /World, look.LIGHTS_PATH, look.SUN_PATH and look.SKY_PATH, and
    authors only inputs:intensity (float) and inputs:color (color3f) on the sun (variety's sun_intensity and
    sun_colour) and inputs:texture:file (asset, the texture's absolute path) and inputs:intensity (variety's
    dome_intensity) on the dome; the stage keeps everything else, the dome's rotateXYZ (90, 0, 0) among it.
    Returns {"format", "layer" {"path", "sha256", "bytes"}, "texture" {"path", "sha256", "bytes", "width", "height",
    "roll"}, "authored" {prim path: {attribute: value}}, "variety", "code", "versions"}. FileExistsError with the
    rename instruction when the layer or the texture exists, before anything is read; ValueError for an out_path that
    is not an .usda, a sky image whose sha256 differs from the one recorded, a roll that does not follow the roll rule
    (or any roll of an overcast sky) and a dome orientation other than the measured one."""
    from pxr import Gf, Sdf, Usd

    _check_dome()
    out_path = os.path.abspath(out_path)
    if not out_path.endswith(".usda"):
        raise ValueError(f"{out_path}: the sky layer is written as an .usda")
    texture_path = out_path[:-len(".usda")] + ".hdr"
    for path in (out_path, texture_path):
        paths.check_writable(path)
        if os.path.lexists(path):
            raise FileExistsError(f"{path} exists; {paths.rename_text(path)}")
    image = variety["sky_image"]
    data = paths.read_bytes(image["path"])
    if paths.sha256(data) != image["sha256"]:
        raise ValueError(f"{image['path']}: its sha256 is not the one the sky's record holds")
    img = decode_hdr(data, image["path"])
    h, w = img.shape[:2]
    k = variety["roll"]
    if variety["sky_kind"] == "overcast":
        if k != 0:
            raise ValueError(f"an overcast sky is never rolled, but the variety rolls it by {k} columns")
    elif k != roll_columns(variety["sky_azimuth"], variety["draw"]["azimuth"], w):
        raise ValueError(f"the variety's roll {k} does not put the sky's sun on the draw's azimuth")
    texture = hdr_bytes(np.roll(img, k, axis=1))
    sun_colour = [float(v) for v in variety["sun_colour"]]
    authored = {look.SUN_PATH: {"inputs:intensity": float(variety["sun_intensity"]), "inputs:color": sun_colour},
                look.SKY_PATH: {"inputs:texture:file": paths.posix(texture_path),
                                "inputs:intensity": float(variety["dome_intensity"])}}
    layer = Sdf.Layer.CreateAnonymous("sky.usda")
    sun = Sdf.CreatePrimInLayer(layer, look.SUN_PATH)
    Sdf.AttributeSpec(sun, "inputs:intensity", Sdf.ValueTypeNames.Float).default = authored[look.SUN_PATH][
        "inputs:intensity"]
    Sdf.AttributeSpec(sun, "inputs:color", Sdf.ValueTypeNames.Color3f).default = Gf.Vec3f(*sun_colour)
    sky = Sdf.CreatePrimInLayer(layer, look.SKY_PATH)
    Sdf.AttributeSpec(sky, "inputs:texture:file", Sdf.ValueTypeNames.Asset).default = Sdf.AssetPath(
        authored[look.SKY_PATH]["inputs:texture:file"])
    Sdf.AttributeSpec(sky, "inputs:intensity", Sdf.ValueTypeNames.Float).default = authored[look.SKY_PATH][
        "inputs:intensity"]
    text = layer.ExportToString().encode("utf-8")
    paths.make_folder(os.path.dirname(out_path))
    paths.write_new(texture_path, texture)
    paths.write_new(out_path, text)
    return {"format": LAYER_FORMAT,
            "layer": {"path": paths.posix(out_path), "sha256": paths.sha256(text), "bytes": len(text)},
            "texture": {"path": paths.posix(texture_path), "sha256": paths.sha256(texture), "bytes": len(texture),
                        "width": w, "height": h, "roll": k},
            "authored": authored, "variety": variety, "code": paths.code_hashes(*CODE_FILES),
            "versions": {**_versions(), "usd": ".".join(str(part) for part in Usd.GetVersion())}}


def main(argv: list[str] | None = None) -> int:
    """Prepare the skies of the download record (work/out/isaac/m5/records/downloads.json, its items of kind "skies";
    --names keeps the named ones): each into m5_paths.m5_folder("assets", "skies", <name>) with prepare, printing a
    line per sky, then one LOG.md line through paths.log_line. FileExistsError with the rename instruction when a sky's
    folder exists and ValueError when a source's sha256 differs from the record's, both before anything is written.
    Returns 0, or 1 when prepare refused a sky (nothing is written for it)."""
    parser = argparse.ArgumentParser(description="Prepare the downloaded skies of M5 (sky_var.py, Task 6): find and "
                                                 "paint out each sun disc and record the sky.")
    parser.add_argument("--downloads", default=None, help="the download record (default: work/out/isaac/m5/records/"
                                                          "downloads.json)")
    parser.add_argument("--names", nargs="+", default=None, help="prepare only these skies of the record")
    args = parser.parse_args(argv)
    record_path = args.downloads or os.path.join(m5_paths.m5_folder("records"), "downloads.json")
    downloads = paths.read_json(record_path)
    items = [item for item in downloads["items"] if item.get("kind") == "skies"]
    if args.names is not None:
        missing = sorted(set(args.names) - {item["name"] for item in items})
        if missing:
            raise ValueError(f"{record_path} holds no sky named {paths.joined(missing)}")
        items = [item for item in items if item["name"] in args.names]
    for item in items:
        folder = m5_paths.m5_folder("assets", "skies", item["name"])
        if os.path.lexists(folder):
            raise FileExistsError(f"{folder} exists; {paths.rename_text(folder)}")
    for item in items:
        if paths.sha256(paths.read_bytes(item["path"])) != item["sha256"]:
            raise ValueError(f"{item['path']}: its sha256 is not the one {record_path} records")
    counts, refused = {"clear": 0, "overcast": 0}, []
    for item in items:
        try:
            record = prepare(item["path"], item["name"])
        except ValueError as e:
            refused.append(item["name"])
            print(f"{item['name']} refused: {e}")
            continue
        counts[record["kind"]] += 1
        sun = record["sun"]
        if sun is None:
            print(f"{item['name']} overcast: {record['search']['reason']}; mean radiance {record['mean_radiance']:.4g}")
        else:
            print(f"{item['name']} clear: sun at azimuth {sun['az_deg']:.2f} and elevation {sun['el_deg']:.2f} "
                  f"degrees, radius {sun['radius_px']:.2f} columns, peak {record['search']['peak_contrast']:.3g} "
                  f"times the median; painted {record['painted']['pixels']} pixels, removing "
                  f"{100 * record['painted']['removed_share']:.1f} % of the flux above the horizon; mean radiance "
                  f"{record['mean_radiance']:.4g}")
    done = counts["clear"] + counts["overcast"]
    refused_text = f" ({paths.joined(refused)})" if refused else ""
    skies_folder = paths.posix(m5_paths.m5_folder("assets", "skies"))
    paths.log_line(f"The M5 sky preparation (sky_var.py, Task 6) prepared {done} of {len(items)} skies of "
                   f"{paths.shown(record_path)} into {skies_folder}/<name>/ (sky.hdr and sky.json): "
                   f"{counts['clear']} clear, {counts['overcast']} overcast and {len(refused)} refused{refused_text}; "
                   "each clear sky's sun disc was found and painted out.")
    return 1 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
