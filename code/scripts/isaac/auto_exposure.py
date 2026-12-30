"""Auto exposure (M4 Task 14): an engine-free step after Isaac Sim's fixed-exposure HDR images.

The meter follows the reflected-light rule of ISO 2720 (N^2 / t = L S / K), which assumes that a scene averages to a
middle grey. The light kept from M2 is in the browser's units, so the meter works on relative luminance and scales each
image so that the frame's log-average luminance (sky left out) maps to the key 0.18 of photographic tone reproduction
(Reinhard et al. 2002). The scale may lie from 2 stops below to 12.737 stops above the exposure of a sunlit scene under
the draw's sun: a sunlit mid-grey surface facing the sun reaches the key at the scale pi / (I(el) Y(sun colour)), and
12.737 stops is the range from the sunny-16 exposure (EV100 = log2(16^2 100)) to a generic camera's longest time of
1/30 s at f/2.0 and ISO 3200. Over a tour the exposure follows the metered value with the time constant tau in log2.
Only the brightness changes; the image is made by encode.post_rgb at the scale, so the HDR is scaled once.

Interface:
    luminance(rgb) -> float64: 0.2126 R + 0.7152 G + 0.0722 B of the last axis's first three values.
    log_average(y, mask) -> float: exp of the mean of log(delta + y) over the mask (the pixels that are not sky).
    sunlit_scale(elevation_deg) -> float: pi / (look.sun_intensity(el) * luminance(look.sun_colour(el))).
    metered_scale(y, mask, elevation_deg, prof) -> float: key / log_average, clamped to [sunlit 2^-stops_below,
        sunlit 2^stops_above].
    smooth(scales, times, tau) -> list: in log2, s_k = s_(k-1) + (1 - exp(-(t_k - t_(k-1)) / tau)) (m_k - s_(k-1)), the
        first value the metered one.
    split(scale, elevation_deg, prof) -> {t_s, iso, f_number, ev100}: EV100 = log2(16^2 100) - log2(scale / sunlit); at
        f/2.0 the time N^2 / 2^EV100 at ISO 100 up to t_max_s, then the gain 100 N^2 / (t 2^EV100) up to iso_max.
    expose(hdr, sem, depth_m, scale, record) -> uint8 (H, W, 3): encode.post_rgb with the record's pose and sun.
prof is profiles.SENSORS['exposure'] (key, delta, stops_below, stops_above, tau_s, f_number, t_max_s, iso_base,
iso_max). The module imports numpy, encode and look, and no engine.
"""
from __future__ import annotations

import math

import numpy as np

import encode
import look

SUNNY_EV100 = math.log2(16 ** 2 * 100)


def luminance(rgb) -> np.ndarray:
    """Relative luminance of linear colours (the last axis's first three values)."""
    c = np.asarray(rgb, np.float64)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def log_average(y, mask, delta: float = 1e-6) -> float:
    """exp of the mean of log(delta + y) over the mask."""
    v = np.asarray(y, np.float64)[np.asarray(mask, bool)]
    if v.size == 0:
        raise ValueError("the meter needs at least one pixel that is not sky")
    return float(np.exp(np.mean(np.log(delta + v))))


def sunlit_scale(elevation_deg: float) -> float:
    """The scale that brings a sunlit mid-grey surface facing the sun to the key 0.18."""
    return math.pi / (look.sun_intensity(elevation_deg) * float(luminance(np.array(look.sun_colour(elevation_deg)))))


def metered_scale(y, mask, elevation_deg: float, prof: dict) -> float:
    """The meter's scale, clamped to the camera's range around the sunlit scale."""
    sunlit = sunlit_scale(elevation_deg)
    scale = float(prof["key"]) / log_average(y, mask, float(prof["delta"]))
    lo = sunlit * 2 ** -float(prof["stops_below"])
    hi = sunlit * 2 ** float(prof["stops_above"])
    return min(max(scale, lo), hi)


def smooth(scales, times, tau: float) -> list:
    """The exposure following the metered scales with the time constant tau, in log2."""
    out = []
    s = None
    prev_t = None
    for m, t in zip(scales, times):
        lm = math.log2(float(m))
        if s is None:
            s = lm
            out.append(float(m))                        # the first value is the metered one itself
        else:
            s = s + (1 - math.exp(-(float(t) - prev_t) / float(tau))) * (lm - s)
            out.append(2 ** s)
        prev_t = float(t)
    return out


def split(scale: float, elevation_deg: float, prof: dict) -> dict:
    """Exposure time, gain, f-number and EV100 of a scale (module docstring)."""
    ev = SUNNY_EV100 - math.log2(float(scale) / sunlit_scale(elevation_deg))
    n = float(prof["f_number"])
    base = float(prof["iso_base"])
    t = n * n / 2 ** ev
    iso = base
    if t > float(prof["t_max_s"]):
        t = float(prof["t_max_s"])
        iso = min(base * n * n / (t * 2 ** ev), float(prof["iso_max"]))
    return {"t_s": t, "iso": iso, "f_number": n, "ev100": ev}


def expose(hdr, sem, depth_m, scale: float, record: dict) -> np.ndarray:
    """The 8-bit image at the scale: encode.post_rgb with the record's pose and sun."""
    sun = record["sun"]
    return encode.post_rgb(hdr, sem, depth_m, record["pose"], float(sun["sun_elevation"]), float(sun["sun_azimuth"]),
                           float(scale))
