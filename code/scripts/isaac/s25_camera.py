"""The Galaxy S25 camera of M5 (M5 Task 2): auto exposure with the profile of the S25's main camera and an exposure
split that takes the profile's base ISO.

The site videos were recorded with a Samsung Galaxy S25 at 60 fps. PROFILE has the keys of profiles.SENSORS['exposure']
(M4's generic camera) with the values of the S25's main (wide) camera, the camera behind 1x: f/1.8, at most 1/60 s per
frame at 60 fps, ISO 50 to 3200, and the range above the sunlit exposure that M4's derivation gives for them, 12.041
stops (sunny 16 at ISO 100 down to f/1.8, 1/60 s and ISO 3200). The key, delta, the range below and the time constant
keep M4's values. SOURCES gives each value's source, by claim number where the S25 research
(.superpowers/sdd/2026-12-10-isaac-m4-vehicles-sensors/s25-camera-research.json) has a claim for it and otherwise with
the statement that it has none; ASSUMPTIONS names the values that no S25 source gives or that only weak sources give.

auto_exposure.metered_scale and auto_exposure.smooth are used unchanged with PROFILE, and the meter's reference stays
the browser sun (auto_exposure.sunlit_scale). auto_exposure.split takes the time N^2 / 2^EV100 at the base ISO, which
is right only for a base of ISO 100; split here takes t = N^2 (100 / S_base) / 2^EV100 and, when t is longer than
t_max_s, holds t_max_s and raises the gain to S = 100 N^2 / (t 2^EV100), at most iso_max. Still frames are metered one
by one. The samples of a tour are smoothed in time with tau_s only while they are consecutive camera samples, that is
with gaps of at most 1.5 / sample_hz; a sample after a longer gap starts a new run and keeps its own metered value, so
a plan that takes samples seconds apart has each sample metered alone, and no frame outside the plan is rendered for
smoothing. profiles.py, readouts.py and auto_exposure.py stay unchanged, and M4 keeps the generic camera it ran with.

Interface:
    PROFILE: dict, the keys of profiles.SENSORS['exposure'] with the S25's values.
    SOURCES: dict[str, str], each key of PROFILE mapped to its source, by claim number where the S25 research has one.
    ASSUMPTIONS: frozenset[str], the keys of PROFILE marked as assumptions.
    split(scale, elevation_deg) -> {t_s, iso, f_number, ev100}: EV100 = log2(16^2 100) - log2(scale / sunlit), then
        the time and the gain above; ValueError for a scale that is not positive and finite.
    meter_still(rgb_linear, sky_mask, elevation_deg) -> float: auto_exposure.metered_scale with PROFILE on the relative
        luminance of the pixels that are not sky (sky_mask false); ValueError when such a pixel is not finite.
    meter_tour(scales, times, sample_hz) -> list[float]: auto_exposure.smooth with tau_s over each run of consecutive
        samples, the samples in time order; ValueError for lists of different lengths, times that do not increase or
        are not finite, a scale that is not positive and finite, or a sample rate that is not positive and finite.
    CODE_FILES: this module and the scripts/isaac modules that it imports.
The module imports math, numpy and auto_exposure, and no engine; it reads and writes no file.
"""
from __future__ import annotations

import math

import numpy as np

import auto_exposure

CODE_FILES = ("s25_camera.py", "auto_exposure.py", "camera.py", "encode.py", "jsnum.py", "labels.py", "look.py",
              "paths.py")                     # this module and the scripts/isaac modules that it imports

_F_NUMBER = 1.8
_T_MAX_S = 1 / 60
_ISO_MAX = 3200.0
_DARKEST_EV100 = math.log2(_F_NUMBER ** 2 / _T_MAX_S) - math.log2(_ISO_MAX / 100)    # f/1.8, 1/60 s and ISO 3200

PROFILE = {
    "key": 0.18,
    "delta": 1e-6,
    "stops_below": 2.0,
    "stops_above": round(auto_exposure.SUNNY_EV100 - _DARKEST_EV100, 3),
    "tau_s": 0.5,
    "f_number": _F_NUMBER,
    "t_max_s": _T_MAX_S,
    "iso_base": 50.0,
    "iso_max": _ISO_MAX,
}

SOURCES = {
    "key": ("Reinhard et al. 2002: the key value of the log-average luminance, kept from M4's generic camera; Samsung "
            "publishes no metering target and no claim of s25-camera-research.json gives one, an assumption"),
    "delta": ("Reinhard et al. 2002: the small value of the log-average luminance, kept from M4's generic camera; a "
              "guard of the formula rather than a value of the camera, so no claim of s25-camera-research.json "
              "applies"),
    "stops_below": ("the range below the sunlit exposure, kept from M4's generic camera; no claim of "
                    "s25-camera-research.json gives the S25's shortest video exposure or lowest video ISO (claim 99 "
                    "gives 1/11,977 s to third-party apps on an S25 Ultra, claim 97 an automatic ISO of 12 on an S24 "
                    "Ultra), an assumption"),
    "stops_above": ("derived as SUNNY_EV100 - (log2(f_number^2 / t_max_s) - log2(iso_max / 100)) to three decimals, "
                    "M4's derivation of its 12.737 stops with the S25's values: sunny 16 at ISO 100 down to f/1.8, "
                    "1/60 s and ISO 3200 (claims 12, 92 and 96; iso_max is marked as an assumption)"),
    "tau_s": ("the time constant of auto exposure, kept from M4's generic camera; Samsung publishes none and no claim "
              "of s25-camera-research.json gives one (M4's gap research, gap-sources-research.json, found none from "
              "any maker, test laboratory or standard), an assumption"),
    "f_number": ("claim 12 (Samsung Newsroom: the S25's 50 MP wide camera at F1.8; the same in claims 52 and 84), the "
                 "camera behind 1x (claim 42)"),
    "t_max_s": ("claim 92 (Android's frame duration rule: one frame's exposure lasts at most the frame, about 1/60 s "
                "at a held 60 fps; derived, not a Samsung statement) and claim 93 (1/60 s as the longest Pro Video "
                "shutter at 60 fps on an S24 Ultra, a user report), at the 60 fps of the site videos' container "
                "metadata; Auto FPS may lower the frame rate in low light (claim 89), which this profile leaves out"),
    "iso_base": ("claims 107 and 109 (ISO 50 as the lowest Pro mode ISO of recent Galaxy flagships and of Galaxy "
                 "cameras with no model named, low confidence, no S25 statement) and claim 96 (a manual Pro Video ISO "
                 "from 50 on an S24 Ultra, a user report), an assumption"),
    "iso_max": ("claim 96 (a manual Pro Video ISO up to 3200 on an S24 Ultra, a user report), with claims 98, 101 and "
                "104 (ISO 3200 the highest for third-party apps on an S25 Ultra and on the S24's main camera) and "
                "claim 112 (Samsung's Pro mode ceiling of ISO 3200 since One UI 2.0 on the S10 and Note10); claim 97 "
                "reports an automatic ISO up to 8000 on an S24 Ultra, an assumption"),
}

ASSUMPTIONS = frozenset({"iso_base", "iso_max", "stops_below", "tau_s", "key"})


def split(scale: float, elevation_deg: float) -> dict:
    """Exposure time, gain, f-number and EV100 of a scale at the profile's base ISO (module docstring); ValueError for
    a scale that is not positive and finite."""
    s = float(scale)
    if not (math.isfinite(s) and s > 0):
        raise ValueError(f"split needs a positive finite scale, not {scale!r}")
    ev = auto_exposure.SUNNY_EV100 - math.log2(s / auto_exposure.sunlit_scale(elevation_deg))
    n = PROFILE["f_number"]
    t = n * n * (100.0 / PROFILE["iso_base"]) / 2 ** ev
    iso = PROFILE["iso_base"]
    if t > PROFILE["t_max_s"]:
        t = PROFILE["t_max_s"]
        iso = min(100.0 * n * n / (t * 2 ** ev), PROFILE["iso_max"])
    return {"t_s": t, "iso": iso, "f_number": n, "ev100": ev}


def meter_still(rgb_linear, sky_mask, elevation_deg: float) -> float:
    """The metered scale of one frame: auto_exposure.metered_scale with PROFILE on the relative luminance of the pixels
    that are not sky (sky_mask false); ValueError when such a pixel is not finite."""
    y = auto_exposure.luminance(rgb_linear)
    not_sky = ~np.asarray(sky_mask, bool)
    bad = int(np.count_nonzero(~np.isfinite(y[not_sky])))
    if bad:
        raise ValueError(f"meter_still: {bad} pixels that are not sky are not finite")
    return auto_exposure.metered_scale(y, not_sky, elevation_deg, PROFILE)


def meter_tour(scales: list[float], times: list[float], sample_hz: float) -> list[float]:
    """The exposure of a tour's samples in time order (module docstring): auto_exposure.smooth with tau_s over each run
    of samples whose gaps are at most 1.5 / sample_hz, each run starting at its own metered value."""
    m = [float(s) for s in scales]
    t = [float(x) for x in times]
    hz = float(sample_hz)
    if len(m) != len(t):
        raise ValueError(f"meter_tour: {len(m)} scales against {len(t)} times")
    if not (math.isfinite(hz) and hz > 0):
        raise ValueError(f"meter_tour needs a positive finite sample rate, not {sample_hz!r}")
    if not all(math.isfinite(s) and s > 0 for s in m):
        raise ValueError("meter_tour needs scales that are positive and finite")
    if not all(math.isfinite(x) for x in t) or any(b <= a for a, b in zip(t, t[1:])):
        raise ValueError("meter_tour needs finite times that increase")
    gap = 1.5 / hz
    out, start = [], 0
    for k in range(1, len(t) + 1):
        if k == len(t) or t[k] - t[k - 1] > gap:
            out += auto_exposure.smooth(m[start:k], t[start:k], PROFILE["tau_s"])
            start = k
    return out
