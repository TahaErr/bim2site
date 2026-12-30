"""The depth model of the Intel RealSense D455 on the robot (M4 Task 13).

The depth image comes from Isaac Sim's depth annotator of the true geometry at the D455's resolution and field of
view; this module gives its pinhole intrinsics and adds the stereo error. An active stereo camera's depth error grows
with the square of the depth (the error of the disparity times z^2 / (f b)); the scale is set by the data sheet's
figure of at most 2 % RMS at 4 m, so sigma(z) = 0.02 * 4 / 4^2 * z^2 = 0.005 z^2. A pixel whose true depth lies
below the minimum distance of 0.52 m, beyond the range of 6 m or is not finite holds 0, as the camera reports no depth.

Interface:
    intrinsics(prof) -> {width 1280, height 720, fx = fy = (width / 2) / tan(hfov / 2), cx, cy}
    sigma(z) -> 0.005 z^2 (from prof's rms_at_4m: rms_at_4m * 4 / 4^2 z^2)
    rng(tour_seed, frame) -> numpy.random.default_rng([seed_for(tour_seed, 'd455'), frame])
    apply(depth, prof, rng) -> float32: the depth plus a Gaussian error of sigma(z) per pixel (one standard normal per
        pixel in row-major order), 0 outside [min_m, max_m] (compared in the image's own precision, so that a
        float32 depth of 0.52 counts) or where the depth is not finite.
The module imports only numpy, math and jsnum.
"""
from __future__ import annotations

import math

import numpy as np

import jsnum

RMS_AT_M = 4.0


def intrinsics(prof: dict) -> dict:
    """The D455 depth stream's pinhole intrinsics."""
    w, h = int(prof["width"]), int(prof["height"])
    f = (w / 2) / math.tan(math.radians(float(prof["hfov_deg"]) / 2))
    return {"width": w, "height": h, "fx": f, "fy": f, "cx": w / 2, "cy": h / 2}


def sigma(z, prof: dict | None = None) -> np.ndarray:
    """The stereo error's standard deviation at depth z (0.005 z^2 for the D455)."""
    rms = 0.02 if prof is None else float(prof["rms_at_4m"])
    return (rms * RMS_AT_M / RMS_AT_M ** 2) * np.square(np.asarray(z, np.float64))


def rng(tour_seed: int, frame: int) -> np.random.Generator:
    """The noise stream of one depth frame of a tour."""
    return np.random.default_rng([jsnum.seed_for(int(tour_seed), "d455"), int(frame)])


def apply(depth, prof: dict, generator) -> np.ndarray:
    """The depth with the D455's stereo error, 0 outside its range (module docstring)."""
    raw = np.asarray(depth)
    kind = raw.dtype if raw.dtype.kind == "f" else np.dtype(np.float64)
    z = raw.astype(np.float64)
    n = generator.standard_normal(z.shape)
    lo, hi = np.array(prof["min_m"], kind), np.array(prof["max_m"], kind)     # the limits in the image's precision
    valid = np.isfinite(raw) & (raw >= lo) & (raw <= hi)
    out = np.where(valid, z + sigma(np.where(valid, z, 0.0), prof) * n, 0.0)
    return out.astype(np.float32)
