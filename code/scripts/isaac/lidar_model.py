"""The LiDARs' parameter files, their beam tables and RTX attributes, the seeded noise of this project and the placement
of each return at its own time (M4 Task 10).

A parameter file in lidar_profiles/ describes one LiDAR: the three devices (vlp16, lms111, os0_32) from their data
sheets and the browser's three presets (ugv_3d, ugv_2d, drone_3d) with lidar.js's values. Isaac Sim's RTX LiDAR casts
the beams with its own noise turned off (omni_attributes); this module then adds the range noise and the drop-out at
grazing incidence from a seeded stream per sensor and sweep, so that a sweep repeats bit for bit.

Interface:
    FIELDS: the keys of a parameter file; RETURN_ARRAYS: {name: dtype} of a sweep's returns, beam order (channel,
        then column, ascending), misses kept with hit False and NaN points and ranges: points (K, 3) float32 in the
        sensor frame, ranges, channel (0-based in the file's elevation order), column, time_offset_s, cos_incidence,
        element, cls and hit.
    load(name) -> dict: lidar_profiles/<name>.json through paths.read_json.
    beam_table(prof) -> {elevations_deg (firing order), azimuths_deg}: the columns as lidar.js beamGeometry makes them
        (a full turn: round(360 / h_res) columns from -180 deg, +180 excluded; a sector: round(h_fov / h_res) + 1
        columns from -h_fov / 2 to +h_fov / 2).
    omni_attributes(prof) -> dict: the omni:sensor:Core attributes of the schema (scan pattern and rates, the emitter
        state s001, the ranges, the echo separation set to the near range, Isaac's noise all 0,
        skipDroppingInvalidPoints true); the aux output level is passed to Lidar(...) apart. The schema's echo
        separation (minDistBetweenEchosM) of 0.4 m left no return nearer than 0.4 m in the tour runs of 11 Dec
        2026. RTX's rotor frame (probe runs 2 and 3 of Task 12 and the SICK TiM781 tutorial): under
        rotationDirection CCW tick k fires at the Cartesian azimuth k * step - startAzimuthOffsetDeg, so the offset
        180 puts tick k on beam_table's column k; under CW (the file's rotation 'cw', the VLP-16 and the OS0-32, as
        the real devices turn; NVIDIA's VLS-128 tutorial; the final review of M4) tick k fires at 180 - k * step, rear,
        left, front, right, so column c is fired by tick (n - c) mod n. Every LiDAR is authored as a full turn (valid
        window 0 to 360 deg): in probe run 8 RTX's output of a 270 deg sector window left the 240 beams at its two
        ends unfired while a ring of walls stood all round, so a sector's beams are cut from the full turn's ticks; a
        clockwise sector is refused, since no probe run has shown RTX's valid window under CW.
    sector_first_tick(prof) -> int: the full turn's tick of a sector's column 0, ceil((180 - h_fov / 2 - 1e-4) /
        h_res) (180 for 270 deg at 0.25 deg), 0 for a full turn; a sector's column is the tick minus it.
    tick_of_column(prof, columns) -> int64 array, column_of_tick(prof, ticks) -> int64 array: the rotor tick that
        fires each beam_table column and its inverse, by the file's rotation (column + sector_first_tick, or the tick
        mod n, for 'ccw'; (-column) mod n for 'cw'); every map between ticks and columns goes through these two.
    noise_rng(tour_seed, sensor, sweep) -> numpy.random.Generator: default_rng([seed_for(tour_seed, 'lidar_' +
        sensor), sweep]).
    add_noise(returns, prof, rng) -> dict: a copy in which, in beam order, a hit whose |cos_incidence| lies below
        dropout_cos becomes a miss, then each remaining hit moves along its beam by a Gaussian error of its range's
        sigma (one standard normal per hit, in beam order), clamped to the range limits.
    per_return_pose(returns, sweep) -> dict: a copy with points_scene (K, 3), each return placed from the sensor's
        pose at t0 + its time_offset_s, interpolated in the sweep's rows (position linearly, attitude by slerp, which
        falls back to a normalised linear blend only below 1.5e-6 rad between rows); ValueError for a time outside
        the sweep. It suits returns cast from a moving pose; probe run 9 states which pose RTX casts them from.
It reads lidar_profiles/<name>.json, writes no file and imports numpy, jsnum and paths.
"""
from __future__ import annotations

import math
import os

import numpy as np

import jsnum
import paths

FIELDS = ("name", "device", "source", "scan_type", "rotation", "rate_hz", "h_fov_deg", "h_res_deg", "elevations_deg",
          "range_min_m", "range_max_m", "sigma", "dropout_cos", "mount", "vehicle", "assumptions")
ROTATIONS = ("ccw", "cw")      # seen from above with z up: counter-clockwise or clockwise
RETURN_ARRAYS = {"points": "float32", "ranges": "float64", "channel": "int32", "column": "int32",
                 "time_offset_s": "float64", "cos_incidence": "float64", "element": "int64", "cls": "int32",
                 "hit": "bool"}
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lidar_profiles")
CORE = "omni:sensor:Core:"
START_OFFSET_DEG = 180.0       # tick k fires at the Cartesian azimuth k * step - 180: beam_table's column k
WIDEN_DEG = 1e-4               # a sector's valid window widened at both ends (the SICK TiM781 tutorial)


def load(name: str) -> dict:
    """The parameter file of a LiDAR."""
    if not paths.is_plain(name):
        raise ValueError(f"{name!r} is not a plain LiDAR name")
    prof = paths.read_json(os.path.join(FOLDER, name + ".json"))
    if set(prof) != set(FIELDS) or prof["name"] != name:
        raise ValueError(f"lidar_profiles/{name}.json does not hold the fields {FIELDS}")
    if prof["rotation"] not in ROTATIONS:
        raise ValueError(f"lidar_profiles/{name}.json: rotation {prof['rotation']!r} is not one of {ROTATIONS}")
    return prof


def _clockwise(prof: dict) -> bool:
    """Whether the LiDAR turns clockwise; ValueError for a clockwise sector (module docstring)."""
    if prof["rotation"] not in ROTATIONS:
        raise ValueError(f"rotation {prof['rotation']!r} is not one of {ROTATIONS}")
    cw = prof["rotation"] == "cw"
    if cw and float(prof["h_fov_deg"]) < 360:
        raise ValueError(f"{prof['name']}: a clockwise sector is not supported (no probe run has shown RTX's valid "
                         f"window under CW)")
    return cw


def beam_table(prof: dict) -> dict:
    """The elevations and azimuths of the beams (module docstring)."""
    h_fov, h_res = float(prof["h_fov_deg"]), float(prof["h_res_deg"])
    if h_fov >= 360:
        columns = min(max(int(math.floor(jsnum.js_round(360 / h_res))), 1), 360000)
        step, az0 = 360 / columns, -180.0
    else:
        columns = min(max(int(math.floor(jsnum.js_round(h_fov / h_res) + 1)), 1), 360001)
        step = h_fov / (columns - 1) if columns > 1 else 0.0
        az0 = -h_fov / 2 if columns > 1 else 0.0
    return {"elevations_deg": [float(e) for e in prof["elevations_deg"]],
            "azimuths_deg": [az0 + a * step for a in range(columns)]}


def omni_attributes(prof: dict) -> dict:
    """The RTX LiDAR's schema attributes, Isaac's noise off (module docstring)."""
    table = beam_table(prof)
    n = len(table["elevations_deg"])
    direction = "CW" if _clockwise(prof) else "CCW"
    rate = int(prof["rate_hz"])
    ticks = int(round(360 / float(prof["h_res_deg"])))
    column_ns = 1e9 / (rate * ticks)
    att = {
        CORE + "scanType": "ROTARY", CORE + "rotationDirection": direction, CORE + "scanRateBaseHz": rate,
        "omni:sensor:tickRate": rate, CORE + "patternFiringRateHz": rate * ticks,
        CORE + "startAzimuthOffsetDeg": START_OFFSET_DEG,
        CORE + "validStartAzimuthDeg": 0.0, CORE + "validEndAzimuthDeg": 360.0,      # a full turn (docstring)
        CORE + "numberOfEmitters": n, CORE + "numberOfChannels": n,
        CORE + "emitterState:s001:azimuthDeg": [0.0] * n,
        CORE + "emitterState:s001:elevationDeg": table["elevations_deg"],
        CORE + "emitterState:s001:fireTimeNs": [int(round(k * column_ns / n)) for k in range(n)],
        CORE + "emitterState:s001:channelId": list(range(1, n + 1)),
        CORE + "nearRangeM": prof["range_min_m"], CORE + "farRangeM": prof["range_max_m"], CORE + "maxReturns": 1,
        # the schema's echo separation of 0.4 m left no return nearer than 0.4 m (11 Dec 2026): the near range instead
        CORE + "minDistBetweenEchosM": prof["range_min_m"],
        CORE + "minReflectance": 0.0, CORE + "minReflectionRangeM": prof["range_max_m"],
        CORE + "rayType": "IDEALIZED", CORE + "rangeAccuracyM": 0, CORE + "azimuthErrorMean": 0,
        CORE + "azimuthErrorStd": 0, CORE + "elevationErrorMean": 0, CORE + "elevationErrorStd": 0,
        CORE + "originErrorMean": [0.0, 0.0, 0.0], CORE + "originErrorStd": [0.0, 0.0, 0.0],
        CORE + "elementsCoordsType": "CARTESIAN", CORE + "outputFrameOfReference": "SENSOR",
        CORE + "outputMotionCompensationState": "NONCOMPENSATED", CORE + "accumulateOutputs": True,
        CORE + "instantLidar": False, CORE + "skipDroppingInvalidPoints": True,
    }
    return att


def sector_first_tick(prof: dict) -> int:
    """The full turn's tick of a sector's column 0 (module docstring)."""
    h_fov, step = float(prof["h_fov_deg"]), float(prof["h_res_deg"])
    if h_fov >= 360:
        return 0
    return int(math.ceil((START_OFFSET_DEG - h_fov / 2 - WIDEN_DEG) / step))


def tick_of_column(prof: dict, columns) -> np.ndarray:
    """The rotor tick that fires each beam_table column (module docstring)."""
    col = np.asarray(columns, np.int64)
    n = int(round(360 / float(prof["h_res_deg"])))
    if _clockwise(prof):
        return (-col) % n
    return col + sector_first_tick(prof)


def column_of_tick(prof: dict, ticks) -> np.ndarray:
    """beam_table's column of each rotor tick, the inverse of tick_of_column (module docstring)."""
    t = np.asarray(ticks, np.int64)
    n = int(round(360 / float(prof["h_res_deg"])))
    if _clockwise(prof):
        return (-t) % n
    if float(prof["h_fov_deg"]) >= 360:
        return t % n
    return t - sector_first_tick(prof)


def noise_rng(tour_seed: int, sensor: str, sweep: int) -> np.random.Generator:
    """The noise stream of one sweep of one sensor."""
    return np.random.default_rng([jsnum.seed_for(int(tour_seed), "lidar_" + sensor), int(sweep)])


def _sigma_of(ranges: np.ndarray, sigma) -> np.ndarray:
    out = np.empty_like(ranges)
    lo = -math.inf
    for up_to, s in sigma:
        hi = math.inf if up_to is None else float(up_to)
        sel = (ranges > lo) & (ranges <= hi)
        out[sel] = float(s)
        lo = hi
    return out


def add_noise(returns: dict, prof: dict, rng) -> dict:
    """Drop-out at grazing incidence, then range noise along the beam (module docstring)."""
    out = {k: np.array(v, copy=True) for k, v in returns.items()}
    hit = out["hit"].astype(bool)
    drop = hit & (np.abs(out["cos_incidence"]) < float(prof["dropout_cos"]))
    hit &= ~drop
    r = out["ranges"].astype(np.float64)
    pts = out["points"].astype(np.float64)
    idx = np.nonzero(hit)[0]
    n = rng.standard_normal(len(idx))
    sig = _sigma_of(r[idx], prof["sigma"])
    new_r = np.clip(r[idx] + sig * n, float(prof["range_min_m"]), float(prof["range_max_m"]))
    scale = new_r / r[idx]
    pts[idx] = pts[idx] * scale[:, None]
    r[idx] = new_r
    r[~hit] = math.nan
    pts[~hit] = math.nan
    out["hit"], out["ranges"], out["points"] = hit, r, pts.astype(returns["points"].dtype)
    return out


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    d = float(q0 @ q1)
    if d < 0.0:
        q1, d = -q1, -d
    if d > 1.0 - 1e-12:                          # below about 1.5e-6 rad apart: the blend is exact to 1e-18
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    s = math.sin(th)
    return (math.sin((1 - u) * th) * q0 + math.sin(u * th) * q1) / s


def _rot(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def per_return_pose(returns: dict, sweep: dict) -> dict:
    """Each return placed from the sensor's pose at its own time (module docstring)."""
    rows = np.asarray(sweep["poses"], float)
    t0, t1 = float(sweep["t0"]), float(sweep["t1"])
    times = t0 + np.asarray(returns["time_offset_s"], float)
    if np.any(times < rows[0, 0] - 1e-12) or np.any(times > rows[-1, 0] + 1e-12) or np.any(times > t1 + 1e-12):
        raise ValueError("a return's time lies outside its sweep")
    pts = np.asarray(returns["points"], float)
    hit = np.asarray(returns["hit"], bool)
    scene = np.full((len(pts), 3), math.nan)
    for k in np.nonzero(hit)[0]:
        t = min(max(float(times[k]), rows[0, 0]), rows[-1, 0])
        j = min(max(int(np.searchsorted(rows[:, 0], t, side="right")) - 1, 0), len(rows) - 2)
        ta, tb = rows[j, 0], rows[j + 1, 0]
        u = 0.0 if tb == ta else (t - ta) / (tb - ta)
        p = rows[j, 1:4] + u * (rows[j + 1, 1:4] - rows[j, 1:4])
        q = _slerp(rows[j, 4:8], rows[j + 1, 4:8], u)
        scene[k] = p + _rot(q) @ pts[k]
    out = dict(returns)
    out["points_scene"] = scene
    return out
