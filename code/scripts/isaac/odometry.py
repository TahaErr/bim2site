"""Odometry and path length (M4 Task 9): the browser's Odometry ported bit for bit, and the device odometry of the
two-part model in the M4 design's section 8.7.

The browser profile keeps sensors.js Odometry: each reset draws a scale error (1 % sigma) and a yaw-rate bias
(0.004 rad/s sigma), and each ground step draws a speed error (2 %) and a yaw-rate error (0.01 rad/s); the drone counts
its path length. The device profile is the standard two-part model of wheel odometry. Its systematic part holds a
scale error and a difference between the effective wheel diameters (Borenstein and Feng 1996), drawn once for the
robot from its platform seed, and a track factor (Mandow et al. 2007) in two parts: the robot's part, drawn once from
the platform seed, times a tour's part drawn for each tour (the user's split of 11 Dec 2026). The tour's effective
track is track_factor times Clearpath's while the odometry divides by Clearpath's. Its random part (Chong and Kleeman
1997, one coefficient for both sides as Martinelli et al. 2007) gives each side an error of variance kappa_m times
that side's travel, so it does not depend on the step length and is zero while the wheels stand. A positive diameter
difference makes the right side read long, that is, the effective wheel diameter of the right side is the smaller.

Interface:
    gauss(rng) -> float: sensors.js gauss (u = rng() drawn again while 0, the cosine branch only, no spare).
    Odometry(rng): reset(x, y, yaw), step_ground(v, w, dt), step_path(d); fields x, y, yaw, dist, scale, bias.
    browser_record(content, seed) -> record
        the robot: Odometry(mulberry32(seed)) reset at the exact start and stepped with each 0.05 s step's command;
        arrays t, x, y, yaw, dist, pos_err, one row for the reset at t[0] and one for the end of step i at
        t[10 (i + 1)];
        meta seed_root 'odometry_browser', seed, and the reset's scale and bias. The drone: the path length by
        step_path over the samples (jsmath.js_hypot_n), arrays t and dist, meta {}.
    platform_errors(prof) -> {scale, diameter_diff, robot_track_factor}
        g = numpy.random.default_rng([seed_for(platform_seed, 'odometry_platform')]).standard_normal(3): scale =
        1 + scale_sigma g[0], diameter_diff = diameter_sigma g[1] (the values of the draw of two before the split) and
        robot_track_factor = track_mean + track_robot_sigma g[2], not clipped.
    device_params(prof, rng) -> {scale, diameter_diff, robot_track_factor, track_factor, kappa_m, track_m}
        the platform errors and track_factor = robot_track_factor (1 + track_tour_sigma g) with g =
        rng.standard_normal(), clipped to track_clip.
    side_travel(content) -> (left, right): each side's travel per sample interval for Clearpath's effective track,
        the wheel radius times the trapezoid of the wheel speeds (exact, the speeds are linear within each step).
    device_increments(ds_left, ds_right, params, rng) -> (ds, dyaw): the measured centre travel and heading increment.
    integrate(x0, y0, yaw0, ds, dyaw) -> (x, y, yaw): exact arcs, the midpoint rule where |dyaw| < 1e-6 rad.
    device_record(content, prof, seed) -> record
        the robot: arrays t, x, y, yaw, dist (the cumulative true centre travel), pos_err; meta seed_root
        'odometry_device', seed [seed_for(seed, 'odometry_device')], platform_seed_root 'odometry_platform',
        platform_seed [seed_for(platform_seed, 'odometry_platform')], the values used and diameter_diff_sign. The
        drone: the path length as browser_record gives it.
    umbmark(params, side_m=4.0, n=400, m=200, scale=1.0) -> dict: Borenstein and Feng's square test without noise,
        with the scale from the argument (1, as they calibrate it first; params' own scale is not read): per run
        ('cw', 'ccw') the end errors x, y and yaw (wrapped to (-pi, pi]), e_max, a, gamma, track_factor_rec =
        1 + 2 a / pi and diameter_diff_rec = gamma track_m / side_m.
It reads and writes no file; it imports jsmath, jsnum and trajectory.
"""
from __future__ import annotations

import math

import numpy as np

import jsmath
import jsnum
import trajectory

SIGN = ("a positive diameter difference makes the right side read long, that is, the effective wheel diameter of the "
        "right side is the smaller")


# ---------------------------------------------------------------------------------------------------- the browser

def gauss(rng) -> float:
    """sensors.js gauss."""
    u = 0.0
    while u == 0:
        u = rng()
    return math.sqrt(-2 * jsmath.js_log(u)) * jsnum.js_cos(2 * math.pi * rng())


class Odometry:
    """sensors.js Odometry, with its draw order."""

    def __init__(self, rng):
        self.rng = rng
        self.reset(0, 0, 0)

    def reset(self, x, y, yaw) -> None:
        self.x, self.y, self.yaw, self.dist = x, y, yaw, 0
        self.scale = 1 + 0.01 * gauss(self.rng)
        self.bias = 0.004 * gauss(self.rng)

    def step_ground(self, v, w, dt) -> None:
        if not dt > 0:
            return
        vm = v * self.scale * (1 + 0.02 * gauss(self.rng))
        wm = w + self.bias + 0.01 * gauss(self.rng)
        self.yaw += wm * dt
        self.x += vm * jsnum.js_cos(self.yaw) * dt
        self.y += vm * jsnum.js_sin(self.yaw) * dt
        self.dist += abs(v) * dt

    def step_path(self, d) -> None:
        if d > 0 and math.isfinite(d):
            self.dist += d


def _path_record(content) -> dict:
    a = content["arrays"]
    p = a["p"]
    odo_dist = 0.0
    dist = [0.0]
    for k in range(1, len(p)):
        d = jsmath.js_hypot_n(float(p[k, 0] - p[k - 1, 0]), float(p[k, 1] - p[k - 1, 1]),
                              float(p[k, 2] - p[k - 1, 2]))
        if d > 0 and math.isfinite(d):
            odo_dist += d
        dist.append(odo_dist)
    return {"arrays": {"t": np.array(a["t"], np.float64), "dist": np.array(dist, np.float64)}, "meta": {}}


def browser_record(content, seed: int) -> dict:
    """The page's odometry along the tour (module docstring)."""
    meta, a = content["meta"], content["arrays"]
    if meta["vehicle"] != "robot":
        return _path_record(content)
    odo = Odometry(jsnum.mulberry32(seed))
    x0, y0, psi0 = (float(v) for v in meta["start"])
    odo.reset(x0, y0, psi0)
    scale, bias = odo.scale, odo.bias
    dt = float(meta["profile"]["dt"])
    per = int(round(trajectory.SAMPLE_HZ * dt))
    t, p = a["t"], a["p"]
    rows = []

    def row(k):
        rows.append((float(t[k]), odo.x, odo.y, odo.yaw, float(odo.dist),
                     jsnum.js_hypot(odo.x - float(p[k, 0]), odo.y - float(p[k, 1]))))

    row(0)
    for i, (v, w) in enumerate(a["cmd"]):
        odo.step_ground(float(v), float(w), dt)
        row(per * (i + 1))
    cols = np.array(rows, np.float64).reshape(-1, 6)
    return {"arrays": {name: cols[:, j] for j, name in enumerate(("t", "x", "y", "yaw", "dist", "pos_err"))},
            "meta": {"seed_root": "odometry_browser", "seed": int(seed), "scale": scale, "bias": bias}}


# ----------------------------------------------------------------------------------------------------- the device

def platform_errors(prof) -> dict:
    """The robot's own scale error, diameter difference and part of the track factor (module docstring)."""
    odo = prof["odometry"]
    g = np.random.default_rng([jsnum.seed_for(int(odo["platform_seed"]), "odometry_platform")]).standard_normal(3)
    return {"scale": 1.0 + float(odo["scale_sigma"]) * float(g[0]),
            "diameter_diff": float(odo["diameter_sigma"]) * float(g[1]),
            "robot_track_factor": float(odo["track_mean"]) + float(odo["track_robot_sigma"]) * float(g[2])}


def device_params(prof, rng) -> dict:
    """The platform errors, the tour's track factor and the profile's kappa_m and track (module docstring)."""
    odo = prof["odometry"]
    pe = platform_errors(prof)
    g = float(rng.standard_normal())
    lo, hi = (float(v) for v in odo["track_clip"])
    tf = min(max(pe["robot_track_factor"] * (1.0 + float(odo["track_tour_sigma"]) * g), lo), hi)
    wheel = prof["wheel"]
    return {"scale": pe["scale"], "diameter_diff": pe["diameter_diff"],
            "robot_track_factor": pe["robot_track_factor"], "track_factor": tf,
            "kappa_m": float(odo["kappa_m"]), "track_m": wheel["separation"] * wheel["multiplier"]}


def side_travel(content) -> tuple[np.ndarray, np.ndarray]:
    """Each side's travel per sample interval for Clearpath's effective track (module docstring)."""
    a = content["arrays"]
    r = float(content["meta"]["profile"]["wheel"]["radius"])
    w = np.asarray(a["wheel"], float)
    dt = np.diff(np.asarray(a["t"], float))
    left = r * ((w[:-1, 0] + w[1:, 0]) / 2 * dt)
    right = r * ((w[:-1, 1] + w[1:, 1]) / 2 * dt)
    return left, right


def device_increments(ds_left, ds_right, params, rng) -> tuple[np.ndarray, np.ndarray]:
    """The measured centre travel and heading increment of each interval (module docstring)."""
    l_in = np.asarray(ds_left, float)
    r_in = np.asarray(ds_right, float)
    c = (l_in + r_in) / 2
    h = (r_in - l_in) / 2
    tf = float(params["track_factor"])
    left = c - tf * h
    right = c + tf * h
    n = rng.standard_normal((len(l_in), 2))
    k, s, d = float(params["kappa_m"]), float(params["scale"]), float(params["diameter_diff"])
    ml = s * (1 - d / 2) * left + np.sqrt(k * np.abs(left)) * n[:, 0]
    mr = s * (1 + d / 2) * right + np.sqrt(k * np.abs(right)) * n[:, 1]
    return (ml + mr) / 2, (mr - ml) / float(params["track_m"])


def integrate(x0, y0, yaw0, ds, dyaw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pose at the start and after each increment (module docstring)."""
    n = len(ds)
    xs, ys, yaws = np.empty(n + 1), np.empty(n + 1), np.empty(n + 1)
    x, y, th = float(x0), float(y0), float(yaw0)
    xs[0], ys[0], yaws[0] = x, y, th
    for k in range(n):
        a, b = float(ds[k]), float(dyaw[k])
        if abs(b) < 1e-6:
            x += a * math.cos(th + b / 2)
            y += a * math.sin(th + b / 2)
        else:
            r = a / b
            x += r * (math.sin(th + b) - math.sin(th))
            y -= r * (math.cos(th + b) - math.cos(th))
        th += b
        xs[k + 1], ys[k + 1], yaws[k + 1] = x, y, th
    return xs, ys, yaws


def device_record(content, prof, seed: int) -> dict:
    """The device odometry along the tour (module docstring)."""
    meta, a = content["meta"], content["arrays"]
    if meta["vehicle"] != "robot":
        return _path_record(content)
    s = jsnum.seed_for(seed, "odometry_device")
    rng = np.random.default_rng([s])
    params = device_params(prof, rng)
    left, right = side_travel(content)
    ds, dyaw = device_increments(left, right, params, rng)
    x0, y0, psi0 = (float(v) for v in meta["start"])
    x, y, yaw = integrate(x0, y0, psi0, ds, dyaw)
    dist = np.concatenate([[0.0], np.cumsum((left + right) / 2)])
    p = a["p"]
    pos_err = np.hypot(x - p[:, 0], y - p[:, 1])
    platform = [jsnum.seed_for(int(prof["odometry"]["platform_seed"]), "odometry_platform")]
    return {"arrays": {"t": np.array(a["t"], np.float64), "x": x, "y": y, "yaw": yaw, "dist": dist,
                       "pos_err": pos_err},
            "meta": {"seed_root": "odometry_device", "seed": [s], "platform_seed_root": "odometry_platform",
                     "platform_seed": platform, **params, "diameter_diff_sign": SIGN}}


def _wrap_pi(e: float) -> float:
    e = math.remainder(e, 2.0 * math.pi)
    return math.pi if e == -math.pi else e


def umbmark(params, side_m=4.0, n=400, m=200, scale=1.0) -> dict:
    """Borenstein and Feng's square test of the systematic errors (module docstring)."""
    p = {"scale": float(scale), "diameter_diff": float(params["diameter_diff"]),
         "track_factor": float(params["track_factor"]), "kappa_m": 0.0, "track_m": float(params["track_m"])}
    out = {}
    for name, direction in (("cw", -1.0), ("ccw", 1.0)):
        psi = direction * math.pi / 2
        t = p["track_m"] * (psi / m) / 2
        dsl, dsr = [], []
        for _ in range(4):
            dsl += [side_m / n] * n
            dsr += [side_m / n] * n
            dsl += [-t] * m
            dsr += [t] * m
        ds, dyaw = device_increments(np.array(dsl), np.array(dsr), p, np.random.default_rng(0))
        x, y, yaw = integrate(0.0, 0.0, 0.0, ds, dyaw)
        out[name] = {"x": float(x[-1]), "y": float(y[-1]), "yaw": _wrap_pi(float(yaw[-1]) - 4 * psi)}
    a = (out["cw"]["x"] + out["ccw"]["x"]) / (4 * side_m)
    gamma = (out["ccw"]["x"] - out["cw"]["x"]) / (4 * side_m)
    out.update({"e_max": max(math.hypot(out[r]["x"], out[r]["y"]) for r in ("cw", "ccw")), "a": a, "gamma": gamma,
                "track_factor_rec": 1 + 2 * a / math.pi, "diameter_diff_rec": gamma * p["track_m"] / side_m})
    return out
