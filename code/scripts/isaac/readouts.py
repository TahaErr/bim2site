"""The browser's read-out values (M4 Task 16), computed for every sample of their own source: the trajectory's samples
(speed, height, gimbal angle, path length and the robot's position error), the camera frames (the element under the
crosshair) and the LiDAR sweeps (the return count, the point map's size and the nearest obstacle with its sector).

The rules are the page's (map sensors-browser 19 to 21). The robot's speed is its forward speed; in the browser
profile a step boundary shows the command of the step before (robot.py's log, pre-flight ruling M8). The drone's speed
is its horizontal speed, its height the height above the floor top of the last storey whose floor top lies at most
0.05 m above it, and its gimbal angle the camera's pitch, positive up; the robot's height is its camera's height above
its floor and its gimbal angle 0 (the level camera). The path length and the position error come from the odometry
record: sample for sample from the device record and the drone's records, and from the robot's browser record by
index, sample k taking row k // 10, the latest row (the reset or a step end). The crosshair reads the flat pass's
labels and depth at the image centre, on the true geometry, so the page's front-side raycaster is not copied.

Interface:
    per_sample(content, odo, prof) -> record {arrays t, speed, height, gimbal_deg, path_len and for the robot pos_err;
        meta {}} (the readouts draw nothing).
    crosshair(sem, inst, depth, ids) -> {element, role, state, distance_m, cls} at pixel (H // 2, W // 2); ids maps an
        instance id to {element, role, state}; None for an instance without an entry or a depth that is not finite.
    per_sweep(sweep, pose, floor_top, pmap, prof) -> {returns, map_size, nearest_m, sector}: the sweep's hits (its
        points_scene, element ids) added to the point map (pmap None: nothing added and map_size None), and
        pointmap.nearest_obstacle with the profile's radius.
The page fills the point map from the 3D LiDAR's sweeps only (the 2D scan is posted with toMap false) and shows the
nearest obstacle and its sector from the 2D LiDAR's sweeps only, on the ground robot only: a caller passes the point
map with the 3D sweeps and None with the 2D sweeps, and reads nearest_m and sector from the 2D sweeps alone. It
imports numpy, pointmap and trajectory and reads and writes no file.
"""
from __future__ import annotations

import math

import numpy as np

import pointmap
import trajectory


def per_sample(content: dict, odo: dict, prof: dict) -> dict:
    """The read-outs on the trajectory's samples (module docstring)."""
    meta, a = content["meta"], content["arrays"]
    t = np.array(a["t"], np.float64)
    n = len(t)
    per = int(round(trajectory.SAMPLE_HZ * float(meta["profile"].get("dt", 0.05))))
    rows = np.arange(n) // per if odo["meta"].get("seed_root") == "odometry_browser" else np.arange(n)
    out = {"t": t}
    if meta["vehicle"] == "robot":
        q, v = a["q"], a["v"]
        psi = 2.0 * np.arctan2(q[:, 3], q[:, 0])
        speed = v[:, 0] * np.cos(psi) + v[:, 1] * np.sin(psi)
        if meta["profile"].get("step") == "hold":
            cmd = a["cmd"]
            k = np.arange(n)
            i, r = k // per, k % per
            inner = np.minimum(i, len(cmd) - 1)
            speed = np.where(r == 0, np.where(i >= 1, cmd[np.maximum(i - 1, 0), 0], 0.0), cmd[inner, 0])
        out.update({"speed": speed, "height": a["cam_p"][:, 2] - a["p"][:, 2], "gimbal_deg": np.zeros(n),
                    "path_len": np.asarray(odo["arrays"]["dist"], np.float64)[rows],
                    "pos_err": np.asarray(odo["arrays"]["pos_err"], np.float64)[rows]})
    else:
        tops = [float(v) for v in meta["floor_tops"]]
        z = a["p"][:, 2]
        height = np.empty(n)
        for k in range(n):
            storey = max([j for j, ft in enumerate(tops) if z[k] >= ft - 0.05], default=0)
            height[k] = z[k] - tops[storey]
        out.update({"speed": np.hypot(a["v"][:, 0], a["v"][:, 1]), "height": height,
                    "gimbal_deg": np.array(a["cam_pitch_up_deg"], np.float64),
                    "path_len": np.asarray(odo["arrays"]["dist"], np.float64)[rows]})
    return {"arrays": out, "meta": {}}


def crosshair(sem, inst, depth, ids: dict) -> dict:
    """The element under the crosshair at the image centre (module docstring)."""
    h, w = np.asarray(inst).shape[:2]
    cy, cx = h // 2, w // 2
    ident = int(np.asarray(inst)[cy, cx])
    d = float(np.asarray(depth)[cy, cx])
    info = ids.get(ident)
    cls = int(np.asarray(sem)[cy, cx])
    if info is None or not math.isfinite(d):
        return {"element": None, "role": None, "state": None, "distance_m": None, "cls": cls}
    return {"element": info.get("element"), "role": info.get("role"), "state": info.get("state"), "distance_m": d,
            "cls": cls}


def per_sweep(sweep: dict, pose: dict, floor_top: float, pmap, prof: dict) -> dict:
    """The read-outs of one LiDAR sweep (module docstring)."""
    hit = np.asarray(sweep["hit"], bool)
    pts = np.asarray(sweep["points_scene"])[hit]
    ids = np.asarray(sweep["element"])[hit]
    flat = pts.reshape(-1)
    if pmap is not None:
        pmap.add(flat, [int(i) for i in ids], len(pts))
    near, sector = pointmap.nearest_obstacle(flat, len(pts), pose, float(floor_top), float(prof["radius"]))
    return {"returns": int(hit.sum()), "map_size": None if pmap is None else pmap.size, "nearest_m": near,
            "sector": sector}
